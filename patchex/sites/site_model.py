"""Conserved functional-site module: per-residue probabilities of [any functional site, catalytic residue, binding residue].

  SiteModel.esm_only(seqs)                 sequence-only branch: ESM-2 -> ensemble of MLP + CNN heads (5 seeds each), mean probability
  SiteModel.predict(seq, pool_frame, n)    fused predictor: ESM-only ensemble + pool-only stacker + early-fusion NN (fmlp/fcnn x 5 seeds) + stacker+ESM,
                                           blended in logit space with weights chosen on validation per target and pool-depth bin (weights/sites/fused_meta.json).
                                           Without a pool it returns the ESM-only branch.
pool_frame = one row per residue (columns of conservation.features.feature_frame + 'pos'), see conservation.pool.pool_frame()."""
import os, glob, json, pickle, numpy as np, pandas as pd, torch
from .. import esm as ESM
from ..paths import WEIGHTS
from .heads import Head, FHead
SD = f"{WEIGHTS}/sites"
TARGETS = ("any", "cat", "bind")
def _lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
class SiteModel:
    def __init__(self, device=None, ckpt_dir=SD):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); self.dir = ckpt_dir
        self.tags = json.load(open(f"{ckpt_dir}/DEFAULT.json"))["tags"]; self.meta = json.load(open(f"{ckpt_dir}/fused_meta.json")); self._esm = None; self._nn = None; self._stk = {}
    # ---- loading
    def _heads(self):
        if self._esm is None:
            groups = []
            for tag in self.tags:
                hs = []
                for f in sorted(glob.glob(f"{self.dir}/{tag}_s*.pt")):
                    ck = torch.load(f, map_location=self.dev, weights_only=False); c = ck["cfg"]
                    h = Head(c["arch"], c.get("d", 256), c.get("layers", 4), c.get("drop", 0.2), c.get("k", 5), 3 if c.get("aux", 0) > 0 else 0, c.get("ctxfeat", False)).to(self.dev); h.load_state_dict(ck["state"]); h.eval(); hs.append(h)
                assert hs, f"no checkpoints for {tag} in {self.dir}"; groups.append(hs)
            self._esm = groups
        return self._esm
    def _fheads(self):
        if self._nn is None:
            self._nn = {}
            for tag in ("fmlp", "fcnn"):
                hs = []
                for f in sorted(glob.glob(f"{self.dir}/{tag}_s*.pt")):
                    ck = torch.load(f, map_location=self.dev, weights_only=False); c = ck["cfg"]
                    h = FHead(ck["nf"], c["arch"], c.get("d", 512), c.get("layers", 3), c.get("drop", 0.3), c.get("k", 5), c.get("pdim", 64), c.get("ctxfeat", True)).to(self.dev); h.load_state_dict(ck["state"]); h.eval(); hs.append(h)
                self._nn[tag] = hs
        return self._nn
    def _stack(self, name, t):
        if (name, t) not in self._stk: self._stk[(name, t)] = pickle.load(open(f"{self.dir}/stack_{name}_{t}.pkl", "rb"))
        return self._stk[(name, t)]
    # ---- ESM-only branch
    @torch.no_grad()
    def _esm_probs(self, F):
        X = torch.from_numpy(F)[None].to(self.dev); L = X.shape[1]; m = torch.ones(1, L, dtype=torch.bool, device=self.dev); pos = torch.arange(L, device=self.dev)[None].float() / L; lg = torch.tensor([np.log(L)], device=self.dev).float()
        p = torch.stack([torch.stack([torch.sigmoid(h(X, m, pos, lg)[..., :3]) for h in grp]).mean(0) for grp in self._heads()]).mean(0)[0].cpu().numpy()
        return X, m, pos, lg, p
    def esm_only(self, seqs, feats=None):
        """-> list of (L,3) float32 [any, cat, bind].  feats: optional precomputed ESM residue features."""
        feats = feats or ESM.residue_features(seqs, self.dev); return [self._esm_probs(F)[4].astype(np.float32) for F in feats]
    # ---- fused predictor
    @torch.no_grad()
    def predict(self, sequence, pool_frame=None, n_pool_hits=None, feats=None):
        seq = sequence.strip().upper(); Lq = len(seq); F = (feats if feats is not None else ESM.residue_features([seq], self.dev)[0]); X, m, pos, lg, esm = self._esm_probs(F)
        if pool_frame is None or len(pool_frame) == 0: return dict(any=esm[:, 0], cat=esm[:, 1], bind=esm[:, 2], mode="esm-only", esm=esm.astype(np.float32))
        M = self.meta; df = pool_frame.sort_values("pos").reset_index(drop=True); assert len(df) == Lq, "pool_frame must cover every residue"
        nh = float(n_pool_hits if n_pool_hits is not None else df["nhit"].iloc[0]); q = int(np.digitize(nh, [10, 50, 200]))
        Z = df[M["nn_cols"]].values.astype(np.float64)
        for j, c in enumerate(M["nn_cols"]):
            if c in M["log1p"]: Z[:, j] = np.log1p(np.maximum(Z[:, j], 0))
        Z = np.nan_to_num(np.clip((Z - np.array(M["mu"])) / np.array(M["sd"]), -5, 5), nan=0.0).astype(np.float32); Pf = torch.from_numpy(Z)[None].to(self.dev); fl = torch.ones(1, Lq, 1, device=self.dev)
        nnf = np.mean([torch.stack([torch.sigmoid(h(X, m, pos, lg, Pf, fl)[..., :3]) for h in grp]).mean(0)[0].cpu().numpy() for grp in self._fheads().values()], 0)
        S = df[M["pool_cols_raw"]].copy()
        for k_, t in enumerate(TARGETS): S["esm_" + t] = esm[:, k_]; S["esmr_" + t] = pd.Series(esm[:, k_]).rank(pct=True).values
        pool = np.stack([self._stack("pool", t)["model"].predict_proba(S[self._stack("pool", t)["cols"]].values.astype(np.float32))[:, 1] for t in TARGETS], 1)
        stk = np.stack([self._stack("poolesm", t)["model"].predict_proba(S[self._stack("poolesm", t)["cols"]].values.astype(np.float32))[:, 1] for t in TARGETS], 1)
        out = {}; BN = ["<10", "10-50", "50-200", ">200"]
        for k_, t in enumerate(TARGETS):
            w = M["weights"][t]["weights_by_bin"][BN[q]]; z = w["esm"] * _lg(esm[:, k_]) + w["pool"] * _lg(pool[:, k_]) + w["nnf"] * _lg(nnf[:, k_]) + w["stk"] * _lg(stk[:, k_]); out[t] = (1 / (1 + np.exp(-z))).astype(np.float32)
        out.update(mode=f"fused (pool depth bin {BN[q]})", esm=esm.astype(np.float32), pool=pool.astype(np.float32)); return out
