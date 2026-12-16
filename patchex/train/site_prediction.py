"""Training library of site prediction (the conserved-site module (heads, out-of-fold scores, stackers, late fusion).  Driven by scripts/train_site_prediction.py.

Data (patchex/train/features.py, scripts/prepare_features.py site): work/site/feats.npy (residue ESM-2 features), work/site/ds.pkl (meta, labels Y [any, cat, bind], residue types); pool feature table: datasets/derived/site_pool_*."""
import time, json, itertools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from ..conservation import conslib as cl
from ..sites.heads import Head, FHead
from ..paths import DATASETS
TG = ["any", "cat", "bind"]
def per_enzyme(meta, Y, S, idx=None):
    """metrics per enzyme and target (AUROC, AP, R-precision, recall@10%); S (N,3) scores aligned with the residue rows."""
    rows = []
    for i in (range(len(meta)) if idx is None else idx):
        o, l = int(meta.off.iloc[i]), int(meta.length.iloc[i])
        for t in range(3):
            m = cl.metrics(S[o:o + l, t].astype(np.float64), Y[o:o + l, t].astype(bool))
            if m: rows.append((meta.accession.iloc[i], i, TG[t]) + m)
    return pd.DataFrame(rows, columns=["acc", "i", "target", "auroc", "ap", "rprec", "rec10"])
class SiteData:
    def __init__(self, work, device="cuda", pool=False, smoke=False):
        self.work = work; self.dev = torch.device(device); d = pd.read_pickle(f"{work}/site/ds.pkl"); self.meta, self.Y, self.aa = d["meta"], d["Y"], d["aa"]; self.L = self.meta.length.values; self.off = self.meta.off.values
        arr = np.load(f"{work}/site/feats.npy", mmap_mode="r"); self.X = torch.empty(arr.shape, dtype=torch.float16, device=self.dev)
        for i in range(0, len(arr), 500000): self.X[i:i + 500000] = torch.from_numpy(np.ascontiguousarray(arr[i:i + 500000])).to(self.dev)
        self.Yt = torch.from_numpy(self.Y).to(self.dev); self.split = self.meta.split.values; self.ix = {k: np.where(self.split == k)[0] for k in ("train", "val", "test")}
        if smoke: self.ix = {k: v[:60] for k, v in self.ix.items()}
        self.pool = pool
        if pool: self._load_pool()
    def _load_pool(self):
        pm = pd.read_pickle(f"{self.work}/site/pool_meta.pkl"); raw = np.load(f"{self.work}/site/pool_raw.npy").astype(np.float64); self.pcols = pm["cols"]; self.pflag = pm["flag"]
        for j in range(raw.shape[1]):                                   # count-like columns are log1p-transformed (as in training), then standardised on train residues, clipped to +-5, NaN -> 0
            v = raw[:, j]; fin = v[np.isfinite(v)]
            if len(fin) and fin.min() >= 0 and fin.max() > 50: raw[:, j] = np.log1p(np.maximum(v, 0))
        Z = np.nan_to_num(np.clip((raw - pm["mu"]) / pm["sd"], -5, 5), nan=0.0).astype(np.float16); self.P = torch.from_numpy(Z).to(self.dev); self.pflag_t = torch.from_numpy(self.pflag).to(self.dev); self.F = Z.shape[1]
    def batch(self, ids, crop=None, rng=None):
        ls = self.L[ids]; st = np.zeros(len(ids), int)
        if crop is not None:
            for j, l in enumerate(ls):
                if l > crop: st[j] = rng.integers(0, l - crop + 1)
            ls = np.minimum(ls, crop)
        dev = self.dev; T = int(ls.max()); ar = torch.arange(T, device=dev)[None]; o = torch.from_numpy(self.off[ids] + st).to(dev)[:, None]; ln = torch.from_numpy(ls).to(dev)[:, None]; m = ar < ln; g = torch.where(m, o + ar, torch.zeros_like(o + ar))
        X = self.X[g].float() * m[..., None]; Y = self.Yt[g].float() * m[..., None]; pos = (ar + torch.from_numpy(st).to(dev)[:, None]).float() / torch.from_numpy(self.L[ids]).to(dev)[:, None].clamp(min=1); lg = torch.from_numpy(np.log(self.L[ids])).to(dev).float()
        if not self.pool: return X, Y, m, pos, lg
        Pf = self.P[g].float() * m[..., None]; fl = self.pflag_t[torch.from_numpy(ids).to(dev)].float()[:, None, None].expand(-1, T, 1) * m[..., None]; return X, Y, m, pos, lg, Pf, fl
def make_batches(ids, L, budget, rng, crop):
    ids = rng.permutation(ids); out = []
    for i in range(0, len(ids), 400):
        c = ids[i:i + 400]; c = c[np.argsort(np.minimum(L[c], crop))]; j = 0
        while j < len(c):
            k = j
            while k < len(c) and np.minimum(L[c[k]], crop) * (k - j + 1) <= budget: k += 1
            k = max(k, j + 1); out.append(c[j:k]); j = k
    return [out[i] for i in rng.permutation(len(out))]
@torch.no_grad()
def predict_ids(D, model, ids, use_pool=True, budget=80000):
    model.eval(); S = {}; ids = np.asarray(ids); o = ids[np.argsort(D.L[ids])]; j = 0
    while j < len(o):
        k = j
        while k < len(o) and D.L[o[k]] * (k - j + 1) <= budget: k += 1
        k = max(k, j + 1); b = o[j:k]; bt = D.batch(b)
        if D.pool and not use_pool: bt = bt[:5] + (bt[5] * 0, bt[6] * 0)
        with torch.autocast(D.dev.type, dtype=torch.bfloat16): z = model(*[bt[0], bt[2], bt[3], bt[4]] + list(bt[5:]))[..., :3].float()
        p = torch.sigmoid(z).cpu().numpy()
        for r, i in enumerate(b): S[i] = p[r, :D.L[i]]
        j = k
    return S
def scores(D, models, ids, use_pool=True):
    out = np.zeros((len(D.Y), 3), np.float32)
    for m in models:
        for i, p in predict_ids(D, m, ids, use_pool).items(): out[D.off[i]:D.off[i] + D.L[i]] += p / len(models)
    return out
def make_model(D, cfg, nf=None):
    if D.pool: return FHead(nf or D.F, cfg["arch"], cfg.get("d", 512), cfg.get("layers", 3), cfg.get("drop", 0.3), cfg.get("k", 5), cfg.get("pdim", 64), cfg.get("ctxfeat", True)).to(D.dev)
    return Head(cfg["arch"], cfg.get("d", 256), cfg.get("layers", 4), cfg.get("drop", 0.2), cfg.get("k", 5), 0, cfg.get("ctxfeat", False)).to(D.dev)
def train_head(D, cfg, train_ids, val_ids, seed=0, verbose=False):
    """early stopping on the mean validation AP over the three targets (fused heads: on validation enzymes WITH a pool table)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed); dev = D.dev; model = make_model(D, cfg); lr = cfg.get("lr", 1e-3); E = cfg.get("epochs", 25); budget = cfg.get("budget", 24000)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("wd", 1e-2)); nb0 = len(make_batches(train_ids, D.L, budget, rng, 1000)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=E * (nb0 + 8), pct_start=0.1)
    pw = torch.tensor([cfg.get("posw", 1)] * 3, device=dev).float(); pdrop, fd = cfg.get("pdrop", 0.0), cfg.get("fdrop", 0.0)
    vsel = np.array([i for i in val_ids if D.pflag[i]]) if D.pool else np.asarray(val_ids); best = (-1, None, 0); bad = 0; t0 = time.time()
    for ep in range(E):
        model.train(); tl = 0; nb = 0
        for b in make_batches(train_ids, D.L, budget, rng, 1000):
            bt = D.batch(b, crop=1000, rng=rng); X, Y, m, pos, lg = bt[:5]; args = [X, m, pos, lg]
            if D.pool:
                Pf, fl = bt[5], bt[6]; keep = (torch.rand(len(b), 1, 1, device=dev) >= pdrop).float(); Pf = Pf * keep; fl = fl * keep
                if fd > 0: Pf = Pf * (torch.rand_like(Pf) >= fd).float()
                args += [Pf, fl]
            with torch.autocast(dev.type, dtype=torch.bfloat16): z = model(*args)
            z = z.float()[..., :3]; bce = F.binary_cross_entropy_with_logits(z, Y, reduction="none"); w = (1 + (pw - 1) * Y) * m[..., None]; loss = (bce * w).sum() / m.sum()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sched.last_epoch < sched.total_steps - 1: sched.step()
            tl += loss.item(); nb += 1
        S = scores(D, [model], vsel); r = per_enzyme(D.meta, D.Y, S, idx=vsel).groupby("target")[["auroc", "ap"]].mean(); sel = float(r.ap.mean())
        if verbose: print(f"  ep{ep} loss {tl/max(nb,1):.4f} val AP any/cat/bind {r.ap['any']:.4f}/{r.ap['cat']:.4f}/{r.ap['bind']:.4f} sel {sel:.4f} {time.time()-t0:.0f}s", flush=True)
        if sel > best[0]: best = (sel, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
            if bad >= cfg.get("patience", 6): break
    model.load_state_dict(best[1]); return model, dict(best_sel=best[0], best_ep=best[2], time=time.time() - t0)
def folds(D, seed=0, k=5):
    tr = D.ix["train"]; keys = D.meta.split_key.fillna(D.meta.accession).values[tr]; uk = np.unique(keys); rng = np.random.default_rng(seed); fm = dict(zip(uk, rng.permutation(len(uk)) % k)); return tr, np.array([fm[x] for x in keys])
def fit_ensemble(D, cfg, tag, ckdir, n_seeds=5, oof=True, nf_meta=False):
    """5 seeds on train (early stop on val) -> checkpoints, val/test scores of the ensemble; out-of-fold train scores (5-fold group CV by split_key, 2 seeds per fold) for the stackers / fusion."""
    models = []
    for s in range(n_seeds):
        m, info = train_head(D, cfg, D.ix["train"], D.ix["val"], seed=s); models.append(m); ck = dict(cfg=cfg, state=m.state_dict(), best_ep=info["best_ep"])
        if D.pool: ck["nf"] = D.F
        torch.save(ck, f"{ckdir}/{tag}_s{s}.pt"); print(tag, "seed", s, "best_ep", info["best_ep"], "val sel %.4f" % info["best_sel"], "%.0fs" % info["time"], flush=True)
    ids = np.concatenate([D.ix["val"], D.ix["test"]]); valtest = scores(D, models, ids); O = None
    if oof:
        tr, f = folds(D); O = np.zeros((len(D.Y), 3), np.float32)
        for k in range(5):
            mm = [train_head(D, cfg, tr[f != k], D.ix["val"], seed=100 + 10 * k + s)[0] for s in range(2)]; O += scores(D, mm, tr[f == k]); print(tag, "fold", k, "done", flush=True)
    return valtest, O
# ------------------------------------------------------------------ stackers (histogram gradient boosting on the pool feature table)
def pool_table(D, esm_scores):
    work = D.work
    """DataFrame of the residues of enzymes with a pool table: raw pool features (+ 'aa'), ESM scores / within-enzyme ranks, labels, split."""
    pm = pd.read_pickle(f"{work}/site/pool_meta.pkl"); raw = np.load(f"{work}/site/pool_raw.npy").astype(np.float32); sp = np.repeat(D.split, D.L); ok = np.isfinite(raw[:, 0])
    ei = np.repeat(np.arange(len(D.L)), D.L); use = np.zeros(len(D.L), bool)
    for v in D.ix.values(): use[v] = True
    ok &= use[ei]; df = pd.DataFrame(raw[ok], columns=pm["cols"]); df.insert(list(pm["cols"]).index("relpos"), "aa", D.aa[ok].astype(np.float32)); df["acc"] = D.meta.accession.values[ei[ok]]; df["split"] = sp[ok]
    for k, t in enumerate(TG): df["esm_" + t] = esm_scores[ok, k]
    for t in TG: df["esmr_" + t] = df.groupby("acc", sort=False)["esm_" + t].rank(pct=True)
    for k, t in enumerate(("y", "yc", "yb")): df[t] = D.Y[ok, k]
    df["row"] = np.where(ok)[0]; return df
def fit_stackers(D, esm_scores, outdir, kinds=("pool", "poolesm"), max_it=300):
    """pool-only and pool+ESM HGB stackers per target; config and boosting rounds chosen on validation AP; pickled for inference."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    import pickle
    df = pool_table(D, esm_scores); pcols = [c for c in df.columns if c not in ("acc", "split", "y", "yc", "yb", "row") and not c.startswith("esm")]; ecols = [c for c in df.columns if c.startswith("esm")]; ycols = dict(any="y", cat="yc", bind="yb")
    tr, va = [np.where(df.split.values == s)[0] for s in ("train", "val")]; a_ = df.acc.values[va]; vb = np.r_[0, np.flatnonzero(a_[1:] != a_[:-1]) + 1, len(a_)]; info = {}
    def mean_ap(s, yv):
        r = [cl.metrics(s[vb[i]:vb[i + 1]].astype(np.float64), yv[vb[i]:vb[i + 1]].astype(bool)) for i in range(len(vb) - 1)]; return float(np.mean([m[1] for m in r if m]))
    for kind in kinds:
        fs = pcols + (ecols if kind == "poolesm" else []); cat = [i for i, c in enumerate(fs) if c == "aa"]; X = df[fs].values.astype(np.float32)
        CFG = [dict(learning_rate=0.07, max_leaf_nodes=48, min_samples_leaf=200, l2_regularization=1.0), dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=400, l2_regularization=5.0), dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0)] if kind == "poolesm" else [dict(learning_rate=0.07, max_leaf_nodes=48, min_samples_leaf=200, l2_regularization=1.0)]
        mk = lambda c, it: HGB(max_iter=it, early_stopping=False, categorical_features=cat or None, random_state=0, **c)
        for t in TG:
            y = df[ycols[t]].values; best = (-1, 0, 0)
            for ci, c in enumerate(CFG):
                m = mk(c, max_it).fit(X[tr], y[tr])
                for i, p in enumerate(m.staged_predict_proba(X[va])):
                    if (i + 1) % 20 == 0:
                        ap = mean_ap(p[:, 1], y[va])
                        if ap > best[0]: best = (ap, ci, i + 1)
            ap, ci, k = best; m = mk(CFG[ci], k).fit(X[tr], y[tr]); pickle.dump(dict(model=m, cols=fs), open(f"{outdir}/stack_{kind}_{t}.pkl", "wb")); info[f"{kind}_{t}"] = dict(val_ap=ap, cfg=CFG[ci], rounds=k); print("stacker", kind, t, info[f"{kind}_{t}"], flush=True)
    return info, df, pcols, ecols
def oof_stacker_scores(D, df, pcols, ecols, info, kind):
    """out-of-fold scores of a stacker on the train enzymes + fitted scores on val/test (inputs of the fusion weights)."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    fs = pcols + (ecols if kind == "poolesm" else []); cat = [i for i, c in enumerate(fs) if c == "aa"]; X = df[fs].values.astype(np.float32); out = np.full((len(D.Y), 3), np.nan, np.float32); ycols = ("y", "yc", "yb")
    tr = np.where(df.split.values == "train")[0]; vt = np.where(df.split.values != "train")[0]; keys = D.meta.set_index("accession").split_key.reindex(df.acc.values[tr]).fillna(pd.Series(df.acc.values[tr], index=df.acc.values[tr])).values
    uk = np.unique(keys); rng = np.random.default_rng(0); fm = dict(zip(uk, rng.permutation(len(uk)) % 5)); f = np.array([fm[k] for k in keys])
    for ti, t in enumerate(TG):
        c, k = info[f"{kind}_{t}"]["cfg"], info[f"{kind}_{t}"]["rounds"]; y = df[ycols[ti]].values; mk = lambda: HGB(max_iter=k, early_stopping=False, categorical_features=cat or None, random_state=0, **c)
        out[df.row.values[vt], ti] = mk().fit(X[tr], y[tr]).predict_proba(X[vt])[:, 1]
        for q in range(5): out[df.row.values[tr[f == q]], ti] = mk().fit(X[tr[f != q]], y[tr[f != q]]).predict_proba(X[tr[f == q]])[:, 1]
    return out
# ------------------------------------------------------------------ late fusion in logit space
def _lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def fusion_weights(D, SRC, n_pool_hits):
    """weights of [esm, pool, nnf, stk] on the simplex (step 0.1) per target and pool-depth bin (<10, 10-50, 50-200, >200 hits), maximising the mean validation per-enzyme AP of the pool enzymes; the strategy
    (ESM-only / global / binned) is chosen by 2-fold enzyme-group CV on validation.  SRC: dict name -> (N,3) scores (train rows out-of-fold).  -> dict as in weights/sites/fused_meta.json['weights']."""
    names = list(SRC); Z = {k: _lg(np.nan_to_num(v, nan=0.5)) for k, v in SRC.items()}; flag = D.pflag; bins = np.digitize(n_pool_hits, [10, 50, 200]); BN = ["<10", "10-50", "50-200", ">200"]
    va = np.where((D.split == "val") & flag)[0]; Wt = np.array([list(c) + [10 - sum(c)] for c in itertools.product(range(11), repeat=len(names) - 1) if sum(c) <= 10]) / 10.0; AP = np.full((3, len(Wt), len(va)), np.nan)
    for t in range(3):
        for j, i in enumerate(va):
            y = D.Y[D.off[i]:D.off[i] + D.L[i], t].astype(bool)
            if y.sum() == 0 or y.all(): continue
            S = np.stack([Z[k][D.off[i]:D.off[i] + D.L[i], t] for k in names], 1) @ Wt.T
            for w in range(len(Wt)): AP[t, w, j] = cl.metrics(S[:, w], y)[1]
    vb = bins[va]; keys = D.meta.split_key.fillna(D.meta.accession).values[va]; uk = np.unique(keys); rng = np.random.default_rng(1); fm = dict(zip(uk, rng.permutation(len(uk)) % 2)); fold = np.array([fm[k] for k in keys]); iesm = int(np.where((Wt == [1, 0, 0, 0]).all(1))[0][0]); WTS = {}
    for t in range(3):
        A = AP[t]; ok = ~np.isnan(A[0]); pick = lambda mask: int(np.nanargmax(np.nanmean(A[:, mask], 1))); cv = {"ESM-only": [], "global": [], "binned": []}
        for f in (0, 1):
            trm, tem = ok & (fold != f), ok & (fold == f); g = pick(trm); cv["ESM-only"].append(np.nanmean(A[iesm, tem]) * tem.sum()); cv["global"].append(np.nanmean(A[g, tem]) * tem.sum()); b = 0
            for q in range(4):
                mtr, mte = trm & (vb == q), tem & (vb == q)
                if mte.sum() == 0: continue
                b += np.nansum(A[pick(mtr) if mtr.sum() >= 20 else g, mte])
            cv["binned"].append(b)
        cvs = {k: sum(v) / ok.sum() for k, v in cv.items()}; gbest = pick(ok); binned = [pick(ok & (vb == q)) if (ok & (vb == q)).sum() >= 20 else gbest for q in range(4)]; strat = "ESM-only"
        if cvs["global"] > cvs["ESM-only"] + 0.001: strat = "global"
        if cvs["binned"] > max(cvs["global"], cvs["ESM-only"]) + 0.002: strat = "binned"
        fin = [iesm] * 4 if strat == "ESM-only" else ([gbest] * 4 if strat == "global" else binned)
        WTS[TG[t]] = dict(strategy=strat, cv=cvs, weights_by_bin={BN[q]: dict(zip(names, Wt[fin[q]].round(2).tolist())) for q in range(4)}, global_w=dict(zip(names, Wt[gbest].round(2).tolist())), val_ap_esm=float(np.nanmean(A[iesm, ok])), val_ap_global=float(np.nanmean(A[gbest, ok])))
        print(TG[t], strat, cvs, flush=True)
    return WTS
