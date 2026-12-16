"""PatchEX: one model, four outputs.

    from patchex import PatchEX
    px = PatchEX("topt")                                         # or "phopt"
    res = px.predict(sequence, ec_pool="3.2.1.4.fasta", ec="3.2.1.4", reference=ref_sequence)
    res.optimum, res.warning, res.sites, res.attribution         # see Result

Modules (all share one frozen ESM-2 150M):
  conserved-site module   weights/sites          fused pool + ESM predictor (ESM-only without a pool): P(any / catalytic / binding) per residue
  warning                 weights/warning        'site damaged' detector: pool-based (needs the EC pool) or pool-free (ESM masked marginals)
  optimum predictor ("opt")  weights/opt/<task>_s<seed>   PatchEX-R: ESM-2 + residue-level conservation / conserved-site injection -> PatchET backbone -> scalar optimum (Topt in C, pHopt);
                          seed 43 by default, PatchEX(task, ensemble=True) / infer.py --ensemble averages the five seeds (higher accuracy, 5x the optimum-predictor time)
  attribution module      weights/attribution/<task>_<i>   pair model (sequence vs reference) on the frozen seed-43 opt encoder; additive per-residue contributions to the optimum difference
Input channels of the opt model: 21 EC-pool conservation channels + the 3 outputs of the conserved-site module (any / catalytic / binding, z-scored logits) + a 'pool present' flag (25).  Without an EC pool the
pool channels are zero with the flag 0 and the site channels come from the ESM-only site predictor (the opt model was trained with such inputs, as in the no-pool inference mode)."""
import os, re, glob, json, time
import numpy as np, pandas as pd, torch
from . import esm as ESM, opt as OPT, attribution as ATT
from .paths import WEIGHTS
from .conservation import pool as CP
from .sites.site_model import SiteModel
from .warning import pool_warning, free_warning
AA = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_SEED = 43                                  # opt seed used when ensemble=False; its encoder is the frozen encoder of the attribution module
TASKS = {"topt": dict(name="optimal temperature", unit="C"), "phopt": dict(name="optimal pH", unit="pH")}
def _task(t):
    t = t.lower().replace("_", "").replace("-", "")
    t = {"topt": "topt", "temperature": "topt", "phopt": "phopt", "ph": "phopt", "phoptimum": "phopt"}.get(t)
    if t is None: raise ValueError("task must be 'Topt' or 'pHopt'")
    return t
def clean_sequence(seq):
    s = "".join(seq.split()).upper()
    if s.startswith(">"): raise ValueError("pass the sequence only (no FASTA header)")
    bad = sorted(set(c for c in s if not ("A" <= c <= "Z")))
    if not s or bad: raise ValueError(f"invalid sequence (empty or characters {bad}); only letters A-Z are accepted")
    return s
def ec_from_name(path):
    m = re.search(r"(\d+\.(?:\d+|-)\.(?:\d+|-|n\d+)\.(?:\d+|-|n\d+))", os.path.basename(path or "")); return m.group(1) if m else None

class Result(dict):
    """dict with attribute access.  Keys: task, sequence, length, ec, optimum, optimum_unit, warning, sites, residues (DataFrame), attribution (dict or None), evidence, timing."""
    __getattr__ = dict.get
    def to_json(self, path=None):
        d = {k: v for k, v in self.items() if k != "residues"}; txt = json.dumps(d, indent=1, default=float)
        if path: open(path, "w").write(txt)
        return txt
    def save(self, outdir, name="query", figure=True):
        from . import viz
        os.makedirs(outdir, exist_ok=True); self.to_json(f"{outdir}/prediction.json"); self.residues.to_csv(f"{outdir}/residues.csv", index=False, float_format="%.5g")
        pd.DataFrame(self.sites["conserved_sites"]).to_csv(f"{outdir}/conserved_sites.csv", index=False)
        if figure: viz.attribution_figure(self, f"{outdir}/attribution.png", title=name)
        return outdir

class PatchEX:
    def __init__(self, task, device=None, weights=WEIGHTS, threads=8, cache_dir=None, attribution_models=None, ensemble=False):
        self.task = _task(task); self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); self.W = weights; self.threads = threads; self.cache_dir = cache_dir
        self._sm = None; self._free = None; self._opts = None; self._att = None; self._att_names = attribution_models; self.ensemble = ensemble
    # ------------------------------------------------------------ lazy loading
    @property
    def site_model(self):
        if self._sm is None: self._sm = SiteModel(self.dev, f"{self.W}/sites")
        return self._sm
    @property
    def free_warning(self):
        if self._free is None: self._free = free_warning.FreeWarning(self.site_model, self.dev)
        return self._free
    def _opt(self):
        """-> list of (net, checkpoint, EC prior).  [0] is the default seed (the encoder of the attribution module); ensemble=True adds the other seeds of the task."""
        if self._opts is None:
            fs = sorted(glob.glob(f"{self.W}/opt/{self.task}_s*.pt")); assert fs, f"no optimum-predictor checkpoints {self.W}/opt/{self.task}_s<seed>.pt"
            first = f"{self.W}/opt/{self.task}_s{DEFAULT_SEED}.pt"; first = first if first in fs else fs[0]; use = [first] + ([f for f in fs if f != first] if self.ensemble else []); self._opts = []
            for f in use:
                net, ck = OPT.load_r(f, self.dev); net.eval(); self._opts.append((net, ck, ck["ec_prior"]))
        return self._opts
    def _attribution(self):
        if self._att is None:
            fs = sorted(glob.glob(f"{self.W}/attribution/{self.task}_*.pt")) if not self._att_names else [f"{self.W}/attribution/{n}" for n in self._att_names]
            assert fs, f"no attribution checkpoints in {self.W}/attribution"; self._att = [ATT.load(f, self.dev) for f in fs]
        return self._att
    # ------------------------------------------------------------ opt (optimum predictor)
    @staticmethod
    def _ec_vec(p, ec):
        """EC prior of the opt model: (mean of the train labels of the EC - global mean) / sd, log1p(n), flag."""
        if not ec or ec not in p["ec"]: return [0.0, 0.0, 0.0]
        su, n = p["ec"][ec]; return [0.0, 0.0, 0.0] if n <= 0 else [(su / n - p["gm"]) / p["gsd"], float(np.log1p(n)), 1.0]
    @staticmethod
    def site_logits(sp, ck):
        """conserved-site module output {any, cat, bind} -> (L, 3) z-scored logits, the 3 site channels of an opt model with 25 input channels (same transform as training: logit of the clipped probability, z-score with the
        training-set mean / sd stored in the checkpoint, clip +-5)."""
        p = np.clip(np.stack([sp["any"], sp["cat"], sp["bind"]], 1).astype(np.float64), 1e-4, 1 - 1e-4); lg = np.log(p / (1 - p)); n = ck["site_norm"]
        return np.clip((lg - np.array(n["mean"])) / np.array(n["std"]), -5, 5).astype(np.float32)
    @staticmethod
    def input_channels(ck, track, site):
        """(L, 22) pool track + (L, 3) site logits -> the (L, cdim) conservation input of the opt checkpoint `ck`: [21 pool channels, 3 site logits, pool-present flag] (25) or the 22-channel track (older checkpoints)."""
        if ck["cdim"] == 22: return track
        assert ck["cdim"] == 25 and site is not None, "this opt checkpoint takes the 3 site-module channels"
        return np.concatenate([track[:, :21].astype(np.float32), site, track[:, 21:].astype(np.float32)], 1)
    @torch.no_grad()
    def encode(self, seqs, tracks, ec=None, tokens=None, sites=None):
        """-> dict(y (n,) = mean over the opt model(s), y_members (k, n), H (n,40,640), R (n,1000,128) from the FIRST (default-seed) model = the frozen encoder of the attribution module).
        tracks: per sequence the (L, 22) pool track; sites: per sequence the (L, 3) z-scored site logits (see site_logits; the member's own normalisation is applied by the caller via `sites_for`)."""
        dev = self.dev; toks = tokens or ESM.opt_tokens(seqs, dev); n = len(seqs); AR = torch.arange(1000, device=dev); ys = []; out = {}
        for k, (net, ck, p) in enumerate(self._opt()):
            cdim = ck["cdim"]; x = np.zeros((n, 1000, 640), np.float16); c = np.zeros((n, 1000, cdim), np.float16); nt = np.zeros(n, np.int64)
            for b, f in enumerate(toks):
                x[b, :len(f)] = f; nt[b] = len(f); L = len(seqs[b]); m = min(L, len(f) - 2); c[b, 1:1 + m] = self.input_channels(ck, tracks[b], None if sites is None else sites[k][b])[:m]
            nt_t = torch.tensor(nt, device=dev); m_ = AR[None, :] < nt_t[:, None]; xt = torch.from_numpy(x).to(dev) * m_[..., None]; ct = torch.from_numpy(c).to(dev) * m_[..., None]
            vt = (AR[None, :] >= 1) & (AR[None, :] <= (nt_t - 2).clamp(max=998)[:, None]); ecv = torch.tensor([self._ec_vec(p, ec)] * n, dtype=torch.float32, device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                h, r = net.encode(xt, ct, vt); z = net.pool(h, r, vt, ecv if hasattr(net, "ecp") else None); y = net.head_from_z(z)
            ys.append(y.float().cpu().numpy())
            if k == 0: out.update(H=h.float().cpu().numpy().astype(np.float16), R=r.float().cpu().numpy().astype(np.float16))
        out.update(y=np.mean(ys, 0), y_members=np.stack(ys)); return out
    # ------------------------------------------------------------ attribution
    @staticmethod
    def _ecp2(const, ec):
        p = const["ec_prior"]
        if not ec or ec not in p["ec"]: return [0.0, 0.0, 0.0]
        su, n = p["ec"][ec]; return [0.0, 0.0, 0.0] if n < p["min_n"] else [(su / n - p["gm"]) / p["gs"], float(np.log1p(n)), 1.0]
    @torch.no_grad()
    def attribute(self, seq, ref, enc_q, enc_r, track_q, track_r, aln, ec=None):
        """ensemble of the attribution checkpoints, both orderings -> dict(contrib_pair (L,), contrib (L,), sd (L,), delta, pred_q, pred_r)."""
        dev = self.dev; L = len(seq); mab, mba, ia, ib = [torch.from_numpy(np.asarray(a).astype(np.int64 if i < 2 else np.float32))[None].to(dev) for i, a in enumerate(self._pad(aln))]
        def tracks(tr, Lx):
            t = np.zeros((1, 1000, 22), np.float32); m = min(Lx, 998); t[0, 1:1 + m] = tr[:m]; return torch.from_numpy(t).to(dev)
        HA, HB = torch.from_numpy(enc_q["H"]).to(dev), torch.from_numpy(enc_r["H"]).to(dev); RA, RB = torch.from_numpy(enc_q["R"]).to(dev), torch.from_numpy(enc_r["R"]).to(dev)
        cA, cB = tracks(track_q, L), tracks(track_r, len(ref)); nA = torch.tensor([min(L, 998)], device=dev); nB = torch.tensor([min(len(ref), 998)], device=dev)
        runs = []
        for net, ck in self._attribution():
            ec_t = torch.tensor([self._ecp2(ck["const"], ec)], dtype=torch.float32, device=dev); cfg = ck["cfg"]
            b1 = ATT.build_batch(HA, HB, RA, RB, cA, cB, nA, nB, mab, mba, ia, ib, ec_t, anc_sym=bool(cfg.get("anc_sym", 1)), pcf_mask=bool(cfg.get("pcf_mask", 1))); o1 = ATT.attribute(net, b1)
            b2 = ATT.build_batch(HB, HA, RB, RA, cB, cA, nB, nA, mba, mab, ib, ia, ec_t, anc_sym=bool(cfg.get("anc_sym", 1)), pcf_mask=bool(cfg.get("pcf_mask", 1))); o2 = ATT.attribute(net, b2)    # reference as member A
            cq = (o1["contrib_A"] + o2["contrib_B"]) / 2; cpq = (o1["contrib_pair_A"] + o2["contrib_pair_B"]) / 2
            runs.append(dict(c=cq[0, :L].cpu().numpy(), cp=cpq[0, :L].cpu().numpy(), delta=float(((o1["delta"] - o2["delta"]) / 2)[0]), pq=float((o1["predA"] + o2["predB"])[0] / 2), pr=float((o1["predB"] + o2["predA"])[0] / 2)))
        CPm = np.stack([r["cp"] for r in runs]); Cm = np.stack([r["c"] for r in runs])
        return dict(contrib_pair=CPm.mean(0), contrib_pair_sd=CPm.std(0), contrib=Cm.mean(0), delta=float(np.mean([r["delta"] for r in runs])), pred_query=float(np.mean([r["pq"] for r in runs])), pred_reference=float(np.mean([r["pr"] for r in runs])), n_models=len(runs))
    @staticmethod
    def _pad(aln):
        mab, mba, ia, ib = aln[:4]; P = lambda a, v, dt: np.concatenate([a, np.full(1000 - len(a), v, a.dtype)]).astype(dt)
        return P(mab, -1, np.int64), P(mba, -1, np.int64), P(ia, 0, np.float32), P(ib, 0, np.float32)
    # ------------------------------------------------------------ main entry point
    def predict(self, sequence, ec_pool=None, ec=None, reference=None, site_threshold=0.3, name="query", min_pool_hits=10):
        """sequence: protein sequence.  ec_pool: FASTA of the EC pool (optional; enables pool conservation, the pool-based warning and the fused site predictor).  ec: EC number for the EC prior
        (default: taken from the pool file name, e.g. 3.2.1.4.fasta).  reference: a second sequence (optional); when given, every residue of `sequence` is scored for its contribution to the
        optimum difference to the reference.  Returns Result."""
        t0 = time.time(); tm = {}; seq = clean_sequence(sequence); L = len(seq); ref = clean_sequence(reference) if reference else None; ec = ec or ec_from_name(ec_pool)
        notes = []
        if L > 998: notes.append(f"sequence has {L} residues: opt / attribution models use the first 998 (PatchET tokenisation); site module and warning cover the whole sequence")
        # ---- 1 pool search -> conservation
        hits_q = hits_r = frame_q = frame_r = None; n_used = n_used_r = 0; pool = None
        if ec_pool:
            t1 = time.time(); pool = CP.Pool(ec_pool, cache_dir=self.cache_dir, threads=self.threads); qs = {"q": seq}
            if ref: qs["r"] = ref
            hh = pool.search(qs); hits_q = hh["q"]; hits_r = hh.get("r"); frame_q, n_used = CP.feature_frame(seq, hits_q)
            if ref: frame_r, n_used_r = CP.feature_frame(ref, hits_r)
            tm["pool_search_and_features"] = time.time() - t1
            if frame_q is None: notes.append(f"pool gives fewer than 2 aligned hits with >= 50% query coverage ({n_used}): conservation tracks are empty (as without a pool)")
        track_q = CP.track(frame_q, L); track_r = CP.track(frame_r, len(ref)) if ref else None
        # ---- 2 conserved sites
        t1 = time.time(); feats = ESM.residue_features([seq], self.dev)[0]; sp = self.site_model.predict(seq, CP.pool_frame(frame_q), n_used if frame_q is not None else None, feats=feats); tm["site_module"] = time.time() - t1
        # ---- 3 optimum (opt model(s): pool conservation + conserved-site module channels)
        t1 = time.time(); sp_r = self.site_model.predict(ref, CP.pool_frame(frame_r), n_used_r if frame_r is not None else None) if ref else None
        sites = [[self.site_logits(x, ck) if ck["cdim"] == 25 else None for x in ([sp] + ([sp_r] if ref else []))] for _, ck, _ in self._opt()]
        toks = ESM.opt_tokens([seq] + ([ref] if ref else []), self.dev); enc = self.encode([seq] + ([ref] if ref else []), [track_q] + ([track_r] if ref else []), ec, tokens=toks, sites=sites)
        opt = float(enc["y"][0]); tm["optimum"] = time.time() - t1
        # ---- 4 warning
        t1 = time.time(); wrep = None
        if hits_q is not None and frame_q is not None:
            wrep = pool_warning.assess(seq, hits_q.as_aln(), site_fn=self.site_model.esm_only, name=name); wrep["mode"] = "pool-based"
            if not str(wrep.get("status", "")).startswith("assessed"): notes.append(f"pool-based warning unavailable ({wrep.get('status')}); pool-free detector used"); wrep = None
        if wrep is None: wrep = self.free_warning.assess(seq, name=name)
        tm["warning"] = time.time() - t1
        # ---- 5 attribution
        att = None; at = None
        if ref:
            t1 = time.time(); aln = CP.pair_alignment(seq, ref, self.threads); n_al = int((aln[0] >= 0).sum())
            if n_al < 10: notes.append(f"query and reference share only {n_al} aligned residues: attribution is unreliable")
            at = self.attribute(seq, ref, dict(H=enc["H"][0:1], R=enc["R"][0:1]), dict(H=enc["H"][1:2], R=enc["R"][1:2]), track_q, track_r, aln, ec)
            att = dict(reference_length=len(ref), identity_pct=round(float(aln[4]), 1), aligned_fraction=round(float(aln[5]), 3), n_aligned=n_al, reference_optimum=float(enc["y"][1]),
                       predicted_difference_opt=float(enc["y"][0] - enc["y"][1]), predicted_difference_attribution=at["delta"], n_models=at["n_models"],
                       definition="residues[attribution]: signed contribution (label units) of each residue of the query to (optimum(query) - optimum(reference)); positive = raises the query optimum relative to the reference")
            tm["attribution"] = time.time() - t1
        # ---- assemble
        pc, pb, pa = sp["cat"], sp["bind"], sp["any"]; role = np.where(pc >= site_threshold, "catalytic", np.where(pb >= site_threshold, "binding", ""))
        df = pd.DataFrame(dict(pos=np.arange(1, L + 1), aa=list(seq), p_catalytic=pc, p_binding=pb, p_any_site=pa, predicted_site=role))
        if frame_q is not None: df["conservation_jsd"] = np.asarray(frame_q["all_jsd"], np.float32); df["retention_of_query_residue"] = np.asarray(frame_q["all_ret"], np.float32)
        dm = {int(e["position"]): e for e in wrep.get("sites", [])}; df["damage_tier"] = [dm.get(i + 1, {}).get("tier", "") if dm.get(i + 1, {}).get("tier") in ("strong", "weak") else "" for i in range(L)]
        if at is not None:
            c = at["contrib_pair"]; df["attribution"] = c; df["attribution_sd_models"] = at["contrib_pair_sd"]; df["own_contribution"] = at["contrib"]; df["abs_attribution_rank_pct"] = pd.Series(np.abs(c)).rank(pct=True).values
            df["aligned_to_reference"] = np.r_[aln[0][:L] >= 0, np.zeros(max(L - len(aln[0]), 0), bool)][:L]
        cons_sites = [dict(position=int(i + 1), residue=seq[i], type=role[i], p_catalytic=round(float(pc[i]), 4), p_binding=round(float(pb[i]), 4)) for i in np.where(role != "")[0]]
        sites = dict(mode=sp["mode"], threshold=site_threshold, n_catalytic=int((role == "catalytic").sum()), n_binding=int((role == "binding").sum()), conserved_sites=cons_sites)
        tm["total"] = time.time() - t0
        return Result(task=self.task, name=name, sequence=seq, length=L, ec=ec, optimum=opt, optimum_sd=(float(enc["y_members"][:, 0].std()) if len(enc["y_members"]) > 1 else None), n_opt_models=int(len(enc["y_members"])), optimum_members=[float(x) for x in enc["y_members"][:, 0]], optimum_unit=TASKS[self.task]["unit"], optimum_name=TASKS[self.task]["name"], warning=wrep, sites=sites, residues=df, attribution=att,
                      evidence=dict(pool=(None if pool is None else dict(file=pool.fasta, sequences=pool.size, cluster_representatives=pool.n_reps)), pool_hits_used=n_used, conservation_inputs=("pool" if frame_q is not None else "none (zero tracks, present flag 0)")),
                      notes=notes, timing=tm)
