#!/usr/bin/env python3
"""OPT TRAINING: train the optimum predictor "opt" (PatchEX-R; Topt or pHopt) on frozen ESM-2 tokens + residue-level conservation and conserved-site channels.

Input channels (--cons_set cons_site, the default; 25): 21 EC-pool conservation channels, the 3 outputs of the conserved-site module (any / catalytic / binding, z-scored logits; see "site prediction training",
scripts/train_site_prediction.py), and the pool-present flag.  --cons_set cons gives the earlier 22-channel input without the site module.
Architecture: PatchET backbone + residue-level injection (add + FiLM) + patch-level gate + patch-concat (--rfuse both --fusion gate+patchcat), EC prior (train-set label mean of the EC, leave-one-out for training
enzymes), dropout 0.2 / 0.1, AdamW lr 1e-4.
Loss / selection of the released models (defaults): Topt = label-distribution-smoothed weighted RMSE (--loss lds), pHopt = plain RMSE (--loss rmse); both select the epoch with the best validation BIN-BALANCED RMSE
(--select val_balrmse: mean of the six per-bin RMSE, bins of the measured value), early stopping with patience 5.  The released opt weights are five seeds per task (42-46); seed 43 is the default, the five are averaged by --ensemble.
Inputs : datasets/{topt,phopt}/<task>.csv (raw).  ESM-2 tokens, conservation tracks (EC-pool search) and the site channels (GPU) are extracted into --work on the first run (patchex/train/features.py; skipped when cached).
Output : <out>/model.pt (checkpoint in the release format incl. the EC-prior statistics and the site-logit normalisation), result.json (val / test, bin-balanced and per-bin metrics), pred_{val,test}.csv.   Test is evaluated once.
usage  : python scripts/train_opt.py --task topt --seed 43 --out runs/opt_topt_s43"""
import argparse, json, os, sys, time, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex.opt import NetR
from patchex.paths import DATASETS as DS, DATA
from patchex.train import features as FE
p = argparse.ArgumentParser()
p.add_argument("--task", default="topt"); p.add_argument("--out", required=True); p.add_argument("--work", default="work"); p.add_argument("--pools", default=None, help="EC pool directory (default datasets/ec_pools, ../ec_pools)"); p.add_argument("--download_pools", action="store_true"); p.add_argument("--workers", type=int, default=None); p.add_argument("--seed", type=int, default=43)
p.add_argument("--fusion", default="gate+patchcat"); p.add_argument("--cons_channels", default="all")      # 'all' or comma list of channel names
p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--wd", type=float, default=1e-4); p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=32); p.add_argument("--patience", type=int, default=5); p.add_argument("--sched", default="none")  # none|cosine
p.add_argument("--loss", default="auto", help="auto (released: lds for Topt, rmse for pHopt) | rmse | soft (sqrt inverse-frequency range weights) | lds (label-distribution-smoothed inverse-frequency weights) | huber")
p.add_argument("--select", default="val_balrmse", help="epoch selection on validation: val_balrmse (released; mean of the per-bin RMSE) | val_rmse | val_wloss")
p.add_argument("--patch_len", type=int, default=25); p.add_argument("--n_layers", type=int, default=3); p.add_argument("--d_model", type=int, default=640)
p.add_argument("--target_window", type=int, default=640); p.add_argument("--inter_kernel", type=int, default=2); p.add_argument("--n_heads_inter", type=int, default=4)
p.add_argument("--n_rd", type=int, default=4); p.add_argument("--dropout", type=float, default=0.2); p.add_argument("--head_dropout", type=float, default=0.1)
p.add_argument("--rfuse", default="both"); p.add_argument("--dr", type=int, default=128); p.add_argument("--rk", type=int, default=4); p.add_argument("--res_layers", type=int, default=2)
p.add_argument("--cons_set", default="cons_site", help="cons_site (released): 21 pool channels + the 3 outputs of the final site module (any / catalytic / binding, z-scored logits) + flag | cons: 21 pool channels + flag (earlier model)"); p.add_argument("--no_ec_prior", action="store_true"); p.add_argument("--smoke", action="store_true", help="tiny run (300 train sequences, 2 epochs)")
a = p.parse_args(); a.loss = ("lds" if a.task == "topt" else "rmse") if a.loss == "auto" else a.loss; a.ec_prior = not a.no_ec_prior; a.save_pred = True; a.save_model = True; a.exclude_list = ""
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); out = a.out; os.makedirs(out, exist_ok=True); a.name = os.path.basename(out.rstrip("/"))

# ------------------------------------------------------------------ data
CACHE = FE.ensure_opt(a.work, a.pools, a.workers, a.download_pools)
if a.cons_set == "cons_site": FE.ensure_opt_site(a.work, a.pools, a.workers, a.download_pools)
df = pd.read_csv(f"{DS}/{a.task}/{a.task}.csv"); idx = pd.read_csv(CACHE["index"]).set_index("seq_id")
df["off"] = df.seq_id.map(idx.offset); df["ntok"] = df.seq_id.map(idx.ntok)
t0 = time.time()
Fm = np.load(CACHE["esm"], mmap_mode="r"); FE = torch.empty(Fm.shape, dtype=torch.float16, device=dev)
for s in range(0, Fm.shape[0], 1_000_000): FE[s:s + 1_000_000] = torch.from_numpy(np.ascontiguousarray(Fm[s:s + 1_000_000])).to(dev)
CT, cnames = None, []
if a.fusion != "none" or a.rfuse != "none":
    meta = json.load(open(f"{DATA}/cons_meta.json" if a.cons_set == "cons" else f"{a.work}/cons_site_meta.json")); cn = meta["channels"]
    sel = list(range(len(cn))) if a.cons_channels == "all" else [cn.index(c) for c in a.cons_channels.split(",")] + [len(cn) - 1]   # flag channel is always last
    CPATH = CACHE["cons"] if a.cons_set == "cons" else f"{a.work}/opt_conservation_site_tracks.npy"
    if not os.path.exists(CPATH): sys.exit(f"{CPATH} not found: the cons_site channels (site-module logits) build it with: prepare_features.py optframes (CPU) then prepare_features.py optsite (GPU)")
    Cm = np.load(CPATH, mmap_mode="r"); CT = torch.from_numpy(np.ascontiguousarray(Cm[:, sel])).to(dev); cnames = [cn[i] for i in sel]
print(f"loaded features {tuple(FE.shape)} cons {None if CT is None else tuple(CT.shape)} in {time.time()-t0:.0f}s", flush=True)
cdim = 0 if CT is None else CT.shape[1]
AR = torch.arange(1000, device=dev)
def gather(rows):
    off = torch.tensor(df.off.values[rows], device=dev); nt = torch.tensor(df.ntok.values[rows], device=dev)
    pos = (off[:, None] + AR[None, :]).clamp(max=FE.shape[0] - 1); m = (AR[None, :] < nt[:, None])
    x = FE[pos] * m[..., None]; c = None if CT is None else CT[pos] * m[..., None]
    vt = (AR[None, :] >= 1) & (AR[None, :] <= (nt - 2).clamp(max=998)[:, None])                  # residue tokens (BOS at 0)
    return x, c, vt
spl = {s: np.where(df.split.values == s)[0] for s in ("train", "val", "test")}
if a.exclude_list:                                         # optional: drop listed enzymes (e.g. the pair val/test sets) from TRAINING only
    ex = set(open(a.exclude_list).read().split()); keep = ~df.accession.isin(ex).values[spl["train"]]
    print(f"excluding {int((~keep).sum())} of {len(keep)} training enzymes listed in {a.exclude_list}", flush=True); spl["train"] = spl["train"][keep]
if a.smoke: spl["train"] = spl["train"][:300]; spl["val"] = spl["val"][:200]; spl["test"] = spl["test"][:200]; a.epochs = 2
y_all = torch.tensor(df.label.values, dtype=torch.float32, device=dev)
print({k: len(v) for k, v in spl.items()}, flush=True)

# PatchET weighted-RMSE ranges (temperature); other tasks default to plain RMSE
ytr = df.label.values[spl["train"]]
if a.task == "topt":
    RANGES = [(None, 25), (25, 50), (50, 80), (80, None)]
    def rng_mask(y, lo, hi): return (y < hi) if lo is None else ((y >= lo) if hi is None else ((y >= lo) & (y < hi)))
    w = np.array([len(ytr) / max(1, rng_mask(ytr, lo, hi).sum()) for lo, hi in RANGES]); w = w / w.sum()
    def wvec(y):
        out_ = torch.zeros_like(y)
        for (lo, hi), wi in zip(RANGES, w): out_[rng_mask(y, lo, hi)] = float(wi)
        return out_
else:
    wvec = lambda y: torch.ones_like(y)
if a.task == "topt":                                    # softened inverse-frequency weights (sqrt), normalised to mean 1 over the training set
    ws = np.sqrt(len(ytr) / np.array([max(1, rng_mask(ytr, lo, hi).sum()) for lo, hi in RANGES])); ws = ws / np.sum(ws * np.array([rng_mask(ytr, lo, hi).mean() for lo, hi in RANGES]))
    def wvec_soft(y):
        out_ = torch.zeros_like(y)
        for (lo, hi), wi in zip(RANGES, ws): out_[rng_mask(y, lo, hi)] = float(wi)
        return out_
# label-distribution smoothing (LDS) weights: inverse square-root of the kernel-smoothed label density of the training set, mean 1 over the training labels
from scipy.ndimage import gaussian_filter1d
_BW = 2.0 if a.task == "topt" else 0.25; _lo = float(np.floor(ytr.min() / _BW) * _BW); _nb = int(np.ceil((ytr.max() - _lo) / _BW)) + 1
_h = np.bincount(np.clip(((ytr - _lo) / _BW).astype(int), 0, _nb - 1), minlength=_nb).astype(float); _dens = gaussian_filter1d(_h, 2.0, mode="constant") + 1e-3; _wb = 1 / np.sqrt(_dens)
_wb = np.minimum(_wb / (_wb[np.clip(((ytr - _lo) / _BW).astype(int), 0, _nb - 1)].mean()), 8.0); _WTAB = torch.tensor(_wb, dtype=torch.float32, device=dev)
def wlds(y): return _WTAB[torch.clamp(((y - _lo) / _BW).long(), 0, _nb - 1)]
BIN_EDGES = [-1e9, 25, 37, 50, 65, 80, 1e9] if a.task == "topt" else [-1e9, 5, 6, 7, 8, 9, 1e9]
def bin_table(y, p):
    out = {}
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        m = (y >= lo) & (y < hi)
        if m.sum() >= 5: out[f"[{max(lo, y.min()):.4g},{min(hi, y.max() + 1e-9):.4g})"] = dict(n=int(m.sum()), rmse=float(np.sqrt(((y[m] - p[m]) ** 2).mean())), bias=float((p[m] - y[m]).mean()))
    return out
def balrmse(y, p): t = bin_table(np.asarray(y), np.asarray(p)); return float(np.mean([v["rmse"] for v in t.values()]))
def loss_fn(pred, y):
    if a.loss == "lds": return torch.sqrt(torch.mean(wlds(y) * (pred - y) ** 2))
    if a.loss == "soft": return torch.sqrt(torch.mean(wvec_soft(y) * (pred - y) ** 2))
    if a.loss == "rmse": return torch.sqrt(F.mse_loss(pred, y))
    if a.loss == "huber": return F.huber_loss(pred, y, delta=5.0 if a.task == "topt" else 0.5)
    return torch.sqrt(torch.mean(wvec(y) * (pred - y) ** 2))
# EC prior features (train-only statistics, leave-one-out for train rows)
ECF = None
if a.ec_prior:
    ec = df.ec.astype(str).values; trm = np.zeros(len(df), bool); trm[spl["train"]] = True
    s_ = pd.Series(df.label.values[trm]).groupby(ec[trm]).agg(["sum", "count"]); gm = df.label.values[trm].mean()
    f = np.zeros((len(df), 3), np.float32)
    for i in range(len(df)):
        if ec[i] in s_.index:
            su, n = s_.loc[ec[i]]
            if trm[i]: su -= df.label.values[i]; n -= 1
            if n > 0: f[i] = [(su / n - gm) / ytr.std(), np.log1p(n), 1.0]; continue
        f[i] = [0.0, 0.0, 0.0]
    ECF = torch.tensor(f, device=dev)

# ------------------------------------------------------------------ model
net = NetR(a, cdim, float(ytr.mean())).to(dev); nparam = sum(p.numel() for p in net.parameters() if p.requires_grad); print("trainable params (M):", round(nparam / 1e6, 2), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
steps = a.epochs * int(np.ceil(len(spl["train"]) / a.bs))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1) if a.sched == "cosine" else None

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(R2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), Pearson=float(pearsonr(y, p)[0]), Spearman=float(spearmanr(y, p)[0]),
                MAE=float(np.abs(y - p).mean()), RMSE=float(np.sqrt(((y - p) ** 2).mean())), n=int(len(y)))
@torch.no_grad()
def predict(rows):
    net.eval(); ps = []
    for s in range(0, len(rows), 256):
        r = rows[s:s + 256]; x, c, vt = gather(r)
        with torch.autocast("cuda", dtype=torch.bfloat16): ps.append(net(x, c, vt, None if ECF is None else ECF[r]).float())
    return torch.cat(ps).cpu().numpy()

# ------------------------------------------------------------------ train
hist = []; best = (1e9, None, -1); bad = 0; t0 = time.time()
for ep in range(a.epochs):
    net.train(); perm = np.random.permutation(spl["train"]); tl = 0.0; nb = 0
    for s in range(0, len(perm), a.bs):
        r = perm[s:s + a.bs]
        if len(r) < 2: continue
        x, c, vt = gather(r)
        with torch.autocast("cuda", dtype=torch.bfloat16): pred = net(x, c, vt, None if ECF is None else ECF[r])
        loss = loss_fn(pred.float(), y_all[r]); opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if sched: sched.step()
        tl += float(loss); nb += 1
    pv = predict(spl["val"]); yv = df.label.values[spl["val"]]; mv = metrics(yv, pv)
    wl = float(loss_fn(torch.tensor(pv, device=dev), torch.tensor(yv, dtype=torch.float32, device=dev)))
    mv["balRMSE"] = balrmse(yv, pv); crit = mv["RMSE"] if a.select == "val_rmse" else (mv["balRMSE"] if a.select == "val_balrmse" else wl)
    hist.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), val_wloss=wl, **{"val_" + k: v for k, v in mv.items()}))
    print(f"ep {ep+1:2d} train {tl/max(nb,1):.3f} | val RMSE {mv['RMSE']:.3f} MAE {mv['MAE']:.3f} r {mv['Pearson']:.3f} rho {mv['Spearman']:.3f} balRMSE {mv['balRMSE']:.3f} wloss {wl:.3f} | {time.time()-t0:.0f}s", flush=True)
    if crit < best[0] - 1e-6: best = (crit, copy.deepcopy(net.state_dict()), ep + 1); bad = 0
    else:
        bad += 1
        if bad >= a.patience: break
net.load_state_dict(best[1])
res = dict(config=vars(a), best_epoch=best[2], n_params_M=round(nparam / 1e6, 2), cons_channels=cnames, history=hist, seconds=round(time.time() - t0))
for sp in ("val", "test"):
    pr = predict(spl[sp]); d = df.iloc[spl[sp]]; res[sp] = metrics(d.label.values, pr); res[sp]["balRMSE"] = balrmse(d.label.values, pr); res[sp + "_by_bin"] = bin_table(d.label.values, pr)
    res[sp + "_by_ec_class"] = {c: metrics(d.label.values[m], pr[m]) for c in sorted(set(d.ec.astype(str).str[0])) for m in [(d.ec.astype(str).str[0] == c).values] if m.sum() > 20}
    if a.save_pred or sp == "test": pd.DataFrame(dict(accession=d.accession.values, seq_id=d.seq_id.values, y=d.label.values, pred=pr)).to_csv(f"{out}/pred_{sp}.csv", index=False)
trd = df.iloc[spl["train"]]; gg = trd.groupby(trd.ec.astype(str)).label.agg(["sum", "count"]); ecp = dict(gm=float(trd.label.mean()), gsd=float(trd.label.std()), ec={k: [float(r["sum"]), int(r["count"])] for k, r in gg.iterrows()})
sn = None
if a.cons_set == "cons_site": mt = json.load(open(f"{a.work}/cons_site_meta.json")); sn = dict(mean=mt["site_logit_mean"], std=mt["site_logit_std"])
torch.save(dict(state=best[1], config=vars(a), cons_channels=cnames, cdim=cdim, arch="R", ec_prior=ecp, site_norm=sn), f"{out}/model.pt")
json.dump(res, open(f"{out}/result.json", "w"), indent=1)
print("BEST epoch", best[2], "| val", {k: round(v, 3) for k, v in res["val"].items()}, "\n       test", {k: round(v, 3) for k, v in res["test"].items()}, flush=True)
