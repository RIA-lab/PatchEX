#!/usr/bin/env python3
"""ATTRIBUTION TRAINING: train the attribution module (pair model, additive per-residue readout) on the pair dataset, on top of the FROZEN opt encoder.

Recipe of the released models: close pairs (identity >= 0.6) x3 per epoch and 4x loss weight, logistic ranking loss, token dropout 0.15, feature noise 0.3, lr of the new layers x0.3, EMA 0.99 of the weights,
label-leak mode in 25 % of the examples (the reference optimum is an optional input; the released inference never uses it), selection on the validation composite
(EC-macro delta sign + symmetric delta Spearman + member RMSE).  Test is evaluated once at the selected epoch.
Inputs : datasets/pairs/* (raw).  Conservation tracks and conserved-site channels (EC-pool search + site module), pair alignments (MMseqs2) and the frozen opt encoder features (--opt checkpoint, default <weights>/opt/<task>_s43.pt)
         are extracted into --work on the first run (skipped when cached).
Output : <out>/model.pt (release format: state, cfg, const), result.json, pred_{val,test}.csv
usage  : python scripts/train_attribution.py --task topt --seed 42 --out runs/attribution_topt_s42"""
import argparse, os, sys, json, time, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex import attribution as ATT
from patchex.paths import DATASETS as DS, WEIGHTS
from patchex.train import features as FE
NP, T = ATT.NP, ATT.T
p = argparse.ArgumentParser(); p.add_argument("--task", default="topt"); p.add_argument("--out", required=True); p.add_argument("--work", default="work"); p.add_argument("--opt", default="", help="opt checkpoint (frozen encoder); default <weights>/opt/<task>_s43.pt"); p.add_argument("--pools", default=None); p.add_argument("--download_pools", action="store_true"); p.add_argument("--workers", type=int, default=None); p.add_argument("--seed", type=int, default=42)
p.add_argument("--epochs", type=int, default=30); p.add_argument("--patience", type=int, default=6); p.add_argument("--bs", type=int, default=32); p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--w_abs", type=float, default=0.3); p.add_argument("--w_delta", type=float, default=1.0); p.add_argument("--w_rank", type=float, default=1.0); p.add_argument("--w_anch", type=float, default=0.5); p.add_argument("--w_mix", type=float, default=1.0)
p.add_argument("--w_close", type=float, default=4.0); p.add_argument("--close_os", type=int, default=3); p.add_argument("--rank_t", type=float, default=3.0); p.add_argument("--p_leak", type=float, default=0.25)
p.add_argument("--lr_layers", type=float, default=0.3); p.add_argument("--ema", type=float, default=0.99); p.add_argument("--rmse_w", type=float, default=0.5); p.add_argument("--ec_min_n", type=int, default=12)
p.add_argument("--smoke", action="store_true", help="tiny run (200 pairs per split, 2 epochs)"); p.add_argument("--eval_ckpt", default="", help="evaluate a trained checkpoint (e.g. weights/attribution/topt_1.pt) on val / test instead of training")
for k, v in ATT.DEFAULT_CFG.items():
    if k in ("dp", "drr", "heads", "rheads", "n_cross", "dropout", "sigma", "tok_drop", "feat_noise"): p.add_argument("--" + k, type=type(v), default=v)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); os.makedirs(a.out, exist_ok=True)
# ------------------------------------------------------------------ data
ENC = FE.ensure_pairs(a.task, a.work, a.opt or f"{WEIGHTS}/opt/{a.task}_s43.pt", a.pools, a.workers, a.download_pools); PW = f"{a.work}/pairs"
E = pd.read_csv(f"{DS}/pairs/enzymes.csv"); row_of = {x: i for i, x in enumerate(E.accession)}; Pt = pd.read_csv(f"{DS}/pairs/pairs_{a.task}.csv"); Pt["ia"] = Pt.acc_a.map(row_of); Pt["ib"] = Pt.acc_b.map(row_of)
if a.smoke: Pt = pd.concat([Pt[Pt.pair_split == s].head(200) for s in ("train", "val", "test")]); a.epochs = 2
Pt = Pt.reset_index(drop=True); Z = np.load(ENC, allow_pickle=True); assert list(Z["acc"]) == list(E.accession), "encoder cache does not match datasets/pairs/enzymes.csv"
HT = torch.from_numpy(Z["H"]).to(dev); RT = torch.from_numpy(Z["R"]).to(dev); S1P = torch.from_numpy(Z["s1"]).to(dev); DR = RT.shape[2]
pi = pd.read_csv(f"{PW}/pairs_index.csv").set_index("seq_id"); off = E.seq_id.map(pi.offset).astype(int).values; nt = E.seq_id.map(pi.ntok).astype(int).values; CPm = np.load(f"{PW}/pairs_conservation_tracks.npy", mmap_mode="r")
CONS = np.zeros((len(E), T, CPm.shape[1]), np.float16)
for i_, (o_, n_) in enumerate(zip(off, nt)): CONS[i_, :min(n_, T)] = CPm[o_:o_ + min(n_, T)]
CONS = torch.from_numpy(CONS).to(dev); CC = CONS.shape[2]; nres_all = torch.tensor(E.length.clip(upper=998).values, device=dev); AR = torch.arange(T, device=dev)
ap = pd.read_csv(f"{PW}/anchor_pairs.csv"); arow = {(x, y): i for i, (x, y) in enumerate(zip(ap.acc_a, ap.acc_b))}; Pt["arow"] = [arow[(x, y)] for x, y in zip(Pt.acc_a, Pt.acc_b)]
rm = np.load(f"{PW}/resmap.npz"); RMAB, RMBA, IDA, IDB = [torch.from_numpy(rm[k]).to(dev) for k in ("map_ab", "map_ba", "ident_a", "ident_b")]; Pt["has_aln"] = (rm["map_ab"] >= 0).sum(1)[Pt.arow.values] > 0
split_rows = {s: np.where(Pt.pair_split.values == s)[0] for s in ("train", "val", "test")}; ya_all = torch.tensor(Pt.y_a.values, dtype=torch.float32, device=dev); yb_all = torch.tensor(Pt.y_b.values, dtype=torch.float32, device=dev)
tr_y = np.concatenate([Pt.y_a.values[split_rows["train"]], Pt.y_b.values[split_rows["train"]]]); MU, SD = float(tr_y.mean()), float(tr_y.std()); print({k: len(v) for k, v in split_rows.items()}, f"label mean {MU:.2f} sd {SD:.2f}", flush=True)
# EC prior from the pair-TRAIN labels (identical for both members, constant per EC; ECs with < ec_min_n labelled train enzymes get none)
tp = Pt[Pt.pair_split == "train"]; elab = {}
for ac, y_, e_ in list(zip(tp.acc_a, tp.y_a, tp.ec)) + list(zip(tp.acc_b, tp.y_b, tp.ec)): elab[(ac, e_)] = y_
df_ = pd.DataFrame([(e_, y_) for (ac, e_), y_ in elab.items()], columns=["ec", "y"]); gg = df_.groupby("ec").y.agg(["sum", "count"]); gm, gs = float(df_.y.mean()), float(df_.y.std())
ECPRIOR = dict(gm=gm, gs=gs, min_n=a.ec_min_n, ec={k: [float(r["sum"]), int(r["count"])] for k, r in gg.iterrows()})
def ecp(ec):
    if ec not in ECPRIOR["ec"]: return [0.0, 0.0, 0.0]
    su, n = ECPRIOR["ec"][ec]; return [0.0, 0.0, 0.0] if n < a.ec_min_n else [(su / n - gm) / gs, float(np.log1p(n)), 1.0]
ECP = torch.tensor(np.array([ecp(e) for e in Pt.ec], np.float32), device=dev)
# ------------------------------------------------------------------ model
cfg = {k: getattr(a, k) for k in ("dp", "drr", "heads", "rheads", "n_cross", "dropout", "sigma", "tok_drop", "feat_noise")}; cfg.update(DR=DR, CC=CC, fstd_h=float(HT[::7].float().std()), fstd_r=float(RT[::7, ::5].float().std()))
net = ATT.PairNet(cfg, dict(MU=MU, SD=SD)).to(dev); new = [p_ for n_, p_ in net.named_parameters() if n_.split(".")[0] in ("hin", "rin", "rpos", "cr_in", "cp_in", "layers")]; ids = {id(p_) for p_ in new}; head = [p_ for p_ in net.parameters() if id(p_) not in ids]
opt = torch.optim.AdamW([dict(params=new, lr=a.lr * a.lr_layers), dict(params=head, lr=a.lr)], weight_decay=a.wd); ema_net = copy.deepcopy(net).eval() if a.ema > 0 else None
print("parameters (M): %.2f" % (sum(p_.numel() for p_ in net.parameters()) / 1e6), flush=True)
def batch(rows, swap, rev):
    sw = torch.tensor(swap, device=dev); r = torch.tensor(rows, device=dev); ia = torch.tensor(Pt.ia.values[rows], device=dev); ib = torch.tensor(Pt.ib.values[rows], device=dev); iA = torch.where(sw, ib, ia); iB = torch.where(sw, ia, ib)
    yA = torch.where(sw, yb_all[r], ya_all[r]); yB = torch.where(sw, ya_all[r], yb_all[r]); ar = torch.tensor(Pt.arow.values[rows], device=dev); s_ = sw[:, None]
    mab = torch.where(s_, RMBA[ar], RMAB[ar]); mba = torch.where(s_, RMAB[ar], RMBA[ar]); ia_ = torch.where(s_, IDB[ar], IDA[ar]); ib_ = torch.where(s_, IDA[ar], IDB[ar]); revt = torch.tensor(rev, dtype=torch.float32, device=dev)
    bt = ATT.build_batch(HT[iA], HT[iB], RT[iA], RT[iB], CONS[iA], CONS[iB], nres_all[iA], nres_all[iB], mab, mba, ia_, ib_, ECP[r], revt, yB * revt)
    idn = torch.tensor(np.nan_to_num(Pt.identity.values[rows], nan=0.0), dtype=torch.float32, device=dev); wt = 1 + (a.w_close - 1) * (idn >= 0.6).float(); bt["wt"] = wt / wt.mean(); return bt, yA, yB
def run(bt, model=None):
    with torch.autocast(dev.type, dtype=torch.bfloat16): return (model or net)(bt)
def losses(o, yA, yB, rev, wt):
    z = lambda t: t / SD; hid = 1 - rev; d = yA - yB; yA_used = torch.where(rev > 0, o["predAr"].float(), o["predA"].float())
    l_abs = 0.5 * (z(yA_used - yA) ** 2).mean() + 0.5 * (hid * z(o["predB"].float() - yB) ** 2).sum() / hid.sum().clamp(min=1)
    l_delta = (wt * z(o["delta"].float() - d) ** 2).mean(); l_rank = (wt * F.softplus(-a.rank_t * torch.sign(d) * z(o["delta"].float())) / a.rank_t).mean()
    n_r = rev.sum().clamp(min=1); l_anch = (rev * wt * z(o["anchA"].float() - yA) ** 2).sum() / n_r; l_mix = (rev * wt * z(o["mixA"].float() - yA) ** 2).sum() / n_r
    return a.w_abs * l_abs + a.w_delta * l_delta + a.w_rank * l_rank + (a.w_anch * l_anch + a.w_mix * l_mix if rev.sum() > 0 else 0.0)
# ------------------------------------------------------------------ evaluation (no-leak path, both orderings)
def M(y, p_):
    y, p_ = np.asarray(y, float), np.asarray(p_, float); return dict(RMSE=float(np.sqrt(((y - p_) ** 2).mean())), MAE=float(np.abs(y - p_).mean()), Pearson=float(pearsonr(y, p_)[0]) if np.std(p_) > 0 else 0.0, Spearman=float(spearmanr(y, p_)[0]) if np.std(p_) > 0 else 0.0, n=int(len(y)))
def SM(dt, dh):                                                                  # symmetric delta metrics (both orderings of truth and prediction)
    m = M(np.r_[dt, -dt], np.r_[dh, -dh]); m["sign_acc"] = float((np.sign(dh) == np.sign(dt)).mean()); return m
def sym(dt, dh): return float((np.sign(dh) == np.sign(dt)).mean()), (float(np.corrcoef(rankdata(np.r_[dt, -dt]), rankdata(np.r_[dh, -dh]))[0, 1]) if np.std(dh) > 0 else 0.0)
def ec_macro(ec, dt, dh, min_n=5):
    sg, sp_ = [], []
    for e in np.unique(ec):
        k = ec == e
        if k.sum() >= min_n: s_, p_ = sym(dt[k], dh[k]); sg.append(s_); sp_.append(p_)
    return dict(sign_acc=float(np.mean(sg)) if sg else float("nan"), Spearman=float(np.mean(sp_)) if sp_ else float("nan"), n_ecs=len(sg))
@torch.no_grad()
def predict(split, model=None):
    mdl = model or net; mdl.eval(); rows = split_rows[split]; out = {k: [] for k in ("p1a", "p1b", "d1", "p2a", "p2b", "d2", "s1a", "s1b")}
    for s in range(0, len(rows), 48):
        r = rows[s:s + 48]; z0 = np.zeros(len(r), bool); o1 = np.ones(len(r), bool); b, _, _ = batch(r, z0, z0); o = run(b, mdl); out["p1a"].append(o["predA"].float()); out["p1b"].append(o["predB"].float()); out["d1"].append(o["delta"].float())
        out["s1a"].append(S1P[torch.tensor(Pt.ia.values[r], device=dev)].float()); out["s1b"].append(S1P[torch.tensor(Pt.ib.values[r], device=dev)].float()); b, _, _ = batch(r, o1, z0); o = run(b, mdl); out["p2b"].append(o["predA"].float()); out["p2a"].append(o["predB"].float()); out["d2"].append(o["delta"].float())
    res = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}; ya, yb = Pt.y_a.values[rows], Pt.y_b.values[rows]; pa = (res["p1a"] + res["p2a"]) / 2; pb = (res["p1b"] + res["p2b"]) / 2; dh = (res["d1"] - res["d2"]) / 2
    safe = Pt.eval_safe.values[rows].astype(bool) if "eval_safe" in Pt else np.zeros(len(rows), bool); ec = Pt.ec.values[rows]
    def met(k):
        yy = np.r_[ya[k], yb[k]]; dt = ya[k] - yb[k]; return dict(n_pairs=int(k.sum()), members=M(yy, np.r_[pa[k], pb[k]]), opt_members=M(yy, np.r_[res["s1a"][k], res["s1b"][k]]), delta=SM(dt, dh[k]), opt_implied_delta=SM(dt, (res["s1a"] - res["s1b"])[k]), ec_macro=ec_macro(ec[k], dt, dh[k]))
    m = met(np.ones(len(rows), bool))
    if safe.sum() > 30: m["eval_safe"] = met(safe)
    return m, dict(rows=rows, pa=pa, pb=pb, dh=dh, s1a=res["s1a"], s1b=res["s1b"])
def crit_of(m):
    em = m["ec_macro"]; sg = em["sign_acc"] if np.isfinite(em["sign_acc"]) else m["delta"]["sign_acc"]; sp_ = em["Spearman"] if np.isfinite(em["Spearman"]) else m["delta"]["Spearman"]
    return 0.5 * (1 - sg) + 0.5 * (1 - sp_) + a.rmse_w * m["members"]["RMSE"] / SD
# ------------------------------------------------------------------ evaluate a trained checkpoint
if a.eval_ckpt:
    ck = torch.load(a.eval_ckpt, map_location="cpu", weights_only=False); net = ATT.PairNet(ck["cfg"], ck["const"]).to(dev); net.load_state_dict(ck["state"]); net.eval(); res = {}
    for sp_ in ("val", "test"):
        m, d = predict(sp_); res[sp_] = m; print(f"{sp_.upper()} [{m['n_pairs']} pairs] members RMSE {m['members']['RMSE']:.3f} | delta sign {m['delta']['sign_acc']:.3f} symSpearman {m['delta']['Spearman']:.3f} | opt implied sign {m['opt_implied_delta']['sign_acc']:.3f} symSpearman {m['opt_implied_delta']['Spearman']:.3f}", flush=True)
        if "eval_safe" in m: e = m["eval_safe"]; print(f"      eval_safe [{e['n_pairs']}] members RMSE {e['members']['RMSE']:.3f} delta sign {e['delta']['sign_acc']:.3f} symSpearman {e['delta']['Spearman']:.3f}", flush=True)
    json.dump(res, open(f"{a.out}/eval_result.json", "w"), indent=1, default=float); sys.exit(0)
# ------------------------------------------------------------------ train
hist = []; best = (1e9, None, -1); bad = 0; t0 = time.time(); tr = split_rows["train"]; close = tr[np.nan_to_num(Pt.identity.values[tr], nan=0.0) >= 0.6]
print("train pairs %d, close (identity>=0.6): %d (x%d per epoch)" % (len(tr), len(close), a.close_os), flush=True)
for ep in range(a.epochs):
    perm = np.random.permutation(np.concatenate([tr] + [close] * (a.close_os - 1)) if a.close_os > 1 else tr); tl = 0.0; nb = 0; net.train()
    for s in range(0, len(perm), a.bs):
        r = perm[s:s + a.bs]
        if len(r) < 4: continue
        swap = np.random.rand(len(r)) < 0.5; rev = np.random.rand(len(r)) < a.p_leak; b, yA, yB = batch(r, swap, rev); o = run(b); loss = losses(o, yA, yB, b["rev"], b["wt"])
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += float(loss); nb += 1
        if ema_net is not None:
            with torch.no_grad():
                for pe, pn in zip(ema_net.parameters(), net.parameters()): pe.mul_(a.ema).add_(pn.detach(), alpha=1 - a.ema)
    mv, _ = predict("val", ema_net); crit = crit_of(mv); hist.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), crit=crit, val=mv)); net.train()
    print(f"ep {ep+1:2d} loss {tl/max(nb,1):.3f} crit {crit:.4f} | val members RMSE {mv['members']['RMSE']:.3f} | delta sign {mv['delta']['sign_acc']:.3f} symrho {mv['delta']['Spearman']:.3f} ECmacro {mv['ec_macro']['sign_acc']:.3f}/{mv['ec_macro']['Spearman']:.3f} | {time.time()-t0:.0f}s", flush=True)
    if crit < best[0] - 1e-6: best = (crit, copy.deepcopy((ema_net or net).state_dict()), ep + 1); bad = 0
    else:
        bad += 1
        if bad >= a.patience: break
net.load_state_dict(best[1]); net.eval(); res = dict(config=vars(a), best_epoch=best[2], history=hist, seconds=round(time.time() - t0))
for sp_ in ("val", "test"):
    m, d = predict(sp_); res[sp_] = m; cols = [c for c in ("pair_id", "ec", "y_a", "y_b", "delta", "identity", "eval_safe") if c in Pt.columns]
    Pt.iloc[d["rows"]][cols].assign(p_a=d["pa"], p_b=d["pb"], dhat=d["dh"], s1_a=d["s1a"], s1_b=d["s1b"]).to_csv(f"{a.out}/pred_{sp_}.csv", index=False)
    print(f"{sp_.upper()} members RMSE {m['members']['RMSE']:.3f} | delta sign {m['delta']['sign_acc']:.3f} symSpearman {m['delta']['Spearman']:.3f} | opt implied sign {m['opt_implied_delta']['sign_acc']:.3f} symSpearman {m['opt_implied_delta']['Spearman']:.3f}", flush=True)
torch.save(dict(state=best[1], cfg=cfg, const=dict(MU=MU, SD=SD, ec_prior=ECPRIOR)), f"{a.out}/model.pt"); json.dump(res, open(f"{a.out}/result.json", "w"), indent=1, default=float); print("BEST epoch", best[2])
