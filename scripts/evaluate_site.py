#!/usr/bin/env python3
"""Evaluate the released conserved-site module on a split of the site dataset: per-enzyme AUROC / AP / R-precision / recall@10 % (mean over enzymes) for any / catalytic / binding sites,
for the ESM-only branch and the fused predictor (pool feature table extracted into --work).
usage: python scripts/evaluate_site.py --work work --split test [--n 100]"""
import argparse, os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex.sites.site_model import SiteModel
from patchex.train.site_prediction import per_enzyme
from patchex.train import features as FE
from patchex.paths import DATASETS as DS
p = argparse.ArgumentParser(); p.add_argument("--work", default="work"); p.add_argument("--split", default="test"); p.add_argument("--n", type=int, default=0); p.add_argument("--weights", default=None); a = p.parse_args()
FE.ensure_site(a.work, pool_features=True)
d = pd.read_pickle(f"{a.work}/site/ds.pkl"); meta, Y, aa = d["meta"], d["Y"], d["aa"]; L = meta.length.values; off = meta.off.values; X = np.load(f"{a.work}/site/feats.npy", mmap_mode="r")
raw = np.load(f"{a.work}/site/pool_raw.npy"); pm = pd.read_pickle(f"{a.work}/site/pool_meta.pkl"); E = pd.read_csv(f"{DS}/site/enzymes.csv").set_index("accession"); sm = SiteModel()
if a.weights: sm = SiteModel(ckpt_dir=a.weights)
ids = np.where(meta.split.values == a.split)[0]; ids = ids[:a.n] if a.n else ids; S_esm = np.zeros((len(Y), 3), np.float32); S_fus = np.zeros((len(Y), 3), np.float32)
for k, i in enumerate(ids):
    o, l = off[i], L[i]; seq = E.loc[meta.accession.iloc[i], "sequence"]; F = np.asarray(X[o:o + l], np.float32); frame = None
    if pm["flag"][i]:
        frame = pd.DataFrame(raw[o:o + l].astype(np.float32), columns=pm["cols"]); frame.insert(list(pm["cols"]).index("relpos"), "aa", aa[o:o + l].astype(np.float32)); frame.insert(0, "pos", np.arange(1, l + 1))
    out = sm.predict(seq, frame, int(E.loc[meta.accession.iloc[i], "n_pool_hits"]), feats=F); S_esm[o:o + l] = out["esm"]; S_fus[o:o + l] = np.stack([out["any"], out["cat"], out["bind"]], 1)
    if k % 100 == 0: print(k, len(ids), flush=True)
for name, S in (("ESM-only", S_esm), ("fused (PatchEX)", S_fus)):
    r = per_enzyme(meta, Y, S, idx=ids).groupby("target")[["auroc", "ap", "rprec", "rec10"]].mean().round(4); print(f"\n{name}, {a.split} ({len(ids)} enzymes)\n", r.to_string())
