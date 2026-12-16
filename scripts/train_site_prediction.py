#!/usr/bin/env python3
"""SITE PREDICTION TRAINING: train the conserved-site module (weights/sites layout) on the site dataset (functional-site annotations; no property labels).

  stage esm     ESM-only heads: MLP and CNN x 5 seeds (early stopping on validation AP) + 5-fold out-of-fold scores on train   -> <out>/{mlp,cnn}_s*.pt
  stage fused   early-fusion heads over [ESM-2 ; pool channels ; pool flag] (FMLP, FCNN x 5 seeds) + OOF scores                  -> <out>/{fmlp,fcnn}_s*.pt
  stage stack   pool-only and pool+ESM gradient-boosting stackers (config / rounds chosen on validation)                          -> <out>/stack_*.pkl
  stage fuse    late-fusion weights per target and pool-depth bin (validation only)                                              -> <out>/fused_meta.json, DEFAULT.json
Raw inputs: datasets/site/*.  ESM-2 residue features, labels and the pool feature table (EC-pool search) are extracted into --work on the first run (skipped when cached; see patchex/train/features.py).  The stages run in this order (scores are cached in <work>/site/scores).  Validation selects everything; test is never used here
(evaluate with scripts/evaluate_site.py).   usage: python scripts/train_site_prediction.py --stage all --out weights_new/sites [--smoke]"""
import argparse, os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex.train import site_prediction as ST
from patchex.paths import DATASETS, DATA
from patchex.train import features as FE
CFG = dict(mlp=dict(arch="mlp", d=512, drop=0.3, posw=5, lr=1e-3, wd=1e-2, epochs=25, budget=24000, ctxfeat=True),
           cnn=dict(arch="cnn", d=512, layers=3, drop=0.5, posw=5, lr=3e-4, wd=0.1, k=5, epochs=30, budget=24000),
           fmlp=dict(arch="mlp", d=512, layers=3, drop=0.4, lr=5e-4, wd=1e-2, posw=5, epochs=35, pdrop=0.25, fdrop=0.1, pdim=64, budget=24000, ctxfeat=True),
           fcnn=dict(arch="cnn", d=512, layers=3, drop=0.5, lr=3e-4, wd=0.1, k=5, posw=5, epochs=30, pdrop=0.25, fdrop=0.1, pdim=64, budget=24000, ctxfeat=True))
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--stage", default="all", choices=["esm", "fused", "stack", "fuse", "all"]); p.add_argument("--work", default="work"); p.add_argument("--out", required=True)
    p.add_argument("--pools", default=None); p.add_argument("--download_pools", action="store_true"); p.add_argument("--workers", type=int, default=None); p.add_argument("--smoke", action="store_true", help="tiny run: 60 enzymes per split, 1 seed, 2 epochs"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True); sc = f"{a.work}/site/scores"; os.makedirs(sc, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    ns = 1 if a.smoke else 5; FE.ensure_site(a.work, a.pools, a.workers, a.download_pools, pool_features=True)
    if a.smoke:
        for c in CFG.values(): c["epochs"] = 2
    stages = ["esm", "fused", "stack", "fuse"] if a.stage == "all" else [a.stage]
    if "esm" in stages:
        D = ST.SiteData(a.work, dev, pool=False, smoke=a.smoke)
        for tag in ("mlp", "cnn"):
            vt, O = ST.fit_ensemble(D, CFG[tag], tag, a.out, n_seeds=ns, oof=True); np.save(f"{sc}/{tag}_valtest.npy", vt); np.save(f"{sc}/{tag}_oof.npy", O)
        json.dump(dict(tags=["mlp", "cnn"]), open(f"{a.out}/DEFAULT.json", "w")); del D; torch.cuda.empty_cache()
    if "fused" in stages:
        D = ST.SiteData(a.work, dev, pool=True, smoke=a.smoke)
        for tag in ("fmlp", "fcnn"):
            vt, O = ST.fit_ensemble(D, CFG[tag], tag, a.out, n_seeds=ns, oof=True); np.save(f"{sc}/{tag}_valtest.npy", vt); np.save(f"{sc}/{tag}_oof.npy", O)
        del D; torch.cuda.empty_cache()
    if "stack" in stages or "fuse" in stages:
        D = ST.SiteData(a.work, dev, pool=True, smoke=a.smoke); sp = np.repeat(D.split, D.L); trn = (sp == "train")[:, None]
        comb = lambda vt, oof: np.where(trn, oof, vt); L = lambda n: (np.load(f"{sc}/{n}_valtest.npy"), np.load(f"{sc}/{n}_oof.npy"))
        esm = comb((L("mlp")[0] + L("cnn")[0]) / 2, (L("mlp")[1] + L("cnn")[1]) / 2)
    if "stack" in stages:
        info, df, pcols, ecols = ST.fit_stackers(D, esm, a.out); json.dump(info, open(f"{sc}/stack_info.json", "w"), indent=1)
        for kind in ("pool", "poolesm"): np.save(f"{sc}/stack_{kind}.npy", ST.oof_stacker_scores(D, df, pcols, ecols, info, kind))
        json.dump(dict(pcols=pcols, ecols=ecols), open(f"{sc}/stack_cols.json", "w"))
    if "fuse" in stages:
        cols = json.load(open(f"{sc}/stack_cols.json")); pm = pd.read_pickle(f"{a.work}/site/pool_meta.pkl"); raw = np.load(f"{a.work}/site/pool_raw.npy").astype(np.float64); l1p = []
        for j, c in enumerate(pm["cols"]):
            v = raw[:, j]; f = v[np.isfinite(v)]
            if len(f) and f.min() >= 0 and f.max() > 50: l1p.append(c)
        SRC = dict(esm=esm, pool=np.load(f"{sc}/stack_pool.npy"), nnf=comb((L("fmlp")[0] + L("fcnn")[0]) / 2, (L("fmlp")[1] + L("fcnn")[1]) / 2), stk=np.load(f"{sc}/stack_poolesm.npy"))
        hits = pd.read_csv(f"{DATASETS}/site/enzymes.csv", usecols=["accession", "n_pool_hits"]).set_index("accession").n_pool_hits.reindex(D.meta.accession).values
        WTS = ST.fusion_weights(D, SRC, hits); json.dump(dict(pool_cols_raw=cols["pcols"], nn_cols=list(pm["cols"]), log1p=l1p, mu=np.asarray(pm["mu"]).tolist(), sd=np.asarray(pm["sd"]).tolist(), ecols=cols["ecols"], weights=WTS), open(f"{a.out}/fused_meta.json", "w"))
    print("done ->", a.out)
if __name__ == "__main__": main()
