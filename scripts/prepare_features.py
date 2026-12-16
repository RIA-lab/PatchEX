#!/usr/bin/env python3
"""Extract the features the trainers use from the raw datasets.  The trainers do this automatically (and skip every step whose cache file is already in --work), so this script is only needed to run the
extraction separately, e.g. as sbatch jobs: the conservation step is CPU-heavy (one MMseqs2 search per EC), the ESM / encoder steps need a GPU.

  prepare_features.py opt                          Topt / pHopt: token layout, ESM-2 tokens, 22 conservation tracks                  -> work/opt_*
  prepare_features.py optframes                    CPU: pool feature frames of the Topt / pHopt sequences (input of the site module)  -> work/opt_pool_frames.npy
  prepare_features.py optsite                      GPU: FINAL site module on every sequence -> 3 extra opt input channels (cons_site)  -> work/opt_conservation_site_tracks.npy, work/cons_site_meta.json
  prepare_features.py site [--no_pool]             site prediction dataset: residue ESM-2 features, labels, pool feature table       -> work/site/
  prepare_features.py pairsframes                  CPU: pool feature frames of the pair-dataset enzymes                              -> work/pairs/pairs_pool_frames.npy
  prepare_features.py pairssite                    GPU: site module on the pair enzymes (needs optsite first)                         -> work/pairs/pairs_conservation_site_tracks.npy
  prepare_features.py pairs --task T [--opt CKPT]  pair dataset: conservation tracks, pair alignments, frozen opt encoder           -> work/pairs/, work/enc_T.npz
  prepare_features.py conservation --kind opt|pairs|site [--shard i/n | --merge]   only the pool step, shardable over an sbatch array

--pools DIR : EC pools (<EC>.fasta; default datasets/ec_pools, $PATCHEX_EC_POOLS or ../ec_pools).  --download_pools fetches missing ones from UniProt (datasets/download_ec_pool.py).  ECs without a pool give zero tracks.
--workers N : processes for the per-EC searches (default: all cores, max 16).   Everything is written to --work (default work/); cached results from datasets/README.md can be copied there."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex.train import features as FE
from patchex.paths import WEIGHTS
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("what", choices=["opt", "optframes", "optsite", "pairsframes", "pairssite", "site", "pairs", "conservation"]); p.add_argument("--work", default="work"); p.add_argument("--task", default="topt")
    p.add_argument("--opt", default="", help="opt checkpoint for the pair encoder (default: <weights>/opt/<task>_s43.pt)"); p.add_argument("--pools", default=None); p.add_argument("--download_pools", action="store_true"); p.add_argument("--workers", type=int, default=None)
    p.add_argument("--no_pool", action="store_true", help="site: ESM features only"); p.add_argument("--kind", default=None, help="conservation: opt | pairs | site"); p.add_argument("--shard", default="0/1"); p.add_argument("--merge", action="store_true")
    a = p.parse_args(); kw = dict(pools=a.pools, workers=a.workers, download=a.download_pools)
    if a.what == "opt": FE.ensure_opt(a.work, **kw)
    elif a.what == "optframes":
        os.makedirs(a.work, exist_ok=True)
        if not FE.have(f"{a.work}/opt_index.csv"): FE.make_index(FE.opt_table(), f"{a.work}/opt_index.csv")
        FE.build_conservation("optframes", a.work, a.pools, a.workers, download=a.download_pools)
    elif a.what == "optsite": FE.build_opt_site_tracks(a.work)
    elif a.what == "pairsframes":
        os.makedirs(f"{a.work}/pairs", exist_ok=True); import pandas as pd
        if not FE.have(f"{a.work}/pairs/pairs_index.csv"): FE.make_index(pd.read_csv(f"{FE.D}/pairs/enzymes.csv", usecols=["seq_id", "ec", "sequence"]), f"{a.work}/pairs/pairs_index.csv")
        FE.build_conservation("pairsframes", a.work, a.pools, a.workers, download=a.download_pools)
    elif a.what == "pairssite": FE.build_pairs_site_tracks(a.work)
    elif a.what == "site": FE.ensure_site(a.work, pool_features=not a.no_pool, **kw)
    elif a.what == "pairs": FE.ensure_pairs(a.task, a.work, a.opt or f"{WEIGHTS}/opt/{a.task}_s43.pt", **kw)
    else:
        if not a.kind: p.error("conservation needs --kind opt|pairs|site")
        import pandas as pd; os.makedirs(a.work, exist_ok=True)
        if a.kind == "opt" and not FE.have(f"{a.work}/opt_index.csv"): FE.make_index(FE.opt_table(), f"{a.work}/opt_index.csv")
        if a.kind == "pairs":
            os.makedirs(f"{a.work}/pairs", exist_ok=True)
            if not FE.have(f"{a.work}/pairs/pairs_index.csv"): FE.make_index(pd.read_csv(f"{FE.D}/pairs/enzymes.csv", usecols=["seq_id", "ec", "sequence"]), f"{a.work}/pairs/pairs_index.csv")
        os.makedirs(f"{a.work}/site", exist_ok=True)
        if a.merge: FE.merge_parts(a.kind, a.work)
        else: i, n = map(int, a.shard.split("/")); FE.build_conservation(a.kind, a.work, a.pools, a.workers, download=a.download_pools, shard=(i, n))
if __name__ == "__main__": main()
