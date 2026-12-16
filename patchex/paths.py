"""Locations of the weights / data (override with PATCHEX_HOME, PATCHEX_WEIGHTS, PATCHEX_EC_POOLS, MMSEQS, ESM_PATH).

Weights (too large for git, distributed separately as `patchex_weights/`): $PATCHEX_WEIGHTS, else <repo>/weights, else <repo>/../patchex_weights.
EC pools (14 GB, downloaded with datasets/download_ec_pool.py): $PATCHEX_EC_POOLS, else <repo>/datasets/ec_pools, else <repo>/../ec_pools."""
import os, shutil
ROOT = os.environ.get("PATCHEX_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = os.path.join(ROOT, "datasets")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")     # small constants of the models (conservation channel standardisation, neutral model)
def _first(env, *cands):
    if os.environ.get(env): return os.environ[env]
    for c in cands:
        if os.path.isdir(c): return c
    return cands[0]
WEIGHTS = _first("PATCHEX_WEIGHTS", os.path.join(ROOT, "weights"), os.path.join(os.path.dirname(ROOT), "patchex_weights"))
EC_POOLS = _first("PATCHEX_EC_POOLS", os.path.join(DATASETS, "ec_pools"), os.path.join(os.path.dirname(ROOT), "ec_pools"))
ESM_NAME = "facebook/esm2_t30_150M_UR50D"           # frozen backbone of every module (downloaded by transformers on first use, or set ESM_PATH to a local snapshot)
def esm_path():
    return os.environ.get("ESM_PATH", ESM_NAME)
def mmseqs():
    p = os.environ.get("MMSEQS") or shutil.which("mmseqs")
    if not p: raise RuntimeError("MMseqs2 not found: install it (conda install -c bioconda mmseqs2) or set MMSEQS=/path/to/mmseqs")
    return p
