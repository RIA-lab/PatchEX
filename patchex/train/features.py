"""Feature extraction for training, from the raw datasets.  Every `ensure_*` function skips a step whose cache file already exists in `work/`, so the trainers can call them unconditionally.

work/
  opt_index.csv, opt_esm.npy, opt_conservation_tracks.npy        Topt / pHopt sequences: ESM-2 tokens (BOS..EOS, <= 1000) and the 22 conservation channels per token
  site/ds.pkl, site/feats.npy, site/pool_raw.npy, site/pool_meta.pkl      site dataset: labels, residue ESM-2 features, 60 pool features per residue (+ standardisation)
  pairs/pairs_index.csv, pairs/pairs_conservation_tracks.npy              pair-dataset enzymes: conservation tracks
  pairs/anchor_pairs.csv, pairs/resmap.npz                                residue alignment of every pair (MMseqs2 all-vs-all within the EC)
  enc_<task>.npz (+ .src)                                                  frozen opt encoder features of the pair enzymes (recomputed when the opt checkpoint changes)

Conservation needs the EC pools (`pools` = directory of <EC>.fasta; `download=True` fetches missing ones from UniProt with datasets/download_ec_pool.py).  A sequence whose EC has no pool gets zero tracks with the
'pool present' flag off (as in training).  Cost: one MMseqs2 search per EC (about 3,400 ECs), parallel over ECs (`workers`); sharded runs (`shard=(i, n)`, then `merge_parts`) are supported for clusters.
Cached copies of these files can be placed in `work/` to skip the extraction (see datasets/README.md)."""
import os, sys, time, glob, shutil, tempfile, hashlib, importlib.util, multiprocessing as mp
import numpy as np, pandas as pd
from ..paths import DATASETS as D, EC_POOLS
def log(*a): print("[features]", *a, flush=True)
def have(p): return os.path.exists(p) and os.path.getsize(p) > 0
def _atomic_npy(path, shape, dtype, fill):
    X = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=dtype, shape=shape); X[:] = fill; return X
def _commit(X, path): X.flush(); del X; os.replace(path + ".tmp", path)

# ------------------------------------------------------------------ sequence tables and layouts
def opt_table():
    return pd.concat([pd.read_csv(f"{D}/{x}/{x}.csv", usecols=["seq_id", "ec", "sequence"]) for x in ("topt", "phopt")]).drop_duplicates("seq_id").reset_index(drop=True)
def make_index(t, path):
    """token layout: sequence i occupies rows offset .. offset+ntok of the token arrays (BOS, residues, EOS; <= 1000 tokens)."""
    ntok = np.minimum(t.sequence.str.len().values + 2, 1000).astype(np.int64); off = np.concatenate([[0], np.cumsum(ntok)[:-1]]); idx = pd.DataFrame(dict(seq_id=t.seq_id, length=t.sequence.str.len(), offset=off, ntok=ntok))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); idx.to_csv(path, index=False); return idx
def read_index(path, table):
    idx = pd.read_csv(path).set_index("seq_id"); t = table[table.seq_id.isin(idx.index)].copy(); t["offset"] = t.seq_id.map(idx.offset).astype(int); t["ntok"] = t.seq_id.map(idx.ntok).astype(int); return t, int(idx.ntok.sum())
def site_table():
    E = pd.read_csv(f"{D}/site/enzymes.csv"); E = E[E.labeled].copy(); E["order"] = E.split.map({"train": 0, "val": 1, "test": 2}); return E.sort_values(["order", "accession"]).reset_index(drop=True)

# ------------------------------------------------------------------ EC pools
def _downloader():
    s = importlib.util.spec_from_file_location("download_ec_pool", f"{D}/download_ec_pool.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def ensure_pools(ecs, pools, download):
    """-> set of ECs that have a non-empty pool file in `pools` (missing ones are downloaded when `download`)."""
    ecs = sorted({str(e) for e in ecs if isinstance(e, str) or (e == e and e is not None)}); missing = [e for e in ecs if not have(f"{pools}/{e}.fasta")]
    if missing and download:
        dl = _downloader(); os.makedirs(pools, exist_ok=True); log(f"downloading {len(missing)} missing EC pools into {pools}")
        for e in missing:
            try: exp, _ = dl.expected_count(e); st, n, note = ("empty", 0, "") if exp == 0 else dl.fetch(e, f"{pools}/{e}.fasta", exp, 0.3); log(f"  {e}: {st} {n}")
            except Exception as ex: log(f"  {e}: failed ({type(ex).__name__}: {ex})")
        missing = [e for e in ecs if not have(f"{pools}/{e}.fasta")]
    if missing: log(f"WARNING: {len(missing)} of {len(ecs)} ECs have no pool in {pools} (their sequences get zero conservation inputs); use --download_pools to fetch them")
    return {e for e in ecs if e not in set(missing)}

# ------------------------------------------------------------------ conservation (pool search -> tracks / pool features)
def _job(a):
    ec, items, fasta, kind, threads = a; from ..conservation import pool as CP; tmp = tempfile.mkdtemp(prefix="pxfeat_"); out = []; pool = None
    try:
        pool = CP.Pool(fasta, cache_dir=tmp, threads=threads); hits = pool.search({k: s for k, s, _, _ in items})
        for k, s, o, nt in items:
            frame, nh = CP.feature_frame(s, hits[k])
            if frame is None: continue
            if kind == "site": df = CP.pool_frame(frame); cols = [c for c in df.columns if c not in ("pos", "aa")]; out.append((o, df[cols].values.astype(np.float16), cols))
            elif kind in ("optframes", "pairsframes"): df = CP.pool_frame(frame); cols = [c for c in df.columns if c not in ("pos", "aa")]; out.append((o + 1, df[cols].values.astype(np.float16)[:nt - 2], cols))
            else: out.append((o + 1, CP.track(frame, len(s))[:nt - 2], None))
    finally: shutil.rmtree(tmp, ignore_errors=True)
    return ec, out
def _items(kind, work):
    if kind in ("opt", "optframes"): t = opt_table(); t, N = read_index(f"{work}/opt_index.csv", t); return [(r.seq_id, str(r.ec), r.sequence, r.offset, r.ntok) for r in t.itertuples()], N, (22 if kind == "opt" else 60), (f"{work}/opt_conservation_tracks.npy" if kind == "opt" else f"{work}/opt_pool_frames.npy")
    if kind in ("pairs", "pairsframes"): t = pd.read_csv(f"{D}/pairs/enzymes.csv", usecols=["seq_id", "ec", "sequence"]); t, N = read_index(f"{work}/pairs/pairs_index.csv", t); return [(r.seq_id, str(r.ec), r.sequence, r.offset, r.ntok) for r in t.itertuples()], N, (22 if kind == "pairs" else 60), (f"{work}/pairs/pairs_conservation_tracks.npy" if kind == "pairs" else f"{work}/pairs/pairs_pool_frames.npy")
    E = site_table(); L = E.length.values; off = np.concatenate([[0], np.cumsum(L)[:-1]]); return [(r.accession, str(r.ec_pool) if isinstance(r.ec_pool, str) else "", r.sequence, int(o), int(r.length)) for r, o in zip(E.itertuples(), off)], int(L.sum()), 60, f"{work}/site/pool_raw.npy"
def merge_parts(kind, work):
    """combine the shard files work/parts/<kind>_part<i>of<n>.npz of a sharded run into the final array (returns False if shards are missing)."""
    its, N, C, path = _items(kind, work); fs = sorted(glob.glob(f"{work}/parts/{kind}_part*of*.npz"))
    if not fs: return False
    n = int(fs[0].rsplit("of", 1)[1].split(".")[0])
    if len(fs) != n: log(f"{kind}: {len(fs)} of {n} shards present, not merging"); return False
    X = _atomic_npy(path, (N, C), np.float16, np.nan if kind in ("site", "optframes", "pairsframes") else 0); cols = None
    for f in fs:
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k == "__cols__": cols = list(z[k]); continue
            o = int(k.split("|")[0]); X[o:o + len(z[k])] = z[k]
    os.makedirs(os.path.dirname(path), exist_ok=True); _commit(X, path); log(f"merged {len(fs)} shards ->", path)
    if kind == "site" and cols: _site_meta(work, cols)
    return True
def build_conservation(kind, work, pools=None, workers=None, threads=1, download=False, shard=(0, 1)):
    """kind: opt | pairs | site | optframes | pairsframes.  Skips when the final array exists."""
    its, N, C, path = _items(kind, work); pools = pools or EC_POOLS
    if have(path): log(kind, "conservation cached:", path); return path
    if shard[1] == 1 and merge_parts(kind, work): return path
    byec = {}
    for it in its:
        if it[1]: byec.setdefault(it[1], []).append((it[0], it[2], it[3], it[4]))
    ok = ensure_pools(byec, pools, download and shard[1] == 1); ecs = sorted((e for e in byec if e in ok), key=lambda e: -len(byec[e]))[shard[0]::shard[1]]
    log(f"{kind}: {sum(len(byec[e]) for e in ecs)} sequences in {len(ecs)} ECs ({len(byec) - len(ok)} ECs without pool)"); workers = workers or min(os.cpu_count() or 1, 16); jobs = [(e, byec[e], f"{pools}/{e}.fasta", kind, threads) for e in ecs]
    X = _atomic_npy(path, (N, C), np.float16, np.nan if kind in ("site", "optframes", "pairsframes") else 0) if shard[1] == 1 else None; part = {}; cols = None; t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(min(workers, max(len(jobs), 1))) as P:
        for ec, out in P.imap_unordered(_job, jobs):
            for o, arr, c in out:
                if X is not None: X[o:o + len(arr)] = arr
                else: part[f"{o}|{len(part)}"] = arr
                cols = cols or c
            n += 1
            if n % 50 == 0 or n == len(jobs): log(f"  {n}/{len(jobs)} ECs, {time.time()-t0:.0f}s")
    if X is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True); _commit(X, path); log(kind, "conservation saved:", path)
        if kind == "site": _site_meta(work, cols)
    else:
        os.makedirs(f"{work}/parts", exist_ok=True)
        if cols: part["__cols__"] = np.array(cols)
        np.savez(f"{work}/parts/{kind}_part{shard[0]}of{shard[1]}.npz", **part); log(f"shard {shard[0]}/{shard[1]} saved; run again with --merge when all shards are done")
    return path
def _site_meta(work, cols):
    import json; from ..paths import DATA; cols = cols or json.load(open(f"{DATA}/site_pool_cols.json"))
    """flag (enzymes with a pool table) and the standardisation of the pool features (log1p of count-like columns, mean / sd over the pool residues of train enzymes)."""
    E = site_table(); L = E.length.values; off = np.concatenate([[0], np.cumsum(L)[:-1]]); raw = np.load(f"{work}/site/pool_raw.npy").astype(np.float64); ok = np.isfinite(raw[:, 0]); flag = np.array([ok[o:o + l].any() for o, l in zip(off, L)])
    for j in range(raw.shape[1]):
        v = raw[:, j]; f = v[np.isfinite(v)]
        if len(f) and f.min() >= 0 and f.max() > 50: raw[:, j] = np.log1p(np.maximum(v, 0))
    trm = ok & np.repeat(E.split.values == "train", L); pd.to_pickle(dict(cols=list(cols), flag=flag, mu=np.nanmean(raw[trm], 0), sd=np.nanstd(raw[trm], 0) + 1e-6, accessions=E.accession.tolist()), f"{work}/site/pool_meta.pkl")

# ------------------------------------------------------------------ ESM-2 features
def ensure_opt_esm(work):
    from .. import esm as ESM
    path = f"{work}/opt_esm.npy"
    if have(path): log("opt ESM tokens cached:", path); return path
    idx = pd.read_csv(f"{work}/opt_index.csv"); seqs = dict(zip(*opt_table()[["seq_id", "sequence"]].values.T)); X = _atomic_npy(path, (int(idx.ntok.sum()), 640), np.float16, 0); t0 = time.time(); B = 64
    for s in range(0, len(idx), B):
        r = idx.iloc[s:s + B]; tok = ESM.opt_tokens([seqs[i] for i in r.seq_id])
        for o, nt, f in zip(r.offset, r.ntok, tok): assert len(f) == nt; X[o:o + nt] = f
        if (s // B) % 20 == 0: log(f"  ESM tokens {s}/{len(idx)} {time.time()-t0:.0f}s")
    _commit(X, path); log("saved", path); return path
def ensure_site_esm(work):
    from .. import esm as ESM
    E = site_table(); L = E.length.values; off = np.concatenate([[0], np.cumsum(L)[:-1]]); N = int(L.sum()); out = f"{work}/site"; os.makedirs(out, exist_ok=True); seqs = E.sequence.tolist()
    if not have(f"{out}/feats.npy"):
        X = _atomic_npy(f"{out}/feats.npy", (N, 640), np.float16, 0); t0 = time.time(); B = 32
        for s in range(0, len(E), B):
            for k, f in enumerate(ESM.residue_features(seqs[s:s + B])): X[off[s + k]:off[s + k] + len(f)] = f
            if (s // B) % 25 == 0: log(f"  site ESM features {s}/{len(E)} {time.time()-t0:.0f}s")
        _commit(X, f"{out}/feats.npy")
    else: log("site ESM features cached")
    if not have(f"{out}/ds.pkl"):
        S = pd.read_csv(f"{D}/site/sites.csv", usecols=["accession", "pos", "residue", "role"]); idx = dict(zip(E.accession, range(len(E)))); Y = np.zeros((N, 3), np.uint8); bad = 0
        for ac, p, r, ro in zip(S.accession, S.pos, S.residue, S.role):
            i = idx.get(ac)
            if i is None: continue
            if not (1 <= p <= L[i]) or seqs[i][p - 1] != r: bad += 1; continue
            j = off[i] + p - 1; Y[j, 0] = 1
            if ro == "catalytic": Y[j, 1] = 1
            elif ro == "binding": Y[j, 2] = 1
        AAI = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}; aa = np.concatenate([[AAI.get(c, 20) for c in s_] for s_ in seqs]).astype(np.int8)
        meta = E[["accession", "split", "split_key", "length", "has_pool_signal", "remote30_vs_train", "n_curated_sites", "n_pool_hits"]].copy(); meta["off"] = off; pd.to_pickle(dict(meta=meta, Y=Y, aa=aa), f"{out}/ds.pkl")
        log("site dataset:", len(E), "enzymes,", N, "residues; positives any/cat/bind", Y.sum(0).tolist(), "; rejected rows", bad)

# ------------------------------------------------------------------ pair alignments
def _align_ec(a):
    ec, members, pairs, mm, tmp_root = a; tmp = tempfile.mkdtemp(prefix="pxal_", dir=tmp_root); log_ = open(f"{tmp}/log", "w"); import subprocess
    def sh(c):
        if subprocess.run(c, shell=True, stdout=log_, stderr=subprocess.STDOUT).returncode: raise RuntimeError("mmseqs failed: " + c)
    try:
        with open(f"{tmp}/s.fa", "w") as f:
            for k, s in members.items(): f.write(f">{k}\n{s}\n")
        sh(f"{mm} createdb {tmp}/s.fa {tmp}/db -v 1"); sh(f"{mm} search {tmp}/db {tmp}/db {tmp}/res {tmp}/t -s 7.5 -e 1e-3 --max-seqs 10000 -a --threads 1 -v 1")
        sh(f"{mm} convertalis {tmp}/db {tmp}/db {tmp}/res {tmp}/res.m8 --format-output query,target,qstart,tstart,bits,qaln,taln -v 1"); best = {}
        for l in open(f"{tmp}/res.m8"):
            q, t, qs, ts, bits, qa, ta = l.rstrip("\n").split("\t")
            if q != t and float(bits) > best.get((q, t), (-1,))[0]: best[(q, t)] = (float(bits), int(qs), int(ts), qa, ta)
        out = []
        for k, a_, b_ in pairs:
            r = best.get((a_, b_)); flip = False
            if r is None: r = best.get((b_, a_)); flip = r is not None
            if r is None: continue
            _, qs, ts, qa, ta = r; i, j = qs - 1, ts - 1; mab = np.full(1000, -1, np.int16); mba = np.full(1000, -1, np.int16); ia = np.zeros(1000, np.uint8); ib = np.zeros(1000, np.uint8)
            for x, y in zip(qa, ta):
                if x != "-" and y != "-" and i < 1000 and j < 1000:
                    ra, rb = (j, i) if flip else (i, j); mab[ra] = rb; mba[rb] = ra
                    if x == y: ia[ra] = 1; ib[rb] = 1
                if x != "-": i += 1
                if y != "-": j += 1
            out.append((k, mab, mba, ia, ib))
        return ec, out
    finally: shutil.rmtree(tmp, ignore_errors=True)
def ensure_pair_alignments(work, workers=None):
    from ..paths import mmseqs
    od = f"{work}/pairs"; os.makedirs(od, exist_ok=True)
    if have(f"{od}/resmap.npz") and have(f"{od}/anchor_pairs.csv"): log("pair alignments cached"); return
    P = pd.concat([pd.read_csv(f"{D}/pairs/pairs_{t}.csv", usecols=["acc_a", "acc_b", "ec"]) for t in ("topt", "phopt")]).drop_duplicates(["acc_a", "acc_b"]).reset_index(drop=True); E = pd.read_csv(f"{D}/pairs/enzymes.csv", usecols=["accession", "sequence"]); seq = dict(zip(E.accession, E.sequence))
    n = len(P); MAB = np.full((n, 1000), -1, np.int16); MBA = np.full((n, 1000), -1, np.int16); IA = np.zeros((n, 1000), np.uint8); IB = np.zeros((n, 1000), np.uint8); jobs = []
    for ec, g in P.groupby("ec"):
        accs = sorted(set(g.acc_a) | set(g.acc_b)); jobs.append((ec, {a: seq[a] for a in accs}, list(zip(g.index, g.acc_a, g.acc_b)), mmseqs(), None))
    jobs.sort(key=lambda j: -len(j[1])); workers = workers or min(os.cpu_count() or 1, 16); log(f"aligning {n} pairs in {len(jobs)} ECs"); t0 = time.time(); has = 0
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for i, (ec, out) in enumerate(pool.imap_unordered(_align_ec, jobs)):
            for k, a_, b_, c_, d_ in out: MAB[k], MBA[k], IA[k], IB[k] = a_, b_, c_, d_; has += 1
            if i % 100 == 0: log(f"  {i}/{len(jobs)} ECs {time.time()-t0:.0f}s")
    P[["acc_a", "acc_b"]].to_csv(f"{od}/anchor_pairs.csv", index=False); np.savez_compressed(f"{od}/resmap.npz", map_ab=MAB, map_ba=MBA, ident_a=IA, ident_b=IB); log(f"{has}/{n} pairs aligned")

# ------------------------------------------------------------------ frozen opt encoder over the pair enzymes
def ensure_encoder(task, work, opt_ckpt, pools=None, workers=None, download=False):
    import torch
    from .. import esm as ESM, opt as OPT
    path = f"{work}/enc_{task}.npz"; st = os.stat(opt_ckpt); sig = f"{os.path.abspath(opt_ckpt)}|{st.st_size}|{int(st.st_mtime)}"
    if have(path):
        if os.path.exists(path + ".src") and open(path + ".src").read() != sig: log("encoder cache was made with another opt checkpoint: recomputing")
        else: log("encoder features cached:", path); return path
    log("encoding the pair enzymes with", opt_ckpt); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net, ck = OPT.load_r(opt_ckpt, dev); net.eval(); cdim = ck["cdim"]
    E = pd.read_csv(f"{D}/pairs/enzymes.csv"); idx = pd.read_csv(f"{work}/pairs/pairs_index.csv").set_index("seq_id"); off = E.seq_id.map(idx.offset).astype(int).values; nt = E.seq_id.map(idx.ntok).astype(int).values; CT = np.load(f"{work}/pairs/pairs_conservation_tracks.npy" if cdim == 22 else ensure_pairs_site(work, pools, workers, download), mmap_mode="r"); assert CT.shape[1] == cdim, (CT.shape, cdim)
    s1 = pd.read_csv(f"{D}/{task}/{task}.csv"); s1 = s1[s1.split == "train"]; lab = dict(zip(s1.accession, s1.label)); g = s1.groupby(s1.ec.astype(str)).label.agg(["sum", "count"]); gm = s1.label.mean(); gsd = s1.label.std()
    def ecf(acc, ec):                                              # EC prior of the opt model; leave-one-out for enzymes of its training set
        su, n = (g.loc[ec, "sum"], g.loc[ec, "count"]) if ec in g.index else (0.0, 0)
        if acc in lab and n > 0: su -= lab[acc]; n -= 1
        return [0.0, 0.0, 0.0] if n <= 0 else [(su / n - gm) / gsd, float(np.log1p(n)), 1.0]
    EC = torch.tensor(np.array([ecf(x, str(e)) for x, e in zip(E.accession, E.ec)], np.float32), device=dev); AR = torch.arange(1000, device=dev); n = len(E); dr = net.dr
    H = np.zeros((n, 40, 640), np.float16); R = np.zeros((n, 1000, dr), np.float16); P1 = np.zeros(n, np.float32); B = 32; seqs = E.sequence.tolist()
    with torch.no_grad():
        for s in range(0, n, B):
            sl = slice(s, min(s + B, n)); tk = ESM.opt_tokens(seqs[sl], dev); b = len(tk); x = np.zeros((b, 1000, 640), np.float16); c = np.zeros((b, 1000, cdim), np.float16); t = np.zeros(b, np.int64)
            for i, f in enumerate(tk): assert len(f) == nt[s + i]; x[i, :len(f)] = f; t[i] = len(f); c[i, :len(f)] = CT[off[s + i]:off[s + i] + len(f)]
            t_ = torch.tensor(t, device=dev); m = AR[None, :] < t_[:, None]; xt = torch.from_numpy(x).to(dev) * m[..., None]; ct = torch.from_numpy(c).to(dev) * m[..., None]; vt = (AR[None, :] >= 1) & (AR[None, :] <= (t_ - 2).clamp(max=998)[:, None])
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                h, r = net.encode(xt, ct, vt); z = net.pool(h, r, vt, EC[sl] if hasattr(net, "ecp") else None); y = net.head_from_z(z)
            H[sl] = h.float().cpu().numpy().astype(np.float16); R[sl] = r.float().cpu().numpy().astype(np.float16); P1[sl] = y.float().cpu().numpy()
            if (s // B) % 40 == 0: log(f"  encoded {s}/{n}")
    np.savez(path, acc=E.accession.values, H=H, R=R, s1=P1); open(path + ".src", "w").write(sig); log("saved", path); return path

# ------------------------------------------------------------------ entry points used by the trainers
def ensure_opt(work, pools=None, workers=None, download=False):
    """-> dict of cache paths for train_opt.py"""
    os.makedirs(work, exist_ok=True)
    if not have(f"{work}/opt_index.csv"): make_index(opt_table(), f"{work}/opt_index.csv")
    build_conservation("opt", work, pools, workers, download=download); ensure_opt_esm(work); return dict(index=f"{work}/opt_index.csv", esm=f"{work}/opt_esm.npy", cons=f"{work}/opt_conservation_tracks.npy")
def ensure_site(work, pools=None, workers=None, download=False, pool_features=True):
    os.makedirs(f"{work}/site", exist_ok=True); ensure_site_esm(work)
    if pool_features: build_conservation("site", work, pools, workers, download=download)
    if pool_features and have(f"{work}/site/pool_raw.npy") and not have(f"{work}/site/pool_meta.pkl"): _site_meta(work, None)
    return f"{work}/site"
def ensure_pairs(task, work, opt_ckpt, pools=None, workers=None, download=False):
    os.makedirs(f"{work}/pairs", exist_ok=True)
    if not have(f"{work}/pairs/pairs_index.csv"): make_index(pd.read_csv(f"{D}/pairs/enzymes.csv", usecols=["seq_id", "ec", "sequence"]), f"{work}/pairs/pairs_index.csv")
    build_conservation("pairs", work, pools, workers, download=download); ensure_pair_alignments(work, workers); return ensure_encoder(task, work, opt_ckpt, pools, workers, download)

# ------------------------------------------------------------------ site-module channels of the opt model (final fused predictor)
def build_opt_site_tracks(work, device=None, chunk=400, limit=None, only=None):
    """GPU.  Runs the FINAL conserved-site module (fused pool + ESM predictor; ESM-only where a sequence has no pool) on every Topt / pHopt sequence and appends its three outputs (any / catalytic / binding, as z-scored logits)
    to the conservation channels -> work/opt_conservation_site_tracks.npy (25 channels: 21 pool channels, site_any, site_cat, site_bind, pool-present flag) + work/cons_site_meta.json.  Needs opt_pool_frames.npy
    (`prepare_features.py optframes`, CPU).  Resumable (probabilities are kept in opt_site_probs.npy, done mask in opt_site_probs.done.npy)."""
    import json, torch
    from .. import esm as ESM
    from ..sites.site_model import SiteModel
    from ..paths import DATA
    out = f"{work}/opt_conservation_site_tracks.npy"
    if have(out) and have(f"{work}/cons_site_meta.json"): log("opt site-module channels cached:", out); return out
    idx = pd.read_csv(f"{work}/opt_index.csv"); t = opt_table(); t = t.merge(idx, on="seq_id"); N = int(idx.ntok.sum()); cols = json.load(open(f"{DATA}/site_pool_cols.json")); ni = cols.index("nhit")
    FR = np.load(f"{work}/opt_pool_frames.npy", mmap_mode="r"); pp = f"{work}/opt_site_probs.npy"
    P = np.load(pp, mmap_mode="r+") if os.path.exists(pp) else None
    if P is None: P = np.lib.format.open_memmap(pp, mode="w+", dtype=np.float32, shape=(N, 3)); P[:] = 0
    dn = f"{work}/opt_site_probs.done.npy"; done = np.load(dn) if os.path.exists(dn) else np.zeros(len(t), bool)
    sm = SiteModel(device); AAI = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}; t0 = time.time(); k = 0
    for i, r in enumerate(t.itertuples()):
        if done[i] or (only is not None and r.seq_id not in only): continue
        n = int(r.ntok) - 2; seq = r.sequence[:n]; o = int(r.offset) + 1; fr = np.asarray(FR[o:o + n], np.float32); frame = None; nh = None
        if np.isfinite(fr[:, 0]).all() and len(fr) == len(seq):
            frame = pd.DataFrame(fr, columns=cols); frame.insert(cols.index("relpos"), "aa", np.array([AAI.get(c, 20) for c in seq], np.float32)); frame.insert(0, "pos", np.arange(1, n + 1)); nh = int(round(float(np.expm1(fr[0, ni]))))
        res = sm.predict(seq, frame, nh)
        if limit: log(f"  {r.seq_id} L={n} mode={res['mode']}")
        P[o:o + n] = np.stack([res["any"], res["cat"], res["bind"]], 1); done[i] = True; k += 1
        if k % chunk == 0: P.flush(); np.save(dn, done); log(f"  site module {int(done.sum())}/{len(t)} sequences {time.time()-t0:.0f}s")
        if limit and k >= limit: break
    P.flush(); np.save(dn, done)
    if limit: log("limit reached: test run, no final file"); return P
    cons = np.load(f"{work}/opt_conservation_tracks.npy", mmap_mode="r"); site = np.asarray(P, np.float32); res_rows = site.sum(1) > 0; lg = np.log(np.clip(site, 1e-4, 1 - 1e-4) / (1 - np.clip(site, 1e-4, 1 - 1e-4)))
    mu = lg[res_rows].mean(0); sd = lg[res_rows].std(0); z = np.where(res_rows[:, None], np.clip((lg - mu) / sd, -5, 5), 0.0); meta = json.load(open(f"{DATA}/cons_meta.json")); nc = len(meta["channels"]) - 1
    X = _atomic_npy(out, (N, nc + 3 + 1), np.float16, 0)
    for s0 in range(0, N, 500000): sl = slice(s0, min(s0 + 500000, N)); X[sl] = np.concatenate([np.asarray(cons[sl, :nc], np.float32), z[sl], np.asarray(cons[sl, nc:], np.float32)], 1).astype(np.float16)
    _commit(X, out); json.dump(dict(channels=meta["channels"][:-1] + ["site_any", "site_cat", "site_bind", "present"], site_logit_mean=mu.tolist(), site_logit_std=sd.tolist(), site_module="final fused predictor (pool + ESM; ESM-only without pool)"), open(f"{work}/cons_site_meta.json", "w"), indent=1); log("saved", out); return out


def build_pairs_site_tracks(work, device=None, chunk=400):
    """GPU.  The same final site module on every PAIR-dataset enzyme -> work/pairs/pairs_conservation_site_tracks.npy (25 channels, the input of an opt model trained with cons_site).  The logits are z-scored with the mean / sd of the
    Topt / pHopt training sequences (work/cons_site_meta.json), exactly as the opt model saw them.  Needs work/pairs/pairs_pool_frames.npy (`prepare_features.py pairsframes`, CPU) and work/cons_site_meta.json
    (`prepare_features.py optsite`)."""
    import json, torch
    from ..sites.site_model import SiteModel
    from ..paths import DATA
    out = f"{work}/pairs/pairs_conservation_site_tracks.npy"
    if have(out): log("pair-enzyme site-module channels cached:", out); return out
    idx = pd.read_csv(f"{work}/pairs/pairs_index.csv"); t = pd.read_csv(f"{D}/pairs/enzymes.csv", usecols=["seq_id", "ec", "sequence"]).merge(idx, on="seq_id"); N = int(idx.ntok.sum()); cols = json.load(open(f"{DATA}/site_pool_cols.json")); ni = cols.index("nhit")
    FR = np.load(f"{work}/pairs/pairs_pool_frames.npy", mmap_mode="r"); mt = json.load(open(f"{work}/cons_site_meta.json")); mu = np.array(mt["site_logit_mean"]); sd = np.array(mt["site_logit_std"])
    P = np.zeros((N, 3), np.float32); sm = SiteModel(device); AAI = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}; t0 = time.time(); has = 0
    for i, r in enumerate(t.itertuples()):
        n = int(r.ntok) - 2; seq = r.sequence[:n]; o = int(r.offset) + 1; fr = np.asarray(FR[o:o + n], np.float32); frame = None; nh = None
        if np.isfinite(fr[:, 0]).all() and len(fr) == len(seq):
            frame = pd.DataFrame(fr, columns=cols); frame.insert(cols.index("relpos"), "aa", np.array([AAI.get(c, 20) for c in seq], np.float32)); frame.insert(0, "pos", np.arange(1, n + 1)); nh = int(round(float(np.expm1(fr[0, ni])))); has += 1
        res = sm.predict(seq, frame, nh); P[o:o + n] = np.stack([res["any"], res["cat"], res["bind"]], 1)
        if (i + 1) % chunk == 0: log(f"  site module {i + 1}/{len(t)} sequences {time.time()-t0:.0f}s")
    log(f"{has}/{len(t)} sequences had a pool frame (the others: ESM-only site module)")
    cons = np.load(f"{work}/pairs/pairs_conservation_tracks.npy", mmap_mode="r"); res_rows = P.sum(1) > 0; lg = np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4))); z = np.where(res_rows[:, None], np.clip((lg - mu) / sd, -5, 5), 0.0)
    nc = len(json.load(open(f"{DATA}/cons_meta.json"))["channels"]) - 1; X = _atomic_npy(out, (N, nc + 3 + 1), np.float16, 0)
    for s0 in range(0, N, 500000): sl = slice(s0, min(s0 + 500000, N)); X[sl] = np.concatenate([np.asarray(cons[sl, :nc], np.float32), z[sl], np.asarray(cons[sl, nc:], np.float32)], 1).astype(np.float16)
    _commit(X, out); log("saved", out); return out

def ensure_opt_site(work, pools=None, workers=None, download=False):
    """the 25-channel input of opt training (cons_set cons_site): pool feature frames of the Topt / pHopt sequences (CPU, EC-pool search) -> conserved-site module (GPU) -> work/opt_conservation_site_tracks.npy + work/cons_site_meta.json."""
    ensure_opt(work, pools, workers, download)
    if not (have(f"{work}/opt_conservation_site_tracks.npy") and have(f"{work}/cons_site_meta.json")):
        build_conservation("optframes", work, pools, workers, download=download); build_opt_site_tracks(work)
    return f"{work}/opt_conservation_site_tracks.npy"
def ensure_pairs_site(work, pools=None, workers=None, download=False):
    """the same 25-channel input for the pair-dataset enzymes (needed to run a cons_site opt model as the frozen attribution encoder).  Uses the normalisation of work/cons_site_meta.json (made by ensure_opt_site)."""
    out = f"{work}/pairs/pairs_conservation_site_tracks.npy"
    if have(out): return out
    if not have(f"{work}/cons_site_meta.json"): sys.exit(f"{work}/cons_site_meta.json not found: run `prepare_features.py optsite` (the normalisation of the site channels comes from the opt training set)")
    os.makedirs(f"{work}/pairs", exist_ok=True)
    if not have(f"{work}/pairs/pairs_index.csv"): make_index(pd.read_csv(f"{D}/pairs/enzymes.csv", usecols=["seq_id", "ec", "sequence"]), f"{work}/pairs/pairs_index.csv")
    build_conservation("pairs", work, pools, workers, download=download); build_conservation("pairsframes", work, pools, workers, download=download); return build_pairs_site_tracks(work)
