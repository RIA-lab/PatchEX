"""EC-pool search and conservation features (CPU; MMseqs2).

Same procedure as the models were trained with: pool -> MMseqs2 linclust at 90 % identity (cluster sizes kept) -> `mmseqs search -s 7.5 -e 1e-3 -a` of the query against the cluster
representatives -> query-anchored alignment matrix (<= 300 hits per identity bin) -> features.feature_frame over the hits with >= 50 % query coverage
  * `track()`       the 21 standardised opt pool channels (+ 'pool present' flag) = (L, 22)  -> optimum predictor / pair model
  * `pool_frame()`  the 60-column feature table of the site module                                     -> conserved-site predictor
  * `Hits.as_aln()` the alignment object of the damage-warning module
A hit that is >= 99.9 % identical over >= 90 % of the query is the query itself and is dropped (so a sequence taken from the pool is not compared with itself)."""
import os, json, hashlib, shutil, subprocess, tempfile
import numpy as np, pandas as pd
from ..paths import DATA, mmseqs
from . import conslib as cl, features as FT
AA = cl.AA
LUT = np.full(256, 21, np.uint8)
for i, a_ in enumerate(AA): LUT[ord(a_)] = i
LUT[ord("-")] = 20
BINS = [0, 30, 40, 50, 60, 70, 80, 90, 101]; CAP = 300
_CM = json.load(open(f"{DATA}/cons_meta.json"))
CONS_CH = _CM["channels"][:-1]                       # 21 pool channels (+ 'present' flag as the 22nd)
CONS_MEAN = np.array(_CM["mean"], np.float32); CONS_STD = np.array(_CM["std"], np.float32)
N_CONS = len(CONS_CH) + 1
def _sh(cmd, log):
    r = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n(see the log in the working directory)")
def read_fasta(path):
    d = {}; k = None
    for l in open(path):
        l = l.rstrip()
        if l.startswith(">"): k = l[1:].split()[0]; d[k] = []
        elif k is not None: d[k].append(l.strip())
    return {k: "".join(v) for k, v in d.items()}
def acc_of(h): return h.split("|")[1] if "|" in h else h.split()[0]

class Hits:
    """query-anchored pool alignment: M (n, L) uint8 [0-19 residue, 20 gap, 21 not aligned], meta (n, 6) [identity %, query coverage, bits, e-value, cluster size, aligned length], aux (n, 8), acc (n,)."""
    def __init__(s, seq, M, meta, aux, acc, pool_size=None, n_raw=0):
        s.seq, s.M, s.meta, s.aux, s.acc, s.pool_size, s.n_raw = seq, M, meta, aux, np.asarray(acc), pool_size, n_raw; s.pool_fasta = None
    def __len__(s): return len(s.M)
    def as_aln(s):
        from ..warning import warnlib as wl
        a = wl.Aln(s.seq, s.M, s.meta, s.aux, s.acc, pool_size=s.pool_size); a.pool_fasta = s.pool_fasta; return a

class Pool:
    """An EC pool (FASTA).  The 90 %-identity cluster database is built once and cached (cache_dir, default ~/.cache/patchex)."""
    def __init__(self, fasta, cache_dir=None, threads=8):
        self.fasta = os.path.abspath(fasta); self.threads = threads; self.mm = mmseqs()
        st = os.stat(self.fasta); key = hashlib.md5(f"{self.fasta}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
        self.cache = os.path.join(cache_dir or os.environ.get("PATCHEX_CACHE", os.path.expanduser("~/.cache/patchex")), "pools"); self.d = f"{self.cache}/{os.path.basename(self.fasta).rsplit('.', 1)[0]}_{key}"
        self._prepare()
        self.csize = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(f"{self.d}/csize.tsv")}; self.size = int(sum(self.csize.values()))
        self.n_reps = len(self.csize)
    def _prepare(self):
        d = self.d
        if os.path.exists(f"{d}/rep.dbtype") and os.path.exists(f"{d}/csize.tsv"): return
        os.makedirs(d, exist_ok=True); log = open(f"{d}/log", "w"); t = f"{d}/tmp"; MM = self.mm
        _sh(f"{MM} createdb {self.fasta} {d}/pool --dbtype 1 -v 1", log)
        _sh(f"{MM} linclust {d}/pool {d}/clu {t} --min-seq-id 0.9 -c 0.8 --cov-mode 0 --threads {self.threads} -v 1", log)
        _sh(f"{MM} createsubdb {d}/clu {d}/pool {d}/rep -v 1", log); _sh(f"{MM} createtsv {d}/pool {d}/pool {d}/clu {d}/clu.tsv -v 1", log)
        cs = {}
        for l in open(f"{d}/clu.tsv"): r = l.split("\t")[0]; cs[r] = cs.get(r, 0) + 1
        with open(f"{d}/csize.tsv", "w") as f:
            for k, v in cs.items(): f.write(f"{k}\t{v}\n")
        os.remove(f"{d}/clu.tsv"); shutil.rmtree(t, ignore_errors=True)
    def search(self, queries, drop_identity=99.9):
        """queries: dict key -> sequence.  -> dict key -> Hits (self hits dropped)."""
        tmp = tempfile.mkdtemp(prefix="pxq_"); log = open(f"{tmp}/log", "w"); MM = self.mm
        try:
            with open(f"{tmp}/q.fa", "w") as f:
                for k, s in queries.items(): f.write(f">{k}\n{s}\n")
            _sh(f"{MM} createdb {tmp}/q.fa {tmp}/qdb -v 1", log)
            _sh(f"{MM} search {tmp}/qdb {self.d}/rep {tmp}/res {tmp}/t -s 7.5 -e 1e-3 --max-seqs 10000 -a --threads {self.threads} -v 1", log)
            _sh(f"{MM} convertalis {tmp}/qdb {self.d}/rep {tmp}/res {tmp}/res.m8 --format-output query,target,qstart,qend,tstart,tend,bits,evalue,qaln,taln,tlen -v 1", log)
            by = {k: [] for k in queries}
            for l in open(f"{tmp}/res.m8"):
                qa, t, qs, qe, ts, te, bits, ev, qaln, taln, tlen = l.rstrip("\n").split("\t")
                by[qa].append((acc_of(t), int(qs), qaln, taln, float(bits), float(ev), self.csize.get(t, 1), int(qe), int(ts), int(te), int(tlen)))
            out = {k: _hits(queries[k], by[k], self.size, drop_identity) for k in queries}
            for h in out.values(): h.pool_fasta = self.fasta
            return out
        finally: shutil.rmtree(tmp, ignore_errors=True)

def _hits(seq, hs, pool_size, drop_identity):
    L = len(seq); n = len(hs); M = np.full((n, L), 21, np.uint8); meta = np.zeros((n, 6), np.float32); aux = np.zeros((n, 8), np.float32); acc = []
    for i, (ta, qs, qaln, taln, bits, ev, cs, qe, ts, te, tl) in enumerate(hs):
        qa_ = np.frombuffer(qaln.encode(), np.uint8); ta_ = LUT[np.frombuffer(taln.encode(), np.uint8)]; keep = qa_ != 45
        row = ta_[keep]; M[i, qs - 1:qs - 1 + len(row)] = row[:max(L - (qs - 1), 0)]; qres = LUT[qa_[keep]]; both = (row < 20) & (qres < 20); nb = max(int(both.sum()), 1)
        meta[i] = (100 * float((row[both] == qres[both]).sum()) / nb, nb / L, bits, ev, cs, len(row)); acc.append(ta)
        g = qa_ == 45; mi = mp = tot = 0
        if g.any():
            dd = np.diff(np.concatenate([[0], g.astype(np.int8), [0]])); st = np.where(dd == 1)[0]; en = np.where(dd == -1)[0]; nong = np.cumsum(~g)
            for s_, e_ in zip(st, en):
                ln = e_ - s_; tot += ln
                if ln > mi: mi = ln; mp = qs - 1 + (nong[s_ - 1] if s_ > 0 else 0)
        aux[i] = (tl, ts, te, qs, qe, mi, mp, tot)
    ok = ~((meta[:, 0] >= drop_identity) & (meta[:, 1] >= 0.9)) if n else np.zeros(0, bool)
    M, meta, aux, acc = M[ok], meta[ok], aux[ok], np.asarray(acc, dtype=object)[ok] if n else np.array([], dtype=object)
    sel = []; cnt = np.zeros(len(BINS) - 1, int)
    for j in (np.argsort(-meta[:, 2], kind="stable") if len(meta) else []):
        b = np.searchsorted(BINS, meta[j, 0], side="right") - 1
        if cnt[b] < CAP: cnt[b] += 1; sel.append(j)
    sel = np.array(sorted(sel), int)
    return Hits(seq, M[sel], meta[sel], aux[sel], acc[sel] if len(sel) else np.array([], dtype=object), pool_size=pool_size, n_raw=n)

# ------------------------------------------------------------------ features
def feature_frame(seq, hits, min_cov=0.5):
    """-> (dict of per-residue arrays from features.feature_frame, number of hits used) or (None, n) when fewer than 2 hits cover >= 50 % of the query."""
    e = cl.Enz(seq, hits.M, hits.meta); idx = cl.select(e, min_cov=min_cov)
    if len(idx) < 2: return None, int(len(idx))
    return FT.feature_frame(e, idx), int(len(idx))
def track(frame, L):
    """opt conservation input (before the site channels are inserted): (L, 22) fp16 = 21 standardised channels (clip +-5) + 'pool present' flag; zeros + flag 0 when there is no pool."""
    if frame is None: return np.zeros((L, N_CONS), np.float16)
    x = np.stack([np.asarray(frame[k], np.float32) for k in CONS_CH], 1)
    x = np.clip(np.nan_to_num((x - CONS_MEAN) / CONS_STD, nan=0.0), -5, 5)
    return np.concatenate([x, np.ones((L, 1), np.float32)], 1).astype(np.float16)
def pool_frame(frame):
    """site-module input: DataFrame with one row per residue (pos 1..L) or None."""
    if frame is None: return None
    df = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in frame.items()}); df.insert(0, "pos", np.arange(1, len(df) + 1, dtype=np.int32)); return df

# ------------------------------------------------------------------ pairwise alignment (query <-> reference)
def _sw_fallback(q, r):
    """local alignment (Biopython PairwiseAligner, BLOSUM62, gap -10 / -0.5) as (bits, qstart, tstart, qaln, taln) or None when Biopython is not installed / nothing aligns."""
    try:
        from Bio import Align
        from Bio.Align import substitution_matrices
    except ImportError: return None
    al = Align.PairwiseAligner(); al.mode = "local"; al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -0.5
    try: a = al.align(q, r)[0]
    except Exception: return None
    qs, rs = a.aligned; pq, pr = int(qs[0][0]), int(rs[0][0]); q0, r0 = pq + 1, pr + 1; qstr = []; rstr = []
    for (qa, qb), (ra, rb) in zip(qs, rs):
        if qa > pq: qstr.append(q[pq:qa]); rstr.append("-" * (qa - pq))
        if ra > pr: qstr.append("-" * (ra - pr)); rstr.append(r[pr:ra])
        qstr.append(q[qa:qb]); rstr.append(r[ra:rb]); pq, pr = int(qb), int(rb)
    return (float(a.score), q0, r0, "".join(qstr), "".join(rstr))
def pair_alignment(q, r, threads=4):
    """residue map of two sequences: (map_q2r, map_r2q, ident_q, ident_r), residues >= 1000 dropped, 0-based, -1 unaligned.  MMseqs2 (-s 7.5, e <= 1e-3, as in the pair data); falls back to a
    Smith-Waterman alignment (Biopython, BLOSUM62) when MMseqs2 finds no hit.  Also returns the percent identity over aligned columns and the fraction of the query that is aligned."""
    tmp = tempfile.mkdtemp(prefix="pxp_"); log = open(f"{tmp}/log", "w"); MM = mmseqs(); best = None
    try:
        open(f"{tmp}/q.fa", "w").write(f">q\n{q}\n"); open(f"{tmp}/r.fa", "w").write(f">r\n{r}\n")
        _sh(f"{MM} createdb {tmp}/q.fa {tmp}/qdb -v 1", log); _sh(f"{MM} createdb {tmp}/r.fa {tmp}/rdb -v 1", log)
        _sh(f"{MM} search {tmp}/qdb {tmp}/rdb {tmp}/res {tmp}/t -s 7.5 -e 1e-3 -a --threads {threads} -v 1", log)
        _sh(f"{MM} convertalis {tmp}/qdb {tmp}/rdb {tmp}/res {tmp}/res.m8 --format-output qstart,tstart,bits,qaln,taln -v 1", log)
        for l in open(f"{tmp}/res.m8"):
            qs, ts, bits, qaln, taln = l.rstrip("\n").split("\t")
            if best is None or float(bits) > best[0]: best = (float(bits), int(qs), int(ts), qaln, taln)
    finally: shutil.rmtree(tmp, ignore_errors=True)
    if best is None: best = _sw_fallback(q, r)
    Lq, Lr = min(len(q), 1000), min(len(r), 1000); mab = np.full(Lq, -1, np.int16); mba = np.full(Lr, -1, np.int16); ia = np.zeros(Lq, np.uint8); ib = np.zeros(Lr, np.uint8)
    if best is None: return mab, mba, ia, ib, 0.0, 0.0
    _, qs, ts, qaln, taln = best; i, j = qs - 1, ts - 1; nal = nid = 0
    for x, y in zip(qaln, taln):
        if x != "-" and y != "-" and i < Lq and j < Lr:
            mab[i] = j; mba[j] = i; nal += 1
            if x == y: ia[i] = 1; ib[j] = 1; nid += 1
        if x != "-": i += 1
        if y != "-": j += 1
    return mab, mba, ia, ib, 100.0 * nid / max(nal, 1), nal / max(len(q), 1)
