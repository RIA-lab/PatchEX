"""Core of the PatchEX "no active" warning module (pure numpy; ESM site head imported lazily from sitelib).
Pieces: alignment object (query-anchored pool alignment), family profile EXCLUDING the query, family consensus in query coordinates,
per-substitution features (SIFT-like frequencies, conservation, depth, column site probabilities, substitution severity),
truncation / missing-region findings.  See README.md / RESULTS.md."""
import os, sys, numpy as np
AA = "ACDEFGHIKLMNPQRSTVWY"; AAI = {a: i for i, a in enumerate(AA)}
BG = np.array([.0825,.0137,.0545,.0675,.0386,.0707,.0227,.0596,.0584,.0966,.0242,.0406,.0470,.0393,.0553,.0656,.0534,.0687,.0108,.0292]); BG /= BG.sum()
_B62 = """   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4"""
def _blosum():
    L = [l.split() for l in _B62.strip().split("\n")]; cols = L[0]; B = np.zeros((20, 20), np.float32)
    for r in L[1:]:
        for c, v in zip(cols, r[1:]): B[AAI[r[0]], AAI[c]] = float(v)
    return B
BLOSUM = _blosum()
KD = dict(zip("ARNDCQEGHILKMFPSTWYV", [1.8,-4.5,-3.5,-3.5,2.5,-3.5,-3.5,-0.4,-3.2,4.5,3.8,-3.9,1.9,2.8,-1.6,-0.8,-0.7,-0.9,-1.3,4.2]))
VOL = dict(zip("ARNDCQEGHILKMFPSTWYV", [88.6,173.4,114.1,111.1,108.5,143.8,138.4,60.1,153.2,166.7,166.7,168.6,162.9,189.9,112.7,89.0,116.1,227.8,193.6,140.0]))
CHG = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.3}
KD_ = np.array([KD[a] for a in AA]); VOL_ = np.array([VOL[a] for a in AA]); CHG_ = np.array([CHG.get(a, 0.) for a in AA])
CATRES = np.array([a in "CHDEKRSTYNQ" for a in AA], float)

# ---------------------------------------------------------------- alignment object
class Aln:
    """query-anchored pool alignment. M: (hits x L) uint8 0-19 residue, 20 gap, 21 not aligned. meta: [pident,qcov,bits,evalue,cluster size,aln length]. aux (optional): [tlen,tstart,tend,qstart,qend,maxins,maxins_pos,ins_total]."""
    def __init__(s, seq, M, meta, aux=None, hit_acc=None, pool_size=None):
        s.seq = seq.upper(); s.L = len(seq); s.M = M; s.meta = meta; s.aux = aux; s.hit_acc = hit_acc; s.pool_size = pool_size
        s.qi = np.array([AAI.get(c, 20) for c in s.seq], np.int16)
    def subset(s, idx):
        return Aln(s.seq, s.M[idx], s.meta[idx], None if s.aux is None else s.aux[idx], None if s.hit_acc is None else s.hit_acc[idx], s.pool_size)
def from_npz(z, name, seq):
    if name + "|M" not in z.files: return Aln(seq, np.zeros((0, len(seq)), np.uint8), np.zeros((0, 6), np.float32))
    return Aln(seq, z[name + "|M"], z[name + "|meta"], z[name + "|aux"] if name + "|aux" in z.files else None, z[name + "|acc"] if name + "|acc" in z.files else None)

# ---------------------------------------------------------------- weights / profile
def pair_identity(M):
    n, L = M.shape; R = (M < 20).astype(np.float32); co = R @ R.T; mt = np.zeros((n, n), np.float32)
    for a in range(20):
        A = (M == a).astype(np.float32)
        if A.any(): mt += A @ A.T
    return mt / np.maximum(co, 1), co
def hit_weights(M, thr=0.8, minco=30):
    """1 / (number of hits at >= thr identity over >= minco co-aligned columns), the same weighting as conserve/features.py."""
    n = len(M)
    if n == 0: return np.zeros(0)
    if n == 1: return np.ones(1)
    ID, co = pair_identity(M); ID = np.where(co >= minco, ID, 0.0); np.fill_diagonal(ID, 1.0)
    return 1.0 / np.maximum((ID >= thr).sum(1), 1)
def _prof(M, w, beta):
    n, L = M.shape; cnt = np.zeros((L, 20))
    for a in range(20): cnt[:, a] = w @ (M == a)
    nres = cnt.sum(1); f = (cnt + beta * BG) / (nres[:, None] + beta)
    tot = w.sum() if n else 0.0
    cov = nres / max(tot, 1e-9)
    return f.astype(np.float32), nres.astype(np.float32), cov.astype(np.float32)
def build_pack(aln, min_cov=0.3, beta=1.0, near_pid=50.0, hit_idx=None, keep_weights=False):
    """family profile of the hits (the query itself is NOT counted), consensus in query coordinates, depth statistics."""
    L = aln.L; m = aln.meta
    idx = np.where(m[:, 1] >= min_cov)[0] if hit_idx is None else hit_idx
    M = aln.M[idx]; pid = m[idx, 0]; w = hit_weights(M)
    f, nres, cov = _prof(M, w, beta)
    near = pid >= near_pid; fn, nresn, covn = _prof(M[near], w[near], beta) if near.any() else (np.tile(BG.astype(np.float32), (L, 1)), np.zeros(L, np.float32), np.zeros(L, np.float32))
    qi = aln.qi; cons_i = np.where((nres >= 3) & (cov >= 0.3), f.argmax(1), np.where(qi < 20, qi, f.argmax(1)))
    P = dict(L=L, seq=aln.seq, n_hits=int(len(idx)), neff=float(w.sum()), f=f, nres=nres, cov=cov, fn=fn, nresn=nresn,
             cons="".join(AA[i] for i in cons_i), cons_i=cons_i.astype(np.int8),
             pid_med=float(np.median(pid)) if len(idx) else np.nan, pid_max=float(pid.max()) if len(idx) else np.nan,
             neff_close=float(w[pid >= 40].sum()), neff_near=float(w[near].sum()), qcov_med=float(np.median(m[idx, 1])) if len(idx) else np.nan)
    if keep_weights: P["idx"] = idx; P["w"] = w
    return P
def subsample_idx(aln, n, seed, min_cov=0.3):
    idx = np.where(aln.meta[:, 1] >= min_cov)[0]
    if len(idx) <= n: return idx
    return np.sort(np.random.RandomState(seed).choice(idx, n, replace=False))

# ---------------------------------------------------------------- truncation / missing region
def wquantile(x, w, q):
    if len(x) == 0: return np.nan
    o = np.argsort(x); x = np.asarray(x)[o]; w = np.asarray(w)[o]; c = np.cumsum(w) / w.sum(); return float(x[min(np.searchsorted(c, q), len(x) - 1)])
def truncation_stats(aln, pack, min_cov=0.3):
    """terminal overhang of the family hits and internal insertions of the hits relative to the query (needs aln.aux)."""
    out = dict(has_aux=aln.aux is not None)
    if aln.aux is None or pack["n_hits"] == 0: return out
    L = aln.L; idx = pack["idx"]; a = aln.aux[idx]; w = pack["w"]   # build_pack(..., keep_weights=True)
    tlen, ts, te, qs, qe, mi, mp = [a[:, i] for i in range(7)]
    for side, reach, over in (("N", qs <= 5, ts - 1), ("C", qe >= L - 4, tlen - te)):
        k = reach
        out[f"{side}_reach_frac"] = float(w[k].sum() / w.sum()); out[f"{side}_nreach"] = int(k.sum())
        if k.sum() >= 3:
            out[f"{side}_over_q25"] = wquantile(over[k], w[k], .25); out[f"{side}_over_med"] = wquantile(over[k], w[k], .5)
            out[f"{side}_frac15"] = float(w[k][over[k] >= 15].sum() / w[k].sum())
        else: out[f"{side}_over_q25"] = out[f"{side}_over_med"] = np.nan; out[f"{side}_frac15"] = np.nan
    # internal: hits with a long insertion (hit residues missing in the query) at a common position
    big = mi >= 15; out["ins_frac"] = float(w[big].sum() / w.sum())
    if big.sum() >= 3:
        pos = mp[big]; ww = w[big]; best = (0.0, 0, 0.0)
        for c in np.unique(np.round(pos / 5) * 5):
            sel = np.abs(pos - c) <= 6; fr = ww[sel].sum() / w.sum()
            if fr > best[0]: best = (float(fr), int(c), float(np.median(mi[big][sel])))
        out["ins_peak_frac"], out["ins_peak_pos"], out["ins_peak_len"] = best
    else: out["ins_peak_frac"], out["ins_peak_pos"], out["ins_peak_len"] = 0.0, -1, 0.0
    out["fam_len_med"] = wquantile(tlen, w, .5)
    return out

# ---------------------------------------------------------------- per-substitution features
FEATS = ["lf_m", "lf_w", "lr_mw", "f_top", "cons_ent", "f_m_raw", "ldepth", "cov", "lneff", "ldepth_near", "lfn_m", "lfn_w", "lneff_close", "pid_med",
         "bl", "to_pro", "from_pro", "from_gly", "to_gly", "dkd", "dvol", "dchg", "w_catres",
         "c_cat", "c_bind", "c_any", "o_cat", "o_bind", "o_any", "c_cat_nb", "c_bind_nb", "is_cons_w"]
def mut_features(pack, pos, wi, mi, cons_sc, own_sc):
    """pos: 0-based positions; wi, mi: 'reference' and substituted residue indices (0-19).  cons_sc/own_sc: (L,3) [any,cat,bind] or None.
    reference residue = the query's own residue (benchmark: wild type) or the family consensus residue (inference on an arbitrary query).
    Returns dict of arrays (one entry per substitution)."""
    pos = np.asarray(pos); wi = np.asarray(wi); mi = np.asarray(mi)
    f = pack["f"][pos]; fn = pack["fn"][pos]; ftop = f.max(1); H = -(f * np.log(f)).sum(1)
    fm = f[np.arange(len(pos)), mi]; fw = f[np.arange(len(pos)), wi]; fnm = fn[np.arange(len(pos)), mi]; fnw = fn[np.arange(len(pos)), wi]
    d = dict(lf_m=np.log(fm), lf_w=np.log(fw), lr_mw=np.log(fm / fw), f_top=ftop, cons_ent=1 - H / np.log(20), f_m_raw=fm,
             ldepth=np.log1p(pack["nres"][pos]), cov=pack["cov"][pos], lneff=np.full(len(pos), np.log1p(pack["neff"])), ldepth_near=np.log1p(pack["nresn"][pos]),
             lfn_m=np.log(fnm), lfn_w=np.log(fnw), lneff_close=np.full(len(pos), np.log1p(pack["neff_close"])), pid_med=np.full(len(pos), pack["pid_med"] / 100.0),
             bl=BLOSUM[wi, mi], to_pro=(mi == AAI["P"]).astype(float), from_pro=(wi == AAI["P"]).astype(float), from_gly=(wi == AAI["G"]).astype(float), to_gly=(mi == AAI["G"]).astype(float),
             dkd=np.abs(KD_[wi] - KD_[mi]), dvol=np.abs(VOL_[wi] - VOL_[mi]) / 50.0, dchg=np.abs(CHG_[wi] - CHG_[mi]), w_catres=CATRES[wi],
             is_cons_w=(pack["cons_i"][pos] == wi).astype(float))
    L = pack["L"]
    def nb(x):   # max over +-3 neighbours excluding the position itself
        pad = np.pad(x, 3, constant_values=0); st = np.stack([pad[i:i + L] for i in range(7) if i != 3]); return st.max(0)[pos]
    for pre, sc in (("c", cons_sc), ("o", own_sc)):
        if sc is None:
            for k in ("any", "cat", "bind"): d[f"{pre}_{k}"] = np.full(len(pos), np.nan)
        else:
            d[f"{pre}_any"] = sc[pos, 0]; d[f"{pre}_cat"] = sc[pos, 1]; d[f"{pre}_bind"] = sc[pos, 2]
    if cons_sc is not None: d["c_cat_nb"] = nb(cons_sc[:, 1]); d["c_bind_nb"] = nb(cons_sc[:, 2])
    else: d["c_cat_nb"] = d["c_bind_nb"] = np.full(len(pos), np.nan)
    return {k: np.asarray(v, np.float32) for k, v in d.items()}
