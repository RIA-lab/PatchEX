"""Conservation library: hit weighting, family profile, per-position scores, divergence-calibrated retention, evaluation metrics.
Pure numpy; the alignment matrix M has one row per pool hit and one column per query residue (0-19 residue, 20 gap, 21 not aligned)."""
import os
import numpy as np
from scipy.stats import rankdata
from ..paths import DATA
AA="ACDEFGHIKLMNPQRSTVWY"; AAI={a:i for i,a in enumerate(AA)}
BG=np.array([.0825,.0137,.0545,.0675,.0386,.0707,.0227,.0596,.0584,.0966,.0242,.0406,.0470,.0393,.0553,.0656,.0534,.0687,.0108,.0292]); BG/=BG.sum()
_cache={}
class Enz:
    """query + its pool alignment (M, meta) in the layout expected by features.feature_frame."""
    def __init__(s, seq, M, meta):
        s.seq=seq; s.L=len(seq); s.qi=np.array([AAI.get(c,20) for c in seq],np.int16); s.M=M; s.meta=meta
def select(e,max_pid=100.0,min_pid=0.0,min_cov=0.5,min_aln=0):
    """index of usable hits (identity window, coverage of the query)."""
    m=e.meta
    if len(m)==0: return np.zeros(0,int)
    k=(m[:,0]<=max_pid)&(m[:,0]>=min_pid)&(m[:,1]>=min_cov)
    return np.where(k)[0]
# ---------------------------------------------------------------- weights
def pair_identity(M):
    """identity over co-aligned columns between all hits; also number of co-aligned columns."""
    n,L=M.shape
    R=(M<20).astype(np.float32); co=R@R.T
    mt=np.zeros((n,n),np.float32)
    for a in range(20):
        A=(M==a).astype(np.float32)
        if A.any(): mt+=A@A.T
    return mt/np.maximum(co,1), co
def w_uniform(M,**k): return np.ones(len(M))
def w_henikoff(M,**k):
    n,L=M.shape; w=np.zeros(n); cnt=0
    R=M<20; w_=np.zeros(n)
    for i in range(L):
        c=M[R[:,i],i]
        if len(c)==0: continue
        bc=np.bincount(c,minlength=20); r=(bc>0).sum()
        w_[R[:,i]]+=1.0/(r*bc[c])
    return w_/w_.mean() if w_.mean()>0 else np.ones(n)
def w_cluster(M,thr=0.8,ID=None,**k):
    if ID is None: ID,_=pair_identity(M)
    return 1.0/(ID>=thr).sum(1)
# ---------------------------------------------------------------- profile
def profile(M,w,qi,beta=2.0,self_w=1.0):
    """weighted residue frequencies per column (query counted once with self_w)."""
    n,L=M.shape
    cnt=np.zeros((L,20)); gap=np.zeros(L); tot=np.zeros(L)
    for a in range(20):
        cnt[:,a]=w@(M==a)
    cnt[np.arange(L)[qi<20],qi[qi<20]]+=self_w
    ng=w@((M==20)|(M==21)) if n else np.zeros(L)
    nres=cnt.sum(1)
    f=(cnt+beta*BG)/(nres[:,None]+beta)
    gapfrac=ng/np.maximum(ng+nres,1e-9)
    return f,gapfrac,nres
def smooth(x,k=3):
    if k<=1: return x
    pad=np.pad(x,(k//2,k//2),mode="edge"); c=np.convolve(pad,np.ones(k)/k,mode="valid"); return c
# ---------------------------------------------------------------- scores
def sc_entropy(f,gapfrac,**k):
    H=-(f*np.log(f)).sum(1); return (1-H/np.log(20))*(1-gapfrac)
def sc_jsd(f,gapfrac,**k):
    m=0.5*(f+BG); d=0.5*(f*np.log(f/m)).sum(1)+0.5*(BG*np.log(BG/m)).sum(1)
    return d*(1-gapfrac)
def sc_ret(f,gapfrac,qi,**k):
    q=np.where(qi<20,qi,0); r=f[np.arange(len(qi)),q]; r=np.where(qi<20,r,0); return r*(1-gapfrac)
def sc_surp(f,gapfrac,qi,**k):
    q=np.where(qi<20,qi,0); lo=-np.log(f[np.arange(len(qi)),q]/BG[q]); return -lo*(1-gapfrac)   # high = conserved
def dcr(M,pid,w,qi,q=0.97,gapw=0.5,emin=0.05,emax=0.92):
    """divergence-calibrated retention: LLR of 'conserved' vs 'neutral at this hit's divergence'.
    match to query residue at column i of hit h contributes log(q/e_h); a mismatch log((1-q)/(1-e_h))."""
    e=np.clip(pid/100.0,emin,emax)
    L=M.shape[1]; qq=np.where(qi<20,qi,-1)
    match=(M==qq[None,:])&(qq[None,:]>=0)
    gap=(M==20)
    obs=(M<20)
    lm=np.log(q/e)[:,None]; lx=np.log((1-q)/(1-e))[:,None]
    S=np.where(match,lm,np.where(obs,lx,np.where(gap,gapw*lx,0.0)))
    cover=(obs|gap)
    num=(w[:,None]*S).sum(0); den=(w[:,None]*cover).sum(0)
    return num,den
# ---------------------------------------------------------------- evaluation
def metrics(s,y):
    n=len(y); k=int(y.sum())
    if k==0 or k==n: return None
    r=rankdata(s); auc=(r[y].sum()-k*(k+1)/2)/(k*(n-k))
    o=np.argsort(-s,kind="stable"); yy=y[o]; tp=np.cumsum(yy); prec=tp/np.arange(1,n+1)
    ap=float(prec[yy].mean()); rprec=float(tp[k-1]/k)
    top=max(1,int(round(0.1*n))); rec10=float(tp[top-1]/k)
    return auc,ap,rprec,rec10
# ---------------------------------------------------------------- empirical neutral model
PB=np.arange(20,101,5)                    # identity bins (lower edges)
def pbin(pid): return np.clip(np.searchsorted(PB,pid,side="right")-1,0,len(PB)-1)
def null_counts(e,idx):
    M=e.M[idx]; 
    if len(M)==0: return np.zeros((20,len(PB))),np.zeros((20,len(PB)))
    b=pbin(e.meta[idx,0]); qi=e.qi
    obs=(M<20)&(qi[None,:]<20); mt=obs&(M==qi[None,:])
    A=np.broadcast_to(np.where(qi<20,qi,0)[None,:],M.shape); B=np.broadcast_to(b[:,None],M.shape)
    flat=(A*len(PB)+B)[obs]; fm=(A*len(PB)+B)[mt]
    n=np.bincount(flat,minlength=20*len(PB)).reshape(20,-1); m=np.bincount(fm,minlength=20*len(PB)).reshape(20,-1)
    return m,n
def load_null():
    if "null" not in _cache:
        d=np.load(f"{DATA}/null_table.npz"); _cache["null"]=d["e"]
    return _cache["null"]
def dcr2(M,pid,w,qi,q=0.97,gapw=0.5):
    E=load_null(); b=pbin(pid)
    qq=np.where(qi<20,qi,0)
    e=np.clip(E[qq[None,:],b[:,None]],0.02,0.98)              # (n,L) expected neutral retention
    match=(M==qi[None,:])&(qi[None,:]<20); obs=M<20; gap=M==20
    lm=np.log(q/e); lx=np.log((1-q)/(1-e))
    S=np.where(match,lm,np.where(obs,lx,np.where(gap,gapw*lx,0.0)))
    cover=obs|gap
    return (w[:,None]*S).sum(0),(w[:,None]*cover).sum(0)
