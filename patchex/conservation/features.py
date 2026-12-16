"""Multi-scale position features for one enzyme (the 'conserved-region' feature bank).

groups:  all   - whole homolog set (c80-weighted profile): jsd, ent, ret, surprise, gap, neff, dcr2
         band  - same stats on hits restricted to identity bands to the query (divergence scales)
         sub   - subfamily-level: hits clustered (UPGMA, cut 50% id); retention/JSD averaged over subfamilies
         ctx   - positional context: neighbour means/max, within-enzyme percentile
         dev   - deviation of the query residue from the family profile (attribution signal)
"""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from . import conslib as cl
BANDS=[("b80",80,101),("b60",60,80),("b40",40,60),("b00",0,40)]
def _stats(M,pid,qi,ID,pref,out,minn=5):
    L=M.shape[1]; keys=["jsd","ent","ret","sur","gap","neff","dcr2m","dcr2s"]
    if len(M)<minn:
        for k in keys: out[f"{pref}_{k}"]=np.full(L,np.nan,np.float32)
        return
    w=1.0/np.maximum((ID>=0.8).sum(1),1)
    f,g,nres=cl.profile(M,w,qi)
    out[f"{pref}_jsd"]=cl.sc_jsd(f,g); out[f"{pref}_ent"]=cl.sc_entropy(f,g)
    out[f"{pref}_ret"]=cl.sc_ret(f,g,qi=qi); out[f"{pref}_sur"]=cl.sc_surp(f,g,qi=qi)
    out[f"{pref}_gap"]=g; out[f"{pref}_neff"]=np.log1p(nres)
    num,den=cl.dcr2(M,pid,w,qi); out[f"{pref}_dcr2m"]=num/np.maximum(den,1e-9); out[f"{pref}_dcr2s"]=num
def pairid(M,minco=30):
    ID,co=cl.pair_identity(M); ID=np.where(co>=minco,ID,0.0); np.fill_diagonal(ID,1.0); return ID
def feature_frame(e,idx):
    L=e.L; qi=e.qi; out={}
    M=e.M[idx]; meta=e.meta[idx]; pid=meta[:,0]; n=len(M)
    ID=pairid(M) if n>=2 else np.ones((n,n))
    _stats(M,pid,qi,ID,"all",out,minn=2)
    for name,lo,hi in BANDS:
        k=np.where((pid>=lo)&(pid<hi))[0]
        _stats(M[k],pid[k],qi,ID[np.ix_(k,k)],name,out)
        out[f"{name}_n"]=np.full(L,np.log1p(len(k)),np.float32)
    # subfamilies
    ns=np.zeros(L,np.float32); sret=np.full(L,np.nan,np.float32); sjsd=np.full(L,np.nan,np.float32); smin=np.full(L,np.nan,np.float32); nsub=0
    if n>=6:
        D=squareform(1-ID,checks=False); lab=fcluster(linkage(D,"average"),0.5,"distance")
        rets=[];jsds=[]
        for c in np.unique(lab):
            k=np.where(lab==c)[0]
            if len(k)<3: continue
            f,g,_=cl.profile(M[k],np.ones(len(k)),qi,self_w=0.0)
            rets.append(cl.sc_ret(f,g,qi=qi)); jsds.append(cl.sc_jsd(f,g))
        nsub=len(rets)
        if nsub:
            R_=np.array(rets); J_=np.array(jsds)
            sret=R_.mean(0); smin=R_.min(0); sjsd=J_.mean(0)
    out["sub_ret"]=sret; out["sub_retmin"]=smin; out["sub_jsd"]=sjsd; out["sub_n"]=np.full(L,np.log1p(nsub),np.float32)
    # deviation: how surprising is the query residue vs the (all-hit) profile at a conserved column
    f,g,_=cl.profile(M,1.0/np.maximum((ID>=0.8).sum(1),1),qi,self_w=0.0)
    q=np.where(qi<20,qi,0); top=f.max(1); fq=f[np.arange(L),q]
    out["dev_logodds"]=np.where(qi<20,np.log(fq/top),np.nan).astype(np.float32)
    out["dev_topfreq"]=top.astype(np.float32); out["dev_conscol"]=(cl.sc_jsd(f,g)).astype(np.float32)
    # context
    j=out["all_jsd"].astype(np.float64)
    for k in (5,11): out[f"ctx_jsd_m{k}"]=cl.smooth(j,k).astype(np.float32)
    pad=np.pad(j,2,mode="edge"); out["ctx_jsd_max5"]=np.max(np.stack([pad[i:i+L] for i in range(5)]),0).astype(np.float32)
    out["ctx_jsd_pct"]=((rankdata(j)-1)/max(L-1,1)).astype(np.float32)
    out["ctx_ret_pct"]=((rankdata(out["all_ret"])-1)/max(L-1,1)).astype(np.float32)
    out["ctx_dcr2s_pct"]=((rankdata(out["all_dcr2s"])-1)/max(L-1,1)).astype(np.float32)
    out["aa"]=qi.astype(np.int8); out["relpos"]=(np.arange(L)/max(L-1,1)).astype(np.float32); out["L"]=np.full(L,np.log(L),np.float32)
    out["nhit"]=np.full(L,np.log1p(n),np.float32)
    return out
