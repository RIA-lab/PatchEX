"""Pool-free damage detector: the warning when no EC pool is available.

Idea: ESM-2 masked marginals say which residues of the input are unexpected for a natural protein (p(residue) < tau * p(top residue), tau = 0.1).  Replacing those residues by the ESM top residue
gives a pseudo-consensus sequence; the ESM site head on that sequence tells which columns are catalytic / binding (it does not depend on the possibly damaged residues of the input).  A calibrated
logistic model (weights/warning/free_warning_model.json) turns the substitution (masked-marginal log-odds, residue-type change, site probabilities) into P(loss of function).
Tiers: strong = catalytic column and confidence >= thr_strong; weak = binding column and confidence >= thr_weak (never merged).  Thresholds: weights/warning/free_warning_thr.json (selected on validation)."""
import json, numpy as np
from .. import esm as ESM
from ..paths import WEIGHTS
from . import warnlib as wl, damage_model as dm
AA = wl.AA; AAI = wl.AAI
def nb_arrays(site):
    L = len(site); out = []
    for k in (1, 2):
        pad = np.pad(site[:, k], 3, constant_values=0); out.append(np.stack([pad[i:i + L] for i in range(7) if i != 3]).max(0))
    return out
def free_feats(lp, x, ref, site, pos, nb=None):
    """lp (n,20) masked-marginal log-probs of the positions `pos`; x, ref (n,) residue indices (input residue, ESM top residue); site (L,3) [any,cat,bind] of the pseudo-consensus."""
    n = len(pos); a = np.arange(n); nb = nb or nb_arrays(site); p = np.exp(lp); H = -(p * lp).sum(1); lpx = lp[a, x]; lpr = lp[a, ref]
    d = dict(lf_m=lpx, lf_w=lpr, lr_mw=lpx - lpr, f_top=np.exp(lp.max(1)), cons_ent=1 - H / np.log(20), bl=wl.BLOSUM[ref, x], to_pro=(x == AAI["P"]), from_pro=(ref == AAI["P"]), from_gly=(ref == AAI["G"]), to_gly=(x == AAI["G"]),
             dkd=np.abs(wl.KD_[ref] - wl.KD_[x]), dvol=np.abs(wl.VOL_[ref] - wl.VOL_[x]) / 50.0, dchg=np.abs(wl.CHG_[ref] - wl.CHG_[x]), w_catres=wl.CATRES[ref], is_cons_w=(lp.argmax(1) == ref),
             c_any=site[pos, 0], c_cat=site[pos, 1], c_bind=site[pos, 2], c_cat_nb=nb[0][pos], c_bind_nb=nb[1][pos])
    return {k: np.asarray(v, np.float32) for k, v in d.items()}
class FreeWarning:
    def __init__(self, site_model, device=None):
        self.sm = site_model; self.M = dm.DamageModel(f"{WEIGHTS}/warning/free_warning_model.json"); t = json.load(open(f"{WEIGHTS}/warning/free_warning_thr.json"))
        self.ts, self.tw, self.tau = t["ts"], t["tw"], t.get("tau", 0.1); self.tc = self.tb = 0.3; self.dev = device
    def assess(self, seq, name=None):
        seq = seq.strip().upper(); L = len(seq); x = np.array([AAI.get(c, -1) for c in seq])
        lp = ESM.masked_logp([(seq, i) for i in range(L)], self.dev); top = lp.argmax(1); lpt = lp.max(1); xs = np.where(x >= 0, x, 0)
        unexp = (x >= 0) & (lp[np.arange(L), xs] < lpt + np.log(self.tau))
        ce = np.where(unexp | (x < 0), top, xs); ce_seq = "".join(AA[i] for i in ce); site = self.sm.esm_only([ce_seq])[0]
        pos = np.where(unexp)[0]; rep = dict(query=name, length=L, mode="pool-free", status="assessed", unexpected_residues=int(len(pos)))
        sites = []
        if len(pos):
            F = free_feats(lp[pos], x[pos], top[pos], site, pos, nb_arrays(site)); conf = self.M.confidence(F); sr = site[pos]
            role = np.where(sr[:, 1] >= self.tc, 1, np.where(sr[:, 2] >= self.tb, 2, 0)); tier = np.where((role == 1) & (conf >= self.ts), 1, np.where((role == 2) & (conf >= self.tw), 2, 0))
            for k, p in enumerate(pos):
                if role[k] == 0: continue
                sites.append(dict(position=int(p + 1), role="catalytic" if role[k] == 1 else "binding", query_residue=seq[p], expected_residue=AA[top[p]], confidence=round(float(conf[k]), 3),
                                  tier=("strong" if tier[k] == 1 else "weak" if tier[k] == 2 else "sub-threshold"), esm_prob_query_residue=round(float(np.exp(lp[p, x[p]])), 4), esm_prob_expected_residue=round(float(np.exp(lpt[p])), 4),
                                  column_site_prob=dict(catalytic=round(float(site[p, 1]), 3), binding=round(float(site[p, 2]), 3))))
        sites.sort(key=lambda e: (-(e["tier"] == "strong"), -(e["tier"] == "weak"), -e["confidence"])); ns = sum(e["tier"] == "strong" for e in sites); nw = sum(e["tier"] == "weak" for e in sites)
        txt = []
        if ns: txt.append("STRONG warning: possible damage to %d catalytic residue(s): %s" % (ns, ", ".join(f"{e['query_residue']}{e['position']} (ESM expects {e['expected_residue']}, confidence {e['confidence']:.2f})" for e in sites if e["tier"] == "strong")))
        if nw: txt.append("weak warning: possible damage to %d binding residue(s): %s" % (nw, ", ".join(f"{e['query_residue']}{e['position']} (ESM expects {e['expected_residue']}, confidence {e['confidence']:.2f})" for e in sites if e["tier"] == "weak")))
        if not txt: txt.append("No catalytic or binding residue looks damaged (not a guarantee of activity; pool-free detector, less sensitive than the pool-based one).")
        rep.update(sites=sites, truncation=None, summary=dict(strong_warning=bool(ns), weak_warning=bool(nw), truncation_warning=None, n_strong=int(ns), n_weak=int(nw), thresholds=dict(strong_confidence=self.ts, weak_confidence=self.tw), text=" | ".join(txt)))
        return rep
