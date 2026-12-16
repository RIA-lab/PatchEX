"""PatchEX "no active" warning: assess(sequence, alignment_or_pool) -> report.

    from assess import assess
    rep = assess(seq, "/path/to/ec_pools/3.2.1.4.fasta", cache_dir="/scratch/pooldb")     # pool fasta: runs the CPU search (srun!), or
    rep = assess(seq, aln)                                                                 # a warnlib.Aln (query-anchored pool alignment), or
    rep = assess(seq, None)                                                                # -> status 'cannot assess: no pool'
The query itself is never part of the family profile; the reference residue of a column is the family CONSENSUS (gaps filled with the query residue),
the role of a column (catalytic / binding) comes from the ESM site head run on the family consensus sequence (so it does not depend on the query's own,
possibly damaged residues).  confidence = calibrated P(loss of function | this substitution, this column) from model.json.
Tiers: strong = catalytic column and confidence >= thr_strong; weak = binding column and confidence >= thr_weak (never merged).  Truncation findings are separate."""
import os, sys, numpy as np
from . import warnlib as wl, damage_model as wm
TRUNC_TAU = 20; TRUNC_MIN_REACH = 5; INT_FRAC = 0.4; INT_LEN = 15
_MODEL = {}
DIV_HI, DIV_LO, DIV_A = 60.0, 30.0, 0.15     # divergence discount (optional flag divergence_discount=True, default OFF): conf -= DIV_A*clip((60-pid_max)/30,0,1); a=0.15 is the largest value tried (tests/results/test4a_*.csv)
def _cannot(rep, status, text):
    rep.update(status=status, sites=[], truncation=None, summary=dict(strong_warning=None, weak_warning=None, truncation_warning=None, text=text)); return rep
def _validate_seq(sequence):
    """-> (clean sequence, None) or (None, reason).  Gaps, '*', digits, spaces, '>' etc. silently shift alignment columns (a '-' in the query made 5 spurious STRONG warnings in tests/TEST_REPORT.md), so reject them."""
    if not isinstance(sequence, str): return None, "sequence must be a string, got %s" % type(sequence).__name__
    seq = sequence.strip().upper()
    if not seq: return None, "empty sequence"
    bad = sorted(set(c for c in seq if not ("A" <= c <= "Z")))
    if bad: return None, "invalid characters %s (only letters A-Z are accepted; remove gaps '-', '*', digits, spaces and FASTA headers)" % bad
    return seq, None
def model():
    if "m" not in _MODEL: _MODEL["m"] = wm.DamageModel()
    return _MODEL["m"]
def _fetch_seq(pool_fasta, acc):
    key = f"|{acc}|"; out = []; on = False
    with open(pool_fasta) as f:
        for l in f:
            if l[0] == ">":
                if on: break
                on = (key in l) or l[1:].split()[0] == acc
            elif on: out.append(l.strip())
    return "".join(out)
def _term_findings(aln, st):
    out = {}
    if not st.get("has_aux"): return dict(assessed=False, reason="alignment has no hit-length information (aux)")
    for side, nm in (("N", "n_terminal"), ("C", "c_terminal")):
        nre = st.get(f"{side}_nreach", 0); q25 = st.get(f"{side}_over_q25", np.nan)
        flag = bool(nre >= TRUNC_MIN_REACH and q25 == q25 and q25 >= TRUNC_TAU)
        out[nm] = dict(flag=flag, est_missing_residues=(float(st[f"{side}_over_med"]) if flag else 0.0), hits_reaching_terminus=int(nre),
                       fraction_of_hits_with_overhang_ge15=(None if st.get(f"{side}_frac15") != st.get(f"{side}_frac15") else float(st[f"{side}_frac15"])))
    fl = bool(st["ins_peak_frac"] >= INT_FRAC and st["ins_peak_len"] >= INT_LEN)
    out["internal"] = dict(flag=fl, position_after_query_residue=(int(st["ins_peak_pos"]) if fl else None), est_missing_residues=(float(st["ins_peak_len"]) if fl else 0.0), fraction_of_hits_with_insertion=float(st["ins_peak_frac"]))
    out["assessed"] = True; out["family_median_length"] = float(st["fam_len_med"]); out["any_flag"] = bool(out["n_terminal"]["flag"] or out["c_terminal"]["flag"] or fl)
    return out
def _reference_sites(aln, pool_fasta, side, site_fn, thr=0.3):
    """predicted sites inside the missing terminal segment, read off the closest family hit that reaches that terminus (hit coordinates)."""
    a = aln.aux; L = aln.L; reach = (a[:, 3] <= 5) if side == "N" else (a[:, 4] >= L - 4)
    cand = np.where(reach & (aln.meta[:, 1] >= 0.3))[0]
    if len(cand) == 0 or aln.hit_acc is None or pool_fasta is None: return None
    j = cand[np.argmax(aln.meta[cand, 2])]; s = _fetch_seq(pool_fasta, str(aln.hit_acc[j]))
    if not s: return None
    sc = site_fn([s])[0]; seg = np.arange(0, int(a[j, 1]) - 1) if side == "N" else np.arange(int(a[j, 2]), len(s))
    out = [dict(reference_hit=str(aln.hit_acc[j]), hit_position=int(p + 1), residue=s[p], p_catalytic=float(sc[p, 1]), p_binding=float(sc[p, 2])) for p in seg if max(sc[p, 1], sc[p, 2]) >= thr]
    return out
def assess(sequence, alignment=None, site_fn=None, site_scores=None, exclude_acc=None, cache_dir=None, threads=8, report_min=0.40, reference_sites=True, name=None, divergence_discount=False):
    """sequence: protein (query, possibly damaged).  alignment: warnlib.Aln | path to pool fasta | None.
    site_fn(list_of_seqs) -> list of (L,3) [any,cat,bind]; default = ESM head (sitelib; GPU if present else CPU).  site_scores: optional dict(own=(L,3), cons=(L,3)) to skip the ESM call."""
    M = model(); seq, why = _validate_seq(sequence)
    if why: return _cannot(dict(query=name, length=(len(sequence) if isinstance(sequence, str) else None)), "cannot assess: invalid input (%s)" % why, "Invalid input sequence: %s (this is NOT an 'ok')." % why)
    L = len(seq); rep = dict(query=name, length=L)
    pool_fasta = None
    if isinstance(alignment, str) and (not os.path.isfile(alignment) or os.path.getsize(alignment) == 0):
        return _cannot(rep, "cannot assess: pool file missing or empty", "The EC pool file %s is missing or empty: the module cannot assess this sequence (this is NOT an 'ok')." % alignment)
    if alignment is None:
        rep.update(status="cannot assess: no pool", sites=[], truncation=None, summary=dict(strong_warning=None, weak_warning=None, truncation_warning=None, text="No EC pool supplied: the module cannot assess this sequence (this is NOT an 'ok')."))
        return rep
    if isinstance(alignment, str):
        from ..conservation.pool import Pool; pool_fasta = alignment; alignment = Pool(alignment, cache_dir=cache_dir, threads=threads).search({"q": seq})["q"].as_aln()
    aln = alignment; pool_fasta = pool_fasta or getattr(aln, "pool_fasta", None)
    if aln.L != L or aln.seq != seq:
        if aln.L != L: raise ValueError("alignment length differs from the sequence length")
        aln = wl.Aln(seq, aln.M, aln.meta, aln.aux, aln.hit_acc, aln.pool_size)       # substituted variant of the aligned sequence: same columns
    idx = np.where(aln.meta[:, 1] >= 0.3)[0] if len(aln.meta) else np.zeros(0, int)
    rep["evidence"] = dict(n_hits=int(len(idx)))
    if len(idx) < M.m["min_hits"]:
        rep.update(status=f"cannot assess: pool too shallow ({len(idx)} aligned family hits, need >= {M.m['min_hits']})", sites=[], truncation=None,
                   summary=dict(strong_warning=None, weak_warning=None, truncation_warning=None, text="Too few aligned family members to build a profile: cannot assess (NOT an 'ok')."))
        return rep
    pk = wl.build_pack(aln, keep_weights=True)
    if site_scores is None:
        if site_fn is None:
            raise ValueError("assess() needs site_fn (SiteModel.esm_only) or precomputed site_scores")
        own, cons = site_fn([seq, pk["cons"]])
    else: own, cons = site_scores["own"], site_scores["cons"]
    qi = aln.qi.astype(int); ci = pk["cons_i"].astype(int)
    rep["evidence"].update(n_eff=round(pk["neff"], 1), closest_relative_pct_id=round(pk["pid_max"], 1), median_pct_id=round(pk["pid_med"], 1), median_query_coverage=round(pk["qcov_med"], 2), pool_size=aln.pool_size)
    caveats = []
    if len(idx) < 30: caveats.append("shallow pool (<30 aligned hits): confidences are lower and sites may be not assessable")
    if pk["pid_max"] < 60: caveats.append("no close relative in the pool (<60% identity): deviations from the consensus may be subfamily differences (false-alarm rate is higher for such queries)")
    if pk["neff_close"] < 5: caveats.append("fewer than 5 effective sequences at >=40% identity: the profile is dominated by remote homologs / possibly mixed (non-homologous) members")
    rep["evidence"]["caveats"] = caveats
    # ---- candidate columns: query residue differs from the family consensus
    pos = np.where((qi < 20) & (qi != ci))[0]; sites = []; other = []
    ok_col = (pk["nres"] >= M.m["min_col_depth"]) & (pk["cov"] >= M.m["min_col_cov"])
    if len(pos):
        F = wl.mut_features(pk, pos, ci[pos], qi[pos], cons, own); conf = M.confidence(F); role = M.role(F["c_cat"], F["c_bind"])
        if divergence_discount:      # OPTIONAL (default off): subtract a*g(closest-relative identity) from the calibrated confidence before the tier rule
            g = float(np.clip((DIV_HI - pk["pid_max"]) / (DIV_HI - DIV_LO), 0.0, 1.0)); conf = conf - DIV_A * g; rep["evidence"]["divergence_discount"] = dict(applied=True, g=round(g, 3), a=DIV_A, closest_relative_pct_id=round(pk["pid_max"], 1))
        tier = M.tier(role, conf)
        for k, p in enumerate(pos):
            if not ok_col[p]: continue
            ent = dict(position=int(p + 1), role=str(role[k]), query_residue=seq[p], consensus_residue=wl.AA[ci[p]],
                       family_freq_query_residue=round(float(pk["f"][p, qi[p]]), 4), family_freq_consensus_residue=round(float(pk["f"][p, ci[p]]), 4),
                       close_relatives_freq_query_residue=round(float(pk["fn"][p, qi[p]]), 4),
                       column_site_prob=dict(catalytic=round(float(cons[p, 1]), 3), binding=round(float(cons[p, 2]), 3)), query_own_site_prob=dict(catalytic=round(float(own[p, 1]), 3), binding=round(float(own[p, 2]), 3)),
                       blosum62=float(wl.BLOSUM[ci[p], qi[p]]), confidence=round(float(conf[k]), 3), tier=(str(tier[k]) if tier[k] else "sub-threshold"),
                       evidence=dict(column_depth=round(float(pk["nres"][p]), 1), column_coverage=round(float(pk["cov"][p]), 2), pool_hits=int(pk["n_hits"])))
            if role[k] in ("catalytic", "binding") and (tier[k] or conf[k] >= report_min): sites.append(ent)
            elif role[k] == "other" and conf[k] >= 0.5: other.append(ent)
    sites.sort(key=lambda e: (-(e["tier"] == "strong"), -(e["tier"] == "weak"), -e["confidence"]))
    # ---- predicted site columns that cannot be assessed (family does not cover them / too few residues)
    na = []
    for p in np.where(((cons[:, 1] >= M.tc) | (cons[:, 2] >= M.tb)) & ~ok_col)[0]:
        na.append(dict(position=int(p + 1), query_residue=seq[p], role=("catalytic" if cons[p, 1] >= M.tc else "binding"), column_site_prob=dict(catalytic=round(float(cons[p, 1]), 3), binding=round(float(cons[p, 2]), 3)),
                       reason=("family alignment covers <%d%% of the column" % int(100 * M.m["min_col_cov"]) if pk["cov"][p] < M.m["min_col_cov"] else "fewer than %g effective aligned residues" % M.m["min_col_depth"]), column_coverage=round(float(pk["cov"][p]), 2)))
    # ---- truncation / missing aligned regions (separate)
    st = wl.truncation_stats(aln, pk); tr = _term_findings(aln, st)
    if tr.get("assessed") and reference_sites:
        for side, nm in (("N", "n_terminal"), ("C", "c_terminal")):
            if tr[nm]["flag"]:
                try:
                    sf = site_fn
                    tr[nm]["predicted_sites_in_missing_segment"] = _reference_sites(aln, pool_fasta, side, sf)
                except Exception as ex: tr[nm]["predicted_sites_in_missing_segment"] = f"unavailable ({ex})"
    ns = sum(e["tier"] == "strong" for e in sites); nw = sum(e["tier"] == "weak" for e in sites)
    txt = []
    if ns: txt.append("STRONG warning: possible damage to %d catalytic-column residue(s): %s" % (ns, ", ".join(f"{e['query_residue']}{e['position']} (consensus {e['consensus_residue']}, confidence {e['confidence']:.2f})" for e in sites if e["tier"] == "strong")))
    if nw: txt.append("weak warning: possible damage to %d binding-column residue(s): %s" % (nw, ", ".join(f"{e['query_residue']}{e['position']} (consensus {e['consensus_residue']}, confidence {e['confidence']:.2f})" for e in sites if e["tier"] == "weak")))
    if tr.get("any_flag"): txt.append("TRUNCATION / missing region: " + "; ".join(f"{nm.replace('_', ' ')} ~{tr[nm]['est_missing_residues']:.0f} residues absent" for nm in ("n_terminal", "c_terminal", "internal") if tr[nm]["flag"]))
    if not txt: txt.append("No catalytic or binding column deviates from the family in a damaging way (this is not a guarantee of activity; see caveats).")
    if na: txt.append(f"{len(na)} predicted site column(s) not assessable with this pool.")
    rep.update(status="assessed", consensus_identity=round(float((qi == ci).mean()), 3), sites=sites, other_conserved_columns=other, not_assessable=na, truncation=tr,
               summary=dict(strong_warning=bool(ns), weak_warning=bool(nw), truncation_warning=bool(tr.get("any_flag", False)), n_strong=int(ns), n_weak=int(nw), n_not_assessable=len(na),
                            thresholds=dict(strong_confidence=M.thr_strong, weak_confidence=M.thr_weak, catalytic_column_prob=M.tc, binding_column_prob=M.tb), text=" | ".join(txt)))
    return rep
