"""Frozen ESM-2 (esm2_t30_150M_UR50D) shared by all PatchEX modules.

  opt_tokens(seqs)   BOS .. EOS last hidden states truncated to 1000 tokens (the PatchET tokenisation), fp16     -> optimum predictor / attribution model
  residue_features(seqs) one 640-d vector per residue; sequences > 998 residues are tiled in 998-residue windows     -> site module / warning
  masked_logp(jobs)     log-probabilities of the 20 amino acids at one masked position per job                        -> pool-free warning
"""
import numpy as np, torch
from .paths import esm_path
AA = "ACDEFGHIKLMNPQRSTVWY"
_S = {}
def load(device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if "m" not in _S or _S["dev"] != device:
        from transformers import EsmModel, EsmTokenizer
        tok = EsmTokenizer.from_pretrained(esm_path()); m = EsmModel.from_pretrained(esm_path()).to(device).eval()
        for p in m.parameters(): p.requires_grad = False
        _S.update(tok=tok, m=m, dev=device, lm=None)
    return _S["tok"], _S["m"], _S["dev"]
def _batches(lengths, budget):
    order = np.argsort(lengths, kind="stable"); i = 0
    while i < len(order):
        j = i; mx = 0
        while j < len(order) and max(mx, lengths[order[j]]) * (j - i + 1) <= budget: mx = max(mx, lengths[order[j]]); j += 1
        j = max(j, i + 1); yield order[i:j]; i = j
@torch.no_grad()
def opt_tokens(seqs, device=None, budget=60000):
    """list of sequences -> list of fp16 arrays (ntok, 640), BOS .. EOS, truncated to 1000 tokens (same as PatchET's tokenizer call)."""
    tok, m, dev = load(device); out = [None] * len(seqs); ln = np.array([min(len(s) + 2, 1000) for s in seqs])
    for idx in _batches(ln, budget):
        enc = tok([seqs[k] for k in idx], return_tensors="pt", padding=True, truncation=True, max_length=1000); enc = {k: v.to(dev) for k, v in enc.items()}
        h = m(**enc).last_hidden_state.float().cpu().numpy()
        for r, k in enumerate(idx): out[k] = h[r, :ln[k]].astype(np.float16)
    return out
WIN, STRIDE = 998, 499
def _windows(L):
    if L <= WIN: return [0]
    st = list(range(0, L - WIN + 1, STRIDE))
    if st[-1] + WIN < L: st.append(L - WIN)
    return st
@torch.no_grad()
def residue_features(seqs, device=None, budget=40000):
    """list of sequences -> list of (L,640) float32 arrays (BOS/EOS dropped).  Long sequences: windows of 998 residues, stride 499; each residue takes the window in which it is most central."""
    tok, m, dev = load(device); seqs = [s.strip().upper() for s in seqs]; subs = []; plan = []
    for s in seqs:
        ws = _windows(len(s)); plan.append((len(s), ws, len(subs)))
        for w in ws: subs.append(s[w:w + WIN])
    H = [None] * len(subs)
    for idx in _batches(np.array([len(s) + 2 for s in subs]), budget):
        enc = tok([subs[k] for k in idx], return_tensors="pt", padding=True, truncation=True, max_length=1000); h = m(**{k: v.to(dev) for k, v in enc.items()}).last_hidden_state.float().cpu()
        for r, k in enumerate(idx): H[k] = h[r, 1:len(subs[k]) + 1].numpy()
    res = []
    for L, ws, k0 in plan:
        if len(ws) == 1: res.append(H[k0]); continue
        cen = np.array(ws) + WIN / 2; pos = np.arange(L); d = np.abs(pos[:, None] - cen[None, :]); d[(pos[:, None] < np.array(ws)[None, :]) | (pos[:, None] >= np.array(ws)[None, :] + WIN)] = 1e9
        pick = d.argmin(1); F = np.zeros((L, 640), np.float32)
        for k, w in enumerate(ws):
            sel = np.where(pick == k)[0]
            if len(sel): F[sel] = H[k0 + k][sel - w]
        res.append(F)
    return res
def masked_lm(device=None):
    """ESM-2 150M with its LM head, half precision (pool-free warning)."""
    tok, _, dev = load(device)
    if _S.get("lm") is None:
        from transformers import EsmForMaskedLM
        lm = EsmForMaskedLM.from_pretrained(esm_path()).half().to(dev).eval(); v = tok.get_vocab()
        _S["lm"] = dict(m=lm, v=v, aa_ids=torch.tensor([v[a] for a in AA], device=dev), mask=tok.mask_token_id, pad=tok.pad_token_id, cls=tok.cls_token_id, eos=tok.eos_token_id)
    return _S["lm"]
@torch.no_grad()
def masked_logp(jobs, device=None, budget=60000):
    """jobs: list of (sequence, 0-based position) -> (n,20) float32 log-probabilities over the 20 standard residues at the masked position."""
    S = masked_lm(device); dev = _S["dev"]; v = S["v"]; out = np.zeros((len(jobs), 20), np.float32); enc = {}
    for s, _ in jobs:
        if s not in enc: enc[s] = np.array([S["cls"]] + [v.get(c, v["X"]) for c in s] + [S["eos"]], np.int64)
    ln = np.array([len(s) + 2 for s, _ in jobs])
    for idx in _batches(ln, budget):
        T = int(ln[idx].max()); ids = torch.full((len(idx), T), S["pad"], dtype=torch.long); att = torch.zeros((len(idx), T), dtype=torch.long); pp = []
        for r, k in enumerate(idx):
            s, p = jobs[k]; e = enc[s]; ids[r, :len(e)] = torch.from_numpy(e); att[r, :len(e)] = 1; ids[r, p + 1] = S["mask"]; pp.append(p + 1)
        lg = S["m"](input_ids=ids.to(dev), attention_mask=att.to(dev)).logits[torch.arange(len(idx), device=dev), torch.tensor(pp, device=dev)].float()
        out[idx] = torch.log_softmax(lg[:, S["aa_ids"]], -1).cpu().numpy()
    return out
