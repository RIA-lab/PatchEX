"""Attribution module of PatchEX: pair model for residue-level ATTRIBUTION of the optimum difference between a sequence and a reference sequence.

The model reads the frozen opt encoder features of both sequences (patch tokens H: 40 x 640, residue tokens R: 1000 x 128) and the 22 conservation channels, runs a two-level (patch / residue)
cross-attention with conservation-aware alignment gates, and reads the optimum of each sequence out as an ADDITIVE sum of per-residue and per-patch contributions:

    y(seq) = MU + SD * ( b(EC prior) + sum_t g_t v(R_t) + sum_p gp_p vp(H_p) ),      delta = y(A) - y(B) = SD * (f(A) - f(B))   exactly.

`contrib` (label units, signed) of a residue is its own share of f(seq); `contrib_pair` = contrib_A[t] - contrib_B[map(t)] on aligned residues is the share of the optimum DIFFERENCE explained by the residue
(sum over the aligned residues of A plus the unaligned residues of B equals delta).  The optimum itself is predicted by the opt model; this is the attribution module.
Everything that is a constant of the trained model (MU, SD, EC prior statistics) is stored in the checkpoint ('const')."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
NP = 40; T = 1000; PL = 25                       # patches, tokens (BOS at 0), residues per patch
DEFAULT_CFG = dict(dp=128, drr=96, heads=8, rheads=4, n_cross=2, dropout=0.2, sigma=3.0, anchor=1, no_cross=0, cons=1, cons_tok=-1, cons_pool=-1, cons_bias=-1,
                   add_pool="softmax", add_n0=400.0, pcf_mask=1, anc_sym=1, tok_drop=0.15, feat_noise=0.3, fstd_h=0.0, fstd_r=0.0, DR=128, CC=22)
def mha(q, k, v, heads, bias):                                                   # q (B,Tq,d) k,v (B,Tk,d); bias (B,Tq,Tk) or (B,h,Tq,Tk)
    B, Tq, d = q.shape; dh = d // heads; sh = lambda t: t.view(B, -1, heads, dh).transpose(1, 2)
    o = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), attn_mask=(bias if bias.dim() == 4 else bias[:, None]).to(sh(q).dtype)); return o.transpose(1, 2).reshape(B, Tq, d)
class XLayer(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; dp, dr, CC = c["dp"], c["drr"], c["CC"]; dpo = c["dropout"]
        s.pq, s.pk, s.pv, s.po = [nn.Linear(dp, dp) for _ in range(4)]; s.pl1, s.pl2 = nn.LayerNorm(dp), nn.LayerNorm(dp); s.pff = nn.Sequential(nn.Linear(dp, 4 * dp), nn.GELU(), nn.Dropout(dpo), nn.Linear(4 * dp, dp))
        s.rq, s.rk_, s.rv, s.ro = [nn.Linear(dr, dr) for _ in range(4)]; s.rl1, s.rl2 = nn.LayerNorm(dr), nn.LayerNorm(dr); s.rff = nn.Sequential(nn.Linear(dr, 4 * dr), nn.GELU(), nn.Dropout(dpo), nn.Linear(4 * dr, dr))
        s.p2r = nn.Linear(dp, dr); s.dp_ = nn.Dropout(dpo); s.gp = nn.Parameter(torch.zeros(1)); s.gr = nn.Parameter(torch.tensor(2.0))
        s.rgate = nn.Sequential(nn.Linear(2 * CC + 1, 64), nn.GELU(), nn.Linear(64, c["rheads"])); nn.init.zeros_(s.rgate[2].weight); nn.init.constant_(s.rgate[2].bias, 0.0)   # per-head, per-query: how strongly to follow the alignment window
        s.rkey = nn.Sequential(nn.Linear(CC, 32), nn.GELU(), nn.Linear(32, c["rheads"])); nn.init.zeros_(s.rkey[2].weight); nn.init.zeros_(s.rkey[2].bias)          # per-head, per-key: attend to conserved / divergent keys
        s.pkey = nn.Sequential(nn.Linear(2 * CC, 32), nn.GELU(), nn.Linear(32, c["heads"])); nn.init.zeros_(s.pkey[2].weight); nn.init.zeros_(s.pkey[2].bias)
        s.pgate = nn.Sequential(nn.Linear(2 * CC, 32), nn.GELU(), nn.Linear(32, c["heads"])); nn.init.zeros_(s.pgate[2].weight); nn.init.zeros_(s.pgate[2].bias)
    def rbias(s, tmap, vtk, cq, ck, cal, idq, CB):                               # Gaussian window around the aligned token of the other sequence, conservation-aware, per head
        AR = torch.arange(T, device=tmap.device); jj = AR[None, None, :].float(); al = (tmap >= 0)[:, :, None]; win = torch.exp(-((jj - tmap[:, :, None].float()) ** 2) / (2 * s.c["sigma"] ** 2)) * al
        mask = (~vtk)[:, None, None, :] * (-1e4)
        if not CB: return (s.gr * win)[:, None] + mask
        g = s.gr + s.rgate(torch.cat([cq, cal, idq[..., None]], -1)).transpose(1, 2); kb = s.rkey(ck).transpose(1, 2)[:, :, None, :]
        return g[..., None] * win[:, None] + kb + mask
    def side(s, Hq, Hk, vpk, anc, Rq, Rk, vtk, tmap, cinfo, CB):
        c = s.c; B = Hq.shape[0]; cq, ck, cal, idq, pcq, pck = cinfo; tm_ = tmap if c["anchor"] else torch.full_like(tmap, -1)
        pb = (s.gp * anc if c["anchor"] else torch.zeros(B, NP, NP, device=Hq.device))[:, None] + (~vpk)[:, None, None, :] * (-1e4)
        if CB: pb = pb + s.pgate(pcq).transpose(1, 2)[..., None] * anc[:, None] + s.pkey(pck).transpose(1, 2)[:, :, None, :]            # conserved patches: stronger alignment pull, key preference
        cp = s.po(mha(s.pq(Hq), s.pk(Hk), s.pv(Hk), c["heads"], pb)); Hq = s.pl1(Hq + s.dp_(cp)); Hq = s.pl2(Hq + s.dp_(s.pff(Hq)))
        Rq = Rq + s.p2r(cp).repeat_interleave(PL, dim=1)[:, :T]
        rb = s.rbias(tm_, vtk, cq, ck, cal, idq, CB); cr = s.ro(mha(s.rq(Rq), s.rk_(Rk), s.rv(Rk), c["rheads"], rb))
        Rq2 = s.rl1(Rq + s.dp_(cr)); Rq2 = s.rl2(Rq2 + s.dp_(s.rff(Rq2))); return Hq, Rq2
class AddHead(nn.Module):                                                        # additive per-token readout; contributions are exact by construction
    def __init__(s, c, CP):
        super().__init__(); dp, dr, CC = c["dp"], c["drr"], c["CC"]; s.c = c
        s.rv = nn.Sequential(nn.Linear(dr, 128), nn.GELU(), nn.Dropout(c["dropout"]), nn.Linear(128, 1)); s.rg = nn.Linear(dr + (CC if CP else 0), 1); s.CP = CP
        s.pv = nn.Sequential(nn.Linear(dp, 64), nn.GELU(), nn.Linear(64, 1)); s.pg = nn.Linear(dp, 1)
        s.sb = nn.Linear(5, 1); nn.init.zeros_(s.sb.weight); nn.init.zeros_(s.sb.bias)                        # b(EC prior, reveal flag + value): linear skip ...
        s.bb = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1)); nn.init.zeros_(s.bb[2].weight); nn.init.zeros_(s.bb[2].bias)       # ... and a small MLP
    def bias(s, sd): return (s.sb(sd) + s.bb(sd)).squeeze(-1).float()
    def read(s, H, Rt, vp, vt, cons):                                            # -> z (B,), c_tok (B,T) token contributions in z units
        B = Rt.shape[0]; lg = s.rg(torch.cat([Rt, cons.to(Rt.dtype)], -1) if s.CP else Rt).squeeze(-1).float(); lgp = s.pg(H).squeeze(-1).float(); v = s.rv(Rt).squeeze(-1).float(); vpv = s.pv(H).squeeze(-1).float()
        if s.c["add_pool"] == "softmax": w = torch.softmax(lg.masked_fill(~vt, -1e4), 1); wp = torch.softmax(lgp.masked_fill(~vp, -1e4), 1)
        else: w = torch.sigmoid(lg) * vt.float() / s.c["add_n0"]; wp = torch.sigmoid(lgp) * vp.float() / (s.c["add_n0"] / PL)
        c_r = w * v * vt.float(); c_p = wp * vpv * vp.float(); nin = vt[:, :NP * PL].reshape(B, NP, PL).sum(2).clamp(min=1).float()
        c_tok = c_r + (c_p / nin).repeat_interleave(PL, dim=1)[:, :T] * vt.float()                                  # patch p covers tokens [25p, 25p+25); spread over its valid tokens
        wn = w / w.sum(1, keepdim=True).clamp(min=1e-9); vec = torch.einsum("bt,btd->bd", wn.to(Rt.dtype), Rt)
        return c_tok.sum(1), c_tok, vec
def pcf(c, vt, pcf_mask=True):                                                   # token-grid patch pooling (BOS at token 0) of the conservation channels
    cv = c.view(c.shape[0], NP, PL, -1)
    if not pcf_mask: return torch.cat([cv.mean(2), cv.amax(2)], -1)
    m = vt[:, :NP * PL].reshape(c.shape[0], NP, PL, 1); n = m.sum(2).float(); mean = (cv * m).sum(2) / n.clamp(min=1); mx = cv.masked_fill(~m, -1e4).amax(2) * (n > 0)
    return torch.cat([mean, mx], -1)
def galf(cp, tm): return torch.gather(cp, 1, tm.clamp(min=0)[..., None].expand(-1, -1, cp.shape[-1])) * (tm >= 0)[..., None]       # conservation of the aligned partner token
def derive(bt, pcf_mask=True):
    bt["pcA"], bt["pcB"] = pcf(bt["cA"], bt["vtA"], pcf_mask), pcf(bt["cB"], bt["vtB"], pcf_mask); bt["calA"] = galf(bt["cB"], bt["tmapAB"]); bt["calB"] = galf(bt["cA"], bt["tmapBA"]); return bt
def anchors(tm):                                                                  # (B,T) token map A->B -> (B,NP,NP) aligned-token counts on the token patch grid
    AR = torch.arange(T, device=tm.device); al = (tm >= 0).float()[..., None]; sp = F.one_hot((AR // PL).clamp(max=NP - 1), NP).float()[None]; dp_ = F.one_hot((tm.clamp(min=0) // PL).clamp(max=NP - 1), NP).float()
    return torch.einsum("btp,btq->bpq", sp * al, dp_)
def tokmap(m, nq, nk):                                                            # residue map (B,1000) -> token map of the query tokens; valid: query token <= nres_q, partner token <= nres_k
    AR = torch.arange(T, device=m.device); tm = torch.cat([torch.full_like(m[:, :1], -1), torch.where(m[:, :999] >= 0, m[:, :999] + 1, torch.full_like(m[:, :999], -1))], 1)
    ok = (tm >= 1) & (tm <= nk[:, None]) & (AR[None, :] >= 1) & (AR[None, :] <= nq[:, None]); return torch.where(ok, tm, torch.full_like(tm, -1))
def build_batch(HA, HB, RA, RB, cA, cB, nA, nB, mab, mba, ia, ib, ec, rev=None, yB_rev=None, s1A=None, s1B=None, anc_sym=True, pcf_mask=True):
    """Pair tensors of the model.  HA/HB (B,40,640), RA/RB (B,1000,128) cached opt-encoder features, cA/cB (B,1000,22) conservation tracks (token 0 = BOS), nA/nB residue counts (<= 998),
    mab/mba (B,1000) residue maps A->B / B->A (0-based, -1 unaligned), ia/ib (B,1000) identity flags of the aligned residues, ec (B,3) EC prior."""
    dev = HA.device; B = HA.shape[0]; AR = torch.arange(T, device=dev)
    vp = lambda n: (torch.arange(NP, device=dev)[None, :] * PL) <= n[:, None]; vt = lambda n: (AR[None, :] >= 1) & (AR[None, :] <= n[:, None])
    tAB = tokmap(mab.long(), nA, nB); tBA = tokmap(mba.long(), nB, nA)
    an0 = anchors(tAB); afrac = an0.sum((1, 2)) / nA.float().clamp(min=1); an = an0 / (an0.sum(-1, keepdim=True) + 1e-6); anT = an0.transpose(1, 2); anT = anT / (anT.sum(-1, keepdim=True) + 1e-6)
    idq = lambda m: torch.cat([torch.zeros_like(m[:, :1]), m[:, :999]], 1).float()
    rev = torch.zeros(B, device=dev) if rev is None else rev; yB_rev = torch.zeros(B, device=dev) if yB_rev is None else yB_rev
    bt = dict(HA=HA, HB=HB, RA=RA, RB=RB, vpA=vp(nA), vpB=vp(nB), vtA=vt(nA), vtB=vt(nB), aAB=an, aBA=(anT if anc_sym else an.transpose(1, 2)), anc_cnt=an0, afrac=afrac, tmapAB=tAB, tmapBA=tBA, ec=ec, rev=rev, yB_rev=yB_rev,
              s1A=s1A if s1A is not None else torch.zeros(B, device=dev), s1B=s1B if s1B is not None else torch.zeros(B, device=dev), cA=cA.float(), cB=cB.float(), idA=idq(ia), idB=idq(ib))
    return derive(bt, pcf_mask)
def pair_contrib(cA_, cB_, tAB, tBA):                                              # pair contribution in the frame of each member: c_A(i) - c_B(pi(i)) on aligned tokens, c_A(i) alone on unaligned ones
    gat = lambda x, tm: torch.gather(x, 1, tm.clamp(min=0)) * (tm >= 0).float()
    return cA_ - gat(cB_, tAB), cB_ - gat(cA_, tBA)
class PairNet(nn.Module):
    """cfg: see DEFAULT_CFG.  const: dict(MU, SD) of the label (train mean / sd)."""
    def __init__(s, cfg=None, const=None):
        super().__init__(); c = dict(DEFAULT_CFG); c.update(cfg or {}); s.c = c; s.MU, s.SD = float((const or {}).get("MU", 0.0)), float((const or {}).get("SD", 1.0)); dp, dr, CC, DR = c["dp"], c["drr"], c["CC"], c["DR"]
        s.CT = c["cons"] if c["cons_tok"] < 0 else c["cons_tok"]; s.CP = c["cons"] if c["cons_pool"] < 0 else c["cons_pool"]; s.CB = c["cons"] if c["cons_bias"] < 0 else c["cons_bias"]
        s.hin = nn.Sequential(nn.Linear(640, dp), nn.LayerNorm(dp)); s.rin = nn.Sequential(nn.Linear(DR, dr), nn.LayerNorm(dr)); s.rpos = nn.Embedding(T, dr); nn.init.normal_(s.rpos.weight, std=0.02)
        s.cr_in = nn.Sequential(nn.Linear(CC, dr), nn.GELU(), nn.Linear(dr, dr)); s.cp_in = nn.Sequential(nn.Linear(2 * CC, dp), nn.GELU(), nn.Linear(dp, dp))
        for m_ in (s.cr_in[2], s.cp_in[2]): nn.init.zeros_(m_.weight); nn.init.zeros_(m_.bias)
        s.layers = nn.ModuleList([XLayer(c) for _ in range(c["n_cross"])]); s.addh = AddHead(c, s.CP)
        s.mix = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1)); nn.init.zeros_(s.mix[2].weight); nn.init.constant_(s.mix[2].bias, -2.0)       # gate of the label-assisted (reveal) mode
        s.register_buffer("fstd", torch.tensor([float(c["fstd_h"]), float(c["fstd_r"])]))
    def forward(s, bt, want_attn=False):
        c = s.c; xHA, xHB, xRA, xRB = bt["HA"].float(), bt["HB"].float(), bt["RA"].float(), bt["RB"].float()
        if s.training and (c["tok_drop"] > 0 or c["feat_noise"] > 0):                                       # regularisation of the cached encoder inputs (training only)
            if c["feat_noise"] > 0: xHA, xHB = [x + c["feat_noise"] * s.fstd[0] * torch.randn_like(x) for x in (xHA, xHB)]; xRA, xRB = [x + c["feat_noise"] * s.fstd[1] * torch.randn_like(x) for x in (xRA, xRB)]
            if c["tok_drop"] > 0: xRA, xRB = [x * (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) >= c["tok_drop"]).float() for x in (xRA, xRB)]
        HA, HB = s.hin(xHA), s.hin(xHB); pos = s.rpos.weight[None]; RA, RB = s.rin(xRA) + pos, s.rin(xRB) + pos
        cA, cB = bt["cA"], bt["cB"]; pcA, pcB = bt["pcA"], bt["pcB"]
        if s.CT: HA, HB = HA + s.cp_in(pcA), HB + s.cp_in(pcB); RA, RB = RA + s.cr_in(cA), RB + s.cr_in(cB)
        alA, alB = bt["calA"], bt["calB"]; vpA, vpB, vtA, vtB = bt["vpA"], bt["vpB"], bt["vtA"], bt["vtB"]; rev = bt["rev"]; Bn = HA.shape[0]
        if not c["no_cross"]:
            for L in s.layers:
                HA0, HB0, RA0, RB0 = HA, HB, RA, RB
                HA, RA = L.side(HA0, HB0, vpB, bt["aAB"], RA0, RB0, vtB, bt["tmapAB"], (cA, cB, alA, bt["idA"], pcA, pcB), s.CB)
                HB, RB = L.side(HB0, HA0, vpA, bt["aBA"], RB0, RA0, vtA, bt["tmapBA"], (cB, cA, alB, bt["idB"], pcB, pcA), s.CB)
        z0 = torch.zeros(Bn, 2, device=HA.device); zr = ((bt["yB_rev"] - s.MU) / s.SD) * rev; ext = torch.stack([rev, zr], 1); ec = bt["ec"]
        zA, ctA, pA = s.addh.read(HA, RA, vpA, vtA, cA); zB, ctB, pB = s.addh.read(HB, RB, vpB, vtB, cB); b0 = s.addh.bias(torch.cat([ec, z0], 1)); br = s.addh.bias(torch.cat([ec, ext], 1))
        yA0 = s.MU + s.SD * (b0 + zA); yB0 = s.MU + s.SD * (b0 + zB); yAr = s.MU + s.SD * (br + zA)
        delta = yA0 - yB0; anch = bt["yB_rev"] + delta; cos = F.cosine_similarity(pA.detach(), pB.detach(), dim=-1)
        w = torch.sigmoid(s.mix(torch.stack([cos, bt["afrac"], (delta.detach().abs() / s.SD).clamp(max=3), (yAr - yB0).detach().abs() / s.SD, rev], 1)).squeeze(-1)); mixA = torch.where(rev > 0, w * anch + (1 - w) * yAr, yA0)
        return dict(predA=yA0, predB=yB0, predAr=yAr, delta=delta, anchA=anch, mixA=mixA, wmix=w, ctA=ctA, ctB=ctB)
@torch.no_grad()
def attribute(net, bt):
    """no-leak attribution of a batch.  Returns dict: predA / predB (attribution-model optimum of A / B), delta, contrib_A (B,1000) and contrib_B: signed per-residue contributions in label units (index t = residue t, BOS dropped),
    contrib_pair_A / contrib_pair_B: pair contributions in the frame of each member (positive = pushes that sequence's optimum above the other's)."""
    net.eval()
    with torch.autocast(bt["HA"].device.type, dtype=torch.bfloat16): o = net(bt)
    cpA, cpB = pair_contrib(o["ctA"].float(), o["ctB"].float(), bt["tmapAB"], bt["tmapBA"]); SD = net.SD; sl = lambda x: F.pad(x[:, 1:] * SD, (0, 1))
    return dict(predA=o["predA"].float(), predB=o["predB"].float(), delta=o["delta"].float(), contrib_A=sl(o["ctA"].float()), contrib_B=sl(o["ctB"].float()), contrib_pair_A=sl(cpA), contrib_pair_B=sl(cpB))
def load(path, device="cpu"):
    """checkpoint -> (PairNet in eval mode, ckpt dict).  Checkpoints: dict(state, cfg, const)."""
    ck = torch.load(path, map_location="cpu", weights_only=False); net = PairNet(ck["cfg"], ck["const"]); net.load_state_dict(ck["state"], strict=True); return net.to(device).eval(), ck
