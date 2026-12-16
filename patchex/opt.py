"""Stage-1 PatchEX with a RESIDUE-LEVEL feature stream (PEXR).

  residue-level injection : conservation channels modulate / are added to the ESM token features (per residue), before anything else
  patch stream            : PatchET's inner backbone, unchanged: flatten-linear over the 25 residue features of a patch (so the injected residue-level
                            information, incl. conservation, is preserved in the patch embedding) + patch transformer + softmax gating
  residue stream          : residue tokens (local dilated convolutions) enriched with the patch context broadcast back to the residues
  inter stage             : PatchET's inter-patch heads on the patch tokens (sum / max pooling) + attention pooling over the residue stream; both go to the
                            residual dense blocks and the scalar head
encode() returns the two feature maps used by the attribution module (the part before the scalar prediction head)."""
import torch, torch.nn as nn, torch.nn.functional as F
from .patchet.patchet_backbone import PatchIntraBackbone      # PatchET backbone (MIT licence, see patchet/LICENSE)


class ResBlock(nn.Module):
    def __init__(s, d, k=5, dil=1, drop=0.1):
        super().__init__(); s.ln = nn.LayerNorm(d); s.c1 = nn.Conv1d(d, d, k, padding=dil * (k // 2), dilation=dil); s.c2 = nn.Conv1d(d, d, 1); s.dp = nn.Dropout(drop)
    def forward(s, x):                                           # (B,T,d)
        y = s.ln(x).transpose(1, 2); y = s.c2(F.gelu(s.c1(y))).transpose(1, 2); return x + s.dp(y)


class NetR(nn.Module):
    def __init__(s, a, cdim, ymean=0.0):
        super().__init__()
        s.a = a; tw = a.target_window; ctx = 1000; P = ctx // a.patch_len; s.P = P; s.tw = tw; s.cdim = cdim; dr = a.dr; rk = a.rk; s.dr = dr; s.rk = rk
        s.rf = getattr(a, "rfuse", "none")
        if cdim and s.rf in ("add", "both"):
            s.cadd = nn.Sequential(nn.Linear(cdim, 128), nn.GELU(), nn.Linear(128, 640)); nn.init.zeros_(s.cadd[2].weight); nn.init.zeros_(s.cadd[2].bias)
        if cdim and s.rf in ("film", "both"):
            s.cfilm = nn.Sequential(nn.Linear(cdim, 128), nn.GELU(), nn.Linear(128, 2 * 640)); nn.init.zeros_(s.cfilm[2].weight); nn.init.zeros_(s.cfilm[2].bias)
        s.intra_conv = nn.Conv1d(640, tw, kernel_size=a.patch_len, stride=a.patch_len)
        s.intra = PatchIntraBackbone(c_in=P, context_window=ctx, target_window=tw, patch_len=a.patch_len, stride=a.patch_len, max_seq_len=ctx,
                                     n_layers=a.n_layers, d_model=a.d_model, dropout=a.dropout, head_dropout=a.head_dropout)
        f = a.fusion
        s.fp, s.fg = "patchcat" in f, "gate" in f                                       # optional patch-level fusion on top (as in the earlier model)
        if cdim and s.fp: s.pc = nn.Sequential(nn.Linear(2 * cdim, 128), nn.GELU(), nn.Linear(128, tw)); nn.init.zeros_(s.pc[2].weight); nn.init.zeros_(s.pc[2].bias)
        if cdim and s.fg: s.gate = nn.Linear(2 * cdim, tw); nn.init.zeros_(s.gate.weight); nn.init.zeros_(s.gate.bias)
        s.r_in = nn.Linear(640, dr); s.r_ln = nn.LayerNorm(dr); s.r_blocks = nn.ModuleList([ResBlock(dr, 5, d, a.dropout) for d in (1, 2, 4)[:a.res_layers]])
        s.p2r = nn.Linear(tw, dr); s.r_out_ln = nn.LayerNorm(dr)
        k = 2 * a.inter_kernel + 1
        s.inter_conv = nn.Conv1d(tw, tw, kernel_size=k, padding=a.inter_kernel)
        s.inter = nn.ModuleList([nn.Conv1d(tw, tw, kernel_size=k, padding=a.inter_kernel) for _ in range(a.n_heads_inter)])
        s.r_att = nn.Linear(dr, rk)
        D = tw * 2 * a.n_heads_inter + rk * 2 * dr; s.D = D
        s.rd = nn.ModuleList([nn.Linear(D, D) for _ in range(a.n_rd)]); s.head = nn.Linear(D, 1)
        if getattr(a, "ec_prior", False): s.ecp = nn.Linear(3, D); nn.init.zeros_(s.ecp.weight); nn.init.zeros_(s.ecp.bias)
        s.head.bias.data.fill_(float(ymean))

    def patch_cons(s, c):
        B = c.shape[0]; c = c.view(B, s.P, s.a.patch_len, -1); return torch.cat([c.mean(2), c.amax(2)], -1)

    def inject(s, x, c):
        if c is None or s.rf == "none" or not s.cdim: return x
        x = x.float(); c = c.float()
        if s.rf in ("film", "both"): g, b = s.cfilm(c).chunk(2, -1); x = x * (1 + torch.tanh(g)) + b
        if s.rf in ("add", "both"): x = x + s.cadd(c)
        return x

    def encode(s, x, c, m):
        """x (B,1000,640) ESM tokens, c (B,1000,C) conservation (or None), m (B,1000) bool residue-token mask. -> patch tokens (B,P,tw), residue tokens (B,1000,dr)"""
        x1 = s.inject(x, c)
        pi = s.intra_conv(x1.transpose(1, 2)).transpose(1, 2)
        h = F.softmax(s.intra(x1), dim=-1) * pi
        if c is not None and s.cdim and (s.fp or s.fg):
            pcn = s.patch_cons(c.float())
            if s.fp: h = h + s.pc(pcn).to(h.dtype)
            if s.fg: h = h * (1 + torch.sigmoid(s.gate(pcn)).to(h.dtype) - 0.5)
        r = s.r_ln(s.r_in(x1))
        for b in s.r_blocks: r = b(r)
        r = s.r_out_ln(r + s.p2r(h).repeat_interleave(s.a.patch_len, dim=1)) * m[..., None]
        return h, r

    def pool(s, h, r, m, ecf=None):
        ht = h.transpose(1, 2); pv = s.inter_conv(ht); sums, maxs = [], []
        for lay in s.inter:
            w = F.softmax(lay(ht), dim=-1); sums.append((pv * w).sum(-1)); maxs.append((pv * w).amax(-1))
        lg = s.r_att(r).masked_fill(~m[..., None], -1e4); w = F.softmax(lg.float(), dim=1).to(r.dtype)        # attention over residues, one distribution per head
        rs = torch.einsum("btk,btd->bkd", w, r).flatten(1); rm = (r[:, :, None, :] * w[..., None]).masked_fill(~m[:, :, None, None], -1e4).amax(1).flatten(1)
        z = torch.cat(sums + maxs + [rs, rm], 1)
        if ecf is not None and hasattr(s, "ecp"): z = z + s.ecp(ecf)
        return z

    def head_from_z(s, z):
        for l in s.rd: z = z + F.leaky_relu(l(z))
        return s.head(z).squeeze(-1)

    def forward(s, x, c, m, ecf=None):
        h, r = s.encode(x, c, m); return s.head_from_z(s.pool(h, r, m, ecf))


def build_args(**kw):
    """architecture hyper-parameters of the released opt model (PatchEX-R); the checkpoint stores its own copy."""
    import argparse
    d = dict(target_window=640, patch_len=25, n_layers=3, d_model=640, dropout=0.2, head_dropout=0.1, rfuse="both", fusion="gate+patchcat", dr=128, rk=4, res_layers=2, inter_kernel=2, n_heads_inter=4, n_rd=4, ec_prior=True)
    d.update(kw); return argparse.Namespace(**d)
def load_r(path, device):
    import argparse
    ck = torch.load(path, map_location="cpu", weights_only=False); a = argparse.Namespace(**ck["config"]); net = NetR(a, ck["cdim"])
    net.load_state_dict(ck["state"]); return net.to(device), ck
