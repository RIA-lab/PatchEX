"""Per-residue site heads over frozen ESM-2 features (inference classes).

Head   : ESM-only head (arch mlp / cnn / lstm / tf / linear), outputs 3 logits per residue [any site, catalytic, binding].
FHead  : early-fusion head over [ESM-2 vector ; pool conservation channels ; pool-present flag]; the same weights run with or without a pool.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
class Head(nn.Module):
    def __init__(s, arch="cnn", d=256, layers=4, drop=0.2, k=5, naux=0, ctxfeat=False):
        super().__init__(); s.arch = arch; s.naux = naux; s.ctxfeat = ctxfeat; nin = 640
        s.ln = nn.LayerNorm(640); s.drop = nn.Dropout(drop); no = 3 + naux
        if arch == "linear": s.out = nn.Linear(640 + 2 * ctxfeat, no)
        else:
            s.inp = nn.Linear(640 + 2 * ctxfeat, d)
            if arch == "mlp": s.body = nn.Sequential(nn.GELU(), nn.Dropout(drop), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop))
            elif arch == "cnn":
                s.convs = nn.ModuleList([nn.Conv1d(d, d, k, padding=(k // 2) * (2 ** (i % 4)), dilation=2 ** (i % 4)) for i in range(layers)])
                s.pw = nn.ModuleList([nn.Conv1d(d, d, 1) for _ in range(layers)]); s.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            elif arch == "lstm": s.rnn = nn.LSTM(d, d // 2, num_layers=layers, bidirectional=True, batch_first=True, dropout=drop if layers > 1 else 0)
            elif arch == "tf":
                s.conv = nn.Conv1d(d, d, 7, padding=3, groups=d // 8 if d % 8 == 0 else 1)
                el = nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu"); s.enc = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
            s.fin = nn.LayerNorm(d); s.out = nn.Linear(d, no)
    def forward(s, X, m, pos=None, lg=None):
        x = s.drop(s.ln(X))
        if s.ctxfeat: x = torch.cat([x, pos[..., None], lg[:, None, None].expand(-1, x.shape[1], 1)], -1)
        if s.arch == "linear": return s.out(x)
        h = s.inp(x)
        if s.arch == "mlp": h = s.body(h)
        elif s.arch == "cnn":
            for c, p, l in zip(s.convs, s.pw, s.lns):
                z = F.gelu(c((l(h) * m[..., None]).transpose(1, 2))); z = p(F.dropout(z, s.drop.p, s.training)).transpose(1, 2); h = h + z
        elif s.arch == "lstm":
            ln = m.sum(1).cpu(); pk = nn.utils.rnn.pack_padded_sequence(h, ln, batch_first=True, enforce_sorted=False)
            o, _ = s.rnn(pk); h = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=h.shape[1])[0]
        elif s.arch == "tf":
            h = h + s.conv((h * m[..., None]).transpose(1, 2)).transpose(1, 2); h = s.enc(h, src_key_padding_mask=~m)
        return s.out(s.fin(h) if s.arch != "linear" else h)

class FHead(nn.Module):
    def __init__(s, nf, arch="mlp", d=512, layers=3, drop=0.3, k=5, pdim=64, ctxfeat=True):
        super().__init__(); s.arch = arch; s.ctxfeat = ctxfeat; s.drop = nn.Dropout(drop); s.ln = nn.LayerNorm(640)
        s.pp = nn.Sequential(nn.Linear(nf + 1, pdim), nn.GELU(), nn.Linear(pdim, pdim), nn.GELU())
        s.core = Head(arch, d, layers, drop, k, 0, False); s.core.inp = nn.Linear(640 + pdim + 1 + 2 * ctxfeat, d)
    def forward(s, X, m, pos, lg, Pf, fl):
        c = s.core; x = s.drop(s.ln(X)); z = s.pp(torch.cat([Pf, fl], -1)) * fl
        parts = [x, z, fl] + ([pos[..., None], lg[:, None, None].expand(-1, x.shape[1], 1)] if s.ctxfeat else [])
        h = c.inp(torch.cat(parts, -1))
        if c.arch == "mlp": h = c.body(h)
        elif c.arch == "cnn":
            for cv, p, l in zip(c.convs, c.pw, c.lns):
                zz = F.gelu(cv((l(h) * m[..., None]).transpose(1, 2))); zz = p(F.dropout(zz, c.drop.p, s.training)).transpose(1, 2); h = h + zz
        return c.out(c.fin(h))
