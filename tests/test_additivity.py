#!/usr/bin/env python3
"""Self-contained check (no data needed): the attribution readout is exactly additive, delta = SD * (sum contrib_A - sum contrib_B), and the checkpoint format loads.  usage: python tests/test_additivity.py [weights/stage2/topt_0.pt]"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex import attribution as ATT
torch.manual_seed(0); B = 3; T = ATT.T
net, ck = (ATT.load(sys.argv[1]) if len(sys.argv) > 1 else (ATT.PairNet(dict(), dict(MU=50.0, SD=18.0)).eval(), None))
mk = lambda: (torch.randn(B, 40, 640), torch.randn(B, 1000, 128), torch.randn(B, 1000, 22))
HA, RA, cA = mk(); HB, RB, cB = mk(); nA = torch.tensor([300, 500, 998]); nB = torch.tensor([310, 480, 900]); mab = torch.full((B, 1000), -1); mba = torch.full((B, 1000), -1)
for b in range(B):
    n = min(int(nA[b]), int(nB[b])) - 20; mab[b, :n] = torch.arange(n) + 5; mba[b, 5:5 + n] = torch.arange(n)
ia = torch.zeros(B, 1000); ib = torch.zeros(B, 1000); ec = torch.zeros(B, 3)
bt = ATT.build_batch(HA, HB, RA, RB, cA, cB, nA, nB, mab, mba, ia, ib, ec)
with torch.no_grad(): o = net(bt)
err = (o["delta"] - net.SD * (o["ctA"].sum(1) - o["ctB"].sum(1))).abs().max().item(); print("max |delta - SD*(sum cA - sum cB)| = %.2e (label units)" % err); assert err < 1e-3
out = ATT.attribute(net, bt); print("contrib_pair shape", tuple(out["contrib_pair_A"].shape)); print("OK")
