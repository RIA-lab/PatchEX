#!/usr/bin/env python3
"""Download the PatchEX weights from the GitHub release and unpack them into <repo>/weights (the default location PatchEX looks in).

  python scripts/download_weights.py                  # default model: opt seed 43 (Topt and pHopt) + attribution + site + warning modules (~1.7 GB)
  python scripts/download_weights.py --ensemble       # also the other four opt seeds, needed for `infer.py --ensemble` / PatchEX(task, ensemble=True) (~7.5 GB in total)
  python scripts/download_weights.py --tasks topt     # only Topt;   --tag v1.0   release tag;   --out DIR   target directory

Every file is checked against SHA256SUMS of the release; files that are already present and correct are skipped.  Standard library only."""
import argparse, hashlib, os, sys, tarfile, urllib.request
REPO = "RIA-lab/PatchEX"
def fetch(url, dst):
    tmp = dst + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b); done += len(b)
            if total: print(f"\r  {os.path.basename(dst)} {done / 2**20:7.0f} / {total / 2**20:.0f} MiB", end="", flush=True)
    os.replace(tmp, dst); print()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--tag", default="v1.0"); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights"))
    ap.add_argument("--tasks", nargs="+", default=["topt", "phopt"], choices=["topt", "phopt"]); ap.add_argument("--ensemble", action="store_true", help="download all five opt seeds (default: seed 43 only)"); a = ap.parse_args()
    base = f"https://github.com/{REPO}/releases/download/{a.tag}"; os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, ".download"); os.makedirs(cache, exist_ok=True)
    fetch(f"{base}/SHA256SUMS", f"{cache}/SHA256SUMS"); sums = dict(reversed(l.split()) for l in open(f"{cache}/SHA256SUMS").read().splitlines() if l.strip())
    seeds = (42, 43, 44, 45, 46) if a.ensemble else (43,); want = [f"opt_{t}_s{s}.pt" for t in a.tasks for s in seeds] + ["attribution.tar", "sites.tar", "warning.tar"]
    for n in want:
        if n not in sums: sys.exit(f"{n} is not part of release {a.tag}")
        final = os.path.join(a.out, "opt", n[4:]) if n.startswith("opt_") else None
        if final and os.path.exists(final) and sha(final) == sums[n]: print("ok (present)", final); continue
        if n.endswith(".tar") and os.path.exists(f"{cache}/{n}.done") and open(f"{cache}/{n}.done").read() == sums[n]: print("ok (present)", n); continue
        dst = f"{cache}/{n}"; fetch(f"{base}/{n}", dst)
        if sha(dst) != sums[n]: sys.exit(f"checksum mismatch for {n}; delete {dst} and retry")
        if final: os.makedirs(os.path.dirname(final), exist_ok=True); os.replace(dst, final)
        else:
            with tarfile.open(dst) as t: t.extractall(a.out)
            open(f"{cache}/{n}.done", "w").write(sums[n]); os.remove(dst)
    print("weights in", a.out)
main()
