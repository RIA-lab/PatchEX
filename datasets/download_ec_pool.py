#!/usr/bin/env python3
"""Download the EC pool (all UniProtKB sequences annotated with a level-4 EC number) as one FASTA file per EC.

    python datasets/download_ec_pool.py 3.2.1.4                      # -> datasets/ec_pools/3.2.1.4.fasta
    python datasets/download_ec_pool.py 3.2.1.4 2.4.1.281 --out my_pools/
    python datasets/download_ec_pool.py --ec_list ecs.txt            # one EC per line
    python datasets/download_ec_pool.py 3.2.1.4 --check              # only report the number of UniProtKB entries

The pools used in the paper (UniProt release 2026_04, 3,260 ECs, 14 GB) are distributed separately from the code; this script builds the same kind of file for any EC you need (default output directory: datasets/ec_pools/, which infer.py looks in).
Source: https://rest.uniprot.org/uniprotkb/stream?query=ec:<EC>&format=fasta (fallback: the paginated `search` endpoint).  The output is UniProt's own FASTA (sp|/tr| headers, fragments included, no de-duplication),
which is the format the conservation module expects.  The record count is checked against UniProt's X-Total-Results, files are written atomically (an interrupted run leaves no half file), an existing non-empty file is skipped
(use --force to replace it), and every run is appended to <out>/manifest.csv and <out>/source.json.  Needs internet access (standard library only).  Pools of large ECs are big (e.g. 1.1.1.1: 40,000 sequences, 20 MB)."""
import argparse, csv, gzip, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
BASE = "https://rest.uniprot.org/uniprotkb"; UA = "python-urllib/3 (PatchEX EC pool download)"; PAGE = 500
EC4 = re.compile(r"^\d{1,2}\.\d{1,3}\.\d{1,3}\.(\d{1,4}|n\d{1,4})$")          # level-4 EC number (preliminary numbers such as 3.4.21.n1 included)
def request(url, timeout=600, retries=6, backoff=5.0):
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"}), timeout=timeout) as r:
                raw = r.read()
                for _ in range(3):                      # the stream endpoint may gzip the payload twice
                    if raw[:2] != b"\x1f\x8b": break
                    raw = gzip.decompress(raw)
                return raw, r.headers
        except urllib.error.HTTPError as e:
            last = e
            if 400 <= e.code < 500 and e.code != 429: raise
            time.sleep(max(backoff * 2 ** i, float(e.headers.get("Retry-After", 0) or 0) if e.code == 429 else 0))
        except Exception as e:
            last = e; time.sleep(backoff * 2 ** i)
    raise last
def expected_count(ec):
    _, h = request(f"{BASE}/search?" + urllib.parse.urlencode({"query": f"ec:{ec}", "format": "list", "size": 1}), 120, 5); n = h.get("X-Total-Results"); return (int(n) if n is not None else None), h
def count(data): return data.count(b"\n>") + (1 if data.startswith(b">") else 0)
def fetch(ec, path, exp, sleep):
    """-> (status, n, note).  Stream endpoint first, paginated search as fallback."""
    part = path + ".part"; note = ""; got = None
    try:
        data, _ = request(f"{BASE}/stream?" + urllib.parse.urlencode({"query": f"ec:{ec}", "format": "fasta"}), 1800, 4); open(part, "wb").write(data); got = count(data)
    except Exception as e: note = f"stream failed ({type(e).__name__}); used paged"
    if got is None or (exp is not None and got != exp):
        note = note or f"stream gave {got} of {exp}; used paged"
        try:
            url = f"{BASE}/search?" + urllib.parse.urlencode({"query": f"ec:{ec}", "format": "fasta", "size": PAGE}); got = 0
            with open(part, "wb") as fh:
                while url:
                    data, h = request(url, 600, 6); fh.write(data); got += count(data); url = None
                    for p in (h.get("Link") or "").split(","):
                        if 'rel="next"' in p and "<" in p: url = p[p.index("<") + 1:p.index(">")]
                    time.sleep(sleep)
        except Exception as e:
            if os.path.exists(part): os.remove(part)
            return "failed", 0, f"{note}; paged failed ({type(e).__name__}: {e})"
    if got == 0:
        if os.path.exists(part): os.remove(part)
        return "empty", 0, "no FASTA records"
    if exp is not None and got != exp:
        os.remove(part); return "failed", got, f"count mismatch: got {got}, expected {exp}"
    os.replace(part, path); return "ok", got, note
def main():
    here = os.path.dirname(os.path.abspath(__file__)); p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ec", nargs="*", help="level-4 EC number(s), e.g. 3.2.1.4"); p.add_argument("--ec_list", default="", help="text file with one EC number per line"); p.add_argument("--out", default=os.path.join(here, "ec_pools"))
    p.add_argument("--check", action="store_true", help="only report the number of UniProtKB entries"); p.add_argument("--force", action="store_true"); p.add_argument("--sleep", type=float, default=0.5, help="pause between requests (s)"); a = p.parse_args()
    ecs = list(a.ec) + ([l.strip() for l in open(a.ec_list) if l.strip() and not l.startswith("#")] if a.ec_list else [])
    if not ecs: p.error("give at least one EC number")
    bad = [e for e in ecs if not EC4.match(e)]
    if bad: p.error(f"not level-4 EC numbers (need four fields, e.g. 3.2.1.4): {bad}")
    os.makedirs(a.out, exist_ok=True); rows = []; rel = None; fail = 0
    for ec in dict.fromkeys(ecs):
        path = os.path.join(a.out, f"{ec}.fasta")
        if os.path.exists(path) and os.path.getsize(path) > 0 and not a.force and not a.check: print(f"{ec}: exists, skipped"); continue
        try: exp, hdr = expected_count(ec); rel = rel or hdr
        except Exception as e: print(f"{ec}: count query failed: {type(e).__name__}: {e}"); fail += 1; continue
        if a.check: print(f"{ec}: {exp} UniProtKB entries"); continue
        time.sleep(a.sleep)
        if exp == 0: st, n, note = "empty", 0, "no UniProtKB entries for this EC"
        else: st, n, note = fetch(ec, path, exp, a.sleep)
        print(f"{ec}: {st} {n} sequences {note}".rstrip(), flush=True); fail += st == "failed"; rows.append((ec, n, os.path.getsize(path) if st == "ok" else 0, st, note))
    if rows:
        mf = os.path.join(a.out, "manifest.csv"); new = not os.path.exists(mf)
        with open(mf, "a", newline="") as fh:
            w = csv.writer(fh)
            if new: w.writerow(["ec", "n_sequences", "n_bytes", "status", "note"])
            w.writerows(rows)
        sj = os.path.join(a.out, "source.json"); doc = json.load(open(sj)) if os.path.exists(sj) else {"runs": []}
        doc.setdefault("runs", []).append(dict(fetched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), uniprot_release=(rel or {}).get("X-UniProt-Release"), uniprot_release_date=(rel or {}).get("X-UniProt-Release-Date"),
                                               ecs=[r[0] for r in rows], endpoint=f"{BASE}/stream?query=ec:<EC>&format=fasta", script="datasets/download_ec_pool.py")); json.dump(doc, open(sj, "w"), indent=2)
    sys.exit(1 if fail else 0)
if __name__ == "__main__": main()
