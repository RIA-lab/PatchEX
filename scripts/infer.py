#!/usr/bin/env python3
"""PatchEX inference.

  python scripts/infer.py --task Topt --seq MKV... [--ec_pool pool.fasta] [--ec 3.2.1.4] [--reference MKI...] --out results/

Input   --task Topt|pHopt          which optimum to predict
        --seq SEQUENCE | --fasta FILE   the sequence(s) to predict (a FASTA file may hold several; they are processed one by one)
        --ec_pool FASTA            (optional) sequences of the enzyme's EC class (download with datasets/download_ec_pool.py); with --ec alone the downloaded pool of that EC (datasets/ec_pools/<EC>.fasta) is used; enables pool conservation, the pool-based warning and the fused site predictor
        --ec EC                    (optional) EC number for the EC prior (default: read from the pool file name, e.g. 3.2.1.4.fasta)
        --ensemble                 (optional) average the five opt seeds for a more accurate optimum (about 5x the optimum-predictor time)
        --reference SEQ | --reference_fasta FILE   (optional) reference sequence for the residue attribution (a homolog, wild type, design parent ...)
Output  <out>/<name>/prediction.json     optimum, warning (class + sites that may be damaged), conserved catalytic / binding sites, attribution summary
        <out>/<name>/residues.csv        one row per residue: site probabilities, predicted site, damage tier, conservation, attribution (if a reference was given)
        <out>/<name>/conserved_sites.csv predicted catalytic / binding residues
        <out>/<name>/attribution.png     attribution per residue with the predicted sites and damage warnings marked
Needs MMseqs2 for --ec_pool / --reference (conda install -c bioconda mmseqs2, or set MMSEQS=/path/to/mmseqs).  A GPU is used when available."""
import argparse, os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patchex import PatchEX
from patchex.conservation.pool import read_fasta
from patchex.paths import EC_POOLS
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="Topt or pHopt"); p.add_argument("--seq", default=""); p.add_argument("--fasta", default=""); p.add_argument("--ec_pool", default=""); p.add_argument("--ec", default="")
    p.add_argument("--reference", default=""); p.add_argument("--reference_fasta", default=""); p.add_argument("--out", default="patchex_out"); p.add_argument("--device", default=None); p.add_argument("--threads", type=int, default=8)
    p.add_argument("--site_threshold", type=float, default=0.3, help="probability above which a residue is reported as a catalytic / binding site"); p.add_argument("--no_figure", action="store_true"); p.add_argument("--ensemble", action="store_true", help="average the five opt seeds (higher accuracy of the predicted optimum; the attribution always uses the default-seed encoder)"); p.add_argument("--cache_dir", default=None)
    a = p.parse_args()
    seqs = read_fasta(a.fasta) if a.fasta else ({"query": a.seq} if a.seq else {})
    if not seqs: p.error("give --seq or --fasta")
    ref = a.reference or (next(iter(read_fasta(a.reference_fasta).values())) if a.reference_fasta else None)
    pool = a.ec_pool
    if not pool and a.ec:                                              # --ec alone: use the shipped pool of that EC if there is one
        cand = f"{EC_POOLS}/{a.ec}.fasta"
        if os.path.exists(cand) and os.path.getsize(cand) > 0: pool = cand; print("using EC pool", cand)
        else: print(f"note: no pool for EC {a.ec} in {EC_POOLS} - download it with: python datasets/download_ec_pool.py {a.ec}   (continuing without a pool)")
    px = PatchEX(a.task, device=a.device, threads=a.threads, cache_dir=a.cache_dir, ensemble=a.ensemble)
    for name, s in seqs.items():
        r = px.predict(s, ec_pool=pool or None, ec=a.ec or None, reference=ref, site_threshold=a.site_threshold, name=name)
        od = r.save(os.path.join(a.out, re.sub(r"[^A-Za-z0-9_.-]", "_", name)), name=name, figure=not a.no_figure)
        w = r.warning; print(f"\n=== {name}  (L={r.length}, {r.task})")
        print(f"predicted {r.optimum_name}: {r.optimum:.2f}{'' if r.optimum_unit == 'pH' else ' ' + r.optimum_unit}   [{r.n_opt_models} opt model{'s' if r.n_opt_models > 1 else ''}{'' if r.optimum_sd is None else f', sd between seeds {r.optimum_sd:.2f}'}; conservation input: {r.evidence['conservation_inputs']}]")
        print(f"warning ({w['mode']}): {w['summary']['text']}")
        print(f"conserved sites ({r.sites['mode']}): {r.sites['n_catalytic']} catalytic, {r.sites['n_binding']} binding")
        for e in r.sites["conserved_sites"][:30]: print(f"   {e['type']:<9} {e['residue']}{e['position']}  p_cat={e['p_catalytic']:.2f} p_bind={e['p_binding']:.2f}")
        if r.attribution:
            at = r.attribution; top = r.residues.reindex(r.residues.attribution.abs().sort_values(ascending=False).index).head(10)
            print(f"attribution vs reference (identity {at['identity_pct']}%, opt difference {at['predicted_difference_opt']:+.2f}); top residues: " + ", ".join(f"{x.aa}{x.pos}({x.attribution:+.2f})" for x in top.itertuples()))
        for n in r.notes: print("note:", n)
        print("written to", od)
if __name__ == "__main__": main()
