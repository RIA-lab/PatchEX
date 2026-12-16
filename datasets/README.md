# PatchEX datasets

| dir | content | rows |
|---|---|---|
| `site/` | **site dataset**: `enzymes.csv` (sequence, EC, split, homology flags, pool statistics), `sites.csv` (76,971 annotated functional residues: 20,536 catalytic, 54,716 binding, 1,719 other; source M-CSA / UniProt, evidence tier), `splits/*.txt` (train / val / test accession lists and the evaluation subsets), `statistics.json`, `dataset.md` (construction, split rules, caveats) | 7,785 labelled enzymes (3,560 train / 1,576 val / 2,649 test) |
| `topt/topt.csv` | **Topt dataset** (PatchET release): `accession, ec, organism, sequence, label (Topt in C), split, seq_id, ec3` | 10,371 (8,347 / 987 / 1,037), 2,932 ECs |
| `phopt/phopt.csv` | **pHopt dataset** (EpHod release, identical splits): same columns, label = pHopt | 9,855 (7,124 / 760 / 1,971) |
| `pairs/` | **pair dataset** for the attribution module: `pairs_{topt,phopt}.csv` (two enzymes of the same level-4 EC with BRENDA optima differing by >= 5 C / 0.5 pH, enzyme-level homology-aware split, `eval_safe` = no member in the stage-1 training set), `enzymes.csv` (sequences), `exclude_*.txt` | Topt 19,934 pairs (10,219 / 1,709 / 8,006); pH 24,281 pairs (14,007 / 1,423 / 8,851); 5,724 enzymes |
| `download_ec_pool.py` | downloads EC pools from UniProt (see below); output goes to `ec_pools/` (git-ignored) | |

**Features are not part of the datasets.**  The trainers compute everything they need from these raw files (ESM-2 features, conservation features from the EC pools, pair alignments, encoder features) into a work directory on the first run; see the README, section 4.  A pre-computed copy (`derived_data/`: conservation tracks of the Topt/pHopt/pair sequences, the site pool feature table, pair alignments; 0.8 GB) is distributed separately to skip the slow EC-pool step.

Splits are homology-aware (MMseqs2 clusters at 30 % identity move together); the pair split is at enzyme level (no enzyme in two splits).  Validation selects every model; test is evaluated once.

**EC pools** (one FASTA per level-4 EC, all UniProtKB sequences annotated with it, in UniProt's own format) are the input of the conservation module.  They are too large for git (the 3,260 pools of the paper take 14 GB, UniProt release 2026_04) and are
distributed separately as `ec_pools/`.  To get the pool of any EC:
```bash
python datasets/download_ec_pool.py 3.2.1.4 [2.4.1.281 ...]      # -> datasets/ec_pools/<EC>.fasta   (--ec_list FILE, --out DIR, --check, --force)
```
It streams `https://rest.uniprot.org/uniprotkb/stream?query=ec:<EC>`, checks the record count, writes atomically, skips existing files and logs the UniProt release in `manifest.csv` / `source.json` (standard library only).  Newer UniProt releases contain more sequences than the paper's pools; results
can differ slightly.  You can also use your own family sequences as a pool.  

**Sources / terms.** Topt: PatchET release (MIT).  pHopt: EpHod release.  Pair labels: BRENDA (optima whose comment is not an assay condition; see the paper).  Site labels: UniProt features and M-CSA.  Check the licences of these resources before redistributing the data.
