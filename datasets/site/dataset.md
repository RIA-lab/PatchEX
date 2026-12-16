# Conserved-region dataset

Stand-alone dataset for developing and evaluating the **conserved-region inference module** of PatchEX
(pool-based module in `../conserve/`, pool-free ESM branch in `../conserve_esm/`).
Built 2026-12-04 by `build_dataset.py`; every number below is in `data/statistics.json`.

**One sentence:** 7,785 enzymes, each with a UniProt sequence, a level-4 EC and (when it exists) the UniProt EC pool of that EC,
and residue-level functional-site labels (active / binding / other); enzymes are split by EC family into train / val / test so that
test families are never seen in training or tuning.

## 1. Data usage rules

| split | enzymes | use | never use for |
|---|---:|---|---|
| **train** | 3,560 | fit every learned component (stacker, ESM head, normalisation tables) | model selection |
| **val** | 1,576 | early stopping, hyper-parameters, ablations, feature choices | final numbers |
| **test** | 2,649 | **final reporting only** | any tuning (state it if you ever do) |

- Every enzyme has at least one annotated site. 3,860 live UniProt enzymes with **no** annotated site are *excluded*: UniProt/M-CSA list
  no site for them, which does not make their residues negatives.
- Unannotated residues of the included enzymes are treated as negatives, but they are not confirmed non-sites (labels are incomplete),
  so AP and precision are lower bounds; compare methods rather than reading absolute values.
- Report the whole test set plus the subsets in section 4. The headline claim is `test_remote30` (<30% identity to every train
  enzyme), under the `id50` tier (pool hits above 50% identity to the query removed, judged on the alignment to the pool
  representative).

## 2. Contents

```
conserved_region_dataset/
  dataset.md            this file
  build_dataset.py      rebuilds everything below from the project tables
  data/enzymes.csv      one row per enzyme (7,785)
  data/sites.csv        one row per labelled residue (76,971)
  data/splits/*.txt     accession lists
  data/statistics.json  all numbers quoted here
  pools -> ../ec_pools  UniProt EC pools (FASTA per level-4 EC; manifest.csv = status and size)
  work/                 all-vs-all homology search (all_vs_all.m8) used for the leakage audit
```

`enzymes.csv` columns: `accession, sequence, length, organism, uniprot_status` (reviewed / unreviewed), `ec` (label EC; the pool EC when a
pool exists), `ec3`, `all_ec`, `ec_pool`, `pool_fasta`, `pool_n_sequences`, `n_pool_hits` (non-self pool homologs covering >=50% of the query),
`has_pool_signal` (>=2 such hits), `labeled` (always True; kept for script compatibility), `n_sites, n_catalytic, n_binding, n_other,
n_curated_sites`, `split`, `split_key`, `split_basis`, `max_id_to_train_any` / `max_id_to_train_cov50` (highest local-alignment identity to
any train enzyme; empty for train), `remote30_vs_train`, `remote50_vs_train`, `esm_seq_id` (key into `../esm_cache`),
`sequence_matches_resolved`.

`sites.csv` columns: `accession, pos` (1-based), `residue`, `role` (catalytic / binding / other), `mechanism` (M-CSA role text),
`source` (uniprot / mcsa / both), `ligand`, `evidence_tier` (manual / automatic / none; blank for M-CSA-only), `eco`, `feature_type`,
`mcsa_id`, `curated`, `split`. Each row was re-checked: the position is inside the sequence and the residue letter equals the
sequence (0 failures).

## 3. Sources

| item | source | notes |
|---|---|---|
| enzymes | the 11,645 enzymes of the project's three property datasets that are still live in UniProtKB, restricted to those with >=1 annotated site | 1,514 retired accessions have no annotations and 3,860 live enzymes have no annotated site |
| sequences | live UniProtKB sequence of the accession | identical to `../audit/sequences_resolved.csv` for all 7,785 |
| EC | level-4 EC from the source datasets / BRENDA, else the UniProt EC | primary EC = first EC that has a pool |
| pools | UniProtKB REST `ec:<EC>` (release 2026_04), one FASTA per EC, unmodified | 3,260 non-empty pools; 94 ECs empty; pools are ~98.5% unreviewed (TrEMBL) |
| site labels | UniProtKB `Active site`, `Binding site`, `Site` features (metal / nucleotide / calcium binding are folded into `Binding site` by the current schema) + **M-CSA** catalytic residues | M-CSA cache `EnzymeDesign/archived/mcsa_census`; its release date is not recorded in the build script |
| evidence | UniProt ECO codes; `curated` = manual evidence or M-CSA | 59,757 of 76,971 positions are curated |

## 4. Division

**Rule.** Split key = level-3 EC of the enzyme's EC, so every level-4 EC of a level-3 family lives in one split; enzymes with no level-4
EC (165) are split by accession hash. `test` = md5(key) mod 10 < 4; of the rest, `val` = md5(key + "|val") mod 10 < 2; the remainder is
`train`.

| | train | val | test |
|---|---:|---:|---:|
| **enzymes** | **3,560** | **1,576** | **2,649** |
| level-3 ECs | 116 | 29 | 77 |
| level-4 ECs | 1,386 | 551 | 699 |
| annotated sites | 36,515 | 18,481 | 21,975 |
| catalytic / binding sites | 10,012 / 25,617 | 3,850 / 14,399 | 6,674 / 14,700 |
| with pool signal / without | 3,120 / 440 | 1,417 / 159 | 2,358 / 291 |
| Swiss-Prot (reviewed) | 2,643 | 1,152 | 1,716 |

Evaluation subsets (inside `test`): `test_pool_signal` 2,358; `test_no_pool_signal` 291 (the pool-free branch must work here);
`test_remote30` 2,148 (<30% identity to every train enzyme); `test_remote50` 2,523 (<50%); `test_curated_labels` 1,693 (>=1 manual or
M-CSA site).

**Leakage audit.** Highest local-alignment identity of each val/test enzyme to any train enzyme (all-vs-all MMseqs2, -s 7.5, e<=1e-3;
`work/all_vs_all.m8`):

| identity to train | <30 | 30-40 | 40-50 | 50-60 | 60-70 | >=70 |
|---|---:|---:|---:|---:|---:|---:|
| val | 1,091 | 302 | 110 | 37 | 9 | 27 |
| test | 2,148 | 243 | 132 | 51 | 25 | 50 |

Splitting by EC family already makes 81% of test enzymes remote (<30%) from training; 75 (2.8%) are >=60% identical to a train enzyme
(cross-family homologs). Report the full test set and `test_remote30`, and do not silently drop train enzymes.

## 5. Statistics

- 7,785 enzymes, 76,971 site positions: binding 54,716, catalytic 20,536, other 1,719. By source: UniProt-only 60,930, M-CSA-only 7,688,
  both 8,353. By evidence: manual 51,402, automatic 14,725, none 3,156, M-CSA-only 7,688.
- 5,511 of the 7,785 enzymes are Swiss-Prot entries (71%); 5,435 enzymes carry at least one curated site.
- Pools: the median enzyme has a pool of 4,588 sequences (10th / 90th percentile 23 / 34,803).
- 198 enzymes have no pooled EC (165 have no level-4 EC at all). 890 enzymes (11%) have no usable pool homolog (<2 hits or no pooled
  EC): train 440, val 159, test 291.

## 6. Known limitations

- **Labels are incomplete.** Unannotated residues are not confirmed non-sites; 22% of positions (17,214) have only automatic or no
  evidence. Use `test_curated_labels` as a robustness check.
- **Selection bias** toward well-studied enzymes (Swiss-Prot) and toward ECs that UniProt covers.
- **Level-3 EC split is coarse:** test has 77 level-3 families; per-class numbers are thin for EC6 and EC7.
- **Cross-family homology** is not removed (see leakage audit); use the remote subsets for claims about unseen folds.
- The `id50` tier uses the identity to the pool representative (pool clustered at 90% first), so some 50-60% members can remain.
