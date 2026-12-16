# PatchEX

PatchEX predicts an enzyme's **optimal temperature (Topt)** or **optimal pH (pHopt)** from its sequence, and explains the prediction:

| output | module | needs |
|---|---|---|
| **optimum value** | *optimum predictor* (**opt**): frozen ESM-2 150M + residue-level injection of EC-pool conservation and conserved-site channels -> PatchET backbone (patch / residue streams) -> scalar.  `--ensemble` averages five seeds | sequence (EC pool and EC number optional) |
| **conserved functional sites** (catalytic and binding residues) | *conserved-site module* (trained by **site prediction training**): fused ESM-2 + EC-pool predictor, ESM-only without a pool | sequence (+ pool) |
| **"site damaged" warning** (class + which sites) | *warning*: pool-based detector (strong = catalytic, weak = binding) or pool-free ESM detector | sequence (+ pool) |
| **residue attribution** of the optimum difference to a reference sequence + figure | *attribution module* (trained by **attribution training**): cross-attention pair model with an additive per-residue readout on the frozen opt encoder | sequence + reference |

```
sequence ─┬─ ESM-2 ──────────────┬─ site module ──────────┬─► conserved sites (catalytic / binding)
          │                      ├─ warning ──────────────┤─► damage class + sites that may be damaged
EC pool ──┴─ MMseqs2 ─► conservation channels ────────────┴─► opt (optimum predictor) ─► optimum   [--ensemble: 5 seeds]
(optional)                                                  └► attribution module ◄── reference sequence (optional) ─► per-residue attribution + figure
```

## 1. Install

```bash
conda env create -f environment.yml        # python 3.12, torch 2.5, transformers, scikit-learn, matplotlib, MMseqs2
conda activate patchex                      # (or: pip install -r requirements.txt and install MMseqs2 yourself)
export MMSEQS=/path/to/mmseqs               # only if mmseqs is not on PATH
```
* ESM-2 (`facebook/esm2_t30_150M_UR50D`) is downloaded by `transformers` on first use; offline: `export ESM_PATH=/path/to/snapshot`.
* A GPU is recommended (ESM-2 + encoder); CPU works for single sequences (slower).  MMseqs2 is only needed for `--ec_pool` and `--reference`.
* **Weights** are not stored in git; they are attached to the GitHub release.  Download them with `python scripts/download_weights.py` (default model: opt seed 43 for Topt and pHopt, attribution, site and warning modules, about 1.7 GB; add `--ensemble` for the other four opt seeds, 7.5 GB in total).  They are unpacked into `weights/` inside this repository; to keep them elsewhere use `--out DIR` and `export PATCHEX_WEIGHTS=DIR`.
* **EC pools** (the sequences of an enzyme class, needed only for pool conservation) are not stored in git either: download the ones you need, see 2.1.  Datasets in `datasets/` (see `datasets/README.md`).

## 2. Inference

### 2.1 Getting an EC pool (optional, recommended)
An EC pool is the FASTA of all UniProtKB sequences annotated with a level-4 EC number.  It gives the model conservation information and enables the fused site predictor and the pool-based warning.  The pools of the paper (3,260 ECs, UniProt 2026_04, 14 GB)
are distributed separately as `ec_pools/`; for any EC you need, build the pool yourself with `datasets/download_ec_pool.py` (internet access, standard library only):
```bash
python datasets/download_ec_pool.py 3.2.1.4                       # -> datasets/ec_pools/3.2.1.4.fasta
python datasets/download_ec_pool.py 3.2.1.4 2.4.1.281             # several ECs
python datasets/download_ec_pool.py --ec_list ecs.txt             # one level-4 EC per line
python datasets/download_ec_pool.py 3.2.1.4 --check               # only count the UniProtKB entries
python datasets/download_ec_pool.py 3.2.1.4 --out /data/pools     # another output directory (--force re-downloads)
```
The record count is checked against UniProt, an interrupted download leaves no partial file, existing files are skipped, and every run is logged in `<out>/manifest.csv` and `<out>/source.json` (UniProt release).  Pools of large ECs can be big (1.1.1.1: 40,000 sequences, 20 MB).
`infer.py` finds pools by name: with `--ec 3.2.1.4` and no `--ec_pool` it uses `datasets/ec_pools/3.2.1.4.fasta` (or `$PATCHEX_EC_POOLS/3.2.1.4.fasta`, or `../ec_pools/`) if present and otherwise tells you the download command.  Use `--ec_pool FILE` for any other FASTA (your own family sequences work too).

### 2.2 Running

```bash
# try the bundled example (enzyme Q5LH68, its EC pool and a homologous reference) -> examples/Q5LH68/
python scripts/infer.py --task Topt --fasta examples/input/Q5LH68.fasta --ec_pool examples/input/2.4.1.281.fasta --reference_fasta examples/input/reference_I8XND1.fasta --out examples

python scripts/infer.py --task Topt --seq MKV...                                  # sequence only
python scripts/infer.py --task Topt --seq MKV... --ensemble                       # higher accuracy: average of the five opt seeds (5x the optimum-predictor time)
python scripts/infer.py --task pHopt --fasta enzymes.fa --ec_pool pools/3.2.1.4.fasta --ec 3.2.1.4 \
                        --reference MKI... --out results/                          # + EC pool + reference sequence
```

| argument | meaning |
|---|---|
| `--task Topt|pHopt` | which optimum |
| `--seq` / `--fasta` | the sequence(s) to predict |
| `--ec_pool FASTA` | *optional*: the enzyme's EC pool (all sequences of the EC class, see 2.1).  Enables pool conservation, the fused site predictor and the pool-based warning |
| `--ec 3.2.1.4` | *optional*: EC number (EC prior of the optimum predictor); read from the pool file name if it looks like `3.2.1.4.fasta`.  With `--ec` and no `--ec_pool`, the downloaded pool `datasets/ec_pools/<EC>.fasta` is used when it exists |
| `--reference` / `--reference_fasta` | *optional*: reference sequence (homolog, wild type, design parent ...); enables the residue attribution |
| `--ensemble` | *optional*: average the five opt seeds (42-46) instead of the default seed 43: lower error of the predicted optimum (see 5); the attribution always uses the seed-43 encoder |
| `--site_threshold` | probability above which a residue is reported as catalytic / binding site (default 0.3) |

Python API:
```python
from patchex import PatchEX
px = PatchEX("Topt")                      # "pHopt" for pH; loads lazily;  PatchEX("Topt", ensemble=True) averages the five opt seeds
r = px.predict(seq, ec_pool="pools/3.2.1.4.fasta", ec="3.2.1.4", reference=ref_seq)
r.optimum                 # predicted optimum (C or pH);  r.optimum_sd = spread between the seeds (with ensemble=True), r.n_opt_models
r.warning                 # dict: mode, summary (strong_warning / weak_warning flags, text), sites [...]
r.sites                   # dict: conserved_sites [{position, residue, type: catalytic|binding, p_catalytic, p_binding}]
r.residues                # DataFrame, one row per residue (probabilities, damage tier, conservation, attribution)
r.attribution             # summary of the pair analysis (identity, aligned fraction, predicted difference) or None
r.save("out/", name="my_enzyme")   # prediction.json, residues.csv, conserved_sites.csv, attribution.png
```

### Outputs (written to `<out>/<name>/`)
* `prediction.json` – everything below in one file plus evidence (pool size, hits used, conservation inputs), notes and timings.
* `residues.csv` – one row per residue: `p_catalytic, p_binding, p_any_site, predicted_site, damage_tier, conservation_jsd, retention_of_query_residue` and, with a reference, `attribution, attribution_sd_models, own_contribution, abs_attribution_rank_pct, aligned_to_reference`.
* `conserved_sites.csv` – predicted catalytic / binding residues.
* `attribution.png` – attribution bars (orange: the residue raises the optimum of the query relative to the reference; blue: lowers it; shaded: not aligned), predicted catalytic (triangle) / binding (diamond) sites and damage warnings (cross) marked, site probabilities and conservation below.

**Warning classes.**  *strong*: a catalytic column of the family is substituted (P(loss of function) >= 0.575 pool-based / 0.55 pool-free); *weak*: a binding column (>= 0.525 / 0.45); *truncation*: N/C-terminal or internal region missing (pool-based only).  Every flagged site lists position, residue,
the family consensus (pool-based) or ESM-preferred residue (pool-free), the calibrated confidence and the site probabilities.  Without a pool (or with fewer than 10 aligned family hits) the pool-free detector is used (`warning.mode`); it is less sensitive (sub-threshold sites are still listed with their confidence).
Neither mode certifies activity: "no warning" is not "active".

**Attribution.**  `attribution[t]` is the signed share (in C or pH units) of residue `t` of the query in `optimum(query) - optimum(reference)` as modelled by the attribution module (ensemble of 4 checkpoints, both pair orderings); it is exact (the contributions sum to the model's predicted difference)
and mostly informative as a ranking of residues.  It explains the model, it is not a mutational-effect predictor (see 5).  The optimum itself always comes from the opt model.

**Modes.**  *No pool*: conservation channels are zero with the "pool present" flag off (the model was trained with such inputs), sites come from the ESM-only branch; giving `--ec` still supplies the EC prior (Q5LH68 example, default seed: 38.0 without EC and pool, 50.3 with the EC, 55.3 with EC pool; five-seed `--ensemble`: 38.0 / 48.8 / 46.6; measured 50.0).  Single predictions of one enzyme scatter by several degrees between seeds (sd 5.0 here), which is why `--ensemble` is recommended when accuracy matters.
*No reference*: no attribution.  *Long sequences* (> 998 residues): the optimum and attribution use the first 998 residues (PatchET tokenisation); sites and warnings cover the whole sequence.

An example output (enzyme Q5LH68, EC pool + a homologous reference) is in `examples/Q5LH68/` (`attribution.png`, `prediction.json`, `residues.csv`).

## 3. Repository layout
```
patchex/            package: model.py (PatchEX), opt.py (optimum predictor network), attribution.py (pair model), esm.py, viz.py, patchet/ (MIT, PatchET layers),
                    conservation/ (MMseqs2 pool search, features), sites/ (site module), warning/ (pool-based + pool-free), train/
scripts/            infer.py, train_opt.py, train_attribution.py, train_site_prediction.py, prepare_features.py (feature extraction), evaluate_site.py
datasets/           site/, topt/, phopt/, pairs/ (raw data), download_ec_pool.py (see datasets/README.md); ec_pools/ is filled by the downloader (git-ignored)
(weights, distributed separately as `patchex_weights/`, unpacked as `weights/` or found via PATCHEX_WEIGHTS):
  sites/ (site module), opt/{topt,phopt}_s{42..46}.pt (s43 = default), attribution/{topt,phopt}_{0..3}.pt, warning/, conservation/
tests/              test_additivity.py (self-contained check of the exact additive decomposition)
results/            headline_{topt,phopt}.csv (bin-balanced and global metrics of PatchEX and the baselines), per_bin_{topt,phopt}.csv
```

## 4. Training
There are three trainings, run in this order: **site prediction training** (conserved-site module) -> **opt training** (optimum predictor, which uses the site module's outputs as input channels) -> **attribution training** (pair model on the frozen opt encoder).
The trainers start from the **raw datasets** in `datasets/` and extract the features they need on the first run into `--work` (default `work/`); every extraction step is skipped when its cache file is already there, so later runs go straight to training:

| step | what | cost |
|---|---|---|
| ESM-2 features | frozen ESM-2 tokens (opt) / residue vectors (site prediction) | GPU, minutes; 7 GB / 4.6 GB |
| conservation | one MMseqs2 search of every sequence against the pool of its EC -> 22 conservation channels (opt, pairs), 60 pool features (site prediction, and the pool frames the site module reads for opt / attribution training) | CPU, **the slow step**: ~3,400 ECs, parallel over ECs (`--workers`), hours on a multi-core node |
| site channels | the final conserved-site module (`weights/sites`) run on every opt / pair-dataset sequence -> 3 extra input channels (z-scored logits of any / catalytic / binding) | GPU, minutes |
| pair alignments | MMseqs2 all-vs-all within each EC for every pair | CPU, minutes |
| opt encoder | frozen opt model over the pair enzymes (attribution training only) | GPU, minutes; recomputed if the opt checkpoint changes |

The conservation step needs the EC pools (`--pools DIR`, default `datasets/ec_pools`, `$PATCHEX_EC_POOLS` or `../ec_pools`; see 2.1).  `--download_pools` fetches the missing ones from UniProt first.  ECs without a pool give zero conservation inputs (flag off), as for sequences without an EC.
A pre-computed cache (`derived_data/`, distributed separately like the weights) can be copied into `work/` to skip the conservation step: `mkdir -p work && cp -r derived_data/* work/`.  Extraction can also be run on its own, e.g. as an sbatch array:
`python scripts/prepare_features.py conservation --kind opt --shard 3/16` ... then `--merge` (see `scripts/prepare_features.py -h`).  Everything is validated on the validation split; test is evaluated once.

```bash
# 1. site prediction training: conserved-site module (esm -> fused -> stack -> fuse; writes the weights sites/ layout; needs to exist before 2. because opt uses its outputs)
python scripts/train_site_prediction.py --stage all --out weights_new/sites
python scripts/evaluate_site.py --split test

# 2. opt training: optimum predictor, one model per task and seed (released: seeds 42-46; seed 43 is the default, --ensemble averages the five)
#    defaults = released recipe: 25 input channels (pool conservation + site-module channels), Topt: label-distribution-smoothed loss, pHopt: plain RMSE loss, epoch = best validation bin-balanced RMSE
for s in 42 43 44 45 46; do python scripts/train_opt.py --task topt  --seed $s --out runs/opt_topt_s$s  --pools /data/ec_pools; done      # ~188 M parameters, ~5 min on an A40 after feature extraction
for s in 42 43 44 45 46; do python scripts/train_opt.py --task phopt --seed $s --out runs/opt_phopt_s$s --pools /data/ec_pools; done

# 3. attribution training: attribution module on top of the frozen opt encoder (seed 43; 4 seeds per task are ensembled)
for s in 42 43 44 45; do python scripts/train_attribution.py --task topt --seed $s --opt runs/opt_topt_s43/model.pt --out runs/attribution_topt_s$s; done
```
Add `--smoke` to any trainer for a tiny end-to-end check.  The EC-pool search drops hits >= 99.9 % identical to the query (a sequence taken from its own pool does not see itself).
Opt checkpoints in the release format contain the EC-prior statistics (`ec_prior`) and the normalisation of the site channels (`site_norm`); attribution checkpoints the label constants and their own EC prior (`const`).
To use new checkpoints copy them into the weights directory (`opt/<task>_s<seed>.pt`, `attribution/<task>_<k>.pt`).

## 5. What to expect (released weights)
* **Optimum predictor (opt)**, test set, headline = bin-balanced metrics (bins of the measured value: Topt <25 / 25-37 / 37-50 / 50-65 / 65-80 / >=80 C, pH <5 / 5-6 / 6-7 / 7-8 / 8-9 / >=9; bal. RMSE and MAE = mean of the six per-bin values, bal. Pearson / Spearman weight every enzyme by 1 / bin size):

  | | bal. RMSE | bal. MAE | bal. Pearson | bal. Spearman | global RMSE | global Pearson | global Spearman |
  |---|---|---|---|---|---|---|---|
  | Topt, 5-seed `--ensemble` | 13.55 | 10.66 | 0.801 | 0.766 | 11.49 | 0.703 | 0.604 |
  | Topt, single seed (mean +- SD over seeds 42-46; default seed 43: 13.53 / 12.15) | 13.91 +- 0.31 | 10.92 +- 0.54 | 0.790 | 0.756 | 11.84 +- 0.30 | 0.692 | 0.591 |
  | pHopt, 5-seed `--ensemble` | 0.996 | 0.814 | 0.818 | 0.795 | 0.782 | 0.742 | 0.662 |
  | pHopt, single seed (mean +- SD; seed 43: 1.017 / 0.795) | 1.029 +- 0.015 | 0.840 +- 0.019 | 0.804 | 0.776 | 0.814 +- 0.016 | 0.723 | 0.636 |

  Models predict values pulled toward the mean (regression to the mean), so the extreme bins carry most of the error; the previous setting (22 conservation channels, plain loss) had bal. RMSE 14.20 (Topt) / 1.025 (pH) on the same test sets.  Per-bin values, validation results and all baselines: `results/` (`headline_*.csv`, `per_bin_*.csv`).
* **Attribution module** (reproduce: `train_attribution.py --eval_ckpt <weights>/attribution/topt_1.pt`): on all test pairs the delta sign accuracy / symmetric Spearman is 0.738 / 0.687 (Topt, member RMSE 10.9) and 0.633 / 0.416 (pH, member RMSE 1.19, mean of 4 checkpoints); on `eval_safe` pairs
  (no member seen by the opt training set) 0.589 / 0.436 and 0.643 / 0.457.  For reference the difference of two opt predictions ranks the clean pairs at 0.580 / 0.365 (Topt) and 0.685 / 0.598 (pH): **the attribution head adds little ranking information on top of the opt encoder** (a small gain for Topt, a loss for pH).  Its value is the exact per-residue decomposition:
  in the re-encoding test (aligned windows of the query replaced by the reference's residues, encoder re-run) the 8 top-ranked windows remove 0.36 (Topt) / 0.49 (pH) of the predicted difference against 0.12 / 0.14 for a random order, but only 0.02-0.08 more than the best sign-matched baseline.
  The attribution is faithful to the model but is **not** a better locator of annotated functional sites or BRENDA mutation sites than conservation or alignment divergence; treat it as an explanation of the model, not a mutational-effect predictor.
* **Conserved-site module** (test, 2,649 enzymes, mean per enzyme; reproduce: `scripts/evaluate_site.py`): fused PatchEX any / catalytic / binding AUROC 0.959 / 0.974 / 0.936, AP 0.628 / 0.663 / 0.480, R-precision 0.557 / 0.571 / 0.428, recall@10% 0.881 / 0.934 / 0.812; the ESM-only branch (no pool) reaches AP 0.607 / 0.663 / 0.463.  The pool improves any-site and binding prediction; catalytic prediction is ESM-only by the validation rule.
* **Warning**: pool-based detector, held-out ECs: AUROC 0.75 / AP 0.61 for inactive vs active BRENDA variants; the pool-free detector is weaker but needs no pool.

## 6. Tests
`python tests/test_additivity.py [<weights>/attribution/topt_0.pt]` checks, without any data, that the attribution readout is exactly additive (delta = sum of the per-residue contributions of A minus those of B) and that the checkpoint format loads.

## 7. Licence and citation
PatchET layers (`patchex/patchet/`) are MIT-licensed (c) 2025 RIA, see `NOTICE`.  The licence of the PatchEX code and weights is to be set by the authors before release.  Citation: to be added.
