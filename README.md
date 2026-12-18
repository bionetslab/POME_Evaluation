# POME Evaluation

Python code to reproduce all figures and analyses used for the evaluation of POME.

## Installation

Everything except three competitors runs in **one environment**: POME, UMAP, the imputation
baselines, TabICL, TabICL imputation + autoencoder, scoring, clustering, survival, probing and plotting.

**Conda** (Python 3.11, torch 2.5.1, the pinned stack of `container/requirements.txt`, POME from
GitHub):
```bash
conda env create -f environment.yml
conda activate pome-evaluation
pip install --no-deps napypi==1.1.9
```

**Apptainer** (the Helma cluster, same stack): `bash container/build.sh` once, then
`container/run.sh <script|notebook> [args]` for CPU steps and `sbatch container/submit.sh <script> [args]`
for GPU steps (H200). See `container/README.md`.

**NA-aware UMAP.** The UMAP baseline needs the fork
[bionetslab/umap-na-aware](https://github.com/bionetslab/umap-na-aware) instead of the `umap-learn`
package (missingness-aware distances, `transform()` of combined models). Its files sit at the
repository root, so it is imported through a directory named `umap` on `PYTHONPATH`:
```bash
git clone https://github.com/bionetslab/umap-na-aware.git ~/Projects/umap-na-aware.git
mkdir -p pythonpath && ln -sfn ~/Projects/umap-na-aware.git pythonpath/umap
export PYTHONPATH=$PWD/pythonpath:$PYTHONPATH          # from the repo root
```
The container wrappers do this automatically (`UMAP_REPO`, default `~/Projects/umap-na-aware.git`).
To use an editable POME checkout instead of the installed one, also put its `src/` on `PYTHONPATH`
(the wrappers use `POME_REPO`, default `~/Projects/POME.git`).

**Separate images** (dependencies that cannot share the environment): HI-VAE (the authors'
TensorFlow 1.15 code, Python 3.7; `container/hivae.def`), SAINT (the authors' code;
`container/saint.def`) and TabImpute (pinned package and checkpoint; `container/tabimpute.def`).
Build them with `bash container/build.sh {hivae,saint,tabimpute}` and pass the image to the
wrappers with `POME_EVAL_SIF=<image>`.

All scripts are run from the repository root; they find `src/pome_evaluation` themselves (there is
no installable package). Fix `PYTHONHASHSEED=0` for POME runs: fits are only reproducible across
processes with a fixed hash seed.

## POME

All POME scripts use POME's own defaults (current `main` of the POME repository). The sample and
value encodings are fixed at their spectral initialization, and only the variable encodings `e_j`
are learned, anchored to their initialization. Numeric imputation uses the learned `e_j`. The
encoder uses GraphSAGE layers, except in inductive mode (`inductive=True`), which uses GAT
(since 2026-12-11; imputation since 2026-12-10). The negatives of the link-prediction loss are
drawn epoch by epoch from a compact pool, POME's only implementation since 2026-12-11 (formerly
`efficient="memory"`): CPU fits equal those of earlier POME versions, while GPU fits differ.

POME results carry the tag `_pome` and are the scripts' default output locations, e.g.
`data/embeddings_pome` and `imputed_*_pome_sage`. The inductive analyses (early stopping on the smoothed
held-out link AUC) write their embeddings to `output/inductive_pome`. The published results
(untagged files) were made with an earlier POME and are never overwritten. To regenerate them,
check out the tag `pre-pome-1.4` of this repo and install POME at commit `fac3b24`.

## Generating manuscript figures

| Figure | Script | Output |
|---|---|---|
| Fig. 2, S2, S3 (imputation, d = 64/16/32) | `scripts/generate_mechanism_rank_foldchange_figure.py` | `output/imputation_mechanisms/imputation_ranks_foldchange_{dim}_bacc.pdf` |
| Per-mechanism imputation violins (d = 16/32/64) | `scripts/generate_mechanism_imputation_violins.py` | `output/imputation_mechanisms/imputation_violins_{dim}_{mechanism}.pdf` |
| Fig. 3 (unsupervised stratification) | `scripts/generate_unsupervised_figure.py` | `output/unsupervised/unsupervised_clustering_pome_competitors.pdf` |
| Fig. 4 (linear probing) | `scripts/plot_inductive_linear_probing.py` | `output/linear_probing/inductive_probing_results.pdf` |
| Fig. 5 (AT recommendation) | `scripts/generate_survival_figure.py` | `output/survival_inductive/survival_analysis.pdf` |
| Fig. 6 (variable semantics) | `scripts/plot_fig5_variable_representations.py` | `output/variable_embeddings/variable_results_revised_pome.pdf` |
| Fig. S1 (binning) | `scripts/generate_imputation_binning_figure.py` | `output/imputation_binning_effects_pome.pdf` |
| Fig. S4 (unsupervised per d) | `scripts/plot_supplement_unsupervised_per_dimension.ipynb` | `output/unsupervised/supplement_unsupervised_per_dimension.pdf` |
| Fig. S5 (inductive training length) | `scripts/analyze_inductive_epoch_probes.py` | `output/inductive_stopping_ablation/ap_per_target.pdf` |
| Unseen-sample initialization | `scripts/evaluate_inductive_init.py --summarize` | `output/inductive_init_check/figure_inductive_init.pdf` |
| Fig. S6 (data-type integration) | `scripts/plot_inductive_type_combination.py` | `output/linear_probing/inductive_type_combination_effect.pdf` |
| Fig. S7 (resources) | `scripts/plot_supplement_resource_benchmark.py` | `output/resource_benchmark/resource_benchmark.pdf` |
| Fig. S8 (imputation per epoch) | `scripts/plot_supplement_imputation_epochs.ipynb` | `scripts/supplement_imputation_per_epoch.pdf` |
| Layer-type ablations | `scripts/plot_ablation_layer_type{,_clustering,_inductive}.py` | `output/{imputation,clustering}_ablation_layer_type.pdf`, `output/inductive_ablation_layer_type_logreg.pdf` |
| Imputation ablations | `scripts/plot_ablation_{sample_encodings,shared_bins,regressor_input}.py` | `output/imputation_ablation_*.pdf` |
| Table S3 (AT subgroup sizes) | `scripts/generate_survival_results.py` | `output/survival_inductive/subgroup_sizes.tex` |

### Imputation analysis
The full recipe (masks, imputation jobs, scoring, every imputation figure) is
`REPRODUCE_IMPUTATION_FIGURES.md`. In short:

1. **Masks.** `scripts/generate_simulated_missingness.py` masks 15/30/45/60/75 % of every
   variable's observed entries (10 runs each) under three mechanisms -- MCAR, MAR (driven by a
   few baseline variables, which stay unmasked under MAR) and MNAR (driven by the value itself);
   under MAR/MNAR a coin per variable picks whether high or low values (most or less frequent
   levels) are masked preferentially -- from the
   unmasked tables in `data/imputation_base/`. Dataset labels `{DATASET}_{mcar,mar,mnar}`.
2. **Imputation.** POME (`src/pome_evaluation/impute_graph_based.py`), Mean/Mode, k-NN,
   MissForest, AutoComplete (`scripts/impute_baselines.py`), **HI-VAE** (Nazabal et al., 2020;
   the authors' original TF1 code, `scripts/impute_hivae.py`) and **TabImpute** (Feitelberg et
   al., 2025; zero-shot pre-trained transformer, `scripts/impute_tabimpute.py`); HI-VAE and
   TabImpute run in their own Apptainer images. All jobs:
   `container/submit_imputation_mechanisms.sh` (main setting) and
   `container/submit_imputation_grid.sh` (POME binning x dimension grid, MCAR).
3. **Scores and figures.**
```bash
container/run.sh scripts/generate_mechanism_imputation_results.py --dims 16 32 64  # MCAR/MAR/MNAR
for D in 16 32 64; do container/run.sh scripts/generate_mechanism_rank_foldchange_figure.py --dim $D; done   # Fig. 2, S2, S3
container/run.sh scripts/generate_mechanism_imputation_violins.py  # per-mechanism violins
container/run.sh scripts/generate_imputation_results.py            # MCAR, POME binning grid (Fig. S1)
```
Configuration choices (type mapping, HI-VAE's batch-size rule for sparse tables, TabImpute's
100 x 50 windows and permutation ensemble, AutoComplete's Mean/Mode fallback) are documented in
the scripts' docstrings. `--export` is required when passing environment variables to jobs:
`container/submit.sh` runs with `--export=NONE`.

### Unsupervised stratification results
`scripts/generate_unsupervised_figure.py` computes the whole figure: clustering scores, cluster
stability, 2D projections, and distance and cluster preservation. It replaces the notebook chain
of the published figure, which was removed on 2026-12-04 (see the git history). Leiden is seeded
with one fixed seed (0) for all runs, so all scores are reproducible. Every method is clustered
and scored from its own embeddings. As published, POME is scored in squared Euclidean distance (cosine distance, since
its embeddings are unit length), and all other methods in Euclidean distance.

The UMAP embeddings are in `data/embeddings/{DATASET}/embeddings/{DATASET}_UMAP_{dim}_{run}.csv`
(`src/pome_evaluation/embed_UMAP_combined.py`). The MIMIC ones are not redistributed; regenerate
them with `container/run.sh scripts/embed_umap.py --datasets MIMIC`.

**POME** → `output/unsupervised/unsupervised_clustering_pome.pdf`:
```bash
sbatch container/submit.sh scripts/generate_embeddings.py --dims 16 32 64 --runs 10   # -> data/embeddings_pome
container/run.sh scripts/generate_unsupervised_figure.py --methods POME UMAP
```

**Competitors (HI-VAE, SAINT, TabICL imputation + autoencoder)** → `output/unsupervised/unsupervised_clustering_pome_competitors.pdf`.
The script also scores tabular embeddings of the same sizes (16/32/64) and runs (0-9). They are
read from `data/embeddings_competitors/{DATASET}/embeddings/{DATASET}_{METHOD}_{dim}_{run}.tsv`
and clustered and scored like UMAP (Euclidean kNN graph, Euclidean Silhouette, sklearn
Davies-Bouldin). All competitors read POME's own input graphs, so they see exactly the same
data (`src/pome_evaluation/tabular_inputs.py`).
- `HIVAE`: HI-VAE on the incomplete tables, using the setup of the imputation benchmark with
  dim z set to the embedding size. The embedding is the posterior mean of z
  (`scripts/embed_hivae.py`, `hivae.sif`, CPU).
- `SAINT`: SAINT's self-supervised pretraining on the incomplete tables, using SAINT's own
  missing-value mask embeddings. The embedding is the CLS-token output
  (`scripts/embed_saint.py`, `saint.sif`, GPU).
- `TABICLAE` ("TabICL-imputation+AE"): TabICL imputation (`TabICLUnsupervised`) of the full
  tables, with the settings of the imputation benchmark (`scripts/impute_full_tabicl.py`, GPU).
  A plain MLP autoencoder then runs on the
  completed tables (z-scored continuous + one-hot categorical; p-256-128-d, ReLU; MSE; Adam
  1e-3, batch 64, 100 epochs). The embedding is the bottleneck
  (`scripts/embed_autoencoder.py`, `pome_eval.sif`, CPU).
```bash
bash container/build.sh saint                                   # once, on a frontend
sbatch --export=POME_EVAL_SIF=$(ws_find pome_eval)/containers/hivae.sif,PYTHONHASHSEED=0 \
    container/submit.sh scripts/embed_hivae.py --jobs 8
sbatch --export=POME_EVAL_SIF=$(ws_find pome_eval)/containers/saint.sif,PYTHONHASHSEED=0 \
    container/submit.sh scripts/embed_saint.py
sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/impute_full_tabicl.py
container/run.sh scripts/embed_autoencoder.py                   # after the TabICL job
container/run.sh scripts/generate_unsupervised_figure.py        # default --methods POME UMAP HI-VAE SAINT TabICL-imputation+AE
```

**Cluster stability (bottom row of columns a-c, not in the published figure).** For each dataset × embedding
size × method, the script takes the Leiden labels of the 10 runs. For every pair of samples, it
computes the fraction p of runs in which the two samples share a cluster, and the binary entropy
of p in bits. 0 bits means the pair is always or never together; 1 bit means it is together in
half the runs. All runs use the same Leiden seed, so they differ only in the training run. Each
box shows one value per sample: its mean entropy over all other samples, so lower values mean more stable
clusters. The regenerated MIMIC UMAP embeddings reproduce the scores of the published ones
(median Silhouette 0.265-0.271 vs. 0.265-0.269, Davies-Bouldin 1.19-1.20 vs. 1.18-1.20). Output:
`output/unsupervised/{DATASET}_cluster_stability{tag}.csv`.

**Layout:** a 3 × 4 grid. Columns a-c hold one dataset each, with rows for Silhouette,
Davies-Bouldin and co-clustering entropy. Column d holds the 2D preservation of POME. Each axis
label of a score ends in an arrow (↑ / ↓) for the better direction.

### Linear probing analysis
`scripts/linear_probe_inductive_embeddings.py` probes the inductive sample embeddings of POME and its
competitors. Every embedding is fit on a training split and transforms the held-out test split. The
probe is fit on the training-split embedding and scored on the test-split embedding (average precision)
for each binary target. There are 10 train/test splits per dataset, embedding sizes 16/32/64 and runs 0-4.
Two probes are used; both z-score the embedding coordinates with the training statistics as
preprocessing:

- `logreg` (default): logistic regression (L2, liblinear) →
  `output/linear_probing/inductive_logreg_probing_results.csv`
- `mlp`: one hidden layer of 64 ReLU units, 500 epochs without early stopping; the L2 penalty is tuned by an inner
  3-fold CV on the training split → `output/linear_probing/inductive_mlp_probing_results.csv`

`scripts/plot_inductive_linear_probing.py` draws the logistic-regression results only,
`output/linear_probing/inductive_probing_results.pdf`. Panels b-i show one target each: for every
embedding size one box per method (test AP over splits × runs), in the colours of the clustering
figure. Panel a counts, per method, the targets on which it has the best median AP; that winning box is drawn with a thick outline in each target panel. The MLP results
are not shown in any figure.

**Datasets.** HANCOCK, MIMIC-IV and the leakage-free TCGA-LUAD (`luad_noleak`). Four LUAD inputs record
the outcome or the follow-up after diagnosis and leak the targets: "New Neoplasm Event Post Initial
Therapy Indicator" (single-variable AUC 0.93 for Disease Free Status), "Person Neoplasm Cancer Status"
and two follow-up-time variables. `scripts/make_luad_noleak_splits.py` draws the LUAD train/test splits
with the generator of `scripts/generate_splits.py` (seed 42) and drops these variables. `luad_noleak` is
the only LUAD dataset of the inductive analyses.

**Methods** (the probing script reads each one from its own embedding root):
- **POME** (default early stopping): `scripts/generate_inductive_embeddings.py --methods pome`
  → `output/inductive_pome` (3 dims × 10 splits × 5 runs, `--dims 16 32 64 --runs 5`).
- **UMAP** (NA-aware fork): `scripts/generate_inductive_embeddings.py --methods umap` → `output/inductive`.
- The tabular competitors of the clustering analysis, run inductively on the same POME-format split
  files. Each one is fit on the training split only and embeds the test samples with the frozen model,
  with the clustering versions' training and architecture → `output/inductive_competitors/`:
  - **HI-VAE**: `scripts/embed_hivae_inductive.py` (`hivae.sif`, CPU). The training embedding comes
    from the authors' restore pass over the training split. The test embedding comes from one more
    restore pass of the frozen network over train + test, keeping the test rows. The authors' code
    re-codes categories per input file and normalizes per batch, so a test-only pass would be wrong.
  - **SAINT**: `scripts/embed_saint_inductive.py` (`saint.sif`, GPU). Label encoding, mean filling and
    standardization use training statistics only. Test categories never seen in training go to SAINT's
    mask token, and test samples are encoded in their own batches.
  - **TabICL imputation + autoencoder**: `scripts/embed_tabiclae_inductive.py` (GPU for TabICL, the
    autoencoder on CPU). TabICL's imputer is fit on the training split, so only training rows serve as
    in-context data; it imputes the training split and, separately, the test split (cached in
    `_tabiclae_imputed/`). The design matrix uses
    training z-scores and training one-hot categories, and the autoencoder is trained on the training
    rows only.

**Supervised reference: TabICL.** `scripts/tabicl_inductive_reference.py` fits the pre-trained tabular
foundation model TabICL (`tabicl` 2.2.0, default settings and checkpoint `tabicl-classifier-v2-20260212.ckpt`)
with its classical `fit`/`predict_proba` on the raw training-split table and the target labels, and
scores the test split → `output/linear_probing/inductive_tabicl_reference.csv` (one row per split and
target). It produces no embedding and uses no probe, and it sees the labels, so it is not a competitor
but an upper reference: each target panel draws its median AP over splits as a dashed line. It takes no
part in the panel-a win count; the plot script prints how many wins also beat it (so far one: POME
at embedding size 64 on TCGA-LUAD Disease Free Status). TabICL
is used instead of TabPFN because TabPFN ≥ 2.5 requires a Prior Labs license login before its weights
download. `tabicl`, `einops` and `huggingface_hub` are installed with
`pip install --no-deps --target $(ws_find pome_eval)/pylib` (`run.sh`/`submit.sh` put it on
`PYTHONPATH`); the checkpoint is stored in `$(ws_find pome_eval)/models/tabicl/`.

```bash
WS=$(ws_find pome_eval)
container/run.sh scripts/make_luad_noleak_splits.py
# POME: per dataset x dim (hancock mimic luad_noleak x 16 32 64)
sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/generate_inductive_embeddings.py \
    --methods pome --modes combined --datasets hancock --dims 16 --runs 5 --log-tag hancock_d16
# UMAP: per dataset x dim on the GPU node, or on CPU
sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/generate_inductive_embeddings.py \
    --methods umap --modes combined --datasets mimic --dims 16 --runs 5
# competitors
sbatch --job-name=ind_hivae --export=POME_EVAL_SIF=$WS/containers/hivae.sif \
    container/submit.sh scripts/embed_hivae_inductive.py --jobs 16
sbatch --job-name=ind_saint --export=POME_EVAL_SIF=$WS/containers/saint.sif,PYTHONHASHSEED=0 \
    container/submit.sh scripts/embed_saint_inductive.py --datasets hancock luad_noleak   # + mimic, per --dims
sbatch --job-name=ind_tabiclae container/submit.sh scripts/embed_tabiclae_inductive.py
container/run.sh scripts/tabicl_inductive_reference.py --device cpu   # supervised reference
# probe all methods and plot
for P in logreg mlp; do
    container/run.sh scripts/linear_probe_inductive_embeddings.py --probe $P --jobs 32 --dims 16 32 64 --runs 0 1 2 3 4
done
container/run.sh scripts/plot_inductive_linear_probing.py
```
`plot_inductive_linear_probing.py --methods POME UMAP` draws a subset of the methods.

The companion data-integration figure (does embedding continuous *and* categorical variables beat
either type alone?) is drawn by `scripts/plot_inductive_type_combination.py --dim 64` (HANCOCK and TCGA-LUAD). Its
embeddings are one self-consistent set of all three modes (`combined`, `numeric_only`, `cat_only`)
of current POME (2000 epochs) and UMAP, dim 64, 5 runs, in `output/inductive_type_combination`
(`container/submit_pome_modes.sh --modes "combined numeric_only cat_only" --output-dir
output/inductive_type_combination`, plus `generate_inductive_embeddings.py --methods umap` with the
same modes and root), probed with `linear_probe_inductive_embeddings.py --emb-root
output/inductive_type_combination --modes combined numeric_only cat_only` into
`output/linear_probing/inductive_type_combination_probing_results.csv` (commands in the script's
docstring).

All inductive supplement analyses (data-type integration, training length, unseen-sample
initialization) use the probe of the main figure: logistic regression on the z-scored embedding
coordinates (`probe_one`).

### Survival analysis on HANCOCK
Adjuvant therapy (AT) modality recommendation: each patient diagnosed in 2019 gets the AT modality
with the highest survival fraction among its 10 nearest neighbours diagnosed earlier (ties: more
neighbours, then smaller mean distance). POME is used inductively: it is fit on the patients diagnosed
before 2019 and the 2019 patients are embedded with `transform()` (sizes 16/32/64, 10 runs each).
```bash
# 1. inductive embeddings (GPU, one job per size) -> data/HANCOCK_survival_embeddings_inductive/
container/submit_survival_embeddings.sh
# 2. result tables (CPU) -> output/survival_inductive/*.csv, subgroup_sizes.tex
container/run.sh scripts/generate_survival_results.py
# 3. figure (CPU) -> output/survival_inductive/survival_analysis.pdf
container/run.sh scripts/generate_survival_figure.py
```

### Exploratory analysis of variable embeddings
The CatBoost feature importances for Aplasia and Neutropenic Fever are read from
`data/input_datasets/feature_ranks_{aplasia,NF}.csv`.

**POME** (10 seeds × encoding sizes 16/32/64 on MIMIC including both targets, with the
learned variable encodings `e_j`) → `output/variable_embeddings/variable_results_revised_pome.pdf`:
- **a**: Spearman correlation between CatBoost importance and target-to-lab cosine, per size.
- **b**: cross-seed reproducibility of the target-to-lab profiles.
- **c**: fraction of seeds in which a lab falls into Aplasia's Leiden cluster (d = 32).

```bash
sbatch container/submit.sh scripts/generate_variable_representations.py   # -> variable_representations_pome
container/run.sh scripts/analyze_variable_representation_stability.py --importance-dir data/input_datasets
container/run.sh scripts/plot_fig5_variable_representations.py
```

### Supplement imputation plots
Fig. S1 (binning strategies): `container/run.sh scripts/generate_imputation_binning_figure.py`
(after `generate_imputation_results.py` has scored the POME binning grid).

### Supplement ablations
The imputation ablations are run by `scripts/generate_imputation_ablation_runs.py` (patched POME:
`container/prepare_pome_patch.sh pome_imputation_ablations`), scored with
`generate_imputation_results.py --discretization z --bins 15 --dims 64 --pome-suffix _abl_{variant}`
and drawn by `scripts/plot_ablation_*.py` (see their docstrings). The clustering and inductive
layer-type ablations use POME's `layer_type` option (`--layer-type` of `generate_embeddings.py` and
`generate_inductive_embeddings.py`) and read `data/embeddings_pome_{gcn,gat}` (POME: SAGE) and
`output/inductive_pome_{gcn,sage}` (POME: GAT).

### Supplement unseen-sample initialization
`scripts/evaluate_inductive_init.py` (GPU part per dataset, then `--summarize` for the summary
tables and `output/inductive_init_check/figure_inductive_init.pdf`).

### Supplement unsupervised results per embedding size (Fig. S4)
Simply use the notebook located at `scripts/plot_supplement_unsupervised_per_dimension.ipynb`
(reads `output/unsupervised/visualization_{distance,cluster}_preservation_results_pome.csv` from
`scripts/generate_unsupervised_figure.py`).

### Supplement inductive training length (Fig. S5)

`output/inductive_stopping_ablation/ap_per_target.pdf`: linear-probe AP on unseen samples vs.
training epochs per target, with the epoch selected by POME's early stopping, and (panel a) the
regret of the stopping rules. Pipeline (docstrings of the scripts for details):
```bash
container/prepare_pome_patch.sh pome_inductive_stopping   # once: POME + patches/pome_inductive_stopping.patch
sbatch --export=POME_REPO=$PWD/build/pome_inductive_stopping,PYTHONHASHSEED=0 \
    container/submit.sh scripts/generate_inductive_stopping_ablation.py --datasets hancock --cv-trace   # per dataset
POME_REPO=$PWD/build/pome_inductive_stopping container/run.sh scripts/inductive_stopping_criteria_ablation.py
container/run.sh scripts/analyze_inductive_epoch_probes.py
```
The grid fits keep their embeddings (`emb_e*.npz`), so a change of the probe needs no refit:
```bash
sbatch -p cpu --gres=none --cpus-per-task=48 container/submit.sh \
    scripts/generate_inductive_stopping_ablation.py --reprobe     # rewrites grid_probes.csv
```

### Supplement resource benchmark (Fig. S7)

Runtime and peak GPU/host memory of POME in embedding mode (defaults, `enable_imputation=False`,
i.e. GraphSAGE, 2000 epochs, d = 32) on simulated mixed-type data over samples {1k ... 50k} x
variables {10 ... 400} on one H200 and on 48 CPU cores, plus a 50 % missingness slice on the H200,
3 seeds each:
```bash
container/submit_resource_benchmark.sh                        # one job per config and seed -> runs_emb/
python3 scripts/record_killed_resource_runs.py --since <submission date>   # rows for jobs killed at the host-RAM limit
container/run.sh scripts/plot_supplement_resource_benchmark.py   # -> output/resource_benchmark/resource_benchmark.pdf
```
CPU jobs (48 cores) are limited to 93.6 GB host RAM; Slurm kills the larger ones before they can write
a result, so `record_killed_resource_runs.py` records them from `sacct` as `host_oom`. Results of an
earlier run must be removed from `runs_emb/` before a rerun: the submit script skips configurations
that already have a result, and the plot script refuses runs of POME's former `efficient` option.
The figure (2 x 2) shows GPU embedding time (a) and GPU memory (b), CPU embedding time (c, same
colour scale as a) and GPU memory vs. observed entries with a linear fit (d); host RAM is in
`output/resource_benchmark/resource_benchmark_summary.csv`.

### Supplement imputation across epochs

Simply use the notebook located at `scripts/plot_supplement_imputation_epochs.ipynb`.
It reads `data/{DATASET}_imputation_per_epoch_pome_sage.csv`, written by the GPU script
`scripts/generate_imputation_epoch_results.py` on the MCAR masks (see
`REPRODUCE_IMPUTATION_FIGURES.md`).

## Full pipeline

Each step reads the outputs of the previous ones; the sections above give the commands per figure.
GPU = POME, SAINT and TabImpute (H200 via `container/submit.sh`); everything else runs on CPU.

### 1. Input data

| Location | Content |
|---|---|
| `data/input_datasets/hancock_*` | HANCOCK: `hancock_wo_targets_graph.tsv` (POME graph format: variables x samples + `type` column, `-99` = missing), `hancock_wo_targets.csv` (samples x variables), `hancock_cat_variables.csv`, `hancock_targets.csv`, `hancock_with_targets*.{csv,tsv}`, `hancock_with_targets_and_therapy.tsv` (AT recommendation use case) |
| `data/input_datasets/TCGA_LUAD_*` | TCGA-LUAD, same layout (`TCGA_LUAD_wo_targets_graph.tsv`, `TCGA_LUAD_wo_targets.csv`, `TCGA_LUAD_cat_vars.csv`, `TCGA_LUAD_targets.csv`, `TCGA_LUAD_with_targets*`) |
| `data/input_datasets/mimic_*`, `d_labitems.csv.gz` | MIMIC-IV, **not distributed** (PhysioNet data use agreement; gitignored): `mimic_aggregated_wo_targets.tsv`, `mimic_aggregated_wo_targets_umap.csv`, `mimic_aggregated_cat_variables.csv`, `mimic_targets.csv`, `mimic_with_targets_patientIDs.csv`, and the MIMIC-IV lab dictionary `d_labitems.csv.gz`. Scripts skip MIMIC when these files are absent |
| `data/input_datasets/feature_ranks_{aplasia,NF}.csv` | CatBoost feature importances for the MIMIC-IV targets (Fig. 6a) |
| `data/imputation_base/{HANCOCK,TCGA_LUAD}.tsv` | unmasked tables of the imputation benchmark (MIMIC: `MIMIC.tsv`, not distributed) |

### 2. Train/test splits and missingness masks
```bash
container/run.sh scripts/generate_splits.py              # -> data/train_test_splits/hancock
container/run.sh scripts/generate_splits_mimic.py        # -> data/train_test_splits/mimic (patient-level)
container/run.sh scripts/make_luad_noleak_splits.py      # -> data/train_test_splits/luad_noleak
container/run.sh scripts/generate_simulated_missingness.py   # -> data/imputation_groundtruth, data/imputation_data/*/simulated_data
```

### 3. Embeddings and imputations
| What | Scripts | Output |
|---|---|---|
| POME, transductive (Fig. 3, S4) | `scripts/generate_embeddings.py` | `data/embeddings_pome` |
| POME, inductive (Fig. 4, S6) | `scripts/generate_inductive_embeddings.py --methods pome` (`container/submit_pome_modes.sh`, then `scripts/merge_tuned_epochs.py`) | `output/inductive_pome`, `output/inductive_type_combination` |
| POME, AT use case (Fig. 5) | `scripts/generate_survival_embeddings.py` (`container/submit_survival_embeddings.sh`) | `data/HANCOCK_survival_embeddings_inductive` |
| POME, variable representations (Fig. 6) | `scripts/generate_variable_representations.py` | `data/embeddings/MIMIC/variable_representations_pome` |
| UMAP | `scripts/embed_umap.py` (transductive), `scripts/generate_inductive_embeddings.py --methods umap` | `data/embeddings/*/embeddings/*_UMAP_*`, `output/inductive` |
| HI-VAE, SAINT, TabICL-imputation+AE | `scripts/embed_{hivae,saint}.py`, `scripts/impute_full_tabicl.py` + `scripts/embed_autoencoder.py`; inductive: `scripts/embed_{hivae,saint,tabiclae}_inductive.py` | `data/embeddings_competitors`, `output/inductive_competitors` |
| TabICL probing reference | `scripts/tabicl_inductive_reference.py` | `output/linear_probing/inductive_tabicl_reference.csv` |
| Imputation, all tools | `src/pome_evaluation/impute_graph_based.py` (POME), `scripts/impute_{baselines,hivae,tabimpute,tabicl}.py` (`container/submit_imputation_mechanisms.sh`, `container/submit_imputation_grid.sh`) | `data/imputation_data/<tool>/` |
| Supplement experiments | `scripts/generate_imputation_epoch_results.py` (S8), `scripts/generate_inductive_stopping_ablation.py` (S5), `scripts/evaluate_inductive_init.py`, `scripts/generate_imputation_ablation_runs.py`, `scripts/benchmark_pome_resources.py` (S7) | see the sections above |

### 4. Scores
- Imputation: `scripts/generate_mechanism_imputation_results.py` (MCAR/MAR/MNAR, all tools) and
  `scripts/generate_imputation_results.py` (MCAR, POME binning grid and ablations): MAE,
  per-variable range-normalized MAE and per-variable balanced accuracy against the held-out values.
- Probing: `scripts/linear_probe_inductive_embeddings.py --probe {logreg,mlp}`.
- Clustering, cluster stability and 2D preservation: inside `scripts/generate_unsupervised_figure.py`.
- AT recommendation: `scripts/generate_survival_results.py`; variable semantics:
  `scripts/analyze_variable_representation_stability.py`; S5: `scripts/inductive_stopping_criteria_ablation.py`.

### 5. Figures
See the figure table at the top of "Generating manuscript figures". `REPRODUCE_IMPUTATION_FIGURES.md` is
the detailed runbook for all imputation figures.
