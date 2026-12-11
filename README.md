# POME Evaluation

Python code to reproduce all figures and analyses used for the evaluation of POME.

## Installation

### Using conda

```bash
conda env create -f environment.yml
conda activate hancock_survival
```

### Using pip

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
```

On the Helma cluster, use the Apptainer image instead: `container/run.sh <script>` for CPU
steps and `sbatch container/submit.sh <script>` for GPU steps (H200). See `container/README.md`.

## POME

All POME scripts use POME's own defaults (current `main` of the POME repository). The sample and
value encodings are fixed at their spectral initialization, and only the variable encodings `e_j`
are learned, anchored to their initialization. Numeric imputation uses the learned `e_j`.

POME results carry the tag `_pome` and are the scripts' default output locations, e.g.
`data/embeddings_pome` and `imputed_*_pome`. The inductive analyses (early stopping on the smoothed
held-out link AUC) write their embeddings to `output/inductive_pome`. The published results
(untagged files) were made with an earlier POME and are never overwritten. To regenerate them,
check out the tag `pre-pome-1.4` of this repo and install POME at commit `fac3b24`.

POME fits are only reproducible across processes with a fixed hash seed. Set
`PYTHONHASHSEED=0` when exact reproducibility matters.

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
| Layer-type ablations | `scripts/plot_ablation_layer_type{,_clustering,_inductive}.py` | `output/{imputation,clustering}_ablation_layer_type.pdf`, `output/inductive_ablation_layer_type_{logreg,mlp}.pdf` |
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

**Competitors (HI-VAE, SAINT, missForest + autoencoder)** → `output/unsupervised/unsupervised_clustering_pome_competitors.pdf`.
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
- `MFAE`: missForest imputation of the full tables, with the settings of the imputation
  benchmark (`scripts/impute_full_missforest.py`). A plain MLP autoencoder then runs on the
  completed tables (z-scored continuous + one-hot categorical; p-256-128-d, ReLU; MSE; Adam
  1e-3, batch 64, 100 epochs). The embedding is the bottleneck
  (`scripts/embed_autoencoder.py`, `pome_eval.sif`, CPU).
```bash
bash container/build.sh saint                                   # once, on a frontend
sbatch --export=POME_EVAL_SIF=$(ws_find pome_eval)/containers/hivae.sif,PYTHONHASHSEED=0 \
    container/submit.sh scripts/embed_hivae.py --jobs 8
sbatch --export=POME_EVAL_SIF=$(ws_find pome_eval)/containers/saint.sif,PYTHONHASHSEED=0 \
    container/submit.sh scripts/embed_saint.py
sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/impute_full_missforest.py
container/run.sh scripts/embed_autoencoder.py                   # after the missForest job
container/run.sh scripts/generate_unsupervised_figure.py        # default --methods POME UMAP HI-VAE SAINT missForest+AE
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
- `mlp`: one hidden layer of 64 ReLU units with early stopping; the L2 penalty is tuned by an inner
  3-fold CV on the training split → `output/linear_probing/inductive_mlp_probing_results.csv`

`scripts/plot_inductive_linear_probing.py` draws both probes in one figure,
`output/linear_probing/inductive_probing_results.pdf`. Panels b-i show one target each: for every
embedding size and method, the median AP of the logistic regression (filled circle) and of the MLP
(empty circle), joined by a line in the method's colour. Panel a has two bars per method (filled =
logistic regression, empty = MLP) counting the targets on which the method has the best median AP.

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
  - **missForest + autoencoder**: `scripts/embed_mfae_inductive.py` (CPU). missForest is fit on the
    training split and imputes train + test (cached in `_mfae_imputed/`). The design matrix uses
    training z-scores and training one-hot categories, and the autoencoder is trained on the training
    rows only.

**Supervised reference: TabICL.** `scripts/tabicl_inductive_reference.py` fits the pre-trained tabular
foundation model TabICL (`tabicl` 2.2.0, default settings and checkpoint `tabicl-classifier-v2-20260212.ckpt`)
with its classical `fit`/`predict_proba` on the raw training-split table and the target labels, and
scores the test split → `output/linear_probing/inductive_tabicl_reference.csv` (one row per split and
target). It produces no embedding and uses no probe, and it sees the labels, so it is not a competitor
but an upper reference: each target panel draws its median AP over splits as a dashed line. It takes no
part in the panel-a win count; the plot script prints how many wins also beat it (one so far: POME with the
logistic regression on TCGA-LUAD Disease Free Status). TabICL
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
sbatch --job-name=ind_mfae container/submit.sh scripts/embed_mfae_inductive.py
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

The stopping and initialization ablations use the logistic regression on the raw (not z-scored)
embedding coordinates (`probe_one(..., standardize=False)`).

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
layer-type ablations read `data/embeddings_pome_{gcn,sage}` and `output/inductive_pome_{gcn,sage}`.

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

### Supplement resource benchmark (Fig. S7)

Runtime and peak GPU/host memory of POME in embedding mode (defaults, `enable_imputation=False`,
i.e. GAT, 2000 epochs, d = 32) on simulated mixed-type data over samples {1k ... 50k} x variables
{10 ... 400}, for both `Embedder(efficient="runtime")` (default, all negatives precomputed) and
`efficient="memory"` (negatives drawn per epoch) on one H200, `"runtime"` on 48 CPU cores, plus a
50 % missingness slice on the H200 in both modes, 3 seeds each:
```bash
container/submit_resource_benchmark.sh                        # one job per config, mode and seed -> runs_emb/
python3 scripts/record_killed_resource_runs.py --since 2026-12-10   # rows for jobs killed at the host-RAM limit
container/run.sh scripts/plot_supplement_resource_benchmark.py   # -> output/resource_benchmark/resource_benchmark.pdf
```
CPU jobs (48 cores) are limited to 93.6 GB host RAM; Slurm kills the larger ones before they can write
a result, so `record_killed_resource_runs.py` records them from `sacct` as `host_oom`.
The figure (3 x 2) shows GPU embedding time and GPU memory for `"runtime"` (a, b) and `"memory"`
(c, d) on shared colour scales, CPU embedding time (e) and GPU memory vs. observed entries with one
linear fit per mode (f); host RAM is in `output/resource_benchmark/resource_benchmark_summary.csv`.

### Supplement imputation across epochs

Simply use the notebook located at `scripts/plot_supplement_imputation_epochs.ipynb`.
It reads `data/{DATASET}_imputation_per_epoch_pome_sage.csv`, written by the GPU script
`scripts/generate_imputation_epoch_results.py` on the MCAR masks (see
`REPRODUCE_IMPUTATION_FIGURES.md`).

## Analysis scripts for POME Evaluation
All of the following scripts for re-running the performed analyses on POME are located in the directory `src/pome_evaluation`.
### Compute low-dimensional UMAP embeddings

For computing the UMAP baseline embeddings, run `scripts/embed_umap.py` (a port of
`src/pome_evaluation/embed_UMAP_combined.py`, which made the HANCOCK and TCGA-LUAD UMAP embeddings;
`--datasets`, `--dims`, `--runs`). The inductive UMAP embeddings, including the single-modality
variants, come from `scripts/generate_inductive_embeddings.py --methods umap`.

### Unsupervised clusterability and visualization

Clustering scores, cluster stability, 2D projections and their distance and cluster
preservation are all computed by `scripts/generate_unsupervised_figure.py` (see
"Unsupervised stratification results" above).

### Analyze supervised learning results

For comparing how well the embeddings of POME and its competitors predict held-out target variables, run `scripts/linear_probe_inductive_embeddings.py` (logistic regression, or `--probe mlp`, both on z-scored coordinates; TabICL fit on the raw data with the labels as an upper reference). It probes every dataset and method into one tidy CSV, fitting on each training split and scoring the held-out test split.

### Generate simulated missingness datasets

Run `scripts/generate_simulated_missingness.py` (MCAR, MAR and MNAR masks; design in its
docstring). The imputers are `src/pome_evaluation/impute_graph_based.py`,
`scripts/impute_baselines.py`, `scripts/impute_hivae.py`, `scripts/impute_tabimpute.py` and
`scripts/impute_tabicl.py`.

### Analyze imputation results

Mean absolute errors, per-variable range-normalized MAE and multiclass accuracies of the imputed
values against the held-out ground truth are computed by `scripts/generate_imputation_results.py`
(MCAR, POME grid) and `scripts/generate_mechanism_imputation_results.py` (MCAR/MAR/MNAR).
