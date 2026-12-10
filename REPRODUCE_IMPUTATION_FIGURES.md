# Reproducing the imputation figures

Every imputation result is computed on the masks of `scripts/generate_simulated_missingness.py`:
MCAR, MAR and MNAR, each at missingness ratios 15/30/45/60/75 % x 10 runs per dataset, under the
dataset labels `{DATASET}_{mcar,mar,mnar}`. MCAR is the main benchmark (main figure, binning,
embedding size, training epochs, ablations); MAR/MNAR answer the reviewer's informative-missingness
question. The original MCAR-only benchmark (`{DATASET}` labels, masks drawn by the former
`generate_simulated_missingness.ipynb`, per-tool notebooks) was removed; the new MCAR masks replace
it. It is still in the git history before the commit that removed it.

The ratios were 1/5/10/25/50 % until 2026-12-07. All MCAR analyses of section 2 (main setting,
binning x dimension grid, 250/500/1000 epochs, per-epoch snapshots, ablations) were rerun on the
current masks and ratios on 2026-12-07.

Run everything **from the project root** on Helma through the Apptainer image
(`container/run.sh <script>` on a frontend, `sbatch container/submit.sh <script>` for jobs; see
`container/README.md`). POME runs use `~/Projects/POME.git` and need `PYTHONHASHSEED=0` (fits differ
across processes otherwise); `submit.sh` runs with `--export=NONE`, so environment variables must be
passed with `sbatch --export=...`. MIMIC data are licensed and gitignored; MIMIC steps are skipped if
its files are absent.

**GNN layer.** Since 2026-12-10 POME's imputation mode uses GraphSAGE layers by default
(`Embedder(enable_imputation=True)` with `layer_type=None`), embeddings without imputation keep GAT
(see section 5 for the layer-type ablations behind this choice). The MCAR/MAR/MNAR figures of section 4
show POME with GraphSAGE (`imputed_*_pome_sage`), and so do the supplementary MCAR analyses (binning x
dimension grid, embedding size, 250/500/1000 epochs, per-epoch snapshots, ablations 2-4 as `sage_*`
variants, resource benchmark), rerun on 2026-12-10. The earlier GAT results keep their names
(`imputed_*_pome`, `_pome_e{N}`, `*_imputation_per_epoch_pome.csv`, ablation variants without
`sage_`, `output/resource_benchmark/runs_gat/`); `--layer-type GAT` reproduces them.

## 1. Masks

```bash
container/run.sh scripts/generate_simulated_missingness.py      # CPU, ~7 min, all datasets x mechanisms
```

- Unmasked tables: `data/imputation_base/{DATASET}.tsv` (POME graph layout + `type` column; rebuilt
  once from the originally published MCAR files and verified against a second one).
- Design (per-variable exact masking ratio, weights `exp(beta * score)`, beta = 1; drivers are
  masked under MCAR and MNAR and never masked under MAR; under MAR/MNAR a per-variable coin decides
  whether high or low values, resp. the less frequent levels or the most frequent level, are masked
  preferentially): docstring of the script.
- Outputs per label: `data/imputation_groundtruth/{label}/masked_values_{ratio}_{run}.pkl`,
  `data/imputation_data/pome_based/{label}/simulated_data/` (graph layout) and
  `data/imputation_data/missforest/{label}/simulated_data/` (samples x variables, input of all other
  tools); diagnostics in `output/simulated_missingness/diagnostics.csv`.
- Every draw is seeded from (dataset, mechanism, ratio, run); regenerating gives byte-identical files.
  The masks and imputations (~2 GB without MIMIC) are not in git.

## 2. Imputation jobs

| What | Command | Output dir (per label) |
|---|---|---|
| Main setting, all tools, MCAR/MAR/MNAR | `container/submit_imputation_mechanisms.sh` (9 POME z/15/d32 jobs with POME's default GraphSAGE layer, baselines, HI-VAE, 9 TabImpute, 5 TabICL) | see below |
| POME d = 16, 64 (main setting) | `PARTS=pome DIMS="16 64" container/submit_imputation_mechanisms.sh` | `pome_based/{label}/imputed_z_15_{dim}_pome_sage` |
| POME with GAT, d = 16/32/64 (former default, `data/imputation_mechanisms_results_gat.csv`) | per dataset x mechanism: `sbatch --export=PYTHONHASHSEED=0 container/submit.sh src/pome_evaluation/impute_graph_based.py --datasets $DS --mechanisms $M --discretizations z --bins 15 --dims 16 32 64 --layer-type GAT` | `pome_based/{label}/imputed_z_15_{dim}_pome` |
| POME binning x dimension grid (MCAR) | `DISCS=z BINS="7 11" container/submit_imputation_grid.sh` and `DISCS=nonlinear container/submit_imputation_grid.sh` (the z/15 cells come from the main setting) | `pome_based/{DATASET}_mcar/imputed_{disc}_{bins}_{dim}_pome_sage` |
| POME with 250/500/1000 epochs (MCAR) | per dataset and N: `sbatch --export=PYTHONHASHSEED=0 container/submit.sh src/pome_evaluation/impute_graph_based.py --datasets $DS --mechanisms mcar --discretizations z --bins 15 --dims 64 --epochs $N --output-suffix _pome_sage_e$N` | `.../imputed_z_15_64_pome_sage_e$N` |
| POME per-epoch snapshots (MCAR) | per dataset: `sbatch --export=PYTHONHASHSEED=0 container/submit.sh scripts/generate_imputation_epoch_results.py --datasets $ds` (lowercase: hancock, luad, mimic) | `data/{DATASET}_imputation_per_epoch_pome_sage.csv` |
| POME ablations (MCAR) | once `container/prepare_pome_patch.sh pome_imputation_ablations` (POME + `patches/pome_imputation_ablations.patch` -> `build/pome_imputation_ablations`), then per dataset x variant with `POME_REPO` = that copy, see the docstring of `scripts/generate_imputation_ablation_runs.py` (figures: variants `default`, `gcn`, `sage` and `sage_*`) | `.../imputed_z_15_64_abl_{variant}` |

Tool outputs: `data/imputation_data/{meanmode,knn,missforest,autocomplete,hivae,tabimpute,tabicl}/{label}/imputed_data/`
(samples x variables), POME `pome_based/{label}/imputed_*`. Every script skips files that already
exist, so re-submitting only fills gaps.

Notes:
- `scripts/impute_baselines.py` runs Mean/Mode, k-NN, MissForest and AutoComplete (CPU, files in
  parallel). AutoComplete needs `~/Projects/AutoComplete.git` at `de78189` (last commit with
  `fit.py`; override with `AUTOCOMPLETE_REPO`). `fit.py` standardizes with its first 80 % of rows;
  columns constant there are left out (they give a NaN loss otherwise) and the entries AutoComplete
  cannot impute get Mean/Mode -- counts per file in `output/imputation_mechanisms/impute_baselines_log.csv`
  (`n_fallback`).
- MissForest (`missforest` package defaults: LightGBM with linear trees) predicts the most frequent
  level for categoricals, so its categorical scores equal Mean/Mode's.
- TabImpute needs ~3-6 min per file; the submit script runs one job per dataset x mechanism to
  stay under the 12 h limit.
- TabICL (`scripts/impute_tabicl.py`, `tabicl` 2.2.0 `TabICLUnsupervised.impute`, package defaults)
  runs in `pome_eval.sif` with `tabicl` from `$(ws_find pome_eval)/pylib`. It reads both checkpoints
  (`tabicl-{classifier,regressor}-v2-20260212.ckpt`, HF repo `jingang/TabICL`) from
  `$(ws_find pome_eval)/models/tabicl/`, since compute nodes cannot download. About 45 s per file for
  HANCOCK, 55 s for TCGA-LUAD and 2 min for MIMIC on an H200, hence one job each for HANCOCK and
  TCGA-LUAD and one per mechanism for MIMIC.
- `submit_imputation_grid.sh` (GAT) and the GAT row above both write the z/15 MCAR `_pome`
  directories; do not run them for the same cell at the same time.

## 3. Scores

```bash
# MCAR/MAR/MNAR, all tools incl. Mean/Mode -> data/imputation_mechanisms_results.csv (+ coverage table);
# POME = GraphSAGE (imputed_*_pome_sage)
container/run.sh scripts/generate_mechanism_imputation_results.py --dims 16 32 64
# same with POME = GAT (former default)
container/run.sh scripts/generate_mechanism_imputation_results.py --dims 16 32 64 \
    --pome-suffix _pome --out data/imputation_mechanisms_results_gat.csv

# MCAR, one table per (dataset, discretization, bins) with the competitors and all POME dims
container/run.sh scripts/generate_imputation_results.py --overwrite            # -> data/{DATASET}_imputation_{disc}_bins_{bins}_pome_sage.csv
for N in 250 500 1000; do
  container/run.sh scripts/generate_imputation_results.py --discretization z --bins 15 --dims 64 \
      --pome-suffix _pome_sage_e$N --overwrite
done
for V in $(container/run.sh scripts/generate_imputation_ablation_runs.py --list | tail -1); do
  container/run.sh scripts/generate_imputation_results.py --discretization z --bins 15 --dims 64 \
      --pome-suffix _abl_$V --overwrite
done
```

Both scorers use the same metrics (MAE, MAPE, per-variable range-normalized MAE `nmae_cont`,
categorical accuracy `acc_cat` and balanced accuracy `bacc_cat`) and agree to ~1e-13 on the shared cells.

**Categorical score in all figures: `bacc_cat`** (since 2026-12-08, reviewer request), computed by
`pome_evaluation.imputation_benchmark.macro_balanced_accuracy`: per masked file, the balanced
accuracy (mean recall over the classes present in the held-out truth) of each categorical variable,
then the unweighted mean over the variables. Pooled `acc_cat` stays in the tables but is dominated by
majority classes (Mean/Mode reaches 0.86 on HANCOCK). The figure modules read the column name from
`imputation_analysis.CAT_SCORE`.

## 4. Figures

| Figure | Command |
|---|---|
| Main figure (MCAR, all competitors) `output/imputation_ranks_with_competitors_{dim}_pome.pdf` | `container/run.sh scripts/generate_imputation_figure.py --dim {16,32,64}` |
| Per mechanism `output/imputation_mechanisms/imputation_ranks_with_competitors_{dim}_{mcar,mar,mnar}.pdf` (no Mean/Mode; the MCAR one equals the main figure) | `container/run.sh scripts/generate_mechanism_imputation_figure.py` |
| Per-dataset violins only (2 x 3: categorical bacc / numeric nMAE x HANCOCK, MIMIC-IV, TCGA-LUAD; all ratios pooled, Mann-Whitney vs. POME) `output/imputation_mechanisms/imputation_violins_{dim}_{mcar,mar,mnar}.pdf` | `container/run.sh scripts/generate_mechanism_imputation_violins.py` |
| Alternative: ranks MCAR/MAR/MNAR side by side + worst-case fold change to the best tool `output/imputation_mechanisms/imputation_ranks_foldchange_{dim}_bacc.pdf` (max over 3 datasets x 5 ratios x 10 runs; `--cat-metric acc_cat` gives the pooled-accuracy version without suffix) | `container/run.sh scripts/generate_mechanism_rank_foldchange_figure.py --dim {16,32,64}` |
| Binning effects `output/imputation_binning_effects_pome.pdf` | `container/run.sh scripts/generate_imputation_binning_figure.py` |
| Embedding size `output/imputation_dims_pome_z15.pdf` | `container/run.sh scripts/generate_imputation_dim_figure.py` |
| Imputation vs. training epochs `scripts/supplement_imputation_per_epoch.pdf` | `container/run.sh scripts/plot_supplement_imputation_epochs.ipynb` |
| Fewer training epochs `output/training_epochs/training_epochs.pdf` (imputation + clustering) | `container/run.sh scripts/compare_training_epochs.py` |
| Ablations `output/imputation_ablation_*.pdf` + `output/imputation_ablations/` | `container/run.sh scripts/analyze_imputation_ablations.py`, `scripts/plot_ablation_{layer_type,sample_encodings,shared_bins,regressor_input}.py` |

The figure scripts recompute their rank tables on every run. The mechanism figure skips any
(dim, mechanism) whose results are incomplete (not 50 files per tool and dataset).

**Reproducibility caveat:** despite the fixed seeds, POME re-runs do not reproduce `mae_cont`
bit-for-bit (the continuous regression head drifts most at ratio 0.01, where a run holds out only
~50 continuous entries); `acc_cat` is stable to ~0.002. Do not read small per-run MAE differences
between reruns as a real effect.

## 5. GNN layer type (GAT, GCN, GraphSAGE)

Three ablations compare POME's GNN layer: GAT, GCN and GraphSAGE (PyG defaults; GraphSAGE with mean
aggregation and a root weight), all other settings unchanged. They were run with the patched POME of
`container/prepare_pome_patch.sh pome_imputation_ablations` (`POME_REPO=$PWD/build/pome_imputation_ablations`);
POME's `layer_type` option has the same layer code, and its new imputation default reproduces the
patched GraphSAGE imputations bit for bit (checked on one file per dataset).

- **Imputation (MCAR/MAR/MNAR, d = 16/32/64):** GraphSAGE beats GAT on categorical balanced accuracy
  (+0.001 to +0.014, growing with d, every mechanism) at equal nMAE, hence the new imputation default.
  The section 4 figures show GraphSAGE; the GAT table is `data/imputation_mechanisms_results_gat.csv`
  (redraw with `--results` and `--out-dir`). The MCAR d = 64 layer comparison with the per-ratio
  tests is `scripts/plot_ablation_layer_type.py` (section 4, ablations).
- **Clustering (Silhouette, Davies-Bouldin, co-clustering entropy):** embeddings with
  `scripts/generate_embeddings.py --layer-type {GCN,SAGE}` (-> `data/embeddings_pome_{gcn,sage}`), figure
  `container/run.sh scripts/plot_ablation_layer_type_clustering.py` -> `output/clustering_ablation_layer_type.pdf`
  (+ `_tests.csv`, `output/clustering_ablations/`). The layers are about equal.
- **Inductive mode (8 probing targets):** `scripts/generate_inductive_embeddings.py --methods pome
  --layer-type {GCN,SAGE}` (-> `output/inductive_pome_{gcn,sage}`; one GPU job per dataset x layer with
  `--dims 16 32 64 --runs 5`), then `scripts/merge_tuned_epochs.py --output-dir output/inductive_pome_{gcn,sage}`,
  `scripts/linear_probe_inductive_embeddings.py --methods pome --emb-root output/inductive_pome_{gcn,sage}
  --probe {logreg,mlp} --output output/linear_probing/layer_type/inductive_{probe}_probing_results_{gcn,sage}.csv`
  and `container/run.sh scripts/plot_ablation_layer_type_inductive.py` -> `output/inductive_ablation_layer_type_{logreg,mlp}.pdf`
  (+ `_tests`, `_summary`, `_epochs.csv`). GAT and GCN are about equal; GraphSAGE is clearly worse, hence
  GAT stays the default without imputation.
