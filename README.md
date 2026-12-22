# Training-Free Improvement of Hematology Foundation Models

## 1. Environment Setup

Install the packages listed in [`requirements.txt`](requirements.txt)

```bash
pip install -r requirements.txt
```

---

## 2. Run the Setup Scripts

```bash
./scripts/setup_external.sh
```

Creates `external/` and clones the two external repositories (`MarrLab/DinoBloom` and `zxaoyou/segmentation_WBC`)

---

## 3. Dataset Preprocessing

Download raw datasets via `scripts/download_raw_datasets.sh` and pack them into memory-mappable `images.npy`, `meta.npz`, and `manifest.json` files:

```bash
sbatch jobs/preprocess_dataset.sbatch <dataset_name> <input_dir> /p/project1/hai_1421/shared/group4/data
```

---

## 4. Layer-Wise Feature Extraction

Extract per-layer CLS tokens, mean patch tokens, raw CLS-to-patch attention probabilities, token L2 norms, and CLS-vs-patch cosine similarities into memory-mappable `float32` `.npy` files under `<output_dir>/<dataset_name>/<model_name>/`:

```bash
sbatch jobs/extract_layerwise.sbatch \
  dinobloom_l \
  /p/project1/hai_1421/shared/group4/models/DinoBloom-L/DinoBloom-L.pth \
  acevedo \
  /p/project1/hai_1421/shared/group4/data/acevedo \
  /p/project1/hai_1421/shared/group4/data/features
```

---

## 5. Layer-Wise Analysis & Plotting

Compute representation geometry, Linear CKA, Mutual k-NN overlaps (`k=2, 20`), CLS-to-patch cosine similarity, and attention heatmaps/entropy, saving `metrics.npz`, `summary.json`, and `plots/` under `/p/project1/hai_1421/<user>/results/runs/<dataset_name>_<model_name>/`:

```bash
sbatch jobs/analyze_layerwise.sbatch /p/project1/hai_1421/shared/group4/data/features/acevedo/dinobloom_l
```

Pass `--ttr` on Test-Time Register feature directories to validate `REG` arrays.

Existing runs can be replotted from saved `metrics.npz` and `summary.json` without recomputing metrics:

```bash
python src/analyze_layerwise.py --replot-dir /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l
```

---

## 6. Downstream Evaluation per Layer

Evaluate every layer's CLS, mean patch, and CLS+mean patch representations across weighted 1-NN/20-NN, k-NN retrieval (`Precision@k` / `Recall@k`), L2 linear probe, rare-class (bottom-25%) Tail-F1, and 5-/20-shot probing on a deterministic 80/20 leak-free split, saving `metrics.npz`, `summary.json`, and `plots/` under `/p/project1/hai_1421/<user>/results/runs/<dataset_name>_<model_name>_downstream/`:

```bash
sbatch jobs/eval_downstream.sbatch /p/project1/hai_1421/shared/group4/data/features/acevedo/dinobloom_l
```

Optional forwarded flags include `--label-key labels` (to use Acevedo's 8 coarse classes instead of the default `labels_fine` 13 fine classes), `--representations attn ffn block` (defaults to `block` only), and `--ttr` (to validate and evaluate the test-time `REG` token as a 4th representation).

---

## 7. Metric-to-Downstream Correlation & Gain Analysis

Compute Spearman rank correlations (full depth and second half of layers) and Gain-over-Last-Layer heatmaps across label-free metrics × downstream tasks for `cls` and `patch_mean`, saving outputs under `<output_dir>/<dataset_name>_<model_name>_correlation/`:

```bash
python src/correlate_metrics_downstream.py \
  --analysis-dir /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l \
  --downstream-dir /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l_downstream \
  --output-dir /p/project1/hai_1421/<user>/results/runs
```

---

## 8. Leave-One-Dataset-Out (LODO) Layer Selection

Run Leave-One-Dataset-Out validation across all datasets (defaulting to `--layer-range second_half`, `--representations block`, excluding monotonic final-layer metrics unless `--include-monotonic` is passed, evaluating `knn_1`/`knn_20`/`linear`/`fewshot_5`/`fewshot_20` for classification and `Precision@k` for retrieval across `cls`, `patch_mean`, plus `reg` when `--ttr` is passed), writing `report.txt`, `summary.json`, `lodo_results.npz`, and per-fold + averaged heatmaps (`plots/fold_<dataset>/`, `plots/avg/`) directly into `--output-dir`:

```bash
python src/lodo_layer_selection.py \
  --analysis-dirs \
    /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l \
    /p/project1/hai_1421/<user>/results/runs/ku_optofil_pbc_dinobloom_l \
    /p/project1/hai_1421/<user>/results/runs/mll23_dinobloom_l \
  --downstream-dirs \
    /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l_downstream \
    /p/project1/hai_1421/<user>/results/runs/ku_optofil_pbc_dinobloom_l_downstream \
    /p/project1/hai_1421/<user>/results/runs/mll23_dinobloom_l_downstream \
  --output-dir /p/project1/hai_1421/<user>/results/runs/dinobloom_l_lodo
```

---

## 9. Anisotropy Post-Processing Ablation

Evaluate individual training-free anisotropy remedies (`raw`, `centering`, `abtt`, `standardization`, `soft_whitening`, `pca_truncation`, `pca_soft_whitening`) across all downstream probes (configurable via `--pca-dim`, default `256`), saving full per-variant folders (`metrics.npz`, `summary.json`, `plots/`) plus `ablation_report.txt`, `ablation_summary.json`, and `comparison_plots/` under `/p/project1/hai_1421/<user>/results/runs/<dataset_name>_<model_name>_anisotropy_ablation/`:

```bash
sbatch jobs/ablate_anisotropy_downstream.sbatch /p/project1/hai_1421/shared/group4/data/features/acevedo/dinobloom_l
```

Pass `--ttr` on Test-Time Register feature directories to include `REG` across all ablation variants, spectral geometry summaries, comparison plots, and per-variant plots.

---

## 10. Test-Time Registers (TTR) Ablation

Mitigate high-norm outlier tokens without retraining (Jiang et al., NeurIPS 2025) in three stages:

1. **Calibrate register neurons** on an unlabeled subset of the training split (`1,000` images by default), auto-detecting `top_layer` and the outlier threshold from an existing analysis run and saving `register_neurons.json`, `neuron_activations.npz`, and `summary.txt` under `/p/project1/hai_1421/<user>/results/runs/<dataset_name>_<model_name>_register_neurons/`:

```bash
sbatch jobs/find_register_neurons.sbatch /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l
```

2. **Extract frozen TTR features** by appending 1 zero-initialized `REG` token at the end of the sequence (`idx = -1`), redirecting calibrated register-neuron MLP max activations into `REG`, zeroing non-register tokens on those neurons, and discarding `REG` when pooling/attending over patches—saving all 23 `.npy` arrays (`reg_*`, `reg_norm_*`, `cls_to_reg_attn`, plus the 16 standard arrays) and `manifest.json` under `/p/project1/hai_1421/shared/group4/data/features/<dataset_name>/<model_name>_ttr/`:

```bash
sbatch jobs/extract_layerwise_ttr.sbatch /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l_register_neurons
```

   *Attention-weighted patch ablation (`_ttr_att`)*: replace uniform spatial patch averaging with head-averaged, patch-renormalized `CLS -> patch` attention weighting (with `REG` excluded), saving under `/p/project1/hai_1421/shared/group4/data/features/<dataset_name>/<model_name>_ttr_att/` using the same `patch_mean_{attn,ffn,block}.npy` filenames for zero-edit compatibility across `analyze_layerwise`, `eval_downstream`, `ablate_anisotropy_downstream`, and `lodo_layer_selection`:

```bash
sbatch jobs/extract_layerwise_ttr_att.sbatch /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l_register_neurons
```

3. **Analyze & evaluate downstream performance** with `--ttr` (outputs save under `results/runs/<dataset_name>_<model_name>_ttr/` and `results/runs/<dataset_name>_<model_name>_ttr_downstream/`):

```bash
sbatch jobs/analyze_layerwise.sbatch /p/project1/hai_1421/shared/group4/data/features/acevedo/dinobloom_l_ttr --ttr
sbatch jobs/eval_downstream.sbatch /p/project1/hai_1421/shared/group4/data/features/acevedo/dinobloom_l_ttr --ttr
```

4. **Run LODO layer selection with `--ttr`** across all 3 datasets (including `reg` alongside `cls` and `patch_mean`):

```bash
python src/lodo_layer_selection.py \
  --analysis-dirs \
    /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l_ttr \
    /p/project1/hai_1421/<user>/results/runs/ku_optofil_pbc_dinobloom_l_ttr \
    /p/project1/hai_1421/<user>/results/runs/mll23_dinobloom_l_ttr \
  --downstream-dirs \
    /p/project1/hai_1421/<user>/results/runs/acevedo_dinobloom_l_ttr_downstream \
    /p/project1/hai_1421/<user>/results/runs/ku_optofil_pbc_dinobloom_l_ttr_downstream \
    /p/project1/hai_1421/<user>/results/runs/mll23_dinobloom_l_ttr_downstream \
  --output-dir /p/project1/hai_1421/<user>/results/runs/dinobloom_l_ttr_lodo \
  --ttr
```

---

## 11. Layer-Wise Dense Probing (Segmentation)

Evaluate frozen `block` spatial patch tokens across all layers **on the fly** (no `(N, L, P, D)` patch features persisted to disk) using lightweight `1×1` linear segmentation probes (`BatchNorm2d(affine=False)` + `Conv2d`) trained with unweighted Cross-Entropy and selected per layer on `val_miou` across a learning rate grid:

```bash
sbatch jobs/eval_dense_probing.sbatch \
  dinobloom_l \
  /p/project1/hai_1421/shared/group4/models/DinoBloom-L/DinoBloom-L.pth \
  wbcattplus \
  /p/project1/hai_1421/shared/group4/data/wbcattplus
```

Pass `--calibration-dir <register_neurons_run_dir>` to evaluate with frozen Test-Time Register hooks, and `--replot-dir <dense_probing_run_dir>` to regenerate all 7 plots from `metrics.npz` and `summary.json` without a GPU.

---

## Project Structure

```text
.
├── external/                          # Populated by scripts/setup_external.sh
│   ├── DinoBloom/
│   └── segmentation_WBC/
├── notebooks/
├── jobs/
│   ├── ablate_anisotropy_downstream.sbatch
│   ├── analyze_layerwise.sbatch
│   ├── eval_dense_probing.sbatch
│   ├── eval_downstream.sbatch
│   ├── extract_layerwise.sbatch
│   ├── extract_layerwise_ttr.sbatch
│   ├── extract_layerwise_ttr_att.sbatch
│   ├── find_register_neurons.sbatch
│   ├── job_template.sbatch
│   └── preprocess_dataset.sbatch
├── scripts/
│   ├── download_raw_datasets.sh
│   ├── preprocess_dataset.py
│   └── setup_external.sh
├── src/
│   ├── ablate_anisotropy_downstream.py
│   ├── analyze_layerwise.py
│   ├── correlate_metrics_downstream.py
│   ├── eval_dense_probing.py
│   ├── eval_downstream.py
│   ├── extract_layerwise.py
│   ├── extract_layerwise_ttr.py
│   ├── extract_layerwise_ttr_att.py
│   ├── find_register_neurons.py
│   └── lodo_layer_selection.py
├── README.md
└── requirements.txt
```

User folder structure:

```text
/p/project1/hai_1421/<user>/
├── env.sh                 # Loads modules + activates ../venv + sets cache paths
├── venv/                  # Python environment (safe from git clean / re-clones)
├── results/
│   ├── logs/              # Slurm .out logs
│   └── runs/              # Analysis outputs, metrics, plots, checkpoints
└── your-repo/             
```

**Shared data:** one copy for everyone in `hai_1421`:

```text
/p/project1/hai_1421/shared/group4/
├── data/
│   ├── acevedo/           # images.npy, meta.npz, manifest.json
│   ├── ku_optofil_pbc/    # images.npy, meta.npz, manifest.json
│   ├── mll23/             # images.npy, meta.npz, manifest.json
│   └── features/          # <dataset>/<model>/ layer-wise .npy arrays + manifest.json
└── models/
    ├── DinoBloom-L/
    ├── DINOv2-L/
    ├── ViT-L/
    └── <model-name>/      # new models go in their own folder, with a short README on how to load them
```
