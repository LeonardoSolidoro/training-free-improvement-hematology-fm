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

---

## Project Structure

```text
.
├── external/                          # Populated by scripts/setup_external.sh
│   ├── DinoBloom/
│   └── segmentation_WBC/
├── notebooks/
├── jobs/
│   ├── analyze_layerwise.sbatch
│   ├── extract_layerwise.sbatch
│   ├── job_template.sbatch
│   └── preprocess_dataset.sbatch
├── scripts/
│   ├── download_raw_datasets.sh
│   ├── preprocess_dataset.py
│   └── setup_external.sh
├── src/
│   ├── analyze_layerwise.py
│   └── extract_layerwise.py
├── tests/
│   └── test_analyze_layerwise.py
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
