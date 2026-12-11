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

## Project Structure

```text
.
├── external/           # Populated by scripts/setup_external.sh
│   ├── DinoBloom/
│   └── segmentation_WBC/
├── notebooks/
├── jobs/
│   ├── job_template.sbatch
│   └── preprocess_dataset.sbatch
├── scripts/
│   ├── download_raw_datasets.sh
│   ├── preprocess_dataset.py
│   └── setup_external.sh
├── src/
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
│   └── runs/              # Training outputs, checkpoints, evaluation artifacts
└── your-repo/             
```

**Shared data:** one copy for everyone in `hai_1421`:

```text
/p/project1/hai_1421/shared/group4/
├── data/
│   ├── acevedo/        # images.npy, meta.npz, manifest.json
│   ├── ku_optofil_pbc/ # images.npy, meta.npz, manifest.json
│   └── mll23/          # images.npy, meta.npz, manifest.json
└── models/
    └── <model-name>/   new models go in their own folder, with a short README on how to load them
```
