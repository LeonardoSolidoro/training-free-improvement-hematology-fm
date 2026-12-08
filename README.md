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
├── slurm/
│   └── job_template.sbatch
├── scripts/
│   ├── setup_external.sh
├── src/
├── README.md
└── requirements.txt
```

User folder structure:

```text
/p/project1/hai_1421/solidoro1/
├── env.sh                 # Loads modules + activates ../venv + sets cache paths
├── venv/                  # Python environment (safe from git clean / re-clones)
├── results/               # Training outputs, checkpoints, Slurm .out logs
└── your-repo/             
```

**Shared dataset:** one copy for everyone in `hai_1421`:

```text
/p/project1/hai_1421/shared/bsccm/
├── data/
│   ├── features/       precomputed embeddings
│   └── models -> ../models
└── models/
    ├── DinoBloom-B.pth
    └── <model-name>/   new models go in their own folder, with a short README on how to load them
```
