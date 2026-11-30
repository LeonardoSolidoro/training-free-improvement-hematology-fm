# Training-Free Improvement of Hematology Foundation Models

## 1. Environment Setup

Create and activate the `group4` Conda environment, then install the packages listed in [`requirements.txt`](requirements.txt)

```bash
conda create -n group4 python=3.10 -y
conda activate group4
pip install -r requirements.txt
```

---

## 2. Run the Setup Scripts

```bash
./scripts/setup_external.sh
```

Creates `external/` and clones the two external repositories (`MarrLab/DinoBloom` and `zxaoyou/segmentation_WBC`)

```bash
# Downloads DinoBloom-S (default: small)
./scripts/setup_model.sh

# Or specify a size explicitly
./scripts/setup_model.sh --size large
```

```bash
# Download and format all 3 datasets
./scripts/setup_dataset.sh

# Or run specific dataset(s) only
./scripts/setup_dataset.sh --only mll23
./scripts/setup_dataset.sh --only acevedo --only ku_optofil_pbc
```

Downloads and formats the datasets into `dataset/` in a unified `<dataset>/<class_name>/<image>` directory layout

Included datasets:
- **`mll23`**
- **`acevedo`**
- **`ku_optofil_pbc`**

---

## Project Structure

```text
.
├── dataset/            # Populated by scripts/setup_dataset.sh
│   ├── acevedo/
│   ├── ku_optofil_pbc/
│   └── mll23/
├── external/           # Populated by scripts/setup_external.sh
│   ├── DinoBloom/
│   └── segmentation_WBC/
├── models/             # Populated by scripts/setup_model.sh
├── notebooks/
├── outputs/
├── scripts/
│   ├── setup_dataset.sh
│   ├── setup_external.sh
│   └── setup_model.sh
├── src/
├── README.md
└── requirements.txt
```
