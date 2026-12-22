#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --job-name=eval-dense-probing
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

set -euo pipefail
umask 002

usage() {
  cat <<EOF
Usage: sbatch $(basename "$0") <model_name> <checkpoint_path> <dataset_name> <dataset_dir> [extra args...]

Arguments:
  model_name       One of: dinobloom_l, dinobloom_b, dinobloom_s, dinov2_l, vit_l_16
  checkpoint_path  Path to model checkpoint (.pth)
  dataset_name     Dataset identifier (e.g. wbcattplus)
  dataset_dir      Preprocessed dataset directory containing images.npy, masks.npy, meta.npz
  extra args       Optional flags forwarded to src/eval_dense_probing.py
                   (e.g. --calibration-dir <dir>, --epochs 20, --overwrite)
EOF
}

if [[ $# -lt 4 || -z "$1" || -z "$2" || -z "$3" || -z "$4" ]]; then
  echo "Error: Missing required positional arguments." >&2
  usage >&2
  exit 1
fi

MODEL_NAME="$1"
CHECKPOINT_PATH="$2"
DATASET_NAME="$3"
DATASET_DIR="$4"
shift 4

mkdir -p "/p/project1/hai_1421/${USER}/results/logs" "/p/project1/hai_1421/${USER}/results/runs"
source "/p/project1/hai_1421/${USER}/env.sh"

export HF_HUB_OFFLINE=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/src/eval_dense_probing.py" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [[ ! -f "${REPO_ROOT}/src/eval_dense_probing.py" ]]; then
  echo "Error: Could not locate '${REPO_ROOT}/src/eval_dense_probing.py'." >&2
  exit 1
fi

srun python "${REPO_ROOT}/src/eval_dense_probing.py" \
  --model-name "${MODEL_NAME}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --dataset-name "${DATASET_NAME}" \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "/p/project1/hai_1421/${USER}/results/runs" \
  --num-workers 8 \
  "$@"
