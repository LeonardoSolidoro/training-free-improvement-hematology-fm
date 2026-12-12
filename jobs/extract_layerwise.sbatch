#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=extract-layerwise
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

set -euo pipefail
umask 002

usage() {
  cat <<EOF
Usage: sbatch $(basename "$0") <model_name> <checkpoint_path> <dataset_name> <dataset_dir> <output_dir> [extra args...]

Arguments:
  model_name       One of: dinobloom_l, dinobloom_b, dinobloom_s, dinov2_l, vit_l_16
  checkpoint_path  Path to model checkpoint (.pth)
  dataset_name     Dataset identifier (e.g. acevedo, ku_optofil_pbc, mll23)
  dataset_dir      Preprocessed dataset directory containing images.npy
  output_dir       Root output directory (writes to <output_dir>/<dataset_name>/<model_name>/)
  extra args       Optional flags forwarded to src/extract_layerwise.py
                   (e.g. --batch-size 128, --overwrite)
EOF
}

if [[ $# -lt 5 || -z "$1" || -z "$2" || -z "$3" || -z "$4" || -z "$5" ]]; then
  echo "Error: Missing required positional arguments." >&2
  usage >&2
  exit 1
fi

MODEL_NAME="$1"
CHECKPOINT_PATH="$2"
DATASET_NAME="$3"
DATASET_DIR="$4"
OUTPUT_DIR="$5"
shift 5

mkdir -p "/p/project1/hai_1421/${USER}/results/logs" "/p/project1/hai_1421/${USER}/results/runs"
source "/p/project1/hai_1421/${USER}/env.sh"

export HF_HUB_OFFLINE=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/src/extract_layerwise.py" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [[ ! -f "${REPO_ROOT}/src/extract_layerwise.py" ]]; then
  echo "Error: Could not locate '${REPO_ROOT}/src/extract_layerwise.py'." >&2
  exit 1
fi

srun python "${REPO_ROOT}/src/extract_layerwise.py" \
  --model-name "${MODEL_NAME}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --dataset-name "${DATASET_NAME}" \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-workers 8 \
  --batch-size 128 \
  "$@"
