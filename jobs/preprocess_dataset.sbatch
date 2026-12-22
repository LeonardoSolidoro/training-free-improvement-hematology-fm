#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --job-name=preprocess-dataset
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

set -euo pipefail
umask 002

usage() {
  cat <<EOF
Usage: sbatch $(basename "$0") <dataset_name> <input_dir> <output_dir> [extra args...]

Arguments:
  dataset_name   One of: mll23, acevedo, ku_optofil_pbc, wbcattplus
  input_dir      Raw dataset directory path
  output_dir     Output root directory (writes to <output_dir>/<dataset_name>/)
  extra args     Optional flags forwarded to preprocess_dataset.py (e.g. --overwrite)
EOF
}

if [[ $# -lt 3 || -z "$1" || -z "$2" || -z "$3" ]]; then
  echo "Error: Missing required positional arguments." >&2
  usage >&2
  exit 1
fi

DATASET_NAME="$1"
INPUT_DIR="$2"
OUTPUT_DIR="$3"
shift 3

mkdir -p "/p/project1/hai_1421/${USER}/results/logs" "/p/project1/hai_1421/${USER}/results/runs"
source "/p/project1/hai_1421/${USER}/env.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/preprocess_dataset.py" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [[ ! -f "${REPO_ROOT}/scripts/preprocess_dataset.py" ]]; then
  echo "Error: Could not locate '${REPO_ROOT}/scripts/preprocess_dataset.py'." >&2
  exit 1
fi

srun python "${REPO_ROOT}/scripts/preprocess_dataset.py" \
  --dataset-name "${DATASET_NAME}" \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-workers "${SLURM_CPUS_PER_TASK:-16}" \
  "$@"
