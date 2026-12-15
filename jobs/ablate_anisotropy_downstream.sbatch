#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=ablate-anisotropy
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

set -euo pipefail
umask 002

usage() {
  cat <<EOF
Usage: sbatch $(basename "$0") <features_dir> [extra args...]

Arguments:
  features_dir   Extracted feature folder containing manifest.json and .npy files
  extra args     Optional flags forwarded to src/ablate_anisotropy_downstream.py
                 (e.g. --label-key labels, --abtt-k 3, --pca-dim 256, --whitening-beta 0.5, --overwrite)
EOF
}

if [[ $# -lt 1 || -z "$1" ]]; then
  echo "Error: Missing required <features_dir> positional argument." >&2
  usage >&2
  exit 1
fi

FEATURES_DIR="$1"
shift 1

mkdir -p "/p/project1/hai_1421/${USER}/results/logs" "/p/project1/hai_1421/${USER}/results/runs"
source "/p/project1/hai_1421/${USER}/env.sh"

export HF_HUB_OFFLINE=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/src/ablate_anisotropy_downstream.py" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [[ ! -f "${REPO_ROOT}/src/ablate_anisotropy_downstream.py" ]]; then
  echo "Error: Could not locate '${REPO_ROOT}/src/ablate_anisotropy_downstream.py'." >&2
  exit 1
fi

srun python "${REPO_ROOT}/src/ablate_anisotropy_downstream.py" \
  --features-dir "${FEATURES_DIR}" \
  "$@"
