#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --job-name=find-register-neurons
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

set -euo pipefail
umask 002

usage() {
  cat <<EOF
Usage: sbatch $(basename "$0") <analysis_dir> [extra args...]

Arguments:
  analysis_dir  Analysis run folder containing summary.json and metrics.npz
                (e.g. /p/project1/hai_1421/solidoro1/results/runs/acevedo_dinobloom_l)
  extra args    Optional flags forwarded to src/find_register_neurons.py
                (e.g. --top-k 10 --num-calibration-images 1000 --overwrite)
EOF
}

if [[ $# -lt 1 || -z "$1" ]]; then
  echo "Error: Missing required positional argument <analysis_dir>." >&2
  usage >&2
  exit 1
fi

ANALYSIS_DIR="$1"
shift 1

mkdir -p "/p/project1/hai_1421/${USER}/results/logs" "/p/project1/hai_1421/${USER}/results/runs"
source "/p/project1/hai_1421/${USER}/env.sh"

export HF_HUB_OFFLINE=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/src/find_register_neurons.py" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [[ ! -f "${REPO_ROOT}/src/find_register_neurons.py" ]]; then
  echo "Error: Could not locate '${REPO_ROOT}/src/find_register_neurons.py'." >&2
  exit 1
fi

srun python "${REPO_ROOT}/src/find_register_neurons.py" \
  --analysis-dir "${ANALYSIS_DIR}" \
  --num-workers 8 \
  "$@"
