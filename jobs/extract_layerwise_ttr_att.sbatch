#!/bin/bash
#SBATCH --account=hai_1421
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=extract-layerwise-ttr-att
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

set -euo pipefail
umask 002

usage() {
  cat <<EOF
Usage: sbatch $(basename "$0") <calibration_dir> [extra args...]

Arguments:
  calibration_dir  Run folder produced by src/find_register_neurons.py containing register_neurons.json
                   (e.g. /p/project1/hai_1421/solidoro1/results/runs/acevedo_dinobloom_l_register_neurons)
  extra args       Optional flags forwarded to src/extract_layerwise_ttr_att.py
                   (e.g. --variant-name dinobloom_l_att --overwrite)
EOF
}

if [[ $# -lt 1 || -z "$1" ]]; then
  echo "Error: Missing required positional argument <calibration_dir>." >&2
  usage >&2
  exit 1
fi

CALIBRATION_DIR="$1"
shift 1

mkdir -p "/p/project1/hai_1421/${USER}/results/logs" "/p/project1/hai_1421/${USER}/results/runs"
source "/p/project1/hai_1421/${USER}/env.sh"

export HF_HUB_OFFLINE=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/src/extract_layerwise_ttr_att.py" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [[ ! -f "${REPO_ROOT}/src/extract_layerwise_ttr_att.py" ]]; then
  echo "Error: Could not locate '${REPO_ROOT}/src/extract_layerwise_ttr_att.py'." >&2
  exit 1
fi

srun python "${REPO_ROOT}/src/extract_layerwise_ttr_att.py" \
  --calibration-dir "${CALIBRATION_DIR}" \
  --num-workers 8 \
  --batch-size 128 \
  "$@"
