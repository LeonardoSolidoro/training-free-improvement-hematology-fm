#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

EXTERNAL_DIR="${REPO_ROOT}/external"
USE_SSH=false

REPOS=(
  "DinoBloom|MarrLab/DinoBloom.git"
  "segmentation_WBC|zxaoyou/segmentation_WBC.git"
)

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Create the external directory and clone the required external repositories.

Options:
  --ssh                 Clone repositories over SSH instead of HTTPS
  --external-dir <dir>  Target directory for cloned repositories (default: ${REPO_ROOT}/external)
  -h, --help            Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh)
      USE_SSH=true
      shift
      ;;
    --external-dir)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: --external-dir requires a non-empty directory argument." >&2
        usage >&2
        exit 1
      fi
      EXTERNAL_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$1'." >&2
      usage >&2
      exit 1
      ;;
  esac
done

if ! command -v git >/dev/null 2>&1; then
  echo "Error: 'git' is not installed or not found on PATH." >&2
  exit 1
fi

mkdir -p "${EXTERNAL_DIR}"

clone_repo() {
  local dir_name="$1"
  local repo_slug="$2"
  local target_path="${EXTERNAL_DIR}/${dir_name}"
  local url

  if [[ "${USE_SSH}" == true ]]; then
    url="git@github.com:${repo_slug}"
  else
    url="https://github.com/${repo_slug}"
  fi

  if [[ -d "${target_path}/.git" ]]; then
    echo "Skipping '${dir_name}': already cloned at '${target_path}'."
    return 0
  elif [[ -e "${target_path}" ]]; then
    echo "Error: '${target_path}' already exists and is not a git repository." >&2
    exit 1
  fi

  echo "Cloning '${url}' into '${target_path}'..."
  git clone "${url}" "${target_path}"
}

for entry in "${REPOS[@]}"; do
  IFS='|' read -r dir_name repo_slug <<< "${entry}"
  clone_repo "${dir_name}" "${repo_slug}"
done

echo "External repositories setup complete in '${EXTERNAL_DIR}'."
