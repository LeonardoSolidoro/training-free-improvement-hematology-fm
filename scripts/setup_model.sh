#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODELS_DIR="${REPO_ROOT}/models"
ZENODO_RECORD_ID="10908163"
MODEL_SIZE="small"
SIZE_PROVIDED=false

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS] [SIZE]

Check whether DinoBloom weights exist in the models directory, and download
the requested checkpoint from Zenodo if missing.

Arguments:
  SIZE                  Model size: small (s), base (b), large (l), or giant (g)
                        (default: small)

Options:
  --size <size>         Same as positional SIZE argument
  --models-dir <dir>    Target directory for model weights (default: ${REPO_ROOT}/models)
  -h, --help            Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --size)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: --size requires a non-empty model size argument." >&2
        usage >&2
        exit 1
      fi
      if [[ "${SIZE_PROVIDED}" == true ]]; then
        echo "Error: Model size specified more than once." >&2
        usage >&2
        exit 1
      fi
      MODEL_SIZE="$2"
      SIZE_PROVIDED=true
      shift 2
      ;;
    --models-dir)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: --models-dir requires a non-empty directory argument." >&2
        usage >&2
        exit 1
      fi
      MODELS_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Error: Unknown option '$1'." >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ "${SIZE_PROVIDED}" == true ]]; then
        echo "Error: Unexpected extra positional argument '$1'." >&2
        usage >&2
        exit 1
      fi
      MODEL_SIZE="$1"
      SIZE_PROVIDED=true
      shift
      ;;
  esac
done

NORMALIZED_SIZE="$(printf '%s' "${MODEL_SIZE}" | tr '[:upper:]' '[:lower:]')"
case "${NORMALIZED_SIZE}" in
  small|s)
    VARIANT="S"
    VARIANT_LOWER="s"
    ;;
  base|b)
    VARIANT="B"
    VARIANT_LOWER="b"
    ;;
  large|l)
    VARIANT="L"
    VARIANT_LOWER="l"
    ;;
  giant|g)
    VARIANT="G"
    VARIANT_LOWER="g"
    ;;
  *)
    echo "Error: Invalid model size '${MODEL_SIZE}'. Expected one of: small (s), base (b), large (l), giant (g)." >&2
    usage >&2
    exit 1
    ;;
esac

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: 'curl' is not installed or not found on PATH." >&2
  exit 1
fi

mkdir -p "${MODELS_DIR}"

MODEL_NAME="DinoBloom-${VARIANT}"
CANONICAL_PATH="${MODELS_DIR}/${MODEL_NAME}.pth"
LOWERCASE_PATH="${MODELS_DIR}/dinobloom-${VARIANT_LOWER}.pth"

if [[ -f "${CANONICAL_PATH}" && -s "${CANONICAL_PATH}" ]]; then
  echo "Skipping '${MODEL_NAME}': weights already downloaded at '${CANONICAL_PATH}'."
  exit 0
fi

if [[ -f "${LOWERCASE_PATH}" && -s "${LOWERCASE_PATH}" ]]; then
  echo "Skipping '${MODEL_NAME}': weights already downloaded at '${LOWERCASE_PATH}'."
  exit 0
fi

DOWNLOAD_URL="https://zenodo.org/records/${ZENODO_RECORD_ID}/files/${MODEL_NAME}.pth?download=1"
PART_PATH="${CANONICAL_PATH}.part"

echo "Downloading '${MODEL_NAME}' from '${DOWNLOAD_URL}' into '${CANONICAL_PATH}'..."
curl -fL -C - -o "${PART_PATH}" "${DOWNLOAD_URL}"

if [[ ! -f "${PART_PATH}" || ! -s "${PART_PATH}" ]]; then
  rm -f "${PART_PATH}"
  echo "Error: Downloaded checkpoint '${PART_PATH}' is missing or empty." >&2
  exit 1
fi

mv "${PART_PATH}" "${CANONICAL_PATH}"
echo "Downloaded '${MODEL_NAME}' to '${CANONICAL_PATH}'."
