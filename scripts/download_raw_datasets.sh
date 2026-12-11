#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="/p/scratch/hai_1421/solidoro1/raw_data"
MLL23_ZENODO_ID="14277609"
ACEVEDO_URL="https://data.mendeley.com/public-files/datasets/snkd93bnjr/files/2fc38728-2ae7-4a62-a857-032af82334c3/file_downloaded"
KU_OPTOFIL_ZENODO_ID="17333317"

SELECTED_DATASETS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Download the raw MLL23, Acevedo, and KU-Optofil PBC datasets without extracting or modifying them.

Options:
  --dataset-dir <dir>  Target root directory for raw datasets (default: ${DATASET_DIR})
  --only <name>        Run only the specified dataset (repeatable).
                       Valid values: mll23, acevedo, ku_optofil_pbc
  -h, --help           Show this help message and exit
EOF
}

is_valid_dataset() {
  case "$1" in
    mll23|acevedo|ku_optofil_pbc) return 0 ;;
    *) return 1 ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-dir)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: --dataset-dir requires a non-empty directory argument." >&2
        usage >&2
        exit 1
      fi
      DATASET_DIR="$2"
      shift 2
      ;;
    --only)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: --only requires a dataset name." >&2
        usage >&2
        exit 1
      fi
      if ! is_valid_dataset "$2"; then
        echo "Error: Invalid dataset '$2' for --only. Expected one of: mll23, acevedo, ku_optofil_pbc." >&2
        usage >&2
        exit 1
      fi
      SELECTED_DATASETS+=("$2")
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

if [[ ${#SELECTED_DATASETS[@]} -eq 0 ]]; then
  SELECTED_DATASETS=("mll23" "acevedo" "ku_optofil_pbc")
fi

for cmd in curl jq stat; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Error: Required command '${cmd}' is not installed or not found on PATH." >&2
    exit 1
  fi
done

mkdir -p "${DATASET_DIR}"

download_zenodo_record() {
  local record_id="$1"
  local dest_dir="$2"
  local record_json
  local files_tsv

  echo "Fetching Zenodo metadata for record ${record_id}..."
  record_json="$(curl -fsSL "https://zenodo.org/api/records/${record_id}")"
  files_tsv="$(printf '%s' "${record_json}" | jq -r '.files[] | [.key, (.links.self // .links.content), (.size | tostring)] | @tsv')"

  if [[ -z "${files_tsv}" ]]; then
    echo "Error: Zenodo record ${record_id} returned no files." >&2
    exit 1
  fi

  while IFS=$'\t' read -r name url expected_size; do
    if [[ -z "${name}" || -z "${url}" || -z "${expected_size}" ]]; then
      echo "Error: Malformed file entry in Zenodo record ${record_id}." >&2
      exit 1
    fi

    local dest_file="${dest_dir}/${name}"
    mkdir -p "$(dirname "${dest_file}")"

    if [[ -f "${dest_file}" ]]; then
      local current_size
      current_size="$(stat -c '%s' "${dest_file}")"
      if [[ "${current_size}" -eq "${expected_size}" ]]; then
        echo "Skipping '${name}': already downloaded (${current_size} bytes)."
        continue
      elif [[ "${current_size}" -lt "${expected_size}" ]]; then
        echo "Resuming '${name}' (${current_size}/${expected_size} bytes)..."
        curl -fL -C - -o "${dest_file}" "${url}"
      else
        echo "Error: Existing file '${dest_file}' (${current_size} bytes) is larger than expected (${expected_size} bytes)." >&2
        exit 1
      fi
    else
      echo "Downloading '${name}' (${expected_size} bytes)..."
      curl -fL -o "${dest_file}" "${url}"
    fi

    local final_size
    final_size="$(stat -c '%s' "${dest_file}")"
    if [[ "${final_size}" -ne "${expected_size}" ]]; then
      echo "Error: Downloaded file '${dest_file}' has size ${final_size} bytes, expected ${expected_size} bytes." >&2
      exit 1
    fi
  done <<< "${files_tsv}"
}

download_mll23() {
  local mll_dir="${DATASET_DIR}/mll23"
  mkdir -p "${mll_dir}"
  download_zenodo_record "${MLL23_ZENODO_ID}" "${mll_dir}"
  echo "MLL23 raw dataset downloaded to '${mll_dir}'."
}

download_acevedo() {
  local acevedo_dir="${DATASET_DIR}/acevedo"
  local zip_path="${acevedo_dir}/acevedo.zip"
  local part_path="${zip_path}.part"

  mkdir -p "${acevedo_dir}"

  if [[ -e "${zip_path}" ]]; then
    if [[ -s "${zip_path}" ]]; then
      echo "Skipping 'acevedo': already downloaded at '${zip_path}'."
      return 0
    else
      echo "Error: Existing file '${zip_path}' is empty." >&2
      exit 1
    fi
  fi

  if [[ -f "${part_path}" ]]; then
    echo "Resuming Acevedo dataset download..."
    curl -fL -C - -o "${part_path}" "${ACEVEDO_URL}"
  else
    echo "Downloading Acevedo dataset..."
    curl -fL -o "${part_path}" "${ACEVEDO_URL}"
  fi

  if [[ ! -s "${part_path}" ]]; then
    echo "Error: Downloaded Acevedo archive '${part_path}' is missing or empty." >&2
    exit 1
  fi

  mv "${part_path}" "${zip_path}"
  echo "Acevedo raw dataset downloaded to '${zip_path}'."
}

download_ku_optofil_pbc() {
  local ku_dir="${DATASET_DIR}/ku_optofil_pbc"
  mkdir -p "${ku_dir}"
  download_zenodo_record "${KU_OPTOFIL_ZENODO_ID}" "${ku_dir}"
  echo "KU-Optofil PBC raw dataset downloaded to '${ku_dir}'."
}

for dataset_name in "${SELECTED_DATASETS[@]}"; do
  case "${dataset_name}" in
    mll23)
      download_mll23
      ;;
    acevedo)
      download_acevedo
      ;;
    ku_optofil_pbc)
      download_ku_optofil_pbc
      ;;
  esac
done

echo "Raw dataset download complete in '${DATASET_DIR}'."
