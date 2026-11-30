#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASET_DIR="${REPO_ROOT}/dataset"
MLL23_ZENODO_ID="14277609"
ACEVEDO_URL="https://data.mendeley.com/public-files/datasets/snkd93bnjr/files/2fc38728-2ae7-4a62-a857-032af82334c3/file_downloaded"
KU_OPTOFIL_ZENODO_ID="17333317"

SELECTED_DATASETS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Download and format the MLL23, Acevedo, and KU-Optofil PBC datasets.

Options:
  --dataset-dir <dir>  Target root directory for datasets (default: ${REPO_ROOT}/dataset)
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

for cmd in curl jq unzip find awk stat tr; do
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
    if [[ -f "${dest_file}" ]]; then
      local current_size
      current_size="$(stat -c '%s' "${dest_file}")"
      if [[ "${current_size}" -eq "${expected_size}" ]]; then
        echo "Skipping '${name}': already downloaded (${current_size} bytes)."
        continue
      elif [[ "${current_size}" -lt "${expected_size}" ]]; then
        echo "Resuming '${name}' (${current_size}/${expected_size} bytes)..."
        curl -fL -C - -o "${dest_file}" "${url}"
        continue
      fi
    fi

    echo "Downloading '${name}' (${expected_size} bytes)..."
    curl -fL -o "${dest_file}" "${url}"
  done <<< "${files_tsv}"
}

setup_mll23() {
  local mll_dir="${DATASET_DIR}/mll23"
  local existing_zip
  existing_zip="$(find "${mll_dir}" -maxdepth 1 -type f -name '*.zip' -print -quit 2>/dev/null || true)"

  if [[ -d "${mll_dir}/basophil" && -d "${mll_dir}/smudge_cell" && -z "${existing_zip}" ]]; then
    echo "Skipping 'mll23': already extracted at '${mll_dir}'."
    return 0
  fi

  mkdir -p "${mll_dir}"
  download_zenodo_record "${MLL23_ZENODO_ID}" "${mll_dir}"

  shopt -s nullglob
  local zip_files=("${mll_dir}"/*.zip)
  shopt -u nullglob

  if [[ ${#zip_files[@]} -eq 0 ]]; then
    echo "Error: No .zip archives found in '${mll_dir}' after download." >&2
    exit 1
  fi

  for zip_file in "${zip_files[@]}"; do
    echo "Extracting '$(basename "${zip_file}")'..."
    unzip -q -o "${zip_file}" -d "${mll_dir}"
    rm -f "${zip_file}"
  done

  find "${mll_dir}" -name "__MACOSX" -type d -exec rm -rf {} +
  echo "MLL23 dataset is ready at '${mll_dir}'."
}

setup_acevedo() {
  local acevedo_dir="${DATASET_DIR}/acevedo"

  if [[ ! -d "${acevedo_dir}" ]]; then
    local zip_path="${DATASET_DIR}/acevedo.zip"
    local extract_tmp="${DATASET_DIR}/.acevedo_extract_tmp"

    echo "Downloading Acevedo dataset..."
    curl -fL -C - -o "${zip_path}" "${ACEVEDO_URL}"

    rm -rf "${extract_tmp}"
    mkdir -p "${extract_tmp}"
    echo "Extracting Acevedo archive..."
    unzip -q -o "${zip_path}" -d "${extract_tmp}"
    rm -f "${zip_path}"
    find "${extract_tmp}" -name "__MACOSX" -type d -exec rm -rf {} +

    if [[ ! -d "${extract_tmp}/PBC_dataset_normal_DIB" ]]; then
      echo "Error: Expected folder 'PBC_dataset_normal_DIB' not found in '${extract_tmp}'." >&2
      exit 1
    fi

    mv "${extract_tmp}/PBC_dataset_normal_DIB" "${acevedo_dir}"
    rm -rf "${extract_tmp}"
  else
    echo "Acevedo directory exists at '${acevedo_dir}'; skipping download and verifying arrangement..."
  fi

  local prefix_mappings=(
    "MMY|metamyelocyte"
    "MY|myelocyte"
    "PMY|promyelocyte"
    "BNE|neutrophil_band"
    "SNE|neutrophil_segmented"
  )

  for entry in "${prefix_mappings[@]}"; do
    IFS='|' read -r prefix dest_name <<< "${entry}"
    local dest_dir="${acevedo_dir}/${dest_name}"
    mkdir -p "${dest_dir}"
    find "${acevedo_dir}" -type f \( -name "${prefix}_*.jpg" -o -name "${prefix}.jpg" \) ! -path "${dest_dir}/*" -exec mv -t "${dest_dir}" {} +
  done

  echo "Acevedo dataset is ready at '${acevedo_dir}'."
}

setup_ku_optofil_pbc() {
  local ku_dir="${DATASET_DIR}/ku_optofil_pbc"
  local csv_path="${ku_dir}/metadata_with_patient_level_splits.csv"
  local zip_path="${ku_dir}/dataset.zip"

  if [[ ! -f "${zip_path}" && ! -d "${ku_dir}/dataset" && -f "${csv_path}" && -d "${ku_dir}/band_neutrophil" ]]; then
    echo "Skipping 'ku_optofil_pbc': already formatted at '${ku_dir}'."
    return 0
  fi

  mkdir -p "${ku_dir}"

  if [[ ( ! -f "${zip_path}" && ! -d "${ku_dir}/dataset" ) || ! -f "${csv_path}" ]]; then
    download_zenodo_record "${KU_OPTOFIL_ZENODO_ID}" "${ku_dir}"
  fi

  # Step 1: Extract dataset.zip
  if [[ -f "${zip_path}" ]]; then
    echo "Extracting 'dataset.zip' for KU-Optofil PBC..."
    unzip -q -o "${zip_path}" -d "${ku_dir}"
    rm -f "${zip_path}"
    find "${ku_dir}" -name "__MACOSX" -type d -exec rm -rf {} +
  fi

  if [[ ! -d "${ku_dir}/dataset" ]]; then
    echo "Error: Expected extracted folder '${ku_dir}/dataset' not found." >&2
    exit 1
  fi
  if [[ ! -f "${csv_path}" ]]; then
    echo "Error: Required metadata CSV '${csv_path}' not found." >&2
    exit 1
  fi

  # Step 2: Remove Thumbs.db and any untracked files absent from the metadata CSV
  find "${ku_dir}/dataset" -type f -name 'Thumbs.db' -delete

  while IFS= read -r -d '' untracked_file; do
    echo "Removing untracked file: ${untracked_file}"
    rm -f "${untracked_file}"
  done < <(
    find "${ku_dir}/dataset" -type f -print0 | awk -v csv="${csv_path}" '
      BEGIN {
        row_idx = 0
        while ((getline line < csv) > 0) {
          if (row_idx++ == 0) continue
          split(line, cols, ",")
          gsub(/\r$/, "", cols[2])
          if (cols[2] != "") {
            valid[cols[2]] = 1
          }
        }
        close(csv)
        RS = "\0"
        ORS = "\0"
      }
      {
        n = split($0, parts, "/")
        base = parts[n]
        if (!(base in valid)) {
          print $0
        }
      }
    '
  )

  # Step 3: Flatten train/val/test into snake_case class folders matching CSV cell_type
  while IFS= read -r -d '' class_dir; do
    local class_name
    local snake_class
    local dest_dir
    local remaining

    class_name="$(basename "${class_dir}")"
    snake_class="$(printf '%s' "${class_name}" | tr '[:upper:]' '[:lower:]' | tr ' ' '_')"
    dest_dir="${ku_dir}/${snake_class}"
    mkdir -p "${dest_dir}"

    find "${class_dir}" -maxdepth 1 -type f -name '*.jpg' -exec mv -n -t "${dest_dir}" {} +

    remaining="$(find "${class_dir}" -mindepth 1 -print -quit)"
    if [[ -n "${remaining}" ]]; then
      echo "Error: Unexpected or colliding file remained in '${class_dir}': '${remaining}'" >&2
      exit 1
    fi
  done < <(find "${ku_dir}/dataset" -mindepth 2 -maxdepth 2 -type d -print0)

  find "${ku_dir}/dataset" -type d -empty -delete
  if [[ -e "${ku_dir}/dataset" ]]; then
    echo "Error: '${ku_dir}/dataset' is not empty after flattening." >&2
    exit 1
  fi

  # Step 4: Verify image count matches metadata_with_patient_level_splits.csv (metadata CSVs kept in ku_dir)
  local actual_count
  local expected_count
  actual_count="$(find "${ku_dir}" -mindepth 2 -maxdepth 2 -type f -name '*.jpg' | wc -l)"
  expected_count="$(awk 'NR>1 && NF>0 {c++} END {print c+0}' "${csv_path}")"

  if [[ "${actual_count}" -ne "${expected_count}" ]]; then
    echo "Error: Image count mismatch for KU-Optofil PBC (found ${actual_count} .jpg files, expected ${expected_count} from CSV)." >&2
    exit 1
  fi

  echo "KU-Optofil PBC dataset is ready at '${ku_dir}' (${actual_count} images verified against metadata)."
}

for dataset_name in "${SELECTED_DATASETS[@]}"; do
  case "${dataset_name}" in
    mll23)
      setup_mll23
      ;;
    acevedo)
      setup_acevedo
      ;;
    ku_optofil_pbc)
      setup_ku_optofil_pbc
      ;;
  esac
done

echo "Dataset setup complete in '${DATASET_DIR}'."
