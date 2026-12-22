#!/usr/bin/env python3
"""Preprocess raw hematology image datasets into memory-mappable .npy and meta.npz files."""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import csv
import datetime as dt
import io
import json
import os
import tarfile
import traceback
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image

NATIVE_IMAGE_SIZES: dict[str, int] = {
    "mll23": 288,
    "acevedo": 360,
    "ku_optofil_pbc": 368,
    "wbcattplus": 360,
}

WBCATTPLUS_MASK_CLASS_NAMES: tuple[str, ...] = (
    "others",
    "cytoplasm",
    "nucleus",
    "platelets",
    "rbc",
    "vacuoles",
)

WBCATTPLUS_ATTRIBUTE_COLUMNS: tuple[str, ...] = (
    "cell_size",
    "cell_shape",
    "nucleus_shape",
    "nuclear_cytoplasmic_ratio",
    "chromatin_density",
    "cytoplasm_vacuole",
    "cytoplasm_texture",
    "cytoplasm_colour",
    "granule_type",
    "granule_colour",
    "granularity",
)

WBCATTPLUS_VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})

ACEVEDO_PREFIX_TO_FINE_CLASS: dict[str, str] = {
    "BA": "basophil",
    "EO": "eosinophil",
    "ERB": "erythroblast",
    "IG": "ig_unspecified",
    "MMY": "metamyelocyte",
    "MY": "myelocyte",
    "PMY": "promyelocyte",
    "LY": "lymphocyte",
    "MO": "monocyte",
    "BNE": "neutrophil_band",
    "NEUTROPHIL": "neutrophil_unspecified",
    "SNE": "neutrophil_segmented",
    "PLATELET": "platelet",
}

DEFAULT_CHUNK_SIZE: int = 256

_WORKER_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}
_WORKER_FILE_CACHE: dict[str, io.BufferedReader] = {}


@dataclass(frozen=True)
class ImageRecord:
    """Reference to a raw image (and optional mask) on disk, in a zip archive, or in an uncompressed tar."""

    source_type: str
    source_path: str
    zip_member: str | None = None
    tar_offset: int | None = None
    tar_size: int | None = None
    mask_source_type: str | None = None
    mask_source_path: str | None = None
    mask_tar_offset: int | None = None
    mask_tar_size: int | None = None


def _close_worker_handles() -> None:
    """Close any zip archives or binary files opened lazily in a worker process."""
    for zf in _WORKER_ZIP_CACHE.values():
        zf.close()
    _WORKER_ZIP_CACHE.clear()
    for fh in _WORKER_FILE_CACHE.values():
        fh.close()
    _WORKER_FILE_CACHE.clear()


atexit.register(_close_worker_handles)


def _get_worker_zip(zip_path: str) -> zipfile.ZipFile:
    """Return a cached read-only ZipFile handle for the current worker process."""
    if zip_path not in _WORKER_ZIP_CACHE:
        _WORKER_ZIP_CACHE[zip_path] = zipfile.ZipFile(zip_path, mode="r")
    return _WORKER_ZIP_CACHE[zip_path]


def _get_worker_file(file_path: str) -> io.BufferedReader:
    """Return a cached read-only binary file handle for the current worker process."""
    if file_path not in _WORKER_FILE_CACHE:
        _WORKER_FILE_CACHE[file_path] = open(file_path, mode="rb")
    return _WORKER_FILE_CACHE[file_path]


def pad_and_resize_rgb(img: Image.Image, target_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Edge-pad a PIL image to square if non-square and resize with Lanczos to (target_size, target_size, 3)."""
    orig_w, orig_h = img.size
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image dimensions: width={orig_w}, height={orig_h}.")

    rgb_img = img.convert("RGB")
    if orig_h != orig_w:
        # arr shape: (orig_h, orig_w, 3)
        arr = np.asarray(rgb_img, dtype=np.uint8)
        side = max(orig_h, orig_w)
        pad_top = (side - orig_h) // 2
        pad_bottom = side - orig_h - pad_top
        pad_left = (side - orig_w) // 2
        pad_right = side - orig_w - pad_left
        # arr shape: (side, side, 3)
        arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")
        if side != target_size:
            resized = Image.fromarray(arr, mode="RGB").resize(
                (target_size, target_size),
                resample=Image.Resampling.LANCZOS,
            )
            # arr shape: (target_size, target_size, 3)
            arr = np.asarray(resized, dtype=np.uint8)
    else:
        if orig_h != target_size:
            rgb_img = rgb_img.resize(
                (target_size, target_size),
                resample=Image.Resampling.LANCZOS,
            )
        # arr shape: (target_size, target_size, 3)
        arr = np.asarray(rgb_img, dtype=np.uint8)

    if arr.shape != (target_size, target_size, 3) or arr.dtype != np.uint8:
        raise ValueError(
            f"Unexpected processed array shape/dtype: {arr.shape}, {arr.dtype}; "
            f"expected ({target_size}, {target_size}, 3), uint8."
        )
    return arr, (orig_h, orig_w)


def pad_and_resize_mask(
    img: Image.Image,
    target_size: int,
    expected_hw: tuple[int, int],
    num_classes: int,
) -> np.ndarray:
    """Edge-pad a discrete segmentation mask to square if non-square and resize with nearest neighbor."""
    orig_w, orig_h = img.size
    if (orig_h, orig_w) != expected_hw:
        raise ValueError(
            f"Mask dimensions (H={orig_h}, W={orig_w}) do not match image dimensions "
            f"(H={expected_hw[0]}, W={expected_hw[1]})."
        )

    if img.mode in {"L", "P"}:
        # arr shape: (orig_h, orig_w)
        arr = np.asarray(img, dtype=np.uint8)
    elif img.mode in {"RGB", "RGBA"}:
        # raw_arr shape: (orig_h, orig_w, C)
        raw_arr = np.asarray(img, dtype=np.uint8)
        if not (
            np.array_equal(raw_arr[..., 0], raw_arr[..., 1])
            and np.array_equal(raw_arr[..., 0], raw_arr[..., 2])
        ):
            raise ValueError(
                f"Expected identical RGB channels in '{img.mode}' segmentation mask, found differing channels."
            )
        # arr shape: (orig_h, orig_w)
        arr = raw_arr[..., 0].copy()
    else:
        raise ValueError(f"Unsupported segmentation mask PIL mode: '{img.mode}'.")

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D segmentation mask array, got shape {arr.shape}.")

    max_val = int(arr.max())
    if max_val >= num_classes:
        unique_vals = np.unique(arr).tolist()
        raise ValueError(
            f"Mask contains class index {max_val} >= num_classes ({num_classes}); "
            f"unique values: {unique_vals}."
        )

    if orig_h != orig_w:
        side = max(orig_h, orig_w)
        pad_top = (side - orig_h) // 2
        pad_bottom = side - orig_h - pad_top
        pad_left = (side - orig_w) // 2
        pad_right = side - orig_w - pad_left
        # arr shape: (side, side)
        arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
        if side != target_size:
            resized = Image.fromarray(arr, mode="L").resize(
                (target_size, target_size),
                resample=Image.Resampling.NEAREST,
            )
            # arr shape: (target_size, target_size)
            arr = np.asarray(resized, dtype=np.uint8)
    elif orig_h != target_size:
        resized = Image.fromarray(arr, mode="L").resize(
            (target_size, target_size),
            resample=Image.Resampling.NEAREST,
        )
        # arr shape: (target_size, target_size)
        arr = np.asarray(resized, dtype=np.uint8)

    if arr.shape != (target_size, target_size) or arr.dtype != np.uint8:
        raise ValueError(
            f"Unexpected processed mask shape/dtype: {arr.shape}, {arr.dtype}; "
            f"expected ({target_size}, {target_size}), uint8."
        )
    if int(arr.max()) >= num_classes:
        unique_vals = np.unique(arr).tolist()
        raise ValueError(
            f"Processed mask contains class index >= num_classes ({num_classes}); "
            f"unique values: {unique_vals}."
        )
    return arr


def _read_tar_slice(file_path: str, offset: int | None, size: int | None) -> bytes:
    """Read an exact byte range from an uncompressed tar archive via a cached handle."""
    if offset is None or size is None:
        raise ValueError(f"Missing tar_offset or tar_size for tar_slice record '{file_path}'.")
    if offset < 0 or size <= 0:
        raise ValueError(f"Invalid tar_slice bounds for '{file_path}': offset={offset}, size={size}.")
    fh = _get_worker_file(file_path)
    fh.seek(offset)
    raw_bytes = fh.read(size)
    if len(raw_bytes) != size:
        raise IOError(
            f"Short read from '{file_path}' at offset={offset}: expected {size} bytes, got {len(raw_bytes)}."
        )
    return raw_bytes


def _decode_single_record(
    record: ImageRecord,
    target_size: int,
    num_mask_classes: int | None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int]]:
    """Load, verify, edge-pad, and resize a single ImageRecord (and optional segmentation mask)."""
    if record.source_type == "file":
        with Image.open(record.source_path) as img:
            img.load()
            rgb_arr, orig_hw = pad_and_resize_rgb(img, target_size)
    elif record.source_type == "zip":
        if record.zip_member is None:
            raise ValueError(f"Missing zip_member for zip record '{record.source_path}'.")
        zf = _get_worker_zip(record.source_path)
        raw_bytes = zf.read(record.zip_member)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            rgb_arr, orig_hw = pad_and_resize_rgb(img, target_size)
    elif record.source_type == "tar_slice":
        raw_bytes = _read_tar_slice(record.source_path, record.tar_offset, record.tar_size)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            rgb_arr, orig_hw = pad_and_resize_rgb(img, target_size)
    else:
        raise ValueError(f"Unsupported ImageRecord source_type: '{record.source_type}'.")

    mask_arr: np.ndarray | None = None
    if record.mask_source_type is not None:
        if num_mask_classes is None:
            raise ValueError("num_mask_classes must be provided when mask_source_type is set.")
        if record.mask_source_path is None:
            raise ValueError("mask_source_path must be provided when mask_source_type is set.")
        if record.mask_source_type == "file":
            with Image.open(record.mask_source_path) as mask_img:
                mask_img.load()
                mask_arr = pad_and_resize_mask(mask_img, target_size, orig_hw, num_mask_classes)
        elif record.mask_source_type == "tar_slice":
            mask_bytes = _read_tar_slice(
                record.mask_source_path,
                record.mask_tar_offset,
                record.mask_tar_size,
            )
            with Image.open(io.BytesIO(mask_bytes)) as mask_img:
                mask_img.load()
                mask_arr = pad_and_resize_mask(mask_img, target_size, orig_hw, num_mask_classes)
        else:
            raise ValueError(f"Unsupported ImageRecord mask_source_type: '{record.mask_source_type}'.")

    return rgb_arr, mask_arr, orig_hw


def _decode_chunk(
    args: tuple[int, list[ImageRecord], int, int | None],
) -> tuple[int, np.ndarray, np.ndarray | None, np.ndarray]:
    """Decode and preprocess a contiguous chunk of ImageRecords (and optional masks)."""
    start_idx, chunk_records, target_size, num_mask_classes = args
    batch_size = len(chunk_records)
    # images_chunk shape: (batch_size, target_size, target_size, 3)
    images_chunk = np.empty((batch_size, target_size, target_size, 3), dtype=np.uint8)
    # masks_chunk shape: (batch_size, target_size, target_size) when num_mask_classes is set
    masks_chunk = (
        np.empty((batch_size, target_size, target_size), dtype=np.uint8)
        if num_mask_classes is not None
        else None
    )
    # orig_hw_chunk shape: (batch_size, 2)
    orig_hw_chunk = np.empty((batch_size, 2), dtype=np.int32)

    for offset, record in enumerate(chunk_records):
        rgb_arr, mask_arr, (orig_h, orig_w) = _decode_single_record(
            record,
            target_size,
            num_mask_classes,
        )
        images_chunk[offset] = rgb_arr
        if masks_chunk is not None:
            if mask_arr is None:
                raise ValueError("Expected decoded mask array for record in masked dataset.")
            masks_chunk[offset] = mask_arr
        orig_hw_chunk[offset, 0] = orig_h
        orig_hw_chunk[offset, 1] = orig_w

    return start_idx, images_chunk, masks_chunk, orig_hw_chunk


def index_mll23(input_dir: Path) -> tuple[list[ImageRecord], dict[str, np.ndarray], dict[str, Any]]:
    """Index the MLL23 dataset from per-class .zip archives containing .TIF files."""
    zip_paths = sorted(input_dir.glob("*.zip"))
    if not zip_paths:
        raise FileNotFoundError(f"No .zip files found in MLL23 directory '{input_dir}'.")

    records: list[ImageRecord] = []
    class_names_per_sample: list[str] = []
    filenames: list[str] = []

    for zip_path in zip_paths:
        class_name = zip_path.stem
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/"):
                    continue
                posix_member = PurePosixPath(member)
                if "__MACOSX" in posix_member.parts or posix_member.name.startswith("._"):
                    continue
                if posix_member.suffix.lower() not in {".tif", ".tiff"}:
                    raise ValueError(
                        f"Unexpected non-TIFF entry '{member}' inside MLL23 archive '{zip_path}'."
                    )
                if posix_member.parent != PurePosixPath(".") and posix_member.parts[0] != class_name:
                    raise ValueError(
                        f"Archive '{zip_path}' contains entry '{member}' outside expected class folder '{class_name}'."
                    )
                records.append(
                    ImageRecord(
                        source_type="zip",
                        source_path=str(zip_path),
                        zip_member=member,
                    )
                )
                class_names_per_sample.append(class_name)
                filenames.append(member)

    if not records:
        raise ValueError(f"No TIFF images found across MLL23 archives in '{input_dir}'.")

    class_names = sorted(set(class_names_per_sample))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    # labels shape: (N,)
    labels = np.array([class_to_idx[name] for name in class_names_per_sample], dtype=np.int64)
    class_counts = Counter(class_names_per_sample)

    meta_fields: dict[str, np.ndarray] = {
        "labels": labels,
        "class_names": np.array(class_names, dtype=np.str_),
        "filenames": np.array(filenames, dtype=np.str_),
    }
    summary: dict[str, Any] = {
        "class_counts": {name: int(class_counts[name]) for name in class_names},
    }
    return records, meta_fields, summary


def index_acevedo(input_dir: Path) -> tuple[list[ImageRecord], dict[str, np.ndarray], dict[str, Any]]:
    """Index the Acevedo (PBC) dataset, including fine prefix labels and dup_group_id from dups.txt."""
    pbc_dir = input_dir / "PBC_dataset_normal_DIB"
    dups_file = input_dir / "dups.txt"
    if not pbc_dir.is_dir():
        raise FileNotFoundError(f"Expected Acevedo image directory '{pbc_dir}' does not exist.")
    if not dups_file.is_file():
        raise FileNotFoundError(f"Expected Acevedo duplicate manifest '{dups_file}' does not exist.")

    records: list[ImageRecord] = []
    coarse_per_sample: list[str] = []
    fine_per_sample: list[str] = []
    filenames: list[str] = []

    for class_dir in sorted(pbc_dir.iterdir()):
        if class_dir.name.startswith("."):
            continue
        if not class_dir.is_dir():
            raise ValueError(f"Expected class subdirectory inside '{pbc_dir}', found file '{class_dir}'.")
        coarse_class = class_dir.name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.name.startswith("."):
                continue
            if not img_path.is_file() or img_path.suffix.lower() != ".jpg":
                raise ValueError(f"Unexpected non-JPEG entry '{img_path}' inside '{class_dir}'.")
            stem = img_path.stem
            prefix = stem.split("_")[0] if "_" in stem else stem
            fine_class = ACEVEDO_PREFIX_TO_FINE_CLASS[prefix]
            records.append(
                ImageRecord(
                    source_type="file",
                    source_path=str(img_path),
                    zip_member=None,
                )
            )
            coarse_per_sample.append(coarse_class)
            fine_per_sample.append(fine_class)
            filenames.append(f"{coarse_class}/{img_path.name}")

    if not records:
        raise ValueError(f"No JPEG images found in Acevedo directory '{pbc_dir}'.")

    rel_to_idx = {rel: idx for idx, rel in enumerate(filenames)}
    if len(rel_to_idx) != len(filenames):
        raise ValueError("Duplicate relative filenames encountered in Acevedo dataset.")

    md5_groups: dict[str, list[str]] = defaultdict(list)
    with dups_file.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Malformed line {line_num} in '{dups_file}': '{raw_line.rstrip()}'.")
            md5_hash, raw_rel = parts
            rel_path = raw_rel.strip().removeprefix("./")
            if rel_path not in rel_to_idx:
                raise ValueError(f"File '{rel_path}' listed in '{dups_file}' was not found in '{pbc_dir}'.")
            md5_groups[md5_hash].append(rel_path)

    n_samples = len(records)
    # dup_group_id shape: (N,), is_duplicate shape: (N,)
    dup_group_id = np.full(n_samples, -1, dtype=np.int64)
    is_duplicate = np.zeros(n_samples, dtype=np.bool_)
    next_group_id = 0

    for md5_hash in sorted(md5_groups):
        group_paths = md5_groups[md5_hash]
        if len(group_paths) < 2:
            raise ValueError(
                f"Expected at least 2 files for duplicate hash '{md5_hash}' in '{dups_file}', got {len(group_paths)}."
            )
        for rel_path in group_paths:
            idx = rel_to_idx[rel_path]
            if dup_group_id[idx] != -1:
                raise ValueError(f"File '{rel_path}' appears in multiple duplicate groups in '{dups_file}'.")
            dup_group_id[idx] = next_group_id
            is_duplicate[idx] = True
        next_group_id += 1

    for idx in range(n_samples):
        if dup_group_id[idx] == -1:
            dup_group_id[idx] = next_group_id
            next_group_id += 1

    class_names = sorted(set(coarse_per_sample))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    # labels shape: (N,)
    labels = np.array([class_to_idx[name] for name in coarse_per_sample], dtype=np.int64)

    class_names_fine = sorted(set(fine_per_sample))
    fine_to_idx = {name: idx for idx, name in enumerate(class_names_fine)}
    # labels_fine shape: (N,)
    labels_fine = np.array([fine_to_idx[name] for name in fine_per_sample], dtype=np.int64)

    coarse_counts = Counter(coarse_per_sample)
    fine_counts = Counter(fine_per_sample)

    meta_fields: dict[str, np.ndarray] = {
        "labels": labels,
        "class_names": np.array(class_names, dtype=np.str_),
        "labels_fine": labels_fine,
        "class_names_fine": np.array(class_names_fine, dtype=np.str_),
        "dup_group_id": dup_group_id,
        "is_duplicate": is_duplicate,
        "filenames": np.array(filenames, dtype=np.str_),
    }
    summary: dict[str, Any] = {
        "class_counts": {name: int(coarse_counts[name]) for name in class_names},
        "fine_class_counts": {name: int(fine_counts[name]) for name in class_names_fine},
        "num_duplicate_groups": int(len(md5_groups)),
        "num_duplicate_images": int(np.count_nonzero(is_duplicate)),
    }
    return records, meta_fields, summary


def index_ku_optofil_pbc(input_dir: Path) -> tuple[list[ImageRecord], dict[str, np.ndarray], dict[str, Any]]:
    """Index KU-Optofil PBC using dataset.zip and metadata.csv without reading or saving any splits."""
    zip_path = input_dir / "dataset.zip"
    csv_path = input_dir / "metadata.csv"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Expected KU-Optofil archive '{zip_path}' does not exist.")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected KU-Optofil metadata CSV '{csv_path}' does not exist.")

    basename_to_member: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            posix_member = PurePosixPath(member)
            if "__MACOSX" in posix_member.parts or posix_member.name.startswith("._"):
                continue
            if posix_member.name == "Thumbs.db":
                continue
            if posix_member.suffix.lower() != ".jpg":
                raise ValueError(f"Unexpected non-JPEG entry '{member}' inside '{zip_path}'.")
            if posix_member.name in basename_to_member:
                raise ValueError(
                    f"Duplicate image filename '{posix_member.name}' inside '{zip_path}': "
                    f"'{basename_to_member[posix_member.name]}' and '{member}'."
                )
            basename_to_member[posix_member.name] = member

    rows: list[tuple[str, str, str, str]] = []
    seen_images: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{csv_path}' has no header row.")
        required_cols = {"patient_id", "image_name", "path"}
        if not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV '{csv_path}' is missing required columns {sorted(required_cols)}; found {reader.fieldnames}."
            )
        for row_idx, row in enumerate(reader, start=2):
            patient_id = row["patient_id"].strip()
            image_name = row["image_name"].strip()
            rel_path = row["path"].strip()
            if not patient_id or not image_name or not rel_path:
                raise ValueError(f"Empty required field at row {row_idx} in '{csv_path}'.")
            if image_name in seen_images:
                raise ValueError(f"Duplicate image_name '{image_name}' in '{csv_path}'.")
            seen_images.add(image_name)

            if image_name not in basename_to_member:
                raise ValueError(f"Image '{image_name}' listed in '{csv_path}' was not found in '{zip_path}'.")
            member = basename_to_member[image_name]
            zip_class = PurePosixPath(member).parent.name.lower().replace(" ", "_")
            csv_class = PurePosixPath(rel_path).name
            if zip_class != csv_class:
                raise ValueError(
                    f"Class mismatch for '{image_name}': zip folder '{zip_class}' != CSV path class '{csv_class}'."
                )
            rows.append((csv_class, image_name, patient_id, member))

    if not rows:
        raise ValueError(f"No rows found in KU-Optofil metadata CSV '{csv_path}'.")

    rows.sort(key=lambda item: (item[0], item[1]))

    records: list[ImageRecord] = []
    class_names_per_sample: list[str] = []
    filenames: list[str] = []
    patient_ids: list[str] = []

    for cell_type, image_name, patient_id, member in rows:
        records.append(
            ImageRecord(
                source_type="zip",
                source_path=str(zip_path),
                zip_member=member,
            )
        )
        class_names_per_sample.append(cell_type)
        filenames.append(image_name)
        patient_ids.append(patient_id)

    class_names = sorted(set(class_names_per_sample))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    # labels shape: (N,)
    labels = np.array([class_to_idx[name] for name in class_names_per_sample], dtype=np.int64)
    class_counts = Counter(class_names_per_sample)

    meta_fields: dict[str, np.ndarray] = {
        "labels": labels,
        "class_names": np.array(class_names, dtype=np.str_),
        "patient_ids": np.array(patient_ids, dtype=np.str_),
        "filenames": np.array(filenames, dtype=np.str_),
    }
    summary: dict[str, Any] = {
        "class_counts": {name: int(class_counts[name]) for name in class_names},
        "num_patients": int(len(set(patient_ids))),
    }
    return records, meta_fields, summary


def index_wbcattplus(input_dir: Path) -> tuple[list[ImageRecord], dict[str, np.ndarray], dict[str, Any]]:
    """Index WBCAtt+ images, pixel-level segmentation masks, splits, and 11 morphological attributes."""
    csv_candidates = (
        input_dir / "dataset_txt" / "pbc_attr_v1_ccrop_all.csv",
        input_dir / "pbc_attr_v1_ccrop_all.csv",
    )
    csv_path = next((p for p in csv_candidates if p.is_file()), None)
    if csv_path is None:
        raise FileNotFoundError(
            f"Could not find WBCAtt+ metadata CSV in {[str(p) for p in csv_candidates]}."
        )

    tar_candidates = (
        input_dir / "data" / "PBC" / "pbcseg_final_v1.tar",
        input_dir / "pbcseg_final_v1.tar",
    )
    tar_path = next((p for p in tar_candidates if p.is_file()), None)

    dir_candidates = (
        input_dir / "data" / "PBC" / "pbcseg_final_v1",
        input_dir / "pbcseg_final_v1",
    )
    extracted_dir = next((p for p in dir_candidates if p.is_dir()), None)

    use_tar = tar_path is not None
    tar_entries: dict[str, tuple[int, int]] = {}
    file_entries: dict[str, Path] = {}

    if tar_path is not None:
        with tarfile.open(tar_path, mode="r:") as tf:
            for member in tf.getmembers():
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unexpected non-regular tar member '{member.name}' in '{tar_path}'.")
                posix_member = PurePosixPath(member.name)
                if "__MACOSX" in posix_member.parts or posix_member.name.startswith("._"):
                    continue
                if posix_member.name == "Thumbs.db":
                    continue
                if not (posix_member.name.endswith(".jpg") or posix_member.name.endswith("_mask.png")):
                    raise ValueError(
                        f"Unexpected entry '{member.name}' inside WBCAtt+ archive '{tar_path}'."
                    )
                if posix_member.name in tar_entries:
                    raise ValueError(
                        f"Duplicate filename '{posix_member.name}' inside WBCAtt+ archive '{tar_path}'."
                    )
                tar_entries[posix_member.name] = (member.offset_data, member.size)
        indexed_names = set(tar_entries.keys())
        source_desc = str(tar_path)
    elif extracted_dir is not None:
        for entry_path in sorted(extracted_dir.rglob("*")):
            if entry_path.is_dir():
                continue
            if entry_path.name.startswith("._") or entry_path.name == "Thumbs.db":
                continue
            if "__MACOSX" in entry_path.parts:
                continue
            if not (entry_path.name.endswith(".jpg") or entry_path.name.endswith("_mask.png")):
                raise ValueError(
                    f"Unexpected entry '{entry_path}' inside WBCAtt+ directory '{extracted_dir}'."
                )
            if entry_path.name in file_entries:
                raise ValueError(
                    f"Duplicate filename '{entry_path.name}' inside WBCAtt+ directory '{extracted_dir}'."
                )
            file_entries[entry_path.name] = entry_path
        indexed_names = set(file_entries.keys())
        source_desc = str(extracted_dir)
    else:
        raise FileNotFoundError(
            f"Could not find WBCAtt+ tar archive ({[str(p) for p in tar_candidates]}) "
            f"or extracted directory ({[str(p) for p in dir_candidates]})."
        )

    required_cols = {"img_name", "path", "label", "split"} | set(WBCATTPLUS_ATTRIBUTE_COLUMNS)
    rows: list[tuple[str, str, str, str, dict[str, str]]] = []
    seen_images: set[str] = set()
    expected_names: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{csv_path}' has no header row.")
        if not required_cols.issubset(set(reader.fieldnames)):
            missing_cols = sorted(required_cols - set(reader.fieldnames))
            raise ValueError(
                f"CSV '{csv_path}' is missing required columns {missing_cols}; found {reader.fieldnames}."
            )
        for row_idx, row in enumerate(reader, start=2):
            img_name = row["img_name"].strip()
            rel_path = row["path"].strip()
            label_raw = row["label"].strip()
            split = row["split"].strip()
            if not img_name or not rel_path or not label_raw or not split:
                raise ValueError(f"Empty required field at row {row_idx} in '{csv_path}'.")
            if img_name != rel_path:
                raise ValueError(
                    f"Row {row_idx} in '{csv_path}' has img_name='{img_name}' != path='{rel_path}'."
                )
            if not img_name.endswith(".jpg"):
                raise ValueError(
                    f"Expected '.jpg' img_name at row {row_idx} in '{csv_path}', got '{img_name}'."
                )
            if split not in WBCATTPLUS_VALID_SPLITS:
                raise ValueError(
                    f"Invalid split '{split}' at row {row_idx} in '{csv_path}'; "
                    f"expected one of {sorted(WBCATTPLUS_VALID_SPLITS)}."
                )
            if img_name in seen_images:
                raise ValueError(f"Duplicate img_name '{img_name}' in '{csv_path}'.")
            seen_images.add(img_name)

            mask_name = img_name[:-4] + "_mask.png"
            if img_name not in indexed_names:
                raise ValueError(f"Image '{img_name}' listed in '{csv_path}' was not found in '{source_desc}'.")
            if mask_name not in indexed_names:
                raise ValueError(f"Mask '{mask_name}' for '{img_name}' was not found in '{source_desc}'.")
            expected_names.add(img_name)
            expected_names.add(mask_name)

            attrs: dict[str, str] = {}
            for col in WBCATTPLUS_ATTRIBUTE_COLUMNS:
                val = row[col].strip()
                if not val:
                    raise ValueError(f"Empty attribute '{col}' at row {row_idx} in '{csv_path}'.")
                attrs[col] = val

            rows.append((label_raw.lower(), img_name, mask_name, split, attrs))

    if not rows:
        raise ValueError(f"No rows found in WBCAtt+ metadata CSV '{csv_path}'.")

    extra_names = sorted(indexed_names - expected_names)
    if extra_names:
        raise ValueError(
            f"Found {len(extra_names)} extra file(s) in '{source_desc}' not listed in '{csv_path}': "
            f"{extra_names[:10]}."
        )

    rows.sort(key=lambda item: (item[0], item[1]))

    records: list[ImageRecord] = []
    class_names_per_sample: list[str] = []
    filenames: list[str] = []
    splits: list[str] = []
    attr_values_per_col: dict[str, list[str]] = {col: [] for col in WBCATTPLUS_ATTRIBUTE_COLUMNS}

    for cell_type, img_name, mask_name, split, attrs in rows:
        if use_tar:
            assert tar_path is not None
            img_offset, img_size = tar_entries[img_name]
            mask_offset, mask_size = tar_entries[mask_name]
            records.append(
                ImageRecord(
                    source_type="tar_slice",
                    source_path=str(tar_path),
                    tar_offset=img_offset,
                    tar_size=img_size,
                    mask_source_type="tar_slice",
                    mask_source_path=str(tar_path),
                    mask_tar_offset=mask_offset,
                    mask_tar_size=mask_size,
                )
            )
        else:
            records.append(
                ImageRecord(
                    source_type="file",
                    source_path=str(file_entries[img_name]),
                    mask_source_type="file",
                    mask_source_path=str(file_entries[mask_name]),
                )
            )
        class_names_per_sample.append(cell_type)
        filenames.append(img_name)
        splits.append(split)
        for col in WBCATTPLUS_ATTRIBUTE_COLUMNS:
            attr_values_per_col[col].append(attrs[col])

    class_names = sorted(set(class_names_per_sample))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    # labels shape: (N,)
    labels = np.array([class_to_idx[name] for name in class_names_per_sample], dtype=np.int64)
    class_counts = Counter(class_names_per_sample)
    split_counts = Counter(splits)

    meta_fields: dict[str, np.ndarray] = {
        "labels": labels,
        "class_names": np.array(class_names, dtype=np.str_),
        "mask_class_names": np.array(WBCATTPLUS_MASK_CLASS_NAMES, dtype=np.str_),
        "splits": np.array(splits, dtype=np.str_),
        "filenames": np.array(filenames, dtype=np.str_),
    }

    attribute_counts: dict[str, dict[str, int]] = {}
    for col in WBCATTPLUS_ATTRIBUTE_COLUMNS:
        vals = attr_values_per_col[col]
        vocab = sorted(set(vals))
        val_to_idx = {val: idx for idx, val in enumerate(vocab)}
        # attr_<col> shape: (N,)
        meta_fields[f"attr_{col}"] = np.array([val_to_idx[val] for val in vals], dtype=np.int64)
        meta_fields[f"attr_{col}_class_names"] = np.array(vocab, dtype=np.str_)
        counts = Counter(vals)
        attribute_counts[col] = {val: int(counts[val]) for val in vocab}

    summary: dict[str, Any] = {
        "class_counts": {name: int(class_counts[name]) for name in class_names},
        "split_counts": {name: int(split_counts[name]) for name in sorted(split_counts)},
        "mask_class_names": list(WBCATTPLUS_MASK_CLASS_NAMES),
        "attribute_columns": list(WBCATTPLUS_ATTRIBUTE_COLUMNS),
        "attribute_counts": attribute_counts,
    }
    return records, meta_fields, summary


def _build_index(
    dataset_name: str, input_dir: Path
) -> tuple[list[ImageRecord], dict[str, np.ndarray], dict[str, Any]]:
    """Dispatch dataset indexing according to dataset_name."""
    if dataset_name == "mll23":
        return index_mll23(input_dir)
    if dataset_name == "acevedo":
        return index_acevedo(input_dir)
    if dataset_name == "ku_optofil_pbc":
        return index_ku_optofil_pbc(input_dir)
    if dataset_name == "wbcattplus":
        return index_wbcattplus(input_dir)
    raise ValueError(f"Unsupported dataset_name: '{dataset_name}'.")


def _verify_outputs(
    images_path: Path,
    meta_path: Path,
    dataset_name: str,
    expected_shape: tuple[int, int, int, int],
    masks_path: Path | None = None,
    num_mask_classes: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    """Reload temporary outputs to verify memmap readability, shapes, dtypes, and dataset constraints."""
    n_samples, target_h, target_w, _ = expected_shape
    loaded_images = np.load(images_path, mmap_mode="r")
    try:
        if loaded_images.shape != expected_shape:
            raise ValueError(
                f"Verified image shape {loaded_images.shape} does not match expected {expected_shape}."
            )
        if loaded_images.dtype != np.uint8:
            raise ValueError(f"Verified image dtype {loaded_images.dtype} is not uint8.")
    finally:
        del loaded_images

    if masks_path is not None:
        if num_mask_classes is None:
            raise ValueError("num_mask_classes must be provided when verifying masks_path.")
        expected_mask_shape = (n_samples, target_h, target_w)
        loaded_masks = np.load(masks_path, mmap_mode="r")
        try:
            if loaded_masks.shape != expected_mask_shape:
                raise ValueError(
                    f"Verified mask shape {loaded_masks.shape} does not match expected {expected_mask_shape}."
                )
            if loaded_masks.dtype != np.uint8:
                raise ValueError(f"Verified mask dtype {loaded_masks.dtype} is not uint8.")
            for start_idx in range(0, n_samples, chunk_size):
                end_idx = min(start_idx + chunk_size, n_samples)
                chunk = loaded_masks[start_idx:end_idx]
                if int(chunk.min()) < 0 or int(chunk.max()) >= num_mask_classes:
                    raise ValueError(
                        f"Verified masks [{start_idx}:{end_idx}] out of range [0, {num_mask_classes - 1}]: "
                        f"min={int(chunk.min())}, max={int(chunk.max())}."
                    )
        finally:
            del loaded_masks

    with np.load(meta_path, allow_pickle=False) as loaded_meta:
        if dataset_name == "ku_optofil_pbc" and "splits" in loaded_meta.files:
            raise ValueError("Unexpected 'splits' array found in KU-Optofil PBC meta.npz.")
        if masks_path is not None:
            if "mask_class_names" not in loaded_meta.files:
                raise KeyError("Expected 'mask_class_names' in meta.npz for masked dataset.")
            if len(loaded_meta["mask_class_names"]) != num_mask_classes:
                raise ValueError(
                    f"meta['mask_class_names'] length {len(loaded_meta['mask_class_names'])} "
                    f"does not match num_mask_classes={num_mask_classes}."
                )
        for key in loaded_meta.files:
            is_vocab_key = key.startswith("class_names") or key.endswith("_class_names")
            if is_vocab_key:
                continue
            arr = loaded_meta[key]
            if arr.shape[0] != n_samples:
                raise ValueError(
                    f"Meta field '{key}' has length {arr.shape[0]}, expected {n_samples}."
                )


def preprocess_dataset(
    input_dir: Path,
    dataset_name: str,
    output_dir: Path,
    num_workers: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overwrite: bool = False,
) -> Path:
    """Process one raw dataset into <output_dir>/<dataset_name>/{images.npy, [masks.npy,] meta.npz, manifest.json}."""
    if dataset_name not in NATIVE_IMAGE_SIZES:
        raise ValueError(
            f"Unsupported dataset_name '{dataset_name}'. Expected one of: {sorted(NATIVE_IMAGE_SIZES)}."
        )
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory '{input_dir}' does not exist or is not a directory.")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    target_size = NATIVE_IMAGE_SIZES[dataset_name]
    dataset_out_dir = output_dir / dataset_name
    final_images_path = dataset_out_dir / "images.npy"
    final_masks_path = dataset_out_dir / "masks.npy"
    final_meta_path = dataset_out_dir / "meta.npz"
    final_manifest_path = dataset_out_dir / "manifest.json"

    records, meta_fields, summary = _build_index(dataset_name, input_dir)
    n_samples = len(records)
    has_masks_flags = {r.mask_source_type is not None for r in records}
    if len(has_masks_flags) != 1:
        raise ValueError(f"Inconsistent mask availability across records for '{dataset_name}'.")
    has_masks = next(iter(has_masks_flags))
    num_mask_classes: int | None = None
    if has_masks:
        if "mask_class_names" not in meta_fields:
            raise KeyError(f"Expected 'mask_class_names' in meta_fields for masked dataset '{dataset_name}'.")
        num_mask_classes = int(len(meta_fields["mask_class_names"]))

    if final_images_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output '{final_images_path}' already exists. Pass --overwrite to replace existing files."
        )
    if has_masks and final_masks_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output '{final_masks_path}' already exists. Pass --overwrite to replace existing files."
        )

    expected_shape = (n_samples, target_size, target_size, 3)
    expected_mask_shape = (n_samples, target_size, target_size)

    dataset_out_dir.mkdir(parents=True, exist_ok=True)
    tmp_images_path = dataset_out_dir / "images.tmp.npy"
    tmp_masks_path = dataset_out_dir / "masks.tmp.npy"
    tmp_meta_path = dataset_out_dir / "meta.tmp.npz"
    tmp_manifest_path = dataset_out_dir / "manifest.tmp.json"

    for tmp_path in (tmp_images_path, tmp_masks_path, tmp_meta_path, tmp_manifest_path):
        if tmp_path.exists():
            tmp_path.unlink()

    mask_msg = f", masks_shape={expected_mask_shape}" if has_masks else ""
    print(
        f"Preprocessing '{dataset_name}': {n_samples} images -> "
        f"shape={expected_shape}{mask_msg}, dtype=uint8, workers={num_workers}, chunk_size={chunk_size}"
    )

    chunks: list[tuple[int, list[ImageRecord], int, int | None]] = [
        (start_idx, records[start_idx : start_idx + chunk_size], target_size, num_mask_classes)
        for start_idx in range(0, n_samples, chunk_size)
    ]

    try:
        # images_mm shape: (n_samples, target_size, target_size, 3)
        images_mm = np.lib.format.open_memmap(
            tmp_images_path,
            mode="w+",
            dtype=np.uint8,
            shape=expected_shape,
        )
        # masks_mm shape: (n_samples, target_size, target_size) when has_masks is True
        masks_mm = (
            np.lib.format.open_memmap(
                tmp_masks_path,
                mode="w+",
                dtype=np.uint8,
                shape=expected_mask_shape,
            )
            if has_masks
            else None
        )
        # orig_hw shape: (n_samples, 2)
        orig_hw = np.empty((n_samples, 2), dtype=np.int32)
        mask_pixel_counts = (
            np.zeros(num_mask_classes, dtype=np.int64)
            if num_mask_classes is not None
            else None
        )
        mask_image_presence_counts = (
            np.zeros(num_mask_classes, dtype=np.int64)
            if num_mask_classes is not None
            else None
        )

        def _record_chunk(
            start_idx: int,
            images_chunk: np.ndarray,
            masks_chunk: np.ndarray | None,
            orig_hw_chunk: np.ndarray,
        ) -> None:
            end_idx = start_idx + images_chunk.shape[0]
            images_mm[start_idx:end_idx] = images_chunk
            orig_hw[start_idx:end_idx] = orig_hw_chunk
            if masks_mm is not None:
                if masks_chunk is None or mask_pixel_counts is None or mask_image_presence_counts is None:
                    raise RuntimeError("Missing masks_chunk or mask statistics accumulators for masked dataset.")
                assert num_mask_classes is not None
                masks_mm[start_idx:end_idx] = masks_chunk
                mask_pixel_counts[:] += np.bincount(masks_chunk.ravel(), minlength=num_mask_classes)
                for cls_idx in range(num_mask_classes):
                    mask_image_presence_counts[cls_idx] += int(
                        np.count_nonzero(np.any(masks_chunk == cls_idx, axis=(1, 2)))
                    )

        try:
            if num_workers == 1:
                for chunk_args in chunks:
                    start_idx, images_chunk, masks_chunk, orig_hw_chunk = _decode_chunk(chunk_args)
                    _record_chunk(start_idx, images_chunk, masks_chunk, orig_hw_chunk)
            else:
                max_in_flight = num_workers * 2
                chunk_iter = iter(chunks)
                in_flight: set[
                    concurrent.futures.Future[tuple[int, np.ndarray, np.ndarray | None, np.ndarray]]
                ] = set()

                with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
                    for _ in range(min(max_in_flight, len(chunks))):
                        in_flight.add(executor.submit(_decode_chunk, next(chunk_iter)))

                    while in_flight:
                        done, in_flight = concurrent.futures.wait(
                            in_flight,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )
                        for future in done:
                            start_idx, images_chunk, masks_chunk, orig_hw_chunk = future.result()
                            _record_chunk(start_idx, images_chunk, masks_chunk, orig_hw_chunk)
                            next_chunk = next(chunk_iter, None)
                            if next_chunk is not None:
                                in_flight.add(executor.submit(_decode_chunk, next_chunk))

            images_mm.flush()
            if masks_mm is not None:
                masks_mm.flush()
        finally:
            del images_mm
            if masks_mm is not None:
                del masks_mm

        meta_fields["orig_hw"] = orig_hw
        np.savez(tmp_meta_path, **meta_fields)

        manifest: dict[str, Any] = {
            "dataset_name": dataset_name,
            "input_dir": str(input_dir),
            "output_dir": str(dataset_out_dir),
            "num_samples": int(n_samples),
            "image_size": int(target_size),
            "resize_mode": "pad_edge_lanczos",
            "dtype": "uint8",
            "shape": list(expected_shape),
            "has_masks": bool(has_masks),
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            **summary,
        }
        if has_masks:
            assert mask_pixel_counts is not None and mask_image_presence_counts is not None
            mask_names = [str(name) for name in meta_fields["mask_class_names"].tolist()]
            manifest["masks_shape"] = list(expected_mask_shape)
            manifest["masks_dtype"] = "uint8"
            manifest["mask_resize_mode"] = "pad_edge_nearest"
            manifest["mask_pixel_counts"] = {
                name: int(mask_pixel_counts[idx]) for idx, name in enumerate(mask_names)
            }
            manifest["mask_image_presence_counts"] = {
                name: int(mask_image_presence_counts[idx]) for idx, name in enumerate(mask_names)
            }

        with tmp_manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")

        _verify_outputs(
            tmp_images_path,
            tmp_meta_path,
            dataset_name,
            expected_shape,
            masks_path=tmp_masks_path if has_masks else None,
            num_mask_classes=num_mask_classes,
            chunk_size=chunk_size,
        )

        os.replace(tmp_images_path, final_images_path)
        if has_masks:
            os.replace(tmp_masks_path, final_masks_path)
        os.replace(tmp_meta_path, final_meta_path)
        os.replace(tmp_manifest_path, final_manifest_path)

        os.chmod(dataset_out_dir, 0o775)
        out_files = [final_images_path, final_meta_path, final_manifest_path]
        if has_masks:
            out_files.append(final_masks_path)
        for out_file in out_files:
            os.chmod(out_file, 0o664)
    except Exception as exc:
        print(f"Error preprocessing '{dataset_name}': {exc}")
        traceback.print_exc()
        for tmp_path in (tmp_images_path, tmp_masks_path, tmp_meta_path, tmp_manifest_path):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(f"Saved '{dataset_name}' outputs to '{dataset_out_dir}'.")
    return dataset_out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    default_workers = min(16, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess a raw hematology dataset (mll23, acevedo, ku_optofil_pbc, or wbcattplus) "
            "using native resolution and edge-replication padding into images.npy, optional masks.npy, and meta.npz."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Path to the raw input directory for the selected dataset.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        choices=sorted(NATIVE_IMAGE_SIZES),
        help="Dataset identifier.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root output directory; files are written to <output-dir>/<dataset-name>/.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help=f"Number of worker processes for parallel decoding (default: {default_workers}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Number of images processed per worker chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing processed files if present.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    preprocess_dataset(
        input_dir=args.input_dir,
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
