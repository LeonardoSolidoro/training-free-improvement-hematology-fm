#!/usr/bin/env python3
"""Compute and plot layer-wise representation geometry, CKA, mutual k-NN, and attention metrics."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_OUTPUT_ROOT = Path("/p/project1/hai_1421/solidoro1/results/runs")
REPRESENTATION_NAMES: tuple[str, str, str] = ("attn", "ffn", "block")
BASE_FILE_TOKEN_TYPES: tuple[str, str] = ("cls", "patch_mean")
CONCAT_TOKEN_TYPE: str = "cls_patch_concat"
TOKEN_TYPES: tuple[str, str, str] = ("cls", "patch_mean", "cls_patch_concat")
TTR_TOKEN_TYPE: str = "reg"
ALL_TOKEN_TYPES: tuple[str, str, str, str] = ("cls", "patch_mean", "cls_patch_concat", "reg")
METRIC_NORMS: tuple[str, str] = ("l2", "layernorm")

DEFAULT_KNN_KS: tuple[int, int] = (2, 20)
DEFAULT_KNN_BATCH_SIZE: int = 1024
DEFAULT_ID_SAMPLES: int = 10000
DEFAULT_ATTN_CHUNK_SIZE: int = 1024
DEFAULT_SPECTRUM_FIT_MIN_RANK: int = 1
DEFAULT_SPECTRUM_FIT_MAX_RANK: int | None = None
DEFAULT_SPECTRUM_REL_TOL: float = 1e-10
DEFAULT_NORM_SAMPLE_IDX: int = 0
DEFAULT_SEED: int = 42

REP_COLORS: dict[str, str] = {
    "attn": "#1f77b4",
    "ffn": "#ff7f0e",
    "block": "#2ca02c",
}
REP_LABELS: dict[str, str] = {
    "attn": "Attention Output",
    "ffn": "FFN Output",
    "block": "Block Output",
}
TOKEN_LABELS: dict[str, str] = {
    "cls": "CLS Token",
    "patch_mean": "Mean Patch Token",
    "cls_patch_concat": "CLS + Mean Patch",
    "reg": "REG Token",
}
TOKEN_COLORS: dict[str, str] = {
    "cls": "#1f77b4",
    "patch_mean": "#ff7f0e",
    "cls_patch_concat": "#2ca02c",
    "reg": "#6a3d9a",
}
TOKEN_LINESTYLES: dict[str, str] = {
    "cls": "-",
    "patch_mean": "--",
    "cls_patch_concat": "-.",
    "reg": ":",
}
TOKEN_MARKERS: dict[str, str] = {
    "cls": "o",
    "patch_mean": "s",
    "cls_patch_concat": "D",
    "reg": "^",
}
NORM_QUANTILE_LEVELS: tuple[float, ...] = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
COS_QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)


def set_seed(seed: int) -> None:
    """Set global RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select the best available compute device dynamically."""
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def normalize_for_metric(features: torch.Tensor, method: str) -> torch.Tensor:
    """Apply L2 normalization or LayerNorm along the last dimension before cosine/k-NN metrics."""
    # features shape: (..., D)
    float_features = features.float()
    if method == "l2":
        return F.normalize(float_features, p=2, dim=-1, eps=1e-12)
    if method == "layernorm":
        return F.layer_norm(float_features, normalized_shape=(float_features.shape[-1],))
    raise ValueError(f"Unsupported metric normalization '{method}'. Expected one of {METRIC_NORMS}.")


def _load_manifest(features_dir: Path) -> dict[str, Any]:
    """Load and validate manifest.json from an extracted features directory."""
    manifest_path = features_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in '{features_dir}'.")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    required_keys = (
        "dataset_name",
        "model_name",
        "num_samples",
        "num_layers",
        "embed_dim",
        "num_heads",
        "num_patches",
        "arrays",
    )
    for key in required_keys:
        if key not in manifest:
            raise KeyError(f"Manifest '{manifest_path}' is missing required key '{key}'.")

    num_patches = int(manifest["num_patches"])
    grid_size = math.isqrt(num_patches)
    if grid_size * grid_size != num_patches:
        raise ValueError(f"num_patches={num_patches} is not a perfect square; cannot build 2D patch grid.")

    return manifest


def _validate_feature_files(
    features_dir: Path,
    manifest: dict[str, Any],
    representations: list[str],
    token_types: list[str],
    ttr: bool = False,
) -> None:
    """Verify all required .npy files exist and match manifest shapes."""
    required_arrays: list[str] = ["cls_to_patch_attn"]
    if ttr:
        required_arrays.append("cls_to_reg_attn")

    for rep in representations:
        required_arrays.extend(
            [
                f"cls_norm_{rep}",
                f"patch_norm_{rep}",
                f"cls_patch_cosine_{rep}",
            ]
        )
        if ttr:
            required_arrays.extend([f"reg_{rep}", f"reg_norm_{rep}"])
        for tok in token_types:
            if tok == CONCAT_TOKEN_TYPE:
                required_arrays.extend([f"cls_{rep}", f"patch_mean_{rep}"])
            else:
                required_arrays.append(f"{tok}_{rep}")
        # CLS-to-Mean-Patch CKA always requires both cls_{rep} and patch_mean_{rep}
        for tok in BASE_FILE_TOKEN_TYPES:
            required_arrays.append(f"{tok}_{rep}")
        if ttr:
            required_arrays.append(f"cls_{rep}")

    required_arrays = list(dict.fromkeys(required_arrays))

    arrays_meta = manifest["arrays"]
    for name in required_arrays:
        if name not in arrays_meta:
            raise KeyError(f"Manifest 'arrays' is missing '{name}'.")
        npy_path = features_dir / f"{name}.npy"
        if not npy_path.is_file():
            raise FileNotFoundError(f"Missing feature file '{npy_path}'.")
        expected_shape = tuple(int(v) for v in arrays_meta[name])
        arr = np.load(npy_path, mmap_mode="r")
        try:
            if arr.shape != expected_shape:
                raise ValueError(f"Array '{npy_path}' has shape {arr.shape}, expected {expected_shape}.")
            if name == "cls_to_reg_attn" and (arr.ndim != 4 or arr.shape[3] != 1):
                raise ValueError(
                    f"Expected cls_to_reg_attn shape (N, L, H, 1) in '{npy_path}', got {arr.shape}."
                )
            if name.startswith("reg_norm_") and (arr.ndim != 3 or arr.shape[2] != 1):
                raise ValueError(
                    f"Expected reg_norm shape (N, L, 1) in '{npy_path}', got {arr.shape}."
                )
            if name.startswith("reg_") and not name.startswith("reg_norm_") and (arr.ndim != 4 or arr.shape[2] != 1):
                raise ValueError(
                    f"Expected reg token shape (N, L, 1, D) in '{npy_path}', got {arr.shape}."
                )
        finally:
            del arr


def compute_patch_img_max_mean(
    patch_norm_path: Path,
    num_layers: int,
) -> np.ndarray:
    """Compute the across-image mean of per-image maximum patch token L2 norms per layer."""
    if not patch_norm_path.is_file():
        raise FileNotFoundError(f"Missing patch norm file: '{patch_norm_path}'")

    patch_mm = np.load(patch_norm_path, mmap_mode="r")
    try:
        # patch_mm shape: (N, L, P)
        if patch_mm.ndim != 3 or patch_mm.shape[1] != num_layers:
            raise ValueError(
                f"Expected patch_mm shape (N, {num_layers}, P) in '{patch_norm_path}', got {patch_mm.shape}"
            )
        out = np.empty(num_layers, dtype=np.float64)
        for layer_idx in range(num_layers):
            # p_mat shape: (N, P)
            p_mat = np.asarray(patch_mm[:, layer_idx, :], dtype=np.float64)
            out[layer_idx] = float(p_mat.max(axis=1).mean())
        return out
    finally:
        del patch_mm


def compute_patch_norm_spatial_maps(
    patch_norm_path: Path,
    num_layers: int,
    grid_size: int,
    sample_idx: int = DEFAULT_NORM_SAMPLE_IDX,
) -> dict[str, np.ndarray]:
    """Compute per-layer (G x G) dataset-mean and single-image spatial L2 norm maps from patch_norm_{rep}.npy."""
    if not patch_norm_path.is_file():
        raise FileNotFoundError(f"Missing patch norm file: '{patch_norm_path}'")

    patch_mm = np.load(patch_norm_path, mmap_mode="r")
    try:
        # patch_mm shape: (N, L, P)
        expected_patches = grid_size * grid_size
        if patch_mm.ndim != 3 or patch_mm.shape[1] != num_layers or patch_mm.shape[2] != expected_patches:
            raise ValueError(
                f"Expected patch_mm shape (N, {num_layers}, {expected_patches}) in '{patch_norm_path}', "
                f"got {patch_mm.shape}."
            )
        n_samples = int(patch_mm.shape[0])
        if sample_idx < 0 or sample_idx >= n_samples:
            raise IndexError(
                f"norm_sample_idx={sample_idx} out of bounds for N={n_samples} in '{patch_norm_path}'."
            )

        # patch_spatial_mean shape: (L, G, G)
        patch_spatial_mean = np.empty((num_layers, grid_size, grid_size), dtype=np.float64)
        for layer_idx in range(num_layers):
            # p_mat shape: (N, P)
            p_mat = np.asarray(patch_mm[:, layer_idx, :], dtype=np.float64)
            patch_spatial_mean[layer_idx] = p_mat.mean(axis=0).reshape(grid_size, grid_size)

        # patch_spatial_sample shape: (L, G, G)
        patch_spatial_sample = np.asarray(patch_mm[sample_idx], dtype=np.float64).reshape(
            num_layers, grid_size, grid_size
        )
        return {
            "patch_spatial_mean": patch_spatial_mean,
            "patch_spatial_sample": patch_spatial_sample,
        }
    finally:
        del patch_mm


def compute_norm_quantiles(
    cls_norm_path: Path,
    patch_norm_path: Path,
    num_layers: int,
    grid_size: int,
    sample_idx: int = DEFAULT_NORM_SAMPLE_IDX,
    reg_norm_path: Path | None = None,
    cls_path: Path | None = None,
    patch_mean_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-layer norm quantiles, min/max, mean, std, mean per-image patch max, and spatial maps."""
    if (cls_path is None) != (patch_mean_path is None):
        raise ValueError("Both cls_path and patch_mean_path must be provided together to compute cls_patch_concat norms.")

    cls_mm = np.load(cls_norm_path, mmap_mode="r")
    patch_mm = np.load(patch_norm_path, mmap_mode="r")
    reg_mm = np.load(reg_norm_path, mmap_mode="r") if reg_norm_path is not None else None
    cls_feat_mm = np.load(cls_path, mmap_mode="r") if cls_path is not None else None
    patch_feat_mm = np.load(patch_mean_path, mmap_mode="r") if patch_mean_path is not None else None
    try:
        # cls_mm shape: (N, L), patch_mm shape: (N, L, P), reg_mm shape: (N, L, 1)
        expected_patches = grid_size * grid_size
        if patch_mm.ndim != 3 or patch_mm.shape[1] != num_layers or patch_mm.shape[2] != expected_patches:
            raise ValueError(
                f"Expected patch_norm shape (N, {num_layers}, {expected_patches}) in '{patch_norm_path}', "
                f"got {patch_mm.shape}."
            )
        n_samples = int(patch_mm.shape[0])
        if sample_idx < 0 or sample_idx >= n_samples:
            raise IndexError(
                f"norm_sample_idx={sample_idx} out of bounds for N={n_samples} in '{patch_norm_path}'."
            )
        if reg_mm is not None and (reg_mm.ndim != 3 or reg_mm.shape[2] != 1):
            raise ValueError(
                f"Expected reg_norm shape (N, {num_layers}, 1) in '{reg_norm_path}', got {reg_mm.shape}."
            )
        if cls_feat_mm is not None and patch_feat_mm is not None:
            # cls_feat_mm, patch_feat_mm shapes: (N, L, D)
            if cls_feat_mm.ndim != 3 or cls_feat_mm.shape[:2] != (n_samples, num_layers):
                raise ValueError(
                    f"Expected cls feature shape ({n_samples}, {num_layers}, D) in '{cls_path}', "
                    f"got {cls_feat_mm.shape}."
                )
            if patch_feat_mm.ndim != 3 or patch_feat_mm.shape != cls_feat_mm.shape:
                raise ValueError(
                    f"Expected patch_mean feature shape {cls_feat_mm.shape} in '{patch_mean_path}', "
                    f"got {patch_feat_mm.shape}."
                )
        n_q = len(NORM_QUANTILE_LEVELS)
        cls_q = np.empty((num_layers, n_q), dtype=np.float64)
        patch_q = np.empty((num_layers, n_q), dtype=np.float64)
        cls_mean = np.empty(num_layers, dtype=np.float64)
        cls_std = np.empty(num_layers, dtype=np.float64)
        cls_min = np.empty(num_layers, dtype=np.float64)
        cls_max = np.empty(num_layers, dtype=np.float64)
        patch_mean = np.empty(num_layers, dtype=np.float64)
        patch_std = np.empty(num_layers, dtype=np.float64)
        patch_min = np.empty(num_layers, dtype=np.float64)
        patch_max = np.empty(num_layers, dtype=np.float64)
        patch_img_max_mean = np.empty(num_layers, dtype=np.float64)
        # patch_spatial_mean shape: (L, G, G), patch_spatial_sample shape: (L, G, G)
        patch_spatial_mean = np.empty((num_layers, grid_size, grid_size), dtype=np.float64)
        patch_spatial_sample = np.empty((num_layers, grid_size, grid_size), dtype=np.float64)

        if reg_mm is not None:
            reg_q = np.empty((num_layers, n_q), dtype=np.float64)
            reg_mean = np.empty(num_layers, dtype=np.float64)
            reg_std = np.empty(num_layers, dtype=np.float64)
            reg_min = np.empty(num_layers, dtype=np.float64)
            reg_max = np.empty(num_layers, dtype=np.float64)

        if cls_feat_mm is not None and patch_feat_mm is not None:
            concat_q = np.empty((num_layers, n_q), dtype=np.float64)
            concat_mean = np.empty(num_layers, dtype=np.float64)
            concat_std = np.empty(num_layers, dtype=np.float64)
            concat_min = np.empty(num_layers, dtype=np.float64)
            concat_max = np.empty(num_layers, dtype=np.float64)

        for layer_idx in range(num_layers):
            c_vals = np.asarray(cls_mm[:, layer_idx], dtype=np.float64)
            # p_mat shape: (N, P)
            p_mat = np.asarray(patch_mm[:, layer_idx, :], dtype=np.float64)
            patch_img_max_mean[layer_idx] = float(p_mat.max(axis=1).mean())
            patch_spatial_mean[layer_idx] = p_mat.mean(axis=0).reshape(grid_size, grid_size)
            patch_spatial_sample[layer_idx] = p_mat[sample_idx].reshape(grid_size, grid_size)
            p_vals = p_mat.ravel()

            cls_q[layer_idx] = np.quantile(c_vals, NORM_QUANTILE_LEVELS)
            cls_mean[layer_idx] = float(c_vals.mean())
            cls_std[layer_idx] = float(c_vals.std())
            cls_min[layer_idx] = float(c_vals.min())
            cls_max[layer_idx] = float(c_vals.max())

            patch_q[layer_idx] = np.quantile(p_vals, NORM_QUANTILE_LEVELS)
            patch_mean[layer_idx] = float(p_vals.mean())
            patch_std[layer_idx] = float(p_vals.std())
            patch_min[layer_idx] = float(p_vals.min())
            patch_max[layer_idx] = float(p_vals.max())

            if cls_feat_mm is not None and patch_feat_mm is not None:
                # c_feat, p_feat shapes: (N, D)
                c_feat = np.asarray(cls_feat_mm[:, layer_idx, :], dtype=np.float64)
                p_feat = np.asarray(patch_feat_mm[:, layer_idx, :], dtype=np.float64)
                # cat_norms shape: (N,)
                cat_norms = np.sqrt(np.sum(c_feat * c_feat, axis=-1) + np.sum(p_feat * p_feat, axis=-1))
                concat_q[layer_idx] = np.quantile(cat_norms, NORM_QUANTILE_LEVELS)
                concat_mean[layer_idx] = float(cat_norms.mean())
                concat_std[layer_idx] = float(cat_norms.std())
                concat_min[layer_idx] = float(cat_norms.min())
                concat_max[layer_idx] = float(cat_norms.max())

            if reg_mm is not None:
                # r_vals shape: (N,)
                r_vals = np.asarray(reg_mm[:, layer_idx, 0], dtype=np.float64)
                reg_q[layer_idx] = np.quantile(r_vals, NORM_QUANTILE_LEVELS)
                reg_mean[layer_idx] = float(r_vals.mean())
                reg_std[layer_idx] = float(r_vals.std())
                reg_min[layer_idx] = float(r_vals.min())
                reg_max[layer_idx] = float(r_vals.max())

        result: dict[str, np.ndarray] = {
            "cls_quantiles": cls_q,
            "cls_mean": cls_mean,
            "cls_std": cls_std,
            "cls_min": cls_min,
            "cls_max": cls_max,
            "patch_quantiles": patch_q,
            "patch_mean": patch_mean,
            "patch_std": patch_std,
            "patch_min": patch_min,
            "patch_max": patch_max,
            "patch_img_max_mean": patch_img_max_mean,
            "patch_spatial_mean": patch_spatial_mean,
            "patch_spatial_sample": patch_spatial_sample,
        }
        if cls_feat_mm is not None and patch_feat_mm is not None:
            result[f"{CONCAT_TOKEN_TYPE}_quantiles"] = concat_q
            result[f"{CONCAT_TOKEN_TYPE}_mean"] = concat_mean
            result[f"{CONCAT_TOKEN_TYPE}_std"] = concat_std
            result[f"{CONCAT_TOKEN_TYPE}_min"] = concat_min
            result[f"{CONCAT_TOKEN_TYPE}_max"] = concat_max
        if reg_mm is not None:
            result["reg_quantiles"] = reg_q
            result["reg_mean"] = reg_mean
            result["reg_std"] = reg_std
            result["reg_min"] = reg_min
            result["reg_max"] = reg_max
        return result
    finally:
        del cls_mm
        del patch_mm
        if reg_mm is not None:
            del reg_mm
        if cls_feat_mm is not None:
            del cls_feat_mm
        if patch_feat_mm is not None:
            del patch_feat_mm


def fit_powerlaw_from_eigvals(
    eigvals: np.ndarray,
    num_samples: int,
    fit_min_rank: int = DEFAULT_SPECTRUM_FIT_MIN_RANK,
    fit_max_rank: int | None = DEFAULT_SPECTRUM_FIT_MAX_RANK,
    rel_tol: float = DEFAULT_SPECTRUM_REL_TOL,
) -> dict[str, Any]:
    """Fit power-law decay exponent alpha and log-log R^2 from sorted covariance eigenvalues."""
    if eigvals.ndim != 1 or eigvals.shape[0] < 2:
        raise ValueError(f"Expected 1D eigenvalue array of length >= 2, got shape {eigvals.shape}.")
    if num_samples < 2:
        raise ValueError(f"num_samples must be >= 2, got {num_samples}.")
    if fit_min_rank < 1:
        raise ValueError(f"fit_min_rank must be >= 1, got {fit_min_rank}.")
    if rel_tol <= 0.0:
        raise ValueError(f"rel_tol must be > 0, got {rel_tol}.")
    if eigvals[0] <= 0.0:
        raise ValueError(f"Leading eigenvalue must be positive, got {eigvals[0]}.")

    dim = int(eigvals.shape[0])
    m = min(int(num_samples), dim)
    max_rank = m if fit_max_rank is None else min(int(fit_max_rank), m)
    if max_rank <= fit_min_rank:
        raise ValueError(
            f"Invalid fit rank interval [{fit_min_rank}, {max_rank}] for num_samples={num_samples}, dim={dim}."
        )

    ranks = np.arange(1, dim + 1, dtype=np.float64)
    fit_mask = (
        (ranks >= float(fit_min_rank))
        & (ranks <= float(max_rank))
        & (eigvals > eigvals[0] * float(rel_tol))
    )
    if int(np.count_nonzero(fit_mask)) < 2:
        raise ValueError(
            f"Fewer than 2 eigenvalues satisfy rank in [{fit_min_rank}, {max_rank}] "
            f"and lambda_k > {rel_tol} * lambda_1."
        )

    log_r = np.log10(ranks[fit_mask])
    log_l = np.log10(eigvals[fit_mask])
    slope, intercept = np.polyfit(log_r, log_l, deg=1)
    pred = slope * log_r + intercept
    ss_res = float(np.sum((log_l - pred) ** 2))
    ss_tot = float(np.sum((log_l - log_l.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    return {
        "powerlaw_alpha": float(-slope),
        "powerlaw_intercept": float(intercept),
        "powerlaw_r2": r2,
        "fit_rank_min": int(ranks[fit_mask][0]),
        "fit_rank_max": int(ranks[fit_mask][-1]),
    }


def compute_spectral_metrics(
    x: np.ndarray,
    fit_min_rank: int = DEFAULT_SPECTRUM_FIT_MIN_RANK,
    fit_max_rank: int | None = DEFAULT_SPECTRUM_FIT_MAX_RANK,
    rel_tol: float = DEFAULT_SPECTRUM_REL_TOL,
) -> dict[str, Any]:
    """Compute covariance eigenspectrum, Spectral Entropy, Roy-Vetterli Effective Rank, PR, and power-law decay."""
    # x shape: (N, D)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >= 2 samples, got shape {x.shape}.")

    n_samples, dim = x.shape
    x_f64 = np.asarray(x, dtype=np.float64)
    xc = x_f64 - x_f64.mean(axis=0, keepdims=True)
    # cov shape: (D, D)
    cov = (xc.T @ xc) / float(n_samples - 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)

    total = float(eigvals.sum())
    if total <= 0.0:
        raise ValueError("Covariance matrix has non-positive trace; cannot compute spectral metrics.")

    p = eigvals / total
    pos_mask = p > 0.0
    spectral_entropy = float(-np.sum(p[pos_mask] * np.log(p[pos_mask])))
    spectral_entropy_norm = float(spectral_entropy / np.log(dim)) if dim > 1 else 0.0
    effective_rank = float(np.exp(spectral_entropy))
    participation_ratio = float((total ** 2) / np.sum(eigvals ** 2))

    fit_res = fit_powerlaw_from_eigvals(
        eigvals=eigvals,
        num_samples=n_samples,
        fit_min_rank=fit_min_rank,
        fit_max_rank=fit_max_rank,
        rel_tol=rel_tol,
    )

    return {
        "eigvals": eigvals,
        "spectral_entropy": spectral_entropy,
        "spectral_entropy_norm": spectral_entropy_norm,
        "effective_rank": effective_rank,
        "participation_ratio": participation_ratio,
        "powerlaw_alpha": fit_res["powerlaw_alpha"],
        "powerlaw_intercept": fit_res["powerlaw_intercept"],
        "powerlaw_r2": fit_res["powerlaw_r2"],
        "fit_rank_min": fit_res["fit_rank_min"],
        "fit_rank_max": fit_res["fit_rank_max"],
    }


def compute_anisotropy(x: np.ndarray) -> float:
    """Compute exact mean pairwise cosine similarity over all N*(N-1) distinct pairs in O(ND)."""
    # x shape: (N, D)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >= 2 samples, got shape {x.shape}.")

    n_samples = int(x.shape[0])
    x_f64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x_f64, axis=-1, keepdims=True)
    unit = x_f64 / np.maximum(norms, 1e-12)
    # sum_vec shape: (D,)
    sum_vec = unit.sum(axis=0)
    return float((float(np.dot(sum_vec, sum_vec)) - n_samples) / (n_samples * (n_samples - 1)))


def compute_twonn_intrinsic_dim(
    x: np.ndarray,
    max_samples: int,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> float:
    """Estimate intrinsic dimension using TwoNN (Facco et al. 2017) on a seeded subsample."""
    # x shape: (N, D)
    if x.ndim != 2 or x.shape[0] < 4:
        raise ValueError(f"TwoNN requires at least 4 samples, got shape {x.shape}.")
    if max_samples < 4:
        raise ValueError(f"max_samples must be >= 4, got {max_samples}.")

    n_total = int(x.shape[0])
    if n_total > max_samples:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(n_total, size=max_samples, replace=False))
        x_sub = np.asarray(x[indices], dtype=np.float64)
    else:
        x_sub = np.asarray(x, dtype=np.float64)

    m_samples = int(x_sub.shape[0])
    xc = x_sub - x_sub.mean(axis=0, keepdims=True)
    # xt shape: (m_samples, D)
    xt = torch.from_numpy(xc).to(device=device, dtype=torch.float32)

    k_probe = min(32, m_samples - 1)
    nearest_list: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, m_samples, batch_size):
            end = min(start + batch_size, m_samples)
            # dists shape: (end - start, m_samples)
            dists = torch.cdist(xt[start:end], xt, p=2)
            row_idx = torch.arange(end - start, device=device)
            col_idx = torch.arange(start, end, device=device)
            dists[row_idx, col_idx] = float("inf")
            topk_dists, _ = torch.topk(dists, k=k_probe, dim=1, largest=False)
            nearest_list.append(topk_dists.cpu().numpy())

    nearest = np.concatenate(nearest_list, axis=0)
    ratios: list[float] = []
    for row in nearest:
        r1 = 0.0
        r2 = 0.0
        for d in row:
            val = float(d)
            if r1 <= 0.0:
                if val > 1e-12:
                    r1 = val
            else:
                if val > r1 * (1.0 + 1e-6):
                    r2 = val
                    break
        if r1 > 0.0 and r2 > r1:
            ratios.append(r2 / r1)

    if len(ratios) < 4:
        raise ValueError(f"Too few valid TwoNN distance ratios ({len(ratios)}) to estimate intrinsic dimension.")

    mu = np.sort(np.asarray(ratios, dtype=np.float64))
    n_valid = len(mu)
    cdf = np.arange(1, n_valid + 1, dtype=np.float64) / float(n_valid + 1)
    keep = max(2, int(0.90 * n_valid))

    lx = np.log(mu[:keep])
    ly = -np.log(1.0 - cdf[:keep])
    denom = float(np.dot(lx, lx))
    if denom <= 0.0:
        raise ValueError("Degenerate TwoNN log-ratios; denominator is zero.")
    return float(np.dot(lx, ly) / denom)


def _load_token_layer(mm: np.ndarray, layer_idx: int, dtype: Any) -> np.ndarray:
    """Load one layer (N, D) from a 3D (N, L, D) or 4D (N, L, 1, D) token memmap."""
    if mm.ndim == 3:
        return np.asarray(mm[:, layer_idx, :], dtype=dtype)
    if mm.ndim == 4:
        if mm.shape[2] != 1:
            raise ValueError(
                f"Expected single register token axis (shape[2]==1) for 4D token array, got shape {mm.shape}."
            )
        return np.asarray(mm[:, layer_idx, 0, :], dtype=dtype)
    raise ValueError(f"Expected 3D or 4D token array, got shape {mm.shape}.")


def _open_token_memmaps(features_dir: Path, rep: str, tok: str) -> tuple[np.ndarray, ...]:
    """Open 1 memmap for standard/reg tokens, or (cls, patch_mean) memmaps for cls_patch_concat."""
    if tok == CONCAT_TOKEN_TYPE:
        return (
            np.load(features_dir / f"cls_{rep}.npy", mmap_mode="r"),
            np.load(features_dir / f"patch_mean_{rep}.npy", mmap_mode="r"),
        )
    return (np.load(features_dir / f"{tok}_{rep}.npy", mmap_mode="r"),)


def _load_token_layer_from_memmaps(
    mms: tuple[np.ndarray, ...],
    layer_idx: int,
    dtype: Any,
) -> np.ndarray:
    """Load one layer (N, D) from 1 memmap or per-sample L2-normalized halves concatenated to (N, 2*D)."""
    if len(mms) == 1:
        return _load_token_layer(mms[0], layer_idx, dtype)
    if len(mms) == 2:
        # c_arr, p_arr shapes: (N, D) -> normalize each half per sample in float64 -> output shape: (N, 2*D)
        c_arr = _load_token_layer(mms[0], layer_idx, np.float64)
        p_arr = _load_token_layer(mms[1], layer_idx, np.float64)
        c_unit = c_arr / np.maximum(np.linalg.norm(c_arr, axis=-1, keepdims=True), 1e-12)
        p_unit = p_arr / np.maximum(np.linalg.norm(p_arr, axis=-1, keepdims=True), 1e-12)
        return np.concatenate([c_unit, p_unit], axis=-1).astype(dtype, copy=False)
    raise ValueError(f"Expected 1 or 2 token memmaps, got {len(mms)}.")


def _centered_layer_f64(mm: np.ndarray, layer_idx: int, device: torch.device) -> torch.Tensor:
    """Load one layer (N, D) from a memmap, center it, and return float64 tensor on device."""
    arr = _load_token_layer(mm, layer_idx, np.float64)
    arr = arr - arr.mean(axis=0, keepdims=True)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float64)


def _centered_layer_f64_from_memmaps(
    mms: tuple[np.ndarray, ...],
    layer_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Load one layer from 1 or 2 memmaps, center it, and return float64 tensor on device."""
    arr = _load_token_layer_from_memmaps(mms, layer_idx, np.float64)
    arr = arr - arr.mean(axis=0, keepdims=True)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float64)


def compute_linear_cka_matrix(
    array_path: Path | tuple[Path, Path],
    num_layers: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute exact LxL Linear CKA matrix plus adjacent and final-layer curves."""
    paths = array_path if isinstance(array_path, tuple) else (array_path,)
    mms = tuple(np.load(p, mmap_mode="r") for p in paths)
    try:
        cka_matrix = np.ones((num_layers, num_layers), dtype=np.float64)
        self_norms = np.empty(num_layers, dtype=np.float64)

        with torch.no_grad():
            for idx in range(num_layers):
                xa = _centered_layer_f64_from_memmaps(mms, idx, device)
                # gram_a shape: (D, D) or (2*D, 2*D)
                gram_a = xa.T @ xa
                self_norms[idx] = float(torch.linalg.matrix_norm(gram_a, ord="fro").item())

            for a in range(num_layers):
                xa = _centered_layer_f64_from_memmaps(mms, a, device)
                norm_a = self_norms[a]
                for b in range(a + 1, num_layers):
                    xb = _centered_layer_f64_from_memmaps(mms, b, device)
                    norm_b = self_norms[b]
                    if norm_a <= 0.0 or norm_b <= 0.0:
                        val = 0.0
                    else:
                        cross = xb.T @ xa
                        cross_sq = float(torch.sum(cross * cross).item())
                        val = cross_sq / (norm_a * norm_b)
                    cka_matrix[a, b] = val
                    cka_matrix[b, a] = val

        adjacent = np.array([cka_matrix[l, l - 1] for l in range(1, num_layers)], dtype=np.float64)
        to_final = cka_matrix[:, num_layers - 1].copy()
        return {
            "matrix": cka_matrix,
            "adjacent": adjacent,
            "to_final": to_final,
        }
    finally:
        for mm in mms:
            del mm


def compute_token_pair_cka(
    path_a: Path,
    path_b: Path,
    num_layers: int,
    device: torch.device,
) -> np.ndarray:
    """Compute exact Linear CKA between two token arrays (3D or 4D) at every layer."""
    mm_a = np.load(path_a, mmap_mode="r")
    mm_b = np.load(path_b, mmap_mode="r")
    try:
        scores = np.empty(num_layers, dtype=np.float64)
        with torch.no_grad():
            for idx in range(num_layers):
                xa = _centered_layer_f64(mm_a, idx, device)
                xb = _centered_layer_f64(mm_b, idx, device)
                norm_a = float(torch.linalg.matrix_norm(xa.T @ xa, ord="fro").item())
                norm_b = float(torch.linalg.matrix_norm(xb.T @ xb, ord="fro").item())
                if norm_a <= 0.0 or norm_b <= 0.0:
                    scores[idx] = 0.0
                else:
                    cross = xb.T @ xa
                    scores[idx] = float(torch.sum(cross * cross).item()) / (norm_a * norm_b)
        return scores
    finally:
        del mm_a
        del mm_b


def compute_cls_to_mean_patch_cka(
    cls_path: Path,
    patch_mean_path: Path,
    num_layers: int,
    device: torch.device,
) -> np.ndarray:
    """Compute exact Linear CKA between CLS and mean patch tokens at every layer."""
    return compute_token_pair_cka(cls_path, patch_mean_path, num_layers=num_layers, device=device)


def compute_mutual_knn_overlaps(
    array_path: Path | tuple[Path, Path],
    num_layers: int,
    knn_ks: list[int],
    metric_norm: str,
    batch_size: int,
    device: torch.device,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute LxL Mutual k-NN overlap matrices and adjacent/final curves for each k in knn_ks."""
    if not knn_ks:
        raise ValueError("knn_ks must be non-empty.")
    sorted_ks = sorted(set(int(k) for k in knn_ks))
    max_k = sorted_ks[-1]
    if sorted_ks[0] < 1:
        raise ValueError(f"All k values in knn_ks must be >= 1, got {sorted_ks}.")

    paths = array_path if isinstance(array_path, tuple) else (array_path,)
    mms = tuple(np.load(p, mmap_mode="r") for p in paths)
    try:
        n_samples = int(mms[0].shape[0])
        if max_k >= n_samples:
            raise ValueError(f"k-NN max_k={max_k} must be strictly less than num_samples={n_samples}.")

        # Cache top-max_k indices per layer on CPU: shape (L, N, max_k), int32
        neighbors_all = np.empty((num_layers, n_samples, max_k), dtype=np.int32)
        with torch.no_grad():
            for layer_idx in range(num_layers):
                raw_x = np.array(_load_token_layer_from_memmaps(mms, layer_idx, np.float32), copy=True)
                x_dev = torch.from_numpy(raw_x).to(device=device, dtype=torch.float32)
                normed = normalize_for_metric(x_dev, metric_norm)
                cos_vecs = F.normalize(normed, p=2, dim=-1, eps=1e-12)
                # cos_vecs_t shape: (D, N) or (2*D, N)
                cos_vecs_t = cos_vecs.T

                for start in range(0, n_samples, batch_size):
                    end = min(start + batch_size, n_samples)
                    # sims shape: (end - start, N)
                    sims = cos_vecs[start:end] @ cos_vecs_t
                    row_idx = torch.arange(end - start, device=device)
                    col_idx = torch.arange(start, end, device=device)
                    sims[row_idx, col_idx] = -float("inf")
                    _, top_idx = torch.topk(sims, k=max_k, dim=1, largest=True)
                    neighbors_all[layer_idx, start:end] = top_idx.cpu().numpy().astype(np.int32, copy=False)

        results: dict[int, dict[str, np.ndarray]] = {}
        chunk_rows = 4096
        for k in sorted_ks:
            matrix = np.ones((num_layers, num_layers), dtype=np.float64)
            nb_k = neighbors_all[:, :, :k]
            for a in range(num_layers):
                na = nb_k[a]
                for b in range(a + 1, num_layers):
                    nb = nb_k[b]
                    matched = 0
                    for start in range(0, n_samples, chunk_rows):
                        end = min(start + chunk_rows, n_samples)
                        # eq shape: (chunk, k, k)
                        eq = na[start:end, :, None] == nb[start:end, None, :]
                        matched += int(np.count_nonzero(eq.any(axis=-1)))
                    overlap = float(matched) / float(n_samples * k)
                    matrix[a, b] = overlap
                    matrix[b, a] = overlap

            adjacent = np.array([matrix[l, l - 1] for l in range(1, num_layers)], dtype=np.float64)
            to_final = matrix[:, num_layers - 1].copy()
            results[k] = {
                "matrix": matrix,
                "adjacent": adjacent,
                "to_final": to_final,
            }
        return results
    finally:
        for mm in mms:
            del mm


def compute_cls_patch_cosine_stats(
    cos_path: Path,
    num_layers: int,
    grid_size: int,
) -> dict[str, np.ndarray]:
    """Compute per-layer CLS-vs-patch cosine similarity distributions and spatial maps."""
    mm = np.load(cos_path, mmap_mode="r")
    try:
        # mm shape: (N, L, P)
        n_q = len(COS_QUANTILE_LEVELS)
        means = np.empty(num_layers, dtype=np.float64)
        stds = np.empty(num_layers, dtype=np.float64)
        quantiles = np.empty((num_layers, n_q), dtype=np.float64)
        spatial_mean = np.empty((num_layers, grid_size, grid_size), dtype=np.float64)

        for layer_idx in range(num_layers):
            vals = np.asarray(mm[:, layer_idx, :], dtype=np.float64)
            flat = vals.ravel()
            means[layer_idx] = float(flat.mean())
            stds[layer_idx] = float(flat.std())
            quantiles[layer_idx] = np.quantile(flat, COS_QUANTILE_LEVELS)
            spatial_mean[layer_idx] = vals.mean(axis=0).reshape(grid_size, grid_size)

        return {
            "mean": means,
            "std": stds,
            "quantiles": quantiles,
            "spatial_mean": spatial_mean,
        }
    finally:
        del mm


def compute_attention_stats(
    attn_path: Path,
    num_layers: int,
    num_heads: int,
    num_patches: int,
    grid_size: int,
    chunk_size: int,
) -> dict[str, np.ndarray]:
    """Stream cls_to_patch_attn.npy to compute averaged heatmaps and re-normalized patch entropy."""
    mm = np.load(attn_path, mmap_mode="r")
    try:
        # mm shape: (N, L, H, P)
        n_samples = int(mm.shape[0])
        attn_sum_lhp = np.zeros((num_layers, num_heads, num_patches), dtype=np.float64)
        ent_sum_lh = np.zeros((num_layers, num_heads), dtype=np.float64)
        ent_sq_sum_lh = np.zeros((num_layers, num_heads), dtype=np.float64)
        ent_sum_l = np.zeros(num_layers, dtype=np.float64)
        ent_sq_sum_l = np.zeros(num_layers, dtype=np.float64)

        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            # chunk shape: (B, L, H, P)
            chunk = np.asarray(mm[start:end], dtype=np.float64)
            attn_sum_lhp += chunk.sum(axis=0)

            row_sums = chunk.sum(axis=-1, keepdims=True)
            p_norm = chunk / np.maximum(row_sums, 1e-12)
            # ent shape: (B, L, H)
            ent = -np.sum(np.where(p_norm > 0.0, p_norm * np.log(np.maximum(p_norm, 1e-30)), 0.0), axis=-1)

            ent_sum_lh += ent.sum(axis=0)
            ent_sq_sum_lh += np.square(ent).sum(axis=0)
            ent_sum_l += ent.sum(axis=(0, 2))
            ent_sq_sum_l += np.square(ent).sum(axis=(0, 2))

        attn_mean_lhp = attn_sum_lhp / float(n_samples)
        attn_mean_per_layer_head = attn_mean_lhp.reshape(num_layers, num_heads, grid_size, grid_size)
        attn_mean_per_layer = attn_mean_per_layer_head.mean(axis=1)

        ent_mean_lh = ent_sum_lh / float(n_samples)
        ent_var_lh = np.maximum(ent_sq_sum_lh / float(n_samples) - np.square(ent_mean_lh), 0.0)
        ent_std_lh = np.sqrt(ent_var_lh)

        denom_lh = float(n_samples * num_heads)
        ent_mean_l = ent_sum_l / denom_lh
        ent_var_l = np.maximum(ent_sq_sum_l / denom_lh - np.square(ent_mean_l), 0.0)
        ent_std_l = np.sqrt(ent_var_l)
        ent_norm_mean_l = ent_mean_l / np.log(float(num_patches))

        return {
            "attn_mean_per_layer": attn_mean_per_layer,
            "attn_mean_per_layer_head": attn_mean_per_layer_head,
            "entropy_mean_l": ent_mean_l,
            "entropy_std_l": ent_std_l,
            "entropy_norm_mean_l": ent_norm_mean_l,
            "entropy_mean_lh": ent_mean_lh,
            "entropy_std_lh": ent_std_lh,
        }
    finally:
        del mm


def compute_cls_reg_cosine_stats(
    cls_path: Path,
    reg_path: Path,
    num_layers: int,
) -> dict[str, np.ndarray]:
    """Compute per-layer CLS-vs-REG cosine similarity summary statistics (mean, std, quantiles)."""
    cls_mm = np.load(cls_path, mmap_mode="r")
    reg_mm = np.load(reg_path, mmap_mode="r")
    try:
        n_q = len(COS_QUANTILE_LEVELS)
        means = np.empty(num_layers, dtype=np.float64)
        stds = np.empty(num_layers, dtype=np.float64)
        quantiles = np.empty((num_layers, n_q), dtype=np.float64)

        for layer_idx in range(num_layers):
            # c_mat, r_mat shapes: (N, D)
            c_mat = _load_token_layer(cls_mm, layer_idx, np.float64)
            r_mat = _load_token_layer(reg_mm, layer_idx, np.float64)
            c_unit = c_mat / np.maximum(np.linalg.norm(c_mat, axis=-1, keepdims=True), 1e-12)
            r_unit = r_mat / np.maximum(np.linalg.norm(r_mat, axis=-1, keepdims=True), 1e-12)
            # cos_vals shape: (N,)
            cos_vals = np.sum(c_unit * r_unit, axis=-1)
            means[layer_idx] = float(cos_vals.mean())
            stds[layer_idx] = float(cos_vals.std())
            quantiles[layer_idx] = np.quantile(cos_vals, COS_QUANTILE_LEVELS)

        return {
            "mean": means,
            "std": stds,
            "quantiles": quantiles,
        }
    finally:
        del cls_mm
        del reg_mm


def compute_cls_reg_attention_stats(
    attn_reg_path: Path,
    num_layers: int,
    num_heads: int,
    chunk_size: int,
) -> dict[str, np.ndarray]:
    """Stream cls_to_reg_attn.npy (N, L, H, 1) to compute mean/std CLS->REG attention per layer and head."""
    mm = np.load(attn_reg_path, mmap_mode="r")
    try:
        # mm shape: (N, L, H, 1)
        if mm.ndim != 4 or mm.shape[1] != num_layers or mm.shape[2] != num_heads or mm.shape[3] != 1:
            raise ValueError(
                f"Expected shape (N, {num_layers}, {num_heads}, 1) in '{attn_reg_path}', got {mm.shape}."
            )
        n_samples = int(mm.shape[0])
        sum_lh = np.zeros((num_layers, num_heads), dtype=np.float64)
        sq_sum_lh = np.zeros((num_layers, num_heads), dtype=np.float64)
        sum_l = np.zeros(num_layers, dtype=np.float64)
        sq_sum_l = np.zeros(num_layers, dtype=np.float64)

        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            # chunk shape: (B, L, H)
            chunk = np.asarray(mm[start:end, :, :, 0], dtype=np.float64)
            sum_lh += chunk.sum(axis=0)
            sq_sum_lh += np.square(chunk).sum(axis=0)
            sum_l += chunk.sum(axis=(0, 2))
            sq_sum_l += np.square(chunk).sum(axis=(0, 2))

        mean_lh = sum_lh / float(n_samples)
        std_lh = np.sqrt(np.maximum(sq_sum_lh / float(n_samples) - np.square(mean_lh), 0.0))

        denom_lh = float(n_samples * num_heads)
        mean_l = sum_l / denom_lh
        std_l = np.sqrt(np.maximum(sq_sum_l / denom_lh - np.square(mean_l), 0.0))
        max_head_l = mean_lh.max(axis=1)

        return {
            "mean_l": mean_l,
            "std_l": std_l,
            "max_head_l": max_head_l,
            "mean_lh": mean_lh,
            "std_lh": std_lh,
        }
    finally:
        del mm


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------


def _draw_candle_series(
    ax: plt.Axes,
    layers: np.ndarray,
    quantiles: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    means: np.ndarray,
    color: str,
) -> None:
    """Draw candle plots (min-max wick, 25th-75th IQR body, median bar, mean dot) per layer."""
    # quantiles columns: 0->1%, 1->5%, 2->25%, 3->50%, 4->75%, 5->95%, 6->99%
    q25 = quantiles[:, 2]
    q50 = quantiles[:, 3]
    q75 = quantiles[:, 4]

    ax.vlines(layers, mins, maxs, colors=color, linewidth=1.3, alpha=0.85, label="Min–Max")
    heights = np.maximum(q75 - q25, 1e-8)
    ax.bar(
        layers,
        heights,
        bottom=q25,
        width=0.52,
        color=color,
        alpha=0.35,
        edgecolor=color,
        linewidth=1.1,
        label="25th–75th pct (IQR)",
    )
    ax.hlines(q50, layers - 0.26, layers + 0.26, colors="#111111", linewidth=1.8, label="Median")
    ax.scatter(layers, means, color="#d62728", s=16, zorder=4, label="Mean")


def _plot_token_norms_candle(
    out_path: Path,
    norm_results: dict[str, dict[str, np.ndarray]],
    representations: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    n_rows = len(representations)
    has_concat = all(f"{CONCAT_TOKEN_TYPE}_quantiles" in norm_results[rep] for rep in representations)
    has_reg = all("reg_quantiles" in norm_results[rep] for rep in representations)
    n_cols = 2 + int(has_concat) + int(has_reg)
    layers = np.arange(1, num_layers + 1)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.3 * n_cols, 3.6 * n_rows), squeeze=False, sharex=True)

    for row_idx, rep in enumerate(representations):
        stats = norm_results[rep]
        color = REP_COLORS[rep]

        ax_cls = axes[row_idx, 0]
        _draw_candle_series(
            ax_cls,
            layers,
            stats["cls_quantiles"],
            stats["cls_min"],
            stats["cls_max"],
            stats["cls_mean"],
            color,
        )
        ax_cls.set_title(f"{REP_LABELS[rep]} — CLS Token Norms")
        ax_cls.set_ylabel("L2 Norm (raw)")
        ax_cls.grid(alpha=0.25)

        ax_patch = axes[row_idx, 1]
        _draw_candle_series(
            ax_patch,
            layers,
            stats["patch_quantiles"],
            stats["patch_min"],
            stats["patch_max"],
            stats["patch_mean"],
            color,
        )
        ax_patch.plot(
            layers,
            stats["patch_img_max_mean"],
            color="#6a3d9a",
            linestyle="-",
            marker="^",
            markersize=4.2,
            linewidth=1.7,
            zorder=5,
            label="Mean of per-image max",
        )
        ax_patch.set_title(f"{REP_LABELS[rep]} — Patch Token Norms (all patches)")
        ax_patch.set_ylabel("L2 Norm (raw)")
        ax_patch.grid(alpha=0.25)

        col_idx = 2
        if has_concat:
            ax_concat = axes[row_idx, col_idx]
            _draw_candle_series(
                ax_concat,
                layers,
                stats[f"{CONCAT_TOKEN_TYPE}_quantiles"],
                stats[f"{CONCAT_TOKEN_TYPE}_min"],
                stats[f"{CONCAT_TOKEN_TYPE}_max"],
                stats[f"{CONCAT_TOKEN_TYPE}_mean"],
                color,
            )
            ax_concat.set_title(f"{REP_LABELS[rep]} — CLS + Mean Patch Norms")
            ax_concat.set_ylabel("L2 Norm (raw)")
            ax_concat.grid(alpha=0.25)
            if row_idx == 0:
                ax_concat.legend(loc="upper left", fontsize=8)
            col_idx += 1

        if has_reg:
            ax_reg = axes[row_idx, col_idx]
            _draw_candle_series(
                ax_reg,
                layers,
                stats["reg_quantiles"],
                stats["reg_min"],
                stats["reg_max"],
                stats["reg_mean"],
                color,
            )
            ax_reg.set_title(f"{REP_LABELS[rep]} — REG Token Norms")
            ax_reg.set_ylabel("L2 Norm (raw)")
            ax_reg.grid(alpha=0.25)
            if row_idx == 0:
                ax_reg.legend(loc="upper left", fontsize=8)

        if row_idx == 0:
            ax_cls.legend(loc="upper left", fontsize=8)
            ax_patch.legend(loc="upper left", fontsize=8)

    for col in range(n_cols):
        axes[-1, col].set_xlabel("Layer")
        axes[-1, col].set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Token L2 Norms Before Normalization", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_spectral_entropy_and_erank(
    out_path: Path,
    geom: dict[str, dict[str, dict[str, np.ndarray]]],
    representations: list[str],
    token_types: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    n_cols = len(token_types)
    fig, axes = plt.subplots(2, n_cols, figsize=(6.5 * n_cols, 8.0), squeeze=False, sharex=True)

    for col_idx, tok in enumerate(token_types):
        for rep in representations:
            data = geom[rep][tok]
            axes[0, col_idx].plot(
                layers,
                data["spectral_entropy"],
                marker="o",
                markersize=3.5,
                color=REP_COLORS[rep],
                label=REP_LABELS[rep],
            )
            axes[1, col_idx].plot(
                layers,
                data["effective_rank"],
                marker="o",
                markersize=3.5,
                color=REP_COLORS[rep],
                label=REP_LABELS[rep],
            )

        axes[0, col_idx].set_title(f"{TOKEN_LABELS[tok]} — Spectral Entropy")
        axes[0, col_idx].set_ylabel("Spectral Entropy (nats)")
        axes[0, col_idx].grid(alpha=0.25)
        axes[0, col_idx].legend(fontsize=8)

        axes[1, col_idx].set_title(f"{TOKEN_LABELS[tok]} — Effective Rank (Roy–Vetterli)")
        axes[1, col_idx].set_ylabel("Effective Rank")
        axes[1, col_idx].set_xlabel("Layer")
        axes[1, col_idx].set_xticks(layers if num_layers <= 16 else layers[::2])
        axes[1, col_idx].grid(alpha=0.25)
        axes[1, col_idx].legend(fontsize=8)

    fig.suptitle(f"{title_prefix}: Spectral Entropy & Effective Rank", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_covariance_spectrum_and_powerlaw(
    out_path: Path,
    geom: dict[str, dict[str, dict[str, np.ndarray]]],
    representations: list[str],
    token_types: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    n_rows = len(representations)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12.5, 3.6 * n_rows), squeeze=False)

    for row_idx, rep in enumerate(representations):
        ax_alpha = axes[row_idx, 0]
        ax_r2 = axes[row_idx, 1]
        for tok in token_types:
            ls = TOKEN_LINESTYLES[tok]
            mk = TOKEN_MARKERS[tok]
            tok_color = TOKEN_COLORS[tok]
            ax_alpha.plot(
                layers,
                geom[rep][tok]["powerlaw_alpha"],
                color=tok_color,
                linestyle=ls,
                marker=mk,
                markersize=3.5,
                label=f"{TOKEN_LABELS[tok]} α̂",
            )
            ax_r2.plot(
                layers,
                geom[rep][tok]["powerlaw_r2"],
                color=tok_color,
                linestyle=ls,
                marker=mk,
                markersize=3.0,
                label=f"{TOKEN_LABELS[tok]} R²",
            )
        ax_alpha.set_title(f"{REP_LABELS[rep]} — Power-Law Exponent α̂")
        ax_alpha.set_xlabel("Layer")
        ax_alpha.set_ylabel("Decay Exponent α̂ (λ_k ~ k^-α)")
        ax_alpha.set_xticks(layers if num_layers <= 16 else layers[::2])
        ax_alpha.grid(alpha=0.25)
        ax_alpha.legend(fontsize=8)

        ax_r2.set_title(f"{REP_LABELS[rep]} — Log-Log Fit R²")
        ax_r2.set_xlabel("Layer")
        ax_r2.set_ylabel("Linear Regression R²")
        ax_r2.set_ylim(0.0, 1.03)
        ax_r2.set_xticks(layers if num_layers <= 16 else layers[::2])
        ax_r2.grid(alpha=0.25)
        ax_r2.legend(fontsize=8)

    fig.suptitle(f"{title_prefix}: Covariance Power-Law Decay Exponent α̂ & Fit R²", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_geometry_pr_id_anisotropy(
    out_path: Path,
    geom: dict[str, dict[str, dict[str, np.ndarray]]],
    representations: list[str],
    token_types: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    n_cols = len(token_types)
    metrics_info = (
        ("participation_ratio", "Participation Ratio"),
        ("intrinsic_dim", "Intrinsic Dimension (TwoNN)"),
        ("anisotropy", "Anisotropy (Mean Cosine Sim)"),
    )
    fig, axes = plt.subplots(3, n_cols, figsize=(6.5 * n_cols, 11.0), squeeze=False, sharex=True)

    for row_idx, (metric_key, metric_label) in enumerate(metrics_info):
        for col_idx, tok in enumerate(token_types):
            ax = axes[row_idx, col_idx]
            for rep in representations:
                ax.plot(
                    layers,
                    geom[rep][tok][metric_key],
                    marker="o",
                    markersize=3.5,
                    color=REP_COLORS[rep],
                    label=REP_LABELS[rep],
                )
            ax.set_title(f"{TOKEN_LABELS[tok]} — {metric_label}")
            ax.set_ylabel(metric_label)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if row_idx == 2:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Participation Ratio, Intrinsic Dimension & Anisotropy", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_similarity_grid(
    out_path: Path,
    sim_results: dict[str, dict[str, dict[str, np.ndarray]]],
    representations: list[str],
    token_types: list[str],
    num_layers: int,
    metric_title: str,
    ylabel: str,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    adj_layers = np.arange(2, num_layers + 1)
    n_rows = len(representations)
    n_cols = len(token_types) + 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.0 * n_cols, 4.0 * n_rows), squeeze=False)

    for row_idx, rep in enumerate(representations):
        for col_idx, tok in enumerate(token_types):
            ax = axes[row_idx, col_idx]
            mat = sim_results[rep][tok]["matrix"]
            im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="magma", origin="lower")
            ax.set_title(f"{REP_LABELS[rep]} — {TOKEN_LABELS[tok]}")
            ax.set_xlabel("Layer")
            ax.set_ylabel("Layer")
            tick_idx = np.arange(0, num_layers, max(1, num_layers // 6))
            ax.set_xticks(tick_idx)
            ax.set_xticklabels([str(i + 1) for i in tick_idx])
            ax.set_yticks(tick_idx)
            ax.set_yticklabels([str(i + 1) for i in tick_idx])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax_adj = axes[row_idx, -2]
        ax_final = axes[row_idx, -1]
        for tok in token_types:
            ls = TOKEN_LINESTYLES[tok]
            mk = TOKEN_MARKERS[tok]
            tok_color = TOKEN_COLORS[tok]
            data = sim_results[rep][tok]
            ax_adj.plot(
                adj_layers,
                data["adjacent"],
                color=tok_color,
                linestyle=ls,
                marker=mk,
                markersize=3.5,
                label=f"{TOKEN_LABELS[tok]} (l, l-1)",
            )
            ax_final.plot(
                layers,
                data["to_final"],
                color=tok_color,
                linestyle=ls,
                marker=mk,
                markersize=3.0,
                label=f"{TOKEN_LABELS[tok]} (l, {num_layers})",
            )

        ax_adj.set_title(f"{REP_LABELS[rep]} — Adjacent Transitions (l, l-1)")
        ax_adj.set_xlabel("Layer l")
        ax_adj.set_ylabel(ylabel)
        ax_adj.set_ylim(-0.02, 1.04)
        ax_adj.set_xticks(layers if num_layers <= 16 else layers[::2])
        ax_adj.grid(alpha=0.25)
        ax_adj.legend(fontsize=8)

        ax_final.set_title(f"{REP_LABELS[rep]} — Final-Layer Similarity (l, {num_layers})")
        ax_final.set_xlabel("Layer l")
        ax_final.set_ylabel(ylabel)
        ax_final.set_ylim(-0.02, 1.04)
        ax_final.set_xticks(layers if num_layers <= 16 else layers[::2])
        ax_final.grid(alpha=0.25)
        ax_final.legend(fontsize=8)

    fig.suptitle(f"{title_prefix}: {metric_title}", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_cls_to_mean_patch_cka(
    out_path: Path,
    cls_patch_cka: dict[str, np.ndarray],
    representations: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for rep in representations:
        ax.plot(
            layers,
            cls_patch_cka[rep],
            marker="o",
            markersize=4.5,
            color=REP_COLORS[rep],
            label=REP_LABELS[rep],
        )
    ax.set_title(f"{title_prefix}: Linear CKA Between CLS and Mean Patch Tokens")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Linear CKA(CLS_l, MeanPatch_l)")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks(layers if num_layers <= 16 else layers[::2])
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_cls_to_reg_cka(
    out_path: Path,
    cls_reg_cka: dict[str, np.ndarray],
    representations: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for rep in representations:
        ax.plot(
            layers,
            cls_reg_cka[rep],
            marker="o",
            markersize=4.5,
            color=REP_COLORS[rep],
            label=REP_LABELS[rep],
        )
    ax.set_title(f"{title_prefix}: Linear CKA Between CLS and REG Tokens")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Linear CKA(CLS_l, REG_l)")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks(layers if num_layers <= 16 else layers[::2])
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_cls_reg_cosine_curves(
    out_path: Path,
    cls_reg_cos_results: dict[str, dict[str, np.ndarray]],
    representations: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharex=True)

    for rep in representations:
        stats = cls_reg_cos_results[rep]
        color = REP_COLORS[rep]
        mean = stats["mean"]
        std = stats["std"]
        q = stats["quantiles"]  # 5, 25, 50, 75, 95
        axes[0].plot(layers, mean, marker="o", markersize=3.5, color=color, label=REP_LABELS[rep])
        axes[0].fill_between(layers, mean - std, mean + std, color=color, alpha=0.18)

        axes[1].plot(layers, q[:, 2], marker="o", markersize=3.5, color=color, label=f"{REP_LABELS[rep]} (median)")
        axes[1].fill_between(layers, q[:, 1], q[:, 3], color=color, alpha=0.22)

    axes[0].set_title("Mean ± Std (all samples)")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Cosine Similarity")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Median & IQR (25th–75th pct)")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Cosine Similarity")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Cosine Similarity Between CLS and REG Tokens", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_cls_patch_cosine_curves(
    out_path: Path,
    cos_results: dict[str, dict[str, np.ndarray]],
    representations: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharex=True)

    for rep in representations:
        stats = cos_results[rep]
        color = REP_COLORS[rep]
        mean = stats["mean"]
        std = stats["std"]
        q = stats["quantiles"]  # 5, 25, 50, 75, 95
        axes[0].plot(layers, mean, marker="o", markersize=3.5, color=color, label=REP_LABELS[rep])
        axes[0].fill_between(layers, mean - std, mean + std, color=color, alpha=0.18)

        axes[1].plot(layers, q[:, 2], marker="o", markersize=3.5, color=color, label=f"{REP_LABELS[rep]} (median)")
        axes[1].fill_between(layers, q[:, 1], q[:, 3], color=color, alpha=0.22)

    axes[0].set_title("Mean ± Std (all samples & patches)")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Cosine Similarity")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Median & IQR (25th–75th pct)")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Cosine Similarity")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Cosine Similarity Between CLS and Patch Tokens", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_spatial_layer_grid(
    out_path: Path,
    spatial_maps: np.ndarray,
    title: str,
    cmap: str,
    cbar_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
    per_layer_scale: bool = False,
) -> None:
    """Plot a grid of per-layer (√P x √P) spatial heatmaps."""
    # spatial_maps shape: (L, G, G)
    num_layers = int(spatial_maps.shape[0])
    ncols = min(6, num_layers)
    nrows = math.ceil(num_layers / ncols)
    if per_layer_scale:
        lo, hi = 0.0, 1.0
    else:
        lo = float(spatial_maps.min()) if vmin is None else vmin
        hi = float(spatial_maps.max()) if vmax is None else vmax

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols + 0.8, 2.3 * nrows + 0.6), squeeze=False)
    last_im = None
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx < num_layers:
            layer_map = spatial_maps[idx]
            if per_layer_scale:
                l_min = float(layer_map.min())
                l_max = float(layer_map.max())
                if l_max > l_min:
                    disp_map = (layer_map - l_min) / (l_max - l_min)
                else:
                    disp_map = np.zeros_like(layer_map, dtype=np.float64)
                fmt = ".2f" if l_max < 10.0 else (".1f" if l_max < 100.0 else ".0f")
                range_str = f"[{l_min:{fmt}}\u2013{l_max:{fmt}}]"
                last_im = ax.imshow(disp_map, cmap=cmap, vmin=lo, vmax=hi)
                ax.set_title(f"L{idx + 1} {range_str}", fontsize=8.5)
            else:
                last_im = ax.imshow(layer_map, cmap=cmap, vmin=lo, vmax=hi)
                ax.set_title(f"Layer {idx + 1}", fontsize=9)
        ax.axis("off")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, label=cbar_label)

    fig.suptitle(title, fontsize=13, y=0.995)
    fig.subplots_adjust(top=0.92, right=0.88, hspace=0.25, wspace=0.12)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_attention_layer_head_grid(
    out_path: Path,
    attn_lh: np.ndarray,
    title: str,
) -> None:
    """Plot full L x H grid of (√P x √P) CLS->patch attention heatmaps averaged over samples."""
    # attn_lh shape: (L, H, G, G)
    num_layers, num_heads, _, _ = attn_lh.shape
    vmax = float(np.quantile(attn_lh, 0.995))
    if vmax <= 0.0:
        vmax = float(attn_lh.max())

    fig, axes = plt.subplots(
        num_layers,
        num_heads,
        figsize=(max(6.0, 1.15 * num_heads), max(4.0, 1.05 * num_layers)),
        squeeze=False,
    )
    last_im = None
    for l_idx in range(num_layers):
        for h_idx in range(num_heads):
            ax = axes[l_idx, h_idx]
            last_im = ax.imshow(attn_lh[l_idx, h_idx], cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if l_idx == 0:
                ax.set_title(f"H{h_idx + 1}", fontsize=8)
            if h_idx == 0:
                ax.set_ylabel(f"L{l_idx + 1}", fontsize=8, rotation=0, labelpad=14, va="center")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01, label="Mean CLS→Patch Attention")

    fig.suptitle(title, fontsize=13, y=0.995)
    fig.subplots_adjust(top=0.95, right=0.91, hspace=0.08, wspace=0.08)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_attention_entropy(
    out_path: Path,
    attn_stats: dict[str, np.ndarray],
    num_layers: int,
    num_heads: int,
    num_patches: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    max_ent = math.log(float(num_patches))
    ent_mean_l = attn_stats["entropy_mean_l"]
    ent_std_l = attn_stats["entropy_std_l"]
    ent_mean_lh = attn_stats["entropy_mean_lh"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax_line, ax_heat = axes

    ax_line.plot(layers, ent_mean_l, marker="o", color="#1f77b4", label="Mean across samples & heads")
    ax_line.fill_between(layers, ent_mean_l - ent_std_l, ent_mean_l + ent_std_l, color="#1f77b4", alpha=0.2)
    ax_line.axhline(max_ent, color="#555555", linestyle="--", linewidth=1.0, label=f"Uniform max ln({num_patches})={max_ent:.2f}")
    ax_line.set_title("Layer-wise CLS→Patch Attention Entropy (re-normalized)")
    ax_line.set_xlabel("Layer")
    ax_line.set_ylabel("Entropy (nats)")
    ax_line.set_xticks(layers if num_layers <= 16 else layers[::2])
    ax_line.grid(alpha=0.25)
    ax_line.legend(fontsize=8)

    im = ax_heat.imshow(ent_mean_lh.T, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=max_ent)
    ax_heat.set_title("Per-(Layer, Head) Mean Attention Entropy")
    ax_heat.set_xlabel("Layer")
    ax_heat.set_ylabel("Head")
    ax_heat.set_xticks(np.arange(0, num_layers, max(1, num_layers // 8)))
    ax_heat.set_xticklabels([str(i + 1) for i in np.arange(0, num_layers, max(1, num_layers // 8))])
    ax_heat.set_yticks(np.arange(num_heads))
    ax_heat.set_yticklabels([str(h + 1) for h in range(num_heads)], fontsize=8)
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label="Entropy (nats)")

    fig.suptitle(f"{title_prefix}: CLS→Patch Attention Entropy", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_cls_reg_attention(
    out_path: Path,
    attn_reg_stats: dict[str, np.ndarray],
    num_layers: int,
    num_heads: int,
    title_prefix: str,
) -> None:
    layers = np.arange(1, num_layers + 1)
    mean_l = attn_reg_stats["mean_l"]
    std_l = attn_reg_stats["std_l"]
    max_head_l = attn_reg_stats["max_head_l"]
    mean_lh = attn_reg_stats["mean_lh"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax_line, ax_heat = axes

    ax_line.plot(layers, mean_l, marker="o", color="#6a3d9a", label="Mean across samples & heads")
    ax_line.fill_between(
        layers,
        np.clip(mean_l - std_l, 0.0, 1.0),
        np.clip(mean_l + std_l, 0.0, 1.0),
        color="#6a3d9a",
        alpha=0.2,
    )
    ax_line.plot(
        layers,
        max_head_l,
        marker="^",
        markersize=3.8,
        linestyle="--",
        color="#d62728",
        label="Max head mean",
    )
    ax_line.set_title("Layer-wise CLS→REG Attention Probability")
    ax_line.set_xlabel("Layer")
    ax_line.set_ylabel("CLS→REG Attention Probability")
    ax_line.set_ylim(-0.02, 1.04)
    ax_line.set_xticks(layers if num_layers <= 16 else layers[::2])
    ax_line.grid(alpha=0.25)
    ax_line.legend(fontsize=8)

    vmax = max(float(mean_lh.max()), 1e-6)
    im = ax_heat.imshow(mean_lh.T, aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=vmax)
    ax_heat.set_title("Per-(Layer, Head) Mean CLS→REG Attention")
    ax_heat.set_xlabel("Layer")
    ax_heat.set_ylabel("Head")
    tick_idx = np.arange(0, num_layers, max(1, num_layers // 8))
    ax_heat.set_xticks(tick_idx)
    ax_heat.set_xticklabels([str(i + 1) for i in tick_idx])
    ax_heat.set_yticks(np.arange(num_heads))
    ax_heat.set_yticklabels([str(h + 1) for h in range(num_heads)], fontsize=8)
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label="Attention Probability")

    fig.suptitle(f"{title_prefix}: CLS→REG Attention", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _render_all_plots(
    plots_dir: Path,
    norm_results: dict[str, dict[str, np.ndarray]],
    geom_results: dict[str, dict[str, dict[str, np.ndarray]]],
    cka_results: dict[str, dict[str, dict[str, np.ndarray]]],
    knn_results_by_k: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]],
    cls_patch_cka_results: dict[str, np.ndarray],
    cos_results: dict[str, dict[str, np.ndarray]],
    attn_stats: dict[str, np.ndarray],
    reps: list[str],
    toks: list[str],
    ks: list[int],
    metric_norm: str,
    num_layers: int,
    num_heads: int,
    num_patches: int,
    title_prefix: str,
    norm_sample_idx: int = DEFAULT_NORM_SAMPLE_IDX,
    cls_reg_cka_results: dict[str, np.ndarray] | None = None,
    cls_reg_cos_results: dict[str, dict[str, np.ndarray]] | None = None,
    attn_reg_stats: dict[str, np.ndarray] | None = None,
) -> None:
    """Render all analysis figures into plots_dir."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_token_norms_candle(
        plots_dir / "01_token_norms_candle.png",
        norm_results,
        reps,
        num_layers,
        title_prefix,
    )
    for rep in reps:
        _plot_spatial_layer_grid(
            plots_dir / f"01b_patch_norm_heatmaps_mean_{rep}.png",
            norm_results[rep]["patch_spatial_mean"],
            title=f"{title_prefix}: {REP_LABELS[rep]} \u2014 Mean Patch Token L2 Norm per Layer (per-layer scale)",
            cmap="inferno",
            cbar_label="Relative Patch L2 Norm (per-layer min\u2013max)",
            per_layer_scale=True,
        )
        _plot_spatial_layer_grid(
            plots_dir / f"01c_patch_norm_heatmaps_sample{norm_sample_idx}_{rep}.png",
            norm_results[rep]["patch_spatial_sample"],
            title=(
                f"{title_prefix}: {REP_LABELS[rep]} \u2014 Patch Token L2 Norm per Layer "
                f"(Sample {norm_sample_idx}, per-layer scale)"
            ),
            cmap="inferno",
            cbar_label="Relative Patch L2 Norm (per-layer min\u2013max)",
            per_layer_scale=True,
        )
    _plot_spectral_entropy_and_erank(
        plots_dir / "02_spectral_entropy_effective_rank.png",
        geom_results,
        reps,
        toks,
        num_layers,
        title_prefix,
    )
    _plot_covariance_spectrum_and_powerlaw(
        plots_dir / "03_covariance_spectrum_powerlaw.png",
        geom_results,
        reps,
        toks,
        num_layers,
        title_prefix,
    )
    _plot_geometry_pr_id_anisotropy(
        plots_dir / "04_geometry_pr_id_anisotropy.png",
        geom_results,
        reps,
        toks,
        num_layers,
        title_prefix,
    )
    _plot_similarity_grid(
        plots_dir / "05_linear_cka.png",
        cka_results,
        reps,
        toks,
        num_layers,
        metric_title="Linear CKA Structural Similarity",
        ylabel="Linear CKA",
        title_prefix=title_prefix,
    )
    for k in ks:
        _plot_similarity_grid(
            plots_dir / f"06_mutual_knn_overlap_k{k}.png",
            knn_results_by_k[k],
            reps,
            toks,
            num_layers,
            metric_title=f"Mutual {k}-NN Overlap ({metric_norm} norm)",
            ylabel=f"Mutual {k}-NN Overlap",
            title_prefix=title_prefix,
        )
    _plot_cls_to_mean_patch_cka(
        plots_dir / "07_cls_to_mean_patch_cka.png",
        cls_patch_cka_results,
        reps,
        num_layers,
        title_prefix,
    )
    if cls_reg_cka_results is not None:
        _plot_cls_to_reg_cka(
            plots_dir / "07b_cls_to_reg_cka.png",
            cls_reg_cka_results,
            reps,
            num_layers,
            title_prefix,
        )
    _plot_cls_patch_cosine_curves(
        plots_dir / "08a_cls_patch_cosine_curves.png",
        cos_results,
        reps,
        num_layers,
        title_prefix,
    )
    for rep in reps:
        _plot_spatial_layer_grid(
            plots_dir / f"08b_cls_patch_cosine_heatmaps_{rep}.png",
            cos_results[rep]["spatial_mean"],
            title=f"{title_prefix}: {REP_LABELS[rep]} — Mean CLS-vs-Patch Cosine Similarity",
            cmap="coolwarm",
            cbar_label="Cosine Similarity",
        )
    if cls_reg_cos_results is not None:
        _plot_cls_reg_cosine_curves(
            plots_dir / "08c_cls_reg_cosine_curves.png",
            cls_reg_cos_results,
            reps,
            num_layers,
            title_prefix,
        )
    _plot_spatial_layer_grid(
        plots_dir / "09a_cls_patch_attention_per_layer.png",
        attn_stats["attn_mean_per_layer"],
        title=f"{title_prefix}: CLS→Patch Attention per Layer (mean over samples & heads)",
        cmap="inferno",
        cbar_label="Attention Probability",
        vmin=0.0,
    )
    _plot_attention_layer_head_grid(
        plots_dir / "09b_cls_patch_attention_per_layer_head.png",
        attn_stats["attn_mean_per_layer_head"],
        title=f"{title_prefix}: CLS→Patch Attention per Layer × Head (mean over samples)",
    )
    if attn_reg_stats is not None:
        _plot_cls_reg_attention(
            plots_dir / "09c_cls_reg_attention.png",
            attn_reg_stats,
            num_layers,
            num_heads,
            title_prefix,
        )
    _plot_attention_entropy(
        plots_dir / "10_attention_entropy.png",
        attn_stats,
        num_layers,
        num_heads,
        num_patches,
        title_prefix,
    )


def replot_from_run(
    run_dir: Path,
    refit_powerlaw: bool = False,
    spectrum_fit_min_rank: int = DEFAULT_SPECTRUM_FIT_MIN_RANK,
    spectrum_fit_max_rank: int | None = DEFAULT_SPECTRUM_FIT_MAX_RANK,
    spectrum_rel_tol: float = DEFAULT_SPECTRUM_REL_TOL,
    norm_sample_idx: int | None = None,
) -> Path:
    """Regenerate all plots from saved metrics.npz and summary.json, optionally refitting power-law or backfilling norm heatmaps."""
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.npz"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json in '{run_dir}'.")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.npz in '{run_dir}'.")

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    dataset_name = str(summary["dataset_name"])
    model_name = str(summary["model_name"])
    num_samples = int(summary["num_samples"])
    num_layers = int(summary["num_layers"])
    num_heads = int(summary["num_heads"])
    num_patches = int(summary["num_patches"])
    grid_size = math.isqrt(num_patches)
    if grid_size * grid_size != num_patches:
        raise ValueError(f"Expected square num_patches in '{summary_path}', got {num_patches}.")
    reps = [str(r) for r in summary["representations"]]
    toks = [str(t) for t in summary["token_types"]]
    metric_norm = str(summary["metric_norm"])
    ks = [int(k) for k in summary["knn_ks"]]

    saved_sample_idx = int(summary["norm_sample_idx"]) if "norm_sample_idx" in summary else None
    target_sample_idx = (
        int(norm_sample_idx)
        if norm_sample_idx is not None
        else (saved_sample_idx if saved_sample_idx is not None else DEFAULT_NORM_SAMPLE_IDX)
    )
    if target_sample_idx < 0 or target_sample_idx >= num_samples:
        raise IndexError(f"norm_sample_idx={target_sample_idx} out of bounds for N={num_samples} in '{run_dir}'.")

    norm_keys = (
        "cls_quantiles",
        "cls_mean",
        "cls_std",
        "cls_min",
        "cls_max",
        "patch_quantiles",
        "patch_mean",
        "patch_std",
        "patch_min",
        "patch_max",
    )
    cos_keys = ("mean", "std", "quantiles", "spatial_mean")
    geom_keys = (
        "eigvals",
        "spectral_entropy",
        "spectral_entropy_norm",
        "effective_rank",
        "participation_ratio",
        "powerlaw_alpha",
        "powerlaw_r2",
        "intrinsic_dim",
        "anisotropy",
    )
    sim_keys = ("matrix", "adjacent", "to_final")
    attn_keys = (
        "attn_mean_per_layer",
        "attn_mean_per_layer_head",
        "entropy_mean_l",
        "entropy_std_l",
        "entropy_norm_mean_l",
        "entropy_mean_lh",
        "entropy_std_lh",
    )

    norm_results: dict[str, dict[str, np.ndarray]] = {}
    geom_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    cka_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    knn_results_by_k: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {k: {} for k in ks}
    cls_patch_cka_results: dict[str, np.ndarray] = {}
    cos_results: dict[str, dict[str, np.ndarray]] = {}

    is_ttr = ("ttr" in summary and bool(summary["ttr"]))
    has_concat = CONCAT_TOKEN_TYPE in toks
    concat_norm_keys = (
        f"{CONCAT_TOKEN_TYPE}_quantiles",
        f"{CONCAT_TOKEN_TYPE}_mean",
        f"{CONCAT_TOKEN_TYPE}_std",
        f"{CONCAT_TOKEN_TYPE}_min",
        f"{CONCAT_TOKEN_TYPE}_max",
    )
    reg_norm_keys = ("reg_quantiles", "reg_mean", "reg_std", "reg_min", "reg_max")
    cls_reg_cos_keys = ("mean", "std", "quantiles")
    attn_reg_keys = ("mean_l", "std_l", "max_head_l", "mean_lh", "std_lh")
    cls_reg_cka_results: dict[str, np.ndarray] | None = {} if is_ttr else None
    cls_reg_cos_results: dict[str, dict[str, np.ndarray]] | None = {} if is_ttr else None
    attn_reg_stats: dict[str, np.ndarray] | None = None

    sample_idx_changed = saved_sample_idx != target_sample_idx
    with np.load(metrics_path, allow_pickle=False) as m:
        missing_img_max_reps = [rep for rep in reps if f"{rep}_norm_patch_img_max_mean" not in m.files]
        missing_spatial_mean_reps = [rep for rep in reps if f"{rep}_norm_patch_spatial_mean" not in m.files]
        missing_spatial_sample_reps = [
            rep for rep in reps if sample_idx_changed or f"{rep}_norm_patch_spatial_sample" not in m.files
        ]
        need_backfill_spatial = len(missing_spatial_mean_reps) > 0 or len(missing_spatial_sample_reps) > 0
        need_save_summary = refit_powerlaw or sample_idx_changed or ("norm_sample_idx" not in summary)
        need_save_metrics = (
            refit_powerlaw or len(missing_img_max_reps) > 0 or need_backfill_spatial
        )
        npz_data: dict[str, np.ndarray] = (
            {k_name: np.asarray(m[k_name]) for k_name in m.files} if need_save_metrics else {}
        )
        for rep in reps:
            norm_results[rep] = {k_name: np.asarray(m[f"{rep}_norm_{k_name}"]) for k_name in norm_keys}
            if f"{rep}_norm_patch_img_max_mean" in m.files:
                norm_results[rep]["patch_img_max_mean"] = np.asarray(m[f"{rep}_norm_patch_img_max_mean"])
            if f"{rep}_norm_patch_spatial_mean" in m.files:
                norm_results[rep]["patch_spatial_mean"] = np.asarray(m[f"{rep}_norm_patch_spatial_mean"])
            if (not sample_idx_changed) and (f"{rep}_norm_patch_spatial_sample" in m.files):
                norm_results[rep]["patch_spatial_sample"] = np.asarray(m[f"{rep}_norm_patch_spatial_sample"])
            if has_concat:
                for ck in concat_norm_keys:
                    norm_results[rep][ck] = np.asarray(m[f"{rep}_norm_{ck}"])
            if is_ttr:
                for reg_k in reg_norm_keys:
                    norm_results[rep][reg_k] = np.asarray(m[f"{rep}_norm_{reg_k}"])
                assert cls_reg_cka_results is not None and cls_reg_cos_results is not None
                cls_reg_cka_results[rep] = np.asarray(m[f"{rep}_cls_to_reg_cka"])
                cls_reg_cos_results[rep] = {
                    k_name: np.asarray(m[f"{rep}_cls_reg_cos_{k_name}"]) for k_name in cls_reg_cos_keys
                }
            cos_results[rep] = {k_name: np.asarray(m[f"{rep}_cls_patch_cos_{k_name}"]) for k_name in cos_keys}
            cls_patch_cka_results[rep] = np.asarray(m[f"{rep}_cls_to_mean_patch_cka"])
            geom_results[rep] = {}
            cka_results[rep] = {}
            for k in ks:
                knn_results_by_k[k][rep] = {}

            for tok in toks:
                geom_results[rep][tok] = {k_name: np.asarray(m[f"{rep}_{tok}_{k_name}"]) for k_name in geom_keys}
                cka_results[rep][tok] = {k_name: np.asarray(m[f"{rep}_{tok}_cka_{k_name}"]) for k_name in sim_keys}
                for k in ks:
                    knn_results_by_k[k][rep][tok] = {
                        k_name: np.asarray(m[f"{rep}_{tok}_knn{k}_{k_name}"]) for k_name in sim_keys
                    }

        attn_stats = {k_name: np.asarray(m[f"attn_{k_name}"]) for k_name in attn_keys}
        if is_ttr:
            attn_reg_stats = {k_name: np.asarray(m[f"attn_reg_{k_name}"]) for k_name in attn_reg_keys}

    if missing_img_max_reps:
        features_dir = Path(summary["features_dir"])
        print(
            f"Backfilling patch_img_max_mean for {missing_img_max_reps} in '{run_dir}' "
            f"from '{features_dir}'..."
        )
        for rep in missing_img_max_reps:
            patch_img_max_mean = compute_patch_img_max_mean(
                patch_norm_path=features_dir / f"patch_norm_{rep}.npy",
                num_layers=num_layers,
            )
            norm_results[rep]["patch_img_max_mean"] = patch_img_max_mean
            npz_data[f"{rep}_norm_patch_img_max_mean"] = patch_img_max_mean

    if need_backfill_spatial:
        features_dir = Path(summary["features_dir"])
        backfill_reps = sorted(set(missing_spatial_mean_reps) | set(missing_spatial_sample_reps))
        print(
            f"Backfilling patch norm spatial heatmaps (sample_idx={target_sample_idx}) for {backfill_reps} "
            f"in '{run_dir}' from '{features_dir}'..."
        )
        for rep in backfill_reps:
            sp_maps = compute_patch_norm_spatial_maps(
                patch_norm_path=features_dir / f"patch_norm_{rep}.npy",
                num_layers=num_layers,
                grid_size=grid_size,
                sample_idx=target_sample_idx,
            )
            norm_results[rep]["patch_spatial_mean"] = sp_maps["patch_spatial_mean"]
            norm_results[rep]["patch_spatial_sample"] = sp_maps["patch_spatial_sample"]
            npz_data[f"{rep}_norm_patch_spatial_mean"] = sp_maps["patch_spatial_mean"]
            npz_data[f"{rep}_norm_patch_spatial_sample"] = sp_maps["patch_spatial_sample"]
        summary["norm_sample_idx"] = int(target_sample_idx)

    if refit_powerlaw:
        print(
            f"Refitting power-law alpha and R^2 in '{run_dir}' "
            f"(fit_min_rank={spectrum_fit_min_rank}, fit_max_rank={spectrum_fit_max_rank}, rel_tol={spectrum_rel_tol})..."
        )
        for rep in reps:
            for tok in toks:
                eigvals_all = geom_results[rep][tok]["eigvals"]
                alpha_arr = np.empty(num_layers, dtype=np.float64)
                r2_arr = np.empty(num_layers, dtype=np.float64)
                for layer_idx in range(num_layers):
                    fit_res = fit_powerlaw_from_eigvals(
                        eigvals=eigvals_all[layer_idx],
                        num_samples=num_samples,
                        fit_min_rank=spectrum_fit_min_rank,
                        fit_max_rank=spectrum_fit_max_rank,
                        rel_tol=spectrum_rel_tol,
                    )
                    alpha_arr[layer_idx] = fit_res["powerlaw_alpha"]
                    r2_arr[layer_idx] = fit_res["powerlaw_r2"]

                geom_results[rep][tok]["powerlaw_alpha"] = alpha_arr
                geom_results[rep][tok]["powerlaw_r2"] = r2_arr
                npz_data[f"{rep}_{tok}_powerlaw_alpha"] = alpha_arr
                npz_data[f"{rep}_{tok}_powerlaw_r2"] = r2_arr
                summary["layerwise_summary"][rep]["tokens"][tok]["powerlaw_alpha"] = alpha_arr.tolist()
                summary["layerwise_summary"][rep]["tokens"][tok]["powerlaw_r2"] = r2_arr.tolist()

        summary["spectrum_fit_min_rank"] = spectrum_fit_min_rank
        summary["spectrum_fit_max_rank"] = spectrum_fit_max_rank
        summary["spectrum_rel_tol"] = spectrum_rel_tol

    if need_save_summary:
        summary["norm_sample_idx"] = int(target_sample_idx)

    if need_save_metrics or need_save_summary:
        tmp_metrics_path = run_dir / "metrics.tmp.npz"
        tmp_summary_path = run_dir / "summary.tmp.json"
        try:
            if need_save_metrics:
                np.savez_compressed(tmp_metrics_path, **npz_data)
            if need_save_summary:
                with tmp_summary_path.open("w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2, sort_keys=True)
                    f.write("\n")
            if need_save_metrics:
                os.replace(tmp_metrics_path, metrics_path)
            if need_save_summary:
                os.replace(tmp_summary_path, summary_path)
        except Exception as exc:
            print(f"Error saving updated metrics to '{run_dir}': {exc}")
            traceback.print_exc()
            for tmp_path in (tmp_metrics_path, tmp_summary_path):
                if tmp_path.exists():
                    tmp_path.unlink()
            raise

    plots_dir = run_dir / "plots"
    title_prefix = f"{dataset_name} ({model_name})"
    print(f"Replotting '{run_dir}' -> '{plots_dir}'...")
    _render_all_plots(
        plots_dir=plots_dir,
        norm_results=norm_results,
        geom_results=geom_results,
        cka_results=cka_results,
        knn_results_by_k=knn_results_by_k,
        cls_patch_cka_results=cls_patch_cka_results,
        cos_results=cos_results,
        attn_stats=attn_stats,
        reps=reps,
        toks=toks,
        ks=ks,
        metric_norm=metric_norm,
        num_layers=num_layers,
        num_heads=num_heads,
        num_patches=num_patches,
        title_prefix=title_prefix,
        norm_sample_idx=target_sample_idx,
        cls_reg_cka_results=cls_reg_cka_results,
        cls_reg_cos_results=cls_reg_cos_results,
        attn_reg_stats=attn_reg_stats,
    )
    print(f"Replot complete in '{plots_dir}'.")
    return plots_dir


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def analyze_features(
    features_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    run_name: str | None = None,
    representations: list[str] | None = None,
    token_types: list[str] | None = None,
    metric_norm: str = "l2",
    knn_ks: list[int] | None = None,
    knn_batch_size: int = DEFAULT_KNN_BATCH_SIZE,
    id_samples: int = DEFAULT_ID_SAMPLES,
    attn_chunk_size: int = DEFAULT_ATTN_CHUNK_SIZE,
    spectrum_fit_min_rank: int = DEFAULT_SPECTRUM_FIT_MIN_RANK,
    spectrum_fit_max_rank: int | None = DEFAULT_SPECTRUM_FIT_MAX_RANK,
    spectrum_rel_tol: float = DEFAULT_SPECTRUM_REL_TOL,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    ttr: bool = False,
    norm_sample_idx: int = DEFAULT_NORM_SAMPLE_IDX,
) -> Path:
    """Compute all 10 layer-wise metrics across hook points and save metrics.npz, summary.json, and plots."""
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Features directory '{features_dir}' does not exist.")
    if metric_norm not in METRIC_NORMS:
        raise ValueError(f"Invalid metric_norm '{metric_norm}'. Expected one of {METRIC_NORMS}.")
    if knn_batch_size < 1 or attn_chunk_size < 1:
        raise ValueError("Batch/chunk sizes must be >= 1.")

    reps = list(REPRESENTATION_NAMES) if representations is None else list(dict.fromkeys(representations))
    toks = list(TOKEN_TYPES) if token_types is None else list(dict.fromkeys(token_types))
    if ttr and TTR_TOKEN_TYPE not in toks:
        toks.append(TTR_TOKEN_TYPE)
    allowed_tokens = ALL_TOKEN_TYPES if ttr else TOKEN_TYPES
    ks = sorted(set(DEFAULT_KNN_KS if knn_ks is None else knn_ks))
    for rep in reps:
        if rep not in REPRESENTATION_NAMES:
            raise ValueError(f"Unsupported representation '{rep}'. Expected {REPRESENTATION_NAMES}.")
    for tok in toks:
        if tok not in allowed_tokens:
            raise ValueError(f"Unsupported token type '{tok}'. Expected {allowed_tokens}.")

    set_seed(seed)
    device = get_device()
    manifest = _load_manifest(features_dir)
    _validate_feature_files(features_dir, manifest, reps, toks, ttr=ttr)

    dataset_name = str(manifest["dataset_name"])
    model_name = str(manifest["model_name"])
    num_samples = int(manifest["num_samples"])
    num_layers = int(manifest["num_layers"])
    embed_dim = int(manifest["embed_dim"])
    num_heads = int(manifest["num_heads"])
    num_patches = int(manifest["num_patches"])
    grid_size = math.isqrt(num_patches)
    if norm_sample_idx < 0 or norm_sample_idx >= num_samples:
        raise IndexError(
            f"norm_sample_idx={norm_sample_idx} out of bounds for num_samples={num_samples} in '{features_dir}'."
        )

    resolved_run_name = run_name if run_name is not None else f"{dataset_name}_{model_name}"
    run_dir = output_dir / resolved_run_name
    plots_dir = run_dir / "plots"
    final_summary_path = run_dir / "summary.json"
    final_metrics_path = run_dir / "metrics.npz"

    if not overwrite and (final_summary_path.exists() or final_metrics_path.exists()):
        raise FileExistsError(
            f"Analysis output already exists in '{run_dir}'. Pass --overwrite to replace."
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tmp_metrics_path = run_dir / "metrics.tmp.npz"
    tmp_summary_path = run_dir / "summary.tmp.json"
    for tmp_path in (tmp_metrics_path, tmp_summary_path):
        if tmp_path.exists():
            tmp_path.unlink()

    print(
        f"Analyzing '{dataset_name}' / '{model_name}' (N={num_samples}, L={num_layers}, D={embed_dim}, "
        f"H={num_heads}, P={num_patches}, ttr={ttr}) -> '{run_dir}' [device={device}, knn_ks={ks}]"
    )

    npz_payload: dict[str, np.ndarray] = {}
    norm_results: dict[str, dict[str, np.ndarray]] = {}
    geom_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    cka_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    knn_results_by_k: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {k: {} for k in ks}
    cls_patch_cka_results: dict[str, np.ndarray] = {}
    cos_results: dict[str, dict[str, np.ndarray]] = {}
    cls_reg_cka_results: dict[str, np.ndarray] | None = {} if ttr else None
    cls_reg_cos_results: dict[str, dict[str, np.ndarray]] | None = {} if ttr else None
    attn_reg_stats: dict[str, np.ndarray] | None = None

    try:
        # 1. Norms, Cosine similarity, Geometry, CKA, Mutual k-NN, CLS<->MeanPatch CKA per representation
        for rep in reps:
            print(f"  [rep={rep}] Computing norms and CLS-vs-patch cosine statistics...")
            norm_stats = compute_norm_quantiles(
                cls_norm_path=features_dir / f"cls_norm_{rep}.npy",
                patch_norm_path=features_dir / f"patch_norm_{rep}.npy",
                num_layers=num_layers,
                grid_size=grid_size,
                sample_idx=norm_sample_idx,
                reg_norm_path=(features_dir / f"reg_norm_{rep}.npy") if ttr else None,
                cls_path=(features_dir / f"cls_{rep}.npy") if CONCAT_TOKEN_TYPE in toks else None,
                patch_mean_path=(features_dir / f"patch_mean_{rep}.npy") if CONCAT_TOKEN_TYPE in toks else None,
            )
            norm_results[rep] = norm_stats
            for k_name, arr in norm_stats.items():
                npz_payload[f"{rep}_norm_{k_name}"] = arr

            cos_stats = compute_cls_patch_cosine_stats(
                cos_path=features_dir / f"cls_patch_cosine_{rep}.npy",
                num_layers=num_layers,
                grid_size=grid_size,
            )
            cos_results[rep] = cos_stats
            for k_name, arr in cos_stats.items():
                npz_payload[f"{rep}_cls_patch_cos_{k_name}"] = arr

            print(f"  [rep={rep}] Computing CLS-to-Mean-Patch CKA...")
            cls_patch_cka = compute_cls_to_mean_patch_cka(
                cls_path=features_dir / f"cls_{rep}.npy",
                patch_mean_path=features_dir / f"patch_mean_{rep}.npy",
                num_layers=num_layers,
                device=device,
            )
            cls_patch_cka_results[rep] = cls_patch_cka
            npz_payload[f"{rep}_cls_to_mean_patch_cka"] = cls_patch_cka

            if ttr:
                print(f"  [rep={rep}] Computing CLS-to-REG CKA and cosine statistics...")
                assert cls_reg_cka_results is not None and cls_reg_cos_results is not None
                cls_reg_cka = compute_token_pair_cka(
                    path_a=features_dir / f"cls_{rep}.npy",
                    path_b=features_dir / f"reg_{rep}.npy",
                    num_layers=num_layers,
                    device=device,
                )
                cls_reg_cka_results[rep] = cls_reg_cka
                npz_payload[f"{rep}_cls_to_reg_cka"] = cls_reg_cka

                cls_reg_cos = compute_cls_reg_cosine_stats(
                    cls_path=features_dir / f"cls_{rep}.npy",
                    reg_path=features_dir / f"reg_{rep}.npy",
                    num_layers=num_layers,
                )
                cls_reg_cos_results[rep] = cls_reg_cos
                for k_name, arr in cls_reg_cos.items():
                    npz_payload[f"{rep}_cls_reg_cos_{k_name}"] = arr

            geom_results[rep] = {}
            cka_results[rep] = {}
            for k in ks:
                knn_results_by_k[k][rep] = {}

            for tok in toks:
                tok_source: Path | tuple[Path, Path] = (
                    (features_dir / f"cls_{rep}.npy", features_dir / f"patch_mean_{rep}.npy")
                    if tok == CONCAT_TOKEN_TYPE
                    else (features_dir / f"{tok}_{rep}.npy")
                )
                tok_dim = 2 * embed_dim if tok == CONCAT_TOKEN_TYPE else embed_dim
                print(f"  [rep={rep}, tok={tok}] Computing spectral metrics, PR, TwoNN ID, Anisotropy...")
                mms = _open_token_memmaps(features_dir, rep, tok)
                try:
                    eigvals_all = np.empty((num_layers, tok_dim), dtype=np.float64)
                    spec_ent = np.empty(num_layers, dtype=np.float64)
                    spec_ent_norm = np.empty(num_layers, dtype=np.float64)
                    eff_rank = np.empty(num_layers, dtype=np.float64)
                    part_ratio = np.empty(num_layers, dtype=np.float64)
                    alpha_arr = np.empty(num_layers, dtype=np.float64)
                    r2_arr = np.empty(num_layers, dtype=np.float64)
                    id_arr = np.empty(num_layers, dtype=np.float64)
                    aniso_arr = np.empty(num_layers, dtype=np.float64)

                    for layer_idx in range(num_layers):
                        x_layer = _load_token_layer_from_memmaps(mms, layer_idx, np.float32)
                        s_res = compute_spectral_metrics(
                            x_layer,
                            fit_min_rank=spectrum_fit_min_rank,
                            fit_max_rank=spectrum_fit_max_rank,
                            rel_tol=spectrum_rel_tol,
                        )
                        eigvals_all[layer_idx] = s_res["eigvals"]
                        spec_ent[layer_idx] = s_res["spectral_entropy"]
                        spec_ent_norm[layer_idx] = s_res["spectral_entropy_norm"]
                        eff_rank[layer_idx] = s_res["effective_rank"]
                        part_ratio[layer_idx] = s_res["participation_ratio"]
                        alpha_arr[layer_idx] = s_res["powerlaw_alpha"]
                        r2_arr[layer_idx] = s_res["powerlaw_r2"]

                        aniso_arr[layer_idx] = compute_anisotropy(x_layer)
                        id_arr[layer_idx] = compute_twonn_intrinsic_dim(
                            x_layer,
                            max_samples=id_samples,
                            seed=seed,
                            batch_size=knn_batch_size,
                            device=device,
                        )
                finally:
                    for mm in mms:
                        del mm

                tok_geom = {
                    "eigvals": eigvals_all,
                    "spectral_entropy": spec_ent,
                    "spectral_entropy_norm": spec_ent_norm,
                    "effective_rank": eff_rank,
                    "participation_ratio": part_ratio,
                    "powerlaw_alpha": alpha_arr,
                    "powerlaw_r2": r2_arr,
                    "intrinsic_dim": id_arr,
                    "anisotropy": aniso_arr,
                }
                geom_results[rep][tok] = tok_geom
                for k_name, val in tok_geom.items():
                    npz_payload[f"{rep}_{tok}_{k_name}"] = val

                print(f"  [rep={rep}, tok={tok}] Computing Linear CKA matrix...")
                cka_res = compute_linear_cka_matrix(tok_source, num_layers=num_layers, device=device)
                cka_results[rep][tok] = cka_res
                for k_name, val in cka_res.items():
                    npz_payload[f"{rep}_{tok}_cka_{k_name}"] = val

                print(f"  [rep={rep}, tok={tok}] Computing Mutual k-NN overlaps (ks={ks}, norm={metric_norm})...")
                knn_res = compute_mutual_knn_overlaps(
                    tok_source,
                    num_layers=num_layers,
                    knn_ks=ks,
                    metric_norm=metric_norm,
                    batch_size=knn_batch_size,
                    device=device,
                )
                for k in ks:
                    knn_results_by_k[k][rep][tok] = knn_res[k]
                    for k_name, val in knn_res[k].items():
                        npz_payload[f"{rep}_{tok}_knn{k}_{k_name}"] = val

        # 2. CLS -> Patch Attention Heatmaps & Entropy
        print("  [attention] Streaming cls_to_patch_attn.npy for heatmaps and entropy...")
        attn_stats = compute_attention_stats(
            attn_path=features_dir / "cls_to_patch_attn.npy",
            num_layers=num_layers,
            num_heads=num_heads,
            num_patches=num_patches,
            grid_size=grid_size,
            chunk_size=attn_chunk_size,
        )
        for k_name, val in attn_stats.items():
            npz_payload[f"attn_{k_name}"] = val

        if ttr:
            print("  [attention] Streaming cls_to_reg_attn.npy...")
            attn_reg_stats = compute_cls_reg_attention_stats(
                attn_reg_path=features_dir / "cls_to_reg_attn.npy",
                num_layers=num_layers,
                num_heads=num_heads,
                chunk_size=attn_chunk_size,
            )
            for k_name, val in attn_reg_stats.items():
                npz_payload[f"attn_reg_{k_name}"] = val

        # 3. Generate Plots
        title_prefix = f"{dataset_name} ({model_name})"
        print("  [plots] Rendering figures...")
        _render_all_plots(
            plots_dir=plots_dir,
            norm_results=norm_results,
            geom_results=geom_results,
            cka_results=cka_results,
            knn_results_by_k=knn_results_by_k,
            cls_patch_cka_results=cls_patch_cka_results,
            cos_results=cos_results,
            attn_stats=attn_stats,
            reps=reps,
            toks=toks,
            ks=ks,
            metric_norm=metric_norm,
            num_layers=num_layers,
            num_heads=num_heads,
            num_patches=num_patches,
            title_prefix=title_prefix,
            norm_sample_idx=norm_sample_idx,
            cls_reg_cka_results=cls_reg_cka_results,
            cls_reg_cos_results=cls_reg_cos_results,
            attn_reg_stats=attn_reg_stats,
        )

        # 4. Save metrics.npz and summary.json atomically
        np.savez(tmp_metrics_path, **npz_payload)

        summary: dict[str, Any] = {
            "run_name": resolved_run_name,
            "features_dir": str(features_dir),
            "output_dir": str(run_dir),
            "dataset_name": dataset_name,
            "model_name": model_name,
            "num_samples": num_samples,
            "num_layers": num_layers,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_patches": num_patches,
            "representations": reps,
            "token_types": toks,
            "ttr": bool(ttr),
            "norm_sample_idx": int(norm_sample_idx),
            "metric_norm": metric_norm,
            "knn_ks": ks,
            "id_samples": min(id_samples, num_samples),
            "spectrum_fit_min_rank": spectrum_fit_min_rank,
            "spectrum_fit_max_rank": spectrum_fit_max_rank,
            "spectrum_rel_tol": spectrum_rel_tol,
            "effective_rank_definition": "roy_vetterli_covariance_eigenvalues",
            "cls_patch_concat_definition": "per_sample_l2_normalized_halves",
            "attention_entropy_definition": "renormalized_over_P_patches_nats",
            "seed": seed,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "layerwise_summary": {
                rep: {
                    "cls_to_mean_patch_cka": cls_patch_cka_results[rep].tolist(),
                    "cls_patch_cosine_mean": cos_results[rep]["mean"].tolist(),
                    "tokens": {
                        tok: {
                            "spectral_entropy": geom_results[rep][tok]["spectral_entropy"].tolist(),
                            "effective_rank": geom_results[rep][tok]["effective_rank"].tolist(),
                            "powerlaw_alpha": geom_results[rep][tok]["powerlaw_alpha"].tolist(),
                            "powerlaw_r2": geom_results[rep][tok]["powerlaw_r2"].tolist(),
                            "participation_ratio": geom_results[rep][tok]["participation_ratio"].tolist(),
                            "intrinsic_dim": geom_results[rep][tok]["intrinsic_dim"].tolist(),
                            "anisotropy": geom_results[rep][tok]["anisotropy"].tolist(),
                            "cka_to_final": cka_results[rep][tok]["to_final"].tolist(),
                        }
                        for tok in toks
                    },
                }
                for rep in reps
            },
            "attention_entropy_mean_per_layer": attn_stats["entropy_mean_l"].tolist(),
            "attention_entropy_norm_mean_per_layer": attn_stats["entropy_norm_mean_l"].tolist(),
        }
        if ttr:
            assert cls_reg_cka_results is not None and cls_reg_cos_results is not None and attn_reg_stats is not None
            for rep in reps:
                summary["layerwise_summary"][rep]["cls_to_reg_cka"] = cls_reg_cka_results[rep].tolist()
                summary["layerwise_summary"][rep]["cls_reg_cosine_mean"] = cls_reg_cos_results[rep]["mean"].tolist()
            summary["cls_to_reg_attention_mean_per_layer"] = attn_reg_stats["mean_l"].tolist()

        with tmp_summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")

        os.replace(tmp_metrics_path, final_metrics_path)
        os.replace(tmp_summary_path, final_summary_path)
    except Exception as exc:
        print(f"Error analyzing features in '{features_dir}': {exc}")
        traceback.print_exc()
        for tmp_path in (tmp_metrics_path, tmp_summary_path):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(f"Analysis complete for '{resolved_run_name}'. Saved metrics and plots to '{run_dir}'.")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute layer-wise geometric, similarity, and attention metrics from extracted features "
            "and render plots."
        )
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="Path to one extracted feature directory containing manifest.json and .npy files.",
    )
    mode_group.add_argument(
        "--replot-dir",
        type=Path,
        default=None,
        help="Path to an existing analysis run directory containing metrics.npz and summary.json to replot.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root directory for run folders (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Subfolder name under --output-dir (default: <dataset_name>_<model_name>).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=REPRESENTATION_NAMES,
        default=list(REPRESENTATION_NAMES),
        help=f"Hook points to analyze (default: {' '.join(REPRESENTATION_NAMES)}).",
    )
    parser.add_argument(
        "--token-types",
        nargs="+",
        choices=ALL_TOKEN_TYPES,
        default=list(TOKEN_TYPES),
        help=f"Token types to analyze (default: {' '.join(TOKEN_TYPES)}; 'reg' added automatically with --ttr).",
    )
    parser.add_argument(
        "--ttr",
        action="store_true",
        help="Enable Test-Time Register mode: require reg_{rep}, reg_norm_{rep}, and cls_to_reg_attn in --features-dir and render REG metrics and plots (07b, 08c, 09c).",
    )
    parser.add_argument(
        "--metric-norm",
        type=str,
        choices=METRIC_NORMS,
        default="l2",
        help="Normalization applied before cosine k-NN (default: l2).",
    )
    parser.add_argument(
        "--knn-ks",
        nargs="+",
        type=int,
        default=list(DEFAULT_KNN_KS),
        help=f"Neighbor counts k for Mutual k-NN overlap (default: {' '.join(map(str, DEFAULT_KNN_KS))}).",
    )
    parser.add_argument(
        "--knn-batch-size",
        type=int,
        default=DEFAULT_KNN_BATCH_SIZE,
        help=f"Batch size for GPU/CPU distance & k-NN computation (default: {DEFAULT_KNN_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--id-samples",
        type=int,
        default=DEFAULT_ID_SAMPLES,
        help=f"Seeded subsample size for TwoNN intrinsic dimension (default: {DEFAULT_ID_SAMPLES}).",
    )
    parser.add_argument(
        "--attn-chunk-size",
        type=int,
        default=DEFAULT_ATTN_CHUNK_SIZE,
        help=f"Sample chunk size when streaming cls_to_patch_attn.npy (default: {DEFAULT_ATTN_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--spectrum-fit-min-rank",
        type=int,
        default=DEFAULT_SPECTRUM_FIT_MIN_RANK,
        help=f"Minimum rank k for power-law fit (default: {DEFAULT_SPECTRUM_FIT_MIN_RANK}).",
    )
    parser.add_argument(
        "--spectrum-fit-max-rank",
        type=int,
        default=DEFAULT_SPECTRUM_FIT_MAX_RANK,
        help="Maximum rank k for power-law fit (default: min(N, D), full spectrum).",
    )
    parser.add_argument(
        "--spectrum-rel-tol",
        type=float,
        default=DEFAULT_SPECTRUM_REL_TOL,
        help=f"Relative threshold lambda_k > rel_tol * lambda_1 to exclude numerical zeros (default: {DEFAULT_SPECTRUM_REL_TOL}).",
    )
    parser.add_argument(
        "--refit-powerlaw",
        action="store_true",
        help="With --replot-dir, refit powerlaw_alpha and powerlaw_r2 from saved eigvals and update metrics.npz/summary.json.",
    )
    parser.add_argument(
        "--norm-sample-idx",
        type=int,
        default=None,
        help=(
            f"0-based sample index for single-image patch norm heatmaps (01c_...). "
            f"Default: {DEFAULT_NORM_SAMPLE_IDX} with --features-dir, or saved/0 with --replot-dir."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Global random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing analysis outputs if present.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.replot_dir is not None:
        replot_from_run(
            args.replot_dir,
            refit_powerlaw=args.refit_powerlaw,
            spectrum_fit_min_rank=args.spectrum_fit_min_rank,
            spectrum_fit_max_rank=args.spectrum_fit_max_rank,
            spectrum_rel_tol=args.spectrum_rel_tol,
            norm_sample_idx=args.norm_sample_idx,
        )
        return
    analyze_features(
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        run_name=args.run_name,
        representations=args.representations,
        token_types=args.token_types,
        metric_norm=args.metric_norm,
        knn_ks=args.knn_ks,
        knn_batch_size=args.knn_batch_size,
        id_samples=args.id_samples,
        attn_chunk_size=args.attn_chunk_size,
        spectrum_fit_min_rank=args.spectrum_fit_min_rank,
        spectrum_fit_max_rank=args.spectrum_fit_max_rank,
        spectrum_rel_tol=args.spectrum_rel_tol,
        seed=args.seed,
        overwrite=args.overwrite,
        ttr=args.ttr,
        norm_sample_idx=(
            args.norm_sample_idx if args.norm_sample_idx is not None else DEFAULT_NORM_SAMPLE_IDX
        ),
    )


if __name__ == "__main__":
    main()
