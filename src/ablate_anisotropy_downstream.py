#!/usr/bin/env python3
"""Training-free anisotropy post-processing ablation on layer-wise downstream tasks."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import analyze_layerwise as al
import eval_downstream as ed

ABLATION_VARIANTS: tuple[str, ...] = (
    "raw",
    "centering",
    "abtt",
    "standardization",
    "soft_whitening",
    "pca_truncation",
    "pca_soft_whitening",
)
TRAINED_PROBE_VARIANTS: tuple[str, ...] = (
    "raw",
    "abtt",
    "soft_whitening",
    "pca_truncation",
    "pca_soft_whitening",
)
TRAINED_PROBE_VARIANT_SET: frozenset[str] = frozenset(TRAINED_PROBE_VARIANTS)

DEFAULT_ABTT_K: int = 3
DEFAULT_WHITENING_BETA: float = 0.5
DEFAULT_WHITENING_EPS: float = 1e-5
DEFAULT_STD_EPS: float = 1e-6
DEFAULT_PCA_DIM: int = 256

VARIANT_LABELS: dict[str, str] = {
    "raw": "Raw",
    "centering": "Centering",
    "abtt": "ABTT",
    "standardization": "Standardization",
    "soft_whitening": "Soft Whitening",
    "pca_truncation": "PCA Truncation",
    "pca_soft_whitening": "PCA + Soft Whitening",
}
VARIANT_COLORS: dict[str, str] = {
    "raw": "#333333",
    "centering": "#1f77b4",
    "abtt": "#ff7f0e",
    "standardization": "#9467bd",
    "soft_whitening": "#2ca02c",
    "pca_truncation": "#d62728",
    "pca_soft_whitening": "#17becf",
}
VARIANT_MARKERS: dict[str, str] = {
    "raw": "o",
    "centering": "s",
    "abtt": "^",
    "standardization": "D",
    "soft_whitening": "v",
    "pca_truncation": "P",
    "pca_soft_whitening": "X",
}
TOKEN_TYPES: tuple[str, str] = ("cls", "patch_mean")
ALL_TOKEN_TYPES: tuple[str, str, str] = ("cls", "patch_mean", "reg")
TOKEN_LABELS: dict[str, str] = {"cls": "CLS Token", "patch_mean": "Mean Patch Token", "reg": "REG Token"}
GEOMETRY_METRICS: tuple[str, str, str] = ("anisotropy", "powerlaw_alpha", "effective_rank")


# ---------------------------------------------------------------------------
# Leak-Free Post-Processing & Geometry Helpers
# ---------------------------------------------------------------------------


def compute_exact_anisotropy(x: np.ndarray) -> float:
    """Compute exact mean pairwise cosine similarity over all N*(N-1) distinct pairs."""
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


def _compute_geometry_metrics(x: np.ndarray) -> dict[str, float]:
    """Compute test-set anisotropy, covariance power-law exponent alpha, and Roy-Vetterli effective rank."""
    aniso = compute_exact_anisotropy(x)
    spec = al.compute_spectral_metrics(x)
    return {
        "anisotropy": aniso,
        "powerlaw_alpha": float(spec["powerlaw_alpha"]),
        "effective_rank": float(spec["effective_rank"]),
    }


def fit_apply_single_token(
    x_ref: np.ndarray,
    others: list[np.ndarray],
    variant: str,
    abtt_k: int = DEFAULT_ABTT_K,
    whitening_beta: float = DEFAULT_WHITENING_BETA,
    whitening_eps: float = DEFAULT_WHITENING_EPS,
    std_eps: float = DEFAULT_STD_EPS,
    pca_dim: int = DEFAULT_PCA_DIM,
    pre_standardize: bool = False,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit post-processing strictly on x_ref (float64), apply to x_ref and others, and return float32."""
    # x_ref shape: (N_ref, D)
    if x_ref.ndim != 2 or x_ref.shape[0] < 2:
        raise ValueError(f"Expected 2D reference array with >= 2 rows, got shape {x_ref.shape}.")
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unsupported variant '{variant}'. Expected one of {ABLATION_VARIANTS}.")

    n_ref, dim = x_ref.shape
    for other in others:
        if other.ndim != 2 or other.shape[1] != dim:
            raise ValueError(f"Target array shape {other.shape} incompatible with reference shape {x_ref.shape}.")

    arrays_f64 = [np.asarray(x_ref, dtype=np.float64)] + [np.asarray(arr, dtype=np.float64) for arr in others]

    if pre_standardize:
        pre_mean = arrays_f64[0].mean(axis=0, keepdims=True)
        pre_std = arrays_f64[0].std(axis=0, ddof=0, keepdims=True)
        pre_std = np.where(pre_std < std_eps, 1.0, pre_std)
        arrays_f64 = [(arr - pre_mean) / pre_std for arr in arrays_f64]

    ref_f64 = arrays_f64[0]
    if variant == "raw":
        transformed = [arr.astype(np.float32, copy=True) for arr in arrays_f64]
        return transformed[0], transformed[1:]

    if variant == "centering":
        mu = ref_f64.mean(axis=0, keepdims=True)
        transformed = [(arr - mu).astype(np.float32) for arr in arrays_f64]
        return transformed[0], transformed[1:]

    if variant == "standardization":
        mu = ref_f64.mean(axis=0, keepdims=True)
        std = ref_f64.std(axis=0, ddof=0, keepdims=True)
        std = np.where(std < std_eps, 1.0, std)
        transformed = [((arr - mu) / std).astype(np.float32) for arr in arrays_f64]
        return transformed[0], transformed[1:]

    # Variants requiring sample covariance eigendecomposition on centered reference embeddings
    mu = ref_f64.mean(axis=0, keepdims=True)
    ref_c = ref_f64 - mu
    # cov shape: (D, D)
    cov = (ref_c.T @ ref_c) / float(n_ref - 1)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)

    if variant == "abtt":
        if abtt_k < 1:
            raise ValueError(f"abtt_k must be >= 1, got {abtt_k}.")
        k_drop = min(int(abtt_k), dim - 1)
        if k_drop < 1:
            raise ValueError(f"Cannot drop top PCs when embed_dim={dim}.")
        # eigh returns eigenvalues in ascending order; top k are the last k columns
        top_pcs = eigvecs[:, -k_drop:]  # shape: (D, k_drop)
        transformed = []
        for arr in arrays_f64:
            xc = arr - mu
            proj = (xc @ top_pcs) @ top_pcs.T
            transformed.append((xc - proj).astype(np.float32))
        return transformed[0], transformed[1:]

    if variant == "soft_whitening":
        if whitening_eps <= 0.0:
            raise ValueError(f"whitening_eps must be > 0, got {whitening_eps}.")
        if whitening_beta < 0.0:
            raise ValueError(f"whitening_beta must be >= 0, got {whitening_beta}.")
        eigvals_clamped = np.maximum(eigvals, 0.0)
        inv_pow = (eigvals_clamped + float(whitening_eps)) ** (-0.5 * float(whitening_beta))
        # ZCA soft whitening matrix W = U diag(inv_pow) U^T, shape: (D, D)
        zca_mat = (eigvecs * inv_pow[None, :]) @ eigvecs.T
        transformed = [((arr - mu) @ zca_mat).astype(np.float32) for arr in arrays_f64]
        return transformed[0], transformed[1:]

    if variant in ("pca_truncation", "pca_soft_whitening"):
        if pca_dim < 1:
            raise ValueError(f"pca_dim must be >= 1, got {pca_dim}.")
        k_keep = min(int(pca_dim), dim)
        # eigh returns eigenvalues in ascending order; keep top k_keep in descending order
        top_vals = np.maximum(eigvals[-k_keep:][::-1], 0.0)  # shape: (k_keep,)
        top_vecs = eigvecs[:, -k_keep:][:, ::-1]  # shape: (D, k_keep)
        if variant == "pca_truncation":
            # projected shape: (N, k_keep)
            transformed = [((arr - mu) @ top_vecs).astype(np.float32) for arr in arrays_f64]
            return transformed[0], transformed[1:]
        if whitening_eps <= 0.0:
            raise ValueError(f"whitening_eps must be > 0, got {whitening_eps}.")
        if whitening_beta < 0.0:
            raise ValueError(f"whitening_beta must be >= 0, got {whitening_beta}.")
        inv_pow = (top_vals + float(whitening_eps)) ** (-0.5 * float(whitening_beta))
        # PCA-truncated soft whitening shape: (N, k_keep)
        transformed = [(((arr - mu) @ top_vecs) * inv_pow[None, :]).astype(np.float32) for arr in arrays_f64]
        return transformed[0], transformed[1:]

    raise ValueError(f"Unhandled variant '{variant}'.")


def _allocate_rep_metrics(
    num_layers: int,
    num_classes: int,
    ks: list[int],
    ret_ks: list[int],
    shots: list[int],
    fewshot_seeds: int,
) -> dict[str, np.ndarray]:
    """Allocate output arrays matching eval_downstream.py's exact schema."""
    res: dict[str, np.ndarray] = {}
    for k in ks:
        res[f"knn_{k}_accuracy"] = np.empty(num_layers, dtype=np.float64)
        res[f"knn_{k}_weighted_f1"] = np.empty(num_layers, dtype=np.float64)
        res[f"knn_{k}_tail_f1"] = np.empty(num_layers, dtype=np.float64)
        res[f"knn_{k}_per_class_f1"] = np.empty((num_layers, num_classes), dtype=np.float64)
    for k in ret_ks:
        res[f"ret_p_{k}"] = np.empty(num_layers, dtype=np.float64)
        res[f"ret_r_{k}"] = np.empty(num_layers, dtype=np.float64)

    for p_prefix in ("linear", "mlp"):
        res[f"{p_prefix}_accuracy"] = np.empty(num_layers, dtype=np.float64)
        res[f"{p_prefix}_weighted_f1"] = np.empty(num_layers, dtype=np.float64)
        res[f"{p_prefix}_tail_f1"] = np.empty(num_layers, dtype=np.float64)
        res[f"{p_prefix}_per_class_f1"] = np.empty((num_layers, num_classes), dtype=np.float64)
    res["linear_best_c"] = np.empty(num_layers, dtype=np.float64)

    for k_shot in shots:
        res[f"fewshot_{k_shot}_accuracy_seeds"] = np.empty((num_layers, fewshot_seeds), dtype=np.float64)
        res[f"fewshot_{k_shot}_weighted_f1_seeds"] = np.empty((num_layers, fewshot_seeds), dtype=np.float64)
        res[f"fewshot_{k_shot}_tail_f1_seeds"] = np.empty((num_layers, fewshot_seeds), dtype=np.float64)
        res[f"fewshot_{k_shot}_accuracy_mean"] = np.empty(num_layers, dtype=np.float64)
        res[f"fewshot_{k_shot}_accuracy_std"] = np.empty(num_layers, dtype=np.float64)
        res[f"fewshot_{k_shot}_weighted_f1_mean"] = np.empty(num_layers, dtype=np.float64)
        res[f"fewshot_{k_shot}_weighted_f1_std"] = np.empty(num_layers, dtype=np.float64)
        res[f"fewshot_{k_shot}_tail_f1_mean"] = np.empty(num_layers, dtype=np.float64)
        res[f"fewshot_{k_shot}_tail_f1_std"] = np.empty(num_layers, dtype=np.float64)
    return res


def _summarize_rep_results(
    rep_results: dict[str, dict[str, np.ndarray]],
    ks: list[int],
    shots: list[int],
    image_rep_names: tuple[str, ...] | list[str] = ed.IMAGE_REP_NAMES,
) -> dict[str, Any]:
    """Build per-rep summary dict matching eval_downstream.py schema."""
    return {
        img_rep: {
            "best_linear_layer": int(np.argmax(rep_results[img_rep]["linear_weighted_f1"])) + 1,
            "best_linear_weighted_f1": float(np.max(rep_results[img_rep]["linear_weighted_f1"])),
            "best_linear_accuracy": float(np.max(rep_results[img_rep]["linear_accuracy"])),
            "best_linear_tail_f1": float(np.max(rep_results[img_rep]["linear_tail_f1"])),
            "best_mlp_layer": int(np.argmax(rep_results[img_rep]["mlp_weighted_f1"])) + 1,
            "best_mlp_weighted_f1": float(np.max(rep_results[img_rep]["mlp_weighted_f1"])),
            "best_mlp_accuracy": float(np.max(rep_results[img_rep]["mlp_accuracy"])),
            "best_mlp_tail_f1": float(np.max(rep_results[img_rep]["mlp_tail_f1"])),
            "best_knn_weighted_f1": {
                str(k): {
                    "layer": int(np.argmax(rep_results[img_rep][f"knn_{k}_weighted_f1"])) + 1,
                    "score": float(np.max(rep_results[img_rep][f"knn_{k}_weighted_f1"])),
                }
                for k in ks
            },
            "best_fewshot_weighted_f1": {
                str(s): {
                    "layer": int(np.argmax(rep_results[img_rep][f"fewshot_{s}_weighted_f1_mean"])) + 1,
                    "score": float(np.max(rep_results[img_rep][f"fewshot_{s}_weighted_f1_mean"])),
                }
                for s in shots
            },
        }
        for img_rep in image_rep_names
    }


def _copy_trained_probe_metrics(
    src_res: dict[str, np.ndarray],
    dst_res: dict[str, np.ndarray],
) -> None:
    """Copy Linear Probe and MLP metric arrays from src_res to dst_res."""
    for p_prefix in ("linear", "mlp"):
        for suffix in ("accuracy", "weighted_f1", "tail_f1", "per_class_f1"):
            dst_res[f"{p_prefix}_{suffix}"][:] = src_res[f"{p_prefix}_{suffix}"]
    dst_res["linear_best_c"][:] = src_res["linear_best_c"]


def _combine_split_tuple(
    cls_tuple: tuple[torch.Tensor, ...],
    patch_tuple: tuple[torch.Tensor, ...],
    img_rep: str,
    reg_tuple: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Select CLS, Mean Patch, concatenated (N, 2*D), or REG tensors from per-token tuples."""
    if img_rep == "cls":
        return cls_tuple
    if img_rep == "patch_mean":
        return patch_tuple
    if img_rep == "cls_patch_concat":
        return tuple(torch.cat([c, p], dim=-1) for c, p in zip(cls_tuple, patch_tuple))
    if img_rep == "reg":
        if reg_tuple is None:
            raise ValueError("reg_tuple must be provided when combining image_rep='reg'.")
        return reg_tuple
    raise ValueError(f"Unsupported image_rep '{img_rep}'.")


# ---------------------------------------------------------------------------
# Cross-Ablation Plotting & Reporting
# ---------------------------------------------------------------------------


def _plot_anisotropy_by_variant(
    out_path: Path,
    geometry_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    variants: list[str],
    num_layers: int,
    title_prefix: str,
    token_types: tuple[str, ...] | list[str] = TOKEN_TYPES,
) -> None:
    """Plot test-set anisotropy, power-law exponent alpha, and effective rank across variants."""
    layers = np.arange(1, num_layers + 1)
    row_specs: tuple[tuple[str, str, str, tuple[float, float] | None], ...] = (
        ("anisotropy", "Test Set Anisotropy", "Mean Pairwise Cosine Similarity", (-0.05, 1.05)),
        ("powerlaw_alpha", "Power-Law Exponent α̂", "Decay Exponent α̂ (λ_k ~ k^-α)", None),
        ("effective_rank", "Effective Rank (Roy–Vetterli)", "Effective Rank", None),
    )
    n_rows = len(row_specs)
    n_cols = len(token_types)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.3 * n_cols, 3.75 * n_rows), squeeze=False, sharex=True)

    for r_idx, (metric_key, metric_title, ylabel, ylim) in enumerate(row_specs):
        for c_idx, tok in enumerate(token_types):
            ax = axes[r_idx, c_idx]
            for v in variants:
                vals = geometry_by_variant[v][tok][metric_key]
                ax.plot(
                    layers,
                    vals,
                    marker=VARIANT_MARKERS[v],
                    markersize=3.6,
                    linewidth=1.7,
                    color=VARIANT_COLORS[v],
                    label=VARIANT_LABELS[v],
                )
            ax.set_title(f"{TOKEN_LABELS[tok]} — {metric_title}")
            ax.set_ylabel(ylabel)
            if ylim is not None:
                ax.set_ylim(*ylim)
                ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9)
            if r_idx == n_rows - 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])
            ax.grid(alpha=0.25)
            if r_idx == 0:
                ax.legend(fontsize=8)

    fig.suptitle(f"{title_prefix}: Test Set Geometry Before vs. After Post-Processing", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_ablation_curves_classification(
    out_path: Path,
    results_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    variants: list[str],
    score_type: str,
    ks: list[int],
    shots: list[int],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = ed.IMAGE_REP_NAMES,
) -> None:
    """Plot layer-wise curves across variants for Accuracy, Weighted F1, or Tail-Class F1."""
    layers = np.arange(1, num_layers + 1)
    score_titles = {
        "accuracy": "Accuracy",
        "weighted_f1": "Weighted F1",
        "tail_f1": "Tail-Class F1",
    }
    tasks: list[tuple[str, str, bool]] = (
        [(f"Weighted {k}-NN", f"knn_{k}_{score_type}", False) for k in ks]
        + [("Linear Probe", f"linear_{score_type}", True), ("MLP Probe", f"mlp_{score_type}", True)]
        + [(f"{s}-Shot", f"fewshot_{s}_{score_type}_mean", False) for s in shots]
    )

    n_rows = len(image_rep_names)
    n_cols = len(tasks)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.1 * n_cols, 3.6 * n_rows), squeeze=False, sharex=True)

    for r_idx, img_rep in enumerate(image_rep_names):
        for c_idx, (t_label, metric_key, is_trained) in enumerate(tasks):
            ax = axes[r_idx, c_idx]
            active_variants = [v for v in variants if (not is_trained or v in TRAINED_PROBE_VARIANT_SET)]
            for v in active_variants:
                vals = results_by_variant[v][img_rep][metric_key]
                ax.plot(
                    layers,
                    vals,
                    marker=VARIANT_MARKERS[v],
                    markersize=3.2,
                    linewidth=1.5,
                    color=VARIANT_COLORS[v],
                    label=VARIANT_LABELS[v],
                )
            if r_idx == 0:
                ax.set_title(t_label, fontsize=10.5)
            if c_idx == 0:
                ax.set_ylabel(f"{ed.IMAGE_REP_LABELS[img_rep]}\n{score_titles[score_type]}")
            if r_idx == n_rows - 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            if r_idx == 0 and c_idx in (0, 2):
                ax.legend(fontsize=7.5)

    fig.suptitle(
        f"{title_prefix}: Anisotropy Post-Processing Ablation — {score_titles[score_type]}",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_ablation_curves_retrieval(
    out_path: Path,
    results_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    variants: list[str],
    ret_ks: list[int],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = ed.IMAGE_REP_NAMES,
) -> None:
    """Plot layer-wise k-NN retrieval Precision@k and Recall@k curves across variants."""
    layers = np.arange(1, num_layers + 1)
    row_specs: list[tuple[str, str, str]] = []
    for img_rep in image_rep_names:
        row_specs.append((img_rep, "ret_p", "Precision@k"))
        row_specs.append((img_rep, "ret_r", "Recall@k"))

    n_rows = len(row_specs)
    n_cols = len(ret_ks)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.1 * n_rows), squeeze=False, sharex=True)

    for r_idx, (img_rep, prefix, r_lbl) in enumerate(row_specs):
        for c_idx, k_val in enumerate(ret_ks):
            ax = axes[r_idx, c_idx]
            for v in variants:
                vals = results_by_variant[v][img_rep][f"{prefix}_{k_val}"]
                ax.plot(
                    layers,
                    vals,
                    marker=VARIANT_MARKERS[v],
                    markersize=3.0,
                    linewidth=1.5,
                    color=VARIANT_COLORS[v],
                    label=VARIANT_LABELS[v],
                )
            if r_idx == 0:
                ax.set_title(f"k = {k_val}", fontsize=10.5)
            if c_idx == 0:
                ax.set_ylabel(f"{ed.IMAGE_REP_LABELS[img_rep]}\n{r_lbl}")
            if r_idx == n_rows - 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=7.5)

    fig.suptitle(f"{title_prefix}: Anisotropy Ablation — k-NN Retrieval", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_ablation_delta_heatmap(
    out_path: Path,
    results_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    variants: list[str],
    score_type: str,
    ks: list[int],
    ret_ks: list[int],
    shots: list[int],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = ed.IMAGE_REP_NAMES,
) -> None:
    """Plot heatmaps of (variant - raw) score delta at Best Layer and Final Layer per image rep."""
    if "raw" not in results_by_variant:
        return
    non_raw = [v for v in variants if v != "raw"]
    if not non_raw:
        return

    if score_type == "retrieval":
        tasks: list[tuple[str, str, bool]] = (
            [(f"P@{k}", f"ret_p_{k}", False) for k in ret_ks]
            + [(f"R@{k}", f"ret_r_{k}", False) for k in ret_ks]
        )
        score_title = "k-NN Retrieval"
    else:
        score_title = {"accuracy": "Accuracy", "weighted_f1": "Weighted F1", "tail_f1": "Tail-Class F1"}[score_type]
        tasks = (
            [(f"{k}-NN", f"knn_{k}_{score_type}", False) for k in ks]
            + [("Linear", f"linear_{score_type}", True), ("MLP", f"mlp_{score_type}", True)]
            + [(f"{s}-Shot", f"fewshot_{s}_{score_type}_mean", False) for s in shots]
        )

    n_rows = len(image_rep_names)
    n_v = len(non_raw)
    n_t = len(tasks)
    fig, axes = plt.subplots(n_rows, 2, figsize=(max(13.0, 1.8 * n_t + 3.0), 3.2 * n_rows), squeeze=False)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#e5e7eb")

    row_labels = [VARIANT_LABELS[v] for v in non_raw]
    col_labels = [lbl for lbl, _, _ in tasks] + ["Mean"]

    for r_idx, img_rep in enumerate(image_rep_names):
        delta_best = np.full((n_v, n_t + 1), np.nan, dtype=np.float64)
        delta_last = np.full((n_v, n_t + 1), np.nan, dtype=np.float64)

        for v_idx, v in enumerate(non_raw):
            for t_idx, (_, m_key, is_trained) in enumerate(tasks):
                if is_trained and v not in TRAINED_PROBE_VARIANT_SET:
                    continue
                arr_v = np.asarray(results_by_variant[v][img_rep][m_key], dtype=np.float64)
                arr_raw = np.asarray(results_by_variant["raw"][img_rep][m_key], dtype=np.float64)
                delta_best[v_idx, t_idx] = float(np.max(arr_v) - np.max(arr_raw))
                delta_last[v_idx, t_idx] = float(arr_v[-1] - arr_raw[-1])

            valid_best = delta_best[v_idx, :n_t][~np.isnan(delta_best[v_idx, :n_t])]
            valid_last = delta_last[v_idx, :n_t][~np.isnan(delta_last[v_idx, :n_t])]
            if valid_best.size > 0:
                delta_best[v_idx, n_t] = float(valid_best.mean())
                delta_last[v_idx, n_t] = float(valid_last.mean())

        for c_idx, (mat, mode_title) in enumerate(
            ((delta_best, "Best Layer Δ vs Raw"), (delta_last, f"Final Layer (L{num_layers}) Δ vs Raw"))
        ):
            ax = axes[r_idx, c_idx]
            finite_vals = mat[np.isfinite(mat)]
            vlim = max(0.01, float(np.max(np.abs(finite_vals)))) if finite_vals.size > 0 else 0.01
            im = ax.imshow(mat, cmap=cmap, vmin=-vlim, vmax=vlim, aspect="auto")
            ax.set_title(f"{ed.IMAGE_REP_LABELS[img_rep]} — {mode_title}", fontsize=10.5)
            ax.set_xticks(np.arange(n_t + 1))
            ax.set_xticklabels(col_labels, rotation=24, ha="right", fontsize=8.5)
            ax.set_yticks(np.arange(n_v))
            ax.set_yticklabels(row_labels, fontsize=9)
            ax.axvline(n_t - 0.5, color="#222222", linewidth=1.4)

            for i in range(n_v):
                for j in range(n_t + 1):
                    val = float(mat[i, j])
                    if np.isnan(val):
                        ax.text(j, i, "—", ha="center", va="center", color="#6b7280", fontsize=8.5)
                    else:
                        txt_color = "white" if abs(val) > 0.60 * vlim else "#111111"
                        ax.text(j, i, f"{val:+.3f}", ha="center", va="center", color=txt_color, fontsize=8.0)

            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="Score Δ vs Raw")

    fig.suptitle(f"{title_prefix}: Post-Processing Gain vs Raw — {score_title} (— = Reused)", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _render_comparison_plots(
    comp_dir: Path,
    rep: str,
    prefix: str,
    variants: list[str],
    geometry_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    results_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    ks: list[int],
    ret_ks: list[int],
    shots: list[int],
    num_layers: int,
    title_prefix: str,
    token_types: tuple[str, ...] | list[str] = TOKEN_TYPES,
    image_rep_names: tuple[str, ...] | list[str] = ed.IMAGE_REP_NAMES,
) -> None:
    """Render all cross-ablation comparison plots for one hook point."""
    comp_dir.mkdir(parents=True, exist_ok=True)
    _plot_anisotropy_by_variant(
        comp_dir / f"{prefix}01_anisotropy_by_variant.png",
        geometry_by_variant=geometry_by_variant,
        variants=variants,
        num_layers=num_layers,
        title_prefix=title_prefix,
        token_types=token_types,
    )
    for sc in ("accuracy", "weighted_f1", "tail_f1"):
        _plot_ablation_curves_classification(
            comp_dir / f"{prefix}02_ablation_curves_{sc}.png",
            results_by_variant=results_by_variant,
            variants=variants,
            score_type=sc,
            ks=ks,
            shots=shots,
            num_layers=num_layers,
            title_prefix=title_prefix,
            image_rep_names=image_rep_names,
        )
    _plot_ablation_curves_retrieval(
        comp_dir / f"{prefix}02_ablation_curves_retrieval.png",
        results_by_variant=results_by_variant,
        variants=variants,
        ret_ks=ret_ks,
        num_layers=num_layers,
        title_prefix=title_prefix,
        image_rep_names=image_rep_names,
    )
    if "raw" in results_by_variant and len(variants) > 1:
        for sc in ("accuracy", "weighted_f1", "tail_f1", "retrieval"):
            _plot_ablation_delta_heatmap(
                comp_dir / f"{prefix}03_ablation_delta_heatmap_{sc}.png",
                results_by_variant=results_by_variant,
                variants=variants,
                score_type=sc,
                ks=ks,
                ret_ks=ret_ks,
                shots=shots,
                num_layers=num_layers,
                title_prefix=title_prefix,
                image_rep_names=image_rep_names,
            )


def _format_ablation_report(
    dataset_name: str,
    model_name: str,
    label_key: str,
    reps: list[str],
    variants: list[str],
    geometry_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]],
    results_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]],
    ks: list[int],
    ret_ks: list[int],
    shots: list[int],
    num_layers: int,
    abtt_k: int,
    whitening_beta: float,
    whitening_eps: float,
    std_eps: float,
    pca_dim: int = DEFAULT_PCA_DIM,
    token_types: tuple[str, ...] | list[str] = TOKEN_TYPES,
    image_rep_names: tuple[str, ...] | list[str] = ed.IMAGE_REP_NAMES,
) -> str:
    """Build concise side-by-side text report across ablation variants."""
    lines: list[str] = [
        f"Anisotropy Post-Processing Ablation Report | dataset={dataset_name} | model={model_name} | "
        f"label_key={label_key} | variants={variants} | abtt_k={abtt_k} | pca_dim={pca_dim} | "
        f"whitening_beta={whitening_beta} | whitening_eps={whitening_eps} | std_eps={std_eps}",
        "",
    ]

    for rep in reps:
        lines.append("=" * 108)
        lines.append(f"REPRESENTATION: {rep}")
        lines.append("=" * 108)
        prev_l = max(1, num_layers - 1)
        for m_key, m_title in (
            ("anisotropy", "Test Set Anisotropy Summary"),
            ("powerlaw_alpha", "Test Set Power-Law Exponent α̂ Summary"),
            ("effective_rank", "Test Set Effective Rank Summary"),
        ):
            lines.append(f"{m_title} (Mean / L{prev_l} / L{num_layers}):")
            for tok in token_types:
                parts = []
                for v in variants:
                    arr = geometry_all[rep][v][tok][m_key]
                    prev_s = f"{arr[-2]:.3f}" if num_layers >= 2 else "n/a"
                    parts.append(f"{v}: mean={arr.mean():.3f}, L{prev_l}={prev_s}, L{num_layers}={arr[-1]:.3f}")
                lines.append(f"  {tok:<10} | " + " | ".join(parts))

        for sc, sc_title in (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("tail_f1", "Tail-Class F1")):
            tasks: list[tuple[str, str, bool]] = (
                [(f"{k}-NN", f"knn_{k}_{sc}", False) for k in ks]
                + [("Linear", f"linear_{sc}", True), ("MLP", f"mlp_{sc}", True)]
                + [(f"{s}-Shot", f"fewshot_{s}_{sc}_mean", False) for s in shots]
            )
            lines.append("")
            lines.append(f"--- {sc_title} (Best Layer / Best Score [Last Layer L{num_layers}]) ---")
            for img_rep in image_rep_names:
                lines.append(f"  [{img_rep}]")
                hdr = f"  {'Variant':<18} " + " ".join(f"{t_lbl:>18}" for t_lbl, _, _ in tasks)
                lines.append(hdr)
                lines.append("  " + "-" * (len(hdr) - 2))
                for v in variants:
                    cells = []
                    for _, m_key, is_trained in tasks:
                        if is_trained and v not in TRAINED_PROBE_VARIANT_SET:
                            cells.append(f"{'(reused raw)':>18}")
                            continue
                        arr = results_all[rep][v][img_rep][m_key]
                        b_idx = int(np.argmax(arr))
                        b_sc = float(arr[b_idx])
                        l_sc = float(arr[-1])
                        cells.append(f"{f'L{b_idx + 1}:{b_sc:.3f}[{l_sc:.3f}]':>18}")
                    lines.append(f"  {VARIANT_LABELS[v]:<18} " + " ".join(cells))

        ret_tasks = [(f"P@{k}", f"ret_p_{k}") for k in ret_ks] + [(f"R@{k}", f"ret_r_{k}") for k in ret_ks]
        lines.append("")
        lines.append(f"--- k-NN Retrieval (Best Layer / Best Score [Last Layer L{num_layers}]) ---")
        for img_rep in image_rep_names:
            lines.append(f"  [{img_rep}]")
            hdr = f"  {'Variant':<18} " + " ".join(f"{t_lbl:>16}" for t_lbl, _ in ret_tasks)
            lines.append(hdr)
            lines.append("  " + "-" * (len(hdr) - 2))
            for v in variants:
                cells = []
                for _, m_key in ret_tasks:
                    arr = results_all[rep][v][img_rep][m_key]
                    b_idx = int(np.argmax(arr))
                    cells.append(f"{f'L{b_idx + 1}:{arr[b_idx]:.3f}[{arr[-1]:.3f}]':>16}")
                lines.append(f"  {VARIANT_LABELS[v]:<18} " + " ".join(cells))
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Orchestrator & Replot
# ---------------------------------------------------------------------------


def _backfill_geometry_metrics(
    features_dir: Path,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    reps: list[str],
    variants: list[str],
    num_layers: int,
    hparams: dict[str, Any],
    token_types: tuple[str, ...] | list[str] = TOKEN_TYPES,
) -> dict[str, dict[str, dict[str, dict[str, np.ndarray]]]]:
    """Recompute test-set geometry curves (anisotropy, powerlaw_alpha, effective_rank) from saved features."""
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Cannot backfill spectral geometry: missing features_dir '{features_dir}'.")
    abtt_k = int(hparams["abtt_k"])
    whitening_beta = float(hparams["whitening_beta"])
    whitening_eps = float(hparams["whitening_eps"])
    std_eps = float(hparams["std_eps"])
    pca_dim = int(hparams["pca_dim"]) if "pca_dim" in hparams else DEFAULT_PCA_DIM
    has_reg = "reg" in token_types

    geometry_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {
        rep: {
            v: {
                tok: {mk: np.empty(num_layers, dtype=np.float64) for mk in GEOMETRY_METRICS}
                for tok in token_types
            }
            for v in variants
        }
        for rep in reps
    }

    for rep in reps:
        cls_mm = np.load(features_dir / f"cls_{rep}.npy", mmap_mode="r")
        patch_mm = np.load(features_dir / f"patch_mean_{rep}.npy", mmap_mode="r")
        reg_mm = np.load(features_dir / f"reg_{rep}.npy", mmap_mode="r") if has_reg else None
        try:
            for layer_idx in range(num_layers):
                cls_all = np.array(cls_mm[:, layer_idx, :], dtype=np.float32, copy=True)
                patch_all = np.array(patch_mm[:, layer_idx, :], dtype=np.float32, copy=True)
                tok_arrays: list[tuple[str, np.ndarray]] = [("cls", cls_all), ("patch_mean", patch_all)]
                if has_reg:
                    assert reg_mm is not None
                    reg_all = np.array(reg_mm[:, layer_idx, 0, :], dtype=np.float32, copy=True)
                    tok_arrays.append(("reg", reg_all))
                for v in variants:
                    for tok, arr_all in tok_arrays:
                        _, [te_cos_np] = fit_apply_single_token(
                            arr_all[train_idx],
                            [arr_all[test_idx]],
                            variant=v,
                            abtt_k=abtt_k,
                            whitening_beta=whitening_beta,
                            whitening_eps=whitening_eps,
                            std_eps=std_eps,
                            pca_dim=pca_dim,
                            pre_standardize=False,
                        )
                        gm = _compute_geometry_metrics(te_cos_np)
                        for mk in GEOMETRY_METRICS:
                            geometry_all[rep][v][tok][mk][layer_idx] = gm[mk]
        finally:
            del cls_mm
            del patch_mm
            if reg_mm is not None:
                del reg_mm

    return geometry_all


def replot_ablation_run(ablation_dir: Path) -> Path:
    """Regenerate all per-variant plots and comparison_plots/ from saved metrics and ablation_summary.json."""
    summary_path = ablation_dir / "ablation_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing ablation_summary.json in '{ablation_dir}'.")

    with summary_path.open("r", encoding="utf-8") as f:
        ab_sum = json.load(f)

    variants = [str(v) for v in ab_sum["variants"]]
    reps = [str(r) for r in ab_sum["representations"]]
    dataset_name = str(ab_sum["dataset_name"])
    model_name = str(ab_sum["model_name"])
    label_key = str(ab_sum["label_key"])
    class_names = [str(c) for c in ab_sum["class_names"]]
    rare_class_indices = np.asarray(ab_sum["rare_class_indices"], dtype=np.int64)
    ks = [int(k) for k in ab_sum["knn_ks"]]
    ret_ks = [int(k) for k in ab_sum["retrieval_ks"]]
    fewshot_cfg = ab_sum["fewshot_config"]
    shots = [int(s) for s in fewshot_cfg["shots"]]
    fewshot_seeds = int(fewshot_cfg["num_seeds"])
    num_layers = int(ab_sum["num_layers"])

    is_ttr = ("ttr" in ab_sum and bool(ab_sum["ttr"]))
    token_types = list(ALL_TOKEN_TYPES) if is_ttr else list(TOKEN_TYPES)
    image_reps = list(ed.ALL_IMAGE_REP_NAMES) if is_ttr else list(ed.IMAGE_REP_NAMES)

    results_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {r: {} for r in reps}
    geometry_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {r: {} for r in reps}
    variant_summaries: dict[str, dict[str, Any]] = {}
    need_backfill = False
    ref_train_idx: np.ndarray | None = None
    ref_test_idx: np.ndarray | None = None

    print(f"Replotting ablation run '{ablation_dir}'...")
    for v in variants:
        v_dir = ablation_dir / v
        ed.replot_from_run(v_dir)
        with (v_dir / "summary.json").open("r", encoding="utf-8") as f:
            v_sum = json.load(f)
        variant_summaries[v] = v_sum
        pp = v_sum["postprocess"]
        if ("test_powerlaw_alpha" not in pp) or ("test_effective_rank" not in pp):
            need_backfill = True

        with np.load(v_dir / "metrics.npz", allow_pickle=False) as m:
            if ref_train_idx is None:
                ref_train_idx = np.asarray(m["train_idx"], dtype=np.int64)
                ref_test_idx = np.asarray(m["test_idx"], dtype=np.int64)
            for rep in reps:
                if not need_backfill:
                    geometry_all[rep][v] = {
                        tok: {
                            "anisotropy": np.asarray(pp["test_anisotropy"][rep][tok], dtype=np.float64),
                            "powerlaw_alpha": np.asarray(pp["test_powerlaw_alpha"][rep][tok], dtype=np.float64),
                            "effective_rank": np.asarray(pp["test_effective_rank"][rep][tok], dtype=np.float64),
                        }
                        for tok in token_types
                    }
                results_all[rep][v] = {}
                for img_rep in image_reps:
                    key_prefix = f"{rep}_{img_rep}_"
                    results_all[rep][v][img_rep] = {
                        k_name[len(key_prefix) :]: np.asarray(m[k_name])
                        for k_name in m.files
                        if k_name.startswith(key_prefix)
                    }

    if need_backfill:
        assert ref_train_idx is not None and ref_test_idx is not None
        print(f"Backfilling test powerlaw_alpha and effective_rank from '{ab_sum['features_dir']}'...")
        hparams = ab_sum["hyperparameters"]
        geometry_all = _backfill_geometry_metrics(
            features_dir=Path(ab_sum["features_dir"]),
            train_idx=ref_train_idx,
            test_idx=ref_test_idx,
            reps=reps,
            variants=variants,
            num_layers=num_layers,
            hparams=hparams,
            token_types=token_types,
        )
        for v in variants:
            v_dir = ablation_dir / v
            v_sum = variant_summaries[v]
            v_sum["postprocess"]["test_anisotropy"] = {
                rep: {tok: geometry_all[rep][v][tok]["anisotropy"].tolist() for tok in token_types}
                for rep in reps
            }
            v_sum["postprocess"]["test_powerlaw_alpha"] = {
                rep: {tok: geometry_all[rep][v][tok]["powerlaw_alpha"].tolist() for tok in token_types}
                for rep in reps
            }
            v_sum["postprocess"]["test_effective_rank"] = {
                rep: {tok: geometry_all[rep][v][tok]["effective_rank"].tolist() for tok in token_types}
                for rep in reps
            }
            tmp_v = v_dir / "summary.tmp.json"
            with tmp_v.open("w", encoding="utf-8") as f:
                json.dump(v_sum, f, indent=2, sort_keys=True)
                f.write("\n")
            os.replace(tmp_v, v_dir / "summary.json")

        ab_sum["test_anisotropy"] = {
            rep: {v: {tok: geometry_all[rep][v][tok]["anisotropy"].tolist() for tok in token_types} for v in variants}
            for rep in reps
        }
        ab_sum["test_powerlaw_alpha"] = {
            rep: {
                v: {tok: geometry_all[rep][v][tok]["powerlaw_alpha"].tolist() for tok in token_types}
                for v in variants
            }
            for rep in reps
        }
        ab_sum["test_effective_rank"] = {
            rep: {
                v: {tok: geometry_all[rep][v][tok]["effective_rank"].tolist() for tok in token_types}
                for v in variants
            }
            for rep in reps
        }
        tmp_ab = ablation_dir / "ablation_summary.tmp.json"
        with tmp_ab.open("w", encoding="utf-8") as f:
            json.dump(ab_sum, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_ab, summary_path)

        report_text = _format_ablation_report(
            dataset_name=dataset_name,
            model_name=model_name,
            label_key=label_key,
            reps=reps,
            variants=variants,
            geometry_all=geometry_all,
            results_all=results_all,
            ks=ks,
            ret_ks=ret_ks,
            shots=shots,
            num_layers=num_layers,
            abtt_k=int(hparams["abtt_k"]),
            whitening_beta=float(hparams["whitening_beta"]),
            whitening_eps=float(hparams["whitening_eps"]),
            std_eps=float(hparams["std_eps"]),
            pca_dim=int(hparams["pca_dim"]) if "pca_dim" in hparams else DEFAULT_PCA_DIM,
            token_types=token_types,
            image_rep_names=image_reps,
        )
        tmp_rep = ablation_dir / "ablation_report.tmp.txt"
        tmp_rep.write_text(report_text, encoding="utf-8")
        os.replace(tmp_rep, ablation_dir / "ablation_report.txt")

    comp_dir = ablation_dir / "comparison_plots"
    prefix_needed = len(reps) > 1
    for rep in reps:
        prefix = f"{rep}_" if prefix_needed else ""
        title_prefix = f"{dataset_name} ({model_name}, {label_key}, {rep})"
        _render_comparison_plots(
            comp_dir=comp_dir,
            rep=rep,
            prefix=prefix,
            variants=variants,
            geometry_by_variant=geometry_all[rep],
            results_by_variant=results_all[rep],
            ks=ks,
            ret_ks=ret_ks,
            shots=shots,
            num_layers=num_layers,
            title_prefix=title_prefix,
            token_types=token_types,
            image_rep_names=image_reps,
        )

    print(f"Replot complete in '{ablation_dir}'.")
    return ablation_dir


def run_ablation(
    features_dir: Path,
    meta_path: Path | None = None,
    label_key: str = "auto",
    output_dir: Path = ed.DEFAULT_OUTPUT_ROOT,
    run_name: str | None = None,
    representations: list[str] | None = None,
    variants: list[str] | None = None,
    abtt_k: int = DEFAULT_ABTT_K,
    whitening_beta: float = DEFAULT_WHITENING_BETA,
    whitening_eps: float = DEFAULT_WHITENING_EPS,
    std_eps: float = DEFAULT_STD_EPS,
    pca_dim: int = DEFAULT_PCA_DIM,
    knn_ks: list[int] | None = None,
    knn_temperature: float = ed.DEFAULT_KNN_TEMPERATURE,
    retrieval_ks: list[int] | None = None,
    logreg_c_grid: list[float] | None = None,
    mlp_hidden_dim: int = ed.DEFAULT_MLP_HIDDEN_DIM,
    mlp_dropout: float = ed.DEFAULT_MLP_DROPOUT,
    mlp_epochs: int = ed.DEFAULT_MLP_EPOCHS,
    mlp_lr: float = ed.DEFAULT_MLP_LR,
    mlp_weight_decay: float = ed.DEFAULT_MLP_WEIGHT_DECAY,
    mlp_batch_size: int = ed.DEFAULT_MLP_BATCH_SIZE,
    fewshot_shots: list[int] | None = None,
    fewshot_seeds: int = ed.DEFAULT_FEWSHOT_SEEDS,
    fewshot_c: float = ed.DEFAULT_FEWSHOT_C,
    rare_class_fraction: float = ed.DEFAULT_RARE_CLASS_FRACTION,
    knn_batch_size: int = ed.DEFAULT_KNN_BATCH_SIZE,
    seed: int = ed.DEFAULT_SEED,
    overwrite: bool = False,
    ttr: bool = False,
) -> Path:
    """Run individual-mode anisotropy post-processing ablations and save per-variant & comparison outputs."""
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Features directory '{features_dir}' does not exist.")
    if fewshot_seeds < 1 or mlp_epochs < 1 or knn_batch_size < 1:
        raise ValueError("fewshot_seeds, mlp_epochs, and knn_batch_size must be >= 1.")

    reps = ["block"] if representations is None else list(dict.fromkeys(representations))
    for rep in reps:
        if rep not in ed.REPRESENTATION_NAMES:
            raise ValueError(f"Unsupported representation '{rep}'. Expected {ed.REPRESENTATION_NAMES}.")
    token_types = list(ALL_TOKEN_TYPES) if ttr else list(TOKEN_TYPES)
    image_reps = list(ed.ALL_IMAGE_REP_NAMES) if ttr else list(ed.IMAGE_REP_NAMES)

    resolved_variants = list(ABLATION_VARIANTS) if variants is None else list(dict.fromkeys(variants))
    if not resolved_variants:
        raise ValueError("variants list must be non-empty.")
    for v in resolved_variants:
        if v not in ABLATION_VARIANTS:
            raise ValueError(f"Unsupported variant '{v}'. Expected {ABLATION_VARIANTS}.")

    ks = sorted(set(ed.DEFAULT_KNN_KS if knn_ks is None else knn_ks))
    ret_ks = sorted(set(ed.DEFAULT_RETRIEVAL_KS if retrieval_ks is None else retrieval_ks))
    c_grid = list(ed.DEFAULT_LOGREG_C_GRID if logreg_c_grid is None else logreg_c_grid)
    shots = sorted(set(ed.DEFAULT_FEWSHOT_SHOTS if fewshot_shots is None else fewshot_shots))

    ed.set_seed(seed)
    device = ed.get_device()
    manifest = ed._load_manifest(features_dir)

    dataset_name = str(manifest["dataset_name"])
    model_name = str(manifest["model_name"])
    num_samples = int(manifest["num_samples"])
    num_layers = int(manifest["num_layers"])
    embed_dim = int(manifest["embed_dim"])
    arrays_meta = manifest["arrays"]

    resolved_meta_path = meta_path if meta_path is not None else Path(manifest["dataset_dir"]) / "meta.npz"
    labels, class_names, groups, group_key, resolved_label_key, default_label_key = ed.load_labels_and_groups(
        meta_path=resolved_meta_path,
        label_key=label_key,
        expected_num_samples=num_samples,
    )
    num_classes = len(class_names)

    for rep in reps:
        for tok in TOKEN_TYPES:
            fpath = features_dir / f"{tok}_{rep}.npy"
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing required feature array '{fpath}'.")
            arr = np.load(fpath, mmap_mode="r")
            try:
                if arr.shape != (num_samples, num_layers, embed_dim):
                    raise ValueError(
                        f"Array '{fpath}' has shape {arr.shape}, expected {(num_samples, num_layers, embed_dim)}."
                    )
            finally:
                del arr

        if ttr:
            reg_key = f"reg_{rep}"
            if reg_key not in arrays_meta:
                raise KeyError(f"Manifest 'arrays' in '{features_dir}' is missing '{reg_key}' required by --ttr.")
            reg_path = features_dir / f"{reg_key}.npy"
            if not reg_path.is_file():
                raise FileNotFoundError(f"Missing required TTR register array '{reg_path}'.")
            reg_arr = np.load(reg_path, mmap_mode="r")
            try:
                expected_reg_shape = (num_samples, num_layers, 1, embed_dim)
                if reg_arr.shape != expected_reg_shape:
                    raise ValueError(
                        f"Array '{reg_path}' has shape {reg_arr.shape}, expected {expected_reg_shape}."
                    )
            finally:
                del reg_arr

    train_idx, test_idx, train_fit_idx, val_idx = ed.make_leak_free_splits(labels, groups, seed=seed)
    y_train_full = labels[train_idx]
    y_test = labels[test_idx]
    y_train_fit = labels[train_fit_idx]
    y_val = labels[val_idx]
    rare_class_indices = ed.select_rare_classes(
        y_train_full, num_classes=num_classes, rare_fraction=rare_class_fraction
    )

    default_suffix = (
        "anisotropy_ablation"
        if resolved_label_key == default_label_key
        else f"anisotropy_ablation_{resolved_label_key}"
    )
    resolved_run_name = run_name if run_name is not None else f"{dataset_name}_{model_name}_{default_suffix}"
    ablation_dir = output_dir / resolved_run_name

    ablation_summary_path = ablation_dir / "ablation_summary.json"
    ablation_report_path = ablation_dir / "ablation_report.txt"
    if not overwrite and (ablation_summary_path.exists() or ablation_report_path.exists()):
        raise FileExistsError(f"Ablation outputs already exist in '{ablation_dir}'. Pass --overwrite to replace.")
    for v in resolved_variants:
        v_dir = ablation_dir / v
        if not overwrite and ((v_dir / "metrics.npz").exists() or (v_dir / "summary.json").exists()):
            raise FileExistsError(f"Variant output already exists in '{v_dir}'. Pass --overwrite to replace.")

    ablation_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = ablation_dir / "comparison_plots"
    comp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Running anisotropy post-processing ablation on '{dataset_name}' / '{model_name}' "
        f"(N={num_samples}, L={num_layers}, D={embed_dim}, C={num_classes}, label_key={resolved_label_key}, "
        f"ttr={ttr}, variants={resolved_variants}) -> '{ablation_dir}' [device={device}]"
    )

    need_raw_trained = (
        ("raw" in resolved_variants)
        or ("centering" in resolved_variants)
        or ("standardization" in resolved_variants)
    )

    results_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {
        rep: {v: {} for v in resolved_variants} for rep in reps
    }
    geometry_all: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {
        rep: {
            v: {
                tok: {mk: np.empty(num_layers, dtype=np.float64) for mk in GEOMETRY_METRICS}
                for tok in token_types
            }
            for v in resolved_variants
        }
        for rep in reps
    }
    variant_npz_payloads: dict[str, dict[str, np.ndarray]] = {
        v: {
            "train_idx": train_idx,
            "test_idx": test_idx,
            "train_fit_idx": train_fit_idx,
            "val_idx": val_idx,
            "rare_class_indices": rare_class_indices,
            "class_names": np.array(class_names, dtype=np.str_),
        }
        for v in resolved_variants
    }

    tmp_ab_summary = ablation_dir / "ablation_summary.tmp.json"
    tmp_ab_report = ablation_dir / "ablation_report.tmp.txt"
    for tmp_p in (tmp_ab_summary, tmp_ab_report):
        if tmp_p.exists():
            tmp_p.unlink()

    try:
        for rep in reps:
            cls_mm = np.load(features_dir / f"cls_{rep}.npy", mmap_mode="r")
            patch_mm = np.load(features_dir / f"patch_mean_{rep}.npy", mmap_mode="r")
            reg_mm = np.load(features_dir / f"reg_{rep}.npy", mmap_mode="r") if ttr else None

            raw_trained_cache: dict[str, dict[str, np.ndarray]] = {}
            if need_raw_trained:
                for img_rep in image_reps:
                    raw_trained_cache[img_rep] = _allocate_rep_metrics(
                        num_layers=num_layers,
                        num_classes=num_classes,
                        ks=ks,
                        ret_ks=ret_ks,
                        shots=shots,
                        fewshot_seeds=fewshot_seeds,
                    )

            for v in resolved_variants:
                for img_rep in image_reps:
                    results_all[rep][v][img_rep] = _allocate_rep_metrics(
                        num_layers=num_layers,
                        num_classes=num_classes,
                        ks=ks,
                        ret_ks=ret_ks,
                        shots=shots,
                        fewshot_seeds=fewshot_seeds,
                    )

            try:
                for layer_idx in range(num_layers):
                    print(f"  [rep={rep}] Layer {layer_idx + 1}/{num_layers}...")
                    cls_all = np.array(cls_mm[:, layer_idx, :], dtype=np.float32, copy=True)
                    patch_all = np.array(patch_mm[:, layer_idx, :], dtype=np.float32, copy=True)
                    tok_arrays: list[tuple[str, np.ndarray]] = [("cls", cls_all), ("patch_mean", patch_all)]

                    tok_raw = {
                        "cls": {
                            "tr_full": torch.from_numpy(cls_all[train_idx]),
                            "te": torch.from_numpy(cls_all[test_idx]),
                            "tr_fit": torch.from_numpy(cls_all[train_fit_idx]),
                            "va": torch.from_numpy(cls_all[val_idx]),
                        },
                        "patch_mean": {
                            "tr_full": torch.from_numpy(patch_all[train_idx]),
                            "te": torch.from_numpy(patch_all[test_idx]),
                            "tr_fit": torch.from_numpy(patch_all[train_fit_idx]),
                            "va": torch.from_numpy(patch_all[val_idx]),
                        },
                    }
                    if ttr:
                        assert reg_mm is not None
                        reg_all = np.array(reg_mm[:, layer_idx, 0, :], dtype=np.float32, copy=True)
                        tok_arrays.append(("reg", reg_all))
                        tok_raw["reg"] = {
                            "tr_full": torch.from_numpy(reg_all[train_idx]),
                            "te": torch.from_numpy(reg_all[test_idx]),
                            "tr_fit": torch.from_numpy(reg_all[train_fit_idx]),
                            "va": torch.from_numpy(reg_all[val_idx]),
                        }

                    # Evaluate shared raw z-scored Linear/MLP baseline once per layer if needed
                    if need_raw_trained:
                        raw_reg_tuple = (
                            (
                                tok_raw["reg"]["tr_full"],
                                tok_raw["reg"]["te"],
                                tok_raw["reg"]["tr_fit"],
                                tok_raw["reg"]["va"],
                            )
                            if ttr
                            else None
                        )
                        for img_rep in image_reps:
                            x_tr_f, x_te_r, x_tr_fit, x_va_r = _combine_split_tuple(
                                (
                                    tok_raw["cls"]["tr_full"],
                                    tok_raw["cls"]["te"],
                                    tok_raw["cls"]["tr_fit"],
                                    tok_raw["cls"]["va"],
                                ),
                                (
                                    tok_raw["patch_mean"]["tr_full"],
                                    tok_raw["patch_mean"]["te"],
                                    tok_raw["patch_mean"]["tr_fit"],
                                    tok_raw["patch_mean"]["va"],
                                ),
                                img_rep=img_rep,
                                reg_tuple=raw_reg_tuple,
                            )
                            lin_m = ed.evaluate_linear_probe(
                                x_train_fit=x_tr_fit,
                                y_train_fit=y_train_fit,
                                x_val=x_va_r,
                                y_val=y_val,
                                x_train_full=x_tr_f,
                                y_train_full=y_train_full,
                                x_test=x_te_r,
                                y_test=y_test,
                                num_classes=num_classes,
                                rare_class_indices=rare_class_indices,
                                c_grid=c_grid,
                                device=device,
                                standardize=True,
                            )
                            rc = raw_trained_cache[img_rep]
                            rc["linear_accuracy"][layer_idx] = lin_m["accuracy"]
                            rc["linear_weighted_f1"][layer_idx] = lin_m["weighted_f1"]
                            rc["linear_tail_f1"][layer_idx] = lin_m["tail_f1"]
                            rc["linear_per_class_f1"][layer_idx] = lin_m["per_class_f1"]
                            rc["linear_best_c"][layer_idx] = lin_m["best_c"]

                            mlp_m = ed.evaluate_mlp_probe(
                                x_train_fit=x_tr_fit,
                                y_train_fit=y_train_fit,
                                x_val=x_va_r,
                                y_val=y_val,
                                x_test=x_te_r,
                                y_test=y_test,
                                num_classes=num_classes,
                                rare_class_indices=rare_class_indices,
                                hidden_dim=mlp_hidden_dim,
                                dropout=mlp_dropout,
                                epochs=mlp_epochs,
                                lr=mlp_lr,
                                weight_decay=mlp_weight_decay,
                                batch_size=mlp_batch_size,
                                seed=seed + layer_idx,
                                device=device,
                                standardize=True,
                            )
                            rc["mlp_accuracy"][layer_idx] = mlp_m["accuracy"]
                            rc["mlp_weighted_f1"][layer_idx] = mlp_m["weighted_f1"]
                            rc["mlp_tail_f1"][layer_idx] = mlp_m["tail_f1"]
                            rc["mlp_per_class_f1"][layer_idx] = mlp_m["per_class_f1"]

                    # Transform and evaluate each variant
                    for v in resolved_variants:
                        cos_tok: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                        trained_fit_tok: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                        trained_full_tok: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

                        for tok, arr_all in tok_arrays:
                            tr_cos_np, [te_cos_np] = fit_apply_single_token(
                                arr_all[train_idx],
                                [arr_all[test_idx]],
                                variant=v,
                                abtt_k=abtt_k,
                                whitening_beta=whitening_beta,
                                whitening_eps=whitening_eps,
                                std_eps=std_eps,
                                pca_dim=pca_dim,
                                pre_standardize=False,
                            )
                            gm = _compute_geometry_metrics(te_cos_np)
                            for mk in GEOMETRY_METRICS:
                                geometry_all[rep][v][tok][mk][layer_idx] = gm[mk]
                            cos_tok[tok] = (torch.from_numpy(tr_cos_np), torch.from_numpy(te_cos_np))

                            if v in ("abtt", "soft_whitening", "pca_truncation", "pca_soft_whitening"):
                                fit_tr_np, [va_np, te_fit_np] = fit_apply_single_token(
                                    arr_all[train_fit_idx],
                                    [arr_all[val_idx], arr_all[test_idx]],
                                    variant=v,
                                    abtt_k=abtt_k,
                                    whitening_beta=whitening_beta,
                                    whitening_eps=whitening_eps,
                                    std_eps=std_eps,
                                    pca_dim=pca_dim,
                                    pre_standardize=True,
                                )
                                full_tr_np, [te_full_np] = fit_apply_single_token(
                                    arr_all[train_idx],
                                    [arr_all[test_idx]],
                                    variant=v,
                                    abtt_k=abtt_k,
                                    whitening_beta=whitening_beta,
                                    whitening_eps=whitening_eps,
                                    std_eps=std_eps,
                                    pca_dim=pca_dim,
                                    pre_standardize=True,
                                )
                                trained_fit_tok[tok] = (
                                    torch.from_numpy(fit_tr_np),
                                    torch.from_numpy(va_np),
                                    torch.from_numpy(te_fit_np),
                                )
                                trained_full_tok[tok] = (
                                    torch.from_numpy(full_tr_np),
                                    torch.from_numpy(te_full_np),
                                )

                        eff_embed_dim = int(cos_tok["cls"][0].shape[1])
                        for img_rep in image_reps:
                            res_v = results_all[rep][v][img_rep]
                            x_tr_cos, x_te_cos = _combine_split_tuple(
                                cos_tok["cls"],
                                cos_tok["patch_mean"],
                                img_rep=img_rep,
                                reg_tuple=cos_tok["reg"] if ttr else None,
                            )

                            knn_ret = ed.evaluate_knn_and_retrieval(
                                x_train=x_tr_cos,
                                y_train=y_train_full,
                                x_test=x_te_cos,
                                y_test=y_test,
                                image_rep=img_rep,
                                embed_dim=eff_embed_dim,
                                num_classes=num_classes,
                                rare_class_indices=rare_class_indices,
                                knn_ks=ks,
                                retrieval_ks=ret_ks,
                                temperature=knn_temperature,
                                batch_size=knn_batch_size,
                                device=device,
                            )
                            for k in ks:
                                km = knn_ret["knn"][k]
                                res_v[f"knn_{k}_accuracy"][layer_idx] = km["accuracy"]
                                res_v[f"knn_{k}_weighted_f1"][layer_idx] = km["weighted_f1"]
                                res_v[f"knn_{k}_tail_f1"][layer_idx] = km["tail_f1"]
                                res_v[f"knn_{k}_per_class_f1"][layer_idx] = km["per_class_f1"]
                            for k in ret_ks:
                                res_v[f"ret_p_{k}"][layer_idx] = knn_ret["precision_at_k"][k]
                                res_v[f"ret_r_{k}"][layer_idx] = knn_ret["recall_at_k"][k]

                            fs_m = ed.evaluate_fewshot_probing(
                                x_train_full=x_tr_cos,
                                y_train_full=y_train_full,
                                x_test=x_te_cos,
                                y_test=y_test,
                                image_rep=img_rep,
                                embed_dim=eff_embed_dim,
                                num_classes=num_classes,
                                rare_class_indices=rare_class_indices,
                                shots=shots,
                                num_seeds=fewshot_seeds,
                                fewshot_c=fewshot_c,
                                base_seed=seed + 1000 * layer_idx,
                                device=device,
                            )
                            for k_shot in shots:
                                fm = fs_m[k_shot]
                                res_v[f"fewshot_{k_shot}_accuracy_seeds"][layer_idx] = fm["accuracy_seeds"]
                                res_v[f"fewshot_{k_shot}_weighted_f1_seeds"][layer_idx] = fm["weighted_f1_seeds"]
                                res_v[f"fewshot_{k_shot}_tail_f1_seeds"][layer_idx] = fm["tail_f1_seeds"]
                                res_v[f"fewshot_{k_shot}_accuracy_mean"][layer_idx] = float(fm["accuracy_mean"])
                                res_v[f"fewshot_{k_shot}_accuracy_std"][layer_idx] = float(fm["accuracy_std"])
                                res_v[f"fewshot_{k_shot}_weighted_f1_mean"][layer_idx] = float(fm["weighted_f1_mean"])
                                res_v[f"fewshot_{k_shot}_weighted_f1_std"][layer_idx] = float(fm["weighted_f1_std"])
                                res_v[f"fewshot_{k_shot}_tail_f1_mean"][layer_idx] = float(fm["tail_f1_mean"])
                                res_v[f"fewshot_{k_shot}_tail_f1_std"][layer_idx] = float(fm["tail_f1_std"])

                            if v in ("abtt", "soft_whitening", "pca_truncation", "pca_soft_whitening"):
                                x_fit_p, x_va_p, x_te_fit_p = _combine_split_tuple(
                                    trained_fit_tok["cls"],
                                    trained_fit_tok["patch_mean"],
                                    img_rep=img_rep,
                                    reg_tuple=trained_fit_tok["reg"] if ttr else None,
                                )
                                x_full_p, x_te_full_p = _combine_split_tuple(
                                    trained_full_tok["cls"],
                                    trained_full_tok["patch_mean"],
                                    img_rep=img_rep,
                                    reg_tuple=trained_full_tok["reg"] if ttr else None,
                                )
                                lin_m = ed.evaluate_linear_probe(
                                    x_train_fit=x_fit_p,
                                    y_train_fit=y_train_fit,
                                    x_val=x_va_p,
                                    y_val=y_val,
                                    x_train_full=x_full_p,
                                    y_train_full=y_train_full,
                                    x_test=x_te_full_p,
                                    y_test=y_test,
                                    num_classes=num_classes,
                                    rare_class_indices=rare_class_indices,
                                    c_grid=c_grid,
                                    device=device,
                                    standardize=False,
                                )
                                res_v["linear_accuracy"][layer_idx] = lin_m["accuracy"]
                                res_v["linear_weighted_f1"][layer_idx] = lin_m["weighted_f1"]
                                res_v["linear_tail_f1"][layer_idx] = lin_m["tail_f1"]
                                res_v["linear_per_class_f1"][layer_idx] = lin_m["per_class_f1"]
                                res_v["linear_best_c"][layer_idx] = lin_m["best_c"]

                                mlp_m = ed.evaluate_mlp_probe(
                                    x_train_fit=x_fit_p,
                                    y_train_fit=y_train_fit,
                                    x_val=x_va_p,
                                    y_val=y_val,
                                    x_test=x_te_fit_p,
                                    y_test=y_test,
                                    num_classes=num_classes,
                                    rare_class_indices=rare_class_indices,
                                    hidden_dim=mlp_hidden_dim,
                                    dropout=mlp_dropout,
                                    epochs=mlp_epochs,
                                    lr=mlp_lr,
                                    weight_decay=mlp_weight_decay,
                                    batch_size=mlp_batch_size,
                                    seed=seed + layer_idx,
                                    device=device,
                                    standardize=False,
                                )
                                res_v["mlp_accuracy"][layer_idx] = mlp_m["accuracy"]
                                res_v["mlp_weighted_f1"][layer_idx] = mlp_m["weighted_f1"]
                                res_v["mlp_tail_f1"][layer_idx] = mlp_m["tail_f1"]
                                res_v["mlp_per_class_f1"][layer_idx] = mlp_m["per_class_f1"]

                # Fill reused raw trained probes + store variant npz payloads
                for v in resolved_variants:
                    for img_rep in image_reps:
                        if v in ("raw", "centering", "standardization"):
                            _copy_trained_probe_metrics(raw_trained_cache[img_rep], results_all[rep][v][img_rep])
                        for m_name, arr in results_all[rep][v][img_rep].items():
                            variant_npz_payloads[v][f"{rep}_{img_rep}_{m_name}"] = arr
            finally:
                del cls_mm
                del patch_mm
                if reg_mm is not None:
                    del reg_mm

        # Save each variant's full downstream folder (compatible with eval_downstream / correlate / lodo)
        train_counts = np.bincount(y_train_full, minlength=num_classes)
        created_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        prefix_needed = len(reps) > 1

        for v in resolved_variants:
            v_dir = ablation_dir / v
            v_plots_dir = v_dir / "plots"
            v_dir.mkdir(parents=True, exist_ok=True)
            v_plots_dir.mkdir(parents=True, exist_ok=True)

            v_metrics_path = v_dir / "metrics.npz"
            v_summary_path = v_dir / "summary.json"
            v_tmp_metrics = v_dir / "metrics.tmp.npz"
            v_tmp_summary = v_dir / "summary.tmp.json"
            for tmp_p in (v_tmp_metrics, v_tmp_summary):
                if tmp_p.exists():
                    tmp_p.unlink()

            include_trained = v in TRAINED_PROBE_VARIANT_SET
            v_summary_reps: dict[str, Any] = {}
            for rep in reps:
                prefix = f"{rep}_" if prefix_needed else ""
                title_prefix = f"{dataset_name} ({model_name}, {resolved_label_key}, {rep}, {VARIANT_LABELS[v]})"
                ed._render_rep_plots(
                    plots_dir=v_plots_dir,
                    rep_results=results_all[rep][v],
                    prefix=prefix,
                    ks=ks,
                    ret_ks=ret_ks,
                    shots=shots,
                    fewshot_seeds=fewshot_seeds,
                    class_names=class_names,
                    rare_class_indices=rare_class_indices,
                    num_layers=num_layers,
                    title_prefix=title_prefix,
                    include_trained_probes=include_trained,
                    image_rep_names=image_reps,
                )
                v_summary_reps[rep] = _summarize_rep_results(
                    results_all[rep][v], ks=ks, shots=shots, image_rep_names=image_reps
                )

            v_summary: dict[str, Any] = {
                "run_name": f"{resolved_run_name}/{v}",
                "features_dir": str(features_dir),
                "meta_path": str(resolved_meta_path),
                "output_dir": str(v_dir),
                "dataset_name": dataset_name,
                "model_name": model_name,
                "ttr": bool(ttr),
                "label_key": resolved_label_key,
                "group_key": group_key,
                "num_samples": num_samples,
                "split_sizes": {
                    "train_full": int(len(train_idx)),
                    "train_fit": int(len(train_fit_idx)),
                    "val": int(len(val_idx)),
                    "test": int(len(test_idx)),
                },
                "num_classes": num_classes,
                "class_names": class_names,
                "rare_class_fraction": rare_class_fraction,
                "rare_class_indices": rare_class_indices.tolist(),
                "rare_class_names": [class_names[i] for i in rare_class_indices.tolist()],
                "train_class_counts": {class_names[i]: int(train_counts[i]) for i in range(num_classes)},
                "representations": reps,
                "image_representations": image_reps,
                "knn_ks": ks,
                "knn_temperature": knn_temperature,
                "retrieval_ks": ret_ks,
                "logreg_c_grid": c_grid,
                "mlp_config": {
                    "hidden_dim": mlp_hidden_dim,
                    "dropout": mlp_dropout,
                    "epochs": mlp_epochs,
                    "lr": mlp_lr,
                    "weight_decay": mlp_weight_decay,
                    "batch_size": mlp_batch_size,
                },
                "fewshot_config": {"shots": shots, "num_seeds": fewshot_seeds, "c": fewshot_c},
                "seed": seed,
                "created_at_utc": created_utc,
                "postprocess": {
                    "variant": v,
                    "mode": "individual",
                    "abtt_k": abtt_k,
                    "whitening_beta": whitening_beta,
                    "whitening_eps": whitening_eps,
                    "std_eps": std_eps,
                    "pca_dim": pca_dim,
                    "cosine_path_transform": v,
                    "trained_probe_path_transform": (
                        "z_score"
                        if v in ("raw", "centering", "standardization")
                        else f"z_score_then_{v}"
                    ),
                    "test_anisotropy": {
                        rep: {tok: geometry_all[rep][v][tok]["anisotropy"].tolist() for tok in token_types}
                        for rep in reps
                    },
                    "test_powerlaw_alpha": {
                        rep: {tok: geometry_all[rep][v][tok]["powerlaw_alpha"].tolist() for tok in token_types}
                        for rep in reps
                    },
                    "test_effective_rank": {
                        rep: {tok: geometry_all[rep][v][tok]["effective_rank"].tolist() for tok in token_types}
                        for rep in reps
                    },
                },
                "results": v_summary_reps,
            }
            if v in ("centering", "standardization"):
                v_summary["reused_trained_probes_from"] = "raw"

            try:
                np.savez(v_tmp_metrics, **variant_npz_payloads[v])
                with v_tmp_summary.open("w", encoding="utf-8") as f:
                    json.dump(v_summary, f, indent=2, sort_keys=True)
                    f.write("\n")
                os.replace(v_tmp_metrics, v_metrics_path)
                os.replace(v_tmp_summary, v_summary_path)
            except Exception as exc:
                print(f"Error saving variant '{v}' outputs to '{v_dir}': {exc}")
                traceback.print_exc()
                for tmp_p in (v_tmp_metrics, v_tmp_summary):
                    if tmp_p.exists():
                        tmp_p.unlink()
                raise

        # Render cross-ablation comparison plots + write report & summary
        for rep in reps:
            prefix = f"{rep}_" if prefix_needed else ""
            title_prefix = f"{dataset_name} ({model_name}, {resolved_label_key}, {rep})"
            _render_comparison_plots(
                comp_dir=comp_dir,
                rep=rep,
                prefix=prefix,
                variants=resolved_variants,
                geometry_by_variant=geometry_all[rep],
                results_by_variant=results_all[rep],
                ks=ks,
                ret_ks=ret_ks,
                shots=shots,
                num_layers=num_layers,
                title_prefix=title_prefix,
                token_types=token_types,
                image_rep_names=image_reps,
            )

        report_text = _format_ablation_report(
            dataset_name=dataset_name,
            model_name=model_name,
            label_key=resolved_label_key,
            reps=reps,
            variants=resolved_variants,
            geometry_all=geometry_all,
            results_all=results_all,
            ks=ks,
            ret_ks=ret_ks,
            shots=shots,
            num_layers=num_layers,
            abtt_k=abtt_k,
            whitening_beta=whitening_beta,
            whitening_eps=whitening_eps,
            std_eps=std_eps,
            pca_dim=pca_dim,
            token_types=token_types,
            image_rep_names=image_reps,
        )
        tmp_ab_report.write_text(report_text, encoding="utf-8")

        ab_summary: dict[str, Any] = {
            "run_name": resolved_run_name,
            "features_dir": str(features_dir),
            "meta_path": str(resolved_meta_path),
            "output_dir": str(ablation_dir),
            "dataset_name": dataset_name,
            "model_name": model_name,
            "ttr": bool(ttr),
            "label_key": resolved_label_key,
            "group_key": group_key,
            "num_samples": num_samples,
            "num_layers": num_layers,
            "embed_dim": embed_dim,
            "num_classes": num_classes,
            "class_names": class_names,
            "rare_class_indices": rare_class_indices.tolist(),
            "representations": reps,
            "token_types": token_types,
            "image_representations": image_reps,
            "variants": resolved_variants,
            "trained_probe_variants": [v for v in resolved_variants if v in TRAINED_PROBE_VARIANT_SET],
            "reused_trained_probe_variants": [v for v in resolved_variants if v not in TRAINED_PROBE_VARIANT_SET],
            "knn_ks": ks,
            "retrieval_ks": ret_ks,
            "fewshot_config": {"shots": shots, "num_seeds": fewshot_seeds, "c": fewshot_c},
            "hyperparameters": {
                "abtt_k": abtt_k,
                "whitening_beta": whitening_beta,
                "whitening_eps": whitening_eps,
                "std_eps": std_eps,
                "pca_dim": pca_dim,
            },
            "seed": seed,
            "created_at_utc": created_utc,
            "test_anisotropy": {
                rep: {
                    v: {tok: geometry_all[rep][v][tok]["anisotropy"].tolist() for tok in token_types}
                    for v in resolved_variants
                }
                for rep in reps
            },
            "test_powerlaw_alpha": {
                rep: {
                    v: {tok: geometry_all[rep][v][tok]["powerlaw_alpha"].tolist() for tok in token_types}
                    for v in resolved_variants
                }
                for rep in reps
            },
            "test_effective_rank": {
                rep: {
                    v: {tok: geometry_all[rep][v][tok]["effective_rank"].tolist() for tok in token_types}
                    for v in resolved_variants
                }
                for rep in reps
            },
            "variant_dirs": {v: str(ablation_dir / v) for v in resolved_variants},
        }
        with tmp_ab_summary.open("w", encoding="utf-8") as f:
            json.dump(ab_summary, f, indent=2, sort_keys=True)
            f.write("\n")

        os.replace(tmp_ab_report, ablation_report_path)
        os.replace(tmp_ab_summary, ablation_summary_path)
    except Exception as exc:
        print(f"Error running anisotropy ablation for '{features_dir}': {exc}")
        traceback.print_exc()
        for tmp_p in (tmp_ab_report, tmp_ab_summary):
            if tmp_p.exists():
                tmp_p.unlink()
        raise

    print(f"Anisotropy ablation complete. Saved variants, comparison plots, and report to '{ablation_dir}'.")
    return ablation_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run individual training-free anisotropy post-processing ablations "
            "(raw, centering, abtt, standardization, soft_whitening, pca_truncation, pca_soft_whitening) across downstream tasks."
        )
    )
    parser.add_argument("--features-dir", type=Path, default=None, help="Extracted feature directory.")
    parser.add_argument(
        "--replot-dir",
        type=Path,
        default=None,
        help="Regenerate per-variant and comparison plots from an existing ablation run directory.",
    )
    parser.add_argument(
        "--meta-path",
        type=Path,
        default=None,
        help="Path to dataset meta.npz (defaults to <manifest['dataset_dir']>/meta.npz).",
    )
    parser.add_argument(
        "--label-key",
        type=str,
        choices=ed.LABEL_KEYS,
        default="auto",
        help="Label key in meta.npz (default: auto -> labels_fine if present, else labels).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ed.DEFAULT_OUTPUT_ROOT,
        help=f"Root directory for ablation output folder (default: {ed.DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Subfolder name under --output-dir (default: <dataset>_<model>_anisotropy_ablation).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=ed.REPRESENTATION_NAMES,
        default=["block"],
        help="Hook point outputs to evaluate (default: block).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=ABLATION_VARIANTS,
        default=list(ABLATION_VARIANTS),
        help=(
            "Post-processing variants to evaluate (default: raw centering abtt standardization "
            "soft_whitening pca_truncation pca_soft_whitening)."
        ),
    )
    parser.add_argument("--abtt-k", type=int, default=DEFAULT_ABTT_K, help=f"Top PCs removed in ABTT (default: {DEFAULT_ABTT_K}).")
    parser.add_argument("--whitening-beta", type=float, default=DEFAULT_WHITENING_BETA, help=f"Soft whitening power beta (default: {DEFAULT_WHITENING_BETA}).")
    parser.add_argument("--whitening-eps", type=float, default=DEFAULT_WHITENING_EPS, help=f"Soft whitening epsilon (default: {DEFAULT_WHITENING_EPS}).")
    parser.add_argument("--std-eps", type=float, default=DEFAULT_STD_EPS, help=f"Minimum std floor before fallback 1.0 (default: {DEFAULT_STD_EPS}).")
    parser.add_argument("--pca-dim", type=int, default=DEFAULT_PCA_DIM, help=f"Retained PCs for pca_truncation and pca_soft_whitening (default: {DEFAULT_PCA_DIM}).")
    parser.add_argument("--knn-ks", nargs="+", type=int, default=list(ed.DEFAULT_KNN_KS), help="k-NN classifier k values (default: 1 20).")
    parser.add_argument("--knn-temperature", type=float, default=ed.DEFAULT_KNN_TEMPERATURE, help="Weighted k-NN softmax temperature.")
    parser.add_argument("--retrieval-ks", nargs="+", type=int, default=list(ed.DEFAULT_RETRIEVAL_KS), help="k-NN retrieval k values (default: 1 5 10 20).")
    parser.add_argument("--logreg-c-grid", nargs="+", type=float, default=list(ed.DEFAULT_LOGREG_C_GRID), help="L2 Logistic Regression C grid.")
    parser.add_argument("--mlp-hidden-dim", type=int, default=ed.DEFAULT_MLP_HIDDEN_DIM, help="MLP hidden layer width.")
    parser.add_argument("--mlp-dropout", type=float, default=ed.DEFAULT_MLP_DROPOUT, help="MLP dropout probability.")
    parser.add_argument("--mlp-epochs", type=int, default=ed.DEFAULT_MLP_EPOCHS, help="MLP training epochs.")
    parser.add_argument("--mlp-lr", type=float, default=ed.DEFAULT_MLP_LR, help="MLP AdamW learning rate.")
    parser.add_argument("--mlp-weight-decay", type=float, default=ed.DEFAULT_MLP_WEIGHT_DECAY, help="MLP AdamW weight decay.")
    parser.add_argument("--mlp-batch-size", type=int, default=ed.DEFAULT_MLP_BATCH_SIZE, help="MLP training batch size.")
    parser.add_argument("--fewshot-shots", nargs="+", type=int, default=list(ed.DEFAULT_FEWSHOT_SHOTS), help="Few-shot labeled cells per class (default: 5 20).")
    parser.add_argument("--fewshot-seeds", type=int, default=ed.DEFAULT_FEWSHOT_SEEDS, help="Number of random few-shot seeds (default: 10).")
    parser.add_argument("--fewshot-c", type=float, default=ed.DEFAULT_FEWSHOT_C, help="Few-shot logistic regression L2 C.")
    parser.add_argument("--rare-class-fraction", type=float, default=ed.DEFAULT_RARE_CLASS_FRACTION, help="Bottom fraction of classes treated as rare/tail (default: 0.25).")
    parser.add_argument("--knn-batch-size", type=int, default=ed.DEFAULT_KNN_BATCH_SIZE, help="Query batch size for k-NN cosine similarity.")
    parser.add_argument("--seed", type=int, default=ed.DEFAULT_SEED, help="Global random seed (default: 42).")
    parser.add_argument(
        "--ttr",
        action="store_true",
        help="Enable Test-Time Register mode: require reg_{rep}.npy in --features-dir and include REG in all ablations, reports, and plots.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing ablation output files if present.")

    args = parser.parse_args(argv)
    if args.replot_dir is not None:
        return args
    if args.features_dir is None:
        parser.error("--features-dir is required unless --replot-dir is provided.")
    return args


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.replot_dir is not None:
        replot_ablation_run(args.replot_dir)
        return
    run_ablation(
        features_dir=args.features_dir,
        meta_path=args.meta_path,
        label_key=args.label_key,
        output_dir=args.output_dir,
        run_name=args.run_name,
        representations=args.representations,
        variants=args.variants,
        abtt_k=args.abtt_k,
        whitening_beta=args.whitening_beta,
        whitening_eps=args.whitening_eps,
        std_eps=args.std_eps,
        pca_dim=args.pca_dim,
        knn_ks=args.knn_ks,
        knn_temperature=args.knn_temperature,
        retrieval_ks=args.retrieval_ks,
        logreg_c_grid=args.logreg_c_grid,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_dropout=args.mlp_dropout,
        mlp_epochs=args.mlp_epochs,
        mlp_lr=args.mlp_lr,
        mlp_weight_decay=args.mlp_weight_decay,
        mlp_batch_size=args.mlp_batch_size,
        fewshot_shots=args.fewshot_shots,
        fewshot_seeds=args.fewshot_seeds,
        fewshot_c=args.fewshot_c,
        rare_class_fraction=args.rare_class_fraction,
        knn_batch_size=args.knn_batch_size,
        seed=args.seed,
        overwrite=args.overwrite,
        ttr=args.ttr,
    )


if __name__ == "__main__":
    main()
