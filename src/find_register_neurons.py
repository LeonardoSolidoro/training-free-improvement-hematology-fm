#!/usr/bin/env python3
"""Calibrate test-time register neurons (Jiang et al., NeurIPS 2025) from an analysis run."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_downstream import LABEL_KEYS, load_labels_and_groups, make_leak_free_splits
from extract_layerwise import (
    DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    MemmapImageDataset,
    ModelSpec,
    get_device,
    load_backbone,
    set_seed,
)

DEFAULT_OUTPUT_ROOT = Path("/p/project1/hai_1421/solidoro1/results/runs")
DEFAULT_NUM_CALIBRATION_IMAGES: int = 1000
DEFAULT_TOP_K: int = 10
DEFAULT_JUMP_FACTOR: float = 2.0
DEFAULT_OUTLIER_RATIO_MIN: float = 3.0
DEFAULT_THRESHOLD_STD_MULT: float = 3.0
DEFAULT_BATCH_SIZE: int = 128
DEFAULT_NUM_WORKERS: int = 4
DEFAULT_SPLIT_SEED: int = 42
DEFAULT_CALIBRATION_SEED: int = 42
DEFAULT_LABEL_KEY: str = "auto"


def resolve_analysis_and_outlier_params(
    analysis_dir: Path,
    jump_factor: float,
    outlier_ratio_min: float,
    threshold_std_mult: float,
    top_layer_override_1based: int | None = None,
    norm_threshold_override: float | None = None,
    checkpoint_path_override: Path | None = None,
    dataset_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Load analysis run metadata and derive top_layer, peak_layer, and norm thresholds."""
    if not analysis_dir.is_dir():
        raise FileNotFoundError(f"Analysis directory '{analysis_dir}' does not exist.")
    summary_path = analysis_dir / "summary.json"
    metrics_path = analysis_dir / "metrics.npz"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json in '{analysis_dir}'.")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.npz in '{analysis_dir}'.")

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    features_dir = Path(str(summary["features_dir"]))
    dataset_name = str(summary["dataset_name"])
    model_name = str(summary["model_name"])
    num_samples = int(summary["num_samples"])
    num_layers = int(summary["num_layers"])
    num_patches = int(summary["num_patches"])
    embed_dim = int(summary["embed_dim"])

    manifest_path = features_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in features directory '{features_dir}'.")
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    checkpoint_path = (
        checkpoint_path_override
        if checkpoint_path_override is not None
        else Path(str(manifest["checkpoint_path"]))
    )
    dataset_dir = (
        dataset_dir_override
        if dataset_dir_override is not None
        else Path(str(manifest["dataset_dir"]))
    )
    image_size = int(manifest["image_size"])
    family = str(manifest["family"])
    num_register_tokens = int(manifest["num_register_tokens"])

    with np.load(metrics_path, allow_pickle=False) as m:
        required_keys = (
            "block_norm_patch_img_max_mean",
            "block_norm_patch_quantiles",
            "block_norm_patch_mean",
            "block_norm_patch_std",
        )
        for req_key in required_keys:
            if req_key not in m.files:
                raise KeyError(
                    f"Required metric '{req_key}' missing from '{metrics_path}'. "
                    f"If 'block_norm_patch_img_max_mean' is missing, run "
                    f"'python src/analyze_layerwise.py --replot-dir {analysis_dir}' first."
                )

        # img_max, median, patch_mean, patch_std shapes: (num_layers,)
        img_max = np.asarray(m["block_norm_patch_img_max_mean"], dtype=np.float64)
        median = np.asarray(m["block_norm_patch_quantiles"], dtype=np.float64)[:, 3]
        patch_mean = np.asarray(m["block_norm_patch_mean"], dtype=np.float64)
        patch_std = np.asarray(m["block_norm_patch_std"], dtype=np.float64)

    if img_max.shape != (num_layers,):
        raise ValueError(
            f"Expected shape ({num_layers},) for block_norm_patch_img_max_mean, got {img_max.shape}."
        )

    if jump_factor <= 1.0:
        raise ValueError(f"jump_factor must be > 1.0, got {jump_factor}.")
    if outlier_ratio_min <= 1.0:
        raise ValueError(f"outlier_ratio_min must be > 1.0, got {outlier_ratio_min}.")
    if threshold_std_mult <= 0.0:
        raise ValueError(f"threshold_std_mult must be > 0.0, got {threshold_std_mult}.")

    jump_ratios = [1.0] + [
        float(img_max[l] / max(img_max[l - 1], 1e-8)) for l in range(1, num_layers)
    ]
    outlier_ratios = [
        float(img_max[l] / max(median[l], 1e-8)) for l in range(num_layers)
    ]

    if top_layer_override_1based is not None:
        if not (1 <= top_layer_override_1based <= num_layers):
            raise ValueError(
                f"--top-layer must be in [1, {num_layers}], got {top_layer_override_1based}."
            )
        top_layer_0based = top_layer_override_1based - 1
        top_layer_source = "manual_override"
    else:
        detected: int | None = None
        for l in range(1, num_layers):
            if jump_ratios[l] >= jump_factor and outlier_ratios[l] >= outlier_ratio_min:
                detected = l
                break
        if detected is None:
            diag_lines = [
                f"  L{l + 1:02d}: img_max={img_max[l]:.2f}, median={median[l]:.2f}, "
                f"jump={jump_ratios[l]:.2f}x, ratio={outlier_ratios[l]:.2f}x"
                for l in range(num_layers)
            ]
            raise ValueError(
                "Could not auto-detect a jump in max patch norm matching "
                f"jump_factor>={jump_factor} and outlier_ratio_min>={outlier_ratio_min}.\n"
                + "\n".join(diag_lines)
                + "\nSpecify --top-layer explicitly or relax the detection thresholds."
            )
        top_layer_0based = detected
        top_layer_source = "auto_from_analysis_metrics"

    if norm_threshold_override is not None:
        if norm_threshold_override <= 0.0:
            raise ValueError(f"--norm-threshold must be > 0, got {norm_threshold_override}.")
        norm_threshold = float(norm_threshold_override)
        threshold_source = "manual_override"
    else:
        norm_threshold = float(
            patch_mean[top_layer_0based] + threshold_std_mult * patch_std[top_layer_0based]
        )
        threshold_source = f"analysis_mean_plus_{threshold_std_mult:g}_std"

    peak_layer_0based = int(np.argmax(img_max))
    peak_norm_threshold = float(
        patch_mean[peak_layer_0based] + threshold_std_mult * patch_std[peak_layer_0based]
    )

    return {
        "analysis_dir": analysis_dir,
        "features_dir": features_dir,
        "dataset_name": dataset_name,
        "model_name": model_name,
        "checkpoint_path": checkpoint_path,
        "dataset_dir": dataset_dir,
        "image_size": image_size,
        "family": family,
        "num_register_tokens": num_register_tokens,
        "num_samples": num_samples,
        "num_layers": num_layers,
        "num_patches": num_patches,
        "embed_dim": embed_dim,
        "top_layer_0based": top_layer_0based,
        "top_layer_1based": top_layer_0based + 1,
        "top_layer_source": top_layer_source,
        "top_layer_jump_ratio": jump_ratios[top_layer_0based],
        "top_layer_outlier_ratio": outlier_ratios[top_layer_0based],
        "top_layer_img_max_mean": float(img_max[top_layer_0based]),
        "top_layer_patch_mean": float(patch_mean[top_layer_0based]),
        "top_layer_patch_std": float(patch_std[top_layer_0based]),
        "norm_threshold": norm_threshold,
        "threshold_source": threshold_source,
        "peak_layer_0based": peak_layer_0based,
        "peak_layer_1based": peak_layer_0based + 1,
        "peak_layer_img_max_mean": float(img_max[peak_layer_0based]),
        "peak_layer_patch_mean": float(patch_mean[peak_layer_0based]),
        "peak_layer_patch_std": float(patch_std[peak_layer_0based]),
        "peak_norm_threshold": peak_norm_threshold,
    }


def select_calibration_indices(
    dataset_dir: Path,
    label_key: str,
    expected_num_samples: int,
    split_seed: int,
    calibration_seed: int,
    num_calibration_images: int,
) -> tuple[np.ndarray, int, int, str | None, str]:
    """Sample a leak-free unlabeled calibration subset strictly inside the training split."""
    if num_calibration_images < 1:
        raise ValueError(f"num_calibration_images must be >= 1, got {num_calibration_images}.")

    meta_path = dataset_dir / "meta.npz"
    labels, _, groups, group_key, resolved_label_key, _ = load_labels_and_groups(
        meta_path=meta_path,
        label_key=label_key,
        expected_num_samples=expected_num_samples,
    )
    train_idx, test_idx, _, _ = make_leak_free_splits(
        labels=labels,
        groups=groups,
        seed=split_seed,
    )

    n_cal = min(num_calibration_images, len(train_idx))
    rng = np.random.default_rng(calibration_seed)
    chosen = rng.choice(train_idx, size=n_cal, replace=False)
    cal_idx = np.sort(chosen.astype(np.int64))

    cal_set = set(cal_idx.tolist())
    test_set = set(test_idx.tolist())
    if not cal_set.isdisjoint(test_set):
        raise RuntimeError("Data leakage detected: calibration indices overlap with outer test split.")

    return cal_idx, len(train_idx), len(test_idx), group_key, resolved_label_key


class RegisterNeuronCalibrator:
    """Capture post-nonlinearity MLP activations up to top_layer and outlier patch norms."""

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec,
        top_layer_0based: int,
        peak_layer_0based: int,
    ) -> None:
        if not (0 <= top_layer_0based < spec.num_layers):
            raise ValueError(
                f"top_layer_0based={top_layer_0based} out of range [0, {spec.num_layers - 1}]."
            )
        if not (0 <= peak_layer_0based < spec.num_layers):
            raise ValueError(
                f"peak_layer_0based={peak_layer_0based} out of range [0, {spec.num_layers - 1}]."
            )

        self.model = model
        self.spec = spec
        self.top_layer_0based = top_layer_0based
        self.peak_layer_0based = peak_layer_0based
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._mlp_acts: dict[int, torch.Tensor] = {}
        self._top_patch_norms: torch.Tensor | None = None
        self._peak_patch_norms: torch.Tensor | None = None
        self._register_hooks()

    def __enter__(self) -> RegisterNeuronCalibrator:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks()

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _clear_buffers(self) -> None:
        self._mlp_acts.clear()
        self._top_patch_norms = None
        self._peak_patch_norms = None

    def _extract_patch_norms(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute L2 norms of patch tokens (B, P) from block output tokens (B, T, D)."""
        # tokens shape: (B, T, D)
        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor (B, T, D), got {tuple(tokens.shape)}.")
        expected_tokens = 1 + self.spec.num_register_tokens + self.spec.num_patches
        if tokens.shape[1] != expected_tokens or tokens.shape[2] != self.spec.embed_dim:
            raise ValueError(
                f"Unexpected token shape {tuple(tokens.shape)}; expected "
                f"(B, {expected_tokens}, {self.spec.embed_dim})."
            )
        # patch_toks shape: (B, P, D)
        patch_toks = tokens.detach().float()[:, 1 + self.spec.num_register_tokens :, :]
        # norms shape: (B, P)
        return torch.linalg.vector_norm(patch_toks, ord=2, dim=-1)

    def _get_blocks(self) -> list[nn.Module]:
        if self.spec.family == "dinov2":
            if getattr(self.model, "chunked_blocks", False):
                blocks = [
                    blk
                    for chunk in self.model.blocks
                    for blk in chunk
                    if not isinstance(blk, nn.Identity)
                ]
            else:
                blocks = list(self.model.blocks)
        elif self.spec.family == "torchvision_vit":
            blocks = list(self.model.encoder.layers)
        else:
            raise ValueError(f"Unsupported model family '{self.spec.family}'.")

        if len(blocks) != self.spec.num_layers:
            raise ValueError(f"Expected {self.spec.num_layers} blocks, found {len(blocks)}.")
        return blocks

    def _register_hooks(self) -> None:
        blocks = self._get_blocks()

        for layer_idx in range(self.top_layer_0based + 1):
            block = blocks[layer_idx]

            def make_act_hook(idx: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    # output shape: (B, T, D_mlp)
                    self._mlp_acts[idx] = output.detach()
                return _hook

            def make_pre_act_hook(idx: int):
                def _pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
                    # inputs[0] shape: (B, T, D_mlp)
                    self._mlp_acts[idx] = inputs[0].detach()
                return _pre_hook

            if self.spec.family == "dinov2":
                mlp = block.mlp
                if hasattr(mlp, "act"):
                    self._handles.append(mlp.act.register_forward_hook(make_act_hook(layer_idx)))
                elif hasattr(mlp, "w3"):
                    self._handles.append(mlp.w3.register_forward_pre_hook(make_pre_act_hook(layer_idx)))
                else:
                    raise TypeError(
                        f"Unsupported DINOv2 MLP module type at layer {layer_idx}: {type(mlp)}."
                    )
            elif self.spec.family == "torchvision_vit":
                mlp = block.mlp
                if not isinstance(mlp[1], nn.GELU):
                    raise TypeError(
                        f"Expected nn.GELU at block.mlp[1] for layer {layer_idx}, got {type(mlp[1])}."
                    )
                self._handles.append(mlp[1].register_forward_hook(make_act_hook(layer_idx)))

        def _top_block_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            self._top_patch_norms = self._extract_patch_norms(output)

        self._handles.append(blocks[self.top_layer_0based].register_forward_hook(_top_block_hook))

        if self.peak_layer_0based != self.top_layer_0based:
            def _peak_block_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                self._peak_patch_norms = self._extract_patch_norms(output)

            self._handles.append(
                blocks[self.peak_layer_0based].register_forward_hook(_peak_block_hook)
            )

    def calibrate(
        self,
        loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        norm_threshold: float,
        peak_norm_threshold: float,
        device: torch.device,
    ) -> dict[str, Any]:
        """Run calibration batches and accumulate post-nonlinearity activations on outlier vs normal patches."""
        n_layers_checked = self.top_layer_0based + 1
        outlier_act_sum: np.ndarray | None = None
        normal_act_sum: np.ndarray | None = None
        mlp_hidden_dim: int | None = None

        total_images = 0
        total_outlier_patches = 0
        total_normal_patches = 0
        total_peak_outlier_patches = 0
        total_top_and_peak_overlap = 0
        total_top_or_peak_union = 0

        outlier_norms_parts: list[np.ndarray] = []
        peak_norms_at_top_outliers_parts: list[np.ndarray] = []
        outliers_per_image_parts: list[np.ndarray] = []

        expected_tokens = 1 + self.spec.num_register_tokens + self.spec.num_patches
        non_blocking = device.type == "cuda"

        for _, images in loader:
            # images shape: (B, 3, image_size, image_size)
            batch_size = int(images.shape[0])
            total_images += batch_size

            self._clear_buffers()
            with torch.no_grad():
                self.model(images.to(device, non_blocking=non_blocking))

            if len(self._mlp_acts) != n_layers_checked:
                raise RuntimeError(
                    f"Incomplete MLP activation capture: {len(self._mlp_acts)}/{n_layers_checked} layers."
                )
            if self._top_patch_norms is None:
                raise RuntimeError(
                    f"Missing top-layer patch norms hook output at layer {self.top_layer_0based}."
                )

            top_norms = self._top_patch_norms
            if self.peak_layer_0based == self.top_layer_0based:
                peak_norms = top_norms
            else:
                if self._peak_patch_norms is None:
                    raise RuntimeError(
                        f"Missing peak-layer patch norms hook output at layer {self.peak_layer_0based}."
                    )
                peak_norms = self._peak_patch_norms

            # top_mask, peak_mask shapes: (B, P)
            top_mask = top_norms > norm_threshold
            peak_mask = peak_norms > peak_norm_threshold
            normal_mask = ~top_mask

            n_out = int(top_mask.sum().item())
            n_norm = int(normal_mask.sum().item())
            total_outlier_patches += n_out
            total_normal_patches += n_norm

            n_peak = int(peak_mask.sum().item())
            n_both = int((top_mask & peak_mask).sum().item())
            n_either = int((top_mask | peak_mask).sum().item())
            total_peak_outlier_patches += n_peak
            total_top_and_peak_overlap += n_both
            total_top_or_peak_union += n_either

            outliers_per_image_parts.append(top_mask.sum(dim=1).cpu().numpy().astype(np.int64))
            if n_out > 0:
                outlier_norms_parts.append(top_norms[top_mask].cpu().numpy().astype(np.float64))
                peak_norms_at_top_outliers_parts.append(
                    peak_norms[top_mask].cpu().numpy().astype(np.float64)
                )

            for layer_idx in range(n_layers_checked):
                act_all = self._mlp_acts[layer_idx]
                # act_all shape: (B, T, D_mlp)
                if act_all.ndim != 3 or act_all.shape[0] != batch_size or act_all.shape[1] != expected_tokens:
                    raise ValueError(
                        f"Unexpected MLP activation shape {tuple(act_all.shape)} at layer {layer_idx}; "
                        f"expected ({batch_size}, {expected_tokens}, D_mlp)."
                    )
                cur_hidden_dim = int(act_all.shape[2])
                if mlp_hidden_dim is None:
                    mlp_hidden_dim = cur_hidden_dim
                    outlier_act_sum = np.zeros((n_layers_checked, mlp_hidden_dim), dtype=np.float64)
                    normal_act_sum = np.zeros((n_layers_checked, mlp_hidden_dim), dtype=np.float64)
                elif cur_hidden_dim != mlp_hidden_dim:
                    raise ValueError(
                        f"Inconsistent MLP hidden dim across layers: expected {mlp_hidden_dim}, got {cur_hidden_dim}."
                    )

                # act_patches shape: (B, P, D_mlp)
                act_patches = act_all[:, 1 + self.spec.num_register_tokens :, :].float()
                if n_out > 0:
                    # outlier_vecs shape: (N_out_batch, D_mlp)
                    outlier_vecs = act_patches[top_mask]
                    outlier_act_sum[layer_idx] += (
                        outlier_vecs.sum(dim=0, dtype=torch.float64).cpu().numpy()
                    )
                if n_norm > 0:
                    normal_vecs = act_patches[normal_mask]
                    normal_act_sum[layer_idx] += (
                        normal_vecs.sum(dim=0, dtype=torch.float64).cpu().numpy()
                    )

        if mlp_hidden_dim is None or outlier_act_sum is None or normal_act_sum is None:
            raise RuntimeError("No calibration batches were processed.")

        outliers_per_image = (
            np.concatenate(outliers_per_image_parts, axis=0)
            if outliers_per_image_parts
            else np.empty(0, dtype=np.int64)
        )
        if total_outlier_patches == 0:
            raise RuntimeError(
                f"Found 0 outlier patches across {total_images} calibration images using "
                f"norm_threshold={norm_threshold:.4f} at layer {self.top_layer_0based + 1}. "
                f"Lower --norm-threshold or adjust --top-layer."
            )

        outlier_norms = np.concatenate(outlier_norms_parts, axis=0)
        peak_norms_at_top_outliers = np.concatenate(peak_norms_at_top_outliers_parts, axis=0)

        mean_outlier_act = outlier_act_sum / float(total_outlier_patches)
        if total_normal_patches > 0:
            mean_normal_act = normal_act_sum / float(total_normal_patches)
        else:
            mean_normal_act = np.zeros_like(mean_outlier_act)

        num_images_with_outliers = int((outliers_per_image > 0).sum())
        outlier_stats = {
            "num_calibration_images": total_images,
            "total_patch_tokens": total_images * self.spec.num_patches,
            "num_outlier_patches": total_outlier_patches,
            "num_normal_patches": total_normal_patches,
            "num_images_with_outliers": num_images_with_outliers,
            "fraction_images_with_outliers": float(num_images_with_outliers / max(total_images, 1)),
            "avg_outliers_per_image": float(total_outlier_patches / max(total_images, 1)),
            "max_outliers_per_image": int(outliers_per_image.max()) if len(outliers_per_image) > 0 else 0,
            "avg_norm": float(outlier_norms.mean()),
            "min_norm": float(outlier_norms.min()),
            "max_norm": float(outlier_norms.max()),
            "std_norm": float(outlier_norms.std()),
        }

        peak_persistence = {
            "peak_layer_0based": self.peak_layer_0based,
            "peak_layer_1based": self.peak_layer_0based + 1,
            "peak_norm_threshold": peak_norm_threshold,
            "num_peak_outlier_patches": total_peak_outlier_patches,
            "num_top_remaining_at_peak": total_top_and_peak_overlap,
            "fraction_top_remaining_at_peak": float(
                total_top_and_peak_overlap / float(total_outlier_patches)
            ),
            "iou_top_vs_peak": float(
                total_top_and_peak_overlap / float(max(total_top_or_peak_union, 1))
            ),
            "all_top_remain_at_peak": bool(total_top_and_peak_overlap == total_outlier_patches),
            "top_outliers_peak_norm_avg": float(peak_norms_at_top_outliers.mean()),
            "top_outliers_peak_norm_min": float(peak_norms_at_top_outliers.min()),
            "top_outliers_peak_norm_max": float(peak_norms_at_top_outliers.max()),
        }

        return {
            "mlp_hidden_dim": mlp_hidden_dim,
            "mean_outlier_act": mean_outlier_act,
            "mean_normal_act": mean_normal_act,
            "outlier_norms": outlier_norms,
            "outliers_per_image": outliers_per_image,
            "peak_norms_at_top_outliers": peak_norms_at_top_outliers,
            "outlier_stats": outlier_stats,
            "peak_persistence": peak_persistence,
        }


def select_top_register_neurons(
    mean_outlier_act: np.ndarray,
    mean_normal_act: np.ndarray,
    top_k: int,
) -> list[dict[str, Any]]:
    """Select the top_k (layer, neuron_index) pairs with highest mean activation on outliers."""
    # mean_outlier_act shape: (L_checked, D_mlp)
    if mean_outlier_act.ndim != 2 or mean_normal_act.shape != mean_outlier_act.shape:
        raise ValueError(
            f"Activation shape mismatch: {mean_outlier_act.shape} vs {mean_normal_act.shape}."
        )
    n_layers_checked, mlp_hidden_dim = mean_outlier_act.shape
    total_neurons = n_layers_checked * mlp_hidden_dim
    if not (1 <= top_k <= total_neurons):
        raise ValueError(f"top_k must be in [1, {total_neurons}], got {top_k}.")

    flat_scores = mean_outlier_act.ravel()
    # Deterministic descending sort (negate score; mergesort preserves layer/index order on exact ties)
    order = np.argsort(-flat_scores, kind="mergesort")[:top_k]

    selected: list[dict[str, Any]] = []
    for rank_idx, flat_idx in enumerate(order.tolist(), start=1):
        layer_0 = int(flat_idx // mlp_hidden_dim)
        neuron_idx = int(flat_idx % mlp_hidden_dim)
        out_act = float(mean_outlier_act[layer_0, neuron_idx])
        norm_act = float(mean_normal_act[layer_0, neuron_idx])
        selected.append(
            {
                "rank": rank_idx,
                "layer_0based": layer_0,
                "layer_1based": layer_0 + 1,
                "neuron_index": neuron_idx,
                "mean_outlier_activation": out_act,
                "mean_normal_activation": norm_act,
                "activation_diff": out_act - norm_act,
            }
        )
    return selected


def format_summary_text(payload: dict[str, Any]) -> str:
    """Format a clean human-readable calibration report."""
    os_stats = payload["outlier_stats"]
    pp = payload["peak_persistence"]
    neurons = payload["register_neurons"]

    lines: list[str] = [
        f"Test-Time Register Neuron Calibration Summary ({payload['dataset_name']} / {payload['model_name']})",
        "=" * 92,
        f"Analysis dir        : {payload['analysis_dir']}",
        f"Features dir        : {payload['features_dir']}",
        f"Dataset dir         : {payload['dataset_dir']}",
        f"Checkpoint path     : {payload['checkpoint_path']}",
        f"Split label key     : {payload['resolved_label_key']} (group_key={payload['group_key']})",
        f"Train/Test split    : {payload['num_train_samples']} train / {payload['num_test_samples']} test (split_seed={payload['split_seed']})",
        f"Calibration subset  : {os_stats['num_calibration_images']} unlabeled train images (calibration_seed={payload['calibration_seed']})",
        "",
        "Outlier Detection Configuration (from analysis run)",
        "-" * 92,
        (
            f"top_layer           : Layer {payload['top_layer_1based']} (0-based {payload['top_layer_0based']}) "
            f"[{payload['top_layer_source']}]"
        ),
        (
            f"  jump / ratio      : {payload['top_layer_jump_ratio']:.2f}x over L{payload['top_layer_1based'] - 1} | "
            f"{payload['top_layer_outlier_ratio']:.2f}x img_max/median | "
            f"analysis img_max_mean={payload['top_layer_img_max_mean']:.2f}"
        ),
        (
            f"norm_threshold      : {payload['norm_threshold']:.4f} [{payload['threshold_source']}] "
            f"(analysis patch mean={payload['top_layer_patch_mean']:.2f}, std={payload['top_layer_patch_std']:.2f})"
        ),
        "",
        f"Detected Outlier Patches at top_layer (Layer {payload['top_layer_1based']})",
        "-" * 92,
        (
            f"Outlier patches     : {os_stats['num_outlier_patches']} / {os_stats['total_patch_tokens']} "
            f"({100.0 * os_stats['num_outlier_patches'] / max(os_stats['total_patch_tokens'], 1):.3f}%)"
        ),
        (
            f"Images with >=1 out : {os_stats['num_images_with_outliers']} / {os_stats['num_calibration_images']} "
            f"({100.0 * os_stats['fraction_images_with_outliers']:.2f}%)"
        ),
        (
            f"Outliers per image  : avg={os_stats['avg_outliers_per_image']:.3f}, "
            f"max={os_stats['max_outliers_per_image']}"
        ),
        (
            f"Outlier patch norms : avg={os_stats['avg_norm']:.4f}, "
            f"min={os_stats['min_norm']:.4f}, "
            f"max={os_stats['max_norm']:.4f}, "
            f"std={os_stats['std_norm']:.4f}"
        ),
        "",
        f"Peak-Layer Outlier Persistence Check (Peak Layer {pp['peak_layer_1based']}, 0-based {pp['peak_layer_0based']})",
        "-" * 92,
        (
            f"Peak threshold      : {pp['peak_norm_threshold']:.4f} "
            f"(analysis img_max_mean={payload['peak_layer_img_max_mean']:.2f}, "
            f"mean={payload['peak_layer_patch_mean']:.2f}, std={payload['peak_layer_patch_std']:.2f})"
        ),
        (
            f"All top_layer outliers remain outliers at Layer {pp['peak_layer_1based']}? : "
            f"{'YES' if pp['all_top_remain_at_peak'] else 'NO'} "
            f"({pp['num_top_remaining_at_peak']} / {os_stats['num_outlier_patches']} = "
            f"{100.0 * pp['fraction_top_remaining_at_peak']:.2f}%)"
        ),
        (
            f"Peak outliers total : {pp['num_peak_outlier_patches']} | "
            f"IoU(top_layer vs Layer {pp['peak_layer_1based']}) = {pp['iou_top_vs_peak']:.4f}"
        ),
        (
            f"Layer {pp['peak_layer_1based']} norm at top_layer outlier positions : "
            f"avg={pp['top_outliers_peak_norm_avg']:.4f}, "
            f"min={pp['top_outliers_peak_norm_min']:.4f}, "
            f"max={pp['top_outliers_peak_norm_max']:.4f}"
        ),
        "",
        f"Top-{payload['top_k']} Register Neurons (MLP post-nonlinearity, layers 1..{payload['top_layer_1based']}, hidden_dim={payload['mlp_hidden_dim']})",
        "-" * 92,
        (
            f"{'Rank':>4}  {'Layer(1)':>8}  {'Layer(0)':>8}  {'Neuron':>8}  "
            f"{'OutlierAct':>12}  {'NormalAct':>12}  {'Diff':>12}"
        ),
    ]

    for row in neurons:
        lines.append(
            f"{row['rank']:>4}  {row['layer_1based']:>8}  {row['layer_0based']:>8}  "
            f"{row['neuron_index']:>8}  {row['mean_outlier_activation']:>12.6f}  "
            f"{row['mean_normal_activation']:>12.6f}  {row['activation_diff']:>12.6f}"
        )
    lines.append("")
    return "\n".join(lines)


def run_calibration(
    analysis_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    run_name: str | None = None,
    num_calibration_images: int = DEFAULT_NUM_CALIBRATION_IMAGES,
    top_k: int = DEFAULT_TOP_K,
    jump_factor: float = DEFAULT_JUMP_FACTOR,
    outlier_ratio_min: float = DEFAULT_OUTLIER_RATIO_MIN,
    threshold_std_mult: float = DEFAULT_THRESHOLD_STD_MULT,
    top_layer_override_1based: int | None = None,
    norm_threshold_override: float | None = None,
    checkpoint_path_override: Path | None = None,
    dataset_dir_override: Path | None = None,
    external_dinobloom_dir: Path = DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    label_key: str = DEFAULT_LABEL_KEY,
    split_seed: int = DEFAULT_SPLIT_SEED,
    calibration_seed: int = DEFAULT_CALIBRATION_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    overwrite: bool = False,
) -> Path:
    """Calibrate top_k register neurons and write structured results to a run directory."""
    set_seed(calibration_seed)

    cfg = resolve_analysis_and_outlier_params(
        analysis_dir=analysis_dir,
        jump_factor=jump_factor,
        outlier_ratio_min=outlier_ratio_min,
        threshold_std_mult=threshold_std_mult,
        top_layer_override_1based=top_layer_override_1based,
        norm_threshold_override=norm_threshold_override,
        checkpoint_path_override=checkpoint_path_override,
        dataset_dir_override=dataset_dir_override,
    )

    dataset_name = str(cfg["dataset_name"])
    model_name = str(cfg["model_name"])
    resolved_run_name = run_name if run_name else f"{dataset_name}_{model_name}_register_neurons"
    run_dir = output_dir / resolved_run_name
    final_json_path = run_dir / "register_neurons.json"
    final_npz_path = run_dir / "neuron_activations.npz"
    final_txt_path = run_dir / "summary.txt"

    if final_json_path.exists() and not overwrite:
        raise FileExistsError(
            f"Run output '{final_json_path}' already exists. Pass --overwrite or choose a different --run-name."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    cal_idx, n_train, n_test, group_key, resolved_label_key = select_calibration_indices(
        dataset_dir=cfg["dataset_dir"],
        label_key=label_key,
        expected_num_samples=cfg["num_samples"],
        split_seed=split_seed,
        calibration_seed=calibration_seed,
        num_calibration_images=num_calibration_images,
    )

    device = get_device()
    print(
        f"Calibrating register neurons for '{dataset_name}' ({model_name}) on {device} | "
        f"top_layer=L{cfg['top_layer_1based']} (0-based {cfg['top_layer_0based']}), "
        f"threshold={cfg['norm_threshold']:.4f}, peak_layer=L{cfg['peak_layer_1based']} "
        f"(peak_threshold={cfg['peak_norm_threshold']:.4f}), cal_images={len(cal_idx)}"
    )

    dataset = MemmapImageDataset(
        images_path=cfg["dataset_dir"] / "images.npy",
        image_size=cfg["image_size"],
    )
    if len(dataset) != cfg["num_samples"]:
        raise ValueError(
            f"Image count {len(dataset)} in '{cfg['dataset_dir'] / 'images.npy'}' "
            f"does not match analysis num_samples={cfg['num_samples']}."
        )

    cal_subset = Subset(dataset, cal_idx.tolist())
    loader = DataLoader(
        cal_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    model, spec = load_backbone(
        model_name=model_name,
        checkpoint_path=cfg["checkpoint_path"],
        external_dinobloom_dir=external_dinobloom_dir,
        image_size=cfg["image_size"],
    )
    model = model.to(device)
    model.eval()

    if spec.num_layers != cfg["num_layers"] or spec.num_patches != cfg["num_patches"]:
        raise ValueError(
            f"Backbone spec (layers={spec.num_layers}, patches={spec.num_patches}) does not match "
            f"analysis summary (layers={cfg['num_layers']}, patches={cfg['num_patches']})."
        )

    with RegisterNeuronCalibrator(
        model=model,
        spec=spec,
        top_layer_0based=cfg["top_layer_0based"],
        peak_layer_0based=cfg["peak_layer_0based"],
    ) as calibrator:
        cal_results = calibrator.calibrate(
            loader=loader,
            norm_threshold=cfg["norm_threshold"],
            peak_norm_threshold=cfg["peak_norm_threshold"],
            device=device,
        )

    top_neurons = select_top_register_neurons(
        mean_outlier_act=cal_results["mean_outlier_act"],
        mean_normal_act=cal_results["mean_normal_act"],
        top_k=top_k,
    )

    payload: dict[str, Any] = {
        "run_name": resolved_run_name,
        "dataset_name": dataset_name,
        "model_name": model_name,
        "family": spec.family,
        "checkpoint_path": str(cfg["checkpoint_path"]),
        "dataset_dir": str(cfg["dataset_dir"]),
        "features_dir": str(cfg["features_dir"]),
        "analysis_dir": str(cfg["analysis_dir"]),
        "image_size": spec.image_size,
        "num_layers": spec.num_layers,
        "embed_dim": spec.embed_dim,
        "num_heads": spec.num_heads,
        "num_patches": spec.num_patches,
        "num_register_tokens": spec.num_register_tokens,
        "mlp_hidden_dim": cal_results["mlp_hidden_dim"],
        "resolved_label_key": resolved_label_key,
        "group_key": group_key,
        "num_train_samples": n_train,
        "num_test_samples": n_test,
        "split_seed": split_seed,
        "calibration_seed": calibration_seed,
        "top_layer_0based": cfg["top_layer_0based"],
        "top_layer_1based": cfg["top_layer_1based"],
        "top_layer_source": cfg["top_layer_source"],
        "top_layer_jump_ratio": cfg["top_layer_jump_ratio"],
        "top_layer_outlier_ratio": cfg["top_layer_outlier_ratio"],
        "top_layer_img_max_mean": cfg["top_layer_img_max_mean"],
        "top_layer_patch_mean": cfg["top_layer_patch_mean"],
        "top_layer_patch_std": cfg["top_layer_patch_std"],
        "norm_threshold": cfg["norm_threshold"],
        "threshold_source": cfg["threshold_source"],
        "peak_layer_img_max_mean": cfg["peak_layer_img_max_mean"],
        "peak_layer_patch_mean": cfg["peak_layer_patch_mean"],
        "peak_layer_patch_std": cfg["peak_layer_patch_std"],
        "top_k": top_k,
        "outlier_stats": cal_results["outlier_stats"],
        "peak_persistence": cal_results["peak_persistence"],
        "register_neurons": top_neurons,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    summary_text = format_summary_text(payload)

    tmp_json_path = run_dir / "register_neurons.tmp.json"
    tmp_npz_path = run_dir / "neuron_activations.tmp.npz"
    tmp_txt_path = run_dir / "summary.tmp.txt"

    try:
        with tmp_json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")

        np.savez_compressed(
            tmp_npz_path,
            mean_outlier_act=cal_results["mean_outlier_act"],
            mean_normal_act=cal_results["mean_normal_act"],
            calibration_indices=cal_idx,
            outlier_norms=cal_results["outlier_norms"],
            outliers_per_image=cal_results["outliers_per_image"],
            peak_norms_at_top_outliers=cal_results["peak_norms_at_top_outliers"],
        )

        with tmp_txt_path.open("w", encoding="utf-8") as f:
            f.write(summary_text)

        os.replace(tmp_json_path, final_json_path)
        os.replace(tmp_npz_path, final_npz_path)
        os.replace(tmp_txt_path, final_txt_path)
    except Exception as exc:
        print(f"Error saving register neuron calibration outputs to '{run_dir}': {exc}")
        traceback.print_exc()
        for tmp_path in (tmp_json_path, tmp_npz_path, tmp_txt_path):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(summary_text)
    print(f"Saved calibration run to '{run_dir}'.")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate top_k test-time register neurons (Jiang et al., NeurIPS 2025) "
            "using unlabeled training images and outlier statistics from an analysis run."
        )
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        required=True,
        help="Folder containing summary.json and metrics.npz produced by src/analyze_layerwise.py.",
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
        help="Optional run folder name (default: <dataset_name>_<model_name>_register_neurons).",
    )
    parser.add_argument(
        "--num-calibration-images",
        type=int,
        default=DEFAULT_NUM_CALIBRATION_IMAGES,
        help=f"Number of unlabeled training images for calibration (default: {DEFAULT_NUM_CALIBRATION_IMAGES}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top register neurons to select (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--jump-factor",
        type=float,
        default=DEFAULT_JUMP_FACTOR,
        help=f"Min layer-to-layer jump in img_max_mean to detect top_layer (default: {DEFAULT_JUMP_FACTOR}).",
    )
    parser.add_argument(
        "--outlier-ratio-min",
        type=float,
        default=DEFAULT_OUTLIER_RATIO_MIN,
        help=f"Min img_max_mean / median ratio at top_layer (default: {DEFAULT_OUTLIER_RATIO_MIN}).",
    )
    parser.add_argument(
        "--threshold-std-mult",
        type=float,
        default=DEFAULT_THRESHOLD_STD_MULT,
        help=f"Std multiplier for outlier norm threshold mean + k*std (default: {DEFAULT_THRESHOLD_STD_MULT}).",
    )
    parser.add_argument(
        "--top-layer",
        type=int,
        default=None,
        help="Optional 1-based override for top_layer (default: auto-detected from analysis metrics.npz).",
    )
    parser.add_argument(
        "--norm-threshold",
        type=float,
        default=None,
        help="Optional override for patch L2 norm threshold (default: analysis mean + k*std at top_layer).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional override for model checkpoint path (default: read from features manifest.json).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional override for preprocessed dataset directory (default: read from features manifest.json).",
    )
    parser.add_argument(
        "--external-dinobloom-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_DINOBLOOM_DIR,
        help=f"Path to cloned DinoBloom repository (default: {DEFAULT_EXTERNAL_DINOBLOOM_DIR}).",
    )
    parser.add_argument(
        "--label-key",
        type=str,
        default=DEFAULT_LABEL_KEY,
        choices=LABEL_KEYS,
        help=f"Label key used solely to reconstruct the leak-free train split (default: {DEFAULT_LABEL_KEY}).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help=f"Seed for leak-free train/test split reconstruction (default: {DEFAULT_SPLIT_SEED}).",
    )
    parser.add_argument(
        "--calibration-seed",
        type=int,
        default=DEFAULT_CALIBRATION_SEED,
        help=f"Seed for sampling unlabeled calibration images from train split (default: {DEFAULT_CALIBRATION_SEED}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Forward pass batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"DataLoader worker processes (default: {DEFAULT_NUM_WORKERS}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing calibration outputs in the run folder.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    run_calibration(
        analysis_dir=args.analysis_dir,
        output_dir=args.output_dir,
        run_name=args.run_name,
        num_calibration_images=args.num_calibration_images,
        top_k=args.top_k,
        jump_factor=args.jump_factor,
        outlier_ratio_min=args.outlier_ratio_min,
        threshold_std_mult=args.threshold_std_mult,
        top_layer_override_1based=args.top_layer,
        norm_threshold_override=args.norm_threshold,
        checkpoint_path_override=args.checkpoint_path,
        dataset_dir_override=args.dataset_dir,
        external_dinobloom_dir=args.external_dinobloom_dir,
        label_key=args.label_key,
        split_seed=args.split_seed,
        calibration_seed=args.calibration_seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
