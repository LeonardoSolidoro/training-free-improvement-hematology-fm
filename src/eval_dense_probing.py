#!/usr/bin/env python3
"""On-the-fly layer-wise dense segmentation probing on frozen ViT/DINOv2/DinoBloom block patch tokens."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_layerwise import (
    DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    DEFAULT_INPUT_SIZE,
    DEFAULT_SEED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ModelSpec,
    SUPPORTED_MODELS,
    _validate_checkpoint_path,
    get_device,
    load_backbone,
    set_seed,
)
from extract_layerwise_ttr import NUM_TEST_TIME_REGISTERS, load_calibration_config

DEFAULT_OUTPUT_ROOT = Path("/p/project1/hai_1421/solidoro1/results/runs")
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_EPOCHS: int = 20
DEFAULT_LR_GRID: tuple[float, ...] = (1e-3, 1e-2, 5e-2)
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_FEATURE_NORM: str = "batchnorm"
FEATURE_NORM_MODES: tuple[str, ...] = ("batchnorm", "layernorm", "l2", "none")
DEFAULT_VAL_EVERY: int = 1
NUM_QUALITATIVE_SAMPLES: int = 5

# Canonical WBCAtt+ palette: others, cytoplasm, nucleus, platelets, rbc, vacuoles
DEFAULT_MASK_COLORS: tuple[str, ...] = (
    "#808080",
    "#f59331",
    "#33ddff",
    "#f078f0",
    "#ff007c",
    "#3df53d",
)
# Overlay alpha mask colors: others is transparent so raw background remains visible
DEFAULT_OVERLAY_HEX: tuple[str, ...] = (
    "#000000",
    "#f59331",
    "#33ddff",
    "#f078f0",
    "#ff007c",
    "#3df53d",
)

GLOBAL_METRIC_SPECS: tuple[tuple[str, str], ...] = (
    ("miou", "mIoU (All)"),
    ("fg_miou", "FG mIoU"),
    ("mdice", "mDice (All)"),
    ("fg_mdice", "FG mDice"),
    ("pixel_acc", "Pixel Acc"),
    ("mean_acc", "Mean Class Acc"),
)


def _get_mask_colors(num_classes: int) -> list[str]:
    """Return hex colors for mask classes (canonical WBCAtt+ palette for <= 6 classes)."""
    if num_classes <= len(DEFAULT_MASK_COLORS):
        return list(DEFAULT_MASK_COLORS[:num_classes])
    cmap = plt.get_cmap("tab10")
    return [
        "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, _a in (cmap(i % 10) for i in range(num_classes))
    ]


def _get_overlay_colormap(num_classes: int) -> ListedColormap:
    """Build RGBA ListedColormap with transparent background class 0 for segmentation overlays."""
    if num_classes <= len(DEFAULT_OVERLAY_HEX):
        hex_colors = list(DEFAULT_OVERLAY_HEX[:num_classes])
    else:
        hex_colors = _get_mask_colors(num_classes)
    rgba = [c + "00" if i == 0 else c + "FF" for i, c in enumerate(hex_colors)]
    return ListedColormap(rgba)


def _safe_nanmean(values: np.ndarray) -> float:
    """Return float nanmean or NaN if no finite elements exist."""
    finite_mask = np.isfinite(values)
    if not np.any(finite_mask):
        return float("nan")
    return float(np.mean(values[finite_mask]))


# ---------------------------------------------------------------------------
# Metadata & Dataset
# ---------------------------------------------------------------------------


def load_dense_metadata(dataset_dir: Path) -> dict[str, Any]:
    """Load and validate images.npy, masks.npy, and meta.npz for dense probing."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory '{dataset_dir}' does not exist.")

    images_path = dataset_dir / "images.npy"
    masks_path = dataset_dir / "masks.npy"
    meta_path = dataset_dir / "meta.npz"

    for required in (images_path, masks_path, meta_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required dataset file '{required}' does not exist.")

    imgs_mm = np.load(images_path, mmap_mode="r")
    try:
        if imgs_mm.ndim != 4 or imgs_mm.shape[3] != 3:
            raise ValueError(f"Expected 4D RGB array (N, H, W, 3) in '{images_path}', got {imgs_mm.shape}.")
        if imgs_mm.dtype != np.uint8:
            raise ValueError(f"Expected uint8 dtype in '{images_path}', got {imgs_mm.dtype}.")
        num_samples, img_h, img_w, _ = (int(x) for x in imgs_mm.shape)
    finally:
        del imgs_mm

    masks_mm = np.load(masks_path, mmap_mode="r")
    try:
        if masks_mm.ndim != 3:
            raise ValueError(f"Expected 3D mask array (N, H, W) in '{masks_path}', got {masks_mm.shape}.")
        if masks_mm.dtype != np.uint8:
            raise ValueError(f"Expected uint8 dtype in '{masks_path}', got {masks_mm.dtype}.")
        if tuple(int(x) for x in masks_mm.shape) != (num_samples, img_h, img_w):
            raise ValueError(
                f"masks.npy shape {masks_mm.shape} does not match images.npy spatial dims "
                f"({num_samples}, {img_h}, {img_w})."
            )
    finally:
        del masks_mm

    with np.load(meta_path, allow_pickle=False) as meta:
        for req_key in ("splits", "mask_class_names", "filenames"):
            if req_key not in meta.files:
                raise KeyError(
                    f"Required key '{req_key}' missing from '{meta_path}'. Available: {meta.files}."
                )

        splits = np.asarray(meta["splits"]).astype(str)
        mask_class_names = [str(x) for x in meta["mask_class_names"].tolist()]
        filenames = [str(x) for x in meta["filenames"].tolist()]

        if splits.shape != (num_samples,):
            raise ValueError(f"meta['splits'] shape {splits.shape} != ({num_samples},).")
        if len(filenames) != num_samples:
            raise ValueError(f"meta['filenames'] length {len(filenames)} != {num_samples}.")
        if len(mask_class_names) < 2:
            raise ValueError(f"Expected at least 2 mask classes, got {mask_class_names}.")

        if "labels" in meta.files and "class_names" in meta.files:
            wbc_labels: np.ndarray | None = np.asarray(meta["labels"], dtype=np.int64)
            wbc_class_names: list[str] | None = [str(x) for x in meta["class_names"].tolist()]
            if wbc_labels.shape != (num_samples,):
                raise ValueError(f"meta['labels'] shape {wbc_labels.shape} != ({num_samples},).")
        else:
            wbc_labels = None
            wbc_class_names = None

    split_indices: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        idx_arr = np.flatnonzero(splits == split_name).astype(np.int64)
        if len(idx_arr) == 0:
            raise ValueError(f"Split '{split_name}' in '{meta_path}' has 0 samples.")
        split_indices[split_name] = idx_arr

    all_seen: set[int] = set()
    for split_name in ("train", "val", "test"):
        cur_set = set(split_indices[split_name].tolist())
        overlap = all_seen.intersection(cur_set)
        if overlap:
            raise ValueError(f"Overlapping sample indices detected involving split '{split_name}'.")
        all_seen.update(cur_set)

    return {
        "images_path": images_path,
        "masks_path": masks_path,
        "meta_path": meta_path,
        "num_samples": num_samples,
        "mask_h": img_h,
        "mask_w": img_w,
        "num_classes": len(mask_class_names),
        "mask_class_names": mask_class_names,
        "filenames": filenames,
        "split_indices": split_indices,
        "wbc_labels": wbc_labels,
        "wbc_class_names": wbc_class_names,
    }


class MemmapDenseDataset(Dataset[tuple[int, torch.Tensor, torch.Tensor]]):
    """Memory-mapped RGB image and dense mask dataset (deterministic resize/normalize, no flips)."""

    def __init__(
        self,
        images_path: Path,
        masks_path: Path,
        indices: np.ndarray,
        image_size: int,
    ) -> None:
        if not images_path.is_file():
            raise FileNotFoundError(f"Image array '{images_path}' does not exist.")
        if not masks_path.is_file():
            raise FileNotFoundError(f"Mask array '{masks_path}' does not exist.")
        if indices.ndim != 1 or len(indices) == 0:
            raise ValueError(f"indices must be a non-empty 1D array, got shape {indices.shape}.")

        self.images_path = images_path
        self.masks_path = masks_path
        self.indices = indices.astype(np.int64, copy=True)
        self._images_mmap: np.ndarray | None = None
        self._masks_mmap: np.ndarray | None = None

        self.image_transform = v2.Compose(
            [
                v2.Resize(
                    (image_size, image_size),
                    interpolation=v2.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        if self._images_mmap is None:
            self._images_mmap = np.load(self.images_path, mmap_mode="r")
        if self._masks_mmap is None:
            self._masks_mmap = np.load(self.masks_path, mmap_mode="r")

        orig_idx = int(self.indices[item])
        # img_hwc shape: (H, W, 3), uint8
        img_hwc = np.array(self._images_mmap[orig_idx], copy=True)
        # img_chw shape: (3, H, W), uint8 -> tensor shape: (3, image_size, image_size), float32
        img_chw = torch.from_numpy(img_hwc).permute(2, 0, 1)
        img_tensor = self.image_transform(img_chw)

        # mask_hw shape: (H, W), uint8 -> int64
        mask_hw = np.array(self._masks_mmap[orig_idx], copy=True)
        mask_tensor = torch.from_numpy(mask_hw).to(dtype=torch.long)
        return orig_idx, img_tensor, mask_tensor


# ---------------------------------------------------------------------------
# Frozen Block Patch Extractor (Baseline & Optional TTR)
# ---------------------------------------------------------------------------


class BlockPatchExtractor:
    """Capture spatial block patch grids (B, D, H_p, W_p) for all L layers in one forward pass."""

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec,
        neurons_by_layer: dict[int, list[int]] | None = None,
    ) -> None:
        self.model = model
        self.spec = spec
        self.neurons_by_layer = neurons_by_layer

        grid_size = spec.image_size // spec.patch_size
        if grid_size * grid_size != spec.num_patches:
            raise ValueError(
                f"Expected square patch grid: grid_size={grid_size}^2 != num_patches={spec.num_patches}."
            )
        self.grid_size = int(grid_size)

        self.orig_reg = int(spec.num_register_tokens)
        self.ttr_count = NUM_TEST_TIME_REGISTERS if neurons_by_layer is not None else 0
        self.expected_orig_tokens = 1 + self.orig_reg + int(spec.num_patches)
        self.expected_total_tokens = self.expected_orig_tokens + self.ttr_count
        self.patch_start = 1 + self.orig_reg
        self.patch_end = self.expected_orig_tokens

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._block_buffers: dict[int, torch.Tensor] = {}
        self._idx_tensor_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._register_hooks()

    def __enter__(self) -> BlockPatchExtractor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks()

    def remove_hooks(self) -> None:
        """Detach all registered forward and pre-forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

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

    def _get_neuron_idx_tensor(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        if self.neurons_by_layer is None:
            raise RuntimeError("neurons_by_layer is None.")
        cache_key = (layer_idx, str(device))
        if cache_key not in self._idx_tensor_cache:
            self._idx_tensor_cache[cache_key] = torch.tensor(
                self.neurons_by_layer[layer_idx],
                dtype=torch.long,
                device=device,
            )
        return self._idx_tensor_cache[cache_key]

    def _intervene_mlp_activations(self, act: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Copy max non-register activation to the appended REG slot and zero non-register slots."""
        # act shape: (B, expected_total_tokens, D_mlp), with REG appended at index -1
        if act.ndim != 3:
            raise ValueError(f"Expected 3D MLP activation (B, T, D_mlp), got {tuple(act.shape)}.")
        if act.shape[1] != self.expected_total_tokens:
            raise ValueError(
                f"Expected token count {self.expected_total_tokens} at layer {layer_idx}, got {act.shape[1]}."
            )

        idx_tensor = self._get_neuron_idx_tensor(layer_idx, act.device)
        act_mod = act.clone()
        # non_reg_acts shape: (B, patch_end, K_l) covering 0..T_total-2 (including [CLS])
        non_reg_acts = act[:, : self.patch_end, idx_tensor]
        # max_vals shape: (B, 1, K_l)
        max_vals = non_reg_acts.amax(dim=1, keepdim=True)
        act_mod[:, self.patch_end :, idx_tensor] = max_vals
        act_mod[:, : self.patch_end, idx_tensor] = 0.0
        return act_mod

    def _register_hooks(self) -> None:
        blocks = self._get_blocks()

        if self.neurons_by_layer is not None:
            # 1. Append zero-initialized test-time REG token at index -1 before block 0
            def _append_ttr_pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> tuple[torch.Tensor, ...]:
                x = inputs[0]
                # x shape: (B, expected_orig_tokens, D)
                if x.ndim != 3 or x.shape[1] != self.expected_orig_tokens or x.shape[2] != self.spec.embed_dim:
                    raise ValueError(
                        f"Unexpected block 0 input shape {tuple(x.shape)}; expected "
                        f"(B, {self.expected_orig_tokens}, {self.spec.embed_dim})."
                    )
                # reg_zeros shape: (B, 1, D)
                reg_zeros = torch.zeros(
                    (x.shape[0], self.ttr_count, x.shape[2]),
                    dtype=x.dtype,
                    device=x.device,
                )
                # out shape: (B, expected_total_tokens, D)
                return (torch.cat((x, reg_zeros), dim=1), *inputs[1:])

            self._handles.append(blocks[0].register_forward_pre_hook(_append_ttr_pre_hook))

            # 2. Register-neuron MLP intervention hooks on calibrated layers
            for layer_idx in sorted(self.neurons_by_layer):
                block = blocks[layer_idx]

                def make_act_intervention_hook(idx: int):
                    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
                        return self._intervene_mlp_activations(output, idx)

                    return _hook

                def make_pre_act_intervention_hook(idx: int):
                    def _pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> tuple[torch.Tensor, ...]:
                        mod = self._intervene_mlp_activations(inputs[0], idx)
                        return (mod, *inputs[1:])

                    return _pre_hook

                if self.spec.family == "dinov2":
                    mlp = block.mlp
                    if hasattr(mlp, "act"):
                        self._handles.append(mlp.act.register_forward_hook(make_act_intervention_hook(layer_idx)))
                    elif hasattr(mlp, "w3"):
                        self._handles.append(mlp.w3.register_forward_pre_hook(make_pre_act_intervention_hook(layer_idx)))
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
                    self._handles.append(mlp[1].register_forward_hook(make_act_intervention_hook(layer_idx)))

        # 3. Capture block output spatial patch grids across all layers
        for layer_idx, block in enumerate(blocks):
            def make_block_hook(idx: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    # output shape: (B, expected_total_tokens, D)
                    if output.ndim != 3:
                        raise ValueError(
                            f"Expected 3D block output (B, T, D) at layer {idx}, got {tuple(output.shape)}."
                        )
                    if output.shape[1] != self.expected_total_tokens or output.shape[2] != self.spec.embed_dim:
                        raise ValueError(
                            f"Unexpected block output shape {tuple(output.shape)} at layer {idx}; expected "
                            f"(B, {self.expected_total_tokens}, {self.spec.embed_dim})."
                        )
                    # patch_toks shape: (B, P, D) -- CLS, pretrained regs, and TTR REG discarded
                    patch_toks = output.detach()[:, self.patch_start : self.patch_end, :]
                    bsz = int(patch_toks.shape[0])
                    # grid shape: (B, D, grid_size, grid_size)
                    grid = (
                        patch_toks.reshape(bsz, self.grid_size, self.grid_size, self.spec.embed_dim)
                        .permute(0, 3, 1, 2)
                        .contiguous()
                    )
                    self._block_buffers[idx] = grid

                return _hook

            self._handles.append(block.register_forward_hook(make_block_hook(layer_idx)))

    def extract_batch(self, images: torch.Tensor, use_amp: bool = False) -> list[torch.Tensor]:
        """Run one frozen forward pass and return L spatial patch grids of shape (B, D, H_p, W_p)."""
        # images shape: (B, 3, image_size, image_size)
        self._block_buffers.clear()
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_amp and images.device.type == "cuda")
            else nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            self.model(images)

        if len(self._block_buffers) != self.spec.num_layers:
            raise RuntimeError(
                f"Block hook capture incomplete: captured {len(self._block_buffers)}/{self.spec.num_layers} layers."
            )
        grids = [self._block_buffers[i] for i in range(self.spec.num_layers)]
        self._block_buffers.clear()
        return grids


# ---------------------------------------------------------------------------
# Linear Dense Probe & Segmentation Metrics
# ---------------------------------------------------------------------------


class DenseLinearProbe(nn.Module):
    """Lightweight 1x1 linear segmentation probe with configurable patch feature normalization."""

    def __init__(self, embed_dim: int, num_classes: int, feature_norm: str = DEFAULT_FEATURE_NORM) -> None:
        super().__init__()
        if feature_norm not in FEATURE_NORM_MODES:
            raise ValueError(
                f"Unsupported feature_norm '{feature_norm}'. Expected one of {FEATURE_NORM_MODES}."
            )
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.feature_norm = feature_norm
        self.norm: nn.BatchNorm2d | None = (
            nn.BatchNorm2d(self.embed_dim, affine=False) if feature_norm == "batchnorm" else None
        )
        self.classifier = nn.Conv2d(self.embed_dim, self.num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, D, H_p, W_p)
        if self.feature_norm == "batchnorm":
            assert self.norm is not None
            x = self.norm(x)
        elif self.feature_norm == "layernorm":
            # Permute to channel-last for per-patch LayerNorm over D
            x = F.layer_norm(x.permute(0, 2, 3, 1), normalized_shape=(self.embed_dim,)).permute(0, 3, 1, 2)
        elif self.feature_norm == "l2":
            x = F.normalize(x, p=2, dim=1, eps=1e-12)
        # logits shape: (B, C, H_p, W_p)
        logits = self.classifier(x)
        return logits


def update_confusion_matrix(
    cm: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> None:
    """Accumulate exact (C, C) pixel counts where rows are ground truth and columns are predictions."""
    # preds shape: (B, H, W), targets shape: (B, H, W)
    flat_targets = targets.reshape(-1)
    flat_preds = preds.reshape(-1)
    valid = (flat_targets >= 0) & (flat_targets < num_classes) & (flat_preds >= 0) & (flat_preds < num_classes)
    if not bool(torch.all(valid).item()):
        raise ValueError(
            f"Predictions or targets contain class indices outside [0, {num_classes - 1}]."
        )
    encoded = flat_targets * num_classes + flat_preds
    counts = torch.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    cm.add_(counts.to(dtype=cm.dtype))


def metrics_from_confusion_matrix(cm: np.ndarray) -> dict[str, Any]:
    """Compute exact mIoU, FG mIoU, mDice, FG mDice, pixel_acc, mean_acc, and per-class scores from (C, C) cm."""
    # cm shape: (C, C), cm[gt, pred]
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Expected square 2D confusion matrix (C, C), got shape {cm.shape}.")

    num_classes = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    gt_sum = cm.sum(axis=1).astype(np.float64)
    pred_sum = cm.sum(axis=0).astype(np.float64)

    union = gt_sum + pred_sum - tp
    per_class_iou = np.where(union > 0.0, tp / np.where(union > 0.0, union, 1.0), np.nan)

    dice_denom = gt_sum + pred_sum
    per_class_dice = np.where(dice_denom > 0.0, (2.0 * tp) / np.where(dice_denom > 0.0, dice_denom, 1.0), np.nan)

    per_class_acc = np.where(gt_sum > 0.0, tp / np.where(gt_sum > 0.0, gt_sum, 1.0), np.nan)

    miou = _safe_nanmean(per_class_iou)
    fg_miou = _safe_nanmean(per_class_iou[1:]) if num_classes > 1 else miou
    mdice = _safe_nanmean(per_class_dice)
    fg_mdice = _safe_nanmean(per_class_dice[1:]) if num_classes > 1 else mdice

    total_pixels = float(cm.sum())
    pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0.0 else float("nan")
    mean_acc = _safe_nanmean(per_class_acc)

    return {
        "miou": miou,
        "fg_miou": fg_miou,
        "mdice": mdice,
        "fg_mdice": fg_mdice,
        "pixel_acc": pixel_acc,
        "mean_acc": mean_acc,
        "per_class_iou": per_class_iou,
        "per_class_dice": per_class_dice,
        "per_class_acc": per_class_acc,
    }


def _select_qualitative_test_indices(
    masks_path: Path,
    test_indices: np.ndarray,
    num_classes: int,
    wbc_labels: np.ndarray | None,
    max_examples: int = NUM_QUALITATIVE_SAMPLES,
) -> np.ndarray:
    """Deterministically pick qualitative test samples (1 per WBC class, prioritizing vacuoles & platelets)."""
    masks_mm = np.load(masks_path, mmap_mode="r")
    try:
        # Score each test image by presence of rare classes (5=vacuoles, 3=platelets) and total distinct classes
        def _sample_priority(idx: int) -> tuple[int, int, int, int]:
            present = set(np.unique(masks_mm[idx]).tolist())
            has_vacuole = int(5 in present) if num_classes > 5 else 0
            has_platelet = int(3 in present) if num_classes > 3 else 0
            fg_count = len([c for c in present if c >= 1])
            # Tie-break deterministically by smaller index
            return (has_vacuole + has_platelet, has_vacuole, fg_count, -idx)

        if wbc_labels is not None:
            unique_wbc = sorted(set(wbc_labels[test_indices].tolist()))
            chosen: list[int] = []
            for cls_id in unique_wbc:
                candidates = [int(i) for i in test_indices if int(wbc_labels[i]) == cls_id]
                best_idx = max(candidates, key=_sample_priority)
                chosen.append(best_idx)
                if len(chosen) >= max_examples:
                    break
            return np.array(chosen, dtype=np.int64)

        ranked = sorted((int(i) for i in test_indices), key=_sample_priority, reverse=True)
        return np.array(ranked[: min(max_examples, len(ranked))], dtype=np.int64)
    finally:
        del masks_mm


# ---------------------------------------------------------------------------
# Plotting (7 Figures, Standalone via --replot-dir)
# ---------------------------------------------------------------------------


def _plot_dense_metrics_per_layer(
    out_path: Path,
    metrics: dict[str, np.ndarray],
    num_layers: int,
    title_prefix: str,
) -> None:
    """Plot 01: 2x2 grid of global metrics and gain over last layer across depth."""
    layers = np.arange(1, num_layers + 1)
    xticks = layers if num_layers <= 16 else layers[::2]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), sharex=True)

    panels = (
        (axes[0, 0], [("miou", "All-Class mIoU", "#1f77b4"), ("fg_miou", "Foreground mIoU", "#ff7f0e")], "mIoU"),
        (axes[0, 1], [("mdice", "All-Class mDice", "#2ca02c"), ("fg_mdice", "Foreground mDice", "#9467bd")], "mDice"),
        (
            axes[1, 0],
            [("pixel_acc", "Overall Pixel Acc", "#17becf"), ("mean_acc", "Mean Class Acc (mAcc)", "#d62728")],
            "Accuracy",
        ),
    )

    for ax, series_list, ylabel in panels:
        for key, label, color in series_list:
            vals = np.asarray(metrics[key], dtype=np.float64)
            ax.plot(layers, vals, marker="o", markersize=4.0, color=color, linewidth=1.8, label=label)
            if np.any(np.isfinite(vals)):
                best_idx = int(np.nanargmax(vals))
                ax.scatter([layers[best_idx]], [vals[best_idx]], marker="*", s=130, color=color, zorder=5)
                ax.axhline(vals[-1], color=color, linestyle="--", linewidth=0.9, alpha=0.55)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)
        ax.set_title(f"{ylabel} per Layer (★ = best, dashed = last layer)", fontsize=10.5)

    # Panel (d): Gain over last layer
    ax_gain = axes[1, 1]
    ax_gain.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="Last Layer (0.0)")
    for key, label, color in (
        ("miou", "Δ mIoU (All)", "#1f77b4"),
        ("fg_miou", "Δ FG mIoU", "#ff7f0e"),
        ("mdice", "Δ mDice (All)", "#2ca02c"),
        ("mean_acc", "Δ mAcc", "#d62728"),
    ):
        vals = np.asarray(metrics[key], dtype=np.float64)
        gain = vals - vals[-1]
        ax_gain.plot(layers, gain, marker="o", markersize=3.5, color=color, linewidth=1.6, label=label)
    ax_gain.set_ylabel("Score(l) − Score(L)")
    ax_gain.grid(alpha=0.25)
    ax_gain.legend(fontsize=8.0)
    ax_gain.set_title("Gain over Last Layer", fontsize=10.5)

    for ax in (axes[1, 0], axes[1, 1]):
        ax.set_xlabel("Layer")
        ax.set_xticks(xticks)

    fig.suptitle(f"{title_prefix}: Dense Segmentation Metrics per Layer", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_per_class_iou_and_dice(
    out_path: Path,
    per_class_iou: np.ndarray,
    per_class_dice: np.ndarray,
    mask_class_names: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    """Plot 02: Per-class IoU curves + side-by-side IoU and Dice heatmaps across depth."""
    # per_class_iou shape: (L, C), per_class_dice shape: (L, C)
    layers = np.arange(1, num_layers + 1)
    xticks = layers if num_layers <= 16 else layers[::2]
    num_classes = len(mask_class_names)
    colors = _get_mask_colors(num_classes)

    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])

    ax_top = fig.add_subplot(gs[0, :])
    for cls_idx, cls_name in enumerate(mask_class_names):
        vals = per_class_iou[:, cls_idx]
        color = colors[cls_idx]
        ax_top.plot(layers, vals, marker="o", markersize=4.0, linewidth=1.8, color=color, label=cls_name)
        if np.any(np.isfinite(vals)):
            best_idx = int(np.nanargmax(vals))
            ax_top.scatter([layers[best_idx]], [vals[best_idx]], marker="*", s=130, color=color, zorder=5)
    ax_top.set_title("Per-Class IoU Across Layers (★ = peak layer)", fontsize=11.0)
    ax_top.set_xlabel("Layer")
    ax_top.set_ylabel("IoU")
    ax_top.set_ylim(0.0, 1.02)
    ax_top.set_xticks(xticks)
    ax_top.grid(alpha=0.25)
    ax_top.legend(ncol=min(6, num_classes), fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 0.02))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#dddddd")
    for col_idx, (mat, label) in enumerate(((per_class_iou.T, "Per-Class IoU"), (per_class_dice.T, "Per-Class Dice"))):
        ax = fig.add_subplot(gs[1, col_idx])
        im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap, origin="lower")
        ax.set_title(f"{label} Heatmap (Class × Layer)", fontsize=10.5)
        ax.set_xlabel("Layer")
        ax.set_xticks(np.arange(num_layers))
        ax.set_xticklabels([str(i + 1) for i in range(num_layers)], fontsize=7.5)
        ax.set_yticks(np.arange(num_classes))
        ax.set_yticklabels(mask_class_names, fontsize=8.5)
        if num_layers <= 12:
            for r_i in range(num_classes):
                for c_i in range(num_layers):
                    val = float(mat[r_i, c_i])
                    if np.isfinite(val):
                        txt_c = "black" if val > 0.55 else "white"
                        ax.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=7.0)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)

    fig.suptitle(f"{title_prefix}: Per-Class IoU and Dice Across Layers", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_per_wbc_type_miou(
    out_path: Path,
    per_wbc_fg_miou: np.ndarray,
    wbc_class_names: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    """Plot 03: Foreground mIoU stratified by WBC cell type (curves + annotated heatmap)."""
    # per_wbc_fg_miou shape: (L, num_wbc)
    layers = np.arange(1, num_layers + 1)
    xticks = layers if num_layers <= 16 else layers[::2]
    num_wbc = len(wbc_class_names)
    tab_cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax_curve = axes[0]
    for w_idx, w_name in enumerate(wbc_class_names):
        vals = per_wbc_fg_miou[:, w_idx]
        color = tab_cmap(w_idx % 10)
        ax_curve.plot(layers, vals, marker="o", markersize=3.8, linewidth=1.7, color=color, label=w_name)
        if np.any(np.isfinite(vals)):
            best_idx = int(np.nanargmax(vals))
            ax_curve.scatter([layers[best_idx]], [vals[best_idx]], marker="*", s=120, color=color, zorder=5)
    ax_curve.set_title("Foreground mIoU by WBC Type (★ = best)", fontsize=10.5)
    ax_curve.set_xlabel("Layer")
    ax_curve.set_ylabel("Foreground mIoU")
    ax_curve.set_ylim(0.0, 1.02)
    ax_curve.set_xticks(xticks)
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(fontsize=8.5)

    ax_heat = axes[1]
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#dddddd")
    mat = per_wbc_fg_miou.T
    im = ax_heat.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap, origin="lower")
    ax_heat.set_title("Foreground mIoU Heatmap (WBC Type × Layer)", fontsize=10.5)
    ax_heat.set_xlabel("Layer")
    ax_heat.set_xticks(np.arange(num_layers))
    ax_heat.set_xticklabels([str(i + 1) for i in range(num_layers)], fontsize=7.5)
    ax_heat.set_yticks(np.arange(num_wbc))
    ax_heat.set_yticklabels(wbc_class_names, fontsize=9.0)
    show_text = num_layers <= 14
    if show_text:
        for r_i in range(num_wbc):
            for c_i in range(num_layers):
                val = float(mat[r_i, c_i])
                if np.isfinite(val):
                    txt_c = "black" if val > 0.55 else "white"
                    ax_heat.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=7.0)
    fig.colorbar(im, ax=ax_heat, fraction=0.035, pad=0.03, label="FG mIoU")

    fig.suptitle(f"{title_prefix}: Foreground mIoU Stratified by WBC Cell Type", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _row_normalize_cm(cm: np.ndarray) -> np.ndarray:
    """Row-normalize a (C, C) confusion matrix into percentages [0, 100]."""
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    return np.where(row_sums > 0.0, (cm.astype(np.float64) / np.where(row_sums > 0.0, row_sums, 1.0)) * 100.0, 0.0)


def _plot_confusion_matrix_best_vs_last(
    out_path: Path,
    confusion_matrices: np.ndarray,
    best_layer_idx: int,
    mask_class_names: list[str],
    title_prefix: str,
) -> None:
    """Plot 04: Row-normalized confusion matrices for Best Layer, Final Layer, and (Best - Last)."""
    # confusion_matrices shape: (L, C, C)
    last_layer_idx = confusion_matrices.shape[0] - 1
    num_classes = len(mask_class_names)
    cm_best = _row_normalize_cm(confusion_matrices[best_layer_idx])
    cm_last = _row_normalize_cm(confusion_matrices[last_layer_idx])
    cm_diff = cm_best - cm_last

    diff_abs_max = max(float(np.max(np.abs(cm_diff))), 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    panels = (
        (cm_best, f"Best mIoU Layer (L{best_layer_idx + 1})", "Blues", 0.0, 100.0, False),
        (cm_last, f"Final Layer (L{last_layer_idx + 1})", "Blues", 0.0, 100.0, False),
        (cm_diff, f"Difference (L{best_layer_idx + 1} − L{last_layer_idx + 1})", "coolwarm", -diff_abs_max, diff_abs_max, True),
    )

    for ax, (mat, subtitle, cmap_name, vmin, vmax, is_diff) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap_name, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(subtitle, fontsize=10.5)
        ax.set_xticks(np.arange(num_classes))
        ax.set_xticklabels(mask_class_names, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(num_classes))
        ax.set_yticklabels(mask_class_names, fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")

        for r_i in range(num_classes):
            for c_i in range(num_classes):
                val = float(mat[r_i, c_i])
                if is_diff:
                    txt = f"{val:+.1f}"
                    txt_c = "white" if abs(val) > 0.6 * diff_abs_max else "#111111"
                else:
                    txt = f"{val:.1f}"
                    txt_c = "white" if val > 55.0 else "#111111"
                ax.text(c_i, r_i, txt, ha="center", va="center", color=txt_c, fontsize=7.5)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="Δ %" if is_diff else "% of GT pixels")

    fig.suptitle(f"{title_prefix}: Row-Normalized Pixel Confusion Matrix (%)", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_qualitative_examples(
    out_path: Path,
    qual_images: np.ndarray,
    qual_gt_masks: np.ndarray,
    qual_pred_masks: np.ndarray,
    qual_layer_indices: np.ndarray,
    qual_per_image_miou: np.ndarray,
    qual_filenames: list[str],
    qual_wbc_labels: list[str] | None,
    best_layer_idx: int,
    mask_class_names: list[str],
    title_prefix: str,
) -> None:
    """Plot 05: Qualitative segmentation grid across input, GT, and representative layers."""
    # qual_images: (K, H, W, 3), qual_gt_masks: (K, H, W), qual_pred_masks: (K, M, H, W)
    n_rows = int(qual_images.shape[0])
    n_layers_shown = int(qual_layer_indices.shape[0])
    n_cols = 2 + n_layers_shown
    num_classes = len(mask_class_names)
    overlay_cmap = _get_overlay_colormap(num_classes)
    legend_colors = _get_mask_colors(num_classes)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.75 * n_cols, 2.75 * n_rows), squeeze=False)
    for r_i in range(n_rows):
        img = qual_images[r_i]
        gt = qual_gt_masks[r_i]
        row_label = qual_filenames[r_i]
        if qual_wbc_labels is not None:
            row_label = f"{qual_wbc_labels[r_i]}\n{row_label}"

        axes[r_i, 0].imshow(img)
        axes[r_i, 0].set_ylabel(row_label, fontsize=7.5)
        axes[r_i, 1].imshow(img)
        axes[r_i, 1].imshow(gt, cmap=overlay_cmap, vmin=0, vmax=num_classes - 1, alpha=0.55, interpolation="nearest")

        if r_i == 0:
            axes[r_i, 0].set_title("Input RGB", fontsize=9.5)
            axes[r_i, 1].set_title("Ground Truth", fontsize=9.5)

        for m_i in range(n_layers_shown):
            l_idx = int(qual_layer_indices[m_i])
            pred = qual_pred_masks[r_i, m_i]
            miou_val = float(qual_per_image_miou[r_i, m_i])
            ax = axes[r_i, 2 + m_i]
            ax.imshow(img)
            ax.imshow(pred, cmap=overlay_cmap, vmin=0, vmax=num_classes - 1, alpha=0.55, interpolation="nearest")
            tag = f"L{l_idx + 1}*" if l_idx == best_layer_idx else f"L{l_idx + 1}"
            if r_i == 0:
                ax.set_title(f"{tag}\n(mIoU={miou_val:.3f})", fontsize=9.0)
            else:
                ax.set_title(f"mIoU={miou_val:.3f}", fontsize=8.0)

        for c_i in range(n_cols):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    legend_handles = [
        Patch(facecolor=legend_colors[i], edgecolor="#333333", linewidth=0.5, label=mask_class_names[i])
        for i in range(num_classes)
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(6, num_classes),
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(f"{title_prefix}: Qualitative Segmentation Examples (* = Best mIoU Layer)", fontsize=13.0, y=0.995)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.975])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_probe_training_and_val_selection(
    out_path: Path,
    val_miou_history: np.ndarray,
    best_lr_idx: np.ndarray,
    lr_grid: list[float],
    rep_layer_indices: list[int],
    title_prefix: str,
) -> None:
    """Plot 06: Validation mIoU convergence curves and layer x LR peak validation mIoU heatmap."""
    # val_miou_history shape: (L, num_lrs, E)
    num_layers, num_lrs, num_epochs = val_miou_history.shape
    epochs = np.arange(1, num_epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    ax_curve = axes[0]
    cmap_lines = plt.get_cmap("tab10")
    for idx, l_idx in enumerate(rep_layer_indices):
        chosen_lr_i = int(best_lr_idx[l_idx])
        vals = val_miou_history[l_idx, chosen_lr_i]
        finite_ep = np.flatnonzero(np.isfinite(vals))
        if len(finite_ep) > 0:
            ax_curve.plot(
                epochs[finite_ep],
                vals[finite_ep],
                marker="o",
                markersize=3.2,
                linewidth=1.8,
                color=cmap_lines(idx % 10),
                label=f"L{l_idx + 1} (lr={lr_grid[chosen_lr_i]:g})",
            )
    ax_curve.set_title("Validation mIoU vs Epoch (Selected LR per Layer)", fontsize=10.5)
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Validation mIoU")
    ax_curve.set_ylim(0.0, 1.02)
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(fontsize=8.5)

    # Peak val mIoU across epochs for each (layer, lr)
    peak_val = np.full((num_layers, num_lrs), np.nan, dtype=np.float64)
    for l_idx in range(num_layers):
        for lr_i in range(num_lrs):
            hist = val_miou_history[l_idx, lr_i]
            if np.any(np.isfinite(hist)):
                peak_val[l_idx, lr_i] = float(np.nanmax(hist))

    ax_heat = axes[1]
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#dddddd")
    im = ax_heat.imshow(peak_val, aspect="auto", cmap=cmap, origin="lower")
    ax_heat.set_title("Peak Validation mIoU (Layer × LR; ★ = chosen)", fontsize=10.5)
    ax_heat.set_xlabel("Learning Rate")
    ax_heat.set_ylabel("Layer")
    ax_heat.set_xticks(np.arange(num_lrs))
    ax_heat.set_xticklabels([f"{lr:g}" for lr in lr_grid], fontsize=9.0)
    ax_heat.set_yticks(np.arange(num_layers))
    ax_heat.set_yticklabels([str(i + 1) for i in range(num_layers)], fontsize=7.5)
    for l_idx in range(num_layers):
        chosen_lr_i = int(best_lr_idx[l_idx])
        ax_heat.scatter([chosen_lr_i], [l_idx], marker="*", s=75, color="#ff4444", edgecolor="white", linewidth=0.5, zorder=5)
    fig.colorbar(im, ax=ax_heat, fraction=0.04, pad=0.03, label="Peak Val mIoU")

    fig.suptitle(f"{title_prefix}: Probe Training & Validation LR Selection", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_best_layer_summary_table(
    out_path: Path,
    metrics: dict[str, np.ndarray],
    per_class_iou: np.ndarray,
    mask_class_names: list[str],
    num_layers: int,
    title_prefix: str,
) -> None:
    """Plot 07: 2-panel YlGnBu summary table (Global metrics + Per-class IoU)."""
    cmap = plt.get_cmap("YlGnBu")
    n_global = len(GLOBAL_METRIC_SPECS)
    n_cls = len(mask_class_names)

    fig = plt.figure(figsize=(max(13.5, 1.55 * (n_global + n_cls)), 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[n_global, n_cls])

    def _draw_panel(ax: Any, cols: list[tuple[str, np.ndarray]], panel_title: str) -> Any:
        n_c = len(cols)
        layer_mat = np.empty((1, n_c), dtype=np.int64)
        cell_texts: list[str] = []
        for c_i, (_label, vals) in enumerate(cols):
            if np.any(np.isfinite(vals)):
                best_idx = int(np.nanargmax(vals))
                best_val = float(vals[best_idx])
                last_val = float(vals[-1])
                delta = best_val - last_val
                layer_mat[0, c_i] = best_idx + 1
                cell_texts.append(f"L{best_idx + 1}\nBest: {best_val:.3f}\nLast: {last_val:.3f}\nΔ: {delta:+.3f}")
            else:
                layer_mat[0, c_i] = 1
                cell_texts.append("NaN")

        im = ax.imshow(layer_mat, cmap=cmap, vmin=1, vmax=num_layers, aspect="auto")
        ax.set_title(panel_title, fontsize=10.5)
        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels([lbl for lbl, _ in cols], fontsize=9.0, rotation=15, ha="right")
        ax.set_yticks([])
        ax.set_xticks(np.arange(-0.5, n_c, 1.0), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for c_i, txt in enumerate(cell_texts):
            b_l = int(layer_mat[0, c_i])
            txt_color = "white" if b_l >= 0.65 * num_layers else "#111111"
            ax.text(c_i, 0, txt, ha="center", va="center", color=txt_color, fontsize=8.3)
        return im

    global_cols = [(label, np.asarray(metrics[key], dtype=np.float64)) for key, label in GLOBAL_METRIC_SPECS]
    cls_cols = [(name, per_class_iou[:, idx]) for idx, name in enumerate(mask_class_names)]

    ax_left = fig.add_subplot(gs[0, 0])
    _draw_panel(ax_left, global_cols, "Global Dense Probing Metrics")

    ax_right = fig.add_subplot(gs[0, 1])
    im_right = _draw_panel(ax_right, cls_cols, "Per-Class IoU")
    fig.colorbar(im_right, ax=ax_right, fraction=0.04, pad=0.03, label=f"Best Layer (1..{num_layers})")

    fig.suptitle(f"{title_prefix}: Best Layer Summary (Best vs Last Layer)", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _render_all_plots(
    plots_dir: Path,
    payload: dict[str, np.ndarray],
    mask_class_names: list[str],
    wbc_class_names: list[str] | None,
    lr_grid: list[float],
    num_layers: int,
    title_prefix: str,
) -> None:
    """Render all 7 dense probing plots from an in-memory metrics payload."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    global_metrics = {
        key: np.asarray(payload[key], dtype=np.float64)
        for key, _lbl in GLOBAL_METRIC_SPECS
    }
    per_class_iou = np.asarray(payload["per_class_iou"], dtype=np.float64)
    per_class_dice = np.asarray(payload["per_class_dice"], dtype=np.float64)
    confusion_matrices = np.asarray(payload["block_patch_confusion_matrix"], dtype=np.int64)
    val_miou_history = np.asarray(payload["val_miou_history"], dtype=np.float64)
    best_lr_idx = np.asarray(payload["best_lr_idx"], dtype=np.int64)
    qual_layer_indices = np.asarray(payload["qual_layer_indices"], dtype=np.int64)
    best_layer_idx = int(np.nanargmax(global_metrics["miou"])) if np.any(np.isfinite(global_metrics["miou"])) else num_layers - 1

    _plot_dense_metrics_per_layer(
        plots_dir / "01_dense_metrics_per_layer.png",
        global_metrics,
        num_layers,
        title_prefix,
    )
    _plot_per_class_iou_and_dice(
        plots_dir / "02_per_class_iou_and_dice_per_layer.png",
        per_class_iou,
        per_class_dice,
        mask_class_names,
        num_layers,
        title_prefix,
    )
    if wbc_class_names is not None and "per_wbc_fg_miou" in payload:
        _plot_per_wbc_type_miou(
            plots_dir / "03_per_wbc_type_miou_per_layer.png",
            np.asarray(payload["per_wbc_fg_miou"], dtype=np.float64),
            wbc_class_names,
            num_layers,
            title_prefix,
        )
    _plot_confusion_matrix_best_vs_last(
        plots_dir / "04_confusion_matrix_best_vs_last.png",
        confusion_matrices,
        best_layer_idx,
        mask_class_names,
        title_prefix,
    )
    qual_wbc_labels = (
        [str(x) for x in payload["qual_wbc_labels"].tolist()] if "qual_wbc_labels" in payload else None
    )
    _plot_qualitative_examples(
        plots_dir / "05_qualitative_segmentation_examples.png",
        np.asarray(payload["qual_images"], dtype=np.uint8),
        np.asarray(payload["qual_gt_masks"], dtype=np.uint8),
        np.asarray(payload["qual_pred_masks"], dtype=np.uint8),
        qual_layer_indices,
        np.asarray(payload["qual_per_image_miou"], dtype=np.float64),
        [str(x) for x in payload["qual_filenames"].tolist()],
        qual_wbc_labels,
        best_layer_idx,
        mask_class_names,
        title_prefix,
    )
    _plot_probe_training_and_val_selection(
        plots_dir / "06_probe_training_and_val_selection.png",
        val_miou_history,
        best_lr_idx,
        lr_grid,
        [int(x) for x in qual_layer_indices.tolist()],
        title_prefix,
    )
    _plot_best_layer_summary_table(
        plots_dir / "07_best_layer_summary_table.png",
        global_metrics,
        per_class_iou,
        mask_class_names,
        num_layers,
        title_prefix,
    )


def replot_from_run(run_dir: Path) -> Path:
    """Regenerate all dense probing plots from saved metrics.npz and summary.json."""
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
    num_layers = int(summary["num_layers"])
    mask_class_names = [str(x) for x in summary["mask_class_names"]]
    wbc_class_names = (
        [str(x) for x in summary["wbc_class_names"]] if summary["wbc_class_names"] is not None else None
    )
    lr_grid = [float(x) for x in summary["lr_grid"]]
    variant_tag = f"{model_name}_ttr" if bool(summary["ttr"]) else model_name
    title_prefix = f"{dataset_name} ({variant_tag}, block)"

    plots_dir = run_dir / "plots"
    print(f"Replotting dense probing run '{run_dir}' -> '{plots_dir}'...")
    with np.load(metrics_path, allow_pickle=False) as loaded:
        payload = {k: np.asarray(loaded[k]) for k in loaded.files}

    _render_all_plots(
        plots_dir=plots_dir,
        payload=payload,
        mask_class_names=mask_class_names,
        wbc_class_names=wbc_class_names,
        lr_grid=lr_grid,
        num_layers=num_layers,
        title_prefix=title_prefix,
    )
    print(f"Replot complete in '{plots_dir}'.")
    return plots_dir


# ---------------------------------------------------------------------------
# Training & Evaluation Orchestrator
# ---------------------------------------------------------------------------


def _subset_split_for_max_samples(indices: np.ndarray, max_samples: int | None) -> np.ndarray:
    """Optionally cap a split size deterministically for smoke testing."""
    if max_samples is None or len(indices) <= max_samples:
        return indices
    return indices[:max_samples]


def evaluate_dense_probing_with_model(
    model: nn.Module,
    spec: ModelSpec,
    dataset_name: str,
    dataset_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    run_name: str | None = None,
    checkpoint_path: Path | None = None,
    calibration_cfg: dict[str, Any] | None = None,
    feature_norm: str = DEFAULT_FEATURE_NORM,
    epochs: int = DEFAULT_EPOCHS,
    lr_grid: list[float] | None = None,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    val_every: int = DEFAULT_VAL_EVERY,
    amp: bool = False,
    save_probes: bool = False,
    max_samples: int | None = None,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    device: torch.device | None = None,
) -> Path:
    """Train and evaluate layer-wise dense 1x1 linear probes across all block layers on the fly."""
    if not dataset_name:
        raise ValueError("dataset_name must be a non-empty string.")
    if feature_norm not in FEATURE_NORM_MODES:
        raise ValueError(f"Unsupported feature_norm '{feature_norm}'. Expected one of {FEATURE_NORM_MODES}.")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")
    if val_every < 1:
        raise ValueError(f"val_every must be >= 1, got {val_every}.")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}.")

    resolved_lrs = list(DEFAULT_LR_GRID) if lr_grid is None else [float(lr) for lr in lr_grid]
    if not resolved_lrs or any(lr <= 0.0 for lr in resolved_lrs):
        raise ValueError(f"lr_grid must contain positive floats, got {resolved_lrs}.")

    use_ttr = calibration_cfg is not None
    neurons_by_layer: dict[int, list[int]] | None = None
    if calibration_cfg is not None:
        neurons_by_layer = calibration_cfg["neurons_by_layer"]

    set_seed(seed)
    target_device = device if device is not None else get_device()
    model = model.to(target_device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    meta = load_dense_metadata(dataset_dir)
    images_path: Path = meta["images_path"]
    masks_path: Path = meta["masks_path"]
    mask_h = int(meta["mask_h"])
    mask_w = int(meta["mask_w"])
    num_classes = int(meta["num_classes"])
    mask_class_names: list[str] = meta["mask_class_names"]
    filenames: list[str] = meta["filenames"]
    split_indices: dict[str, np.ndarray] = meta["split_indices"]
    wbc_labels: np.ndarray | None = meta["wbc_labels"]
    wbc_class_names: list[str] | None = meta["wbc_class_names"]

    train_idx = _subset_split_for_max_samples(split_indices["train"], max_samples)
    val_idx = _subset_split_for_max_samples(split_indices["val"], max_samples)
    test_idx = _subset_split_for_max_samples(split_indices["test"], max_samples)

    variant_tag = f"{spec.model_name}_ttr" if use_ttr else spec.model_name
    resolved_run_name = (
        run_name if run_name is not None else f"{dataset_name}_{variant_tag}_dense_probing"
    )
    run_dir = output_dir / resolved_run_name
    plots_dir = run_dir / "plots"
    final_metrics_path = run_dir / "metrics.npz"
    final_summary_path = run_dir / "summary.json"

    if not overwrite and (final_metrics_path.exists() or final_summary_path.exists()):
        raise FileExistsError(f"Output already exists in '{run_dir}'. Pass --overwrite to replace.")

    run_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tmp_metrics_path = run_dir / "metrics.tmp.npz"
    tmp_summary_path = run_dir / "summary.tmp.json"
    for tmp_path in (tmp_metrics_path, tmp_summary_path):
        if tmp_path.exists():
            tmp_path.unlink()

    pin_mem = target_device.type == "cuda"
    train_ds = MemmapDenseDataset(images_path, masks_path, train_idx, spec.image_size)
    val_ds = MemmapDenseDataset(images_path, masks_path, val_idx, spec.image_size)
    test_ds = MemmapDenseDataset(images_path, masks_path, test_idx, spec.image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    num_layers = spec.num_layers
    num_lrs = len(resolved_lrs)

    print(
        f"Dense probing '{variant_tag}' on '{dataset_name}' "
        f"(train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, "
        f"L={num_layers}, D={spec.embed_dim}, C={num_classes}, img={spec.image_size}x{spec.image_size}, "
        f"mask={mask_h}x{mask_w}, norm={feature_norm}, epochs={epochs}, lrs={resolved_lrs}) "
        f"-> '{run_dir}' [device={target_device}, amp={amp}]"
    )

    probes: list[list[DenseLinearProbe]] = [
        [
            DenseLinearProbe(spec.embed_dim, num_classes, feature_norm=feature_norm).to(target_device)
            for _ in range(num_lrs)
        ]
        for _ in range(num_layers)
    ]
    optimizers: list[list[torch.optim.AdamW]] = [
        [
            torch.optim.AdamW(probes[l_i][lr_i].parameters(), lr=resolved_lrs[lr_i], weight_decay=weight_decay)
            for lr_i in range(num_lrs)
        ]
        for l_i in range(num_layers)
    ]
    schedulers: list[list[torch.optim.lr_scheduler.CosineAnnealingLR]] = [
        [
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[l_i][lr_i], T_max=epochs)
            for lr_i in range(num_lrs)
        ]
        for l_i in range(num_layers)
    ]

    train_loss_history = np.full((num_layers, num_lrs, epochs), np.nan, dtype=np.float64)
    val_miou_history = np.full((num_layers, num_lrs, epochs), np.nan, dtype=np.float64)
    best_val_miou = np.full(num_layers, -1.0, dtype=np.float64)
    best_lr_idx = np.zeros(num_layers, dtype=np.int64)
    best_epoch = np.ones(num_layers, dtype=np.int64)
    best_state_dicts: list[dict[str, torch.Tensor] | None] = [None] * num_layers
    best_opt_states: list[dict[str, Any] | None] = [None] * num_layers

    try:
        with BlockPatchExtractor(model=model, spec=spec, neurons_by_layer=neurons_by_layer) as extractor:
            for epoch in range(epochs):
                for l_i in range(num_layers):
                    for lr_i in range(num_lrs):
                        probes[l_i][lr_i].train()

                epoch_loss_sums = np.zeros((num_layers, num_lrs), dtype=np.float64)
                total_train_seen = 0

                for _orig_idx, imgs, masks in train_loader:
                    # imgs shape: (B, 3, image_size, image_size), masks shape: (B, H, W)
                    bsz = int(imgs.shape[0])
                    imgs_dev = imgs.to(target_device, non_blocking=pin_mem)
                    masks_dev = masks.to(target_device, non_blocking=pin_mem)

                    layer_grids = extractor.extract_batch(imgs_dev, use_amp=amp)
                    for l_i in range(num_layers):
                        # grid_f32 shape: (B, D, H_p, W_p)
                        grid_f32 = layer_grids[l_i].float()
                        for lr_i in range(num_lrs):
                            head = probes[l_i][lr_i]
                            opt = optimizers[l_i][lr_i]
                            opt.zero_grad(set_to_none=True)
                            logits_patch = head(grid_f32)
                            # logits_up shape: (B, C, mask_h, mask_w)
                            logits_up = F.interpolate(
                                logits_patch,
                                size=(mask_h, mask_w),
                                mode="bilinear",
                                align_corners=False,
                            )
                            loss = F.cross_entropy(logits_up, masks_dev)
                            loss.backward()
                            opt.step()
                            epoch_loss_sums[l_i, lr_i] += float(loss.item()) * bsz
                    del layer_grids
                    total_train_seen += bsz

                train_loss_history[:, :, epoch] = epoch_loss_sums / float(total_train_seen)
                for l_i in range(num_layers):
                    for lr_i in range(num_lrs):
                        schedulers[l_i][lr_i].step()

                should_val = ((epoch + 1) % val_every == 0) or (epoch == epochs - 1)
                if should_val:
                    for l_i in range(num_layers):
                        for lr_i in range(num_lrs):
                            probes[l_i][lr_i].eval()

                    # val_cms shape: (L, num_lrs, C, C)
                    val_cms = torch.zeros((num_layers, num_lrs, num_classes, num_classes), dtype=torch.int64, device=target_device)
                    with torch.no_grad():
                        for _orig_idx, imgs, masks in val_loader:
                            imgs_dev = imgs.to(target_device, non_blocking=pin_mem)
                            masks_dev = masks.to(target_device, non_blocking=pin_mem)
                            layer_grids = extractor.extract_batch(imgs_dev, use_amp=amp)
                            for l_i in range(num_layers):
                                grid_f32 = layer_grids[l_i].float()
                                for lr_i in range(num_lrs):
                                    logits_patch = probes[l_i][lr_i](grid_f32)
                                    logits_up = F.interpolate(
                                        logits_patch,
                                        size=(mask_h, mask_w),
                                        mode="bilinear",
                                        align_corners=False,
                                    )
                                    preds = logits_up.argmax(dim=1)
                                    update_confusion_matrix(val_cms[l_i, lr_i], preds, masks_dev, num_classes)
                            del layer_grids

                    val_cms_cpu = val_cms.cpu().numpy()
                    for l_i in range(num_layers):
                        for lr_i in range(num_lrs):
                            vm = metrics_from_confusion_matrix(val_cms_cpu[l_i, lr_i])
                            val_miou = float(vm["miou"])
                            val_miou_history[l_i, lr_i, epoch] = val_miou
                            if np.isfinite(val_miou) and val_miou > best_val_miou[l_i]:
                                best_val_miou[l_i] = val_miou
                                best_lr_idx[l_i] = lr_i
                                best_epoch[l_i] = epoch + 1
                                best_state_dicts[l_i] = {
                                    k: v.detach().cpu().clone()
                                    for k, v in probes[l_i][lr_i].state_dict().items()
                                }
                                if save_probes:
                                    best_opt_states[l_i] = optimizers[l_i][lr_i].state_dict()

                    print(
                        f"  Epoch {epoch + 1:>3}/{epochs} | "
                        f"mean_best_val_miou={float(np.mean(best_val_miou)):.4f} | "
                        f"peak_layer=L{int(np.argmax(best_val_miou)) + 1} ({float(np.max(best_val_miou)):.4f})"
                    )

            # Free training heads before final test pass
            del probes, optimizers, schedulers

            # Build best probe per layer and evaluate on held-out test split
            best_probes: list[DenseLinearProbe] = []
            for l_i in range(num_layers):
                sd = best_state_dicts[l_i]
                if sd is None:
                    raise RuntimeError(f"No best validation state_dict captured for layer {l_i + 1}.")
                head = DenseLinearProbe(spec.embed_dim, num_classes, feature_norm=feature_norm)
                head.load_state_dict(sd, strict=True)
                head = head.to(target_device)
                head.eval()
                best_probes.append(head)

            qual_indices = _select_qualitative_test_indices(
                masks_path=masks_path,
                test_indices=test_idx,
                num_classes=num_classes,
                wbc_labels=wbc_labels,
                max_examples=NUM_QUALITATIVE_SAMPLES,
            )
            qual_pos_map = {int(idx): pos for pos, idx in enumerate(qual_indices.tolist())}
            n_qual = int(len(qual_indices))
            qual_all_preds = np.empty((n_qual, num_layers, mask_h, mask_w), dtype=np.uint8)

            # test_cms shape: (L, C, C)
            test_cms = torch.zeros((num_layers, num_classes, num_classes), dtype=torch.int64, device=target_device)
            num_wbc = len(wbc_class_names) if wbc_class_names is not None else 0
            wbc_cms = (
                torch.zeros((num_layers, num_wbc, num_classes, num_classes), dtype=torch.int64, device=target_device)
                if wbc_labels is not None
                else None
            )

            with torch.no_grad():
                for orig_idx_batch, imgs, masks in test_loader:
                    imgs_dev = imgs.to(target_device, non_blocking=pin_mem)
                    masks_dev = masks.to(target_device, non_blocking=pin_mem)
                    orig_idx_list = [int(x) for x in orig_idx_batch.tolist()]
                    qual_hits = [
                        (batch_pos, qual_pos_map[orig_i])
                        for batch_pos, orig_i in enumerate(orig_idx_list)
                        if orig_i in qual_pos_map
                    ]
                    layer_grids = extractor.extract_batch(imgs_dev, use_amp=amp)
                    for l_i in range(num_layers):
                        grid_f32 = layer_grids[l_i].float()
                        logits_patch = best_probes[l_i](grid_f32)
                        logits_up = F.interpolate(
                            logits_patch,
                            size=(mask_h, mask_w),
                            mode="bilinear",
                            align_corners=False,
                        )
                        preds = logits_up.argmax(dim=1)
                        update_confusion_matrix(test_cms[l_i], preds, masks_dev, num_classes)

                        if wbc_cms is not None and wbc_labels is not None:
                            batch_wbc = wbc_labels[np.asarray(orig_idx_list, dtype=np.int64)]
                            for w_cls in sorted(set(batch_wbc.tolist())):
                                sel = torch.from_numpy(batch_wbc == w_cls).to(device=target_device)
                                update_confusion_matrix(wbc_cms[l_i, w_cls], preds[sel], masks_dev[sel], num_classes)

                        for batch_pos, q_pos in qual_hits:
                            qual_all_preds[q_pos, l_i] = preds[batch_pos].cpu().numpy().astype(np.uint8)
                    del layer_grids

        # Compute exact test metrics
        test_cms_np = test_cms.cpu().numpy()
        global_arrays: dict[str, np.ndarray] = {
            key: np.empty(num_layers, dtype=np.float64) for key, _lbl in GLOBAL_METRIC_SPECS
        }
        per_class_iou = np.empty((num_layers, num_classes), dtype=np.float64)
        per_class_dice = np.empty((num_layers, num_classes), dtype=np.float64)
        per_class_acc = np.empty((num_layers, num_classes), dtype=np.float64)

        for l_i in range(num_layers):
            m = metrics_from_confusion_matrix(test_cms_np[l_i])
            for key, _lbl in GLOBAL_METRIC_SPECS:
                global_arrays[key][l_i] = float(m[key])
            per_class_iou[l_i] = m["per_class_iou"]
            per_class_dice[l_i] = m["per_class_dice"]
            per_class_acc[l_i] = m["per_class_acc"]

        best_miou_layer_idx = (
            int(np.nanargmax(global_arrays["miou"])) if np.any(np.isfinite(global_arrays["miou"])) else num_layers - 1
        )
        qual_layer_indices = np.array(
            sorted(set([num_layers // 4, num_layers // 2, best_miou_layer_idx, num_layers - 1])),
            dtype=np.int64,
        )

        # Load qualitative RGB images and ground-truth masks
        imgs_mm = np.load(images_path, mmap_mode="r")
        masks_mm = np.load(masks_path, mmap_mode="r")
        try:
            qual_images = np.stack([np.array(imgs_mm[int(i)], copy=True) for i in qual_indices], axis=0).astype(np.uint8)
            qual_gt_masks = np.stack([np.array(masks_mm[int(i)], copy=True) for i in qual_indices], axis=0).astype(np.uint8)
        finally:
            del imgs_mm, masks_mm

        qual_pred_masks = qual_all_preds[:, qual_layer_indices, :, :]
        qual_per_image_miou = np.empty((n_qual, len(qual_layer_indices)), dtype=np.float64)
        for q_i in range(n_qual):
            gt_t = torch.from_numpy(qual_gt_masks[q_i].astype(np.int64))
            for m_i in range(len(qual_layer_indices)):
                cm_img = torch.zeros((num_classes, num_classes), dtype=torch.int64)
                pred_t = torch.from_numpy(qual_pred_masks[q_i, m_i].astype(np.int64))
                update_confusion_matrix(cm_img, pred_t, gt_t, num_classes)
                qual_per_image_miou[q_i, m_i] = float(metrics_from_confusion_matrix(cm_img.numpy())["miou"])

        qual_filenames = np.array([filenames[int(i)] for i in qual_indices], dtype=np.str_)

        payload: dict[str, np.ndarray] = {
            **global_arrays,
            "per_class_iou": per_class_iou,
            "per_class_dice": per_class_dice,
            "per_class_acc": per_class_acc,
            "block_patch_confusion_matrix": test_cms_np,
            "val_miou_history": val_miou_history,
            "train_loss_history": train_loss_history,
            "best_val_miou": best_val_miou,
            "best_lr_idx": best_lr_idx,
            "best_lr": np.array([resolved_lrs[int(i)] for i in best_lr_idx], dtype=np.float64),
            "best_epoch": best_epoch,
            "mask_class_names": np.array(mask_class_names, dtype=np.str_),
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "qual_indices": qual_indices,
            "qual_layer_indices": qual_layer_indices,
            "qual_images": qual_images,
            "qual_gt_masks": qual_gt_masks,
            "qual_pred_masks": qual_pred_masks,
            "qual_per_image_miou": qual_per_image_miou,
            "qual_filenames": qual_filenames,
        }

        if wbc_cms is not None and wbc_class_names is not None and wbc_labels is not None:
            wbc_cms_np = wbc_cms.cpu().numpy()
            per_wbc_miou = np.empty((num_layers, num_wbc), dtype=np.float64)
            per_wbc_fg_miou = np.empty((num_layers, num_wbc), dtype=np.float64)
            for l_i in range(num_layers):
                for w_i in range(num_wbc):
                    wm = metrics_from_confusion_matrix(wbc_cms_np[l_i, w_i])
                    per_wbc_miou[l_i, w_i] = float(wm["miou"])
                    per_wbc_fg_miou[l_i, w_i] = float(wm["fg_miou"])
            payload["per_wbc_miou"] = per_wbc_miou
            payload["per_wbc_fg_miou"] = per_wbc_fg_miou
            payload["wbc_class_names"] = np.array(wbc_class_names, dtype=np.str_)
            payload["qual_wbc_labels"] = np.array(
                [wbc_class_names[int(wbc_labels[int(i)])] for i in qual_indices],
                dtype=np.str_,
            )

        if save_probes:
            ckpt_dir = run_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_payload = {
                "model_name": spec.model_name,
                "ttr": use_ttr,
                "dataset_name": dataset_name,
                "feature_norm": feature_norm,
                "mask_class_names": mask_class_names,
                "seed": seed,
                "layers": [
                    {
                        "layer_1based": l_i + 1,
                        "model_state_dict": best_state_dicts[l_i],
                        "optimizer_state_dict": best_opt_states[l_i],
                        "epoch": int(best_epoch[l_i]),
                        "val_miou": float(best_val_miou[l_i]),
                        "lr": float(resolved_lrs[int(best_lr_idx[l_i])]),
                    }
                    for l_i in range(num_layers)
                ],
            }
            torch.save(ckpt_payload, ckpt_dir / "best_probes.pt")

        title_prefix = f"{dataset_name} ({variant_tag}, block)"
        print(f"Rendering dense probing plots in '{plots_dir}'...")
        _render_all_plots(
            plots_dir=plots_dir,
            payload=payload,
            mask_class_names=mask_class_names,
            wbc_class_names=wbc_class_names,
            lr_grid=resolved_lrs,
            num_layers=num_layers,
            title_prefix=title_prefix,
        )

        np.savez(tmp_metrics_path, **payload)

        summary: dict[str, Any] = {
            "run_name": resolved_run_name,
            "model_name": spec.model_name,
            "base_model_name": spec.model_name,
            "variant_name": variant_tag,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "dataset_name": dataset_name,
            "dataset_dir": str(dataset_dir),
            "output_dir": str(run_dir),
            "ttr": use_ttr,
            "calibration_dir": str(calibration_cfg["calibration_dir"]) if calibration_cfg is not None else None,
            "num_layers": int(num_layers),
            "embed_dim": int(spec.embed_dim),
            "patch_size": int(spec.patch_size),
            "image_size": int(spec.image_size),
            "mask_hw": [mask_h, mask_w],
            "num_classes": int(num_classes),
            "mask_class_names": mask_class_names,
            "wbc_class_names": wbc_class_names,
            "split_sizes": {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
            },
            "feature_norm": feature_norm,
            "epochs": int(epochs),
            "lr_grid": resolved_lrs,
            "weight_decay": float(weight_decay),
            "batch_size": int(batch_size),
            "val_every": int(val_every),
            "amp": bool(amp),
            "seed": int(seed),
            "best_layer_by_metric": {
                key: {
                    "layer": int(np.nanargmax(global_arrays[key])) + 1,
                    "best_score": float(np.nanmax(global_arrays[key])),
                    "last_score": float(global_arrays[key][-1]),
                    "gain_over_last": float(np.nanmax(global_arrays[key]) - global_arrays[key][-1]),
                }
                for key, _lbl in GLOBAL_METRIC_SPECS
                if np.any(np.isfinite(global_arrays[key]))
            },
            "best_layer_per_class_iou": {
                mask_class_names[c_i]: {
                    "layer": int(np.nanargmax(per_class_iou[:, c_i])) + 1,
                    "best_iou": float(np.nanmax(per_class_iou[:, c_i])),
                    "last_iou": float(per_class_iou[-1, c_i]),
                }
                for c_i in range(num_classes)
                if np.any(np.isfinite(per_class_iou[:, c_i]))
            },
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        with tmp_summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")

        os.replace(tmp_metrics_path, final_metrics_path)
        os.replace(tmp_summary_path, final_summary_path)
    except Exception as exc:
        print(f"Error during dense probing for '{dataset_name}' / '{variant_tag}': {exc}")
        traceback.print_exc()
        for tmp_path in (tmp_metrics_path, tmp_summary_path):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(
        f"Dense probing complete. Best test mIoU: L{best_miou_layer_idx + 1} "
        f"({float(global_arrays['miou'][best_miou_layer_idx]):.4f}). Saved outputs to '{run_dir}'."
    )
    return run_dir


def evaluate_dense_probing(
    model_name: str,
    checkpoint_path: Path,
    dataset_name: str,
    dataset_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    run_name: str | None = None,
    calibration_dir: Path | None = None,
    top_k: int | None = None,
    external_dinobloom_dir: Path = DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    image_size: int = DEFAULT_INPUT_SIZE,
    feature_norm: str = DEFAULT_FEATURE_NORM,
    epochs: int = DEFAULT_EPOCHS,
    lr_grid: list[float] | None = None,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    val_every: int = DEFAULT_VAL_EVERY,
    amp: bool = False,
    save_probes: bool = False,
    max_samples: int | None = None,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Path:
    """Load a frozen backbone (and optional TTR calibration) and run layer-wise dense probing."""
    resolved_ckpt = _validate_checkpoint_path(checkpoint_path)
    model, spec = load_backbone(
        model_name=model_name,
        checkpoint_path=resolved_ckpt,
        external_dinobloom_dir=external_dinobloom_dir,
        image_size=image_size,
    )

    calibration_cfg: dict[str, Any] | None = None
    if calibration_dir is not None:
        calibration_cfg = load_calibration_config(
            calibration_dir=calibration_dir,
            top_k=top_k,
            checkpoint_path_override=resolved_ckpt,
            dataset_dir_override=dataset_dir,
            dataset_name_override=dataset_name,
        )
        if str(calibration_cfg["model_name"]) != model_name:
            raise ValueError(
                f"Calibration model_name='{calibration_cfg['model_name']}' != --model-name='{model_name}'."
            )
        if int(calibration_cfg["image_size"]) != int(image_size):
            raise ValueError(
                f"Calibration image_size={calibration_cfg['image_size']} != --image-size={image_size}."
            )
        if int(calibration_cfg["num_layers"]) != spec.num_layers:
            raise ValueError(
                f"Calibration num_layers={calibration_cfg['num_layers']} != backbone num_layers={spec.num_layers}."
            )

    return evaluate_dense_probing_with_model(
        model=model,
        spec=spec,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        run_name=run_name,
        checkpoint_path=resolved_ckpt,
        calibration_cfg=calibration_cfg,
        feature_norm=feature_norm,
        epochs=epochs,
        lr_grid=lr_grid,
        weight_decay=weight_decay,
        batch_size=batch_size,
        num_workers=num_workers,
        val_every=val_every,
        amp=amp,
        save_probes=save_probes,
        max_samples=max_samples,
        seed=seed,
        overwrite=overwrite,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    default_workers = min(8, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen ViT/DINOv2/DinoBloom block patch tokens across all layers on the fly "
            "using lightweight 1x1 linear dense segmentation probes."
        )
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        choices=SUPPORTED_MODELS,
        help="Backbone identifier (required unless --replot-dir is provided).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Path to model checkpoint (.pth) (required unless --replot-dir is provided).",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset identifier used in output naming (required unless --replot-dir is provided).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Preprocessed dataset directory containing images.npy, masks.npy, and meta.npz (required unless --replot-dir is provided).",
    )
    parser.add_argument(
        "--replot-dir",
        type=Path,
        default=None,
        help="Regenerate all 7 plots from an existing dense probing run folder without GPU/backbone.",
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
        help="Subfolder name under --output-dir (default: <dataset_name>_<model_name>[_ttr]_dense_probing).",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=None,
        help="Optional run folder from src/find_register_neurons.py to enable Test-Time Register hooks.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional cap on top register neurons from register_neurons.json when --calibration-dir is set.",
    )
    parser.add_argument(
        "--external-dinobloom-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_DINOBLOOM_DIR,
        help=f"Path to cloned MarrLab/DinoBloom repository (default: {DEFAULT_EXTERNAL_DINOBLOOM_DIR}).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_INPUT_SIZE,
        help=f"Model input resolution (default: {DEFAULT_INPUT_SIZE}).",
    )
    parser.add_argument(
        "--feature-norm",
        type=str,
        choices=FEATURE_NORM_MODES,
        default=DEFAULT_FEATURE_NORM,
        help=f"Feature normalization before the 1x1 linear head (default: {DEFAULT_FEATURE_NORM}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of linear probe training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--lr-grid",
        nargs="+",
        type=float,
        default=list(DEFAULT_LR_GRID),
        help=f"Learning rates evaluated simultaneously per layer (default: {list(DEFAULT_LR_GRID)}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help=f"AdamW weight decay (default: {DEFAULT_WEIGHT_DECAY}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help=f"DataLoader worker processes (default: {default_workers}).",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=DEFAULT_VAL_EVERY,
        help=f"Run validation every N epochs (default: {DEFAULT_VAL_EVERY}).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA bfloat16 autocast for frozen backbone forward pass.",
    )
    parser.add_argument(
        "--save-probes",
        action="store_true",
        help="Save best per-layer linear probe checkpoints under <run_dir>/checkpoints/best_probes.pt.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on samples per split for quick smoke testing.",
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
        help="Overwrite existing output files if present.",
    )

    args = parser.parse_args(argv)
    if args.replot_dir is not None:
        return args

    missing = [
        flag
        for flag, val in (
            ("--model-name", args.model_name),
            ("--checkpoint-path", args.checkpoint_path),
            ("--dataset-name", args.dataset_name),
            ("--dataset-dir", args.dataset_dir),
        )
        if val is None
    ]
    if missing:
        parser.error(f"Missing required arguments (unless --replot-dir is provided): {', '.join(missing)}.")
    return args


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.replot_dir is not None:
        replot_from_run(args.replot_dir)
        return
    evaluate_dense_probing(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint_path,
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        run_name=args.run_name,
        calibration_dir=args.calibration_dir,
        top_k=args.top_k,
        external_dinobloom_dir=args.external_dinobloom_dir,
        image_size=args.image_size,
        feature_norm=args.feature_norm,
        epochs=args.epochs,
        lr_grid=args.lr_grid,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_every=args.val_every,
        amp=args.amp,
        save_probes=args.save_probes,
        max_samples=args.max_samples,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
