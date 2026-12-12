#!/usr/bin/env python3
"""Layer-wise token, attention, norm, and cosine similarity extraction for ViT/DINOv2/DinoBloom backbones."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXTERNAL_DINOBLOOM_DIR = REPO_ROOT / "external" / "DinoBloom"

DEFAULT_INPUT_SIZE: int = 224
DEFAULT_BATCH_SIZE: int = 128
DEFAULT_SEED: int = 42

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
REPRESENTATION_NAMES: tuple[str, str, str] = ("attn", "ffn", "block")
SUPPORTED_MODELS: tuple[str, ...] = (
    "dinobloom_l",
    "dinobloom_b",
    "dinobloom_s",
    "dinov2_l",
    "vit_l_16",
)


@dataclass(frozen=True)
class ModelSpec:
    """Architectural metadata needed for hook registration and output tensor allocation."""

    model_name: str
    family: str
    num_layers: int
    embed_dim: int
    num_heads: int
    patch_size: int
    image_size: int
    num_patches: int
    num_register_tokens: int


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set global RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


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
    raise ValueError(f"Unsupported normalization method '{method}'. Expected 'l2' or 'layernorm'.")


def _extract_dinov2_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Normalize DinoBloom training checkpoints or flat DINOv2 state dicts into a backbone state_dict."""
    if "teacher" in ckpt:
        teacher_sd = ckpt["teacher"]
        if not isinstance(teacher_sd, dict):
            raise TypeError(f"Expected dict under ckpt['teacher'], got {type(teacher_sd)}.")
        backbone_sd = {
            k.removeprefix("backbone."): v
            for k, v in teacher_sd.items()
            if k.startswith("backbone.")
        }
        if not backbone_sd:
            raise ValueError("Checkpoint contains 'teacher' but no 'backbone.*' keys were found.")
        return backbone_sd

    if "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]

    return ckpt


def _validate_checkpoint_path(checkpoint_path: Path) -> Path:
    """Validate that the required checkpoint file exists."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' does not exist.")
    return checkpoint_path


def load_backbone(
    model_name: str,
    checkpoint_path: Path,
    external_dinobloom_dir: Path = DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    image_size: int = DEFAULT_INPUT_SIZE,
) -> tuple[nn.Module, ModelSpec]:
    """Load an offline ViT/DINOv2/DinoBloom backbone and build its ModelSpec."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Expected one of: {SUPPORTED_MODELS}.")

    resolved_ckpt = _validate_checkpoint_path(checkpoint_path)

    if model_name in {"dinobloom_l", "dinobloom_b", "dinobloom_s", "dinov2_l"}:
        if not external_dinobloom_dir.is_dir():
            raise FileNotFoundError(
                f"External DinoBloom repository not found at '{external_dinobloom_dir}'."
            )
        ext_str = str(external_dinobloom_dir)
        if ext_str not in sys.path:
            sys.path.insert(0, ext_str)

        from dinov2.hub.backbones import dinov2_vitb14, dinov2_vitl14, dinov2_vits14

        builders = {
            "dinobloom_s": dinov2_vits14,
            "dinobloom_b": dinov2_vitb14,
            "dinobloom_l": dinov2_vitl14,
            "dinov2_l": dinov2_vitl14,
        }
        model = builders[model_name](pretrained=False)

        raw_ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
        if not isinstance(raw_ckpt, dict):
            raise TypeError(f"Expected checkpoint dict in '{resolved_ckpt}', got {type(raw_ckpt)}.")
        state_dict = _extract_dinov2_state_dict(raw_ckpt)

        if "pos_embed" in state_dict and model.pos_embed.shape != state_dict["pos_embed"].shape:
            model.pos_embed = nn.Parameter(torch.zeros_like(state_dict["pos_embed"]))

        model.load_state_dict(state_dict, strict=True)
        model.eval()

        patch_size = int(model.patch_embed.patch_size[0])
        if image_size % patch_size != 0:
            raise ValueError(f"image_size={image_size} must be divisible by patch_size={patch_size}.")
        spec = ModelSpec(
            model_name=model_name,
            family="dinov2",
            num_layers=len(model.blocks),
            embed_dim=int(model.embed_dim),
            num_heads=int(model.blocks[0].attn.num_heads),
            patch_size=patch_size,
            image_size=image_size,
            num_patches=(image_size // patch_size) ** 2,
            num_register_tokens=int(model.num_register_tokens),
        )
        return model, spec

    # TorchVision ViT-L/16
    model = models.vit_l_16(weights=None)
    state_dict = torch.load(resolved_ckpt, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected state_dict dict in '{resolved_ckpt}', got {type(state_dict)}.")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    patch_size = int(model.patch_size)
    if image_size != int(model.image_size):
        raise ValueError(
            f"TorchVision ViT '{model_name}' expects image_size={model.image_size}, got {image_size}."
        )
    if image_size % patch_size != 0:
        raise ValueError(f"image_size={image_size} must be divisible by patch_size={patch_size}.")

    spec = ModelSpec(
        model_name=model_name,
        family="torchvision_vit",
        num_layers=len(model.encoder.layers),
        embed_dim=int(model.hidden_dim),
        num_heads=int(model.encoder.layers[0].num_heads),
        patch_size=patch_size,
        image_size=image_size,
        num_patches=(image_size // patch_size) ** 2,
        num_register_tokens=0,
    )
    return model, spec


class MemmapImageDataset(Dataset[tuple[int, torch.Tensor]]):
    """Memory-mapped image dataset returning (index, preprocessed float32 RGB tensor)."""

    def __init__(self, images_path: Path, image_size: int) -> None:
        if not images_path.is_file():
            raise FileNotFoundError(f"Image array '{images_path}' does not exist.")
        self.images_path = images_path
        arr = np.load(images_path, mmap_mode="r")
        try:
            if arr.ndim != 4 or arr.shape[3] != 3:
                raise ValueError(f"Expected 4D RGB array (N, H, W, 3) in '{images_path}', got {arr.shape}.")
            if arr.dtype != np.uint8:
                raise ValueError(f"Expected uint8 array in '{images_path}', got {arr.dtype}.")
            self.num_samples = int(arr.shape[0])
        finally:
            del arr

        self._mmap: np.ndarray | None = None
        self.transform = v2.Compose(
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
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        if self._mmap is None:
            self._mmap = np.load(self.images_path, mmap_mode="r")
        # img_hwc shape: (H, W, 3), uint8
        img_hwc = np.array(self._mmap[idx], copy=True)
        # img_chw shape: (3, H, W), uint8
        img_chw = torch.from_numpy(img_hwc).permute(2, 0, 1)
        # tensor shape: (3, image_size, image_size), float32
        tensor = self.transform(img_chw)
        return idx, tensor


class LayerWiseExtractor:
    """Non-invasive forward-hook extractor for per-layer tokens, norms, cosines, and CLS->patch attention."""

    def __init__(self, model: nn.Module, spec: ModelSpec) -> None:
        self.model = model
        self.spec = spec
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._rep_buffers: dict[str, dict[int, dict[str, torch.Tensor]]] = {
            rep: {} for rep in REPRESENTATION_NAMES
        }
        self._attn_buffer: dict[int, torch.Tensor] = {}
        self._register_hooks()

    def __enter__(self) -> LayerWiseExtractor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks()

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _clear_buffers(self) -> None:
        for rep in REPRESENTATION_NAMES:
            self._rep_buffers[rep].clear()
        self._attn_buffer.clear()

    def _summarize_tokens(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute CLS, mean patch, L2 norms, and CLS-vs-patch cosine similarity from (B, T, D)."""
        # tokens shape: (B, T, D)
        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor (B, T, D), got shape {tuple(tokens.shape)}.")
        expected_tokens = 1 + self.spec.num_register_tokens + self.spec.num_patches
        if tokens.shape[1] != expected_tokens or tokens.shape[2] != self.spec.embed_dim:
            raise ValueError(
                f"Unexpected token shape {tuple(tokens.shape)}; expected "
                f"(B, {expected_tokens}, {self.spec.embed_dim})."
            )

        tok_f32 = tokens.detach().float()
        # cls_tok shape: (B, D)
        cls_tok = tok_f32[:, 0, :]
        # patch_toks shape: (B, P, D)
        patch_toks = tok_f32[:, 1 + self.spec.num_register_tokens :, :]
        # patch_mean shape: (B, D)
        patch_mean = patch_toks.mean(dim=1)

        # cls_norm shape: (B,), patch_norm shape: (B, P)
        cls_norm = torch.linalg.vector_norm(cls_tok, ord=2, dim=-1)
        patch_norm = torch.linalg.vector_norm(patch_toks, ord=2, dim=-1)

        # cls_unit shape: (B, D), patch_unit shape: (B, P, D)
        cls_unit = F.normalize(cls_tok, p=2, dim=-1, eps=1e-12)
        patch_unit = F.normalize(patch_toks, p=2, dim=-1, eps=1e-12)
        # cls_patch_cosine shape: (B, P)
        cls_patch_cosine = (patch_unit * cls_unit.unsqueeze(1)).sum(dim=-1)

        return {
            "cls": cls_tok.cpu(),
            "patch_mean": patch_mean.cpu(),
            "cls_norm": cls_norm.cpu(),
            "patch_norm": patch_norm.cpu(),
            "cls_patch_cosine": cls_patch_cosine.cpu(),
        }

    def _compute_cls_to_patch_probs(
        self,
        q_cls: torch.Tensor,
        k_all: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Compute raw post-softmax CLS->patch probabilities of shape (B, H, P)."""
        # q_cls shape: (B, H, 1, head_dim), k_all shape: (B, H, T, head_dim)
        # logits shape: (B, H, T)
        logits = ((q_cls * scale) @ k_all.transpose(-2, -1)).squeeze(2)
        # probs shape: (B, H, T)
        probs = torch.softmax(logits, dim=-1)
        # cls_to_patch shape: (B, H, P)
        cls_to_patch = probs[:, :, 1 + self.spec.num_register_tokens :]
        return cls_to_patch.detach().cpu()

    def _register_hooks(self) -> None:
        if self.spec.family == "dinov2":
            self._register_dinov2_hooks()
        elif self.spec.family == "torchvision_vit":
            self._register_torchvision_vit_hooks()
        else:
            raise ValueError(f"Unsupported model family '{self.spec.family}'.")

    def _register_dinov2_hooks(self) -> None:
        if getattr(self.model, "chunked_blocks", False):
            blocks = [
                blk
                for chunk in self.model.blocks
                for blk in chunk
                if not isinstance(blk, nn.Identity)
            ]
        else:
            blocks = list(self.model.blocks)

        if len(blocks) != self.spec.num_layers:
            raise ValueError(f"Expected {self.spec.num_layers} blocks, found {len(blocks)}.")

        num_heads = self.spec.num_heads
        embed_dim = self.spec.embed_dim
        head_dim = embed_dim // num_heads

        for layer_idx, block in enumerate(blocks):
            def make_rep_hook(rep_name: str, idx: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    self._rep_buffers[rep_name][idx] = self._summarize_tokens(output)
                return _hook

            self._handles.append(block.ls1.register_forward_hook(make_rep_hook("attn", layer_idx)))
            self._handles.append(block.ls2.register_forward_hook(make_rep_hook("ffn", layer_idx)))
            self._handles.append(block.register_forward_hook(make_rep_hook("block", layer_idx)))

            attn_scale = float(block.attn.scale)

            def make_qkv_hook(idx: int, scale: float):
                def _qkv_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    # output shape: (B, T, 3 * embed_dim)
                    bsz, seq_len, three_dim = output.shape
                    if three_dim != 3 * embed_dim:
                        raise ValueError(f"Expected last dim {3 * embed_dim}, got {three_dim}.")
                    # qkv shape: (B, T, 3, H, head_dim)
                    qkv = output.detach().float().reshape(bsz, seq_len, 3, num_heads, head_dim)
                    # q_cls shape: (B, H, 1, head_dim)
                    q_cls = qkv[:, 0:1, 0, :, :].permute(0, 2, 1, 3)
                    # k_all shape: (B, H, T, head_dim)
                    k_all = qkv[:, :, 1, :, :].permute(0, 2, 1, 3)
                    self._attn_buffer[idx] = self._compute_cls_to_patch_probs(q_cls, k_all, scale)
                return _qkv_hook

            self._handles.append(block.attn.qkv.register_forward_hook(make_qkv_hook(layer_idx, attn_scale)))

    def _register_torchvision_vit_hooks(self) -> None:
        layers = self.model.encoder.layers
        if len(layers) != self.spec.num_layers:
            raise ValueError(f"Expected {self.spec.num_layers} layers, found {len(layers)}.")

        num_heads = self.spec.num_heads
        embed_dim = self.spec.embed_dim
        head_dim = embed_dim // num_heads
        attn_scale = head_dim**-0.5

        for layer_idx, block in enumerate(layers):
            mha = block.self_attention
            if not getattr(mha, "_qkv_same_embed_dim", False):
                raise ValueError("TorchVision MHA must use packed in_proj_weight (_qkv_same_embed_dim=True).")
            if not getattr(mha, "batch_first", False):
                raise ValueError("TorchVision MHA must have batch_first=True.")

            def make_mha_hook(idx: int):
                def _mha_hook(module: nn.MultiheadAttention, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
                    attn_out = output[0]
                    self._rep_buffers["attn"][idx] = self._summarize_tokens(attn_out)

                    x_in = inputs[0].detach().float()
                    # x_in shape: (B, T, D)
                    bsz, seq_len, dim = x_in.shape
                    if dim != embed_dim:
                        raise ValueError(f"Expected embed_dim={embed_dim}, got {dim}.")
                    bias = module.in_proj_bias.detach().float() if module.in_proj_bias is not None else None
                    # qkv shape: (B, T, 3 * D)
                    qkv = F.linear(x_in, module.in_proj_weight.detach().float(), bias)
                    q_all, k_all_flat, _ = qkv.chunk(3, dim=-1)
                    # q_cls shape: (B, H, 1, head_dim)
                    q_cls = q_all[:, 0:1, :].reshape(bsz, 1, num_heads, head_dim).permute(0, 2, 1, 3)
                    # k_all shape: (B, H, T, head_dim)
                    k_all = k_all_flat.reshape(bsz, seq_len, num_heads, head_dim).permute(0, 2, 1, 3)
                    self._attn_buffer[idx] = self._compute_cls_to_patch_probs(q_cls, k_all, attn_scale)
                return _mha_hook

            def make_rep_hook(rep_name: str, idx: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    self._rep_buffers[rep_name][idx] = self._summarize_tokens(output)
                return _hook

            self._handles.append(block.self_attention.register_forward_hook(make_mha_hook(layer_idx)))
            self._handles.append(block.mlp.register_forward_hook(make_rep_hook("ffn", layer_idx)))
            self._handles.append(block.register_forward_hook(make_rep_hook("block", layer_idx)))

    def extract_batch(self, images: torch.Tensor) -> dict[str, np.ndarray]:
        """Run one forward pass and return stacked float32 NumPy arrays across all layers."""
        # images shape: (B, 3, image_size, image_size)
        self._clear_buffers()
        with torch.no_grad():
            self.model(images)

        num_layers = self.spec.num_layers
        outputs: dict[str, np.ndarray] = {}

        for rep in REPRESENTATION_NAMES:
            rep_layers = self._rep_buffers[rep]
            if len(rep_layers) != num_layers:
                raise RuntimeError(
                    f"Hook capture incomplete for '{rep}': captured {len(rep_layers)}/{num_layers} layers."
                )
            for metric_key, out_prefix in (
                ("cls", "cls"),
                ("patch_mean", "patch_mean"),
                ("cls_norm", "cls_norm"),
                ("patch_norm", "patch_norm"),
                ("cls_patch_cosine", "cls_patch_cosine"),
            ):
                # stacked shape: (B, L, ...)
                stacked = torch.stack([rep_layers[i][metric_key] for i in range(num_layers)], dim=1)
                outputs[f"{out_prefix}_{rep}"] = stacked.numpy().astype(np.float32, copy=False)

        if len(self._attn_buffer) != num_layers:
            raise RuntimeError(
                f"Hook capture incomplete for 'cls_to_patch_attn': "
                f"captured {len(self._attn_buffer)}/{num_layers} layers."
            )
        # attn_stacked shape: (B, L, H, P)
        attn_stacked = torch.stack([self._attn_buffer[i] for i in range(num_layers)], dim=1)
        outputs["cls_to_patch_attn"] = attn_stacked.numpy().astype(np.float32, copy=False)
        return outputs


def _output_shapes_for_spec(num_samples: int, spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    """Return the exact output array shapes for all 16 extracted arrays."""
    shapes: dict[str, tuple[int, ...]] = {}
    for rep in REPRESENTATION_NAMES:
        shapes[f"cls_{rep}"] = (num_samples, spec.num_layers, spec.embed_dim)
        shapes[f"patch_mean_{rep}"] = (num_samples, spec.num_layers, spec.embed_dim)
        shapes[f"cls_norm_{rep}"] = (num_samples, spec.num_layers)
        shapes[f"patch_norm_{rep}"] = (num_samples, spec.num_layers, spec.num_patches)
        shapes[f"cls_patch_cosine_{rep}"] = (num_samples, spec.num_layers, spec.num_patches)
    shapes["cls_to_patch_attn"] = (num_samples, spec.num_layers, spec.num_heads, spec.num_patches)
    return shapes


def _verify_saved_arrays(
    tmp_paths: dict[str, Path],
    expected_shapes: dict[str, tuple[int, ...]],
) -> None:
    """Reload each temporary .npy file with mmap_mode='r' and verify shape, dtype, and finiteness."""
    for name, tmp_path in tmp_paths.items():
        expected_shape = expected_shapes[name]
        arr = np.load(tmp_path, mmap_mode="r")
        try:
            if arr.shape != expected_shape:
                raise ValueError(f"Array '{name}' has shape {arr.shape}, expected {expected_shape}.")
            if arr.dtype != np.float32:
                raise ValueError(f"Array '{name}' has dtype {arr.dtype}, expected float32.")
            if expected_shape[0] > 0:
                if not np.isfinite(arr[0]).all() or not np.isfinite(arr[-1]).all():
                    raise ValueError(f"Non-finite values detected in '{name}'.")
        finally:
            del arr


def extract_with_model(
    model: nn.Module,
    spec: ModelSpec,
    dataset_name: str,
    dataset_dir: Path,
    output_dir: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
) -> Path:
    """Run layer-wise feature extraction using a pre-loaded model and write memmap .npy outputs."""
    if not dataset_name:
        raise ValueError("dataset_name must be a non-empty string.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    set_seed(seed)
    target_device = device if device is not None else get_device()
    model = model.to(target_device)
    model.eval()

    images_path = dataset_dir / "images.npy"
    dataset = MemmapImageDataset(images_path=images_path, image_size=spec.image_size)
    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError(f"Dataset at '{images_path}' has 0 samples.")

    run_out_dir = output_dir / dataset_name / spec.model_name
    final_manifest_path = run_out_dir / "manifest.json"
    expected_shapes = _output_shapes_for_spec(num_samples, spec)

    if not overwrite:
        if final_manifest_path.exists():
            raise FileExistsError(
                f"Output '{final_manifest_path}' already exists. Pass --overwrite to replace existing files."
            )
        for name in expected_shapes:
            candidate = run_out_dir / f"{name}.npy"
            if candidate.exists():
                raise FileExistsError(
                    f"Output '{candidate}' already exists. Pass --overwrite to replace existing files."
                )

    run_out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npy_paths: dict[str, Path] = {
        name: run_out_dir / f"{name}.tmp.npy" for name in expected_shapes
    }
    tmp_manifest_path = run_out_dir / "manifest.tmp.json"

    for tmp_path in [*tmp_npy_paths.values(), tmp_manifest_path]:
        if tmp_path.exists():
            tmp_path.unlink()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(target_device.type == "cuda"),
    )

    print(
        f"Extracting '{spec.model_name}' on '{dataset_name}' ({num_samples} samples) -> "
        f"'{run_out_dir}' [device={target_device}, batch_size={batch_size}, num_workers={num_workers}]"
    )

    memmaps: dict[str, np.ndarray] = {}
    try:
        for name, shape in expected_shapes.items():
            memmaps[name] = np.lib.format.open_memmap(
                tmp_npy_paths[name],
                mode="w+",
                dtype=np.float32,
                shape=shape,
            )

        written = 0
        with LayerWiseExtractor(model=model, spec=spec) as extractor:
            for indices, batch_images in loader:
                # batch_images shape: (B, 3, image_size, image_size)
                batch_size_cur = int(batch_images.shape[0])
                expected_indices = torch.arange(written, written + batch_size_cur, dtype=indices.dtype)
                if not torch.equal(indices, expected_indices):
                    raise RuntimeError("DataLoader returned out-of-order indices.")

                batch_device = batch_images.to(target_device, non_blocking=(target_device.type == "cuda"))
                batch_outputs = extractor.extract_batch(batch_device)

                end_idx = written + batch_size_cur
                for name, arr in batch_outputs.items():
                    memmaps[name][written:end_idx] = arr
                written = end_idx

        if written != num_samples:
            raise RuntimeError(f"Expected {num_samples} samples written, got {written}.")

        for mm in memmaps.values():
            mm.flush()
        memmaps.clear()

        manifest: dict[str, Any] = {
            "model_name": spec.model_name,
            "family": spec.family,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "dataset_name": dataset_name,
            "dataset_dir": str(dataset_dir),
            "output_dir": str(run_out_dir),
            "num_samples": int(num_samples),
            "num_layers": int(spec.num_layers),
            "embed_dim": int(spec.embed_dim),
            "num_heads": int(spec.num_heads),
            "patch_size": int(spec.patch_size),
            "image_size": int(spec.image_size),
            "num_patches": int(spec.num_patches),
            "num_register_tokens": int(spec.num_register_tokens),
            "dtype": "float32",
            "patch_pooling": "mean",
            "normalized": False,
            "cls_to_patch_attention": "raw_post_softmax_pre_value_per_head",
            "hook_points": {
                "dinov2": {"attn": "block.ls1", "ffn": "block.ls2", "block": "block"},
                "torchvision_vit": {
                    "attn": "block.self_attention[0]",
                    "ffn": "block.mlp",
                    "block": "block",
                },
            }[spec.family],
            "arrays": {name: list(shape) for name, shape in expected_shapes.items()},
            "seed": int(seed),
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        with tmp_manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")

        _verify_saved_arrays(tmp_npy_paths, expected_shapes)

        for name, tmp_path in tmp_npy_paths.items():
            os.replace(tmp_path, run_out_dir / f"{name}.npy")
        os.replace(tmp_manifest_path, final_manifest_path)

        os.chmod(run_out_dir, 0o775)
        for name in expected_shapes:
            os.chmod(run_out_dir / f"{name}.npy", 0o664)
        os.chmod(final_manifest_path, 0o664)
    except Exception as exc:
        print(f"Error extracting '{spec.model_name}' on '{dataset_name}': {exc}")
        traceback.print_exc()
        memmaps.clear()
        for tmp_path in [*tmp_npy_paths.values(), tmp_manifest_path]:
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(f"Saved '{spec.model_name}' layer-wise features for '{dataset_name}' to '{run_out_dir}'.")
    return run_out_dir


def extract_dataset(
    model_name: str,
    dataset_name: str,
    dataset_dir: Path,
    output_dir: Path,
    checkpoint_path: Path,
    external_dinobloom_dir: Path = DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    image_size: int = DEFAULT_INPUT_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Path:
    """Load a backbone checkpoint and extract all layer-wise representations for a dataset."""
    resolved_ckpt = _validate_checkpoint_path(checkpoint_path)
    model, spec = load_backbone(
        model_name=model_name,
        checkpoint_path=resolved_ckpt,
        external_dinobloom_dir=external_dinobloom_dir,
        image_size=image_size,
    )
    return extract_with_model(
        model=model,
        spec=spec,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        overwrite=overwrite,
        checkpoint_path=resolved_ckpt,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    default_workers = min(8, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description=(
            "Extract layer-wise CLS, mean-patch, raw CLS->patch attention, token norms, "
            "and CLS-vs-patch cosine similarities into memory-mappable float32 .npy files."
        )
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        choices=SUPPORTED_MODELS,
        help="Backbone identifier.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="Dataset name used under <output-dir>/<dataset-name>/<model-name>/.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Directory containing preprocessed images.npy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root output directory; files are written to <output-dir>/<dataset-name>/<model-name>/.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Path to model checkpoint (.pth).",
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
        help=f"Model evaluation input resolution (default: {DEFAULT_INPUT_SIZE}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Inference batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help=f"PyTorch DataLoader worker processes (default: {default_workers}).",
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
        help="Overwrite existing feature files if present.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    extract_dataset(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint_path,
        external_dinobloom_dir=args.external_dinobloom_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
