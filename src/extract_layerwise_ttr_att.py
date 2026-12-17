#!/usr/bin/env python3
"""Layer-wise feature extraction with Test-Time Registers and CLS-attention-weighted patch pooling."""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_layerwise import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    DEFAULT_SEED,
    MemmapImageDataset,
    ModelSpec,
    REPRESENTATION_NAMES,
    _validate_checkpoint_path,
    _verify_saved_arrays,
    get_device,
    load_backbone,
    set_seed,
)
from extract_layerwise_ttr import (
    DEFAULT_OUTPUT_DIR,
    NUM_TEST_TIME_REGISTERS,
    TestTimeRegisterExtractor,
    _output_shapes_for_ttr,
    load_calibration_config,
)


def compute_patch_attention_weights(cls_to_patch: torch.Tensor) -> torch.Tensor:
    """Average CLS-to-patch attention across heads and re-normalize over the P spatial patches.

    Args:
        cls_to_patch: Post-softmax CLS-to-patch probabilities of shape ``(B, H, P)`` with REG excluded.

    Returns:
        Normalized spatial pooling weights of shape ``(B, P)`` summing to ``1.0`` along ``dim=-1``.
    """
    # cls_to_patch shape: (B, H, P)
    if cls_to_patch.ndim != 3:
        raise ValueError(
            f"Expected 3D cls_to_patch attention tensor (B, H, P), got shape {tuple(cls_to_patch.shape)}."
        )
    if cls_to_patch.shape[1] < 1 or cls_to_patch.shape[2] < 1:
        raise ValueError(
            f"cls_to_patch must have positive head and patch counts, got shape {tuple(cls_to_patch.shape)}."
        )

    # mean_heads shape: (B, P)
    mean_heads = cls_to_patch.float().mean(dim=1)
    # denom shape: (B, 1)
    denom = mean_heads.sum(dim=-1, keepdim=True)
    if not bool(torch.isfinite(denom).all()) or not bool(torch.all(denom > 0.0)):
        raise ValueError(
            "Non-positive or non-finite total CLS-to-patch attention mass encountered during normalization."
        )

    # patch_weights shape: (B, P)
    patch_weights = mean_heads / denom
    return patch_weights


class AttentionWeightedTTRExtractor(TestTimeRegisterExtractor):
    """Apply frozen TTR hooks and pool spatial patches weighted by head-averaged CLS attention."""

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec,
        neurons_by_layer: dict[int, list[int]],
    ) -> None:
        # Initialize weight buffer before super().__init__ calls _register_hooks().
        self._patch_weight_buffer: dict[int, torch.Tensor] = {}
        super().__init__(model=model, spec=spec, neurons_by_layer=neurons_by_layer)

    def _clear_buffers(self) -> None:
        super()._clear_buffers()
        self._patch_weight_buffer.clear()

    def _compute_cls_attention_with_weights(
        self,
        q_cls: torch.Tensor,
        k_all: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute full-sequence softmax probabilities, split REG vs patches, and derive pooling weights."""
        # q_cls shape: (B, H, 1, head_dim), k_all shape: (B, H, T_total, head_dim)
        # logits shape: (B, H, T_total)
        logits = ((q_cls * scale) @ k_all.transpose(-2, -1)).squeeze(2)
        # probs shape: (B, H, T_total)
        probs = torch.softmax(logits, dim=-1)
        # cls_to_patch shape: (B, H, P) -- REG token excluded after softmax
        cls_to_patch = probs[:, :, self.patch_start : self.patch_end]
        # cls_to_reg shape: (B, H, 1)
        cls_to_reg = probs[:, :, self.patch_end :]
        # patch_weights shape: (B, P) kept on-device in float32 for pooling
        patch_weights = compute_patch_attention_weights(cls_to_patch)
        return cls_to_patch.detach().cpu(), cls_to_reg.detach().cpu(), patch_weights.detach()

    def _summarize_tokens_att(self, tokens: torch.Tensor, layer_idx: int) -> dict[str, torch.Tensor]:
        """Extract CLS, attention-weighted patch pooling, norms, cosines, and REG from (B, T_total, D)."""
        # tokens shape: (B, expected_total_tokens, D)
        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor (B, T, D), got shape {tuple(tokens.shape)}.")
        if tokens.shape[1] != self.expected_total_tokens or tokens.shape[2] != self.spec.embed_dim:
            raise ValueError(
                f"Unexpected token shape {tuple(tokens.shape)}; expected "
                f"(B, {self.expected_total_tokens}, {self.spec.embed_dim})."
            )
        if layer_idx not in self._patch_weight_buffer:
            raise RuntimeError(
                f"Missing CLS-to-patch attention weights for layer {layer_idx}; "
                "ensure attention hook executes before representation hooks."
            )

        tok_f32 = tokens.detach().float()
        # cls_tok shape: (B, D)
        cls_tok = tok_f32[:, 0, :]
        # patch_toks shape: (B, P, D) -- discards appended REG token at [-1]
        patch_toks = tok_f32[:, self.patch_start : self.patch_end, :]
        # reg_toks shape: (B, 1, D)
        reg_toks = tok_f32[:, self.patch_end :, :]

        # patch_weights shape: (B, P)
        patch_weights = self._patch_weight_buffer[layer_idx]
        if patch_weights.device != patch_toks.device or patch_weights.dtype != patch_toks.dtype:
            patch_weights = patch_weights.to(device=patch_toks.device, dtype=patch_toks.dtype)
        expected_w_shape = (patch_toks.shape[0], patch_toks.shape[1])
        if tuple(patch_weights.shape) != expected_w_shape:
            raise ValueError(
                f"Patch weight shape {tuple(patch_weights.shape)} mismatches patch tokens "
                f"{expected_w_shape} at layer {layer_idx}."
            )

        # patch_pooled shape: (B, D) -- CLS-attention-weighted spatial average (stored under 'patch_mean')
        patch_pooled = torch.einsum("bp,bpd->bd", patch_weights, patch_toks)

        # cls_norm: (B,), patch_norm: (B, P), reg_norm: (B, 1)
        cls_norm = torch.linalg.vector_norm(cls_tok, ord=2, dim=-1)
        patch_norm = torch.linalg.vector_norm(patch_toks, ord=2, dim=-1)
        reg_norm = torch.linalg.vector_norm(reg_toks, ord=2, dim=-1)

        # cls_unit shape: (B, D), patch_unit shape: (B, P, D)
        cls_unit = F.normalize(cls_tok, p=2, dim=-1, eps=1e-12)
        patch_unit = F.normalize(patch_toks, p=2, dim=-1, eps=1e-12)
        # cls_patch_cosine shape: (B, P)
        cls_patch_cosine = (patch_unit * cls_unit.unsqueeze(1)).sum(dim=-1)

        return {
            "cls": cls_tok.cpu(),
            "patch_mean": patch_pooled.cpu(),
            "cls_norm": cls_norm.cpu(),
            "patch_norm": patch_norm.cpu(),
            "cls_patch_cosine": cls_patch_cosine.cpu(),
            "reg": reg_toks.cpu(),
            "reg_norm": reg_norm.cpu(),
        }

    def _register_hooks(self) -> None:
        blocks = self._get_blocks()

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

        # 3. Extraction hooks matching extract_layerwise_ttr.py hook points, ensuring weights precede summaries
        num_heads = self.spec.num_heads
        embed_dim = self.spec.embed_dim
        head_dim = embed_dim // num_heads

        if self.spec.family == "dinov2":
            for layer_idx, block in enumerate(blocks):
                attn_scale = float(block.attn.scale)

                def make_qkv_hook(idx: int, scale: float):
                    def _qkv_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                        # output shape: (B, T_total, 3 * embed_dim)
                        bsz, seq_len, three_dim = output.shape
                        if seq_len != self.expected_total_tokens or three_dim != 3 * embed_dim:
                            raise ValueError(
                                f"Expected qkv shape (B, {self.expected_total_tokens}, {3 * embed_dim}), "
                                f"got {tuple(output.shape)}."
                            )
                        # qkv shape: (B, T_total, 3, H, head_dim)
                        qkv = output.detach().float().reshape(bsz, seq_len, 3, num_heads, head_dim)
                        # q_cls shape: (B, H, 1, head_dim)
                        q_cls = qkv[:, 0:1, 0, :, :].permute(0, 2, 1, 3)
                        # k_all shape: (B, H, T_total, head_dim)
                        k_all = qkv[:, :, 1, :, :].permute(0, 2, 1, 3)
                        c2p, c2r, pw = self._compute_cls_attention_with_weights(q_cls, k_all, scale)
                        self._attn_patch_buffer[idx] = c2p
                        self._attn_reg_buffer[idx] = c2r
                        self._patch_weight_buffer[idx] = pw
                    return _qkv_hook

                def make_rep_hook(rep_name: str, idx: int):
                    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                        self._rep_buffers[rep_name][idx] = self._summarize_tokens_att(output, idx)
                    return _hook

                # qkv runs inside block.attn before block.ls1, block.ls2, and block complete
                self._handles.append(block.attn.qkv.register_forward_hook(make_qkv_hook(layer_idx, attn_scale)))
                self._handles.append(block.ls1.register_forward_hook(make_rep_hook("attn", layer_idx)))
                self._handles.append(block.ls2.register_forward_hook(make_rep_hook("ffn", layer_idx)))
                self._handles.append(block.register_forward_hook(make_rep_hook("block", layer_idx)))

        elif self.spec.family == "torchvision_vit":
            attn_scale = head_dim**-0.5
            for layer_idx, block in enumerate(blocks):
                mha = block.self_attention
                if not getattr(mha, "_qkv_same_embed_dim", False):
                    raise ValueError("TorchVision MHA must use packed in_proj_weight (_qkv_same_embed_dim=True).")
                if not getattr(mha, "batch_first", False):
                    raise ValueError("TorchVision MHA must have batch_first=True.")

                def make_mha_hook(idx: int):
                    def _mha_hook(
                        module: nn.MultiheadAttention,
                        inputs: tuple[Any, ...],
                        output: tuple[torch.Tensor, ...],
                    ) -> None:
                        x_in = inputs[0].detach().float()
                        # x_in shape: (B, T_total, D)
                        bsz, seq_len, dim = x_in.shape
                        if seq_len != self.expected_total_tokens or dim != embed_dim:
                            raise ValueError(
                                f"Expected MHA input (B, {self.expected_total_tokens}, {embed_dim}), "
                                f"got {tuple(x_in.shape)}."
                            )
                        bias = module.in_proj_bias.detach().float() if module.in_proj_bias is not None else None
                        qkv = F.linear(x_in, module.in_proj_weight.detach().float(), bias)
                        q_all, k_all_flat, _ = qkv.chunk(3, dim=-1)
                        # q_cls shape: (B, H, 1, head_dim)
                        q_cls = q_all[:, 0:1, :].reshape(bsz, 1, num_heads, head_dim).permute(0, 2, 1, 3)
                        # k_all shape: (B, H, T_total, head_dim)
                        k_all = k_all_flat.reshape(bsz, seq_len, num_heads, head_dim).permute(0, 2, 1, 3)
                        c2p, c2r, pw = self._compute_cls_attention_with_weights(q_cls, k_all, attn_scale)
                        self._attn_patch_buffer[idx] = c2p
                        self._attn_reg_buffer[idx] = c2r
                        self._patch_weight_buffer[idx] = pw
                        self._rep_buffers["attn"][idx] = self._summarize_tokens_att(output[0], idx)
                    return _mha_hook

                def make_rep_hook(rep_name: str, idx: int):
                    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                        self._rep_buffers[rep_name][idx] = self._summarize_tokens_att(output, idx)
                    return _hook

                self._handles.append(block.self_attention.register_forward_hook(make_mha_hook(layer_idx)))
                self._handles.append(block.mlp.register_forward_hook(make_rep_hook("ffn", layer_idx)))
                self._handles.append(block.register_forward_hook(make_rep_hook("block", layer_idx)))


def extract_with_ttr_att(
    model: nn.Module,
    spec: ModelSpec,
    calibration_cfg: dict[str, Any],
    output_dir: Path,
    variant_name: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    device: torch.device | None = None,
    max_samples: int | None = None,
) -> Path:
    """Run frozen TTR extraction with CLS-attention-weighted patch pooling and write 23 .npy files + manifest."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    dataset_name = str(calibration_cfg["dataset_name"])
    dataset_dir = Path(calibration_cfg["dataset_dir"])
    checkpoint_path = Path(calibration_cfg["checkpoint_path"])
    neurons_by_layer: dict[int, list[int]] = calibration_cfg["neurons_by_layer"]
    register_neurons: list[dict[str, Any]] = calibration_cfg["register_neurons"]

    set_seed(seed)
    target_device = device if device is not None else get_device()
    model = model.to(target_device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    images_path = dataset_dir / "images.npy"
    full_dataset = MemmapImageDataset(images_path=images_path, image_size=spec.image_size)
    if len(full_dataset) == 0:
        raise ValueError(f"Dataset at '{images_path}' has 0 samples.")

    if max_samples is not None:
        if max_samples < 1:
            raise ValueError(f"max_samples must be >= 1, got {max_samples}.")
        n_eval = min(max_samples, len(full_dataset))
        dataset: Dataset[tuple[int, torch.Tensor]] = Subset(full_dataset, list(range(n_eval)))
        num_samples = n_eval
    else:
        dataset = full_dataset
        num_samples = len(full_dataset)

    resolved_variant = variant_name if variant_name else f"{spec.model_name}_ttr_att"
    run_out_dir = output_dir / dataset_name / resolved_variant
    final_manifest_path = run_out_dir / "manifest.json"
    expected_shapes = _output_shapes_for_ttr(num_samples, spec)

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
        f"Extracting TTR+AttnPatch '{resolved_variant}' (base={spec.model_name}, neurons={len(register_neurons)} "
        f"across layers {[l + 1 for l in sorted(neurons_by_layer)]}) on '{dataset_name}' ({num_samples} samples) "
        f"-> '{run_out_dir}' [device={target_device}, batch_size={batch_size}, num_workers={num_workers}]"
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
        with AttentionWeightedTTRExtractor(
            model=model,
            spec=spec,
            neurons_by_layer=neurons_by_layer,
        ) as extractor:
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
            "model_name": resolved_variant,
            "base_model_name": spec.model_name,
            "family": spec.family,
            "checkpoint_path": str(checkpoint_path),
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
            "num_register_tokens": int(spec.num_register_tokens + NUM_TEST_TIME_REGISTERS),
            "num_pretrained_register_tokens": int(spec.num_register_tokens),
            "num_test_time_register_tokens": NUM_TEST_TIME_REGISTERS,
            "dtype": "float32",
            "patch_pooling": "cls_attn_mean_heads_renorm",
            "patch_pooling_details": {
                "source": "cls_to_patch_attn",
                "head_aggregation": "mean",
                "renormalize_over_patches": True,
                "reg_token_excluded": True,
                "stored_array_prefix": "patch_mean",
            },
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
            "test_time_registers": {
                "calibration_dir": str(calibration_cfg["calibration_dir"]),
                "num_registers": NUM_TEST_TIME_REGISTERS,
                "reg_token_position": "append_end",
                "zeroed_tokens": "all_non_register_including_cls",
                "num_register_neurons": len(register_neurons),
                "neurons_by_layer_0based": {str(k): v for k, v in neurons_by_layer.items()},
                "register_neurons": register_neurons,
            },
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
        print(f"Error extracting TTR+AttnPatch '{resolved_variant}' on '{dataset_name}': {exc}")
        traceback.print_exc()
        memmaps.clear()
        for tmp_path in [*tmp_npy_paths.values(), tmp_manifest_path]:
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(f"Saved TTR+AttnPatch layer-wise features for '{dataset_name}' to '{run_out_dir}'.")
    return run_out_dir


def extract_dataset_ttr_att(
    calibration_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    variant_name: str | None = None,
    top_k: int | None = None,
    checkpoint_path_override: Path | None = None,
    dataset_dir_override: Path | None = None,
    dataset_name_override: str | None = None,
    external_dinobloom_dir: Path = DEFAULT_EXTERNAL_DINOBLOOM_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    max_samples: int | None = None,
) -> Path:
    """Load calibration config and frozen backbone, then run TTR + attention-weighted patch extraction."""
    cal_cfg = load_calibration_config(
        calibration_dir=calibration_dir,
        top_k=top_k,
        checkpoint_path_override=checkpoint_path_override,
        dataset_dir_override=dataset_dir_override,
        dataset_name_override=dataset_name_override,
    )
    resolved_ckpt = _validate_checkpoint_path(Path(cal_cfg["checkpoint_path"]))
    model, spec = load_backbone(
        model_name=str(cal_cfg["model_name"]),
        checkpoint_path=resolved_ckpt,
        external_dinobloom_dir=external_dinobloom_dir,
        image_size=int(cal_cfg["image_size"]),
    )
    if spec.num_layers != int(cal_cfg["num_layers"]):
        raise ValueError(
            f"Backbone layer count {spec.num_layers} mismatches calibration num_layers={cal_cfg['num_layers']}."
        )
    return extract_with_ttr_att(
        model=model,
        spec=spec,
        calibration_cfg=cal_cfg,
        output_dir=output_dir,
        variant_name=variant_name,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        overwrite=overwrite,
        max_samples=max_samples,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    default_workers = min(8, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description=(
            "Extract layer-wise CLS, CLS-attention-weighted patch representations (stored under "
            "patch_mean_*.npy for downstream/analysis compatibility), raw attention, norms, cosines, "
            "and test-time REG tokens using calibrated register neurons."
        )
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        required=True,
        help="Run folder produced by src/find_register_neurons.py containing register_neurons.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Root features output directory (writes to <output_dir>/<dataset>/<variant>/; default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--variant-name",
        type=str,
        default=None,
        help="Optional subfolder name under <output_dir>/<dataset>/ (default: <model_name>_ttr_att).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional cap on number of top register neurons from register_neurons.json (default: use all).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional override for model checkpoint path (default: read from register_neurons.json).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional override for preprocessed dataset directory (default: read from register_neurons.json).",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Optional override for dataset name subfolder (default: read from register_neurons.json).",
    )
    parser.add_argument(
        "--external-dinobloom-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_DINOBLOOM_DIR,
        help=f"Path to cloned DinoBloom repository (default: {DEFAULT_EXTERNAL_DINOBLOOM_DIR}).",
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
        help=f"DataLoader worker processes (default: {default_workers}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing feature files if output directory is already populated.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    extract_dataset_ttr_att(
        calibration_dir=args.calibration_dir,
        output_dir=args.output_dir,
        variant_name=args.variant_name,
        top_k=args.top_k,
        checkpoint_path_override=args.checkpoint_path,
        dataset_dir_override=args.dataset_dir,
        dataset_name_override=args.dataset_name,
        external_dinobloom_dir=args.external_dinobloom_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
