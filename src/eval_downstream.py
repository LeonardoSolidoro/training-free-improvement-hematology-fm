#!/usr/bin/env python3
"""Layer-wise downstream classification, retrieval, rare-class, and few-shot evaluation."""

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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

DEFAULT_OUTPUT_ROOT = Path("/p/project1/hai_1421/solidoro1/results/runs")
REPRESENTATION_NAMES: tuple[str, str, str] = ("attn", "ffn", "block")
IMAGE_REP_NAMES: tuple[str, str, str] = ("cls", "patch_mean", "cls_patch_concat")
TTR_IMAGE_REP_NAME: str = "reg"
ALL_IMAGE_REP_NAMES: tuple[str, str, str, str] = ("cls", "patch_mean", "cls_patch_concat", "reg")
LABEL_KEYS: tuple[str, str, str] = ("auto", "labels_fine", "labels")

DEFAULT_KNN_KS: tuple[int, int] = (1, 20)
DEFAULT_KNN_TEMPERATURE: float = 0.07
DEFAULT_RETRIEVAL_KS: tuple[int, int, int, int] = (1, 5, 10, 20)
DEFAULT_LOGREG_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
DEFAULT_MLP_HIDDEN_DIM: int = 512
DEFAULT_MLP_DROPOUT: float = 0.1
DEFAULT_MLP_EPOCHS: int = 30
DEFAULT_MLP_LR: float = 1e-3
DEFAULT_MLP_WEIGHT_DECAY: float = 1e-2
DEFAULT_MLP_BATCH_SIZE: int = 256
DEFAULT_FEWSHOT_SHOTS: tuple[int, int] = (5, 20)
DEFAULT_FEWSHOT_SEEDS: int = 10
DEFAULT_FEWSHOT_C: float = 1.0
DEFAULT_RARE_CLASS_FRACTION: float = 0.25
DEFAULT_KNN_BATCH_SIZE: int = 1024
DEFAULT_SEED: int = 42

IMAGE_REP_COLORS: dict[str, str] = {
    "cls": "#1f77b4",
    "patch_mean": "#ff7f0e",
    "cls_patch_concat": "#2ca02c",
    "reg": "#6a3d9a",
}
IMAGE_REP_LABELS: dict[str, str] = {
    "cls": "CLS",
    "patch_mean": "Mean Patch",
    "cls_patch_concat": "CLS + Mean Patch",
    "reg": "REG",
}
PROBE_COLORS: dict[str, str] = {
    "knn_1": "#1f77b4",
    "knn_20": "#17becf",
    "linear": "#ff7f0e",
    "mlp": "#2ca02c",
}
PROBE_LABELS: dict[str, str] = {
    "knn_1": "Weighted 1-NN",
    "knn_20": "Weighted 20-NN",
    "linear": "Linear Probe",
    "mlp": "1-Hidden-Layer MLP",
}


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


def _load_manifest(features_dir: Path) -> dict[str, Any]:
    """Load and validate manifest.json from an extracted features directory."""
    manifest_path = features_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in '{features_dir}'.")
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    for key in ("dataset_name", "model_name", "dataset_dir", "num_samples", "num_layers", "embed_dim", "arrays"):
        if key not in manifest:
            raise KeyError(f"Manifest '{manifest_path}' is missing required key '{key}'.")
    return manifest


def load_labels_and_groups(
    meta_path: Path,
    label_key: str,
    expected_num_samples: int,
) -> tuple[np.ndarray, list[str], np.ndarray | None, str | None, str, str]:
    """Load integer labels, class names, optional group IDs, resolved label key, and dataset default key."""
    if label_key not in LABEL_KEYS:
        raise ValueError(f"Unsupported label_key '{label_key}'. Expected one of {LABEL_KEYS}.")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file '{meta_path}' does not exist.")

    with np.load(meta_path, allow_pickle=False) as meta:
        default_label_key = "labels_fine" if "labels_fine" in meta.files else "labels"
        resolved_label_key = default_label_key if label_key == "auto" else label_key
        class_key = "class_names" if resolved_label_key == "labels" else "class_names_fine"

        if resolved_label_key not in meta.files:
            raise KeyError(f"Label key '{resolved_label_key}' not found in '{meta_path}'. Available: {meta.files}.")
        if class_key not in meta.files:
            raise KeyError(f"Class name key '{class_key}' not found in '{meta_path}'.")

        labels = np.asarray(meta[resolved_label_key], dtype=np.int64)
        class_names = [str(name) for name in meta[class_key].tolist()]

        if len(labels) != expected_num_samples:
            raise ValueError(
                f"Label count {len(labels)} in '{meta_path}' does not match manifest num_samples={expected_num_samples}."
            )

        if "patient_ids" in meta.files:
            groups = np.asarray(meta["patient_ids"])
            group_key = "patient_ids"
        elif "dup_group_id" in meta.files:
            groups = np.asarray(meta["dup_group_id"])
            group_key = "dup_group_id"
        else:
            groups = None
            group_key = None

    return labels, class_names, groups, group_key, resolved_label_key, default_label_key


def make_leak_free_splits(
    labels: np.ndarray,
    groups: np.ndarray | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a deterministic 80/20 leak-free outer split and an inner train/val split inside train."""
    n_samples = len(labels)
    all_indices = np.arange(n_samples, dtype=np.int64)

    if groups is not None:
        outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, test_idx = next(outer_splitter.split(all_indices, labels, groups))
        train_groups = set(groups[train_idx].tolist())
        test_groups = set(groups[test_idx].tolist())
        if not train_groups.isdisjoint(test_groups):
            raise RuntimeError("Group leakage detected between outer train and test splits.")

        inner_splitter = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + 1)
        rel_fit, rel_val = next(inner_splitter.split(train_idx, labels[train_idx], groups[train_idx]))
        train_fit_idx = train_idx[rel_fit]
        val_idx = train_idx[rel_val]
        fit_groups = set(groups[train_fit_idx].tolist())
        val_groups = set(groups[val_idx].tolist())
        if not fit_groups.isdisjoint(val_groups):
            raise RuntimeError("Group leakage detected between inner train_fit and val splits.")
    else:
        outer_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, test_idx = next(outer_splitter.split(all_indices, labels))
        inner_splitter = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + 1)
        rel_fit, rel_val = next(inner_splitter.split(train_idx, labels[train_idx]))
        train_fit_idx = train_idx[rel_fit]
        val_idx = train_idx[rel_val]

    train_idx = np.sort(train_idx.astype(np.int64))
    test_idx = np.sort(test_idx.astype(np.int64))
    train_fit_idx = np.sort(train_fit_idx.astype(np.int64))
    val_idx = np.sort(val_idx.astype(np.int64))

    expected_classes = set(np.unique(labels).tolist())
    for split_name, split_idx in (
        ("train", train_idx),
        ("test", test_idx),
        ("train_fit", train_fit_idx),
        ("val", val_idx),
    ):
        present = set(np.unique(labels[split_idx]).tolist())
        if present != expected_classes:
            missing = sorted(expected_classes - present)
            raise ValueError(f"Split '{split_name}' is missing class indices {missing}.")

    return train_idx, test_idx, train_fit_idx, val_idx


def select_rare_classes(
    train_labels: np.ndarray,
    num_classes: int,
    rare_fraction: float,
) -> np.ndarray:
    """Return class indices corresponding to the bottom rare_fraction least frequent training classes."""
    if not (0.0 < rare_fraction <= 1.0):
        raise ValueError(f"rare_fraction must be in (0, 1], got {rare_fraction}.")
    counts = np.bincount(train_labels, minlength=num_classes)
    n_rare = max(1, int(math.floor(rare_fraction * float(num_classes))))
    ordered = sorted(range(num_classes), key=lambda c: (int(counts[c]), c))
    return np.asarray(sorted(ordered[:n_rare]), dtype=np.int64)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    rare_class_indices: np.ndarray,
) -> dict[str, Any]:
    """Compute Accuracy, Weighted F1, Tail-Class F1, and per-class F1."""
    accuracy = float(accuracy_score(y_true, y_pred))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_class_f1 = f1_score(
        y_true,
        y_pred,
        labels=np.arange(num_classes, dtype=np.int64),
        average=None,
        zero_division=0,
    ).astype(np.float64)
    tail_f1 = float(per_class_f1[rare_class_indices].mean())
    return {
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
        "tail_f1": tail_f1,
        "per_class_f1": per_class_f1,
    }


def _load_layer_features(
    cls_mm: np.ndarray,
    patch_mm: np.ndarray,
    layer_idx: int,
    image_rep: str,
    reg_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Load one layer (N, D) or (N, 2D) float32 array from memmaps."""
    if image_rep == "cls":
        # shape: (N, D)
        return np.array(cls_mm[:, layer_idx, :], dtype=np.float32, copy=True)
    if image_rep == "patch_mean":
        # shape: (N, D)
        return np.array(patch_mm[:, layer_idx, :], dtype=np.float32, copy=True)
    if image_rep == "cls_patch_concat":
        cls_arr = np.array(cls_mm[:, layer_idx, :], dtype=np.float32, copy=True)
        patch_arr = np.array(patch_mm[:, layer_idx, :], dtype=np.float32, copy=True)
        # shape: (N, 2*D)
        return np.concatenate([cls_arr, patch_arr], axis=-1)
    if image_rep == "reg":
        if reg_mm is None:
            raise ValueError("reg_mm must be provided when evaluating image_rep='reg'.")
        if reg_mm.ndim != 4 or reg_mm.shape[2] != 1:
            raise ValueError(f"Expected 4D reg_mm shape (N, L, 1, D), got {reg_mm.shape}.")
        # shape: (N, D)
        return np.array(reg_mm[:, layer_idx, 0, :], dtype=np.float32, copy=True)
    raise ValueError(f"Unsupported image representation '{image_rep}'.")


def _l2_normalize_for_cosine(x: torch.Tensor, image_rep: str, embed_dim: int) -> torch.Tensor:
    """L2-normalize features for cosine similarity; normalize each half separately when concatenated."""
    xf = x.float()
    if image_rep == "cls_patch_concat":
        # x shape: (N, 2*D)
        cls_u = F.normalize(xf[:, :embed_dim], p=2, dim=-1, eps=1e-12)
        patch_u = F.normalize(xf[:, embed_dim:], p=2, dim=-1, eps=1e-12)
        return F.normalize(torch.cat([cls_u, patch_u], dim=-1), p=2, dim=-1, eps=1e-12)
    return F.normalize(xf, p=2, dim=-1, eps=1e-12)


def _standardize_fit_transform(
    x_train: torch.Tensor,
    *others: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Standardize features using mean and std computed strictly on x_train."""
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    outputs = [(x_train - mean) / std]
    for tensor in others:
        outputs.append((tensor - mean) / std)
    return tuple(outputs)


def evaluate_knn_and_retrieval(
    x_train: torch.Tensor,
    y_train: np.ndarray,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    image_rep: str,
    embed_dim: int,
    num_classes: int,
    rare_class_indices: np.ndarray,
    knn_ks: list[int],
    retrieval_ks: list[int],
    temperature: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run cosine weighted k-NN classification and k-NN retrieval (Precision@k, Recall@k)."""
    sorted_knn_ks = sorted(set(int(k) for k in knn_ks))
    sorted_ret_ks = sorted(set(int(k) for k in retrieval_ks))
    max_k = max(max(sorted_knn_ks), max(sorted_ret_ks))
    n_train = int(x_train.shape[0])
    n_test = int(x_test.shape[0])
    if max_k > n_train:
        raise ValueError(f"Requested k={max_k} exceeds training set size {n_train}.")

    with torch.no_grad():
        x_tr_u = _l2_normalize_for_cosine(x_train.to(device=device), image_rep, embed_dim)
        x_te_u = _l2_normalize_for_cosine(x_test.to(device=device), image_rep, embed_dim)
        y_tr_t = torch.from_numpy(y_train).to(device=device, dtype=torch.long)

        top_sims_list: list[torch.Tensor] = []
        top_labels_list: list[torch.Tensor] = []
        # x_tr_u_t shape: (D_rep, N_train)
        x_tr_u_t = x_tr_u.T

        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            # sims shape: (B, N_train)
            sims = x_te_u[start:end] @ x_tr_u_t
            batch_sims, batch_idx = torch.topk(sims, k=max_k, dim=1, largest=True)
            top_sims_list.append(batch_sims)
            top_labels_list.append(y_tr_t[batch_idx])

        top_sims = torch.cat(top_sims_list, dim=0)  # shape: (N_test, max_k)
        top_labels = torch.cat(top_labels_list, dim=0)  # shape: (N_test, max_k)

        knn_metrics: dict[int, dict[str, Any]] = {}
        for k in sorted_knn_ks:
            sims_k = top_sims[:, :k]
            labels_k = top_labels[:, :k]
            weights = torch.exp((sims_k - sims_k[:, :1]) / temperature)
            # class_scores shape: (N_test, num_classes)
            class_scores = torch.zeros((n_test, num_classes), device=device, dtype=torch.float32)
            class_scores.scatter_add_(1, labels_k, weights)
            preds = class_scores.argmax(dim=1).cpu().numpy()
            knn_metrics[k] = compute_classification_metrics(y_test, preds, num_classes, rare_class_indices)

        top_labels_np = top_labels.cpu().numpy()
        matches_all = top_labels_np == y_test[:, None]  # shape: (N_test, max_k)
        precision_at_k: dict[int, float] = {}
        recall_at_k: dict[int, float] = {}
        for k in sorted_ret_ks:
            mk = matches_all[:, :k]
            precision_at_k[k] = float(mk.mean())
            recall_at_k[k] = float(mk.any(axis=1).mean())

    return {
        "knn": knn_metrics,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
    }


def _fit_logreg_lbfgs(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    num_classes: int,
    c_val: float,
    max_iter: int = 100,
) -> nn.Linear:
    """Fit L2-regularized multinomial logistic regression deterministically via L-BFGS."""
    # x_train shape: (N, D_in), y_train shape: (N,)
    n_samples, in_dim = x_train.shape
    linear = nn.Linear(in_dim, num_classes, device=x_train.device, dtype=torch.float32)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)

    l2_coeff = 0.5 / (float(c_val) * float(n_samples))
    optimizer = torch.optim.LBFGS(
        linear.parameters(),
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = linear(x_train)
        loss = F.cross_entropy(logits, y_train) + l2_coeff * torch.sum(linear.weight * linear.weight)
        loss.backward()
        return loss

    final_loss = optimizer.step(_closure)
    if final_loss is not None and not torch.isfinite(final_loss):
        raise RuntimeError(f"L-BFGS logistic regression diverged (loss={final_loss.item()}).")
    linear.eval()
    return linear


def evaluate_linear_probe(
    x_train_fit: torch.Tensor,
    y_train_fit: np.ndarray,
    x_val: torch.Tensor,
    y_val: np.ndarray,
    x_train_full: torch.Tensor,
    y_train_full: np.ndarray,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    num_classes: int,
    rare_class_indices: np.ndarray,
    c_grid: list[float],
    device: torch.device,
    standardize: bool = True,
) -> dict[str, Any]:
    """Tune L2 strength C on inner val split, refit on full train, and evaluate on test."""
    x_fit_dev = x_train_fit.to(device=device, dtype=torch.float32)
    x_val_dev = x_val.to(device=device, dtype=torch.float32)
    if standardize:
        x_fit_d, x_val_d = _standardize_fit_transform(x_fit_dev, x_val_dev)
    else:
        x_fit_d, x_val_d = x_fit_dev, x_val_dev
    y_fit_t = torch.from_numpy(y_train_fit).to(device=device, dtype=torch.long)

    best_c = float(c_grid[0])
    best_val_wf1 = -1.0
    for c_val in c_grid:
        clf = _fit_logreg_lbfgs(x_fit_d, y_fit_t, num_classes=num_classes, c_val=float(c_val))
        with torch.no_grad():
            val_preds = clf(x_val_d).argmax(dim=1).cpu().numpy()
        val_wf1 = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))
        if val_wf1 > best_val_wf1:
            best_val_wf1 = val_wf1
            best_c = float(c_val)

    x_full_dev = x_train_full.to(device=device, dtype=torch.float32)
    x_test_dev = x_test.to(device=device, dtype=torch.float32)
    if standardize:
        x_full_d, x_test_d = _standardize_fit_transform(x_full_dev, x_test_dev)
    else:
        x_full_d, x_test_d = x_full_dev, x_test_dev
    y_full_t = torch.from_numpy(y_train_full).to(device=device, dtype=torch.long)
    final_clf = _fit_logreg_lbfgs(x_full_d, y_full_t, num_classes=num_classes, c_val=best_c)

    with torch.no_grad():
        test_preds = final_clf(x_test_d).argmax(dim=1).cpu().numpy()

    metrics = compute_classification_metrics(y_test, test_preds, num_classes, rare_class_indices)
    metrics["best_c"] = best_c
    metrics["val_weighted_f1"] = best_val_wf1
    return metrics


class OneHiddenLayerMLP(nn.Module):
    """Single-hidden-layer MLP classifier with GELU non-linearity and Dropout."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, in_dim)
        h = self.fc1(x)  # shape: (B, hidden_dim)
        h = self.drop(self.act(h))  # shape: (B, hidden_dim)
        return self.fc2(h)  # shape: (B, num_classes)


def evaluate_mlp_probe(
    x_train_fit: torch.Tensor,
    y_train_fit: np.ndarray,
    x_val: torch.Tensor,
    y_val: np.ndarray,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    num_classes: int,
    rare_class_indices: np.ndarray,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    standardize: bool = True,
) -> dict[str, Any]:
    """Train a 1-hidden-layer MLP on train_fit, select best checkpoint on val, and evaluate on test."""
    set_seed(seed)
    x_fit_dev = x_train_fit.to(device=device, dtype=torch.float32)
    x_val_dev = x_val.to(device=device, dtype=torch.float32)
    x_test_dev = x_test.to(device=device, dtype=torch.float32)
    if standardize:
        x_fit_d, x_val_d, x_test_d = _standardize_fit_transform(x_fit_dev, x_val_dev, x_test_dev)
    else:
        x_fit_d, x_val_d, x_test_d = x_fit_dev, x_val_dev, x_test_dev
    y_fit_t = torch.from_numpy(y_train_fit).to(device=device, dtype=torch.long)
    n_fit, in_dim = x_fit_d.shape

    mlp = OneHiddenLayerMLP(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val_wf1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for _epoch in range(epochs):
        mlp.train()
        perm = torch.randperm(n_fit, generator=gen, device=device)
        for start in range(0, n_fit, batch_size):
            batch_idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = mlp(x_fit_d[batch_idx])
            loss = F.cross_entropy(logits, y_fit_t[batch_idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        mlp.eval()
        with torch.no_grad():
            val_preds = mlp(x_val_d).argmax(dim=1).cpu().numpy()
        val_wf1 = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))
        if val_wf1 > best_val_wf1:
            best_val_wf1 = val_wf1
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}

    if best_state is None:
        raise RuntimeError("MLP probe failed to record a valid validation checkpoint.")
    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        test_preds = mlp(x_test_d).argmax(dim=1).cpu().numpy()

    metrics = compute_classification_metrics(y_test, test_preds, num_classes, rare_class_indices)
    metrics["val_weighted_f1"] = best_val_wf1
    return metrics


def evaluate_fewshot_probing(
    x_train_full: torch.Tensor,
    y_train_full: np.ndarray,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    image_rep: str,
    embed_dim: int,
    num_classes: int,
    rare_class_indices: np.ndarray,
    shots: list[int],
    num_seeds: int,
    fewshot_c: float,
    base_seed: int,
    device: torch.device,
) -> dict[int, dict[str, np.ndarray]]:
    """Evaluate K-shot linear probing across multiple random seeds on L2-normalized features."""
    sorted_shots = sorted(set(int(s) for s in shots))
    max_shot = sorted_shots[-1]

    class_to_indices: list[np.ndarray] = []
    for cls_idx in range(num_classes):
        cls_pos = np.flatnonzero(y_train_full == cls_idx)
        if len(cls_pos) < max_shot:
            raise ValueError(
                f"Class index {cls_idx} has only {len(cls_pos)} training samples, fewer than max_shot={max_shot}."
            )
        class_to_indices.append(cls_pos)

    x_tr_u = _l2_normalize_for_cosine(x_train_full.to(device=device), image_rep, embed_dim)
    x_te_u = _l2_normalize_for_cosine(x_test.to(device=device), image_rep, embed_dim)
    y_tr_t = torch.from_numpy(y_train_full).to(device=device, dtype=torch.long)

    out: dict[int, dict[str, np.ndarray]] = {}
    for k_shot in sorted_shots:
        acc_seeds = np.empty(num_seeds, dtype=np.float64)
        wf1_seeds = np.empty(num_seeds, dtype=np.float64)
        tf1_seeds = np.empty(num_seeds, dtype=np.float64)

        for seed_idx in range(num_seeds):
            rng = np.random.default_rng(base_seed + 10000 * k_shot + seed_idx)
            chosen = [rng.choice(cls_pos, size=k_shot, replace=False) for cls_pos in class_to_indices]
            support_idx = torch.from_numpy(np.concatenate(chosen)).to(device=device, dtype=torch.long)

            clf = _fit_logreg_lbfgs(
                x_tr_u[support_idx],
                y_tr_t[support_idx],
                num_classes=num_classes,
                c_val=fewshot_c,
            )
            with torch.no_grad():
                preds = clf(x_te_u).argmax(dim=1).cpu().numpy()
            m = compute_classification_metrics(y_test, preds, num_classes, rare_class_indices)
            acc_seeds[seed_idx] = m["accuracy"]
            wf1_seeds[seed_idx] = m["weighted_f1"]
            tf1_seeds[seed_idx] = m["tail_f1"]

        out[k_shot] = {
            "accuracy_seeds": acc_seeds,
            "weighted_f1_seeds": wf1_seeds,
            "tail_f1_seeds": tf1_seeds,
            "accuracy_mean": np.array(acc_seeds.mean(), dtype=np.float64),
            "accuracy_std": np.array(acc_seeds.std(), dtype=np.float64),
            "weighted_f1_mean": np.array(wf1_seeds.mean(), dtype=np.float64),
            "weighted_f1_std": np.array(wf1_seeds.std(), dtype=np.float64),
            "tail_f1_mean": np.array(tf1_seeds.mean(), dtype=np.float64),
            "tail_f1_std": np.array(tf1_seeds.std(), dtype=np.float64),
        }
    return out


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------


def _plot_knn_classification(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    knn_ks: list[int],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    layers = np.arange(1, num_layers + 1)
    metric_cols = (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("tail_f1", "Tail-Class F1"))
    fig, axes = plt.subplots(len(knn_ks), 3, figsize=(15.5, 4.2 * len(knn_ks)), squeeze=False, sharex=True)

    for r_idx, k in enumerate(knn_ks):
        for c_idx, (m_key, m_label) in enumerate(metric_cols):
            ax = axes[r_idx, c_idx]
            for img_rep in image_rep_names:
                vals = results[img_rep][f"knn_{k}_{m_key}"]
                ax.plot(
                    layers,
                    vals,
                    marker="o",
                    markersize=3.5,
                    color=IMAGE_REP_COLORS[img_rep],
                    label=IMAGE_REP_LABELS[img_rep],
                )
            ax.set_title(f"Weighted {k}-NN — {m_label}")
            ax.set_ylabel(m_label)
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if r_idx == len(knn_ks) - 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Weighted k-NN Classification per Layer", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_knn_retrieval(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    retrieval_ks: list[int],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    layers = np.arange(1, num_layers + 1)
    n_cols = len(image_rep_names)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.1 * n_cols, 8.2), squeeze=False, sharex=True)

    for c_idx, img_rep in enumerate(image_rep_names):
        for k in retrieval_ks:
            axes[0, c_idx].plot(layers, results[img_rep][f"ret_p_{k}"], marker="o", markersize=3.0, label=f"k={k}")
            axes[1, c_idx].plot(layers, results[img_rep][f"ret_r_{k}"], marker="o", markersize=3.0, label=f"k={k}")

        axes[0, c_idx].set_title(f"{IMAGE_REP_LABELS[img_rep]} — Precision@k")
        axes[0, c_idx].set_ylabel("Precision@k")
        axes[0, c_idx].set_ylim(0.0, 1.02)
        axes[0, c_idx].grid(alpha=0.25)
        axes[0, c_idx].legend(fontsize=8)

        axes[1, c_idx].set_title(f"{IMAGE_REP_LABELS[img_rep]} — Recall@k")
        axes[1, c_idx].set_ylabel("Recall@k")
        axes[1, c_idx].set_xlabel("Layer")
        axes[1, c_idx].set_ylim(0.0, 1.02)
        axes[1, c_idx].set_xticks(layers if num_layers <= 16 else layers[::2])
        axes[1, c_idx].grid(alpha=0.25)
        axes[1, c_idx].legend(fontsize=8)

    fig.suptitle(f"{title_prefix}: k-NN Retrieval (Precision@k & Recall@k) per Layer", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_linear_and_mlp(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    layers = np.arange(1, num_layers + 1)
    metric_cols = (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("tail_f1", "Tail-Class F1"))
    rows = (("linear", "Linear Probe (L2 LogReg)"), ("mlp", "1-Hidden-Layer MLP"))
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), squeeze=False, sharex=True)

    for r_idx, (p_key, p_title) in enumerate(rows):
        for c_idx, (m_key, m_label) in enumerate(metric_cols):
            ax = axes[r_idx, c_idx]
            for img_rep in image_rep_names:
                ax.plot(
                    layers,
                    results[img_rep][f"{p_key}_{m_key}"],
                    marker="o",
                    markersize=3.5,
                    color=IMAGE_REP_COLORS[img_rep],
                    label=IMAGE_REP_LABELS[img_rep],
                )
            ax.set_title(f"{p_title} — {m_label}")
            ax.set_ylabel(m_label)
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if r_idx == 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Linear Probe & MLP Performance per Layer", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_all_probes_comparison(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    knn_ks: list[int],
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    layers = np.arange(1, num_layers + 1)
    metric_rows = (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("tail_f1", "Tail-Class F1"))
    probe_prefixes = [f"knn_{k}" for k in knn_ks] + ["linear", "mlp"]
    n_cols = len(image_rep_names)

    fig, axes = plt.subplots(3, n_cols, figsize=(5.1 * n_cols, 11.5), squeeze=False, sharex=True)
    for r_idx, (m_key, m_label) in enumerate(metric_rows):
        for c_idx, img_rep in enumerate(image_rep_names):
            ax = axes[r_idx, c_idx]
            for p_prefix in probe_prefixes:
                vals = results[img_rep][f"{p_prefix}_{m_key}"]
                color = PROBE_COLORS[p_prefix] if p_prefix in PROBE_COLORS else "#9467bd"
                lbl = PROBE_LABELS[p_prefix] if p_prefix in PROBE_LABELS else p_prefix
                ax.plot(layers, vals, marker="o", markersize=3.0, color=color, label=lbl)
                best_idx = int(np.argmax(vals))
                ax.scatter([layers[best_idx]], [vals[best_idx]], marker="*", s=90, color=color, zorder=5)
            ax.set_title(f"{IMAGE_REP_LABELS[img_rep]} — {m_label}")
            ax.set_ylabel(m_label)
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
            if r_idx == 2:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: All Probes Comparison per Layer (★ = Best Layer)", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_rare_class_performance(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    knn_ks: list[int],
    class_names: list[str],
    rare_class_indices: np.ndarray,
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    layers = np.arange(1, num_layers + 1)
    probe_prefixes = [f"knn_{k}" for k in knn_ks] + ["linear", "mlp"]
    rare_set = set(rare_class_indices.tolist())
    n_cols = len(image_rep_names)

    fig = plt.figure(figsize=(5.1 * n_cols, 9.5))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.0, 1.35])

    for c_idx, img_rep in enumerate(image_rep_names):
        ax = fig.add_subplot(gs[0, c_idx])
        for p_prefix in probe_prefixes:
            color = PROBE_COLORS[p_prefix] if p_prefix in PROBE_COLORS else "#9467bd"
            lbl = PROBE_LABELS[p_prefix] if p_prefix in PROBE_LABELS else p_prefix
            ax.plot(layers, results[img_rep][f"{p_prefix}_tail_f1"], marker="o", markersize=3.0, color=color, label=lbl)
        ax.set_title(f"{IMAGE_REP_LABELS[img_rep]} — Tail-Class F1")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Tail-Class F1")
        ax.set_ylim(0.0, 1.02)
        ax.set_xticks(layers if num_layers <= 16 else layers[::2])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)

    ax_heat = fig.add_subplot(gs[1, :])
    per_cls_f1 = results["cls_patch_concat"]["linear_per_class_f1"]  # shape: (L, C)
    im = ax_heat.imshow(per_cls_f1.T, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis", origin="lower")
    ax_heat.set_title("Per-Class F1 Across Layers (CLS + Mean Patch, Linear Probe; * = Bottom 25% Rare Class)")
    ax_heat.set_xlabel("Layer")
    ax_heat.set_xticks(np.arange(num_layers))
    ax_heat.set_xticklabels([str(l + 1) for l in range(num_layers)], fontsize=8)
    ax_heat.set_yticks(np.arange(len(class_names)))
    y_labels = [f"* {name}" if idx in rare_set else name for idx, name in enumerate(class_names)]
    ax_heat.set_yticklabels(y_labels, fontsize=8)
    fig.colorbar(im, ax=ax_heat, fraction=0.025, pad=0.02, label="Class F1")

    fig.suptitle(f"{title_prefix}: Rare-Class Classification Performance", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fewshot_probing(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    shots: list[int],
    num_seeds: int,
    num_layers: int,
    title_prefix: str,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    layers = np.arange(1, num_layers + 1)
    metric_cols = (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("tail_f1", "Tail-Class F1"))
    fig, axes = plt.subplots(len(shots), 3, figsize=(15.5, 4.2 * len(shots)), squeeze=False, sharex=True)

    for r_idx, k_shot in enumerate(shots):
        for c_idx, (m_key, m_label) in enumerate(metric_cols):
            ax = axes[r_idx, c_idx]
            for img_rep in image_rep_names:
                mean_vals = results[img_rep][f"fewshot_{k_shot}_{m_key}_mean"]
                std_vals = results[img_rep][f"fewshot_{k_shot}_{m_key}_std"]
                color = IMAGE_REP_COLORS[img_rep]
                ax.plot(layers, mean_vals, marker="o", markersize=3.5, color=color, label=IMAGE_REP_LABELS[img_rep])
                ax.fill_between(layers, mean_vals - std_vals, mean_vals + std_vals, color=color, alpha=0.18)
            ax.set_title(f"{k_shot}-Shot ({num_seeds} seeds) — {m_label}")
            ax.set_ylabel(m_label)
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if r_idx == len(shots) - 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(layers if num_layers <= 16 else layers[::2])

    fig.suptitle(f"{title_prefix}: Few-Shot Linear Probing (Mean ± Std)", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_best_layer_table(
    out_path: Path,
    results: dict[str, dict[str, Any]],
    knn_ks: list[int],
    retrieval_ks: list[int],
    shots: list[int],
    num_layers: int,
    title_prefix: str,
    include_trained_probes: bool = True,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    """Plot per-representation Score x Task summary tables showing best layer and best score."""
    cls_scores: tuple[tuple[str, str], ...] = (
        ("accuracy", "Accuracy"),
        ("weighted_f1", "Weighted F1"),
        ("tail_f1", "Tail-Class F1"),
    )
    trained_tasks: list[tuple[str, str]] = [("Linear Probe", "linear"), ("MLP", "mlp")] if include_trained_probes else []
    cls_tasks: list[tuple[str, str]] = (
        [(f"{k}-NN", f"knn_{k}") for k in knn_ks]
        + trained_tasks
        + [(f"{s}-Shot", f"fewshot_{s}") for s in shots]
    )
    ret_scores: tuple[tuple[str, str], ...] = (
        ("ret_p", "Precision@k"),
        ("ret_r", "Recall@k"),
    )
    ret_cols = [f"k={k}" for k in retrieval_ks]

    n_rows = len(image_rep_names)
    n_cls_cols = len(cls_tasks)
    n_ret_cols = len(retrieval_ks)
    fig = plt.figure(figsize=(max(13.5, 1.35 * (n_cls_cols + n_ret_cols)), 3.3 * n_rows))
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[n_cls_cols, n_ret_cols])
    cmap = plt.get_cmap("YlGnBu")

    for r_idx, img_rep in enumerate(image_rep_names):
        rep_res = results[img_rep]

        # Left panel: Classification Score x Task
        cls_layers = np.empty((len(cls_scores), n_cls_cols), dtype=np.int64)
        cls_best_vals = np.empty((len(cls_scores), n_cls_cols), dtype=np.float64)
        for s_idx, (s_key, _) in enumerate(cls_scores):
            for t_idx, (_, t_prefix) in enumerate(cls_tasks):
                arr_key = f"{t_prefix}_{s_key}_mean" if t_prefix.startswith("fewshot_") else f"{t_prefix}_{s_key}"
                arr = np.asarray(rep_res[arr_key], dtype=np.float64)
                best_idx = int(np.argmax(arr))
                cls_layers[s_idx, t_idx] = best_idx + 1
                cls_best_vals[s_idx, t_idx] = float(arr[best_idx])

        ax_cls = fig.add_subplot(gs[r_idx, 0])
        ax_cls.imshow(cls_layers, cmap=cmap, vmin=1, vmax=num_layers, aspect="auto")
        ax_cls.set_title(f"{IMAGE_REP_LABELS[img_rep]} — Classification (Score × Task)", fontsize=10.5)
        ax_cls.set_xticks(np.arange(n_cls_cols))
        ax_cls.set_xticklabels([lbl for lbl, _ in cls_tasks], fontsize=9)
        ax_cls.set_yticks(np.arange(len(cls_scores)))
        ax_cls.set_yticklabels([lbl for _, lbl in cls_scores], fontsize=9)
        ax_cls.set_xticks(np.arange(-0.5, n_cls_cols, 1.0), minor=True)
        ax_cls.set_yticks(np.arange(-0.5, len(cls_scores), 1.0), minor=True)
        ax_cls.grid(which="minor", color="#ffffff", linewidth=1.0)
        ax_cls.tick_params(which="minor", bottom=False, left=False)
        for s_idx in range(len(cls_scores)):
            for t_idx in range(n_cls_cols):
                b_l = int(cls_layers[s_idx, t_idx])
                b_s = float(cls_best_vals[s_idx, t_idx])
                txt_color = "white" if b_l >= 0.65 * num_layers else "#111111"
                ax_cls.text(t_idx, s_idx, f"L{b_l}\n({b_s:.3f})", ha="center", va="center", color=txt_color, fontsize=8.5)

        # Right panel: k-NN Retrieval Score x k
        ret_layers = np.empty((len(ret_scores), n_ret_cols), dtype=np.int64)
        ret_best_vals = np.empty((len(ret_scores), n_ret_cols), dtype=np.float64)
        for s_idx, (s_prefix, _) in enumerate(ret_scores):
            for k_idx, k_val in enumerate(retrieval_ks):
                arr = np.asarray(rep_res[f"{s_prefix}_{k_val}"], dtype=np.float64)
                best_idx = int(np.argmax(arr))
                ret_layers[s_idx, k_idx] = best_idx + 1
                ret_best_vals[s_idx, k_idx] = float(arr[best_idx])

        ax_ret = fig.add_subplot(gs[r_idx, 1])
        im_ret = ax_ret.imshow(ret_layers, cmap=cmap, vmin=1, vmax=num_layers, aspect="auto")
        ax_ret.set_title(f"{IMAGE_REP_LABELS[img_rep]} — k-NN Retrieval (Score × k)", fontsize=10.5)
        ax_ret.set_xticks(np.arange(n_ret_cols))
        ax_ret.set_xticklabels(ret_cols, fontsize=9)
        ax_ret.set_yticks(np.arange(len(ret_scores)))
        ax_ret.set_yticklabels([lbl for _, lbl in ret_scores], fontsize=9)
        ax_ret.set_xticks(np.arange(-0.5, n_ret_cols, 1.0), minor=True)
        ax_ret.set_yticks(np.arange(-0.5, len(ret_scores), 1.0), minor=True)
        ax_ret.grid(which="minor", color="#ffffff", linewidth=1.0)
        ax_ret.tick_params(which="minor", bottom=False, left=False)
        for s_idx in range(len(ret_scores)):
            for k_idx in range(n_ret_cols):
                b_l = int(ret_layers[s_idx, k_idx])
                b_s = float(ret_best_vals[s_idx, k_idx])
                txt_color = "white" if b_l >= 0.65 * num_layers else "#111111"
                ax_ret.text(k_idx, s_idx, f"L{b_l}\n({b_s:.3f})", ha="center", va="center", color=txt_color, fontsize=8.5)

        fig.colorbar(im_ret, ax=ax_ret, fraction=0.05, pad=0.04, label=f"Best Layer (1..{num_layers})")

    fig.suptitle(f"{title_prefix}: Best Layer per Score × Task (Layer & Score)", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _render_rep_plots(
    plots_dir: Path,
    rep_results: dict[str, dict[str, Any]],
    prefix: str,
    ks: list[int],
    ret_ks: list[int],
    shots: list[int],
    fewshot_seeds: int,
    class_names: list[str],
    rare_class_indices: np.ndarray,
    num_layers: int,
    title_prefix: str,
    include_trained_probes: bool = True,
    image_rep_names: tuple[str, ...] | list[str] = IMAGE_REP_NAMES,
) -> None:
    """Render downstream plots for a single hook representation (optionally skipping Linear/MLP plots)."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_knn_classification(
        plots_dir / f"{prefix}01_knn_classification_per_layer.png",
        rep_results,
        ks,
        num_layers,
        title_prefix,
        image_rep_names=image_rep_names,
    )
    _plot_knn_retrieval(
        plots_dir / f"{prefix}02_knn_retrieval_per_layer.png",
        rep_results,
        ret_ks,
        num_layers,
        title_prefix,
        image_rep_names=image_rep_names,
    )
    if include_trained_probes:
        _plot_linear_and_mlp(
            plots_dir / f"{prefix}03_linear_probe_and_mlp_per_layer.png",
            rep_results,
            num_layers,
            title_prefix,
            image_rep_names=image_rep_names,
        )
        _plot_all_probes_comparison(
            plots_dir / f"{prefix}04_all_probes_comparison.png",
            rep_results,
            ks,
            num_layers,
            title_prefix,
            image_rep_names=image_rep_names,
        )
        _plot_rare_class_performance(
            plots_dir / f"{prefix}05_rare_class_performance.png",
            rep_results,
            ks,
            class_names,
            rare_class_indices,
            num_layers,
            title_prefix,
            image_rep_names=image_rep_names,
        )
    _plot_fewshot_probing(
        plots_dir / f"{prefix}06_fewshot_probing_per_layer.png",
        rep_results,
        shots,
        fewshot_seeds,
        num_layers,
        title_prefix,
        image_rep_names=image_rep_names,
    )
    _plot_best_layer_table(
        plots_dir / f"{prefix}07_best_layer_summary_table.png",
        rep_results,
        ks,
        ret_ks,
        shots,
        num_layers,
        title_prefix,
        include_trained_probes=include_trained_probes,
        image_rep_names=image_rep_names,
    )


def replot_from_run(run_dir: Path) -> Path:
    """Regenerate all downstream plots (01-07) from saved metrics.npz and summary.json."""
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
    label_key = str(summary["label_key"])
    class_names = [str(c) for c in summary["class_names"]]
    rare_class_indices = np.asarray(summary["rare_class_indices"], dtype=np.int64)
    reps = [str(r) for r in summary["representations"]]
    image_reps = [str(img_rep) for img_rep in summary["image_representations"]]
    for img_rep in image_reps:
        if img_rep not in ALL_IMAGE_REP_NAMES:
            raise ValueError(f"Unsupported image_representation '{img_rep}' in '{summary_path}'.")
    ks = [int(k) for k in summary["knn_ks"]]
    ret_ks = [int(k) for k in summary["retrieval_ks"]]
    fewshot_cfg = summary["fewshot_config"]
    shots = [int(s) for s in fewshot_cfg["shots"]]
    fewshot_seeds = int(fewshot_cfg["num_seeds"])

    plots_dir = run_dir / "plots"
    print(f"Replotting downstream run '{run_dir}' -> '{plots_dir}'...")
    with np.load(metrics_path, allow_pickle=False) as m:
        for rep in reps:
            rep_results: dict[str, dict[str, Any]] = {}
            for img_rep in image_reps:
                key_prefix = f"{rep}_{img_rep}_"
                rep_results[img_rep] = {
                    k_name[len(key_prefix):]: np.asarray(m[k_name])
                    for k_name in m.files
                    if k_name.startswith(key_prefix)
                }
                if not rep_results[img_rep]:
                    raise KeyError(f"No metrics found with prefix '{key_prefix}' in '{metrics_path}'.")

            num_layers = int(rep_results[image_reps[0]]["linear_accuracy"].shape[0])
            prefix = "" if len(reps) == 1 else f"{rep}_"
            title_prefix = f"{dataset_name} ({model_name}, {label_key}, {rep})"
            _render_rep_plots(
                plots_dir=plots_dir,
                rep_results=rep_results,
                prefix=prefix,
                ks=ks,
                ret_ks=ret_ks,
                shots=shots,
                fewshot_seeds=fewshot_seeds,
                class_names=class_names,
                rare_class_indices=rare_class_indices,
                num_layers=num_layers,
                title_prefix=title_prefix,
                include_trained_probes=("reused_trained_probes_from" not in summary),
                image_rep_names=image_reps,
            )

    print(f"Replot complete in '{plots_dir}'.")
    return plots_dir


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def evaluate_downstream(
    features_dir: Path,
    meta_path: Path | None = None,
    label_key: str = "auto",
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    run_name: str | None = None,
    representations: list[str] | None = None,
    knn_ks: list[int] | None = None,
    knn_temperature: float = DEFAULT_KNN_TEMPERATURE,
    retrieval_ks: list[int] | None = None,
    logreg_c_grid: list[float] | None = None,
    mlp_hidden_dim: int = DEFAULT_MLP_HIDDEN_DIM,
    mlp_dropout: float = DEFAULT_MLP_DROPOUT,
    mlp_epochs: int = DEFAULT_MLP_EPOCHS,
    mlp_lr: float = DEFAULT_MLP_LR,
    mlp_weight_decay: float = DEFAULT_MLP_WEIGHT_DECAY,
    mlp_batch_size: int = DEFAULT_MLP_BATCH_SIZE,
    fewshot_shots: list[int] | None = None,
    fewshot_seeds: int = DEFAULT_FEWSHOT_SEEDS,
    fewshot_c: float = DEFAULT_FEWSHOT_C,
    rare_class_fraction: float = DEFAULT_RARE_CLASS_FRACTION,
    knn_batch_size: int = DEFAULT_KNN_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    ttr: bool = False,
) -> Path:
    """Evaluate layer-wise downstream probes, retrieval, rare-class, and few-shot performance."""
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Features directory '{features_dir}' does not exist.")
    if fewshot_seeds < 1 or mlp_epochs < 1 or knn_batch_size < 1:
        raise ValueError("fewshot_seeds, mlp_epochs, and knn_batch_size must be >= 1.")

    reps = ["block"] if representations is None else list(dict.fromkeys(representations))
    for rep in reps:
        if rep not in REPRESENTATION_NAMES:
            raise ValueError(f"Unsupported representation '{rep}'. Expected one of {REPRESENTATION_NAMES}.")
    image_reps = list(ALL_IMAGE_REP_NAMES) if ttr else list(IMAGE_REP_NAMES)

    ks = sorted(set(DEFAULT_KNN_KS if knn_ks is None else knn_ks))
    ret_ks = sorted(set(DEFAULT_RETRIEVAL_KS if retrieval_ks is None else retrieval_ks))
    c_grid = list(DEFAULT_LOGREG_C_GRID if logreg_c_grid is None else logreg_c_grid)
    shots = sorted(set(DEFAULT_FEWSHOT_SHOTS if fewshot_shots is None else fewshot_shots))

    set_seed(seed)
    device = get_device()
    manifest = _load_manifest(features_dir)

    dataset_name = str(manifest["dataset_name"])
    model_name = str(manifest["model_name"])
    num_samples = int(manifest["num_samples"])
    num_layers = int(manifest["num_layers"])
    embed_dim = int(manifest["embed_dim"])
    arrays_meta = manifest["arrays"]

    resolved_meta_path = meta_path if meta_path is not None else Path(manifest["dataset_dir"]) / "meta.npz"
    labels, class_names, groups, group_key, resolved_label_key, default_label_key = load_labels_and_groups(
        meta_path=resolved_meta_path,
        label_key=label_key,
        expected_num_samples=num_samples,
    )
    num_classes = len(class_names)

    for rep in reps:
        for prefix in ("cls", "patch_mean"):
            fpath = features_dir / f"{prefix}_{rep}.npy"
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

    train_idx, test_idx, train_fit_idx, val_idx = make_leak_free_splits(labels, groups, seed=seed)
    y_train_full = labels[train_idx]
    y_test = labels[test_idx]
    y_train_fit = labels[train_fit_idx]
    y_val = labels[val_idx]

    rare_class_indices = select_rare_classes(y_train_full, num_classes=num_classes, rare_fraction=rare_class_fraction)

    default_run_suffix = (
        "downstream" if resolved_label_key == default_label_key else f"downstream_{resolved_label_key}"
    )
    resolved_run_name = run_name if run_name is not None else f"{dataset_name}_{model_name}_{default_run_suffix}"
    run_dir = output_dir / resolved_run_name
    plots_dir = run_dir / "plots"
    final_metrics_path = run_dir / "metrics.npz"
    final_summary_path = run_dir / "summary.json"

    if not overwrite and (final_metrics_path.exists() or final_summary_path.exists()):
        raise FileExistsError(f"Downstream output already exists in '{run_dir}'. Pass --overwrite to replace.")

    run_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tmp_metrics_path = run_dir / "metrics.tmp.npz"
    tmp_summary_path = run_dir / "summary.tmp.json"
    for tmp_path in (tmp_metrics_path, tmp_summary_path):
        if tmp_path.exists():
            tmp_path.unlink()

    print(
        f"Evaluating downstream tasks on '{dataset_name}' / '{model_name}' "
        f"(N={num_samples}, L={num_layers}, D={embed_dim}, C={num_classes}, label_key={resolved_label_key}, "
        f"group_key={group_key}, rare={len(rare_class_indices)} classes) -> '{run_dir}' [device={device}]"
    )

    npz_payload: dict[str, np.ndarray] = {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "train_fit_idx": train_fit_idx,
        "val_idx": val_idx,
        "rare_class_indices": rare_class_indices,
        "class_names": np.array(class_names, dtype=np.str_),
    }
    summary_reps: dict[str, Any] = {}

    try:
        for rep in reps:
            cls_mm = np.load(features_dir / f"cls_{rep}.npy", mmap_mode="r")
            patch_mm = np.load(features_dir / f"patch_mean_{rep}.npy", mmap_mode="r")
            reg_mm = np.load(features_dir / f"reg_{rep}.npy", mmap_mode="r") if ttr else None
            rep_results: dict[str, dict[str, Any]] = {}

            try:
                for img_rep in image_reps:
                    print(f"  [rep={rep}, image_rep={img_rep}] Evaluating {num_layers} layers...")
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

                    for layer_idx in range(num_layers):
                        x_all = _load_layer_features(cls_mm, patch_mm, layer_idx, img_rep, reg_mm=reg_mm)
                        x_tr_full = torch.from_numpy(x_all[train_idx])
                        x_te = torch.from_numpy(x_all[test_idx])
                        x_tr_fit = torch.from_numpy(x_all[train_fit_idx])
                        x_va = torch.from_numpy(x_all[val_idx])

                        knn_ret = evaluate_knn_and_retrieval(
                            x_train=x_tr_full,
                            y_train=y_train_full,
                            x_test=x_te,
                            y_test=y_test,
                            image_rep=img_rep,
                            embed_dim=embed_dim,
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
                            res[f"knn_{k}_accuracy"][layer_idx] = km["accuracy"]
                            res[f"knn_{k}_weighted_f1"][layer_idx] = km["weighted_f1"]
                            res[f"knn_{k}_tail_f1"][layer_idx] = km["tail_f1"]
                            res[f"knn_{k}_per_class_f1"][layer_idx] = km["per_class_f1"]
                        for k in ret_ks:
                            res[f"ret_p_{k}"][layer_idx] = knn_ret["precision_at_k"][k]
                            res[f"ret_r_{k}"][layer_idx] = knn_ret["recall_at_k"][k]

                        lin_m = evaluate_linear_probe(
                            x_train_fit=x_tr_fit,
                            y_train_fit=y_train_fit,
                            x_val=x_va,
                            y_val=y_val,
                            x_train_full=x_tr_full,
                            y_train_full=y_train_full,
                            x_test=x_te,
                            y_test=y_test,
                            num_classes=num_classes,
                            rare_class_indices=rare_class_indices,
                            c_grid=c_grid,
                            device=device,
                        )
                        res["linear_accuracy"][layer_idx] = lin_m["accuracy"]
                        res["linear_weighted_f1"][layer_idx] = lin_m["weighted_f1"]
                        res["linear_tail_f1"][layer_idx] = lin_m["tail_f1"]
                        res["linear_per_class_f1"][layer_idx] = lin_m["per_class_f1"]
                        res["linear_best_c"][layer_idx] = lin_m["best_c"]

                        mlp_m = evaluate_mlp_probe(
                            x_train_fit=x_tr_fit,
                            y_train_fit=y_train_fit,
                            x_val=x_va,
                            y_val=y_val,
                            x_test=x_te,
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
                        )
                        res["mlp_accuracy"][layer_idx] = mlp_m["accuracy"]
                        res["mlp_weighted_f1"][layer_idx] = mlp_m["weighted_f1"]
                        res["mlp_tail_f1"][layer_idx] = mlp_m["tail_f1"]
                        res["mlp_per_class_f1"][layer_idx] = mlp_m["per_class_f1"]

                        fs_m = evaluate_fewshot_probing(
                            x_train_full=x_tr_full,
                            y_train_full=y_train_full,
                            x_test=x_te,
                            y_test=y_test,
                            image_rep=img_rep,
                            embed_dim=embed_dim,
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
                            res[f"fewshot_{k_shot}_accuracy_seeds"][layer_idx] = fm["accuracy_seeds"]
                            res[f"fewshot_{k_shot}_weighted_f1_seeds"][layer_idx] = fm["weighted_f1_seeds"]
                            res[f"fewshot_{k_shot}_tail_f1_seeds"][layer_idx] = fm["tail_f1_seeds"]
                            res[f"fewshot_{k_shot}_accuracy_mean"][layer_idx] = float(fm["accuracy_mean"])
                            res[f"fewshot_{k_shot}_accuracy_std"][layer_idx] = float(fm["accuracy_std"])
                            res[f"fewshot_{k_shot}_weighted_f1_mean"][layer_idx] = float(fm["weighted_f1_mean"])
                            res[f"fewshot_{k_shot}_weighted_f1_std"][layer_idx] = float(fm["weighted_f1_std"])
                            res[f"fewshot_{k_shot}_tail_f1_mean"][layer_idx] = float(fm["tail_f1_mean"])
                            res[f"fewshot_{k_shot}_tail_f1_std"][layer_idx] = float(fm["tail_f1_std"])

                    rep_results[img_rep] = res
                    for metric_name, arr in res.items():
                        npz_payload[f"{rep}_{img_rep}_{metric_name}"] = arr
            finally:
                del cls_mm
                del patch_mm
                if reg_mm is not None:
                    del reg_mm

            prefix = "" if len(reps) == 1 else f"{rep}_"
            title_prefix = f"{dataset_name} ({model_name}, {resolved_label_key}, {rep})"
            print(f"  [rep={rep}] Rendering downstream plots...")
            _render_rep_plots(
                plots_dir=plots_dir,
                rep_results=rep_results,
                prefix=prefix,
                ks=ks,
                ret_ks=ret_ks,
                shots=shots,
                fewshot_seeds=fewshot_seeds,
                class_names=class_names,
                rare_class_indices=rare_class_indices,
                num_layers=num_layers,
                title_prefix=title_prefix,
                include_trained_probes=True,
                image_rep_names=image_reps,
            )

            summary_reps[rep] = {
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
                for img_rep in image_reps
            }

        np.savez(tmp_metrics_path, **npz_payload)
        train_counts = np.bincount(y_train_full, minlength=num_classes)
        summary: dict[str, Any] = {
            "run_name": resolved_run_name,
            "features_dir": str(features_dir),
            "meta_path": str(resolved_meta_path),
            "output_dir": str(run_dir),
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
            "fewshot_config": {
                "shots": shots,
                "num_seeds": fewshot_seeds,
                "c": fewshot_c,
            },
            "seed": seed,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "results": summary_reps,
        }
        with tmp_summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")

        os.replace(tmp_metrics_path, final_metrics_path)
        os.replace(tmp_summary_path, final_summary_path)
    except Exception as exc:
        print(f"Error evaluating downstream performance for '{features_dir}': {exc}")
        traceback.print_exc()
        for tmp_path in (tmp_metrics_path, tmp_summary_path):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(f"Downstream evaluation complete. Saved metrics and plots to '{run_dir}'.")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate layer-wise downstream classification, k-NN retrieval, rare-class, and few-shot "
            "performance across CLS, mean-patch, and concatenated image representations."
        )
    )
    parser.add_argument("--features-dir", type=Path, default=None, help="Extracted feature directory.")
    parser.add_argument(
        "--replot-dir",
        type=Path,
        default=None,
        help="Regenerate plots from an existing downstream run folder without recomputing.",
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
        choices=LABEL_KEYS,
        default="auto",
        help="Label key in meta.npz (default: auto -> uses labels_fine if present, else labels; pass labels for Acevedo 8-class).",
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
        help="Subfolder name under --output-dir (default: <dataset_name>_<model_name>_downstream).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=REPRESENTATION_NAMES,
        default=["block"],
        help="Hook point outputs to evaluate (default: block).",
    )
    parser.add_argument("--knn-ks", nargs="+", type=int, default=list(DEFAULT_KNN_KS), help="k-NN classifier k values (default: 1 20).")
    parser.add_argument("--knn-temperature", type=float, default=DEFAULT_KNN_TEMPERATURE, help="Weighted k-NN softmax temperature.")
    parser.add_argument("--retrieval-ks", nargs="+", type=int, default=list(DEFAULT_RETRIEVAL_KS), help="k-NN retrieval k values (default: 1 5 10 20).")
    parser.add_argument("--logreg-c-grid", nargs="+", type=float, default=list(DEFAULT_LOGREG_C_GRID), help="L2 Logistic Regression C grid.")
    parser.add_argument("--mlp-hidden-dim", type=int, default=DEFAULT_MLP_HIDDEN_DIM, help="MLP hidden layer width.")
    parser.add_argument("--mlp-dropout", type=float, default=DEFAULT_MLP_DROPOUT, help="MLP dropout probability.")
    parser.add_argument("--mlp-epochs", type=int, default=DEFAULT_MLP_EPOCHS, help="MLP training epochs.")
    parser.add_argument("--mlp-lr", type=float, default=DEFAULT_MLP_LR, help="MLP AdamW learning rate.")
    parser.add_argument("--mlp-weight-decay", type=float, default=DEFAULT_MLP_WEIGHT_DECAY, help="MLP AdamW weight decay.")
    parser.add_argument("--mlp-batch-size", type=int, default=DEFAULT_MLP_BATCH_SIZE, help="MLP training batch size.")
    parser.add_argument("--fewshot-shots", nargs="+", type=int, default=list(DEFAULT_FEWSHOT_SHOTS), help="Few-shot labeled cells per class (default: 5 20).")
    parser.add_argument("--fewshot-seeds", type=int, default=DEFAULT_FEWSHOT_SEEDS, help="Number of random few-shot seeds (default: 10).")
    parser.add_argument("--fewshot-c", type=float, default=DEFAULT_FEWSHOT_C, help="Few-shot logistic regression L2 C.")
    parser.add_argument("--rare-class-fraction", type=float, default=DEFAULT_RARE_CLASS_FRACTION, help="Bottom fraction of classes treated as rare/tail (default: 0.25).")
    parser.add_argument("--knn-batch-size", type=int, default=DEFAULT_KNN_BATCH_SIZE, help="Query batch size for k-NN cosine similarity.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global random seed (default: 42).")
    parser.add_argument(
        "--ttr",
        action="store_true",
        help="Enable Test-Time Register mode: require reg_{rep}.npy in --features-dir and evaluate/plot REG as a 4th representation.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files if present.")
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
        replot_from_run(args.replot_dir)
        return
    evaluate_downstream(
        features_dir=args.features_dir,
        meta_path=args.meta_path,
        label_key=args.label_key,
        output_dir=args.output_dir,
        run_name=args.run_name,
        representations=args.representations,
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
