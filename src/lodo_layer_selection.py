#!/usr/bin/env python3
"""Leave-One-Dataset-Out (LODO) validation for label-free layer selection."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

REPRESENTATION_NAMES: tuple[str, str, str] = ("attn", "ffn", "block")
TOKEN_TYPES: tuple[str, str] = ("cls", "patch_mean")
SCORE_TYPES: tuple[str, str, str, str] = ("accuracy", "weighted_f1", "tail_f1", "retrieval")
LAYER_RANGES: tuple[str, str] = ("second_half", "full")

SCORE_TYPE_LABELS: dict[str, str] = {
    "accuracy": "Accuracy",
    "weighted_f1": "Weighted F1",
    "tail_f1": "Tail-Class F1",
    "retrieval": "k-NN Retrieval (Precision@k / Recall@k)",
}
TOKEN_LABELS: dict[str, str] = {
    "cls": "CLS",
    "patch_mean": "Mean Patch",
}


def _load_json(path: Path) -> dict[str, Any]:
    """Load JSON file and fail fast if missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file '{path}' does not exist.")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _pair_dataset_runs(
    analysis_dirs: list[Path],
    downstream_dirs: list[Path],
    representations: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Match analysis and downstream folders by dataset_name and validate schema consistency."""
    if len(analysis_dirs) < 2:
        raise ValueError(f"LODO requires at least 2 datasets, got {len(analysis_dirs)} analysis dirs.")
    if len(analysis_dirs) != len(downstream_dirs):
        raise ValueError(
            f"Number of --analysis-dirs ({len(analysis_dirs)}) must equal "
            f"--downstream-dirs ({len(downstream_dirs)})."
        )

    analysis_by_ds: dict[str, tuple[Path, dict[str, Any]]] = {}
    for adir in analysis_dirs:
        if not adir.is_dir():
            raise FileNotFoundError(f"Analysis directory '{adir}' does not exist.")
        if not (adir / "metrics.npz").is_file():
            raise FileNotFoundError(f"Missing '{adir / 'metrics.npz'}'.")
        asum = _load_json(adir / "summary.json")
        ds = str(asum["dataset_name"])
        if ds in analysis_by_ds:
            raise ValueError(f"Duplicate dataset_name '{ds}' in --analysis-dirs.")
        analysis_by_ds[ds] = (adir, asum)

    downstream_by_ds: dict[str, tuple[Path, dict[str, Any]]] = {}
    for ddir in downstream_dirs:
        if not ddir.is_dir():
            raise FileNotFoundError(f"Downstream directory '{ddir}' does not exist.")
        if not (ddir / "metrics.npz").is_file():
            raise FileNotFoundError(f"Missing '{ddir / 'metrics.npz'}'.")
        dsum = _load_json(ddir / "summary.json")
        ds = str(dsum["dataset_name"])
        if ds in downstream_by_ds:
            raise ValueError(f"Duplicate dataset_name '{ds}' in --downstream-dirs.")
        downstream_by_ds[ds] = (ddir, dsum)

    if set(analysis_by_ds) != set(downstream_by_ds):
        raise ValueError(
            f"Dataset mismatch between analysis ({sorted(analysis_by_ds)}) "
            f"and downstream ({sorted(downstream_by_ds)})."
        )

    paired: list[dict[str, Any]] = []
    ref_cfg: dict[str, Any] | None = None
    label_keys: dict[str, str] = {}

    for ds_name in sorted(analysis_by_ds):
        adir, asum = analysis_by_ds[ds_name]
        ddir, dsum = downstream_by_ds[ds_name]
        if str(asum["model_name"]) != str(dsum["model_name"]):
            raise ValueError(
                f"Model mismatch for '{ds_name}': analysis='{asum['model_name']}' "
                f"vs downstream='{dsum['model_name']}'."
            )

        a_reps = set(str(r) for r in asum["representations"])
        d_reps = set(str(r) for r in dsum["representations"])
        for rep in representations:
            if rep not in a_reps or rep not in d_reps:
                raise KeyError(f"Representation '{rep}' missing for dataset '{ds_name}'.")

        a_toks = set(str(t) for t in asum["token_types"])
        d_toks = set(str(t) for t in dsum["image_representations"])
        for tok in TOKEN_TYPES:
            if tok not in a_toks or tok not in d_toks:
                raise KeyError(f"Token '{tok}' missing for dataset '{ds_name}'.")

        ds_label_key = str(dsum["label_key"])
        label_keys[ds_name] = ds_label_key

        cfg = {
            "model_name": str(asum["model_name"]),
            "num_layers": int(asum["num_layers"]),
            "analysis_knn_ks": [int(k) for k in asum["knn_ks"]],
            "downstream_knn_ks": [int(k) for k in dsum["knn_ks"]],
            "retrieval_ks": [int(k) for k in dsum["retrieval_ks"]],
            "fewshot_shots": [int(s) for s in dsum["fewshot_config"]["shots"]],
        }
        if ref_cfg is None:
            ref_cfg = cfg
        else:
            for k, v in cfg.items():
                if ref_cfg[k] != v:
                    raise ValueError(f"Inconsistent '{k}' for '{ds_name}': {v} != {ref_cfg[k]}.")

        paired.append(
            {
                "dataset_name": ds_name,
                "analysis_dir": adir,
                "downstream_dir": ddir,
                "label_key": ds_label_key,
            }
        )

    assert ref_cfg is not None
    ref_cfg["label_keys"] = label_keys
    return paired, ref_cfg


def _extract_candidate_metrics(
    analysis_npz: Any,
    rep: str,
    tok: str,
    analysis_knn_ks: list[int],
    num_layers: int,
    include_monotonic: bool,
) -> list[tuple[str, str, np.ndarray, bool]]:
    """Extract label-free candidate metrics for one (dataset, rep, tok)."""
    specs: list[tuple[str, str, str, bool]] = []
    if include_monotonic:
        norm_tok = "cls" if tok == "cls" else "patch"
        specs.append(("norm_mean", "Norm Mean", f"{rep}_norm_{norm_tok}_mean", False))

    specs.extend(
        [
            ("spectral_entropy", "Spectral Entropy", f"{rep}_{tok}_spectral_entropy", False),
            ("effective_rank", "Effective Rank", f"{rep}_{tok}_effective_rank", False),
            ("powerlaw_alpha", "Power-Law α", f"{rep}_{tok}_powerlaw_alpha", False),
            ("participation_ratio", "Participation Ratio", f"{rep}_{tok}_participation_ratio", False),
            ("intrinsic_dim", "TwoNN ID", f"{rep}_{tok}_intrinsic_dim", False),
            ("anisotropy", "Anisotropy", f"{rep}_{tok}_anisotropy", False),
            ("cka_adjacent", "Linear CKA (Adj)", f"{rep}_{tok}_cka_adjacent", True),
        ]
    )
    if include_monotonic:
        specs.append(("cka_to_final", "Linear CKA (Final)", f"{rep}_{tok}_cka_to_final", False))

    for k in analysis_knn_ks:
        specs.append((f"knn{k}_adjacent", f"Mutual {k}-NN (Adj)", f"{rep}_{tok}_knn{k}_adjacent", True))
        if include_monotonic:
            specs.append((f"knn{k}_to_final", f"Mutual {k}-NN (Final)", f"{rep}_{tok}_knn{k}_to_final", False))

    out: list[tuple[str, str, np.ndarray, bool]] = []
    for m_key, m_label, npz_key, is_adj in specs:
        if npz_key not in analysis_npz.files:
            raise KeyError(f"Missing label-free metric '{npz_key}' in analysis metrics.npz.")
        vals = np.asarray(analysis_npz[npz_key], dtype=np.float64)
        exp_len = num_layers - 1 if is_adj else num_layers
        if vals.shape != (exp_len,):
            raise ValueError(f"Metric '{npz_key}' has shape {vals.shape}, expected ({exp_len},).")
        out.append((m_key, m_label, vals, is_adj))
    return out


def _extract_downstream_scores(
    downstream_npz: Any,
    rep: str,
    tok: str,
    score_type: str,
    downstream_knn_ks: list[int],
    retrieval_ks: list[int],
    fewshot_shots: list[int],
    num_layers: int,
) -> list[tuple[str, str, np.ndarray]]:
    """Extract downstream score curves across all layers for one (dataset, rep, tok, score_type)."""
    specs: list[tuple[str, str, str]] = []
    if score_type in ("accuracy", "weighted_f1", "tail_f1"):
        for k in downstream_knn_ks:
            specs.append((f"knn_{k}", f"Weighted {k}-NN", f"{rep}_{tok}_knn_{k}_{score_type}"))
        specs.append(("linear", "Linear Probe", f"{rep}_{tok}_linear_{score_type}"))
        specs.append(("mlp", "MLP", f"{rep}_{tok}_mlp_{score_type}"))
        for shot in fewshot_shots:
            specs.append((f"fewshot_{shot}", f"{shot}-Shot", f"{rep}_{tok}_fewshot_{shot}_{score_type}_mean"))
    elif score_type == "retrieval":
        for k in retrieval_ks:
            specs.append((f"ret_p_{k}", f"Precision@{k}", f"{rep}_{tok}_ret_p_{k}"))
        for k in retrieval_ks:
            specs.append((f"ret_r_{k}", f"Recall@{k}", f"{rep}_{tok}_ret_r_{k}"))
    else:
        raise ValueError(f"Unsupported score_type '{score_type}'.")

    out: list[tuple[str, str, np.ndarray]] = []
    for t_key, t_label, npz_key in specs:
        if npz_key not in downstream_npz.files:
            raise KeyError(f"Missing downstream array '{npz_key}' in downstream metrics.npz.")
        vals = np.asarray(downstream_npz[npz_key], dtype=np.float64)
        if vals.shape != (num_layers,):
            raise ValueError(f"Downstream array '{npz_key}' has shape {vals.shape}, expected ({num_layers},).")
        out.append((t_key, t_label, vals))
    return out


def slice_candidate_window(
    vals: np.ndarray,
    num_layers: int,
    is_adjacent: bool,
    layer_range: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a metric or score series to the candidate layer window and return (values, 1based_layers)."""
    half_start = num_layers // 2
    if layer_range == "second_half":
        layers = np.arange(half_start + 1, num_layers + 1, dtype=np.int64)
        if is_adjacent:
            return vals[half_start - 1 : num_layers - 1], layers
        return vals[half_start:num_layers], layers
    if layer_range == "full":
        if is_adjacent:
            return vals[0 : num_layers - 1], np.arange(2, num_layers + 1, dtype=np.int64)
        return vals[0:num_layers], np.arange(1, num_layers + 1, dtype=np.int64)
    raise ValueError(f"Unsupported layer_range '{layer_range}'. Expected one of {LAYER_RANGES}.")


def compute_layer_ranks(scores_1d: np.ndarray) -> np.ndarray:
    """Rank layers descending by score (1.0 = best layer, ties averaged)."""
    return rankdata(-np.asarray(scores_1d, dtype=np.float64), method="average").astype(np.float64)


def run_lodo_slice(
    dataset_names: list[str],
    metric_keys: list[str],
    metric_labels: list[str],
    metric_is_adj: list[bool],
    metric_values_by_ds: dict[str, list[np.ndarray]],
    task_keys: list[str],
    task_labels: list[str],
    task_scores_by_ds: dict[str, np.ndarray],
    num_layers: int,
    layer_range: str,
) -> dict[str, Any]:
    """Run D-fold Leave-One-Dataset-Out validation for one (rep, token, score_type) slice."""
    n_datasets = len(dataset_names)
    n_metrics = len(metric_keys)
    n_tasks = len(task_keys)

    # Candidate score arrays & ranks per dataset
    # cand_scores_by_ds[ds] shape: (T, len(cand_layers)), cand_ranks_by_ds[ds] shape: (T, len(cand_layers))
    dummy_scores = np.zeros(num_layers, dtype=np.float64)
    _, cand_layers = slice_candidate_window(dummy_scores, num_layers, is_adjacent=False, layer_range=layer_range)
    cand_start_layer = int(cand_layers[0])

    cand_scores_by_ds: dict[str, np.ndarray] = {}
    cand_ranks_by_ds: dict[str, np.ndarray] = {}
    for ds in dataset_names:
        full_mat = task_scores_by_ds[ds]  # shape: (T, L)
        sliced = np.stack(
            [slice_candidate_window(full_mat[t], num_layers, False, layer_range)[0] for t in range(n_tasks)],
            axis=0,
        )
        ranks = np.stack([compute_layer_ranks(sliced[t]) for t in range(n_tasks)], axis=0)
        cand_scores_by_ds[ds] = sliced
        cand_ranks_by_ds[ds] = ranks

    folds: list[dict[str, Any]] = []
    for test_ds in dataset_names:
        train_datasets = [ds for ds in dataset_names if ds != test_ds]

        # 1. Train oracle layer: rank layers per (task, train_ds), avg tasks first, then datasets, argmin
        train_ds_mean_ranks = np.stack(
            [cand_ranks_by_ds[ds].mean(axis=0) for ds in train_datasets],
            axis=0,
        )  # shape: (D-1, len(cand_layers))
        train_overall_layer_ranks = train_ds_mean_ranks.mean(axis=0)
        train_oracle_pos = int(np.argmin(train_overall_layer_ranks))
        train_oracle_layer = int(cand_layers[train_oracle_pos])
        train_oracle_mean_rank = float(train_overall_layer_ranks[train_oracle_pos])

        # 2. Per-metric Spearman sign on train + chosen layer on train/test + mean rank on train
        directions = np.empty(n_metrics, dtype=np.int64)
        mean_train_rho = np.empty(n_metrics, dtype=np.float64)
        mean_train_metric_rank = np.empty(n_metrics, dtype=np.float64)
        chosen_test_layers = np.empty(n_metrics, dtype=np.int64)

        for m_idx in range(n_metrics):
            is_adj = metric_is_adj[m_idx]
            ds_rhos: list[float] = []
            for tr_ds in train_datasets:
                m_slice, m_layers = slice_candidate_window(
                    metric_values_by_ds[tr_ds][m_idx],
                    num_layers=num_layers,
                    is_adjacent=is_adj,
                    layer_range=layer_range,
                )
                task_rhos: list[float] = []
                for t_idx in range(n_tasks):
                    y_slice = task_scores_by_ds[tr_ds][t_idx, m_layers - 1]
                    if np.ptp(m_slice) == 0.0 or np.ptp(y_slice) == 0.0:
                        continue
                    rho_val = float(spearmanr(m_slice, y_slice).statistic)
                    if not np.isnan(rho_val):
                        task_rhos.append(rho_val)
                if not task_rhos:
                    raise RuntimeError(
                        f"Metric '{metric_keys[m_idx]}' had zero valid Spearman correlations on train dataset '{tr_ds}'."
                    )
                ds_rhos.append(float(np.mean(task_rhos)))

            avg_rho = float(np.mean(ds_rhos))
            mean_train_rho[m_idx] = avg_rho
            sign = 1 if avg_rho >= 0.0 else -1
            directions[m_idx] = sign

            # Evaluate chosen layer's rank on each train dataset & task: avg tasks first, then datasets
            tr_ds_ranks: list[float] = []
            for tr_ds in train_datasets:
                m_slice, m_layers = slice_candidate_window(
                    metric_values_by_ds[tr_ds][m_idx],
                    num_layers=num_layers,
                    is_adjacent=is_adj,
                    layer_range=layer_range,
                )
                chosen_l = int(m_layers[int(np.argmax(sign * m_slice))])
                chosen_pos = chosen_l - cand_start_layer
                tr_task_ranks = cand_ranks_by_ds[tr_ds][:, chosen_pos]
                tr_ds_ranks.append(float(tr_task_ranks.mean()))
            mean_train_metric_rank[m_idx] = float(np.mean(tr_ds_ranks))

            # Select layer on held-out test dataset (100% label-free)
            m_test_slice, m_test_layers = slice_candidate_window(
                metric_values_by_ds[test_ds][m_idx],
                num_layers=num_layers,
                is_adjacent=is_adj,
                layer_range=layer_range,
            )
            chosen_test_layers[m_idx] = int(m_test_layers[int(np.argmax(sign * m_test_slice))])

        # Best metric on train = lowest mean rank across tasks & train datasets (closest to rank 1)
        best_metric_idx = int(np.argmin(mean_train_metric_rank))

        # 3. Evaluate all metrics + auto-selected m* on held-out test dataset
        test_full_scores = task_scores_by_ds[test_ds]  # shape: (T, L)
        test_cand_scores = cand_scores_by_ds[test_ds]  # shape: (T, len(cand_layers))
        test_cand_ranks = cand_ranks_by_ds[test_ds]  # shape: (T, len(cand_layers))

        test_last_scores = test_full_scores[:, -1]  # shape: (T,)
        test_train_oracle_scores = test_full_scores[:, train_oracle_layer - 1]  # shape: (T,)
        test_oracle_best_pos = np.argmax(test_cand_scores, axis=1)  # shape: (T,)
        test_oracle_best_layers = cand_layers[test_oracle_best_pos]  # shape: (T,)
        test_oracle_best_scores = test_cand_scores[np.arange(n_tasks), test_oracle_best_pos]  # shape: (T,)

        # Top-3 score threshold per task across candidate layers (tie-inclusive)
        top3_thresholds = np.empty(n_tasks, dtype=np.float64)
        for t_idx in range(n_tasks):
            desc = np.sort(test_cand_scores[t_idx])[::-1]
            top3_thresholds[t_idx] = float(desc[min(2, len(desc) - 1)])

        train_oracle_gain_vs_last = test_train_oracle_scores - test_last_scores
        train_oracle_gain_vs_test_oracle = test_train_oracle_scores - test_oracle_best_scores
        train_oracle_top3_hit = (test_train_oracle_scores >= top3_thresholds - 1e-12).astype(np.float64)

        test_scores_mat = np.empty((n_metrics, n_tasks), dtype=np.float64)
        test_ranks_mat = np.empty((n_metrics, n_tasks), dtype=np.float64)
        gain_vs_last = np.empty((n_metrics, n_tasks), dtype=np.float64)
        gain_vs_train_oracle = np.empty((n_metrics, n_tasks), dtype=np.float64)
        gain_vs_test_oracle = np.empty((n_metrics, n_tasks), dtype=np.float64)
        top3_hit = np.empty((n_metrics, n_tasks), dtype=np.float64)

        for m_idx in range(n_metrics):
            l_hat = int(chosen_test_layers[m_idx])
            sc = test_full_scores[:, l_hat - 1]
            test_scores_mat[m_idx] = sc
            test_ranks_mat[m_idx] = test_cand_ranks[:, l_hat - cand_start_layer]
            gain_vs_last[m_idx] = sc - test_last_scores
            gain_vs_train_oracle[m_idx] = sc - test_train_oracle_scores
            gain_vs_test_oracle[m_idx] = sc - test_oracle_best_scores
            top3_hit[m_idx] = (sc >= top3_thresholds - 1e-12).astype(np.float64)

        folds.append(
            {
                "test_dataset": test_ds,
                "train_datasets": train_datasets,
                "train_oracle_layer": train_oracle_layer,
                "train_oracle_mean_rank": train_oracle_mean_rank,
                "directions": directions,
                "mean_train_rho": mean_train_rho,
                "mean_train_metric_rank": mean_train_metric_rank,
                "best_metric_idx": best_metric_idx,
                "chosen_test_layers": chosen_test_layers,
                "test_oracle_best_layers": test_oracle_best_layers,
                "test_oracle_best_scores": test_oracle_best_scores,
                "test_last_scores": test_last_scores,
                "test_train_oracle_scores": test_train_oracle_scores,
                "train_oracle_gain_vs_last": train_oracle_gain_vs_last,
                "train_oracle_gain_vs_test_oracle": train_oracle_gain_vs_test_oracle,
                "train_oracle_top3_hit": train_oracle_top3_hit,
                "test_scores": test_scores_mat,
                "test_ranks": test_ranks_mat,
                "gain_vs_last": gain_vs_last,
                "gain_vs_train_oracle": gain_vs_train_oracle,
                "gain_vs_test_oracle": gain_vs_test_oracle,
                "top3_hit": top3_hit,
                "auto_chosen_layer": int(chosen_test_layers[best_metric_idx]),
                "auto_test_scores": test_scores_mat[best_metric_idx].copy(),
                "auto_gain_vs_last": gain_vs_last[best_metric_idx].copy(),
                "auto_gain_vs_train_oracle": gain_vs_train_oracle[best_metric_idx].copy(),
                "auto_gain_vs_test_oracle": gain_vs_test_oracle[best_metric_idx].copy(),
                "auto_top3_hit": top3_hit[best_metric_idx].copy(),
            }
        )

    # 3-fold averages across held-out datasets
    avg_test_scores = np.mean([f["test_scores"] for f in folds], axis=0)
    avg_gain_vs_last = np.mean([f["gain_vs_last"] for f in folds], axis=0)
    avg_gain_vs_train_oracle = np.mean([f["gain_vs_train_oracle"] for f in folds], axis=0)
    avg_gain_vs_test_oracle = np.mean([f["gain_vs_test_oracle"] for f in folds], axis=0)
    avg_top3_hit = np.mean([f["top3_hit"] for f in folds], axis=0)
    avg_test_ranks = np.mean([f["test_ranks"] for f in folds], axis=0)

    avg_auto_scores = np.mean([f["auto_test_scores"] for f in folds], axis=0)
    avg_auto_gain_vs_last = np.mean([f["auto_gain_vs_last"] for f in folds], axis=0)
    avg_auto_gain_vs_train_oracle = np.mean([f["auto_gain_vs_train_oracle"] for f in folds], axis=0)
    avg_auto_gain_vs_test_oracle = np.mean([f["auto_gain_vs_test_oracle"] for f in folds], axis=0)
    avg_auto_top3_hit = np.mean([f["auto_top3_hit"] for f in folds], axis=0)

    avg_test_oracle_best_scores = np.mean([f["test_oracle_best_scores"] for f in folds], axis=0)
    avg_test_last_scores = np.mean([f["test_last_scores"] for f in folds], axis=0)
    avg_test_train_oracle_scores = np.mean([f["test_train_oracle_scores"] for f in folds], axis=0)
    avg_train_oracle_gain_vs_last = np.mean([f["train_oracle_gain_vs_last"] for f in folds], axis=0)
    avg_train_oracle_gain_vs_test_oracle = np.mean([f["train_oracle_gain_vs_test_oracle"] for f in folds], axis=0)
    avg_train_oracle_top3_hit = np.mean([f["train_oracle_top3_hit"] for f in folds], axis=0)

    # Overall metric ranking across all D folds (lowest mean test rank / highest mean gain)
    overall_best_metric_idx = int(np.argmin(avg_test_ranks.mean(axis=1)))

    return {
        "candidate_layers": cand_layers,
        "dataset_names": dataset_names,
        "metric_keys": metric_keys,
        "metric_labels": metric_labels,
        "task_keys": task_keys,
        "task_labels": task_labels,
        "folds": folds,
        "avg": {
            "test_scores": avg_test_scores,
            "test_ranks": avg_test_ranks,
            "gain_vs_last": avg_gain_vs_last,
            "gain_vs_train_oracle": avg_gain_vs_train_oracle,
            "gain_vs_test_oracle": avg_gain_vs_test_oracle,
            "top3_hit": avg_top3_hit,
            "auto_test_scores": avg_auto_scores,
            "auto_gain_vs_last": avg_auto_gain_vs_last,
            "auto_gain_vs_train_oracle": avg_auto_gain_vs_train_oracle,
            "auto_gain_vs_test_oracle": avg_auto_gain_vs_test_oracle,
            "auto_top3_hit": avg_auto_top3_hit,
            "test_oracle_best_scores": avg_test_oracle_best_scores,
            "test_last_scores": avg_test_last_scores,
            "test_train_oracle_scores": avg_test_train_oracle_scores,
            "train_oracle_gain_vs_last": avg_train_oracle_gain_vs_last,
            "train_oracle_gain_vs_test_oracle": avg_train_oracle_gain_vs_test_oracle,
            "train_oracle_top3_hit": avg_train_oracle_top3_hit,
            "overall_best_metric_idx": overall_best_metric_idx,
            "best_metric_per_fold": [metric_keys[f["best_metric_idx"]] for f in folds],
        },
    }


# ---------------------------------------------------------------------------
# Plotting & Report Formatting
# ---------------------------------------------------------------------------


def _plot_lodo_heatmap(
    out_path: Path,
    mat: np.ndarray,
    auto_row: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    cbar_label: str,
    mode: str,
    train_oracle_row: np.ndarray | None = None,
    train_oracle_label: str = "Train Oracle",
) -> None:
    """Plot metrics x tasks heatmap with a Mean summary column and Auto-Selected / Train Oracle summary rows."""
    # mat shape: (M, T), auto_row shape: (T,)
    summary_rows = [auto_row[None, :]]
    summary_labels = ["[★] Auto-Selected (m*)"]
    if train_oracle_row is not None:
        summary_rows.append(train_oracle_row[None, :])
        summary_labels.append(train_oracle_label)

    full_body = np.vstack([mat, *summary_rows])  # shape: (M + S, T)
    row_means = full_body.mean(axis=1, keepdims=True)  # shape: (M + S, 1)
    display_mat = np.hstack([full_body, row_means])  # shape: (M + S, T + 1)

    all_rows = row_labels + summary_labels
    all_cols = col_labels + ["Mean"]
    n_rows, n_cols = display_mat.shape

    fig_w = max(8.0, 1.15 * n_cols + 3.2)
    fig_h = max(5.6, 0.50 * n_rows + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    if mode == "diverging":
        max_abs = float(np.max(np.abs(display_mat)))
        vlim = max(0.01, max_abs)
        vmin, vmax = -vlim, vlim
        cmap = plt.get_cmap("coolwarm")
    elif mode == "nonpos":
        min_val = float(np.min(display_mat))
        vmin = min(-0.01, min_val)
        vmax = 0.0
        cmap = plt.get_cmap("YlOrRd_r")
    elif mode == "hit_binary":
        vmin, vmax = 0.0, 1.0
        cmap = plt.get_cmap("YlGn")
    elif mode == "hit_avg":
        vmin, vmax = 0.0, 1.0
        cmap = plt.get_cmap("YlGn")
    else:
        raise ValueError(f"Unsupported heatmap mode '{mode}'.")

    im = ax.imshow(display_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(all_cols, rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(all_rows, fontsize=9)

    # Separator lines before Mean column and before bottom summary rows
    ax.axvline(n_cols - 1.5, color="#222222", linewidth=1.6)
    ax.axhline(int(mat.shape[0]) - 0.5, color="#222222", linewidth=1.6)

    for i in range(n_rows):
        for j in range(n_cols):
            val = float(display_mat[i, j])
            if mode == "hit_binary" and j < n_cols - 1:
                txt = f"{int(round(val))}"
                txt_color = "white" if val > 0.6 else "#111111"
            elif mode == "hit_avg" or (mode == "hit_binary" and j == n_cols - 1):
                txt = f"{val:.2f}"
                txt_color = "white" if val > 0.6 else "#111111"
            elif mode == "diverging":
                txt = f"{val:+.3f}"
                txt_color = "white" if abs(val) > 0.60 * vmax else "#111111"
            else:  # nonpos
                txt = f"{val:+.3f}"
                txt_color = "white" if val < 0.55 * vmin else "#111111"
            ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03, label=cbar_label)
    ax.set_title(title, fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _format_report_section(
    res: dict[str, Any],
    rep: str,
    tok: str,
    score_type: str,
    layer_range: str,
) -> str:
    """Format human-readable tables for all folds and the 3-fold average."""
    lines: list[str] = []
    task_labels = res["task_labels"]
    metric_labels = res["metric_labels"]
    metric_keys = res["metric_keys"]
    cand_layers = res["candidate_layers"]
    n_tasks = len(task_labels)
    n_metrics = len(metric_labels)

    lines.append("=" * 100)
    lines.append(
        f"SLICE: rep={rep} | token={tok} | score_type={score_type} | "
        f"layers=L{int(cand_layers[0])}..L{int(cand_layers[-1])} ({layer_range})"
    )
    lines.append("=" * 100)

    col_w = 15
    task_hdr = " ".join(f"{lbl[:col_w]:>{col_w}}" for lbl in task_labels)

    for fold in res["folds"]:
        best_idx = fold["best_metric_idx"]
        lines.append("")
        lines.append(
            f"--- FOLD: Test={fold['test_dataset']} | Train={','.join(fold['train_datasets'])} ---"
        )
        lines.append(
            f"Train Oracle Layer: L{fold['train_oracle_layer']} "
            f"(mean train rank={fold['train_oracle_mean_rank']:.3f})"
        )
        lines.append(
            f"Best Metric (selected on train by mean rank): {metric_labels[best_idx]} "
            f"[{metric_keys[best_idx]}] -> train mean rank={fold['mean_train_metric_rank'][best_idx]:.3f}, "
            f"chosen test layer=L{fold['auto_chosen_layer']}"
        )

        best_l_strs = " ".join(
            f"{'L' + str(int(fold['test_oracle_best_layers'][t])) + ' (' + format(fold['test_oracle_best_scores'][t], '.3f') + ')':>{col_w}}"
            for t in range(n_tasks)
        )
        last_strs = " ".join(f"{fold['test_last_scores'][t]:>{col_w}.4f}" for t in range(n_tasks))
        tr_or_strs = " ".join(f"{fold['test_train_oracle_scores'][t]:>{col_w}.4f}" for t in range(n_tasks))

        header = (
            f"{'Metric':<24} {'Dir':>3} {'Lay':>4} {'TrRnk':>6} {'GainLst':>8} "
            f"{'GainTrO':>8} {'GainTeO':>8} {'Top3':>5} {task_hdr}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        lines.append(
            f"{'Test Oracle Best (L*/Sc)':<24} {'--':>3} {'--':>4} {'--':>6} {'--':>8} "
            f"{'--':>8} {'--':>8} {'--':>5} {best_l_strs}"
        )
        lines.append(
            f"{'Last Layer Baseline':<24} {'--':>3} {'L' + str(int(cand_layers[-1])):>4} {'--':>6} {'--':>8} "
            f"{'--':>8} {'--':>8} {'--':>5} {last_strs}"
        )
        lines.append(
            f"{'Train Oracle Baseline':<24} {'--':>3} {'L' + str(fold['train_oracle_layer']):>4} "
            f"{fold['train_oracle_mean_rank']:>6.2f} "
            f"{float(fold['train_oracle_gain_vs_last'].mean()):>+8.4f} "
            f"{0.0:>+8.4f} "
            f"{float(fold['train_oracle_gain_vs_test_oracle'].mean()):>+8.4f} "
            f"{float(fold['train_oracle_top3_hit'].mean()):>5.2f} {tr_or_strs}"
        )
        lines.append("-" * len(header))

        for m_idx in range(n_metrics):
            star = "*" if m_idx == best_idx else " "
            m_lbl = f"{star}{metric_labels[m_idx]}"
            dir_str = "max" if fold["directions"][m_idx] > 0 else "min"
            lay_str = f"L{int(fold['chosen_test_layers'][m_idx])}"
            sc_strs = " ".join(f"{fold['test_scores'][m_idx, t]:>{col_w}.4f}" for t in range(n_tasks))
            lines.append(
                f"{m_lbl:<24} {dir_str:>3} {lay_str:>4} "
                f"{fold['mean_train_metric_rank'][m_idx]:>6.2f} "
                f"{float(fold['gain_vs_last'][m_idx].mean()):>+8.4f} "
                f"{float(fold['gain_vs_train_oracle'][m_idx].mean()):>+8.4f} "
                f"{float(fold['gain_vs_test_oracle'][m_idx].mean()):>+8.4f} "
                f"{float(fold['top3_hit'][m_idx].mean()):>5.2f} {sc_strs}"
            )

    # 3-fold average table
    avg = res["avg"]
    overall_best_idx = avg["overall_best_metric_idx"]
    lines.append("")
    lines.append(f"--- {len(res['folds'])}-FOLD LODO AVERAGE ---")
    lines.append(
        f"Best Metric per Fold (selected on train): "
        + ", ".join(f"{f['test_dataset']}={metric_keys[f['best_metric_idx']]}" for f in res["folds"])
    )
    lines.append(
        f"Lowest Mean Held-Out Test Rank Across Folds: {metric_labels[overall_best_idx]} "
        f"(mean rank={float(avg['test_ranks'][overall_best_idx].mean()):.2f})"
    )

    avg_hdr = (
        f"{'Metric':<24} {'TeRnk':>6} {'GainLst':>8} {'GainTrO':>8} {'GainTeO':>8} {'Top3':>5} {task_hdr}"
    )
    lines.append(avg_hdr)
    lines.append("-" * len(avg_hdr))

    avg_oracle_strs = " ".join(f"{avg['test_oracle_best_scores'][t]:>{col_w}.4f}" for t in range(n_tasks))
    avg_last_strs = " ".join(f"{avg['test_last_scores'][t]:>{col_w}.4f}" for t in range(n_tasks))
    avg_train_oracle_strs = " ".join(f"{avg['test_train_oracle_scores'][t]:>{col_w}.4f}" for t in range(n_tasks))
    avg_auto_strs = " ".join(f"{avg['auto_test_scores'][t]:>{col_w}.4f}" for t in range(n_tasks))
    lines.append(
        f"{'Avg Test Oracle Score':<24} {'--':>6} {'--':>8} {'--':>8} {'--':>8} {'--':>5} {avg_oracle_strs}"
    )
    lines.append(
        f"{'Avg Last Layer Score':<24} {'--':>6} {'--':>8} {'--':>8} {'--':>8} {'--':>5} {avg_last_strs}"
    )
    lines.append(
        f"{'Avg Train Oracle':<24} {'--':>6} "
        f"{float(avg['train_oracle_gain_vs_last'].mean()):>+8.4f} "
        f"{0.0:>+8.4f} "
        f"{float(avg['train_oracle_gain_vs_test_oracle'].mean()):>+8.4f} "
        f"{float(avg['train_oracle_top3_hit'].mean()):>5.2f} {avg_train_oracle_strs}"
    )
    lines.append(
        f"{'[*] Auto-Selected (m*)':<24} {'--':>6} "
        f"{float(avg['auto_gain_vs_last'].mean()):>+8.4f} "
        f"{float(avg['auto_gain_vs_train_oracle'].mean()):>+8.4f} "
        f"{float(avg['auto_gain_vs_test_oracle'].mean()):>+8.4f} "
        f"{float(avg['auto_top3_hit'].mean()):>5.2f} {avg_auto_strs}"
    )
    lines.append("-" * len(avg_hdr))

    for m_idx in range(n_metrics):
        sc_strs = " ".join(f"{avg['test_scores'][m_idx, t]:>{col_w}.4f}" for t in range(n_tasks))
        lines.append(
            f"{metric_labels[m_idx]:<24} "
            f"{float(avg['test_ranks'][m_idx].mean()):>6.2f} "
            f"{float(avg['gain_vs_last'][m_idx].mean()):>+8.4f} "
            f"{float(avg['gain_vs_train_oracle'][m_idx].mean()):>+8.4f} "
            f"{float(avg['gain_vs_test_oracle'][m_idx].mean()):>+8.4f} "
            f"{float(avg['top3_hit'][m_idx].mean()):>5.2f} {sc_strs}"
        )

    lines.append("")
    return "\n".join(lines)


def _render_slice_plots(
    plots_root: Path,
    res: dict[str, Any],
    rep_prefix: str,
    rep: str,
    tok: str,
    score_type: str,
    model_name: str,
    label_keys: dict[str, str],
    layer_range: str,
) -> None:
    """Render all 4 heatmaps per fold and for the 3-fold average."""
    task_labels = res["task_labels"]
    metric_labels = res["metric_labels"]
    cand_layers = res["candidate_layers"]
    ds_names = res["dataset_names"]
    score_title = SCORE_TYPE_LABELS[score_type]
    tok_title = TOKEN_LABELS[tok]
    layer_span = f"L{int(cand_layers[0])}–L{int(cand_layers[-1])} ({layer_range})"

    # Per-fold plots
    for fold in res["folds"]:
        test_ds = fold["test_dataset"]
        fold_dir = plots_root / f"fold_{test_ds}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        best_idx = fold["best_metric_idx"]

        row_labels = []
        for m_idx, m_lbl in enumerate(metric_labels):
            star = "★ " if m_idx == best_idx else ""
            dir_s = "max" if fold["directions"][m_idx] > 0 else "min"
            row_labels.append(f"{star}{m_lbl} ({dir_s}→L{int(fold['chosen_test_layers'][m_idx])})")

        col_labels = [
            f"{t_lbl}\n(Best: L{int(fold['test_oracle_best_layers'][t_idx])})"
            for t_idx, t_lbl in enumerate(task_labels)
        ]

        subtitle = (
            f"Test={test_ds} | TrainOracle=L{fold['train_oracle_layer']} | "
            f"Last=L{int(cand_layers[-1])} | {model_name} ({label_keys[test_ds]}, {rep}, {tok_title}, {layer_span})"
        )

        tr_oracle_lbl = f"Train Oracle (L{fold['train_oracle_layer']})"
        _plot_lodo_heatmap(
            fold_dir / f"{rep_prefix}01_gain_vs_last_{score_type}_{tok}.png",
            fold["gain_vs_last"],
            fold["auto_gain_vs_last"],
            row_labels,
            col_labels,
            title=f"Gain vs Last Layer — {score_title}\n{subtitle}",
            cbar_label=f"Score Gain vs L{int(cand_layers[-1])}",
            mode="diverging",
            train_oracle_row=fold["train_oracle_gain_vs_last"],
            train_oracle_label=tr_oracle_lbl,
        )
        _plot_lodo_heatmap(
            fold_dir / f"{rep_prefix}02_gain_vs_train_oracle_{score_type}_{tok}.png",
            fold["gain_vs_train_oracle"],
            fold["auto_gain_vs_train_oracle"],
            row_labels,
            col_labels,
            title=f"Gain vs Train Oracle (L{fold['train_oracle_layer']}) — {score_title}\n{subtitle}",
            cbar_label=f"Score Gain vs L{fold['train_oracle_layer']}",
            mode="diverging",
        )
        _plot_lodo_heatmap(
            fold_dir / f"{rep_prefix}03_gain_vs_test_oracle_{score_type}_{tok}.png",
            fold["gain_vs_test_oracle"],
            fold["auto_gain_vs_test_oracle"],
            row_labels,
            col_labels,
            title=f"Gain vs Per-Task Test Oracle — {score_title}\n{subtitle}",
            cbar_label="Score Diff vs Test Oracle (≤ 0)",
            mode="nonpos",
            train_oracle_row=fold["train_oracle_gain_vs_test_oracle"],
            train_oracle_label=tr_oracle_lbl,
        )
        _plot_lodo_heatmap(
            fold_dir / f"{rep_prefix}04_top3_hit_rate_{score_type}_{tok}.png",
            fold["top3_hit"],
            fold["auto_top3_hit"],
            row_labels,
            col_labels,
            title=f"Top-3 Layer Hit Rate — {score_title}\n{subtitle}",
            cbar_label="Top-3 Hit (0 or 1)",
            mode="hit_binary",
            train_oracle_row=fold["train_oracle_top3_hit"],
            train_oracle_label=tr_oracle_lbl,
        )

    # Average across folds
    avg = res["avg"]
    avg_dir = plots_root / "avg"
    avg_dir.mkdir(parents=True, exist_ok=True)
    overall_best_idx = avg["overall_best_metric_idx"]
    avg_row_labels = [
        f"{'★ ' if m_idx == overall_best_idx else ''}{m_lbl}"
        for m_idx, m_lbl in enumerate(metric_labels)
    ]

    avg_col_labels: list[str] = []
    for t_idx, t_lbl in enumerate(task_labels):
        best_ls = "/".join(f"L{int(f['test_oracle_best_layers'][t_idx])}" for f in res["folds"])
        avg_col_labels.append(f"{t_lbl}\n(Best: {best_ls})")

    ds_order_str = "/".join(ds_names)
    unique_lkeys = set(label_keys[ds] for ds in ds_names)
    label_key_summary = (
        next(iter(unique_lkeys))
        if len(unique_lkeys) == 1
        else ",".join(f"{ds}={label_keys[ds]}" for ds in ds_names)
    )
    avg_subtitle = (
        f"{len(res['folds'])}-Fold LODO Avg ({ds_order_str}) | "
        f"{model_name} ({label_key_summary}, {rep}, {tok_title}, {layer_span})"
    )

    avg_tr_oracle_lbl = "Train Oracle (" + "/".join(f"L{f['train_oracle_layer']}" for f in res["folds"]) + ")"
    _plot_lodo_heatmap(
        avg_dir / f"{rep_prefix}01_gain_vs_last_{score_type}_{tok}.png",
        avg["gain_vs_last"],
        avg["auto_gain_vs_last"],
        avg_row_labels,
        avg_col_labels,
        title=f"Mean Gain vs Last Layer (L{int(cand_layers[-1])}) — {score_title}\n{avg_subtitle}",
        cbar_label=f"Mean Score Gain vs L{int(cand_layers[-1])}",
        mode="diverging",
        train_oracle_row=avg["train_oracle_gain_vs_last"],
        train_oracle_label=avg_tr_oracle_lbl,
    )
    _plot_lodo_heatmap(
        avg_dir / f"{rep_prefix}02_gain_vs_train_oracle_{score_type}_{tok}.png",
        avg["gain_vs_train_oracle"],
        avg["auto_gain_vs_train_oracle"],
        avg_row_labels,
        avg_col_labels,
        title=f"Mean Gain vs Train Oracle — {score_title}\n{avg_subtitle}",
        cbar_label="Mean Score Gain vs Train Oracle",
        mode="diverging",
    )
    _plot_lodo_heatmap(
        avg_dir / f"{rep_prefix}03_gain_vs_test_oracle_{score_type}_{tok}.png",
        avg["gain_vs_test_oracle"],
        avg["auto_gain_vs_test_oracle"],
        avg_row_labels,
        avg_col_labels,
        title=f"Mean Gain vs Per-Task Test Oracle — {score_title}\n{avg_subtitle}",
        cbar_label="Mean Diff vs Test Oracle (≤ 0)",
        mode="nonpos",
        train_oracle_row=avg["train_oracle_gain_vs_test_oracle"],
        train_oracle_label=avg_tr_oracle_lbl,
    )
    _plot_lodo_heatmap(
        avg_dir / f"{rep_prefix}04_top3_hit_rate_{score_type}_{tok}.png",
        avg["top3_hit"],
        avg["auto_top3_hit"],
        avg_row_labels,
        avg_col_labels,
        title=f"Mean Top-3 Layer Hit Rate — {score_title}\n{avg_subtitle}",
        cbar_label="Top-3 Hit Rate",
        mode="hit_avg",
        train_oracle_row=avg["train_oracle_top3_hit"],
        train_oracle_label=avg_tr_oracle_lbl,
    )


def run_lodo(
    analysis_dirs: list[Path],
    downstream_dirs: list[Path],
    output_dir: Path,
    representations: list[str] | None = None,
    layer_range: str = "second_half",
    include_monotonic: bool = False,
    overwrite: bool = False,
) -> Path:
    """Run LODO validation across datasets and save report.txt, summary.json, lodo_results.npz, and plots."""
    if layer_range not in LAYER_RANGES:
        raise ValueError(f"Unsupported layer_range '{layer_range}'. Expected one of {LAYER_RANGES}.")

    reps = ["block"] if representations is None else list(dict.fromkeys(representations))
    for rep in reps:
        if rep not in REPRESENTATION_NAMES:
            raise ValueError(f"Unsupported representation '{rep}'. Expected one of {REPRESENTATION_NAMES}.")

    paired, cfg = _pair_dataset_runs(analysis_dirs, downstream_dirs, reps)
    dataset_names = [entry["dataset_name"] for entry in paired]
    num_layers = int(cfg["num_layers"])
    model_name = str(cfg["model_name"])
    label_keys: dict[str, str] = cfg["label_keys"]
    unique_lkeys = set(label_keys.values())
    label_key_summary = (
        next(iter(unique_lkeys))
        if len(unique_lkeys) == 1
        else ",".join(f"{ds}={label_keys[ds]}" for ds in dataset_names)
    )
    analysis_knn_ks: list[int] = cfg["analysis_knn_ks"]
    downstream_knn_ks: list[int] = cfg["downstream_knn_ks"]
    retrieval_ks: list[int] = cfg["retrieval_ks"]
    fewshot_shots: list[int] = cfg["fewshot_shots"]

    final_summary_path = output_dir / "summary.json"
    final_npz_path = output_dir / "lodo_results.npz"
    final_report_path = output_dir / "report.txt"
    if not overwrite and (final_summary_path.exists() or final_npz_path.exists() or final_report_path.exists()):
        raise FileExistsError(f"LODO outputs already exist in '{output_dir}'. Pass --overwrite to replace.")

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_root = output_dir / "plots"
    plots_root.mkdir(parents=True, exist_ok=True)

    tmp_summary_path = output_dir / "summary.tmp.json"
    tmp_npz_path = output_dir / "lodo_results.tmp.npz"
    tmp_report_path = output_dir / "report.tmp.txt"
    for tmp_p in (tmp_summary_path, tmp_npz_path, tmp_report_path):
        if tmp_p.exists():
            tmp_p.unlink()

    print(
        f"Running {len(dataset_names)}-fold LODO ({dataset_names}) for '{model_name}' "
        f"[label_keys={label_key_summary}, reps={reps}, layer_range={layer_range}, "
        f"include_monotonic={include_monotonic}] -> '{output_dir}'"
    )

    npz_payload: dict[str, np.ndarray] = {}
    summary_results: dict[str, Any] = {}
    report_sections: list[str] = [
        f"LODO Layer Selection Report | model={model_name} | label_keys={label_key_summary} | "
        f"datasets={dataset_names} | layer_range={layer_range} | include_monotonic={include_monotonic}\n"
    ]

    try:
        analysis_npzs: dict[str, Any] = {}
        downstream_npzs: dict[str, Any] = {}
        try:
            for entry in paired:
                ds = entry["dataset_name"]
                analysis_npzs[ds] = np.load(entry["analysis_dir"] / "metrics.npz", allow_pickle=False)
                downstream_npzs[ds] = np.load(entry["downstream_dir"] / "metrics.npz", allow_pickle=False)

            prefix_needed = len(reps) > 1
            for rep in reps:
                rep_prefix = f"{rep}_" if prefix_needed else ""
                summary_results[rep] = {}

                for tok in TOKEN_TYPES:
                    summary_results[rep][tok] = {}
                    metric_keys: list[str] = []
                    metric_labels: list[str] = []
                    metric_is_adj: list[bool] = []
                    metric_values_by_ds: dict[str, list[np.ndarray]] = {}

                    for ds in dataset_names:
                        m_list = _extract_candidate_metrics(
                            analysis_npzs[ds],
                            rep=rep,
                            tok=tok,
                            analysis_knn_ks=analysis_knn_ks,
                            num_layers=num_layers,
                            include_monotonic=include_monotonic,
                        )
                        if not metric_keys:
                            metric_keys = [m[0] for m in m_list]
                            metric_labels = [m[1] for m in m_list]
                            metric_is_adj = [m[3] for m in m_list]
                        metric_values_by_ds[ds] = [m[2] for m in m_list]

                    for score_type in SCORE_TYPES:
                        task_keys: list[str] = []
                        task_labels: list[str] = []
                        task_scores_by_ds: dict[str, np.ndarray] = {}

                        for ds in dataset_names:
                            t_list = _extract_downstream_scores(
                                downstream_npzs[ds],
                                rep=rep,
                                tok=tok,
                                score_type=score_type,
                                downstream_knn_ks=downstream_knn_ks,
                                retrieval_ks=retrieval_ks,
                                fewshot_shots=fewshot_shots,
                                num_layers=num_layers,
                            )
                            if not task_keys:
                                task_keys = [t[0] for t in t_list]
                                task_labels = [t[1] for t in t_list]
                            task_scores_by_ds[ds] = np.stack([t[2] for t in t_list], axis=0)

                        res = run_lodo_slice(
                            dataset_names=dataset_names,
                            metric_keys=metric_keys,
                            metric_labels=metric_labels,
                            metric_is_adj=metric_is_adj,
                            metric_values_by_ds=metric_values_by_ds,
                            task_keys=task_keys,
                            task_labels=task_labels,
                            task_scores_by_ds=task_scores_by_ds,
                            num_layers=num_layers,
                            layer_range=layer_range,
                        )

                        _render_slice_plots(
                            plots_root=plots_root,
                            res=res,
                            rep_prefix=rep_prefix,
                            rep=rep,
                            tok=tok,
                            score_type=score_type,
                            model_name=model_name,
                            label_keys=label_keys,
                            layer_range=layer_range,
                        )
                        report_sections.append(
                            _format_report_section(res, rep=rep, tok=tok, score_type=score_type, layer_range=layer_range)
                        )

                        # Store compact NPZ & JSON entries
                        base_k = f"{rep}_{tok}_{score_type}"
                        npz_payload[f"{base_k}_metric_labels"] = np.array(metric_labels, dtype=np.str_)
                        npz_payload[f"{base_k}_task_labels"] = np.array(task_labels, dtype=np.str_)
                        for arr_name in (
                            "test_scores",
                            "test_ranks",
                            "gain_vs_last",
                            "gain_vs_train_oracle",
                            "gain_vs_test_oracle",
                            "top3_hit",
                            "auto_test_scores",
                            "auto_gain_vs_last",
                            "auto_gain_vs_train_oracle",
                            "auto_gain_vs_test_oracle",
                            "auto_top3_hit",
                            "train_oracle_gain_vs_last",
                            "train_oracle_gain_vs_test_oracle",
                            "train_oracle_top3_hit",
                        ):
                            npz_payload[f"{base_k}_avg_{arr_name}"] = res["avg"][arr_name]

                        for fold in res["folds"]:
                            fds = fold["test_dataset"]
                            for arr_name in (
                                "chosen_test_layers",
                                "test_oracle_best_layers",
                                "test_oracle_best_scores",
                                "test_scores",
                                "gain_vs_last",
                                "gain_vs_train_oracle",
                                "gain_vs_test_oracle",
                                "top3_hit",
                                "auto_test_scores",
                                "train_oracle_gain_vs_last",
                                "train_oracle_gain_vs_test_oracle",
                                "train_oracle_top3_hit",
                            ):
                                npz_payload[f"{base_k}_{fds}_{arr_name}"] = np.asarray(fold[arr_name])

                        summary_results[rep][tok][score_type] = {
                            "metric_keys": metric_keys,
                            "task_keys": task_keys,
                            "folds": {
                                fold["test_dataset"]: {
                                    "train_datasets": fold["train_datasets"],
                                    "train_oracle_layer": fold["train_oracle_layer"],
                                    "train_oracle_mean_gain_vs_last": float(fold["train_oracle_gain_vs_last"].mean()),
                                    "train_oracle_mean_top3_hit_rate": float(fold["train_oracle_top3_hit"].mean()),
                                    "best_metric_key": metric_keys[fold["best_metric_idx"]],
                                    "best_metric_train_mean_rank": float(
                                        fold["mean_train_metric_rank"][fold["best_metric_idx"]]
                                    ),
                                    "auto_chosen_layer": fold["auto_chosen_layer"],
                                    "chosen_test_layers": {
                                        metric_keys[i]: int(fold["chosen_test_layers"][i])
                                        for i in range(len(metric_keys))
                                    },
                                    "test_oracle_best_layers": {
                                        task_keys[j]: int(fold["test_oracle_best_layers"][j])
                                        for j in range(len(task_keys))
                                    },
                                    "test_oracle_best_scores": {
                                        task_keys[j]: float(fold["test_oracle_best_scores"][j])
                                        for j in range(len(task_keys))
                                    },
                                    "auto_test_scores": {
                                        task_keys[j]: float(fold["auto_test_scores"][j])
                                        for j in range(len(task_keys))
                                    },
                                    "mean_gain_vs_last": {
                                        metric_keys[i]: float(fold["gain_vs_last"][i].mean())
                                        for i in range(len(metric_keys))
                                    },
                                    "mean_top3_hit": {
                                        metric_keys[i]: float(fold["top3_hit"][i].mean())
                                        for i in range(len(metric_keys))
                                    },
                                }
                                for fold in res["folds"]
                            },
                            "avg": {
                                "best_metric_per_fold": res["avg"]["best_metric_per_fold"],
                                "overall_best_metric_key": metric_keys[res["avg"]["overall_best_metric_idx"]],
                                "mean_gain_vs_last": {
                                    metric_keys[i]: float(res["avg"]["gain_vs_last"][i].mean())
                                    for i in range(len(metric_keys))
                                },
                                "mean_gain_vs_train_oracle": {
                                    metric_keys[i]: float(res["avg"]["gain_vs_train_oracle"][i].mean())
                                    for i in range(len(metric_keys))
                                },
                                "mean_gain_vs_test_oracle": {
                                    metric_keys[i]: float(res["avg"]["gain_vs_test_oracle"][i].mean())
                                    for i in range(len(metric_keys))
                                },
                                "mean_top3_hit_rate": {
                                    metric_keys[i]: float(res["avg"]["top3_hit"][i].mean())
                                    for i in range(len(metric_keys))
                                },
                                "auto_mean_gain_vs_last": float(res["avg"]["auto_gain_vs_last"].mean()),
                                "auto_mean_gain_vs_train_oracle": float(res["avg"]["auto_gain_vs_train_oracle"].mean()),
                                "auto_mean_gain_vs_test_oracle": float(res["avg"]["auto_gain_vs_test_oracle"].mean()),
                                "auto_mean_top3_hit_rate": float(res["avg"]["auto_top3_hit"].mean()),
                                "train_oracle_mean_gain_vs_last": float(res["avg"]["train_oracle_gain_vs_last"].mean()),
                                "train_oracle_mean_gain_vs_test_oracle": float(
                                    res["avg"]["train_oracle_gain_vs_test_oracle"].mean()
                                ),
                                "train_oracle_mean_top3_hit_rate": float(res["avg"]["train_oracle_top3_hit"].mean()),
                            },
                        }
        finally:
            for npz_obj in analysis_npzs.values():
                npz_obj.close()
            for npz_obj in downstream_npzs.values():
                npz_obj.close()

        np.savez(tmp_npz_path, **npz_payload)
        tmp_report_path.write_text("\n".join(report_sections), encoding="utf-8")

        summary = {
            "analysis_dirs": [str(e["analysis_dir"]) for e in paired],
            "downstream_dirs": [str(e["downstream_dir"]) for e in paired],
            "output_dir": str(output_dir),
            "dataset_names": dataset_names,
            "model_name": model_name,
            "label_keys": label_keys,
            "num_layers": num_layers,
            "layer_range": layer_range,
            "include_monotonic": include_monotonic,
            "representations": reps,
            "token_types": list(TOKEN_TYPES),
            "score_types": list(SCORE_TYPES),
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "results": summary_results,
        }
        with tmp_summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")

        os.replace(tmp_npz_path, final_npz_path)
        os.replace(tmp_report_path, final_report_path)
        os.replace(tmp_summary_path, final_summary_path)
    except Exception as exc:
        print(f"Error running LODO validation: {exc}")
        traceback.print_exc()
        for tmp_p in (tmp_npz_path, tmp_report_path, tmp_summary_path):
            if tmp_p.exists():
                tmp_p.unlink()
        raise

    print(f"LODO validation complete. Saved report, summary, and heatmaps to '{output_dir}'.")
    return output_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Leave-One-Dataset-Out (LODO) validation of label-free layer selection "
            "across multiple datasets."
        )
    )
    parser.add_argument(
        "--analysis-dirs",
        nargs="+",
        type=Path,
        required=True,
        help="Run folders produced by src/analyze_layerwise.py (one per dataset).",
    )
    parser.add_argument(
        "--downstream-dirs",
        nargs="+",
        type=Path,
        required=True,
        help="Run folders produced by src/eval_downstream.py (one per dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output folder for LODO report.txt, summary.json, lodo_results.npz, and plots/.",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=REPRESENTATION_NAMES,
        default=["block"],
        help="Hook points to evaluate (default: block).",
    )
    parser.add_argument(
        "--layer-range",
        type=str,
        choices=LAYER_RANGES,
        default="second_half",
        help="Candidate layer window for selection & ranking (default: second_half).",
    )
    parser.add_argument(
        "--include-monotonic",
        action="store_true",
        help="Include monotonic final-layer metrics (Norm Mean, CKA Final, Mutual k-NN Final).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing LODO outputs if present.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_lodo(
        analysis_dirs=args.analysis_dirs,
        downstream_dirs=args.downstream_dirs,
        output_dir=args.output_dir,
        representations=args.representations,
        layer_range=args.layer_range,
        include_monotonic=args.include_monotonic,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
