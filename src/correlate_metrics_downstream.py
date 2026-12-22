#!/usr/bin/env python3
"""Compute Spearman correlations and Gain-over-Last-Layer between label-free metrics and downstream scores."""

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
from scipy.stats import spearmanr

REPRESENTATION_NAMES: tuple[str, str, str] = ("attn", "ffn", "block")
TOKEN_TYPES: tuple[str, str] = ("cls", "patch_mean")
SCORE_TYPES: tuple[str, str, str, str, str] = ("accuracy", "balanced_accuracy", "weighted_f1", "tail_f1", "retrieval")

SCORE_TYPE_LABELS: dict[str, str] = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "weighted_f1": "Weighted F1",
    "tail_f1": "Tail-Class F1",
    "retrieval": "k-NN Retrieval (Precision@k / Recall@k)",
}
TOKEN_LABELS: dict[str, str] = {
    "cls": "CLS",
    "patch_mean": "Mean Patch",
}


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file and validate it exists."""
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file '{path}' does not exist.")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_label_free_metrics(
    analysis_npz: Any,
    rep: str,
    tok: str,
    analysis_knn_ks: list[int],
    num_layers: int,
) -> list[tuple[str, str, np.ndarray, bool]]:
    """Extract the 13 requested label-free metric series for one (rep, token) pair."""
    norm_tok = "cls" if tok == "cls" else "patch"
    specs: list[tuple[str, str, str, bool]] = [
        ("norm_mean", "Norm Mean", f"{rep}_norm_{norm_tok}_mean", False),
        ("spectral_entropy", "Spectral Entropy", f"{rep}_{tok}_spectral_entropy", False),
        ("effective_rank", "Effective Rank", f"{rep}_{tok}_effective_rank", False),
        ("powerlaw_alpha", "Power-Law α", f"{rep}_{tok}_powerlaw_alpha", False),
        ("participation_ratio", "Participation Ratio", f"{rep}_{tok}_participation_ratio", False),
        ("intrinsic_dim", "TwoNN ID", f"{rep}_{tok}_intrinsic_dim", False),
        ("anisotropy", "Anisotropy", f"{rep}_{tok}_anisotropy", False),
        ("cka_adjacent", "Linear CKA (Adj)", f"{rep}_{tok}_cka_adjacent", True),
        ("cka_to_final", "Linear CKA (Final)", f"{rep}_{tok}_cka_to_final", False),
    ]
    for k in analysis_knn_ks:
        specs.append((f"knn{k}_adjacent", f"Mutual {k}-NN (Adj)", f"{rep}_{tok}_knn{k}_adjacent", True))
        specs.append((f"knn{k}_to_final", f"Mutual {k}-NN (Final)", f"{rep}_{tok}_knn{k}_to_final", False))

    extracted: list[tuple[str, str, np.ndarray, bool]] = []
    for metric_key, label, npz_key, is_adjacent in specs:
        if npz_key not in analysis_npz.files:
            raise KeyError(f"Missing expected label-free metric '{npz_key}' in analysis metrics.npz.")
        vals = np.asarray(analysis_npz[npz_key], dtype=np.float64)
        expected_len = num_layers - 1 if is_adjacent else num_layers
        if vals.shape != (expected_len,):
            raise ValueError(
                f"Metric '{npz_key}' has shape {vals.shape}, expected ({expected_len},)."
            )
        extracted.append((metric_key, label, vals, is_adjacent))
    return extracted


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
    """Extract downstream score curves across layers for one (rep, token, score_type)."""
    specs: list[tuple[str, str, str]] = []
    if score_type in ("accuracy", "balanced_accuracy", "weighted_f1", "tail_f1"):
        for k in downstream_knn_ks:
            specs.append((f"knn_{k}", f"Weighted {k}-NN", f"{rep}_{tok}_knn_{k}_{score_type}"))
        specs.append(("linear", "Linear Probe", f"{rep}_{tok}_linear_{score_type}"))
        for shot in fewshot_shots:
            specs.append((f"fewshot_{shot}", f"{shot}-Shot", f"{rep}_{tok}_fewshot_{shot}_{score_type}_mean"))
    elif score_type == "retrieval":
        for k in retrieval_ks:
            specs.append((f"ret_p_{k}", f"Precision@{k}", f"{rep}_{tok}_ret_p_{k}"))
        for k in retrieval_ks:
            specs.append((f"ret_r_{k}", f"Recall@{k}", f"{rep}_{tok}_ret_r_{k}"))
    else:
        raise ValueError(f"Unsupported score_type '{score_type}'.")

    extracted: list[tuple[str, str, np.ndarray]] = []
    for task_key, label, npz_key in specs:
        if npz_key not in downstream_npz.files:
            raise KeyError(f"Missing expected downstream array '{npz_key}' in downstream metrics.npz.")
        vals = np.asarray(downstream_npz[npz_key], dtype=np.float64)
        if vals.shape != (num_layers,):
            raise ValueError(
                f"Downstream array '{npz_key}' has shape {vals.shape}, expected ({num_layers},)."
            )
        extracted.append((task_key, label, vals))
    return extracted


def compute_spearman_matrix(
    metrics_list: list[tuple[str, str, np.ndarray, bool]],
    tasks_list: list[tuple[str, str, np.ndarray]],
    num_layers: int,
    second_half: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Spearman rho and p-values of shape (num_metrics, num_tasks) for full or second-half layers."""
    if num_layers < 4:
        raise ValueError(f"Expected num_layers >= 4 for full/second-half correlation, got {num_layers}.")

    half_start = num_layers // 2
    n_metrics = len(metrics_list)
    n_tasks = len(tasks_list)
    # rho_mat shape: (M, T), pval_mat shape: (M, T)
    rho_mat = np.empty((n_metrics, n_tasks), dtype=np.float64)
    pval_mat = np.empty((n_metrics, n_tasks), dtype=np.float64)

    for m_idx, (_m_key, _m_lbl, m_vals, is_adjacent) in enumerate(metrics_list):
        if not second_half:
            if is_adjacent:
                m_slice = m_vals
                y_start = 1
            else:
                m_slice = m_vals
                y_start = 0
        else:
            if is_adjacent:
                m_slice = m_vals[half_start - 1 : num_layers - 1]
                y_start = half_start
            else:
                m_slice = m_vals[half_start:num_layers]
                y_start = half_start

        for t_idx, (_t_key, _t_lbl, y_vals) in enumerate(tasks_list):
            y_slice = y_vals[y_start:num_layers]
            if len(m_slice) != len(y_slice):
                raise RuntimeError(
                    f"Aligned slice length mismatch: metric len={len(m_slice)}, task len={len(y_slice)}."
                )
            if np.ptp(m_slice) == 0.0 or np.ptp(y_slice) == 0.0:
                rho_mat[m_idx, t_idx] = np.nan
                pval_mat[m_idx, t_idx] = np.nan
            else:
                res = spearmanr(m_slice, y_slice)
                rho_mat[m_idx, t_idx] = float(res.statistic)
                pval_mat[m_idx, t_idx] = float(res.pvalue)

    return rho_mat, pval_mat


def compute_gain_over_last(tasks_list: list[tuple[str, str, np.ndarray]]) -> np.ndarray:
    """Compute score(l) - score(L) for each task across all layers; returns shape (T, L)."""
    # scores shape: (T, L)
    scores = np.stack([vals for _key, _lbl, vals in tasks_list], axis=0)
    return scores - scores[:, -1:]


def _sig_stars(pval: float) -> str:
    """Return significance stars for p-value annotation."""
    if np.isnan(pval):
        return ""
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return ""


def _plot_spearman_heatmap(
    out_path: Path,
    rho_mat: np.ndarray,
    pval_mat: np.ndarray,
    metric_labels: list[str],
    task_labels: list[str],
    title: str,
) -> None:
    """Plot annotated metrics x tasks Spearman correlation heatmap."""
    # rho_mat shape: (M, T)
    n_metrics, n_tasks = rho_mat.shape
    fig_w = max(7.2, 1.05 * n_tasks + 2.8)
    fig_h = max(6.0, 0.48 * n_metrics + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="#dddddd")
    im = ax.imshow(rho_mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(n_tasks))
    ax.set_xticklabels(task_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(np.arange(n_metrics))
    ax.set_yticklabels(metric_labels, fontsize=9)

    for i in range(n_metrics):
        for j in range(n_tasks):
            rho = float(rho_mat[i, j])
            pval = float(pval_mat[i, j])
            if np.isnan(rho):
                text = "NaN"
                txt_color = "#333333"
            else:
                text = f"{rho:+.2f}{_sig_stars(pval)}"
                txt_color = "white" if abs(rho) > 0.58 else "#111111"
            ax.text(j, i, text, ha="center", va="center", color=txt_color, fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="Spearman ρ")
    ax.set_title(title, fontsize=11.5, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_gain_over_last(
    out_path: Path,
    gain_mat: np.ndarray,
    task_labels: list[str],
    layers: np.ndarray,
    title: str,
    ylabel: str,
) -> None:
    """Plot Gain over Last Layer across layers for each task."""
    # gain_mat shape: (T, len(layers))
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cmap = plt.get_cmap("tab10")
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1, label="Last Layer Baseline (0.0)")

    for idx, label in enumerate(task_labels):
        color = cmap(idx % 10)
        vals = gain_mat[idx]
        ax.plot(layers, vals, marker="o", markersize=3.8, linewidth=1.6, color=color, label=label)
        best_pos = int(np.argmax(vals))
        ax.scatter([layers[best_pos]], [vals[best_pos]], marker="*", s=95, color=color, zorder=5)

    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_xticks(layers if len(layers) <= 16 else layers[::2])
    ax.grid(alpha=0.25)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def correlate_runs(
    analysis_dir: Path,
    downstream_dir: Path,
    output_dir: Path,
    run_name: str | None = None,
    representations: list[str] | None = None,
    overwrite: bool = False,
) -> Path:
    """Compute Spearman correlations and Gain-over-Last-Layer across full and second-half layers."""
    if not analysis_dir.is_dir():
        raise FileNotFoundError(f"Analysis directory '{analysis_dir}' does not exist.")
    if not downstream_dir.is_dir():
        raise FileNotFoundError(f"Downstream directory '{downstream_dir}' does not exist.")

    reps = ["block"] if representations is None else list(dict.fromkeys(representations))
    for rep in reps:
        if rep not in REPRESENTATION_NAMES:
            raise ValueError(f"Unsupported representation '{rep}'. Expected one of {REPRESENTATION_NAMES}.")

    analysis_summary = _load_json(analysis_dir / "summary.json")
    downstream_summary = _load_json(downstream_dir / "summary.json")

    dataset_name = str(analysis_summary["dataset_name"])
    model_name = str(analysis_summary["model_name"])
    if str(downstream_summary["dataset_name"]) != dataset_name:
        raise ValueError(
            f"Dataset mismatch: analysis='{dataset_name}' vs downstream='{downstream_summary['dataset_name']}'."
        )
    if str(downstream_summary["model_name"]) != model_name:
        raise ValueError(
            f"Model mismatch: analysis='{model_name}' vs downstream='{downstream_summary['model_name']}'."
        )

    analysis_reps = set(str(r) for r in analysis_summary["representations"])
    downstream_reps = set(str(r) for r in downstream_summary["representations"])
    for rep in reps:
        if rep not in analysis_reps:
            raise KeyError(f"Representation '{rep}' not found in analysis summary.")
        if rep not in downstream_reps:
            raise KeyError(f"Representation '{rep}' not found in downstream summary.")

    analysis_toks = set(str(t) for t in analysis_summary["token_types"])
    downstream_toks = set(str(t) for t in downstream_summary["image_representations"])
    for tok in TOKEN_TYPES:
        if tok not in analysis_toks:
            raise KeyError(f"Token type '{tok}' not found in analysis summary.")
        if tok not in downstream_toks:
            raise KeyError(f"Image representation '{tok}' not found in downstream summary.")

    num_layers = int(analysis_summary["num_layers"])
    half_start = num_layers // 2
    full_layers = np.arange(1, num_layers + 1)

    analysis_knn_ks = [int(k) for k in analysis_summary["knn_ks"]]
    downstream_knn_ks = [int(k) for k in downstream_summary["knn_ks"]]
    retrieval_ks = [int(k) for k in downstream_summary["retrieval_ks"]]
    fewshot_shots = [int(s) for s in downstream_summary["fewshot_config"]["shots"]]
    label_key = str(downstream_summary["label_key"])

    ds_prefix = f"{dataset_name}_{model_name}_downstream"
    if downstream_dir.name.startswith(f"{ds_prefix}_"):
        extra_suffix = downstream_dir.name[len(ds_prefix) + 1 :]
        default_suffix = f"correlation_{extra_suffix}"
    else:
        default_suffix = "correlation"
    resolved_run_name = run_name if run_name is not None else f"{dataset_name}_{model_name}_{default_suffix}"
    run_dir = output_dir / resolved_run_name
    plots_dir = run_dir / "plots"
    final_npz_path = run_dir / "correlations.npz"
    final_summary_path = run_dir / "summary.json"

    if not overwrite and (final_npz_path.exists() or final_summary_path.exists()):
        raise FileExistsError(f"Output already exists in '{run_dir}'. Pass --overwrite to replace.")

    analysis_npz_path = analysis_dir / "metrics.npz"
    downstream_npz_path = downstream_dir / "metrics.npz"
    if not analysis_npz_path.is_file():
        raise FileNotFoundError(f"Missing '{analysis_npz_path}'.")
    if not downstream_npz_path.is_file():
        raise FileNotFoundError(f"Missing '{downstream_npz_path}'.")

    run_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz_path = run_dir / "correlations.tmp.npz"
    tmp_summary_path = run_dir / "summary.tmp.json"
    for tmp_path in (tmp_npz_path, tmp_summary_path):
        if tmp_path.exists():
            tmp_path.unlink()

    print(
        f"Correlating '{dataset_name}' ({model_name}, label_key={label_key}, L={num_layers}, "
        f"second_half=L{half_start + 1}..L{num_layers}, reps={reps}) -> '{run_dir}'"
    )

    npz_payload: dict[str, np.ndarray] = {}
    summary_results: dict[str, Any] = {}

    try:
        with (
            np.load(analysis_npz_path, allow_pickle=False) as analysis_npz,
            np.load(downstream_npz_path, allow_pickle=False) as downstream_npz,
        ):
            prefix_needed = len(reps) > 1
            for rep in reps:
                rep_prefix = f"{rep}_" if prefix_needed else ""
                summary_results[rep] = {}

                for tok in TOKEN_TYPES:
                    metrics_list = _extract_label_free_metrics(
                        analysis_npz=analysis_npz,
                        rep=rep,
                        tok=tok,
                        analysis_knn_ks=analysis_knn_ks,
                        num_layers=num_layers,
                    )
                    metric_keys = [m[0] for m in metrics_list]
                    metric_labels = [m[1] for m in metrics_list]
                    npz_payload[f"{rep}_{tok}_metric_labels"] = np.array(metric_labels, dtype=np.str_)

                    summary_results[rep][tok] = {}
                    for score_type in SCORE_TYPES:
                        tasks_list = _extract_downstream_scores(
                            downstream_npz=downstream_npz,
                            rep=rep,
                            tok=tok,
                            score_type=score_type,
                            downstream_knn_ks=downstream_knn_ks,
                            retrieval_ks=retrieval_ks,
                            fewshot_shots=fewshot_shots,
                            num_layers=num_layers,
                        )
                        task_keys = [t[0] for t in tasks_list]
                        task_labels = [t[1] for t in tasks_list]
                        npz_payload[f"{rep}_{tok}_{score_type}_task_labels"] = np.array(task_labels, dtype=np.str_)

                        rho_full, pval_full = compute_spearman_matrix(
                            metrics_list, tasks_list, num_layers=num_layers, second_half=False
                        )
                        rho_half, pval_half = compute_spearman_matrix(
                            metrics_list, tasks_list, num_layers=num_layers, second_half=True
                        )
                        gain_full = compute_gain_over_last(tasks_list)
                        gain_half = gain_full[:, half_start:]

                        npz_payload[f"{rep}_{tok}_{score_type}_rho_full"] = rho_full
                        npz_payload[f"{rep}_{tok}_{score_type}_pval_full"] = pval_full
                        npz_payload[f"{rep}_{tok}_{score_type}_rho_second_half"] = rho_half
                        npz_payload[f"{rep}_{tok}_{score_type}_pval_second_half"] = pval_half
                        npz_payload[f"{rep}_{tok}_{score_type}_gain_full"] = gain_full
                        npz_payload[f"{rep}_{tok}_{score_type}_gain_second_half"] = gain_half

                        title_base = f"{dataset_name} ({model_name}, {label_key}, {rep}, {TOKEN_LABELS[tok]})"
                        score_title = SCORE_TYPE_LABELS[score_type]

                        _plot_spearman_heatmap(
                            plots_dir / f"{rep_prefix}01_spearman_{score_type}_{tok}_full.png",
                            rho_full,
                            pval_full,
                            metric_labels,
                            task_labels,
                            title=f"{title_base}\nSpearman ρ vs {score_title} (Layers 1–{num_layers})",
                        )
                        _plot_gain_over_last(
                            plots_dir / f"{rep_prefix}02_gain_{score_type}_{tok}_full.png",
                            gain_full,
                            task_labels,
                            full_layers,
                            title=f"{title_base}\nGain Over Last Layer (L{num_layers}) — {score_title} (Layers 1–{num_layers})",
                            ylabel=f"Gain vs L{num_layers} ({score_title})",
                        )
                        _plot_spearman_heatmap(
                            plots_dir / f"{rep_prefix}03_spearman_{score_type}_{tok}_second_half.png",
                            rho_half,
                            pval_half,
                            metric_labels,
                            task_labels,
                            title=f"{title_base}\nSpearman ρ vs {score_title} (Layers {half_start + 1}–{num_layers})",
                        )

                        summary_results[rep][tok][score_type] = {
                            "metric_keys": metric_keys,
                            "task_keys": task_keys,
                            "mean_rho_across_tasks_full": {
                                metric_keys[i]: (
                                    None if np.all(np.isnan(rho_full[i])) else float(np.nanmean(rho_full[i]))
                                )
                                for i in range(len(metric_keys))
                            },
                            "mean_rho_across_tasks_second_half": {
                                metric_keys[i]: (
                                    None if np.all(np.isnan(rho_half[i])) else float(np.nanmean(rho_half[i]))
                                )
                                for i in range(len(metric_keys))
                            },
                            "peak_gain_over_last_full": {
                                task_keys[j]: {
                                    "best_layer": int(np.argmax(gain_full[j])) + 1,
                                    "gain": float(np.max(gain_full[j])),
                                }
                                for j in range(len(task_keys))
                            },
                            "peak_gain_over_last_second_half": {
                                task_keys[j]: {
                                    "best_layer": int(half_start + np.argmax(gain_half[j]) + 1),
                                    "gain": float(np.max(gain_half[j])),
                                }
                                for j in range(len(task_keys))
                            },
                        }

        np.savez(tmp_npz_path, **npz_payload)
        summary = {
            "run_name": resolved_run_name,
            "analysis_dir": str(analysis_dir),
            "downstream_dir": str(downstream_dir),
            "output_dir": str(run_dir),
            "dataset_name": dataset_name,
            "model_name": model_name,
            "label_key": label_key,
            "num_layers": num_layers,
            "second_half_start_layer": half_start + 1,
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
        os.replace(tmp_summary_path, final_summary_path)
    except Exception as exc:
        print(f"Error correlating runs '{analysis_dir}' and '{downstream_dir}': {exc}")
        traceback.print_exc()
        for tmp_path in (tmp_npz_path, tmp_summary_path):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    print(f"Correlation analysis complete. Saved outputs and plots to '{run_dir}'.")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute Spearman correlations and Gain-over-Last-Layer between label-free layer metrics "
            "and downstream task performance (both full depth and second half of layers)."
        )
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        required=True,
        help="Run folder produced by src/analyze_layerwise.py (contains metrics.npz & summary.json).",
    )
    parser.add_argument(
        "--downstream-dir",
        type=Path,
        required=True,
        help="Run folder produced by src/eval_downstream.py (contains metrics.npz & summary.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root output directory; results are saved to <output-dir>/<run-name>/.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional subfolder name under --output-dir (default: <dataset>_<model>_correlation).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=REPRESENTATION_NAMES,
        default=["block"],
        help="Hook points to correlate (default: block).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing correlation outputs if present.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    correlate_runs(
        analysis_dir=args.analysis_dir,
        downstream_dir=args.downstream_dir,
        output_dir=args.output_dir,
        run_name=args.run_name,
        representations=args.representations,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
