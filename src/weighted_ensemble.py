import csv
import json
import os
from typing import Dict, List

import numpy as np

from compare_logistic_gradient_boosting import GradientBoostedTrees, RegressionTree, average_precision
from ensemble_sequence_models import (
    build_sequence_with_indices,
    load_base_clip_data,
    project_sequence_probs_to_reference,
    svg_start,
    write_svg,
)
from train_sound_state_env_classifier import (
    apply_standardizer,
    balance_training_data,
    best_f1_threshold,
    classification_metrics,
    fit_category_maps,
    fit_diag_gmm,
    fit_embedding_projection,
    fit_standardizer,
    fit_weighted_logistic,
    gmm_posteriors,
    one_hot_categories,
    predict_logistic_proba,
    stratified_split,
)


OUTDIR = "weighted_ensemble_results"
REFERENCE_LENGTH = 50
SOURCE_LENGTHS = [50, 75]
SEEDS = [0, 1, 2, 3, 4, 42]
PCA_DIM = 32
K = 10
PRESENCE_TARGET = 1200
ENSEMBLE_TRAIN_TARGET = 1200
GRID_STEP = 0.05

COMPONENT_ORDER = [
    "seq50_logistic",
    "seq50_gradient_boosting",
    "seq50_random_forest",
    "seq75_logistic",
]

WEIGHTS = {
    "seq50_logistic": 0.40,
    "seq50_gradient_boosting": 0.30,
    "seq50_random_forest": 0.20,
    "seq75_logistic": 0.10,
}

ABLATION_WEIGHTS = {
    "weighted_current": {
        "seq50_logistic": 0.40,
        "seq50_gradient_boosting": 0.30,
        "seq50_random_forest": 0.20,
        "seq75_logistic": 0.10,
    },
    "weighted_tiny75": {
        "seq50_logistic": 0.425,
        "seq50_gradient_boosting": 0.325,
        "seq50_random_forest": 0.20,
        "seq75_logistic": 0.05,
    },
    "weighted_no75": {
        "seq50_logistic": 0.45,
        "seq50_gradient_boosting": 0.35,
        "seq50_random_forest": 0.20,
        "seq75_logistic": 0.0,
    },
}


class RandomForestClassifier:
    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 4,
        min_leaf: int = 20,
        feature_subsample: float = 0.65,
        sample_fraction: float = 0.85,
        random_state: int = 0,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.feature_subsample = feature_subsample
        self.sample_fraction = sample_fraction
        self.random_state = random_state
        self.trees: List[RegressionTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        n = X.shape[0]
        sample_size = max(2 * self.min_leaf, int(round(n * self.sample_fraction)))
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=sample_size, replace=True)
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_leaf=self.min_leaf,
                feature_subsample=self.feature_subsample,
                random_state=int(rng.integers(0, 2**31 - 1)),
            ).fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.column_stack([tree.predict(X) for tree in self.trees])
        return np.clip(preds.mean(axis=1), 0.0, 1.0)


def train_predict_model(data: Dict, train_idx: np.ndarray, seed: int, model_type: str) -> np.ndarray:
    y = data["y"]
    embedding_components, _, _, _ = fit_embedding_projection(data["embeddings"], train_idx, PCA_DIM)
    gmm = fit_diag_gmm(embedding_components[train_idx], k=K, seed=seed)
    state_prob = gmm_posteriors(embedding_components, gmm)
    _, env_med, env_mu, env_sd = fit_standardizer(data["env_numeric"][train_idx])
    env_all_z = apply_standardizer(data["env_numeric"], env_med, env_mu, env_sd)
    cat_maps = fit_category_maps([data["env_cats"][i] for i in train_idx])
    env_cat_all = one_hot_categories(data["env_cats"], cat_maps)
    X_all = np.column_stack([state_prob, embedding_components, env_all_z, env_cat_all])
    _, clf_med, clf_mu, clf_sd = fit_standardizer(X_all[train_idx])
    X_all = apply_standardizer(X_all, clf_med, clf_mu, clf_sd)
    X_train, y_train, _ = balance_training_data(
        X_all[train_idx],
        y[train_idx],
        "balanced_presence_target",
        seed,
        PRESENCE_TARGET,
    )

    if model_type == "logistic":
        model = fit_weighted_logistic(X_train, y_train, seed=seed)
        return predict_logistic_proba(X_all, model)

    if model_type == "gradient_boosting":
        model = GradientBoostedTrees(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            min_leaf=25,
            feature_subsample=0.75,
            random_state=seed,
        ).fit(X_train, y_train)
        return model.predict_proba(X_all)

    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=80,
            max_depth=4,
            min_leaf=20,
            feature_subsample=0.65,
            sample_fraction=0.85,
            random_state=seed,
        ).fit(X_train, y_train)
        return model.predict_proba(X_all)

    raise ValueError(f"Unknown model_type: {model_type}")


def summarize(records: List[Dict]) -> Dict:
    metric_keys = ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "f1", "accuracy", "specificity"]
    out = {}
    for model in sorted({r["model"] for r in records}):
        rows = [r for r in records if r["model"] == model]
        out[model] = {}
        for key in metric_keys:
            vals = np.asarray([r[key] for r in rows], dtype=np.float64)
            out[model][key] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
    return out


def weighted_average(component_probs: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    probs = np.zeros(next(iter(component_probs.values())).shape[0], dtype=np.float64)
    for name, weight in weights.items():
        probs += float(weight) * component_probs[name]
    return probs


def make_weight_grid(step: float = GRID_STEP) -> List[Dict[str, float]]:
    scale = int(round(1.0 / step))
    weights = []
    for a in range(scale + 1):
        for b in range(scale + 1 - a):
            for c in range(scale + 1 - a - b):
                d = scale - a - b - c
                weights.append({
                    "seq50_logistic": a / scale,
                    "seq50_gradient_boosting": b / scale,
                    "seq50_random_forest": c / scale,
                    "seq75_logistic": d / scale,
                })
    return weights


def summarize_grid(grid_records: List[Dict], grid_weights: List[Dict[str, float]]) -> List[Dict]:
    metric_keys = ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "f1", "accuracy", "specificity"]
    by_model: Dict[str, List[Dict]] = {}
    for record in grid_records:
        by_model.setdefault(record["model"], []).append(record)

    rows = []
    for i, weights in enumerate(grid_weights):
        model = f"grid_{i:04d}"
        records = by_model[model]
        row = {
            "model": model,
            **{f"w_{name}": weights[name] for name in COMPONENT_ORDER},
        }
        for key in metric_keys:
            vals = np.asarray([r[key] for r in records], dtype=np.float64)
            row[f"{key}_mean"] = float(vals.mean())
            row[f"{key}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        row["precision_recall_gap_mean"] = abs(row["precision_mean"] - row["recall_mean"])
        row["weighted_selection_score"] = (
            row["f1_mean"]
            + 0.20 * row["pr_auc_mean"]
            - 0.05 * row["precision_recall_gap_mean"]
        )
        rows.append(row)
    return rows


def write_csv(path: str, records: List[Dict]) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def balance_index(y: np.ndarray, idx: np.ndarray, target: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    present = idx[y[idx] == 1]
    absent = idx[y[idx] == 0]
    if present.size == 0 or absent.size == 0:
        raise ValueError("Cannot balance index without both classes present.")
    present_sample = rng.choice(present, size=target, replace=present.size < target)
    absent_sample = rng.choice(absent, size=target, replace=absent.size < target)
    balanced = np.concatenate([present_sample, absent_sample])
    rng.shuffle(balanced)
    return balanced.astype(np.int64, copy=False)


def evaluate_probs_with_threshold_index(
    name: str,
    seed: int,
    y: np.ndarray,
    train_idx: np.ndarray,
    threshold_idx: np.ndarray,
    eval_idx: np.ndarray,
    probs: np.ndarray,
) -> Dict:
    threshold, threshold_train_f1 = best_f1_threshold(y[threshold_idx], probs[threshold_idx])
    metrics = classification_metrics(y[eval_idx], probs[eval_idx], threshold)
    record = {
        "model": name,
        "seed": int(seed),
        "threshold": float(threshold),
        "threshold_train_f1": float(threshold_train_f1),
        "n_train_original": int(train_idx.size),
        "n_train_original_present": int(y[train_idx].sum()),
        "n_threshold_train": int(threshold_idx.size),
        "n_threshold_train_present": int(y[threshold_idx].sum()),
        "n_eval": int(eval_idx.size),
        "n_eval_present": int(y[eval_idx].sum()),
        "pr_auc": average_precision(y[eval_idx], probs[eval_idx]),
        **metrics,
        **{f"cm_{k}": int(v) for k, v in metrics["confusion_matrix"].items()},
    }
    record.pop("confusion_matrix")
    return record


def plot_weighted_comparison(summary: Dict, outpath: str) -> None:
    models = [
        "seq50_logistic",
        "seq50_gradient_boosting",
        "seq50_random_forest",
        "seq75_logistic",
        "weighted_current",
        "grid_selected_balanced_train",
    ]
    colors = {
        "seq50_logistic": "#4c78a8",
        "seq50_gradient_boosting": "#e45756",
        "seq50_random_forest": "#b279a2",
        "seq75_logistic": "#f58518",
        "weighted_current": "#54a24b",
        "grid_selected_balanced_train": "#72b7b2",
    }
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("balanced_accuracy", "Bal. Acc."),
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
    ]
    width, height = 1120, 690
    x0, y0, plot_w, plot_h = 75, 90, 940, 390
    group_w = plot_w / len(metrics)
    bar_w = 18
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Weighted Ensemble with Random Forest</text>')
    body.append('<text class="small" x="28" y="60">Mean test metrics across repeated seeds on 50-clip reference blocks.</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="38" y="{y + 4:.1f}">{tick:.1f}</text>')
    for j, (key, label) in enumerate(metrics):
        gx = x0 + j * group_w + 12
        for i, model in enumerate(models):
            value = summary[model][key]["mean"]
            h = max(0, min(1, value)) * plot_h
            x = gx + i * (bar_w + 4)
            y = y0 + plot_h - h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[model]}"/>')
        body.append(f'<text class="small" x="{gx + 12:.1f}" y="{y0 + plot_h + 24}">{label}</text>')
    for i, model in enumerate(models):
        x = 710 + (i % 2) * 205
        y = 24 + (i // 2) * 21
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors[model]}"/><text class="small" x="{x + 22}" y="{y + 12}">{model}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_ablation_comparison(summary: Dict, outpath: str) -> None:
    models = [
        "seq50_logistic",
        "seq50_gradient_boosting",
        "seq50_random_forest",
        "weighted_current",
        "weighted_tiny75",
        "weighted_no75",
    ]
    colors = {
        "seq50_logistic": "#4c78a8",
        "seq50_gradient_boosting": "#e45756",
        "seq50_random_forest": "#b279a2",
        "weighted_current": "#54a24b",
        "weighted_tiny75": "#72b7b2",
        "weighted_no75": "#f58518",
    }
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("balanced_accuracy", "Bal. Acc."),
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
    ]
    width, height = 1200, 710
    x0, y0, plot_w, plot_h = 75, 96, 970, 390
    group_w = plot_w / len(metrics)
    bar_w = 18
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">75-Clip Weight Ablation</text>')
    body.append('<text class="small" x="28" y="61">Named ensemble variants, evaluated on identical repeated-seed 50-clip reference splits.</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="38" y="{y + 4:.1f}">{tick:.1f}</text>')
    for j, (key, label) in enumerate(metrics):
        gx = x0 + j * group_w + 10
        for i, model in enumerate(models):
            value = summary[model][key]["mean"]
            h = max(0, min(1, value)) * plot_h
            x = gx + i * (bar_w + 3)
            y = y0 + plot_h - h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[model]}"/>')
        body.append(f'<text class="small" x="{gx + 12:.1f}" y="{y0 + plot_h + 24}">{label}</text>')
    for i, model in enumerate(models):
        x = 690 + (i % 2) * 235
        y = 24 + (i // 2) * 21
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors[model]}"/><text class="small" x="{x + 22}" y="{y + 12}">{model}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_grid_top(grid_summary: List[Dict], outpath: str) -> None:
    top = sorted(grid_summary, key=lambda r: r["weighted_selection_score"], reverse=True)[:12]
    width, height = 1180, 760
    x0, y0, plot_w, row_h = 385, 100, 690, 41
    colors = {
        "w_seq50_logistic": "#4c78a8",
        "w_seq50_gradient_boosting": "#e45756",
        "w_seq50_random_forest": "#b279a2",
        "w_seq75_logistic": "#f58518",
    }
    labels = {
        "w_seq50_logistic": "50 logistic",
        "w_seq50_gradient_boosting": "50 boosting",
        "w_seq50_random_forest": "50 random forest",
        "w_seq75_logistic": "75 logistic",
    }
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Top Weight-Grid Ensembles</text>')
    body.append(f'<text class="small" x="28" y="61">Grid step {GRID_STEP:.2f}; ranked by F1 + 0.20*PR-AUC - 0.05*|precision-recall gap|.</text>')
    body.append('<text class="small" x="32" y="92">Rank / Metrics</text>')
    body.append('<text class="small" x="385" y="92">Weight composition</text>')
    for i, row in enumerate(top):
        y = y0 + i * row_h
        body.append(f'<text class="label" x="32" y="{y + 15}">#{i + 1} {row["model"]}</text>')
        body.append(
            f'<text class="small" x="32" y="{y + 31}">'
            f'F1 {row["f1_mean"]:.3f} | P {row["precision_mean"]:.3f} | R {row["recall_mean"]:.3f} | PR-AUC {row["pr_auc_mean"]:.3f}'
            '</text>'
        )
        x = x0
        for key in ["w_seq50_logistic", "w_seq50_gradient_boosting", "w_seq50_random_forest", "w_seq75_logistic"]:
            w = row[key]
            seg_w = w * plot_w
            if seg_w > 0:
                body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{seg_w:.1f}" height="25" fill="{colors[key]}"/>')
            if seg_w >= 42:
                body.append(f'<text class="small" x="{x + 6:.1f}" y="{y + 17:.1f}" fill="#ffffff">{w:.2f}</text>')
            x += seg_w
        body.append(f'<rect x="{x0}" y="{y:.1f}" width="{plot_w}" height="25" fill="none" stroke="#d5dbdb"/>')
    legend_y = y0 + len(top) * row_h + 28
    for i, key in enumerate(["w_seq50_logistic", "w_seq50_gradient_boosting", "w_seq50_random_forest", "w_seq75_logistic"]):
        x = 390 + i * 185
        body.append(f'<rect x="{x}" y="{legend_y}" width="14" height="14" fill="{colors[key]}"/><text class="small" x="{x + 22}" y="{legend_y + 12}">{labels[key]}</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_grid_75_weight(grid_summary: List[Dict], outpath: str) -> None:
    buckets: Dict[float, List[Dict]] = {}
    for row in grid_summary:
        buckets.setdefault(row["w_seq75_logistic"], []).append(row)
    rows = []
    for weight, bucket in sorted(buckets.items()):
        best_f1 = max(r["f1_mean"] for r in bucket)
        best_pr_auc = max(r["pr_auc_mean"] for r in bucket)
        top10_f1 = float(np.mean([r["f1_mean"] for r in sorted(bucket, key=lambda r: r["f1_mean"], reverse=True)[:10]]))
        rows.append((weight, best_f1, best_pr_auc, top10_f1))

    width, height = 900, 650
    x0, y0, plot_w, plot_h = 85, 85, 680, 420
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Grid Search: Does 75-Clip Weight Help?</text>')
    body.append('<text class="small" x="28" y="61">Each point aggregates all grid candidates with the same 75-clip logistic weight.</text>')
    for tick in np.linspace(0, 1, 6):
        x = x0 + tick * plot_w
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + plot_h}"/>')
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="{x - 8:.1f}" y="{y0 + plot_h + 22}">{tick:.1f}</text>')
        body.append(f'<text class="small" x="47" y="{y + 4:.1f}">{tick:.1f}</text>')
    series = [
        (1, "#54a24b", "Best F1"),
        (3, "#4c78a8", "Mean F1 of top 10"),
        (2, "#e45756", "Best PR-AUC"),
    ]
    for idx, color, _ in series:
        points = []
        for values in rows:
            x = x0 + values[0] * plot_w
            y = y0 + plot_h - values[idx] * plot_h
            points.append(f"{x:.1f},{y:.1f}")
        body.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for values in rows:
            x = x0 + values[0] * plot_w
            y = y0 + plot_h - values[idx] * plot_h
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')
    for i, (_, color, label) in enumerate(series):
        x = 590
        y = 30 + i * 20
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{color}"/><text class="small" x="{x + 22}" y="{y + 12}">{label}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append('<text class="label" x="350" y="570">75-clip logistic weight</text>')
    body.append('<text class="label" transform="translate(25,335) rotate(-90)">Mean metric</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_precision_recall(summary: Dict, outpath: str) -> None:
    width, height = 790, 680
    x0, y0, plot_w, plot_h = 90, 80, 560, 450
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Precision vs Recall: Weighted Ensemble</text>')
    for tick in np.linspace(0, 1, 6):
        x = x0 + tick * plot_w
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + plot_h}"/>')
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="{x - 8:.1f}" y="{y0 + plot_h + 22}">{tick:.1f}</text>')
        body.append(f'<text class="small" x="52" y="{y + 4:.1f}">{tick:.1f}</text>')
    body.append(f'<line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0}" stroke="#85929e" stroke-dasharray="5 5"/>')
    for model, stats in summary.items():
        precision = stats["precision"]["mean"]
        recall = stats["recall"]["mean"]
        f1 = stats["f1"]["mean"]
        x = x0 + recall * plot_w
        y = y0 + plot_h - precision * plot_h
        fill = "#54a24b" if model.startswith("weighted_") or model == "grid_selected_balanced_train" else "#e45756"
        radius = 7 + 30 * f1
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" opacity="0.75" stroke="#17202a"/>')
        body.append(f'<text class="small" x="{x + radius + 5:.1f}" y="{y + 4:.1f}">{model}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append('<text class="label" x="345" y="590">Recall</text>')
    body.append('<text class="label" transform="translate(26,330) rotate(-90)">Precision</text>')
    write_svg(outpath, "".join(body), width, height)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    base = load_base_clip_data()
    base_n = int(base["y"].shape[0])
    seq_data = {
        length: build_sequence_with_indices(
            acoustic=base["acoustic"],
            env_numeric=base["env_numeric"],
            y=base["y"],
            env_cats=base["env_cats"],
            clip_names=base["clip_names"],
            embeddings=base["embeddings"],
            group_size=length,
        )
        for length in SOURCE_LENGTHS
    }
    ref = seq_data[REFERENCE_LENGTH]
    records: List[Dict] = []
    grid_records: List[Dict] = []
    grid_train_records: List[Dict] = []
    grid_weights = make_weight_grid(GRID_STEP)

    for seed in SEEDS:
        ref_y = ref["y"]
        ref_train_idx, ref_test_idx = stratified_split(ref_y, 0.2, seed)
        balanced_ref_train_idx = balance_index(ref_y, ref_train_idx, ENSEMBLE_TRAIN_TARGET, seed + 1000)
        ref_test_clip_mask = np.zeros(base_n, dtype=bool)
        for ref_i in ref_test_idx:
            ref_test_clip_mask[ref["group_indices"][int(ref_i)]] = True

        component_probs: Dict[str, np.ndarray] = {}

        for length in SOURCE_LENGTHS:
            source = seq_data[length]
            source_train_mask = np.asarray([
                not ref_test_clip_mask[idxs].any()
                for idxs in source["group_indices"]
            ], dtype=bool)
            source_test_projection_mask = np.asarray([
                ref_test_clip_mask[idxs].any()
                for idxs in source["group_indices"]
            ], dtype=bool)
            source_train_idx = np.where(source_train_mask)[0]

            source_probs_logistic = train_predict_model(source, source_train_idx, seed, model_type="logistic")
            fallback = float(source_probs_logistic[source_train_idx].mean())
            projected_train = project_sequence_probs_to_reference(
                source_probs_logistic,
                source["group_indices"],
                ref["group_indices"],
                base_n,
                source_train_mask,
                fallback,
            )
            projected_test = project_sequence_probs_to_reference(
                source_probs_logistic,
                source["group_indices"],
                ref["group_indices"],
                base_n,
                source_test_projection_mask,
                fallback,
            )
            projected = np.empty(ref_y.shape[0], dtype=np.float64)
            projected[ref_train_idx] = projected_train[ref_train_idx]
            projected[ref_test_idx] = projected_test[ref_test_idx]
            component_probs[f"seq{length}_logistic"] = projected

        source50 = seq_data[REFERENCE_LENGTH]
        source50_train_mask = np.asarray([
            not ref_test_clip_mask[idxs].any()
            for idxs in source50["group_indices"]
        ], dtype=bool)
        source50_train_idx = np.where(source50_train_mask)[0]
        component_probs["seq50_gradient_boosting"] = train_predict_model(
            source50,
            source50_train_idx,
            seed,
            model_type="gradient_boosting",
        )
        component_probs["seq50_random_forest"] = train_predict_model(
            source50,
            source50_train_idx,
            seed,
            model_type="random_forest",
        )

        for name, weights in ABLATION_WEIGHTS.items():
            component_probs[name] = weighted_average(component_probs, weights)

        for name, probs in component_probs.items():
            record = evaluate_probs_with_threshold_index(
                name,
                seed,
                ref_y,
                ref_train_idx,
                balanced_ref_train_idx,
                ref_test_idx,
                probs,
            )
            records.append(record)
            print(json.dumps(record))

        for i, weights in enumerate(grid_weights):
            probs = weighted_average(component_probs, weights)
            record = evaluate_probs_with_threshold_index(
                f"grid_{i:04d}",
                seed,
                ref_y,
                ref_train_idx,
                balanced_ref_train_idx,
                ref_test_idx,
                probs,
            )
            grid_records.append(record)
            train_record = evaluate_probs_with_threshold_index(
                f"grid_{i:04d}",
                seed,
                ref_y,
                ref_train_idx,
                balanced_ref_train_idx,
                balanced_ref_train_idx,
                probs,
            )
            grid_train_records.append(train_record)

    grid_summary = summarize_grid(grid_records, grid_weights)
    grid_train_summary = summarize_grid(grid_train_records, grid_weights)
    top_by_f1 = sorted(grid_summary, key=lambda r: r["f1_mean"], reverse=True)[:25]
    top_by_pr_auc = sorted(grid_summary, key=lambda r: r["pr_auc_mean"], reverse=True)[:25]
    top_by_score = sorted(grid_summary, key=lambda r: r["weighted_selection_score"], reverse=True)[:25]
    top_train_by_score = sorted(grid_train_summary, key=lambda r: r["weighted_selection_score"], reverse=True)[:25]
    selected_grid = top_train_by_score[0]
    selected_grid_model = selected_grid["model"]
    selected_grid_records = []
    for record in grid_records:
        if record["model"] == selected_grid_model:
            selected = dict(record)
            selected["model"] = "grid_selected_balanced_train"
            selected_grid_records.append(selected)
    records.extend(selected_grid_records)

    summary = {
        "experiment": "weighted ensemble with random forest and 75-clip ablation",
        "reference_length": REFERENCE_LENGTH,
        "source_lengths": SOURCE_LENGTHS,
        "weights": WEIGHTS,
        "ablation_weights": ABLATION_WEIGHTS,
        "grid_step": GRID_STEP,
        "grid_n_candidates": len(grid_weights),
        "ensemble_train_target_per_class": ENSEMBLE_TRAIN_TARGET,
        "grid_selection": "best weighted_selection_score on balanced train folds",
        "selected_grid_model": selected_grid_model,
        "selected_grid_weights": {name: selected_grid[f"w_{name}"] for name in COMPONENT_ORDER},
        "selected_grid_balanced_train_summary": selected_grid,
        "seeds": SEEDS,
        "pca_dim": PCA_DIM,
        "k": K,
        "presence_target": PRESENCE_TARGET,
        "metric_summary": summarize(records),
        "top_grid_by_f1": top_by_f1,
        "top_grid_by_pr_auc": top_by_pr_auc,
        "top_grid_by_weighted_selection_score": top_by_score,
        "top_grid_by_balanced_train_weighted_selection_score": top_train_by_score,
        "sequence_meta": {str(length): seq_data[length]["meta"] for length in SOURCE_LENGTHS},
        "random_forest_params": {
            "n_estimators": 80,
            "max_depth": 4,
            "min_leaf": 20,
            "feature_subsample": 0.65,
            "sample_fraction": 0.85,
        },
    }

    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUTDIR, "results.json"), "w") as f:
        json.dump(records, f, indent=2)
    with open(os.path.join(OUTDIR, "grid_results.json"), "w") as f:
        json.dump(grid_records, f, indent=2)
    with open(os.path.join(OUTDIR, "grid_train_results.json"), "w") as f:
        json.dump(grid_train_records, f, indent=2)
    with open(os.path.join(OUTDIR, "grid_summary.json"), "w") as f:
        json.dump(grid_summary, f, indent=2)
    with open(os.path.join(OUTDIR, "grid_train_summary.json"), "w") as f:
        json.dump(grid_train_summary, f, indent=2)
    write_csv(os.path.join(OUTDIR, "results.csv"), records)
    write_csv(os.path.join(OUTDIR, "grid_results.csv"), grid_records)
    write_csv(os.path.join(OUTDIR, "grid_train_results.csv"), grid_train_records)
    write_csv(os.path.join(OUTDIR, "grid_summary.csv"), grid_summary)
    write_csv(os.path.join(OUTDIR, "grid_train_summary.csv"), grid_train_summary)
    write_csv(os.path.join(OUTDIR, "top_grid_by_f1.csv"), top_by_f1)
    write_csv(os.path.join(OUTDIR, "top_grid_by_pr_auc.csv"), top_by_pr_auc)
    write_csv(os.path.join(OUTDIR, "top_grid_by_weighted_selection_score.csv"), top_by_score)
    write_csv(os.path.join(OUTDIR, "top_grid_by_balanced_train_weighted_selection_score.csv"), top_train_by_score)

    plot_weighted_comparison(summary["metric_summary"], os.path.join(OUTDIR, "weighted_ensemble_metric_comparison.svg"))
    plot_ablation_comparison(summary["metric_summary"], os.path.join(OUTDIR, "75_weight_ablation_metric_comparison.svg"))
    plot_precision_recall(summary["metric_summary"], os.path.join(OUTDIR, "weighted_ensemble_precision_recall.svg"))
    plot_grid_top(grid_train_summary, os.path.join(OUTDIR, "top_balanced_train_weight_grid_compositions.svg"))
    plot_grid_75_weight(grid_train_summary, os.path.join(OUTDIR, "balanced_train_grid_search_75_weight_effect.svg"))

    print(json.dumps({
        "outdir": OUTDIR,
        "summary": summary["metric_summary"],
        "top_grid_by_f1": top_by_f1[:5],
        "top_grid_by_pr_auc": top_by_pr_auc[:5],
        "top_grid_by_weighted_selection_score": top_by_score[:5],
        "selected_grid_model": selected_grid_model,
        "selected_grid_weights": summary["selected_grid_weights"],
        "top_grid_by_balanced_train_weighted_selection_score": top_train_by_score[:5],
    }, indent=2))


if __name__ == "__main__":
    main()
