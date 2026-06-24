import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np

from train_sound_state_env_classifier import (
    CATEGORICAL_ENV_COLUMNS,
    NUMERIC_ENV_COLUMNS,
    aggregate_nonoverlapping_sequences,
    apply_standardizer,
    balance_training_data,
    best_f1_threshold,
    build_embedding_path_map,
    classification_metrics,
    fit_category_maps,
    fit_diag_gmm,
    fit_embedding_projection,
    fit_standardizer,
    gmm_posteriors,
    load_embeddings_for_clips,
    one_hot_categories,
    predict_logistic_proba,
    read_dataset,
    subset_rows,
    fit_weighted_logistic,
)


PCA_DIMS = [32, 64, 128]
SEEDS = [0, 1, 2, 3, 4, 42]
K = 10
GROUP_SIZE = 50
PRESENCE_TARGET = 1200
CSV_PATH = "bioacoustics_dataset.csv"
EMBEDDING_DIR = "raw_segments_per_clip"
OUTDIR = "pca_sweep_sequence50_presence1200"


def svg_start(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        '<style>'
        'text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;fill:#17202a}'
        '.title{font-size:21px;font-weight:700}.label{font-size:12px}.small{font-size:11px;fill:#566573}'
        '.axis{stroke:#85929e;stroke-width:1}.grid{stroke:#e5e8e8;stroke-width:1}'
        '</style>'
    )


def write_svg(path: str, body: str, width: int, height: int) -> None:
    with open(path, "w") as f:
        f.write(svg_start(width, height) + body + "</svg>\n")


def summarize(records: List[Dict]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    metric_keys = ["roc_auc", "balanced_accuracy", "precision", "recall", "f1", "accuracy", "specificity"]
    for dim in PCA_DIMS:
        dim_rows = [r for r in records if r["pca_dim"] == dim]
        out[str(dim)] = {}
        for key in metric_keys:
            vals = np.asarray([r[key] for r in dim_rows], dtype=np.float64)
            out[str(dim)][key] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
    return out


def plot_metric_means(summary: Dict[str, Dict[str, Dict[str, float]]], outpath: str) -> None:
    width, height = 920, 560
    x0, y0, plot_w, plot_h = 80, 75, 760, 330
    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("balanced_accuracy", "Bal. Acc."),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ]
    colors = {32: "#4c78a8", 64: "#f58518", 128: "#54a24b"}
    group_w = plot_w / len(metrics)
    bar_w = 34
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">PCA Dimension Sweep, 50-Clip Sequence Model</text>')
    body.append('<text class="small" x="28" y="58">Bars show mean test metric across 5 repeated seeds; whiskers show +/- 1 std.</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="42" y="{y + 4:.1f}">{tick:.1f}</text>')
    for j, (key, label) in enumerate(metrics):
        gx = x0 + j * group_w + 22
        for i, dim in enumerate(PCA_DIMS):
            stat = summary[str(dim)][key]
            mean = stat["mean"]
            std = stat["std"]
            h = max(0, min(1, mean)) * plot_h
            x = gx + i * (bar_w + 8)
            y = y0 + plot_h - h
            err_top = y0 + plot_h - max(0, min(1, mean + std)) * plot_h
            err_bot = y0 + plot_h - max(0, min(1, mean - std)) * plot_h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[dim]}"/>')
            body.append(f'<line x1="{x + bar_w / 2:.1f}" y1="{err_top:.1f}" x2="{x + bar_w / 2:.1f}" y2="{err_bot:.1f}" stroke="#17202a" stroke-width="1"/>')
            body.append(f'<text class="small" x="{x - 2:.1f}" y="{y - 7:.1f}">{mean:.2f}</text>')
        body.append(f'<text class="small" x="{gx + 16:.1f}" y="{y0 + plot_h + 25}">{label}</text>')
    for i, dim in enumerate(PCA_DIMS):
        x = 670 + i * 75
        body.append(f'<rect x="{x}" y="32" width="14" height="14" fill="{colors[dim]}"/><text class="small" x="{x + 22}" y="44">PCA {dim}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_seed_lines(records: List[Dict], outpath: str) -> None:
    width, height = 900, 520
    x0, y0, plot_w, plot_h = 90, 75, 710, 330
    colors = {"balanced_accuracy": "#4c78a8", "recall": "#e45756", "f1": "#54a24b", "precision": "#f58518"}
    x_positions = {dim: x0 + i * (plot_w / (len(PCA_DIMS) - 1)) for i, dim in enumerate(PCA_DIMS)}
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Per-Seed Metric Stability</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="45" y="{y + 4:.1f}">{tick:.1f}</text>')
    for key, color in colors.items():
        means = []
        for dim in PCA_DIMS:
            vals = [r[key] for r in records if r["pca_dim"] == dim]
            means.append(float(np.mean(vals)))
        points = []
        for dim, val in zip(PCA_DIMS, means):
            x = x_positions[dim]
            y = y0 + plot_h - val * plot_h
            points.append(f"{x:.1f},{y:.1f}")
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        body.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')
    for dim, x in x_positions.items():
        body.append(f'<text class="small" x="{x - 18:.1f}" y="{y0 + plot_h + 25}">PCA {dim}</text>')
    for i, (key, color) in enumerate(colors.items()):
        x = 610 + (i % 2) * 135
        y = 28 + (i // 2) * 22
        label = key.replace("_", " ").title()
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{color}"/><text class="small" x="{x + 22}" y="{y + 12}">{label}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group_size", type=int, default=GROUP_SIZE)
    parser.add_argument("--outdir", default=OUTDIR)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    acoustic, env_numeric, y, env_cats, clip_names, data_meta = read_dataset(CSV_PATH)
    path_map = build_embedding_path_map(EMBEDDING_DIR)
    matched_idx = np.asarray([i for i, clip_name in enumerate(clip_names) if clip_name in path_map], dtype=np.int64)
    acoustic, env_numeric, y, env_cats, clip_names = subset_rows(
        acoustic,
        env_numeric,
        y,
        env_cats,
        clip_names,
        matched_idx,
    )
    embeddings = load_embeddings_for_clips(clip_names, path_map)
    acoustic, env_numeric, y, env_cats, clip_names, embeddings, sequence_meta = aggregate_nonoverlapping_sequences(
        acoustic=acoustic,
        env_numeric=env_numeric,
        y=y,
        env_cats=env_cats,
        clip_names=clip_names,
        embeddings=embeddings,
        group_size=args.group_size,
    )

    records: List[Dict] = []
    for pca_dim in PCA_DIMS:
        for seed in SEEDS:
            train_idx, test_idx = __import__("train_sound_state_env_classifier").stratified_split(y, 0.2, seed)
            embedding_components, _, _, _ = fit_embedding_projection(embeddings, train_idx, pca_dim)

            gmm = fit_diag_gmm(embedding_components[train_idx], k=K, seed=seed)
            state_prob = gmm_posteriors(embedding_components, gmm)

            _, env_med, env_mu, env_sd = fit_standardizer(env_numeric[train_idx])
            env_all_z = apply_standardizer(env_numeric, env_med, env_mu, env_sd)
            cat_maps = fit_category_maps([env_cats[i] for i in train_idx])
            env_cat_all = one_hot_categories(env_cats, cat_maps)

            X_all = np.column_stack([state_prob, embedding_components, env_all_z, env_cat_all])
            _, clf_med, clf_mu, clf_sd = fit_standardizer(X_all[train_idx])
            X_clf_all_z = apply_standardizer(X_all, clf_med, clf_mu, clf_sd)
            X_train, y_train, balance_meta = balance_training_data(
                X_clf_all_z[train_idx],
                y[train_idx],
                "balanced_presence_target",
                seed,
                PRESENCE_TARGET,
            )

            clf = fit_weighted_logistic(X_train, y_train, seed=seed)
            train_score = predict_logistic_proba(X_clf_all_z[train_idx], clf)
            test_score = predict_logistic_proba(X_clf_all_z[test_idx], clf)
            threshold, _ = best_f1_threshold(y[train_idx], train_score)
            metrics = classification_metrics(y[test_idx], test_score, threshold)
            record = {
                "pca_dim": pca_dim,
                "seed": seed,
                "n_train": int(train_idx.size),
                "n_test": int(test_idx.size),
                "n_train_present": int(y[train_idx].sum()),
                "n_test_present": int(y[test_idx].sum()),
                "threshold": float(threshold),
                "balance_after_absent": balance_meta["after"]["human_absent"],
                "balance_after_present": balance_meta["after"]["human_present"],
                **metrics,
                **{f"cm_{k}": int(v) for k, v in metrics["confusion_matrix"].items()},
            }
            record.pop("confusion_matrix")
            records.append(record)
            print(json.dumps(record))

    summary = {
        "experiment": "50-clip sequence PCA dimension sweep",
        "pca_dims": PCA_DIMS,
        "seeds": SEEDS,
        "k": K,
        "group_size": args.group_size,
        "presence_target": PRESENCE_TARGET,
        "sequence_meta": sequence_meta,
        "metric_summary": summarize(records),
    }

    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(args.outdir, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    with open(os.path.join(args.outdir, "results.json"), "w") as f:
        json.dump(records, f, indent=2)

    plot_metric_means(summary["metric_summary"], os.path.join(args.outdir, "pca_metric_means.svg"))
    plot_seed_lines(records, os.path.join(args.outdir, "pca_metric_lines.svg"))

    print(json.dumps({
        "outdir": args.outdir,
        "summary": summary["metric_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
