import csv
import json
import os
from typing import Dict, List

import numpy as np

from train_sound_state_env_classifier import (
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
    fit_weighted_logistic,
    gmm_posteriors,
    load_embeddings_for_clips,
    one_hot_categories,
    predict_logistic_proba,
    read_dataset,
    stratified_split,
    subset_rows,
)


OUTDIR = "sequence_length_sweep"
CSV_PATH = "bioacoustics_dataset.csv"
EMBEDDING_DIR = "raw_segments_per_clip"
LENGTHS = [10, 25, 40, 50, 75, 100]
SEEDS = [0, 1, 2, 3, 4, 42]
PCA_DIM = 32
K = 10
PRESENCE_TARGET = 1200


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score)
    y_sorted = y[order]
    n_pos = int(y_sorted.sum())
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y_sorted == 1.0)
    ranks = np.arange(1, y_sorted.size + 1)
    precision_at_k = tp / ranks
    return float(precision_at_k[y_sorted == 1.0].sum() / n_pos)


def load_base_clip_data() -> Dict:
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
    return {
        "acoustic": acoustic,
        "env_numeric": env_numeric,
        "y": y,
        "env_cats": env_cats,
        "clip_names": clip_names,
        "embeddings": embeddings,
        "data_meta": data_meta,
    }


def prepare_features(data: Dict, seed: int) -> Dict:
    y = data["y"]
    train_idx, test_idx = stratified_split(y, 0.2, seed)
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
    X_train, y_train, balance_meta = balance_training_data(
        X_all[train_idx],
        y[train_idx],
        "balanced_presence_target",
        seed,
        PRESENCE_TARGET,
    )
    return {
        "X_all": X_all,
        "y": y,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "X_train": X_train,
        "y_train": y_train,
        "balance_meta": balance_meta,
    }


def run_one(data: Dict, length: int, seed: int) -> Dict:
    prepared = prepare_features(data, seed)
    clf = fit_weighted_logistic(prepared["X_train"], prepared["y_train"], seed=seed)
    X_all = prepared["X_all"]
    y = prepared["y"]
    train_idx = prepared["train_idx"]
    test_idx = prepared["test_idx"]
    train_score = predict_logistic_proba(X_all[train_idx], clf)
    test_score = predict_logistic_proba(X_all[test_idx], clf)
    threshold, _ = best_f1_threshold(y[train_idx], train_score)
    metrics = classification_metrics(y[test_idx], test_score, threshold)
    record = {
        "length": int(length),
        "seed": int(seed),
        "threshold": float(threshold),
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "n_train_present": int(y[train_idx].sum()),
        "n_test_present": int(y[test_idx].sum()),
        "pr_auc": average_precision(y[test_idx], test_score),
        **metrics,
        **{f"cm_{k}": int(v) for k, v in metrics["confusion_matrix"].items()},
    }
    record.pop("confusion_matrix")
    return record


def summarize(records: List[Dict], sequence_meta_by_length: Dict[int, Dict]) -> List[Dict]:
    metric_keys = ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "f1", "accuracy", "specificity"]
    rows = []
    for length in LENGTHS:
        length_records = [r for r in records if r["length"] == length]
        row = {
            "length": int(length),
            "n_sequence_groups": int(sequence_meta_by_length[length]["n_sequence_groups"]),
            "n_present_sequence_groups": int(sequence_meta_by_length[length]["n_present_sequence_groups"]),
            "n_absent_sequence_groups": int(sequence_meta_by_length[length]["n_absent_sequence_groups"]),
            "n_dropped_remainder_clips": int(sequence_meta_by_length[length]["n_dropped_remainder_clips"]),
        }
        for key in metric_keys:
            vals = np.asarray([r[key] for r in length_records], dtype=np.float64)
            row[f"{key}_mean"] = float(vals.mean())
            row[f"{key}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            row[f"{key}_min"] = float(vals.min())
            row[f"{key}_max"] = float(vals.max())
        row["precision_recall_gap"] = abs(row["precision_mean"] - row["recall_mean"])
        rows.append(row)
    return rows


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


def plot_precision_recall(summary_rows: List[Dict], outpath: str) -> None:
    width, height = 760, 680
    x0, y0, plot_w, plot_h = 90, 80, 560, 450
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Precision vs Recall by Concatenation Length</text>')
    body.append('<text class="small" x="28" y="58">Points show mean across repeated seeds. Larger circles have higher F1.</text>')
    for tick in np.linspace(0, 1, 6):
        x = x0 + tick * plot_w
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + plot_h}"/>')
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="{x - 8:.1f}" y="{y0 + plot_h + 22}">{tick:.1f}</text>')
        body.append(f'<text class="small" x="52" y="{y + 4:.1f}">{tick:.1f}</text>')
    body.append(f'<line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0}" stroke="#85929e" stroke-dasharray="5 5"/>')
    for row in summary_rows:
        precision = row["precision_mean"]
        recall = row["recall_mean"]
        f1 = row["f1_mean"]
        x = x0 + recall * plot_w
        y = y0 + plot_h - precision * plot_h
        radius = 7 + 30 * f1
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="#e45756" opacity="0.76" stroke="#17202a"/>')
        body.append(f'<text class="label" x="{x + radius + 4:.1f}" y="{y + 4:.1f}">{row["length"]}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append('<text class="label" x="345" y="588">Recall</text>')
    body.append('<text class="label" transform="translate(26,330) rotate(-90)">Precision</text>')
    body.append('<text class="small" x="90" y="630">Dashed line marks precision = recall.</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_metrics_by_length(summary_rows: List[Dict], outpath: str) -> None:
    width, height = 920, 560
    x0, y0, plot_w, plot_h = 80, 75, 760, 330
    metrics = [
        ("precision_mean", "Precision", "#f58518"),
        ("recall_mean", "Recall", "#e45756"),
        ("f1_mean", "F1", "#54a24b"),
        ("balanced_accuracy_mean", "Bal. Acc.", "#4c78a8"),
    ]
    lengths = [row["length"] for row in summary_rows]
    min_len, max_len = min(lengths), max(lengths)
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Metrics by Concatenation Length</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="42" y="{y + 4:.1f}">{tick:.1f}</text>')
    for key, label, color in metrics:
        points = []
        for row in summary_rows:
            x = x0 + (row["length"] - min_len) / (max_len - min_len) * plot_w
            y = y0 + plot_h - row[key] * plot_h
            points.append(f"{x:.1f},{y:.1f}")
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        body.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')
    for row in summary_rows:
        x = x0 + (row["length"] - min_len) / (max_len - min_len) * plot_w
        body.append(f'<text class="small" x="{x - 10:.1f}" y="{y0 + plot_h + 24}">{row["length"]}</text>')
    for i, (_, label, color) in enumerate(metrics):
        x = 600 + (i % 2) * 135
        y = 28 + (i // 2) * 22
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{color}"/><text class="small" x="{x + 22}" y="{y + 12}">{label}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append('<text class="label" x="375" y="455">Concatenation length (# clips)</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_group_counts(summary_rows: List[Dict], outpath: str) -> None:
    width, height = 880, 520
    x0, y0, plot_w, plot_h = 80, 75, 730, 320
    max_count = max(row["n_sequence_groups"] for row in summary_rows)
    step = plot_w / len(summary_rows)
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Sequence Group Counts by Length</text>')
    for i, row in enumerate(summary_rows):
        x = x0 + i * step + step * 0.2
        total_h = row["n_sequence_groups"] / max_count * plot_h
        pos_h = row["n_present_sequence_groups"] / max_count * plot_h
        y = y0 + plot_h - total_h
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{step * 0.45:.1f}" height="{total_h:.1f}" fill="#4c78a8"/>')
        body.append(f'<rect x="{x + step * 0.5:.1f}" y="{y0 + plot_h - pos_h:.1f}" width="{step * 0.25:.1f}" height="{pos_h:.1f}" fill="#f58518"/>')
        body.append(f'<text class="small" x="{x:.1f}" y="{y - 6:.1f}">{row["n_sequence_groups"]:,}</text>')
        body.append(f'<text class="small" x="{x + step * 0.5:.1f}" y="{y0 + plot_h - pos_h - 6:.1f}">{row["n_present_sequence_groups"]}</text>')
        body.append(f'<text class="small" x="{x + 14:.1f}" y="{y0 + plot_h + 24}">{row["length"]}</text>')
    body.append('<rect x="590" y="31" width="14" height="14" fill="#4c78a8"/><text class="small" x="612" y="43">All groups</text>')
    body.append('<rect x="700" y="31" width="14" height="14" fill="#f58518"/><text class="small" x="722" y="43">Present groups</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    base = load_base_clip_data()
    all_records: List[Dict] = []
    sequence_meta_by_length: Dict[int, Dict] = {}

    for length in LENGTHS:
        acoustic, env_numeric, y, env_cats, clip_names, embeddings, sequence_meta = aggregate_nonoverlapping_sequences(
            acoustic=base["acoustic"],
            env_numeric=base["env_numeric"],
            y=base["y"],
            env_cats=base["env_cats"],
            clip_names=base["clip_names"],
            embeddings=base["embeddings"],
            group_size=length,
        )
        sequence_meta_by_length[length] = sequence_meta
        data = {
            "env_numeric": env_numeric,
            "y": y,
            "env_cats": env_cats,
            "embeddings": embeddings,
        }
        for seed in SEEDS:
            record = run_one(data, length, seed)
            all_records.append(record)
            print(json.dumps(record))

    summary_rows = summarize(all_records, sequence_meta_by_length)
    summary = {
        "experiment": "sequence concatenation length sweep",
        "lengths": LENGTHS,
        "seeds": SEEDS,
        "pca_dim": PCA_DIM,
        "k": K,
        "presence_target": PRESENCE_TARGET,
        "summary_by_length": summary_rows,
        "sequence_meta_by_length": {str(k): v for k, v in sequence_meta_by_length.items()},
    }

    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUTDIR, "results.json"), "w") as f:
        json.dump(all_records, f, indent=2)
    with open(os.path.join(OUTDIR, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)
    with open(os.path.join(OUTDIR, "summary_by_length.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    plot_precision_recall(summary_rows, os.path.join(OUTDIR, "precision_recall_by_length.svg"))
    plot_metrics_by_length(summary_rows, os.path.join(OUTDIR, "metrics_by_length.svg"))
    plot_group_counts(summary_rows, os.path.join(OUTDIR, "group_counts_by_length.svg"))

    print(json.dumps({
        "outdir": OUTDIR,
        "summary_by_length": summary_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
