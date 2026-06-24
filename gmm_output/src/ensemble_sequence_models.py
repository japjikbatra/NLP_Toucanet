import csv
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from compare_logistic_gradient_boosting import GradientBoostedTrees, average_precision
from train_sound_state_env_classifier import (
    CATEGORICAL_ENV_COLUMNS,
    aggregate_nonoverlapping_sequences,
    apply_standardizer,
    balance_training_data,
    best_f1_threshold,
    build_embedding_path_map,
    classification_metrics,
    finite_nanmean,
    fit_category_maps,
    fit_diag_gmm,
    fit_embedding_projection,
    fit_standardizer,
    fit_weighted_logistic,
    gmm_posteriors,
    load_embeddings_for_clips,
    mode_category,
    parse_clip_sort_key,
    predict_logistic_proba,
    read_dataset,
    stratified_split,
    subset_rows,
)


OUTDIR = "ensemble_sequence_models"
CSV_PATH = "bioacoustics_dataset.csv"
EMBEDDING_DIR = "raw_segments_per_clip"
REFERENCE_LENGTH = 50
SOURCE_LENGTHS = [40, 50, 75]
SEEDS = [0, 1, 2, 3, 4, 42]
PCA_DIM = 32
K = 10
PRESENCE_TARGET = 1200


def build_sequence_with_indices(
    acoustic: np.ndarray,
    env_numeric: np.ndarray,
    y: np.ndarray,
    env_cats: List[List[str]],
    clip_names: List[str],
    embeddings: np.ndarray,
    group_size: int,
) -> Dict:
    by_recorder: Dict[str, List[Tuple[object, int]]] = {}
    for i, clip_name in enumerate(clip_names):
        recorder, ts, _ = parse_clip_sort_key(clip_name)
        by_recorder.setdefault(recorder, []).append((ts, i))

    acoustic_groups = []
    env_numeric_groups = []
    y_groups = []
    env_cat_groups = []
    embedding_groups = []
    group_indices = []
    dropped_remainder = 0

    for _, items in sorted(by_recorder.items()):
        ordered = [idx for _, idx in sorted(items, key=lambda x: (x[0], clip_names[x[1]]))]
        usable = (len(ordered) // group_size) * group_size
        dropped_remainder += len(ordered) - usable
        for start in range(0, usable, group_size):
            idxs = np.asarray(ordered[start:start + group_size], dtype=np.int64)
            labels = y[idxs]
            acoustic_groups.append(finite_nanmean(acoustic[idxs], axis=0))
            env_numeric_groups.append(finite_nanmean(env_numeric[idxs], axis=0))
            y_groups.append(float(labels.max()))
            env_cat_groups.append([
                mode_category([env_cats[int(i)][col_i] for i in idxs])
                for col_i in range(len(CATEGORICAL_ENV_COLUMNS))
            ])
            E = embeddings[idxs].astype(np.float64, copy=False)
            embedding_groups.append(np.concatenate([E.mean(axis=0), E.std(axis=0)], axis=0))
            group_indices.append(idxs)

    return {
        "acoustic": np.asarray(acoustic_groups, dtype=np.float64),
        "env_numeric": np.asarray(env_numeric_groups, dtype=np.float64),
        "y": np.asarray(y_groups, dtype=np.float64),
        "env_cats": env_cat_groups,
        "embeddings": np.asarray(embedding_groups, dtype=np.float32),
        "group_indices": group_indices,
        "meta": {
            "group_size": int(group_size),
            "n_sequence_groups": int(len(y_groups)),
            "n_present_sequence_groups": int(np.asarray(y_groups).sum()) if y_groups else 0,
            "n_absent_sequence_groups": int(len(y_groups) - np.asarray(y_groups).sum()) if y_groups else 0,
            "n_dropped_remainder_clips": int(dropped_remainder),
        },
    }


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


def train_predict_sample_model(data: Dict, train_idx: np.ndarray, seed: int, model_type: str) -> np.ndarray:
    y = data["y"]
    embedding_components, _, _, _ = fit_embedding_projection(data["embeddings"], train_idx, PCA_DIM)
    gmm = fit_diag_gmm(embedding_components[train_idx], k=K, seed=seed)
    state_prob = gmm_posteriors(embedding_components, gmm)
    _, env_med, env_mu, env_sd = fit_standardizer(data["env_numeric"][train_idx])
    env_all_z = apply_standardizer(data["env_numeric"], env_med, env_mu, env_sd)
    cat_maps = fit_category_maps([data["env_cats"][i] for i in train_idx])
    env_cat_all = __import__("train_sound_state_env_classifier").one_hot_categories(data["env_cats"], cat_maps)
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

    raise ValueError(f"Unknown model_type: {model_type}")


def project_sequence_probs_to_reference(
    source_probs: np.ndarray,
    source_groups: List[np.ndarray],
    ref_groups: List[np.ndarray],
    base_n: int,
    allowed_source: np.ndarray,
    fallback: float,
) -> np.ndarray:
    sums = np.zeros(base_n, dtype=np.float64)
    counts = np.zeros(base_n, dtype=np.float64)
    for prob, idxs, allowed in zip(source_probs, source_groups, allowed_source):
        if not allowed:
            continue
        sums[idxs] += float(prob)
        counts[idxs] += 1.0

    out = np.empty(len(ref_groups), dtype=np.float64)
    for i, idxs in enumerate(ref_groups):
        mask = counts[idxs] > 0
        if mask.any():
            out[i] = float((sums[idxs][mask] / counts[idxs][mask]).mean())
        else:
            out[i] = fallback
    return out


def average_clip_probs_to_reference(clip_probs: np.ndarray, ref_groups: List[np.ndarray]) -> np.ndarray:
    return np.asarray([float(clip_probs[idxs].mean()) for idxs in ref_groups], dtype=np.float64)


def train_predict_clip_model(base: Dict, train_clip_mask: np.ndarray, seed: int) -> np.ndarray:
    clip_data = {
        "env_numeric": base["env_numeric"],
        "y": base["y"],
        "env_cats": base["env_cats"],
        "embeddings": base["embeddings"],
    }
    train_idx = np.where(train_clip_mask)[0]
    return train_predict_sample_model(clip_data, train_idx, seed, model_type="logistic")


def evaluate_probs(name: str, seed: int, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, probs: np.ndarray) -> Dict:
    threshold, _ = best_f1_threshold(y[train_idx], probs[train_idx])
    metrics = classification_metrics(y[test_idx], probs[test_idx], threshold)
    record = {
        "model": name,
        "seed": int(seed),
        "threshold": float(threshold),
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "n_train_present": int(y[train_idx].sum()),
        "n_test_present": int(y[test_idx].sum()),
        "pr_auc": average_precision(y[test_idx], probs[test_idx]),
        **metrics,
        **{f"cm_{k}": int(v) for k, v in metrics["confusion_matrix"].items()},
    }
    record.pop("confusion_matrix")
    return record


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


def plot_ensemble_comparison(summary: Dict, outpath: str) -> None:
    models = ["seq40_logistic", "seq50_logistic", "seq75_logistic", "seq50_gradient_boosting", "clip_logistic", "ensemble_mean"]
    colors = {
        "seq40_logistic": "#4c78a8",
        "seq50_logistic": "#72b7b2",
        "seq75_logistic": "#f58518",
        "seq50_gradient_boosting": "#e45756",
        "clip_logistic": "#b279a2",
        "ensemble_mean": "#54a24b",
    }
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("balanced_accuracy", "Bal. Acc."),
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
    ]
    width, height = 1180, 700
    x0, y0, plot_w, plot_h = 75, 90, 980, 390
    group_w = plot_w / len(metrics)
    bar_w = 18
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Ensemble Components vs Mean Ensemble</text>')
    body.append('<text class="small" x="28" y="60">Mean test metrics across repeated seeds on 50-clip reference blocks.</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="38" y="{y + 4:.1f}">{tick:.1f}</text>')
    for j, (key, label) in enumerate(metrics):
        gx = x0 + j * group_w + 8
        for i, model in enumerate(models):
            value = summary[model][key]["mean"]
            h = max(0, min(1, value)) * plot_h
            x = gx + i * (bar_w + 4)
            y = y0 + plot_h - h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[model]}"/>')
        body.append(f'<text class="small" x="{gx + 12:.1f}" y="{y0 + plot_h + 24}">{label}</text>')
    for i, model in enumerate(models):
        x = 735 + (i % 2) * 205
        y = 24 + (i // 2) * 21
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors[model]}"/><text class="small" x="{x + 22}" y="{y + 12}">{model}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_precision_recall(summary: Dict, outpath: str) -> None:
    width, height = 780, 680
    x0, y0, plot_w, plot_h = 90, 80, 560, 450
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Precision vs Recall: Ensemble Components</text>')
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
        fill = "#54a24b" if model == "ensemble_mean" else "#e45756"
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
        for length in SOURCE_LENGTHS + [REFERENCE_LENGTH]
    }
    ref = seq_data[REFERENCE_LENGTH]
    records: List[Dict] = []
    prediction_records: List[Dict] = []

    for seed in SEEDS:
        ref_y = ref["y"]
        ref_train_idx, ref_test_idx = stratified_split(ref_y, 0.2, seed)
        ref_test_clip_mask = np.zeros(base_n, dtype=bool)
        for ref_i in ref_test_idx:
            ref_test_clip_mask[ref["group_indices"][int(ref_i)]] = True
        ref_train_clip_mask = ~ref_test_clip_mask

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
            source_probs = train_predict_sample_model(source, source_train_idx, seed, model_type="logistic")
            fallback = float(source_probs[source_train_idx].mean())
            projected_train = project_sequence_probs_to_reference(
                source_probs,
                source["group_indices"],
                ref["group_indices"],
                base_n,
                source_train_mask,
                fallback,
            )
            projected_test = project_sequence_probs_to_reference(
                source_probs,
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
        source50_probs_gb = train_predict_sample_model(
            source50,
            np.where(source50_train_mask)[0],
            seed,
            model_type="gradient_boosting",
        )
        component_probs["seq50_gradient_boosting"] = source50_probs_gb

        clip_probs = train_predict_clip_model(base, ref_train_clip_mask, seed)
        component_probs["clip_logistic"] = average_clip_probs_to_reference(clip_probs, ref["group_indices"])

        component_names = ["seq40_logistic", "seq50_logistic", "seq75_logistic", "seq50_gradient_boosting", "clip_logistic"]
        ensemble_probs = np.mean(np.column_stack([component_probs[name] for name in component_names]), axis=1)
        component_probs["ensemble_mean"] = ensemble_probs

        for name, probs in component_probs.items():
            record = evaluate_probs(name, seed, ref_y, ref_train_idx, ref_test_idx, probs)
            records.append(record)
            print(json.dumps(record))

        for i in ref_train_idx.tolist() + ref_test_idx.tolist():
            prediction_records.append({
                "seed": seed,
                "ref_block": int(i),
                "split": "test" if i in set(ref_test_idx.tolist()) else "train",
                "label": int(ref_y[i]),
                **{name: float(probs[i]) for name, probs in component_probs.items()},
            })

    summary = {
        "experiment": "mean ensemble across sequence lengths, gradient boosting, and clip-level auxiliary",
        "reference_length": REFERENCE_LENGTH,
        "source_lengths": SOURCE_LENGTHS,
        "seeds": SEEDS,
        "pca_dim": PCA_DIM,
        "k": K,
        "presence_target": PRESENCE_TARGET,
        "component_names": ["seq40_logistic", "seq50_logistic", "seq75_logistic", "seq50_gradient_boosting", "clip_logistic"],
        "metric_summary": summarize(records),
        "sequence_meta": {str(length): seq_data[length]["meta"] for length in SOURCE_LENGTHS},
    }

    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUTDIR, "results.json"), "w") as f:
        json.dump(records, f, indent=2)
    with open(os.path.join(OUTDIR, "predictions.json"), "w") as f:
        json.dump(prediction_records, f, indent=2)
    with open(os.path.join(OUTDIR, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    plot_ensemble_comparison(summary["metric_summary"], os.path.join(OUTDIR, "ensemble_metric_comparison.svg"))
    plot_precision_recall(summary["metric_summary"], os.path.join(OUTDIR, "ensemble_precision_recall.svg"))

    print(json.dumps({
        "outdir": OUTDIR,
        "summary": summary["metric_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
