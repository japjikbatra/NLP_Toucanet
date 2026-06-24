import csv
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from ensemble_sequence_models import (
    build_sequence_with_indices,
    evaluate_probs,
    load_base_clip_data,
    summarize,
    svg_start,
    write_svg,
)
from train_sound_state_env_classifier import (
    apply_standardizer,
    balance_training_data,
    fit_category_maps,
    fit_diag_gmm,
    fit_embedding_projection,
    fit_standardizer,
    fit_weighted_logistic,
    gmm_posteriors,
    one_hot_categories,
    parse_clip_sort_key,
    predict_logistic_proba,
    stratified_split,
)


OUTDIR = "embedding_ngram_sequence50"
GROUP_SIZE = 50
SEEDS = [0, 1, 2, 3, 4, 42]
BLOCK_PCA_DIM = 32
CLIP_PCA_DIM = 32
K = 10
PRESENCE_TARGET = 1200


def write_csv(path: str, records: List[Dict]) -> None:
    if not records:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def unique_group_clips(group_indices: List[np.ndarray], group_idx: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([group_indices[int(i)] for i in group_idx])).astype(np.int64)


def validate_chronological_groups(clip_names: List[str], group_indices: List[np.ndarray]) -> Dict:
    violations = []
    for group_i, idxs in enumerate(group_indices):
        parsed = [parse_clip_sort_key(clip_names[int(i)]) for i in idxs]
        recorder_ids = {p[0] for p in parsed}
        ordered = sorted(range(len(idxs)), key=lambda j: (parsed[j][1], clip_names[int(idxs[j])]))
        if len(recorder_ids) != 1 or ordered != list(range(len(idxs))):
            violations.append({
                "group_index": int(group_i),
                "first_clip": clip_names[int(idxs[0])],
                "last_clip": clip_names[int(idxs[-1])],
                "n_recorders": int(len(recorder_ids)),
            })
    return {
        "n_groups_checked": int(len(group_indices)),
        "n_chronology_violations": int(len(violations)),
        "example_violations": violations[:10],
    }


def build_base_design(seq: Dict, train_idx: np.ndarray, seed: int) -> Tuple[np.ndarray, Dict]:
    y = seq["y"]
    block_components, _, _, _ = fit_embedding_projection(seq["embeddings"], train_idx, BLOCK_PCA_DIM)
    block_gmm = fit_diag_gmm(block_components[train_idx], k=K, seed=seed)
    block_state_prob = gmm_posteriors(block_components, block_gmm)

    _, env_med, env_mu, env_sd = fit_standardizer(seq["env_numeric"][train_idx])
    env_z = apply_standardizer(seq["env_numeric"], env_med, env_mu, env_sd)
    cat_maps = fit_category_maps([seq["env_cats"][i] for i in train_idx])
    env_cat = one_hot_categories(seq["env_cats"], cat_maps)

    X = np.column_stack([block_state_prob, block_components, env_z, env_cat])
    return X, {
        "n_block_state_features": int(block_state_prob.shape[1]),
        "n_block_pca_features": int(block_components.shape[1]),
        "n_env_numeric_features": int(env_z.shape[1]),
        "n_env_categorical_features": int(env_cat.shape[1]),
        "n_features": int(X.shape[1]),
        "n_positive_groups": int(y.sum()),
    }


def state_ngram_names(k: int) -> List[str]:
    names = [f"s{i}" for i in range(k)]
    names.extend(f"s{i}->s{j}" for i in range(k) for j in range(k))
    names.extend(f"s{i}->s{j}->s{m}" for i in range(k) for j in range(k) for m in range(k))
    return names


def state_ngram_features(group_indices: List[np.ndarray], clip_states: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(group_indices), k + k * k + k * k * k), dtype=np.float32)
    for row_i, idxs in enumerate(group_indices):
        states = clip_states[idxs].astype(np.int64)
        out[row_i, :k] = np.bincount(states, minlength=k) / max(states.size, 1)
        if states.size >= 2:
            bigram = states[:-1] * k + states[1:]
            out[row_i, k:k + k * k] = np.bincount(bigram, minlength=k * k) / (states.size - 1)
        if states.size >= 3:
            trigram = (states[:-2] * k + states[1:-1]) * k + states[2:]
            out[row_i, k + k * k:] = np.bincount(trigram, minlength=k * k * k) / (states.size - 2)
    return out


def transition_stat_names(dim: int) -> List[str]:
    names = []
    for prefix in ["delta_mean", "delta_sd", "delta_abs_mean", "accel_mean", "accel_sd", "accel_abs_mean"]:
        names.extend(f"{prefix}_pc{i:02d}" for i in range(dim))
    names.extend(["delta_norm_mean", "delta_norm_sd", "cosine_mean", "cosine_sd"])
    return names


def transition_stat_features(group_indices: List[np.ndarray], clip_components: np.ndarray) -> np.ndarray:
    dim = clip_components.shape[1]
    out = np.zeros((len(group_indices), dim * 6 + 4), dtype=np.float32)
    for row_i, idxs in enumerate(group_indices):
        E = clip_components[idxs].astype(np.float64, copy=False)
        delta = np.diff(E, axis=0)
        accel = np.diff(E, n=2, axis=0)
        delta_norm = np.linalg.norm(delta, axis=1)
        denom = np.linalg.norm(E[:-1], axis=1) * np.linalg.norm(E[1:], axis=1)
        cosine = np.sum(E[:-1] * E[1:], axis=1) / np.maximum(denom, 1e-12)
        pieces = [
            delta.mean(axis=0),
            delta.std(axis=0),
            np.abs(delta).mean(axis=0),
            accel.mean(axis=0),
            accel.std(axis=0),
            np.abs(accel).mean(axis=0),
            np.asarray([delta_norm.mean(), delta_norm.std(), cosine.mean(), cosine.std()]),
        ]
        out[row_i] = np.concatenate(pieces).astype(np.float32)
    return out


def build_ngram_design(base: Dict, seq: Dict, train_idx: np.ndarray, seed: int) -> Tuple[np.ndarray, List[str], Dict]:
    train_clip_idx = unique_group_clips(seq["group_indices"], train_idx)
    clip_components, _, _, _ = fit_embedding_projection(base["embeddings"], train_clip_idx, CLIP_PCA_DIM)
    clip_gmm = fit_diag_gmm(clip_components[train_clip_idx], k=K, seed=seed)
    clip_states = np.argmax(gmm_posteriors(clip_components, clip_gmm), axis=1).astype(np.int64)

    ngram_X = state_ngram_features(seq["group_indices"], clip_states, K)
    transition_X = transition_stat_features(seq["group_indices"], clip_components)
    names = state_ngram_names(K) + transition_stat_names(CLIP_PCA_DIM)
    X = np.column_stack([ngram_X, transition_X])
    return X, names, {
        "n_train_clips_for_embedding_state_fit": int(train_clip_idx.size),
        "n_state_unigram_features": int(K),
        "n_state_bigram_features": int(K * K),
        "n_state_trigram_features": int(K * K * K),
        "n_continuous_transition_features": int(transition_X.shape[1]),
        "n_ngram_transition_features": int(X.shape[1]),
        "clip_pca_dim": int(CLIP_PCA_DIM),
    }


def fit_predict_logistic(X_all: np.ndarray, y: np.ndarray, train_idx: np.ndarray, seed: int) -> Tuple[np.ndarray, Dict, Dict]:
    _, med, mu, sd = fit_standardizer(X_all[train_idx])
    X_all_z = apply_standardizer(X_all, med, mu, sd)
    X_train, y_train, balance_meta = balance_training_data(
        X_all_z[train_idx],
        y[train_idx],
        "balanced_presence_target",
        seed,
        PRESENCE_TARGET,
    )
    model = fit_weighted_logistic(X_train, y_train, seed=seed)
    probs = predict_logistic_proba(X_all_z, model)
    return probs, model, balance_meta


def top_ngram_lifts(X_ngram: np.ndarray, names: List[str], y: np.ndarray, top_n: int = 40) -> List[Dict]:
    n_state_ngram = K + K * K + K * K * K
    X = X_ngram[:, :n_state_ngram]
    present = y == 1.0
    absent = y == 0.0
    present_mean = X[present].mean(axis=0)
    absent_mean = X[absent].mean(axis=0)
    rows = []
    for i, name in enumerate(names[:n_state_ngram]):
        order = name.count("->") + 1
        diff = float(present_mean[i] - absent_mean[i])
        rows.append({
            "ngram": name,
            "n": int(order),
            "present_mean": float(present_mean[i]),
            "absent_mean": float(absent_mean[i]),
            "difference_present_minus_absent": diff,
            "ratio_present_to_absent": float((present_mean[i] + 1e-9) / (absent_mean[i] + 1e-9)),
        })
    return sorted(rows, key=lambda r: abs(r["difference_present_minus_absent"]), reverse=True)[:top_n]


def plot_metric_comparison(summary: Dict, outpath: str) -> None:
    models = [
        "baseline_50_logistic",
        "embedding_bigram_only_50_logistic",
        "embedding_bigram_transition_50_logistic",
        "embedding_ngram_50_logistic",
    ]
    colors = {
        "baseline_50_logistic": "#4c78a8",
        "embedding_bigram_only_50_logistic": "#72b7b2",
        "embedding_bigram_transition_50_logistic": "#54a24b",
        "embedding_ngram_50_logistic": "#e45756",
    }
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("balanced_accuracy", "Bal. Acc."),
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
    ]
    width, height = 1120, 650
    x0, y0, plot_w, plot_h = 75, 95, 800, 360
    group_w = plot_w / len(metrics)
    bar_w = 20
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">50-Clip Embedding N-Gram Experiment</text>')
    body.append('<text class="small" x="28" y="60">Mean held-out metrics across repeated seeds.</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="38" y="{y + 4:.1f}">{tick:.1f}</text>')
    for j, (key, label) in enumerate(metrics):
        gx = x0 + j * group_w + 14
        for i, model in enumerate(models):
            value = summary[model][key]["mean"]
            h = max(0, min(1, value)) * plot_h
            x = gx + i * (bar_w + 5)
            y = y0 + plot_h - h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[model]}"/>')
        body.append(f'<text class="small" x="{gx - 2:.1f}" y="{y0 + plot_h + 25}">{label}</text>')
    for i, model in enumerate(models):
        x = 650
        y = 24 + i * 22
        body.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors[model]}"/><text class="small" x="{x + 22}" y="{y + 12}">{model}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_bigram_difference(X_ngram: np.ndarray, y: np.ndarray, outpath: str) -> None:
    bigram = X_ngram[:, K:K + K * K].reshape((-1, K, K))
    diff = bigram[y == 1.0].mean(axis=0) - bigram[y == 0.0].mean(axis=0)
    max_abs = max(float(np.max(np.abs(diff))), 1e-9)
    width, height = 760, 760
    x0, y0, cell = 120, 100, 52
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Embedding-State Bigram Difference</text>')
    body.append('<text class="small" x="28" y="60">Present blocks minus absent blocks, using chronological 50-clip embedding-state transitions.</text>')
    for i in range(K):
        body.append(f'<text class="small" x="{x0 + i * cell + 18}" y="{y0 - 12}">to {i}</text>')
        body.append(f'<text class="small" x="{x0 - 54}" y="{y0 + i * cell + 31}">from {i}</text>')
        for j in range(K):
            v = float(diff[i, j])
            intensity = min(abs(v) / max_abs, 1.0)
            if v >= 0:
                r, g, b = 210 - 95 * intensity, 232 - 120 * intensity, 214 - 100 * intensity
            else:
                r, g, b = 246 - 115 * intensity, 214 - 105 * intensity, 213 - 100 * intensity
            body.append(
                f'<rect x="{x0 + j * cell}" y="{y0 + i * cell}" width="{cell - 2}" height="{cell - 2}" '
                f'fill="rgb({int(r)},{int(g)},{int(b)})" stroke="#ffffff"/>'
            )
            body.append(f'<text class="small" x="{x0 + j * cell + 9}" y="{y0 + i * cell + 31}">{v:.3f}</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_top_ngram_lifts(rows: List[Dict], outpath: str) -> None:
    top = rows[:24]
    max_abs = max(abs(r["difference_present_minus_absent"]) for r in top) if top else 1.0
    width, height = 1100, 820
    x0, y0, center_x, row_h = 420, 80, 675, 28
    scale = 320 / max_abs
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Top Embedding-State N-Gram Shifts</text>')
    body.append('<text class="small" x="28" y="60">Positive bars are more common in human-present 50-clip blocks.</text>')
    body.append(f'<line class="axis" x1="{center_x}" y1="{y0 - 12}" x2="{center_x}" y2="{y0 + len(top) * row_h}"/>')
    for i, row in enumerate(top):
        y = y0 + i * row_h
        diff = row["difference_present_minus_absent"]
        bar_w = abs(diff) * scale
        x = center_x if diff >= 0 else center_x - bar_w
        color = "#54a24b" if diff >= 0 else "#e45756"
        body.append(f'<text class="small" x="28" y="{y + 15}">{row["ngram"]}</text>')
        body.append(f'<rect x="{x:.1f}" y="{y}" width="{bar_w:.1f}" height="18" fill="{color}" opacity="0.85"/>')
        label_x = x + bar_w + 6 if diff >= 0 else x - 56
        body.append(f'<text class="small" x="{label_x:.1f}" y="{y + 14}">{diff:+.4f}</text>')
    write_svg(outpath, "".join(body), width, height)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    base = load_base_clip_data()
    seq = build_sequence_with_indices(
        acoustic=base["acoustic"],
        env_numeric=base["env_numeric"],
        y=base["y"],
        env_cats=base["env_cats"],
        clip_names=base["clip_names"],
        embeddings=base["embeddings"],
        group_size=GROUP_SIZE,
    )
    chronology = validate_chronological_groups(base["clip_names"], seq["group_indices"])
    records: List[Dict] = []
    seed_artifacts = {}

    for seed in SEEDS:
        y = seq["y"]
        train_idx, test_idx = stratified_split(y, 0.2, seed)

        X_base, base_meta = build_base_design(seq, train_idx, seed)
        base_probs, _, base_balance = fit_predict_logistic(X_base, y, train_idx, seed)
        records.append(evaluate_probs("baseline_50_logistic", seed, y, train_idx, test_idx, base_probs))

        X_ngram, ngram_names, ngram_meta = build_ngram_design(base, seq, train_idx, seed)
        state_bigram_end = K + K * K
        transition_start = K + K * K + K * K * K
        bigram_cols = np.arange(state_bigram_end)
        bigram_transition_cols = np.concatenate([
            np.arange(state_bigram_end),
            np.arange(transition_start, X_ngram.shape[1]),
        ])

        X_bigram = np.column_stack([X_base, X_ngram[:, bigram_cols]])
        bigram_probs, _, bigram_balance = fit_predict_logistic(X_bigram, y, train_idx, seed)
        records.append(evaluate_probs("embedding_bigram_only_50_logistic", seed, y, train_idx, test_idx, bigram_probs))

        X_bigram_transition = np.column_stack([X_base, X_ngram[:, bigram_transition_cols]])
        bigram_transition_probs, _, bigram_transition_balance = fit_predict_logistic(
            X_bigram_transition,
            y,
            train_idx,
            seed,
        )
        records.append(evaluate_probs(
            "embedding_bigram_transition_50_logistic",
            seed,
            y,
            train_idx,
            test_idx,
            bigram_transition_probs,
        ))

        X_enhanced = np.column_stack([X_base, X_ngram])
        enhanced_probs, enhanced_model, enhanced_balance = fit_predict_logistic(X_enhanced, y, train_idx, seed)
        records.append(evaluate_probs("embedding_ngram_50_logistic", seed, y, train_idx, test_idx, enhanced_probs))

        if seed == 42:
            seed_artifacts = {
                "X_ngram": X_ngram,
                "ngram_names": ngram_names,
                "enhanced_coef": enhanced_model["coef"].tolist(),
                "base_meta": base_meta,
                "ngram_meta": ngram_meta,
                "base_balance": base_balance,
                "bigram_balance": bigram_balance,
                "bigram_transition_balance": bigram_transition_balance,
                "enhanced_balance": enhanced_balance,
                "n_bigram_only_features": int(X_ngram[:, bigram_cols].shape[1]),
                "n_bigram_transition_features": int(X_ngram[:, bigram_transition_cols].shape[1]),
            }

    summary = {
        "experiment": "chronological 50-clip embedding n-grams",
        "group_size": GROUP_SIZE,
        "seeds": SEEDS,
        "block_pca_dim": BLOCK_PCA_DIM,
        "clip_pca_dim": CLIP_PCA_DIM,
        "k_embedding_states": K,
        "presence_target": PRESENCE_TARGET,
        "sequence_meta": seq["meta"],
        "chronology_check": chronology,
        "metric_summary": summarize(records),
        "seed42_feature_meta": {
            "base_meta": seed_artifacts["base_meta"],
            "ngram_meta": seed_artifacts["ngram_meta"],
            "base_balance": seed_artifacts["base_balance"],
            "bigram_balance": seed_artifacts["bigram_balance"],
            "bigram_transition_balance": seed_artifacts["bigram_transition_balance"],
            "enhanced_balance": seed_artifacts["enhanced_balance"],
            "n_bigram_only_features": seed_artifacts["n_bigram_only_features"],
            "n_bigram_transition_features": seed_artifacts["n_bigram_transition_features"],
        },
        "method": [
            "Clips are sorted by recorder and parsed timestamp, then grouped into non-overlapping 50-clip blocks.",
            "Each block keeps the ordered clip indices for within-block transition features.",
            "Clip embeddings are projected to PCA space using training clips only.",
            "A 10-state diagonal GMM fitted on training clip embeddings assigns each clip an embedding-state token.",
            "Within each 50-clip block, normalized unigram, bigram, and trigram counts are computed from those ordered tokens.",
            "Continuous transition features are also computed from adjacent clip PCA embeddings: first differences, second differences, norms, and cosine similarities.",
        ],
    }

    X_ngram = seed_artifacts["X_ngram"]
    ngram_names = seed_artifacts["ngram_names"]
    lift_rows = top_ngram_lifts(X_ngram, ngram_names, seq["y"], top_n=80)

    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUTDIR, "results.json"), "w") as f:
        json.dump(records, f, indent=2)
    write_csv(os.path.join(OUTDIR, "results.csv"), records)
    write_csv(os.path.join(OUTDIR, "top_ngram_lifts_seed42.csv"), lift_rows)

    plot_metric_comparison(summary["metric_summary"], os.path.join(OUTDIR, "metric_comparison.svg"))
    plot_bigram_difference(X_ngram, seq["y"], os.path.join(OUTDIR, "bigram_transition_difference_seed42.svg"))
    plot_top_ngram_lifts(lift_rows, os.path.join(OUTDIR, "top_ngram_lifts_seed42.svg"))

    print(json.dumps({
        "outdir": OUTDIR,
        "chronology_check": chronology,
        "summary": summary["metric_summary"],
        "top_ngram_lifts": lift_rows[:10],
    }, indent=2))


if __name__ == "__main__":
    main()
