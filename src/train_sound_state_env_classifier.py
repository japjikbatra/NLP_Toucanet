import argparse
import csv
import glob
import json
import math
import os
import re
from html import escape
from collections import Counter
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

import hdbscan


ACOUSTIC_COLUMNS = ["Spectral Centroid", "Zero Crossing Rate"]
NUMERIC_ENV_COLUMNS = ["Temperature", "Windspeed", "Precipitation", "Humidity"]
CATEGORICAL_ENV_COLUMNS = ["Weathercode", "Weather Desc", "Time Of Day"]
CLIP_NAME_RE = re.compile(r"Audio_Moth_(\d+)_([0-9]{8})_([0-9]{6})\.wav$", re.IGNORECASE)
EMBEDDING_CLIP_ABS = 10.0


def normalize_clip_name(name: str) -> str:
    base = os.path.basename(str(name).strip())
    stem, _ = os.path.splitext(base)
    return f"{stem}.wav".lower() if stem else ""


def parse_clip_sort_key(clip_name: str) -> Tuple[str, datetime, str]:
    match = CLIP_NAME_RE.match(os.path.basename(clip_name))
    if not match:
        return "unknown", datetime.min, clip_name
    recorder = f"Audio_Moth_{match.group(1)}"
    try:
        ts = datetime.strptime(match.group(2) + match.group(3), "%Y%m%d%H%M%S")
    except ValueError:
        ts = datetime.min
    return recorder, ts, clip_name


def parse_float(value: str) -> float:
    value = str(value).strip()
    if value == "" or value.lower() in {"nan", "none", "unknown"}:
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def human_present_from_sim_type(value: str) -> int:
    value = str(value).strip()
    if value == "" or value == "[]":
        return 0
    return 1


def parse_hour(row: Dict[str, str]) -> float:
    for col in ("Datetime", "Timestamp Local", "Timestamp UTC"):
        raw = str(row.get(col, "")).strip()
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(raw)
            return dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        except ValueError:
            continue
    raw_ts = str(row.get("Timestamp", "")).strip()
    if "_" in raw_ts:
        try:
            dt = datetime.strptime(raw_ts, "%Y%m%d_%H%M%S")
            return dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        except ValueError:
            pass
    return np.nan


def read_dataset(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[str]], List[str], Dict]:
    acoustic_rows = []
    env_numeric_rows = []
    env_categorical_rows = []
    clip_names = []
    labels = []
    skipped = 0
    sim_counter = Counter()

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ACOUSTIC_COLUMNS + NUMERIC_ENV_COLUMNS + CATEGORICAL_ENV_COLUMNS + ["Sim Type"] if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        for row in reader:
            acoustic = [parse_float(row.get(c, "")) for c in ACOUSTIC_COLUMNS]
            env_numeric = [parse_float(row.get(c, "")) for c in NUMERIC_ENV_COLUMNS]
            hour = parse_hour(row)
            if np.isfinite(hour):
                hour_rad = 2.0 * math.pi * hour / 24.0
                env_numeric.extend([math.sin(hour_rad), math.cos(hour_rad)])
            else:
                env_numeric.extend([np.nan, np.nan])

            if not np.isfinite(acoustic).all():
                skipped += 1
                continue

            sim_type = str(row.get("Sim Type", "")).strip()
            sim_counter[sim_type if sim_type else "<blank>"] += 1
            labels.append(human_present_from_sim_type(sim_type))
            acoustic_rows.append(acoustic)
            env_numeric_rows.append(env_numeric)
            env_categorical_rows.append([str(row.get(c, "")).strip() or "<missing>" for c in CATEGORICAL_ENV_COLUMNS])
            clip_names.append(normalize_clip_name(row.get("clip_name", "")))

    meta = {
        "rows_used": int(len(labels)),
        "rows_skipped_missing_acoustics": int(skipped),
        "label_rule": "Sim Type blank or [] => 0/no human presence; any other value => 1/human presence",
        "sim_type_counts_top20": sim_counter.most_common(20),
    }
    return (
        np.asarray(acoustic_rows, dtype=np.float64),
        np.asarray(env_numeric_rows, dtype=np.float64),
        np.asarray(labels, dtype=np.float64),
        env_categorical_rows,
        clip_names,
        meta,
    )


def build_embedding_path_map(embedding_dir: str) -> Dict[str, str]:
    return {
        normalize_clip_name(path): path
        for path in glob.glob(os.path.join(embedding_dir, "*.npz"))
        if normalize_clip_name(path)
    }


def load_clip_embedding(path: str) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    if "segments" not in data:
        raise KeyError(f"{path} missing key 'segments'. Keys: {list(data.keys())}")
    segments = data["segments"].astype(np.float32)
    if segments.ndim != 2:
        raise ValueError(f"{path} segments must be 2D. Got shape {segments.shape}")
    finite = np.isfinite(segments).all(axis=1)
    if not finite.any():
        raise ValueError(f"{path} has no finite embedding rows")
    segments = np.clip(segments[finite], -EMBEDDING_CLIP_ABS, EMBEDDING_CLIP_ABS)
    return segments.mean(axis=0).astype(np.float32)


def load_embeddings_for_clips(clip_names: List[str], path_map: Dict[str, str]) -> np.ndarray:
    first_path = path_map[clip_names[0]]
    first = load_clip_embedding(first_path)
    X = np.empty((len(clip_names), first.shape[0]), dtype=np.float32)
    X[0] = first
    for i, clip_name in enumerate(clip_names[1:], start=1):
        X[i] = load_clip_embedding(path_map[clip_name])
    return X


def mode_category(values: List[str]) -> str:
    if not values:
        return "<missing>"
    return Counter(values).most_common(1)[0][0]


def finite_nanmean(X: np.ndarray, axis: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        out = np.nanmean(X, axis=axis)
    return np.asarray(out)


def aggregate_nonoverlapping_sequences(
    acoustic: np.ndarray,
    env_numeric: np.ndarray,
    y: np.ndarray,
    env_cats: List[List[str]],
    clip_names: List[str],
    embeddings: np.ndarray,
    group_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[str]], List[str], np.ndarray, Dict]:
    by_recorder: Dict[str, List[Tuple[datetime, int]]] = {}
    for i, clip_name in enumerate(clip_names):
        recorder, ts, _ = parse_clip_sort_key(clip_name)
        by_recorder.setdefault(recorder, []).append((ts, i))

    acoustic_groups = []
    env_numeric_groups = []
    y_groups = []
    env_cat_groups = []
    clip_name_groups = []
    embedding_groups = []
    group_rows = []
    dropped_remainder = 0

    for recorder, items in sorted(by_recorder.items()):
        ordered = [idx for _, idx in sorted(items, key=lambda x: (x[0], clip_names[x[1]]))]
        usable = (len(ordered) // group_size) * group_size
        dropped_remainder += len(ordered) - usable
        for start in range(0, usable, group_size):
            idxs = np.asarray(ordered[start:start + group_size], dtype=np.int64)
            labels = y[idxs]
            first_clip = clip_names[int(idxs[0])]
            last_clip = clip_names[int(idxs[-1])]
            acoustic_groups.append(finite_nanmean(acoustic[idxs], axis=0))
            env_numeric_groups.append(finite_nanmean(env_numeric[idxs], axis=0))
            y_groups.append(float(labels.max()))
            env_cat_groups.append([
                mode_category([env_cats[int(i)][col_i] for i in idxs])
                for col_i in range(len(CATEGORICAL_ENV_COLUMNS))
            ])
            clip_name_groups.append(f"{first_clip}..{last_clip}")

            E = embeddings[idxs].astype(np.float64, copy=False)
            emb_mean = E.mean(axis=0)
            emb_std = E.std(axis=0)
            embedding_groups.append(np.concatenate([emb_mean, emb_std], axis=0))
            group_rows.append({
                "recorder": recorder,
                "first_clip": first_clip,
                "last_clip": last_clip,
                "n_clips": int(idxs.size),
                "n_present_clips": int(labels.sum()),
                "human_present": bool(labels.max()),
            })

    meta = {
        "enabled": True,
        "group_size": int(group_size),
        "overlap": 0,
        "unit": "non-overlapping chronological clip blocks per recorder",
        "label_rule": "sequence is human-present if any clip in the block has populated Sim Type",
        "n_input_clips": int(len(y)),
        "n_sequence_groups": int(len(y_groups)),
        "n_dropped_remainder_clips": int(dropped_remainder),
        "n_present_input_clips": int(y.sum()),
        "n_present_sequence_groups": int(np.asarray(y_groups).sum()) if y_groups else 0,
        "n_absent_sequence_groups": int(len(y_groups) - np.asarray(y_groups).sum()) if y_groups else 0,
        "example_groups": group_rows[:20],
    }

    return (
        np.asarray(acoustic_groups, dtype=np.float64),
        np.asarray(env_numeric_groups, dtype=np.float64),
        np.asarray(y_groups, dtype=np.float64),
        env_cat_groups,
        clip_name_groups,
        np.asarray(embedding_groups, dtype=np.float32),
        meta,
    )


def subset_rows(
    acoustic: np.ndarray,
    env_numeric: np.ndarray,
    y: np.ndarray,
    env_cats: List[List[str]],
    clip_names: List[str],
    idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[str]], List[str]]:
    return (
        acoustic[idx],
        env_numeric[idx],
        y[idx],
        [env_cats[int(i)] for i in idx],
        [clip_names[int(i)] for i in idx],
    )


def stratified_split(y: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts = []
    test_parts = []
    for cls in np.unique(y.astype(int)):
        idx = np.where(y.astype(int) == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(idx.size * test_size)))
        test_parts.append(idx[:n_test])
        train_parts.append(idx[n_test:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def upsample_minority(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return X, y, {
            "strategy": "upscale_minority",
            "applied": False,
            "reason": "Only one class present in training data.",
        }

    if pos_idx.size < neg_idx.size:
        minority_idx = pos_idx
        majority_idx = neg_idx
        minority_class = "human_present"
    else:
        minority_idx = neg_idx
        majority_idx = pos_idx
        minority_class = "human_absent"

    extra = rng.choice(minority_idx, size=majority_idx.size - minority_idx.size, replace=True)
    balanced_idx = np.concatenate([majority_idx, minority_idx, extra])
    rng.shuffle(balanced_idx)

    y_bal = y[balanced_idx]
    return X[balanced_idx], y_bal, {
        "strategy": "upscale_minority",
        "applied": True,
        "minority_class": minority_class,
        "before": {
            "human_absent": int(neg_idx.size),
            "human_present": int(pos_idx.size),
        },
        "after": {
            "human_absent": int((y_bal == 0.0).sum()),
            "human_present": int((y_bal == 1.0).sum()),
        },
    }


def downsample_majority(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return X, y, {
            "strategy": "downsample_majority",
            "applied": False,
            "reason": "Only one class present in training data.",
        }

    target = min(pos_idx.size, neg_idx.size)
    pos_keep = rng.choice(pos_idx, size=target, replace=False) if pos_idx.size > target else pos_idx
    neg_keep = rng.choice(neg_idx, size=target, replace=False) if neg_idx.size > target else neg_idx
    balanced_idx = np.concatenate([neg_keep, pos_keep])
    rng.shuffle(balanced_idx)
    y_bal = y[balanced_idx]
    return X[balanced_idx], y_bal, {
        "strategy": "downsample_majority",
        "applied": True,
        "target_per_class": int(target),
        "before": {
            "human_absent": int(neg_idx.size),
            "human_present": int(pos_idx.size),
        },
        "after": {
            "human_absent": int((y_bal == 0.0).sum()),
            "human_present": int((y_bal == 1.0).sum()),
        },
    }


def balance_to_presence_target(X: np.ndarray, y: np.ndarray, seed: int, target: int) -> Tuple[np.ndarray, np.ndarray, Dict]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return X, y, {
            "strategy": "balanced_presence_target",
            "applied": False,
            "reason": "Only one class present in training data.",
            "presence_target": int(target),
        }

    pos_keep = pos_idx if pos_idx.size == target else rng.choice(pos_idx, size=target, replace=pos_idx.size < target)
    neg_keep = neg_idx if neg_idx.size == target else rng.choice(neg_idx, size=target, replace=neg_idx.size < target)
    balanced_idx = np.concatenate([neg_keep, pos_keep])
    rng.shuffle(balanced_idx)
    y_bal = y[balanced_idx]
    return X[balanced_idx], y_bal, {
        "strategy": "balanced_presence_target",
        "applied": True,
        "presence_target": int(target),
        "before": {
            "human_absent": int(neg_idx.size),
            "human_present": int(pos_idx.size),
        },
        "after": {
            "human_absent": int((y_bal == 0.0).sum()),
            "human_present": int((y_bal == 1.0).sum()),
        },
        "human_present_was_upscaled": bool(pos_idx.size < target),
        "human_absent_was_downsampled": bool(neg_idx.size > target),
    }


def balance_training_data(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str,
    seed: int,
    presence_target: int,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    if strategy == "upscale_minority":
        return upsample_minority(X, y, seed)
    if strategy == "downsample_majority":
        return downsample_majority(X, y, seed)
    if strategy == "balanced_presence_target":
        return balance_to_presence_target(X, y, seed, presence_target)
    return X, y, {
        "strategy": "none",
        "applied": False,
        "before": {
            "human_absent": int((y == 0.0).sum()),
            "human_present": int((y == 1.0).sum()),
        },
        "after": {
            "human_absent": int((y == 0.0).sum()),
            "human_present": int((y == 1.0).sum()),
        },
    }


def impute_and_standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    mu = Xi.mean(axis=0)
    sd = Xi.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xi - mu) / sd, med, sd


def impute_and_standardize_apply(X: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xi = np.where(np.isfinite(X), X, med)
    return (Xi - mu) / sd


def fit_standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    mu = Xi.mean(axis=0)
    sd = Xi.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xi - mu) / sd, med, mu, sd


def apply_standardizer(X: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xi = np.where(np.isfinite(X), X, med)
    return (Xi - mu) / sd


def fit_embedding_projection(
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    n_components: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_all = np.nan_to_num(embeddings.astype(np.float64, copy=False), nan=0.0, posinf=EMBEDDING_CLIP_ABS, neginf=-EMBEDDING_CLIP_ABS)
    X_train = X_all[train_idx]
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xz_train = np.nan_to_num((X_train - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    cov = (Xz_train.T @ Xz_train) / max(Xz_train.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    use_dim = min(int(n_components), embeddings.shape[1], embeddings.shape[0])
    components = eigvecs[:, order[:use_dim]].astype(np.float32)
    projected = np.nan_to_num((X_all - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0) @ components
    return projected.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32), components


def fit_category_maps(rows: List[List[str]], max_levels: int = 25) -> List[Dict[str, int]]:
    maps = []
    arr = list(zip(*rows))
    for values in arr:
        counts = Counter(values)
        kept = [v for v, _ in counts.most_common(max_levels)]
        maps.append({v: i for i, v in enumerate(kept)})
    return maps


def one_hot_categories(rows: List[List[str]], maps: List[Dict[str, int]]) -> np.ndarray:
    n = len(rows)
    width = sum(len(m) + 1 for m in maps)
    X = np.zeros((n, width), dtype=np.float64)
    offset = 0
    for col_i, mapping in enumerate(maps):
        other_i = len(mapping)
        for row_i, row in enumerate(rows):
            X[row_i, offset + mapping.get(row[col_i], other_i)] = 1.0
        offset += len(mapping) + 1
    return X


def kmeans_plus_plus_init(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    centers[0] = X[rng.integers(X.shape[0])]
    closest = np.sum((X - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        probs = closest / max(closest.sum(), 1e-12)
        centers[i] = X[rng.choice(X.shape[0], p=probs)]
        closest = np.minimum(closest, np.sum((X - centers[i]) ** 2, axis=1))
    return centers


def fit_diag_gmm(X: np.ndarray, k: int, seed: int, max_iter: int = 80, sample_size: int = 200_000) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if X.shape[0] > sample_size:
        fit_idx = rng.choice(X.shape[0], size=sample_size, replace=False)
        X_fit = X[fit_idx]
    else:
        X_fit = X

    means = kmeans_plus_plus_init(X_fit, k, seed)
    var_floor = 1e-4
    weights = np.full(k, 1.0 / k, dtype=np.float64)
    variances = np.tile(np.var(X_fit, axis=0) + var_floor, (k, 1))

    for _ in range(12):
        d2 = ((X_fit[:, None, :] - means[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        for j in range(k):
            mask = labels == j
            if mask.any():
                means[j] = X_fit[mask].mean(axis=0)

    prev_ll = -np.inf
    for _ in range(max_iter):
        log_prob = diag_gmm_log_prob(X_fit, means, variances, weights)
        max_log = np.max(log_prob, axis=1, keepdims=True)
        resp = np.exp(log_prob - max_log)
        resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-12)

        nk = resp.sum(axis=0) + 1e-8
        weights = nk / nk.sum()
        means = (resp.T @ X_fit) / nk[:, None]
        second = (resp.T @ (X_fit ** 2)) / nk[:, None]
        variances = np.maximum(second - means ** 2, var_floor)

        ll = float(np.sum(max_log[:, 0] + np.log(np.maximum(np.exp(log_prob - max_log).sum(axis=1), 1e-12))))
        if abs(ll - prev_ll) < 1e-3 * (1.0 + abs(prev_ll)):
            break
        prev_ll = ll

    return {"means": means, "variances": variances, "weights": weights}


def diag_gmm_log_prob(X: np.ndarray, means: np.ndarray, variances: np.ndarray, weights: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    log_det = np.sum(np.log(variances), axis=1)
    maha = np.sum(((X[:, None, :] - means[None, :, :]) ** 2) / variances[None, :, :], axis=2)
    return np.log(weights + 1e-12)[None, :] - 0.5 * (d * math.log(2.0 * math.pi) + log_det[None, :] + maha)


def gmm_posteriors(X: np.ndarray, model: Dict[str, np.ndarray]) -> np.ndarray:
    log_prob = diag_gmm_log_prob(X, model["means"], model["variances"], model["weights"])
    max_log = np.max(log_prob, axis=1, keepdims=True)
    prob = np.exp(log_prob - max_log)
    prob /= np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
    return prob


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_weighted_logistic(X: np.ndarray, y: np.ndarray, seed: int, epochs: int = 500, lr: float = 0.05, l2: float = 1e-4) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    Xb = np.column_stack([np.ones(X.shape[0]), X])
    w = rng.normal(0.0, 0.01, size=Xb.shape[1])
    pos = max(float(y.sum()), 1.0)
    neg = max(float((1.0 - y).sum()), 1.0)
    sample_weight = np.where(y == 1.0, 0.5 / pos, 0.5 / neg) * y.size

    m = np.zeros_like(w)
    v = np.zeros_like(w)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    for t in range(1, epochs + 1):
        p = sigmoid(Xb @ w)
        grad = (Xb.T @ ((p - y) * sample_weight)) / Xb.shape[0]
        grad[1:] += l2 * w[1:]
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return {"coef": w[1:], "intercept": np.asarray([w[0]])}


def predict_logistic_proba(X: np.ndarray, model: Dict[str, np.ndarray]) -> np.ndarray:
    return sigmoid(X @ model["coef"] + float(model["intercept"][0]))


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, score.size + 1)
    pos = y == 1.0
    n_pos = float(pos.sum())
    n_neg = float((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> Tuple[float, float]:
    thresholds = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 99)))
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        pred = score >= t
        tp = float(((pred == 1) & (y == 1)).sum())
        fp = float(((pred == 1) & (y == 0)).sum())
        fn = float(((pred == 0) & (y == 1)).sum())
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def classification_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> Dict:
    pred = score >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "roc_auc": roc_auc(y, score),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def roc_curve_points(y: np.ndarray, score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    thresholds = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 300)))
    thresholds = np.concatenate([[np.inf], thresholds[::-1], [-np.inf]])
    tpr = []
    fpr = []
    pos = max(int((y == 1.0).sum()), 1)
    neg = max(int((y == 0.0).sum()), 1)
    for t in thresholds:
        pred = score >= t
        tp = ((pred == 1) & (y == 1.0)).sum()
        fp = ((pred == 1) & (y == 0.0)).sum()
        tpr.append(float(tp / pos))
        fpr.append(float(fp / neg))
    return np.asarray(fpr), np.asarray(tpr)


def svg_header(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        '<style>'
        'text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;fill:#17202a}'
        '.title{font-size:20px;font-weight:700}.label{font-size:12px}.small{font-size:11px;fill:#566573}'
        '.axis{stroke:#85929e;stroke-width:1}.grid{stroke:#e5e8e8;stroke-width:1}'
        '</style>'
    )


def write_svg(path: str, body: str, width: int = 820, height: int = 520) -> None:
    with open(path, "w") as f:
        f.write(svg_header(width, height) + body + "</svg>\n")


def plot_class_balance(before: Dict, after: Dict, outpath: str) -> None:
    width, height = 760, 420
    margin_l, base_y, bar_w, gap = 90, 330, 74, 70
    max_count = max(list(before.values()) + list(after.values()) + [1])
    colors = {"human_absent": "#4c78a8", "human_present": "#f58518"}
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="32" y="38">Class Balance Before and After Resampling</text>')
    for group_i, (label, counts) in enumerate([("Original train", before), ("Resampled train", after)]):
        x0 = margin_l + group_i * 300
        body.append(f'<text class="label" x="{x0 + 20}" y="370">{escape(label)}</text>')
        for class_i, key in enumerate(["human_absent", "human_present"]):
            count = int(counts.get(key, 0))
            h = 250 * count / max_count
            x = x0 + class_i * (bar_w + gap)
            y = base_y - h
            body.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[key]}"/>')
            body.append(f'<text class="small" x="{x}" y="{y - 8:.1f}">{count:,}</text>')
            body.append(f'<text class="small" x="{x - 4}" y="350">{escape(key.replace("_", " "))}</text>')
    body.append(f'<line class="axis" x1="60" y1="{base_y}" x2="700" y2="{base_y}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_metric_bars(metrics: Dict, outpath: str) -> None:
    width, height = 820, 460
    keys = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    labels = ["Accuracy", "Balanced Acc.", "Precision", "Recall", "Specificity", "F1", "ROC-AUC"]
    x0, y0, plot_w, plot_h = 80, 80, 680, 280
    bar_gap = 18
    bar_w = (plot_w - bar_gap * (len(keys) - 1)) / len(keys)
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="32" y="40">Test Metrics</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="42" y="{y + 4:.1f}">{tick:.1f}</text>')
    for i, (key, label) in enumerate(zip(keys, labels)):
        val = float(metrics.get(key, 0.0))
        h = max(0.0, min(1.0, val)) * plot_h
        x = x0 + i * (bar_w + bar_gap)
        y = y0 + plot_h - h
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#54a24b"/>')
        body.append(f'<text class="small" x="{x:.1f}" y="{y - 8:.1f}">{val:.3f}</text>')
        body.append(f'<text class="small" transform="translate({x + 8:.1f},388) rotate(35)">{escape(label)}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def plot_confusion_matrix(cm: Dict, outpath: str) -> None:
    width, height = 620, 500
    cells = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    max_v = max(max(row) for row in cells) or 1
    labels = [["TN", "FP"], ["FN", "TP"]]
    x0, y0, cell = 170, 105, 135
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="32" y="42">Confusion Matrix at Selected Threshold</text>')
    body.append('<text class="label" x="224" y="82">Predicted absent</text><text class="label" x="354" y="82">Predicted present</text>')
    body.append('<text class="label" x="36" y="180">Actual absent</text><text class="label" x="36" y="314">Actual present</text>')
    for r in range(2):
        for c in range(2):
            v = int(cells[r][c])
            intensity = int(245 - 170 * (v / max_v))
            color = f"rgb({intensity},{intensity + 8},{245})"
            x = x0 + c * cell
            y = y0 + r * cell
            body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
            body.append(f'<text class="label" x="{x + 52}" y="{y + 58}">{labels[r][c]}</text>')
            body.append(f'<text class="title" x="{x + 28}" y="{y + 92}">{v:,}</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_roc(fpr: np.ndarray, tpr: np.ndarray, auc: float, outpath: str) -> None:
    width, height = 620, 560
    x0, y0, plot_w, plot_h = 85, 70, 440, 390
    points = []
    for x, y in zip(fpr, tpr):
        px = x0 + x * plot_w
        py = y0 + plot_h - y * plot_h
        points.append(f"{px:.1f},{py:.1f}")
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append(f'<text class="title" x="32" y="40">ROC Curve (AUC={auc:.3f})</text>')
    for tick in np.linspace(0, 1, 6):
        x = x0 + tick * plot_w
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + plot_h}"/>')
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="{x - 8:.1f}" y="{y0 + plot_h + 24}">{tick:.1f}</text>')
        body.append(f'<text class="small" x="52" y="{y + 4:.1f}">{tick:.1f}</text>')
    body.append(f'<line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0}" stroke="#b0b7c3" stroke-dasharray="5 5"/>')
    body.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#e45756" stroke-width="3"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append(f'<text class="label" x="240" y="520">False positive rate</text>')
    body.append(f'<text class="label" transform="translate(22,290) rotate(-90)">True positive rate</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_state_present_rates(state_summary: List[Dict], outpath: str) -> None:
    width, height = 820, 480
    x0, y0, plot_w, plot_h = 75, 75, 690, 300
    max_rate = max([float(s["human_present_rate"]) for s in state_summary] + [1e-6])
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="32" y="42">Human-Presence Rate by Sound State</text>')
    bar_w = plot_w / len(state_summary) * 0.7
    step = plot_w / len(state_summary)
    for i, s in enumerate(state_summary):
        rate = float(s["human_present_rate"])
        h = rate / max_rate * plot_h
        x = x0 + i * step + step * 0.15
        y = y0 + plot_h - h
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#b279a2"/>')
        body.append(f'<text class="small" x="{x:.1f}" y="{y - 7:.1f}">{rate:.3f}</text>')
        body.append(f'<text class="small" x="{x + bar_w / 2 - 4:.1f}" y="{y0 + plot_h + 22}">{int(s["state"])}</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append(f'<text class="label" x="360" y="438">Sound state</text>')
    body.append(f'<text class="label" transform="translate(24,285) rotate(-90)">Presence rate</text>')
    write_svg(outpath, "".join(body), width, height)


def plot_score_histogram(y: np.ndarray, score: np.ndarray, outpath: str) -> None:
    width, height = 820, 470
    bins = np.linspace(0.0, 1.0, 31)
    absent, _ = np.histogram(score[y == 0.0], bins=bins, density=True)
    present, _ = np.histogram(score[y == 1.0], bins=bins, density=True)
    max_v = max(absent.max(initial=0.0), present.max(initial=0.0), 1e-6)
    x0, y0, plot_w, plot_h = 75, 75, 690, 300
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="32" y="42">Predicted Probability Distribution on Test Set</text>')
    body.append('<rect x="560" y="42" width="14" height="14" fill="#4c78a8"/><text class="small" x="582" y="54">Absent</text>')
    body.append('<rect x="645" y="42" width="14" height="14" fill="#f58518"/><text class="small" x="667" y="54">Present</text>')
    bar_w = plot_w / (len(bins) - 1)
    for i in range(len(bins) - 1):
        x = x0 + i * bar_w
        for vals, color, dx in [(absent, "#4c78a8", 0.0), (present, "#f58518", bar_w * 0.45)]:
            h = vals[i] / max_v * plot_h
            body.append(f'<rect x="{x + dx:.1f}" y="{y0 + plot_h - h:.1f}" width="{bar_w * 0.42:.1f}" height="{h:.1f}" fill="{color}" opacity="0.78"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    body.append(f'<text class="label" x="325" y="430">Predicted probability of human presence</text>')
    write_svg(outpath, "".join(body), width, height)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="bioacoustics_dataset.csv")
    ap.add_argument("--out_dir", default="sound_state_env_classifier_outputs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--balance_strategy", choices=["balanced_presence_target", "downsample_majority", "upscale_minority", "none"], default="balanced_presence_target")
    ap.add_argument("--presence_target", type=int, default=1200)
    ap.add_argument("--embedding_dir", default="raw_segments_per_clip")
    ap.add_argument("--embedding_pca_dim", type=int, default=32)
    ap.add_argument("--sequence_group_size", type=int, default=1,
                    help="If >1, concatenate clips into non-overlapping chronological blocks of this many clips per recorder.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    acoustic, env_numeric, y, env_cats, clip_names, data_meta = read_dataset(args.csv)

    embeddings = None
    embedding_components = None
    embedding_mu = np.asarray([], dtype=np.float32)
    embedding_sd = np.asarray([], dtype=np.float32)
    embedding_projection = np.asarray([], dtype=np.float32)
    embedding_meta = {
        "used": False,
        "embedding_dir": args.embedding_dir,
    }
    if args.embedding_dir and os.path.isdir(args.embedding_dir):
        path_map = build_embedding_path_map(args.embedding_dir)
        matched_idx = np.asarray([i for i, clip_name in enumerate(clip_names) if clip_name in path_map], dtype=np.int64)
        if matched_idx.size > 0:
            acoustic, env_numeric, y, env_cats, clip_names = subset_rows(
                acoustic,
                env_numeric,
                y,
                env_cats,
                clip_names,
                matched_idx,
            )
            embeddings = load_embeddings_for_clips(clip_names, path_map)
            embedding_meta = {
                "used": True,
                "embedding_dir": args.embedding_dir,
                "embedding_files_seen": int(len(path_map)),
                "rows_after_embedding_join": int(len(y)),
                "rows_without_embeddings_dropped": int(data_meta["rows_used"] - len(y)),
                "embedding_dim": int(embeddings.shape[1]),
                "embedding_value_clip_abs": EMBEDDING_CLIP_ABS,
                "embedding_reduction": f"PCA components fitted on training embeddings, n_components={args.embedding_pca_dim}",
            }
        else:
            embedding_meta["reason"] = "No CSV clip names matched embedding files."

    sequence_meta = {"enabled": False}
    if args.sequence_group_size > 1:
        if embeddings is None:
            raise ValueError("--sequence_group_size > 1 requires --embedding_dir so clip embeddings can be concatenated.")
        acoustic, env_numeric, y, env_cats, clip_names, embeddings, sequence_meta = aggregate_nonoverlapping_sequences(
            acoustic=acoustic,
            env_numeric=env_numeric,
            y=y,
            env_cats=env_cats,
            clip_names=clip_names,
            embeddings=embeddings,
            group_size=args.sequence_group_size,
        )
        embedding_meta["sequence_group_embedding"] = f"mean and standard deviation of {args.sequence_group_size} chronological clip embeddings, concatenated before PCA"

    train_idx, test_idx = stratified_split(y, args.test_size, args.seed)

    if embeddings is not None:
        embedding_components, embedding_mu, embedding_sd, embedding_projection = fit_embedding_projection(
            embeddings=embeddings,
            train_idx=train_idx,
            n_components=args.embedding_pca_dim,
        )
        acoustic_med = np.asarray([], dtype=np.float32)
        acoustic_mu = np.asarray([], dtype=np.float32)
        acoustic_sd = np.asarray([], dtype=np.float32)
        X_state_source = embedding_components
        state_source_columns = [f"embedding_pc_{i}" for i in range(embedding_components.shape[1])]
    else:
        acoustic_train_z, acoustic_med, acoustic_mu, acoustic_sd = fit_standardizer(acoustic[train_idx])
        acoustic_all_z = apply_standardizer(acoustic, acoustic_med, acoustic_mu, acoustic_sd)
        X_state_source = acoustic_all_z
        state_source_columns = ACOUSTIC_COLUMNS

    #GMM
    #gmm = fit_diag_gmm(X_state_source[train_idx], k=args.k, seed=args.seed)
    #state_prob = gmm_posteriors(X_state_source, gmm)
    #state_id = np.argmax(state_prob, axis=1)

    # HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=50,
        min_samples=10,
        prediction_data=True
    )

    # Fit ONLY on training data
    clusterer.fit(X_state_source[train_idx])

    n_samples = X_state_source.shape[0]

    # -------------------------
    # Soft membership (TRAIN ONLY)
    # -------------------------
    train_membership = hdbscan.all_points_membership_vectors(clusterer)

    n_clusters = train_membership.shape[1]

    state_prob = np.zeros((n_samples, n_clusters), dtype=np.float64)
    state_prob[train_idx] = train_membership

    # -------------------------
    # Hard labels (TRAIN + PREDICT TEST)
    # -------------------------
    state_id = np.full(n_samples, -1, dtype=int)

    # training labels
    state_id[train_idx] = clusterer.labels_

    # test prediction
    test_idx = np.setdiff1d(np.arange(n_samples), train_idx)

    if test_idx.size > 0:
        pred_labels, strengths = hdbscan.approximate_predict(
            clusterer,
            X_state_source[test_idx]
        )
        state_id[test_idx] = pred_labels

    env_train_z, env_med, env_mu, env_sd = fit_standardizer(env_numeric[train_idx])
    env_all_z = apply_standardizer(env_numeric, env_med, env_mu, env_sd)
    cat_maps = fit_category_maps([env_cats[i] for i in train_idx])
    env_cat_all = one_hot_categories(env_cats, cat_maps)

    if embedding_components is not None:
        X_all = np.column_stack([state_prob, embedding_components, env_all_z, env_cat_all])
    else:
        X_all = np.column_stack([state_prob, env_all_z, env_cat_all])
    clf_train_z, clf_med, clf_mu, clf_sd = fit_standardizer(X_all[train_idx])
    X_clf_all_z = apply_standardizer(X_all, clf_med, clf_mu, clf_sd)

    X_train_for_clf = X_clf_all_z[train_idx]
    y_train_for_clf = y[train_idx]
    X_train_for_clf, y_train_for_clf, balance_meta = balance_training_data(
        X_train_for_clf,
        y_train_for_clf,
        args.balance_strategy,
        args.seed,
        args.presence_target,
    )

    clf = fit_weighted_logistic(X_train_for_clf, y_train_for_clf, seed=args.seed)
    train_score = predict_logistic_proba(X_clf_all_z[train_idx], clf)
    test_score = predict_logistic_proba(X_clf_all_z[test_idx], clf)
    threshold, _ = best_f1_threshold(y[train_idx], train_score)

    metrics = {
        "train": classification_metrics(y[train_idx], train_score, threshold),
        "test": classification_metrics(y[test_idx], test_score, threshold),
    }

    #state_counts = np.bincount(state_id, minlength=args.k)
    #n_clusters = state_prob.shape[1]
    #state_counts = np.bincount(state_id, minlength=n_clusters)

    #present_state_counts = np.bincount(state_id[y == 1.0].astype(int), minlength=n_clusters) #np.bincount(state_id[y == 1], minlength=args.k)
    #absent_state_counts = np.bincount(state_id[y == 0.0].astype(int), minlength=n_clusters) #np.bincount(state_id[y == 0], minlength=args.k)
    
    n_clusters = state_prob.shape[1]

    valid_mask = state_id >= 0

    state_counts = np.bincount(state_id[valid_mask], minlength=n_clusters)

    present_state_counts = np.bincount(
        state_id[(y == 1.0) & valid_mask].astype(int),
        minlength=n_clusters
    )

    absent_state_counts = np.bincount(
        state_id[(y == 0.0) & valid_mask].astype(int),
        minlength=n_clusters
    )

    state_summary = []
    for s in range(n_clusters):#for s in range(args.k):
        total = int(state_counts[s])
        state_summary.append({
            "state": s,
            "n_rows": total,
            "occupancy": float(total / max(len(y), 1)),
            "human_present_rate": float(present_state_counts[s] / max(total, 1)),
            "n_human_present": int(present_state_counts[s]),
            "n_human_absent": int(absent_state_counts[s]),
        })

    feature_names = (
        [f"sound_state_prob_{i}" for i in range(state_prob.shape[1])]#[f"sound_state_prob_{i}" for i in range(args.k)]
        + ([f"embedding_pc_{i}" for i in range(embedding_components.shape[1])] if embedding_components is not None else [])
        + NUMERIC_ENV_COLUMNS
        + ["hour_sin", "hour_cos"]
    )
    for col, mapping in zip(CATEGORICAL_ENV_COLUMNS, cat_maps):
        inv = sorted(mapping, key=mapping.get)
        feature_names.extend([f"{col}={v}" for v in inv])
        feature_names.append(f"{col}=<other>")

    summary = {
        "n_clusters_sound_states": int(n_clusters),#"k_sound_states": int(args.k),
        "n_rows": int(len(y)),
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "class_counts": {
            "human_absent": int((y == 0).sum()),
            "human_present": int((y == 1).sum()),
        },
        "state_source_columns": state_source_columns,
        "embedding_features": embedding_meta,
        "sequence_grouping": sequence_meta,
        "classifier_inputs": {
            "sound_state_features": "GMM posterior probabilities for k=10 sound states",
            "embedding_features": "PCA-reduced clip-level audio embeddings from raw_segments_per_clip" if embedding_components is not None else None,
            "numeric_environmental_columns": NUMERIC_ENV_COLUMNS + ["hour_sin", "hour_cos"],
            "categorical_environmental_columns": CATEGORICAL_ENV_COLUMNS,
            "excluded_to_avoid_label_leakage": ["Sim Type", "Sim Relative Time", "Human Activity", "Human Activity Score"],
        },
        "class_balance_handling": balance_meta,
        "metrics": metrics,
        "state_summary": state_summary,
        "data_meta": data_meta,
    }

    viz_dir = os.path.join(args.out_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    fpr, tpr = roc_curve_points(y[test_idx], test_score)
    plot_class_balance(
        balance_meta.get("before", {}),
        balance_meta.get("after", {}),
        os.path.join(viz_dir, "class_balance.svg"),
    )
    plot_metric_bars(metrics["test"], os.path.join(viz_dir, "test_metrics.svg"))
    plot_confusion_matrix(metrics["test"]["confusion_matrix"], os.path.join(viz_dir, "confusion_matrix.svg"))
    plot_roc(fpr, tpr, metrics["test"]["roc_auc"], os.path.join(viz_dir, "roc_curve.svg"))
    plot_state_present_rates(state_summary, os.path.join(viz_dir, "state_human_present_rates.svg"))
    plot_score_histogram(y[test_idx], test_score, os.path.join(viz_dir, "test_score_histogram.svg"))
    summary["visualizations"] = {
        "class_balance": os.path.join(viz_dir, "class_balance.svg"),
        "test_metrics": os.path.join(viz_dir, "test_metrics.svg"),
        "confusion_matrix": os.path.join(viz_dir, "confusion_matrix.svg"),
        "roc_curve": os.path.join(viz_dir, "roc_curve.svg"),
        "state_human_present_rates": os.path.join(viz_dir, "state_human_present_rates.svg"),
        "test_score_histogram": os.path.join(viz_dir, "test_score_histogram.svg"),
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        os.path.join(args.out_dir, "model.npz"),
        acoustic_median=acoustic_med,
        acoustic_mean=acoustic_mu,
        acoustic_std=acoustic_sd,
        gmm_means=np.array([]), #gmm["means"],
        gmm_variances=np.array([]), #gmm["variances"],
        gmm_weights=np.array([]), #gmm["weights"],
        embedding_mean=embedding_mu,
        embedding_std=embedding_sd,
        embedding_projection=embedding_projection,
        classifier_feature_median=clf_med,
        classifier_feature_mean=clf_mu,
        classifier_feature_std=clf_sd,
        classifier_coef=clf["coef"],
        classifier_intercept=clf["intercept"],
        threshold=np.asarray([threshold]),
        feature_names=np.asarray(feature_names, dtype=str),
    )

    with open(os.path.join(args.out_dir, "category_maps.json"), "w") as f:
        json.dump({col: mapping for col, mapping in zip(CATEGORICAL_ENV_COLUMNS, cat_maps)}, f, indent=2)

    print(json.dumps({
        "out_dir": args.out_dir,
        "class_counts": summary["class_counts"],
        "test_metrics": metrics["test"],
    }, indent=2))


if __name__ == "__main__":
    main()
