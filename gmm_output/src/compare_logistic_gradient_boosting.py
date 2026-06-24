import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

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
    subset_rows,
    stratified_split,
)


OUTDIR = "gradient_boosting_sequence50_comparison"
CSV_PATH = "bioacoustics_dataset.csv"
EMBEDDING_DIR = "raw_segments_per_clip"
SEEDS = [0, 1, 2, 3, 4, 42]
PCA_DIM = 32
K = 10
GROUP_SIZE = 50
PRESENCE_TARGET = 1200


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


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


@dataclass
class TreeNode:
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None


class RegressionTree:
    def __init__(
        self,
        max_depth: int = 2,
        min_leaf: int = 25,
        n_thresholds: int = 16,
        feature_subsample: float = 0.75,
        random_state: int = 0,
    ):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_thresholds = n_thresholds
        self.feature_subsample = feature_subsample
        self.rng = np.random.default_rng(random_state)
        self.root: Optional[TreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionTree":
        self.root = self._fit_node(X, y, depth=0)
        return self

    def _fit_node(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        value = float(y.mean()) if y.size else 0.0
        if depth >= self.max_depth or y.size < 2 * self.min_leaf or float(y.var()) < 1e-12:
            return TreeNode(value=value)

        n_features = X.shape[1]
        n_try = max(1, int(round(n_features * self.feature_subsample)))
        feature_ids = self.rng.choice(n_features, size=n_try, replace=False)
        parent_sse = float(((y - value) ** 2).sum())
        best = None

        for feature in feature_ids:
            x = X[:, feature]
            if not np.isfinite(x).all() or float(x.max() - x.min()) < 1e-9:
                continue
            thresholds = np.unique(np.quantile(x, np.linspace(0.05, 0.95, self.n_thresholds)))
            for threshold in thresholds:
                left_mask = x <= threshold
                n_left = int(left_mask.sum())
                n_right = int(y.size - n_left)
                if n_left < self.min_leaf or n_right < self.min_leaf:
                    continue
                y_left = y[left_mask]
                y_right = y[~left_mask]
                left_sse = float((y_left * y_left).sum() - (y_left.sum() ** 2) / n_left)
                right_sse = float((y_right * y_right).sum() - (y_right.sum() ** 2) / n_right)
                loss = left_sse + right_sse
                if best is None or loss < best[0]:
                    best = (loss, int(feature), float(threshold), left_mask)

        if best is None or best[0] >= parent_sse - 1e-12:
            return TreeNode(value=value)

        _, feature, threshold, left_mask = best
        left = self._fit_node(X[left_mask], y[left_mask], depth + 1)
        right = self._fit_node(X[~left_mask], y[~left_mask], depth + 1)
        return TreeNode(value=value, feature=feature, threshold=threshold, left=left, right=right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Tree has not been fit.")
        out = np.empty(X.shape[0], dtype=np.float64)
        for i in range(X.shape[0]):
            out[i] = self._predict_one(X[i], self.root)
        return out

    def _predict_one(self, x: np.ndarray, node: TreeNode) -> float:
        if node.feature < 0 or node.left is None or node.right is None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)


class GradientBoostedTrees:
    def __init__(
        self,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        min_leaf: int = 25,
        feature_subsample: float = 0.75,
        random_state: int = 0,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.feature_subsample = feature_subsample
        self.random_state = random_state
        self.base_logit = 0.0
        self.trees: List[RegressionTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedTrees":
        rng = np.random.default_rng(self.random_state)
        pos_rate = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        self.base_logit = float(np.log(pos_rate / (1.0 - pos_rate)))
        raw = np.full(y.shape[0], self.base_logit, dtype=np.float64)
        self.trees = []
        for i in range(self.n_estimators):
            p = sigmoid(raw)
            residual = y - p
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_leaf=self.min_leaf,
                feature_subsample=self.feature_subsample,
                random_state=int(rng.integers(0, 2**31 - 1)),
            ).fit(X, residual)
            update = tree.predict(X)
            raw += self.learning_rate * update
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(X.shape[0], self.base_logit, dtype=np.float64)
        for tree in self.trees:
            raw += self.learning_rate * tree.predict(X)
        return sigmoid(raw)


def build_sequence_dataset() -> Dict:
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
        group_size=GROUP_SIZE,
    )
    return {
        "env_numeric": env_numeric,
        "y": y,
        "env_cats": env_cats,
        "embeddings": embeddings,
        "sequence_meta": sequence_meta,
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


def evaluate_model(name: str, seed: int, prepared: Dict, train_score: np.ndarray, test_score: np.ndarray) -> Dict:
    y = prepared["y"]
    train_idx = prepared["train_idx"]
    test_idx = prepared["test_idx"]
    threshold, _ = best_f1_threshold(y[train_idx], train_score)
    metrics = classification_metrics(y[test_idx], test_score, threshold)
    record = {
        "model": name,
        "seed": seed,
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


def summarize(records: List[Dict]) -> Dict:
    metrics = ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "f1", "accuracy", "specificity"]
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for model in sorted({r["model"] for r in records}):
        rows = [r for r in records if r["model"] == model]
        out[model] = {}
        for metric in metrics:
            vals = np.asarray([r[metric] for r in rows], dtype=np.float64)
            out[model][metric] = {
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


def plot_model_comparison(summary: Dict, outpath: str) -> None:
    width, height = 980, 600
    x0, y0, plot_w, plot_h = 80, 80, 820, 350
    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("balanced_accuracy", "Bal. Acc."),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ]
    models = ["logistic", "gradient_boosting"]
    colors = {"logistic": "#4c78a8", "gradient_boosting": "#e45756"}
    group_w = plot_w / len(metrics)
    bar_w = 42
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']
    body.append('<text class="title" x="28" y="38">Logistic vs Gradient Boosting, 50-Clip Sequence Model</text>')
    body.append('<text class="small" x="28" y="58">Mean test metrics across repeated seeds; whiskers show +/- 1 std.</text>')
    for tick in np.linspace(0, 1, 6):
        y = y0 + plot_h - tick * plot_h
        body.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}"/>')
        body.append(f'<text class="small" x="42" y="{y + 4:.1f}">{tick:.1f}</text>')
    for j, (key, label) in enumerate(metrics):
        gx = x0 + j * group_w + 24
        for i, model in enumerate(models):
            stat = summary[model][key]
            mean = stat["mean"]
            std = stat["std"]
            h = max(0, min(1, mean)) * plot_h
            x = gx + i * (bar_w + 8)
            y = y0 + plot_h - h
            err_top = y0 + plot_h - max(0, min(1, mean + std)) * plot_h
            err_bot = y0 + plot_h - max(0, min(1, mean - std)) * plot_h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[model]}"/>')
            body.append(f'<line x1="{x + bar_w / 2:.1f}" y1="{err_top:.1f}" x2="{x + bar_w / 2:.1f}" y2="{err_bot:.1f}" stroke="#17202a" stroke-width="1"/>')
            body.append(f'<text class="small" x="{x - 2:.1f}" y="{y - 7:.1f}">{mean:.2f}</text>')
        body.append(f'<text class="small" x="{gx + 4:.1f}" y="{y0 + plot_h + 25}">{label}</text>')
    body.append('<rect x="690" y="31" width="14" height="14" fill="#4c78a8"/><text class="small" x="712" y="43">Logistic</text>')
    body.append('<rect x="790" y="31" width="14" height="14" fill="#e45756"/><text class="small" x="812" y="43">Gradient boosting</text>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}"/>')
    body.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}"/>')
    write_svg(outpath, "".join(body), width, height)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    data = build_sequence_dataset()
    records: List[Dict] = []
    for seed in SEEDS:
        prepared = prepare_features(data, seed)
        X_all = prepared["X_all"]
        y = prepared["y"]
        train_idx = prepared["train_idx"]
        test_idx = prepared["test_idx"]

        logistic = fit_weighted_logistic(prepared["X_train"], prepared["y_train"], seed=seed)
        logistic_train = predict_logistic_proba(X_all[train_idx], logistic)
        logistic_test = predict_logistic_proba(X_all[test_idx], logistic)
        records.append(evaluate_model("logistic", seed, prepared, logistic_train, logistic_test))
        print(json.dumps(records[-1]))

        boosting = GradientBoostedTrees(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            min_leaf=25,
            feature_subsample=0.75,
            random_state=seed,
        ).fit(prepared["X_train"], prepared["y_train"])
        boosting_train = boosting.predict_proba(X_all[train_idx])
        boosting_test = boosting.predict_proba(X_all[test_idx])
        records.append(evaluate_model("gradient_boosting", seed, prepared, boosting_train, boosting_test))
        print(json.dumps(records[-1]))

    summary = {
        "experiment": "logistic vs custom gradient boosting, 50-clip sequence model",
        "seeds": SEEDS,
        "group_size": GROUP_SIZE,
        "pca_dim": PCA_DIM,
        "k": K,
        "presence_target": PRESENCE_TARGET,
        "sequence_meta": data["sequence_meta"],
        "metric_summary": summarize(records),
        "gradient_boosting_params": {
            "n_estimators": 120,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_leaf": 25,
            "feature_subsample": 0.75,
        },
    }
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUTDIR, "results.json"), "w") as f:
        json.dump(records, f, indent=2)
    with open(os.path.join(OUTDIR, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    plot_model_comparison(summary["metric_summary"], os.path.join(OUTDIR, "model_metric_comparison.svg"))

    print(json.dumps({
        "outdir": OUTDIR,
        "summary": summary["metric_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
