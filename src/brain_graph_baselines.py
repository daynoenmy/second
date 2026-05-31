from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np


Array = np.ndarray


def sigmoid(x: Array) -> Array:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: Array) -> Array:
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def upper_triangle_features(graphs: Array) -> Array:
    if graphs.ndim != 3 or graphs.shape[1] != graphs.shape[2]:
        raise ValueError("X must have shape [n_subjects, n_rois, n_rois].")
    idx = np.triu_indices(graphs.shape[1], k=1)
    return graphs[:, idx[0], idx[1]].astype(np.float64)


def graph_stat_features(graphs: Array) -> Array:
    edges = upper_triangle_features(graphs)
    abs_edges = np.abs(edges)
    pos_edges = np.clip(edges, 0.0, None)
    neg_edges = np.clip(-edges, 0.0, None)
    top_k = max(1, int(edges.shape[1] * 0.10))
    top_abs = np.partition(abs_edges, -top_k, axis=1)[:, -top_k:]
    degrees = np.sum(np.abs(graphs), axis=2)
    return np.column_stack(
        [
            np.mean(edges, axis=1),
            np.std(edges, axis=1),
            np.mean(abs_edges, axis=1),
            np.std(abs_edges, axis=1),
            np.mean(pos_edges, axis=1),
            np.mean(neg_edges, axis=1),
            np.mean(top_abs, axis=1),
            np.std(top_abs, axis=1),
            np.mean(degrees, axis=1),
            np.std(degrees, axis=1),
        ]
    )


def standardize(train_x: Array, test_x: Array) -> tuple[Array, Array]:
    mean = np.mean(train_x, axis=0, keepdims=True)
    std = np.std(train_x, axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def class_weights(y: Array) -> Array:
    y = y.astype(int)
    n = len(y)
    weights = np.ones(n, dtype=np.float64)
    for cls in (0, 1):
        count = max(1, int(np.sum(y == cls)))
        weights[y == cls] = n / (2.0 * count)
    return weights


def roc_auc_score(y_true: Array, scores: Array) -> float:
    y_true = y_true.astype(int)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = pos[:, None] > neg[None, :]
    equal = pos[:, None] == neg[None, :]
    return float((np.sum(greater) + 0.5 * np.sum(equal)) / (len(pos) * len(neg)))


def binary_metrics(y_true: Array, scores: Array) -> dict[str, float]:
    y_true = y_true.astype(int)
    pred = (scores >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    acc = (tp + tn) / max(1, len(y_true))
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    precision = tp / max(1, tp + fp)
    f1 = 2 * precision * sensitivity / max(1e-12, precision + sensitivity)
    return {
        "accuracy": acc,
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "auc": roc_auc_score(y_true, scores),
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


@dataclass
class LogRegConfig:
    lr: float = 0.08
    epochs: int = 800
    l2: float = 1e-3


def train_logreg(
    train_x: Array,
    train_y: Array,
    test_x: Array,
    cfg: LogRegConfig,
) -> Array:
    train_x, test_x = standardize(train_x, test_x)
    train_y = train_y.astype(np.float64)
    weights = class_weights(train_y)
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.01, size=train_x.shape[1])
    b = 0.0
    for _ in range(cfg.epochs):
        probs = sigmoid(train_x @ w + b)
        err = (probs - train_y) * weights / len(train_y)
        grad_w = train_x.T @ err + cfg.l2 * w
        grad_b = float(np.sum(err))
        w -= cfg.lr * grad_w
        b -= cfg.lr * grad_b
    return sigmoid(test_x @ w + b)


def top_variance_features(edges: Array, train_idx: Array, max_features: int) -> tuple[Array, Array]:
    variances = np.var(edges[train_idx], axis=0)
    count = min(max_features, edges.shape[1])
    selected = np.argsort(variances)[-count:]
    return edges[:, selected], selected


def build_knn_graph(features: Array, k: int) -> Array:
    n = features.shape[0]
    squared = np.sum(features * features, axis=1, keepdims=True)
    dist = squared + squared.T - 2.0 * (features @ features.T)
    np.fill_diagonal(dist, np.inf)
    k = min(k, n - 1)
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nn = np.argpartition(dist[i], k)[:k]
        adj[i, nn] = 1.0
    adj = np.maximum(adj, adj.T)
    adj += np.eye(n, dtype=np.float64)
    degree = np.sum(adj, axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


@dataclass
class GcnConfig:
    lr: float = 0.04
    epochs: int = 500
    hidden: int = 32
    l2: float = 5e-4
    k: int = 8
    max_features: int = 128


def train_population_gcn(
    graphs: Array,
    labels: Array,
    train_idx: Array,
    test_idx: Array,
    cfg: GcnConfig,
    seed: int,
) -> Array:
    edges = upper_triangle_features(graphs)
    selected_edges, _ = top_variance_features(edges, train_idx, cfg.max_features)
    train_x = selected_edges[train_idx]
    _, all_x = standardize(train_x, selected_edges)
    adj = build_knn_graph(all_x, cfg.k)

    rng = np.random.default_rng(seed)
    n_features = all_x.shape[1]
    w0 = rng.normal(0.0, math.sqrt(2.0 / max(1, n_features)), size=(n_features, cfg.hidden))
    b0 = np.zeros(cfg.hidden, dtype=np.float64)
    w1 = rng.normal(0.0, math.sqrt(2.0 / cfg.hidden), size=(cfg.hidden, 2))
    b1 = np.zeros(2, dtype=np.float64)

    y = labels.astype(int)
    onehot = np.zeros((len(y), 2), dtype=np.float64)
    onehot[np.arange(len(y)), y] = 1.0
    sample_w = np.zeros(len(y), dtype=np.float64)
    sample_w[train_idx] = class_weights(y[train_idx])

    for _ in range(cfg.epochs):
        ax = adj @ all_x
        z1 = ax @ w0 + b0
        h = np.maximum(z1, 0.0)
        ah = adj @ h
        logits = ah @ w1 + b1
        probs = softmax(logits)

        dlogits = np.zeros_like(probs)
        dlogits[train_idx] = (probs[train_idx] - onehot[train_idx])
        dlogits *= sample_w[:, None] / max(1, len(train_idx))

        grad_w1 = ah.T @ dlogits + cfg.l2 * w1
        grad_b1 = np.sum(dlogits, axis=0)
        dah = dlogits @ w1.T
        dh = adj.T @ dah
        dz1 = dh * (z1 > 0.0)
        grad_w0 = ax.T @ dz1 + cfg.l2 * w0
        grad_b0 = np.sum(dz1, axis=0)

        w1 -= cfg.lr * grad_w1
        b1 -= cfg.lr * grad_b1
        w0 -= cfg.lr * grad_w0
        b0 -= cfg.lr * grad_b0

    ax = adj @ all_x
    h = np.maximum(ax @ w0 + b0, 0.0)
    probs = softmax((adj @ h) @ w1 + b1)
    return probs[test_idx, 1]


def stratified_folds(y: Array, n_splits: int, rng: np.random.Generator) -> list[tuple[Array, Array]]:
    y = y.astype(int)
    per_class = []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        per_class.append(np.array_split(idx, n_splits))
    folds = []
    all_idx = np.arange(len(y))
    for fold_id in range(n_splits):
        test_idx = np.concatenate([parts[fold_id] for parts in per_class])
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        folds.append((train_idx, test_idx))
    return folds


def make_demo_dataset(path: str, seed: int = 42, n_subjects: int = 160, n_rois: int = 40) -> None:
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n_subjects // 2), dtype=np.int64)
    rng.shuffle(y)
    site = np.zeros(n_subjects, dtype=np.int64)
    site[y == 1] = rng.choice([0, 1], size=np.sum(y == 1), p=[0.35, 0.65])
    site[y == 0] = rng.choice([0, 1], size=np.sum(y == 0), p=[0.65, 0.35])

    causal_edges = [(2, 7), (3, 11), (5, 12), (8, 19), (13, 24), (21, 31)]
    spurious_edges = [(0, 30), (1, 32), (4, 35), (10, 38)]

    graphs = np.zeros((n_subjects, n_rois, n_rois), dtype=np.float64)
    for i in range(n_subjects):
        latent = rng.normal(0.0, 0.35, size=(n_rois, 4))
        base = latent @ latent.T / latent.shape[1]
        noise = rng.normal(0.0, 0.24, size=(n_rois, n_rois))
        graph = base + (noise + noise.T) / 2.0
        np.fill_diagonal(graph, 0.0)

        class_shift = 0.26 if y[i] == 1 else -0.10
        for a, b in causal_edges:
            graph[a, b] += class_shift + rng.normal(0.0, 0.11)
            graph[b, a] = graph[a, b]

        site_shift = 0.35 if site[i] == 1 else -0.15
        for a, b in spurious_edges:
            graph[a, b] += site_shift + rng.normal(0.0, 0.04)
            graph[b, a] = graph[a, b]

        graphs[i] = np.tanh(graph)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, X=graphs, y=y, site=site)
    meta_path = os.path.splitext(path)[0] + ".metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "description": "Deterministic ABIDE-like smoke-test connectome dataset.",
                "n_subjects": n_subjects,
                "n_rois": n_rois,
                "causal_edges": causal_edges,
                "spurious_edges": spurious_edges,
                "seed": seed,
            },
            fh,
            indent=2,
        )


def load_dataset(path: str) -> tuple[Array, Array]:
    data = np.load(path)
    if "X" not in data or "y" not in data:
        raise ValueError("Dataset must contain arrays named X and y.")
    graphs = data["X"].astype(np.float64)
    labels = data["y"].astype(np.int64)
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("This baseline runner expects binary labels encoded as 0/1.")
    return graphs, labels


def run_model(
    model: str,
    graphs: Array,
    labels: Array,
    train_idx: Array,
    test_idx: Array,
    seed: int,
) -> Array:
    if model == "stats_logreg":
        features = graph_stat_features(graphs)
        return train_logreg(
            features[train_idx],
            labels[train_idx],
            features[test_idx],
            LogRegConfig(lr=0.08, epochs=800, l2=1e-3),
        )
    if model == "edge_logreg":
        edges = upper_triangle_features(graphs)
        selected, _ = top_variance_features(edges, train_idx, max_features=512)
        return train_logreg(
            selected[train_idx],
            labels[train_idx],
            selected[test_idx],
            LogRegConfig(lr=0.05, epochs=900, l2=2e-3),
        )
    if model == "population_gcn":
        return train_population_gcn(
            graphs,
            labels,
            train_idx,
            test_idx,
            GcnConfig(lr=0.04, epochs=500, hidden=32, l2=5e-4, k=8, max_features=128),
            seed,
        )
    raise ValueError(f"Unknown model: {model}")


def summarize(rows: list[dict[str, float | int | str]]) -> list[dict[str, str]]:
    metrics = ["accuracy", "balanced_accuracy", "auc", "f1", "sensitivity", "specificity"]
    models = sorted({str(row["model"]) for row in rows})
    summary = []
    for model in models:
        group = [row for row in rows if row["model"] == model]
        item: dict[str, str] = {"model": model, "runs": str(len(group))}
        for metric in metrics:
            values = np.array([float(row[metric]) for row in group], dtype=np.float64)
            item[f"{metric}_mean"] = f"{np.nanmean(values):.4f}"
            item[f"{metric}_std"] = f"{np.nanstd(values, ddof=1):.4f}" if len(values) > 1 else "0.0000"
        summary.append(item)
    return summary


def write_csv(path: str, rows: list[dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible brain graph baselines.")
    parser.add_argument("--data", default="data/demo_abide_like.npz")
    parser.add_argument("--out", default="results/week1_2_demo_results.csv")
    parser.add_argument("--make-demo", action="store_true")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["stats_logreg", "edge_logreg", "population_gcn"],
        choices=["stats_logreg", "edge_logreg", "population_gcn"],
    )
    args = parser.parse_args()

    if args.make_demo:
        make_demo_dataset(args.data, seed=args.seed)

    graphs, labels = load_dataset(args.data)
    rows: list[dict[str, float | int | str]] = []
    for repeat in range(args.repeats):
        rng = np.random.default_rng(args.seed + repeat)
        folds = stratified_folds(labels, args.splits, rng)
        for fold_id, (train_idx, test_idx) in enumerate(folds):
            for model in args.models:
                scores = run_model(model, graphs, labels, train_idx, test_idx, args.seed + 1000 * repeat + fold_id)
                metrics = binary_metrics(labels[test_idx], scores)
                rows.append(
                    {
                        "model": model,
                        "repeat": repeat,
                        "fold": fold_id,
                        **{name: round(value, 6) for name, value in metrics.items()},
                    }
                )

    summary = summarize(rows)
    write_csv(args.out, summary)
    details_path = os.path.splitext(args.out)[0] + ".details.csv"
    write_csv(details_path, rows)
    for row in summary:
        print(row)
    print(f"Wrote summary: {args.out}")
    print(f"Wrote details: {details_path}")


if __name__ == "__main__":
    main()
