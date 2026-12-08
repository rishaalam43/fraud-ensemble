"""ensemblefraud - class-imbalance-aware random forest for fraud detection.

Trains a random forest written from scratch (bootstrap samples, CART trees
split on Gini impurity, a random subset of features tried at every split) on a
CSV of transactions with a 0/1 label column, and evaluates it on a stratified,
seeded hold-out test set.

Fraud is rare, so a forest trained naively learns to say "legitimate". Three
balance modes are offered: none; class-weight (each class carries half of the
total sample weight in the Gini impurity and in the leaf probabilities); and
undersample (every tree sees a bootstrap of all fraud rows plus an equally
sized bootstrap of legitimate rows, a "balanced random forest").

The flagging threshold is 0.5 unless --threshold is given, or --target-recall R
asks for the highest threshold whose recall on the training rows' out-of-bag
scores is at least R. The test set is never used to choose the threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

BALANCE_MODES = ("none", "class-weight", "undersample")
FORMAT = "fraud-ensemble/1"


def read_labelled_csv(path: str, label: str) -> Tuple[List[str], List[List[float]], List[int]]:
    """Read a CSV whose columns are all numeric features plus one 0/1 label."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        names = list(reader.fieldnames or [])
        if label not in names:
            raise ValueError(f"label column '{label}' not found in {path}")
        features = [n for n in names if n != label]
        X: List[List[float]] = []
        y: List[int] = []
        for line, row in enumerate(reader, start=2):
            try:
                X.append([float(row[n]) for n in features])
                value = float(row[label])
            except (TypeError, ValueError):
                raise ValueError(f"{path} line {line}: non-numeric or blank value") from None
            if value not in (0.0, 1.0):
                raise ValueError(f"{path} line {line}: label must be 0 or 1")
            y.append(int(value))
    if not features or not X:
        raise ValueError(f"{path} has no feature columns or no rows")
    if len(set(y)) < 2:
        raise ValueError("the label column needs both classes (0 and 1)")
    return features, X, y


def stratified_split(y: Sequence[int], test_size: float = 0.25,
                     seed: int = 42) -> Tuple[List[int], List[int]]:
    """Shuffle each class separately and send the same share of each to the test set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = random.Random(seed)
    train: List[int] = []
    test: List[int] = []
    for cls in (0, 1):
        members = [i for i, v in enumerate(y) if v == cls]
        rng.shuffle(members)
        cut = round(len(members) * test_size)
        test.extend(members[:cut])
        train.extend(members[cut:])
    return sorted(train), sorted(test)


def _gini(pos: float, total: float) -> float:
    if total <= 0:
        return 0.0
    q = pos / total
    return 2.0 * q * (1.0 - q)


def _build(X, y, w, idx, depth, params, rng, importance) -> Dict:
    """Grow one CART node (recursively). Leaves hold the weighted fraud share."""
    total_w = sum(w[i] for i in idx)
    total_pos = sum(w[i] for i in idx if y[i])
    leaf = {"v": total_pos / total_w if total_w else 0.0}
    min_leaf = params["min_samples_leaf"]
    if depth >= params["max_depth"] or len(idx) < 2 * min_leaf or total_pos in (0.0, total_w):
        return leaf
    parent = total_w * _gini(total_pos, total_w)
    best_gain, best_f, best_t = 1e-12, -1, 0.0
    for f in rng.sample(range(len(X[0])), params["max_features"]):
        order = sorted(idx, key=lambda i: X[i][f])
        left_w = left_pos = 0.0
        n = len(order)
        for k in range(n - 1):
            i = order[k]
            left_w += w[i]
            left_pos += w[i] * y[i]
            if k + 1 < min_leaf or n - k - 1 < min_leaf:
                continue
            here, nxt = X[i][f], X[order[k + 1]][f]
            if here == nxt:
                continue
            right_w, right_pos = total_w - left_w, total_pos - left_pos
            gain = parent - left_w * _gini(left_pos, left_w) - right_w * _gini(right_pos, right_w)
            if gain > best_gain:
                best_gain, best_f, best_t = gain, f, (here + nxt) / 2.0
    if best_f < 0:
        return leaf
    importance[best_f] += best_gain
    left = [i for i in idx if X[i][best_f] <= best_t]
    right = [i for i in idx if X[i][best_f] > best_t]
    return {"f": best_f, "t": best_t,
            "l": _build(X, y, w, left, depth + 1, params, rng, importance),
            "r": _build(X, y, w, right, depth + 1, params, rng, importance)}


def tree_predict(node: Dict, row: Sequence[float]) -> float:
    """Fraud probability of one row under one tree."""
    while "v" not in node:
        node = node["l"] if row[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def predict_proba(trees: Sequence[Dict], X: Sequence[Sequence[float]]) -> List[float]:
    """Forest score: the mean leaf probability over all trees."""
    return [sum(tree_predict(t, row) for t in trees) / len(trees) for row in X]


def train_forest(X: Sequence[Sequence[float]], y: Sequence[int], n_trees: int = 100,
                 max_depth: int = 8, min_samples_leaf: int = 10,
                 max_features: Optional[int] = None, balance: str = "none",
                 seed: int = 42) -> Dict:
    """Fit a random forest. Returns trees, normalised MDI importance and OOB scores."""
    if balance not in BALANCE_MODES:
        raise ValueError(f"balance must be one of {BALANCE_MODES}")
    n, p = len(X), len(X[0])
    params = {"max_depth": max_depth, "min_samples_leaf": max(1, min_samples_leaf),
              "max_features": min(p, max_features or max(1, round(math.sqrt(p))))}
    n_pos = sum(y)
    if balance == "class-weight":
        w = [n / (2.0 * n_pos) if v else n / (2.0 * (n - n_pos)) for v in y]
    else:
        w = [1.0] * n
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(seed)
    trees, importance = [], [0.0] * p
    oob_sum, oob_count = [0.0] * n, [0] * n
    for _ in range(n_trees):
        if balance == "undersample":
            sample = [rng.choice(pos) for _ in pos] + [rng.choice(neg) for _ in pos]
        else:
            sample = [rng.randrange(n) for _ in range(n)]
        tree_imp = [0.0] * p
        tree = _build(X, y, w, sample, 0, params, rng, tree_imp)
        root_w = sum(w[i] for i in sample)
        importance = [a + b / root_w for a, b in zip(importance, tree_imp)]
        trees.append(tree)
        in_bag = set(sample)
        for i in range(n):
            if i not in in_bag:
                oob_sum[i] += tree_predict(tree, X[i])
                oob_count[i] += 1
    total = sum(importance) or 1.0
    oob = [s / c if c else None for s, c in zip(oob_sum, oob_count)]
    return {"trees": trees, "importance": [v / total for v in importance],
            "oob_scores": oob, "params": params}


def roc_auc(y: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve via average ranks (ties share their rank)."""
    order = sorted(range(len(y)), key=lambda i: scores[i])
    ranks = [0.0] * len(y)
    k = 0
    while k < len(order):
        j = k
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[k]]:
            j += 1
        for m in range(k, j + 1):
            ranks[order[m]] = (k + j) / 2.0 + 1.0
        k = j + 1
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        raise ValueError("ROC AUC needs both classes")
    rank_sum = sum(r for r, v in zip(ranks, y) if v)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y: Sequence[int], scores: Sequence[float]) -> float:
    """PR AUC as average precision: sum over thresholds of (recall step) x precision."""
    n_pos = sum(y)
    if not n_pos:
        raise ValueError("average precision needs at least one positive")
    pairs = sorted(zip(scores, y), reverse=True)
    tp = fp = 0
    ap = prev_recall = 0.0
    k = 0
    while k < len(pairs):
        score = pairs[k][0]
        while k < len(pairs) and pairs[k][0] == score:
            tp += pairs[k][1]
            fp += 1 - pairs[k][1]
            k += 1
        recall = tp / n_pos
        ap += (recall - prev_recall) * tp / (tp + fp)
        prev_recall = recall
    return ap


def evaluate(y: Sequence[int], scores: Sequence[float], threshold: float) -> Dict:
    """Precision, recall, F1, ROC AUC, PR AUC and confusion matrix at a threshold."""
    tp = sum(1 for v, s in zip(y, scores) if v and s >= threshold)
    fp = sum(1 for v, s in zip(y, scores) if not v and s >= threshold)
    fn = sum(1 for v, s in zip(y, scores) if v and s < threshold)
    tn = len(y) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "roc_auc": roc_auc(y, scores), "pr_auc": average_precision(y, scores),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def threshold_for_recall(y: Sequence[int], scores: Sequence[Optional[float]],
                         target: float) -> float:
    """Highest threshold t such that flagging score >= t reaches recall >= target.
    Rows whose score is None (never out of bag) are ignored."""
    if not 0 < target <= 1:
        raise ValueError("target recall must be in (0, 1]")
    positive = sorted((s for s, v in zip(scores, y) if v and s is not None), reverse=True)
    if not positive:
        raise ValueError("no positive rows with an out-of-bag score")
    needed = math.ceil(target * len(positive) - 1e-9)
    return positive[max(needed, 1) - 1]


def median(values: Sequence[float]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def fit(features: List[str], X: List[List[float]], y: List[int], label: str = "label",
        balance: str = "none", n_trees: int = 100, max_depth: int = 8,
        min_samples_leaf: int = 10, max_features: Optional[int] = None,
        test_size: float = 0.25, seed: int = 42, threshold: Optional[float] = None,
        target_recall: Optional[float] = None) -> Dict:
    """Split, train on the training part, choose the threshold, score the test part.
    Returns the serialisable model (with its test report under 'metadata')."""
    train, test = stratified_split(y, test_size, seed)
    X_tr, y_tr = [X[i] for i in train], [y[i] for i in train]
    forest = train_forest(X_tr, y_tr, n_trees, max_depth, min_samples_leaf,
                          max_features, balance, seed)
    if target_recall is not None:
        threshold = threshold_for_recall(y_tr, forest["oob_scores"], target_recall)
        source = f"highest threshold with out-of-bag training recall >= {target_recall:g}"
    elif threshold is not None:
        source = "given"
    else:
        threshold, source = 0.5, "default"
    y_te = [y[i] for i in test]
    report = evaluate(y_te, predict_proba(forest["trees"], [X[i] for i in test]), threshold)
    importance = sorted(zip(features, forest["importance"]), key=lambda kv: -kv[1])
    metadata = {"balance": balance, "n_trees": n_trees, **forest["params"], "seed": seed,
                "test_size": test_size, "n_train": len(train), "train_fraud": sum(y_tr),
                "n_test": len(test), "test_fraud": sum(y_te), "test_metrics": report,
                "importance": dict(importance)}
    return {"format": FORMAT, "label": label, "features": features, "threshold": threshold,
            "threshold_source": source,
            "medians": {f: median([row[j] for row in X_tr]) for j, f in enumerate(features)},
            "metadata": metadata, "trees": forest["trees"]}


def render(model: Dict, model_path: str) -> str:
    md, m = model["metadata"], model["metadata"]["test_metrics"]
    c = m["confusion"]
    width = max(len(f) for f in model["features"])
    lines = [f"trained {md['n_trees']} trees on {md['n_train']} rows ({md['train_fraud']} fraud), "
             f"balance={md['balance']}",
             f"threshold {model['threshold']:.4f} ({model['threshold_source']})", "",
             f"test set: {md['n_test']} rows, {md['test_fraud']} fraud",
             f"precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1']:.3f}  "
             f"ROC AUC {m['roc_auc']:.3f}  PR AUC {m['pr_auc']:.3f}", "",
             "confusion matrix   pred 0  pred 1",
             f"  actual 0        {c['tn']:>7} {c['fp']:>7}",
             f"  actual 1        {c['fn']:>7} {c['tp']:>7}", "",
             "feature importance (mean decrease in impurity)"]
    for name, value in md["importance"].items():
        lines.append(f"  {name:<{width}}  {value:.3f}  {'#' * round(value * 40)}")
    lines += ["", f"model saved to {model_path}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ensemblefraud", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="CSV of numeric features plus the label")
    p.add_argument("--label", required=True, help="name of the 0/1 label column")
    p.add_argument("--model", default="model.json", help="where to save the model")
    p.add_argument("--balance", choices=BALANCE_MODES, default="none")
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=8)
    p.add_argument("--min-samples-leaf", type=int, default=10)
    p.add_argument("--max-features", type=int, help="features tried per split (default sqrt)")
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--threshold", type=float, help="flagging threshold (default 0.5)")
    group.add_argument("--target-recall", type=float,
                       help="choose the highest threshold reaching this out-of-bag recall")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--fail-on-recall-below", type=float, metavar="R",
                   help="exit with status 1 when test recall is below R")
    args = p.parse_args(argv)
    try:
        if args.trees < 1 or args.max_depth < 1:
            raise ValueError("--trees and --max-depth must be at least 1")
        features, X, y = read_labelled_csv(args.data, args.label)
        model = fit(features, X, y, args.label, args.balance, args.trees, args.max_depth,
                    args.min_samples_leaf, args.max_features, args.test_size, args.seed,
                    args.threshold, args.target_recall)
        with open(args.model, "w", encoding="utf-8") as fh:
            json.dump(model, fh)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        out = {k: v for k, v in model.items() if k != "trees"}
        print(json.dumps(out, indent=2))
    else:
        print(render(model, args.model))
    recall = model["metadata"]["test_metrics"]["recall"]
    return 1 if args.fail_on_recall_below is not None and recall < args.fail_on_recall_below else 0


if __name__ == "__main__":
    raise SystemExit(main())
