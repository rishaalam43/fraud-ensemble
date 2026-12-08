import csv
import json
import os
import random
import tempfile

from fraudensemble import (average_precision, evaluate, fit, load_model, predict_proba,
                           reason_codes, roc_auc, score_rows, stratified_split,
                           threshold_for_recall, train_forest)
from fraudensemble import ensemblefraud, fraudscore


def _data(n=1200, fraud_rate=0.06, noise=1.0, seed=0):
    """'signal' separates the classes (noisily); 'noise_a' and 'noise_b' do not."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        label = int(rng.random() < fraud_rate)
        X.append([rng.gauss(2.0 if label else 0.0, noise), rng.gauss(0, 1), rng.gauss(0, 1)])
        y.append(label)
    return ["signal", "noise_a", "noise_b"], X, y


def _write_csv(path, features, X, y=None):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(features + (["is_fraud"] if y is not None else []))
        for k, row in enumerate(X):
            writer.writerow(row + ([y[k]] if y is not None else []))


def test_stratified_split_is_seeded_disjoint_and_keeps_class_shares():
    _, _, y = _data(seed=1)
    train, test = stratified_split(y, 0.25, seed=3)
    assert (train, test) == stratified_split(y, 0.25, seed=3)
    assert set(train).isdisjoint(test) and len(train) + len(test) == len(y)
    pos_total, pos_test = sum(y), sum(y[i] for i in test)
    assert abs(pos_test - 0.25 * pos_total) <= 1
    assert abs(len(test) - 0.25 * len(y)) <= 2


def test_ranking_metrics_on_known_cases():
    y = [1, 0, 1, 0]
    assert roc_auc(y, [0.9, 0.1, 0.8, 0.2]) == 1.0
    assert roc_auc(y, [0.1, 0.9, 0.2, 0.8]) == 0.0
    assert roc_auc(y, [0.5, 0.5, 0.5, 0.5]) == 0.5
    # ranked 1,0,1,0: precision 1 at recall 0.5, precision 2/3 at recall 1
    assert abs(average_precision(y, [0.9, 0.8, 0.7, 0.1]) - (0.5 + 0.5 * 2 / 3)) < 1e-12
    report = evaluate(y, [0.9, 0.6, 0.4, 0.1], threshold=0.5)
    assert report["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert report["precision"] == report["recall"] == report["f1"] == 0.5


def test_forest_learns_signal_and_importance_points_to_it():
    features, X, y = _data(noise=0.7, seed=2)
    train, test = stratified_split(y, 0.3, seed=2)
    forest = train_forest([X[i] for i in train], [y[i] for i in train], n_trees=25, seed=2)
    scores = predict_proba(forest["trees"], [X[i] for i in test])
    assert roc_auc([y[i] for i in test], scores) > 0.95
    importance = dict(zip(features, forest["importance"]))
    assert abs(sum(importance.values()) - 1.0) < 1e-9
    assert importance["signal"] > 0.6
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_class_weight_and_undersample_raise_recall_at_default_threshold():
    _, X, y = _data(n=2000, fraud_rate=0.03, noise=1.2, seed=4)
    train, test = stratified_split(y, 0.3, seed=4)
    X_tr, y_tr = [X[i] for i in train], [y[i] for i in train]
    X_te, y_te = [X[i] for i in test], [y[i] for i in test]
    recall = {}
    for mode in ("none", "class-weight", "undersample"):
        forest = train_forest(X_tr, y_tr, n_trees=25, balance=mode, seed=4)
        recall[mode] = evaluate(y_te, predict_proba(forest["trees"], X_te), 0.5)["recall"]
    assert recall["class-weight"] > recall["none"]
    assert recall["undersample"] > recall["none"]


def test_threshold_for_recall_picks_highest_qualifying_threshold():
    y = [1, 1, 1, 1, 0, 0]
    scores = [0.9, 0.7, 0.4, 0.2, 0.5, None]
    assert threshold_for_recall(y, scores, 0.5) == 0.7
    assert threshold_for_recall(y, scores, 0.75) == 0.4
    assert threshold_for_recall(y, scores, 1.0) == 0.2
    features, X, y = _data(seed=5)
    model = fit(features, X, y, n_trees=20, seed=5, target_recall=0.9)
    assert "out-of-bag" in model["threshold_source"]
    assert model["threshold"] < 0.5


def test_model_round_trips_through_json_and_explains_flags():
    features, X, y = _data(noise=0.7, seed=6)
    model = fit(features, X, y, n_trees=20, seed=6)
    restored = json.loads(json.dumps(model))
    assert predict_proba(restored["trees"], X[:50]) == predict_proba(model["trees"], X[:50])
    assert set(restored["medians"]) == set(features)
    suspicious = [4.0, 0.0, 0.0]
    results = score_rows(restored, [suspicious, [-1.0, 0.0, 0.0]])
    assert results[0]["flag"] == 1 and results[1]["flag"] == 0
    assert results[0]["reasons"][0][0] == "signal" and results[0]["reasons"][0][1] > 0
    assert results[1]["reasons"] == []
    assert reason_codes(restored, suspicious, top=1)[0][0] == "signal"


def test_ensemblefraud_cli_saves_model_and_uses_exit_codes(capsys):
    folder = tempfile.mkdtemp()
    data, model_path = os.path.join(folder, "train.csv"), os.path.join(folder, "model.json")
    features, X, y = _data(seed=7)
    _write_csv(data, features, X, y)
    args = ["--data", data, "--label", "is_fraud", "--model", model_path, "--trees", "15",
            "--balance", "class-weight"]
    assert ensemblefraud.main(args) == 0
    out = capsys.readouterr().out
    assert "balance=class-weight" in out and "ROC AUC" in out and "signal" in out
    saved = load_model(model_path)
    assert saved["features"] == features and saved["metadata"]["balance"] == "class-weight"
    assert ensemblefraud.main(args + ["--fail-on-recall-below", "1.01"]) == 1
    assert ensemblefraud.main(["--data", data, "--label", "missing", "--model", model_path]) == 2


def test_fraudscore_cli_writes_scores_and_reasons(capsys):
    folder = tempfile.mkdtemp()
    train_csv, model_path = os.path.join(folder, "train.csv"), os.path.join(folder, "model.json")
    new_csv, out_csv = os.path.join(folder, "new.csv"), os.path.join(folder, "scored.csv")
    features, X, y = _data(noise=0.7, seed=8)
    _write_csv(train_csv, features, X, y)
    assert ensemblefraud.main(["--data", train_csv, "--label", "is_fraud",
                               "--model", model_path, "--trees", "15", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "fraud-ensemble/1"
    _write_csv(new_csv, features, [[4.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-0.5, 1.0, ""]])
    assert fraudscore.main(["--model", model_path, "--data", new_csv, "--out", out_csv,
                            "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows_scored"] == 3 and summary["rows_flagged"] == 1
    with open(out_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["flag"] == "1" and rows[0]["reason_1"].startswith("signal")
    assert rows[1]["flag"] == "0" and rows[1]["reason_1"] == ""
    assert fraudscore.main(["--model", model_path, "--data", new_csv, "--out", out_csv,
                            "--fail-on-flagged"]) == 1
    assert fraudscore.main(["--model", train_csv, "--data", new_csv, "--out", out_csv]) == 2
