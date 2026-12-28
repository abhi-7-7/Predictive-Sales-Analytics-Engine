"""Rebuild the deployed model from the tracked Kickstarter export."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from campaign import DATA, MODEL, build_model, features


def split_campaigns(raw):
    df = raw[raw.state.isin(["successful", "failed"])].copy()
    if not df.ID.is_unique:
        raise ValueError("Campaign IDs must be unique.")
    df["target"] = df.state.eq("successful").astype(int)
    # An outcome must be known before the next period begins.
    train = df[df.deadline < "2016-01-01"]
    validation = df[(df.launched >= "2016-01-01") & (df.deadline < "2017-01-01")]
    test = df[df.launched.str.startswith("2017-")]
    return train, validation, test


def choose_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def evaluate(labels, scores, threshold):
    predictions = scores >= threshold
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions),
        "f1": f1_score(labels, predictions),
        "average_precision": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
        "brier": brier_score_loss(labels, scores),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }


def train():
    raw = pd.read_csv(DATA)
    training, validation, test = split_campaigns(raw)
    report = {
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "rows": [len(training), len(validation), len(test)],
        "test_success_rate": test.target.mean(),
    }
    x_train, x_valid, x_test = map(features, (training, validation, test))
    report["baseline"] = evaluate(test.target, np.full(len(test), training.target.mean()), 0.5)
    for mode in ["title", "structured", "combined"]:
        print("Fitting", mode, flush=True)
        pipeline = build_model(mode).fit(x_train, training.target)
        valid_scores = pipeline.predict_proba(x_valid)[:, 1]
        threshold = choose_threshold(validation.target, valid_scores)
        scores = pipeline.predict_proba(x_test)[:, 1]
        report[mode] = evaluate(test.target, scores, threshold)
        report[mode]["threshold"] = threshold
        if mode == "combined":
            report["default"] = evaluate(test.target, scores, 0.5)
            report["validation"] = evaluate(validation.target, valid_scores, threshold)
            report["by_category"] = {}
            for category, indexes in test.groupby("main_category").indices.items():
                report["by_category"][category] = {
                    "rows": len(indexes),
                    "accuracy": accuracy_score(test.target.iloc[indexes], scores[indexes] >= threshold),
                }
            bundle = {
                "schema": 1, "pipeline": pipeline, "threshold": threshold,
                "categories": x_train.groupby("main_category").category.agg(
                    lambda values: sorted(values.unique())).to_dict(),
                "currencies": x_train[x_train.country != "Unknown"].groupby("country").currency.first().to_dict(),
                "history": training.groupby("main_category").target.agg(["size", "mean"]),
                "report": report,
            }
            MODEL.parent.mkdir(exist_ok=True)
            joblib.dump(bundle, MODEL, compress=3)
            MODEL.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(train()["combined"])
