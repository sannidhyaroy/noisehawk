"""
SpamClassifier wraps an sklearn estimator (LR or SVM) and provides a
consistent interface used by both the classical and neural pipelines.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import cast

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "models"


class SpamClassifier:
    """
    Thin wrapper around LR / LinearSVC with save/load helpers.

    Args:
        model_type : 'lr' (Logistic Regression) or 'svm' (LinearSVC)
    """

    def __init__(self, model_type: str = "lr"):
        self.model_type = model_type
        if model_type == "lr":
            self.estimator: LogisticRegression | LinearSVC = LogisticRegression(
                max_iter=1000, C=1.0, class_weight="balanced", solver="lbfgs"
            )
        elif model_type == "svm":
            self.estimator = LinearSVC(max_iter=2000, C=1.0, class_weight="balanced")
        else:
            raise ValueError(f"Unknown model_type '{model_type}'. Use 'lr' or 'svm'.")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SpamClassifier":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns class probabilities. Falls back to decision function for SVM."""
        if isinstance(self.estimator, LogisticRegression):
            return self.estimator.predict_proba(X)
        # LinearSVC: convert decision scores to pseudo-probabilities via sigmoid
        scores = self.estimator.decision_function(X)
        proba = 1 / (1 + np.exp(-scores))
        return np.column_stack([1 - proba, proba])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        report = cast(
            dict,
            classification_report(
                y, preds, target_names=["ham", "spam"], output_dict=True
            ),
        )
        return report

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[save] Model saved → {path}")

    @classmethod
    def load(cls, path: Path | str) -> "SpamClassifier":
        with open(Path(path), "rb") as f:
            return pickle.load(f)
