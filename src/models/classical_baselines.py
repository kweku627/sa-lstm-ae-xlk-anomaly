"""Classical anomaly detection baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

import config


@dataclass
class ClassicalBaselines:
    """Wrapper for the classical anomaly detection baselines."""

    contamination: float = config.ANOMALY_CONTAMINATION

    def __post_init__(self) -> None:
        self.isolation_forest = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=config.SEED,
        )
        self.one_class_svm = OneClassSVM(kernel="rbf", gamma="auto", nu=self.contamination)
        self.lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=self.contamination,
            novelty=True,
        )
        self._fitted = {"if": False, "svm": False, "lof": False}

    def fit_all(self, X_train: np.ndarray) -> None:
        self.isolation_forest.fit(X_train)
        self.one_class_svm.fit(X_train)
        self.lof.fit(X_train)
        self._fitted = {"if": True, "svm": True, "lof": True}

    def _require_fit(self, key: str) -> None:
        if not self._fitted.get(key, False):
            raise RuntimeError(f"Fit {key} first.")

    def predict_isolation_forest(self, X: np.ndarray) -> np.ndarray:
        self._require_fit("if")
        return (self.isolation_forest.predict(X) == -1).astype(int)

    def predict_one_class_svm(self, X: np.ndarray) -> np.ndarray:
        self._require_fit("svm")
        return (self.one_class_svm.predict(X) == -1).astype(int)

    def predict_lof(self, X: np.ndarray) -> np.ndarray:
        self._require_fit("lof")
        return (self.lof.predict(X) == -1).astype(int)

    def scores_isolation_forest(self, X: np.ndarray) -> np.ndarray:
        self._require_fit("if")
        return -self.isolation_forest.score_samples(X)

    def scores_one_class_svm(self, X: np.ndarray) -> np.ndarray:
        self._require_fit("svm")
        return -self.one_class_svm.decision_function(X)

    def scores_lof(self, X: np.ndarray) -> np.ndarray:
        self._require_fit("lof")
        return -self.lof.score_samples(X)
