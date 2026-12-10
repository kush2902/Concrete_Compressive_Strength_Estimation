"""Gaussian mixture routing with responsibility-weighted regression experts."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .hybrid import boosting

NAME = "Probabilistic ensemble"


class GaussianMixtureExperts(RegressorMixin, BaseEstimator):
    def __init__(self, expert, seed, n_components=3):
        self.expert = expert
        self.seed = seed
        self.n_components = n_components

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(X)
        standardized = self.scaler_.transform(X)
        self.mixture_ = GaussianMixture(n_components=self.n_components, reg_covar=1e-4,
                                        n_init=3, random_state=self.seed).fit(standardized)
        weights = self.mixture_.predict_proba(standardized)
        self.experts_ = [
            clone(self.expert).fit(X, y, sample_weight=responsibility)
            for responsibility in weights.T
        ]
        return self

    def predict(self, X):
        check_is_fitted(self, "experts_")
        weights = self.mixture_.predict_proba(self.scaler_.transform(X))
        predictions = np.column_stack([expert.predict(X) for expert in self.experts_])
        return np.sum(weights * predictions, axis=1)


def build(seed):
    model = GaussianMixtureExperts(boosting(seed), seed)
    return Pipeline([("model", model)]), {"model__n_components": [2, 3]}
