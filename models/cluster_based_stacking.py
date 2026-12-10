"""Hard K-means routing to cluster-specific grouped stacks."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .hybrid import GroupedStack, boosting, forest, svr

NAME = "Cluster-based stacking"
GROUPED_FIT = True


class ClusterStack(RegressorMixin, BaseEstimator):
    def __init__(self, stack, seed, n_clusters=3):
        self.stack = stack
        self.seed = seed
        self.n_clusters = n_clusters

    def fit(self, X, y, groups=None):
        if groups is None:
            raise ValueError("Recipe groups are required for cluster stacking.")
        X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
        self.router_ = make_pipeline(
            StandardScaler(), KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.seed)
        )
        labels = self.router_.fit_predict(X)
        self.experts_ = {}
        for label in range(self.n_clusters):
            mask = labels == label
            if np.unique(groups[mask]).size >= 3:
                self.experts_[label] = clone(self.stack).fit(X[mask], y[mask], groups[mask])
            else:
                self.experts_[label] = clone(self.stack).fit(X, y, groups)
        return self

    def predict(self, X):
        check_is_fitted(self, "experts_")
        X = np.asarray(X)
        labels = self.router_.predict(X)
        predictions = np.empty(len(X))
        for label in np.unique(labels):
            mask = labels == label
            predictions[mask] = self.experts_[label].predict(X[mask])
        return predictions


def build(seed):
    stack = GroupedStack((forest(seed), svr(), boosting(seed)), Ridge())
    return Pipeline([("model", ClusterStack(stack, seed))]), {"model__n_clusters": [2, 3]}
