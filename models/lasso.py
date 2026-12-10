"""Lasso experiment."""
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "Lasso"


def build(seed):
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", Lasso(max_iter=10000)),
    ])
    grid = {
        "model__alpha": [0.01, 0.1, 0.5, 1],
    }
    return pipeline, grid
