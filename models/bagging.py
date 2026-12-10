"""Bagging experiment."""
from sklearn.ensemble import BaggingRegressor
from sklearn.pipeline import Pipeline

NAME = "Bagging"


def build(seed):
    pipeline = Pipeline([
        ("model", BaggingRegressor(random_state=seed, n_estimators=120)),
    ])
    grid = {
        "model__max_samples": [0.7, 1.0],
    }
    return pipeline, grid
