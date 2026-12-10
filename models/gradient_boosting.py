"""Gradient boosting experiment."""
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

NAME = "Gradient boosting"


def build(seed):
    pipeline = Pipeline([
        ("model", GradientBoostingRegressor(random_state=seed)),
    ])
    grid = {
        "model__max_depth": [2, 3, 4],
        "model__n_estimators": [120, 240],
        "model__learning_rate": [0.05, 0.1],
    }
    return pipeline, grid
