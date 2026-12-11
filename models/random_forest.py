"""Random forest experiment."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

NAME = "Random forest"


def build(seed):
    pipeline = Pipeline([
        ("model", RandomForestRegressor(n_estimators=160, random_state=seed)),
    ])
    grid = {
        "model__max_features": [0.7, 1.0],
        "model__min_samples_leaf": [1, 3],
    }
    return pipeline, grid
