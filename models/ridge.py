"""Ridge experiment."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "Ridge"


def build(seed):
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])
    grid = {
        "model__alpha": [0.1, 1, 10, 100],
    }
    return pipeline, grid
