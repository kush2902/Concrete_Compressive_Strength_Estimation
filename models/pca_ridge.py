"""PCA Ridge experiment."""
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "PCA Ridge"


def build(seed):
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA()),
        ("model", Ridge()),
    ])
    grid = {
        "pca__n_components": [3, 5, 7],
        "model__alpha": [0.1, 1, 10],
    }
    return pipeline, grid
