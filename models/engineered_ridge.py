"""Engineered Ridge experiment."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

NAME = "Engineered Ridge"


def engineered_features(frame):
    binder = frame[["Cement", "Blast furnace slag", "Fly ash"]].sum(axis=1)
    return frame.assign(
        **{
            "Curing age": np.log1p(frame["Curing age"]),
            "Water to binder": frame["Water"] / binder,
        }
    )


def build(seed):
    pipeline = Pipeline([
        ("features", FunctionTransformer(engineered_features)),
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])
    grid = {
        "model__alpha": [0.1, 1, 10, 100],
    }
    return pipeline, grid
