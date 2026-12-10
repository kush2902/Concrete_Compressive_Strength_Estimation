"""Bayesian Ridge experiment."""
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "Bayesian Ridge"


def build(seed):
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", BayesianRidge()),
    ])
    grid = {}
    return pipeline, grid
