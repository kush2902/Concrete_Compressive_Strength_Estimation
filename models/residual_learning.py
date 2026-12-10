"""Quadratic regression followed by XGBoost on cross-fitted residuals."""
from sklearn.pipeline import Pipeline

from .hybrid import ResidualRegressor, xgboost
from .polynomial import build as polynomial

NAME = "Residual learning"
GROUPED_FIT = True


def build(seed):
    baseline, _ = polynomial(seed)
    model = ResidualRegressor(baseline, xgboost(seed))
    return Pipeline([("model", model)]), {"model__shrinkage": [0.75, 1.0]}
