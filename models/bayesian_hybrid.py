"""Bayesian Ridge followed by gradient boosting on cross-fitted residuals."""
from sklearn.pipeline import Pipeline

from .bayesian_ridge import build as bayesian_ridge
from .hybrid import ResidualRegressor, boosting

NAME = "Bayesian hybrid"
GROUPED_FIT = True


def build(seed):
    baseline, _ = bayesian_ridge(seed)
    model = ResidualRegressor(baseline, boosting(seed))
    return Pipeline([("model", model)]), {"model__shrinkage": [0.75, 1.0]}
