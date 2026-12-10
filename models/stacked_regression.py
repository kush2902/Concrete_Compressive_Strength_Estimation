"""Random forest, SVR, and gradient boosting with a Ridge meta-regressor."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .hybrid import GroupedStack, boosting, forest, svr

NAME = "Stacked regression"
GROUPED_FIT = True


def build(seed):
    model = GroupedStack((forest(seed), svr(), boosting(seed)), Ridge())
    return Pipeline([("model", model)]), {"model__final_estimator__alpha": [1, 10]}
