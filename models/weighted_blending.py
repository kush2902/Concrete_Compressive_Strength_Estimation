"""Random forest, SVR, and XGBoost with learned convex weights."""
from sklearn.pipeline import Pipeline

from .hybrid import ConvexBlend, GroupedStack, forest, svr, xgboost

NAME = "Weighted blending"
GROUPED_FIT = True


def build(seed):
    model = GroupedStack((forest(seed), svr(), xgboost(seed)), ConvexBlend())
    return Pipeline([("model", model)]), {}
