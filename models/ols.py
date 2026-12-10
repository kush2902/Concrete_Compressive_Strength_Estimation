"""OLS linear regression experiment."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "OLS linear regression"


def build(seed):
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])
    grid = {}
    return pipeline, grid
