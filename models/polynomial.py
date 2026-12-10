"""Polynomial regression experiment."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

NAME = "Polynomial regression"


def build(seed):
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("polynomial", PolynomialFeatures(include_bias=False)),
        ("model", LinearRegression()),
    ])
    grid = {
        "polynomial__degree": [2, 3],
    }
    return pipeline, grid
