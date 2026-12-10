"""Mean baseline experiment."""
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

NAME = "Mean baseline"


def build(seed):
    pipeline = Pipeline([
        ("model", DummyRegressor()),
    ])
    grid = {}
    return pipeline, grid
