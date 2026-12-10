"""Decision tree experiment."""
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline

NAME = "Decision tree"


def build(seed):
    pipeline = Pipeline([
        ("model", DecisionTreeRegressor(random_state=seed)),
    ])
    grid = {
        "model__max_depth": [4, 8, 12, None],
        "model__min_samples_leaf": [1, 4],
    }
    return pipeline, grid
