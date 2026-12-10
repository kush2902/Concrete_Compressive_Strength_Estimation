"""Shared estimators for recipe-grouped stacking and residual correction."""
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.validation import check_is_fitted


def forest(seed):
    return RandomForestRegressor(n_estimators=100, max_features=0.7, random_state=seed)


def boosting(seed):
    return GradientBoostingRegressor(n_estimators=240, max_depth=4, random_state=seed)


def svr():
    return make_pipeline(StandardScaler(), SVR(C=80, epsilon=0.5))


def xgboost(seed):
    from xgboost import XGBRegressor

    return XGBRegressor(n_estimators=240, max_depth=4, learning_rate=0.06,
                        objective="reg:squarederror", n_jobs=1, random_state=seed)


def grouped_folds(X, y, groups):
    if groups is None:
        raise ValueError("Recipe groups are required for out-of-fold training.")
    return list(GroupKFold(n_splits=3).split(X, y, groups))


class ConvexBlend(RegressorMixin, BaseEstimator):
    """Fit nonnegative weights that sum to one by minimizing squared error."""

    def fit(self, X, y):
        uniform = np.full(X.shape[1], 1 / X.shape[1])
        result = minimize(
            lambda weights: np.mean((X @ weights - y) ** 2),
            uniform, method="SLSQP", bounds=[(0, 1)] * len(uniform),
            constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
        )
        if not result.success:
            raise RuntimeError(result.message)
        self.weights_ = result.x
        return self

    def predict(self, X):
        check_is_fitted(self, "weights_")
        return X @ self.weights_


class GroupedStack(RegressorMixin, BaseEstimator):
    def __init__(self, estimators, final_estimator):
        self.estimators = estimators
        self.final_estimator = final_estimator

    def fit(self, X, y, groups=None):
        splits = grouped_folds(X, y, groups)
        out_of_fold = np.column_stack([
            cross_val_predict(model, X, y, cv=splits) for model in self.estimators
        ])
        self.final_ = clone(self.final_estimator).fit(out_of_fold, y)
        self.estimators_ = [clone(model).fit(X, y) for model in self.estimators]
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        return self.final_.predict(np.column_stack([model.predict(X) for model in self.estimators_]))


class ResidualRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, baseline, correction, shrinkage=1.0):
        self.baseline = baseline
        self.correction = correction
        self.shrinkage = shrinkage

    def fit(self, X, y, groups=None):
        splits = grouped_folds(X, y, groups)
        out_of_fold = cross_val_predict(self.baseline, X, y, cv=splits)
        self.baseline_ = clone(self.baseline).fit(X, y)
        self.correction_ = clone(self.correction).fit(X, np.asarray(y) - out_of_fold)
        return self

    def predict(self, X):
        check_is_fitted(self, "correction_")
        return self.baseline_.predict(X) + self.shrinkage * self.correction_.predict(X)
