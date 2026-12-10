"""Stack estimators from raw-feature and PCA-feature branches."""
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .hybrid import GroupedStack, boosting, forest, svr

NAME = "Dual-branch stacking"
GROUPED_FIT = True


def build(seed):
    pca_forest = make_pipeline(StandardScaler(), PCA(n_components=6), forest(seed))
    pca_svr = make_pipeline(StandardScaler(), PCA(n_components=6), svr())
    model = GroupedStack((boosting(seed), svr(), pca_forest, pca_svr), Ridge())
    return Pipeline([("model", model)]), {"model__final_estimator__alpha": [1, 10]}
