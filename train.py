"""Train, compare, and evaluate concrete strength regressors."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from models import EXPERIMENTS

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts"
MODEL_RESULTS = ROOT / "models" / "results"
SOURCE = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
FEATURES = [
    "Cement", "Blast furnace slag", "Fly ash", "Water", "Superplasticizer",
    "Coarse aggregate", "Fine aggregate", "Curing age",
]
TARGET = "Strength (MPa)"
SEED = 42


def load_data():
    archive = ROOT / "data" / "uci-concrete.zip"
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        urlretrieve(SOURCE, archive)
    with ZipFile(archive) as source, source.open("Concrete_Data.xls") as sheet:
        data = pd.read_excel(sheet, engine="xlrd")
    data.columns = FEATURES + [TARGET]
    return data.apply(pd.to_numeric), hashlib.sha256(archive.read_bytes()).hexdigest()


def create_eda(frame, train_x, train_y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(9, 7), layout="constrained")
    for column, ax in zip(frame, axes.flat):
        ax.hist(frame[column], bins=20, color="#087f77")
        ax.set_title(column)
    fig.savefig(OUTPUT / "distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for feature, ax in zip(["Curing age", "Water"], axes):
        ax.scatter(train_x[feature], train_y, s=10, alpha=0.38, color="#087f77")
        ax.set(xlabel=feature, ylabel=TARGET)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Curing age (days, log axis)")
    axes[1].set_xlabel("Water (kg/m³)")
    fig.savefig(OUTPUT / "relationships.png", dpi=150)
    plt.close(fig)

    standardized = StandardScaler().fit_transform(train_x)
    pca = PCA().fit(standardized)
    clusters = KMeans(n_clusters=3, n_init=20, random_state=SEED).fit_predict(standardized)
    points = pca.transform(standardized)
    fig, ax = plt.subplots(figsize=(5, 3.4), layout="constrained")
    ax.scatter(points[:, 0], points[:, 1], c=clusters, s=12, cmap="viridis")
    ax.set(xlabel="PC1", ylabel="PC2", title="Training mixes by K-means cluster")
    fig.savefig(OUTPUT / "clusters.png", dpi=150)
    plt.close(fig)

    q1, q3 = frame.quantile(0.25), frame.quantile(0.75)
    iqr = q3 - q1
    return {
        "summary": frame.describe().T.to_dict(orient="index"),
        "skew": frame.skew().to_dict(),
        "outliers": ((frame < q1 - 1.5 * iqr) | (frame > q3 + 1.5 * iqr)).sum().to_dict(),
        "correlation": frame.corr()[TARGET].drop(TARGET).to_dict(),
        "pca_variance": pca.explained_variance_ratio_.cumsum().tolist(),
        "silhouette": silhouette_score(standardized, clusters),
        "cluster_sizes": np.bincount(clusters).tolist(),
    }


def main(model_slug=None):
    MODEL_RESULTS.mkdir(exist_ok=True)
    raw, sha256 = load_data()
    # Collapse identical rows, keeping distinct strength measurements within a recipe.
    data = raw.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
    if data[FEATURES].isna().any().any():
        raise ValueError("The official dataset is expected to have complete inputs.")
    x, y = data[FEATURES], data[TARGET]
    groups = x.groupby(FEATURES[:-1], sort=False).ngroup()
    train, test = next(GroupShuffleSplit(test_size=0.2, random_state=SEED).split(x, y, groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    x_train, x_test = x.iloc[train], x.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]

    results = []
    best = None
    selected = [model_slug] if model_slug else EXPERIMENTS
    for slug in selected:
        experiment = EXPERIMENTS[slug]
        name = experiment.NAME
        pipeline, grid = experiment.build(SEED)
        train_groups = groups.iloc[train]
        fit_params = {"model__groups": train_groups} if getattr(experiment, "GROUPED_FIT", False) else {}
        search = GridSearchCV(
            pipeline,
            grid,
            cv=GroupKFold(n_splits=5),
            scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error",
                     "r2": "r2"},
            refit="rmse", error_score="raise",
        ).fit(x_train, y_train, groups=train_groups, **fit_params)
        index = search.best_index_
        scores = search.cv_results_
        result = {
            "model": name, "CV RMSE": -search.best_score_,
            "RMSE SD": scores["std_test_rmse"][index],
            "CV MAE": -scores["mean_test_mae"][index],
            "CV R²": scores["mean_test_r2"][index],
            "best_parameters": json.dumps(search.best_params_),
        }
        pd.DataFrame([result]).to_csv(MODEL_RESULTS / f"{slug}.csv", index=False)
        results.append(result)
        if best is None or search.best_score_ > best[0]:
            best = (search.best_score_, name, search.best_estimator_)
        print(f"{name}: {abs(search.best_score_):.3f} MPa", flush=True)

    if model_slug:
        return

    OUTPUT.mkdir(exist_ok=True)
    eda = create_eda(data.iloc[train], x_train, y_train)
    _, name, model = best
    predictions = model.predict(x_test)
    errors = y_test.to_numpy() - predictions
    pd.DataFrame({"Actual MPa": y_test, "Predicted MPa": predictions,
                  "Residual MPa": errors, "Curing age": x_test["Curing age"]}
                 ).to_csv(OUTPUT / "test_predictions.csv", index=False)
    importance = permutation_importance(model, x_test, y_test, scoring="neg_root_mean_squared_error",
                                        n_repeats=20, random_state=SEED)
    pd.DataFrame({"Feature": FEATURES, "RMSE increase": importance.importances_mean,
                  "Repeat SD": importance.importances_std}
                 ).sort_values("RMSE increase", ascending=False).to_csv(
                     OUTPUT / "importance.csv", index=False)
    pd.DataFrame(results).sort_values("CV RMSE").to_csv(OUTPUT / "comparison.csv", index=False)
    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "model": name, "mae": mean_absolute_error(y_test, predictions), "mse": mse,
        "rmse": mse ** 0.5, "r2": r2_score(y_test, predictions),
        "residual_mean": float(errors.mean()), "residual_max_abs": float(abs(errors).max()),
        "raw_rows": len(raw), "missing": raw.isna().sum().to_dict(),
        "duplicates": int(raw.duplicated().sum()), "train_rows": len(train), "test_rows": len(test),
        "train_recipes": int(groups.iloc[train].nunique()),
        "test_recipes": int(groups.iloc[test].nunique()), "sha256": sha256, "eda": eda,
        "inputs": {f: {"min": float(x_train[f].min()), "max": float(x_train[f].max()),
                       "default": float(x_train.iloc[0][f])} for f in FEATURES},
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, OUTPUT / "model.joblib", compress=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=EXPERIMENTS,
                        help="Run only this model's grouped cross-validation.")
    main(parser.parse_args().model)
