# Concrete Compressive Strength Estimation

AIT511 Machine Learning Project II, problem 4.4. The model estimates measured concrete compressive strength in MPa from seven ingredient amounts in kg/m³ and curing age in days.

## Run locally

Use Python 3.11 or 3.12. From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The fitted pipeline and evaluation artifacts are included in `artifacts/`. To regenerate them and the report:

```sh
python train.py
python report.py
```

## Individual model code and results

Each model has a Python file in [models/](models/) defining its preprocessing, estimator, and parameter grid. The matching CSV in [models/results/](models/results/) records the best parameters, mean CV RMSE, fold RMSE standard deviation, mean CV MAE, and mean CV R².

Run just one experiment from the project directory, using its Python filename without the extension:

```sh
python train.py --model gradient_boosting
python train.py --help
```

A single-model run regenerates its CSV using the same five grouped folds as the full comparison. Run `python train.py` to regenerate every CSV, [the combined comparison](artifacts/comparison.csv), and [the winning model's held-out metrics](artifacts/metrics.json).

## Walkthrough

1. Inspect the UCI spreadsheet. Confirm the target and units, review distributions and missing values, and remove exact duplicate rows.
2. Group records by the seven ingredient quantities. Hold out recipes together so a model cannot train on one age of a recipe and be tested on another age of that same recipe.
3. Compare the baseline, OLS, polynomial, regularized, Bayesian, tree, bagging and boosting models with the same five grouped folds. Select by mean CV RMSE. Compare engineered Ridge and PCA Ridge with standard Ridge. Use K-means to explore mix structure.
4. Evaluate the selected pipeline on the held-out recipes. Inspect MAE, MSE, RMSE, R², residuals and permutation importance.
5. Open Streamlit and submit the prefilled mix. Change only the curing age, submit again, then open **Model evaluation** to explain the results.

## Data and attribution

I-Cheng Yeh (1998), *Concrete Compressive Strength*, UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5PK67). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The included `data/uci-concrete.zip` is the [official UCI download](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip), accessed 10 December 2026. It contains `Concrete_Data.xls`, with 1,030 observations and nine columns. The training script downloads the archive if absent and records its SHA-256 in `artifacts/metrics.json`. It renames the original columns for readability and uses the data as described in the report.

The app is for coursework. Strength estimates do not replace laboratory tests or engineering review.

## Hybrid experiments

The comparison includes seven hybrids: weighted blending, stacked regression, residual learning, Bayesian hybrid, cluster-based stacking, a Gaussian mixture ensemble, and dual-branch stacking. Each has its own module and results CSV. The variants with XGBoost use the version pinned in `requirements.txt`.

The five outer recipe folds are shared with the original experiments. Three inner grouped folds generate the predictions used to train blend weights, Ridge meta-models, and residual corrections. The existing recipe holdout is reused for reporting the CV-selected winner.
