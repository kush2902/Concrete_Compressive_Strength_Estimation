"""Build the submission PDF from the saved experiment outputs."""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
INK = "#172b32"
ACCENT = "#087f77"


def page(title, number):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    fig.text(.09, .945, "AIT511 / MACHINE LEARNING PROJECT II / 4.4",
             color=ACCENT, fontsize=10, weight="bold")
    fig.text(.09, .895, title, fontsize=23, weight="bold", color=INK)
    fig.text(.09, .045, "Concrete Compressive Strength Estimation", fontsize=9, color=INK)
    fig.text(.91, .045, str(number), ha="right", fontsize=9, color=INK)
    return fig


def paragraph(fig, y, heading, body):
    fig.text(.09, y, heading, fontsize=12, weight="bold", color=ACCENT, va="top")
    lines = textwrap.wrap(body, width=91)
    fig.text(.09, y - .027, "\n".join(lines), fontsize=10, color=INK,
             linespacing=1.5, va="top")
    return y - .052 - .019 * len(lines)


def picture(fig, filename, bounds):
    ax = fig.add_axes(bounds)
    ax.imshow(plt.imread(filename))
    ax.axis("off")


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


HYBRID_SETTINGS = {
    "Weighted blending": "Forest, SVR, XGBoost; learned convex weights",
    "Stacked regression": "Forest, SVR, boosting; Ridge",
    "Residual learning": "Degree-2 OLS; XGBoost correction",
    "Bayesian hybrid": "Bayesian Ridge; boosting correction",
    "Cluster-based stacking": "K-means; one Ridge stack per cluster",
    "Probabilistic ensemble": "GMM; soft-weighted boosting experts",
    "Dual-branch stacking": "Raw boosting/SVR, PCA forest/SVR; Ridge",
}


def comparison_table(fig, comparison, bounds):
    rows = []
    for _, row in comparison.iterrows():
        settings = json.loads(row["best_parameters"])
        params = ", ".join(f"{key.split('__')[-1]}={value}" for key, value in settings.items())
        name = row["model"]
        config = HYBRID_SETTINGS.get(name, "")
        if name in ("Random forest", "Bagging"):
            config = "160 trees" if name == "Random forest" else "120 trees"
        config = ", ".join(part for part in (config, params) if part)
        rows.append([name, textwrap.fill(config or "Default", 34),
                     f"{row['CV RMSE']:.2f} ± {row['RMSE SD']:.2f}",
                     f"{row['CV MAE']:.2f}", f"{row['CV R²']:.3f}"])
    ax = fig.add_axes(bounds)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Model", "Best setting", "RMSE ± SD", "MAE", "R²"],
                     cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1],
                     colWidths=[.255, .385, .16, .10, .10])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(ACCENT if row == 0 else ("#e6f3f0" if row % 2 else "#f2f5f5"))
        if row == 0:
            cell.set_text_props(color="white", weight="bold")


def main():
    m = json.loads((ARTIFACTS / "metrics.json").read_text())
    eda = m["eda"]
    comparison = pd.read_csv(ARTIFACTS / "comparison.csv")
    importance = pd.read_csv(ARTIFACTS / "importance.csv")
    errors = pd.read_csv(ARTIFACTS / "test_predictions.csv")
    ages = errors["Curing age"]
    early = errors.loc[ages <= 28, "Residual MPa"].abs()
    late = errors.loc[ages > 28, "Residual MPa"].abs()

    with PdfPages(ROOT / "Concrete_Strength_Report.pdf",
                  metadata={"Title": "Concrete Compressive Strength Estimation"}) as pdf:
        fig = page("Concrete strength estimation", 1)
        y = paragraph(fig, .84, "Problem and motivation",
                      "Estimate measured compressive strength in MPa at a specified curing age. "
                      "This is a supervised regression problem. A fast estimate lets students "
                      "compare candidate mixes and explore how the prediction responds to age.")
        y = paragraph(fig, y, "Data and target",
                      "I-Cheng Yeh's UCI Concrete Compressive Strength dataset provides 1,030 "
                      "observations and a directly measured continuous target. The seven mix "
                      "inputs are cement, blast furnace slag, fly ash, water, superplasticizer, "
                      "coarse aggregate and fine aggregate (all kg/m³). Curing age is an "
                      "integer in days. Ingredient quantities and age are available before "
                      "predicting the test result, and all inputs are numeric.")
        y = paragraph(fig, y, "Source and exact version",
                      "UCI Concrete_Data.xls in the official ZIP, accessed 10 December 2026. "
                      "Yeh, I. (1998). Concrete Compressive Strength [Dataset]. UCI Machine "
                      "Learning Repository. https://doi.org/10.24432/C5PK67. CC BY 4.0. "
                      "The archive checksum is recorded in artifacts/metrics.json.")
        y = paragraph(fig, y, "Cleaning and split",
                      f"The source has {sum(m['missing'].values())} missing values. We removed "
                      f"{m['duplicates']} exact duplicate rows and retained distinct measured "
                      "strengths. We grouped rows by the seven exact ingredient quantities, "
                      "so repeated measurements and different curing ages of one recipe stay "
                      "together. GroupShuffleSplit (seed 42) separated approximately 80% of "
                      "recipes for training from 20% for final testing. The sets contain "
                      f"{m['train_rows']} rows from {m['train_recipes']} recipes and "
                      f"{m['test_rows']} rows from {m['test_recipes']} recipes, respectively.")
        paragraph(fig, y, "Pipeline and feature engineering",
                  "We kept observed extremes because IQR flags can reflect legitimate experimental "
                  "conditions. StandardScaler was fitted within each fold for linear-family "
                  "models. Tree-based models used the original units. Engineered Ridge replaces "
                  "age with log(1 + days) and adds water divided by cement + slag + fly ash. "
                  "The log transformation allows diminishing age effects. The ratio summarizes "
                  "water relative to binder. Neither transformation requires the target.")
        save(pdf, fig)

        fig = page("Exploratory analysis", 2)
        picture(fig, ARTIFACTS / "distributions.png", [.09, .34, .82, .51])
        y = paragraph(fig, .335, "Training distributions",
                      f"Age is strongly right-skewed ({eda['skew']['Curing age']:.2f}); strength "
                      f"is mildly right-skewed ({eda['skew']['Strength (MPa)']:.2f}). "
                      "The concentration at zero for supplementary materials reflects mixes "
                      "without those ingredients. The 1.5×IQR rule flagged "
                      f"{eda['outliers']['Curing age']} age and {eda['outliers']['Strength (MPa)']} "
                      "strength observations. The ranges are consistent with a diverse set of mixes.")
        paragraph(fig, y, "Relationships with strength",
                  "Training Pearson correlations are +0.45 for cement, +0.34 for curing age "
                  "and −0.24 for water. These marginal associations combine the effects of "
                  "different recipes. Page 3 shows how the spread of strength at a given "
                  "age or water content motivates testing interactions.")
        save(pdf, fig)

        fig = page("Relationships and mix structure", 3)
        picture(fig, ARTIFACTS / "relationships.png", [.09, .54, .82, .29])
        y = paragraph(fig, .515, "Age and water",
                      "Measurements span several discrete curing ages. Stronger results are "
                      "more common at later ages, while the spread at each major age suggests "
                      "that the recipe also matters. Water has a negative overall association "
                      "with strength and substantial scatter.")
        paragraph(fig, y, "PCA and K-means",
                  f"The first two PCs explain {eda['pca_variance'][1]:.1%} of the standardized "
                  "training variance. PCA Ridge tests whether replacing the eight correlated "
                  "inputs with fewer components improves validation. Three-cluster K-means "
                  f"gave a silhouette of {eda['silhouette']:.2f}, suggesting overlapping mix "
                  "profiles. Clusters are exploratory and were excluded from the predictor.")
        picture(fig, ARTIFACTS / "clusters.png", [.18, .075, .64, .255])
        save(pdf, fig)

        fig = page("Model comparison", 4)
        paragraph(fig, .84, "Five-fold grouped cross-validation",
                  "The same recipe groups and folds were used throughout. Grid search selected "
                  "the configuration with the lowest mean fold RMSE for each model. RMSE penalizes "
                  "large errors and keeps MPa units. MAE gives average absolute error and R² "
                  "measures variance explained relative to the mean.")
        hybrids = comparison[comparison["model"].isin(HYBRID_SETTINGS)]
        originals = comparison[~comparison["model"].isin(HYBRID_SETTINGS)]
        comparison_table(fig, originals, [.09, .375, .82, .335])
        paragraph(fig, .34, "What the comparison shows",
                  "The mean baseline establishes the value of learning from the predictors. OLS, "
                  "Ridge, Lasso and Bayesian Ridge had nearly identical RMSE, suggesting limited "
                  "benefit from regularization on the raw linear inputs. Quadratic interactions "
                  "improved accuracy, and engineered Ridge improved further. PCA Ridge performed "
                  "slightly worse than Ridge, suggesting some discarded signal was predictive. "
                  "The single tree captured nonlinear effects. Bagging and random forest reduced "
                  f"its error by averaging trees. {originals.iloc[0]['model']} led the original "
                  f"comparison at {originals.iloc[0]['CV RMSE']:.2f} MPa CV RMSE.")
        save(pdf, fig)

        fig = page("Blended and hybrid models", 5)
        paragraph(fig, .84, "Training the second stage",
                  "All variants use the same five outer recipe folds. Blending, stacking and "
                  "residual correction use three inner recipe folds to generate predictions "
                  "for the second stage. K-means routes each mix to one local stack, whose "
                  "base predictions are cross-fitted within the cluster. Gaussian mixture "
                  "responsibilities weight both expert training and prediction.")
        comparison_table(fig, hybrids, [.09, .37, .82, .32])
        leader = hybrids.iloc[0]
        paragraph(fig, .33, "Selection across all experiments",
                  f"{leader['model']} led the hybrids with {leader['CV RMSE']:.2f} MPa "
                  f"CV RMSE, versus {originals.iloc[0]['CV RMSE']:.2f} MPa for the best "
                  f"original model. {m['model']} had the lowest mean CV RMSE overall. "
                  "We reused the holdout from the original experiment for continuity. "
                  "Validation scores determined model selection, and an external dataset "
                  "would provide an independent follow-up assessment.")
        save(pdf, fig)

        fig = page("Held-out evaluation", 6)
        y = paragraph(fig, .84, m["model"],
                      f"On {m['test_rows']} records from {m['test_recipes']} unseen recipes the "
                      f"model achieved MAE {m['mae']:.2f} MPa, MSE {m['mse']:.2f} MPa², "
                      f"RMSE {m['rmse']:.2f} MPa and R² {m['r2']:.3f}.")
        paragraph(fig, y, "Residuals and predictor contributions",
                  f"Residuals are measured minus predicted strength. The mean is "
                  f"{m['residual_mean']:+.2f} MPa and the largest absolute error is "
                  f"{m['residual_max_abs']:.2f} MPa. MAE is {early.mean():.2f} MPa at ages up "
                  f"to 28 days (n={len(early)}) and {late.mean():.2f} MPa above 28 days "
                  f"(n={len(late)}). Shuffling {', '.join(importance['Feature'].head(3))} "
                  "caused the largest RMSE increases across 20 repeats. Rankings measure model reliance "
                  "and may shift when ingredients are correlated.")
        ax = fig.add_axes([.17, .39, .68, .22])
        ax.scatter(errors["Predicted MPa"], errors["Residual MPa"], s=13, color=ACCENT, alpha=.5)
        ax.axhline(0, color=INK, linewidth=.8)
        ax.set(xlabel="Predicted strength (MPa)", ylabel="Residual (MPa)")
        ax = fig.add_axes([.29, .10, .56, .22])
        ordered = importance.iloc[::-1]
        ax.barh(ordered["Feature"], ordered["RMSE increase"], color=ACCENT)
        ax.set_xlabel("Held-out RMSE increase after shuffling (MPa)")
        save(pdf, fig)

        fig = page("Streamlit demonstration", 7)
        y = paragraph(fig, .84, "Using the application",
                      "The form accepts seven ingredient amounts and curing age. Submit the "
                      "form to see the estimated MPa from the saved pipeline. Model evaluation "
                      "shows grouped CV results, held-out metrics, permutation importance and "
                      "residuals. The Dataset tab explains the source and shows training plots.")
        y = paragraph(fig, y, "Limitations and future work",
                      "Exact recipe grouping can still separate near-identical recipes. The "
                      "dataset lacks detailed curing conditions, material sources and laboratory "
                      "identifiers. Predictions may degrade for new materials or conditions. "
                      "Future work could use a separate lab dataset, validate by material source, "
                      "and assess prediction interval coverage. Use laboratory tests and "
                      "engineering review for decisions involving structural safety.")
        screenshots = [ARTIFACTS / name for name in ["app-prediction.png", "app-evaluation.png"]]
        available = [path for path in screenshots if path.exists()]
        for index, path in enumerate(available):
            picture(fig, path, [.09, y - .225 * (index + 1), .82, .212])
        save(pdf, fig)


if __name__ == "__main__":
    main()
