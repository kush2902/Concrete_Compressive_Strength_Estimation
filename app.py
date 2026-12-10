"""Run with python -m streamlit run app.py."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"

st.set_page_config(page_title="Concrete Strength Estimator", layout="wide")
st.title("Concrete Strength Estimator")
st.write("Estimate compressive strength from a concrete mix and its curing age.")
st.caption("AIT511 · Project II · Problem 4.4")


@st.cache_resource
def load_model(artifact_version):
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_evaluation(artifact_version):
    return (
        json.loads((ARTIFACTS / "metrics.json").read_text()),
        pd.read_csv(ARTIFACTS / "comparison.csv"),
        pd.read_csv(ARTIFACTS / "importance.csv"),
        pd.read_csv(ARTIFACTS / "test_predictions.csv"),
    )


if not MODEL_PATH.exists():
    st.error("Train the models first with python train.py, then reload this page.")
    st.stop()

artifact_version = MODEL_PATH.stat().st_mtime_ns
metrics, comparison, importance, errors = load_evaluation(artifact_version)
predict_tab, results_tab, data_tab = st.tabs(["Estimate strength", "Model evaluation", "Dataset"])
with predict_tab:
    left, right = st.columns([2, 1], gap="large")
    with left:
        with st.form("concrete_mix"):
            st.subheader("Mix design")
            fields = st.columns(2)
            values = {}
            for i, (feature, limits) in enumerate(metrics["inputs"].items()):
                is_age = feature == "Curing age"
                unit = "days" if is_age else "kg/m³"
                value_type = int if is_age else float
                with fields[i % 2]:
                    values[feature] = st.number_input(
                        f"{feature} ({unit})", min_value=value_type(limits["min"]),
                        max_value=value_type(limits["max"]), value=value_type(limits["default"]),
                        step=1 if is_age else 0.1, format="%d" if is_age else "%.3f",
                    )
            submitted = st.form_submit_button("Estimate strength", type="primary")
    with right:
        st.subheader("Estimated strength")
        if submitted:
            prediction = load_model(artifact_version).predict(pd.DataFrame([values]))[0]
            st.metric("Compressive strength", f"{prediction:.2f} MPa")
        else:
            st.write("Submit the mix to see the estimate.")
        st.caption(f"Selected model: {metrics['model']}")
        st.info("Educational estimate. Use laboratory tests and applicable standards for engineering decisions. Unfamiliar combinations can reduce accuracy, even within the individual input ranges.")

with results_tab:
    st.subheader("Performance on held-out recipes")
    labels = {"mae": ("MAE", "MPa"), "mse": ("MSE", "MPa²"),
              "rmse": ("RMSE", "MPa"), "r2": ("R²", "")}
    for column, (key, (label, unit)) in zip(st.columns(4), labels.items()):
        column.metric(label, f"{metrics[key]:.3f} {unit}".strip())
    st.caption(f"{metrics['test_rows']} measurements from {metrics['test_recipes']} held-out recipes. Model selection used five grouped training folds.")
    st.subheader("Cross-validation comparison")
    st.dataframe(comparison.drop(columns="best_parameters").round(3),
                 use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Feature importance")
        st.bar_chart(importance.set_index("Feature")[["RMSE increase"]], horizontal=True)
        st.caption("Increase in held-out RMSE (MPa) when a feature is shuffled. Correlated inputs can affect the ranking.")
    with right:
        st.subheader("Residuals")
        st.scatter_chart(errors, x="Predicted MPa", y="Residual MPa")
        st.caption("Residual = measured strength minus predicted strength.")

with data_tab:
    st.subheader("Concrete Compressive Strength")
    st.write(f"The UCI dataset contains {metrics['raw_rows']:,} measurements, seven ingredient quantities and curing age. The continuous target is measured strength in MPa.")
    st.markdown("[UCI dataset and citation](https://doi.org/10.24432/C5PK67)")
    st.image(str(ARTIFACTS / "distributions.png"), caption="Training distributions")
    st.image(str(ARTIFACTS / "relationships.png"), caption="Training observations")
