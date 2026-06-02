import json
import subprocess
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "Data" / "cleaned" / "cleaned_ola.csv"
ARTIFACTS = PROJECT_ROOT / "artifacts"

st.set_page_config(page_title="DecisionTreeRegressor App", layout="wide")

st.markdown(
    """
    <style>
        .css-18e3th9 {background-color: #e8f4ff;}
        .css-1d391kg {background-color: #e8f4ff;}
        .stButton>button {background-color: #8ecae6; color: #03396c;}
        .stSidebar {background-color: #dbeefb;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("DecisionTreeRegressor — Demo")
st.write("Select the dataset features you want to input and predict, then press Predict.")

st.sidebar.header("Controls")

data_file = st.sidebar.text_input("Data CSV path", str(DATA_PATH))
ntarget = st.sidebar.text_input("Target column", "count")
train_iters = st.sidebar.number_input(
    "Training iterations (RandomizedSearchCV)", min_value=1, value=20
)
run_train = st.sidebar.button("Retrain model")


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


def load_model(path):
    if path.exists():
        return joblib.load(path)
    return None


def get_fill_value(series):
    if pd.api.types.is_numeric_dtype(series):
        return float(series.median())
    return series.mode().iloc[0]


def is_categorical(series):
    return pd.api.types.is_integer_dtype(series) or series.nunique() < 20


def build_input_values(df, selected_features):
    values = {}
    for feature in selected_features:
        series = df[feature]
        if is_categorical(series):
            opts = sorted(series.dropna().unique().tolist())
            values[feature] = st.sidebar.selectbox(feature, opts)
        else:
            col_min = float(series.min())
            col_max = float(series.max())
            values[feature] = st.sidebar.number_input(
                feature,
                value=float(series.mean()),
                min_value=col_min,
                max_value=col_max,
            )
    return values


def build_input_row(df, target, selected_features, input_vals):
    full_cols = [c for c in df.columns if c != target]
    row = {}
    for feature in full_cols:
        if feature in input_vals:
            row[feature] = input_vals[feature]
        else:
            row[feature] = get_fill_value(df[feature])
    return pd.DataFrame([row])


df = load_data(data_file)

if ntarget not in df.columns:
    st.error(f"Target column '{ntarget}' not found in the dataset.")
    st.stop()

feature_cols = [c for c in df.columns if c != ntarget]
# allow manual entry for all features if the user prefers
manual_mode = st.sidebar.checkbox("Manually input all features", value=False)
if manual_mode:
    selected_features = feature_cols
else:
    selected_features = st.sidebar.multiselect(
        "Feature inputs for prediction",
        feature_cols,
        default=feature_cols,
    )

if not selected_features:
    st.warning("Please select at least one feature for prediction.")

st.subheader("Dataset preview")
st.dataframe(df.head())

model_path = ARTIFACTS / "model.joblib"
metrics_path = ARTIFACTS / "metrics.json"
params_path = ARTIFACTS / "best_params.json"

model = load_model(model_path)

if model is not None and metrics_path.exists():
    st.subheader("Model metrics")
    with open(metrics_path) as f:
        metrics = json.load(f)
    st.json(metrics)

    if params_path.exists():
        st.subheader("Best hyperparameters")
        with open(params_path) as f:
            st.json(json.load(f))

# If model exists, compute predictions on the dataset and show visualizations
if model is not None:
    try:
        X_all = df.drop(columns=[ntarget])
        y_all = df[ntarget]
        preds = model.predict(X_all)

        rmse_all = float(np.sqrt(mean_squared_error(y_all, preds)))
        r2_all = float(r2_score(y_all, preds))

        st.subheader("Dataset-level metrics (predictions on full dataset)")
        st.metric("RMSE", f"{rmse_all:.3f}")
        st.metric("R2", f"{r2_all:.3f}")

        # Scatter actual vs predicted
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(x=y_all, y=preds, ax=ax, color="#0077b6")
        ax.plot([y_all.min(), y_all.max()], [y_all.min(), y_all.max()], "--", color="#023e8a")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Actual vs Predicted")
        st.pyplot(fig)

        # Residuals histogram
        resid = y_all - preds
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.histplot(resid, bins=30, kde=True, color="#48cae4", ax=ax2)
        ax2.set_title("Residuals distribution")
        st.pyplot(fig2)

        # Feature importances, if available
        try:
            best = model.best_estimator_
            reg = best.named_steps["regressor"]
            pre = best.named_steps["preprocessor"]

            # try to get transformed feature names
            try:
                feature_names = pre.get_feature_names_out(X_all.columns)
            except Exception:
                # fallback: use original columns
                feature_names = X_all.columns

            importances = reg.feature_importances_
            if importances is not None and len(importances) == len(feature_names):
                fi = pd.DataFrame({"feature": feature_names, "importance": importances})
                fi = fi.sort_values("importance", ascending=False).head(30)
                fig3, ax3 = plt.subplots(figsize=(8, 6))
                sns.barplot(data=fi, x="importance", y="feature", palette="Blues_d", ax=ax3)
                ax3.set_title("Top feature importances")
                st.pyplot(fig3)
        except Exception:
            st.info("Feature importances not available for this model/pipeline.")
    except Exception as e:
        st.error(f"Error computing visualizations: {e}")

if selected_features:
    st.subheader("Prediction input")
    input_vals = build_input_values(df, selected_features)

    missing_features = [f for f in feature_cols if f not in selected_features]
    if missing_features:
        st.info(
            "Features not selected for manual input will use dataset default values: "
            + ", ".join(missing_features)
        )

    if st.button("Predict"):
        if model is None:
            st.error("No trained model found. Retrain or run training first.")
        else:
            X = build_input_row(df, ntarget, selected_features, input_vals)
            pred = model.predict(X)
            st.success(f"Predicted {ntarget}: {pred[0]:.2f}")
            with st.expander("Prediction input row"):
                st.dataframe(X)

if run_train:
    st.info("Starting training — this may take a while.")
    cmd = [
        "python",
        "src/train.py",
        "--data",
        data_file,
        "--target",
        ntarget,
        "--n-iter",
        str(train_iters),
        "--n-jobs",
        "1",
    ]
    with st.spinner("Training..."):
        subprocess.run(cmd, check=True)
    st.experimental_rerun()
