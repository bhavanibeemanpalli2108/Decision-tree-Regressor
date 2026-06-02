import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score


def infer_feature_types(df, target_column):
    features = [c for c in df.columns if c != target_column]
    categorical, numeric = [], []
    for c in features:
        # treat low-cardinality or integer-like columns as categorical
        if pd.api.types.is_integer_dtype(df[c]) or df[c].nunique() < 20:
            categorical.append(c)
        else:
            numeric.append(c)
    return categorical, numeric


def build_pipeline(categorical_features, numeric_features):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # support different sklearn versions that renamed the `sparse` kwarg
    try:
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ])

    model = DecisionTreeRegressor(random_state=42)

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", model),
    ])

    return pipe


def main(args):
    df = pd.read_csv(args.data)
    target = args.target

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in the data")

    # drop rows with missing target
    df = df.dropna(subset=[target])

    categorical, numeric = infer_feature_types(df, target)

    X = df.drop(columns=[target])
    y = df[target].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    pipe = build_pipeline(categorical, numeric)

    param_dist = {
        "regressor__max_depth": [None, 5, 10, 15, 20],
        "regressor__min_samples_split": [2, 5, 10, 20],
        "regressor__min_samples_leaf": [1, 2, 4, 8],
        "regressor__ccp_alpha": [0.0, 1e-4, 1e-3, 1e-2, 1e-1],
    }

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=args.n_iter,
        cv=5,
        scoring="neg_mean_squared_error",
        random_state=42,
        n_jobs=args.n_jobs,
        verbose=1,
    )

    search.fit(X_train, y_train)

    best = search.best_estimator_

    y_pred = best.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    model_path = outdir / "model.joblib"
    joblib.dump(search, model_path)

    metrics = {"rmse": float(rmse), "r2": float(r2)}
    with open(outdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # save a small artifact describing chosen hyperparameters
    with open(outdir / "best_params.json", "w") as f:
        json.dump(search.best_params_, f, indent=2)

    print("Best params:", search.best_params_)
    print("RMSE:", rmse)
    print("R2:", r2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train DecisionTreeRegressor with tuning and pruning")
    p.add_argument("--data", default="Data/cleaned/cleaned_ola.csv", help="Path to CSV data")
    p.add_argument("--target", default="count", help="Target column name")
    p.add_argument("--output-dir", default="artifacts", help="Directory to write model and metrics")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-iter", type=int, default=30)
    p.add_argument("--n-jobs", type=int, default=-1)

    args = p.parse_args()
    main(args)
