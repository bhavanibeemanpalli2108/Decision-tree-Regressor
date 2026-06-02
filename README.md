# DecisionTreeRegressor pipeline

This project trains a DecisionTreeRegressor on the provided cleaned dataset (`Data/cleaned/cleaned_ola.csv`) with hyperparameter tuning and pruning (via `ccp_alpha`).

Quick start:

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run training:

```bash
python src/train.py --data "Data/cleaned/cleaned_ola.csv" --target count --output-dir artifacts
```

Outputs are written to the `artifacts/` directory: `model.joblib`, `metrics.json`, and `best_params.json`.
