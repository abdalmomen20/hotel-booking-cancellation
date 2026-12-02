"""Train the model and save the artifact that app/main.py expects.

Usage:  python src/train.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.preprocessing import CATEGORICAL_FEATURES, load_and_prepare  # noqa: E402


def build_model(cfg: dict):
    if cfg["model"]["name"] == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**cfg["model"]["xgboost"])
    return RandomForestClassifier(**cfg["model"]["random_forest"])


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    df = load_and_prepare(str(ROOT / cfg["data"]["path"]))

    target = cfg["data"]["target"]
    X, y = df.drop(columns=target), df[target]
    feature_names = list(X.columns)
    numeric = [c for c in feature_names if c not in CATEGORICAL_FEATURES]
    seed = cfg["data"]["random_state"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=seed, stratify=y)

    # Random oversampling on the TRAIN set only (same idea as the notebook)
    train = X_train.assign(**{target: y_train})
    minority = train[train[target] == 1]
    majority = train[train[target] == 0]
    if len(minority) < len(majority):
        minority = resample(minority, replace=True, n_samples=len(majority), random_state=seed)
    else:
        majority = resample(majority, replace=True, n_samples=len(minority), random_state=seed)
    train = pd.concat([majority, minority]).sample(frac=1, random_state=seed)
    X_res, y_res = train.drop(columns=target), train[target]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         CATEGORICAL_FEATURES),
    ])
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", build_model(cfg))])
    pipeline.fit(X_res, y_res)

    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))

    artifact = {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_names": {0: "Not Canceled", 1: "Canceled"},
    }
    out = ROOT / cfg["model"]["output_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out, compress=3)
    print(f"Saved model -> {out} ({out.stat().st_size / 1e6:.1f} MB)")

    m = ROOT / cfg["reports"]["metrics_path"]
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
