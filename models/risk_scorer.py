"""
Inference module: loads saved models and scores new contract data.

The dashboard calls score_contracts() to get a risk score (0–100) and
a risk level label (Low / Medium / High) for every contract.
"""

import os
import pickle
import numpy as np
import pandas as pd

MODELS_DIR  = os.path.dirname(__file__)
RF_PATH     = os.path.join(MODELS_DIR, "random_forest.pkl")
DNN_PATH    = os.path.join(MODELS_DIR, "dnn_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")


def _load_rf():
    with open(RF_PATH, "rb") as f:
        return pickle.load(f)


def _load_dnn():
    with open(DNN_PATH, "rb") as f:
        return pickle.load(f)


def _load_scaler():
    with open(SCALER_PATH, "rb") as f:
        return pickle.load(f)


def score_contracts(df: pd.DataFrame, model: str = "rf") -> pd.DataFrame:
    """
    Add risk_score (0–100) and risk_level columns to the contracts DataFrame.

    Args:
        df:    Raw contracts DataFrame.
        model: "rf" for Random Forest (default) or "dnn" for Neural Network.

    Returns:
        Original DataFrame with two extra columns:
          - risk_score  : float 0–100 (higher = more at-risk)
          - risk_level  : str "Low" / "Medium" / "High"
    """
    import sys
    sys.path.insert(0, os.path.join(MODELS_DIR, ".."))
    from utils.features import build_features

    X = build_features(df)

    if model == "rf":
        clf    = _load_rf()
        probas = clf.predict_proba(X)[:, 1]
    else:
        clf    = _load_dnn()
        scaler = _load_scaler()
        X_s    = scaler.transform(X)
        probas = clf.predict_proba(X_s)[:, 1]

    scores = (probas * 100).round(1)

    result = df.copy()
    result["risk_score"] = scores
    result["risk_level"] = pd.cut(
        scores,
        bins=[-1, 33, 66, 101],
        labels=["Low", "Medium", "High"],
    )
    return result


def get_model_metrics() -> dict:
    """
    Compute ROC curve, AUC, confusion matrix, precision, recall and F1
    for both models on the held-out test set (same split as training).
    Returns plain Python types so Streamlit cache can serialise the result.
    """
    import sys
    sys.path.insert(0, os.path.join(MODELS_DIR, ".."))
    from utils.features import build_features
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        roc_curve, auc as sk_auc, confusion_matrix,
        precision_score, recall_score, f1_score,
    )

    DATA_PATH = os.path.join(MODELS_DIR, "..", "data", "contracts.csv")
    df = pd.read_csv(DATA_PATH)
    X  = build_features(df)
    y  = df["risk_label"].values

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf     = _load_rf()
    dnn    = _load_dnn()
    scaler = _load_scaler()

    rf_probas          = rf.predict_proba(X_test)[:, 1]
    rf_fpr, rf_tpr, _  = roc_curve(y_test, rf_probas)
    rf_pred            = (rf_probas >= 0.4).astype(int)

    X_test_s              = scaler.transform(X_test)
    dnn_probas            = dnn.predict_proba(X_test_s)[:, 1]
    dnn_fpr, dnn_tpr, _   = roc_curve(y_test, dnn_probas)
    dnn_pred              = (dnn_probas >= 0.4).astype(int)

    return {
        "rf": {
            "fpr":       rf_fpr.tolist(),
            "tpr":       rf_tpr.tolist(),
            "auc":       float(sk_auc(rf_fpr, rf_tpr)),
            "cm":        confusion_matrix(y_test, rf_pred).tolist(),
            "precision": float(precision_score(y_test, rf_pred, zero_division=0)),
            "recall":    float(recall_score(y_test, rf_pred, zero_division=0)),
            "f1":        float(f1_score(y_test, rf_pred, zero_division=0)),
        },
        "dnn": {
            "fpr":       dnn_fpr.tolist(),
            "tpr":       dnn_tpr.tolist(),
            "auc":       float(sk_auc(dnn_fpr, dnn_tpr)),
            "cm":        confusion_matrix(y_test, dnn_pred).tolist(),
            "precision": float(precision_score(y_test, dnn_pred, zero_division=0)),
            "recall":    float(recall_score(y_test, dnn_pred, zero_division=0)),
            "f1":        float(f1_score(y_test, dnn_pred, zero_division=0)),
        },
        "n_test": int(len(y_test)),
    }


def get_feature_importances() -> pd.DataFrame:
    """
    Return Random Forest feature importances as a sorted DataFrame.
    Used by the dashboard to explain why a contract is at risk.
    """
    import sys
    sys.path.insert(0, os.path.join(MODELS_DIR, ".."))
    from utils.features import FEATURE_COLUMNS, get_feature_display_names

    rf      = _load_rf()
    display = get_feature_display_names()

    fi_df = pd.DataFrame({
        "feature":    FEATURE_COLUMNS,
        "label":      [display[c] for c in FEATURE_COLUMNS],
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    return fi_df
