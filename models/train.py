"""
Trains and evaluates two risk classification models:
  1. Random Forest     — interpretable, robust baseline
  2. MLP Neural Network (scikit-learn) — demonstrates deep learning capability

Both models predict risk_label (0 = healthy, 1 = at-risk) from contract features.
Trained models are saved to models/ so app.py can load them at startup.

Note on the DNN choice:
  sklearn's MLPClassifier is a fully-connected dense neural network.
  Architecture used: 10 inputs → Dense(64) → Dense(32) → 1 output (sigmoid).
  It is equivalent to a Keras Sequential model for tabular classification.
  We use it here because it requires no extra dependency beyond scikit-learn.
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.ensemble        import RandomForestClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import StandardScaler
from sklearn.utils           import compute_sample_weight
from sklearn.metrics         import (
    classification_report, roc_auc_score, confusion_matrix
)

# Paths
MODELS_DIR  = os.path.dirname(__file__)
DATA_PATH   = os.path.join(MODELS_DIR, "..", "data", "contracts.csv")
RF_PATH     = os.path.join(MODELS_DIR, "random_forest.pkl")
DNN_PATH    = os.path.join(MODELS_DIR, "dnn_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")


def load_data():
    """Load contracts CSV and build feature matrix X and label vector y."""
    import sys
    sys.path.insert(0, os.path.join(MODELS_DIR, ".."))
    from utils.features import build_features

    df = pd.read_csv(DATA_PATH)
    X  = build_features(df)
    y  = df["risk_label"].values
    return X, y, df


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """
    Train a Random Forest with class_weight='balanced' to handle the
    ~30% / 70% class imbalance in at-risk vs healthy contracts.
    """
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def train_dnn(X_train, y_train, scaler: StandardScaler) -> MLPClassifier:
    """
    Train a Multi-Layer Perceptron (dense neural network).

    Architecture: Dense(64, relu) -> Dense(32, relu) -> output (sigmoid)
    This mirrors a Keras Sequential model for binary classification.

    Inputs are scaled because neural networks are sensitive to feature magnitude.
    Sample weights compensate for class imbalance (few at-risk contracts).
    early_stopping=True prevents overfitting on the training set.
    """
    X_train_s = scaler.transform(X_train)

    # Give at-risk contracts more weight so the model doesn't ignore them
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    dnn = MLPClassifier(
        hidden_layer_sizes=(64, 32),   # two hidden layers: 64 then 32 neurons
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,           # holds out 10% of train for validation
        validation_fraction=0.15,
        n_iter_no_change=20,           # equivalent to patience=20
        random_state=42,
    )
    dnn.fit(X_train_s, y_train, sample_weight=sample_weights)
    return dnn


def evaluate(name: str, model, X_test, y_test, scaler=None) -> float:
    """Print classification metrics and return AUC-ROC."""
    if scaler is not None:
        X_input = scaler.transform(X_test)
        y_proba = model.predict_proba(X_input)[:, 1]
    else:
        y_proba = model.predict_proba(X_test)[:, 1]

    # Lower threshold: prefer recall over precision (missing a risk is costly)
    y_pred = (y_proba >= 0.4).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  AUC-ROC : {auc:.3f}")
    print(classification_report(y_test, y_pred,
                                target_names=["Healthy", "At-Risk"]))
    print(f"  Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")
    return auc


def main():
    print("Loading data...")
    X, y, df = load_data()

    # Stratified split keeps the same risk ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    print(f"Risk rate (train): {y_train.mean():.1%}  "
          f"(test): {y_test.mean():.1%}")

    # ── Random Forest ────────────────────────────────────────────────────────
    print("\nTraining Random Forest...")
    rf = train_random_forest(X_train, y_train)

    cv_scores = cross_val_score(rf, X_train, y_train,
                                cv=5, scoring="roc_auc", n_jobs=-1)
    print(f"  Cross-val AUC (5-fold): {cv_scores.mean():.3f} "
          f"± {cv_scores.std():.3f}")
    rf_auc = evaluate("Random Forest", rf, X_test, y_test)

    # ── Dense Neural Network ─────────────────────────────────────────────────
    print("\nTraining Dense Neural Network (MLP)...")
    scaler = StandardScaler()
    scaler.fit(X_train)
    dnn    = train_dnn(X_train, y_train, scaler)
    dnn_auc = evaluate("DNN - MLP (64->32->1)", dnn, X_test, y_test, scaler)

    # ── Save to disk ─────────────────────────────────────────────────────────
    with open(RF_PATH, "wb") as f:
        pickle.dump(rf, f)
    with open(DNN_PATH, "wb") as f:
        pickle.dump(dnn, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nAll models saved to {MODELS_DIR}/")
    print(f"  RF AUC: {rf_auc:.3f}  |  DNN AUC: {dnn_auc:.3f}")
    winner = "RF" if rf_auc >= dnn_auc else "DNN"
    print(f"  Winner: {winner}  (RF preferred for interpretability)")


if __name__ == "__main__":
    main()
