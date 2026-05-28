"""
Feature engineering for the ContractPulse risk model.

Transforms raw contract columns into numeric features the ML models can consume.
All transformations are stateless (no fitted state) so they can be applied to
new data at inference time without a separate transform step.
"""

import pandas as pd
import numpy as np

# Ordinal encoding: worse payment = higher number
PAYMENT_RISK_MAP = {
    "On Time": 0,
    "Late 30d": 1,
    "Late 60d": 2,
    "Unpaid":   3,
}

# Features the models actually use (in this exact order)
FEATURE_COLUMNS = [
    "days_to_expiry",
    "payment_risk",
    "satisfaction_score",
    "maintenance_overdue_days",
    "nb_incidents_last_6m",
    "contract_value_log",
    "urgency_index",
    "renewal_probability",
    "contract_age_months",
    "is_belgium",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the raw contracts DataFrame and returns a DataFrame with only
    the numeric feature columns listed in FEATURE_COLUMNS.

    Args:
        df: Raw contracts DataFrame (output of generate_data.py).

    Returns:
        DataFrame with columns matching FEATURE_COLUMNS, same row order.
    """
    feat = pd.DataFrame(index=df.index)

    # Direct passthrough columns
    feat["days_to_expiry"]           = df["days_to_expiry"]
    feat["satisfaction_score"]       = df["satisfaction_score"]
    feat["maintenance_overdue_days"] = df["maintenance_overdue_days"]
    feat["nb_incidents_last_6m"]     = df["nb_incidents_last_6m"]
    feat["renewal_probability"]      = df["renewal_probability"]
    feat["contract_age_months"]      = df["contract_age_months"]

    # Ordinal encoding of payment status
    feat["payment_risk"] = df["last_payment_status"].map(PAYMENT_RISK_MAP)

    # Log of contract value reduces the influence of very large contracts
    feat["contract_value_log"] = np.log1p(df["contract_value_eur"])

    # Urgency index: high when expiry is soon AND maintenance is overdue
    # Adding 1 to days_to_expiry avoids division by zero
    feat["urgency_index"] = (
        df["maintenance_overdue_days"] / 30.0 +
        100.0 / (df["days_to_expiry"] + 1)
    )

    # Binary flag: Belgium contracts sometimes have different risk profiles
    feat["is_belgium"] = (df["country"] == "BE").astype(int)

    return feat[FEATURE_COLUMNS]


def get_feature_display_names() -> dict:
    """Human-readable labels for feature importance charts."""
    return {
        "days_to_expiry":            "Days to Contract Expiry",
        "payment_risk":              "Payment Status Risk",
        "satisfaction_score":        "Customer Satisfaction (1–10)",
        "maintenance_overdue_days":  "Maintenance Overdue (days)",
        "nb_incidents_last_6m":      "Incidents Last 6 Months",
        "contract_value_log":        "Contract Value (log €)",
        "urgency_index":             "Urgency Index",
        "renewal_probability":       "Renewal Probability (%)",
        "contract_age_months":       "Contract Age (months)",
        "is_belgium":                "Belgium Contract",
    }
