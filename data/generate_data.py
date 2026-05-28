"""
Generates a synthetic multi-source dataset of 500 service contracts
spanning 6 European countries.

Each row simulates one active maintenance or service contract managed by a
Contract Performance Manager (CPM) or Portfolio Manager (PFM).

The data_source column reflects the real consolidation challenge — each region
sends data in a different format:
  - SAP ERP        (main ERP, FR / BE)
  - Salesforce CRM (commercial platform, DE / UK)
  - Excel (CPM)    (manual reporting, NL / IT)
  - Local OPS DB   (legacy operational databases, mixed regions)

Global Contract Analytics standardises all these sources into one
centralised operational view, replacing the manual weekly consolidation
process done by Contract Managers.

The risk_label column (0 = healthy, 1 = action required) is derived from
business rules so the ML scoring model has a meaningful signal to learn from.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

N = 500

COUNTRIES = ["FR", "BE", "DE", "NL", "IT", "UK"]
COUNTRY_WEIGHTS = [0.30, 0.15, 0.20, 0.10, 0.12, 0.13]

REGION_MAP = {
    "FR": "Western Europe",
    "BE": "Western Europe",
    "NL": "Western Europe",
    "DE": "Central Europe",
    "IT": "Southern Europe",
    "UK": "Northern Europe",
}

CLIENT_NAMES = {
    "FR": ["EDF Production", "TotalEnergies", "Engie France", "Veolia Energie",
           "Dalkia", "CNR Energie", "Voltalia", "Neoen"],
    "BE": ["Engie Electrabel", "SPE Luminus", "Elia Group", "Fluxys Belgium",
           "DEME Group", "Belfius Energie", "Eoly Cooperative"],
    "DE": ["Siemens Energy", "RWE Power", "E.ON Generation", "Uniper SE",
           "EnBW Energie", "Vattenfall Europe", "MVV Energie"],
    "NL": ["Shell Energy NL", "Vattenfall Nederland", "Eneco Group",
           "Nuon Energy", "Delta Energie", "Alliander"],
    "IT": ["Enel Italia", "Eni SpA", "Edison SpA", "A2A Energia",
           "Terna SpA", "Snam SpA"],
    "UK": ["BP Energy", "Centrica Energy", "National Grid",
           "EDF Energy UK", "SSE Energy", "Drax Group"],
}

# Source systems reflect different levels of digitisation by market
DATA_SOURCES = ["SAP ERP", "Salesforce CRM", "Excel (CPM)", "Local OPS DB"]
DATA_SOURCE_WEIGHTS = [0.38, 0.28, 0.22, 0.12]

CPM_NAMES = [
    "Alice Martin", "Bruno Lefevre", "Claire Dupont", "David Moreau",
    "Emma Bernard", "François Petit", "Gaëlle Simon", "Henri Robert",
    "Isabelle Laurent", "Jacques Thomas",
    "James Wilson", "Lena Fischer", "Marco Rossi", "Sophie van den Berg",
]

CONTRACT_TYPES = ["CPM", "PFM"]
PAYMENT_STATUSES = ["On Time", "Late 30d", "Late 60d", "Unpaid"]
PAYMENT_WEIGHTS = [0.55, 0.25, 0.12, 0.08]


def generate_contracts() -> pd.DataFrame:
    """Build the full synthetic multi-source contracts DataFrame."""

    countries     = np.random.choice(COUNTRIES, size=N, p=COUNTRY_WEIGHTS)
    regions       = [REGION_MAP[c] for c in countries]
    clients       = [np.random.choice(CLIENT_NAMES[c]) for c in countries]
    data_sources  = np.random.choice(DATA_SOURCES, size=N, p=DATA_SOURCE_WEIGHTS)
    cpm_names     = np.random.choice(CPM_NAMES, size=N)
    contract_types = np.random.choice(CONTRACT_TYPES, size=N, p=[0.6, 0.4])

    contract_values = np.random.lognormal(mean=12.5, sigma=0.8, size=N).round(-3)
    contract_values = np.clip(contract_values, 50_000, 5_000_000).astype(int)

    days_to_expiry = np.array([int(d) for d in np.random.choice(
        [
            np.random.randint(1, 30),
            np.random.randint(31, 90),
            np.random.randint(91, 365),
            np.random.randint(366, 730),
        ],
        size=N,
        p=[0.10, 0.20, 0.45, 0.25],
    )])

    contract_age_months = np.random.randint(1, 60, size=N)

    payment_statuses = np.random.choice(PAYMENT_STATUSES, size=N, p=PAYMENT_WEIGHTS)

    satisfaction_scores = np.clip(
        np.random.normal(loc=7.2, scale=1.5, size=N), 1, 10
    ).round(1)

    maintenance_overdue = np.array([int(d) for d in np.random.choice(
        [0, np.random.randint(1, 30), np.random.randint(31, 90), np.random.randint(91, 180)],
        size=N,
        p=[0.50, 0.25, 0.15, 0.10],
    )])

    nb_incidents = np.random.choice(
        [0, 1, 2, 3, 4, 5], size=N, p=[0.40, 0.28, 0.17, 0.09, 0.04, 0.02]
    )

    renewal_proba = np.clip(
        np.random.normal(loc=72, scale=20, size=N), 5, 99
    ).round(0).astype(int)

    # -----------------------------------------------------------------------
    # PRIORITY LABEL — business rule (not random)
    # A contract requires action if at least 2 of these conditions are true:
    #   1. Contract expires within 60 days
    #   2. Payment is late 60d or unpaid
    #   3. Customer satisfaction below 6
    #   4. Maintenance overdue by more than 30 days
    #   5. 3 or more incidents in the last 6 months
    # -----------------------------------------------------------------------
    cond1 = days_to_expiry < 60
    cond2 = np.isin(payment_statuses, ["Late 60d", "Unpaid"])
    cond3 = satisfaction_scores < 6
    cond4 = maintenance_overdue > 30
    cond5 = nb_incidents >= 3

    risk_score_raw = (
        cond1.astype(int) + cond2.astype(int) +
        cond3.astype(int) + cond4.astype(int) + cond5.astype(int)
    )
    risk_label = (risk_score_raw >= 2).astype(int)

    df = pd.DataFrame({
        "contract_id":              [f"CNT-{i:03d}" for i in range(1, N + 1)],
        "client_name":              clients,
        "cpm_name":                 cpm_names,
        "country":                  countries,
        "region":                   regions,
        "data_source":              data_sources,
        "contract_type":            contract_types,
        "contract_value_eur":       contract_values,
        "days_to_expiry":           days_to_expiry,
        "contract_age_months":      contract_age_months,
        "last_payment_status":      payment_statuses,
        "satisfaction_score":       satisfaction_scores,
        "maintenance_overdue_days": maintenance_overdue,
        "nb_incidents_last_6m":     nb_incidents,
        "renewal_probability":      renewal_proba,
        "risk_label":               risk_label,
    })

    return df


if __name__ == "__main__":
    df = generate_contracts()
    out_path = os.path.join(os.path.dirname(__file__), "contracts.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} contracts -> {out_path}")
    print(f"Countries: {df['country'].value_counts().to_dict()}")
    print(f"Data sources: {df['data_source'].value_counts().to_dict()}")
    print(f"Action required: {df['risk_label'].value_counts().to_dict()}")
