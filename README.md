# Global Contract Analytics

> Multi-source contract operations dashboard for European service divisions

## Business context

A European company manages several hundred maintenance and service contracts across multiple countries.
Each region sends data in different formats:

- **ERP exports** (SAP)
- **Excel files** (manual CPM reporting)
- **CRM reports** (Salesforce)
- **Local operational databases**

Contract Performance Managers currently spend several hours each week manually consolidating
this information to identify:

- Contracts requiring urgent action
- Financial risks (unpaid, expiring)
- Operational delays (maintenance overdue)
- Critical renewals at risk

**Global Contract Analytics automates this consolidation and delivers a single centralised
operational view — replacing the manual weekly process.**

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app bootstraps automatically on first launch:
1. Generates the synthetic multi-source contracts dataset (`data/contracts.csv`)
2. Trains both scoring models (`models/random_forest.pkl`, `models/dnn_model.pkl`)
3. Scores all contracts and persists them in SQLite (`database/contracts.db`)
4. Opens the dashboard

## Project structure

```
projet_Ge/
├── app.py                    # Streamlit dashboard (entry point)
├── requirements.txt
│
├── data/
│   ├── generate_data.py      # Synthetic multi-source dataset (500 contracts, 6 countries)
│   └── contracts.csv         # Generated on first run
│
├── models/
│   ├── train.py              # Train Random Forest + DNN, save to disk
│   ├── risk_scorer.py        # Load models, score new contracts
│   ├── random_forest.pkl     # Saved after training
│   ├── scaler.pkl            # StandardScaler for DNN inputs
│   └── dnn_model.pkl         # Saved MLP model
│
├── database/
│   ├── db.py                 # SQLite read/write helpers
│   └── contracts.db          # Created on first run
│
└── utils/
    ├── features.py           # Feature engineering (raw → ML-ready)
    └── viz.py                # All Plotly chart builders
```

## Dataset schema

| Column | Type | Description |
|---|---|---|
| contract_id | str | Unique identifier (CNT-001 … CNT-500) |
| client_name | str | Customer company name |
| cpm_name | str | Responsible Contract Performance Manager |
| country | str | FR / BE / DE / NL / IT / UK |
| region | str | Western / Central / Southern / Northern Europe |
| data_source | str | SAP ERP / Salesforce CRM / Excel (CPM) / Local OPS DB |
| contract_type | str | CPM or PFM |
| contract_value_eur | int | Contract value in euros |
| days_to_expiry | int | Days until contract end date |
| contract_age_months | int | Months since contract start |
| last_payment_status | str | On Time / Late 30d / Late 60d / Unpaid |
| satisfaction_score | float | Customer satisfaction score (1–10) |
| maintenance_overdue_days | int | Days past scheduled maintenance date |
| nb_incidents_last_6m | int | Reported incidents in the past 6 months |
| renewal_probability | int | CPM estimate of renewal likelihood (%) |
| risk_label | int | Ground truth: 0 = healthy, 1 = action required |

## Risk scoring logic

A contract is labelled **action required** (risk_label = 1) if at least 2 of these
business conditions are true:

1. `days_to_expiry < 60`
2. `last_payment_status` in ["Late 60d", "Unpaid"]
3. `satisfaction_score < 6`
4. `maintenance_overdue_days > 30`
5. `nb_incidents_last_6m >= 3`

The ML model learns this pattern from historical data and generalises to
contracts where the ground truth is not yet known.

## Models

### Random Forest (default)
- 200 trees, max_depth=6, class_weight='balanced'
- Interpretable via feature importances — explains *why* a contract is flagged
- No input scaling required
- Typical AUC-ROC: 0.88–0.93

### Dense Neural Network (sklearn MLPClassifier)
- Architecture: Dense(64, ReLU) → Dense(32, ReLU) → output (sigmoid)
- Inputs normalised with StandardScaler
- Early stopping (patience=20) on validation loss
- Equivalent to a Keras Sequential model for tabular binary classification
- Typical AUC-ROC: 0.85–0.91

Classification threshold: **0.4** (lower than default 0.5 to favour recall —
missing a contract at risk costs more than a false alarm).

## Dashboard tabs

| Tab | Content |
|---|---|
| **Overview** | KPI cards, risk distribution donut, score histogram, country comparison, top-10 action list |
| **CPM Analysis** | Risk breakdown per Contract Manager, portfolio value treemap |
| **Contract Detail** | Risk gauge, feature breakdown, full contract data for any selected contract |
| **Model Insights** | Feature importance, DNN architecture, threshold reasoning, full downloadable scored table |

## Tech stack

| Tool | Purpose |
|---|---|
| pandas 2.x | Data manipulation and consolidation |
| scikit-learn 1.x | Random Forest, MLP, preprocessing, metrics |
| Streamlit 1.x | Interactive web dashboard |
| Plotly 5.x | Interactive charts |
| SQLite (stdlib) | Contract persistence |
