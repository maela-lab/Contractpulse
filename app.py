"""
Global Contract Analytics — Multi-source Contract Operations Dashboard
European Services Division | Contracts across 6 countries

Run with:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
import pandas as pd

# Make sure local modules are importable
sys.path.insert(0, os.path.dirname(__file__))

from database.db      import init_db, upsert_contracts, load_contracts, get_summary_stats
from models.risk_scorer import score_contracts, get_feature_importances
from utils.viz import (
    fig_risk_distribution, fig_risk_by_cpm, fig_score_histogram,
    fig_value_at_risk, fig_feature_importance,
    fig_satisfaction_vs_risk, fig_country_risk, style_risk_table,
)

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ContractPulse | Global Contract Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS: GE blue accent, cleaner tables ────────────────────────────────
st.markdown("""
<style>
    .stMetric label { font-size: 0.8rem; color: #666; }
    .stMetric value { font-size: 1.6rem; font-weight: bold; }
    div[data-testid="metric-container"] {
        background: #f8f9fa;
        border-left: 4px solid #005EB8;
        border-radius: 6px;
        padding: 12px 16px;
    }
    .risk-high   { color: #D62728; font-weight: bold; }
    .risk-medium { color: #FF7F0E; font-weight: bold; }
    .risk-low    { color: #2CA02C; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ── Bootstrap: generate data + train models if first run ─────────────────────
@st.cache_resource(show_spinner="Initialising ContractPulse...")
def bootstrap():
    """Run data generation + model training once per session."""
    data_path = os.path.join("data", "contracts.csv")
    rf_path   = os.path.join("models", "random_forest.pkl")

    if not os.path.exists(data_path):
        from data.generate_data import generate_contracts
        df = generate_contracts()
        df.to_csv(data_path, index=False)

    if not os.path.exists(rf_path):
        import subprocess
        subprocess.run([sys.executable, "models/train.py"], check=True)

    init_db()
    raw = pd.read_csv(data_path)
    scored = score_contracts(raw, model="rf")
    upsert_contracts(scored)
    return True


bootstrap()


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def get_data():
    return load_contracts()


df_all = get_data()


# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("assets/ge_logo.svg", width=80)
    st.title("ContractPulse")
    st.caption("Global Contract Analytics — European Services Division")
    st.divider()

    country_opts = ["All"] + sorted(df_all["country"].unique().tolist())
    sel_country = st.selectbox("Country", country_opts)

    cpm_opts = ["All"] + sorted(df_all["cpm_name"].unique().tolist())
    sel_cpm = st.selectbox("CPM / PFM", cpm_opts)

    risk_opts = ["All", "High", "Medium", "Low"]
    sel_risk = st.selectbox("Risk Level", risk_opts)

    type_opts = ["All"] + sorted(df_all["contract_type"].unique().tolist())
    sel_type = st.selectbox("Contract Type", type_opts)

    st.divider()
    model_choice = st.radio(
        "Scoring Model",
        ["Random Forest", "Neural Network"],
        help="RF = interpretable | DNN = deep learning",
    )

    if st.button("Re-score with selected model", use_container_width=True):
        raw = pd.read_csv(os.path.join("data", "contracts.csv"))
        m = "rf" if model_choice == "Random Forest" else "dnn"
        rescored = score_contracts(raw, model=m)
        upsert_contracts(rescored)
        st.cache_data.clear()
        st.success("Contracts re-scored!")
        st.rerun()

    st.divider()
    st.caption(f"Model: **{model_choice}**")
    st.caption(f"Data: {len(df_all)} contracts loaded")


# ── Apply filters ─────────────────────────────────────────────────────────────
df = df_all.copy()
if sel_country != "All":
    df = df[df["country"] == sel_country]
if sel_cpm != "All":
    df = df[df["cpm_name"] == sel_cpm]
if sel_risk != "All":
    df = df[df["risk_level"] == sel_risk]
if sel_type != "All":
    df = df[df["contract_type"] == sel_type]


# ── Main header ───────────────────────────────────────────────────────────────
st.title("⚡ ContractPulse")
st.markdown(
    "**Consolidated operations view for multi-source service contracts across Europe**  \n"
    "Automates weekly consolidation from ERP exports, Excel files, CRM reports and local operational databases."
)
if len(df) < len(df_all):
    st.info(f"Showing {len(df)} of {len(df_all)} contracts (filters active)")

st.divider()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview", "CPM Analysis", "Contract Detail", "Model Insights"
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    stats = get_summary_stats()

    # KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Contracts",   stats["total_contracts"])
    k2.metric("High Risk",         stats["high_risk"],
              delta=f"{stats['high_risk']/max(stats['total_contracts'],1):.0%}",
              delta_color="inverse")
    k3.metric("Medium Risk",       stats["medium_risk"])
    k4.metric("Portfolio Value",
              f"€{stats['total_value_eur']/1_000_000:.1f}M")
    k5.metric("Value at Risk",
              f"€{stats['value_at_risk_eur']/1_000_000:.1f}M",
              delta=f"{stats['value_at_risk_eur']/max(stats['total_value_eur'],1):.0%}",
              delta_color="inverse")

    st.divider()

    # Charts row 1
    c1, c2 = st.columns([1, 2])
    with c1:
        st.plotly_chart(fig_risk_distribution(df), use_container_width=True, key="donut")
    with c2:
        st.plotly_chart(fig_score_histogram(df), use_container_width=True, key="histogram")

    # Charts row 2
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(fig_country_risk(df), use_container_width=True, key="country")
    with c4:
        st.plotly_chart(fig_satisfaction_vs_risk(df), use_container_width=True, key="scatter")

    st.subheader("Top 10 Contracts by Risk Score")
    top10 = style_risk_table(df).head(10)
    st.dataframe(
        top10,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score", min_value=0, max_value=100, format="%.1f"
            ),
            "Value (€)": st.column_config.NumberColumn(format="€%d"),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — CPM ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Performance Overview by Contract Manager")

    st.plotly_chart(fig_risk_by_cpm(df_all), use_container_width=True, key="cpm_bar")

    st.divider()

    # CPM summary table
    cpm_summary = (
        df_all.groupby("cpm_name")
        .agg(
            contracts    = ("contract_id", "count"),
            high_risk    = ("risk_level", lambda x: (x == "High").sum()),
            medium_risk  = ("risk_level", lambda x: (x == "Medium").sum()),
            avg_score    = ("risk_score", "mean"),
            avg_sat      = ("satisfaction_score", "mean"),
            total_value  = ("contract_value_eur", "sum"),
        )
        .reset_index()
        .sort_values("high_risk", ascending=False)
    )
    cpm_summary.columns = [
        "CPM / PFM", "Contracts", "High Risk", "Medium Risk",
        "Avg Risk Score", "Avg Satisfaction", "Portfolio Value (€)"
    ]
    cpm_summary["Avg Risk Score"] = cpm_summary["Avg Risk Score"].round(1)
    cpm_summary["Avg Satisfaction"] = cpm_summary["Avg Satisfaction"].round(1)

    st.dataframe(
        cpm_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Avg Risk Score": st.column_config.ProgressColumn(
                "Avg Risk Score", min_value=0, max_value=100, format="%.1f"
            ),
            "Portfolio Value (€)": st.column_config.NumberColumn(format="€%d"),
        },
    )

    st.plotly_chart(fig_value_at_risk(df_all), use_container_width=True, key="treemap")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — CONTRACT DETAIL
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Contract Deep Dive")

    # Default to highest-risk contract
    high_risk_ids = (
        df_all.sort_values("risk_score", ascending=False)["contract_id"].tolist()
    )
    default_idx = 0

    sel_contract = st.selectbox(
        "Select a contract",
        options=high_risk_ids,
        index=default_idx,
        help="Contracts sorted by risk score (highest first)",
    )

    row = df_all[df_all["contract_id"] == sel_contract].iloc[0]

    # Risk badge
    level_colors = {"High": "red", "Medium": "orange", "Low": "green"}
    color = level_colors.get(row["risk_level"], "grey")
    st.markdown(
        f"### {row['contract_id']} — {row['client_name']}  "
        f"<span style='color:{color}; font-size:1.2rem'>●</span> "
        f"**{row['risk_level']} Risk** ({row['risk_score']:.1f}/100)",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("CPM / PFM",       row["cpm_name"])
    col1.metric("Country",         "France 🇫🇷" if row["country"] == "FR" else "Belgium 🇧🇪")
    col1.metric("Contract Type",   row["contract_type"])

    col2.metric("Contract Value",  f"€{row['contract_value_eur']:,.0f}")
    col2.metric("Days to Expiry",  int(row["days_to_expiry"]))
    col2.metric("Contract Age",    f"{int(row['contract_age_months'])} months")

    col3.metric("Payment Status",  row["last_payment_status"])
    col3.metric("Satisfaction",    f"{row['satisfaction_score']:.1f} / 10")
    col3.metric("Maintenance Overdue", f"{int(row['maintenance_overdue_days'])} days")

    st.divider()

    # Risk gauge
    fig_gauge = {
        "data": [{
            "type":  "indicator",
            "mode":  "gauge+number",
            "value": row["risk_score"],
            "title": {"text": "Risk Score"},
            "gauge": {
                "axis": {"range": [0, 100]},
                "bar":  {"color": level_colors.get(row["risk_level"], "grey")},
                "steps": [
                    {"range": [0,  33], "color": "#d4edda"},
                    {"range": [33, 66], "color": "#fff3cd"},
                    {"range": [66, 100],"color": "#f8d7da"},
                ],
                "threshold": {
                    "line":  {"color": "black", "width": 3},
                    "thickness": 0.75,
                    "value": row["risk_score"],
                },
            },
        }],
        "layout": {"height": 280, "margin": {"t": 40, "b": 10}},
    }

    import plotly.graph_objects as go
    st.plotly_chart(go.Figure(fig_gauge), use_container_width=True, key="gauge")

    st.subheader("Risk Factors Analysis")
    st.caption(
        "The gauge above is driven by the features below. "
        "The higher a feature weight, the more it influenced this contract's score — "
        "use this to explain the priority to the Contract Manager."
    )
    fi = get_feature_importances()
    st.plotly_chart(fig_feature_importance(fi), use_container_width=True, key="fi_detail")

    with st.expander("Raw contract data"):
        st.json(row.to_dict())


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — MODEL INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Model Comparison: Random Forest vs Neural Network")

    st.markdown("""
    Two models were trained and evaluated on the same consolidated dataset:

    | Model | Why use it | Drawback |
    |---|---|---|
    | **Random Forest** | Interpretable, stable, no scaling needed | Not ideal for very large datasets |
    | **Dense Neural Net (sklearn MLP)** | Captures non-linear patterns, scalable | Black box, needs more data to shine |

    Both models predict **risk_label** (0 = healthy, 1 = action required).
    The Random Forest is used by default because its feature importances
    let us explain *why* a contract is flagged — essential for communicating
    priorities to Contract Managers who are not data scientists.
    """)

    st.divider()
    st.subheader("Random Forest — Feature Importance")
    st.caption(
        "These are the features that most influenced the model's decisions. "
        "This is what you'd show a Service Director to explain a risk score."
    )
    fi = get_feature_importances()
    st.plotly_chart(fig_feature_importance(fi), use_container_width=True, key="fi_model")

    with st.expander("DNN Architecture (sklearn MLPClassifier)"):
        st.code("""
# MLPClassifier = Multi-Layer Perceptron = Dense Neural Network
# Equivalent to a Keras Sequential model for tabular binary classification

dnn = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # two hidden layers: 64 then 32 neurons
    activation="relu",            # ReLU activation on hidden layers
    solver="adam",                # Adam optimiser (same as Keras default)
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,          # holds out 10% of train for validation
    n_iter_no_change=15,          # stop if val loss stagnates for 15 epochs
)
# Input features are StandardScaler-normalised before training
# Output: probability between 0 and 1 (sigmoid equivalent)
        """, language="python")

    with st.expander("Why lower the classification threshold to 0.4?"):
        st.markdown("""
        In maintenance contexts, **a missed risk (false negative) costs more
        than a false alarm (false positive)**.

        - False negative: a contract deteriorates unnoticed → lost client, penalty
        - False positive: unnecessary check-in with the client → small cost

        Lowering the threshold from 0.5 to 0.4 increases recall (we catch more
        real risks) at the expense of slightly lower precision. This is a
        **business decision**, not a technical one.
        """)

    st.divider()
    st.subheader("Full Scored Contracts Table")
    full_table = style_risk_table(df)
    st.dataframe(
        full_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score", min_value=0, max_value=100, format="%.1f"
            ),
            "Value (€)": st.column_config.NumberColumn(format="€%d"),
        },
    )

    csv = full_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download as CSV",
        data=csv,
        file_name="contractpulse_scored.csv",
        mime="text/csv",
    )
