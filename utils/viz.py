"""
Plotly chart builders for the Global Contract Analytics dashboard.

Each function takes a DataFrame and returns a plotly Figure object.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

COLOR_HIGH   = "#D62728"
COLOR_MEDIUM = "#FF7F0E"
COLOR_LOW    = "#2CA02C"
COLOR_GE     = "#005EB8"

RISK_COLOR_MAP = {
    "High":   COLOR_HIGH,
    "Medium": COLOR_MEDIUM,
    "Low":    COLOR_LOW,
}

COUNTRY_LABELS = {
    "FR": "France",
    "BE": "Belgium",
    "DE": "Germany",
    "NL": "Netherlands",
    "IT": "Italy",
    "UK": "United Kingdom",
}

SOURCE_COLORS = {
    "SAP ERP":        "#005EB8",
    "Salesforce CRM": "#00A1E0",
    "Excel (CPM)":    "#217346",
    "Local OPS DB":   "#767676",
}


def fig_risk_distribution(df: pd.DataFrame) -> go.Figure:
    """Donut chart: proportion of High / Medium / Low priority contracts."""
    counts = df["risk_level"].value_counts().reset_index()
    counts.columns = ["risk_level", "count"]

    fig = px.pie(
        counts,
        names="risk_level",
        values="count",
        hole=0.55,
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        title="Portfolio Priority Distribution",
    )
    fig.update_traces(textposition="outside", textinfo="percent+label")
    fig.update_layout(showlegend=False, margin=dict(t=50, b=10, l=10, r=10))
    return fig


def fig_risk_by_cpm(df: pd.DataFrame) -> go.Figure:
    """Stacked bar: priority level count per CPM, sorted by high-priority count."""
    grouped = (
        df.groupby(["cpm_name", "risk_level"])
          .size()
          .reset_index(name="count")
    )
    order = (
        grouped[grouped["risk_level"] == "High"]
        .sort_values("count", ascending=False)["cpm_name"]
        .tolist()
    )
    all_cpms = df["cpm_name"].unique().tolist()
    order += [c for c in all_cpms if c not in order]

    fig = px.bar(
        grouped,
        x="cpm_name",
        y="count",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        title="Priority Level per CPM / PFM",
        labels={"cpm_name": "CPM / PFM", "count": "Contracts"},
        category_orders={"cpm_name": order, "risk_level": ["High", "Medium", "Low"]},
    )
    fig.update_layout(
        xaxis_tickangle=-30,
        legend_title="Priority",
        margin=dict(t=50, b=80),
    )
    return fig


def fig_score_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of priority scores (0–100) with colour bands."""
    fig = go.Figure()
    fig.add_vrect(x0=0,  x1=33,  fillcolor=COLOR_LOW,    opacity=0.08, line_width=0)
    fig.add_vrect(x0=33, x1=66,  fillcolor=COLOR_MEDIUM,  opacity=0.08, line_width=0)
    fig.add_vrect(x0=66, x1=100, fillcolor=COLOR_HIGH,    opacity=0.08, line_width=0)

    fig.add_trace(go.Histogram(
        x=df["risk_score"],
        nbinsx=20,
        marker_color=COLOR_GE,
        opacity=0.8,
        name="Contracts",
    ))
    fig.update_layout(
        title="Distribution of Priority Scores",
        xaxis_title="Priority Score (0 = no action needed, 100 = critical)",
        yaxis_title="Number of Contracts",
        bargap=0.05,
        margin=dict(t=50, b=40),
    )
    return fig


def fig_value_at_risk(df: pd.DataFrame) -> go.Figure:
    """Treemap: contract value grouped by priority level then client."""
    fig = px.treemap(
        df,
        path=["risk_level", "client_name"],
        values="contract_value_eur",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        title="Portfolio Value by Priority Level & Client  (€)",
    )
    fig.update_traces(textinfo="label+value+percent root")
    fig.update_layout(margin=dict(t=50, b=10))
    return fig


def fig_feature_importance(fi_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of the top risk drivers used by the scoring model."""
    fig = px.bar(
        fi_df.head(8),
        x="importance",
        y="label",
        orientation="h",
        title="Top Priority Drivers  (scoring model feature weights)",
        color="importance",
        color_continuous_scale=["#AED6F1", COLOR_GE],
        labels={"importance": "Weight", "label": ""},
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        coloraxis_showscale=False,
        margin=dict(t=50, b=20),
    )
    return fig


def fig_satisfaction_vs_risk(df: pd.DataFrame) -> go.Figure:
    """Scatter: satisfaction score vs priority score, coloured by priority level."""
    fig = px.scatter(
        df,
        x="satisfaction_score",
        y="risk_score",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        hover_data=["contract_id", "client_name", "cpm_name", "contract_value_eur"],
        title="Customer Satisfaction vs Priority Score",
        labels={
            "satisfaction_score": "Customer Satisfaction (1–10)",
            "risk_score": "Priority Score (0–100)",
        },
        size="contract_value_eur",
        size_max=20,
    )
    fig.update_layout(margin=dict(t=50, b=20))
    return fig


def fig_country_risk(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing priority distribution across all countries."""
    df_plot = df.copy()
    df_plot["country_label"] = df_plot["country"].map(COUNTRY_LABELS).fillna(df_plot["country"])

    grouped = (
        df_plot.groupby(["country_label", "risk_level"])
               .size()
               .reset_index(name="count")
    )
    country_order = (
        df_plot.groupby("country_label")["risk_score"].mean()
               .sort_values(ascending=False).index.tolist()
    )
    fig = px.bar(
        grouped,
        x="country_label",
        y="count",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        barmode="group",
        title="Priority Distribution by Country",
        labels={"country_label": "Country", "count": "Contracts"},
        category_orders={"country_label": country_order,
                         "risk_level": ["High", "Medium", "Low"]},
    )
    fig.update_layout(margin=dict(t=50, b=20), legend_title="Priority")
    return fig


def fig_source_breakdown(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart: number of contracts consolidated per source system."""
    grouped = (
        df.groupby("data_source")
          .agg(contracts=("contract_id", "count"))
          .reset_index()
          .sort_values("contracts", ascending=True)
    )
    colors = [SOURCE_COLORS.get(s, COLOR_GE) for s in grouped["data_source"]]

    fig = go.Figure(go.Bar(
        x=grouped["contracts"],
        y=grouped["data_source"],
        orientation="h",
        marker_color=colors,
        text=grouped["contracts"],
        textposition="outside",
    ))
    fig.update_layout(
        title="Contracts Consolidated by Source System",
        xaxis_title="Number of Contracts",
        yaxis_title="",
        margin=dict(t=50, b=20, l=20, r=40),
        height=250,
    )
    return fig


def fig_europe_choropleth(df: pd.DataFrame) -> go.Figure:
    """Choropleth map of Europe: average risk score per country."""
    ISO3 = {"FR": "FRA", "BE": "BEL", "DE": "DEU", "NL": "NLD", "IT": "ITA", "UK": "GBR"}

    stats = (
        df.groupby("country")
        .agg(
            avg_score =("risk_score",  "mean"),
            high_risk =("risk_level",  lambda x: (x == "High").sum()),
            contracts =("contract_id", "count"),
        )
        .reset_index()
    )
    stats["iso3"]         = stats["country"].map(ISO3)
    stats["country_name"] = stats["country"].map(COUNTRY_LABELS).fillna(stats["country"])
    stats["avg_score"]    = stats["avg_score"].round(1)

    fig = px.choropleth(
        stats,
        locations="iso3",
        color="avg_score",
        hover_name="country_name",
        hover_data={"contracts": True, "high_risk": True, "avg_score": ":.1f", "iso3": False},
        color_continuous_scale=["#2CA02C", "#FF7F0E", "#D62728"],
        range_color=[20, 80],
        scope="europe",
        title="Average Risk Score by Country",
        labels={"avg_score": "Avg Risk Score", "contracts": "Contracts", "high_risk": "High Risk"},
    )
    fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
    return fig


def fig_roc_curves(metrics: dict) -> go.Figure:
    """ROC curves for Random Forest and DNN on the test set."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=metrics["rf"]["fpr"],
        y=metrics["rf"]["tpr"],
        name=f"Random Forest  (AUC = {metrics['rf']['auc']:.3f})",
        line=dict(color=COLOR_GE, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=metrics["dnn"]["fpr"],
        y=metrics["dnn"]["tpr"],
        name=f"Neural Network  (AUC = {metrics['dnn']['auc']:.3f})",
        line=dict(color=COLOR_HIGH, width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name="Random classifier",
        line=dict(color="grey", dash="dot", width=1),
    ))
    fig.update_layout(
        title=f"ROC Curve — test set ({metrics['n_test']} contracts)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02]),
        legend=dict(x=0.45, y=0.08),
        margin=dict(t=50, b=40),
    )
    return fig


def fig_confusion_matrix_plot(cm: list, model_name: str) -> go.Figure:
    """Heatmap confusion matrix for a given model."""
    labels = ["Healthy", "Action Required"]
    text   = [[str(v) for v in row] for row in cm]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        text=text,
        texttemplate="%{text}",
        textfont={"size": 22},
        colorscale=[[0, "#ffffff"], [1, COLOR_GE]],
        showscale=False,
    ))
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        margin=dict(t=50, b=40, l=100, r=20),
        height=300,
    )
    return fig


def style_risk_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display-ready DataFrame for the contracts table."""
    display = df[[
        "contract_id", "client_name", "cpm_name", "country", "region",
        "data_source", "contract_type", "contract_value_eur", "days_to_expiry",
        "last_payment_status", "satisfaction_score",
        "maintenance_overdue_days", "risk_score", "risk_level",
    ]].copy()

    display.columns = [
        "ID", "Client", "CPM", "Country", "Region",
        "Source", "Type", "Value (€)", "Days to Expiry",
        "Payment Status", "Satisfaction", "Maint. Overdue (d)",
        "Priority Score", "Priority",
    ]
    display = display.sort_values("Priority Score", ascending=False)
    return display
