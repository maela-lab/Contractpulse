"""
SQLite persistence layer for Global Contract Analytics.

Stores scored contracts so the dashboard can query the full portfolio
without re-running the ML model on every page load.
"""

import os
import sqlite3
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "contracts.db")


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    """Create the scored_contracts table if it doesn't already exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scored_contracts (
            contract_id              TEXT PRIMARY KEY,
            client_name              TEXT,
            cpm_name                 TEXT,
            country                  TEXT,
            region                   TEXT,
            data_source              TEXT,
            contract_type            TEXT,
            contract_value_eur       INTEGER,
            days_to_expiry           INTEGER,
            contract_age_months      INTEGER,
            last_payment_status      TEXT,
            satisfaction_score       REAL,
            maintenance_overdue_days INTEGER,
            nb_incidents_last_6m     INTEGER,
            renewal_probability      INTEGER,
            risk_label               INTEGER,
            risk_score               REAL,
            risk_level               TEXT,
            scored_at                TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def upsert_contracts(df: pd.DataFrame):
    """Insert or replace the full scored contracts table."""
    conn = get_connection()
    df.to_sql("scored_contracts", conn, if_exists="replace", index=False, method="multi")
    conn.close()


def load_contracts() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM scored_contracts", conn)
    conn.close()
    return df


def get_summary_stats() -> dict:
    """Return aggregate KPIs used by the dashboard header."""
    conn = get_connection()
    cur = conn.cursor()
    stats = {}

    cur.execute("SELECT COUNT(*) FROM scored_contracts")
    stats["total_contracts"] = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT country) FROM scored_contracts")
    stats["countries_count"] = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT data_source) FROM scored_contracts")
    stats["sources_count"] = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM scored_contracts WHERE risk_level = 'High'")
    stats["high_risk"] = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM scored_contracts WHERE risk_level = 'Medium'")
    stats["medium_risk"] = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM scored_contracts WHERE risk_level = 'Low'")
    stats["low_risk"] = cur.fetchone()[0]

    cur.execute("SELECT SUM(contract_value_eur) FROM scored_contracts")
    stats["total_value_eur"] = cur.fetchone()[0] or 0

    cur.execute(
        "SELECT SUM(contract_value_eur) FROM scored_contracts WHERE risk_level = 'High'"
    )
    stats["value_at_risk_eur"] = cur.fetchone()[0] or 0

    cur.execute("SELECT AVG(satisfaction_score) FROM scored_contracts")
    stats["avg_satisfaction"] = round(cur.fetchone()[0] or 0, 1)

    conn.close()
    return stats
