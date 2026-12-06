"""Audit, clean, and query the synthetic Tata Play data."""

import csv
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "capstone.db"

CLEAN.mkdir(parents=True, exist_ok=True)


def audit_table(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        missing = int(df[column].isna().sum())
        rows.append(
            {
                "table": table_name,
                "column": column,
                "dtype": str(df[column].dtype),
                "missing_count": missing,
                "missing_percent": round(missing / len(df) * 100, 4) if len(df) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def standardize_city(value):
    if pd.isna(value):
        return pd.NA
    city = str(value).strip().lower()
    aliases = {
        "chennai": "Chennai",
        "madras": "Chennai",
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata",
        "calcutta": "Kolkata",
    }
    return aliases.get(city, str(value).strip())


subscribers_raw = pd.read_csv(RAW / "subscribers.csv")
recharges_raw = pd.read_csv(RAW / "recharges.csv")

raw_audit = pd.concat(
    [
        audit_table(subscribers_raw, "subscribers"),
        audit_table(recharges_raw, "recharges"),
    ],
    ignore_index=True,
)
raw_audit.to_csv(ROOT / "data" / "raw_audit.csv", index=False)
shape_audit = pd.DataFrame(
    [
        {
            "table": "subscribers",
            "row_count": subscribers_raw.shape[0],
            "column_count": subscribers_raw.shape[1],
        },
        {
            "table": "recharges",
            "row_count": recharges_raw.shape[0],
            "column_count": recharges_raw.shape[1],
        },
    ]
)
shape_audit.to_csv(ROOT / "data" / "raw_shape_audit.csv", index=False)

subscribers = subscribers_raw.drop_duplicates().copy()
subscribers["city"] = subscribers["city"].map(standardize_city)
subscribers["age"] = pd.to_numeric(subscribers["age"], errors="coerce")
subscribers.loc[~subscribers["age"].between(10, 100), "age"] = pd.NA

renew_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
subscribers["auto_renew"] = (
    subscribers["auto_renew"].fillna("").astype(str).str.strip().str.lower().map(renew_map)
)

recharges = recharges_raw.drop_duplicates().copy()
recharges = recharges[
    recharges["subscriber_id"].isin(set(subscribers["subscriber_id"]))
].copy()
recharges["status"] = recharges["status"].astype(str).str.strip().str.lower()
recharges["amount_inr"] = (
    recharges["amount_inr"].astype(str).str.strip().str.replace(r"^INR\s*", "", regex=True)
)
recharges["amount_inr"] = pd.to_numeric(recharges["amount_inr"], errors="coerce")
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], format="%Y-%m-%d", errors="coerce"
)

plans = pd.read_csv(RAW / "plans.csv").drop_duplicates()

subscribers.to_csv(CLEAN / "subscribers_clean.csv", index=False)
recharges.to_csv(CLEAN / "recharges_clean.csv", index=False)
plans.to_csv(CLEAN / "plans_clean.csv", index=False)

if DB_PATH.exists():
    DB_PATH.unlink()

with sqlite3.connect(DB_PATH) as conn:
    subscribers.to_sql("subscribers", conn, index=False, if_exists="replace")
    recharges.to_sql("recharges", conn, index=False, if_exists="replace")
    plans.to_sql("plans", conn, index=False, if_exists="replace")

    queries = {
        "1_churn_by_city": """
            SELECT city,
                   COUNT(*) AS subscriber_count,
                   ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_percent
            FROM subscribers
            GROUP BY city
            ORDER BY churn_percent DESC;
        """,
        "2_failed_recharges_by_status": """
            SELECT status, COUNT(*) AS recharge_count
            FROM recharges
            WHERE status = 'failed'
            GROUP BY status;
        """,
        "3_support_calls_by_plan": """
            SELECT s.plan_id,
                   p.plan_name,
                   ROUND(AVG(s.support_calls_90d), 2) AS avg_support_calls
            FROM subscribers s
            JOIN plans p ON p.plan_id = s.plan_id
            GROUP BY s.plan_id, p.plan_name
            ORDER BY avg_support_calls DESC;
        """,
        "4_top_subscribers_by_total_recharge": """
            SELECT subscriber_id,
                   COUNT(*) AS recharge_count,
                   SUM(amount_inr) AS total_recharged_inr
            FROM recharges
            GROUP BY subscriber_id
            ORDER BY total_recharged_inr DESC
            LIMIT 10;
        """,
    }

    for name, sql in queries.items():
        rows = conn.execute(sql).fetchall()
        columns = [description[0] for description in conn.execute(sql).description]
        output = ROOT / "data" / f"{name}.csv"
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)


print(f"raw_audit_rows={len(raw_audit)}")
print(f"subscribers_clean={len(subscribers)}")
print(f"recharges_clean={len(recharges)}")
print(f"plans_clean={len(plans)}")
