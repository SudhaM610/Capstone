"""Run four advanced SQL queries and verify key results with pandas."""

import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "capstone.db"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

QUERIES = {
    "q1_revenue_by_plan": """
        SELECT
            p.plan_id,
            p.plan_name,
            SUM(r.amount_inr) AS revenue_inr,
            ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
            COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
        FROM recharges r
        JOIN subscribers s ON s.subscriber_id = r.subscriber_id
        JOIN plans p ON p.plan_id = s.plan_id
        WHERE r.status = 'success'
        GROUP BY p.plan_id, p.plan_name
        ORDER BY revenue_inr DESC;
    """,
    "q2_never_recharged": """
        SELECT
            s.subscriber_id,
            s.city,
            s.tenure_months
        FROM subscribers s
        LEFT JOIN recharges r
          ON r.subscriber_id = s.subscriber_id
         AND r.status = 'success'
        WHERE r.recharge_id IS NULL
        ORDER BY s.subscriber_id;
    """,
    "q3_city_ranking": """
        WITH subscriber_totals AS (
            SELECT
                s.subscriber_id,
                s.city,
                SUM(CASE WHEN r.status = 'success' THEN r.amount_inr ELSE 0 END) AS total_recharged
            FROM subscribers s
            LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id
            GROUP BY s.subscriber_id, s.city
        ),
        ranked AS (
            SELECT
                subscriber_id,
                city,
                total_recharged,
                RANK() OVER (
                    PARTITION BY city
                    ORDER BY total_recharged DESC
                ) AS rank_number,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY total_recharged DESC
                ) AS dense_rank_number,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY total_recharged DESC, subscriber_id ASC
                ) AS row_number
            FROM subscriber_totals
        )
        SELECT *
        FROM ranked
        ORDER BY city, rank_number, row_number;
    """,
    "q4_tp00010_running_total": """
        WITH successful AS (
            SELECT recharge_id, recharge_date, amount_inr
            FROM recharges
            WHERE subscriber_id = 'TP00010'
              AND status = 'success'
        )
        SELECT
            recharge_id,
            recharge_date,
            amount_inr,
            SUM(amount_inr) OVER (
                ORDER BY recharge_date, recharge_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS running_total
        FROM successful
        ORDER BY recharge_date, recharge_id;
    """,
}

with sqlite3.connect(DB) as conn:
    for name, sql in QUERIES.items():
        df = pd.read_sql_query(sql, conn)
        df.to_csv(REPORTS / f"{name}.csv", index=False)


subscribers = pd.read_csv(ROOT / "data" / "clean" / "subscribers_clean.csv")
recharges = pd.read_csv(ROOT / "data" / "clean" / "recharges_clean.csv")
plans = pd.read_csv(ROOT / "data" / "clean" / "plans_clean.csv")

# Pandas confirmation for Q1.
q1_pandas = (
    recharges.loc[recharges["status"].eq("success")]
    .merge(subscribers, on="subscriber_id", validate="many_to_one")
    .merge(plans, on="plan_id", validate="many_to_one")
    .groupby(["plan_id", "plan_name"], as_index=False)
    .agg(
        revenue_inr=("amount_inr", "sum"),
        average_recharge_inr=("amount_inr", "mean"),
        distinct_subscribers=("subscriber_id", "nunique"),
    )
    .sort_values("revenue_inr", ascending=False)
)
premium = q1_pandas.loc[q1_pandas["plan_name"].eq("Premium")]
assert len(premium) == 1
assert int(premium.iloc[0]["revenue_inr"]) == 1471199
assert round(float(premium.iloc[0]["average_recharge_inr"]), 2) == 860.35
assert int(premium.iloc[0]["distinct_subscribers"]) == 339

# Pandas confirmation for Q2.
successful_ids = set(recharges.loc[recharges["status"].eq("success"), "subscriber_id"])
never_recharged = subscribers.loc[~subscribers["subscriber_id"].isin(successful_ids)]
assert len(never_recharged) == 76
assert int(never_recharged["tenure_months"].eq(0).sum()) == 68

# Pandas confirmation for rank-1 city counts.
subscriber_totals = (
    recharges.assign(success_amount=recharges["amount_inr"].where(recharges["status"].eq("success"), 0))
    .groupby("subscriber_id", as_index=False)["success_amount"].sum()
    .merge(subscribers[["subscriber_id", "city"]], on="subscriber_id", how="right")
)
subscriber_totals["success_amount"] = subscriber_totals["success_amount"].fillna(0)
subscriber_totals["rank_number"] = (
    subscriber_totals.groupby("city")["success_amount"]
    .rank(method="min", ascending=False)
)
rank1_counts = (
    subscriber_totals.loc[subscriber_totals["rank_number"].eq(1)]
    .groupby("city")
    .size()
    .to_dict()
)
expected_rank1_counts = {
    "Bengaluru": 10,
    "Chennai": 10,
    "Delhi": 5,
    "Hyderabad": 5,
    "Kolkata": 2,
    "Mumbai": 6,
    "Pune": 4,
}
assert rank1_counts == expected_rank1_counts

# Pandas confirmation for Q4.
tp00010 = recharges.loc[
    recharges["subscriber_id"].eq("TP00010")
    & recharges["status"].eq("success")
].sort_values(["recharge_date", "recharge_id"])
tp00010_running = tp00010["amount_inr"].cumsum()
assert len(tp00010) == 5
assert int(tp00010_running.iloc[-1]) == 2490

print("Q1 Premium:", int(premium.iloc[0]["revenue_inr"]),
      round(float(premium.iloc[0]["average_recharge_inr"]), 2),
      int(premium.iloc[0]["distinct_subscribers"]))
print("Q2 never recharged:", len(never_recharged),
      "tenure 0:", int(never_recharged["tenure_months"].eq(0).sum()))
print("Q3 rank-1 counts:", rank1_counts)
print("Q4 TP00010:", len(tp00010), "running total:",
      int(tp00010_running.iloc[-1]))
