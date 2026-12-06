-- Q1: Revenue by plan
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

-- Q2: Subscribers with no successful recharge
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

-- Q3: Ranking successful recharge totals within each city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(CASE WHEN r.status = 'success' THEN r.amount_inr ELSE 0 END)
            AS total_recharged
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

-- Q4: Running successful-recharge total for TP00010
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