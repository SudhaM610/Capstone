# Raw Audit and Cleaning Report

## Raw table summary

| table | shape (rows, columns) |
|---|---:|
| subscribers | (2415, 17) |
| recharges | (13055, 6) |

## Subscribers: missing values

| column | dtype | missing_count | missing_percent |
| --- | --- | --- | --- |
| subscriber_id | str | 0 | 0.0 |
| city | str | 0 | 0.0 |
| plan_id | str | 0 | 0.0 |
| tenure_months | int64 | 0 | 0.0 |
| age | float64 | 99 | 4.0994 |
| payment_mode | str | 116 | 4.8033 |
| auto_renew | str | 0 | 0.0 |
| add_on_count | int64 | 0 | 0.0 |
| monthly_recharge_inr | int64 | 0 | 0.0 |
| hours_watched_per_week | float64 | 0 | 0.0 |
| hd_hours_per_week | float64 | 0 | 0.0 |
| sports_hours_per_week | float64 | 0 | 0.0 |
| channels_watched | int64 | 0 | 0.0 |
| support_calls_90d | int64 | 0 | 0.0 |
| closure_request_logged | str | 0 | 0.0 |
| next_cycle_recharge_inr | float64 | 516 | 21.3665 |
| churned | int64 | 0 | 0.0 |

## Recharges: missing values

| column | dtype | missing_count | missing_percent |
| --- | --- | --- | --- |
| recharge_id | str | 0 | 0.0 |
| subscriber_id | str | 0 | 0.0 |
| recharge_date | str | 0 | 0.0 |
| amount_inr | str | 0 | 0.0 |
| status | str | 0 | 0.0 |
| channel | str | 0 | 0.0 |

## Subscriber cleaning rules

1. Removed exact duplicate subscriber rows: **15**.
2. Removed repeated `subscriber_id` rows after exact deduplication: **0**.
3. City values were trimmed, converted to lowercase for matching, and mapped to canonical names: Madras/Chennai to Chennai, Bombay/Mumbai to Mumbai, Bangalore/Bengaluru to Bengaluru, Hyd/Hyderabad to Hyderabad, Calcutta/Kolkata to Kolkata, and New Delhi/Delhi to Delhi.
4. `auto_renew` was standardized to `Yes` or `No`; accepted variants include yes/y/true/1 and no/n/false/0.
5. `age` was parsed as numeric. Ages below 10 or above 100 were changed to missing.
6. Numeric measurement columns were converted with invalid values coerced to missing.

## Recharge cleaning rules

1. Removed exact duplicate recharge rows: **60**.
2. Removed recharge rows whose `subscriber_id` does not exist in the cleaned subscriber table: **10**.
3. `status` was trimmed and converted to lowercase.
4. `amount_inr` had `INR` labels and commas removed, then was converted to a numeric value.
5. `recharge_date` was parsed using `YYYY-MM-DD`; invalid dates become missing.

## SQLite

Database: `data/processed/capstone.db`

Tables: `subscribers`, `recharges`, `plans`.

## Verification counts

- Clean subscribers: **2400**
- Clean recharges: **12985**
- Plans: **6**
