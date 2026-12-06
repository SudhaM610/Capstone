# Capstone

## 1. Set up and generate

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe generate_data.py
.venv\Scripts\python.exe process_data.py
```

## 2. Audit the raw tables

The raw shape is 2,415 rows × 17 columns for subscribers and 13,055 rows × 6
columns for recharges. `data/raw_shape_audit.csv` records those dimensions.
`data/raw_audit.csv` reports pandas data type and missing count/percentage for
all 23 columns across both tables.

## 3. Clean subscribers and recharges

### Subscribers
- Exact duplicate subscriber rows are removed.
- City values are trimmed and mapped to canonical names: `Madras` -> `Chennai`,
  `Bombay` -> `Mumbai`, `Bangalore` -> `Bengaluru`, `New Delhi` -> `Delhi`,
  `Hyd` -> `Hyderabad`, and `Calcutta` -> `Kolkata`. Case and surrounding spaces
  are normalized.
- `auto_renew` is lower-cased and mapped to `Yes` for `yes`/`y` and `No` for
  `no`/`n`.
- Ages are converted to numeric values. Ages outside 10 through 100 are replaced
  with missing values. Missing ages remain missing.

### Recharges
- Exact duplicate recharge rows are removed.
- Recharge rows referencing subscriber IDs not present in cleaned subscribers
  are removed.
- Status text is trimmed and converted to lower case.
- Amount text is stripped of an optional `INR` prefix and converted to a number.
  Invalid amounts are missing values.
- Recharge dates are parsed as ISO `YYYY-MM-DD` dates. Invalid dates are missing
  values.

## 4. Store and query

Clean CSVs are stored in `data/clean/`. The SQLite database is
`data/capstone.db`, with `subscribers`, `recharges`, and `plans` tables.

### Four SQL queries

Run:

```powershell
.venv\Scripts\python.exe advanced_queries.py
```

- Q1 joins recharges, subscribers and plans, then reports successful-recharge
  revenue, average recharge, and distinct subscriber count per plan.
- Q2 uses a left join and checks for a missing successful recharge row.
- Q3 calculates total successful recharges per subscriber and reports RANK,
  DENSE_RANK, and ROW_NUMBER within each city. ROW_NUMBER is tie-broken by
  subscriber ID.
- Q4 calculates a running successful-recharge total for `TP00010`, ordered by
  recharge date and recharge ID.

Verified results:

| Query | Result |
| --- | --- |
| Q1 Revenue by plan | Premium: INR 1,471,199 revenue, INR 860.35 average recharge, 339 distinct subscribers. |
| Q2 Never successfully recharged | 76 subscribers; 68 have tenure 0. An INNER JOIN hides them because they have no matching successful-recharge row. |
| Q3 City ranking | Rank-1 tie counts: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. |
| Q4 TP00010 running total | 5 successful recharges; ending cumulative amount INR 2,490. |

SQL source: [queries.sql](/C:/Users/Ramu%20Macherla/OneDrive/Documents/GitHub/Capstone/queries.sql).
Query outputs are in [reports/](/C:/Users/Ramu%20Macherla/OneDrive/Documents/GitHub/Capstone/reports).

## 5. Churn modelling

### Problem framing

| Framing question | Answer |
| --- | --- |
| What decision should the analysis support? | Prioritize active subscribers for a retention intervention before the next cycle. |
| What is the unit of analysis? | One subscriber, represented by one row in the modelling table. |
| What is being predicted, and over what horizon? | The binary `churned` label for April 2026, following the March 31, 2026 observation cutoff. |
| What information is available at prediction time? | Subscriber attributes and recharge history on or before March 31, 2026. |
| How will success be evaluated and used? | Rank subscribers by estimated churn risk; select the intervention threshold by validation cost, then report performance once on a held-out test set. This is a prioritization aid, not a causal estimate of offer impact. |

Run the end-to-end feature, training, tuning, threshold, model-save and test-score
workflow with:

```powershell
.venv\Scripts\python.exe train_churn_model.py
```

### Modelling table, leakage and split

The script adds three subscriber-level features using recharge transactions
dated on or before March 31, 2026:

1. `successful_recharge_count`
2. `failed_recharge_count`
3. `days_since_last_successful_recharge`

`next_cycle_recharge_inr` is known only after the outcome window and its missing
indicator exactly matches `churned` in this synthetic dataset (100% target
agreement). `closure_request_logged` is logged while the subscriber is leaving;
the generated target agreement is 96.875%. Both are direct/temporal leakage and
are excluded from all model inputs. Evidence is written to
`reports/leakage_evidence.csv` and `reports/leakage_closure_crosstab.csv`.

The stratified split is 60% training (1,440 rows), 20% validation (480 rows),
and 20% test (480 rows), with random seed 42. A single `ColumnTransformer`
handles numeric median-imputation/scaling and categorical most-frequent
imputation/one-hot encoding. It is embedded in the estimator pipeline, so it
is fitted on training folds during CV and on training rows for the final model;
validation and test rows never fit preprocessing.

### Baselines, overfitting and tuning

`reports/baseline_and_tree_depths.csv` compares a majority-class baseline,
logistic regression, and decision trees at depths 1, 2, 3, 5, 8 and unlimited.
Validation ROC AUC is 0.500 for majority class and 0.829 for logistic
regression. A depth-5 tree has train/validation ROC AUC 0.881/0.786; depth 8
increases the gap to 0.966/0.694, and the unlimited tree reaches 1.000/0.687.
The widening train/validation gap is evidence of tree overfitting.

Grid search compares logistic regression and decision trees with stratified
5-fold ROC AUC, using training rows only. The selected model is logistic
regression (`C=0.1`, no class weighting), with mean training-CV ROC AUC 0.848.
The validation set is used to select the decision threshold; the test set is
not used for model selection.

### Cost threshold, explanation and final test

The requested cost ratio is 2:1: a false negative (missed churner) costs 2
units and a false positive (unnecessary intervention) costs 1. The script
chooses the validation probability threshold with lowest
`2 * false_negatives + false_positives`; ties prefer the higher threshold.
The selected threshold is approximately 0.4003, with validation cost 130.
Only after selection, the saved model is reloaded and scored on the test set
once.

The final test set has ROC AUC 0.861, accuracy 0.829, precision 0.604, recall
0.592 and F1 0.598. Its confusion matrix is TN=337, FP=40, FN=42, TP=61, for
cost 124 under the selected ratio. Top absolute logistic-regression
coefficients are support calls, auto-renew status, tenure, days since last
successful recharge, and city. Coefficient signs and magnitudes are exported;
they describe associations in this synthetic data, not causal effects.

Saved outputs:

- Model pipeline: `models/churn_model.joblib`
- Row-level predictions and probabilities: `reports/test_scores.csv`
- Aggregate held-out metrics and cost: `reports/test_score_summary.csv`
- Feature coefficients: `reports/model_feature_importance.csv`
- Split, tuning and threshold records: `reports/model_split_summary.csv`,
  `reports/model_training_summary.json`, and
  `reports/validation_threshold_costs.csv`

## 6. Segmentation, revenue regression and revenue at risk

Run:

```powershell
.venv\Scripts\python.exe additional_analysis.py
```

### K-means segments

K-means uses standardized `monthly_recharge_inr`, `hours_watched_per_week`,
and `support_calls_90d`. The script evaluates K=2 through K=8, then chooses
the highest silhouette score among the permitted K=3, 4 and 5. K=3 is selected
(silhouette 0.360; K=4: 0.330; K=5: 0.340).

All tried K values:

| K | Inertia | Silhouette |
| ---: | ---: | ---: |
| 2 | 4,296.507 | 0.367251 |
| 3 | 3,059.770 | 0.360412 |
| 4 | 2,426.288 | 0.329506 |
| 5 | 1,975.794 | 0.340306 |
| 6 | 1,734.953 | 0.341222 |
| 7 | 1,545.080 | 0.330012 |
| 8 | 1,377.941 | 0.337287 |

K=2 has the highest silhouette overall, but K=3 is selected because the task
restricts the choice to K=3, 4, or 5.

Segments are named from their profiles. The **Premium** cluster (664
subscribers) averages ₹884 monthly recharge, 31.0 viewing hours/week, 1.58
support calls, and a 9.9% churn rate. **Engaged Viewers** (1,209) average ₹426,
13.2 hours, 0.83 calls, and 15.4% churn. **At-Risk** (527) averages ₹447, 14.2
hours, 3.88 calls, and 49.7% churn; the At-Risk label is assigned to the
cluster with the highest churn rate plus a small support-call contribution.
Churn rate is used only to describe/name the unsupervised clusters, not as a
clustering feature.

The hand-assigned fictional subscriber `TP_NEW_001` has monthly recharge ₹999,
34 viewing hours/week, and 1 support call. After applying the same scaler, its
distances to the centroids are written to `reports/manual_assignment_distances.csv`;
the nearest is Premium (cluster 0), at distance 0.641.

### Collinearity and regularized revenue regression

Pearson pairs with absolute correlation of at least 0.70 are in
`reports/correlated_feature_pairs.csv`. The strongest include viewing hours
with HD hours (r=0.980), sports hours (r=0.949), and channels watched
(r=0.941). These overlapping measures explain why coefficient regularization
is useful.

All pairs at |r| >= 0.70:

| Feature pair | Pearson r |
| --- | ---: |
| hours watched / HD hours | 0.980 |
| hours watched / sports hours | 0.949 |
| hours watched / channels watched | 0.941 |
| HD hours / sports hours | 0.929 |
| HD hours / channels watched | 0.925 |
| sports hours / channels watched | 0.896 |
| monthly recharge / hours watched | 0.733 |
| monthly recharge / HD hours | 0.713 |
| monthly recharge / sports hours | 0.702 |

Linear, RidgeCV and LassoCV predict `next_cycle_recharge_inr` from numeric,
pre-outcome subscriber and recharge-history fields. Rows without an observed
next-cycle amount are excluded, so this regression applies to subscribers with
an observed next-cycle recharge, not churners with no next-cycle value. The
1,886 eligible rows (1,508 train / 378 test) are split 80/20 (seed 42); median
imputation and standardization are fitted inside each model pipeline.

On the 378-row test set, Linear / Ridge / Lasso achieve (selected Ridge and
Lasso alpha values are shown):

| Model | RMSE (INR) | MAE (INR) | R² | Alpha |
| --- | ---: | ---: | ---: | ---: |
| Linear | 24.676 | 20.163 | 0.993010 | — |
| Ridge | 24.666 | 20.155 | 0.993015 | 0.215443 |
| Lasso | 24.599 | 20.069 | 0.993053 | 0.355648 |

Lasso uses 5-fold cross-validation to select alpha. Its feature-selection
stability is measured over 30 bootstrap samples of the training rows, holding
the selected alpha fixed. Monthly recharge, HD hours and sports hours were
selected in all 30 samples; support calls in 28/30. See
`reports/lasso_stability.csv` and `reports/revenue_regression_coefficients.csv`.

Selection frequency across all 30 bootstrap samples:

| Feature | Selected samples | Frequency |
| --- | ---: | ---: |
| HD hours/week | 30/30 | 1.000 |
| Monthly recharge | 30/30 | 1.000 |
| Sports hours/week | 30/30 | 1.000 |
| Support calls | 28/30 | 0.933 |
| Days since last successful recharge | 23/30 | 0.767 |
| Add-on count | 22/30 | 0.733 |
| Successful recharge count | 19/30 | 0.633 |
| Age | 17/30 | 0.567 |
| Failed recharge count | 16/30 | 0.533 |
| Channels watched | 13/30 | 0.433 |
| Tenure months | 11/30 | 0.367 |
| Hours watched/week | 8/30 | 0.267 |

### Revenue at risk

The saved churn model's probabilities are joined to the 480 held-out test
subscribers. Expected monthly revenue at risk is defined as
`churn_probability * monthly_recharge_inr`. The top 15, with deterministic
subscriber-ID tie-breaking, are in `reports/top_15_revenue_at_risk.csv`; their
combined estimated monthly revenue at risk is ₹9,123.09. This is expected
revenue exposure, not a forecast of certain losses or an offer's causal impact.

Other outputs include `reports/cluster_k_selection.csv`,
`reports/subscriber_segment_profiles.csv`, `reports/subscriber_segments.csv`,
`reports/revenue_regression_comparison.csv`, and
`reports/additional_analysis_summary.json`. The selected Lasso pipeline is
saved as `models/next_cycle_revenue_lasso.joblib`.

## 7. LLM ticket and policy workflows

The client uses OpenAI-compatible chat completions. Copy `.env.example` to
`.env` and set `LLM_API_KEY` locally; `LLM_BASE_URL` and `LLM_MODEL` can select
a compatible provider. `.env` is git-ignored. Run the full workflow with:

```powershell
.venv\Scripts\python.exe llm_workflows.py
```

### 7.1 Reliable client

`llm_client.py` sends bearer-authenticated JSON requests. It retries HTTP 429
only, up to 2 retries after the initial request. HTTP 400, 401, and 404 have
specific actionable errors; other HTTP and transport failures are raised, not
silently retried.

### 7.2 Three-prompt ticket classifier

The raw ticket file has 150 tickets; 4 contain only `...`, leaving 146 readable
tickets. The workflow compares zero-shot, few-shot, and decision-rule prompts,
each classifying all 146 tickets into billing, signal, plan_change, or
cancellation. When run with a configured API, results and accuracy by prompt
are saved to `reports/ticket_classifications.csv` and
`reports/ticket_classification_metrics.csv`.

### 7.3 Validated extraction

Pydantic validates category, subscriber ID, urgency, summary, requested action,
and confidence. Invalid JSON/schema responses get an initial attempt plus at
most 2 retries. After all 3 attempts fail validation, the row is marked
`manual_review` and includes the validation error. Results are written to
`reports/ticket_extractions.csv`.

### 7.4 Policy assistant and chunk comparison

Policy files are chunked and stored in local ChromaDB. The local 512-feature
hashing embedding avoids downloading an embedding model. Against 12 in-scope
and 4 out-of-scope evaluation questions:

| Chunk size (characters) | Chunks | Policy-file hit rate | Expected-fact retrieval | Supported-query fallback | Out-of-scope fallback |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 (40 overlap) | 26 | 100% | 66.7% (8/12) | 0% | 100% (4/4) |
| 400 (80 overlap) | 14 | 100% | 83.3% (10/12) | 0% | 100% (4/4) |

Chunk size 400 is selected. If retrieval is insufficient or the question is
out of policy scope, the assistant returns a fixed fallback instead of
inventing a policy answer. Full LLM-generated answers are saved to
`reports/policy_eval_answers.csv`.

### 7.5 Retention briefs

The local run writes one Pydantic-validated brief for each of the 15 priority
subscribers in `reports/retention_briefs/` and combines them in
`reports/retention_briefs.json`. Recommendations apply the retention policy's
tenure and failed-recharge rules. Each brief flags offer cooldown, active-offer,
coupon, and retention-desk approval checks for a human.

Run the local Chroma indexing/comparison and brief generation without API calls:

```powershell
.venv\Scripts\python.exe llm_workflows.py --local-only
```

### Limitations and completion status

- The source tables and labels are synthetic. Model metrics and segment profiles
  are demonstrations, not estimates of real subscriber behavior.
- The revenue regression uses only the 1,886 subscribers with an observed
  `next_cycle_recharge_inr`; its results do not describe subscribers with no
  next-cycle value.
- Revenue at risk is probability × current monthly recharge. It is an expected
  exposure, not a certain loss or the causal effect of a retention offer.
- Segments are descriptive and depend on the selected features, scaling, and
  random seed. Churn rate is used only to label/profile clusters after fitting.
- Chroma uses deterministic lexical hashing, not a pretrained semantic
  embedding. Chunk comparison uses only 16 policy evaluation questions; it
  does not establish broad retrieval quality.
- Retention briefs are deterministic policy-based templates, not LLM-generated
  advice. Offer history is unavailable in the dataset, so actual eligibility
  requires human verification.
- No LLM API key was configured for this run. The client, prompts, parser,
  fallback, local index, and briefs are implemented; mocked client/parser tests
  pass (13 tests), but the 3-prompt ticket results, ticket extraction results,
  and generated policy answers have **not** been run or scored. Configure `.env`
  and rerun the full workflow to create those outputs.

