"""Subscriber clustering, regularized revenue regression, and revenue-at-risk."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / "data" / "clean"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SNAPSHOT = pd.Timestamp("2026-03-31")
RANDOM_STATE = 42

REPORTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

subscribers = pd.read_csv(CLEAN / "subscribers_clean.csv")
recharges = pd.read_csv(CLEAN / "recharges_clean.csv")

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
recharges["amount_inr"] = pd.to_numeric(recharges["amount_inr"], errors="coerce")
recharges = recharges.loc[
    recharges["recharge_date"].notna()
    & recharges["recharge_date"].le(SNAPSHOT)
].copy()

successful = recharges.loc[recharges["status"].eq("success")]
success_features = successful.groupby("subscriber_id").agg(
    successful_recharge_count=("recharge_id", "nunique"),
    last_successful_recharge=("recharge_date", "max"),
)
failed_features = (
    recharges.loc[recharges["status"].eq("failed")]
    .groupby("subscriber_id")
    .agg(failed_recharge_count=("recharge_id", "nunique"))
)
recharge_features = success_features.join(failed_features, how="outer")
recharge_features["days_since_last_successful_recharge"] = (
    SNAPSHOT - recharge_features["last_successful_recharge"]
).dt.days
recharge_features = recharge_features.drop(columns="last_successful_recharge")
subscriber_data = subscribers.merge(
    recharge_features,
    left_on="subscriber_id",
    right_index=True,
    how="left",
    validate="one_to_one",
)

# K-means clustering on three interpretable continuous variables.
cluster_features = [
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "support_calls_90d",
]
cluster_frame = subscriber_data[cluster_features].astype(float)
cluster_scaler = StandardScaler()
cluster_matrix = cluster_scaler.fit_transform(cluster_frame)

cluster_scores = []
cluster_models = {}
for k in range(2, 9):
    estimator = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    labels = estimator.fit_predict(cluster_matrix)
    cluster_models[k] = (estimator, labels)
    cluster_scores.append(
        {
            "k": k,
            "inertia": float(estimator.inertia_),
            "silhouette": float(silhouette_score(cluster_matrix, labels)),
        }
    )
cluster_score_table = pd.DataFrame(cluster_scores)
cluster_score_table.to_csv(REPORTS / "cluster_k_selection.csv", index=False)
eligible_scores = cluster_score_table.loc[cluster_score_table["k"].isin([3, 4, 5])]
selected_k = int(
    eligible_scores.sort_values(["silhouette", "k"], ascending=[False, True])
    .iloc[0]["k"]
)
cluster_model, cluster_labels = cluster_models[selected_k]

clustered = subscriber_data.copy()
clustered["cluster_id"] = cluster_labels
cluster_profiles = (
    clustered.groupby("cluster_id")
    .agg(
        subscribers=("subscriber_id", "size"),
        monthly_recharge_mean=("monthly_recharge_inr", "mean"),
        monthly_recharge_median=("monthly_recharge_inr", "median"),
        hours_watched_mean=("hours_watched_per_week", "mean"),
        support_calls_mean=("support_calls_90d", "mean"),
        tenure_mean=("tenure_months", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)
premium_cluster = int(
    cluster_profiles.loc[
        cluster_profiles["monthly_recharge_mean"].idxmax(), "cluster_id"
    ]
)
at_risk_cluster = int(
    cluster_profiles.assign(
        risk_score=cluster_profiles["churn_rate"]
        + 0.01 * cluster_profiles["support_calls_mean"]
    ).loc[
        cluster_profiles.assign(
            risk_score=cluster_profiles["churn_rate"]
            + 0.01 * cluster_profiles["support_calls_mean"]
        )["risk_score"].idxmax(),
        "cluster_id",
    ]
)
cluster_profiles["segment_name"] = ""
cluster_profiles.loc[
    cluster_profiles["cluster_id"].eq(premium_cluster), "segment_name"
] = "Premium"
cluster_profiles.loc[
    cluster_profiles["cluster_id"].eq(at_risk_cluster), "segment_name"
] = cluster_profiles.loc[
    cluster_profiles["cluster_id"].eq(at_risk_cluster), "segment_name"
].map(
    lambda current: "Premium / At-Risk" if current == "Premium" else "At-Risk"
)

unlabelled = cluster_profiles.loc[cluster_profiles["segment_name"].eq("")]
if not unlabelled.empty:
    engaged_cluster = int(unlabelled.loc[unlabelled["hours_watched_mean"].idxmax(), "cluster_id"])
    cluster_profiles.loc[
        cluster_profiles["cluster_id"].eq(engaged_cluster), "segment_name"
    ] = "Engaged Viewers"
cluster_profiles.loc[
    cluster_profiles["segment_name"].eq(""), "segment_name"
] = "Mainstream"
cluster_profiles.to_csv(REPORTS / "subscriber_segment_profiles.csv", index=False)
cluster_assignments = clustered[["subscriber_id", "cluster_id"]].merge(
    cluster_profiles[["cluster_id", "segment_name"]], on="cluster_id", validate="many_to_one"
)
cluster_assignments.to_csv(REPORTS / "subscriber_segments.csv", index=False)

# Hand-assign an illustrative fictional subscriber by distances to standardized
# centroids (not by calling KMeans.predict).
new_subscriber = {
    "subscriber_id": "TP_NEW_001",
    "monthly_recharge_inr": 999,
    "hours_watched_per_week": 34.0,
    "support_calls_90d": 1,
}
new_vector = cluster_scaler.transform(
    pd.DataFrame([new_subscriber])[cluster_features]
)
centroids = cluster_model.cluster_centers_
distances = np.linalg.norm(centroids - new_vector[0], axis=1)
manual_cluster = int(np.argmin(distances))
manual_assignment = pd.DataFrame(
    [
        {
            **new_subscriber,
            "assigned_cluster_id": manual_cluster,
            "assigned_segment": cluster_profiles.set_index("cluster_id")
            .loc[manual_cluster, "segment_name"],
            "distance_to_assigned_centroid": float(distances[manual_cluster]),
            "assignment_method": "nearest standardized K-means centroid, calculated by hand",
        }
    ]
)
manual_assignment.to_csv(REPORTS / "manual_new_subscriber_assignment.csv", index=False)
pd.DataFrame(
    {
        "cluster_id": np.arange(selected_k),
        "segment_name": cluster_profiles.set_index("cluster_id")
        .loc[np.arange(selected_k), "segment_name"].to_numpy(),
        "distance_from_TP_NEW_001": distances,
    }
).to_csv(REPORTS / "manual_assignment_distances.csv", index=False)

# Collinearity and next-cycle recharge regression. Only the rows with observed
# next-cycle revenue are eligible; post-outcome indicators are excluded.
regression_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "successful_recharge_count",
    "failed_recharge_count",
    "days_since_last_successful_recharge",
]
regression_data = subscriber_data.loc[
    subscriber_data["next_cycle_recharge_inr"].notna()
].copy()
regression_target = regression_data["next_cycle_recharge_inr"].astype(float)
regression_x = regression_data[regression_features].astype(float)

correlation_matrix = regression_x.corr()
correlated_pairs = []
for left_index, left in enumerate(regression_features):
    for right in regression_features[left_index + 1 :]:
        correlation = float(correlation_matrix.loc[left, right])
        if abs(correlation) >= 0.7:
            correlated_pairs.append(
                {
                    "feature_1": left,
                    "feature_2": right,
                    "pearson_r": correlation,
                    "absolute_r": abs(correlation),
                }
            )
correlation_table = pd.DataFrame(
    correlated_pairs,
    columns=["feature_1", "feature_2", "pearson_r", "absolute_r"],
).sort_values("absolute_r", ascending=False)
correlation_table.to_csv(REPORTS / "correlated_feature_pairs.csv", index=False)
correlation_matrix.to_csv(REPORTS / "regression_feature_correlations.csv")

train_indices, test_indices = train_test_split(
    np.arange(len(regression_data)),
    test_size=0.20,
    random_state=RANDOM_STATE,
)
X_train, X_test = regression_x.iloc[train_indices], regression_x.iloc[test_indices]
y_train, y_test = regression_target.iloc[train_indices], regression_target.iloc[test_indices]


def regression_pipeline(estimator):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )


models = {
    "linear": regression_pipeline(LinearRegression()),
    "ridge": regression_pipeline(RidgeCV(alphas=np.logspace(-3, 4, 40))),
    "lasso": regression_pipeline(
        LassoCV(alphas=np.logspace(-3, 2, 50), cv=5, max_iter=50000, random_state=RANDOM_STATE)
    ),
}
regression_rows = []
for model_name, estimator in models.items():
    estimator.fit(X_train, y_train)
    predictions = estimator.predict(X_test)
    regression_rows.append(
        {
            "model": model_name,
            "test_rows": len(y_test),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "r2": float(r2_score(y_test, predictions)),
            "alpha": (
                float(estimator.named_steps["regressor"].alpha_)
                if model_name in {"ridge", "lasso"}
                else np.nan
            ),
        }
    )
regression_results = pd.DataFrame(regression_rows)
regression_results.to_csv(REPORTS / "revenue_regression_comparison.csv", index=False)

lasso_model = models["lasso"]
lasso_coefficients = lasso_model.named_steps["regressor"].coef_
coefficient_table = pd.DataFrame(
    {
        "feature": regression_features,
        "linear_coefficient": models["linear"].named_steps["regressor"].coef_,
        "ridge_coefficient": models["ridge"].named_steps["regressor"].coef_,
        "lasso_coefficient": lasso_coefficients,
    }
)
coefficient_table.to_csv(REPORTS / "revenue_regression_coefficients.csv", index=False)

# Lasso selection stability: refit at the CV-selected alpha on 30 bootstrap
# samples of training rows, and record how often each coefficient is nonzero.
lasso_alpha = float(lasso_model.named_steps["regressor"].alpha_)
rng = np.random.default_rng(RANDOM_STATE)
selection_counts = np.zeros(len(regression_features), dtype=int)
for _ in range(30):
    sample_indices = rng.integers(0, len(X_train), size=len(X_train))
    bootstrap_model = regression_pipeline(
        Lasso(alpha=lasso_alpha, max_iter=50000, random_state=RANDOM_STATE)
    )
    bootstrap_model.fit(X_train.iloc[sample_indices], y_train.iloc[sample_indices])
    selection_counts += (
        np.abs(bootstrap_model.named_steps["regressor"].coef_) > 1e-8
    ).astype(int)
stability = pd.DataFrame(
    {
        "feature": regression_features,
        "selected_bootstraps": selection_counts,
        "bootstrap_repetitions": 30,
        "selection_frequency": selection_counts / 30,
    }
).sort_values(["selection_frequency", "feature"], ascending=[False, True])
stability.to_csv(REPORTS / "lasso_stability.csv", index=False)

joblib.dump(
    {
        "model": lasso_model,
        "features": regression_features,
        "target": "next_cycle_recharge_inr",
        "target_scope": "subscribers with observed next-cycle recharge",
    },
    MODELS / "next_cycle_revenue_lasso.joblib",
)

# Revenue at risk is expected monthly recharge lost: churn probability times
# current monthly recharge, restricted to the saved 480-person churn test set.
test_scores = pd.read_csv(REPORTS / "test_scores.csv")
if len(test_scores) != 480 or test_scores["subscriber_id"].nunique() != 480:
    raise ValueError("Expected 480 unique subscribers in the saved churn test scores")
test_revenue = test_scores.merge(
    subscribers[["subscriber_id", "monthly_recharge_inr", "plan_id", "city"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)
if test_revenue["monthly_recharge_inr"].isna().any():
    raise ValueError("Missing current recharge amount for a churn test subscriber")
test_revenue["revenue_at_risk_inr"] = (
    test_revenue["churn_probability"] * test_revenue["monthly_recharge_inr"]
)
top_revenue_risk = test_revenue.sort_values(
    ["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]
).head(15)
top_revenue_risk = top_revenue_risk.reset_index(drop=True)
top_revenue_risk.insert(0, "risk_rank", np.arange(1, len(top_revenue_risk) + 1))
top_revenue_risk[
    [
        "risk_rank",
        "subscriber_id",
        "city",
        "plan_id",
        "monthly_recharge_inr",
        "churn_probability",
        "revenue_at_risk_inr",
    ]
].to_csv(REPORTS / "top_15_revenue_at_risk.csv", index=False)

summary = {
    "clustering": {
        "features": cluster_features,
        "chosen_k": selected_k,
        "selection_rule": "highest silhouette among K=3, 4, 5",
        "premium_cluster": premium_cluster,
        "at_risk_cluster": at_risk_cluster,
        "manual_subscriber": new_subscriber,
        "manual_assignment_cluster": manual_cluster,
    },
    "revenue_regression": {
        "target": "next_cycle_recharge_inr",
        "scope": "rows where the next-cycle amount is observed",
        "eligible_rows": len(regression_data),
        "train_rows": len(train_indices),
        "test_rows": len(test_indices),
        "correlated_pairs_abs_r_at_least_0_7": len(correlation_table),
        "lasso_cv_alpha": lasso_alpha,
        "lasso_stability_bootstraps": 30,
    },
    "revenue_at_risk": {
        "test_subscribers": len(test_revenue),
        "formula": "churn_probability * monthly_recharge_inr",
        "top_n": 15,
        "top_15_total_expected_monthly_revenue_at_risk_inr": float(
            top_revenue_risk["revenue_at_risk_inr"].sum()
        ),
    },
}
(REPORTS / "additional_analysis_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print("K scores:\n", cluster_score_table.to_string(index=False))
print("Chosen K:", selected_k)
print("Segment profiles:\n", cluster_profiles.to_string(index=False))
print("Hand assignment:", manual_assignment.to_dict("records")[0])
print("Correlated pairs (|r| >= 0.7):", len(correlation_table))
print("Revenue models:\n", regression_results.to_string(index=False))
print("Top 15 expected monthly revenue at risk:",
      round(float(top_revenue_risk["revenue_at_risk_inr"].sum()), 2))
