"""Train, tune, threshold, explain, and score a leakage-safe churn model."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLEAN = DATA / "clean"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SNAPSHOT = pd.Timestamp("2026-03-31")
RANDOM_STATE = 42
FALSE_NEGATIVE_COST = 2
FALSE_POSITIVE_COST = 1

REPORTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

subscribers = pd.read_csv(CLEAN / "subscribers_clean.csv")
recharges = pd.read_csv(CLEAN / "recharges_clean.csv")

# Leakage proof: these fields are recorded after or as a consequence of the
# April churn outcome, and are deliberately never passed to the model.
target = subscribers["churned"].astype(int)
next_cycle_missing = subscribers["next_cycle_recharge_inr"].isna().astype(int)
assert bool(next_cycle_missing.eq(target).all())
closure_crosstab = pd.crosstab(
    subscribers["churned"], subscribers["closure_request_logged"]
)
leakage_rows = [
    {
        "field": "next_cycle_recharge_inr missing indicator",
        "proof": "Derived after the next cycle; blank exactly when churned in generated data",
        "target_match_rate": float(next_cycle_missing.eq(target).mean()),
        "included_in_model": False,
    },
    {
        "field": "closure_request_logged",
        "proof": "Logged while subscriber is leaving; generated with outcome-dependent probability",
        "target_match_rate": float(
            (subscribers["closure_request_logged"].eq("Yes").astype(int) == target).mean()
        ),
        "included_in_model": False,
    },
]
pd.DataFrame(leakage_rows).to_csv(REPORTS / "leakage_evidence.csv", index=False)
closure_crosstab.to_csv(REPORTS / "leakage_closure_crosstab.csv")

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
recharges["amount_inr"] = pd.to_numeric(recharges["amount_inr"], errors="coerce")
recharges = recharges.loc[
    recharges["recharge_date"].notna()
    & recharges["recharge_date"].le(SNAPSHOT)
].copy()

successful = recharges.loc[recharges["status"].eq("success")]
successful_features = successful.groupby("subscriber_id").agg(
    successful_recharge_count=("recharge_id", "nunique"),
    last_successful_recharge=("recharge_date", "max"),
)
failed_features = (
    recharges.loc[recharges["status"].eq("failed")]
    .groupby("subscriber_id")
    .agg(failed_recharge_count=("recharge_id", "nunique"))
)
recharge_features = successful_features.join(failed_features, how="outer")
recharge_features["days_since_last_successful_recharge"] = (
    SNAPSHOT - recharge_features["last_successful_recharge"]
).dt.days
recharge_features = recharge_features.drop(columns="last_successful_recharge")

model_table = subscribers.drop(
    columns=["next_cycle_recharge_inr", "closure_request_logged", "churned"]
).merge(
    recharge_features,
    left_on="subscriber_id",
    right_index=True,
    how="left",
    validate="one_to_one",
)
labels = target
subscriber_ids = model_table.pop("subscriber_id")

categorical_columns = ["city", "plan_id", "payment_mode", "auto_renew"]
numeric_columns = [
    column for column in model_table.columns if column not in categorical_columns
]

# Keep a final holdout aside first; validation is split from the remaining rows.
all_indices = np.arange(len(model_table))
train_validation_indices, test_indices = train_test_split(
    all_indices,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=labels,
)
train_indices, validation_indices = train_test_split(
    train_validation_indices,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=labels.iloc[train_validation_indices],
)

X_train, y_train = model_table.iloc[train_indices], labels.iloc[train_indices]
X_validation, y_validation = (
    model_table.iloc[validation_indices],
    labels.iloc[validation_indices],
)

split_summary = pd.DataFrame(
    [
        {
            "split": name,
            "rows": len(indices),
            "churned": int(labels.iloc[indices].sum()),
            "churn_rate_percent": round(float(labels.iloc[indices].mean() * 100), 2),
        }
        for name, indices in (
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        )
    ]
)
split_summary.to_csv(REPORTS / "model_split_summary.csv", index=False)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_columns,
        ),
        (
            "categorical",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_columns,
        ),
    ],
    remainder="drop",
)


def make_pipeline(classifier):
    return Pipeline(
        [
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ]
    )


def roc_auc_or_nan(estimator, features, actual):
    probabilities = estimator.predict_proba(features)[:, 1]
    return float(roc_auc_score(actual, probabilities))


baseline_rows = []
baseline_models = [
    ("majority_class", DummyClassifier(strategy="most_frequent")),
    ("logistic_regression", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
]
for name, classifier in baseline_models:
    estimator = make_pipeline(classifier)
    estimator.fit(X_train, y_train)
    baseline_rows.append(
        {
            "model": name,
            "train_roc_auc": roc_auc_or_nan(estimator, X_train, y_train),
            "validation_roc_auc": roc_auc_or_nan(estimator, X_validation, y_validation),
        }
    )

tree_depths = [1, 2, 3, 5, 8, None]
for depth in tree_depths:
    estimator = make_pipeline(
        DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    )
    estimator.fit(X_train, y_train)
    baseline_rows.append(
        {
            "model": f"decision_tree_depth_{depth if depth is not None else 'unlimited'}",
            "train_roc_auc": roc_auc_or_nan(estimator, X_train, y_train),
            "validation_roc_auc": roc_auc_or_nan(estimator, X_validation, y_validation),
        }
    )
baseline_results = pd.DataFrame(baseline_rows)
baseline_results.to_csv(REPORTS / "baseline_and_tree_depths.csv", index=False)

cross_validation = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=RANDOM_STATE
)
search = GridSearchCV(
    estimator=make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
    param_grid=[
        {
            "classifier": [
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
            ],
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        {
            "classifier": [
                DecisionTreeClassifier(random_state=RANDOM_STATE)
            ],
            "classifier__max_depth": [2, 3, 4, 5, 8, None],
            "classifier__min_samples_leaf": [1, 5, 10, 20],
            "classifier__class_weight": [None, "balanced"],
        },
    ],
    scoring="roc_auc",
    cv=cross_validation,
    n_jobs=-1,
    refit=True,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_
best_cv_auc = float(search.best_score_)
validation_probabilities = best_model.predict_proba(X_validation)[:, 1]

threshold_candidates = np.unique(
    np.concatenate(
        (
            np.array([0.0]),
            validation_probabilities,
            np.array([np.nextafter(validation_probabilities.max(), np.inf)]),
        )
    )
)
threshold_rows = []
for threshold in threshold_candidates:
    predictions = (validation_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_validation, predictions, labels=[0, 1]
    ).ravel()
    threshold_rows.append(
        {
            "threshold": float(threshold),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "cost": int(FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp),
        }
    )
threshold_results = pd.DataFrame(threshold_rows)
threshold_results.to_csv(REPORTS / "validation_threshold_costs.csv", index=False)
best_validation_row = min(
    threshold_rows, key=lambda row: (row["cost"], -row["threshold"])
)
selected_threshold = best_validation_row["threshold"]

model_path = MODELS / "churn_model.joblib"
joblib.dump(best_model, model_path)
scoring_model = joblib.load(model_path)

# The holdout is accessed only after tuning and threshold selection are complete.
X_test = model_table.iloc[test_indices]
y_test = labels.iloc[test_indices]
test_probabilities = scoring_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= selected_threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, test_predictions, labels=[0, 1]).ravel()
test_scores = pd.DataFrame(
    {
        "subscriber_id": subscriber_ids.iloc[test_indices].to_numpy(),
        "actual_churned": y_test.to_numpy(),
        "churn_probability": test_probabilities,
        "predicted_churned": test_predictions,
        "cost": np.where(
            (y_test.to_numpy() == 1) & (test_predictions == 0),
            FALSE_NEGATIVE_COST,
            np.where(
                (y_test.to_numpy() == 0) & (test_predictions == 1),
                FALSE_POSITIVE_COST,
                0,
            ),
        ),
    }
)
test_scores.to_csv(REPORTS / "test_scores.csv", index=False)

score_summary = pd.DataFrame(
    [
        {
            "test_rows": len(y_test),
            "threshold": selected_threshold,
            "roc_auc": roc_auc_score(y_test, test_probabilities),
            "accuracy": accuracy_score(y_test, test_predictions),
            "precision": precision_score(y_test, test_predictions, zero_division=0),
            "recall": recall_score(y_test, test_predictions, zero_division=0),
            "f1": f1_score(y_test, test_predictions, zero_division=0),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "total_cost": int(FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp),
            "false_negative_cost": FALSE_NEGATIVE_COST,
            "false_positive_cost": FALSE_POSITIVE_COST,
        }
    ]
)
score_summary.to_csv(REPORTS / "test_score_summary.csv", index=False)

feature_names = scoring_model.named_steps["preprocess"].get_feature_names_out()
classifier = scoring_model.named_steps["classifier"]
if hasattr(classifier, "feature_importances_"):
    importances = classifier.feature_importances_
    coefficients = np.full(len(feature_names), np.nan)
    explanation_kind = "decision-tree impurity importance"
elif hasattr(classifier, "coef_"):
    coefficients = classifier.coef_[0]
    importances = np.abs(coefficients)
    explanation_kind = "absolute logistic-regression coefficient"
else:
    raise TypeError(f"Unsupported explanation for {type(classifier).__name__}")
importance_table = pd.DataFrame(
    {
        "feature": feature_names,
        "coefficient": coefficients,
        "importance": importances,
    }
).sort_values("importance", ascending=False)
importance_table.to_csv(REPORTS / "model_feature_importance.csv", index=False)

training_summary = {
    "target": "churned (April 2026)",
    "observation_cutoff": SNAPSHOT.date().isoformat(),
    "feature_columns": list(model_table.columns),
    "excluded_leakage_fields": [
        "next_cycle_recharge_inr",
        "closure_request_logged",
    ],
    "recharge_features": [
        "successful_recharge_count",
        "failed_recharge_count",
        "days_since_last_successful_recharge",
    ],
    "split_sizes": {
        row["split"]: int(row["rows"]) for row in split_summary.to_dict("records")
    },
    "cross_validation_folds": 5,
    "best_parameters": {
        key: type(value).__name__ if hasattr(value, "get_params") else value
        for key, value in search.best_params_.items()
    },
    "selected_model": type(classifier).__name__,
    "explanation_kind": explanation_kind,
    "best_train_cv_roc_auc": best_cv_auc,
    "validation_threshold": selected_threshold,
    "validation_cost": best_validation_row["cost"],
    "false_negative_cost": FALSE_NEGATIVE_COST,
    "false_positive_cost": FALSE_POSITIVE_COST,
    "sklearn_version": sklearn.__version__,
}
(REPORTS / "model_training_summary.json").write_text(
    json.dumps(training_summary, indent=2), encoding="utf-8"
)

print("Split rows:", split_summary.set_index("split")["rows"].to_dict())
print("Best CV AUC:", round(best_cv_auc, 4))
print("Best parameters:", search.best_params_)
print("Validation threshold/cost:", selected_threshold, best_validation_row["cost"])
print("Test scores:", score_summary.to_dict("records")[0])
print("Saved model:", model_path)
