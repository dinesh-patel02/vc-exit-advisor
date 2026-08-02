"""
VC Exit Advisor - Model Training Script
=========================================
Trains a classifier to predict the likelihood of a startup achieving a
"high outcome" (Acquisition, IPO, or Acqui-hire) using only information
that would realistically be known BEFORE the outcome occurs.

IMPORTANT - Leakage handling:
`high_outcome` is directly derived from `company_stage` (1 if stage is
Acquired/Public/Acqui-Hired, else 0). So `company_stage` (raw categorical),
`acquisition_price_usd`, `acquisition_date`, and `ipo_date` are all POST-
OUTCOME fields and are excluded from the feature set. `stage_ord` is kept
because it is not a perfect predictor of the label (same ordinal values
map to both outcome classes) and represents legitimate pre-outcome signal
(how far the company progressed in funding).
"""

import pandas as pd
import numpy as np
import json
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

RANDOM_STATE = 42

# ---------- 1. Load data ----------
df = pd.read_csv("data/VC_Updated_Sectors.csv")
print(f"Loaded {len(df)} rows")

# ---------- 2. Feature engineering ----------
df["log_funding"] = df["log_funding"].fillna(df["log_funding"].median())
df["total_equity_funding_usd"] = df["total_equity_funding_usd"].fillna(
    df["total_equity_funding_usd"].median()
)

NUMERIC_FEATURES = ["log_funding", "company_age_at_last_funding", "founded_year"]
CATEGORICAL_FEATURES = ["country", "sector_clean", "investor_type"]

TARGET = "high_outcome"

# Explicitly confirm excluded (leakage) columns for transparency.
# NOTE: stage_ord is ALSO excluded. It looks like a legitimate "how far did
# the company get" feature (as used in the reference report), but a crosstab
# shows it near-perfectly separates the classes: every row with stage_ord != 3
# has high_outcome = 0, because a company still fundraising at e.g. Series D
# simply hasn't exited YET in this dataset snapshot - not because it's a worse
# company. Using it would make the model learn the outcome's own definition
# rather than any real predictive signal, so it's treated as leakage here.
LEAKAGE_COLS = ["company_stage", "acquisition_price_usd", "acquisition_date", "ipo_date", "stage_ord"]
print(f"Excluding leakage columns: {LEAKAGE_COLS}")

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
y = df[TARGET].copy()

# ---------- 3. Train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------- 4. Preprocessing pipeline ----------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

models = {
    "Logistic": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "kNN": KNeighborsClassifier(n_neighbors=15),
    "DecisionTree": DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=15, random_state=RANDOM_STATE
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(32, 16), max_iter=1000, random_state=RANDOM_STATE
    ),
}

results = []
fitted_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()

    # 5-fold CV for a more honest estimate
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipe, X, y, cv=skf, scoring="roc_auc")

    results.append({
        "model": name,
        "test_auc": round(float(auc), 4),
        "test_accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm,
        "cv_mean_auc": round(float(cv_scores.mean()), 4),
        "cv_std_auc": round(float(cv_scores.std()), 4),
    })
    fitted_pipelines[name] = pipe
    print(f"\n{name}: test AUC={auc:.4f}  CV AUC={cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(classification_report(y_test, y_pred, zero_division=0))

results_df = pd.DataFrame(results)
print("\n=== Final comparison ===")
print(results_df[["model", "test_auc", "cv_mean_auc", "test_accuracy", "f1"]])

# ---------- 5. Pick the best model by CV AUC (more robust than single test split) ----------
best_name = results_df.sort_values("cv_mean_auc", ascending=False).iloc[0]["model"]
best_pipeline = fitted_pipelines[best_name]
print(f"\nSelected best model: {best_name}")

# ---------- 6. Feature importance ----------
# Use the winning model's own importances if available (tree-based models);
# otherwise fall back to the RandomForest's importances purely for the
# explainability panel in the app (kNN/MLP have no native importance concept).
ohe_cols = best_pipeline.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
all_feature_names = NUMERIC_FEATURES + list(ohe_cols)
clf = best_pipeline.named_steps["clf"]

if hasattr(clf, "feature_importances_"):
    importances = clf.feature_importances_
    importance_source = best_name
elif hasattr(clf, "coef_"):
    importances = np.abs(clf.coef_[0])
    importance_source = best_name
else:
    # kNN / MLP: no native importances -> report RandomForest's instead, labeled clearly
    importances = fitted_pipelines["RandomForest"].named_steps["clf"].feature_importances_
    importance_source = "RandomForest (reference, since best model has no native importances)"

feature_importance = (
    pd.DataFrame({"feature": all_feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
print(f"\nTop feature importances (source: {importance_source}):")
print(feature_importance.head(15))
feature_importance.to_csv("model/feature_importance.csv", index=False)

# ---------- 7. Save everything ----------
joblib.dump(best_pipeline, "model/vc_exit_model.joblib")

with open("model/model_metadata.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_leakage_columns": LEAKAGE_COLS,
        "target": TARGET,
        "n_train_rows": len(X_train),
        "n_test_rows": len(X_test),
        "results": results,
        "category_options": {
            "country": sorted(df["country"].dropna().unique().tolist()),
            "sector_clean": sorted(df["sector_clean"].dropna().unique().tolist()),
            "investor_type": sorted(df["investor_type"].dropna().unique().tolist()),
        }
    }, f, indent=2)

results_df.to_csv("model/model_performance.csv", index=False)

print("\nSaved: model/vc_exit_model.joblib, model/model_metadata.json, model/feature_importance.csv, model/model_performance.csv")
