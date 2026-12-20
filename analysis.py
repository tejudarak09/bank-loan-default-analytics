"""
Bank Loan Default & Credit Risk Analytics
==========================================
Dataset : Statlog (German Credit Data), UCI Machine Learning Repository
          Hofmann, H. (1994). DOI: https://doi.org/10.24432/C5NC77
          https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
          Licence: CC BY 4.0
Raw file: data/german_credit_raw.csv  (downloaded from UCI, no login needed)
          https://archive.ics.uci.edu/static/public/144/data.csv

Target  : class 1 = good credit, class 2 = bad credit.
          We model bad_credit = 1 as the "default / bad-credit" outcome.
          Note: the label is a good/bad credit-risk classification, not a
          literal recorded default event with a date and loss amount.

What this script does (deterministic, seed = 42):
  1. Decodes the UCI A-codes into readable labels (per UCI german.doc).
  2. Computes portfolio KPIs and bad-credit rate by risk segment.
  3. Trains a logistic-regression model (80/20 stratified split).
     Sensitive fields (personal status/sex, foreign worker) are EXCLUDED
     from the model features on fairness grounds.
  4. Picks a cost-sensitive decision threshold on the TRAINING data only
     (UCI cost matrix: missing a bad customer costs 5x a false alarm),
     then reports test metrics at 0.50 and at that threshold.
  5. Builds Low / Medium / High risk tiers from out-of-fold predicted
     probabilities and checks the observed bad-credit rate in each tier.
  6. Writes outputs/*.csv, outputs/kpi_summary.json and images/*.png.

Run (Windows, no Docker):  python analysis.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "german_credit_raw.csv"
OUTPUTS = BASE / "outputs"
IMAGES = BASE / "images"
OUTPUTS.mkdir(exist_ok=True)
IMAGES.mkdir(exist_ok=True)

# ----------------------------------------------------------------------
# 1. Load + decode
# ----------------------------------------------------------------------
raw = pd.read_csv(DATA_FILE)
assert list(raw.columns)[-1] == "class", "Unexpected raw file layout"

RENAME = {
    "Attribute1": "checking_account_status",
    "Attribute2": "duration_months",
    "Attribute3": "credit_history",
    "Attribute4": "purpose",
    "Attribute5": "credit_amount_dm",
    "Attribute6": "savings_account_bonds",
    "Attribute7": "employment_since",
    "Attribute8": "installment_rate_pct_income",
    "Attribute9": "personal_status_sex",
    "Attribute10": "other_debtors_guarantors",
    "Attribute11": "residence_since_years",
    "Attribute12": "property",
    "Attribute13": "age_years",
    "Attribute14": "other_installment_plans",
    "Attribute15": "housing",
    "Attribute16": "existing_credits_at_bank",
    "Attribute17": "job",
    "Attribute18": "people_liable_for_maintenance",
    "Attribute19": "telephone",
    "Attribute20": "foreign_worker",
}
df = raw.rename(columns=RENAME).copy()

# Code -> label maps, transcribed from the UCI german.doc codebook.
DECODE = {
    "checking_account_status": {
        "A11": "< 0 DM", "A12": "0 to <200 DM",
        "A13": ">= 200 DM / salary assignment", "A14": "No checking account",
    },
    "credit_history": {
        "A30": "No credits taken / all paid duly",
        "A31": "All credits at this bank paid duly",
        "A32": "Existing credits paid duly till now",
        "A33": "Delay in paying off in the past",
        "A34": "Critical account / other credits elsewhere",
    },
    "purpose": {
        "A40": "Car (new)", "A41": "Car (used)", "A42": "Furniture / equipment",
        "A43": "Radio / television", "A44": "Domestic appliances",
        "A45": "Repairs", "A46": "Education", "A47": "Vacation",
        "A48": "Retraining", "A49": "Business", "A410": "Others",
    },
    "savings_account_bonds": {
        "A61": "< 100 DM", "A62": "100 to <500 DM", "A63": "500 to <1000 DM",
        "A64": ">= 1000 DM", "A65": "Unknown / no savings account",
    },
    "employment_since": {
        "A71": "Unemployed", "A72": "< 1 year", "A73": "1 to <4 years",
        "A74": "4 to <7 years", "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "Male: divorced/separated", "A92": "Female: divorced/separated/married",
        "A93": "Male: single", "A94": "Male: married/widowed",
        "A95": "Female: single",
    },
    "other_debtors_guarantors": {
        "A101": "None", "A102": "Co-applicant", "A103": "Guarantor",
    },
    "property": {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other", "A124": "Unknown / no property",
    },
    "other_installment_plans": {"A141": "Bank", "A142": "Stores", "A143": "None"},
    "housing": {"A151": "Rent", "A152": "Own", "A153": "For free"},
    "job": {
        "A171": "Unemployed / unskilled - non-resident",
        "A172": "Unskilled - resident", "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified",
    },
    "telephone": {"A191": "None", "A192": "Yes, registered in own name"},
    "foreign_worker": {"A201": "Yes", "A202": "No"},
}
for col, mapping in DECODE.items():
    df[col] = df[col].map(mapping)
    assert df[col].notna().all(), f"Undecoded code left in {col}"

df["bad_credit"] = (df["class"] == 2).astype(int)  # 1 = bad credit risk
df["credit_outcome"] = np.where(df["bad_credit"] == 1, "Bad credit", "Good credit")

# Readable bands for segment analysis
df["duration_band"] = pd.cut(
    df["duration_months"], bins=[0, 12, 24, 36, np.inf],
    labels=["<=12 months", "13-24 months", "25-36 months", "37+ months"],
).astype(str)
df["credit_amount_band"] = pd.cut(
    df["credit_amount_dm"], bins=[0, 1000, 2500, 5000, 10000, np.inf],
    labels=["<=1,000 DM", "1,001-2,500 DM", "2,501-5,000 DM",
            "5,001-10,000 DM", ">10,000 DM"],
).astype(str)
df["age_band"] = pd.cut(
    df["age_years"], bins=[0, 25, 35, 45, 55, np.inf],
    labels=["<=25", "26-35", "36-45", "46-55", "56+"],
).astype(str)

df.to_csv(OUTPUTS / "cleaned_credit_data.csv", index=False)

# ----------------------------------------------------------------------
# 2. KPIs + segment tables
# ----------------------------------------------------------------------
n = len(df)
n_bad = int(df["bad_credit"].sum())
bad_rate = float(df["bad_credit"].mean() * 100)


def segment_table(column, order=None):
    """Applicants, bad-credit count/rate and average amount per segment."""
    g = (
        df.groupby(column, observed=True)
        .agg(applicants=("bad_credit", "size"),
             bad_credit=("bad_credit", "sum"),
             avg_credit_amount_dm=("credit_amount_dm", "mean"),
             avg_duration_months=("duration_months", "mean"))
        .reset_index()
        .rename(columns={column: "segment"})
    )
    g["bad_credit_rate_pct"] = (g["bad_credit"] / g["applicants"] * 100).round(2)
    g["share_of_applicants_pct"] = (g["applicants"] / n * 100).round(2)
    g["avg_credit_amount_dm"] = g["avg_credit_amount_dm"].round(1)
    g["avg_duration_months"] = g["avg_duration_months"].round(1)
    if order:
        g["segment"] = pd.Categorical(g["segment"], categories=order, ordered=True)
        g = g.sort_values("segment").reset_index(drop=True)
        g["segment"] = g["segment"].astype(str)
    else:
        g = g.sort_values("bad_credit_rate_pct", ascending=False).reset_index(drop=True)
    return g


SEGMENTS = {
    "checking_account_status": ["< 0 DM", "0 to <200 DM",
                                ">= 200 DM / salary assignment", "No checking account"],
    "credit_history": None,
    "purpose": None,
    "duration_band": ["<=12 months", "13-24 months", "25-36 months", "37+ months"],
    "credit_amount_band": ["<=1,000 DM", "1,001-2,500 DM", "2,501-5,000 DM",
                           "5,001-10,000 DM", ">10,000 DM"],
    "age_band": ["<=25", "26-35", "36-45", "46-55", "56+"],
    "savings_account_bonds": ["< 100 DM", "100 to <500 DM", "500 to <1000 DM",
                              ">= 1000 DM", "Unknown / no savings account"],
    "employment_since": ["Unemployed", "< 1 year", "1 to <4 years",
                         "4 to <7 years", ">= 7 years"],
    "installment_rate_pct_income": None,
    "housing": None,
}
segment_tables = {}
for col, order in SEGMENTS.items():
    table = segment_table(col, order)
    segment_tables[col] = table
    table.to_csv(OUTPUTS / f"segment_{col}.csv", index=False)

by_class = (
    df.groupby("credit_outcome")
    .agg(applicants=("bad_credit", "size"),
         avg_credit_amount_dm=("credit_amount_dm", "mean"),
         median_credit_amount_dm=("credit_amount_dm", "median"),
         avg_duration_months=("duration_months", "mean"),
         avg_age_years=("age_years", "mean"),
         total_credit_amount_dm=("credit_amount_dm", "sum"))
    .round(1)
    .reset_index()
)
by_class.to_csv(OUTPUTS / "summary_by_credit_outcome.csv", index=False)

# ----------------------------------------------------------------------
# 3. Logistic regression
# ----------------------------------------------------------------------
# Fairness: personal_status_sex and foreign_worker are excluded from the
# model. They stay in the cleaned data only so the limitation is visible.
EXCLUDED_SENSITIVE = ["personal_status_sex", "foreign_worker"]
NUMERIC = ["duration_months", "credit_amount_dm", "installment_rate_pct_income",
           "residence_since_years", "age_years", "existing_credits_at_bank",
           "people_liable_for_maintenance"]
CATEGORICAL = ["checking_account_status", "credit_history", "purpose",
               "savings_account_bonds", "employment_since",
               "other_debtors_guarantors", "property", "other_installment_plans",
               "housing", "job", "telephone"]
FEATURES = NUMERIC + CATEGORICAL

X, y = df[FEATURES], df["bad_credit"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
])
model.fit(X_train, y_train)
test_proba = model.predict_proba(X_test)[:, 1]
test_auc = float(roc_auc_score(y_test, test_proba))


def metrics_at(threshold):
    pred = (test_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision_bad_credit": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall_bad_credit": round(float(recall_score(y_test, pred)), 4),
        "roc_auc": round(test_auc, 4),
        "true_negative_good_flagged_good": int(tn),
        "false_positive_good_flagged_bad": int(fp),
        "false_negative_bad_flagged_good": int(fn),
        "true_positive_bad_flagged_bad": int(tp),
        # UCI cost matrix: a missed bad customer (FN) costs 5, a false alarm (FP) costs 1.
        "cost_matrix_total_5fn_plus_1fp": int(5 * fn + fp),
    }


# Cost-sensitive threshold: chosen on TRAINING data only, using out-of-fold
# probabilities, minimising 5*FN + 1*FP. The test set is never used to pick it.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
train_oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
best_threshold, best_cost = 0.50, None
for t in np.arange(0.05, 0.96, 0.01):
    pred = (train_oof >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, pred).ravel()
    cost = 5 * fn + fp
    if best_cost is None or cost < best_cost:
        best_threshold, best_cost = float(round(t, 2)), int(cost)

metrics_default = metrics_at(0.50)
metrics_cost = metrics_at(best_threshold)
pd.DataFrame([
    {"model": "Logistic regression @ threshold 0.50", **metrics_default},
    {"model": f"Logistic regression @ cost-sensitive threshold {best_threshold:.2f}",
     **metrics_cost},
]).to_csv(OUTPUTS / "model_metrics.csv", index=False)

# Coefficients (log-odds). Numeric features are standardised, so their
# coefficients are per 1 standard-deviation increase.
feature_names = model.named_steps["prep"].get_feature_names_out()
coefs = pd.DataFrame({
    "feature": [f.replace("num__", "").replace("cat__", "") for f in feature_names],
    "coefficient_log_odds": model.named_steps["clf"].coef_[0].round(4),
})
coefs["direction"] = np.where(coefs["coefficient_log_odds"] > 0,
                              "Increases bad-credit odds", "Decreases bad-credit odds")
coefs = coefs.reindex(coefs["coefficient_log_odds"].abs().sort_values(ascending=False).index)
coefs.to_csv(OUTPUTS / "model_coefficients.csv", index=False)

# ----------------------------------------------------------------------
# 4. Risk tiers from out-of-fold probabilities (all 1,000 applicants)
# ----------------------------------------------------------------------
oof_proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
df["predicted_bad_credit_probability_oof"] = oof_proba.round(4)
df["risk_tier"] = pd.cut(
    oof_proba, bins=[-0.01, 0.20, 0.40, 1.0],
    labels=["Low risk (p <= 0.20)", "Medium risk (0.20 < p <= 0.40)",
            "High risk (p > 0.40)"],
).astype(str)
df.to_csv(OUTPUTS / "cleaned_credit_data_with_risk_tier.csv", index=False)

tiers = (
    df.groupby("risk_tier", observed=True)
    .agg(applicants=("bad_credit", "size"), bad_credit=("bad_credit", "sum"),
         avg_credit_amount_dm=("credit_amount_dm", "mean"),
         total_credit_amount_dm=("credit_amount_dm", "sum"))
    .reindex(["Low risk (p <= 0.20)", "Medium risk (0.20 < p <= 0.40)",
              "High risk (p > 0.40)"])
    .reset_index()
)
tiers["observed_bad_credit_rate_pct"] = (tiers["bad_credit"] / tiers["applicants"] * 100).round(2)
tiers["share_of_applicants_pct"] = (tiers["applicants"] / n * 100).round(2)
tiers["avg_credit_amount_dm"] = tiers["avg_credit_amount_dm"].round(1)
tiers.to_csv(OUTPUTS / "risk_tiers.csv", index=False)

# ----------------------------------------------------------------------
# 5. Charts
# ----------------------------------------------------------------------
plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 11, "axes.labelsize": 10})
NAVY, TEAL, RED = "#1f3a5f", "#1b9aaa", "#c0392b"


def bar_chart(table, title, filename, colour=NAVY):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(table["segment"], table["bad_credit_rate_pct"], color=colour)
    ax.axhline(bad_rate, color=RED, linestyle="--", linewidth=1.2,
               label=f"Overall bad-credit rate ({bad_rate:.1f}%)")
    for bar, rate, count in zip(bars, table["bad_credit_rate_pct"], table["applicants"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
                f"{rate:.1f}%\n(n={count})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Bad-credit rate (%)")
    ax.set_title(title)
    ax.set_ylim(0, max(table["bad_credit_rate_pct"].max() * 1.25, bad_rate * 1.4))
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(IMAGES / filename)
    plt.close(fig)


bar_chart(segment_tables["checking_account_status"],
          "Bad-credit rate by checking account status",
          "bad_credit_by_checking_account.png")
bar_chart(segment_tables["purpose"].sort_values("bad_credit_rate_pct", ascending=False),
          "Bad-credit rate by loan purpose",
          "bad_credit_by_purpose.png", colour=TEAL)
bar_chart(segment_tables["duration_band"],
          "Bad-credit rate by loan duration",
          "bad_credit_by_duration.png")

fig, ax = plt.subplots(figsize=(8.5, 4.6))
bars = ax.bar(tiers["risk_tier"], tiers["observed_bad_credit_rate_pct"],
              color=["#2e7d32", "#e67e22", RED])
ax.axhline(bad_rate, color=NAVY, linestyle="--", linewidth=1.2,
           label=f"Overall bad-credit rate ({bad_rate:.1f}%)")
for bar, rate, count in zip(bars, tiers["observed_bad_credit_rate_pct"], tiers["applicants"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
            f"{rate:.1f}%\n(n={count})", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Observed bad-credit rate (%)")
ax.set_title("Observed bad-credit rate by model risk tier (out-of-fold)")
ax.set_ylim(0, tiers["observed_bad_credit_rate_pct"].max() * 1.25)
plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8.5)
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(IMAGES / "bad_credit_by_risk_tier.png")
plt.close(fig)

fpr, tpr, _ = roc_curve(y_test, test_proba)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.plot(fpr, tpr, color=NAVY, linewidth=2, label=f"Logistic regression (AUC = {test_auc:.3f})")
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random guess (AUC = 0.500)")
ax.set_xlabel("False positive rate (good flagged as bad)")
ax.set_ylabel("True positive rate (bad caught)")
ax.set_title("ROC curve - hold-out test set (200 applicants)")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(IMAGES / "roc_curve.png")
plt.close(fig)

# ----------------------------------------------------------------------
# 6. KPI summary JSON (single source of truth for README numbers)
# ----------------------------------------------------------------------
def top_segment(col):
    t = segment_tables[col]
    row = t.loc[t["bad_credit_rate_pct"].idxmax()]
    return {"segment": str(row["segment"]), "applicants": int(row["applicants"]),
            "bad_credit_rate_pct": float(row["bad_credit_rate_pct"])}


def segment_rate(col, segment):
    t = segment_tables[col]
    row = t[t["segment"].astype(str) == segment].iloc[0]
    return {"segment": segment, "applicants": int(row["applicants"]),
            "bad_credit_rate_pct": float(row["bad_credit_rate_pct"])}


good = by_class[by_class["credit_outcome"] == "Good credit"].iloc[0]
bad = by_class[by_class["credit_outcome"] == "Bad credit"].iloc[0]

kpi = {
    "dataset": {
        "name": "Statlog (German Credit Data)",
        "source_url": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
        "download_url": "https://archive.ics.uci.edu/static/public/144/data.csv",
        "doi": "10.24432/C5NC77",
        "licence": "CC BY 4.0",
        "creator": "Hans Hofmann (1994)",
        "rows": n,
        "features": 20,
        "target": "class: 1 = good credit, 2 = bad credit (bad_credit = 1 modelled)",
        "missing_values": int(raw.isna().sum().sum()),
    },
    "portfolio": {
        "applicants": n,
        "good_credit": n - n_bad,
        "bad_credit": n_bad,
        "bad_credit_rate_pct": round(bad_rate, 2),
        "avg_credit_amount_dm": round(float(df["credit_amount_dm"].mean()), 1),
        "median_credit_amount_dm": round(float(df["credit_amount_dm"].median()), 1),
        "total_credit_amount_dm": int(df["credit_amount_dm"].sum()),
        "avg_duration_months": round(float(df["duration_months"].mean()), 1),
        "avg_age_years": round(float(df["age_years"].mean()), 1),
        "bad_credit_total_amount_dm": int(bad["total_credit_amount_dm"]),
        "bad_credit_share_of_amount_pct": round(
            float(bad["total_credit_amount_dm"] / df["credit_amount_dm"].sum() * 100), 2),
    },
    "good_vs_bad": {
        "good_avg_credit_amount_dm": float(good["avg_credit_amount_dm"]),
        "bad_avg_credit_amount_dm": float(bad["avg_credit_amount_dm"]),
        "good_avg_duration_months": float(good["avg_duration_months"]),
        "bad_avg_duration_months": float(bad["avg_duration_months"]),
        "good_avg_age_years": float(good["avg_age_years"]),
        "bad_avg_age_years": float(bad["avg_age_years"]),
    },
    "key_segments": {
        "checking_below_zero": segment_rate("checking_account_status", "< 0 DM"),
        "checking_none": segment_rate("checking_account_status", "No checking account"),
        "highest_risk_purpose": top_segment("purpose"),
        "lowest_risk_purpose": {
            "segment": str(segment_tables["purpose"].iloc[-1]["segment"]),
            "applicants": int(segment_tables["purpose"].iloc[-1]["applicants"]),
            "bad_credit_rate_pct": float(segment_tables["purpose"].iloc[-1]["bad_credit_rate_pct"]),
        },
        "duration_37_plus": segment_rate("duration_band", "37+ months"),
        "duration_up_to_12": segment_rate("duration_band", "<=12 months"),
        "amount_over_10000": segment_rate("credit_amount_band", ">10,000 DM"),
        "amount_up_to_1000": segment_rate("credit_amount_band", "<=1,000 DM"),
        "age_up_to_25": segment_rate("age_band", "<=25"),
        "age_46_55": segment_rate("age_band", "46-55"),
        "highest_risk_credit_history": top_segment("credit_history"),
    },
    "model": {
        "algorithm": "Logistic regression (standardised numeric + one-hot categorical)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split": "80/20 stratified, random_state=42",
        "excluded_sensitive_features": EXCLUDED_SENSITIVE,
        "roc_auc_test": round(test_auc, 4),
        "at_threshold_0_50": metrics_default,
        "cost_sensitive_threshold_chosen_on_train_oof": best_threshold,
        "at_cost_sensitive_threshold": metrics_cost,
        "top_positive_coefficients": coefs.sort_values(
            "coefficient_log_odds", ascending=False).head(5).to_dict("records"),
        "top_negative_coefficients": coefs.sort_values(
            "coefficient_log_odds").head(5).to_dict("records"),
    },
    "risk_tiers_out_of_fold": tiers.to_dict("records"),
}
with open(OUTPUTS / "kpi_summary.json", "w", encoding="utf-8") as f:
    json.dump(kpi, f, indent=2)

# ----------------------------------------------------------------------
# 7. Console summary
# ----------------------------------------------------------------------
print("=" * 72)
print("BANK LOAN DEFAULT & CREDIT RISK ANALYTICS")
print("=" * 72)
print(f"Applicants: {n} | Good credit: {n - n_bad} | Bad credit: {n_bad} "
      f"({bad_rate:.2f}% bad-credit rate)")
print(f"Avg credit amount: {df['credit_amount_dm'].mean():,.1f} DM | "
      f"Avg duration: {df['duration_months'].mean():.1f} months | "
      f"Avg age: {df['age_years'].mean():.1f} years")
for col in ["checking_account_status", "purpose", "duration_band",
            "credit_amount_band", "age_band"]:
    print(f"\nBad-credit rate by {col}:")
    print(segment_tables[col][["segment", "applicants", "bad_credit_rate_pct"]]
          .to_string(index=False))
print("\nRisk tiers (out-of-fold probabilities):")
print(tiers[["risk_tier", "applicants", "observed_bad_credit_rate_pct"]].to_string(index=False))
print(f"\nLogistic regression test ROC-AUC: {test_auc:.4f}")
print(f"@0.50            : accuracy={metrics_default['accuracy']:.4f} "
      f"precision={metrics_default['precision_bad_credit']:.4f} "
      f"recall={metrics_default['recall_bad_credit']:.4f} "
      f"FN={metrics_default['false_negative_bad_flagged_good']} "
      f"FP={metrics_default['false_positive_good_flagged_bad']} "
      f"cost={metrics_default['cost_matrix_total_5fn_plus_1fp']}")
print(f"@{best_threshold:.2f} (cost-based): accuracy={metrics_cost['accuracy']:.4f} "
      f"precision={metrics_cost['precision_bad_credit']:.4f} "
      f"recall={metrics_cost['recall_bad_credit']:.4f} "
      f"FN={metrics_cost['false_negative_bad_flagged_good']} "
      f"FP={metrics_cost['false_positive_good_flagged_bad']} "
      f"cost={metrics_cost['cost_matrix_total_5fn_plus_1fp']}")
print("\nWrote outputs/*.csv, outputs/kpi_summary.json, images/*.png")
