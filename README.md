# Bank Loan Default & Credit Risk Analytics

A data analyst project on **1,000 real bank loan applicants**: who ends up as a
bad credit risk, which loan and applicant characteristics signal that risk,
how well a simple logistic-regression model can flag it, and why missing a
bad borrower (a false negative) costs a bank far more than a false alarm.

All numbers in this README come from running `analysis.py` (and
`sql/load_and_check.py`) on the dataset in `data/`. The machine-readable
source of truth is `outputs/kpi_summary.json`.

## Business question

> Which applicants and loan structures carry the highest bad-credit risk,
> can we score that risk with an explainable model, and how should the
> approval/review process change once we account for the fact that lending
> to a bad borrower is about 5x costlier than wrongly flagging a good one?

## Dataset

| Item | Detail |
|---|---|
| Name | Statlog (German Credit Data) |
| Source | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data |
| Download (no login) | https://archive.ics.uci.edu/static/public/144/data.csv |
| Citation | Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 |
| Licence | **CC BY 4.0** (free to use/share with attribution) |
| Raw file in repo | `data/german_credit_raw.csv` — exactly as downloaded from UCI |
| Size | 1,000 applicants × 20 features + target, 0 missing values |
| Target | `class`: 1 = good credit (700), 2 = bad credit (300). The model predicts `bad_credit = 1`. |
| Money unit | Deutsche Mark (DM), as in the original data — not converted |

**Honest target note:** the label is a good/bad *credit-risk classification*,
not a literal recorded default event with a default date and loss amount.
I therefore say "bad-credit rate" throughout; it is the default-risk proxy
this public dataset provides.

Features include checking-account status, credit history, loan purpose,
duration, credit amount, savings, employment length, installment rate as a
percentage of disposable income, housing, property, job and age. The raw
file uses UCI A-codes (A11, A34, ...); `analysis.py` decodes them into
readable labels using the UCI codebook (`german.doc`).

## Methods

1. **Decode + clean** — rename `Attribute1..20`, map every A-code to its
   label, build duration / amount / age bands, save
   `outputs/cleaned_credit_data.csv`.
2. **Segment analysis** — bad-credit rate, applicant count and average
   amount for each segment (checking status, purpose, duration, amount,
   age, savings, employment, installment rate, housing, credit history).
   One CSV per segment in `outputs/`, mirrored by SQL in `sql/queries.sql`.
3. **Logistic regression** (scikit-learn pipeline: standardised numeric
   features + one-hot categorical features), 80/20 stratified split
   (800 train / 200 test, `random_state=42`). Chosen because coefficients
   are explainable to a credit team.
   - **Fairness:** `personal_status_sex` and `foreign_worker` are
     **excluded from the model features**. They remain in the cleaned data
     only so the limitation is visible (see Limitations).
4. **Cost-sensitive threshold** — UCI's cost matrix says classifying a bad
   customer as good costs **5**, while classifying a good customer as bad
   costs **1**. I pick the threshold that minimises `5×FN + 1×FP` using
   out-of-fold probabilities on the **training data only**, then apply it
   to the untouched test set. The test set never chooses its own threshold.
5. **Risk tiers** — Low / Medium / High tiers from 5-fold out-of-fold
   predicted probabilities for all 1,000 applicants, validated against the
   observed bad-credit rate in each tier.
6. **SQL check** — `sql/load_and_check.py` loads the cleaned data into
   SQLite, runs all 10 queries in `sql/queries.sql`, and verifies the SQL
   headline matches `outputs/kpi_summary.json`.

## Key findings

### Portfolio headline
- **30.00% bad-credit rate** — 300 of 1,000 applicants are bad credit risks.
- Average loan: **3,271.3 DM** (median 2,319.5 DM), average duration
  **20.9 months**, average age **35.5 years**.
- Bad-credit applicants hold **1,181,438 DM — 36.12% of the total
  3,271,258 DM lent** — so risk is concentrated in bigger loans.
- Bad vs good credit: average amount **3,938.1 vs 2,985.5 DM**, average
  duration **24.9 vs 19.2 months**, average age **34.0 vs 36.2 years**.
  Bigger, longer loans are the riskier ones.

### Strongest segment signals
- **Checking-account status is the clearest single signal:** balance
  **< 0 DM → 49.27%** bad credit (n=274); 0 to <200 DM → 39.03% (n=269);
  ≥200 DM / salary assignment → 22.22% (n=63); **no checking account →
  11.68%** (n=394). An overdrawn checking account is a red flag; the
  "no account" group being safest is a known quirk of this dataset
  (likely a selection effect) — I would not build a rule on it alone.
- **Duration:** ≤12 months → **21.17%** (n=359); 13–24 → 29.68% (n=411);
  25–36 → 39.86% (n=143); **37+ months → 51.72%** (n=87). Risk rises
  steadily with term length.
- **Amount:** >10,000 DM → **60.00%** (n=40); 5,001–10,000 DM → 36.49%
  (n=148); mid-size loans are lowest (1,001–2,500 DM → 26.13%, n=421).
  Long **and** large is worse: duration >24 months with amount >5,000 DM
  is 124 applicants at **45.97%** bad credit holding 1,068,206 DM (SQL Q9).
- **Purpose:** education **44.00%** (n=50), new car 38.03% (n=234),
  business 35.05% (n=97), furniture/equipment 32.04% (n=181),
  radio/television 22.14% (n=280), used car 16.50% (n=103). Small groups
  (retraining n=9, others n=12) are too small to act on — always read n
  before the rate.
- **Savings buffer:** savings <100 DM → **35.99%** (n=603, most of the
  portfolio); ≥1,000 DM → **12.50%** (n=48). A visible savings cushion
  tracks lower risk.
- **Employment stability:** employed <1 year → 40.70% (n=172), unemployed
  → 37.10% (n=62), 4 to <7 years → 22.41% (n=174).
- **Installment burden:** installment rate category 4 (highest share of
  disposable income) → 33.40% (n=476) vs category 1 → 25.00% (n=136).
- **Age (descriptive only):** ≤25 → 42.11% (n=190); 36–45 → 24.34%
  (n=226); 46–55 → 24.35% (n=115). This describes the sample; it must
  never become an age-based lending rule (see Limitations).
- **Credit-history paradox — handle with care:** "no credits taken / all
  paid duly" shows 62.50% (n=40) while "critical account / other credits
  elsewhere" shows 17.06% (n=293). That is counter-intuitive and is a
  known documentation/coding concern with this classic dataset (see
  Limitations). I report it, but I do **not** recommend acting on this
  field until the codebook is verified against the bank's own definitions.

### Model: logistic regression
Hold-out test set: 200 applicants (140 good, 60 bad).

| Metric | Threshold 0.50 | Cost-sensitive threshold 0.15 |
|---|---|---|
| ROC-AUC | **0.8033** | 0.8033 (same model) |
| Accuracy | **0.7800** | 0.5650 |
| Precision (bad credit) | 0.6600 | 0.3969 |
| Recall (bad credit caught) | 0.5500 | **0.8667** |
| False negatives (bad flagged good) | 27 | **8** |
| False positives (good flagged bad) | 17 | 79 |
| UCI cost total (5×FN + 1×FP) | 152 | **119** |

**Why false negatives cost more:** a false negative means the bank lends
to someone who turns bad — principal at risk, collections cost, possible
write-off. A false positive means a good applicant is flagged — lost
interest income and a bad customer experience, but no principal loss.
That asymmetry is exactly UCI's 5:1 cost matrix. At the default 0.50
threshold the model misses 27 of 60 bad borrowers; the cost-chosen 0.15
threshold catches 52 of 60 and cuts the cost total from 152 to 119 —
but it also flags 79 good applicants, so accuracy falls to 0.5650.
**That trade-off is the point:** the low threshold is a *review* trigger
(manual check, income verification, smaller amount / shorter term offer),
not an automatic rejection rule. A bank must choose the threshold from
its own loss and margin numbers, not copy 0.15.

Largest coefficients (log-odds; full table in
`outputs/model_coefficients.csv`): education purpose **+0.9331**, savings
<100 DM **+0.6413**, unknown/no property **+0.6260**, checking <0 DM
**+0.6180** raise bad-credit odds; no checking account **−0.8958**, used
car **−0.7456**, employment 4 to <7 years **−0.5863** lower them. Among
numeric features, duration (+0.3529), installment rate (+0.3345) and
credit amount (+0.2731) per standard deviation all raise risk — the model
agrees with the segment analysis.

### Risk tiers (out-of-fold, all 1,000 applicants)
| Tier | Applicants | Observed bad-credit rate | Avg amount |
|---|---|---|---|
| Low risk (p ≤ 0.20) | 459 (45.9%) | **11.33%** | 2,639.6 DM |
| Medium risk (0.20 < p ≤ 0.40) | 219 (21.9%) | **32.88%** | 3,203.3 DM |
| High risk (p > 0.40) | 322 (32.2%) | **54.66%** | 4,217.8 DM |

The tiers separate risk cleanly: the high tier is ~5x riskier than the low
tier and holds 1,358,147 DM of lending. That makes the score useful for
**prioritising review effort**, which is the honest use case at this
accuracy level.

## Recommendations

1. **Use the score for review prioritisation, not auto-rejection.**
   Low tier → streamlined approval checks; medium tier → standard manual
   review; high tier → enhanced affordability verification before any
   decision. Final decisions stay with a human credit officer.
2. **Treat an overdrawn checking account (<0 DM, 49.27% bad) as an
   affordability conversation trigger** — verify income and existing
   obligations, and consider a smaller amount or shorter term the
   applicant can actually service, rather than a flat decline.
3. **Price and structure for duration + amount together.** Loans over
   36 months (51.72% bad) and over 10,000 DM (60.00% bad) need stronger
   income evidence, a co-applicant/guarantor discussion, or a restructured
   offer — the combination segment (45.97%, 1,068,206 DM) is where
   exposure concentrates.
4. **Encourage a savings buffer.** Applicants with ≥1,000 DM saved show
   12.50% bad credit vs 35.99% under 100 DM. A small required deposit or
   a savings-linked product can reduce risk without excluding people.
5. **Set the decision threshold from real bank economics** (expected loss
   vs margin), and monitor false positives as a customer-harm metric —
   the 0.15 threshold flags 79 of 140 good test applicants, which is only
   acceptable if "flagged" means "reviewed", not "rejected".
6. **Verify the credit-history codebook before using that field.** Its
   pattern contradicts lending intuition and this dataset has known
   coding/documentation issues. Data-quality checks come before rules.
7. **Monitor fairness continuously** (below) and re-validate on current,
   local portfolio data before any real use.

## Limitations

- **Old, small, foreign sample:** 1,000 German applicants from a 1994
  dataset, amounts in DM. It teaches method; it does not describe today's
  Indian (or any current) borrowers. The 30% bad-credit rate is far above
  a typical modern portfolio rate, so rates must not be quoted as
  real-world default rates.
- **Target is a proxy:** good/bad credit classification, not observed
  default with dates, recoveries or loss-given-default. No profit/loss
  modelling is possible from this label alone.
- **Known coding concerns:** later work (the UCI "South German Credit"
  correction) found severe errors in the original codebook. Labels here
  follow the UCI documentation as published; counter-intuitive fields
  (credit history, "no checking account" being safest, foreign-worker
  distribution) should be treated cautiously.
- **Fairness:** the data contains demographic fields — personal
  status/sex, foreign worker, age, and a job category that mentions
  residency. I excluded personal status/sex and foreign worker from the
  model, and age/purpose/housing patterns are reported descriptively
  only. **No recommendation in this project uses sex, marital status,
  nationality/residency or age to approve or deny anyone.** A production
  model would still need bias testing across protected groups, proxy
  checks (housing/job can act as proxies), legal review, and an appeals
  path for declined applicants.
- **Model scope:** one logistic regression, one 80/20 split, no income
  amount, bureau score, or repayment-history time series — the strongest
  real-world predictors are absent. AUC 0.8033 on 200 test rows has wide
  uncertainty; coefficients are associations, not causes.
- **No calibration or drift monitoring** is claimed; tiers are validated
  out-of-fold within this sample only.

## How to run (Windows, no Docker)

```bat
cd bank-loan-default-analytics
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
python sql\load_and_check.py
```

`analysis.py` regenerates every CSV/JSON in `outputs/` and every chart in
`images/`. `sql\load_and_check.py` builds `outputs\credit_risk.db` from the
cleaned data, runs the 10 SQL queries, and checks SQL vs KPI JSON.
Full click-by-click steps: `RUN_ON_WINDOWS.md`.

## Charts

- `images/bad_credit_by_checking_account.png`
- `images/bad_credit_by_purpose.png`
- `images/bad_credit_by_duration.png`
- `images/bad_credit_by_risk_tier.png`
- `images/roc_curve.png`

## Project structure

```text
bank-loan-default-analytics/
├── README.md
├── INTERVIEW_QA.md                  # 12 short speak-ready Q&As
├── RUN_ON_WINDOWS.md                # exact Windows commands
├── analysis.py                      # decode, segments, model, tiers, charts
├── requirements.txt
├── .gitignore
├── data/
│   └── german_credit_raw.csv        # raw UCI download (CC BY 4.0)
├── sql/
│   ├── queries.sql                  # 10 SQLite queries
│   └── load_and_check.py            # SQLite loader + KPI cross-check
├── outputs/
│   ├── cleaned_credit_data.csv
│   ├── cleaned_credit_data_with_risk_tier.csv
│   ├── segment_*.csv                # one table per segment
│   ├── summary_by_credit_outcome.csv
│   ├── model_metrics.csv
│   ├── model_coefficients.csv
│   ├── risk_tiers.csv
│   └── kpi_summary.json             # single source of truth for numbers
├── images/                          # 5 PNG charts
└── powerbi/
    ├── DAX_MEASURES.md              # measures to recreate in Power BI
    └── PBIX_BUILD_GUIDE.md          # step-by-step dashboard build (no fake .pbix)
```

## Power BI

No `.pbix` is shipped (it must be built in Power BI Desktop).
`powerbi/PBIX_BUILD_GUIDE.md` walks through importing
`outputs/cleaned_credit_data_with_risk_tier.csv`, and
`powerbi/DAX_MEASURES.md` gives copy-paste DAX for applicants, bad-credit
rate, exposure and tier visuals — the dashboard numbers will match this
README because they read the same cleaned file.
