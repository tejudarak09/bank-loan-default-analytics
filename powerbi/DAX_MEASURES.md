# Power BI DAX Measures — Bank Loan Default & Credit Risk

Table name assumed: `credit_applicants`
(imported from `outputs/cleaned_credit_data_with_risk_tier.csv` — see
`PBIX_BUILD_GUIDE.md`). Paste each measure into Power BI Desktop via
**Modeling → New measure**. All values will match `README.md` /
`outputs/kpi_summary.json` because they read the same cleaned file.
Amounts are in Deutsche Mark (DM), as in the source data.

## Core KPIs

```DAX
Applicants = COUNTROWS ( credit_applicants )
```

```DAX
Bad Credit Applicants = SUM ( credit_applicants[bad_credit] )
```

```DAX
Good Credit Applicants = [Applicants] - [Bad Credit Applicants]
```

```DAX
Bad Credit Rate % =
DIVIDE ( [Bad Credit Applicants], [Applicants] )
```
Format as percentage with 2 decimals. Expected total: **30.00%**.

```DAX
Total Credit Amount DM = SUM ( credit_applicants[credit_amount_dm] )
```
Expected total: **3,271,258**.

```DAX
Avg Credit Amount DM = AVERAGE ( credit_applicants[credit_amount_dm] )
```
Expected total: **3,271.3**.

```DAX
Median Credit Amount DM = MEDIAN ( credit_applicants[credit_amount_dm] )
```
Expected total: **2,319.5**.

```DAX
Avg Duration Months = AVERAGE ( credit_applicants[duration_months] )
```
Expected total: **20.9**.

```DAX
Bad Credit Amount DM =
CALCULATE (
    [Total Credit Amount DM],
    credit_applicants[bad_credit] = 1
)
```
Expected total: **1,181,438**.

```DAX
Bad Credit Share of Amount % =
DIVIDE ( [Bad Credit Amount DM], [Total Credit Amount DM] )
```
Format as percentage. Expected total: **36.12%**.

## Risk-tier measures

```DAX
Avg Predicted Bad Credit Probability =
AVERAGE ( credit_applicants[predicted_bad_credit_probability_oof] )
```

```DAX
High Risk Applicants =
CALCULATE (
    [Applicants],
    credit_applicants[risk_tier] = "High risk (p > 0.40)"
)
```
Expected: **322**.

```DAX
High Risk Share % = DIVIDE ( [High Risk Applicants], [Applicants] )
```
Expected: **32.20%**.

Use `[Bad Credit Rate %]` with `risk_tier` on the axis of a column chart
to reproduce the tier validation: Low **11.33%**, Medium **32.88%**,
High **54.66%**. Sort `risk_tier` in that order (see build guide).

## Segment helpers

```DAX
Applicants Share % =
DIVIDE (
    [Applicants],
    CALCULATE ( [Applicants], ALL ( credit_applicants ) )
)
```
Use in segment tables next to `[Bad Credit Rate %]` so small groups
(e.g. retraining purpose, n=9) are never read without their size.

```DAX
Long and Large Loans =
CALCULATE (
    [Applicants],
    credit_applicants[duration_months] > 24,
    credit_applicants[credit_amount_dm] > 5000
)
```
Expected: **124** applicants (SQL Q9 in `sql/queries.sql`).

```DAX
Long and Large Bad Credit Rate % =
DIVIDE (
    CALCULATE (
        [Bad Credit Applicants],
        credit_applicants[duration_months] > 24,
        credit_applicants[credit_amount_dm] > 5000
    ),
    [Long and Large Loans]
)
```
Expected: **45.97%**.

## Notes

- Do **not** create visuals that slice approval-style decisions by
  `personal_status_sex` or `foreign_worker`. Those fields are in the file
  only for transparency; the model excludes them on fairness grounds
  (see README Limitations).
- `bad_credit` is a good/bad credit-risk label, not a recorded default
  with loss amount — label visuals "Bad-credit rate", not "Default rate",
  or add the README's target note as a subtitle.
