# Power BI Dashboard Build Guide — Bank Loan Default & Credit Risk

No `.pbix` file is included in this project on purpose: a real Power BI
file must be built in Power BI Desktop. This guide builds it in about
20 minutes from the project's own outputs, so every dashboard number
matches `README.md` and `outputs/kpi_summary.json`.

## Before you start

1. Run the project first (see `../RUN_ON_WINDOWS.md`):
   `python analysis.py` — this creates
   `outputs/cleaned_credit_data_with_risk_tier.csv`.
2. Install Power BI Desktop (free from the Microsoft Store or
   https://powerbi.microsoft.com/desktop/).

## Step 1 — Import the data

1. Open Power BI Desktop → **Get data → Text/CSV**.
2. Choose `outputs/cleaned_credit_data_with_risk_tier.csv` → **Load**.
3. In the Fields pane, rename the table to `credit_applicants`
   (right-click the table → Rename). The DAX in `DAX_MEASURES.md`
   assumes this exact name.
4. Check types in **Data view**: `bad_credit`, `duration_months`,
   `credit_amount_dm`, `age_years` should be whole numbers;
   `predicted_bad_credit_probability_oof` a decimal number. Fix via
   **Column tools → Data type** if needed.

## Step 2 — Add the DAX measures

Open `DAX_MEASURES.md` and add each measure with
**Modeling → New measure**, pasting one at a time. Format
`Bad Credit Rate %`, `Bad Credit Share of Amount %`, `High Risk Share %`
and `Long and Large Bad Credit Rate %` as percentages (2 decimals).

Sanity check with a card visual each: Applicants **1,000**,
Bad Credit Rate % **30.00%**, Total Credit Amount DM **3,271,258**.

## Step 3 — Page 1: Portfolio overview

- **KPI cards (top row):** Applicants, Bad Credit Rate %,
  Avg Credit Amount DM, Avg Duration Months, Bad Credit Share of Amount %.
- **Column chart:** axis `checking_account_status`, values
  `Bad Credit Rate %`; add `Applicants` as a tooltip. Title:
  "Bad-credit rate by checking account status". Expected: <0 DM **49.27%**,
  no checking account **11.68%**.
- **Column chart:** axis `duration_band`, values `Bad Credit Rate %`.
  Sort the axis in band order (≤12, 13–24, 25–36, 37+ months) using
  **Sort by column** or manual sort. Expected peak: 37+ months **51.72%**.
- **Bar chart:** axis `purpose`, values `Bad Credit Rate %`, sorted
  descending, with `Applicants` tooltip so small groups (retraining n=9)
  are visible. Expected top: education **44.00%**.
- **Slicers:** `purpose`, `duration_band`, `risk_tier`.

## Step 4 — Page 2: Risk tiers and exposure

- **Column chart:** axis `risk_tier`, values `Bad Credit Rate %`.
  Sort tiers Low → Medium → High (add a sort column if needed:
  Modeling → New column with a SWITCH on `risk_tier`, then
  **Sort by column**). Expected: **11.33% / 32.88% / 54.66%**.
- **Table:** `risk_tier`, Applicants, Bad Credit Rate %,
  Total Credit Amount DM, Avg Credit Amount DM.
  Expected high tier: 322 applicants, 1,358,147 DM.
- **Cards:** High Risk Applicants (**322**), Long and Large Loans
  (**124**), Long and Large Bad Credit Rate % (**45.97%**).
- **Scatter or bar:** `credit_amount_band` vs `Bad Credit Rate %`
  (expected >10,000 DM **60.00%**, n=40 — keep the n tooltip on).

## Step 5 — Finish honestly

- Add a text box on each page: "Source: UCI Statlog (German Credit
  Data), Hofmann 1994, CC BY 4.0. Bad credit = good/bad credit-risk
  label, not a recorded default loss. Amounts in DM."
- Do not add slicers or decision visuals for `personal_status_sex` or
  `foreign_worker` — the model excludes them on fairness grounds
  (README → Limitations).
- **File → Save as** `bank-loan-default-analytics.pbix` in the project
  folder. That saved file is your real Power BI deliverable; it is
  listed in `.gitignore` only if you choose not to commit binaries.

## Troubleshooting

- **Measure errors with red underlines** — the table is probably not
  named `credit_applicants`, or a column name differs. Compare with the
  header row of `cleaned_credit_data_with_risk_tier.csv`.
- **Bad Credit Rate % shows 0.30** — format the measure as percentage.
- **Tier chart order is alphabetical** — use the sort-column step above.
- **Numbers do not match the README** — re-run `python analysis.py`,
  then in Power BI use **Home → Refresh** so the CSV is re-read.
