-- Bank Loan Default & Credit Risk Analytics - SQLite queries
-- Table: credit_applicants
-- Loaded by sql/load_and_check.py from outputs/cleaned_credit_data_with_risk_tier.csv
-- (run `python analysis.py` first). bad_credit = 1 means bad credit risk.
-- Amounts are in Deutsche Mark (DM), as in the original UCI dataset.

-- Q1. Portfolio headline: applicants, bad-credit count and rate
SELECT
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    COUNT(*) - SUM(bad_credit)                 AS good_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct,
    ROUND(AVG(credit_amount_dm), 1)            AS avg_credit_amount_dm,
    ROUND(AVG(duration_months), 1)             AS avg_duration_months
FROM credit_applicants;

-- Q2. Bad-credit rate by checking account status (strongest simple signal)
SELECT
    checking_account_status                    AS segment,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct,
    ROUND(AVG(credit_amount_dm), 1)            AS avg_credit_amount_dm
FROM credit_applicants
GROUP BY checking_account_status
ORDER BY bad_credit_rate_pct DESC;

-- Q3. Bad-credit rate by loan purpose (small groups: read n before the rate)
SELECT
    purpose                                    AS segment,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct
FROM credit_applicants
GROUP BY purpose
ORDER BY bad_credit_rate_pct DESC;

-- Q4. Bad-credit rate by duration band (CASE bucketing)
SELECT
    CASE
        WHEN duration_months <= 12 THEN '<=12 months'
        WHEN duration_months <= 24 THEN '13-24 months'
        WHEN duration_months <= 36 THEN '25-36 months'
        ELSE '37+ months'
    END                                        AS duration_band,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct,
    ROUND(AVG(credit_amount_dm), 1)            AS avg_credit_amount_dm
FROM credit_applicants
GROUP BY duration_band
ORDER BY MIN(duration_months);

-- Q5. Bad-credit rate by credit-amount band
SELECT
    credit_amount_band                         AS segment,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct,
    SUM(credit_amount_dm)                      AS total_credit_amount_dm
FROM credit_applicants
GROUP BY credit_amount_band
ORDER BY MIN(credit_amount_dm);

-- Q6. Bad-credit rate by age band (descriptive only - never a lending rule)
SELECT
    age_band                                   AS segment,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct
FROM credit_applicants
GROUP BY age_band
ORDER BY MIN(age_years);

-- Q7. Good vs bad credit: how loan size and duration differ
SELECT
    credit_outcome,
    COUNT(*)                                   AS applicants,
    ROUND(AVG(credit_amount_dm), 1)            AS avg_credit_amount_dm,
    ROUND(AVG(duration_months), 1)             AS avg_duration_months,
    ROUND(AVG(age_years), 1)                   AS avg_age_years,
    SUM(credit_amount_dm)                      AS total_credit_amount_dm
FROM credit_applicants
GROUP BY credit_outcome
ORDER BY credit_outcome;

-- Q8. Model risk tiers: observed bad-credit rate per tier (out-of-fold)
SELECT
    risk_tier,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS observed_bad_credit_rate_pct,
    ROUND(AVG(predicted_bad_credit_probability_oof), 4) AS avg_predicted_probability,
    SUM(credit_amount_dm)                      AS total_credit_amount_dm
FROM credit_applicants
GROUP BY risk_tier
ORDER BY avg_predicted_probability;

-- Q9. Highest-exposure segment check: long duration AND large amount
SELECT
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct,
    SUM(credit_amount_dm)                      AS total_credit_amount_dm
FROM credit_applicants
WHERE duration_months > 24
  AND credit_amount_dm > 5000;

-- Q10. Savings buffer vs bad-credit rate
SELECT
    savings_account_bonds                      AS segment,
    COUNT(*)                                   AS applicants,
    SUM(bad_credit)                            AS bad_credit,
    ROUND(100.0 * AVG(bad_credit), 2)          AS bad_credit_rate_pct
FROM credit_applicants
GROUP BY savings_account_bonds
ORDER BY bad_credit_rate_pct DESC;
