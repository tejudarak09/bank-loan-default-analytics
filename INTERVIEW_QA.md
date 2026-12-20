# Interview Q&A — Bank Loan Default & Credit Risk Analytics

Short, speak-ready answers. Every number below comes from running
`analysis.py`; the full detail is in `README.md` and
`outputs/kpi_summary.json`.

**Q1. What is this project about?**
"I analysed 1,000 real bank loan applicants from the UCI German Credit
dataset to find who becomes a bad credit risk, built an explainable
logistic-regression score, and turned it into Low, Medium and High risk
tiers a credit team could use to prioritise reviews."

**Q2. Where did the data come from, and can you legally use it?**
"The UCI Machine Learning Repository, Statlog German Credit Data by Hans
Hofmann, 1994. It is CC BY 4.0, so I can use and share it with
attribution. I downloaded the raw CSV directly from UCI, no Kaggle or
login, and kept it unchanged in the data folder."

**Q3. What exactly is your target variable?**
"Class 1 is good credit, class 2 is bad credit — 700 good, 300 bad, so a
30% bad-credit rate. Honestly, it is a credit-risk classification, not a
recorded default event with a loss amount, so I call it bad-credit rate,
not a true default rate."

**Q4. What was your strongest finding?**
"Checking-account status. Applicants overdrawn below 0 DM had a 49.27%
bad-credit rate, versus 11.68% for no checking account. After that,
duration: loans over 36 months were 51.72% bad, versus 21.17% for loans
up to 12 months. Bigger and longer loans are riskier."

**Q5. Why logistic regression and not a fancier model?**
"Because a credit team must explain decisions. Logistic regression gives
coefficients I can defend — for example education purpose and low savings
raise the odds of bad credit, stable employment lowers them. With only
1,000 rows, a complex model would mostly overfit."

**Q6. How did you evaluate the model?**
"An 80/20 stratified split, 800 train and 200 test, seed 42 so it is
reproducible. On the test set the ROC-AUC is 0.8033. At the default 0.5
threshold, accuracy is 78%, precision 0.66 and recall 0.55 — it catches
33 of 60 bad borrowers and misses 27."

**Q7. What is a false negative here, and why does it cost more?**
"A false negative is a bad borrower my model flags as good, so the bank
lends and risks the principal. A false positive is a good applicant
flagged as bad — lost interest income, but no principal loss. UCI's cost
matrix weights a missed bad customer 5 times a false alarm, and I used
that in my threshold choice."

**Q8. How did you choose the 0.15 threshold?**
"I chose it on the training data only, using 5-fold out-of-fold
probabilities, picking the threshold that minimises 5 times false
negatives plus false positives. Then I applied it once to the test set:
recall rises to 0.8667, missed bad borrowers drop from 27 to 8, and the
cost total drops from 152 to 119. The trade-off is 79 good applicants
flagged, so in practice that threshold means manual review, not
automatic rejection."

**Q9. What are your risk tiers and do they actually separate risk?**
"From out-of-fold probabilities: Low risk is 459 applicants with an
observed 11.33% bad-credit rate, Medium is 219 at 32.88%, High is 322 at
54.66%. So the high tier is about five times riskier than the low tier —
good enough to prioritise review effort, not to auto-decline people."

**Q10. How did you handle fairness and demographic fields?**
"The data has personal status and sex, foreign worker, and age. I
excluded personal status/sex and foreign worker from the model features
completely, and I only report age descriptively — I never recommend
approving or denying anyone based on sex, marital status, residency or
age. In production I would add bias testing across groups and check
proxy fields like housing and job."

**Q11. Anything in the data that surprised you or that you distrust?**
"Yes — credit history. 'No credits taken or all paid duly' shows 62.5%
bad credit, while 'critical account' shows only 17.06%, which is
backwards. This classic dataset has known codebook errors, and UCI later
published a corrected South German Credit version. So I report the
pattern but recommend verifying the field definition before building any
rule on it. That data-quality check is part of the analysis."

**Q12. What are the limitations, and what would you do next?**
"It is 1,000 German applicants from 1994, amounts in Deutsche Mark, a 30%
bad rate that is not a modern portfolio rate, and no income or bureau
score — the strongest real predictors. Next I would validate on current
local data, add calibration and fairness monitoring, compare a gradient
boosting model for AUC while keeping logistic regression as the
explainable baseline, and set the threshold from the bank's real loss
and margin numbers."
