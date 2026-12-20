# Run on Windows (no Docker)

You need Python 3.10 or newer installed from https://www.python.org/downloads/
(tick "Add python.exe to PATH" during install). Everything else is local.

## 1. Unzip and open a terminal in the folder

1. Unzip `bank-loan-default-analytics.zip`.
2. **If you already have an older `bank-loan-default-analytics` folder,
   delete that old folder first** (or rename it), then unzip fresh — this
   avoids mixing old outputs with new code. Keep your own notes elsewhere
   before deleting.
3. Open the unzipped `bank-loan-default-analytics` folder in File Explorer,
   click the address bar, type `cmd`, and press Enter. A Command Prompt
   opens already inside the project folder.

## 2. Create the virtual environment and install packages

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

You should see `(venv)` at the start of the prompt after activation.
`pip install` downloads pandas, numpy, matplotlib and scikit-learn —
this needs internet once, and can take a few minutes.

## 3. Run the analysis

```bat
python analysis.py
```

Expected headline output (exact values):

```text
Applicants: 1000 | Good credit: 700 | Bad credit: 300 (30.00% bad-credit rate)
Logistic regression test ROC-AUC: 0.8033
@0.50            : accuracy=0.7800 precision=0.6600 recall=0.5500 FN=27 FP=17 cost=152
@0.15 (cost-based): accuracy=0.5650 precision=0.3969 recall=0.8667 FN=8 FP=79 cost=119
```

This regenerates all CSVs and `kpi_summary.json` in `outputs\` and all
5 charts in `images\`.

## 4. Run the SQL loader and check

```bat
python sql\load_and_check.py
```

This builds `outputs\credit_risk.db` (SQLite, standard library only),
runs the 10 queries in `sql\queries.sql`, and ends with:

```text
All SQL checks passed: SQL headline matches outputs/kpi_summary.json
```

## 5. Verify

```bat
dir outputs
dir images
type outputs\kpi_summary.json
```

- `outputs\` should contain the segment CSVs, `model_metrics.csv`,
  `model_coefficients.csv`, `risk_tiers.csv` and `kpi_summary.json`.
- `images\` should contain 5 PNG charts.
- The numbers in `kpi_summary.json` should match the README
  (30.00% bad-credit rate, ROC-AUC 0.8033).

## Troubleshooting

- **`python` is not recognised** — reinstall Python from python.org and
  tick "Add python.exe to PATH", then open a new Command Prompt.
- **`venv\Scripts\activate` does nothing / errors in PowerShell** — use
  Command Prompt (`cmd`) as in step 1, or in PowerShell run
  `venv\Scripts\Activate.ps1`. If PowerShell blocks it, run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or just
  stay with `cmd`.
- **`ModuleNotFoundError: sklearn`** — the venv is not active. Run
  `venv\Scripts\activate` again (check for `(venv)` in the prompt), then
  `pip install -r requirements.txt`.
- **Numbers differ slightly** — check you are in the fresh unzipped folder
  (delete the old folder, step 1) and that `data\german_credit_raw.csv`
  is the file from the zip. The script is deterministic (seed 42).
- **Delete generated files** — safe to delete `outputs\credit_risk.db`
  and the `venv` folder anytime; both regenerate with the commands above.
