"""
Load the cleaned credit data into SQLite, run every query in queries.sql,
and cross-check the SQL headline numbers against outputs/kpi_summary.json.

Run AFTER analysis.py:
    python sql/load_and_check.py

Uses only the Python standard library (sqlite3, csv, json) - no extra installs.
Creates outputs/credit_risk.db (safe to delete; it is regenerated each run).
"""

import csv
import json
import sqlite3
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CSV_FILE = BASE / "outputs" / "cleaned_credit_data_with_risk_tier.csv"
KPI_FILE = BASE / "outputs" / "kpi_summary.json"
QUERIES_FILE = BASE / "sql" / "queries.sql"
DB_FILE = BASE / "outputs" / "credit_risk.db"

if not CSV_FILE.exists() or not KPI_FILE.exists():
    sys.exit("Missing outputs. Run `python analysis.py` first, then this script.")

with open(CSV_FILE, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
columns = list(rows[0].keys())

# Infer a simple SQLite type per column from the first non-empty value.
def column_type(col):
    for row in rows:
        value = row[col]
        if value == "":
            continue
        try:
            int(value)
            return "INTEGER"
        except ValueError:
            pass
        try:
            float(value)
            return "REAL"
        except ValueError:
            return "TEXT"
    return "TEXT"

types = {col: column_type(col) for col in columns}

if DB_FILE.exists():
    DB_FILE.unlink()
con = sqlite3.connect(DB_FILE)
col_defs = ", ".join(f'"{c}" {types[c]}' for c in columns)
con.execute(f"CREATE TABLE credit_applicants ({col_defs})")
placeholders = ", ".join("?" for _ in columns)
con.executemany(
    f"INSERT INTO credit_applicants VALUES ({placeholders})",
    [[row[c] if row[c] != "" else None for c in columns] for row in rows],
)
con.commit()

# Run each SELECT in queries.sql (split on ';', keep comment header with query).
sql_text = QUERIES_FILE.read_text(encoding="utf-8")
statements = [s.strip() for s in sql_text.split(";") if "SELECT" in s.upper()]
print(f"Loaded {len(rows)} rows into {DB_FILE.name} (table: credit_applicants)")
print(f"Running {len(statements)} queries from sql/queries.sql\n")

headline = None
for i, statement in enumerate(statements, start=1):
    # Title = last comment line before the SELECT, if present.
    title = ""
    for line in statement.splitlines():
        if line.strip().startswith("-- Q"):
            title = line.strip().lstrip("- ").strip()
    cur = con.execute(statement)
    headers = [d[0] for d in cur.description]
    result = cur.fetchall()
    if i == 1:
        headline = dict(zip(headers, result[0]))
    print(f"--- {title or f'Query {i}'}")
    print(" | ".join(headers))
    for r in result:
        print(" | ".join(str(v) for v in r))
    print()

# Cross-check SQL headline vs the Python KPI summary.
kpi = json.loads(KPI_FILE.read_text(encoding="utf-8"))["portfolio"]
checks = [
    ("applicants", headline["applicants"], kpi["applicants"]),
    ("bad_credit", headline["bad_credit"], kpi["bad_credit"]),
    ("bad_credit_rate_pct", headline["bad_credit_rate_pct"], kpi["bad_credit_rate_pct"]),
    ("avg_credit_amount_dm", headline["avg_credit_amount_dm"], kpi["avg_credit_amount_dm"]),
]
failed = False
for name, sql_value, kpi_value in checks:
    ok = abs(float(sql_value) - float(kpi_value)) < 0.05
    failed = failed or not ok
    print(f"CHECK {name}: SQL={sql_value}  kpi_summary.json={kpi_value}  "
          f"{'OK' if ok else 'MISMATCH'}")

con.close()
if failed:
    sys.exit("SQL vs KPI check FAILED")
print("\nAll SQL checks passed: SQL headline matches outputs/kpi_summary.json")
