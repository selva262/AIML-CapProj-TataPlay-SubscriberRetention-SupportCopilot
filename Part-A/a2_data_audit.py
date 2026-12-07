"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

a2_data_audit.py  --  Part-A, Step-1: Audit the Raw CSVs(Tables)
=====================================================
Purpose : First-look health check of the two raw input files i.e, Measure the "mess" in the raw exports BEFORE cleaning anything.
Reads: data/raw/subscribers.csv, data/raw/recharges.csv
What this Script Reports:
    1. Basic profile of each file (shape, column data types, missing values)
    2. Specific quality checks on subscribers (duplicates, bad ages, messy text)
    3. Specific quality checks on recharges (bad amounts, messy status, orphan rows)
Writes: Nothing(Prints the Audit Results to the Terminal, Manually Copy-Paste the Output to README.md)
Note: This script only READS and REPORTS. It does not modify or fix any data.
Run     : python a2_data_audit.py
"""


import io
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd


# =============================================================================
# 1. BASIC CONFIGURATION
# =============================================================================
SUBS_PATH = "data/raw/subscribers.csv"
RECH_PATH = "data/raw/recharges.csv"
README_PATH = "README.md"


# =============================================================================
# 2. GENERIC AUDIT (For both Subscribers and Recharges)
# =============================================================================
def audit_table(name, df):
    """Print shape, data types and the missing-value count/percent of every column.

    Args:
        name: a label for the table, used in the printed heading.
        df:   the pandas DataFrame to audit.
    """

    print(f"\n{name} :")

    # Size of the Table: (Number of Rows, Number of Columns)
    print("\n1. Shape:", df.shape)

    # Data type of each Column (int, float, text, etc.)
    print("\n2. Data Types(dtypes):\n", df.dtypes)

    # Missing Values: Count and Percentage per Column
    missing = pd.DataFrame({
        "Missing": df.isna().sum(),                    # count of blanks per column
        "Percent(%)": (df.isna().mean() * 100).round(2),      # percentage of blanks per column
    })
    print("\n3. Missing Values:\n", missing)



# =============================================================================
# 3. SUBSCRIBERS CSV: DETAILED QUALITY CHECKS
# =============================================================================
def subscriber_figures(subs):
    """Print the specific data-quality figures for the Subscribers Table.

    Args:
        subs: the raw subscribers DataFrame.
    """

    print("\nSubscribers CSV Figures :")

    # --- Volume and Duplicates ---
    print("1. Total Rows:", len(subs))                                         
    print("2. Exact Duplicate Rows:", subs.duplicated().sum())
    print("3. Distinct 'subscriber_id':", subs["subscriber_id"].nunique())

    # --- Age Checks ---
    print("4. Blank 'age':", subs["age"].isna().sum())                        
    print("5. Age outside '10Y-100Y':", ((subs["age"] < 10) | (subs["age"] > 100)).sum())
    
    # --- Other Missing Values ---
    print("6. Blank 'payment_mode':", subs["payment_mode"].isna().sum())

    # --- Inconsistent Text Spellings ---
    print("7. Distinct Raw City Spellings:", subs["city"].nunique())
    print("8. Distinct Raw 'auto_renew' Spellings:", subs["auto_renew"].nunique())

    # --- Missing Target-related Value ---
    print("9. Blank 'next_cycle_recharge_inr':", subs["next_cycle_recharge_inr"].isna().sum())   


# =============================================================================
# 4 RECHARGES: DETAILED QUALITY CHECKS
# =============================================================================
def recharge_figures(rech, subs):
    """Print the specific data-quality figures for the recharges table.

    Args:
        rech: the raw recharges DataFrame.
        subs: the raw subscribers DataFrame (used to detect orphan rows).
    """

    print("\nRecharges CSV Figures :")

    # --- Volume and Duplicates ---
    print("1. Total Rows:", len(rech))                                       
    print("2. Exact Duplicate Rows:", rech.duplicated().sum())         
    print("3. Distinct 'recharge_id':", rech["recharge_id"].nunique())

    # --- Amount Column: Find Values that are not proper numbers ---
    amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    print("4. 'amount_inr' not Plain Numbers:", amount_num.isna().sum())

    # --- Inconsistent Text Spellings ---
    print("5. Distinct Raw Status Spellings:", rech["status"].nunique())

    # --- Orphan Check (Referential Integrity) ---
    orphans = ~rech["subscriber_id"].isin(subs["subscriber_id"])
    print("6. Orphan 'subscriber_id' Rows:", orphans.sum())


# =============================================================================
# 5. MAIN
# =============================================================================
def main():
    """Load the raw files, and print the full audit report, and save the printed reports manually to the README.md."""

    print(f"===== PART-A - TASK-2 : RAW DATA AUDIT - REPORTS =====")

    subs = pd.read_csv(SUBS_PATH)
    rech = pd.read_csv(RECH_PATH)

    # --- (a). Generic Audit for Both Tables ---
    print(f"\n\n===== Task-2.(a) : GENERIC AUDIT FOR SUBSCRIBERS CSV - REPORT =====")
    audit_table("Subscribers CSV Audit", subs)
    print(f"\n\n===== Task-2.(b) : GENERIC AUDIT FOR RECHARGES CSV - REPORT =====")
    audit_table("Recharges CSV Audit", rech)

    # --- (b). Specific Quality Checks for Each Table ---
    print(f"\n\n===== Task-2.(c) : SPECIFIC QUALITY CHECKS FOR SUBSCRIBERS CSV - REPORT =====")
    subscriber_figures(subs)
    print(f"\n\n===== Task-2.(d) : SPECIFIC QUALITY CHECKS FOR RECHARGES CSV - REPORT =====")
    recharge_figures(rech, subs)


if __name__ == "__main__":
    main()