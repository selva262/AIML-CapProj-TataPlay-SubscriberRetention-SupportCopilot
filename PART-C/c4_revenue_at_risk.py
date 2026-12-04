"""
c4_revenue_at_risk.py  --  Part-C, Task-4: Revenue at risk
===========================================================
Purpose : For the 480 Test Subscribers, Predict next-cycle Recharge with the
          best Ridge Pipeline (for EVERY Test Subscriber, including those who
          left), Multiply by the Churn Probability, and Write the 15 largest
          Revenue-at-Risk Subscribers.
Reads   : outputs/test_scores.csv (Part B), outputs/ridge_spend_model.joblib (c2),
          outputs/segments.csv (c1), data/clean/subscribers.csv
Writes  : outputs/retention_priority.csv
Run     : python PART-C/c4_revenue_at_risk.py
"""


import os
import sys
from pathlib import Path

import joblib
import pandas as pd


# --- make the project root importable and the working directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)



SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
                  "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
                  "support_calls_90d"]
TOP_N = 15


def build_priority_table():
    """Build the revenue-at-risk table for all 480 test subscribers.

    revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr

    Returns:
        DataFrame sorted from highest to lowest revenue at risk.
    """
    
    scores = pd.read_csv("outputs/test_scores.csv")          # subscriber_id, churn_probability, churned
    subs = pd.read_csv("data/clean/subscribers.csv")
    segments = pd.read_csv("outputs/segments.csv")[["subscriber_id", "segment_name"]]
    ridge = joblib.load("outputs/ridge_spend_model.joblib")

    table = (scores.merge(subs[["subscriber_id"] + SPEND_FEATURES], on="subscriber_id", how="left")
                   .merge(segments, on="subscriber_id", how="left"))
    assert len(table) == 480, "expected 480 test subscribers"

    table["predicted_next_recharge_inr"] = ridge.predict(table[SPEND_FEATURES]).round(2)
    table["revenue_at_risk_inr"] = (table["churn_probability"]
                                    * table["predicted_next_recharge_inr"]).round(2)
    return table.sort_values("revenue_at_risk_inr", ascending=False)


def main():
    """Write the top-15 list and print the numbers the README needs."""

    print(f"===== PART-C,TASK-4: REVENUE AT RISK - REPORTS =====")

    print("\n\n===== Task-4: COMPUTE 'REVENUE-AT-RISK' - REPORT =====")
    table = build_priority_table()
    print("\n *** Info: For all the 480 Test-Subscribers, Predicted next-cycle recharge with the best Ridge Pipeline and Computed 'Revenue-at-Risk(INR)' Successfully.")
    top = table.head(TOP_N)[["subscriber_id", "churn_probability",
                             "predicted_next_recharge_inr", "revenue_at_risk_inr",
                             "segment_name", "churned"]]
    print("\nTop-15 'Highest - Revenue-at-Risk' Subscribers List:")
    print(top.to_string(index=False))

    print("\n\n===== Task-4: SUM OF 'REVENUE AT RISK' & ACTUAL CHURNED - REPORT =====")
    print(f"\n*** Sum of 'Revenue at Risk' (Top-{TOP_N}): INR {top['revenue_at_risk_inr'].sum():,.2f}")
    print(f"*** Of these Top-{TOP_N} Subscribers, Actual Churned Subscibers are: {int(top['churned'].sum())}"
              f"  (Base Rate in the Test-Set is about 21%)")
    assert int(top["churned"].sum()) >= 12, "Bar not met: at least 12 of 15 must have churned"
    print("*** Assertion Status: Set-Bar Met - Atleast 12 of the 15 are Churned")
    
    print("\n\n===== Task-4 : Output of this Task =====")
    os.makedirs("outputs", exist_ok=True)
    top.to_csv("outputs/retention_priority.csv", index=False)
    print("\n***Output-Summary: Saved the Top-15 'Highest - Revenue-at-Risk' Subscribers List to 'outputs/retention_priority.csv'.")

    

if __name__ == "__main__":
    main()