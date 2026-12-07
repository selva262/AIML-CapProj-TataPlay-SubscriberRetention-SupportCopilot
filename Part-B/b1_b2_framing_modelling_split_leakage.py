"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

b1_b2_framing_modelling_split_leakage.py  --  Part-B, Task-1 & Task-2
====================================================================
Purpose : (1) Report the Class Balance for the Framing Table,
          (2) Build the Modelling Table and Report the recency_days gap,
          (3) Make the 60/20/20 split and Report its Sizes,
          (4) Prove the damage caused by Leaky Columns.
Reads   : data/clean/*.csv (through features.py)
Writes  : Nothing(Prints the Results to the Terminal, Manually Copy-Paste the Output to README.md)
Run     : python b1_b2_framing_modelling_split_leakage.py
"""


import os
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft       # Import the shared features.py(file) module from the project root, which contains functions and constants for Feature engineering and Data processing.


# ==============================================================
# 1. PART-B, TASK-1: FRAMING NUMBERS - CLASS BALANCE REPORT
# ==============================================================
def report_class_balance(df):
    """Print how many Subscribers Churned (the Class Balance)."""

    # Calculate the Number of Churned Subscribers and the Total number of Subscribers
    n, churned = len(df), int(df[ft.TARGET].sum())
    print(f"\nClass Balance: {churned} of {n}, Churned-({churned / n * 100:.2f}%)")


# =============================================
# 2. PART-B, TASK-2: DATA-SET SPLIT 
# =============================================
def report_split(train_df, val_df, test_df):
    """Print the Size and Number of Churners in each of the Three sets."""

    # Calculate the Size and Number of Churners in each Set
    for name, part in [("Train-Set", train_df), ("Validation-Set", val_df), ("Test-Set", test_df)]:
        print(f"{name:<15}: {len(part)} Rows, {int(part[ft.TARGET].sum())} Churners")
    # This is a loop over Three Groups. Each round, name is the label and part is the table. 
    # It prints how many Rows and how many Churners are in each.
    # {name:<15} means "Write the Name and pad it with Spaces to 15 Characters, Left-aligned"


# ================================================================
# 3. PART-B, TASK-2: BUILD MODEL PIPELINE, FITTING AND SCORING
# ================================================================
def fit_and_score(train_df, val_df, numeric, categorical):
    """Train a Random Forest on Train Rows, Score it on Validation Rows.

    Args:
        train_df, val_df: The Train and Validation DataFrames.
        numeric, categorical: The Feature Column Lists to use.

    Returns:
        (Accuracy, Churn-Class F1) on the Validation Set.
    """

    # Build a Model Pipeline with the Specified Features and Fit it to the Train Set
    cols = numeric + categorical
    model = ft.make_model_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=ft.RANDOM_STATE),
        numeric, categorical)
    model.fit(train_df[cols], train_df[ft.TARGET])
    pred = model.predict(val_df[cols])
    return (accuracy_score(val_df[ft.TARGET], pred),
            f1_score(val_df[ft.TARGET], pred, pos_label=1))


# ================================================================
# 4. PART-B, TASK-2: LEAKAGE EXPERIMENT
# ================================================================
def leakage_experiment(train_df, val_df):
    """Compare a model WITH the two leaky columns against one WITHOUT them.

    closure_request_logged is treated as Categorical and
    next_cycle_recharge_inr as Numeric. Its blanks are left blank and
    handled by the same median imputer inside the pipeline (filling them
    with 0 would turn the column into a perfect copy of the Label).
    """

    ### Fit and Score the Two Models (WITHOUT and WITH the Leaky Columns) ###

    # Without the Leaky Columns, we use the Original numeric and Categorical lists.
    clean_acc, clean_f1 = fit_and_score(
        train_df, val_df, ft.NUMERIC_FEATURES, ft.CATEGORICAL_FEATURES)

    # With the Leaky Columns, we add next_cycle_recharge_inr to the Numeric List and
    # closure_request_logged to the Categorical List.

    leaky_acc, leaky_f1 = fit_and_score(
        train_df, val_df,
        ft.NUMERIC_FEATURES + ["next_cycle_recharge_inr"],
        ft.CATEGORICAL_FEATURES + ["closure_request_logged"])

    print("\nLeakage Experiment (Validation Set, Random Forest 100 trees):")
    print(f"  WITHOUT Leaky Columns: Accuracy - {clean_acc:.3f}, Churn_F1 - {clean_f1:.3f}")
    print(f"  WITH Leaky Columns   : Accuracy - {leaky_acc:.3f}, Churn_F1 - {leaky_f1:.3f}")


# =====================================================================
# 5. MAIN
# =====================================================================
def main():
    """Run Task-1 and Task-2 of Part-B."""

    print(f"===== PART-B - TASKS-(1 & 2) : CLASS BALANCE, FEATURES BUILDING, DATA-SET SPLIT & LEAKAGE EXPERIMENT - REPORTS =====")

    # --- (a). Load the Modelling Table, Report Class Balance, and Report recency_days Gap ---
    print(f"\n\n===== Task-1 : MODELLING TABLE & CLASS BALANCE - REPORT =====")
    df = ft.load_modelling_table()
    
    report_class_balance(df)


    print("\n\n===== TASK-2 : FEATURES BUILDING, DATA-SET SPLIT, LEAKAGE EXPERIMENT - REPORTS =====")

    # --- (b). Report recency_days Gap ---
    print("\n===== Task-2.(a) : FEATURES BUILDING - REPORT =====")
    print("\n1. 'recency_days' Missing for:", int(df["recency_days"].isna().sum()), "subscribers")
    print("2. 'n_success_6m' Total:", int(df["n_success_6m"].sum()),
          "\n3. 'n_failed_6m' Total:", int(df["n_failed_6m"].sum()))

    # --- (c). Split Data-Set in the ratio 60/20/20 and Report its Sizes ---
    print("\n===== Task-2.(b) : DATA-SET SPLIT INTO TRAIN / VALIDATION / TEST (60/20/20) - REPORT =====")
    train_df, val_df, test_df = ft.make_splits(df)
    print()
    report_split(train_df, val_df, test_df)

    # --- (d). Run the Leakage Experiment and Report the Results ---
    print("\n===== Task-2.(c) : LEAKAGE EXPERIMENT(WITH vs WITHOUT LEAKY COLUMNS) - REPORT =====")
    leakage_experiment(train_df, val_df)


if __name__ == "__main__":
    main()