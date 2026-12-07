"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

b6_threshold_select_evaluate_test_set.py  --  Part-B, Task-6: Cost-based Threshold, then ONE Test evaluation
========================================================================================
Purpose : 1. For each Tuned Model, try Thresholds 0.10..0.90 on the VALIDATION-Set
             and pick the cheapest one.
          2. Select one Model using VALIDATION cost.
          3. Only now Evaluate Both Models once on the TEST set and compare with
             the "No Action" and "Offer Everybody" policies.
Reads   : outputs/tuned_models.joblib (from b3_tune.py), data/clean/*.csv
Writes  : outputs/selection.json  (Selected Model name and Thresholds, used by b5)
Run     : python b6_threshold_select_evaluate_test_set.py
Cost    : 1,200 x (Missed Churners) + 300 x (Needless Offers)
"""

import os
import sys
from pathlib import Path

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft       # Import the shared features.py(file) module from the project root, which contains functions and constants for Feature engineering and Data processing.


COST_MISS = 1200      # A Churner we failed to flag (Lost Revenue)
COST_OFFER = 300      # An Offer made to someone who would have Stayed
THRESHOLDS = np.round(np.arange(0.10, 0.90 + 1e-9, 0.05), 2)


def total_cost(y_true, y_pred):
    """Return 1200 x False-Negatives + 300 x False-Positives.

    Args:
        y_true: Array of Actual Labels (1 = churned).
        y_pred: Array of Predicted Labels (1 = flagged).
    """
    missed = int(((y_true == 1) & (y_pred == 0)).sum())
    needless = int(((y_true == 0) & (y_pred == 1)).sum())
    return COST_MISS * missed + COST_OFFER * needless


def pick_threshold(y_val, proba_val):
    """Try every Threshold on the Validation-Set and Return(best_threshold, its_cost, table).

    On a tie the Lowest Threshold Wins (np.argmin returns the first minimum).

    Args:
        y_val: Validation Labels as a Numpy array.
        proba_val: Predicted Churn Probabilities for the Validation-Set rows.
    """

    costs = [total_cost(y_val, (proba_val >= t).astype(int)) for t in THRESHOLDS]
    table = pd.DataFrame({"threshold": THRESHOLDS, "validation_cost_inr": costs})
    best = int(np.argmin(costs))        # argmin returns the index of the first minimum, so ties go to the lowest threshold
    return float(THRESHOLDS[best]), costs[best], table


def evaluate_on_test(model, threshold, X_test, y_test):
    """Apply a model with its chosen threshold to the test set and return a result dict.

    Args:
        model: a fitted pipeline.
        threshold: the alert threshold chosen on validation.
        X_test, y_test: test features and labels (y_test as numpy array).
    """
    
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": round(precision_score(y_test, pred, zero_division=0), 3),
            "recall": round(recall_score(y_test, pred), 3),
            "F1": round(f1_score(y_test, pred), 3),
            "cost_inr": total_cost(y_test, pred)}


def main():
    """Run Task 6 in the strict order: validation first, test last."""

    print(f"===== PART-B - TASK-6 : CHOOSING OF THRESHOLD BY COST & EVALUATION ON TEST-SET - REPORTS =====")

    # --- Setup: Load Data, Split, Load Tuned Models ---
    train_df, val_df, test_df = ft.make_splits(ft.load_modelling_table())
    X_val, y_val = val_df[ft.FEATURES], val_df[ft.TARGET].to_numpy()
    X_test, y_test = test_df[ft.FEATURES], test_df[ft.TARGET].to_numpy()
    models = joblib.load("outputs/tuned_models.joblib")


    # --- (a). Thresholds on VALIDATION-Set only ---
    print(f"\n===== Task-6.(a) : CHOOSE THRESHOLD By COST - REPORT =====\n")
    chosen, val_cost = {}, {}
    for name, model in models.items():
        proba_val = model.predict_proba(X_val)[:, 1]
        chosen[name], val_cost[name], table = pick_threshold(y_val, proba_val)
        print(f"\n===== {name}: Threshold(Churned Probability) vs Validation-Cost(INR) Curve =====\n")
        print(table.to_string(index=False))
        print(f"\nCheapest-Threshold: {chosen[name]} --> Validation-Cost(INR): {val_cost[name]:,}\n")

    # --- (b). Select the Model using VALIDATION Cost (not the test result) ---
    print(f"\n===== Task-6.(b) : SELECT MODEL USING THRESHOLD CHOSEN - REPORT =====\n")
    selected = min(val_cost, key=val_cost.get)
    print(f"SELECTED-MODEL(Based on Chosen Threshold and Lowest Validation-Cost): {selected}")


    # --- (c). The First and only look at the TEST-Set ---
    print(f"\n\n===== Task-6.(c) : CHOSEN THRESHOLD EVALUATION on TEST-SET - REPORT =====")
    no_action = COST_MISS * int(y_test.sum())
    offer_all = COST_OFFER * int((y_test == 0).sum())
    print(f"\nTest-Set Churners: {int(y_test.sum())}"
          f"\nNo-Action Cost(INR): {no_action:,}"
          f"\nOffer-Everybody Cost(INR): {offer_all:,}\n")
    results = {name: evaluate_on_test(model, chosen[name], X_test, y_test)
               for name, model in models.items()}
    print(pd.DataFrame(results).T.to_string())


    # --- (d). The Three Bars the Selected-Model must clear ---
    print("\n\n===== Task-6.(d) : MODEL SELECTION - FINAL EVALUATION =====")
    sel = results[selected]
    print(f"\nBars for the Selected-Model({selected}):")
    print(f"  Cost: ({sel['cost_inr']:,} <= {0.6 * no_action:,.0f}[60% of No-Action])? -",
          sel["cost_inr"] <= 0.6 * no_action)
    print(f"  Recall: ({sel['recall']} >= 0.55)? -", sel["recall"] >= 0.55)
    print(f"  F1: ({sel['F1']} >= 0.50)? -", sel["F1"] >= 0.50)


    # --- (e). Save the Selection and Thresholds for Part-C ---
    print("\n\n===== Task-6.(e) : Save the Output Results =====\n")
    with open("outputs/selection.json", "w") as f:
        json.dump({"selected_model": selected, "thresholds": chosen}, f, indent=2)
    print(f"Output-Save of this Task: Saved the results to 'outputs/selection.json'.")


if __name__ == "__main__":
    main()