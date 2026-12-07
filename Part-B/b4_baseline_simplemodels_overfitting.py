"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

b4_baseline_simplemodels_overfitting.py  --  Part-B, Task-4: Baseline, Simple Models and Overfitting
============================================================================
Purpose : Report the Majority-Class Baseline, a Logistic Regression, an
          unrestricted Decision Tree and a default Random Forest on the
          VALIDATION set, then sweep the Decision Tree's max_depth 1..10.
Reads   : data/clean/*.csv (through features.py)
Writes  : Nothing(Prints the Results to the Terminal, Manually Copy-Paste the Output to README.md)
Run     : python b4_baseline_simplemodels_overfitting.py
Note    : The TEST set is not used anywhere in this script.
"""


import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft       # Import the shared features.py(file) module from the project root, which contains functions and constants for Feature engineering and Data processing.


# get_xy() is used to extract the Features and Target from a split DataFrame.
def get_xy(part):
    """Return (X, y) from a Split DataFrame: the 16 features and the target."""
    return part[ft.FEATURES], part[ft.TARGET]


# Majority-Class Baseline on the Validation-Set.
# majority_baseline() is used to report the "always predict stays" baseline on the Validation-Set.
def majority_baseline(X_train, y_train, X_val, y_val):
    """Report the "always predict stays" Baseline on the Validation set."""
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    pred = dummy.predict(X_val)
    print("\nMajority-Class Baseline (always 'stays'):")
    print(f"Accuracy - {accuracy_score(y_val, pred):.3f}", 
          f"\nChurn-Class F1 - {f1_score(y_val, pred, pos_label=1, zero_division=0):.3f}")


# Logistic Regression Model on the Validation-Set.
# logistic_regression_scores() is used to report the Performance of a Logistic Regression model on the Validation-Set.
def logistic_regression_scores(X_train, y_train, X_val, y_val):
    """Report Accuracy, Precision, Recall and F1 of a Logistic Regression Pipeline."""
    model = ft.make_model_pipeline(LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    print("\nLogisticRegression(max_iter=1000) Performance Scores on Validation-Set:")
    print(f"Accuracy - {accuracy_score(y_val, pred):.3f}", 
          f"\nChurn-Class F1 - {f1_score(y_val, pred, pos_label=1, zero_division=0):.3f}",
          f"\nPrecision - {precision_score(y_val, pred):.3f}",
          f"\nRecall - {recall_score(y_val, pred):.3f}")


# OverFitting Check: Unrestricted Decision Tree vs Default Random Forest
# overfitting_check() is used to compare the TRAIN Accuracy with the VALIDATION F1 for an Unrestricted Decision Tree and a Default Random Forest.
def overfitting_check(X_train, y_train, X_val, y_val):
    """Compare TRAIN Accuracy with VALIDATION F1 for an Unrestricted Tree and a Default RandomForest."""
    models = {
        "DecisionTree(Unrestricted)": DecisionTreeClassifier(random_state=ft.RANDOM_STATE),
        "RandomForest(100 trees)": RandomForestClassifier(
            n_estimators=100, random_state=ft.RANDOM_STATE),
    }
    print("\nTraining_Accuracy vs Validation_F1:")
    for name, estimator in models.items():
        pipe = ft.make_model_pipeline(estimator).fit(X_train, y_train)
        train_acc = accuracy_score(y_train, pipe.predict(X_train))
        val_f1 = f1_score(y_val, pipe.predict(X_val), pos_label=1)
        print(f"  {name:<28}--> Training_Accuracy - {train_acc:.3f}, Validation_F1 - {val_f1:.3f}")


# Decision Tree Depth Sweep: max_depth 1..10
def depth_sweep(X_train, y_train, X_val, y_val):
    """Sweep the Decision Tree's max_depth from 1 to 10 and print a table."""
    rows = []
    for depth in range(1, 11):
        pipe = ft.make_model_pipeline(
            DecisionTreeClassifier(max_depth=depth, random_state=ft.RANDOM_STATE))
        pipe.fit(X_train, y_train)
        rows.append({
            "max_depth": depth,
            "train_accuracy": round(accuracy_score(y_train, pipe.predict(X_train)), 3),
            "validation_F1": round(f1_score(y_val, pipe.predict(X_val), pos_label=1), 3),
        })
    print("\nDecision-Tree Depth-Sweep:")
    print(pd.DataFrame(rows).to_string(index=False))



def main():
    """Run Task-4: Build the Splits, then print every Table."""

    print(f"===== PART-B - TASK-4 : BASELINE, SIMPLE MODELS & OVERFITTING - REPORTS =====")

    train_df, val_df, _ = ft.make_splits(ft.load_modelling_table())   # Test-Set ignored
    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)

    # --- (a). Majority-Class Baseline ---
    print(f"\n\n===== Task-4.(a) : MAJORITY-CLASS BASELINE - REPORT =====")
    majority_baseline(X_train, y_train, X_val, y_val)

    # --- (b). Logistic Regression Performance on the Validation-Set ---
    print(f"\n\n===== Task-4.(b) : LOGISTIC REGRESSION PERFORMANCE - REPORT =====")
    logistic_regression_scores(X_train, y_train, X_val, y_val)

    # --- (c). Overfitting Check for Decision Tree and Random Forest based on Accuracy and Validation F1 Scores ---
    print(f"\n\n===== Task-4.(c) : OVERFITTING CHECK FOR DECISION_TREE, RANDOM-FOREST BASED ON 'ACCURACY & VALIDATION_F1' SCORES - REPORT =====")
    overfitting_check(X_train, y_train, X_val, y_val)

    # --- (d). Depth Sweep for Decision Tree: max_depth 1..10 ---
    print(f"\n\n===== Task-4.(d) : DECISION-TREE --> DEPTH-SWEEP - REPORT =====")
    depth_sweep(X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()