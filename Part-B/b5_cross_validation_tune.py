"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

b5_cross_validation_tune.py  --  Part-B, Task-5: Tune with Cross-Validation
==============================================================================
Purpose : Tune a Logistic-Regression Pipeline and a Random-Forest Pipeline
          with GridSearchCV (5-fold Stratified CV, scoring = F1), using the
          TRAINING rows only.
Reads   : data/clean/*.csv (through features.py)
Writes  : outputs/tuned_models.joblib  (the two best pipelines, used by b4 and b5)
Run     : python b5_cross_validation_tune.py   (The Random-Forest Grid takes a minute or two)
Note    : Neither Validation nor Test Rows are used here.
"""


import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft       # Import the shared features.py(file) module from the project root, which contains functions and constants for Feature engineering and Data processing.


N_SPLITS = 5


# make_cv() is used to create the 5-fold Stratified Cross-Validation Splitter(Shuffled, Seed=42).
def make_cv():
    """Return the 5-fold Stratified Cross-Validation Splitter(Shuffled, Seed=42)."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=ft.RANDOM_STATE)


def run_grid(pipeline, param_grid, X_train, y_train):
    """Run GridSearchCV on the Training Rows and return the Fitted Search.

    Args:
        pipeline: The Preprocessing + model Pipeline.
        param_grid: Dict of Settings to try, e.g. {"model__C": [0.1, 1]}.
        X_train, y_train: Training Features and Target.

    n_jobs=-1 uses all CPU cores. If it gives a worker/permission error on
    your machine, change it to n_jobs=1 (same results, just slower).
    """

    search = GridSearchCV(pipeline, param_grid, scoring="f1",
                          cv=make_cv(), n_jobs=-1)
    return search.fit(X_train, y_train)


def report(name, search):
    """Print Grid size, Number of Fits, Best Parameters and the Best CV_F1(Mean and Std).

    Args:
        name: label for the printout.
        search: a fitted GridSearchCV.
    """

    n_combinations = len(search.cv_results_["params"])
    best_std = search.cv_results_["std_test_score"][search.best_index_]
    print(f"\n{name} Tuning:\n")
    print(f"Combinations: {n_combinations}")
    print(f"Model Fits: {n_combinations * N_SPLITS}")
    print(f"Best Parameters: {search.best_params_}")
    print(f"Best Mean CV_F1: {search.best_score_:.3f} \nStandard Deviation across Folds: {best_std:.3f}")


def main():
    """Tune Both Models on the Training Rows and Save the best Pipelines."""

    print(f"===== PART-B - TASK-5 : CROSS-VALIDATION & HYPERPARAMETER TUNING(USING GRIDSEARCH-CV[StratifiedKFold]) - REPORTS =====")

    # --- (a). Load the Training Rows Only (Validation and Test Rows Stay Untouched) ---
    train_df, _, _ = ft.make_splits(ft.load_modelling_table())    # Only Train is used
    X_train, y_train = train_df[ft.FEATURES], train_df[ft.TARGET]
    

    # --- (b). Tune Logistic Regression: C in {0.01, 0.1, 1, 10, 100} ---
    print(f"\n\n===== Task-5.(a) : LOGISTIC-REGRESSION TUNING - REPORT =====")
    lr_search = run_grid(
        ft.make_model_pipeline(LogisticRegression(max_iter=1000)),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        X_train, y_train)
    report("Logistic Regression", lr_search)
    per_c = pd.DataFrame({"C": lr_search.cv_results_["param_model__C"],
                          "mean_cv_f1": lr_search.cv_results_["mean_test_score"].round(3)})
    print(f"\nMean CV_F1 for every C :\n{per_c.to_string(index=False)}")

    # --- (c). Tune Random Forest: 3 x 5 x 3 = 45 combinations ---
    print(f"\n\n===== Task-5.(b) : RANDOM-FOREST TUNING - REPORT =====")
    rf_search = run_grid(
        ft.make_model_pipeline(RandomForestClassifier(random_state=ft.RANDOM_STATE)),
        {"model__n_estimators": [50, 100, 150],
         "model__max_depth": [3, 4, 5, 6, 8],
         "model__max_features": [3, 4, 5]},
        X_train, y_train)
    report("Random Forest", rf_search)

    # ---- (d). Save the Two Best(already Refitted on All Training rows) Pipelines ---
    print("\n\n===== Task-5.(c) : SAVE THE OUTPUT RESULTS TO FILE - REPORT =====\n")
    os.makedirs("outputs", exist_ok=True)
    joblib.dump({"logistic_regression": lr_search.best_estimator_,
                 "random_forest": rf_search.best_estimator_},
                "outputs/tuned_models.joblib")                     
    # joblib.dump() saves the two best pipelines to a file, which is used by b6 and b7.
    print("Output-Save of this Task: Saved the results to 'outputs/tuned_models.joblib'.")


if __name__ == "__main__":
    main()