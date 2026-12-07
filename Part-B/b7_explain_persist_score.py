"""
b7_explain_persist_score.py  --  Part-B, Task-7: Explain, Persist and Score
=====================================================================
Purpose : (a) Report the Top-5 Random-Forest Feature importances and the
              Logistic-Regression Coefficient Signs
          (b) Save the Selected Pipeline with joblib and prove that the
              reloaded copy gives identical Test Predictions
          (c) Write outputs/test_scores.csv for the 480 Test Subscribers
Reads   : outputs/tuned_models.joblib, outputs/selection.json, data/clean/*.csv
Writes  : outputs/churn_model.joblib, outputs/test_scores.csv
Run     : python b7_explain_persist_score.py
"""

import os
import sys
from pathlib import Path

import json

import joblib
import numpy as np
import pandas as pd

# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft       # Import the shared features.py(file) module from the project root, which contains functions and constants for Feature engineering and Data processing.


def top_forest_features(rf_pipeline, n=5):
    """Return the n-most important features of a fitted random-forest pipeline.

    Feature Names come from the Preprocessor's get_feature_names_out(),
    so One-Hot Columns appear as e.g. "cat__plan_id_P03".

    Args:
        rf_pipeline: Fitted Pipeline whose last step is a RandomForestClassifier.
        n: How many Features to return.
    """

    names = rf_pipeline.named_steps["prep"].get_feature_names_out()
    importance = rf_pipeline.named_steps["model"].feature_importances_
    return (pd.Series(importance, index=names)
            .sort_values(ascending=False).head(n).round(3))


def logistic_coefficients(lr_pipeline):
    """Return every logistic-regression coefficient, sorted from most negative to most positive.

    Numeric inputs were standardised, so their coefficients are comparable in size.

    Args:
        lr_pipeline: fitted pipeline whose last step is a LogisticRegression.
    """

    names = lr_pipeline.named_steps["prep"].get_feature_names_out()
    coefs = lr_pipeline.named_steps["model"].coef_[0]
    return pd.Series(coefs, index=names).sort_values()


def main():
    """Run Task 7: explain, persist, reload-check and write test_scores.csv."""

    print(f"===== PART-B - TASK-7 : EXPLAIN, PERSIST AND SCORE - REPORTS =====")

    _, _, test_df = ft.make_splits(ft.load_modelling_table())
    X_test = test_df[ft.FEATURES]
    models = joblib.load("outputs/tuned_models.joblib")
    selection = json.load(open("outputs/selection.json"))
    selected = selection["selected_model"]

    # --- (a). Explanations ---
    print(f"\n===== Task-7.(a) : EXPLANATIONS - REPORT =====\n")
    print("Top 5 Random-Forest Feature-Importances:")
    print(top_forest_features(models["random_forest"]).to_string())

    coefs = logistic_coefficients(models["logistic_regression"])
    print("\nLogistic-Regression Coefficients(Selected-Features):")
    for name in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"{name:<28} {coefs[name]:+.2f}")


    # --- (b). Persist and Prove an Exact Reload ---
    print(f"\n\n===== Task-7.(b) : PERSIST AND RELOAD - REPORT =====")
    pipeline = models[selected]
    joblib.dump(pipeline, "outputs/churn_model.joblib")
    reloaded = joblib.load("outputs/churn_model.joblib")
    same_labels = np.array_equal(pipeline.predict(X_test), reloaded.predict(X_test))
    same_proba = np.array_equal(pipeline.predict_proba(X_test), reloaded.predict_proba(X_test))
    print(f"\n1. Output-Save of this Task: Saved the results to 'outputs/churn_model.joblib'. Selected-Model is :  '{selected}'.")
    print(f"\n2. Summary: (Reloaded Model reproduces the Original Test Predictions exactly) - ? : '{same_labels and same_proba}'")
    assert same_labels and same_proba


    # --- (c). Test Scores for Part-C ---
    print(f"\n\n===== Task-7.(c) : TEST SCORES - REPORT =====")
    scores = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].to_numpy(),
        "churn_probability": reloaded.predict_proba(X_test)[:, 1],
        "churned": test_df[ft.TARGET].to_numpy(),
    })
    print(f"\nTest-Scores are: Rows - {scores.shape[0]}, Columns - {list(scores.columns)}")

    # --- (d). Save the Test Scores for Part-C ---
    print("\n\n===== Task-7.(d) : Save the Output Results =====\n")
    scores.to_csv("outputs/test_scores.csv", index=False)
    print(f"Output-Save of this Task: Saved the results to 'outputs/test_scores.csv'.")


if __name__ == "__main__":
    main()