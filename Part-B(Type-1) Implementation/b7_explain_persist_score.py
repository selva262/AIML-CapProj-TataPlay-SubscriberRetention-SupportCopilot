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

import json

import joblib
import numpy as np
import pandas as pd

import features as ft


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

    _, _, test_df = ft.make_splits(ft.load_modelling_table())
    X_test = test_df[ft.FEATURES]
    models = joblib.load("outputs/tuned_models.joblib")
    selection = json.load(open("outputs/selection.json"))
    selected = selection["selected_model"]


    # ---- (a) Explanations
    print("Top 5 Random-Forest Feature Importances:")
    print(top_forest_features(models["random_forest"]).to_string())

    coefs = logistic_coefficients(models["logistic_regression"])
    print("\n\nLogistic-Regression Coefficients(Selected Features):")
    for name in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"  {name:<28} {coefs[name]:+.2f}")


    # ---- (b) Persist and Prove an exact reload
    pipeline = models[selected]
    joblib.dump(pipeline, "outputs/churn_model.joblib")
    reloaded = joblib.load("outputs/churn_model.joblib")
    same_labels = np.array_equal(pipeline.predict(X_test), reloaded.predict(X_test))
    same_proba = np.array_equal(pipeline.predict_proba(X_test), reloaded.predict_proba(X_test))
    print(f"\n***Summary-1: Saved the results to outputs/churn_model.joblib. Selected-Model is: {selected}")
    print(f"\n***Summary-2: Reloaded Model reproduces the Original Test Predictions exactly?: {same_labels and same_proba}")
    assert same_labels and same_proba


    # ---- (c) Test Scores for Part-C
    scores = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].to_numpy(),
        "churn_probability": reloaded.predict_proba(X_test)[:, 1],
        "churned": test_df[ft.TARGET].to_numpy(),
    })
    scores.to_csv("outputs/test_scores.csv", index=False)
    print(f"\n***Summary-3: Saved the results to outputs/test_scores.csv. Saved Results are: Rows-{scores.shape[0]}, Columns-{list(scores.columns)}")


if __name__ == "__main__":
    main()