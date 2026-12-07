"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

c3_collinearity_spendmodel_ridge_lasso_stability.py  --  Part-C, Task-3: Collinearity, Ridge and Lasso
=======================================================================================================
Purpose : (a) Correlation Matrix and pairs above 0.9
          (b) Predict next_cycle_recharge_inr with LinearRegression, Ridge and Lasso
          (c) Report which Lasso coefficients are exactly Zero
          (d) Stability Experiment: LinearRegression vs Ridge coefficient spread
Reads   : data/clean/subscribers.csv
Writes  : outputs/ridge_spend_model.joblib  (Best Ridge Pipeline, used by c3)
Run     : python PART-C/c3_collinearity_spendmodel_ridge_lasso_stability.py
Note    : Only Subscribers with churned = 0 are used, because only they have a
          next-cycle Recharge amount.
"""


import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --- make the project root importable and the working directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)



# ======================================================================
# 1. BASIC CONFIGURATION
# =====================================================================
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
                  "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
                  "support_calls_90d"]
CORR_COLUMNS = ["hours_watched_per_week", "hd_hours_per_week",
                "sports_hours_per_week", "channels_watched"]
SPEND_TARGET = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
RANDOM_STATE = 42


def scaled_pipeline(estimator):
    """Return a Pipeline of StandardScaler followed by the given regressor.

    Steps are named "scale" and "model" so code can reach them by name.
    """

    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


# ======================================================================
# 2. TASK-3(a): COLLINEARITY
# ======================================================================
def correlation_report(df):
    """Print the correlation matrix and every pair with |correlation| above 0.9.

    Args:
        df: the subscribers table.
    """

    corr = df[CORR_COLUMNS].corr()
    print("\n1. Correlation Matrix:\n", corr.round(3).to_string())
    print("\n2. Pairs with |Correlation| > 0.9 are:")
    for i, a in enumerate(CORR_COLUMNS):
        for b in CORR_COLUMNS[i + 1:]:
            if abs(corr.loc[a, b]) > 0.9:
                print(f"   ({a}) <-> ({b}): {corr.loc[a, b]:.3f}")


# ======================================================================
# 3. TASK-3(b): THREE REGRESSION MODELS
# ======================================================================
def evaluate(model, X_test, y_test):
    """Return test R-squared, MAE and RMSE for a fitted model.

    Args:
        model: a fitted pipeline.
        X_test, y_test: the held-out test rows.
    """

    pred = model.predict(X_test)
    return {"test_R²": round(r2_score(y_test, pred), 4),
            "MAE": round(mean_absolute_error(y_test, pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2)}


def fit_three_models(X_train, y_train, X_test, y_test):
    """Fit LinearRegression, Ridge and Lasso, Report their Scores, return the fitted models.

    Ridge and Lasso choose alpha with GridSearchCV (cv=5, scoring="r²") on the
    training rows only.

    Returns:
        A dict {"LinearRegression": pipeline, "Ridge": pipeline, "Lasso": pipeline}.
    """

    linear = scaled_pipeline(LinearRegression()).fit(X_train, y_train)
    linear_cv = cross_val_score(scaled_pipeline(LinearRegression()),
                                X_train, y_train, cv=5, scoring="r2").mean()

    searches = {}
    for name, estimator in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        searches[name] = GridSearchCV(scaled_pipeline(estimator),
                                      {"model__alpha": ALPHAS},
                                      cv=5, scoring="r2").fit(X_train, y_train)

    models = {"LinearRegression": linear,
              "Ridge": searches["Ridge"].best_estimator_,
              "Lasso": searches["Lasso"].best_estimator_}
    rows = {"LinearRegression": {"best_alpha": "-", "cv_R²": round(linear_cv, 4)}}
    for name, search in searches.items():
        rows[name] = {"best_alpha": search.best_params_["model__alpha"],
                      "cv_R²": round(search.best_score_, 4)}
    for name, model in models.items():
        rows[name].update(evaluate(model, X_test, y_test))

    print("\n3. Spend Model Results (Test Rows are 20% of Non-Churners):")
    print(pd.DataFrame(rows).T.to_string())
    return models


# ======================================================================
# 4. TASK-3(c): FEATURES(COEFFICIENTS) REMOVAL BY LASSO 
# ======================================================================
def lasso_zero_report(models):
    """Print all coefficients (standardised features) and the ones Lasso set to exactly zero.

    Args:
        models: the dict returned by fit_three_models().
    """

    coefs = pd.DataFrame({name: m.named_steps["model"].coef_ for name, m in models.items()},
                         index=SPEND_FEATURES).round(3)
    print("\n1. Coefficients on Standardised Features:\n", coefs.to_string())
    lasso_coef = models["Lasso"].named_steps["model"].coef_
    zeros = [f for f, c in zip(SPEND_FEATURES, lasso_coef) if c == 0.0]
    print("\n2. Coefficients exactly Zero in Lasso are:", zeros)


# ======================================================================
# 4. TASK-3(d): STABILITY EXPERIMENT
# ======================================================================
def stability_experiment(X_train, y_train):
    """Compare how much the hours_watched_per_week coefficient moves across subsamples.

    Five random 80% subsamples of the training rows (random_state = 0..4);
    refit StandardScaler + LinearRegression and StandardScaler + Ridge(alpha=30)
    on each, and report the spread (np.std) of the hours coefficient.

    Args:
        X_train, y_train: the training rows.
    """

    idx = SPEND_FEATURES.index("hours_watched_per_week")
    lin_coefs, ridge_coefs = [], []
    for k in range(5):
        Xs = X_train.sample(frac=0.8, random_state=k)
        ys = y_train.loc[Xs.index]
        lin_coefs.append(scaled_pipeline(LinearRegression()).fit(Xs, ys)
                         .named_steps["model"].coef_[idx])
        ridge_coefs.append(scaled_pipeline(Ridge(alpha=30)).fit(Xs, ys)
                           .named_steps["model"].coef_[idx])

    print("\nStability of the hours_watched_per_week Coefficient over 5 Sub-Samples:")
    print("\n  LinearRegression Coefficients:", np.round(lin_coefs, 2))
    print("\n  Ridge(alpha=30)  Coefficients:", np.round(ridge_coefs, 2))
    print(f"\n  Population Standard Deviation (ddof=0): (Linear - {np.std(lin_coefs):.2f})"
          f"  vs (Ridge - {np.std(ridge_coefs):.2f})")
    print(f"\n  Sample Standard Deviation     (ddof=1): (Linear - {np.std(lin_coefs, ddof=1):.2f})"
          f"  vs (Ridge - {np.std(ridge_coefs, ddof=1):.2f})")


# ======================================================================
# 5. MAIN
# ======================================================================
def main():
    """Run Task-3 of Part-C."""
    subs = pd.read_csv("data/clean/subscribers.csv")

    print(f"===== PART-C - TASK-3 : COLLINEARITY & REGRESSION MODELS WITH RIDGE & LASSO - REPORTS =====")

    # --- (a) Correlation Matrix and Pairs above 0.9 ---
    print("\n\n===== Task-3.(a) : COLLINEARITY - REPORT =====")
    correlation_report(subs)

    # --- (b) Fit Linear-Regression, Ridge and Lasso, Report their Scores ---
    print("\n\n===== Task-3.(b) : THREE REGRESSION MODELS - REPORT =====")
  
    stayers = subs[subs["churned"] == 0]
    X, y = stayers[SPEND_FEATURES], stayers[SPEND_TARGET]
    assert X.notna().all().all() and y.notna().all(), "unexpected missing values"
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"\n1. Non-Churners Filtered Count: {len(stayers)}")
    print(f"\n2. Non-Churners Split(test_size=0.2, random_state=42) Results are: ( Train-Set: {len(X_train)} rows | Test-Set: {len(X_test)} rows )")
    models = fit_three_models(X_train, y_train, X_test, y_test)

    # --- (c) Report which Lasso Coefficients are exactly Zero ---
    print("\n\n===== Task-3.(c) : LASSO REMOVES FEATURES WITH ZERO COEFFICIENTS - REPORT =====")
    lasso_zero_report(models)

    # --- (d) Stability Experiment: LinearRegression vs Ridge Coefficient Spread ---
    print("\n\n===== Task-3.(d) : STABILITY EXPERIMENT - REPORT =====")
    stability_experiment(X_train, y_train)

    # --- (e) Save the Best Ridge Pipeline to File ---
    print("\n\n===== Task-3.(e) : Save the Output Results =====\n")
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(models["Ridge"], "outputs/ridge_spend_model.joblib")
    print("Output-Save of this Task: Saved the results to 'outputs/ridge_spend_model.joblib'.")


if __name__ == "__main__":
    main()