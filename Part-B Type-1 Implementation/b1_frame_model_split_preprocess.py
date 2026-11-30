"""
b1_frame_model_split_preprocess.py  --  Part B, Tasks 1, 2 and 3 in one script
========================================================================
Purpose : Task-1  - Report the Class Balance for the Framing Table
          Task-2  - Build the Modelling Table, Make the 60/20/20 Split,
                    and PROVE the damage caused by Leaky Columns
          Task-3  - Fit the Preprocessor on TRAINING Rows only and report
                    what it Learned
Reads   : data/clean/subscribers.csv, data/clean/recharges.csv
Writes  : Nothing(Prints the Results to the Terminal, Manually Copy-Paste the Output to README.md)
Run     : python b1_frame_model_split_preprocess.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# 1. BASIC CONFIGURATION
# =============================================================================
SNAPSHOT = pd.Timestamp("2026-03-31")   # The Day we "Stand On" when predicting
RANDOM_STATE = 42                       # For Reproducible train/val/test Splits and Model Training

TARGET = "churned"                      # The Column using we are trying to Predict (1=churned, 0=retained)

# Features that are used to Predict the Target. 
# They are all in the Clean Subscribers table, except for the Three Recharge features which are computed from the Clean Recharges Table.
NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that do NOT exist at Prediction Time (See the data dictionary, "Known when" column).
# They must never be used as Features.
LEAKY_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]


# =============================================================================
# 2. BUILDING - FEATURES & MODELLING TABLE
# =============================================================================-
def compute_recharge_features(subs, rech, snapshot=SNAPSHOT):
    """Add n_success_6m, n_failed_6m and recency_days to a subscribers table.
    
        - n_success_6m : Number of Successful Recharges up to the Snapshot date
        - n_failed_6m  : Number of Failed Recharges up to the Snapshot date
        - recency_days : Days from the Snapshot to the Last Successful Recharge
                         (stays missing/NaN if the subscriber has none)
        Subscribers with no recharge rows get 0 for both Counts.
    
        The Same Function is used in Part-D for a Single Subscriber, so it must
        work for any Subscribers/Recharges pair of DataFrames.
    
        Args:
            subs: DataFrame with at least a subscriber_id Column.
            rech: DataFrame with subscriber_id, recharge_date, status Columns.
            snapshot: The "as of" date (default 2026-03-31).
    
        Returns:
            A Copy of subs with the Three new Columns added.
    """
    
    rech = rech.copy()          # Copy, so the Original is Unchanged
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])   # Convert to Datetime for Comparison
    rech = rech[rech["recharge_date"] <= snapshot]        # Nothing after the Snapshot

    success = rech[rech["status"] == "success"]
    failed = rech[rech["status"] == "failed"]

    # Compute the Three Features by Grouping on subscriber_id
    n_success = success.groupby("subscriber_id").size()
    n_failed = failed.groupby("subscriber_id").size()
    last_success = success.groupby("subscriber_id")["recharge_date"].max()  # Last Successful Recharge Date

    # Add the Three Features to the Subscribers Table
    out = subs.copy()
    # Fill Missing Counts with 0 and Convert to int
    out["n_success_6m"] = out["subscriber_id"].map(n_success).fillna(0).astype(int)
    out["n_failed_6m"] = out["subscriber_id"].map(n_failed).fillna(0).astype(int)
    out["recency_days"] = (snapshot - out["subscriber_id"].map(last_success)).dt.days
    # recency_days is NaN if the Subscriber has no Successful Recharge
    # recency_days is the difference between the Snapshot and the Last Successful Recharge Date
    # The Result is a Timedelta, so we take the .dt.days to get an Integer number of days.
    return out


def load_modelling_table():
    """Read the clean Part-A Tables and return as One Row per Subscriber with all Features.

    Returns:
        DataFrame of 2,400 rows: The Clean Subscriber Columns plus the Three
        Recharge Features.
    """

    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    return compute_recharge_features(subs, rech)


# =============================================================================
# 3. SPLITTING THE DATASET
# =============================================================================
def make_splits(df):
    """Split the Modelling table as Three-Way Split into train / validation / test (60/20/20).

    Step-1: Hold out 20% as the TEST set.
    Step-2: Split the remaining 80% into train (75%) and validation (25%),
            which gives 60% / 20% / 20% of All Rows.
    Both Steps are Stratified on the Target so every Set has the same
    Churn rate, and use random_state=42 so results are Reproducible.

    Args:
        df: The Modelling Table from load_modelling_table().

    Returns:
        (train_df, val_df, test_df): Full DataFrames (all columns kept,
        including subscriber_id and the leaky columns).
    """

    # Step-1: Split into train/validation/test sets - Hold out 20% as the TEST set
    rest_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=RANDOM_STATE)
    # Step-2: Split the Rest(remaining) 80% into train/validation sets
    train_df, val_df = train_test_split(
        rest_df, test_size=0.25, stratify=rest_df[TARGET], random_state=RANDOM_STATE)
    return train_df, val_df, test_df


# =============================================================================
# 4. PREPROCESSING AND MODEL PIPELINE
# =============================================================================-
def build_preprocessor(numeric=None, categorical=None):
    """Build the ColumnTransformer (Not Yet Fitted).

    Numeric Columns : Median Imputation, then Standard Scaling.
    Categorical     : Most-Frequent Imputation, then One-Hot Encoding
                      (Unseen Categories are ignored instead of Crashing).

    Args:
        numeric: List of Numeric Column Names (default NUMERIC_FEATURES).
        categorical: List of Categorical Column Names (default CATEGORICAL_FEATURES).
    """

    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


# ======================================================================
# 5. PART-B, TASK-1: FRAMING NUMBERS - CLASS BALANCE REPORT
# ======================================================================
def report_class_balance(df):
    """Print how many Subscribers Churned (the Class Balance)."""

    # Calculate the Number of Churned Subscribers and the Total number of Subscribers
    n, churned = len(df), int(df[TARGET].sum())
    print(f"Class Balance: {churned} of {n}, Churned-({churned / n * 100:.2f}%)")


# ======================================================================
# 6. PART-B, TASK-2: DATA-SET SPLIT REPORT
# ======================================================================
def report_split(train_df, val_df, test_df):
    """Print the Size and Number of Churners in each of the Three sets."""

    print("\n===== TASK-2: Data-Set Split Report - Size and Number of Churners in each Set =====\n")
    # Calculate the Size and Number of Churners in each Set
    for name, part in [("Train-Set", train_df), ("Validation-Set", val_df), ("Test-Set", test_df)]:
        print(f"{name:<15}: {len(part)} Rows, {int(part[TARGET].sum())} Churners")
    # This is a loop over Three Groups. Each round, name is the label and part is the table. 
    # It prints how many Rows and how many Churners are in each.
    # {name:<15} means "Write the Name and pad it with Spaces to 15 Characters, Left-aligned"


# ======================================================================
# 7. PART-B, TASK-2: BUILD MODEL PIPELINE, FITTING AND SCORING
# ======================================================================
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
    model = Pipeline([
        ("prep", build_preprocessor(numeric, categorical)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ])
    model.fit(train_df[cols], train_df[TARGET])
    pred = model.predict(val_df[cols])
    return (accuracy_score(val_df[TARGET], pred),
            f1_score(val_df[TARGET], pred, pos_label=1))


# ======================================================================
# 8. PART-B, TASK-2: LEAKAGE EXPERIMENT
# ======================================================================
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
        train_df, val_df, NUMERIC_FEATURES, CATEGORICAL_FEATURES)

    # With the Leaky Columns, we add next_cycle_recharge_inr to the Numeric List and
    # closure_request_logged to the Categorical List.

    leaky_acc, leaky_f1 = fit_and_score(
        train_df, val_df,
        NUMERIC_FEATURES + ["next_cycle_recharge_inr"],
        CATEGORICAL_FEATURES + ["closure_request_logged"])

    print("\n===== TASK-2: Leakage Experiment Report =====\n")
    print("Leakage Experiment (Validation Set, Random Forest 100 trees):")
    print(f"  WITHOUT Leaky Columns: Accuracy - {clean_acc:.3f},  Churn_F1 - {clean_f1:.3f}")
    print(f"  WITH Leaky Columns   : Accuracy - {leaky_acc:.3f},  Churn_F1 - {leaky_f1:.3f}")


# ======================================================================
# 9. PART-B, TASK-3: PREPROCESSING WITHOUT LEAKAGE - REPORT
# ======================================================================
def preprocessing_report(df, train_df, val_df):
    """Fit the Preprocessor on TRAIN Rows only and print what it learned.

    Prints: Number of Output Columns, the Median Age the Imputer learned,
    the tenure mean the Scaler learned next to the Full-Data Mean, and a
    proof (assert) that no missing value remains after the Transform.

    Args:
        df: The Full Modelling Table (only used for the full-data mean).
        train_df, val_df: The Train and Validation DataFrames.
    """
    prep = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    prep.fit(train_df[FEATURES])                          # learns from TRAIN rows only
    train_t = prep.transform(train_df[FEATURES])
    val_t = prep.transform(val_df[FEATURES])              # transform only, never fit

    print("\nPreprocessing(Fitted on Training Rows only):")

    # 1. Number of Output Columns
    names = prep.get_feature_names_out()      
    print(f"  Number of Output Columns: {len(names)}")
    # get_feature_names_out() lists the names of all those output columns

     # 2. Median Age the Imputer Learned(TRAIN-Set only)
    num_pipe = prep.named_transformers_["num"]
    median_age = num_pipe.named_steps["impute"].statistics_[NUMERIC_FEATURES.index("age")]
    print(f"  Median Age learned by the Imputer: {median_age}")
    # named_transformers_["num"] picks the Numeric Pipeline from the ColumnTransformer
    # .named_steps["impute"] picks the Imputer station on that line.
    # .statistics_ is the List of Medians the Imputer memorised, One per Numeric Column. 
    # Names ending in an underscore like statistics_ are scikit-learn's convention for "this was learned during fit"

    # 3. Mean of tenure_months learned by Scaler vs the Full-Data Mean
    scaler_mean = num_pipe.named_steps["scale"].mean_[NUMERIC_FEATURES.index("tenure_months")]
    print(f"  Mean of 'tenure_months': 'Scaler Learned(on Train-Set only) Mean' - {scaler_mean:.2f} vs 'Full-Data-Set Mean' - {df['tenure_months'].mean():.2f}")

    # 4. Confirm(Proof) that No Missing Value remains after the Transform
    print(f"  Missing Values after Transform: (Train-{int(np.isnan(train_t).sum())}, Validation-{int(np.isnan(val_t).sum())})")

    # 5. Assert that No Missing Value remains after the Transform
    assert not np.isnan(train_t).any() and not np.isnan(val_t).any()
    print("  Assertion Passed: No Missing Values remains after Transform.")


# =====================================================================
# 10. MAIN
# =====================================================================
def main():
    """Run Task-1, Task-2 and Task-3 of Part-B in order."""

    # Load the Modelling Table
    df = load_modelling_table()

    print("\n===== Part-B,Task-1: Framing Numbers - Class Balance Report =====\n")
    report_class_balance(df)

    print("\n\n===== PART-B,TASK-2: Features Building, Data Split & Leakage Experiment =====\n")
    print("\n===== TASK-2: Features Building Report =====\n")
    print("'recency_days' Missing for:", int(df["recency_days"].isna().sum()), "subscribers")
    print("'n_success_6m' Total:", int(df["n_success_6m"].sum()),
              "\n'n_failed_6m' Total:", int(df["n_failed_6m"].sum()))

    train_df, val_df, test_df = make_splits(df)  
    # Split the Modelling Table into Train, Validation and Test Sets (60/20/20)
    report_split(train_df, val_df, test_df)
    leakage_experiment(train_df, val_df)

    print("\n\n===== PART-B,TASK-3: Preprocess without Leakage - Report =====")
    preprocessing_report(df, train_df, val_df)


if __name__ == "__main__":
    main()