"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

b2_preprocess.py  --  Part-B, Task-3: Preprocess without Leakage
================================================================
Purpose : Fit the preprocessor on TRAINING Rows only, then Report what it Learned.
Reads   : data/clean/*.csv (through features.py)
Writes  : Nothing(Prints the Results to the Terminal, Manually Copy-Paste the Output to README.md)
Run     : python b2_preprocess.py
"""

import numpy as np

import features as ft


def main():
    """Fit the ColumnTransformer on the Train Set and Print the Facts"""

    # Load the Modelling Table and Make the 60/20/20 Split
    df = ft.load_modelling_table()
    train_df, val_df, test_df = ft.make_splits(df)

    prep = ft.build_preprocessor()                     # Build the Preprocessor Pipeline (Impute(Fill Blanks) + Scale Numbers + One-Hot Encode of Categories) 
    prep.fit(train_df[ft.FEATURES])                    # Learns from TRAIN-Set Rows only
    train_t = prep.transform(train_df[ft.FEATURES])    # Transform(Apply the Learned) the TRAIN-Set Rows only
    val_t = prep.transform(val_df[ft.FEATURES])        # Transform(Apply the Learned) the VALIDATION-Set Rows only, & Never do fit for Validation or Test Rows (to avoid leakage)

    # 1. Number of Output Columns
    names = prep.get_feature_names_out()      # get_feature_names_out() lists the names of all those output columns
    print("Number of Output Columns:", len(names))


    # 2. Median Age the Imputer Learned(TRAIN-Set only)
    num_pipe = prep.named_transformers_["num"]    
    # Opens the numeric assembly line (the "num" pipeline from features.py)
    medians = num_pipe.named_steps["impute"].statistics_   
    # .named_steps["impute"] picks the Imputer station on that line.
    # .statistics_ is the List of Medians the Imputer memorised, One per Numeric Column. 
    # Names ending in an underscore like statistics_ are scikit-learn's convention for "this was learned during fit"
    age_idx = ft.NUMERIC_FEATURES.index("age")
    print("Median Age learned by the Imputer:", medians[age_idx])


    # 3. Mean of tenure_months learned by Scaler vs the Full-Data Mean
    scaler_mean = num_pipe.named_steps["scale"].mean_
    ten_idx = ft.NUMERIC_FEATURES.index("tenure_months")
    print(f"Mean of 'tenure_months': 'Scaler Learned(on Train-Set only) Mean' - {scaler_mean[ten_idx]:.2f}"
          f"  vs 'Full-Data Mean' - {df['tenure_months'].mean():.2f}")


    # 4. Confirm(Proof) that No Missing Value remains after the Transform
    print(f"Missing Values after Transform: (Train-{int(np.isnan(train_t).sum())}, Validation-{int(np.isnan(val_t).sum())})")
    assert not np.isnan(train_t).any() and not np.isnan(val_t).any()
    print("Assertion Passed: No Missing Values remains after Transform.")


if __name__ == "__main__":
    main()