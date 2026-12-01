"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

b3_preprocess_without_leakage.py  --  Part-B, Task-3: Preprocess without Leakage
=================================================================================
Purpose : Fit the Preprocessor on TRAINING Rows only, then Report what it Learned.
Reads   : data/clean/*.csv (through features.py)
Writes  : Nothing(Prints the Results to the Terminal, Manually Copy-Paste the Output to README.md)
Run     : python b3_preprocess_without_leakage.py
"""

import os
import sys
from pathlib import Path

import numpy as np

# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft       # Import the shared features.py(file) module from the project root, which contains functions and constants for Feature engineering and Data processing.


def main():
    """Fit the ColumnTransformer on the Train-Set and Print the Facts"""

    # Load the Modelling Table and Make the 60/20/20 Split
    df = ft.load_modelling_table()
    train_df, val_df, test_df = ft.make_splits(df)     
    # Split the Modelling Table into Train, Validation and Test Sets (60/20/20)

    prep = ft.build_preprocessor()                     # Build the Preprocessor Pipeline (Impute(Fill Blanks) + Scale Numbers + One-Hot Encode of Categories) 
    prep.fit(train_df[ft.FEATURES])                    # Learns from TRAIN-Set Rows only
    train_t = prep.transform(train_df[ft.FEATURES])    # Transform(Apply the Learned) the TRAIN-Set Rows only
    val_t = prep.transform(val_df[ft.FEATURES])        # Transform(Apply the Learned) the VALIDATION-Set Rows only, & Never do fit for Validation or Test Rows (to avoid leakage)

    print("===== PART-B,TASK-3: Preprocess without Leakage - Report =====")
    print("\nPreprocessing(Fitted on Training Rows only):")

    # 1. Number of Output Columns
    names = prep.get_feature_names_out()      
    print(f"  Number of Output Columns: {len(names)}")
    # get_feature_names_out() lists the names of all those output columns


    # 2. Median Age the Imputer Learned(TRAIN-Set only)
    num_pipe = prep.named_transformers_["num"]    
    medians = num_pipe.named_steps["impute"].statistics_   
    age_idx = ft.NUMERIC_FEATURES.index("age")
    print(f"  Median Age learned by the Imputer: {medians[age_idx]}")
    # Opens the numeric assembly line (the "num" pipeline from features.py)
    # named_transformers_["num"] picks the Numeric Pipeline from the ColumnTransformer
    # .named_steps["impute"] picks the Imputer station on that line.
    # .statistics_ is the List of Medians the Imputer memorised, One per Numeric Column. 
    # Names ending in an underscore like statistics_ are scikit-learn's convention for "this was learned during fit"


    # 3. Mean of tenure_months learned by Scaler vs the Full-Data Mean
    scaler_mean = num_pipe.named_steps["scale"].mean_
    ten_idx = ft.NUMERIC_FEATURES.index("tenure_months")
    print(f"  Mean of 'tenure_months': 'Scaler Learned(on Train-Set only) Mean' - {scaler_mean[ten_idx]:.2f} vs 'Full-Data-Set Mean' - {df['tenure_months'].mean():.2f}")

    # 4. Confirm(Proof) that No Missing Value remains after the Transform
    print(f"  Missing Values after Transform: (Train-{int(np.isnan(train_t).sum())}, Validation-{int(np.isnan(val_t).sum())})")

    # 5. Assert that No Missing Value remains after the Transform
    assert not np.isnan(train_t).any() and not np.isnan(val_t).any()
    print(f"  Assertion Passed: No Missing Values remains after Transform.")


if __name__ == "__main__":
    main()