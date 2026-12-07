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

    print(f"===== PART-B - TASK-3 : PRE-PROCESSING WITHOUT LEAKAGE - REPORTS =====")

    # --- (a). Load the Modelling Table and Make the 60/20/20 Split ---
    df = ft.load_modelling_table()
    train_df, val_df, test_df = ft.make_splits(df)     
    
    # --- (b). Fit the Preprocessor on the Train-Set and Transform the Train and Validation Sets ---
    prep = ft.build_preprocessor()                  
    prep.fit(train_df[ft.FEATURES])              
    train_t = prep.transform(train_df[ft.FEATURES])
    val_t = prep.transform(val_df[ft.FEATURES])


    # --- (c). Report the Facts Learned by the Preprocessor on the Train-Set ---
    print("\nPreprocessing(Fitted on Training Rows only):")

    # --- 1. Number of Output Columns ---
    names = prep.get_feature_names_out()      
    print(f"  Number of Output Columns: {len(names)}")


    # --- 2. Median Age the Imputer Learned(TRAIN-Set only) ---
    num_pipe = prep.named_transformers_["num"]    
    medians = num_pipe.named_steps["impute"].statistics_   
    age_idx = ft.NUMERIC_FEATURES.index("age")
    print(f"  Median Age learned by the Imputer: {medians[age_idx]}")


    # --- 3. Mean of tenure_months learned by Scaler vs the Full-Data Mean ---
    scaler_mean = num_pipe.named_steps["scale"].mean_
    ten_idx = ft.NUMERIC_FEATURES.index("tenure_months")
    print(f"  Mean of 'tenure_months': 'Scaler Learned(on Train-Set only) Mean' - {scaler_mean[ten_idx]:.2f} vs 'Full-Data-Set Mean' - {df['tenure_months'].mean():.2f}")


    # --- 4. Confirm(Proof) that No Missing Value remains after the Transform ---
    print(f"  Missing Values after Transform: (Train-{int(np.isnan(train_t).sum())}, Validation-{int(np.isnan(val_t).sum())})")


    # --- 5. Assert that No Missing Value remains after the Transform ---
    assert not np.isnan(train_t).any() and not np.isnan(val_t).any()
    print(f"  Assertion Passed: No Missing Values remains after Transform.")


if __name__ == "__main__":
    main()