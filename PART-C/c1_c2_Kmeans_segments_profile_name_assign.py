"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

c1_c2_Kmeans_segments_profile_name_assign.py  --  Part-C, Task-1 and Task-2: K-means Segments
==============================================================================================
Purpose : Task 1 - Fit K-means for K = 2..8 on Tenure, Weekly Hours and Monthly
                   Recharge(Standardised) and Tabulate Inertia and Silhouette.
          Task 2 - Fit the chosen K, Profile and Name each Segment, Assign a
                   New Subscriber BY HAND and confirm kmeans.predict agrees,
                   then Write outputs/segments.csv.
Reads   : data/clean/subscribers.csv
Writes  : outputs/segments.csv  (subscriber_id, segment_id, segment_name)
Run     : python PART-C/c1_c2_Kmeans_segments_profile_name_assign.py   (From the Project Root)
Note    : The Churn Label is used ONLY to describe Segments, never to build them.
"""


import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# --- Make the Project Root importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)



# ======================================================================
# 1. BASIC CONFIGURATION
# ======================================================================
CLUSTER_COLUMNS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
RANDOM_STATE = 42
FINAL_K = 4          # Chosen from {3, 4, 5} after reading the Table (see README notes)

# One recommended action per segment name (Edit after you read your own profile).
SEGMENT_ACTIONS = {
    "Premium Loyalists": "Protect the relationship: Early-Renewal Perks and Prioritize Technical Support.",
    "At-Risk Newcomers": "Act First: Onboarding Calls, Auto-Renew set-up and Retention offers.",
    "Budget Regulars": "Offer Low-cost add-on packs and gentle upgrade nudges.",
    "Core Family Viewers": "Promote Family bundles and HD upgrades at Renewal.",
}


# ======================================================================
# 2. TASK-1: K-MEANS SWEEP
# ======================================================================
def load_subscribers():
    """Read the 2,400 Clean Subscribers (Part-A Output)."""

    return pd.read_csv("data/clean/subscribers.csv")


def sweep_k(X_scaled, k_values=range(2, 9)):
    """Fit K-means for each K and record Inertia and Silhouette score.

    Args:
        X_scaled: The Standardised Cluster Columns as a Numpy array.
        k_values: The K values to try (default 2..8).

    Returns:
        A DataFrame with Columns K, Inertia, Silhouette.
    """

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_scaled)
        rows.append({"K": k,
                     "Inertia": round(km.inertia_, 1),
                     "Silhouette": round(silhouette_score(X_scaled, km.labels_), 3)})
    return pd.DataFrame(rows)


# ======================================================================
# 3. TASK-2: SEGMENTS - PROFILE, NAME & ASSIGN NEW SUBSCRIBER
# ======================================================================
def profile_segments(df):
    """Summarise each Segment: Size, Mean Tenure, Hours, Recharge and Churn Rate.

    Args:
        df: Subscribers with a segment_id column.

    Returns:
        A DataFrame indexed by segment_id.
    """

    return df.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate_percent=("churned", lambda s: s.mean() * 100),
    ).round(2)


def name_segments(profile):
    """Give each Segment a Business Name using simple, visible rules.

    - Highest Mean Monthly Recharge -> "Premium Loyalists"
    - Highest Churn rate            -> "At-Risk Newcomers"
    - Of the remaining two, the Lower Mean Recharge -> "Budget Regulars",
      the other -> "Core Family Viewers"
    Cluster Numbers are only Labels with No Order, so names come from the
    Profile, never from the Number.

    Args:
        profile: The Table returned by profile_segments().

    Returns:
        A Dict {segment_id: segment_name}.
    """

    names = {}
    names[profile["mean_monthly_recharge"].idxmax()] = "Premium Loyalists"
    names[profile["churn_rate_percent"].idxmax()] = "At-Risk Newcomers"
    rest = [s for s in profile.index if s not in names]
    if len(rest) == 2:
        rest.sort(key=lambda s: profile.loc[s, "mean_monthly_recharge"])
        names[rest[0]], names[rest[1]] = "Budget Regulars", "Core Family Viewers"
    else:
        for s in rest:
            names[s] = f"Segment {s}"
    return names


def assign_new_subscriber(scaler, kmeans, names):
    """Assign a New Subscriber to a Segment BY-HAND, then Confirm kmeans.predict agrees.

    New Subscriber: Tenure 4 Months, 15 Hours per Week, Monthly Recharge INR 520.
    Steps: Scale with the FITTED StandardScaler, Compute the Euclidean distance to
    every Centroid, take the nearest.

    Args:
        scaler: The fitted StandardScaler.
        kmeans: The fitted Final KMeans model.
        names: The Dict {segment_id: segment_name}.
    """

    new = pd.DataFrame([{"tenure_months": 4, "hours_watched_per_week": 15,
                         "monthly_recharge_inr": 520}])[CLUSTER_COLUMNS]

    print(f"\n1. (i). New Subscriber Values before Scaled: --> [Tenure - 4 Months, Hours Watched - 15 h/week, Monthly Recharge - INR 520]")
    new_scaled = scaler.transform(new)
    print(f"  (ii). New Subscriber Values after Scaled: --> {np.round(new_scaled[0], 3)}\n")

    # Compute the Euclidean Distance to every Centroid using the New Scaled(new_scaled) Values.
    # List the Segments from Nearest to Farthest Distance, and Finally take the Nearest Distance.
    distances = np.linalg.norm(kmeans.cluster_centers_ - new_scaled, axis=1)
    print(f"2. Euclidean Distance to Segments (from Nearest to Farthest):")
    for seg in np.argsort(distances):
            print(f"    Euclidean Distance to Segment-{seg} ({names[int(seg)]}): {distances[seg]:.3f}")
   
    nearest = int(np.argmin(distances))
    print(f"\n3. Hand Computation -> Nearest Segment based on Euclidean Distance is: Segment-{nearest} ({names[nearest]})")

    predicted = int(kmeans.predict(new_scaled)[0])
    print(f"\n4. K-means Prediction -> Nearest Segment based on kmeans.predict is: Segment-{predicted} ({names[predicted]})")
    assert nearest == predicted, "hand computation and predict disagree"
    print(f"\n5. For SELECTED-FINAL-K = {FINAL_K}, Hand Computation and kmeans.predict agree")


def save_segments(df, names):
    """Write outputs/segments.csv with subscriber_id, segment_id, segment_name.

    Args:
        df: Subscribers with a segment_id Column.
        names: The Dict {segment_id: segment_name}.
    """

    print("\n\n===== Task-2 : Save the Output Results =====\n")
    os.makedirs("outputs", exist_ok=True)
    out = df[["subscriber_id", "segment_id"]].copy()
    out["segment_name"] = out["segment_id"].map(names)
    out.to_csv("outputs/segments.csv", index=False)
    print(f"Output-Save of this Task: Saved the results with the Columns-[subscriber_id, segment_id, segment_name] included to 'outputs/segments.csv'. No. of Rows written to CSV File: All {len(out)} Subscribers.")


# ======================================================================
# 4. MAIN
# ======================================================================
def main():
    """Run Tasks 1 and 2 of Part C in order."""

    df = load_subscribers()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[CLUSTER_COLUMNS])

    print(f"===== PART-C - TASKS-(1 & 2): K-MEANS SWEEP, SEGMENTS-(PROFILES, NAMES & RECOMMENDED ACTIONS), ASSIGN a NEW SUBSCRIBER - REPORTS =====")

    # --- (a). Sweep K-means for K = 2 to8 and Print the Table of Inertia and Silhouette ---
    print("\n\n===== Task-1 : K-MEANS SWEEP - REPORT =====\n")
    print(sweep_k(X_scaled).to_string(index=False))

    kmeans = KMeans(n_clusters=FINAL_K, n_init=10, random_state=RANDOM_STATE).fit(X_scaled)
    df["segment_id"] = kmeans.labels_


    print(f"\n\n===== Task-2 : SEGMENTS-(PROFILES, NAMES & RECOMMENDED ACTIONS) FOR FINAL-K = {FINAL_K} - REPORT =====")

    # --- (a). Profile and Name each Segment, then Print the Table of Profiles and Recommended Actions ---
    print(f"\n\n===== Task-2 : SEGMENTS-(PROFILES & NAMES) FOR SELECTED-FINAL-K = {FINAL_K} - REPORT =====\n")
    profile = profile_segments(df)
    names = name_segments(profile)
    profile["segment_name"] = profile.index.map(names)
    profile["recommended_action"] = profile["segment_name"].map(SEGMENT_ACTIONS)
    print(profile.drop(columns="recommended_action").to_string())
    print(f"\n***Note:Cluster-Numbers(segment_id) are just Labels Only with No Order")

    # --- (b). Print the Recommended Actions for each Segment Name ---
    print(f"\n\n===== Task-2.(a) : SEGMENTS-(RECOMMENDED ACTIONS) FOR SELECTED-FINAL-K = {FINAL_K} - REPORT =====")
    print("\nRecommended Actions for each Segment:")
    for seg_name, action in profile.set_index("segment_name")["recommended_action"].items():
        print(f"  {seg_name}: {action}")

    # --- (c). Assign a New Subscriber By Hand, Confirm kmeans.predict agrees, and Save the Output to File ---
    print(f"\n\n===== Task-2.(b) : ASSIGN a NEW SUBSCRIBER By HAND - REPORT =====")
    assign_new_subscriber(scaler, kmeans, names)
    save_segments(df, names)


if __name__ == "__main__":
    main()