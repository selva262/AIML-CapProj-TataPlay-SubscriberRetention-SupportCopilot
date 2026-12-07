"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

d5_retention_copilot.py  --  Part-D, Task-5: The Retention Copilot
=====================================================
Purpose : For each of the 15 subscribers in outputs/retention_priority.csv,
          build a Validated Retention brief:
            (i)   Read Tenure and Failed Recharges from SQLite with SQL, and
                  Rebuild the Full Feature row with features.py
            (ii)  Take the Churn Probability from the File, re-score with the
                  Saved Model, Assert they agree to 4 decimals, derive risk_band
            (iii) Read the Segment Name from outputs/segments.csv
            (iv)  Retrieve the Top-3 Policy Chunks
            (v)   Call the Model with a RETENTION BRIEF prompt
            (vi)  Validate with Pydantic + Consistency Checks, Retrying with
                  "VALIDATION ERROR" Feedback (Max 2 retries)
Reads   : data/tataplay.db, outputs/retention_priority.csv,
          outputs/segments.csv, outputs/churn_model.joblib, data/policies/*.txt
Writes  : outputs/retention_briefs.jsonl
Run     : python PART-D/d5_retention_copilot.py
"""


import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage  # noqa: F401  (kept for clarity of the retry idea)
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import features as ft
import llm_client
import mock_llm
import rag


# =====================================================================
# 1. BASIC CONFIGURATION
# =====================================================================
DB_PATH = "data/tataplay.db"
PRIORITY_PATH = "outputs/retention_priority.csv"
SEGMENTS_PATH = "outputs/segments.csv"
MODEL_PATH = "outputs/churn_model.joblib"
OUT_PATH = "outputs/retention_briefs.jsonl"

HIGH_CUT, MEDIUM_CUT = 0.40, 0.20
MAX_RETRIES = 2
SOURCE_FILE = "retention_offers_policy.txt"      # every brief must carry this source

_CACHE = {}                                       # loaded once, reused for all 15 subscribers


# =====================================================================
# 2. THE RETENTION BRIEF Pydantic MODEL
# =====================================================================
class RetentionBrief(BaseModel):
    """The Structured brief the Model must return for One Subscriber."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# =====================================================================
# 3. SHARED RESOURCES FOR THE PIPELINE
# =====================================================================
def get_resources():
    """Load everything once: database, model, segments, file probabilities, parser, policy file names.

    Returns:
        A dict of cached resources.
    """

    if not _CACHE:
        _CACHE["con"] = sqlite3.connect(DB_PATH)
        _CACHE["model"] = joblib.load(MODEL_PATH)
        _CACHE["segments"] = pd.read_csv(SEGMENTS_PATH).set_index("subscriber_id")["segment_name"]
        _CACHE["file_prob"] = pd.read_csv(PRIORITY_PATH).set_index("subscriber_id")["churn_probability"]
        _CACHE["parser"] = PydanticOutputParser(pydantic_object=RetentionBrief)
        _CACHE["policy_files"] = set(rag.load_policy_texts())
    return _CACHE


# =====================================================================
# 4. DATABASE FACTS AND BUILD FEATURE ROW
# =====================================================================
def read_db_facts(con, subscriber_id):
    """Read tenure_months and the failed-recharge Count from SQLite with SQL.

    SUM over No rows is NULL, so COALESCE turns it into 0 (as in Part-B).

    Args:
        con: An Open sqlite3 Connection.
        subscriber_id: e.g. "TP00042".

    Returns:
        (tenure_months, n_failed) as Plain ints.
    """

    sql = """
        SELECT s.tenure_months,
               COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed
        FROM subscribers s
        LEFT JOIN recharges r
               ON r.subscriber_id = s.subscriber_id
              AND r.recharge_date <= '2026-03-31'
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id
    """
    tenure, n_failed = con.execute(sql, (subscriber_id,)).fetchone()
    return int(tenure), int(n_failed)


def build_feature_row(con, subscriber_id):
    """Build the Subscriber's Full Feature row with the SAME Function used in Part-B.

    n_success_6m, n_failed_6m and recency_days are not stored columns, so they
    are computed from the recharges as of 2026-03-31. SQLite returns blanks as
    Python None; they are converted to NaN so the pipeline's imputers treat
    them as missing (a missing payment_mode must NOT become a category).

    Args:
        con: An Open sqlite3 Connection.
        subscriber_id: e.g. "TP00042".

    Returns:
        A one-row DataFrame that contains every column in features.FEATURES.
    """

    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?",
                             con, params=(subscriber_id,))
    rech = pd.read_sql_query(
        "SELECT subscriber_id, recharge_date, status FROM recharges WHERE subscriber_id = ?",
        con, params=(subscriber_id,))
    row = ft.compute_recharge_features(subs, rech)
    row = row.replace({None: np.nan})
    row[ft.NUMERIC_FEATURES] = row[ft.NUMERIC_FEATURES].astype(float)
    return row


# =====================================================================
# 5. PROBABILITY AND RISK BAND
# =====================================================================
def risk_band_from(probability):
    """Return High (>= 0.40), Medium (>= 0.20) or Low for a Churn Probability."""
    if probability >= HIGH_CUT:
        return "High"
    if probability >= MEDIUM_CUT:
        return "Medium"
    return "Low"


# =====================================================================
# 6. PROMPT BUILDERS
# =====================================================================
def build_system_message(parser):
    """Return the System Message: It starts with RETENTION BRIEF and demands one JSON object.

    Args:
        parser: the PydanticOutputParser (its format instructions are included).
    """

    return ("RETENTION BRIEF. You write a retention brief for one at-risk subscriber. "
            "Reply with one JSON object only, with the keys subscriber_id, risk_band, "
            "recommended_action and policy_source. Use only the policy context provided "
            "and do not invent offers.\n\n" + parser.get_format_instructions())


def build_user_message(facts, chunks):
    """Build the User Message: FACTS, a blank line, then POLICY CONTEXT with the 3 chunks.

    tenure_months and failed_recharges_6m are written as plain integers.

    Args:
        facts: Dict with subscriber_id, risk_band, tenure_months, failed_recharges_6m, segment.
        chunks: The retrieved policy chunks from rag.retrieve().
    """

    return (f"FACTS:\n"
            f"subscriber_id: {facts['subscriber_id']}\n"
            f"risk_band: {facts['risk_band']}\n"
            f"tenure_months: {int(facts['tenure_months'])}\n"
            f"failed_recharges_6m: {int(facts['failed_recharges_6m'])}\n"
            f"segment: {facts['segment']}\n"
            f"\nPOLICY CONTEXT:\n{rag.format_context(chunks)}")


# ======================================================================
# 7. CONSISTENCY CHECKS & VALIDATION
# ======================================================================
def consistency_problems(brief, subscriber_id, risk_band, policy_files):
    """Our Own Checks on top of Pydantic. Return a List of Problems (empty = consistent).

    The Returned subscriber_id and risk_band must equal the ones we sent, and
    policy_source must be the name of a Real Policy File.
    """

    problems = []
    if brief.subscriber_id != subscriber_id:
        problems.append(f"subscriber_id {brief.subscriber_id!r} does not match {subscriber_id!r}")
    if brief.risk_band != risk_band:
        problems.append(f"risk_band {brief.risk_band!r} does not match {risk_band!r}")
    if brief.policy_source not in policy_files:
        problems.append(f"policy_source {brief.policy_source!r} is not a real policy file")
    return problems


def generate_brief(system, user, subscriber_id, risk_band, res):
    """Ask the Model for a brief; Validate; Retry with Feedback up to MAX_RETRIES times.

    After each Failure the Bad reply is appended as an Assistant Message,
    followed by a User Message starting "VALIDATION ERROR:".

    Args:
        system, user: The System and User Message text.
        subscriber_id, risk_band: What we Sent (Used by the Consistency Checks).
        res: The Cached Resources Dict.

    Returns:
        (Validated RetentionBrief or None, Number of Attempts)
    """

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(1, MAX_RETRIES + 2):
        reply = llm_client.call_llm(messages)
        try:
            brief = res["parser"].parse(reply)
            problems = consistency_problems(brief, subscriber_id, risk_band, res["policy_files"])
            if problems:
                raise ValueError("; ".join(problems))
            return brief, attempt
        except (OutputParserException, ValueError) as err:
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
    return None, MAX_RETRIES + 1


# ======================================================================
# 8. BUILD BRIEF : THE WHOLE PIPELINE FOR ONE SUBSCRIBER
# ======================================================================
def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber.

    Args:
        subscriber_id: e.g. "TP00042" (must be in outputs/retention_priority.csv).

    Returns:
        A dict with subscriber_id, status ("valid" or "manual_review"),
        attempts, facts and brief (a dict, or None if it could not be validated).
    """
    res = get_resources()
    con = res["con"]

    # (i) database facts (SQL) and the full feature row (features.py)
    tenure, n_failed = read_db_facts(con, subscriber_id)
    row = build_feature_row(con, subscriber_id)
    assert int(row["n_failed_6m"].iloc[0]) == n_failed, "SQL and features.py disagree on failures"
    assert int(row["tenure_months"].iloc[0]) == tenure, "SQL and features.py disagree on tenure"

    # (ii) probability from the file, re-scored with the saved model, then the band
    p_file = float(res["file_prob"][subscriber_id])
    p_model = float(res["model"].predict_proba(row[ft.FEATURES])[:, 1][0])
    assert np.isclose(p_file, p_model, atol=1e-4), (
        f"{subscriber_id}: file {p_file:.4f} vs re-score {p_model:.4f}")
    band = risk_band_from(p_file)

    # (iii) segment
    segment = str(res["segments"][subscriber_id])

    # (iv) retrieve the top 3 policy chunks
    query = (f"retention offer for a {band} risk subscriber with {tenure} months tenure "
             f"and {n_failed} failed recharges")
    chunks = rag.retrieve(query, k=3)

    # (v) call the model
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": n_failed, "segment": segment}
    user = build_user_message(facts, chunks)
    system = build_system_message(res["parser"])

    # (vi) validate and retry
    brief, attempts = generate_brief(system, user, subscriber_id, band, res)
    facts["churn_probability"] = round(p_file, 4)
    return {"subscriber_id": subscriber_id,
            "status": "valid" if brief else "manual_review",
            "attempts": attempts,
            "facts": facts,
            "brief": json.loads(brief.model_dump_json()) if brief else None}


# ======================================================================
# 8. REPORTING
# =====================================================================
def offer_type_from_rule(band, tenure, n_failed):
    """Return the offer the policy text says this subscriber should get.

    Rule (from retention_offers_policy.txt):
      High and 3+ failed recharges -> auto-renew setup call + 7 day grace
      else High and tenure >= 12   -> loyalty discount of 15 percent
      else High                    -> free add-on pack for 2 months
      Medium or Low                -> no offer
    """

    if band == "High" and n_failed >= 3:
        return "auto-renew setup call"
    if band == "High" and tenure >= 12:
        return "15 percent discount"
    if band == "High":
        return "free add-on pack"
    return "no offer"


def offer_type_from_text(action):
    """Classify a brief's recommended_action text into one of the four offer types."""
    
    text = action.lower()
    if "auto-renew" in text:
        return "auto-renew setup call"
    if "15 percent" in text:
        return "15 percent discount"
    if "free add-on" in text:
        return "free add-on pack"
    if "no retention offer" in text:
        return "no offer"
    return "unrecognised"


def print_report(results):
    """Print the validity count, counts per risk band and action, and the rule check.

    Args:
        results: the list of dicts returned by build_brief().
    """

    valid = [r for r in results if r["status"] == "valid"]
    print(f"\n1. Valid Briefs: {len(valid)} of {len(results)}")
    print(f"\n2. Per 'risk_band':", dict(Counter(r["brief"]["risk_band"] for r in valid)))
    print(f"\n3. Per 'recommended_action':")
    for action, n in Counter(r["brief"]["recommended_action"] for r in valid).most_common():
        print(f"    {n:>2}  {action}")

    print("\n4. Rule Check('Rule from the Policy Text' vs 'What the Brief Says'):\n")
    followed = 0
    rows = []
    for r in valid:
        f, b = r["facts"], r["brief"]
        want = offer_type_from_rule(f["risk_band"], f["tenure_months"], f["failed_recharges_6m"])
        got = offer_type_from_text(b["recommended_action"])
        ok = want == got and b["policy_source"] == SOURCE_FILE
        followed += ok
        rows.append({"subscriber": f["subscriber_id"], "prob": f["churn_probability"],
                     "band": f["risk_band"], "tenure": f["tenure_months"],
                     "failed": f["failed_recharges_6m"], "rule says": want,
                     "brief says": got, "source ok": b["policy_source"] == SOURCE_FILE})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n5. Briefs that follow the Rule and Carry '{SOURCE_FILE}': {followed} of {len(valid)}")


# ======================================================================
# 9.MAIN
# ======================================================================
def main():
    """Build a brief for each Priority Subscriber, Write the JSONL File and Print the Report."""

    print(f"===== PART-D - TASK-5 : RETENTION COPILOT - REPORTS =====")

    # --- (a). Initialize --
    ids = pd.read_csv(PRIORITY_PATH)["subscriber_id"].tolist()
    mock_llm.reset()
    llm_client.reset_stats()

    # --- (b). Build a Validated Brief for Each Subscriber (Task-5, Parts i to vi) ---
    print(f"\n\n===== Task-5 : BUILD a VALIDATED BRIEF - REPORT =====")
    results = [build_brief(sid) for sid in ids]

    # --- (c). Write the Results File(outputs/retention_briefs.jsonl) ---
    print(f"\n\n===== Task-5 : SAVE(WRITE) THE RESULTS =====")
    os.makedirs("outputs", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nOutput-Save of this Task: Saved the Processed Subscribers to '{OUT_PATH}'. No.of Processed Subscribers written to the JSONL File: {len(results)}")

    # --- (d). Print the Report(Valid Count, Per Band, Per Action, Rule Check) ---
    print(f"\n\n===== Task-5 : PRINT THE REPORT =====")
    print_report(results)


if __name__ == "__main__":
    main()