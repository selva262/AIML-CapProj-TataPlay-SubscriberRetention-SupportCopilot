"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

d4_rag_policy_assist_eval.py  --  Part-D, Task-4: Evaluate the Retrieval-Augmented Assistant
==============================================================================
Purpose : (a) Chunk Counts, (c) Retrieval Accuracy and Keyword Baseline,
          (d) Choose a Rejection Threshold and Compare Grounded vs Ungrounded
              answers, (e) Rebuild with Smaller Chunks (200/30) and Compare.
Reads   : data/policies/*.txt, data/raw/policy_eval.csv
Writes  : outputs/rag_eval.csv
          (question, expected_file, top1_source, top1_similarity, hit_at_3,
           grounded_answer, ungrounded_answer)
Run     : python PART-D/d4_rag_policy_assist_eval.py   (First Run Downloads the Embedding Model)
"""


import os
import re
import sys
from pathlib import Path

import pandas as pd


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


import mock_llm
import llm_client
import rag


def norm(text):
    """Lower-case a text and collapse all whitespace (so line breaks inside a chunk do not matter)."""
    return " ".join(text.split()).lower()


# ======================================================================
# 1. CHUNKING
# ======================================================================
def report_chunks():
    """Print How many Chunks each Policy File produces with size=400, overlap=60."""

    counts = {name: len(rag.chunk_text(text)) for name, text in rag.load_policy_texts().items()}
    print("\n1. Chunks per File (size=400, overlap=60):")
    for name, n in counts.items():
        print(f"   {name:<34} {n}")
    print("\n2. Total Chunks:", sum(counts.values()))


# ======================================================================
# 2. RETRIEVAL EVALUATION AND KEYWORD BASELINE
# ======================================================================
def keyword_top1(question, policy_texts):
    """Keyword baseline: the policy file sharing the most words with the question.

    Words are lower-case [a-z]+ tokens minus mock_llm.STOP. Ties go to the
    alphabetically first file.

    Args:
        question: the question text.
        policy_texts: {file_name: text}.
    """

    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best, best_n = None, -1
    for name in sorted(policy_texts):
        shared = len(q_words & set(re.findall(r"[a-z]+", policy_texts[name].lower())))
        if shared > best_n:
            best, best_n = name, shared
    return best


def evaluate_retrieval(ev, collection):
    """Retrieve for every Question; Return a List of Dicts and Print the Summary.

    Prints: Top-3 and Top-1 File hits for the 12 Answerable Questions, the
    Top-1 Similarity ranges for Answerable and Unanswerable Questions, and
    the Keyword Baseline Accuracy.

    Args:
        ev: The policy_eval DataFrame.
        collection: The ChromaDB Collection to Search.
    """
    
    texts = rag.load_policy_texts()
    rows = []
    for r in ev.itertuples():
        chunks = rag.retrieve(r.question, k=3, collection=collection)
        rows.append({"question": r.question, "expected_file": r.expected_file,
                     "expected_fact": r.expected_fact, "chunks": chunks,
                     "top1_source": chunks[0]["source"],
                     "top1_similarity": chunks[0]["similarity"]})

    ans = [x for x in rows if x["expected_file"]]
    unans = [x for x in rows if not x["expected_file"]]
    hit3 = sum(x["expected_file"] in [c["source"] for c in x["chunks"]] for x in ans)
    hit1 = sum(x["top1_source"] == x["expected_file"] for x in ans)
    sims_a = [x["top1_similarity"] for x in ans]
    kw = sum(keyword_top1(x["question"], texts) == x["expected_file"] for x in ans)

    print(f"\n1. Retrieval on the 12 Answerable Questions:")
    print(f"\n    (i) Correct File in Top-3: {hit3} of {len(ans)}",   
          f"\n   (ii) Correct File in Top-1: {hit1} of {len(ans)}")
    print(f"\n2. Range of Top-1 Similarity:")
    print(f"\n    (i) For 12 Answerable Questions: {min(sims_a):.3f} to {max(sims_a):.3f} "
          f"(Mean - {sum(sims_a) / len(sims_a):.3f})")
    print("   (ii) For 4 Unanswerable Questions:")
    for x in unans:
        print(f"        {x['top1_similarity']:+.3f} - {x['question']}")
    print(f"\n3. Keyword Baseline Top-1 Correct: {kw} of {len(ans)}")
    return rows


# ======================================================================
# 3. THRESHOLD, GROUNDED AND UNGROUNDED ANSWERS
# ======================================================================
def choose_threshold(rows):
    """Return the Midpoint between the Lowest Answerable and the Highest Unanswerable Top-1 Similarity.

    Also Prints the Margin (The Width of the gap between the Two ranges).

    Args:
        rows: The List returned by evaluate_retrieval().
    """

    low_ans = min(x["top1_similarity"] for x in rows if x["expected_file"])
    high_un = max(x["top1_similarity"] for x in rows if not x["expected_file"])
    threshold = round((low_ans + high_un) / 2, 3)
    print("\n1. Top-1 Similarity Ranges, Gap & Rejection Threshold:")
    print(f"   (i) Lowest Answerable Top-1 Similarity: {low_ans:.3f}"
          f"\n  (ii) Highest UnAnswerable Top-1 Similarity: {high_un:.3f}"
          f"\n (iii) Gap Margin b/w 2 Ranges: {low_ans - high_un:+.3f}"
          f"\n  (iv) Chosen Rejection Threshold - Midpoint b/w 2 Ranges: {threshold}")
    if low_ans <= high_un:
        print("   WARNING: The Ranges Overlap, so no Threshold separates them Cleanly. Report this.")
    return threshold


def run_answers(rows, threshold, collection, grounded):
    """Answer all 16 Questions with the Grounded or the Ungrounded Prompt.

    The Mock's Call Counter is reset first, so the run is Reproducible.

    Args:
        rows: The List returned by evaluate_retrieval().
        threshold: The Rejection Threshold (Used only when Grounded).
        collection: The ChromaDB Collection.
        grounded: True for the Grounded Prompt, False for the Ungrounded One.

    Returns:
        A List of Answer Strings, in Question Order.
    """

    mock_llm.reset()
    llm_client.reset_stats()
    return [rag.answer(x["question"], threshold, grounded, collection)["answer"] for x in rows]


def report_answers(rows, grounded_answers, ungrounded_answers):
    """Print How many Grounded Answers contain the Expected Fact and How many Fallbacks were given."""

    ans = [(x, g) for x, g in zip(rows, grounded_answers) if x["expected_file"]]
    un = [g for x, g in zip(rows, grounded_answers) if not x["expected_file"]]
    ok = sum(norm(x["expected_fact"]) in norm(g) for x, g in ans)
    fb = sum(g == rag.FALLBACK for g in un)
    print("\n2. Grounding Report for 16 Questions:")
    print(f"  (i) Grounded Answers containing the Expected Fact: {ok} of {len(ans)}")
    print(f" (ii) UnGrounded Answers containing the Fallback Sentence: {fb} of {len(un)}")
    print(f"(iii) Distinct UnGrounded Answers across all 16 Questions: {len(set(ungrounded_answers))}")
    print(f" (iv) Distinct UnGrounded Answer: {ungrounded_answers[0]}")


def save_csv(rows, grounded_answers, ungrounded_answers):
    """Write outputs/rag_eval.csv with the columns the task names."""

    out = pd.DataFrame({
        "question": [x["question"] for x in rows],
        "expected_file": [x["expected_file"] for x in rows],
        "top1_source": [x["top1_source"] for x in rows],
        "top1_similarity": [round(x["top1_similarity"], 3) for x in rows],
        "hit_at_3": [(x["expected_file"] in [c["source"] for c in x["chunks"]])
                     if x["expected_file"] else "" for x in rows],
        "grounded_answer": [" ".join(a.split()) for a in grounded_answers],
        "ungrounded_answer": ungrounded_answers,
    })
    os.makedirs("outputs", exist_ok=True)
    out.to_csv("outputs/rag_eval.csv", index=False)
    print(f"\n3. Output-Save of this Task: Saved the results to 'outputs/rag_eval.csv'. No.of Rows written to the CSV File: {len(out)} Rows")


# ======================================================================
# 4. CHUNK SIZE EXPERIMENT
# =====================================================================
def chunk_size_experiment(ev):
    """Rebuild with size=200, overlap=30 and measure what the smaller chunks lose.

    Reports: The Chunk Count, How many of the 12 Expected Facts appear in
    the Top-3 Chunks, and How many Grounded Answers contain the Fact. The
    Rejection Threshold is Switched Off here (Set to -1), so the Result
    measures the Chunking only.

    Args:
        ev: The policy_eval DataFrame.
    """

    small = rag.build_collection(200, 30)
    n_chunks = len(rag.load_policy_chunks(200, 30))
    ans = ev[ev["expected_file"] != ""]
    in_top3 = 0
    for r in ans.itertuples():
        top3 = rag.retrieve(r.question, k=3, collection=small)
        if any(norm(r.expected_fact) in norm(c["text"]) for c in top3):
            in_top3 += 1

    mock_llm.reset()
    llm_client.reset_stats()
    in_answer = sum(norm(r.expected_fact) in norm(
        rag.answer(r.question, -1.0, True, small)["answer"]) for r in ans.itertuples())

    print("\nRebuild with (size=200, overlap=30):")
    print(f"   (i) Chunk Count: {n_chunks}")
    print(f"  (ii) Expected Corrected Facts in the Top-3 Chunks: {in_top3} of {len(ans)}")
    print(f" (iii) Grounded Answers containing the Expected Fact: {in_answer} of {len(ans)}")


# ======================================================================
# 5. MAIN
# ======================================================================
def main():
    """Run Parts (a) to (e) of Task-4 in Order."""

    print(f"===== PART-D - TASK-4 : RETRIEVAL-AUGMENTED POLICY ASSISTANT EVALUATION - REPORTS =====")

    # --- Load Policy Evaluation 16 Questions ---
    ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)

    # --- (a). Chunk ---
    print(f"\n\n===== Task-4.(a) : CHUNK - REPORT =====")
    report_chunks()

    # --- (b). Embed & Store ---
    print(f"\n\n===== Task-4.(b) : EMBED & STORE - REPORT =====")
    # --- Choose Embedding Function - Half-Part of (b) Embed & Store ---
    _, embedder_name = rag.get_embedding_function()
    print("\nEmbedding Function Used:", embedder_name)
    collection = rag.build_collection(400, 60)

    # --- (c). Evaluate Retrieval ---
    print(f"\n\n===== Task-4.(c) : EVALUATE RETRIEVAL - REPORT =====")
    rows = evaluate_retrieval(ev, collection)

    # --- (d). Calibrate & Ground ---
    print(f"\n\n===== Task-4.(d) : CALIBRATE & GROUND - REPORT =====")
    threshold = choose_threshold(rows)
    grounded = run_answers(rows, threshold, collection, grounded=True)
    ungrounded = run_answers(rows, threshold, collection, grounded=False)
    report_answers(rows, grounded, ungrounded)
    save_csv(rows, grounded, ungrounded)

    # --- (e). Chunk Size Experiment ---
    print(f"\n\n===== Task-4.(e) : CHUNK SIZE EXPERIMENT - REPORT =====")
    chunk_size_experiment(ev)


if __name__ == "__main__":
    main()