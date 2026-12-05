"""
d4_rag_eval.py  --  Part D, Task 4: Evaluate the retrieval-augmented assistant
==============================================================================
Purpose : (a) chunk counts, (c) retrieval accuracy and keyword baseline,
          (d) choose a rejection threshold and compare grounded vs ungrounded
              answers, (e) rebuild with smaller chunks (200/30) and compare.
Reads   : data/policies/*.txt, data/raw/policy_eval.csv
Writes  : outputs/rag_eval.csv
          (question, expected_file, top1_source, top1_similarity, hit_at_3,
           grounded_answer, ungrounded_answer)
Run     : python PART-D/d4_rag_eval.py   (first run downloads the embedding model)
"""

import os
import re
import sys
from pathlib import Path

import pandas as pd

# --- make the project root importable and the working directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import mock_llm
import llm_client
import rag


def norm(text):
    """Lower-case a text and collapse all whitespace (so line breaks inside a chunk do not matter)."""
    return " ".join(text.split()).lower()


# ----------------------------------------------------------------------
# (a) CHUNKING
# ----------------------------------------------------------------------
def report_chunks():
    """Print how many chunks each policy file produces with size=400, overlap=60."""
    counts = {name: len(rag.chunk_text(text)) for name, text in rag.load_policy_texts().items()}
    print("(a) chunks per file (400/60):")
    for name, n in counts.items():
        print(f"   {name:<34} {n}")
    print("   total:", sum(counts.values()))


# ----------------------------------------------------------------------
# (c) RETRIEVAL EVALUATION AND KEYWORD BASELINE
# ----------------------------------------------------------------------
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
    """Retrieve for every question; return a list of dicts and print the summary.

    Prints: top-3 and top-1 file hits for the 12 answerable questions, the
    top-1 similarity ranges for answerable and unanswerable questions, and
    the keyword baseline accuracy.

    Args:
        ev: the policy_eval DataFrame.
        collection: the ChromaDB collection to search.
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

    print("\n(c) retrieval on the 12 answerable questions:")
    print(f"   correct file in top 3: {hit3} of {len(ans)}   |   top-1 file correct: {hit1} of {len(ans)}")
    print(f"   answerable top-1 similarity: {min(sims_a):.3f} to {max(sims_a):.3f} "
          f"(mean {sum(sims_a) / len(sims_a):.3f})")
    print("   unanswerable top-1 similarities:")
    for x in unans:
        print(f"      {x['top1_similarity']:+.3f}  {x['question']}")
    print(f"   keyword baseline top-1 correct: {kw} of {len(ans)}")
    return rows


# ----------------------------------------------------------------------
# (d) THRESHOLD, GROUNDED AND UNGROUNDED ANSWERS
# ----------------------------------------------------------------------
def choose_threshold(rows):
    """Return the midpoint between the lowest answerable and the highest unanswerable top-1 similarity.

    Also prints the margin (the width of the gap between the two ranges).

    Args:
        rows: the list returned by evaluate_retrieval().
    """
    low_ans = min(x["top1_similarity"] for x in rows if x["expected_file"])
    high_un = max(x["top1_similarity"] for x in rows if not x["expected_file"])
    threshold = round((low_ans + high_un) / 2, 3)
    print(f"\n(d) lowest answerable {low_ans:.3f} | highest unanswerable {high_un:.3f} "
          f"| gap {low_ans - high_un:+.3f} | chosen threshold {threshold}")
    if low_ans <= high_un:
        print("   WARNING: the ranges overlap, so no threshold separates them cleanly. Report this.")
    return threshold


def run_answers(rows, threshold, collection, grounded):
    """Answer all 16 questions with the grounded or the ungrounded prompt.

    The mock's call counter is reset first, so the run is reproducible.

    Args:
        rows: the list returned by evaluate_retrieval().
        threshold: the rejection threshold (used only when grounded).
        collection: the ChromaDB collection.
        grounded: True for the grounded prompt, False for the ungrounded one.

    Returns:
        A list of answer strings, in question order.
    """
    mock_llm.reset()
    llm_client.reset_stats()
    return [rag.answer(x["question"], threshold, grounded, collection)["answer"] for x in rows]


def report_answers(rows, grounded_answers, ungrounded_answers):
    """Print how many grounded answers contain the expected fact and how many fallbacks were given."""
    ans = [(x, g) for x, g in zip(rows, grounded_answers) if x["expected_file"]]
    un = [g for x, g in zip(rows, grounded_answers) if not x["expected_file"]]
    ok = sum(norm(x["expected_fact"]) in norm(g) for x, g in ans)
    fb = sum(g == rag.FALLBACK for g in un)
    print(f"   grounded answers containing the expected fact: {ok} of {len(ans)}")
    print(f"   unanswerable questions given the fallback sentence: {fb} of {len(un)}")
    print(f"   distinct ungrounded answers across all 16 questions: {len(set(ungrounded_answers))}")
    print(f"   ungrounded answer: {ungrounded_answers[0]}")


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
    print("\nsaved outputs/rag_eval.csv:", len(out), "rows")


# ----------------------------------------------------------------------
# (e) CHUNK SIZE EXPERIMENT
# ----------------------------------------------------------------------
def chunk_size_experiment(ev):
    """Rebuild with size=200, overlap=30 and measure what the smaller chunks lose.

    Reports: the chunk count, how many of the 12 expected facts appear in
    the top-3 chunks, and how many grounded answers contain the fact. The
    rejection threshold is switched off here (set to -1), so the result
    measures the chunking only.

    Args:
        ev: the policy_eval DataFrame.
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

    print("\n(e) chunk size 200 / overlap 30:")
    print(f"   chunks: {n_chunks}")
    print(f"   expected fact in the top-3 chunks: {in_top3} of {len(ans)}")
    print(f"   grounded answers containing the fact: {in_answer} of {len(ans)}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    """Run parts (a) to (e) of Task 4 in order."""
    ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
    _, embedder_name = rag.get_embedding_function()
    print("embedding function used:", embedder_name)

    report_chunks()
    collection = rag.build_collection(400, 60)
    rows = evaluate_retrieval(ev, collection)

    threshold = choose_threshold(rows)
    grounded = run_answers(rows, threshold, collection, grounded=True)
    ungrounded = run_answers(rows, threshold, collection, grounded=False)
    report_answers(rows, grounded, ungrounded)
    save_csv(rows, grounded, ungrounded)

    chunk_size_experiment(ev)


if __name__ == "__main__":
    main()