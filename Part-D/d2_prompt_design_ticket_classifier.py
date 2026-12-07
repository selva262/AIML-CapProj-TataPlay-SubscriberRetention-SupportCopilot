"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

d2_prompt_design_ticket_classifier.py  --  Part-D, Task-2: Prompt Design and Few-Shot Classification
=======================================================================================
Purpose : Classify the 146 readable Tickets with Three System Prompts
          (Weak, Strong Zero-Shot, Few-Shot) using a LangChain --> "Chain
              Prompt | llm_step | StrOutputParser()"
          and Compare Valid-Label Counts and Accuracy.
Reads   : data/raw/tickets.csv, data/raw/few_shot_examples.csv
Writes  : outputs/ticket_classification.csv
          (ticket_id, true_category, zero_shot, few_shot)
Run     : python PART-D/d2_prompt_design_ticket_classifier.py
"""


import os
import sys
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import llm_client
import mock_llm


# ======================================================================
# 1. BASIC CONFIGURATION
# =====================================================================
LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}

WEAK_PROMPT = "TICKET CLASSIFIER. Classify the ticket."

ZERO_SHOT_PROMPT = (
    "TICKET CLASSIFIER. You are a Support-Desk Assistant for a Satellite TV and Broadband Company. "
    "Your Task is to Classify each Customer message into exactly One Category. "
    "The allowed Labels are: billing, signal, plan_change, cancellation. "
    "Respond with only the Label, in Lower case, and Nothing else. "
    "Do not Create any New Labels."
)


# ======================================================================
# 2. PROMPT DESIGN AND CHAIN
# =====================================================================
def build_few_shot_prompt(examples):
    """Return the Strong Prompt plus the Labelled Examples.

    Each Example is Written in the exact Form the Mock reads:
        Ticket: <text>
        Label: <label>

    Args:
        examples: DataFrame with Columns Text and Label (13 Rows).
    """

    shots = "\n\n".join(f"Ticket: {row.text}\nLabel: {row.label}"
                        for row in examples.itertuples())
    return ZERO_SHOT_PROMPT + "\n\nExamples:\n\n" + shots


# ======================================================================
# 3. LLM CALLS AND CHAIN
# =====================================================================
def llm_step(prompt_value):
    """Turn a LangChain Prompt value into API Messages, Call the Model, return its text.

    Each LangChain Message has .type ("system", "human" or "ai") and
    .content; the API wants the Roles "system", "user" and "assistant".

    Args:
        prompt_value: The ChatPromptValue produced by the Prompt Template.
    """

    messages = [{"role": ROLE_MAP[m.type], "content": m.content}
                for m in prompt_value.to_messages()]
    return llm_client.call_llm(messages)


def build_chain():
    """Build the Chain: Prompt Template | llm_step | StrOutputParser.

    The System Prompt is a Variable and the Human Message is exactly the
    Ticket text, nothing more.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{ticket}"),
    ])
    return prompt | llm_step | StrOutputParser()


# =====================================================================
# 4. CLASSIFY AND SCORE
# ====================================================================
def classify_all(chain, system_prompt, tickets):
    """Run every Ticket through the Chain with One System Prompt.

    The Mock's Call Counter and the Client's Statistics are Reset First, so
    each run is Independent and Reproducible.

    Args:
        chain: The Chain from build_chain().
        system_prompt: The System Message to use.
        tickets: DataFrame with a Text Column.

    Returns:
        (List of raw Model Outputs, Number of Rate Limits the Client recovered from)
    """

    mock_llm.reset()
    llm_client.reset_stats()
    outputs = [chain.invoke({"system_prompt": system_prompt, "ticket": text}).strip()
               for text in tickets["text"]]
    return outputs, llm_client.STATS["rate_limited"]


def score(name, outputs, tickets, recovered):
    """Print the Number of Valid Labels, the Accuracy and the Recovered Rate Limits.

    Args:
        name: Label for the Printout.
        outputs: Raw Model Outputs, One per Ticket.
        tickets: DataFrame with a true_category Column.
        recovered: Number of Rate-Limited Calls the Client recovered from.
    """

    valid = sum(o in LABELS for o in outputs)
    correct = sum(o == t for o, t in zip(outputs, tickets["true_category"]))
    print(f"{name:<10}Prompt --> Valid Labels: {valid}/{len(outputs)} | "
          f"Correct(Accuracy against true_category Labels): {correct}/{valid} ({correct / len(outputs) * 100:.2f}%) | "
          f"Rate-Limits Recovered: {recovered}")


# =====================================================================
# 5. MAIN
# ====================================================================
def main():
    """Run the Three Prompts, Print the Comparison and Write the CSV."""

    print(f"===== PART-D - TASK-2 : PROMPT DESIGN & FEW-SHOT CLASSIFICATION - REPORTS =====")


    # --- (a). Load and Prepare the Data ---
    print(f"\n\n===== Task-2.(a) : LOAD AND PREPARE THE DATA - REPORT =====\n")
    tickets = pd.read_csv("data/raw/tickets.csv")
    tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    print("Readable Tickets Count:", len(tickets))                       # expect 146

    examples = pd.read_csv("data/raw/few_shot_examples.csv")
    chain = build_chain()


    # --- (b.1). Run the Three Prompts (Weak, Zero-Shot, Few-Shot) ---
    weak, rl_weak = classify_all(chain, WEAK_PROMPT, tickets)
    zero, rl_zero = classify_all(chain, ZERO_SHOT_PROMPT, tickets)
    few, rl_few = classify_all(chain, build_few_shot_prompt(examples), tickets)


    # --- (b.2). Score each Prompt (Valid Labels, Accuracy, Rate Limits Recovered) ---
    print(f"\n\n===== Task-2.(b) : SCORE EACH PROMPT (VALID LABELS, ACCURACY, RATE LIMITS RECOVERED) - REPORT =====")
    print()
    score("1. Weak", weak, tickets, rl_weak)
    score("2. Zero-Shot", zero, tickets, rl_zero)
    score("3. Few-Shot", few, tickets, rl_few)


    # --- (c). Save the Results to File ---
    print("\n\n===== Task-2.(c) : SAVE THE OUTPUT RESULTS TO FILE - REPORT =====")
    result = pd.DataFrame({"ticket_id": tickets["ticket_id"],
                           "true_category": tickets["true_category"],
                           "zero_shot": zero, "few_shot": few})
    os.makedirs("outputs", exist_ok=True)
    result.to_csv("outputs/ticket_classification.csv", index=False)
    print(f"\nOutput-Save of this Task: Saved the results to 'outputs/ticket_classification.csv'. No.of Rows written to the CSV File: {len(result)} rows")


    # --- (d). Show the 4 Tickets Few-Shot still gets Wrong ---
    print("\n\n===== Task-2.(d) : SHOW THE 4 TICKETS THAT FEW-SHOT STILL GETS WRONG - REPORT =====")
    wrong = result[result["few_shot"] != result["true_category"]]
    print(f"\nNo. of Tickets, the Few-Shot Prompt still gets Wrong: {len(wrong)}\n")
    texts = tickets.set_index("ticket_id")["text"]
    for row in wrong.itertuples():
        print(f"  {row.ticket_id} | true={row.true_category} | predicted={row.few_shot} | {texts[row.ticket_id]}")

    

if __name__ == "__main__":
    main()