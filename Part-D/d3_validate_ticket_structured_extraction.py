"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

d3_validate_ticket_structured_extraction.py  --  Part-D, Task-3: Validated Extraction with Retry
============================================================================
Purpose : Turn each of the 150 Tickets into a Validated TicketRecord.
          1. Show what Pydantic does with Three Hand-Made inputs.
          2. Build the Chain   prompt | llm_step | PydanticOutputParser
          3. Process all 150 Tickets in File Order. When Parsing Fails, retry
             up to 2 times, each time appending the Model's bad reply and a
             message starting "VALIDATION ERROR:".
          4. A Ticket that still Fails is recorded as manual_review; the run
             never Crashes.
Reads   : data/raw/tickets.csv
Writes  : outputs/ticket_extractions.jsonl
          (ticket_id, status, attempts, record or null)
Run     : python PART-D/d3_validate_ticket_structured_extraction.py
"""


import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


import llm_client
import mock_llm


# ======================================================================
# 1. BASIC CONFIGURATION
# ====================================================================
MAX_RETRIES = 2                                   # Retries after the first attempt
CATEGORIES = ("billing", "signal", "plan_change", "cancellation", "other")
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}
LAST = {"reply": ""}                              # The most recent raw model reply

SYSTEM_PROMPT = (
    "TICKET EXTRACTOR. You read One Customer Support Ticket and extract a Record. "
    "Reply with one JSON object only, following the Format instructions below. "
    "Use Urgency 1 (Low) to 5 (Critical), and Category Other if No category fits.\n\n"
    "{format_instructions}"
)


# ======================================================================
# 2. PYDANTIC MODEL FOR THE TICKET RECORD 
# ======================================================================
class TicketRecord(BaseModel):
    """The Structured Record we want from every Ticket."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def show_pydantic_behaviour():
    """Print what Pydantic does with three hand-made inputs.

    1. Urgency given as the text "3"  -> Converted to the Integer 3
    2. urgency=9                      -> ValidationError (Above the Maximum of 5)
    3. category="refund"              -> ValidationError (Not in the allowed List)
    Each Error prints the Field Name and the Error type.
    """

    print("Pydantic Demonstration with 3 Hand-Made Inputs:")
    ok = TicketRecord(subscriber_id="TP00001", category="billing",
                      urgency="3", wants_refund=False)
    print(f"  1. Urgency = '3'(Type - string/text) converted to --> {ok.urgency!r} (Type - {type(ok.urgency).__name__})")

    cases = [("2. urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
             ("3. category='refund'", dict(category="refund", urgency=3, wants_refund=False))]
    for label, kwargs in cases:
        try:
            TicketRecord(**kwargs)
        except ValidationError as err:
            for e in err.errors():
                print(f"  {label} raises --> ValidationError -> Field: {e['loc'][0]} | Type: {e['type']}")


# ======================================================================
# 3. LLM CALLS AND CHAIN
# ======================================================================
def llm_step(prompt_value):
    """Turn a LangChain Prompt value into API messages, Call the Model, return its text.

    The Raw reply is also stored in LAST so the Retry Loop can send it back
    to the Model and the Report can Classify the kind of Failure.

    Args:
        prompt_value: The ChatPromptValue produced by the Prompt Template.
    """

    messages = [{"role": ROLE_MAP[m.type], "content": m.content}
                for m in prompt_value.to_messages()]
    LAST["reply"] = llm_client.call_llm(messages)
    return LAST["reply"]


def build_chain():
    """Build the chain: prompt | llm_step | PydanticOutputParser.

    - The System Message starts with TICKET EXTRACTOR and Carries the
      Parser's Format instructions (Inserted with .partial).
    - The Human Message is exactly the Ticket text, with No Prefix or Suffix.
    - An Optional "history" slot holds the Bad reply and the VALIDATION ERROR
      message on retries; on the First attempt it is empty.
    """

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{ticket}"),
        ("placeholder", "{history}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    return prompt | llm_step | parser


# =====================================================================
# 4. RETRY LOGIC AND REPORTING
# =====================================================================
def extract_ticket(chain, text):
    """Extract One Ticket, Retrying with Feedback when Validation Fails.

    After each Failure the Bad reply is appended as an Assistant Message,
    followed by a User Message "VALIDATION ERROR: <error text>".

    Args:
        chain: The Chain from build_chain().
        text: The Ticket text.

    Returns:
        (Record or None, Number of Attempts, First Bad reply or None)
    """

    history, first_bad = [], None
    for attempt in range(1, MAX_RETRIES + 2):             # 1 first attempt + 2 retries
        try:
            record = chain.invoke({"ticket": text, "history": history})
            return record, attempt, first_bad
        except OutputParserException as err:
            bad_reply = LAST["reply"]
            if first_bad is None:
                first_bad = bad_reply
            history = history + [AIMessage(content=bad_reply),
                                 HumanMessage(content=f"VALIDATION ERROR: {err}")]
    return None, MAX_RETRIES + 1, first_bad               # give up: manual review


def classify_failure(reply):
    """Name the kind of First-attempt Failure from the raw reply text.

    Args:
        reply: The Model's First (bad) reply.
    """

    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        if reply.startswith("I am unable"):
            return "Not Valid JSON: Unreadable Tickets"
        return "Not Valid JSON: Chatty Prose around the Record"
    if not isinstance(data, dict):
        return "Valid JSON but not an Object"
    if data.get("urgency") not in (1, 2, 3, 4, 5):
        return "Valid JSON, Schema break: Urgency Out of Range"
    if data.get("category") not in CATEGORIES:
        return "Valid JSON, Schema break: Category Outside the List"
    return "Valid JSON, Other Schema break"


# =====================================================================
# 5. MAIN
# =====================================================================
def main():
    """Run the demo, process all 150 tickets, write the JSONL file and print the report."""

    print(f"===== PART-D - TASK-3 : VALIDATED STRUCTURED EXTRACTION WITH RETRY AND GRACEFUL FAILURE - REPORTS =====")


    # --- (a). What Pydantic Does (The Three Hand-Made Inputs) ---
    print(f"\n\n===== Task-3.(a) : SHOW(WITH THREE HAND-MADE INPUTS) WHAT PYDANTIC DOES - REPORT =====\n")
    show_pydantic_behaviour()


    # --- (b). Set up the Environment(Load Tickets, Build Chain, Reset Counters) ---
    tickets = pd.read_csv("data/raw/tickets.csv")
    chain = build_chain()
    mock_llm.reset()
    llm_client.reset_stats()


    # --- (c). Process All 150 Tickets in File Order(Extract Valid Records, Retry on Validation Failure, Write the JSONL File) ---
    lines, statuses, failures, valid_records = [], Counter(), Counter(), []
    for row in tickets.itertuples():                       # file order
        record, attempts, first_bad = extract_ticket(chain, row.text)
        if first_bad is not None:
            failures[classify_failure(first_bad)] += 1
        if record is None:
            status = "manual_review"
        else:
            status = "valid_on_first_attempt" if attempts == 1 else "valid_after_one_retry"
            valid_records.append(record)
        statuses[status] += 1
        lines.append({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                      "record": json.loads(record.model_dump_json()) if record else None})


    # --- (d). Create the JSONL File and Write the Results of All 150 Tickets Processed ---
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")


    # --- (e). Print the OverallSummary Report ---
    print(f"\n\n===== Task-3.(b) : OVERALL SUMMARY OF TASK-3- REPORT =====")
    print(f"\n1. Built the Chain, Processed All the 150 Tickets, and Stored the Results in the JSONL File(outputs/ticket_extractions.jsonl)")
    print(f"\n2. Output-Save of this Task: Saved the Tickets processed results to outputs/ticket_extractions.jsonl. No.of Tickets processed & Written to the JSONL File: {len(tickets)}")
    print(f"\n3. Outcome Counts:", dict(statuses))
    print(f"\n4. First-attempt Failures:", sum(failures.values()))
    for kind, n in failures.most_common():
        print(f"   {n:>3}  {kind}")
    print(f"\n5. Rate-Limited Responses Recovered:", llm_client.STATS["rate_limited"])
    print(f"\n6. Among the {len(valid_records)} Valid Records: "
          f"\n  (i). 'wants_refund - true' Count = {sum(r.wants_refund for r in valid_records)}, "
          f"\n  (ii). Null 'subscriber_id' Count = {sum(r.subscriber_id is None for r in valid_records)}")


if __name__ == "__main__":
    main()