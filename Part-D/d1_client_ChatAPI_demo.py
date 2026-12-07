"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

d1_client_demo.py  --  Part-D, Task-1: demonstrate llm_client.py
================================================================
Purpose : Show, with the counters reset before each demo, that
          (a) A missing Authorization Header gives 401 and a Wrong URL gives 404,
          (b) max_tokens=3 returns finish_reason "length",
          (c) The Model has No Memory unless earlier turns are Sent again,
          (d) 30 Calls in a Loop meet exactly 3 Rate Limits that the Retry
              recovers from, using 33 Calls to post() in total.
Reads   : Nothing
Writes  : Nothing(Prints the Results to the Terminal, Manually Copy-Paste the Output to README.md)
Run     : python PART-D/d1_client_demo.py
"""


import os
import sys
from pathlib import Path


# --- Make the Project Root Importable and the Working Directory ---
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


import llm_client
import mock_llm


SIMPLE = [{"role": "user", "content": "Hello"}]


def demo_error_codes():
    """(a) Send a Request with No Authorization Header, then One to a Wrong URL."""

    mock_llm.reset()
    payload = {"model": llm_client.MODEL, "messages": SIMPLE}
    no_auth = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"},
                            json=payload)
    mock_llm.reset()
    wrong_url = mock_llm.post("https://example.com/wrong",
                              headers={"Authorization": "Bearer test"}, json=payload)
    print(f"1. No Authorization Header - Status Code --> {no_auth.status_code}")
    print(f"\n2. Wrong URL - Status Code --> {wrong_url.status_code}")


def demo_length():
    """(b) Ask for max_tokens=3 and Show that the Reply is Cut-Off."""

    mock_llm.reset()
    out = llm_client.call_llm_detailed(SIMPLE, max_tokens=3)
    print(f"\n1. max_tokens=3 --> finish_reason: {out['finish_reason']}") 
    print(f"\n2. Text: {repr(out['text'])}")


def demo_no_memory():
    """(c) The Same Question with and without the Earlier Turns."""

    question = {"role": "user", "content": "What is my name?"}

    mock_llm.reset()
    alone = llm_client.call_llm([question])

    mock_llm.reset()
    with_history = llm_client.call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        question,
    ])
    print(f"1. Asking Question 'What is my name?' alone without Earlier Turn Response provides Output as --> {alone}")
    print(f"\n2. Sending Earlier Turn Response 'My name is Asha.' plus an Assistant Reply in the Same Message provides Output as --> {with_history}")


def demo_rate_limit():
    """(d) 30 Simple Calls after a Reset: Expect 3 Recovered Rate Limits and 33 Posts."""

    mock_llm.reset()
    llm_client.reset_stats()
    for _ in range(30):
        llm_client.call_llm(SIMPLE)
    print(f"1. Simple Calls Requested: 30") 
    print(f"\n2. Rate-Limits Recovered: {llm_client.STATS['rate_limited']}")
    print(f"\n3. Total Calls to Post(): {mock_llm._state['calls']}")



def main():
    """Run the Four Demonstrations in Order."""

    print(f"===== PART-D - TASK-1 : 'RELIABILE CLIENT FOR CHAT API' DEMONSTRATION - REPORTS =====")

    # --- (a). Error Codes - Demo ---
    print(f"\n\n===== Task-1.(a) : 'ERROR CODES' DEMO - REPORT =====\n")
    demo_error_codes()

    # --- (b). Response Length - Demo ---
    print(f"\n\n===== Task-1.(b) : 'MODEL'S RESPONSE(REPLY) TEXT LENGTH' DEMO - REPORT =====\n")
    demo_length()

    # --- (c). No Memory - Demo ---
    print(f"\n\n===== Task-1.(c) : 'NO MEMORY FOR MODEL' DEMO - REPORT =====\n")
    demo_no_memory()

    # --- (d). Rate Limit - Demo ---
    print(f"\n\n===== Task-1.(d) : 'RATE LIMITED RESPONSES' DEMO - REPORT =====\n")
    demo_rate_limit()


if __name__ == "__main__":
    main()