"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

llm_client.py  --  A Reliable Client for the Chat-Completion API
================================================================
Purpose : One Function, call_llm(), that every Part-D Script uses to Talk to
          the Model. It handles Headers, Payload, Status Codes, Retries and
          Truncation Notes.
Default : Calls the Offline Mock (mock_llm.post). No API Key, No Network, No Cost.
Live    : Set the Environment Variable LLM_MODE=live to use a Real Endpoint
          instead. The API key is read from the Environment Variable
          LLM_API_KEY and is Never Written in Code.
Rules   : Retry ONLY on 429, at most 3 Retries, waiting BASE_DELAY * 2**n
          before retry number n (n = 0, 1, 2); Raise a Clear Error, without
          retrying, on 400, 401 and 404.
"""


import os
import time

import mock_llm


# ======================================================================
# 1. BASIC CONFIGURATION
# =====================================================================
MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05            # seconds; the waits are 0.05, 0.10, 0.20
MAX_RETRIES = 3
TIMEOUT = 30                 # seconds, only meaningful for live calls
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


# Counters for the README: How many Rate Limits we recovered from, and
# How many replies were cut off. Call reset_stats() before each independent run.
STATS = {"rate_limited": 0, "truncated": 0}


class LLMError(Exception):
    """Raised when the API Call Fails in a way that Retrying Cannot Fix."""


def reset_stats():
    """Set the Recovered-Rate-Limit and Truncation Counters back to Zero."""

    STATS["rate_limited"] = 0
    STATS["truncated"] = 0


def _is_live():
    """Return True when the Environment Variable LLM_MODE is set to 'live'."""

    return os.environ.get("LLM_MODE", "mock").strip().lower() == "live"


def _api_key(live):
    """Return the API Key to put in the Authorization Header.

    Mock mode accepts any Non-Empty text. Live mode reads the real key from
    the LLM_API_KEY Environment Variable (Never from the Code).

    Args:
        live: True if running against a Real Endpoint.
    """

    if not live:
        return "offline-mock"
    key = os.environ.get("LLM_API_KEY", "").strip()
    if not key:
        raise LLMError("LLM_MODE=live needs the LLM_API_KEY Environment Variable.")
    return key


def _send(headers, payload, live):
    """Send One Request, either to the Mock or to the Real Endpoint.

    Args:
        headers: Dict of HTTP headers.
        payload: Dict with Model, Messages, Temperature, max_tokens.
        live: True to use requests.post against the Real URL.

    Returns:
        A Response Object with .status_code and .json().
    """

    if live:
        import requests                       # only needed in live mode
        return requests.post(LIVE_URL, headers=headers, json=payload, timeout=TIMEOUT)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload, timeout=TIMEOUT)


def _error_text(resp):
    """Pull a Readable Message out of an Error Response(or Return '')."""

    try:
        return resp.json()["error"]["message"]
    except Exception:
        return ""


def call_llm_detailed(messages, temperature=0.0, max_tokens=300):
    """Call the Model and Return both the Text and the Finish Reason.

    Behaviour by status code:
      200 -> Return the reply
      429 -> Wait BASE_DELAY * 2**n, then Retry(atmost 3 Retries)
      400, 401, 404 (and anything else) -> Raise LLMError immediately

    If finish_reason is "length", the Reply was Cut Off by max_tokens; this
    is Noted (printed and counted in STATS["truncated"]).

    Args:
        messages: List of {"role": ..., "content": ...} Dicts.
        temperature: Sampling Temperature (0.0 = Most Deterministic).
        max_tokens: The Longest Reply we accept.

    Returns:
        {"text": str, "finish_reason": "stop" or "length"}.
    """

    live = _is_live()
    headers = {"Authorization": f"Bearer {_api_key(live)}",
               "Content-Type": "application/json"}
    payload = {"model": MODEL, 
               "messages": messages,
               "temperature": temperature, 
               "max_tokens": max_tokens
               }

    for n in range(MAX_RETRIES + 1):                     # attempt 0 + up to 3 retries
        resp = _send(headers, payload, live)

        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            if finish == "length":
                STATS["truncated"] += 1
                print(f"*** [llm_client] Note: Reply was Cut-Off (finish_reason='length')")
            return {"text": choice["message"]["content"], "finish_reason": finish}

        if resp.status_code == 429:
            if n == MAX_RETRIES:
                raise LLMError("Rate Limited (429): Gave up after 3 retries.")
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** n)              # 0.05, 0.10, 0.20 seconds
            continue

        # 400, 401, 404 or anything unexpected: do not retry
        raise LLMError(f"API Error {resp.status_code}: {_error_text(resp)}")

    raise LLMError("Unreachable: Retry Loop ended without a Result.")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the Model and Return just the Reply Text.

    This is the function the rest of the project uses. See
    call_llm_detailed() for the retry and error rules.

    Args:
        messages: List of {"role": ..., "content": ...} Dicts.
        temperature: Sampling Temperature (default 0.0).
        max_tokens: The Longest Reply we accept (default 300).
    """
    return call_llm_detailed(messages, temperature, max_tokens)["text"]