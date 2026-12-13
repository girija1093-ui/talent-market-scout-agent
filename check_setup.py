"""
check_setup.py - Day 1 Step 1: prove the environment and Gemini work.

Runs three small checks (about 3 cheap API calls):
  1. Plain call         : ChatPromptTemplate | Gemini -> text reply
  2. Structured output  : Gemini returns a validated Pydantic object
  3. Tool calling       : Gemini, bound to a @tool, decides to call it

Checks 2 and 3 are what the agent relies on, so they are verified before anything else.

Usage (inside the activated .venv):
    python check_setup.py
    python check_setup.py --list-models     # show models your key can use
"""

from __future__ import annotations

import argparse
import sys
import time

from pydantic import BaseModel, Field

from config import ConfigError, build_llm, get_settings, mask_secret


# --------------------------------------------------------------------------
# Friendly error messages: turn library exceptions into clear advice
# --------------------------------------------------------------------------
def explain_error(exc: Exception) -> str:
    from langchain_core.exceptions import (
        ModelAuthenticationError,
        ModelConnectionError,
        ModelNotFoundError,
        ModelPermissionDeniedError,
        ModelRateLimitError,
        ModelTimeoutError,
    )

    if isinstance(exc, ModelAuthenticationError):
        return "Invalid API key. Re-copy it from AI Studio into .env (no quotes, no spaces)."
    if isinstance(exc, ModelPermissionDeniedError):
        return "Key rejected for this model/project. Check the key's project in AI Studio."
    if isinstance(exc, ModelNotFoundError):
        return (
            "Model name not found. Run `python check_setup.py --list-models` and put a "
            "listed model in GEMINI_MODEL in .env."
        )
    if isinstance(exc, ModelRateLimitError):
        return (
            "Rate limit / quota exceeded (HTTP 429). Wait a minute, or check your limits "
            "at https://aistudio.google.com/rate-limit (daily quota resets at midnight Pacific)."
        )
    if isinstance(exc, (ModelTimeoutError, ModelConnectionError)):
        return "Network problem or timeout. Check your internet / VPN / firewall and retry."
    return f"Unexpected error: {type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# Check 1: plain call through a ChatPromptTemplate
# --------------------------------------------------------------------------
def check_plain_call(llm) -> str:
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a connection test. Follow instructions exactly."),
            ("human", "Reply with exactly this text and nothing else: {token}"),
        ]
    )
    chain = prompt | llm  # LCEL: prompt output is piped into the model
    reply = chain.invoke({"token": "CONNECTION_OK"})
    text = reply.text.strip()  # .text joins the text parts of the reply
    if "CONNECTION_OK" not in text:
        raise AssertionError(f"Model answered, but not as instructed: {text!r}")
    return text


# --------------------------------------------------------------------------
# Check 2: structured output with a Pydantic model
# --------------------------------------------------------------------------
class ParsedRequest(BaseModel):
    """Tiny preview of what the intake node will do later."""

    role: str = Field(description="Job role being hired for")
    city: str = Field(description="City of the job")
    country: str = Field(description="Country of the job")


def check_structured_output(llm) -> ParsedRequest:
    structured_llm = llm.with_structured_output(ParsedRequest)
    result = structured_llm.invoke("Hiring request: Data Scientists in Pune, India.")
    if not isinstance(result, ParsedRequest):
        raise AssertionError(f"Expected ParsedRequest, got {type(result).__name__}")
    return result


# --------------------------------------------------------------------------
# Check 3: tool calling with @tool + bind_tools
# --------------------------------------------------------------------------
def check_tool_calling(llm) -> dict:
    from langchain_core.tools import tool

    @tool
    def count_letters(word: str) -> int:
        """Count how many letters are in a word."""
        return len(word)

    llm_with_tools = llm.bind_tools([count_letters])
    reply = llm_with_tools.invoke("Use the tool to count the letters in the word 'LangGraph'.")
    if not reply.tool_calls:
        raise AssertionError(f"Model did not request a tool call. Reply: {reply.text!r}")
    call = reply.tool_calls[0]  # {'name': ..., 'args': {...}, 'id': ...}
    # We execute the tool ourselves - the model only REQUESTS the call.
    result = count_letters.invoke(call["args"])
    return {"name": call["name"], "args": call["args"], "tool_result": result}


# --------------------------------------------------------------------------
def list_models() -> None:
    from google import genai

    settings = get_settings()
    settings.require_gemini()
    client = genai.Client(api_key=settings.google_api_key)
    print("Models available to your key that support generateContent:\n")
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            print("  -", m.name.replace("models/", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check environment + Gemini setup.")
    parser.add_argument("--list-models", action="store_true", help="List available Gemini models")
    args = parser.parse_args()

    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 11):
        print("[FAIL] Python 3.11+ is required. Install Python 3.12 and recreate .venv.")
        return 1

    try:
        settings = get_settings()
        settings.require_gemini()
    except ConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"Gemini key : {mask_secret(settings.google_api_key)}")
    print(f"Model      : {settings.gemini_model}")
    print(
        "Adzuna     : "
        + ("configured" if settings.adzuna_configured() else "NOT configured yet (needed in Step 4)")
    )
    print("-" * 60)

    if args.list_models:
        try:
            list_models()
            return 0
        except Exception as exc:  # noqa: BLE001 - show any failure to the user
            print(f"[FAIL] Could not list models: {exc}")
            return 1

    llm = build_llm()
    checks = [
        ("1. Plain call (ChatPromptTemplate)", check_plain_call),
        ("2. Structured output (Pydantic)", check_structured_output),
        ("3. Tool calling (@tool + bind_tools)", check_tool_calling),
    ]

    failures = 0
    for name, fn in checks:
        start = time.perf_counter()
        try:
            result = fn(llm)
            elapsed = time.perf_counter() - start
            print(f"[PASS] {name}  ({elapsed:.1f}s)\n       -> {result!r}")
        except AssertionError as exc:
            failures += 1
            print(f"[FAIL] {name}\n       -> {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {name}\n       -> {explain_error(exc)}")

    print("-" * 60)
    if failures == 0:
        print("ALL CHECKS PASSED - Gemini is ready for the agent.")
        return 0
    print(f"{failures} check(s) failed. Paste this whole output back to your mentor.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
