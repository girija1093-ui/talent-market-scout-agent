"""
config.py - one place for settings and for building the Gemini chat model.

Why this file exists:
- Every other module imports settings from here instead of reading os.environ directly.
- Secrets come from the .env file (never from source code).
- build_llm() means every node creates the model the same way (same model name,
  temperature, timeout and retry policy).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

# override=True: values in .env win over old system environment variables.
# This prevents a stale Windows GOOGLE_API_KEY from silently being used instead.
load_dotenv(override=True)

PLACEHOLDER_MARKERS = ("your_", "_here")


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or still a placeholder."""


def _is_missing(value: str | None) -> bool:
    if value is None or value.strip() == "":
        return True
    return any(marker in value for marker in PLACEHOLDER_MARKERS)


def _optional_float(value: str | None) -> float | None:
    """Blank or missing -> None; otherwise convert to float."""
    if value is None or value.strip() == "":
        return None
    return float(value)


def mask_secret(value: str | None) -> str:
    """Show only the first 4 and last 4 characters, so keys never appear in logs."""
    if not value:
        return "<not set>"
    if len(value) <= 10:
        return "****"
    return f"{value[:4]}...{value[-4:]}"


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    gemini_model: str
    gemini_fallback_model: str
    llm_temperature: float | None  # None = use the model's own default
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_default_country: str
    http_timeout_seconds: int
    log_level: str

    def require_gemini(self) -> None:
        if _is_missing(self.google_api_key):
            raise ConfigError(
                "GOOGLE_API_KEY is missing or still a placeholder in .env. "
                "Create a key at https://aistudio.google.com/apikey and paste it into .env."
            )

    def require_adzuna(self) -> None:
        missing = [
            name
            for name, value in (
                ("ADZUNA_APP_ID", self.adzuna_app_id),
                ("ADZUNA_APP_KEY", self.adzuna_app_key),
            )
            if _is_missing(value)
        ]
        if missing:
            raise ConfigError(
                f"{', '.join(missing)} missing or still a placeholder in .env. "
                "Register at https://developer.adzuna.com/ to get them."
            )

    def adzuna_configured(self) -> bool:
        return not (_is_missing(self.adzuna_app_id) or _is_missing(self.adzuna_app_key))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Read settings once and cache them (cheap to call from anywhere)."""
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip(),
        llm_temperature=_optional_float(os.getenv("LLM_TEMPERATURE")),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
        adzuna_default_country=os.getenv("ADZUNA_DEFAULT_COUNTRY", "in").strip().lower(),
        http_timeout_seconds=int(os.getenv("HTTP_TIMEOUT_SECONDS", "20")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


def setup_logging() -> None:
    """
    Readable logs without noise or leaks.
    - Third-party libraries are set to WARNING: the Google SDK prints an INFO line on
      every call, and urllib3 at DEBUG would print full request URLs, which for Adzuna
      contain app_key. WARNING keeps secrets out of the logs.
    """
    import logging

    logging.basicConfig(level=get_settings().log_level, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "google", "urllib3", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_llm(model: str | None = None, temperature: float | None = None):
    """
    Create the Gemini chat model used by every LLM node.

    - temperature is only sent if you set one. Newer Gemini models (3.5 Flash-Lite,
      3.6+ Flash, Gemini 4) use fixed sampling and ignore it, so by default we leave
      it out. Consistency comes from structured output + deterministic Python maths.
    - max_retries=3 = the library retries transient errors (e.g. 503) with backoff.
    - Then a fallback model (GEMINI_FALLBACK_MODEL) takes over the same call
      (added after live runs hit "503 model is experiencing high demand").
    - timeout = never hang forever on a network problem.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    settings.require_gemini()

    kwargs = {}
    chosen_temperature = settings.llm_temperature if temperature is None else temperature
    if chosen_temperature is not None:
        kwargs["temperature"] = chosen_temperature

    primary_name = model or settings.gemini_model
    primary = ChatGoogleGenerativeAI(
        model=primary_name,
        google_api_key=settings.google_api_key,
        max_retries=3,   # transient 503 "high demand" / 429 are retried with backoff by the library
        timeout=60,
        **kwargs,
    )
    fallback_name = settings.gemini_fallback_model
    if model or not fallback_name or fallback_name == primary_name:
        return primary
    # If the primary model still fails (overloaded, quota, malformed output), the SAME call is
    # re-run on the fallback model. with_fallbacks() keeps with_structured_output() and
    # bind_tools() working, so no node needs to change.
    fallback = ChatGoogleGenerativeAI(
        model=fallback_name,
        google_api_key=settings.google_api_key,
        max_retries=2,
        timeout=60,
        **kwargs,
    )
    return primary.with_fallbacks([fallback])
