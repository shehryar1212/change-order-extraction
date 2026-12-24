from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

from .prompts import SYSTEM_PROMPT, build_user_prompt


class LLMConfigurationError(RuntimeError):
    pass


class LLMExtractionError(RuntimeError):
    pass


def _client() -> tuple[OpenAI, str, int]:
    load_dotenv()
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    if not api_key:
        raise LLMConfigurationError(
            "LLM_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
        )
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout), model, retries


def extract_candidates(document_text: str) -> dict[str, Any]:
    """Call Gemini through its OpenAI-compatible Chat Completions endpoint."""
    client, model, retries = _client()
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(document_text)},
                ],
            )
            choices = getattr(response, "choices", None)
            if not choices:
                raise LLMExtractionError("The model returned no choices.")
            content = getattr(getattr(choices[0], "message", None), "content", None)
            if not content or not isinstance(content, str):
                raise LLMExtractionError("The model returned an empty response.")
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise LLMExtractionError("The model response must be a JSON object.")
            return parsed
        except (APIConnectionError, APITimeoutError) as exc:
            last_error = exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code in (408, 409, 429) or (
                isinstance(status_code, int) and status_code >= 500
            ):
                last_error = exc
            else:
                raise LLMExtractionError(
                    f"LLM API request failed with status {status_code}: {exc}"
                ) from exc
        except APIError as exc:
            last_error = exc
        except json.JSONDecodeError as exc:
            last_error = exc
        except LLMExtractionError:
            raise

        if attempt < retries:
            time.sleep(min(2**attempt, 4))

    raise LLMExtractionError(f"LLM extraction failed after {retries + 1} attempts: {last_error}")
