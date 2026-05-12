"""
intent_parser.py  ── DEBUG BUILD
─────────────────────────────────
Converts a free-text user query into structured JSON via OpenRouter.

DEBUG additions vs. original:
  • Returns the raw LLM text alongside the parsed dict so the UI can
    display it in a `st.expander`.
  • Detailed print() trace at every step.
  • Graceful fallback: if JSON parsing fails, builds a best-effort intent
    from the raw string so the pipeline can still attempt a web search.
"""

import json
import os
import re
import time
from typing import Optional

from openai import OpenAI, APITimeoutError, APIConnectionError, APIStatusError, RateLimitError
from dotenv import load_dotenv

load_dotenv()

# ── Model list (tried in order) ───────────────────────────────────────────────
_MODELS = [
    "openrouter/free",          # free route — picks whichever model is live
    "openrouter/auto",          # auto router fallback
]

_SYSTEM_PROMPT = """
You are a product-search assistant for Indian e-commerce websites.

When given a user's natural-language shopping query you MUST reply with
ONLY a single valid JSON object — no markdown, no code fences, no prose.

The JSON must have exactly these keys:
{
  "product_category": "<string>",
  "features": ["<feature1>", "<feature2>", ...],
  "budget_inr": <integer or null>,
  "search_keywords": "<string suitable for an e-commerce search bar>"
}

Rules:
- budget_inr must be an integer in Indian Rupees.
  If the user says "under ₹2000" set it to 2000. Null if no budget.
- search_keywords must be concise (≤8 words) for Amazon.in / Flipkart.
- Do NOT include any text outside the JSON object.
"""


class OpenRouterQuotaError(RuntimeError):
    """Raised when OpenRouter rejects due to exhausted free-tier credits."""


def _is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(m in text for m in (
        "insufficient", "quota", "out of credits", "free trial",
        "trial", "billing", "payment required", "credits",
    ))


def _is_model_endpoint_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "no endpoints found" in text or "model not found" in text


def _get_client() -> OpenAI:
    """Fresh client on every call so sidebar key updates are respected."""
    key = os.getenv("OPENROUTER_API_KEY", "sk-or-REPLACE_ME")
    print(f"[IntentParser] Using API key: {key[:12]}…")
    return OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")


def _fallback_intent(query: str, raw_text: str = "") -> dict:
    """
    Build a minimal intent dict from the raw query when JSON parsing fails.
    This keeps the pipeline alive so at least a web search is attempted.
    """
    print("[IntentParser] ⚠️  Using FALLBACK intent (JSON parse failed).")
    # Try to pull a budget number from the raw query
    budget = None
    m = re.search(r"(?:under|below|₹|rs\.?|inr)[\s]*(\d[\d,]+)", query, re.I)
    if m:
        budget = int(m.group(1).replace(",", ""))

    return {
        "product_category": query.split()[0] if query.split() else "product",
        "features": [],
        "budget_inr": budget,
        "search_keywords": query[:60],
        "_fallback": True,
        "_raw_llm_text": raw_text,
    }


def parse_user_intent(query: str, retries: int = 3) -> dict:
    """
    Send ``query`` to OpenRouter and return a parsed intent dict.

    The returned dict always has an extra key ``_raw_llm_text`` containing
    the exact string the LLM produced — useful for the debug expander.

    Raises
    ------
    OpenRouterQuotaError  – free-tier credits exhausted
    ValueError            – all retries failed AND fallback is disabled
    """
    print(f"\n{'='*60}")
    print(f"[IntentParser] Query: {query!r}")
    print(f"{'='*60}")

    last_error: Optional[Exception] = None
    raw_text = ""

    for attempt in range(1, retries + 1):
        print(f"[IntentParser] Attempt {attempt}/{retries} …")
        client = _get_client()

        for model in _MODELS:
            print(f"[IntentParser]   Trying model: {model}")
            try:
                t0 = time.time()
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user",   "content": query},
                    ],
                    temperature=0.1,
                    max_tokens=400,
                    timeout=25,
                )
                elapsed = time.time() - t0
                print(f"[IntentParser]   ✓ Response in {elapsed:.1f}s "
                      f"(model used: {response.model!r})")

                raw_text = (response.choices[0].message.content or "").strip()
                print(f"[IntentParser]   Raw LLM output ({len(raw_text)} chars):")
                print(f"[IntentParser]   >>> {raw_text[:300]}")

                # Strip accidental markdown fences
                cleaned = re.sub(r"^```[a-z]*\n?", "", raw_text, flags=re.I)
                cleaned = re.sub(r"\n?```$", "", cleaned).strip()

                # Parse JSON
                intent = json.loads(cleaned)
                print(f"[IntentParser]   Parsed JSON keys: {list(intent.keys())}")

                # Validate required keys
                required = {"product_category", "features", "budget_inr", "search_keywords"}
                missing = required - intent.keys()
                if missing:
                    raise ValueError(f"Missing keys in LLM JSON: {missing}")

                # Coerce budget
                if intent["budget_inr"] is not None:
                    intent["budget_inr"] = int(str(intent["budget_inr"]).replace(",", ""))

                intent["_raw_llm_text"] = raw_text
                intent["_fallback"] = False
                print(f"[IntentParser] ✅ Intent parsed successfully: {intent}")
                return intent

            except APIStatusError as e:
                print(f"[IntentParser]   APIStatusError ({e.status_code}): {e.message}")
                if _is_quota_error(e):
                    raise OpenRouterQuotaError(str(e)) from e
                if _is_model_endpoint_error(e):
                    print(f"[IntentParser]   Model endpoint unavailable, trying next …")
                    last_error = e
                    continue
                last_error = e

            except (APITimeoutError, APIConnectionError) as e:
                print(f"[IntentParser]   Network error: {e}")
                last_error = e

            except RateLimitError as e:
                print(f"[IntentParser]   Rate limited — waiting 10 s …")
                time.sleep(10)
                last_error = e

            except json.JSONDecodeError as e:
                print(f"[IntentParser]   ❌ JSON decode error: {e}")
                print(f"[IntentParser]   Returning fallback intent instead of crashing.")
                return _fallback_intent(query, raw_text)

            except ValueError as e:
                print(f"[IntentParser]   Validation error: {e}")
                last_error = e

        # Back-off before next retry
        if attempt < retries:
            wait = 2 ** attempt
            print(f"[IntentParser]   Waiting {wait}s before retry …")
            time.sleep(wait)

    # All retries exhausted — use fallback instead of hard crash
    print(f"[IntentParser] ❌ All retries failed. Returning fallback intent.")
    return _fallback_intent(query, raw_text)
