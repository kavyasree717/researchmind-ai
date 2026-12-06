
import logging
import re
import threading
import time
from typing import Any

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from app.config import settings

logger = logging.getLogger(__name__)

_clients: dict[str, OpenAI] = {}
_client_lock = threading.Lock()

LLM_CALL_TIMEOUT = 30.0

# ---------------------------------------------------------
# Groq model catalog
# ---------------------------------------------------------

_groq_catalog: set[str] | None = None
_catalog_fetched = False
_catalog_fetched_at = 0.0
_catalog_lock = threading.Lock()

CATALOG_RETRY_SECONDS = 60.0

# ---------------------------------------------------------
# Degradation status
# ---------------------------------------------------------

_degradation_status: dict | None = None
_degradation_lock = threading.Lock()

# ---------------------------------------------------------
# Circuit breakers
#
# Provider cooldown: daily quota exhaustion.
# Model cooldown: individual model rate limits.
# ---------------------------------------------------------

_provider_cooldown: dict[str, float] = {}
_model_cooldown: dict[str, float] = {}
_cooldown_lock = threading.Lock()

# ---------------------------------------------------------
# Approximate usage tracker
# ---------------------------------------------------------

_usage: dict[str, int] = {}
_usage_lock = threading.Lock()

_RETRY_MIN_SEC_RE = re.compile(
    r"try again in\s+(\d+)m([\d.]+)s",
    re.IGNORECASE,
)

_RETRY_SEC_RE = re.compile(
    r"try again in\s+([\d.]+)s",
    re.IGNORECASE,
)


# =========================================================
# STATUS
# =========================================================

def get_degradation_status() -> dict | None:
    with _degradation_lock:
        return dict(_degradation_status) if _degradation_status else None


def _set_degradation(reason: str):
    global _degradation_status

    with _degradation_lock:
        _degradation_status = {
            "degraded": True,
            "reason": reason,
            "timestamp": time.time(),
        }

    logger.error("LLM DEGRADED: %s", reason)


def _clear_degradation():
    global _degradation_status

    with _degradation_lock:
        _degradation_status = None


# =========================================================
# ERROR EXTRACTION
# =========================================================

def _extract_error_message(error: Exception) -> str:
    """
    Extract provider error messages from different response formats.
    """

    parts: list[str] = []

    body = getattr(error, "body", None)

    if isinstance(body, dict):
        parts.append(str(body))

        nested = body.get("error")

        if isinstance(nested, dict):
            parts.append(str(nested.get("message", "")))
            parts.append(str(nested.get("code", "")))
            parts.append(str(nested.get("type", "")))

        parts.append(str(body.get("message", "")))
        parts.append(str(body.get("code", "")))
        parts.append(str(body.get("type", "")))

    elif body:
        parts.append(str(body))

    parts.append(str(error))

    return " ".join(
        part for part in parts if part
    ).strip()


def _parse_retry_seconds(message: str) -> float | None:
    if not message:
        return None

    match = _RETRY_MIN_SEC_RE.search(message)

    if match:
        return (
            int(match.group(1)) * 60
            + float(match.group(2))
        )

    match = _RETRY_SEC_RE.search(message)

    if match:
        return float(match.group(1))

    return None


# =========================================================
# QUOTA CLASSIFICATION
# =========================================================

def _is_daily_limit(message: str) -> bool:
    msg = (message or "").lower()

    indicators = (
        "tokens per day",
        "requests per day",
        "daily token",
        "daily request",
        "tpd",
        "rpd",
    )

    return any(term in msg for term in indicators)


def _is_per_minute_limit(message: str) -> bool:
    msg = (message or "").lower()

    indicators = (
        "per minute",
        "tokens per minute",
        "requests per minute",
        "otpm",
        "rpm",
    )

    return any(term in msg for term in indicators)


def _cooldown_seconds(message: str) -> float:
    """
    Calculate cooldown duration.

    Daily limits:
        Respect the provider's retry time and configured cooldown.

    Per-minute limits:
        Honour short retry delays.

    Unknown rate limits:
        Use the configured default cooldown.
    """

    parsed = _parse_retry_seconds(message)

    if _is_daily_limit(message):
        configured = float(
            settings.llm_cooldown_tpd_seconds
        )

        # IMPORTANT:
        # Never use a shorter cooldown than the provider's
        # explicitly requested retry duration.
        return max(
            1.0,
            configured,
            parsed or 0.0,
        )

    if _is_per_minute_limit(message):
        if parsed is not None and 0 < parsed <= 60:
            return parsed

        return max(
            1.0,
            float(settings.llm_cooldown_default_seconds),
        )

    if parsed is not None and parsed > 0:
        return parsed

    return max(
        1.0,
        float(settings.llm_cooldown_default_seconds),
    )


# =========================================================
# PROVIDER AND MODEL CIRCUIT BREAKERS
# =========================================================

def _is_provider_cooling(provider: str) -> tuple[bool, float]:
    now = time.time()

    with _cooldown_lock:
        expiry = _provider_cooldown.get(provider, 0.0)

    if expiry > now:
        return True, expiry - now

    return False, 0.0


def _set_provider_cooldown(provider: str, seconds: float):
    expiry = time.time() + max(1.0, seconds)

    with _cooldown_lock:
        current = _provider_cooldown.get(provider, 0.0)

        _provider_cooldown[provider] = max(
            current,
            expiry,
        )

    logger.warning(
        "Provider cooldown activated: %s for %.0f seconds.",
        provider,
        seconds,
    )


def _is_cooling(model_name: str) -> tuple[bool, float]:
    now = time.time()

    with _cooldown_lock:
        expiry = _model_cooldown.get(model_name, 0.0)

    if expiry > now:
        return True, expiry - now

    return False, 0.0


def _set_cooldown(model_name: str, seconds: float):
    expiry = time.time() + max(1.0, seconds)

    with _cooldown_lock:
        current = _model_cooldown.get(model_name, 0.0)

        _model_cooldown[model_name] = max(
            current,
            expiry,
        )


def _is_provider_available(provider: str) -> bool:
    if provider == "gemini":
        return bool(settings.gemini_api_key)

    if provider == "groq":
        return bool(settings.groq_api_key)

    if provider == "openrouter":
        return bool(settings.openrouter_api_key)

    if provider == "qwen":
        return bool(settings.qwen_api_key)

    return False


# =========================================================
# USAGE TRACKING
# =========================================================

def _record_usage(tokens: int):
    if not tokens:
        return

    key = time.strftime("%Y-%m-%d")

    with _usage_lock:
        _usage[key] = (
            _usage.get(key, 0) + int(tokens)
        )


def get_quota_status() -> dict:
    """
    Return approximate usage and active cooldowns.

    This is not an authoritative provider quota ledger.
    """

    key = time.strftime("%Y-%m-%d")
    now = time.time()

    with _usage_lock:
        used = _usage.get(key, 0)

    with _cooldown_lock:
        cooling_models = {
            model: round(max(0.0, expiry - now), 1)
            for model, expiry in _model_cooldown.items()
            if expiry > now
        }

        cooling_providers = {
            provider: round(max(0.0, expiry - now), 1)
            for provider, expiry in _provider_cooldown.items()
            if expiry > now
        }

    limit = settings.llm_groq_tpd_limit

    return {
        "date": key,
        "used_tokens_approx": used,
        "daily_limit": limit,
        "remaining_approx": max(0, limit - used),
        "percent_used": (
            round(100.0 * used / limit, 1)
            if limit
            else 0.0
        ),
        "usage_is_approximate": True,
        "cooling_models": cooling_models,
        "cooling_providers": cooling_providers,
    }


# =========================================================
# CLIENT MANAGEMENT
# =========================================================

def get_client(provider: str) -> OpenAI:
    with _client_lock:
        if provider in _clients:
            return _clients[provider]

        if provider == "gemini":
            if not settings.gemini_api_key:
                raise ValueError("Gemini API key is not configured.")

            client = OpenAI(
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
            )

        elif provider == "groq":
            if not settings.groq_api_key:
                raise ValueError(
                    "Groq API key is not configured."
                )

            client = OpenAI(
                api_key=settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
            )

        elif provider == "openrouter":
            if not settings.openrouter_api_key:
                raise ValueError(
                    "OpenRouter API key is not configured."
                )

            client = OpenAI(
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
            )

        elif provider == "qwen":
            if not settings.qwen_api_key:
                raise ValueError(
                    "Qwen API key is not configured."
                )

            client = OpenAI(
                api_key=settings.qwen_api_key,
                base_url=settings.llm_base_url,
            )

        else:
            raise ValueError(
                f"Unknown provider: {provider}"
            )

        _clients[provider] = client

        return client


# =========================================================
# GROQ MODEL CATALOG
# =========================================================

def _ensure_catalog() -> set[str] | None:
    """
    Fetch and cache the Groq model catalog.

    Successful results remain cached.
    Failed requests can be retried after a short interval.
    """

    global _groq_catalog
    global _catalog_fetched
    global _catalog_fetched_at

    if not settings.groq_api_key:
        return set()

    now = time.time()

    if _catalog_fetched:
        if _groq_catalog is not None:
            return _groq_catalog

        if now - _catalog_fetched_at < CATALOG_RETRY_SECONDS:
            return None

    with _catalog_lock:
        now = time.time()

        if _catalog_fetched:
            if _groq_catalog is not None:
                return _groq_catalog

            if now - _catalog_fetched_at < CATALOG_RETRY_SECONDS:
                return None

        try:
            client = get_client("groq")
            models = client.models.list()

            _groq_catalog = {
                item.id
                for item in models.data
                if getattr(item, "id", None)
            }

            _catalog_fetched = True
            _catalog_fetched_at = time.time()

            logger.info(
                "Groq catalog loaded: %s models.",
                len(_groq_catalog),
            )

            return _groq_catalog

        except Exception as error:
            _groq_catalog = None
            _catalog_fetched = True
            _catalog_fetched_at = time.time()

            logger.warning(
                "Groq catalog fetch failed: %s. "
                "Retrying after %.0f seconds.",
                _extract_error_message(error)[:300],
                CATALOG_RETRY_SECONDS,
            )

            return None


def _known_groq_models() -> set[str]:
    return {
        model
        for model in (
            settings.llm_model_strong,
            settings.llm_model_fast,
            *(settings.llm_strong_preference or []),
            *(settings.llm_fast_preference or []),
        )
        if model
    }


def _fast_model_set() -> set[str]:
    return {
        model
        for model in (
            settings.llm_model_fast,
            *(settings.llm_fast_preference or []),
        )
        if model
    }


def _reasoning_model_set() -> set[str]:
    return set(settings.llm_reasoning_models or [])


def _provider_for(model_name: str) -> str:
    if not model_name:
        return settings.llm_provider

    if model_name in _known_groq_models():
        return "groq"

    lowered = model_name.lower()

    if lowered.startswith("gemini-"):
        return "gemini"

    if (
        lowered.startswith("openai/gpt-oss")
        or lowered.startswith("allam-")
    ):
        return "groq"

    if (
        lowered.startswith("meta-llama/")
        or lowered.startswith("qwen/")
    ):
        return "openrouter"

    catalog = _ensure_catalog()

    if catalog is not None and model_name in catalog:
        return "groq"

    return settings.llm_provider


# =========================================================
# REQUEST HELPERS
# =========================================================

def _is_json_response_format(
    response_format: dict | None,
) -> bool:
    return (
        isinstance(response_format, dict)
        and response_format.get("type") == "json_object"
    )


def _merge_reasoning_effort(
    kwargs: dict,
    model_name: str,
) -> dict:
    if model_name not in _reasoning_model_set():
        return kwargs

    extra_body = dict(kwargs.get("extra_body") or {})

    if "reasoning_effort" not in extra_body:
        extra_body["reasoning_effort"] = (
            settings.llm_reasoning_effort_default
        )

        kwargs = dict(kwargs)
        kwargs["extra_body"] = extra_body

    return kwargs


# =========================================================
# ROLE-BASED MODEL SELECTION
# =========================================================

ROLE_BUCKET = {
    "analyzer": "strong",
    "research": "strong",
    "trend": "fast",
    "critic": "strong",
    "fact_verification": "strong",
    "verification": "strong",
    "judge": "strong",
    "report": "strong",
}


def extract_execution_metadata(
    response: Any,
    *,
    fallback: bool = False,
) -> dict[str, Any]:
    """Read provider/model attribution attached by create_chat_completion."""
    model = getattr(response, "_rm_model", None)
    provider = getattr(response, "_rm_provider", None)
    if not model:
        return {}
    return {
        "model": str(model),
        "provider": str(provider) if provider else None,
        "fallback": bool(fallback),
    }


def model_for_role(role: str) -> str:
    bucket = ROLE_BUCKET.get(
        str(role).lower(),
        "strong",
    )

    if _is_provider_available("gemini"):
        return (
            settings.gemini_model_fast
            if bucket == "fast"
            else settings.gemini_model_strong
        )

    return (
        settings.llm_model_fast
        if bucket == "fast"
        else settings.llm_model_strong
    )


# =========================================================
# FALLBACK CHAIN
# =========================================================

def _build_fallback_chain() -> list[tuple[str, str]]:
    """
    Build the fallback chain.

    Order:
        1. Configured primary provider/model.
        2. Configured Groq preference models.
        3. OpenRouter fallback model.

    A provider without an API key is never added.
    """

    chain: list[tuple[str, str]] = []
    tail_candidates: list[tuple[str, str]] = []
    skip = set(settings.llm_skip_as_primary or [])

    # 1. Gemini primary when GEMINI_API_KEY is configured.
    if _is_provider_available("gemini"):
        for g_model in (settings.gemini_preference or [settings.gemini_model_strong, settings.gemini_model_fast]):
            if g_model:
                chain.append(("gemini", g_model))

    # Configured primary provider (kept tail-only if listed in llm_skip_as_primary).
    primary_provider = settings.llm_provider
    primary_model = settings.llm_model

    if (
        primary_provider
        and primary_model
        and _is_provider_available(primary_provider)
    ):
        if primary_model in skip:
            tail_candidates.append((primary_provider, primary_model))
        elif not _is_provider_available("gemini") or primary_provider == "gemini":
            chain.append((primary_provider, primary_model))
        else:
            tail_candidates.append((primary_provider, primary_model))

    # Add Groq preference models.
    groq_available = _is_provider_available("groq")
    catalog = None

    if groq_available:
        catalog = _ensure_catalog()

        preferences = [
            *(settings.llm_strong_preference or []),
            *(settings.llm_fast_preference or []),
        ]

        for name in preferences:
            if not name:
                continue

            # When catalog is available, avoid stale model names.
            if catalog is not None and name not in catalog:
                continue

            chain.append(("groq", name))

    # OpenRouter fallback (prefer fast free router first, then low-cost paid models).
    if _is_provider_available("openrouter"):
        for or_model in (
            "openrouter/free",
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "openai/gpt-4o-mini",
            "deepseek/deepseek-chat-v3-0324",
            "meta-llama/llama-3.1-8b-instruct",
        ):
            chain.append(("openrouter", or_model))

    chain.extend(tail_candidates)

    # Remove duplicate provider/model combinations.
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []

    for item in chain:
        if item not in seen:
            seen.add(item)
            unique.append(item)

    groq_entries = [
        item for item in unique
        if item[0] == "groq"
    ]

    if not unique:
        _set_degradation(
            "No configured LLM provider is available."
        )

    elif not groq_available:
        _set_degradation(
            "Groq is not configured. "
            "Using other configured providers."
        )

    elif not groq_entries:
        _set_degradation(
            "No valid Groq models available. "
            "Using alternative providers."
        )

    elif catalog is None:
        _set_degradation(
            "Groq catalog unavailable. "
            "Using configured preferences as fallback."
        )

    else:
        _clear_degradation()

    logger.info(
        "LLM fallback chain: %s",
        [
            f"{provider}/{model}"
            for provider, model in unique
        ],
    )

    return unique


# =========================================================
# MAIN COMPLETION FUNCTION
# =========================================================

# =========================================================
# CAPACITY-AWARE REQUEST SIZING
#
# 400 "max_tokens must be <= N"  -> clamp to the model's cap.
# 413 "Limit X, Requested Y"     -> TPM counts input + reserved
#                                   output, so cut output first
#                                   (no information loss). Only
#                                   an input-token metric (ITPM)
#                                   requires trimming content.
# 402 credits                    -> never shrink-retried here.
# =========================================================

_MAX_TOKENS_CAP_RE = re.compile(
    r"max_tokens`?\s*must be less than or equal to\s*`?(\d+)",
    re.IGNORECASE,
)
_CAPACITY_LIMIT_RE = re.compile(
    r"Limit\s+(\d+),\s*Requested\s+(\d+)",
    re.IGNORECASE,
)
_INPUT_METRIC_RE = re.compile(
    r"input tokens per minute|\bITPM\b",
    re.IGNORECASE,
)

CHARS_PER_TOKEN = 4
MIN_OUTPUT_TOKENS = 512
MAX_CAPACITY_ATTEMPTS = 3


def _approx_tokens(messages) -> int:
    total = 0
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        body = message.get("content")
        if isinstance(body, str):
            total += len(body)
        elif isinstance(body, list):
            for part in body:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    return max(1, total // CHARS_PER_TOKEN)


def _trim_messages(messages, target_tokens: int):
    """
    Reduce the longest text message until the estimated input fits.
    Keeps the head and tail so instructions and output schema survive.
    The elision is marked so it is never silent.
    """
    trimmed = [
        dict(message) if isinstance(message, dict) else message
        for message in (messages or [])
    ]

    while _approx_tokens(trimmed) > target_tokens:
        index, longest = -1, 0
        for position, message in enumerate(trimmed):
            if not isinstance(message, dict):
                continue
            body = message.get("content")
            if isinstance(body, str) and len(body) > longest:
                index, longest = position, len(body)

        if index < 0 or longest <= 1200:
            break

        excess = _approx_tokens(trimmed) - target_tokens
        cut = min(longest - 1000, max(400, excess * CHARS_PER_TOKEN))
        if cut <= 0:
            break

        body = trimmed[index]["content"]
        keep = longest - cut
        head = int(keep * 0.7)
        tail = keep - head
        trimmed[index]["content"] = (
            body[:head]
            + "\n\n[...content elided to fit provider capacity...]\n\n"
            + (body[-tail:] if tail > 0 else "")
        )

    return trimmed


def _create_with_capacity_retry(client, request_params, provider, model_name):
    """
    Bounded retry that resizes a request to the provider's actual limits
    instead of abandoning a model that could have served a smaller request.
    """
    params = dict(request_params)
    last_error = None

    for attempt in range(MAX_CAPACITY_ATTEMPTS):
        try:
            return client.chat.completions.create(**params)

        except APIStatusError as error:
            message = _extract_error_message(error)
            affordable_match = (
                re.search(r"can only afford\s+(\d+)", message, re.IGNORECASE)
                if error.status_code == 402
                else None
            )
            if error.status_code not in (400, 413) and not affordable_match:
                raise

            input_tokens = _approx_tokens(params.get("messages"))
            current_max = int(params.get("max_tokens") or 0)

            new_max = None
            new_input = input_tokens
            reason = ""

            cap = _MAX_TOKENS_CAP_RE.search(message)
            if affordable_match:
                affordable = int(affordable_match.group(1))
                clamped = int(affordable * 0.9)
                if clamped >= MIN_OUTPUT_TOKENS and clamped < current_max:
                    new_max = clamped
                    reason = f"clamped max_tokens to affordable credit cap {new_max}"
            elif cap and current_max > int(cap.group(1)):
                new_max = int(cap.group(1))
                reason = f"clamped max_tokens to model cap {new_max}"

            else:
                limits = _CAPACITY_LIMIT_RE.search(message)
                if limits:
                    limit = int(limits.group(1))
                    requested = int(limits.group(2))

                    if requested > limit:
                        if _INPUT_METRIC_RE.search(message):
                            new_input = int(limit * 0.85)
                            new_max = current_max
                            reason = (
                                f"input budget {input_tokens}->{new_input} "
                                f"(input-token limit {limit})"
                            )
                        else:
                            headroom = limit - input_tokens
                            if headroom >= MIN_OUTPUT_TOKENS:
                                new_max = min(
                                    current_max,
                                    int(headroom * 0.9),
                                )
                                reason = (
                                    f"output budget {current_max}->{new_max} "
                                    f"(limit {limit}, no content loss)"
                                )
                            else:
                                new_input = int(limit * 0.6)
                                new_max = max(
                                    MIN_OUTPUT_TOKENS,
                                    limit - new_input,
                                )
                                reason = (
                                    f"input->{new_input}, output->{new_max} "
                                    f"(limit {limit})"
                                )
                elif (
                    "reduce the length of the messages" in message.lower()
                    or "context_length_exceeded" in message.lower()
                ):
                    new_input = min(input_tokens, 2400)
                    new_max = max(MIN_OUTPUT_TOKENS, min(current_max, 1400))
                    reason = (
                        f"context length trim input->{new_input}, output->{new_max}"
                    )

            if new_max is None or new_max < MIN_OUTPUT_TOKENS:
                raise

            unchanged = (
                new_max == current_max
                and new_input >= input_tokens
            )
            if unchanged:
                raise

            params["max_tokens"] = new_max
            if new_input < input_tokens:
                params["messages"] = _trim_messages(
                    params.get("messages"),
                    new_input,
                )

            logger.warning(
                "Capacity retry %s/%s (attempt %d): %s",
                provider,
                model_name,
                attempt + 1,
                reason,
            )

            last_error = error

    if last_error is not None:
        raise last_error

    raise RuntimeError(
        "Capacity retry exhausted without a response."
    )


def create_chat_completion(
    messages: list,
    model: str = None,
    role: str = None,
    temperature: float = 0.3,
    max_tokens: int = 2000,
    response_format: dict = None,
    timeout: float = LLM_CALL_TIMEOUT,
    **kwargs,
):
    """
    Create an LLM completion with provider/model fallback.

    TPD/RPD:
        Provider-wide cooldown.

    RPM/OTPM:
        Model-specific cooldown.

    401/403:
        Skip remaining models from that provider for this request.

    Other temporary errors:
        Continue to the next candidate.
    """

    chain = _build_fallback_chain()

    skip = set(settings.llm_skip_as_primary or [])

    resolved_model = model

    if role and not resolved_model:
        resolved_model = model_for_role(role)

    is_json = _is_json_response_format(response_format)

    if (
        is_json
        and max_tokens < settings.llm_json_min_tokens
    ):
        max_tokens = settings.llm_json_min_tokens

    # Explicit model takes priority unless configured to skip.
    if resolved_model and resolved_model not in skip:
        provider = _provider_for(resolved_model)

        if _is_provider_available(provider):
            chain = (
                [(provider, resolved_model)]
                + [
                    item
                    for item in chain
                    if item != (provider, resolved_model)
                ]
            )

    if not chain:
        raise RuntimeError(
            "No configured LLM provider/model is available. "
            "Check your API keys and provider settings."
        )

    last_error: Exception | None = None

    cooldown_skips = 0
    rate_limited_hits = 0
    provider_failures: set[str] = set()
    attempted_models = 0

    for provider, model_name in chain:

        # Avoid repeated attempts after authentication failure.
        if provider in provider_failures:
            continue

        # Provider-wide daily cooldown.
        provider_cooling, provider_left = (
            _is_provider_cooling(provider)
        )

        if provider_cooling:
            cooldown_skips += 1

            logger.info(
                "Skipping %s/%s: provider cooldown %.0fs remaining.",
                provider,
                model_name,
                provider_left,
            )

            continue

        # Model-specific cooldown.
        model_cooling, model_left = _is_cooling(model_name)

        if model_cooling:
            cooldown_skips += 1

            logger.info(
                "Skipping %s/%s: model cooldown %.0fs remaining.",
                provider,
                model_name,
                model_left,
            )

            continue

        attempted_models += 1

        try:
            logger.info(
                "LLM Request: provider=%s model=%s role=%s",
                provider,
                model_name,
                role or "default",
            )

            client = get_client(provider)

            call_kwargs = _merge_reasoning_effort(
                dict(kwargs),
                model_name,
            )

            request_params: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": timeout,
            }

            if response_format:
                request_params["response_format"] = response_format

            request_params.update(call_kwargs)

            response = _create_with_capacity_retry(
                client,
                request_params,
                provider,
                model_name,
            )

            choices = getattr(response, "choices", None) or []
            first_content = (
                getattr(getattr(choices[0], "message", None), "content", None)
                if choices
                else None
            )
            if not str(first_content or "").strip():
                logger.warning(
                    "Empty response content from %s/%s; trying next fallback candidate.",
                    provider,
                    model_name,
                )
                last_error = RuntimeError(
                    f"Empty response content from {provider}/{model_name}"
                )
                continue

            # Record successful token usage.
            try:
                usage = getattr(response, "usage", None)

                total = (
                    getattr(usage, "total_tokens", 0)
                    if usage
                    else 0
                )

                _record_usage(total)

                response._rm_provider = provider
                response._rm_model = model_name

                response._rm_reasoning_effort = (
                    request_params
                    .get("extra_body", {})
                    .get("reasoning_effort")
                )

                response._rm_cooldown_skips = cooldown_skips
                response._rm_rate_limited_hits = rate_limited_hits

            except Exception:
                pass

            logger.info(
                "LLM Success: provider=%s model=%s "
                "cooldown_skips=%s rate_limited_hits=%s",
                provider,
                model_name,
                cooldown_skips,
                rate_limited_hits,
            )

            _clear_degradation()

            return response

        except RateLimitError as error:
            message = _extract_error_message(error)
            seconds = _cooldown_seconds(message)

            rate_limited_hits += 1

            if _is_daily_limit(message):
                msg_lower = message.lower()
                # OpenRouter free-models-per-day only affects :free / openrouter/free models.
                if "free-models-per-day" in msg_lower or "free_daily_limit" in msg_lower or model_name.endswith(":free") or model_name == "openrouter/free":
                    for free_id in {model_name, "openrouter/free", "nvidia/nemotron-3-ultra-550b-a55b:free"}:
                        _set_cooldown(free_id, max(seconds, 300.0))
                    logger.warning(
                        "Free-tier daily quota exhausted on %s/%s. "
                        "Free models skipped for %.0fs (paid/other models remain available). "
                        "Message=%s",
                        provider,
                        model_name,
                        max(seconds, 300.0),
                        message[:300],
                    )
                # Groq and similar providers enforce TPD per model ("for model `...`").
                # Only cool down the whole provider when the message is not model-scoped.
                elif "for model" in msg_lower:
                    _set_cooldown(model_name, seconds)
                    logger.warning(
                        "Daily quota exhausted for %s/%s. "
                        "Model skipped for %.0fs (other models remain available). "
                        "Message=%s",
                        provider,
                        model_name,
                        seconds,
                        message[:300],
                    )
                else:
                    _set_provider_cooldown(
                        provider,
                        seconds,
                    )
                    logger.warning(
                        "Daily quota exhausted for provider=%s. "
                        "All provider models skipped for %.0fs. "
                        "Message=%s",
                        provider,
                        seconds,
                        message[:300],
                    )

            else:
                # Per-model rate limits affect only this model.
                # Models with hard low OTPM limits (e.g. 1000 OTPM on 2500-token JSON)
                # should cool down longer so we don't repeatedly hit them every 30s.
                if "output tokens per minute" in message.lower() or "otpm" in message.lower():
                    seconds = max(seconds, 300.0)
                _set_cooldown(
                    model_name,
                    seconds,
                )

                logger.warning(
                    "Rate limit on %s/%s. "
                    "Model cooldown %.0fs. Message=%s",
                    provider,
                    model_name,
                    seconds,
                    message[:300],
                )

            last_error = error
            continue

        except APITimeoutError as error:
            logger.warning(
                "Timeout on %s/%s after %.1fs: %s",
                provider,
                model_name,
                timeout,
                _extract_error_message(error)[:300],
            )

            last_error = error
            continue

        except APIConnectionError as error:
            logger.warning(
                "Connection error on %s/%s: %s",
                provider,
                model_name,
                _extract_error_message(error)[:300],
            )

            last_error = error
            continue

        except APIStatusError as error:
            message = _extract_error_message(error)
            status = error.status_code

            logger.warning(
                "API error status=%s provider=%s model=%s message=%s",
                status,
                provider,
                model_name,
                message[:300],
            )

            last_error = error

            if status in (401, 403):
                provider_failures.add(provider)

                logger.error(
                    "Authentication/permission failure for %s. "
                    "Skipping its remaining models for this request.",
                    provider,
                )

            elif status == 402:
                seconds = _cooldown_seconds(message)
                msg_lower = message.lower()
                if any(
                    hint in msg_lower
                    for hint in (
                        "weight_exceeds_budget",
                        "in_flight_budget_exhausted",
                        "lower max_tokens",
                        "exceeds your available credits",
                    )
                ):
                    # Expensive model exceeded remaining balance; allow cheaper models.
                    _set_cooldown(model_name, max(60.0, seconds))
                    logger.warning(
                        "Model %s/%s exceeded credit budget (402); "
                        "cooling down model and trying lower-cost fallback. Message=%s",
                        provider,
                        model_name,
                        message[:300],
                    )
                else:
                    _set_provider_cooldown(provider, seconds)
                    provider_failures.add(provider)
                    logger.error(
                        "Provider %s returned 402 (credits/quota exhausted). "
                        "All provider models skipped for %.0fs. "
                        "Message=%s",
                        provider,
                        seconds,
                        message[:300],
                    )

            elif status in (503, 529):
                _set_cooldown(model_name, 45.0)
                logger.warning(
                    "Model %s/%s temporarily overloaded (status=%s); "
                    "cooling down model for 45s and falling back.",
                    provider,
                    model_name,
                    status,
                )

            continue

        except Exception as error:
            logger.exception(
                "Unexpected error on %s/%s: %s",
                provider,
                model_name,
                error,
            )

            last_error = error
            continue

    _set_degradation(
        "All configured LLM candidates failed or were unavailable."
    )

    if last_error is None:
        reason = (
            "All candidate models were skipped because of "
            "active provider/model cooldowns."
        )
    else:
        reason = (
            f"Last error: {type(last_error).__name__}: "
            f"{_extract_error_message(last_error)[:500]}"
        )

    raise RuntimeError(
        f"All LLM providers failed. "
        f"Candidates={len(chain)}, "
        f"attempted={attempted_models}, "
        f"cooldown_skips={cooldown_skips}, "
        f"rate_limited_hits={rate_limited_hits}. "
        f"{reason}"
    ) from last_error


# =========================================================
# SIMPLE ANSWER WRAPPER
# =========================================================

def generate_answer(
    prompt: str,
    system_prompt: str = "You are a helpful research assistant.",
    **kwargs: Any,
) -> str | None:
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    response = create_chat_completion(
        messages=messages,
        **kwargs,
    )

    return response.choices[0].message.content
