"""
Step 3a retrieval engine.

Fixes proven in test_providers.py:
  1. Long Retry-After (OpenAlex asked for 9 HOURS) was retried 3x at a 30s cap,
     wasting ~71s on guaranteed failures -> bail immediately when the server
     asks for longer than LONG_RETRY_AFTER_BAIL.
  2. The same article at three mirror URLs occupied E4/E5/E6 -> identity now
     includes a normalized TITLE token, plus URL normalization (scheme, www,
     fragment, tracking params) so mirrors collapse into one candidate.

Also provides: input-order-independent dedupe, total-order sort, TTL cache,
graceful-empty HTTP, and shared stats/backoff helpers used by the providers.
"""

import json
import logging
import random
import re
import threading
import time
from email.utils import parsedate_to_datetime

import requests

from app.config import settings

logger = logging.getLogger(__name__)

# If the server asks us to wait longer than this, do NOT retry — cool down and
# degrade. Retrying a 9-hour ban every 30s is pure wasted latency.
LONG_RETRY_AFTER_BAIL = 120.0

_STATS_LOCK = threading.Lock()
_STATS: dict[str, dict] = {}

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, list]] = {}

_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source",
}

# Titles shorter than this (normalized) are too generic to merge on.
_MIN_TITLE_IDENTITY_LEN = 15


def _stat(endpoint: str, **inc):
    with _STATS_LOCK:
        s = _STATS.setdefault(
            endpoint,
            {"calls": 0, "cache_hits": 0, "retries": 0, "rate_limited": 0, "errors": 0},
        )
        for k, v in inc.items():
            s[k] = s.get(k, 0) + v


def get_retrieval_stats() -> dict:
    with _STATS_LOCK:
        return {k: dict(v) for k, v in _STATS.items()}


def reset_retrieval_stats():
    with _STATS_LOCK:
        _STATS.clear()


# --------------------------------------------------------------------------
# Backoff / retry-after
# --------------------------------------------------------------------------

def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        dt = parsedate_to_datetime(value)
        delta = (dt - dt.now(dt.tzinfo)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def _backoff_sleep(attempt: int, base: float = 1.0, cap: float = 30.0,
                   retry_after: float | None = None):
    if retry_after is not None:
        delay = min(retry_after, cap)
    else:
        delay = min(cap, base * (2 ** attempt))
    jitter = random.uniform(0, delay * 0.25)
    time.sleep(delay + jitter)


def _http_request(method: str, url: str, *, params=None, json_body=None,
                  headers=None, timeout=None, max_retries=None,
                  retry_status=(429, 500, 502, 503, 504), endpoint="generic"):
    timeout = timeout or settings.retrieval_timeout
    max_retries = settings.retrieval_max_retries if max_retries is None else max_retries
    headers = dict(headers or {})
    last_detail = None

    _stat(endpoint, calls=1)

    for attempt in range(max_retries + 1):
        try:
            if method.upper() == "GET":
                resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            else:
                resp = requests.post(url, json=json_body, headers=headers, timeout=timeout)

            if resp.status_code == 200:
                try:
                    return resp.json(), None
                except ValueError:
                    return None, {"status": 200, "detail": "non-json body"}

            ra = _parse_retry_after(resp.headers.get("Retry-After"))
            last_detail = {"status": resp.status_code, "body": resp.text[:300]}

            if resp.status_code in retry_status:
                if resp.status_code == 429:
                    _stat(endpoint, rate_limited=1)

                # Long ban -> stop immediately, do not burn retries.
                if ra is not None and ra > LONG_RETRY_AFTER_BAIL:
                    _stat(endpoint, errors=1)
                    logger.warning(
                        "Retrieval %s -> HTTP %s with Retry-After %.0fs (> %.0fs). "
                        "Not retrying; degrading gracefully.",
                        endpoint, resp.status_code, ra, LONG_RETRY_AFTER_BAIL,
                    )
                    return None, {"status": resp.status_code, "retry_after": ra,
                                  "detail": "long Retry-After; no retry"}

                if attempt < max_retries:
                    _stat(endpoint, retries=1)
                    _backoff_sleep(attempt, base=(2.0 if resp.status_code == 429 else 1.0),
                                   retry_after=ra)
                    continue

            _stat(endpoint, errors=1)
            logger.warning("Retrieval %s %s -> HTTP %s (giving up gracefully). %s",
                           method, endpoint, resp.status_code, resp.text[:160])
            return None, last_detail

        except (requests.ConnectionError, requests.Timeout) as e:
            last_detail = {"error": type(e).__name__, "detail": str(e)[:300]}
            if attempt < max_retries:
                _stat(endpoint, retries=1)
                _backoff_sleep(attempt)
                continue
            _stat(endpoint, errors=1)
            logger.warning("Retrieval %s %s -> %s (giving up gracefully).",
                           method, endpoint, type(e).__name__)
            return None, last_detail

    _stat(endpoint, errors=1)
    return None, last_detail or {"error": "exhausted"}


# --------------------------------------------------------------------------
# Identity normalization (mirror collapse)
# --------------------------------------------------------------------------

def _normalize_url_for_identity(url: str) -> str:
    u = str(url or "").strip().lower()
    if not u:
        return ""
    u = u.split("#", 1)[0]
    if "?" in u:
        base, qs = u.split("?", 1)
        keep = []
        for part in qs.split("&"):
            if not part:
                continue
            key = part.split("=", 1)[0]
            if key in _TRACKING_PARAMS:
                continue
            keep.append(part)
        u = base + ("?" + "&".join(sorted(keep)) if keep else "")
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def _normalize_title(title: str) -> str:
    t = re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()
    return re.sub(r"\s+", " ", t)


def _identity_set(item: dict) -> set:
    toks = set()
    u = _normalize_url_for_identity(item.get("url"))
    d = str(item.get("doi") or "").strip().lower()
    t = _normalize_title(item.get("title"))
    if u:
        toks.add("url:" + u)
    if d:
        toks.add("doi:" + d)
    if t and len(t) >= _MIN_TITLE_IDENTITY_LEN:
        toks.add("title:" + t)
    return toks


# --------------------------------------------------------------------------
# Determinism: INPUT-ORDER-INDEPENDENT dedupe + total-order sort
# --------------------------------------------------------------------------

def _score_of(item: dict) -> float:
    raw = item.get("_score")
    if raw is None:
        raw = item.get("relevance_score")
    if raw is None:
        raw = item.get("score")
    try:
        return float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _canonical_sort_key(item: dict):
    """Order used to PICK survivors, independent of input order."""
    return (
        -_score_of(item),
        str(item.get("title") or ""),
        str(item.get("url") or ""),
        str(item.get("doi") or ""),
        str(item.get("id") or ""),
    )


def _stable_key(item: dict):
    """Order used to EMIT the final list."""
    ident = str(
        item.get("id") or item.get("doi") or item.get("url") or ""
    )
    return (-_score_of(item), ident)


def dedupe_and_order(candidates: list) -> list:
    """
    Collapse duplicates across url / doi / normalized-title and
    return a frozen, deterministic order. Survivor choice is INDEPENDENT of
    input order: sort by a canonical key first, then greedily accept, skipping
    any item whose identity tokens already appeared.

    PROVENANCE MERGE: retain DOI, venue, and author metadata from any
    identity-sharing duplicate when the selected result lacks it.

    Title identity is what collapses mirror copies of the same work (the
    E4/E5/E6 "Tracks in Time" case) that URL-only dedupe missed.
    """
    items = [c for c in candidates if isinstance(c, dict)]
    items.sort(key=_canonical_sort_key)

    seen_tokens: set = set()
    out = []
    for c in items:
        toks = _identity_set(c)
        if toks and (toks & seen_tokens):
            continue
        out.append(c)
        seen_tokens |= toks

    out.sort(key=_stable_key)

    # Provenance merge: for each survivor, find all duplicates (by identity
    # overlap) and copy missing provenance fields into the survivor.
    provenance_fields = ("doi", "venue", "authors")
    for survivor in out:
        surv_toks = _identity_set(survivor)
        if not surv_toks:
            continue
        donors = [
            c for c in items
            if c is not survivor and (_identity_set(c) & surv_toks)
        ]
        for field in provenance_fields:
            if survivor.get(field) in (None, ""):
                for donor in donors:
                    val = donor.get(field)
                    if val not in (None, ""):
                        survivor[field] = val
                        break

    return out


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------

def _cache_key(endpoint: str, query: str, extra: dict | None = None) -> str:
    base = f"{endpoint}::{query.strip().lower()}"
    if extra:
        base += "::" + json.dumps(extra, sort_keys=True)
    return base


def _cache_get(key: str):
    with _CACHE_LOCK:
        item = _CACHE.get(key)
    if not item:
        return None
    expires, payload = item
    if expires < time.time():
        with _CACHE_LOCK:
            _CACHE.pop(key, None)
        return None
    return payload


def _cache_set(key: str, payload: list):
    with _CACHE_LOCK:
        _CACHE[key] = (time.time() + settings.retrieval_cache_ttl, list(payload))


def cached_provider_call(namespace: str, params: dict, fn):
    """
    Run fn() once per (namespace, params) within the TTL window. Exceptions
    PROPAGATE so the caller can gate the provider and nothing is cached on
    failure. A returned None is stored as [].
    """
    key = _cache_key(namespace, json.dumps(params, sort_keys=True))
    cached = _cache_get(key)
    if cached is not None:
        _stat(namespace, cache_hits=1)
        return list(cached)

    result = fn()
    if result is None:
        result = []
    _cache_set(key, list(result))
    return list(result)


# --------------------------------------------------------------------------
# Tavily
# --------------------------------------------------------------------------

def _normalize_tavily(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    url = str(item.get("url") or "").strip()
    if not url:
        return None
    return {
        "title": str(item.get("title") or "Untitled source")[:200],
        "url": url,
        "doi": None,
        "source_type": "web",
        "venue": None,
        "authors": None,
        "published_date": item.get("published_date"),
        "oa_status": None,
        "content": str(item.get("content") or ""),
        "_score": item.get("score") or 0.0,
    }


def tavily_search(query: str, max_results: int | None = None) -> list:
    if not settings.tavily_api_key:
        return []
    max_results = max_results or settings.tavily_max_results
    ckey = _cache_key("tavily", query, {"max_results": max_results})
    cached = _cache_get(ckey)
    if cached is not None:
        _stat("tavily", cache_hits=1)
        return list(cached)

    body = {
        "api_key": settings.tavily_api_key,
        "query": query,
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False,
    }
    data, err = _http_request(
        "POST", "https://api.tavily.com/search",
        json_body=body, endpoint="tavily",
    )
    if not data or not isinstance(data, dict):
        logger.warning("Tavily returned no usable payload (%s); degrading to empty.",
                       (err or {}).get("status") or (err or {}).get("error"))
        return []

    results = data.get("results") or []
    normalized = [n for n in (_normalize_tavily(r) for r in results) if n]
    ordered = dedupe_and_order(normalized)
    _cache_set(ckey, ordered)
    return ordered

