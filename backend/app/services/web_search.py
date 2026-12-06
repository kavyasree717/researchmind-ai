"""Web search retrieval: Tavily primary with free keyless Wikipedia + Google News RSS fallback."""

from datetime import datetime
from email.utils import parsedate_to_datetime
import html
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any, Optional

import requests
from tavily import TavilyClient

from app.config import settings
from app.services.retrieval_http import _backoff_sleep, _stat

logger = logging.getLogger(__name__)

_client: Optional[TavilyClient] = None

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
FREE_SEARCH_USER_AGENT = "ResearchMindAI/1.0 (https://github.com/researchmind-ai)"

ATTEMPTS = 3
RATE_LIMIT_COOLDOWN = 300
FAILURE_COOLDOWN = 60

_COOLDOWN_LOCK = threading.Lock()
_COOLDOWN_UNTIL = 0.0


def _cooling_left() -> float:
    with _COOLDOWN_LOCK:
        return max(0.0, _COOLDOWN_UNTIL - time.time())


def _set_cooldown(seconds: float):
    global _COOLDOWN_UNTIL
    with _COOLDOWN_LOCK:
        _COOLDOWN_UNTIL = time.time() + max(1.0, seconds)


def get_web_cooldown() -> float:
    return round(_cooling_left(), 1)


def get_client() -> TavilyClient:
    global _client
    if _client is None:
        if not settings.tavily_api_key:
            raise ValueError("TAVILY_API_KEY is not set in .env")
        _client = TavilyClient(api_key=settings.tavily_api_key)
    return _client


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "usage limit" in msg
        or "too many requests" in msg
        or ("exceeds" in msg and "limit" in msg)
    )


def _strip_html(raw: str) -> str:
    text = html.unescape(str(raw or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_rss_date(raw_date: str | None) -> str | None:
    if not raw_date:
        return None
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.date().isoformat()
    except Exception:
        try:
            return datetime.fromisoformat(raw_date.replace("Z", "+00:00")).date().isoformat()
        except Exception:
            return None


def search_wikipedia(
    query: str,
    max_results: int = 4,
) -> list[dict[str, Any]]:
    """Query the official free Wikipedia Action API for full plain-text extracts."""
    query = str(query or "").strip()
    if not query:
        return []
    _stat("wikipedia", calls=1)
    try:
        resp = requests.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query[:300],
                "gsrlimit": max(1, min(int(max_results), 8)),
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 1400,
                "inprop": "url",
                "format": "json",
            },
            headers={"User-Agent": FREE_SEARCH_USER_AGENT},
            timeout=min(10, settings.retrieval_timeout),
        )
        if resp.status_code != 200:
            _stat("wikipedia", errors=1)
            logger.warning("Wikipedia search returned HTTP %s", resp.status_code)
            return []
        pages = list((resp.json().get("query") or {}).get("pages", {}).values())
    except Exception as exc:
        _stat("wikipedia", errors=1)
        logger.warning("Wikipedia search failed: %s", str(exc)[:160])
        return []

    pages.sort(key=lambda p: int(p.get("index") or 999))
    results: list[dict[str, Any]] = []
    for idx, page in enumerate(pages):
        title = str(page.get("title") or "").strip()
        url = str(page.get("fullurl") or "").strip()
        extract = str(page.get("extract") or "").strip()
        if not title or not url or len(extract) < 60:
            continue
        results.append({
            "title": f"{title} - Wikipedia",
            "url": url,
            "raw_content": extract,
            "score": round(max(0.45, 0.85 - idx * 0.06), 3),
            "published_date": None,
        })
    return results


def search_google_news_rss(
    query: str,
    max_results: int = 5,
    time_range: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Query free, keyless Google News RSS for fresh timestamped web articles."""
    query = str(query or "").strip()
    if not query:
        return []
    rss_query = query[:260]
    when_map = {"day": "1d", "week": "7d", "month": "30d", "year": "1y"}
    when_token = when_map.get(str(time_range or "").lower())
    if when_token and "when:" not in rss_query.lower():
        rss_query = f"{rss_query} when:{when_token}"

    _stat("google_news_rss", calls=1)
    try:
        resp = requests.get(
            GOOGLE_NEWS_RSS_URL,
            params={
                "q": rss_query,
                "hl": "en-US",
                "gl": "US",
                "ceid": "US:en",
            },
            headers={"User-Agent": FREE_SEARCH_USER_AGENT},
            timeout=min(10, settings.retrieval_timeout),
        )
        if resp.status_code != 200:
            _stat("google_news_rss", errors=1)
            logger.warning("Google News RSS returned HTTP %s", resp.status_code)
            return []
        root = ET.fromstring(resp.text)
    except Exception as exc:
        _stat("google_news_rss", errors=1)
        logger.warning("Google News RSS search failed: %s", str(exc)[:160])
        return []

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(root.findall(".//item")[: max(1, min(int(max_results), 10))]):
        title = _strip_html(item.findtext("title") or "")
        link = str(item.findtext("link") or "").strip()
        desc = _strip_html(item.findtext("description") or "")
        source_el = item.find("source")
        source_name = str(source_el.text or "").strip() if source_el is not None else ""
        source_url = str(source_el.attrib.get("url") or "").strip() if source_el is not None else ""
        pub_date = _parse_rss_date(item.findtext("pubDate"))
        content_parts = [part for part in (title, desc, f"Source: {source_name}" if source_name else "") if part]
        content = ". ".join(dict.fromkeys(content_parts))
        url = link or source_url
        if not title or not url or len(content) < 40:
            continue
        results.append({
            "title": title,
            "url": url,
            "raw_content": content,
            "score": round(max(0.4, 0.8 - idx * 0.05), 3),
            "published_date": pub_date,
        })
    return results


def search_free_web(
    query: str,
    max_results: int = 8,
    time_range: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Free, keyless web retrieval using official Wikipedia API + Google News RSS.
    Zero API key required and avoids HTML scraper CAPTCHAs.
    """
    limit = max(1, min(int(max_results), 12))
    news_quota = max(2, limit // 2) if time_range else max(2, limit // 3)
    wiki_quota = max(2, limit - news_quota)

    wiki_results = search_wikipedia(query, max_results=wiki_quota)
    news_results = search_google_news_rss(
        query,
        max_results=news_quota,
        time_range=time_range,
    )
    combined = (
        [*news_results, *wiki_results]
        if time_range
        else [*wiki_results, *news_results]
    )
    return _process_results(combined)[:limit]


def search_web(
    query: str,
    max_results: int = 8,
    time_range: Optional[str] = None,
    domain: str = "general",
    search_depth: str = "advanced",
) -> list[dict[str, Any]]:
    """
    Search the open web using Tavily as primary when configured, falling back
    cleanly to free keyless Wikipedia + Google News RSS when Tavily is
    unconfigured, cooling down, or unavailable.
    """
    _ = domain
    tavily_error: Exception | None = None

    if settings.tavily_api_key and _cooling_left() <= 0:
        client = get_client()
        params = {
            "query": query,
            "max_results": max_results,
            "search_depth": search_depth,
            "include_answer": False,
            "include_raw_content": True,
            "include_images": False,
        }
        if time_range:
            params["time_range"] = time_range

        _stat("tavily", calls=1)
        for attempt in range(ATTEMPTS):
            try:
                logger.info("Tavily search (attempt %d): %s", attempt + 1, query[:80])
                response = client.search(**params)
                results = response.get("results", [])
                processed = _process_results(results)
                logger.info("Tavily returned %d results", len(processed))
                if processed:
                    return processed
                break
            except Exception as exc:
                tavily_error = exc
                if _is_rate_limit_error(exc):
                    _stat("tavily", rate_limited=1, errors=1)
                    _set_cooldown(RATE_LIMIT_COOLDOWN)
                    logger.warning(
                        "Tavily rate-limited -> cooldown %ss. %s",
                        RATE_LIMIT_COOLDOWN,
                        str(exc)[:160],
                    )
                    break

                _stat("tavily", retries=1)
                logger.warning(
                    "Tavily attempt %d failed: %s",
                    attempt + 1,
                    str(exc)[:160],
                )
                if attempt < ATTEMPTS - 1:
                    _backoff_sleep(attempt)
                    continue

                _set_cooldown(FAILURE_COOLDOWN)
                _stat("tavily", errors=1)
                logger.error(
                    "Tavily failed after %d attempts -> cooldown %ss: %s",
                    ATTEMPTS,
                    FAILURE_COOLDOWN,
                    tavily_error,
                )

    free_results = search_free_web(
        query,
        max_results=max_results,
        time_range=time_range,
    )
    if free_results:
        return free_results

    if tavily_error is not None:
        raise tavily_error
    return []


def _process_results(
    results: list[Any],
) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    processed: list[dict[str, Any]] = []

    for result in results:
        url = str(result.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        title = str(result.get("title") or "").strip()
        content = str(result.get("raw_content") or result.get("content") or "").strip()

        if not title or not content:
            continue
        if _is_low_quality(url):
            continue

        processed.append({
            "title": title,
            "url": url,
            "content": content[:2400],
            "score": result.get("score", 0.0),
            "published_date": result.get("published_date"),
            "source_type": "web",
        })

    # Deterministic: score desc, url asc tie-break.
    processed.sort(key=lambda x: (-float(x.get("score") or 0), x.get("url") or ""))
    return processed


def _is_low_quality(url: str) -> bool:
    low_quality = [
        "pinterest.com", "facebook.com", "instagram.com",
        "tiktok.com", "twitter.com", "x.com",
        "bing.com/aclick", "googleadservices.com", "doubleclick.net",
        "adservice.google", "/aclick?", "youtube.com/watch", "youtu.be/",
    ]
    url_lower = url.lower()
    return any(d in url_lower for d in low_quality)
