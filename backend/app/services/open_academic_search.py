"""Free, keyless academic and research-paper retrieval (OpenAlex + arXiv + Crossref + Europe PMC)."""

import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

from app.config import settings
from app.services.retrieval_http import _stat, cached_provider_call

logger = logging.getLogger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ACADEMIC_TIMEOUT = 6.0
DEFAULT_USER_AGENT = "ResearchMindAI/1.0 (mailto:researchmind@example.org)"

_openalex_cooldown_until: float = 0.0
_openalex_lock = threading.Lock()


def _is_openalex_cooling() -> bool:
    with _openalex_lock:
        return time.time() < _openalex_cooldown_until


def _set_openalex_cooldown(seconds: float) -> None:
    global _openalex_cooldown_until
    with _openalex_lock:
        _openalex_cooldown_until = max(_openalex_cooldown_until, time.time() + max(5.0, seconds))


def reset_openalex_cooldown() -> None:
    global _openalex_cooldown_until
    with _openalex_lock:
        _openalex_cooldown_until = 0.0

ACADEMIC_PREFERRED_DOMAINS = {
    "scientific_research",
    "scientific",
    "healthcare",
    "technology",
    "agriculture",
    "education",
    "automotive",
    "law",
    "government_policy",
    "general",
}


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if not isinstance(word, str) or not isinstance(idxs, list):
            continue
        for idx in idxs:
            if isinstance(idx, int) and idx >= 0:
                positions.append((idx, word))
    if not positions:
        return ""
    positions.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positions)


def _clean_text(value: Any, limit: int = 2400) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def search_openalex(
    query: str,
    max_results: int = 5,
    from_year: int | None = None,
) -> list[dict[str, Any]]:
    """Query the OpenAlex works endpoint (optional OPENALEX_API_KEY; cools down cleanly on 429)."""
    query = _clean_text(query, 400)
    if not query or _is_openalex_cooling():
        return []

    params: dict[str, Any] = {
        "search": query,
        "per-page": max(1, min(int(max_results), 10)),
        "select": (
            "id,doi,title,publication_year,publication_date,"
            "abstract_inverted_index,authorships,primary_location,"
            "open_access,cited_by_count"
        ),
    }
    if from_year:
        params["filter"] = f"from_publication_date:{int(from_year)}-01-01"
    api_key = str(getattr(settings, "openalex_api_key", "") or "").strip()
    if api_key:
        params["api_key"] = api_key

    _stat("openalex", calls=1)
    try:
        resp = None
        for attempt in range(2):
            resp = requests.get(
                OPENALEX_WORKS_URL,
                params=params,
                headers={"User-Agent": DEFAULT_USER_AGENT},
                timeout=ACADEMIC_TIMEOUT,
            )
            if resp.status_code == 429:
                body = str(getattr(resp, "text", "") or "").lower()
                retry_hdr = (getattr(resp, "headers", None) or {}).get("Retry-After")
                retry_sec = None
                try:
                    retry_sec = float(retry_hdr) if retry_hdr else None
                except (TypeError, ValueError):
                    retry_sec = None
                # Daily shared-IP budget exhausted: do NOT sleep/retry; cool down immediately.
                if "insufficient budget" in body or "daily budget" in body or (retry_sec and retry_sec > 30):
                    cooldown = min(1800.0, retry_sec or 900.0)
                    _set_openalex_cooldown(cooldown)
                    _stat("openalex", errors=1)
                    logger.warning(
                        "OpenAlex daily budget exhausted (HTTP 429); cooling down %.0fs and using Crossref/arXiv/EuropePMC fallback.",
                        cooldown,
                    )
                    return []
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                _set_openalex_cooldown(60.0)
            break
        if resp is None or resp.status_code != 200:
            _stat("openalex", errors=1)
            logger.warning("OpenAlex returned HTTP %s", getattr(resp, "status_code", "unknown"))
            return []
        payload = resp.json()
    except Exception as exc:
        _stat("openalex", errors=1)
        logger.warning("OpenAlex search unavailable: %s", str(exc)[:160])
        return []

    results: list[dict[str, Any]] = []
    for work in (payload.get("results") or []):
        if not isinstance(work, dict):
            continue
        title = _clean_text(work.get("title"), 220)
        abstract = _clean_text(
            _reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
            2400,
        )
        if not title or len(abstract) < 60:
            continue

        raw_doi = str(work.get("doi") or "").strip()
        doi = raw_doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
        primary_loc = work.get("primary_location") or {}
        source_info = (primary_loc.get("source") or {}) if isinstance(primary_loc, dict) else {}
        landing_url = (
            primary_loc.get("landing_page_url")
            if isinstance(primary_loc, dict)
            else None
        )
        url = str(landing_url or raw_doi or work.get("id") or "").strip()
        if not url:
            continue

        authors = [
            str((a.get("author") or {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:6]
            if isinstance(a, dict)
        ]
        authors = [a for a in authors if a]
        venue = _clean_text(source_info.get("display_name"), 200) or None
        pub_date = work.get("publication_date") or (
            f"{work['publication_year']}-01-01"
            if work.get("publication_year")
            else None
        )
        oa_info = work.get("open_access") or {}
        oa_status = oa_info.get("oa_status") if isinstance(oa_info, dict) else None

        results.append({
            "source_type": "scholarly",
            "title": title,
            "url": url[:250],
            "doi": doi[:180] if doi else None,
            "authors": authors,
            "venue": venue,
            "published_date": pub_date,
            "oa_status": oa_status,
            "content": abstract,
            "provider_score": None,
        })

    return results


def search_arxiv(
    query: str,
    max_results: int = 4,
) -> list[dict[str, Any]]:
    """Query the free arXiv Atom API without requiring an API key."""
    query = _clean_text(query, 300)
    if not query:
        return []

    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max(1, min(int(max_results), 8)),
    }
    _stat("arxiv", calls=1)
    try:
        resp = requests.get(
            ARXIV_API_URL,
            params=params,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=ACADEMIC_TIMEOUT,
        )
        if resp.status_code != 200:
            _stat("arxiv", errors=1)
            logger.warning("arXiv returned HTTP %s", resp.status_code)
            return []
        root = ET.fromstring(resp.text)
    except Exception as exc:
        _stat("arxiv", errors=1)
        logger.warning("arXiv search unavailable: %s", str(exc)[:160])
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns), 220)
        summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns), 2400)
        url = _clean_text(entry.findtext("atom:id", default="", namespaces=ns), 250)
        published = _clean_text(entry.findtext("atom:published", default="", namespaces=ns), 30)
        if not title or len(summary) < 60 or not url:
            continue
        authors = [
            _clean_text(author.findtext("atom:name", default="", namespaces=ns), 120)
            for author in entry.findall("atom:author", ns)[:6]
        ]
        authors = [a for a in authors if a]
        results.append({
            "source_type": "scholarly",
            "title": title,
            "url": url,
            "doi": None,
            "authors": authors,
            "venue": "arXiv preprint",
            "published_date": published[:10] if len(published) >= 10 else None,
            "oa_status": "green",
            "content": summary,
            "provider_score": None,
        })

    return results


def search_crossref(
    query: str,
    max_results: int = 4,
    from_year: int | None = None,
) -> list[dict[str, Any]]:
    """Query the free keyless Crossref works API for peer-reviewed papers with abstracts."""
    query = _clean_text(query, 300)
    if not query:
        return []

    filters = ["has-abstract:true"]
    if from_year:
        filters.append(f"from-pub-date:{int(from_year)}-01-01")
    params = {
        "query": query,
        "rows": max(1, min(int(max_results), 8)),
        "filter": ",".join(filters),
    }
    _stat("crossref", calls=1)
    try:
        resp = requests.get(
            CROSSREF_WORKS_URL,
            params=params,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=ACADEMIC_TIMEOUT,
        )
        if resp.status_code != 200:
            _stat("crossref", errors=1)
            return []
        payload = resp.json()
    except Exception:
        _stat("crossref", errors=1)
        return []

    items = ((payload.get("message") or {}).get("items") or []) if isinstance(payload, dict) else []
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        titles = item.get("title") or []
        title = _clean_text(titles[0] if isinstance(titles, list) and titles else titles, 220)
        raw_abstract = str(item.get("abstract") or "")
        abstract = _clean_text(re.sub(r"<[^>]+>", " ", raw_abstract), 2400)
        if not title or len(abstract) < 60:
            continue
        doi = str(item.get("DOI") or "").strip()
        url = str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
        if not url:
            continue
        authors = []
        for author in (item.get("author") or [])[:6]:
            if isinstance(author, dict):
                full = " ".join(p for p in (author.get("given"), author.get("family")) if p).strip()
                if full:
                    authors.append(full)
        containers = item.get("container-title") or []
        venue = _clean_text(containers[0] if isinstance(containers, list) and containers else containers, 200) or None
        pub_date = None
        for date_key in ("published-print", "published-online", "issued", "created"):
            parts = ((item.get(date_key) or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                y = parts[0]
                m = parts[1] if len(parts) > 1 and isinstance(parts[1], int) else 1
                d = parts[2] if len(parts) > 2 and isinstance(parts[2], int) else 1
                pub_date = f"{y:04d}-{m:02d}-{d:02d}"
                break
        results.append({
            "source_type": "scholarly",
            "title": title,
            "url": url[:250],
            "doi": doi[:180] if doi else None,
            "authors": authors,
            "venue": venue,
            "published_date": pub_date,
            "oa_status": None,
            "content": abstract,
            "provider_score": None,
        })
    return results


def search_europe_pmc(
    query: str,
    max_results: int = 4,
) -> list[dict[str, Any]]:
    """Query the free keyless Europe PMC API for biomedical and life-science papers."""
    query = _clean_text(query, 300)
    if not query:
        return []

    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": max(1, min(int(max_results), 8)),
    }
    _stat("europe_pmc", calls=1)
    try:
        resp = requests.get(
            EUROPE_PMC_URL,
            params=params,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=ACADEMIC_TIMEOUT,
        )
        if resp.status_code != 200:
            _stat("europe_pmc", errors=1)
            return []
        payload = resp.json()
    except Exception:
        _stat("europe_pmc", errors=1)
        return []

    items = ((payload.get("resultList") or {}).get("result") or []) if isinstance(payload, dict) else []
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = _clean_text(item.get("title"), 220)
        abstract = _clean_text(re.sub(r"<[^>]+>", " ", str(item.get("abstractText") or "")), 2400)
        if not title or len(abstract) < 60:
            continue
        doi = str(item.get("doi") or "").strip()
        pmid = str(item.get("pmid") or "").strip()
        pmcid = str(item.get("pmcid") or "").strip()
        url = (
            f"https://doi.org/{doi}"
            if doi
            else (
                f"https://europepmc.org/article/PMC/{pmcid}"
                if pmcid
                else (f"https://europepmc.org/article/MED/{pmid}" if pmid else "")
            )
        )
        if not url:
            continue
        raw_authors = str(item.get("authorString") or "")
        authors = [a.strip(" .") for a in raw_authors.split(",") if a.strip()][:6]
        venue = _clean_text(
            ((item.get("journalInfo") or {}).get("journal") or {}).get("title")
            or item.get("journalTitle"),
            200,
        ) or None
        pub_date = _clean_text(item.get("firstPublicationDate") or item.get("pubYear"), 20) or None
        if pub_date and len(pub_date) == 4 and pub_date.isdigit():
            pub_date = f"{pub_date}-01-01"
        results.append({
            "source_type": "scholarly",
            "title": title,
            "url": url[:250],
            "doi": doi[:180] if doi else None,
            "authors": authors,
            "venue": venue,
            "published_date": pub_date,
            "oa_status": "gold" if str(item.get("isOpenAccess") or "").upper() == "Y" else None,
            "content": abstract,
            "provider_score": None,
        })
    return results


def search_open_academic(
    query: str,
    domain: str = "general",
    max_results: int = 5,
    from_year: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve open research papers from OpenAlex with arXiv, Europe PMC, and Crossref fallbacks."""
    papers: list[dict[str, Any]] = []
    if not _is_openalex_cooling():
        papers = list(
            cached_provider_call(
                "openalex",
                {"q": query, "max": max_results, "from_year": from_year},
                lambda: search_openalex(query, max_results=max_results, from_year=from_year),
            )
        )

    if len(papers) < 2 and domain in {"scientific_research", "technology", "healthcare", "automotive"}:
        arxiv_papers = cached_provider_call(
            "arxiv",
            {"q": query, "max": max(2, max_results // 2)},
            lambda: search_arxiv(query, max_results=max(2, max_results // 2)),
        )
        papers.extend(arxiv_papers)

    if len(papers) < 2 and domain in {"healthcare", "scientific_research"}:
        epmc_papers = cached_provider_call(
            "europe_pmc",
            {"q": query, "max": max(2, max_results // 2)},
            lambda: search_europe_pmc(query, max_results=max(2, max_results // 2)),
        )
        papers.extend(epmc_papers)

    if len(papers) < 2:
        crossref_papers = cached_provider_call(
            "crossref",
            {"q": query, "max": max(2, max_results // 2), "from_year": from_year},
            lambda: search_crossref(query, max_results=max(2, max_results // 2), from_year=from_year),
        )
        papers.extend(crossref_papers)

    return papers
