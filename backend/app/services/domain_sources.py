"""Free, keyless domain-specific open knowledge connectors across all 9 canonical domains.

Connectors included (all zero-API-key, zero-CAPTCHA):
- ERIC API (api.ies.ed.gov)             -> education, scientific_research
- ClinicalTrials.gov API v2             -> healthcare
- NCBI PubMed E-Utilities               -> healthcare, scientific_research
- DOAJ Open Access Articles API         -> all 9 domains (carries CC-BY / CC0 license metadata)
- World Bank Documents & Reports API    -> government_policy, agriculture, education, general (economics)
- Federal Register Official Rules API   -> law, government_policy, automotive, healthcare
- Wikipedia Action Extracts API         -> technology, automotive, law, agriculture, scientific_research, general
- Hacker News Algolia Technical API     -> technology
"""

from __future__ import annotations

import html
import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote, urlparse

import requests

from app.services.retrieval_http import _stat, cached_provider_call

logger = logging.getLogger(__name__)

DOMAIN_API_TIMEOUT = 6.5
DEFAULT_HEADERS = {
    "User-Agent": "ResearchMindAI/1.0 (Academic & Domain Research Assistant; mailto:researchmind@example.org)",
    "Accept": "application/json, application/xml, text/xml, */*",
}

ERIC_API_URL = "https://api.ies.ed.gov/eric/"
CLINICAL_TRIALS_URL = "https://clinicaltrials.gov/api/v2/studies"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
DOAJ_ARTICLES_URL = "https://doaj.org/api/search/articles/"
WORLD_BANK_URL = "https://search.worldbank.org/api/v2/wds"
FEDERAL_REGISTER_URL = "https://www.federalregister.gov/api/v1/documents.json"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search"


def _clean_text(value: Any, limit: int = 2400) -> str:
    raw = html.unescape(str(value or ""))
    raw = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()[:limit]


def _normalize_https_url(url: str) -> str:
    url = str(url or "").strip()
    if url.startswith("http://"):
        parsed = urlparse(url)
        if parsed.hostname in {
            "documents.worldbank.org",
            "openknowledge.worldbank.org",
            "eric.ed.gov",
            "www.federalregister.gov",
            "federalregister.gov",
            "clinicaltrials.gov",
            "doaj.org",
            "doi.org",
            "dx.doi.org",
            "pubmed.ncbi.nlm.nih.gov",
            "en.wikipedia.org",
        }:
            return "https://" + url[len("http://") :]
    return url


def search_eric(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """US Dept. of Education ERIC API (1.8M+ education research records)."""
    query = _clean_text(query, 300)
    if not query:
        return []

    params = {
        "search": query,
        "rows": max(1, min(int(max_results), 8)),
        "format": "json",
    }
    _stat("eric", calls=1)
    try:
        resp = requests.get(ERIC_API_URL, params=params, headers=DEFAULT_HEADERS, timeout=DOMAIN_API_TIMEOUT)
        if resp.status_code != 200:
            _stat("eric", errors=1)
            return []
        docs = ((resp.json().get("response") or {}).get("docs") or [])
    except Exception as exc:
        _stat("eric", errors=1)
        logger.debug("ERIC search unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        eric_id = _clean_text(doc.get("id"), 40)
        title = _clean_text(doc.get("title"), 220)
        abstract = _clean_text(doc.get("description"), 2400)
        if not title or len(abstract) < 80:
            continue
        url = _normalize_https_url(doc.get("url") or (f"https://eric.ed.gov/?id={eric_id}" if eric_id else ""))
        if not url:
            continue
        authors = doc.get("author") or []
        if isinstance(authors, str):
            authors = [authors]
        authors = [_clean_text(a, 100) for a in authors[:6] if _clean_text(a, 100)]
        year = doc.get("publicationdateyear")
        pub_date = f"{int(year):04d}-01-01" if isinstance(year, int) or (isinstance(year, str) and year.isdigit()) else None
        venue = _clean_text(doc.get("source"), 180) or "ERIC (US Dept. of Education)"
        results.append({
            "source_type": "scholarly",
            "title": title,
            "url": url[:250],
            "doi": None,
            "authors": authors,
            "venue": venue,
            "organization": "Education Resources Information Center (ERIC)",
            "published_date": pub_date,
            "content": abstract,
            "provider_score": 0.85,
        })
    return results


def search_clinical_trials(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """NIH ClinicalTrials.gov API v2 (interventional & observational clinical studies)."""
    query = _clean_text(query, 300)
    if not query:
        return []

    params = {
        "query.term": query,
        "pageSize": max(1, min(int(max_results), 6)),
        "format": "json",
    }
    _stat("clinical_trials", calls=1)
    try:
        resp = requests.get(CLINICAL_TRIALS_URL, params=params, headers=DEFAULT_HEADERS, timeout=DOMAIN_API_TIMEOUT)
        if resp.status_code != 200:
            _stat("clinical_trials", errors=1)
            return []
        studies = resp.json().get("studies") or []
    except Exception as exc:
        _stat("clinical_trials", errors=1)
        logger.debug("ClinicalTrials.gov search unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for study in studies:
        if not isinstance(study, dict):
            continue
        proto = study.get("protocolSection") or {}
        ident = proto.get("identificationModule") or {}
        desc = proto.get("descriptionModule") or {}
        status_mod = proto.get("statusModule") or {}
        sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}

        nct_id = _clean_text(ident.get("nctId"), 40)
        title = _clean_text(ident.get("briefTitle") or ident.get("officialTitle"), 220)
        summary = _clean_text(
            f"{desc.get('briefSummary') or ''} {desc.get('detailedDescription') or ''}",
            2400,
        )
        if not nct_id or not title or len(summary) < 80:
            continue
        url = f"https://clinicaltrials.gov/study/{nct_id}"
        sponsor = _clean_text((sponsor_mod.get("leadSponsor") or {}).get("name"), 160)
        raw_date = (
            ((status_mod.get("lastUpdatePostDateStruct") or {}).get("date"))
            or ((status_mod.get("startDateStruct") or {}).get("date"))
            or ""
        )
        pub_date = raw_date[:10] if len(raw_date) >= 10 else (f"{raw_date[:7]}-01" if len(raw_date) == 7 else None)
        results.append({
            "source_type": "scholarly",
            "title": f"{title} ({nct_id})",
            "url": url,
            "doi": None,
            "authors": [sponsor] if sponsor else [],
            "venue": "ClinicalTrials.gov (NIH)",
            "organization": sponsor or "U.S. National Library of Medicine",
            "published_date": pub_date,
            "license": "PDM-1.0",
            "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
            "attribution": f"ClinicalTrials.gov record {nct_id} ({sponsor or 'NIH/NLM'}), U.S. Public Domain",
            "content": summary,
            "provider_score": 0.88,
            "public_corpus_record": {
                "provider_id": "us-gov-public-domain",
                "record_id": f"ctgov-{nct_id}",
                "title": f"{title} ({nct_id})"[:250],
                "source_url": url,
                "license": "PDM-1.0",
                "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                "attribution": f"ClinicalTrials.gov record {nct_id} ({sponsor or 'NIH/NLM'}), U.S. Public Domain",
                "rights_verified": True,
                "domains": ["healthcare", "scientific_research"],
            },
        })
    return results


def search_pubmed(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """NCBI PubMed ESearch + EFetch XML for biomedical research abstracts."""
    query = _clean_text(query, 280)
    if not query:
        return []

    _stat("pubmed", calls=1)
    try:
        es = requests.get(
            PUBMED_ESEARCH_URL,
            params={"db": "pubmed", "term": query, "retmax": max(1, min(int(max_results), 5)), "retmode": "json", "sort": "relevance"},
            headers=DEFAULT_HEADERS,
            timeout=DOMAIN_API_TIMEOUT,
        )
        if es.status_code != 200:
            _stat("pubmed", errors=1)
            return []
        id_list = ((es.json().get("esearchresult") or {}).get("idlist") or [])
        if not id_list:
            return []
        ef = requests.get(
            PUBMED_EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(id_list[:5]), "retmode": "xml"},
            headers=DEFAULT_HEADERS,
            timeout=DOMAIN_API_TIMEOUT,
        )
        if ef.status_code != 200:
            _stat("pubmed", errors=1)
            return []
        root = ET.fromstring(ef.text)
    except Exception as exc:
        _stat("pubmed", errors=1)
        logger.debug("PubMed search unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _clean_text(article.findtext(".//MedlineCitation/PMID"), 30)
        title = _clean_text("".join(article.find(".//ArticleTitle").itertext()) if article.find(".//ArticleTitle") is not None else "", 220)
        abs_parts = [
            "".join(elem.itertext())
            for elem in article.findall(".//Abstract/AbstractText")
        ]
        abstract = _clean_text(" ".join(abs_parts), 2400)
        if not pmid or not title or len(abstract) < 80:
            continue
        journal = _clean_text(article.findtext(".//Journal/Title"), 180) or "PubMed"
        year = _clean_text(article.findtext(".//JournalIssue/PubDate/Year") or article.findtext(".//ArticleDate/Year"), 10)
        pub_date = f"{year}-01-01" if len(year) == 4 and year.isdigit() else None
        doi = None
        for aid in article.findall(".//ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi" and aid.text:
                doi = aid.text.strip()
                break
        authors = []
        for auth in article.findall(".//AuthorList/Author")[:6]:
            fore = _clean_text(auth.findtext("ForeName"), 60)
            last = _clean_text(auth.findtext("LastName"), 60)
            full = " ".join(p for p in (fore, last) if p).strip()
            if full:
                authors.append(full)
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        results.append({
            "source_type": "scholarly",
            "title": title,
            "url": url,
            "doi": doi[:180] if doi else None,
            "authors": authors,
            "venue": journal,
            "published_date": pub_date,
            "content": abstract,
            "provider_score": 0.90,
        })
    return results


def search_doaj(query: str, domain: str = "general", max_results: int = 4) -> list[dict[str, Any]]:
    """Directory of Open Access Journals (DOAJ) — peer-reviewed open-access papers across all domains."""
    query = _clean_text(query, 240)
    if not query:
        return []

    url = f"{DOAJ_ARTICLES_URL}{quote(query)}"
    _stat("doaj", calls=1)
    try:
        resp = requests.get(
            url,
            params={"pageSize": max(1, min(int(max_results), 8))},
            headers=DEFAULT_HEADERS,
            timeout=DOMAIN_API_TIMEOUT,
        )
        if resp.status_code != 200:
            _stat("doaj", errors=1)
            return []
        items = resp.json().get("results") or []
    except Exception as exc:
        _stat("doaj", errors=1)
        logger.debug("DOAJ search unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        article_id = _clean_text(item.get("id"), 60)
        bib = item.get("bibjson") or {}
        title = _clean_text(bib.get("title"), 220)
        abstract = _clean_text(bib.get("abstract"), 2400)
        if not title or len(abstract) < 80:
            continue
        doi = None
        for ident in (bib.get("identifier") or []):
            if isinstance(ident, dict) and str(ident.get("type") or "").lower() == "doi" and ident.get("id"):
                doi = str(ident["id"]).strip().replace("https://doi.org/", "").replace("http://doi.org/", "")
                break
        link_url = ""
        for lnk in (bib.get("link") or []):
            if isinstance(lnk, dict) and lnk.get("url"):
                link_url = str(lnk["url"]).strip()
                break
        canonical_doaj_url = f"https://doaj.org/article/{article_id}" if article_id else ""
        resolved_url = _normalize_https_url(
            (f"https://doi.org/{doi}" if doi else "") or canonical_doaj_url or link_url
        )
        if not resolved_url:
            continue

        authors = [
            _clean_text(a.get("name"), 100)
            for a in (bib.get("author") or [])[:6]
            if isinstance(a, dict) and _clean_text(a.get("name"), 100)
        ]
        journal = bib.get("journal") or {}
        venue = _clean_text(journal.get("title"), 180) or "DOAJ Open Access Journal"
        year = str(bib.get("year") or "").strip()
        month = str(bib.get("month") or "01").strip()
        pub_date = None
        if len(year) == 4 and year.isdigit():
            m_int = int(month) if month.isdigit() and 1 <= int(month) <= 12 else 1
            pub_date = f"{int(year):04d}-{m_int:02d}-01"

        # Inspect journal license for verified CC-BY-4.0 / CC0-1.0 public corpus eligibility
        lic_id = None
        lic_url = None
        for lic in (journal.get("license") or []):
            if not isinstance(lic, dict):
                continue
            lic_type = str(lic.get("type") or "").upper().strip()
            if lic_type in {"CC BY", "CC-BY", "CC BY 4.0", "CC-BY-4.0"}:
                lic_id = "CC-BY-4.0"
                lic_url = "https://creativecommons.org/licenses/by/4.0/"
                break
            if lic_type in {"CC0", "CC0 1.0", "CC0-1.0"}:
                lic_id = "CC0-1.0"
                lic_url = "https://creativecommons.org/publicdomain/zero/1.0/"
                break

        attribution = f"{', '.join(authors) or 'Authors'} ({year or 'n.d.'}), {venue}, via DOAJ ({article_id})"
        entry: dict[str, Any] = {
            "source_type": "scholarly",
            "title": title,
            "url": resolved_url[:250],
            "doi": doi[:180] if doi else None,
            "authors": authors,
            "venue": venue,
            "published_date": pub_date,
            "oa_status": "gold",
            "content": abstract,
            "provider_score": 0.86,
        }
        if lic_id and lic_url and article_id and canonical_doaj_url:
            entry["license"] = lic_id
            entry["license_url"] = lic_url
            entry["attribution"] = attribution
            entry["public_corpus_record"] = {
                "provider_id": "doaj-open-access",
                "record_id": article_id,
                "title": title[:250],
                "source_url": canonical_doaj_url,
                "license": lic_id,
                "license_url": lic_url,
                "attribution": attribution,
                "rights_verified": True,
                "domains": list(dict.fromkeys([domain, "general"])),
            }
        results.append(entry)
    return results


def search_world_bank(query: str, domain: str = "government_policy", max_results: int = 3) -> list[dict[str, Any]]:
    """World Bank Open Knowledge / Documents & Reports API (CC-BY 4.0 policy, economics, agriculture, education)."""
    query = _clean_text(query, 260)
    if not query:
        return []

    params = {
        "format": "json",
        "qterm": query,
        "rows": max(1, min(int(max_results), 6)),
    }
    _stat("world_bank", calls=1)
    try:
        resp = requests.get(WORLD_BANK_URL, params=params, headers=DEFAULT_HEADERS, timeout=DOMAIN_API_TIMEOUT)
        if resp.status_code != 200:
            _stat("world_bank", errors=1)
            return []
        docs_map = resp.json().get("documents") or {}
    except Exception as exc:
        _stat("world_bank", errors=1)
        logger.debug("World Bank search unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for doc_key, doc in docs_map.items():
        if doc_key == "facets" or not isinstance(doc, dict):
            continue
        doc_id = _clean_text(doc.get("id") or doc_key, 50)
        title = _clean_text(doc.get("display_title"), 220)
        abs_obj = doc.get("abstracts")
        raw_abs = abs_obj.get("cdata!") if isinstance(abs_obj, dict) else abs_obj
        abstract = _clean_text(raw_abs, 2400)
        if not title or len(abstract) < 80:
            continue
        raw_url = str(doc.get("url") or "").strip()
        url = _normalize_https_url(raw_url)
        if not url.startswith("https://"):
            url = f"https://documents.worldbank.org/en/publication/documents-reports/documentdetail/{doc_id}"
        raw_date = _clean_text(doc.get("docdt"), 25)
        pub_date = raw_date[:10] if len(raw_date) >= 10 else None
        entry: dict[str, Any] = {
            "source_type": "scholarly",
            "title": title,
            "url": url[:250],
            "doi": None,
            "authors": ["World Bank Group"],
            "venue": "World Bank Documents & Reports",
            "organization": "World Bank",
            "published_date": pub_date,
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": f"World Bank Group ({pub_date[:4] if pub_date else 'n.d.'}), {title}",
            "content": abstract,
            "provider_score": 0.85,
        }
        parsed_host = urlparse(url).hostname or ""
        if doc_id and parsed_host in {"documents.worldbank.org", "openknowledge.worldbank.org", "search.worldbank.org"}:
            wb_domains = [d for d in dict.fromkeys([domain, "general"]) if d in {"government_policy", "agriculture", "education", "healthcare", "technology", "general"}]
            if wb_domains:
                entry["public_corpus_record"] = {
                    "provider_id": "worldbank-cc-by",
                    "record_id": f"wb-{doc_id}",
                    "title": title[:250],
                    "source_url": url[:250],
                    "license": "CC-BY-4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": f"World Bank Group, {title} (Record {doc_id}), CC BY 4.0",
                    "rights_verified": True,
                    "domains": wb_domains,
                }
        results.append(entry)
    return results


def search_federal_register(query: str, domain: str = "law", max_results: int = 3) -> list[dict[str, Any]]:
    """U.S. Federal Register API — official rules, proposed rules, and regulatory notices (Public Domain)."""
    query = _clean_text(query, 260)
    if not query:
        return []

    params = {
        "conditions[term]": query,
        "per_page": max(1, min(int(max_results), 6)),
    }
    _stat("federal_register", calls=1)
    try:
        resp = requests.get(FEDERAL_REGISTER_URL, params=params, headers=DEFAULT_HEADERS, timeout=DOMAIN_API_TIMEOUT)
        if resp.status_code != 200:
            _stat("federal_register", errors=1)
            return []
        items = resp.json().get("results") or []
    except Exception as exc:
        _stat("federal_register", errors=1)
        logger.debug("Federal Register search unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        doc_num = _clean_text(item.get("document_number"), 50)
        title = _clean_text(item.get("title"), 220)
        abstract = _clean_text(item.get("abstract") or item.get("excerpts"), 2400)
        url = _normalize_https_url(item.get("html_url") or "")
        if not doc_num or not title or len(abstract) < 80 or not url.startswith("https://"):
            continue
        agencies = [
            _clean_text(ag.get("name"), 120)
            for ag in (item.get("agencies") or [])[:4]
            if isinstance(ag, dict) and _clean_text(ag.get("name"), 120)
        ]
        pub_date = _clean_text(item.get("publication_date"), 15) or None
        attribution = f"U.S. Federal Register ({doc_num}), {', '.join(agencies) or 'Federal Agency'}, U.S. Public Domain"
        results.append({
            "source_type": "web",
            "title": title,
            "url": url[:250],
            "doi": None,
            "authors": agencies,
            "venue": "Federal Register",
            "organization": agencies[0] if agencies else "U.S. Government",
            "jurisdiction": "US",
            "published_date": pub_date,
            "license": "PDM-1.0",
            "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
            "attribution": attribution,
            "content": abstract,
            "provider_score": 0.84,
            "public_corpus_record": {
                "provider_id": "us-gov-public-domain",
                "record_id": f"fedreg-{doc_num}",
                "title": title[:250],
                "source_url": url[:250],
                "license": "PDM-1.0",
                "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                "attribution": attribution,
                "rights_verified": True,
                "domains": list(dict.fromkeys([domain, "general"])),
            },
        })
    return results


def search_wikipedia_extracts(query: str, max_results: int = 2) -> list[dict[str, Any]]:
    """Rich introductory reference extracts from Wikipedia Action API (up to 1800 chars per article)."""
    query = _clean_text(query, 240)
    if not query:
        return []

    _stat("wikipedia_extracts", calls=1)
    try:
        sr = requests.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max(1, min(int(max_results), 4)),
                "format": "json",
            },
            headers=DEFAULT_HEADERS,
            timeout=DOMAIN_API_TIMEOUT,
        )
        if sr.status_code != 200:
            _stat("wikipedia_extracts", errors=1)
            return []
        hits = ((sr.json().get("query") or {}).get("search") or [])
        page_ids = [str(h["pageid"]) for h in hits if isinstance(h, dict) and h.get("pageid")]
        if not page_ids:
            return []

        ex = requests.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "pageids": "|".join(page_ids[:4]),
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "inprop": "url",
                "format": "json",
            },
            headers=DEFAULT_HEADERS,
            timeout=DOMAIN_API_TIMEOUT,
        )
        if ex.status_code != 200:
            _stat("wikipedia_extracts", errors=1)
            return []
        pages = ((ex.json().get("query") or {}).get("pages") or {})
    except Exception as exc:
        _stat("wikipedia_extracts", errors=1)
        logger.debug("Wikipedia extracts unavailable: %s", str(exc)[:140])
        return []

    results: list[dict[str, Any]] = []
    for pid in page_ids:
        page = pages.get(pid)
        if not isinstance(page, dict):
            continue
        title = _clean_text(page.get("title"), 200)
        extract = _clean_text(page.get("extract"), 1800)
        url = _normalize_https_url(page.get("fullurl") or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}")
        if not title or len(extract) < 120:
            continue
        touched = _clean_text(page.get("touched"), 20)
        pub_date = touched[:10] if len(touched) >= 10 else None
        results.append({
            "source_type": "web",
            "title": f"{title} — Wikipedia Reference",
            "url": url[:250],
            "doi": None,
            "authors": ["Wikipedia Contributors"],
            "venue": "Wikipedia",
            "published_date": pub_date,
            "content": extract,
            "provider_score": 0.75,
        })
    return results


def search_hn_tech(query: str, max_results: int = 2) -> list[dict[str, Any]]:
    """Hacker News Algolia technical stories with substantive engineering text."""
    query = _clean_text(query, 200)
    if not query:
        return []

    _stat("hn_algolia", calls=1)
    try:
        resp = requests.get(
            HN_ALGOLIA_URL,
            params={"query": query, "tags": "story", "hitsPerPage": max(2, min(int(max_results) * 3, 8))},
            headers=DEFAULT_HEADERS,
            timeout=DOMAIN_API_TIMEOUT,
        )
        if resp.status_code != 200:
            _stat("hn_algolia", errors=1)
            return []
        hits = resp.json().get("hits") or []
    except Exception:
        _stat("hn_algolia", errors=1)
        return []

    results: list[dict[str, Any]] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        title = _clean_text(hit.get("title"), 200)
        story_text = _clean_text(hit.get("story_text"), 2000)
        url = str(hit.get("url") or "").strip()
        if not title or len(story_text) < 100 or not url.startswith(("http://", "https://")):
            continue
        created = _clean_text(hit.get("created_at"), 20)
        results.append({
            "source_type": "web",
            "title": title,
            "url": url[:250],
            "doi": None,
            "authors": [_clean_text(hit.get("author"), 80)] if hit.get("author") else [],
            "venue": "Hacker News Technical Archive",
            "published_date": created[:10] if len(created) >= 10 else None,
            "content": story_text,
            "provider_score": 0.70,
        })
        if len(results) >= max_results:
            break
    return results


def _connectors_for_domain(domain: str, query: str) -> list[tuple[str, Any]]:
    """Return domain-tailored free keyless provider callables."""
    d = str(domain or "general").strip().lower()
    if d == "education":
        return [
            ("eric", lambda: search_eric(query, max_results=4)),
            ("doaj", lambda: search_doaj(query, domain="education", max_results=3)),
            ("world_bank", lambda: search_world_bank(query, domain="education", max_results=2)),
        ]
    if d == "healthcare":
        return [
            ("clinical_trials", lambda: search_clinical_trials(query, max_results=3)),
            ("pubmed", lambda: search_pubmed(query, max_results=3)),
            ("doaj", lambda: search_doaj(query, domain="healthcare", max_results=3)),
        ]
    if d == "scientific_research":
        return [
            ("doaj", lambda: search_doaj(query, domain="scientific_research", max_results=3)),
            ("pubmed", lambda: search_pubmed(query, max_results=2)),
            ("wikipedia_extracts", lambda: search_wikipedia_extracts(query, max_results=2)),
        ]
    if d == "agriculture":
        return [
            ("doaj", lambda: search_doaj(query, domain="agriculture", max_results=4)),
            ("world_bank", lambda: search_world_bank(query, domain="agriculture", max_results=3)),
            ("wikipedia_extracts", lambda: search_wikipedia_extracts(query, max_results=2)),
        ]
    if d == "government_policy":
        return [
            ("world_bank", lambda: search_world_bank(query, domain="government_policy", max_results=3)),
            ("federal_register", lambda: search_federal_register(query, domain="government_policy", max_results=3)),
            ("doaj", lambda: search_doaj(query, domain="government_policy", max_results=2)),
        ]
    if d == "law":
        return [
            ("federal_register", lambda: search_federal_register(query, domain="law", max_results=3)),
            ("doaj", lambda: search_doaj(query, domain="law", max_results=3)),
            ("wikipedia_extracts", lambda: search_wikipedia_extracts(query, max_results=2)),
        ]
    if d == "technology":
        return [
            ("doaj", lambda: search_doaj(query, domain="technology", max_results=3)),
            ("wikipedia_extracts", lambda: search_wikipedia_extracts(query, max_results=2)),
            ("hn_algolia", lambda: search_hn_tech(query, max_results=2)),
        ]
    if d == "automotive":
        return [
            ("doaj", lambda: search_doaj(query, domain="automotive", max_results=3)),
            ("federal_register", lambda: search_federal_register(query, domain="automotive", max_results=2)),
            ("wikipedia_extracts", lambda: search_wikipedia_extracts(query, max_results=2)),
        ]
    # general (including economics, business, interdisciplinary)
    return [
        ("world_bank", lambda: search_world_bank(query, domain="general", max_results=3)),
        ("doaj", lambda: search_doaj(query, domain="general", max_results=3)),
        ("wikipedia_extracts", lambda: search_wikipedia_extracts(query, max_results=2)),
    ]


def search_domain_sources(
    queries: list[str],
    domain: str = "general",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Query free keyless domain-specific APIs across up to 2 planned subqueries in parallel."""
    target_queries = [str(q).strip() for q in (queries or []) if str(q).strip()][:2]
    if not target_queries:
        return [], {"queries_attempted": 0, "candidates": 0, "providers_used": []}

    tasks: list[tuple[str, str, Any]] = []
    for sq in target_queries:
        for provider_name, fn in _connectors_for_domain(domain, sq):
            tasks.append((sq, provider_name, fn))

    collected: list[dict[str, Any]] = []
    providers_hit: list[str] = []

    def _run_task(sq: str, provider_name: str, fn: Any) -> tuple[str, str, list[dict[str, Any]]]:
        rows = cached_provider_call(
            f"domain_{provider_name}",
            {"q": sq, "domain": domain},
            fn,
        )
        return sq, provider_name, list(rows or [])

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(tasks)))) as pool:
        futures = [pool.submit(_run_task, sq, pname, fn) for sq, pname, fn in tasks]
        for fut in as_completed(futures):
            try:
                sq, pname, rows = fut.result()
            except Exception as exc:
                logger.debug("Domain connector task failed: %s", str(exc)[:140])
                continue
            if rows and pname not in providers_hit:
                providers_hit.append(pname)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                collected.append({
                    **row,
                    "retrieved_for_queries": [sq],
                    "domain_connector": pname,
                })

    return collected, {
        "queries_attempted": len(target_queries),
        "candidates": len(collected),
        "providers_used": sorted(providers_hit),
    }
