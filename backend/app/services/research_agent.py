import logging
import math
import re
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

from app.config import settings
from app.services.query_analyzer import analyze_query
from app.services.web_search import search_web
from app.services.open_academic_search import search_open_academic
from app.services.domain_sources import search_domain_sources
from app.services.public_corpus import auto_ingest_public_candidates
from app.services.embeddings import embed_texts
from app.services.retrieval_http import cached_provider_call, dedupe_and_order
from app.services.report_agent import classify_tier
from app.services.source_freshness import assess_document_freshness
from app.services.document_scope import (
    document_access_scope,
    document_session_scope,
)
from app.models.document import Document, DocumentChunk
from app.services.research_information import (
    clean_source_text,
    normalize_domain_name,
    normalize_research_evidence,
)
from app.services.document_retrieval import (
    document_query_terms,
    hybrid_rank_document_candidates,
)
from sqlalchemy import or_

logger = logging.getLogger(__name__)

MAX_EXTERNAL_EVIDENCE = 25
MAX_DOCUMENT_EVIDENCE = 8
MAX_CONTENT_LENGTH = 4000
MAX_SEARCH_QUERIES = 4
RESULTS_PER_QUERY = 10
MIN_CONTENT_LENGTH = 80
MIN_DOCUMENT_CONTENT_LENGTH = 80
MAX_PER_PUBLISHER = 2                # diversity

# PROVISIONAL — require calibration against a labeled relevance set.
MIN_SUBJECT_SCORE = 0.20
MIN_ACCEPT_RELEVANCE = 0.22  # calibrated on labeled retrieval data (best F1=0.727)
LEXICAL_WEIGHT = 0.35
SEMANTIC_WEIGHT = 0.65
RELEVANCE_BAND = 0.10                # freshness only reorders WITHIN a band
QUALITY_WEIGHT = {"primary": 1.0, "secondary": 0.9, "unknown": 0.75, "weak": 0.6}

PROVENANCE_FIELDS = ("doi", "venue", "authors")

MONTH_NAMES = {"january":1,"jan":1,"february":2,"feb":2,"march":3,"mar":3,"april":4,"apr":4,
               "may":5,"june":6,"jun":6,"july":7,"jul":7,"august":8,"aug":8,
               "september":9,"sep":9,"sept":9,"october":10,"oct":10,"november":11,"nov":11,
               "december":12,"dec":12}
URL_DATE_PATTERNS = [re.compile(r"/(20\d{2})/(\d{1,2})/(\d{1,2})(?:[/.\-?#]|$)"),
                     re.compile(r"/(20\d{2})-(\d{1,2})-(\d{1,2})(?:[/.\-?#]|$)"),
                     re.compile(r"/(20\d{2})/(\d{1,2})(?:[/.\-?#]|$)")]
ISO_DATE_PATTERN = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")
MONTH_NAME_PATTERN = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b")
DAY_MONTH_PATTERN = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(20\d{2})\b")


def _get(a, k, d=None):
    v = a.get(k, d) if isinstance(a, dict) else getattr(a, k, d)
    return d if v is None else v


def _safe_float(v, d=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return d
    if f != f or f in (float("inf"), float("-inf")):
        return d
    return f


def _build_date(y, m, d):
    try:
        y, m, d = int(y), int(m), int(d)
    except (TypeError, ValueError):
        return None
    if y < 1990:
        return None
    try:
        p = datetime(y, m, d, tzinfo=timezone.utc)
    except ValueError:
        return None
    return None if p > datetime.now(timezone.utc) else p.strftime("%Y-%m-%d")


def extract_published_date(item: dict):
    explicit = item.get("published_date") or item.get("published_at")
    if explicit:
        t = str(explicit).strip()
        try:
            p = datetime.fromisoformat(t.replace("Z", "+00:00"))
            if p <= datetime.now(timezone.utc) and p.year >= 1990:
                return p.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass
        m = ISO_DATE_PATTERN.search(t)
        if m and _build_date(*m.groups()):
            return _build_date(*m.groups())
        m = YEAR_PATTERN.search(t)
        if m and _build_date(m.group(1), 1, 1):
            return _build_date(m.group(1), 1, 1)
    url = str(item.get("url") or "")
    for pat in URL_DATE_PATTERNS:
        m = pat.search(url)
        if m:
            g = m.groups()
            d = _build_date(*g) if len(g) == 3 else _build_date(g[0], g[1], 1)
            if d:
                return d
    text = str(item.get("raw_content") or item.get("content") or "")[:3000]
    m = ISO_DATE_PATTERN.search(text)
    if m and _build_date(*m.groups()):
        return _build_date(*m.groups())
    for m in list(MONTH_NAME_PATTERN.finditer(text))[:10]:
        mo = MONTH_NAMES.get(m.group(1).lower())
        if mo and _build_date(m.group(3), mo, m.group(2)):
            return _build_date(m.group(3), mo, m.group(2))
    for m in list(DAY_MONTH_PATTERN.finditer(text))[:10]:
        mo = MONTH_NAMES.get(m.group(2).lower())
        if mo and _build_date(m.group(3), mo, m.group(1)):
            return _build_date(m.group(3), mo, m.group(1))
    return None


def _clean_text(v):
    return clean_source_text(v)


def _has_term(text, term):
    return bool(re.search(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE))


def subject_relevance(item, terms):
    if not terms:
        return 1.0, 0, 0
    title = str(item.get("title", "")).lower()
    combined = title + " " + str(item.get("content", "")).lower()[:1500]
    total = sum(1 for t in terms if _has_term(combined, t))
    hits = sum(1 for t in terms if _has_term(title, t))
    n = max(1, len(terms))
    return round(min(1.0, 0.6 * total / n + 0.4 * hits / n), 4), total, hits


def _passes_subject_filter(total, hits, score, has_terms):
    if not has_terms:
        return True
    return (total >= 2 or hits >= 1) and score >= MIN_SUBJECT_SCORE


def _cosine(a, b):
    num = na = nb = 0.0
    for x, y in zip(a, b):
        x, y = float(x), float(y)
        num += x * y; na += x * x; nb += y * y
    return 0.0 if na <= 0 or nb <= 0 else num / (math.sqrt(na) * math.sqrt(nb))


def semantic_rerank(
    query: str,
    candidates: list[dict],
    search_queries: list[str] | None = None,
) -> bool:
    """Score each source against the question and its distinct research angles."""
    if not candidates:
        return False
    queries = list(dict.fromkeys(
        [str(query or "").strip()]
        + [
            str(item or "").strip()
            for item in (search_queries or [])[:MAX_SEARCH_QUERIES]
        ]
    ))
    queries = [item for item in queries if item]
    if not queries:
        return False
    try:
        texts = queries + [
            f"{c.get('title','')}\n{str(c.get('content',''))[:800]}" for c in candidates
        ]
        vecs = embed_texts(texts)
        if not vecs or len(vecs) != len(texts):
            raise ValueError("embedding count mismatch")
        query_vectors = vecs[:len(queries)]
        query_indexes = {
            " ".join(query.casefold().split()): index
            for index, query in enumerate(queries)
        }
        for c, vector in zip(candidates, vecs[len(queries):]):
            applicable_indexes = {0}
            for matched_query in c.get("retrieved_for_queries", []):
                index = query_indexes.get(
                    " ".join(str(matched_query).casefold().split())
                )
                if index is not None:
                    applicable_indexes.add(index)
            best_index = max(
                applicable_indexes,
                key=lambda index: _cosine(query_vectors[index], vector),
            )
            c["semantic_score"] = round(
                max(0.0, _cosine(query_vectors[best_index], vector)),
                4,
            )
            c["semantic_match_query"] = queries[best_index]
        return True
    except Exception as e:
        logger.warning("Semantic rerank unavailable: %s. Lexical-only this run.", e)
        for c in candidates:
            c["semantic_score"] = None
        return False


def _provider_component(c):
    """Missing score is MISSING, not zero. No batch-dependent min-max."""
    s = _safe_float(c.get("provider_score"), None)
    if s is None:
        return None
    return max(0.0, min(1.0, s))


def _publisher(url):
    try:
        host = urlparse(str(url or "")).netloc.lower()
        host = host[4:] if host.startswith("www.") else host
        parts = host.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else host
    except Exception:
        return ""


def _merge_preserving_provenance(candidates: list[dict]) -> list[dict]:
    """
    Mitigates dedupe metadata loss: dedupe_and_order keeps the top-scoring
    duplicate wholesale, which can strip doi/venue and defeat the predatory
    screen. Re-attach provenance from any identity-sharing duplicate.
    """
    ordered = dedupe_and_order(candidates)
    index = {}
    for c in candidates:
        for key in (str(c.get("url") or "").rstrip("/").lower(),
                    str(c.get("doi") or "").lower(),
                    str(c.get("title") or "").lower().strip()):
            if key:
                index.setdefault(key, []).append(c)
    for survivor in ordered:
        donors = []
        for key in (str(survivor.get("url") or "").rstrip("/").lower(),
                    str(survivor.get("doi") or "").lower(),
                    str(survivor.get("title") or "").lower().strip()):
            donors.extend(index.get(key, []))
        for field in PROVENANCE_FIELDS:
            if survivor.get(field) in (None, ""):
                for d in donors:
                    if d.get(field) not in (None, ""):
                        survivor[field] = d[field]
                        break
        retrieved_for_queries = list(dict.fromkeys(
            query
            for donor in [survivor, *donors]
            for query in donor.get("retrieved_for_queries", [])
            if isinstance(query, str) and query.strip()
        ))
        if retrieved_for_queries:
            survivor["retrieved_for_queries"] = retrieved_for_queries
    return ordered


def rank_candidates(
    candidates,
    needs_latest,
    current_year,
    domain,
):
    semantic_on = any(c.get("semantic_score") is not None for c in candidates)
    for c in candidates:
        lex = _safe_float(c.get("subject_score"), 0.0)
        sem = c.get("semantic_score")
        base = (LEXICAL_WEIGHT * lex + SEMANTIC_WEIGHT * sem) if (semantic_on and sem is not None) else lex
        prov = _provider_component(c)
        if prov is not None:
            base = 0.9 * base + 0.1 * prov     # provider is a weak prior only
        tier = classify_tier(c)
        c["quality_tier"] = tier
        quality = QUALITY_WEIGHT.get(tier, 0.75)
        if str(domain or "").lower() in {"government_policy", "law"} and tier == "secondary":
            quality = 1.0                      # domain-aware: official sources matter
        c["internal_relevance"] = round(base * quality, 4)
        c["is_recent"] = bool(c.get("published_date")) and int(
            (YEAR_PATTERN.search(str(c["published_date"])) or [None, "0"])[1]
            if YEAR_PATTERN.search(str(c["published_date"])) else 0
        ) >= current_year - 1

    eligible = [c for c in candidates if c["internal_relevance"] >= MIN_ACCEPT_RELEVANCE]
    # Relevance BAND first; freshness reorders only inside a band.
    eligible.sort(key=lambda c: (
        -int(c["internal_relevance"] / RELEVANCE_BAND),
        0 if (needs_latest and c["is_recent"]) else 1,
        -c["internal_relevance"],
        str(c.get("url") or ""),
    ))
    return eligible


def select_diverse(ranked, limit, required_queries=None):
    counts, out = {}, []
    selected = set()
    covered_queries = set()

    def add(candidate):
        out.append(candidate)
        selected.add(id(candidate))
        publisher = _publisher(candidate.get("url"))
        counts[publisher] = counts.get(publisher, 0) + 1
        covered_queries.update(
            " ".join(str(query).casefold().split())
            for query in candidate.get("retrieved_for_queries", [])
        )

    for query in required_queries or []:
        normalized_query = " ".join(str(query).casefold().split())
        if not normalized_query or normalized_query in covered_queries:
            continue
        for candidate in ranked:
            if id(candidate) in selected:
                continue
            matched_queries = {
                " ".join(str(value).casefold().split())
                for value in candidate.get("retrieved_for_queries", [])
            }
            if normalized_query not in matched_queries:
                continue
            publisher = _publisher(candidate.get("url"))
            if counts.get(publisher, 0) >= MAX_PER_PUBLISHER:
                continue
            add(candidate)
            break
        if len(out) >= limit:
            return out

    for c in ranked:
        if id(c) in selected:
            continue
        pub = _publisher(c.get("url"))
        if counts.get(pub, 0) >= MAX_PER_PUBLISHER:
            continue
        add(c)
        if len(out) >= limit:
            break
    if len(out) < limit:
        for c in ranked:
            if id(c) not in selected:
                out.append(c)
                selected.add(id(c))
            if len(out) >= limit:
                break
    return out


def _time_range_for_search_query(query, requested_time_range):
    if not requested_time_range:
        return None

    is_time_bound = re.search(
        r"\b(?:19|20)\d{2}\b|\b(?:current|latest|recent|today|this year)\b",
        str(query or ""),
        re.IGNORECASE,
    )

    return requested_time_range if is_time_bound else None


def _collect_web(analysis, query, time_range):
    queries = (_get(analysis, "search_queries") or [query])[:MAX_SEARCH_QUERIES]
    out, failures = [], []
    def fetch(sq):
        query_time_range = _time_range_for_search_query(
            sq,
            time_range,
        )
        return cached_provider_call("web", {"q": sq, "max": RESULTS_PER_QUERY, "tr": query_time_range},
                                    lambda: search_web(query=sq, max_results=RESULTS_PER_QUERY,
                                                       time_range=query_time_range))
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(queries)))) as ex:
        futs = {ex.submit(fetch, sq): sq for sq in queries}
        for f in as_completed(futs):
            try:
                results = f.result()
            except Exception as e:
                failures.append({"query": futs[f], "error": str(e)[:200]}); continue
            for it in (results or []):
                if not isinstance(it, dict):
                    continue
                url = str(it.get("url") or "").strip()
                url_lower = url.lower()
                if any(
                    bad in url_lower
                    for bad in (
                        "bing.com/aclick",
                        "googleadservices.com",
                        "doubleclick.net",
                        "adservice.google",
                        "/aclick?",
                        "youtube.com/watch",
                        "youtu.be/",
                    )
                ):
                    continue
                text = _clean_text(it.get("raw_content") or it.get("content"))
                if not url or len(text) < MIN_CONTENT_LENGTH:
                    continue
                raw_title = str(it.get("title") or "Untitled").strip()
                if "..." in raw_title and len(raw_title) > 100:
                    raw_title = raw_title.split("...", 1)[0].strip() or raw_title
                out.append({"source_type": "web", "title": raw_title[:180],
                            "url": url[:250], "content": text[:MAX_CONTENT_LENGTH],
                            "published_date": extract_published_date(it),
                            "raw_published_date": it.get("published_date"),
                            "provider_score": _safe_float(it.get("score"), None),
                            "retrieved_for_queries": [futs[f]]})
    return out, {"queries_attempted": len(queries), "queries_failed": len(failures),
                 "failures": failures, "partially_degraded": bool(failures), "candidates": len(out)}


def _collect_academic(queries: list[str], domain: str, needs_latest: bool, current_year: int):
    target_queries = [str(q).strip() for q in (queries or []) if str(q).strip()][:2]
    if not target_queries:
        return [], {"queries_attempted": 0, "candidates": 0}
    from_year = (current_year - 2) if needs_latest else None
    out = []
    for sq in target_queries:
        try:
            papers = search_open_academic(
                sq,
                domain=domain,
                max_results=4,
                from_year=from_year,
            )
        except Exception as exc:
            logger.warning("Open academic search failed for '%s': %s", sq[:60], exc)
            continue
        for it in (papers or []):
            if not isinstance(it, dict):
                continue
            url = str(it.get("url") or "").strip()
            text = _clean_text(it.get("content"))
            if not url or len(text) < MIN_CONTENT_LENGTH:
                continue
            out.append({
                "source_type": "scholarly",
                "title": str(it.get("title") or "Untitled paper")[:180],
                "url": url[:250],
                "doi": it.get("doi"),
                "authors": it.get("authors"),
                "venue": it.get("venue"),
                "oa_status": it.get("oa_status"),
                "content": text[:MAX_CONTENT_LENGTH],
                "published_date": extract_published_date(it),
                "raw_published_date": it.get("published_date"),
                "provider_score": _safe_float(it.get("provider_score"), None),
                "retrieved_for_queries": [sq],
            })
    return out, {"queries_attempted": len(target_queries), "candidates": len(out)}


def _collect_domain(queries, domain):
    """Retrieve from free keyless domain-specific open databases (ERIC, ClinicalTrials, PubMed, DOAJ, World Bank, Federal Register)."""
    try:
        raw_items, meta = search_domain_sources(queries, domain=domain)
    except Exception as exc:
        logger.warning("Domain-specific search failed: %s", exc)
        return [], {"queries_attempted": len(queries or []), "candidates": 0, "providers_used": []}

    out = []
    for it in (raw_items or []):
        if not isinstance(it, dict):
            continue
        url = str(it.get("url") or "").strip()
        text = _clean_text(it.get("content"))
        if not url or len(text) < MIN_CONTENT_LENGTH:
            continue
        row = {
            "source_type": str(it.get("source_type") or "scholarly"),
            "title": str(it.get("title") or "Domain source")[:180],
            "url": url[:250],
            "doi": it.get("doi"),
            "authors": it.get("authors"),
            "venue": it.get("venue"),
            "organization": it.get("organization"),
            "jurisdiction": it.get("jurisdiction"),
            "license": it.get("license"),
            "license_url": it.get("license_url"),
            "attribution": it.get("attribution"),
            "oa_status": it.get("oa_status"),
            "content": text[:MAX_CONTENT_LENGTH],
            "published_date": extract_published_date(it),
            "raw_published_date": it.get("published_date"),
            "provider_score": _safe_float(it.get("provider_score"), None),
            "retrieved_for_queries": list(it.get("retrieved_for_queries") or []),
        }
        if isinstance(it.get("public_corpus_record"), dict):
            row["public_corpus_record"] = it["public_corpus_record"]
        out.append(row)
    return out, {
        "queries_attempted": meta.get("queries_attempted", 0),
        "candidates": len(out),
        "providers_used": meta.get("providers_used", []),
    }


def _collect_documents(
    query: str,
    domain: str,
    user,
    db,
    session_id,
    retrieved_at: str,
    limit: int = MAX_DOCUMENT_EVIDENCE,
):
    dm = {
        "requested": True,
        "total_chunks": 0,
        "retrieved": 0,
        "accepted": 0,
        "rejected_similarity": 0,
        "rejected_length": 0,
        "fresh_count": 0,
        "stale_count": 0,
    }
    doc_evidence = []
    if limit <= 0:
        dm["skipped"] = "no_remaining_slots"
        return doc_evidence, dm
    if db is None or user is None:
        dm["skipped"] = "no_db_or_user"
        return doc_evidence, dm

    try:
        qv = embed_texts([query])
        if not qv or not qv[0]:
            raise ValueError("invalid query embedding")
        vec = qv[0]
        max_dist = 1.0 - float(settings.rag_similarity_threshold)
        public_max_dist = 1.0 - 0.40
        dist = DocumentChunk.embedding.cosine_distance(vec)
        base = (
            db.query(DocumentChunk, Document)
            .join(Document, DocumentChunk.document_id == Document.id)
            .filter(document_access_scope(user.id))
            .filter(DocumentChunk.embedding.isnot(None))
        )
        session_scope = document_session_scope(session_id)
        if session_scope is not None:
            base = base.filter(session_scope)
        dm["total_chunks"] = base.count()
        lexical_terms = document_query_terms(query)
        lexical_match = or_(*[
            DocumentChunk.content.ilike(f"%{term}%")
            for term in lexical_terms
        ]) if lexical_terms else None
        candidates_query = base.with_entities(
            DocumentChunk,
            Document,
            dist.label("distance"),
        )
        public_semantic = (Document.is_public.is_(True)) & (dist <= public_max_dist)
        if lexical_match is not None:
            candidates_query = candidates_query.filter(or_(dist <= max_dist, lexical_match, public_semantic))
        else:
            candidates_query = candidates_query.filter(or_(dist <= max_dist, public_semantic))
        rows = (
            candidates_query.order_by(dist)
            .limit(min(50, max(10, limit * 5)))
            .all()
        )
        document_candidates = []
        for chunk, doc, distance in rows:
            if getattr(doc, "is_public", False):
                doc_domains = (
                    (getattr(doc, "document_metadata", None) or {}).get("domains")
                    or (getattr(chunk, "chunk_metadata", None) or {}).get("domains")
                    or []
                )
                if (
                    isinstance(doc_domains, list)
                    and doc_domains
                    and domain != "general"
                    and domain not in doc_domains
                ):
                    continue
            document_candidates.append((chunk, doc, float(distance)))
        dm["retrieved_candidates"] = len(rows)
        dm["rejected_similarity"] = max(0, dm["total_chunks"] - len(rows))
        dm["max_distance"] = max_dist
        dm["query_vector_dim"] = len(vec)
        ranked_documents = hybrid_rank_document_candidates(
            query,
            document_candidates,
            limit=limit,
            minimum_score=float(settings.rag_similarity_threshold),
        )
        dm["retrieved"] = len(ranked_documents)
        for chunk, doc, hybrid_score, semantic_score, lexical_score in ranked_documents:
            content = _clean_text(chunk.content)
            if len(content) < MIN_DOCUMENT_CONTENT_LENGTH:
                dm["rejected_length"] += 1
                continue
            freshness = assess_document_freshness(doc, domain)
            f_status = str(freshness.get("status") or "UNVERIFIED").lower()
            if f_status == "fresh":
                dm["fresh_count"] += 1
            elif f_status == "stale":
                dm["stale_count"] += 1
            doc_created = getattr(doc, "created_at", None)
            published_iso = (
                doc_created.date().isoformat()
                if hasattr(doc_created, "date")
                else None
            )
            source_type = "rag" if getattr(doc, "is_public", False) else "document"
            doc_evidence.append({
                "source_type": source_type,
                "document_chunk_id": str(chunk.id),
                "document_id": str(doc.id),
                "title": str(doc.filename or "Uploaded document")[:180],
                "url": doc.source_url,
                "license": doc.source_license,
                "license_url": doc.source_license_url,
                "attribution": doc.source_attribution,
                "is_public": doc.is_public,
                "source_key": doc.source_key,
                "content": content[:MAX_CONTENT_LENGTH],
                "published_date": published_iso,
                "retrieval_date": retrieved_at,
                "freshness_status": f_status,
                "retrieved_for_queries": [query],
                "page_number": (chunk.chunk_metadata or {}).get("page_number"),
                "similarity": round(hybrid_score, 4),
                "semantic_similarity": round(semantic_score, 4),
                "keyword_relevance": round(lexical_score, 4),
                "relevance_score": round(hybrid_score, 4),
            })
            dm["accepted"] += 1
    except Exception as e:
        logger.warning("Document retrieval failed: %s", e)
        dm["error"] = str(e)[:200]
    return doc_evidence, dm


def _stored_covers_query(
    planned_query: str,
    stored_items: list[dict],
    needs_latest: bool,
) -> bool:
    """Return True only when >=2 fresh, high-relevance stored items cover this angle."""
    if needs_latest or not stored_items:
        return False
    q_terms = set(document_query_terms(planned_query, limit=10))
    if not q_terms:
        return False
    hits = 0
    for item in stored_items:
        freshness = str(item.get("freshness_status") or "").lower()
        if freshness == "stale":
            continue
        rel = max(
            _safe_float(item.get("relevance_score"), 0.0) or 0.0,
            _safe_float(item.get("memory_similarity"), 0.0) or 0.0,
        )
        if rel < 0.45:
            continue
        text = f"{item.get('title', '')} {item.get('content', '')}".lower()
        overlap = sum(1 for term in q_terms if _has_term(text, term))
        if overlap / len(q_terms) >= 0.5:
            hits += 1
    return hits >= 2


def _stored_identity_keys(item: dict) -> set[str]:
    keys = set()
    url = str(item.get("url") or "").strip().lower().rstrip("/")
    doi = str(item.get("doi") or "").strip().lower()
    chunk_id = str(item.get("document_chunk_id") or "").strip()
    title = re.sub(r"[^a-z0-9]+", " ", str(item.get("title") or "").casefold()).strip()
    if url:
        keys.add(f"url:{url}")
    if doi:
        keys.add(f"doi:{doi}")
    if chunk_id:
        keys.add(f"chunk:{chunk_id}")
    if len(title) >= 20:
        keys.add(f"title:{title}")
    return keys


def run_research(query, domain, user, db, use_web=None, use_documents=None,
                 session_id=None, analysis_result=None,
                 search_queries_override=None,
                 memory_evidence=None):
    domain = normalize_domain_name(domain)
    analysis = analysis_result if analysis_result is not None else analyze_query(
        query, selected_domain=domain, use_web=use_web, use_documents=use_documents)
    if search_queries_override is not None:
        query_overrides = {"search_queries": list(search_queries_override)}
        if isinstance(analysis, dict):
            analysis = {**analysis, **query_overrides}
        elif hasattr(analysis, "model_copy"):
            analysis = analysis.model_copy(update=query_overrides)

    cy = datetime.now(timezone.utc).year
    retrieved_at = datetime.now(timezone.utc).isoformat()
    needs_latest = bool(_get(analysis, "needs_latest", False))   # single source of truth
    should_web = bool(use_web) if use_web is not None else bool(_get(analysis, "requires_web", True))
    if use_documents is None:
        should_docs = bool(_get(analysis, "requires_documents", False)) or (
            db is not None and user is not None
        )
    else:
        should_docs = bool(use_documents)

    evidence = []
    metrics = {
        "sources": [],
        "web": {},
        "academic": {},
        "documents": {},
        "memory": {},
        "needs_latest": needs_latest,
        "semantic_rerank": False,
        "relevance_floor": MIN_ACCEPT_RELEVANCE,
        "retrieval_incomplete": False,
        "required_sources_missing": [],
        "skipped_covered_queries": [],
    }

    stored_pool: list[dict] = []
    seen_stored_keys: set[str] = set()

    # 1. RAG-first: retrieve uploaded/public document chunks before external search.
    if should_docs:
        doc_items, dm = _collect_documents(
            query=query,
            domain=domain,
            user=user,
            db=db,
            session_id=session_id,
            retrieved_at=retrieved_at,
            limit=MAX_DOCUMENT_EVIDENCE,
        )
        metrics["documents"] = dm
        if doc_items:
            metrics["sources"].append("documents")
            for item in doc_items:
                keys = _stored_identity_keys(item)
                if keys & seen_stored_keys:
                    continue
                seen_stored_keys |= keys
                stored_pool.append(item)
        elif dm.get("skipped") == "no_db_or_user" or dm.get("error"):
            metrics["required_sources_missing"].append("documents")
        elif use_documents is True and not should_web:
            metrics["required_sources_missing"].append("documents")

    # 2. Merge fresh relevant Research Memory items (never blindly reuse stale items).
    fresh_memory_items = []
    stale_memory_count = 0
    for mem_item in (memory_evidence or []):
        if not isinstance(mem_item, dict):
            continue
        f_status = str(mem_item.get("freshness_status") or "").lower()
        if f_status == "stale":
            stale_memory_count += 1
            continue
        content = _clean_text(mem_item.get("content") or mem_item.get("evidence_text"))
        if len(content) < MIN_CONTENT_LENGTH:
            continue
        candidate_mem = {
            **mem_item,
            "content": content[:MAX_CONTENT_LENGTH],
            "from_memory": True,
        }
        keys = _stored_identity_keys(candidate_mem)
        if keys & seen_stored_keys:
            continue
        seen_stored_keys |= keys
        fresh_memory_items.append(candidate_mem)
        stored_pool.append(candidate_mem)

    if fresh_memory_items or stale_memory_count:
        metrics["memory"] = {
            "accepted": len(fresh_memory_items),
            "stale_skipped": stale_memory_count,
        }
        if fresh_memory_items:
            metrics["sources"].append("memory")

    # 3. External Web + Free Open Academic search for uncovered or current facets.
    search_queries = _get(analysis, "search_queries", []) or []
    planned_queries = list(dict.fromkeys(
        str(item).strip()
        for item in (search_queries or [query])
        if str(item).strip()
    ))
    uncovered_for_external = []
    for pq in planned_queries:
        if _stored_covers_query(pq, stored_pool, needs_latest):
            metrics["skipped_covered_queries"].append(pq)
        else:
            uncovered_for_external.append(pq)

    if should_web and uncovered_for_external:
        ext_analysis = (
            {**analysis, "search_queries": uncovered_for_external}
            if isinstance(analysis, dict)
            else analysis.model_copy(update={"search_queries": uncovered_for_external})
            if hasattr(analysis, "model_copy")
            else {"search_queries": uncovered_for_external}
        )
        web_c, metrics["web"] = _collect_web(
            ext_analysis,
            query,
            "year" if needs_latest else None,
        )
        academic_c, metrics["academic"] = _collect_academic(
            uncovered_for_external,
            domain,
            needs_latest,
            cy,
        )
        domain_c, metrics["domain_sources"] = _collect_domain(
            uncovered_for_external,
            domain,
        )
        if metrics["web"].get("candidates"):
            metrics["sources"].append("web")
        if metrics["academic"].get("candidates"):
            metrics["sources"].append("academic")
        if metrics["domain_sources"].get("candidates"):
            metrics["sources"].append("domain_sources")
        if (
            metrics["web"].get("queries_failed") == metrics["web"].get("queries_attempted")
            and metrics["web"].get("queries_attempted")
            and not academic_c
            and not domain_c
        ):
            metrics["required_sources_missing"].append("web")

        combined_external = [*web_c, *academic_c, *domain_c]
        pool = _merge_preserving_provenance(combined_external)
        # Deduplicate against already retained stored RAG/memory evidence.
        pool = [
            item for item in pool
            if not (_stored_identity_keys(item) & seen_stored_keys)
        ]
        metrics["candidates_deduped"] = len(pool)

        terms = _get(analysis, "subject_terms", []) or []
        metrics["semantic_rerank"] = semantic_rerank(
            query,
            pool,
            uncovered_for_external,
        )
        kept, rejected = [], []
        for c in pool:
            s, t, h = subject_relevance(c, terms)
            c["subject_score"] = s
            if (
                metrics["semantic_rerank"]
                or _passes_subject_filter(t, h, s, bool(terms))
            ):
                kept.append(c)
            else:
                rejected.append({"url": c.get("url"), "subject_score": s})
        metrics["rejected_subject"] = len(rejected)

        ranked = rank_candidates(
            kept,
            needs_latest,
            cy,
            domain,
        )
        metrics["rejected_relevance_floor"] = len(kept) - len(ranked)
        chosen = select_diverse(
            ranked,
            max(1, MAX_EXTERNAL_EVIDENCE - len(fresh_memory_items)),
            required_queries=uncovered_for_external,
        )
        metrics["accepted_external"] = len(chosen)
        if db is not None:
            metrics["auto_indexed_public_rag"] = auto_ingest_public_candidates(
                db,
                chosen,
                max_new_docs=3,
            )
        metrics["publishers"] = sorted({_publisher(c.get("url")) for c in chosen})
        query_coverage = {planned_query: [] for planned_query in planned_queries}

        for it in chosen:
            eid = f"E{len(evidence)+1}"
            row = {"id": eid, "evidence_id": eid, "source_type": it.get("source_type", "web"),
                   "title": it["title"], "url": it["url"], "content": it["content"],
                   "published_date": it.get("published_date"),
                   "retrieval_date": retrieved_at,
                   "retrieved_for_queries": list(it.get("retrieved_for_queries", [])),
                   "provider_score": it.get("provider_score"),
                   "subject_score": it.get("subject_score"),
                   "semantic_score": it.get("semantic_score"),
                   "quality_tier": it.get("quality_tier"),
                   "relevance_score": it.get("internal_relevance")}
            for k in PROVENANCE_FIELDS:
                if it.get(k) not in (None, ""):
                    row[k] = it[k]
            if it.get("oa_status"):
                row["oa_status"] = it["oa_status"]
            evidence.append(row)
            for matched_query in it.get("retrieved_for_queries", []):
                matched_key = " ".join(str(matched_query).casefold().split())
                for planned_query in planned_queries:
                    if " ".join(planned_query.casefold().split()) == matched_key:
                        query_coverage[planned_query].append(eid)
        metrics["query_coverage"] = query_coverage
        metrics["uncovered_queries"] = [
            planned_query
            for planned_query, source_ids in query_coverage.items()
            if not source_ids and planned_query not in metrics["skipped_covered_queries"]
        ]

    # Append RAG documents and fresh Research Memory items with clean IDs.
    for doc_item in [item for item in stored_pool if not item.get("from_memory")]:
        eid = f"E{len(evidence)+1}"
        evidence.append({**doc_item, "id": eid, "evidence_id": eid})

    mem_idx = 1
    for mem_item in [item for item in stored_pool if item.get("from_memory")]:
        mid = f"M{mem_idx}"
        mem_idx += 1
        evidence.append({**mem_item, "id": mid, "evidence_id": mid})

    metrics["sources"] = list(dict.fromkeys(metrics["sources"]))
    metrics["retrieval_incomplete"] = bool(metrics["required_sources_missing"])
    metrics["evidence_count"] = len(evidence)
    metrics["insufficient_evidence"] = not evidence

    research_domains = _get(analysis, "domains", None)
    if not isinstance(research_domains, list) or not research_domains:
        research_domains = [domain]
    evidence = normalize_research_evidence(
        evidence,
        domains=research_domains,
    )
    metrics["evidence_count"] = len(evidence)
    metrics["insufficient_evidence"] = not evidence

    return {"query": query, "domain": domain, "domains": research_domains,
            "intent": _get(analysis, "intent"),
            "selected_agents": _get(analysis, "selected_agents", []),
            "resolved_use_web": should_web, "resolved_use_documents": should_docs,
            "evidence_count": len(evidence), "evidence": evidence, "retrieval_metrics": metrics}
