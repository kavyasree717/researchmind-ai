"""Generate the user-facing four-section research report."""

import json
import logging
import re
from datetime import datetime, timezone
from urllib.parse import urlparse
from typing import Any

from app.config import settings
from app.services.llm import create_chat_completion
from app.services.research_information import (
    clean_source_text,
    normalize_domain_name,
    research_information_context,
)

logger = logging.getLogger(__name__)

MAX_EVIDENCE_ITEMS = 25
MAX_EVIDENCE_CHARS = 1600
MAX_INSIGHTS = 20
MAX_REPORT_TOKENS = 3200
MAX_CITATION_AUDIT_TOKENS = 2800

CITATION_RE = re.compile(r"\[(E|M)(\d+)\]", re.IGNORECASE)
TOKEN_RE = re.compile(r"\b[a-z][a-z'-]{3,}\b", re.IGNORECASE)
WEAK_URL_PATTERNS = (
    "youtube.com", "youtu.be", "medium.com", "linkedin.com",
    "blogspot.com", "wordpress.com", "pinterest.com", "facebook.com",
    "instagram.com", "tiktok.com", "twitter.com", "x.com",
    "/events/", "eventbrite.com", "quora.com", "reddit.com",
)
RECOGNIZED_SECONDARY_DOMAINS = (
    "mordorintelligence.com",
    "insidehighered.com",
)
REPUTABLE_DOMAINS = (
    "nature.com", "sciencedirect.com", "springer.com", "wiley.com",
    "tandfonline.com", "sagepub.com", "ieee.org", "acm.org",
    "arxiv.org", "pubmed.ncbi.nlm.nih.gov", "openalex.org",
    "doi.org", "osti.gov", "energy.gov",
)
STOPWORDS = {
    "about", "after", "also", "and", "are", "because", "been", "before",
    "being", "between", "but", "can", "could", "does", "during", "each",
    "for", "from", "had", "has", "have", "here", "into", "its", "more",
    "most", "not", "our", "over", "same", "should", "some", "such", "than",
    "that", "the", "their", "then", "there", "these", "they", "this",
    "those", "through", "under", "was", "were", "what", "when", "where",
    "which", "while", "who", "will", "with", "would",
}

# Proposal framing: language-level only, never subject vocabulary.
_PROPOSAL_FRAMING_RE = re.compile(
    r"\b(?:could|would|should|might|may)\b"
    r"|\b(?:consider|propose|proposed|suggest|suggested|recommend|recommended)\b"
    r"|\b(?:a|one|another)\s+(?:possible|feasible|candidate|potential|practical|viable)\b"
    r"|\b(?:possible|feasible|candidate|potential|viable|practical)\s+"
    r"(?:project|projects|study|studies|approach|approaches|direction|directions|"
    r"experiment|experiments|design|designs|trial|trials|option|options)\b"
    r"|\b(?:project|study|experiment|trial|pilot)\s+(?:idea|ideas|design|designs)\b"
    r"|\bworth\s+(?:testing|exploring|investigating|piloting)\b"
    r"|\b(?:design|build|develop|construct|implement|run|conduct|pilot|trial|draft|"
    r"devise|formulate|outline|prototype|create|assemble|simulate|benchmark)\s+"
    r"(?:a|an|the|model)\b",
    re.IGNORECASE,
)

# Empirical-assertion veto. Bare nouns "study/survey/report" are deliberately NOT
# vetoed: "a feasible study would randomise..." is a design, not an attribution.
_EMPIRICAL_ASSERTION_RE = re.compile(
    r"\d"
    r"|\b(?:according to|as reported|reported that|found that|showed that|"
    r"shows that|show that|demonstrates that|demonstrated that|proves|proven|"
    r"confirmed that|confirms that|research finds|data show|evidence shows|"
    r"has been shown|is established|outperforms all)\b"
    r"|\b(?:latest|currently|this year|last year|state of the art)\b",
    re.IGNORECASE,
)


def _is_proposal_statement(statement: str) -> bool:
    """
    A reasoned proposal is a forward-looking suggestion, not a factual finding.
    It may not carry unsourced numbers, dates, recency claims or study
    attributions; those must be cited and audited as source_supported.
    Fail-closed: returning False makes the auditor treat it as unsupported.
    """
    text = CITATION_RE.sub("", str(statement or "")).strip()
    if not text:
        return False
    if _EMPIRICAL_ASSERTION_RE.search(text):
        return False
    return bool(_PROPOSAL_FRAMING_RE.search(text))


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return {}


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def _text(value: Any, limit: int = 10000) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def _normalize_id(value: Any) -> str:
    normalized = str(value or "").strip().upper()
    return normalized if re.fullmatch(r"(?:E|M)\d+", normalized) else ""


def _evidence_id(item: dict, index: int) -> str:
    raw_id = (
        item.get("id")
        or item.get("evidence_id")
        or item.get("source_id")
        or item.get("reference_id")
    )
    return _normalize_id(raw_id) or f"E{index + 1}"


def _source_host(url: str) -> str:
    return (urlparse(str(url or "")).hostname or "").lower().removeprefix("www.")


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def classify_tier(item: dict) -> str:
    """Classify source provenance without blocking unclassified citations."""
    if not isinstance(item, dict):
        return "unknown"

    url = str(item.get("url") or "").lower()
    host = _source_host(url)
    source_type = str(item.get("source_type") or "").lower()

    if any(pattern in url for pattern in WEAK_URL_PATTERNS):
        return "weak"

    if source_type == "scholarly":
        provenance = (
            item.get("venue")
            or item.get("doi")
            or item.get("institution")
            or item.get("oa_status")
            or item.get("subfield")
            or item.get("field")
            or "doi.org" in url
        )
        return "primary" if provenance else "unknown"

    if host.endswith(".gov") or host.endswith(".edu") or host.endswith(".ac.uk"):
        return "secondary"

    if any(_host_matches(host, domain) for domain in REPUTABLE_DOMAINS):
        return "secondary"

    if any(
        _host_matches(host, domain)
        for domain in RECOGNIZED_SECONDARY_DOMAINS
    ):
        return "secondary"

    if source_type == "web" and any(
        keyword in url
        for keyword in (
            "mag.com", "news.com", "reportonline", "railwaygazette",
            "lanews",
        )
    ):
        return "secondary"

    return "unknown"


def select_judged_evidence(
    evidence: list[dict],
    judge_results: dict,
) -> tuple[list[dict], list[str], str | None]:
    """Return only judge-accepted evidence; fail closed on invalid IDs."""
    if not isinstance(judge_results, dict) or judge_results.get("invalid"):
        return [], [], "invalid_judge_result"

    accepted_values = judge_results.get("accepted_evidence_ids", [])
    rejected_values = judge_results.get("rejected_evidence_ids", [])
    invalid_ids = []

    def collect_ids(values):
        collected = set()
        if not isinstance(values, list):
            return collected
        for value in values:
            raw_value = str(value or "").strip().upper()
            if not raw_value:
                continue
            normalized = _normalize_id(raw_value)
            if normalized:
                collected.add(normalized)
            else:
                invalid_ids.append(raw_value)
        return collected

    accepted_ids = collect_ids(accepted_values)
    rejected_ids = collect_ids(rejected_values)
    if invalid_ids:
        return [], sorted(set(invalid_ids)), "invalid_evidence_ids"

    evidence_by_id = {
        _evidence_id(_as_dict(item), index): item
        for index, item in enumerate(evidence)
        if _as_dict(item)
    }
    unknown_ids = sorted((accepted_ids | rejected_ids) - set(evidence_by_id))
    if unknown_ids:
        return [], unknown_ids, "unknown_evidence_ids"
    if not accepted_ids and not rejected_ids:
        return [], [], "no_acceptance_decision"

    accepted_ids -= rejected_ids
    return [
        item for index, item in enumerate(evidence)
        if _evidence_id(_as_dict(item), index) in accepted_ids
    ], [], None


def _tokens(value: str) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_RE.findall(str(value or ""))
        if token.lower() not in STOPWORDS
    }


def _clean_source_title(raw_title: Any, url: str = "") -> str:
    title = _text(raw_title, 500)
    if title:
        # Strip leaked CMS/SEO template tokens such as "- %sitename" or "| %%title%%".
        title = re.sub(
            r"\s*[-|–—:]\s*%+[a-z0-9_]+%*\s*$",
            "",
            title,
            flags=re.IGNORECASE,
        )
        title = re.sub(r"\s*%+[a-z0-9_]+%*\s*", " ", title, flags=re.IGNORECASE).strip(" -|–—:")
        title = re.sub(r"\s+", " ", title).strip()

    def _looks_garbled(value: str) -> bool:
        if not value:
            return True
        if value.startswith(("http://", "https://")):
            return False
        words = re.findall(r"[A-Za-z]{3,}", value)
        weird_chars = len(re.findall(r"[^\w\s.,:;()'\"&/%+\-–—?!\[\]]", value))
        if weird_chars >= 2 and len(words) < 3:
            return True
        if len(value) >= 8 and len(words) == 0:
            return True
        alnum_spaces = sum(1 for ch in value if ch.isalnum() or ch.isspace())
        if len(value) >= 8 and (alnum_spaces / len(value)) < 0.65 and len(words) < 3:
            return True
        return False

    if not _looks_garbled(title):
        return title

    if url:
        try:
            from urllib.parse import unquote, urlparse

            parsed = urlparse(url)
            host = (parsed.netloc or "").replace("www.", "").strip()
            candidate_name = ""
            if parsed.query:
                for part in parsed.query.split("&"):
                    if "=" in part:
                        _k, v = part.split("=", 1)
                        decoded = unquote(v).replace("+", " ")
                        if "." in decoded or "/" in decoded:
                            candidate_name = decoded.rsplit("/", 1)[-1]
                            break
            if not candidate_name and parsed.path:
                candidate_name = unquote(parsed.path).rsplit("/", 1)[-1]
            candidate_name = re.sub(r"\.(?:pdf|html?|aspx?|php)$", "", candidate_name, flags=re.IGNORECASE)
            candidate_name = re.sub(r"[_\-+]+", " ", candidate_name).strip()
            if candidate_name and host:
                return f"{candidate_name} ({host})"
            if host:
                return f"Document ({host})"
        except Exception:
            pass

    return title or "Untitled source"


def _source_records(evidence: list) -> list[dict]:
    records = []
    seen_ids = set()

    for index, raw_item in enumerate(_as_list(evidence)[:MAX_EVIDENCE_ITEMS]):
        item = _as_dict(raw_item)
        source_id = _evidence_id(item, index)
        if not item or source_id in seen_ids:
            continue

        content = clean_source_text(
            item.get("full_text")
            or item.get("content")
            or item.get("text")
            or item.get("abstract")
            or item.get("snippet")
            or item.get("summary")
            or item.get("description"),
            MAX_EVIDENCE_CHARS,
        )
        if not content:
            continue

        seen_ids.add(source_id)
        url = _text(
            item.get("url")
            or item.get("link")
            or item.get("source_url")
            or item.get("doi_url"),
            2000,
        )
        source_type = _text(
            item.get("source_type") or item.get("type") or "unknown",
            100,
        ).lower()
        normalized = {**item, "url": url, "source_type": source_type}
        research_context = research_information_context(item)
        provenance = research_context.get("source", {})
        if not isinstance(provenance, dict):
            provenance = {}
        information = item.get("research_information")
        information_metadata = (
            information.get("metadata", {})
            if isinstance(information, dict)
            else {}
        )
        if not isinstance(information_metadata, dict):
            information_metadata = {}
        retrieved_for_queries = (
            item.get("retrieved_for_queries")
            or information_metadata.get("retrieved_for_queries")
            or []
        )
        if not isinstance(retrieved_for_queries, list):
            retrieved_for_queries = []
        records.append({
            "id": source_id,
            "title": _clean_source_title(
                item.get("title")
                or item.get("name")
                or item.get("document_title")
                or "Untitled source",
                url=url,
            ),
            "url": url,
            "content": content,
            "authors": item.get("authors") or item.get("author"),
            "source_type": source_type,
            "published_date": (
                item.get("published_date")
                or item.get("publication_date")
                or item.get("published")
                or item.get("date")
            ),
            "research_context": research_context,
            "venue": item.get("venue") or item.get("journal") or item.get("publisher"),
            "doi": item.get("doi") or provenance.get("doi"),
            "organization": (
                item.get("organization")
                or provenance.get("organization")
            ),
            "jurisdiction": (
                item.get("jurisdiction")
                or provenance.get("jurisdiction")
            ),
            "license": item.get("license") or provenance.get("license"),
            "license_url": (
                item.get("license_url")
                or provenance.get("license_url")
            ),
            "attribution": (
                item.get("attribution")
                or provenance.get("attribution")
            ),
            "retrieval_date": (
                item.get("retrieval_date")
                or provenance.get("retrieval_date")
            ),
            "retrieved_for_queries": retrieved_for_queries[:4],
            "tier": classify_tier(normalized),
        })

    return records


def _verified_claims(verification_results: Any, sources: list[dict]) -> list[dict]:
    data = _as_dict(verification_results)
    source_by_id = {source["id"]: source for source in sources}
    claims = []

    for raw_claim in _as_list(data.get("verified_claims")):
        claim_data = _as_dict(raw_claim)
        claim_text = _text(claim_data.get("claim") or claim_data.get("text"), 800)
        if not claim_text:
            continue

        raw_ids = (
            claim_data.get("supporting_evidence_ids")
            or claim_data.get("supporting_ids")
            or []
        )
        supporting_ids = [
            _normalize_id(value.get("id") or value.get("evidence_id"))
            if isinstance(value, dict)
            else _normalize_id(value)
            for value in _as_list(raw_ids)
        ]
        grounded_ids = [
            source_id
            for source_id in dict.fromkeys(supporting_ids)
            if source_id in source_by_id
        ]

        if grounded_ids:
            claim = {
                "claim": claim_text,
                "supporting_evidence_ids": grounded_ids,
                "confidence": _text(claim_data.get("confidence") or "moderate", 30),
            }
            development_status = _text(
                claim_data.get("development_status"),
                40,
            ).casefold()
            status_evidence_ids = [
                _normalize_id(value)
                for value in _as_list(claim_data.get("status_evidence_ids"))
                if _normalize_id(value) in source_by_id
            ]
            if development_status:
                claim["development_status"] = development_status
                claim["status_evidence_ids"] = list(
                    dict.fromkeys(status_evidence_ids)
                )
            claims.append(claim)

    return claims


def _known_gaps(*agent_outputs: Any) -> list[str]:
    gaps = []
    for output in agent_outputs:
        data = _as_dict(output)
        for key in (
            "missing_dimensions",
            "missing_information",
            "research_gaps",
            "limitations",
            "insufficient_evidence_claims",
            "unresolved_conflicts",
        ):
            for value in _as_list(data.get(key)):
                if isinstance(value, dict):
                    value = value.get("claim") or value.get("description") or value.get("text")
                text = _text(value, 500)
                if text and text not in gaps:
                    gaps.append(text)
    return gaps[:12]


def _report_targets(
    research_context: dict,
    claims_count: int = 0,
    source_count: int = 0,
    source_word_count: int = 0,
    trusted_source_count: int | None = None,
) -> dict[str, int | bool]:
    """
    Determine report depth according to the research question
    and the available research dimensions.

    Broad questions receive more detailed reports.
    Narrow questions receive concise reports.

    Targets guide generation; they must not force filler,
    repetition, or unsupported content.
    """

    plan = research_context.get("research_plan", {}) or {}

    dimensions = plan.get("research_dimensions") or []
    dimension_count = len(dimensions)

    query = (
        research_context.get("research_question")
        or research_context.get("query")
        or ""
    )

    intent = str(
        plan.get("intent")
        or plan.get("query_type")
        or ""
    ).lower()

    query_length = len(query.split())

    # Broad research questions
    broad_intents = {
        "analysis",
        "comparative",
        "comparison",
        "exploratory",
        "comprehensive",
        "impact",
        "trend",
        "trend_analysis",
        "review",
    }

    complexity = str(plan.get("complexity") or "").lower()
    broad_cue = bool(re.search(
        r"\b(?:all|list|multiple|several|latest|recent|new|developments|"
        r"changes|trends|policies|laws|regulations|factors|causes|effects)\b",
        query,
        re.IGNORECASE,
    ))
    is_broad = (
        dimension_count >= 4
        or intent in broad_intents
        or query_length >= 15
        or complexity == "complex"
        or broad_cue
        or bool(plan.get("needs_latest"))
    )

    evidence_rich = (
        source_word_count >= 500
        and (source_count >= 3 or source_word_count >= 900)
    )
    insight_source_count = (
        source_count
        if trusted_source_count is None
        else max(0, trusted_source_count)
    )
    if is_broad:
        return {
            "paragraphs": 5 if evidence_rich else 3,
            "words": 600 if evidence_rich else 260,
            "insights": 18 if source_word_count >= 1200 else 15,
            "insight_sources": min(5, insight_source_count),
            "evidence_rich": evidence_rich,
            "insight_target_required": True,
        }

    if evidence_rich and complexity != "simple":
        return {
            "paragraphs": 4,
            "words": 420,
            "insights": min(14, max(8, source_count)),
            "insight_sources": min(4, insight_source_count),
            "evidence_rich": True,
            "insight_target_required": False,
        }
    if evidence_rich and (dimension_count >= 2 or source_count >= 10):
        return {
            "paragraphs": 3,
            "words": 320,
            "insights": min(12, max(8, source_count // 2)),
            "insight_sources": min(4, insight_source_count),
            "evidence_rich": True,
            "insight_target_required": False,
        }

    insight_target = min(
        6,
        max(2, claims_count, source_count * 2),
    )
    return {
        "paragraphs": 2 if complexity == "simple" else 3,
        "words": 180 if complexity == "simple" else 260,
        "insights": insight_target,
        "insight_sources": 0,
        "evidence_rich": False,
        "insight_target_required": False,
    }


def _source_depth(sources: list[dict]) -> tuple[int, int]:
    unique_contents = []
    seen = set()
    for source in sources:
        content = clean_source_text(source.get("content")).casefold()
        key = re.sub(r"\W+", " ", content).strip()
        if key and key not in seen:
            seen.add(key)
            unique_contents.append(content)
    return (
        len(unique_contents),
        sum(_word_count(content) for content in unique_contents),
    )


def _scope_note(research_context: dict) -> str:
    plan = _as_dict(_as_dict(research_context).get("research_plan"))
    ambiguities = [
        _text(value, 240)
        for value in _as_list(plan.get("material_ambiguities"))
        if _text(value, 240)
    ]
    missing_context = [
        _text(value, 160)
        for value in _as_list(plan.get("missing_context"))
        if _text(value, 160)
    ]
    assumptions = [
        _text(value, 200)
        for value in _as_list(plan.get("assumptions"))
        if _text(value, 200)
    ]
    parts = []
    if ambiguities:
        parts.append(
            "The query has an unresolved interpretation that may change the "
            "answer: " + "; ".join(ambiguities[:4]) + "."
        )
    if missing_context:
        parts.append(
            "The query does not specify " + "; ".join(missing_context[:4])
            + ". Findings are limited to the contexts stated by their sources "
            "and are not assumed to be universal or personalized."
        )
    if assumptions:
        parts.append("Working assumptions: " + "; ".join(assumptions[:4]) + ".")
    if not parts:
        return ""
    return "Scope note: " + " ".join(parts)


def _include_scope_note(explanation: list[str], research_context: dict) -> list[str]:
    """Keep query-scope diagnostics out of user-facing explanation paragraphs."""
    _ = research_context
    return explanation


def _report_context(
    research_results: Any,
    analysis: dict,
    critic_results: Any,
    trend_results: Any,
    verification_results: Any,
    judge_results: Any,
) -> dict:
    def selected_fields(value: Any, keys: tuple[str, ...]) -> dict:
        data = _as_dict(value)
        return {key: data[key] for key in keys if data.get(key) not in (None, "", [])}

    return {
        "research_plan": selected_fields(
            analysis,
            (
                "domain", "intent", "complexity", "research_focus",
                "query_interpretation", "material_ambiguities",
                "missing_context", "assumptions",
                "expected_answer_type", "research_dimensions",
                "scope_constraints", "suggested_sections", "subject_terms",
                "search_queries", "needs_latest",
                "domains", "contextual_criteria", "quality_dimensions",
            ),
        ),
        "collection": selected_fields(
            research_results,
            (
                "intent", "selected_agents", "evidence_count",
                "retrieval_metrics", "coverage_follow_up",
                "resolved_use_web", "resolved_use_documents",
            ),
        ),
        "critical_review": selected_fields(
            critic_results,
            (
                "overall_assessment", "evidence_strength",
                "evidence_coverage", "background_needed",
                "weaknesses", "missing_dimensions", "missing_information",
                "unsupported_claims", "recommendations",
                "follow_up_search_queries", "coverage_follow_up",
                "needs_more_research",
            ),
        ),
        "developments": selected_fields(
            trend_results,
            (
                "trends", "emerging_patterns", "future_directions",
                "research_gaps", "overall_assessment",
            ),
        ),
        "verification": selected_fields(
            verification_results,
            (
                "overall_assessment", "verified_claims", "contradicted_claims",
                "insufficient_evidence_claims", "requires_judge",
            ),
        ),
        "conflict_review": selected_fields(
            judge_results,
            (
                "conflict_decisions", "preferred_evidence",
                "unresolved_conflicts", "reasoning", "confidence",
                "accepted_evidence_ids", "rejected_evidence_ids",
            ),
        ),
    }


def _fallback_claims(sources: list[dict]) -> list[dict]:
    """Create conservative report anchors directly from retrieved passages."""
    claims = []
    for source in sources:
        sentences = [
            _text(sentence, 800)
            for sentence in re.split(r"(?<=[.!?])\s+", source["content"])
        ]
        for sentence in sentences:
            if len(_tokens(sentence)) < 4:
                continue
            claims.append({
                "claim": sentence,
                "supporting_evidence_ids": [source["id"]],
                "confidence": "source_passage",
            })
            if len(claims) >= MAX_INSIGHTS:
                return claims
    return claims


def _build_report_prompt(
    query: str,
    domain: str,
    sources: list[dict],
    claims: list[dict],
    gaps: list[str],
    research_context: dict,
    missing_dimensions: list[str],
) -> str:
    source_count, source_word_count = _source_depth(sources)
    targets = _report_targets(
        research_context,
        len(claims),
        source_count=source_count,
        source_word_count=source_word_count,
        trusted_source_count=sum(
            source.get("tier") not in {"weak", "unknown"}
            for source in sources
        ),
    )
    paragraph_description = (
        f"about {targets['paragraphs']} substantial, connected paragraphs"
    )
    scope_note = _scope_note(research_context)
    historical_instruction = (
        "Because this is a historical-review request, organize the explanation "
        "chronologically from the earliest evidence-supported stage through "
        "major transitions to the present. Include current trends only when "
        "the retrieved evidence supports them, and do not invent dates or "
        "missing stages."
        if str(
            (research_context.get("research_plan") or {}).get("intent") or ""
        ).lower() == "historical_review"
        else ""
    )
    depth_instruction = (
        "This is a broad or current-information query. Provide a proportionate "
        f"explanation of about {paragraph_description}; keep all findings "
        "specific to the requested scope."
        if targets["insight_target_required"]
        else (
            f"Evidence supports a developed report: aim for {paragraph_description}, "
            f"roughly {targets['words']} words in the explanation, and up to "
            f"{targets['insights']} distinct insights."
        )
        if targets["evidence_rich"]
        else (
            "Evidence is limited: answer completely but proportionately. "
            f"The soft guide is {paragraph_description} and up to "
            f"{targets['insights']} distinct insights; do not pad to meet it."
        )
    )
    insight_count_instruction = (
        f"Target 15–20 distinct insights (at least {targets['insights']} when "
        f"supported across these {len(sources)} sources). Do not stop at 5–6 "
        "bullets when unused sources add distinct findings; never invent or "
        "repeat points. Cite a supporting source ID for every Key Insight."
        if targets["insight_target_required"]
        else (
            f"Provide up to {targets['insights']} distinct insights across "
            f"these {len(sources)} sources (aim for 10+ when supported); never "
            "invent or repeat points. Cite retrieved evidence for each insight."
        )
    )
    source_coverage_instruction = (
        f"Across Key Insights, use at least {targets['insight_sources']} "
        "distinct primary or secondary source IDs when those sources directly "
        "support the findings. Prefer these over weak or unclassified sources; "
        "source diversity never justifies attaching an irrelevant citation. "
        "Review the full pool and cite only sources that support each finding."
        if targets["insight_sources"]
        else (
            "Use only source IDs that directly support each Key Insight. "
            "Do not use weak or unclassified sources as authoritative support."
        )
    )

    # Surface critic gaps as first-class instructions
    gap_instructions = ""
    if missing_dimensions:
        gap_lines = "\n".join(f"- {dim}" for dim in missing_dimensions)
        gap_instructions = f"""
UNCOVERED RESEARCH DIMENSIONS (address these using available evidence or stable background):
{gap_lines}
"""

    # Explicit instruction for project ideas/recommendations if requested
    project_idea_instruction = ""
    query_lower = query.lower()
    if any(kw in query_lower for kw in ["project idea", "project ideas", "recommendation", "recommendations", "future direction", "propose", "suggest"]):
        project_idea_instruction = """
- CRITICAL REQUEST DETECTED: The user explicitly asked for "project ideas" or recommendations. You MUST include a dedicated subsection or distinct bullet points detailing 3-5 concrete, actionable project ideas. Each idea must have a brief title, a 1-2 sentence description of the concept, and a note on its feasibility or required resources based on the research.
"""

    source_blocks = []
    per_source_chars = min(
        MAX_EVIDENCE_CHARS,
        max(260, 6800 // max(1, len(sources))),
    )
    for source in sources:
        authors = source.get("authors")
        authors = (
            ", ".join(str(author) for author in authors if author)
            if isinstance(authors, list)
            else _text(authors, 200)
        )
        metadata = [
            f"Published: {source['published_date']}"
            if source.get("published_date") else "",
            f"Authors: {authors}" if authors else "",
            f"Publication: {_text(source['venue'], 120)}"
            if source.get("venue") else "",
        ]
        metadata = "; ".join(value for value in metadata if value)
        source_blocks.append(
            f"[{source['id']}] {source['title']} ({source['source_type']}; {source['tier']}"
            f"{'; ' + metadata if metadata else ''})\n"
            f"{str(source['content'])[:per_source_chars]}"
        )
    claim_lines = []
    for claim in claims[:15]:
        status = claim.get("development_status")
        status_text = f"; development status: {status}" if status else ""
        status_evidence = claim.get("status_evidence_ids") or []
        status_sources = (
            f"; status evidence: {', '.join(status_evidence)}"
            if status_evidence else ""
        )
        claim_lines.append(
            f"- {_text(claim['claim'], 260)} "
            f"(supported by relevant source passage: "
            f"{', '.join(claim['supporting_evidence_ids'])}"
            f"{status_text}{status_sources})"
        )
    critical_review = _as_dict(research_context.get("critical_review"))
    verification = _as_dict(research_context.get("verification"))
    conflict_review = _as_dict(research_context.get("conflict_review"))
    developments = _as_dict(research_context.get("developments"))

    synthesis_sections = []
    if critical_review:
        critic_summary = {}
        for key in (
            "overall_assessment",
            "evidence_coverage",
            "background_needed",
            "weaknesses",
            "missing_information",
            "recommendations",
        ):
            if critical_review.get(key):
                critic_summary[key] = critical_review[key]
        if critic_summary:
            synthesis_sections.append(
                "CRITIC EVALUATION (evidence coverage + background needs):\n"
                + json.dumps(critic_summary, ensure_ascii=False, default=str)
            )
    if verification:
        ver_summary = {
            "overall_assessment": verification.get("overall_assessment"),
            "contradicted_claims": _as_list(verification.get("contradicted_claims"))[:8],
            "insufficient_evidence_claims": _as_list(
                verification.get("insufficient_evidence_claims")
            )[:8],
        }
        ver_summary = {k: v for k, v in ver_summary.items() if v}
        if ver_summary:
            synthesis_sections.append(
                "VERIFICATION BOUNDARIES (do not state contradicted or unverified claims as established fact):\n"
                + json.dumps(ver_summary, ensure_ascii=False, default=str)
            )
    if conflict_review:
        judge_summary = {}
        for key in ("conflict_decisions", "preferred_evidence", "unresolved_conflicts"):
            if conflict_review.get(key):
                judge_summary[key] = _as_list(conflict_review.get(key))[:8]
        if judge_summary:
            synthesis_sections.append(
                "JUDGE CONFLICT REVIEW (reflect resolved trade-offs and preserve genuine disagreements):\n"
                + json.dumps(judge_summary, ensure_ascii=False, default=str)
            )
    if developments:
        dev_summary = {}
        if developments.get("trends"):
            dev_summary["trends"] = [
                {
                    "trend": item.get("trend") or item.get("name"),
                    "development_kind": item.get("development_kind") or "emerging",
                    "description": _text(item.get("description"), 280),
                }
                for item in _as_list(developments.get("trends"))[:10]
                if isinstance(item, dict)
            ]
        for key in ("emerging_patterns", "research_gaps"):
            if developments.get(key):
                dev_summary[key] = _as_list(developments.get(key))[:8]
        if dev_summary:
            synthesis_sections.append(
                "TREND & EVOLUTION SIGNALS (distinguish historical/established trends from emerging/predicted developments):\n"
                + json.dumps(dev_summary, ensure_ascii=False, default=str)
            )
    multi_agent_synthesis_block = (
        "\n\n".join(synthesis_sections) + "\n\n"
        if synthesis_sections
        else ""
    )

    compact_research_context = {
        key: value
        for key, value in research_context.items()
        if key not in {"critical_review", "verification", "conflict_review", "developments"}
    }
    if isinstance(compact_research_context.get("collection"), dict):
        col = dict(compact_research_context["collection"])
        rm = col.get("retrieval_metrics")
        if isinstance(rm, dict):
            col["retrieval_metrics"] = {
                k: rm[k]
                for k in (
                    "sources",
                    "required_sources_missing",
                    "accepted_external",
                    "candidates_deduped",
                    "skipped_covered_queries",
                )
                if k in rm
            }
        compact_research_context["collection"] = col

    return f"""
You are ResearchMind AI's report writer. Produce a clear, substantial
research explanation for a reader who asked the question below.

WRITING QUALITY RULES (ABSOLUTE HIGHEST PRIORITY — OVERRIDE ALL OTHER INSTRUCTIONS):
- Write naturally and directly. NEVER begin any sentence or paragraph with
  "For context," "Context:", "Scope note:", "It is important to note,"
  "In today's world," "Furthermore," "Moreover," "Additionally,"
  "It should be noted," or any internal diagnostic disclaimer.
  If you catch yourself writing one of these, DELETE IT and rewrite the sentence.
- Do not use dangling attributions such as "According to," or "The source notes
  that". State the supported finding directly and put its citation at sentence end.
- Each sentence MUST advance the reader's understanding with new information.
- Vary sentence structure and openings organically. No rigid templates.
- Each paragraph MUST introduce a genuinely new perspective or piece of information.
  Never restate the same idea in different words.
- Prefer concrete, specific explanations over abstract generalizations.
- Adapt tone and depth to the specific question and domain.
{depth_instruction}
{historical_instruction}
{gap_instructions}
RESEARCH QUESTION:
{query}

DOMAIN:
{domain}

KNOWN EVIDENCE GAPS:
{json.dumps(gaps, ensure_ascii=False)}

SOURCE-ANCHORED FINDINGS (verification status is a supporting signal):
{chr(10).join(claim_lines) or "No verifier-approved claims were supplied. Relevant retrieved source passages may still support useful findings."}

RELEVANT RETRIEVED SOURCE PASSAGES:
{chr(10).join(source_blocks)}

{multi_agent_synthesis_block}RESEARCH CONTEXT:
{json.dumps(compact_research_context, ensure_ascii=False, default=str)}

QUERY INTERPRETATION AND SCOPE (INTERNAL GUIDANCE ONLY — weave nuances naturally into prose; NEVER write "Scope note:", "Working assumptions:", or diagnostic notices):
{scope_note or "No material ambiguity or missing context was identified."}
Use this guidance to prevent unstated geography, population, timeframe, or
user-specific criteria from being presented as universal facts, without exposing
system disclaimers to the reader.

WRITE THE RESEARCH REPORT USING THE FOLLOWING STRICT REQUIREMENTS.

The final user-facing report must contain exactly FOUR main sections:
1. Clear Explanation
2. Key Insights
3. Conclusion
4. References (Handled by backend, do not generate in JSON)

=========================================================
1. CLEAR EXPLANATION
=========================================================
Write {paragraph_description}, scaled to the evidence available.
- SUBSTANTIAL PARAGRAPHS: Every paragraph must be a developed 3-5 sentence synthesis (never a 1-sentence stub).
- DEEP SYNTHESIS: Combine inherent background knowledge with retrieved source evidence to create a rich, reliable explanation. Do not just summarize snippets.
- EVIDENCE & CITATIONS: Cite sources [E1] for specific claims, statistics, and source-dependent facts across multiple distinct source IDs (do not rely on a single source when multiple relevant sources are supplied). General background concepts can remain uncited.
- CRITICAL CITATION PLACEMENT: Citations MUST appear at the end of the complete supported sentence, immediately before its final punctuation. Do not put citations mid-sentence or leave attribution phrases without a source name.
- STRICT ANTI-REPETITION: Every paragraph must introduce completely new information. NEVER start multiple paragraphs with the same phrase (e.g., do not start two paragraphs with "The recent advancements..."). Vary your sentence structures and vocabulary.
- PROFESSIONAL TONE: Avoid generic filler, robotic transitions, and shallow summaries.

=========================================================
2. KEY INSIGHTS
=========================================================
{insight_count_instruction}
- DEEP SYNTHESIS: Build Key Insights from directly relevant retrieved passages. Use background knowledge to clarify the explanation, but do not use it as evidence for Key Insights.
- STRICT PROHIBITION ON RAW TEXT: Never copy source passages, webpage furniture, article metadata, image markup, abstracts, or section headings. Rewrite useful findings in original, concise language.
- DISTINCT & VALUABLE: Do not state trivial facts or repeat the Clear Explanation. Each insight must add a distinct, evidence-supported mechanism, comparison, implication, risk, opportunity, statistic, or development.
- EVIDENCE & CITATIONS: Every Key Insight must be a distinct finding grounded in the supplied search evidence, with at least one directly supporting citation such as [E1]. Do not put uncited general background in Key Insights. Cite supporting sources from across the retrieved pool, not only the first or most prominent source.
{source_coverage_instruction}
- Do not split one finding into several bullets, rephrase a slogan as another point, or repeat a task/job mechanism. Prefer concrete statistics, comparisons, dates, affected groups, mechanisms, and implications that add new information.
- For historical-review questions, make development over time visible: distinguish early foundations, evidence-supported transitions or milestones, and the present state. Do not force a fixed number of eras when the evidence does not establish them.
- For any law, bill, regulation, or government policy, distinguish proposed,
  introduced, passed, enacted, notified, effective, and implemented. Do not
  describe an item as implemented unless the evidence establishes actual
  rollout or operation. If status evidence is absent or conflicting, label the
  status unclear. Include issuing authority and supported dates where
  available. For a query asking what was implemented, do not list proposals or
  announcements as implemented findings.
- FORMATTING: Output clean bullet points. Do NOT include numbers (1., 2., 3.). The backend will render them as bullet points.

=========================================================
3. CONCLUSION
=========================================================
Write one coherent paragraph that directly answers the original question and
synthesizes findings, implications, and relevant uncertainty.
- OVERARCHING SYNTHESIS: Synthesize the entire research into a definitive final verdict, explaining broader implications and future outlook.
- Do not repeat the explanation or list insights sentence-for-sentence; a conclusion should synthesize, not introduce unsupported claims.

=========================================================
4. REFERENCES
=========================================================
The backend handles reference generation. Do not invent a References section in the JSON.

=========================================================
5. RESEARCH SYNTHESIS & INTEGRITY
=========================================================
- Combine LLM background knowledge and retrieved sources to ensure the report is reliable, efficient, and deeply informative.
- Never fabricate evidence, sources, publication details, or verification results.
- Do not use weak or unclassified sources as if they were authoritative.
- Attribute statistics and recommendations to sources with matching geography,
  population, timeframe, and methodology; otherwise state the limitation.
- Preserve disputed information and uncertainty where relevant, without presenting it as verified.
Return ONLY valid JSON with exactly these keys (each paragraph and each insight MUST be its own separate string in the JSON array):
{{
  "title": "Specific report title",
  "explanation": [
    "First developed paragraph (3-5 sentences) with citations [E1] [E2].",
    "Second developed paragraph introducing a distinct dimension [E3].",
    "Third developed paragraph examining mechanisms, comparisons, or limitations [E4]."
  ],
  "key_points": [
    "First distinct insight supported by retrieved evidence [E1].",
    "Second distinct insight drawing from another source [E2].",
    "Additional distinct insights (each as its own array string) citing across the source pool."
  ],
  "conclusion": "One substantial, cited concluding paragraph (3-4 sentences).",
  "uncertainties": ["Important evidence limitation, if any."]
}}
""".strip()

def _extract_report_json(content: Any) -> dict | None:
    raw = re.sub(
        r"<think>.*?</think>",
        "",
        str(content or "").strip(),
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            parsed, _ = decoder.raw_decode(cleaned[match.start():])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def request_report_json(prompt: str) -> dict:
    last_error = None
    last_partial: dict | None = None
    for attempt in range(2):
        request: dict[str, Any] = {
            "role": "report",
            "messages": [
                {
                    "role": "system",
                    "content": "Synthesize research context and evidence responsibly. Return JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.25,
            "max_tokens": MAX_REPORT_TOKENS,
        }
        if attempt == 0:
            request["response_format"] = {"type": "json_object"}
        response = create_chat_completion(
            **request,
        )
        content = response.choices[0].message.content
        result = _extract_report_json(content)
        if not isinstance(result, dict):
            last_error = ValueError("Report model response was not a valid JSON object.")
            logger.warning("Report model returned invalid JSON on attempt %s.", attempt + 1)
            continue
        has_explanation = bool(result.get("explanation") or result.get("clear_explanation"))
        kp_list = result.get("key_points") if isinstance(result.get("key_points"), list) else []
        has_insights = bool(kp_list)
        needs_cited_kp = "RELEVANT RETRIEVED SOURCE PASSAGES:" in prompt
        has_cited_insights = (
            any(_citations(str(p)) for p in kp_list)
            if needs_cited_kp
            else has_insights
        )
        has_conclusion = bool(str(result.get("conclusion") or "").strip())
        if attempt == 0 and not (has_explanation and has_insights and has_cited_insights and has_conclusion):
            last_partial = result
            logger.warning(
                "Report model returned incomplete JSON on attempt 1 (explanation=%s, key_points=%s, cited_kp=%s, conclusion=%s); retrying.",
                has_explanation,
                has_insights,
                has_cited_insights,
                has_conclusion,
            )
            continue
        return result

    if last_partial is not None:
        return last_partial
    raise ValueError("Report model failed to return valid JSON.") from last_error


def _citations(text: str) -> list[str]:
    bracket_groups = re.findall(r"\[([^\]]+)\]", str(text or ""))
    citations = []
    for group in bracket_groups:
        ids = re.findall(r"(?:E|M)\d+", group, re.IGNORECASE)
        citations.extend([cid.upper() for cid in ids])
    return list(dict.fromkeys(citations))


def _valid_citations(text: str, source_ids: set[str]) -> str:
    normalized_statements = []
    for statement in _split_report_statements(str(text or "")):
        valid_ids = [
            source_id
            for source_id in _citations(statement)
            if source_id in source_ids
        ]
        cleaned = _clean_statement_text(statement)
        if cleaned:
            normalized_statements.append(
                _attach_citations(cleaned, valid_ids)
                if valid_ids
                else cleaned
            )
    return " ".join(normalized_statements)


def _split_report_statements(text: str) -> list[str]:
    statements = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9\"'])",
        str(text or "").strip(),
    )
    return [statement.strip() for statement in statements if statement.strip()]


def _is_stable_background_statement(statement: str) -> bool:
    text = CITATION_RE.sub("", str(statement or ""))
    if re.search(
        r"\b(?:19|20)\d{2}\b|\b\d+(?:[.,]\d+)*(?:\s?%|\s?(?:million|billion|thousand))?\b",
        text,
        re.IGNORECASE,
    ):
        return False
    if re.search(
        r"\b(?:latest|recent|currently|current|today|this year|last year|"
        r"according to|study|survey|report|research finds|data show)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return True


def _clean_statement_text(statement: str) -> str:
    cleaned = CITATION_RE.sub("", str(statement or ""))
    before_transition = cleaned
    cleaned = re.sub(
        r"(?i)^\s*(?:furthermore|moreover|additionally|in addition)\s*,\s*",
        "",
        cleaned,
    )
    if cleaned != before_transition and cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    cleaned = re.sub(
        r"(?i)^\s*according\s+to\s*,?\s*",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)^\s*(?:(?:the|this)\s+)?(?:source|article|study|report)\s+"
        r"(?:notes|states|reports|says|indicates|highlights|explains|shows)\s+"
        r"that\s+",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)^\s*(?:notes|states|reports|says|indicates|highlights|"
        r"explains|shows)\s+that\s+",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)(,\s*while\s+)(?:(?:the|this)\s+)?"
        r"(?:source|article|study|report)?\s*"
        r"(?:notes|states|reports|says|indicates|highlights|explains|shows)\s+that\s+",
        r"\1",
        cleaned,
    )
    if re.match(
        r"(?i)^\s*(?:reports?\s+on|highlights?\s+(?:the\s+)?"
        r"(?:importance|potential|role|benefits?|risks?)\b)",
        cleaned,
    ):
        return ""
    return re.sub(
        r"\s+([,.;!?])",
        r"\1",
        re.sub(r"\s+", " ", cleaned),
    ).strip()


def _context_label(statement: str) -> str:
    text = _clean_statement_text(statement)
    text = re.sub(
        r"(?i)^(?:for context|context only\s*(?:\([^)]*\))?|context-only synthesis|context|background|interpretation)\s*[:,]?\s*",
        "",
        text,
    ).strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _attach_citations(statement: str, source_ids: list[str]) -> str:
    text = _clean_statement_text(statement)
    citations = " ".join(f"[{source_id}]" for source_id in source_ids)
    punctuation = re.search(r"([.!?]+[\"']?)$", text)
    if punctuation:
        return (
            f"{text[:punctuation.start()].rstrip()} "
            f"{citations}{punctuation.group(1)}"
        )
    return f"{text} {citations}".strip()


def _request_citation_support_decisions(
    statements: list[dict],
    sources: list[dict],
) -> tuple[dict[int, dict], str]:
    cited_in_statements = {
        _normalize_id(cid)
        for statement in statements
        for cid in (statement.get("citation_ids") or [])
        if _normalize_id(cid)
    }
    cited_sources = [s for s in sources if s["id"] in cited_in_statements]
    uncited_sources = [s for s in sources if s["id"] not in cited_in_statements]
    if cited_sources:
        extra_budget = max(0, 10 - len(cited_sources))
        audit_sources = [*cited_sources, *uncited_sources[:extra_budget]]
    else:
        audit_sources = sources[:12]

    audit_source_chars = min(
        MAX_EVIDENCE_CHARS,
        max(800, 11000 // max(1, len(audit_sources))),
    )
    source_context = [
        {
            k: v
            for k, v in {
                "id": source["id"],
                "title": source["title"],
                "url": source["url"],
                "source_type": source["source_type"],
                "quality_tier": source.get("tier", "unknown"),
                "published_date": source["published_date"],
                "authors": source.get("authors"),
                "venue": source.get("venue"),
                "doi": source.get("doi"),
                "jurisdiction": source.get("jurisdiction"),
                "passage": str(source["content"])[:audit_source_chars],
            }.items()
            if v not in (None, "", [])
        }
        for source in audit_sources
    ]
    prompt = f"""
Classify every statement against the supplied source passages. A source
supports a statement only when its passage directly supports the complete
statement within the source's actual population, geography, time period, and
other stated scope. Topic similarity is not support. You may attach a
supplied source ID to an uncited statement only when it directly supports
that statement. Never use an ID absent from SOURCES.

Use "source_supported" when at least one source passage directly supports the
statement. Use "background_context" for general explanations, established
concepts, contextual framing, or high-level analytical synthesis in explanation,
conclusion, or uncertainties that connects ideas without fabricating empirical
facts or unverified citations. Use "reasoned_proposal" for forward-looking suggestions, project
ideas, or recommendations that are logical extensions of the research but
don't require explicit source support. Use "unsupported" only for factual
claims that contradict the sources or make specific assertions without
any basis.

For statements whose field is "key_points", also set "redundant" to true only
when the statement repeats an earlier key point's core finding, even if it is
worded differently. Keep distinct statistics, populations, mechanisms, and
implications even when they concern the same topic. For all other fields,
set "redundant" to false.

STATEMENTS:
{json.dumps(statements, ensure_ascii=False)}

SOURCES:
{json.dumps(source_context, ensure_ascii=False)}

Return ONLY JSON with this shape:
{{
  "decisions": [
    {{
      "statement_index": 0,
      "classification": "source_supported",
      "supported_source_ids": ["E1"],
      "redundant": false
    }}
  ]
}}
Include a decision for every statement. Use an empty supported_source_ids
array for background_context, reasoned_proposal, and unsupported statements.
""".strip()
    request = {
        "role": "report",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict citation-support auditor. "
                    "Check statements against the supplied passages and "
                    "return JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": MAX_CITATION_AUDIT_TOKENS,
        "response_format": {"type": "json_object"},
    }
    try:
        response = create_chat_completion(**request)
        if not response.choices:
            logger.warning("Citation support audit returned no choices.")
            return {}, "failed"
        content = re.sub(
            r"<think>.*?</think>",
            "",
            str(response.choices[0].message.content or "").strip(),
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
        content = re.sub(
            r"^\s*```(?:json)?\s*|\s*```\s*$",
            "",
            content,
            flags=re.IGNORECASE,
        )
        data = json.loads(content)
        decisions = data.get("decisions") if isinstance(data, dict) else None
        if not isinstance(decisions, list):
            logger.warning("Citation support audit returned an invalid schema.")
            return {}, "failed"

        source_ids = {source["id"] for source in sources}
        expected_indexes = {
            statement["statement_index"]
            for statement in statements
        }
        approved = {}
        invalid_indexes = set()
        seen_indexes = set()
        for decision in decisions:
            if not isinstance(decision, dict):
                continue
            index = decision.get("statement_index")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index not in expected_indexes
            ):
                if isinstance(index, int) and not isinstance(index, bool):
                    invalid_indexes.add(index)
                continue
            if index in seen_indexes:
                invalid_indexes.add(index)
                approved.pop(index, None)
                continue
            seen_indexes.add(index)
            classification = decision.get("classification")
            if classification not in {
                "source_supported",
                "background_context",
                "reasoned_proposal",
                "unsupported",
            }:
                invalid_indexes.add(index)
                continue
            supported_ids = decision.get("supported_source_ids")
            if not isinstance(supported_ids, list):
                invalid_indexes.add(index)
                continue
            normalized_ids = sorted(
                {
                    _normalize_id(source_id)
                    for source_id in supported_ids
                    if _normalize_id(source_id) in source_ids
                }
            )
            if classification == "source_supported" and not normalized_ids:
                classification = "unsupported"
            approved[index] = {
                "classification": classification,
                "supported_source_ids": (
                    normalized_ids
                    if classification == "source_supported"
                    else []
                ),
                "redundant": decision.get("redundant") is True,
            }

        for index in invalid_indexes:
            approved.pop(index, None)
        status = (
            "completed"
            if set(approved) == expected_indexes
            else "partial"
        )
        return approved, status
    except (json.JSONDecodeError, TypeError, AttributeError) as exc:
        logger.warning("Citation support audit response was invalid: %s", exc)
        return {}, "failed"
    except Exception as exc:
        logger.warning("Citation support audit failed: %s", exc)
        return {}, "failed"


def _audit_report_citations(
    explanation: list[str],
    key_points: list[str],
    conclusion: str,
    uncertainties: list[str],
    sources: list[dict],
) -> dict:
    fields = {
        "explanation": list(explanation),
        "key_points": list(key_points),
        "conclusion": [conclusion] if conclusion else [],
        "uncertainties": list(uncertainties),
    }
    rendered = {name: [[] for _ in values] for name, values in fields.items()}
    audit_statements = []

    for field, values in fields.items():
        for value_index, value in enumerate(values):
            for statement in _split_report_statements(value):
                audit_index = len(audit_statements)
                rendered[field][value_index].append((audit_index, None))
                audit_statements.append({
                    "statement_index": audit_index,
                    "field": field,
                    "statement": statement,
                    "citation_ids": _citations(statement),
                    "location": value_index,
                })

    approved = {}
    if not audit_statements:
        audit_status = "not_required"
    else:
        approved, audit_status = _request_citation_support_decisions(
            audit_statements,
            sources,
        )

    removed = 0
    redundant_count = 0
    removed_statements = []
    kept_key_points: list[str] = []

    kp_raw = fields.get("key_points") or []
    universal_kp_tokens: set[str] = set()
    if len(kp_raw) >= 5:
        token_doc_freq: dict[str, int] = {}
        for kp_item in kp_raw:
            for tok in _tokens(CITATION_RE.sub("", str(kp_item or ""))):
                token_doc_freq[tok] = token_doc_freq.get(tok, 0) + 1
        cutoff = max(3, int(len(kp_raw) * 0.5))
        universal_kp_tokens = {
            tok for tok, count in token_doc_freq.items() if count >= cutoff
        }

    def _is_confirmed_redundant_kp(candidate: str, previous_items: list[str]) -> bool:
        if not previous_items:
            return False
        cand_toks = _tokens(CITATION_RE.sub("", candidate)) - universal_kp_tokens
        if len(cand_toks) < 3:
            return any(_text_overlap(candidate, prev) >= 0.70 for prev in previous_items)
        for prev in previous_items:
            prev_toks = _tokens(CITATION_RE.sub("", prev)) - universal_kp_tokens
            if len(prev_toks) < 3:
                continue
            denom = min(len(cand_toks), len(prev_toks))
            if denom and (len(cand_toks & prev_toks) / denom) >= 0.35:
                return True
        return False

    source_by_id = {source["id"]: source for source in sources}

    def _lexically_grounded_ids(statement: str, citation_ids: list[str]) -> list[str]:
        stmt_tokens = _tokens(CITATION_RE.sub("", statement))
        if len(stmt_tokens) < 3:
            return []
        grounded = []
        for cid in citation_ids:
            src = source_by_id.get(cid)
            if not src:
                continue
            src_tokens = _tokens(
                f"{src.get('title') or ''} {src.get('content') or ''}"
            )
            overlap_count = len(stmt_tokens & src_tokens)
            if overlap_count >= 3 and (overlap_count / len(stmt_tokens)) >= 0.30:
                grounded.append(cid)
        return grounded

    def render_statements(field: str, value_index: int) -> list[str]:
        nonlocal removed, redundant_count
        values = []
        for audit_index, _ in rendered[field][value_index]:
            item = audit_statements[audit_index]
            decision = approved.get(audit_index)

            if (
                field == "key_points"
                and decision is not None
                and decision.get("redundant") is True
                and _is_confirmed_redundant_kp(item["statement"], kept_key_points)
            ):
                redundant_count += 1
                continue

            # When LLM audit fails/drops an index, fall back to conservative lexical
            # passage verification so transient auditor outages do not erase valid
            # cited statements while still rejecting unsupported citations.
            if decision is None:
                if item["citation_ids"]:
                    grounded_ids = _lexically_grounded_ids(
                        item["statement"],
                        item["citation_ids"],
                    )
                    if grounded_ids:
                        rendered_stmt = _attach_citations(
                            item["statement"],
                            grounded_ids,
                        )
                        values.append(rendered_stmt)
                        if field == "key_points":
                            kept_key_points.append(rendered_stmt)
                    else:
                        removed += 1
                        removed_statements.append({
                            "field": item["field"],
                            "statement": item["statement"],
                        })
                elif _is_proposal_statement(item["statement"]):
                    values.append(_clean_statement_text(item["statement"]))
                elif _is_stable_background_statement(item["statement"]):
                    values.append(_context_label(item["statement"]))
                else:
                    removed += 1
                    removed_statements.append({
                        "field": item["field"],
                        "statement": item["statement"],
                    })
                continue

            classification = decision["classification"]

            if classification == "source_supported":
                supported_ids = decision["supported_source_ids"]
                if not supported_ids:
                    removed += 1
                    removed_statements.append({
                        "field": item["field"],
                        "statement": item["statement"],
                    })
                    continue
                rendered_stmt = _attach_citations(
                    item["statement"],
                    supported_ids,
                )
                values.append(rendered_stmt)
                if field == "key_points":
                    kept_key_points.append(rendered_stmt)
            elif classification == "background_context":
                values.append(_context_label(item["statement"]))
            elif classification == "reasoned_proposal":
                values.append(_clean_statement_text(item["statement"]))
            else:
                if _is_proposal_statement(item["statement"]):
                    values.append(_clean_statement_text(item["statement"]))
                else:
                    removed += 1
                    removed_statements.append({
                        "field": item["field"],
                        "statement": item["statement"],
                    })
        return values

    def render_field(field: str) -> list[str]:
        values = []
        for value_index in range(len(rendered[field])):
            statements = render_statements(field, value_index)
            text = " ".join(statements).strip()
            if text:
                values.extend(_deduplicate_report_sentences([text]))
        return values

    return {
        "explanation": render_field("explanation"),
        "key_points": render_field("key_points"),
        "conclusion": " ".join(
            render_statements("conclusion", 0)
        ).strip() if rendered["conclusion"] else "",
        "uncertainties": render_field("uncertainties"),
        "citation_support_status": audit_status,
        "unsupported_statement_count": removed,
        "redundant_statement_count": redundant_count,
        "unsupported_statements": removed_statements,
    }


def _paragraphs(value: Any) -> list[str]:
    if isinstance(value, list):
        raw = [_text(item, 6000) for item in value]
    else:
        raw = re.split(r"\n\s*\n", str(value or ""))
        raw = [_text(item, 6000) for item in raw]
    items = [item for item in raw if item]
    if len(items) == 1 and _word_count(items[0]) >= 220:
        sentences = _split_report_statements(items[0])
        if len(sentences) >= 6:
            target_groups = 4 if len(sentences) >= 12 else 3
            chunk_size = max(2, (len(sentences) + target_groups - 1) // target_groups)
            items = [
                " ".join(sentences[idx:idx + chunk_size]).strip()
                for idx in range(0, len(sentences), chunk_size)
                if sentences[idx:idx + chunk_size]
            ]
    return items[:5]


def _word_count(value: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", str(value or "")))


def _needs_report_expansion(
    explanation: list[str],
    key_points: list[str],
    sources: list[dict],
    targets: dict[str, int],
    research_dimensions: list[str] | None = None,
) -> bool:
    """Request one repair for uncovered dimensions or a genuinely shallow draft."""
    missing_dimensions = _uncovered_research_dimensions(
        research_dimensions or [],
        explanation,
        key_points,
    )
    if not sources:
        return False
    if missing_dimensions:
        return True
    if len(key_points) < int(targets["insights"]):
        return True
    if not targets.get("evidence_rich"):
        return False
    explanation_text = " ".join(explanation)
    return (
        len(explanation) < int(targets["paragraphs"])
        or _word_count(explanation_text) < int(targets["words"])
        or len(key_points) < int(targets["insights"])
    )


def _coverage_tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"\b[a-z0-9]+\b", str(value or "").casefold())
        if token not in STOPWORDS
    }


def _uncovered_research_dimensions(
    dimensions: list[str],
    explanation: list[str],
    key_points: list[str],
) -> list[str]:
    report_tokens = _coverage_tokens(" ".join([*explanation, *key_points]))
    gaps = []
    for dimension in dimensions:
        dimension = _text(dimension, 240)
        terms = _coverage_tokens(dimension)
        if not terms:
            continue
        if len(terms & report_tokens) / len(terms) < 0.5:
            gaps.append(dimension)
    return gaps


def _text_overlap(left: str, right: str) -> float:
    left_tokens = _tokens(CITATION_RE.sub("", str(left or "")))
    right_tokens = _tokens(CITATION_RE.sub("", str(right or "")))
    min_len = min(len(left_tokens), len(right_tokens))
    max_len = max(len(left_tokens), len(right_tokens))
    if min_len < 5:
        return 0.0
    shared = len(left_tokens & right_tokens)
    if max_len > min_len * 2.5:
        return shared / len(left_tokens | right_tokens)
    return shared / min_len


def _is_redundant_text(
    candidate: str,
    existing: list[str],
    threshold: float = 0.88,
) -> bool:
    candidate_key = re.sub(
        r"\W+",
        " ",
        CITATION_RE.sub("", str(candidate or "")).casefold(),
    ).strip()
    if candidate_key and any(
        candidate_key
        == re.sub(
            r"\W+",
            " ",
            CITATION_RE.sub("", str(previous or "")).casefold(),
        ).strip()
        for previous in existing
    ):
        return True
    return any(
        _text_overlap(candidate, previous) >= threshold
        for previous in existing
    )


def _deduplicate_paragraphs(values: list[str]) -> list[str]:
    result = []
    for value in values:
        if not _is_redundant_text(value, result, threshold=0.92):
            result.append(value)
    return result


def _report_quality_score(
    explanation: list[str],
    key_points: list[str],
    research_dimensions: list[str],
) -> tuple[int, int]:
    covered_dimensions = len(research_dimensions) - len(
        _uncovered_research_dimensions(
            research_dimensions,
            explanation,
            key_points,
        )
    )
    redundant_items = sum(
        _is_redundant_text(point, explanation + key_points[:index])
        for index, point in enumerate(key_points)
    ) + sum(
        _is_redundant_text(paragraph, explanation[:index])
        for index, paragraph in enumerate(explanation)
    )
    return covered_dimensions, -redundant_items


def _build_expansion_prompt(
    original_prompt: str,
    generated: dict,
    missing_dimensions: list[str],
) -> str:
    """Focused gap-repair prompt. Sends ONLY the gap context, not the full prompt."""
    dimension_note = "\n".join(f"- {dimension}" for dimension in missing_dimensions)

    return f"""
BOUNDED REPORT EXPANSION — ADDRESS MISSING DIMENSIONS ONLY:

The current report draft fails to cover these research dimensions:
{dimension_note}

YOUR TASK: Add NEW content that addresses ONLY these missing dimensions.
- Use the source passages and research context already provided.
- Preserve ALL existing supported content unchanged.
- Do NOT repeat, rephrase, or regenerate existing paragraphs or insights.
- Do NOT add filler, generic statements, or repetitive transitional phrases.
- Each new sentence MUST advance understanding of the missing dimensions.
- Cite sources where supported; use stable background knowledge where appropriate.

Return the same JSON shape with updated explanation, key_points, and conclusion.

CURRENT DRAFT (preserve all supported content):
{json.dumps(generated, ensure_ascii=False)}
""".strip()


def _unique_points(
    values: Any,
    source_ids: set[str],
    excluded_texts: list[str] | None = None,
) -> list[str]:
    result = []
    seen = set()
    existing_texts = list(excluded_texts or [])
    for value in _as_list(values):
        raw_point = _text(value, 1500)
        point = re.sub(
            r"^\s*(?:(?:[-*•]+)|(?:\d+[.)]))\s*",
            "",
            raw_point,
        ).strip()
        if not re.search(r"[A-Za-z0-9]", point):
            continue
        if any(source_id not in source_ids for source_id in _citations(point)):
            continue
        point = _valid_citations(point, source_ids)
        key = re.sub(r"\W+", " ", CITATION_RE.sub("", point).lower()).strip()
        if (
            point
            and key not in seen
            and not _is_redundant_text(point, existing_texts + result)
        ):
            seen.add(key)
            result.append(point)
        if len(result) >= MAX_INSIGHTS:
            break
    return result


def _source_copy_overlap(text: str, sources: list[dict]) -> float:
    words = re.findall(r"[a-z0-9]+", CITATION_RE.sub("", text.casefold()))
    if len(words) < 18:
        return 0.0
    shingles = {
        tuple(words[index:index + 6])
        for index in range(len(words) - 5)
    }
    if not shingles:
        return 0.0
    best = 0.0
    for source in sources:
        source_words = re.findall(
            r"[a-z0-9]+",
            str(source.get("content") or "").casefold(),
        )
        source_shingles = {
            tuple(source_words[index:index + 6])
            for index in range(max(0, len(source_words) - 5))
        }
        best = max(
            best,
            len(shingles & source_shingles) / len(shingles),
        )
    return best


def _clean_generated_item(
    value: Any,
    sources: list[dict],
) -> tuple[str, set[str]]:
    original = str(value or "")
    issues = set()
    if re.search(
        r"!\[[^\]]*\]\([^)]*\)|<[A-Za-z!/][^>]*>|"
        r"\b(?:reviewed|written|authored)\s+by\b|"
        r"\b(?:key takeaways|table of contents)\b",
        original,
        re.IGNORECASE,
    ):
        issues.add("source_artifact")

    text = clean_source_text(original)
    text = re.sub(
        r"(?i)\b(?:reviewed|written|authored)\s+by\b[^|—–\n]*",
        " ",
        text,
    )
    text = re.sub(
        r"(?i)\b(?:last\s+)?updated\s+on\s+"
        r"(?:[A-Za-z]+\s+\d{1,2},?\s+)?20\d{2}\b",
        " ",
        text,
    )
    text = re.sub(
        r"(?i)\b(?:key takeaways|table of contents)\b",
        " ",
        text,
    )
    text = re.sub(r"#{1,6}\s*", " ", text)
    text = re.sub(r"\s+([,.;!?])", r"\1", re.sub(r"\s+", " ", text)).strip()

    if _source_copy_overlap(text, sources) >= 0.65:
        issues.add("verbatim_source_text")
        return "", issues
    if not text:
        issues.add("empty_after_cleanup")
    return text, issues


def _sanitize_generated_items(
    values: list[str],
    sources: list[dict],
) -> tuple[list[str], dict[str, int]]:
    cleaned = []
    counts = {
        "source_artifact_count": 0,
        "verbatim_source_text_count": 0,
    }
    for value in values:
        text, issues = _clean_generated_item(value, sources)
        if "source_artifact" in issues:
            counts["source_artifact_count"] += 1
        if "verbatim_source_text" in issues:
            counts["verbatim_source_text_count"] += 1
        if text:
            cleaned.append(text)
    return cleaned, counts


def _deduplicate_report_sentences(
    values: list[str],
    existing: list[str] | None = None,
    threshold: float = 0.88,
) -> list[str]:
    seen = list(existing or [])
    output = []
    for value in values:
        statements = _split_report_statements(value)
        distinct = []
        for statement in statements:
            if not _is_redundant_text(
                statement,
                seen + distinct,
                threshold=threshold,
            ):
                distinct.append(statement)
        if distinct:
            joined = " ".join(distinct)
            output.append(joined)
            seen.append(joined)
    return output


def _report_quality_issues(
    explanation: list[str],
    key_points: list[str],
    conclusion: str,
    targets: dict[str, int | bool],
    research_dimensions: list[str],
    source_artifact_count: int = 0,
    verbatim_source_text_count: int = 0,
    trusted_source_ids: set[str] | None = None,
) -> list[str]:
    issues = []
    if not explanation:
        issues.append("missing_clear_explanation")
    if not key_points:
        issues.append("missing_key_insights")
    if not conclusion:
        issues.append("missing_conclusion")
    if _is_redundant_text(
        conclusion,
        explanation + key_points,
        threshold=0.84,
    ):
        issues.append("repetitive_conclusion")
    missing_dimensions = _uncovered_research_dimensions(
        research_dimensions,
        explanation,
        key_points,
    )
    if missing_dimensions:
        issues.append(
            "uncovered_research_dimensions: " + "; ".join(missing_dimensions)
        )
    if targets.get("evidence_rich"):
        if len(explanation) < int(targets["paragraphs"]):
            issues.append("underdeveloped_explanation_paragraphs")
        if _word_count(" ".join(explanation)) < int(targets["words"]):
            issues.append("underdeveloped_explanation_depth")
    if (
        len(key_points) < int(targets["insights"])
        and (
            targets.get("insight_target_required")
            or targets.get("evidence_rich")
        )
    ):
        issues.append("insight_target_not_met_without_padding")
    insight_source_target = int(targets.get("insight_sources", 0))
    cited_insight_sources = set(_citations("\n".join(key_points)))
    if trusted_source_ids is not None:
        cited_insight_sources &= trusted_source_ids
    if len(cited_insight_sources) < insight_source_target:
        issues.append("insight_source_coverage_not_met")
    report_text = "\n".join([*explanation, *key_points, conclusion])
    if source_artifact_count and re.search(
        r"!\[[^\]]*\]\([^)]*\)|<[A-Za-z!/][^>]*>|"
        r"\b(?:reviewed|written|authored)\s+by\b|"
        r"\b(?:key takeaways|table of contents)\b",
        report_text,
        re.IGNORECASE,
    ):
        issues.append("webpage_metadata_or_markup_in_report")
    if verbatim_source_text_count:
        issues.append("verbatim_source_text_in_report")
    return issues


def _validation_notes(issues: list[str]) -> list[str]:
    notes = []
    if any(issue.startswith("citation_audit_failed") for issue in issues):
        notes.append(
            "Citation support could not be fully checked; statements that "
            "depended on unconfirmed citations were withheld."
        )
    elif any(issue.startswith("citation_audit_partial") for issue in issues):
        notes.append(
            "Some citation-support decisions were incomplete, so treat "
            "uncited or contextual statements separately from sourced findings."
        )
    if "unsupported_statements_removed" in issues:
        notes.append(
            "Some draft statements were omitted because the available passages "
            "did not support them."
        )
    if any(
        issue.startswith("underdeveloped_")
        or issue.startswith("insight_target_not_met")
        for issue in issues
    ):
        notes.append(
            "The 15–20 insight target was not met after one revision. Only "
            "distinct, supported findings were kept; no filler was added."
        )
    if "insight_source_coverage_not_met" in issues:
        notes.append(
            "The Key Insights did not draw on enough distinct retrieved "
            "sources; only source-supported findings were retained."
        )
    if "redundant_key_insights_removed" in issues:
        notes.append(
            "Repeated Key Insights were removed; each remaining point should "
            "add a distinct evidence-supported finding."
        )
    if "verbatim_source_text_in_report" in issues:
        notes.append(
            "Some source text was omitted rather than repeated verbatim."
        )
    return notes


def _report_draft_fields(
    generated: dict,
    claims: list[dict],
    source_ids: set[str],
) -> dict:
    explanation = _paragraphs(
        generated.get("explanation") or generated.get("clear_explanation")
    )
    if not explanation:
        explanation = [" ".join(_claim_sentence(claim) for claim in claims[:5])]
    key_points = _unique_points(generated.get("key_points"), source_ids)
    if not key_points:
        key_points = [_claim_sentence(claim) for claim in claims[:MAX_INSIGHTS]]
    conclusion = _text(generated.get("conclusion"), 6000)
    if not conclusion:
        conclusion = (
            "Overall, the available retrieved sources support these findings: "
            + " ".join(_claim_sentence(claim) for claim in claims[:3])
        )
    uncertainties = [
        _text(value, 1000)
        for value in _as_list(generated.get("uncertainties"))
        if _text(value, 1000)
    ]
    return {
        "explanation": explanation,
        "key_points": key_points,
        "conclusion": conclusion,
        "uncertainties": uncertainties[:12],
    }


def _clean_audited_content(
    audit: dict,
    source_ids: set[str],
) -> tuple[dict, int]:
    explanation = _deduplicate_report_sentences(
        _deduplicate_paragraphs(audit["explanation"])
    )
    explanation_sentences = [
        statement
        for paragraph in explanation
        for statement in _split_report_statements(paragraph)
    ]
    key_points = _unique_points(
        audit["key_points"],
        source_ids,
        excluded_texts=explanation_sentences,
    )
    key_points = [
        point for point in key_points
        if _citations(point)
    ]
    conclusion_statements = _deduplicate_report_sentences(
        [audit["conclusion"]] if audit["conclusion"] else [],
        existing=explanation_sentences + key_points,
        threshold=0.95,
    )
    conclusion = " ".join(conclusion_statements)
    removed_redundant = int(
        bool(audit["conclusion"]) and not conclusion
    )

    uncertainties = _deduplicate_paragraphs(audit["uncertainties"])
    return {
        **audit,
        "explanation": explanation,
        "key_points": key_points,
        "conclusion": conclusion,
        "uncertainties": uncertainties,
    }, removed_redundant


def _audited_quality_score(
    audit: dict,
    research_dimensions: list[str],
    redundant_count: int,
) -> tuple[int, int, int]:
    covered_dimensions = len(research_dimensions) - len(
        _uncovered_research_dimensions(
            research_dimensions,
            audit["explanation"],
            audit["key_points"],
        )
    )
    return (
        -audit["unsupported_statement_count"],
        covered_dimensions,
        -redundant_count,
    )


def _build_report_repair_prompt(
    prompt: str,
    audited_content: dict,
    unsupported_statements: list[dict],
    missing_dimensions: list[str],
    conclusion_needs_rewrite: bool,
    quality_issues: list[str] | None = None,
    unused_source_ids: list[str] | None = None,
) -> str:
    repair_context = {
        "currently_supported_content": {
            "explanation": audited_content["explanation"],
            "key_points": audited_content["key_points"],
            "conclusion": audited_content["conclusion"],
            "uncertainties": audited_content["uncertainties"],
        },
        "unsupported_draft_statements": unsupported_statements,
        "uncovered_research_dimensions": missing_dimensions,
        "conclusion_needs_rewrite": conclusion_needs_rewrite,
        "quality_issues": quality_issues or [],
    }
    insight_repair = ""
    if any(
        issue.startswith("insight_target_not_met")
        or issue == "insight_source_coverage_not_met"
        or issue == "redundant_key_insights_removed"
        for issue in quality_issues or []
    ):
        unused_line = (
            f"- Unused source IDs not yet used in Key Insights: {', '.join(unused_source_ids[:15])}. "
            "Review these passages and extract distinct, directly supported findings from them.\n"
            if unused_source_ids
            else ""
        )
        insight_repair = f"""
INSIGHT REPAIR REQUIREMENTS:
- Keep all currently supported, non-redundant Key Insights and add missing Key
  Insights from the supplied retrieved passages, especially findings supported
  by source IDs not yet used in the current insights, to reach at least 10–15
  distinct findings whenever the source pool supports them.
{unused_line}- Every Key Insight must cite one or more directly supporting retrieved
  sources; do not use uncited background as a substitute.
- Make each point materially distinct. Merge or remove paraphrases and
  slogans that restate an existing mechanism.
- Reach the requested 15–20 distinct insights only where the supplied sources
  support them. Never fabricate or split one finding to inflate the count.
"""
    return f"""{prompt}

BOUNDED REPORT REPAIR:
Revise the current report using the original research question, complete
source passages, and research context above. Preserve useful supported
content. Replace a rejected statement only if the supplied sources support a
more precise claim or stable background can explain it; otherwise omit it.
Address uncovered dimensions only when evidence or safe background allows.
Write a distinct conclusion that synthesizes the findings and genuine
uncertainties. Do not mention this repair, citation checking, removed text,
agent execution, or quality-control steps in any user-facing field. Rewrite
source passages in original language; do not reproduce webpage markup,
author metadata, headings, or long verbatim phrases.
{insight_repair}

CURRENT AUDIT AND COVERAGE CONTEXT (internal; never reproduce):
{json.dumps(repair_context, ensure_ascii=False)}

Return the same JSON shape as the original report.
""".strip()


def _claim_sentence(claim: dict) -> str:
    claim_text = str(claim["claim"]).rstrip(".!?")
    citations = " ".join(
        f"[{source_id}]"
        for source_id in claim["supporting_evidence_ids"]
    )
    return f"{claim_text} {citations}."


def _references(sources: list[dict], report_text: str) -> list[dict]:
    used_ids = set(_citations(report_text))
    return [
        {
            "id": source["id"],
            "title": source["title"],
            "url": source["url"],
            "authors": source["authors"],
            "source_type": source["source_type"],
            "published_date": source["published_date"],
            "venue": source["venue"],
            "tier": source["tier"],
            "doi": source.get("doi"),
            "organization": source.get("organization"),
            "jurisdiction": source.get("jurisdiction"),
            "license": source.get("license"),
            "license_url": source.get("license_url"),
            "attribution": source.get("attribution"),
            "retrieval_date": source.get("retrieval_date"),
            "retrieved_for_queries": source.get("retrieved_for_queries", []),
            "cited": source["id"] in used_ids,
        }
        for source in sources
        if source["id"] in used_ids
    ]


def _render_markdown(report: dict) -> str:
    generated_at = str(report.get("generated_at") or "")
    try:
        research_date = datetime.fromisoformat(
            generated_at.replace("Z", "+00:00")
        ).strftime("%B %d, %Y")
    except (ValueError, TypeError):
        research_date = "Date unavailable"

    lines = [
        f"# {report.get('title') or 'Research Report'}",
        "",
        f"**Domain:** {report.get('domain') or 'General research'}"
        f" · **Research date:** {research_date}",
    ]
    if report.get("research_question"):
        lines.append(f"**Research question:** {report['research_question']}")

    lines.extend(["", "## 1. Clear Explanation", ""])
    paragraphs = report.get("explanation") or []
    lines.extend("\n\n".join(paragraphs).splitlines())

    lines.extend(["", "## 2. Key Insights", ""])
    if report.get("key_points"):
        for point in report["key_points"]:
            lines.append(f"• {point}")
    else:
        lines.append("The available evidence did not establish distinct insights.")

    lines.extend(["", "## 3. Conclusion", ""])
    lines.append(report.get("conclusion") or "The available evidence was insufficient to reach a conclusion.")

    lines.extend(["", "## 4. References", ""])
    references = [
        source for source in report.get("sources", [])
        if source.get("cited")
    ]
    if not references:
        lines.append("No sources were cited in the report.")
    for index, source in enumerate(references, start=1):
        title = source.get("title") or "Untitled source"
        url = source.get("url") or ""
        linked_title = f"[{title}]({url})" if url else title
        authors = source.get("authors")
        author_text = (
            ", ".join(str(author) for author in authors if author)
            if isinstance(authors, list)
            else _text(authors, 300)
        )
        details = [
            author_text,
            _text(source.get("venue"), 300),
            _text(source.get("published_date"), 80),
            _text(source.get("retrieval_date"), 100),
            (
                f"License: {_text(source.get('license'), 100)}"
                if source.get("license") else ""
            ),
            _text(source.get("attribution"), 500),
        ]
        if source.get("license_url") and source.get("license"):
            details.append(f"License terms: {source['license_url']}")
        details = [item for item in details if item]
        publication = f" — {'; '.join(details)}" if details else ""
        lines.append(f"{index}. [{source['id']}] {linked_title}{publication}")

    return "\n".join(lines).strip()


def _context_fallback_report(
    query: str,
    domain: str,
    research_context: dict | None = None,
) -> dict:
    research_context = research_context or {}
    targets = _report_targets(research_context)
    scope_note = _scope_note(research_context)
    prompt = f"""
You are ResearchMind AI. No retrieved source passages or citations are available.
Produce a useful, structured context-only answer to the research question below.

RESEARCH QUESTION:
{query}

DOMAIN:
{domain}

RESEARCH CONTEXT (not retrieved evidence):
{json.dumps(research_context, ensure_ascii=False, default=str)}

QUERY SCOPE:
{scope_note or "No material ambiguity or missing context was identified."}

Rules:
- Clearly separate this from retrieved evidence.
- Use only stable, well-established general knowledge.
- Treat the research context as planning or analysis context only; it is not
  independent source verification.
- Do not present invented dates, statistics, studies, quotations, or source claims.
- Do not include citations or fabricate a References section.
- Include the main concepts, comparisons, mechanisms, tradeoffs, limitations,
  and practical implications requested by the question.
- Because no retrieved passages are available, do not try to reach a
  15–20 insight target using unsourced general knowledge. Include only
  genuinely distinct context points and state the evidence limitation.
- Match the query's required depth with about {targets["paragraphs"]} clear
  paragraphs; do not pad the insight list.
- State that live or document evidence was unavailable.

Return ONLY valid JSON with exactly these keys:
{{
  "title": "Specific report title",
  "explanation": ["A substantial context-only paragraph scaled to the query."],
  "key_points": ["A distinct, uncited context insight."],
  "conclusion": "A substantial context-only conclusion.",
  "uncertainties": ["Live or document evidence was unavailable."]
}}
""".strip()
    try:
        generated = request_report_json(prompt)
    except Exception as exc:
        logger.warning("Context-only report fallback failed: %s", exc)
        return _insufficient_report(query, domain)

    explanation_values = _paragraphs(
        generated.get("explanation")
        or generated.get("clear_explanation")
    )
    explanation, _ = _sanitize_generated_items(explanation_values, [])
    key_values = [
        _text(value, 1500)
        for value in _as_list(generated.get("key_points"))
        if _text(value, 1500)
    ]
    key_values, _ = _sanitize_generated_items(key_values, [])
    key_points = _unique_points(key_values, set())
    conclusion = _text(generated.get("conclusion"), 6000)
    conclusion, _ = _clean_generated_item(conclusion, [])
    explanation = [_context_label(paragraph) for paragraph in explanation if _context_label(paragraph)]
    key_points = [_context_label(point) for point in key_points if _context_label(point)]
    uncertainties = [
        _text(value, 1000)
        for value in _as_list(generated.get("uncertainties"))
        if _text(value, 1000)
    ]
    if not explanation:
        explanation = [
            "No retrieved source passages were available for this query, so this "
            "overview summarizes established foundational concepts."
        ]
    if not conclusion:
        conclusion = (
            "Foundational principles outline the core mechanisms above, though "
            "live empirical verification could not be completed from external sources."
        )
    message = " ".join(explanation)
    scope_note = _scope_note(research_context)
    plan_data = _as_dict(_as_dict(research_context).get("research_plan"))
    report = {
        "title": _text(generated.get("title"), 500) or f"Research Report: {query[:120]}",
        "domain": domain,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_question": query,
        "interpretation": plan_data.get("query_interpretation"),
        "answer": " ".join(explanation),
        "explanation": explanation,
        "details": [{
            "heading": "Clear Explanation",
            "body": "\n\n".join(explanation),
        }],
        "key_points": key_points,
        "conclusion": conclusion,
        "sources": [],
        "references": [],
        "uncertainties": uncertainties,
        "limitations": uncertainties,
        "conflicts": [],
        "evidence_sufficient": False,
        "answer_grounded": False,
        "evidence_status": {
            "sufficient": False,
            "verified_claims": 0,
            "source_anchored_claims": 0,
            "verification_status": "unknown",
            "contradicted_claims": 0,
            "insufficient_claims": 0,
            "report_validation_status": "needs_attention",
            "report_validation_issues": ["no_retrieved_source_evidence"],
            "validation_notes": [
                "Live or document evidence was unavailable; generated conceptual overview without citations."
            ],
        },
        "sections": [
            {
                "id": "clear-explanation",
                "type": "analysis",
                "title": "Clear Explanation",
                "claims": [
                    {"text": paragraph, "citations": []}
                    for paragraph in explanation
                ],
            },
            {
                "id": "key-insights",
                "type": "finding",
                "title": "Key Insights",
                "claims": [
                    {"text": point, "citations": []}
                    for point in key_points
                ],
            },
        ],
        "metadata": {
            "title": _text(generated.get("title"), 500) or f"Research Report: {query[:120]}",
            "domain": domain,
            "research_question": query,
            "query_interpretation": plan_data.get("query_interpretation"),
            "material_ambiguities": plan_data.get("material_ambiguities", []),
            "missing_context": plan_data.get("missing_context", []),
            "assumptions": plan_data.get("assumptions", []),
            "scope_note": scope_note,
        },
        "executive_summary": {
            "content": message,
            "confidence": "context_only",
            "evidence_count": 0,
            "limitations_count": len(uncertainties),
        },
    }
    report["report_markdown"] = _render_markdown(report)
    report["evidence_status"]["output_validation_issues"] = validate_report_output(report)
    return report


def _insufficient_report(query: str, domain: str) -> dict:
    message = (
        "No accepted source material was available to answer this question "
        "reliably. Add relevant documents or try again when research sources "
        "are available; this report does not draw conclusions without "
        "supporting evidence."
    )
    report = {
        "title": f"Research Report: {query[:120]}",
        "domain": domain,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_question": query,
        "answer": message,
        "explanation": [message],
        "details": [{"heading": "Clear Explanation", "body": message}],
        "key_points": [],
        "conclusion": (
            "The available research does not support a reliable answer to "
            "this question. No conclusion about the topic should be drawn "
            "until relevant source material can be reviewed."
        ),
        "sources": [],
        "references": [],
        "uncertainties": [],
        "limitations": [],
        "conflicts": [],
        "evidence_sufficient": False,
        "evidence_status": {
            "sufficient": False,
            "verified_claims": 0,
            "source_anchored_claims": 0,
            "verification_status": "unknown",
            "contradicted_claims": 0,
            "insufficient_claims": 0,
        },
        "sections": [],
        "executive_summary": {
            "content": message,
            "confidence": "insufficient",
            "evidence_count": 0,
            "limitations_count": 0,
        },
    }
    report["report_markdown"] = _render_markdown(report)
    return report


def generate_research_report(
    query: str,
    domain: str,
    evidence: list[dict[str, Any]],
    critic_results: dict[str, Any],
    trend_results: dict[str, Any],
    verification_results: dict[str, Any],
    judge_results: dict[str, Any],
    analysis: Any = None,
    research_results: Any = None,
) -> dict[str, Any]:
    """Synthesize research context, retrieved sources, and agent analysis."""
    query = _text(query, 2000)
    domain = normalize_domain_name(_text(domain, 100) or "general")
    analysis_data = _as_dict(analysis)
    sources = _source_records(evidence)
    claims = _verified_claims(verification_results, sources)
    research_context = _report_context(
        research_results,
        analysis_data,
        critic_results,
        trend_results,
        verification_results,
        judge_results,
    )
    research_context["research_question"] = query

    rejected_ids = {
        _normalize_id(value)
        for value in _as_list(_as_dict(judge_results).get("rejected_evidence_ids"))
        if _normalize_id(value)
    }
    sources = [source for source in sources if source["id"] not in rejected_ids]
    allowed_ids = {source["id"] for source in sources}
    trusted_source_ids = {
        source["id"]
        for source in sources
        if source.get("tier") not in {"weak", "unknown"}
    }
    claims = [
        {
            **claim,
            "supporting_evidence_ids": [
                source_id for source_id in claim["supporting_evidence_ids"]
                if source_id in allowed_ids
            ],
        }
        for claim in claims
    ]
    claims = [claim for claim in claims if claim["supporting_evidence_ids"]]
    verified_claim_count = len(claims)
    verification_status = (
        _text(
            _as_dict(verification_results).get("execution_status") or "unknown",
            40,
        ).lower()
    )

    if not sources:
        return _context_fallback_report(query, domain, research_context)
    if not claims:
        claims = _fallback_claims(sources)
    source_anchored_claim_count = len(claims)

    gaps = _known_gaps(
        critic_results,
        trend_results,
        verification_results,
        judge_results,
    )

    # Extract missing dimensions from critic for explicit prompt surfacing
    missing_dimensions = _as_list(_as_dict(critic_results).get("missing_dimensions"))
    missing_dimensions = [_text(dim, 240) for dim in missing_dimensions if _text(dim, 240)]

    source_count, source_word_count = _source_depth(sources)
    targets = _report_targets(
        research_context,
        len(claims),
        source_count=source_count,
        source_word_count=source_word_count,
        trusted_source_count=len(trusted_source_ids),
    )

    prompt = _build_report_prompt(
        query,
        domain,
        sources,
        claims,
        gaps,
        research_context,
        missing_dimensions,
    )
    generated = request_report_json(prompt)

    def draft_fields(draft: dict) -> tuple[dict, dict[str, int]]:
        explanation_values = _paragraphs(
            draft.get("explanation") or draft.get("clear_explanation")
        )
        explanation, explanation_counts = _sanitize_generated_items(
            explanation_values,
            sources,
        )
        if not explanation:
            explanation, fallback_counts = _sanitize_generated_items(
                [_claim_sentence(claim) for claim in claims[:5]],
                sources,
            )
            for key, value in fallback_counts.items():
                explanation_counts[key] += value

        raw_key_entries = _as_list(draft.get("key_points"))
        expanded_keys: list[str] = []
        for entry in raw_key_entries:
            raw_entry = str(entry or "").strip()
            if not raw_entry:
                continue
            if "\n" in raw_entry:
                lines = [ln.strip() for ln in raw_entry.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    expanded_keys.extend(lines)
                    continue
            if len(raw_entry) > 320 and len(raw_key_entries) <= 3:
                split_stmts = _split_report_statements(raw_entry)
                if len(split_stmts) >= 2:
                    expanded_keys.extend(split_stmts)
                    continue
            expanded_keys.append(raw_entry)
        key_values = [
            _text(value, 1500)
            for value in expanded_keys
            if _text(value, 1500)
        ]
        key_points, key_counts = _sanitize_generated_items(key_values, sources)
        key_points = _unique_points(key_points, allowed_ids)

        conclusion_value = _text(draft.get("conclusion"), 6000)
        conclusion, conclusion_issues = _clean_generated_item(
            conclusion_value,
            sources,
        )
        uncertainty_values = [
            _text(value, 1000)
            for value in _as_list(draft.get("uncertainties"))
            if _text(value, 1000)
        ]
        uncertainties, uncertainty_counts = _sanitize_generated_items(
            uncertainty_values,
            sources,
        )
        counts = {
            key: (
                explanation_counts[key]
                + key_counts[key]
                + uncertainty_counts[key]
            )
            for key in explanation_counts
        }
        counts["source_artifact_count"] += int(
            "source_artifact" in conclusion_issues
        )
        counts["verbatim_source_text_count"] += int(
            "verbatim_source_text" in conclusion_issues
        )
        return {
            "explanation": explanation,
            "key_points": key_points,
            "conclusion": conclusion,
            "uncertainties": uncertainties[:12],
        }, counts

    def audit_draft(draft: dict, counts: dict[str, int]) -> tuple[dict, dict, list[str], int]:
        audit = _audit_report_citations(
            draft["explanation"],
            draft["key_points"],
            draft["conclusion"],
            draft["uncertainties"],
            sources,
        )
        cleaned, removed_redundant = _clean_audited_content(
            audit,
            allowed_ids,
        )
        cleaned["explanation"] = _include_scope_note(
            cleaned["explanation"],
            research_context,
        )
        issues = _report_quality_issues(
            cleaned["explanation"],
            cleaned["key_points"],
            cleaned["conclusion"],
            targets,
            _as_list(analysis_data.get("research_dimensions")),
            counts["source_artifact_count"],
            counts["verbatim_source_text_count"],
            trusted_source_ids,
        )
        if audit["citation_support_status"] in {"failed", "partial"}:
            issues.append(
                f"citation_audit_{audit['citation_support_status']}"
            )
        if audit["unsupported_statement_count"]:
            issues.append("unsupported_statements_removed")
        if audit.get("redundant_statement_count", 0):
            issues.append("redundant_key_insights_removed")
        removed_redundant += int(audit.get("redundant_statement_count", 0))
        return cleaned, audit, issues, removed_redundant

    draft, draft_counts = draft_fields(generated)
    audited_content, citation_audit, quality_issues, removed_redundant = (
        audit_draft(draft, draft_counts)
    )
    repair_attempted = False

    if quality_issues and citation_audit["citation_support_status"] != "failed":
        repair_attempted = True
        uncovered_dimensions = _uncovered_research_dimensions(
            _as_list(analysis_data.get("research_dimensions")),
            audited_content["explanation"],
            audited_content["key_points"],
        )
        used_kp_ids = set(_citations("\n".join(audited_content["key_points"])))
        unused_source_ids = [
            source["id"]
            for source in sources
            if source["id"] not in used_kp_ids
        ]
        repair_prompt = _build_report_repair_prompt(
            prompt,
            audited_content,
            citation_audit.get("unsupported_statements", []),
            uncovered_dimensions,
            not audited_content["conclusion"],
            quality_issues,
            unused_source_ids=unused_source_ids,
        )
        try:
            repaired = request_report_json(repair_prompt)
        except ValueError as exc:
            logger.warning("Report repair returned invalid output: %s", exc)
            quality_issues.append("report_repair_failed")
        else:
            repaired_draft, repaired_counts = draft_fields(repaired)
            (
                repaired_content,
                repaired_audit,
                repaired_issues,
                repaired_redundant,
            ) = audit_draft(repaired_draft, repaired_counts)
            current_quality = _audited_quality_score(
                audited_content,
                _as_list(analysis_data.get("research_dimensions")),
                removed_redundant,
            )
            repaired_quality = _audited_quality_score(
                repaired_content,
                _as_list(analysis_data.get("research_dimensions")),
                repaired_redundant,
            )
            def _unresolved_issue_count(issue_list: list[str]) -> int:
                return sum(
                    1
                    for issue in issue_list
                    if issue != "redundant_key_insights_removed"
                )

            current_score = (
                -_unresolved_issue_count(quality_issues),
                *current_quality[:2],
                len(
                    set(_citations("\n".join(audited_content["key_points"])))
                    & trusted_source_ids
                ),
                len(audited_content["key_points"]),
                current_quality[2],
            )
            repaired_score = (
                -_unresolved_issue_count(repaired_issues),
                *repaired_quality[:2],
                len(
                    set(_citations("\n".join(repaired_content["key_points"])))
                    & trusted_source_ids
                ),
                len(repaired_content["key_points"]),
                repaired_quality[2],
            )
            if repaired_score > current_score:
                generated = repaired
                draft_counts = repaired_counts
                audited_content = repaired_content
                citation_audit = repaired_audit
                quality_issues = repaired_issues
                removed_redundant = repaired_redundant

    explanation = audited_content["explanation"]
    key_points = audited_content["key_points"]
    conclusion = audited_content["conclusion"]
    uncertainties = audited_content["uncertainties"]
    unsupported_statement_count = citation_audit["unsupported_statement_count"]

    if not explanation:
        explanation = [
            "The retrieved passages did not establish a source-supported "
            "explanation for this question."
        ]
    explanation = _include_scope_note(explanation, research_context)
    if not conclusion:
        grounded_ids = list(dict.fromkeys(_citations("\n".join(explanation + key_points))))
        if grounded_ids:
            ref_tail = " ".join(f"[{cid}]" for cid in grounded_ids[:3])
            conclusion = (
                "Taken together, the retrieved evidence establishes the core mechanisms, "
                f"tradeoffs, and practical implications highlighted in this analysis {ref_tail}."
            )
        else:
            conclusion = (
                "The available research does not establish a source-supported "
                "answer to this question."
            )

    conflicts = [
        _text(value, 1000)
        for value in _as_list(_as_dict(judge_results).get("unresolved_conflicts"))
        if _text(value, 1000)
    ][:12]

    report_text = "\n".join(explanation + key_points + [conclusion])
    references = _references(sources, report_text)
    cited_ids = {source["id"] for source in references}
    cited_source_records = [
        source for source in sources if source["id"] in cited_ids
    ]
    reliable_ids = {
        source["id"]
        for source in references
        if source["tier"] not in {"weak", "unknown"}
    }
    if cited_source_records and len(reliable_ids) < len(cited_ids):
        quality_issues.append("weak_or_unclassified_cited_sources")
    quality_issues = list(dict.fromkeys(quality_issues))
    validation_notes = _validation_notes(quality_issues)
    if "weak_or_unclassified_cited_sources" in quality_issues:
        validation_notes.append(
            "Some cited sources could not be classified as authoritative; "
            "claims relying on them should be treated cautiously."
        )
    report_validation_status = (
        "passed"
        if not quality_issues
        and citation_audit["citation_support_status"] in {
            "completed",
            "not_required",
        }
        else "needs_attention"
    )
    sufficient = (
        len(claims) >= 2
        and len(cited_ids) >= 2
        and len(reliable_ids) >= 2
    )
    title = _text(generated.get("title"), 500) or f"Research Report: {query[:120]}"
    answer = " ".join(explanation)
    contradicted_count = len(
        _as_list(_as_dict(verification_results).get("contradicted_claims"))
    )
    insufficient_count = len(
        _as_list(
            _as_dict(verification_results).get("insufficient_evidence_claims")
            or _as_dict(verification_results).get("insufficient_claims")
        )
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    research_id = _text(
        analysis_data.get("research_id") or analysis_data.get("run_id"),
        200,
    )

    report = {
        "title": title,
        "domain": domain,
        "generated_at": generated_at,
        "research_question": query,
        "answer": answer,
        "explanation": explanation,
        "details": [{
            "heading": "Clear Explanation",
            "body": "\n\n".join(explanation),
        }],
        "key_points": key_points,
        "conclusion": conclusion,
        "sources": references,
        "references": references,
        "uncertainties": uncertainties,
        "limitations": uncertainties,
        "conflicts": conflicts,
        "evidence_sufficient": sufficient,
        "answer_grounded": bool(cited_ids),
        "evidence_status": {
            "sufficient": sufficient,
            "verified_claims": verified_claim_count,
            "source_anchored_claims": source_anchored_claim_count,
            "verification_status": verification_status,
            "contradicted_claims": contradicted_count,
            "insufficient_claims": insufficient_count,
            "citation_support_status": citation_audit[
                "citation_support_status"
            ],
            "unsupported_statements_removed": unsupported_statement_count,
            "report_validation_status": report_validation_status,
            "report_validation_issues": quality_issues,
            "report_repair_attempted": repair_attempted,
            "insight_target": (
                int(targets["insights"])
                if targets.get("insight_target_required")
                else None
            ),
            "insight_target_required": bool(
                targets.get("insight_target_required")
            ),
            "insights_provided": len(key_points),
            "insight_source_target": int(targets.get("insight_sources", 0)),
            "insight_sources_used": len(
                set(_citations("\n".join(key_points)))
            ),
            "trusted_insight_sources_used": len(
                set(_citations("\n".join(key_points)))
                & trusted_source_ids
            ),
            "insight_target_met": (
                len(key_points) >= int(targets["insights"])
                if targets.get("insight_target_required")
                else True
            ),
            "source_artifact_count": draft_counts["source_artifact_count"],
            "verbatim_source_text_count": (
                draft_counts["verbatim_source_text_count"]
            ),
            "validation_notes": validation_notes,
        },
        "sections": [
            {
                "id": "clear-explanation",
                "type": "analysis",
                "title": "Clear Explanation",
                "claims": [
                    {"text": paragraph, "citations": _citations(paragraph)}
                    for paragraph in explanation
                ],
            },
            {
                "id": "key-insights",
                "type": "finding",
                "title": "Key Insights",
                "claims": [
                    {"text": point, "citations": _citations(point)}
                    for point in key_points
                ],
            },
        ],
        "metadata": {
            "title": title,
            "domain": domain,
            "generated_at": generated_at,
            "research_id": research_id,
            "query_interpretation": analysis_data.get("query_interpretation"),
            "material_ambiguities": analysis_data.get("material_ambiguities", []),
            "missing_context": analysis_data.get("missing_context", []),
            "assumptions": analysis_data.get("assumptions", []),
            "scope_note": _scope_note(research_context),
        },
        "executive_summary": {
            "content": answer,
            "confidence": "moderate" if sufficient else "low",
            "evidence_count": len(references),
            "limitations_count": len(uncertainties),
        },
        "methodology_line": "",
        "violations": quality_issues,
        "boundary_violations": [
            issue for issue in quality_issues
            if issue.startswith("citation_audit")
            or issue == "unsupported_statements_removed"
        ],
    }
    report["report_markdown"] = _render_markdown(report)
    report["evidence_status"]["output_validation_issues"] = validate_report_output(report)
    return report


def validate_report_output(report: dict[str, Any]) -> list[str]:
    """Validate final report structure, citation-reference parity, and absence of diagnostic leaks."""
    issues: list[str] = []
    markdown = str(report.get("report_markdown") or "")
    required_headings = (
        "## 1. Clear Explanation",
        "## 2. Key Insights",
        "## 3. Conclusion",
        "## 4. References",
    )
    for heading in required_headings:
        if heading not in markdown:
            issues.append(f"missing_heading:{heading}")

    body_text = "\n".join(
        [*_as_list(report.get("explanation")), *_as_list(report.get("key_points")), str(report.get("conclusion") or "")]
    )
    cited_in_text = set(_citations(body_text))
    ref_ids = {
        str(src.get("id")).strip()
        for src in _as_list(report.get("sources") or report.get("references"))
        if isinstance(src, dict) and src.get("id")
    }
    if cited_in_text != ref_ids:
        issues.append("citation_reference_mismatch")

    leak_patterns = (
        r"(?i)\bScope note:",
        r"(?i)\bContext only\s*\(",
        r"(?i)\bContext-only synthesis:",
        r"(?i)\bEvidence quality notice\b",
        r"(?i)15–20 insight target was not met",
        r"(?im)^(?:•\s*)?Context:",
    )
    for pattern in leak_patterns:
        if re.search(pattern, body_text) or re.search(pattern, markdown):
            issues.append(f"diagnostic_leak:{pattern}")

    return issues