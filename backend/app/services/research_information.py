import html
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


CANONICAL_DOMAINS = (
    "scientific_research",
    "agriculture",
    "government_policy",
    "education",
    "law",
    "healthcare",
    "technology",
    "automotive",
    "general",
)

DOMAIN_ALIASES = {
    "science": "scientific_research",
    "scientific": "scientific_research",
    "health": "healthcare",
    "healthcare": "healthcare",
    "medical": "healthcare",
    "medicine": "healthcare",
    "government": "government_policy",
    "policy": "government_policy",
    "legal": "law",
    "law": "law",
    "technology": "technology",
    "tech": "technology",
    "automotive": "automotive",
    "vehicle": "automotive",
    "general": "general",
    "other": "general",
}

SourceCategory = Literal[
    "llm_background",
    "web",
    "scholarly",
    "document",
    "rag",
    "research_memory",
]

InformationCategory = Literal[
    "background_knowledge",
    "web_retrieved",
    "uploaded_document",
    "rag_retrieved",
    "research_memory",
    "verified_claim",
    "partially_supported_claim",
    "disputed_claim",
    "interpretation",
    "prediction",
]

VerificationStatus = Literal[
    "Verified",
    "Partially Supported",
    "Unsupported",
    "Contradicted",
    "Unverified",
    "Verification Failed",
]

EpistemicOrigin = Literal[
    "source_supported",
    "independently_verified",
    "stored_document",
    "research_memory",
    "background_knowledge",
    "interpretation",
    "prediction",
    "conflicting_or_unverified",
]


def normalize_domain_name(value: Any) -> str:
    if value is None:
        return "general"

    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in CANONICAL_DOMAINS:
        return text
    return DOMAIN_ALIASES.get(text, "general")


def clean_source_text(value: Any, limit: int | None = None) -> str:
    """Remove common markup while preserving readable source passage text."""
    text = html.unescape(str(value or ""))
    text = re.sub(
        r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>",
        " ",
        text,
    )
    text = re.sub(r"(?is)<!--.*?-->", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"<[A-Za-z!/][^>]*>", " ", text)
    text = re.sub(
        r"\[([^\]]+)\]\((?:https?:)?//[^)]*\)",
        r"\1",
        text,
    )
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*_]\s*){3,}$", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:limit] if limit is not None else text


def normalize_source_category(value: Any) -> SourceCategory:
    text = str(value or "").strip().lower()
    if text in {"scholarly", "academic", "paper", "journal", "preprint"}:
        return "scholarly"
    if text in {"document", "document_chunk", "uploaded_document"}:
        return "document"
    if text in {"rag", "rag_retrieved"}:
        return "rag"
    if text in {"previous_memory", "memory", "research_memory"}:
        return "research_memory"
    if text in {"background", "llm", "llm_background", "background_knowledge"}:
        return "llm_background"
    return "web"


def normalize_information_category(value: Any) -> InformationCategory:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "background": "background_knowledge",
        "background_knowledge": "background_knowledge",
        "web": "web_retrieved",
        "web_retrieved": "web_retrieved",
        "document": "uploaded_document",
        "uploaded_document": "uploaded_document",
        "rag": "rag_retrieved",
        "rag_retrieved": "rag_retrieved",
        "memory": "research_memory",
        "research_memory": "research_memory",
        "verified": "verified_claim",
        "verified_claim": "verified_claim",
        "partially_supported": "partially_supported_claim",
        "partially_supported_claim": "partially_supported_claim",
        "disputed": "disputed_claim",
        "disputed_claim": "disputed_claim",
        "interpretation": "interpretation",
        "prediction": "prediction",
    }
    return mapping.get(text, "interpretation")


def normalize_verification_status(value: Any) -> VerificationStatus:
    text = str(value or "").strip().lower()
    mapping = {
        "verified": "Verified",
        "partially_supported": "Partially Supported",
        "partially supported": "Partially Supported",
        "unsupported": "Unsupported",
        "contradicted": "Contradicted",
        "unverified": "Unverified",
        "verification_failed": "Verification Failed",
        "verification failed": "Verification Failed",
        "failed": "Verification Failed",
    }
    return mapping.get(text, "Unverified")


class SourceProvenance(BaseModel):
    source_id: str = ""
    source_type: SourceCategory = "web"
    title: str = ""
    url: str | None = None
    document_id: str | None = None
    document_chunk_id: str | None = None
    page_number: int | None = None
    published_date: str | None = None
    retrieval_date: str | None = None
    organization: str | None = None
    authors: list[str] = Field(default_factory=list)
    jurisdiction: str | None = None
    license: str | None = None
    license_url: str | None = None
    attribution: str | None = None
    version: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchInformation(BaseModel):
    information_id: str
    content: str = Field(min_length=1)
    information_category: InformationCategory = "interpretation"
    source: SourceProvenance = Field(default_factory=SourceProvenance)
    claim_ids: list[str] = Field(default_factory=list)
    domain: str = "general"
    domains: list[str] = Field(default_factory=list)
    contextual_attributes: dict[str, Any] = Field(default_factory=dict)
    research_dimension: str | None = None
    relevance_assessment: str | None = None
    verification_status: VerificationStatus = "Unverified"
    confidence: str | float | None = None
    limitations: list[str] = Field(default_factory=list)
    conflict_ids: list[str] = Field(default_factory=list)

    @field_validator("domain", mode="before")
    @classmethod
    def _normalize_domain(cls, value):
        return normalize_domain_name(value)

    @field_validator("domains", mode="before")
    @classmethod
    def _normalize_domains(cls, value):
        if not isinstance(value, list):
            return []
        normalized = []
        for item in value:
            domain = normalize_domain_name(item)
            if domain not in normalized:
                normalized.append(domain)
        return normalized

    @field_validator("verification_status", mode="before")
    @classmethod
    def _normalize_verification(cls, value):
        return normalize_verification_status(value)


def normalize_research_evidence(
    evidence_items: Any,
    *,
    domains: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(evidence_items, list):
        return []

    normalized_domains = [
        normalize_domain_name(domain)
        for domain in (domains or [])
        if domain
    ]

    result: list[dict[str, Any]] = []
    for index, item in enumerate(evidence_items, start=1):
        if not isinstance(item, dict):
            continue

        content = str(
            item.get("content")
            or item.get("evidence_text")
            or ""
        ).strip()
        if not content:
            continue

        evidence_id = str(
            item.get("id")
            or item.get("evidence_id")
            or f"E{index}"
        )
        source_category = normalize_source_category(
            item.get("source_type")
            or item.get("evidence_type")
        )
        verification_status = normalize_verification_status(
            item.get("verification_status")
            or item.get("status")
        )

        source = SourceProvenance(
            source_id=str(item.get("source_id") or ""),
            source_type=source_category,
            title=str(item.get("title") or "Untitled source"),
            url=item.get("url"),
            document_id=item.get("document_id"),
            document_chunk_id=item.get("document_chunk_id"),
            page_number=item.get("page_number"),
            published_date=str(item.get("published_date") or "") or None,
            retrieval_date=str(item.get("retrieval_date") or "") or None,
            organization=item.get("organization"),
            authors=item.get("authors")
            if isinstance(item.get("authors"), list)
            else [],
            jurisdiction=item.get("jurisdiction"),
            license=item.get("license"),
            license_url=item.get("license_url"),
            attribution=item.get("attribution"),
            version=item.get("version"),
            metadata={
                key: value
                for key, value in item.items()
                if key not in {
                    "id",
                    "evidence_id",
                    "content",
                    "evidence_text",
                    "source_type",
                    "evidence_type",
                    "title",
                    "url",
                }
            },
        )

        information = ResearchInformation(
            information_id=evidence_id,
            content=content,
            information_category=(
                "research_memory"
                if source_category == "research_memory"
                else (
                    "web_retrieved"
                    if source_category == "web"
                    else (
                        "uploaded_document"
                        if source_category == "document"
                        else (
                            "rag_retrieved"
                            if source_category == "rag"
                            else "background_knowledge"
                        )
                    )
                )
            ),
            source=source,
            domains=normalized_domains,
            domain=normalize_domain_name(
                item.get("domain")
                or (normalized_domains[0] if normalized_domains else "general")
            ),
            contextual_attributes=item.get("contextual_attributes")
            if isinstance(item.get("contextual_attributes"), dict)
            else {},
            research_dimension=item.get("research_dimension"),
            relevance_assessment=item.get("relevance_assessment"),
            verification_status=verification_status,
            confidence=item.get("confidence"),
            limitations=item.get("limitations")
            if isinstance(item.get("limitations"), list)
            else [],
            conflict_ids=item.get("conflict_ids")
            if isinstance(item.get("conflict_ids"), list)
            else [],
        )

        result.append({
            **item,
            "id": evidence_id,
            "evidence_id": evidence_id,
            "content": content,
            "source_type": source_category,
            "source_category": source_category,
            "information_category": information.information_category,
            "verification_status": information.verification_status,
            "research_information": information.model_dump(mode="json"),
        })

    return result


def research_information_context(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {}
    information = item.get("research_information")
    if not isinstance(information, dict):
        return {}

    domains = information.get("domains")
    limitations = information.get("limitations")
    source = information.get("source")
    if not isinstance(source, dict):
        source = {}
    source_fields = (
        "source_id",
        "source_type",
        "title",
        "url",
        "document_id",
        "document_chunk_id",
        "page_number",
        "published_date",
        "retrieval_date",
        "organization",
        "jurisdiction",
        "license",
        "license_url",
        "attribution",
        "version",
    )
    source_provenance = {
        key: (
            str(source[key])[:500]
            if isinstance(source[key], str)
            else source[key]
        )
        for key in source_fields
        if source.get(key) is not None
    }
    contextual_attributes = information.get("contextual_attributes")
    if not isinstance(contextual_attributes, dict):
        contextual_attributes = {}
    compact_attributes = {}
    for key, value in contextual_attributes.items():
        if len(compact_attributes) >= 12:
            break
        if isinstance(value, (str, int, float, bool)):
            compact_attributes[str(key)[:80]] = (
                str(value)[:240] if isinstance(value, str) else value
            )
    return {
        "information_category": information.get("information_category"),
        "domain": normalize_domain_name(information.get("domain")),
        "domains": [
            normalize_domain_name(domain)
            for domain in domains
            if isinstance(domain, str)
        ] if isinstance(domains, list) else [],
        "research_dimension": (
            str(information["research_dimension"])[:240]
            if information.get("research_dimension")
            else None
        ),
        "verification_status": normalize_verification_status(
            information.get("verification_status")
        ),
        "source_provenance": source_provenance,
        "contextual_attributes": compact_attributes,
        "limitations": [
            str(limitation)[:240]
            for limitation in limitations
            if isinstance(limitation, str) and limitation.strip()
        ][:8] if isinstance(limitations, list) else [],
    }


def map_epistemic_origin(
    information_category: Any = None,
    verification_status: Any = None,
    source_category: Any = None,
) -> EpistemicOrigin:
    """Map source/information category and verification state to the 8 epistemic origins."""
    status = normalize_verification_status(verification_status)
    category = str(information_category or "").strip().lower()
    src = str(source_category or "").strip().lower()

    if status == "Verified" or category == "verified_claim":
        return "independently_verified"
    if status in {"Contradicted", "Unsupported"} or category in {
        "disputed_claim",
        "partially_supported_claim",
    }:
        return "conflicting_or_unverified"
    if category == "prediction":
        return "prediction"
    if category == "interpretation":
        return "interpretation"
    if category == "background_knowledge" or src == "llm_background":
        return "background_knowledge"
    if category == "research_memory" or src == "research_memory":
        return "research_memory"
    if category in {"uploaded_document", "rag_retrieved"} or src in {"document", "rag"}:
        return "stored_document"
    return "source_supported"


def build_agent_evidence_record(
    item: Any,
    index: int = 1,
    *,
    max_content_chars: int = 1500,
    id_key: str = "evidence_id",
) -> dict[str, Any] | None:
    """Build a uniform, provenance-preserving evidence record for downstream agents."""
    if not isinstance(item, dict):
        return None

    raw_id = str(item.get("evidence_id") or item.get("id") or f"E{index}").strip()
    if not raw_id:
        raw_id = f"E{index}"

    source_category = normalize_source_category(
        item.get("source_type") or item.get("evidence_type")
    )
    info_category = item.get("information_category") or (
        "research_memory"
        if source_category == "research_memory"
        else "uploaded_document"
        if source_category == "document"
        else "rag_retrieved"
        if source_category == "rag"
        else "background_knowledge"
        if source_category == "llm_background"
        else "web_retrieved"
    )
    verification_status = normalize_verification_status(
        item.get("verification_status") or item.get("status")
    )
    research_context = research_information_context(item)
    provenance = research_context.get("source_provenance", {})
    if not isinstance(provenance, dict):
        provenance = {}

    authors = item.get("authors")
    if isinstance(authors, list):
        authors_value: Any = [str(a)[:120] for a in authors if a][:8]
    else:
        authors_value = str(authors or "")[:300]

    record: dict[str, Any] = {
        id_key: raw_id,
        "source_type": str(item.get("source_type") or source_category)[:80],
        "source_category": source_category,
        "information_category": info_category,
        "epistemic_origin": map_epistemic_origin(
            info_category,
            verification_status,
            source_category,
        ),
        "verification_status": verification_status,
        "freshness_status": item.get("freshness_status"),
        "title": str(item.get("title") or provenance.get("title") or "")[:180],
        "url": str(item.get("url") or provenance.get("url") or "")[:250],
        "doi": str(item.get("doi") or "")[:180],
        "authors": authors_value,
        "venue": str(item.get("venue") or "")[:200],
        "published_date": item.get("published_date") or provenance.get("published_date"),
        "retrieval_date": item.get("retrieval_date") or provenance.get("retrieval_date"),
        "page_number": item.get("page_number") if item.get("page_number") is not None else provenance.get("page_number"),
        "document_id": item.get("document_id") or provenance.get("document_id"),
        "document_chunk_id": item.get("document_chunk_id") or provenance.get("document_chunk_id"),
        "quality_tier": item.get("quality_tier"),
        "relevance_score": item.get("relevance_score"),
        "retraction_status": item.get("retraction_status"),
        "status": item.get("status"),
        "research_context": research_context,
        "content": str(item.get("content") or item.get("evidence_text") or "")[:max_content_chars],
    }
    return record


class ClaimProvenanceRecord(BaseModel):
    claim_id: str = ""
    claim: str = Field(min_length=1)
    epistemic_origin: EpistemicOrigin = "conflicting_or_unverified"
    verification_status: VerificationStatus = "Unverified"
    confidence: str = "low"
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    explanation: str = ""
    development_status: str | None = None
    status_evidence_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def normalize_claim_record(
    raw: Any,
    *,
    default_status: str = "Unverified",
    index: int = 1,
) -> dict[str, Any] | None:
    """Normalize a claim/finding dictionary into a shared ClaimProvenanceRecord dict."""
    if not isinstance(raw, dict):
        return None
    claim_text = str(raw.get("claim") or raw.get("text") or "").strip()
    if not claim_text:
        return None
    status = normalize_verification_status(
        raw.get("verification_status") or default_status
    )
    supporting = [
        str(eid).strip().upper()
        for eid in (raw.get("supporting_evidence_ids") or [])
        if str(eid).strip()
    ]
    contradicting = [
        str(eid).strip().upper()
        for eid in (raw.get("contradicting_evidence_ids") or [])
        if str(eid).strip()
    ]
    origin: EpistemicOrigin = (
        "independently_verified"
        if status == "Verified" and supporting
        else "conflicting_or_unverified"
        if status in {"Contradicted", "Unsupported", "Partially Supported", "Verification Failed"}
        else "source_supported"
        if supporting
        else "conflicting_or_unverified"
    )
    record = ClaimProvenanceRecord(
        claim_id=str(raw.get("claim_id") or f"C{index}"),
        claim=claim_text[:800],
        epistemic_origin=origin,
        verification_status=status,
        confidence=str(raw.get("confidence") or "low").strip().lower(),
        supporting_evidence_ids=list(dict.fromkeys(supporting)),
        contradicting_evidence_ids=list(dict.fromkeys(contradicting)),
        explanation=str(raw.get("explanation") or "").strip()[:400],
        development_status=raw.get("development_status"),
        status_evidence_ids=[
            str(eid).strip().upper()
            for eid in (raw.get("status_evidence_ids") or [])
            if str(eid).strip()
        ],
        limitations=[
            str(lim)[:240]
            for lim in (raw.get("limitations") or [])
            if isinstance(lim, str) and lim.strip()
        ][:6],
    )
    return record.model_dump(mode="json")
