from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.research_information import normalize_domain_name


QualityDimension = Literal[
    "relevance",
    "accuracy",
    "source_credibility",
    "source_provenance",
    "recency",
    "contextual_correctness",
    "completeness",
    "consistency",
    "evidence_quality",
    "uncertainty",
    "limitations",
    "verification_status",
]


CONTEXTUAL_VERIFICATION_CRITERIA = {
    "scientific_research": (
        "methodology",
        "study_design",
        "reproducibility",
        "replication",
    ),
    "agriculture": (
        "geography",
        "seasonality",
        "soil",
        "environment",
    ),
    "government_policy": (
        "jurisdiction",
        "official_publication",
        "implementation_status",
        "effective_date",
    ),
    "education": (
        "population",
        "institution",
        "study_method",
        "education_level",
    ),
    "law": (
        "jurisdiction",
        "legal_authority",
        "applicability",
        "current_legal_status",
    ),
    "healthcare": (
        "population",
        "clinical_context",
        "study_method",
        "evidence_strength",
    ),
    "technology": (
        "technical_specification",
        "version",
        "implementation_context",
        "reproducibility",
    ),
    "automotive": (
        "vehicle_specification",
        "operating_condition",
        "model_year",
        "safety_requirement",
    ),
}


class ResearchQualityAssessment(BaseModel):
    relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    source_credibility: float | None = Field(default=None, ge=0.0, le=1.0)
    source_provenance: float | None = Field(default=None, ge=0.0, le=1.0)
    recency: float | None = Field(default=None, ge=0.0, le=1.0)
    contextual_correctness: float | None = Field(default=None, ge=0.0, le=1.0)
    completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty: float | None = Field(default=None, ge=0.0, le=1.0)
    limitations: list[str] = Field(default_factory=list)
    verification_status: str = "Unverified"


COMMON_QUALITY_DIMENSIONS: tuple[QualityDimension, ...] = (
    "relevance",
    "accuracy",
    "source_credibility",
    "source_provenance",
    "recency",
    "contextual_correctness",
    "completeness",
    "consistency",
    "evidence_quality",
    "uncertainty",
    "limitations",
    "verification_status",
)


def get_contextual_verification_criteria(
    domains: list[str] | tuple[str, ...] | str | None,
) -> list[str]:
    if isinstance(domains, str):
        domains = [domains]

    criteria: list[str] = []
    for domain in domains or []:
        for criterion in CONTEXTUAL_VERIFICATION_CRITERIA.get(domain, ()):
            if criterion not in criteria:
                criteria.append(criterion)
    return criteria


def build_research_quality_context(
    domains: Any,
    contextual_criteria: Any = None,
) -> dict[str, list[str]]:
    if isinstance(domains, str):
        domains = [domains]
    if not isinstance(domains, list):
        domains = []

    normalized_domains = []
    for domain in domains:
        normalized = normalize_domain_name(domain)
        if normalized not in normalized_domains:
            normalized_domains.append(normalized)
    if not normalized_domains:
        normalized_domains = ["general"]

    criteria = get_contextual_verification_criteria(normalized_domains)
    if isinstance(contextual_criteria, list):
        for item in contextual_criteria:
            if isinstance(item, str) and item.strip() and item not in criteria:
                criteria.append(item.strip()[:100])

    return {
        "domains": normalized_domains,
        "contextual_criteria": criteria,
        "quality_dimensions": list(COMMON_QUALITY_DIMENSIONS),
    }


DEFAULT_PLAN_BRIEF_KEYS: tuple[str, ...] = (
    "intent",
    "research_dimensions",
    "scope_constraints",
    "query_interpretation",
    "material_ambiguities",
    "missing_context",
    "assumptions",
    "expected_answer_type",
    "search_queries",
    "subject_terms",
    "needs_latest",
)


def build_agent_quality_brief(
    domains: Any,
    contextual_criteria: Any = None,
    research_plan: dict[str, Any] | None = None,
    *,
    keys: tuple[str, ...] = DEFAULT_PLAN_BRIEF_KEYS,
) -> dict[str, Any]:
    """Build a consistent plan + quality context dict for any downstream agent."""
    plan = research_plan if isinstance(research_plan, dict) else {}
    brief: dict[str, Any] = {
        key: plan.get(key)
        for key in keys
        if plan.get(key) not in (None, "", [])
    }
    brief.update(
        build_research_quality_context(
            plan.get("domains") or domains,
            contextual_criteria if contextual_criteria is not None else plan.get("contextual_criteria"),
        )
    )
    return brief
