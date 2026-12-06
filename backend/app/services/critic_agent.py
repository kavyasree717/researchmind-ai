
import json
import logging
import re
from typing import Any, Literal
from urllib.parse import urlparse

from openai import BadRequestError
from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.services.llm import (
    create_chat_completion,
    extract_execution_metadata,
)
from app.services.research_information import (
    build_agent_evidence_record,
    normalize_domain_name,
    research_information_context,
)
from app.services.research_quality import (
    build_agent_quality_brief,
    build_research_quality_context,
)

logger = logging.getLogger(__name__)

CRITIC_MAX_TOKENS = 2000
MAX_EVIDENCE_ITEMS = 25
MAX_CONTENT_LENGTH = 1200
MAX_LIST_ITEMS = 12
MAX_LIST_ITEM_LENGTH = 500

VALID_EVIDENCE_STRENGTHS = {
    "strong",
    "moderate",
    "weak",
    "insufficient",
}

RETRACTION_PATTERN = re.compile(
    r"\b("
    r"retraction(?: notice)?|"
    r"retracted|"
    r"withdrawn|"
    r"withdrawal|"
    r"expression of concern"
    r")\b",
    re.IGNORECASE,
)

# These are conservative indicators, not definitive judgments
# about the quality of an entire website or publisher.
NON_ACADEMIC_DOMAINS = {
    "youtube.com",
    "youtu.be",
    "medium.com",
    "substack.com",
    "blogspot.com",
    "wordpress.com",
}

NON_ACADEMIC_SOURCE_TYPES = {
    "blog",
    "news",
    "video",
    "youtube",
    "marketing",
    "vendor",
    "opinion",
}

ACADEMIC_SOURCE_TYPES = {
    "academic",
    "scholarly",
    "journal",
    "research_paper",
    "conference_paper",
    "preprint",
}


class CriticResult(BaseModel):
    execution_status: Literal["completed", "fallback", "insufficient"] = "completed"
    overall_assessment: str = (
        "Evidence assessment could not be completed."
    )
    evidence_strength: str = "insufficient"
    evidence_coverage: list[str] = Field(default_factory=list)
    background_needed: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing_dimensions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    follow_up_search_queries: list[str] = Field(default_factory=list)
    needs_more_research: bool = True


def _safe_text(value: Any, max_length: int = 1000) -> str:
    """Convert a value to bounded text without failing on malformed input."""

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()[:max_length]

    if isinstance(value, (int, float, bool)):
        return str(value)[:max_length]

    return ""


def normalize_string_list(value: Any) -> list[str]:
    """Normalize, bound, and deduplicate LLM-generated list values."""

    if value is None:
        return []

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    results = []
    seen = set()

    for item in value:
        if isinstance(item, str):
            cleaned = item.strip()

        elif isinstance(item, dict):
            cleaned = (
                item.get("description")
                or item.get("claim")
                or item.get("reason")
                or item.get("issue")
                or item.get("recommendation")
                or ""
            )
            cleaned = _safe_text(cleaned, MAX_LIST_ITEM_LENGTH)

        else:
            continue

        cleaned = cleaned[:MAX_LIST_ITEM_LENGTH].strip()

        if not cleaned:
            continue

        normalized_key = cleaned.casefold()

        if normalized_key in seen:
            continue

        seen.add(normalized_key)
        results.append(cleaned)

        if len(results) >= MAX_LIST_ITEMS:
            break

    return results


def normalize_query_list(value: Any) -> list[str]:
    queries = []
    seen = set()
    for query in normalize_string_list(value):
        normalized = " ".join(query.casefold().split())
        if normalized and normalized not in seen:
            queries.append(query[:240])
            seen.add(normalized)
        if len(queries) >= 2:
            break
    return queries


def _get_evidence_id(item: dict, index: int) -> str:
    evidence_id = _safe_text(
        item.get("evidence_id") or item.get("id"),
        50,
    )

    return evidence_id or f"E{index}"


def _get_source_type(item: dict) -> str:
    return _safe_text(
        item.get("source_type", "unknown"),
        80,
    ).lower().replace("-", "_").replace(" ", "_")


def _get_hostname(url: str) -> str:
    try:
        hostname = urlparse(url).hostname or ""
        return hostname.lower().removeprefix("www.")
    except (ValueError, TypeError):
        return ""


def _is_non_academic_source(item: dict) -> tuple[bool, str]:
    """
    Identify clearly recognizable non-academic source indicators.

    This is a metadata heuristic. It does not prove that a source
    is unreliable or that an academic source is trustworthy.
    """

    source_type = _get_source_type(item)
    hostname = _get_hostname(_safe_text(item.get("url"), 500))

    if source_type in NON_ACADEMIC_SOURCE_TYPES:
        return True, f"source type is '{source_type}'"

    if any(
        source_type.startswith(source + "_")
        for source in NON_ACADEMIC_SOURCE_TYPES
    ):
        return True, f"source type is '{source_type}'"

    if hostname in NON_ACADEMIC_DOMAINS:
        return True, f"host is {hostname}"

    return False, ""


def _is_retracted_source(item: dict) -> bool:
    """Detect explicit retraction-related wording in source metadata."""

    searchable_text = " ".join(
        [
            _safe_text(item.get("title"), 500),
            _safe_text(item.get("content"), MAX_CONTENT_LENGTH),
            _safe_text(item.get("venue"), 200),
        ]
    )

    return bool(RETRACTION_PATTERN.search(searchable_text))


def prepare_evidence(evidence: Any) -> list[dict]:
    """
    Prepare bounded evidence for the Critic Agent.

    Invalid items are skipped rather than crashing the research run.
    The function continues until it has collected the maximum number
    of valid items.
    """

    if not isinstance(evidence, list):
        return []

    prepared = []
    per_item_chars = min(
        MAX_CONTENT_LENGTH,
        max(320, 7500 // max(1, min(len(evidence), MAX_EVIDENCE_ITEMS))),
    )

    for index, item in enumerate(evidence, start=1):
        if not isinstance(item, dict):
            continue

        evidence_id = _get_evidence_id(item, index)
        prepared_item = build_agent_evidence_record(
            {**item, "evidence_id": evidence_id},
            index=index,
            max_content_chars=per_item_chars,
            id_key="evidence_id",
        )
        if prepared_item is None:
            continue
        prepared_item["source_type"] = _get_source_type(item) or prepared_item["source_type"]

        is_non_academic, reason = _is_non_academic_source(item)

        prepared_item["_critic_flags"] = {
            "non_academic_indicator": is_non_academic,
            "non_academic_reason": reason,
            "retraction_detected": _is_retracted_source(item),
        }

        prepared.append(prepared_item)

        if len(prepared) >= MAX_EVIDENCE_ITEMS:
            break

    return prepared


def _build_deterministic_weaknesses(
    evidence: list[dict],
) -> tuple[list[str], int, int]:
    """
    Generate safeguards for explicitly detectable source metadata.

    These observations supplement the LLM assessment. They do not
    replace semantic evaluation of evidence quality.
    """

    weaknesses = []
    non_academic_count = 0
    retracted_count = 0

    for item in evidence:
        evidence_id = item["evidence_id"]
        flags = item.get("_critic_flags", {})

        if flags.get("non_academic_indicator"):
            non_academic_count += 1
            reason = flags.get("non_academic_reason", "source metadata")

            weaknesses.append(
                f"{evidence_id} has a non-academic source indicator "
                f"({reason}); it should not be treated as primary "
                f"academic evidence without further evaluation."
            )

        if flags.get("retraction_detected"):
            retracted_count += 1

            weaknesses.append(
                f"{evidence_id} contains explicit retraction-related "
                f"wording in its supplied metadata or content. "
                f"Do not rely on it as supporting evidence until "
                f"its publication status is checked."
            )

    return weaknesses, non_academic_count, retracted_count


def normalize_critic_result(data: Any) -> dict:
    if not isinstance(data, dict):
        data = {}

    overall_assessment = data.get("overall_assessment")

    if (
        not isinstance(overall_assessment, str)
        or not overall_assessment.strip()
    ):
        overall_assessment = (
            "The available evidence requires further assessment."
        )

    evidence_strength = str(
        data.get("evidence_strength", "insufficient")
    ).strip().lower()

    if evidence_strength not in VALID_EVIDENCE_STRENGTHS:
        evidence_strength = "insufficient"

    evidence_coverage = normalize_string_list(data.get("evidence_coverage"))
    background_needed = normalize_string_list(data.get("background_needed"))
    weaknesses = normalize_string_list(data.get("weaknesses"))
    missing_dimensions = normalize_string_list(data.get("missing_dimensions"))
    missing_information = normalize_string_list(
        data.get("missing_information")
    )
    unsupported_claims = normalize_string_list(
        data.get("unsupported_claims")
    )
    recommendations = normalize_string_list(
        data.get("recommendations")
    )
    follow_up_search_queries = normalize_query_list(
        data.get("follow_up_search_queries")
    )

    needs_more_research = data.get("needs_more_research")

    if not isinstance(needs_more_research, bool):
        needs_more_research = (
            evidence_strength in {"weak", "insufficient"}
            or bool(missing_dimensions)
            or bool(missing_information)
            or bool(unsupported_claims)
            or bool(follow_up_search_queries)
        )

    # A strong rating should not coexist with major unresolved gaps.
    if (
        evidence_strength == "strong"
        and (
            weaknesses
            or missing_information
            or unsupported_claims
        )
    ):
        evidence_strength = "moderate"

    if evidence_strength in {"weak", "insufficient"}:
        needs_more_research = True

    if missing_dimensions or missing_information or unsupported_claims:
        needs_more_research = True

    return {
        "overall_assessment": overall_assessment.strip()[:1000],
        "evidence_strength": evidence_strength,
        "evidence_coverage": evidence_coverage,
        "background_needed": background_needed,
        "weaknesses": weaknesses,
        "missing_dimensions": missing_dimensions,
        "missing_information": missing_information,
        "unsupported_claims": unsupported_claims,
        "recommendations": recommendations,
        "follow_up_search_queries": follow_up_search_queries,
        "needs_more_research": needs_more_research,
    }


def _merge_deterministic_weaknesses(
    result: dict,
    deterministic_weaknesses: list[str],
    non_academic_count: int,
    retracted_count: int,
    evidence_count: int,
) -> dict:
    """Merge metadata safeguards into the normalized critic result."""

    combined = (
        deterministic_weaknesses
        + result.get("weaknesses", [])
    )

    result["weaknesses"] = normalize_string_list(combined)

    # Explicit retraction indicators require a conservative assessment.
    if retracted_count:
        result["evidence_strength"] = (
            "insufficient"
            if retracted_count == evidence_count
            else "weak"
        )
        result["needs_more_research"] = True

    # A majority of clearly non-academic sources cannot support
    # a strong overall evidence rating, but valid web results should still
    # be used unless a genuine research gap exists.
    elif (
        evidence_count > 0
        and non_academic_count > evidence_count / 2
        and result["evidence_strength"] == "strong"
    ):
        result["evidence_strength"] = "moderate"

    if evidence_count > 0 and not result.get("evidence_coverage"):
        summary_note = (
            f"Reviewed {evidence_count} retrieved source(s) "
            f"({max(0, evidence_count - non_academic_count)} primary/academic/web, "
            f"{non_academic_count} non-academic/commentary)."
        )
        assessment = _safe_text(result.get("overall_assessment"), 320)
        result["evidence_coverage"] = normalize_string_list(
            [summary_note, *([assessment] if assessment else [])]
        )

    return result


def _is_json_generation_error(exc: Exception) -> bool:
    error_text = str(exc).lower()

    return (
        "failed to generate json" in error_text
        or "json_validate_failed" in error_text
        or "failed_generation" in error_text
    )


def _extract_json_object(content: str) -> dict | None:
    """
    Parse a JSON object from model output.

    Handles ordinary JSON, fenced JSON, and text surrounding
    a JSON object. It does not attempt to repair arbitrary JSON.
    """

    if not isinstance(content, str) or not content.strip():
        return None

    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        content.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()

    # First try the complete response.
    try:
        data = json.loads(cleaned)

        if isinstance(data, dict):
            return data

    except json.JSONDecodeError:
        pass

    # Handle Markdown JSON fences.
    cleaned = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    try:
        data = json.loads(cleaned)

        if isinstance(data, dict):
            return data

    except json.JSONDecodeError:
        pass

    # Locate the first valid JSON object within surrounding text.
    decoder = json.JSONDecoder()

    for match in re.finditer(r"\{", cleaned):
        try:
            data, _ = decoder.raw_decode(cleaned[match.start():])

            if isinstance(data, dict):
                return data

        except json.JSONDecodeError:
            continue

    return None


def _build_fallback_result(evidence_count: int = 0) -> dict:
    coverage = (
        [
            f"Fallback evaluation noted {evidence_count} retrieved source(s) available for synthesis."
        ]
        if evidence_count > 0
        else []
    )
    return CriticResult(
        execution_status="fallback",
        overall_assessment=(
            "The Critic Agent could not produce a structured "
            "evaluation of the evidence."
        ),
        evidence_strength="insufficient",
        evidence_coverage=coverage,
        weaknesses=[
            "Automated criticism could not be generated for this run."
        ],
        recommendations=[
            "Review the original evidence and its source metadata directly."
        ],
        needs_more_research=True,
    ).model_dump()


def run_critic(
    query: str,
    domain: str,
    evidence: list[dict],
    research_plan: dict | None = None,
) -> dict:

    if not isinstance(evidence, list) or not evidence:
        return CriticResult(
            execution_status="insufficient",
            overall_assessment=(
                "No evidence was available to evaluate the research query."
            ),
            evidence_strength="insufficient",
            weaknesses=[
                "No supporting evidence was retrieved."
            ],
            missing_information=[
                "Relevant and reliable sources are required."
            ],
            recommendations=[
                "Collect relevant sources before drawing conclusions."
            ],
            needs_more_research=True,
        ).model_dump()

    compact_evidence = prepare_evidence(evidence)

    if not compact_evidence:
        return CriticResult(
            execution_status="insufficient",
            overall_assessment=(
                "The retrieved evidence could not be processed "
                "for critical evaluation."
            ),
            evidence_strength="insufficient",
            weaknesses=[
                "No valid evidence records were available for evaluation."
            ],
            recommendations=[
                "Check the evidence structure and retrieval output."
            ],
            needs_more_research=True,
        ).model_dump()

    deterministic_weaknesses, non_academic_count, retracted_count = (
        _build_deterministic_weaknesses(compact_evidence)
    )

    domain_requirements = {
        "scientific_research": (
            "Check research methodology, sample size, experimental design, "
            "reproducibility, and stated limitations."
        ),
        "scientific": (
            "Check research methodology, sample size, experimental design, "
            "reproducibility, and stated limitations."
        ),
        "healthcare": (
            "Check study design, sample size, population, comparator arms, "
            "funding sources, clinical endpoints, and whether findings "
            "are from peer-reviewed trials."
        ),
        "agriculture": (
            "Check crop type, geographical region, climate, soil conditions, "
            "growing season, and practical applicability."
        ),
        "government_policy": (
            "Check jurisdiction, policy authority, implementation status, "
            "effective dates, and affected population."
        ),
        "education": (
            "Check country, education level, learner population, teaching "
            "context, and whether findings apply to the stated setting."
        ),
        "law": (
            "Check jurisdiction, court authority, legal status, effective "
            "dates, and whether cited legal material is binding or persuasive."
        ),
        "technology": (
            "Check system version, technical specifications, implementation "
            "context, reproducibility, and security or performance limits."
        ),
        "automotive": (
            "Check vehicle model and year, operating conditions, safety "
            "requirements, test conditions, and regional standards."
        ),
    }

    normalized_domain = normalize_domain_name(_safe_text(domain, 100))

    domain_check = domain_requirements.get(
        normalized_domain,
        "Check the relevance, reliability, completeness, and limitations "
        "of the evidence for this domain.",
    )

    # Do not expose internal safeguard fields to the LLM.
    prompt_evidence = []

    for item in compact_evidence:
        prompt_evidence.append({
            key: value
            for key, value in item.items()
            if key != "_critic_flags"
        })

    source_summary = {
        "total_sources": len(compact_evidence),
        "sources_with_non_academic_indicators": non_academic_count,
        "sources_with_retraction_indicators": retracted_count,
    }
    research_plan = research_plan if isinstance(research_plan, dict) else {}
    plan_context = build_agent_quality_brief(
        research_plan.get("domains") or normalized_domain,
        research_plan.get("contextual_criteria"),
        research_plan,
        keys=(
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
        ),
    )

    prompt = f"""
You are the Critic Agent in a multi-agent research system.

Your task is to critically evaluate BOTH the collected source evidence
(web articles, academic papers, uploaded/RAG documents, and research memory)
AND what foundational background explanation is needed so the final report
combines verified/retrieved findings with clear conceptual explanations.

RESEARCH QUESTION:
{_safe_text(query, 2000)}

RESEARCH PLAN:
{json.dumps(plan_context, ensure_ascii=False)}

SHARED QUALITY FRAMEWORK:
Assess relevance, accuracy, source credibility and provenance, recency,
contextual correctness, completeness, consistency, uncertainty,
limitations, and verification status. Apply the domain-specific criteria
in the research plan.

DOMAIN:
{normalized_domain}

DOMAIN-SPECIFIC CHECK:
{domain_check}

SOURCE METADATA SUMMARY:
{json.dumps(source_summary, ensure_ascii=False)}

EVIDENCE:
{json.dumps(prompt_evidence, ensure_ascii=False)}

Evaluate the evidence using these rules:

1. Check how the full evidence pool (web results, academic papers, RAG, and memory)
   addresses the research question and each dimension in the research plan.
2. Populate "evidence_coverage" with the main useful findings established across
   the supplied web, academic, and document sources (referencing evidence IDs).
3. Populate "background_needed" with foundational concepts, definitions, or
   mechanisms that general background knowledge should clarify in the report
   to connect the findings logically—separate from empirical gaps needing search.
4. Identify dimensions that are missing or only weakly covered; do not infer a
   gap solely because a useful web source is non-academic.
5. Identify weak, incomplete, outdated, or potentially biased sources.
6. Identify claims that are not adequately supported by the supplied evidence.
7. Do not invent facts, statistics, or unsupported weaknesses.
8. Do not treat missing information as proof that a claim is false.
9. Distinguish source limitations from actual contradictions.
10. Request no more than two targeted follow-up searches, and only when a
    material empirical gap would change the answer. Queries must add a missing
    dimension or scope detail, be relevant to the research question, and not
    repeat the existing search plan. Otherwise return an empty query list.
11. Give practical recommendations for improving the research.
12. For laws, bills, regulations, and government policies, check that each
    status label (proposed, introduced, passed, enacted, notified, effective,
    implemented, or unclear) is directly supported by evidence. Do not equate
    an announcement, passage, notification, effective date, and actual
    implementation; flag unsupported or conflicting status claims.

CRITICAL ACADEMIC CHECKS:

1. SOURCE CREDIBILITY:
   Examine source_type, title, URL, and venue.
   Clearly distinguish academic papers from blogs, videos, news,
   vendor marketing pages, and opinion articles.
   A source being non-academic does not automatically make its
   information false or unusable—preserve its useful facts while noting
   credibility context accurately. Do not claim peer review unless metadata supports it.

2. RETRACTION DETECTION:
   Examine titles and content for explicit terms such as
   "Retraction", "Retracted", "Withdrawn", and
   "Expression of Concern".
   If detected, flag the relevant evidence ID.
   Do not use an explicitly retracted source as ordinary supporting
   evidence without checking its publication status.

3. MEASURABILITY:
   Identify important claims that lack quantitative data,
   metrics, datasets, or measurable outcomes when those would
   be necessary to assess the claim.

4. PEER-REVIEW BALANCE:
   If most sources are non-academic, evidence_strength must
   NOT be "strong".

GROUNDING RULES:

- Every criticism, coverage point, and recommendation must be grounded
  in the supplied evidence or a clearly identified gap.
- Never invent factual claims, statistics, or citations outside the supplied evidence.
- Reference evidence IDs where possible.
- Do not assume that a source is peer-reviewed based only on
  its title or professional appearance.
- Do not treat a preprint as a peer-reviewed publication.
- Keep each list item under 60 words.
- Keep overall_assessment under 80 words.
- Avoid repeating the same criticism in multiple categories.
- Keep missing_dimensions to plan dimensions that are not adequately covered.
- Never broaden the requested population, geography, time period, or context.

Choose evidence_strength using these definitions:

- strong: Relevant, credible, sufficiently detailed evidence with
  no major identified weaknesses.
- moderate: Useful evidence exists, but some limitations remain.
- weak: Evidence is limited, indirect, or has significant weaknesses.
- insufficient: There is not enough usable evidence to assess
  the question.

Set needs_more_research to true when important empirical gaps,
missing dimensions, or unsupported claims remain that require search.

Return ONLY valid JSON with exactly these fields:

{{
  "overall_assessment": "Short assessment",
  "evidence_strength": "strong | moderate | weak | insufficient",
  "evidence_coverage": [],
  "background_needed": [],
  "weaknesses": [],
  "missing_dimensions": [],
  "missing_information": [],
  "unsupported_claims": [],
  "recommendations": [],
  "follow_up_search_queries": [],
  "needs_more_research": true
}}
"""

    for attempt in range(2):
        request = {
            "role": "critic",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a conservative evidence critic. "
                        "Ground every criticism in the supplied evidence. "
                        "Return exactly one valid JSON object."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0,
            "max_tokens": CRITIC_MAX_TOKENS,
        }

        # First attempt uses JSON mode.
        # Second attempt uses ordinary completion mode as a fallback.
        if attempt == 0:
            request["response_format"] = {"type": "json_object"}

        try:
            response = create_chat_completion(**request)

            if not response or not response.choices:
                logger.warning(
                    "Critic attempt %s returned no choices.",
                    attempt + 1,
                )
                continue

            content = response.choices[0].message.content

            if not isinstance(content, str) or not content.strip():
                logger.warning(
                    "Critic returned empty content "
                    "(attempt %s of 2).",
                    attempt + 1,
                )
                continue

            data = _extract_json_object(content)

            if data is None:
                logger.warning(
                    "Critic JSON parsing failed "
                    "(attempt %s of 2).",
                    attempt + 1,
                )
                continue

            normalized_data = normalize_critic_result(data)

            result = CriticResult.model_validate(normalized_data)
            result_data = result.model_dump()

            result_data = _merge_deterministic_weaknesses(
                result=result_data,
                deterministic_weaknesses=deterministic_weaknesses,
                non_academic_count=non_academic_count,
                retracted_count=retracted_count,
                evidence_count=len(compact_evidence),
            )
            exec_meta = extract_execution_metadata(response)
            if exec_meta:
                result_data["execution_metadata"] = exec_meta

            return result_data

        except BadRequestError as exc:
            if not _is_json_generation_error(exc):
                logger.exception(
                    "Critic API request failed."
                )
                return _build_fallback_result(len(compact_evidence))

            logger.warning(
                "Critic JSON mode or generation failed "
                "(attempt %s of 2): %s",
                attempt + 1,
                exc,
            )

        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning(
                "Critic attempt %s produced invalid output: %s",
                attempt + 1,
                exc,
            )

        except Exception:
            logger.exception(
                "Unexpected Critic Agent failure on attempt %s.",
                attempt + 1,
            )

    logger.error(
        "Critic Agent failed after both attempts. "
        "Returning deterministic fallback."
    )

    return _build_fallback_result(len(compact_evidence))
