import json
import logging
from typing import Any, Literal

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

TREND_MAX_TOKENS = 1800
MAX_EVIDENCE_ITEMS = 25
MAX_CONTENT_LENGTH = 1100
MAX_TRENDS = 10


class TrendResult(BaseModel):
    execution_status: Literal["completed", "fallback", "insufficient"] = "completed"
    trends: list[dict] = Field(default_factory=list)
    emerging_patterns: list[str] = Field(default_factory=list)
    future_directions: list[str] = Field(default_factory=list)
    research_gaps: list[str] = Field(default_factory=list)
    overall_assessment: str = (
        "Trend analysis could not be completed."
    )


DOMAIN_POLICIES = {
    "scientific_research": (
        "Identify emerging scientific directions, new techniques, "
        "paradigm shifts, and cross-disciplinary influences."
    ),
    "healthcare": (
        "Identify emerging therapies, new drug classes, novel "
        "diagnostic tools, precision-medicine advances, and shifts "
        "in clinical practice guidelines. Distinguish peer-reviewed "
        "trial results from press releases."
    ),
    "agriculture": (
        "Identify new crop technologies, precision-farming tools, "
        "sustainable practices, climate-adaptive varieties, and "
        "regional applicability."
    ),
    "government_policy": (
        "Identify emerging policy directions, new regulatory "
        "frameworks, pilot programs, and shifts in public priorities."
    ),
    "education": (
        "Identify emerging educational technologies, new teaching "
        "methods, shifts in curriculum design, and learner population "
        "changes."
    ),
    "law": (
        "Identify emerging legal doctrines, new legislative trends, "
        "recent landmark decisions, and shifts in judicial reasoning."
    ),
    "technology": (
        "Identify new technical capabilities, software and hardware "
        "releases, implementation patterns, and reproducible performance "
        "changes. Separate measured results from vendor claims."
    ),
    "automotive": (
        "Identify vehicle engineering advances, safety developments, "
        "battery and powertrain changes, and model-year or regional "
        "differences supported by the evidence."
    ),
}


def prepare_evidence(evidence: list[dict]) -> list[dict]:
    prepared = []

    for index, item in enumerate(evidence[:MAX_EVIDENCE_ITEMS], start=1):
        record = build_agent_evidence_record(
            item,
            index=index,
            max_content_chars=MAX_CONTENT_LENGTH,
            id_key="evidence_id",
        )
        if record is not None:
            prepared.append(record)

    return prepared


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    results = []

    for item in value:
        if isinstance(item, str):
            cleaned = item.strip()

        elif isinstance(item, dict):
            cleaned = (
                item.get("description")
                or item.get("pattern")
                or item.get("direction")
                or item.get("gap")
                or item.get("trend")
                or ""
            )
            cleaned = str(cleaned).strip()

        else:
            continue

        if cleaned:
            results.append(cleaned[:500])

    return results


def normalize_evidence_ids(
    values,
    valid_ids: set[str],
) -> list[str]:
    if not isinstance(values, list):
        return []

    normalized = []

    for value in values:
        evidence_id = str(value).strip()

        if evidence_id in valid_ids and evidence_id not in normalized:
            normalized.append(evidence_id)

    return normalized


def normalize_trends(
    items,
    valid_ids: set[str],
) -> list[dict]:
    if not isinstance(items, list):
        return []

    normalized = []

    for item in items[:MAX_TRENDS]:
        if not isinstance(item, dict):
            continue

        name = (
            item.get("trend_name")
            or item.get("name")
            or item.get("title")
            or item.get("trend")
        )

        if not isinstance(name, str) or not name.strip():
            continue

        description = item.get("description", "")

        if not isinstance(description, str):
            description = str(description)

        evidence_ids = normalize_evidence_ids(
            item.get("supporting_evidence_ids")
            or item.get("evidence_ids")
            or [],
            valid_ids,
        )

        development_kind = str(
            item.get("development_kind") or item.get("status") or ""
        ).strip().lower()
        if development_kind not in {
            "historical", "established", "emerging", "prediction", "announced",
        }:
            development_kind = None

        entry = {
            "trend_name": name.strip()[:200],
            "description": description.strip()[:500],
            "supporting_evidence_ids": evidence_ids,
        }
        if development_kind:
            entry["development_kind"] = development_kind
        normalized.append(entry)

    return normalized


def _is_json_generation_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "failed to generate json" in text
        or "json_validate_failed" in text
        or "failed_generation" in text
    )


def _build_fallback(
    evidence: list[dict],
    domain: str,
) -> dict:
    """
    Deterministic trend output: list the collected sources as
    identified topics, never invent a trend.
    """
    trends = []

    for item in evidence[:MAX_TRENDS]:
        if not isinstance(item, dict):
            continue

        evidence_id = str(
            item.get("id") or item.get("evidence_id") or ""
        )
        title = str(item.get("title") or "Identified topic")

        trends.append({
            "trend_name": title[:200],
            "description": (
                "Extracted directly from collected evidence."
            ),
            "supporting_evidence_ids": [evidence_id]
            if evidence_id else [],
        })

    return TrendResult(
        execution_status="fallback",
        trends=trends,
        emerging_patterns=[
            "Automated trend extraction could not be completed. "
            "Topics below are derived directly from the evidence."
        ],
        future_directions=[],
        research_gaps=[
            "Review each source manually for gaps relevant to "
            "the research question."
        ],
        overall_assessment=(
            "Trend analysis fallback used — no trends were invented."
        ),
    ).model_dump()


def run_trend_analysis(
    query: str,
    domain: str,
    evidence: list[dict],
    research_plan: dict | None = None,
) -> dict:
    domain = normalize_domain_name(domain)

    if not evidence:
        return TrendResult(
            execution_status="insufficient",
            overall_assessment=(
                "No evidence was available for trend analysis."
            ),
        ).model_dump()

    compact_evidence = prepare_evidence(evidence)

    valid_ids = {
        str(item.get("evidence_id"))
        for item in compact_evidence
        if item.get("evidence_id")
    }

    domain_policy = DOMAIN_POLICIES.get(
        domain,
        "Identify meaningful patterns, emerging directions, and "
        "research gaps based only on the supplied evidence.",
    )
    research_plan = research_plan if isinstance(research_plan, dict) else {}
    plan_context = build_agent_quality_brief(
        research_plan.get("domains") or domain,
        research_plan.get("contextual_criteria"),
        research_plan,
        keys=(
            "intent",
            "research_dimensions",
            "scope_constraints",
            "query_interpretation",
            "material_ambiguities",
            "missing_context",
            "assumptions",
            "expected_answer_type",
            "needs_latest",
            "subject_terms",
        ),
    )
    historical_instruction = (
        "For this historical-review request, trace evidence-supported phases "
        "from the earliest relevant development through major transitions to "
        "the present. Use dates only when supplied by evidence, distinguish "
        "historical milestones from current directions, and do not invent "
        "missing stages."
        if str(research_plan.get("intent") or "").lower() == "historical_review"
        else ""
    )

    prompt = f"""
You are the Trend Agent in a multi-agent research system.

RESEARCH QUESTION:
{query}

RESEARCH PLAN AND QUALITY CONTEXT:
{json.dumps(plan_context, ensure_ascii=False)}

DOMAIN:
{domain}

DOMAIN-SPECIFIC FOCUS:
{domain_policy}

HISTORICAL SCOPE:
{historical_instruction or "No explicit historical-to-current chronology was requested."}

EVIDENCE:
{json.dumps(compact_evidence, ensure_ascii=False)}

YOUR TASKS:

1. Identify historical, established, and emerging trends, patterns, or directions across the supplied evidence.
2. Clearly distinguish established developments and historical milestones from predictions, forecasts, and announced-but-unimplemented plans (using "development_kind": "historical | established | emerging | prediction | announced").
3. Identify future research or application directions.
4. Identify gaps, limitations, or missing developments.
5. Ground every trend in specific evidence IDs.

GROUNDING RULES:
- Respect the research dimensions, time period, and contextual criteria in
  the plan. Audience does not change trend or evidence standards.
- Every trend must include at least one evidence_id from the supplied
  evidence (e.g. E1, E2, M1) in its supporting_evidence_ids list.
- Do not invent trends, statistics, or developments not supported by
  the supplied evidence.
- Keep each trend description under 40 words.
- Keep each pattern, direction, and gap item under 50 words.
- Keep overall_assessment under 80 words.
- Limit trends to at most 8 entries.
- Limit each list field to at most 4 entries.

Return ONLY valid JSON with exactly these fields:

{{
  "trends": [
    {{
      "trend_name": "Name of the trend",
      "description": "What the trend is",
      "development_kind": "established | emerging | historical | prediction | announced",
      "supporting_evidence_ids": ["E1"]
    }}
  ],
  "emerging_patterns": [],
  "future_directions": [],
  "research_gaps": [],
  "overall_assessment": "Short summary"
}}

Use only evidence IDs that appear in the supplied evidence.
"""

    for attempt in range(2):
        request = {
            "role": "trend",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an evidence-grounded trend analyst. "
                        "Never invent trends. Return one valid JSON "
                        "object only."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0,
            "max_tokens": TREND_MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }

        try:
            response = create_chat_completion(**request)

            if not response.choices:
                logger.warning(
                    "Trend attempt %s returned no choices.",
                    attempt + 1,
                )
                continue

            content = response.choices[0].message.content

            if not content or not content.strip():
                logger.warning(
                    "Trend returned empty content (attempt %s of 2).",
                    attempt + 1,
                )
                continue

            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                logger.warning(
                    "Trend JSON parse failed (attempt %s of 2).",
                    attempt + 1,
                )
                continue

            if not isinstance(data, dict):
                logger.warning(
                    "Trend response must be a JSON object "
                    "(attempt %s of 2).",
                    attempt + 1,
                )
                continue

            trends = normalize_trends(
                data.get("trends"),
                valid_ids,
            )

            emerging_patterns = normalize_string_list(
                data.get("emerging_patterns")
            )[:4]

            future_directions = normalize_string_list(
                data.get("future_directions")
            )[:4]

            research_gaps = normalize_string_list(
                data.get("research_gaps")
            )[:4]

            overall_assessment = data.get("overall_assessment")

            if (
                not isinstance(overall_assessment, str)
                or not overall_assessment.strip()
            ):
                overall_assessment = (
                    "Trend analysis completed but no summary "
                    "was produced."
                )

            result = TrendResult(
                trends=trends,
                emerging_patterns=emerging_patterns,
                future_directions=future_directions,
                research_gaps=research_gaps,
                overall_assessment=overall_assessment.strip(),
            )

            result_data = result.model_dump()
            exec_meta = extract_execution_metadata(response)
            if exec_meta:
                result_data["execution_metadata"] = exec_meta
            return result_data

        except BadRequestError as exc:
            if not _is_json_generation_error(exc):
                raise

            logger.warning(
                "Trend JSON mode failed (attempt %s of 2): %s",
                attempt + 1,
                exc,
            )

            if attempt == 0:
                request.pop("response_format", None)

        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning(
                "Trend attempt %s failed: %s",
                attempt + 1,
                exc,
            )

    # Deterministic fallback: never crash, never invent.
    return _build_fallback(evidence, domain)