
import json
import logging
import re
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

JUDGE_MAX_TOKENS = 1800
MAX_EVIDENCE_ITEMS = 25
MAX_CONTENT_LENGTH = 1100

PREDATORY_DOI_PREFIXES = [
    "10.54254",
]

PREDATORY_VENUES = [
    "ewa publishing",
    "applied and computational engineering",
]

VALID_CONFIDENCE = {
    "high",
    "moderate",
    "low",
    "insufficient",
}

EVIDENCE_ID_PATTERN = re.compile(r"^[EM]\d+$", re.IGNORECASE)


class JudgeResult(BaseModel):
    execution_status: Literal["completed", "fallback", "insufficient"] = "completed"
    conflict_decisions: list[dict] = Field(default_factory=list)
    preferred_evidence: list[str] = Field(default_factory=list)
    unresolved_conflicts: list[str] = Field(default_factory=list)
    reasoning: str = (
        "The available evidence does not support a definitive conflict decision."
    )
    confidence: str = "insufficient"
    accepted_evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs approved for use in the final report",
    )
    rejected_evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs that must NOT be used in the final report",
    )
    rejected_reasons: dict[str, str] = Field(
        default_factory=dict,
        description="Map of rejected evidence ID to human-readable reason",
    )


DOMAIN_POLICIES = {
    "scientific_research": """
Evaluate methodology, sample size, experimental design, reproducibility,
peer-review status, research limitations, and strength of measured results.
Do not prefer a study simply because it is newer or has more citations.
""",
    "healthcare": """
Evaluate study design, sample size, population, peer-review status,
clinical endpoints, comparator arms, funding sources, and applicability.
Prefer higher-evidence designs and independent replication.
""",
    "agriculture": """
Consider crop type, geographical region, climate, soil conditions,
growing season, experimental conditions, and practical applicability.
Do not generalize a result from one region or crop to every setting.
""",
    "government_policy": """
Consider issuing authority, jurisdiction, official policy documents,
implementation status, effective dates, amendments, and affected population.
Distinguish proposed policies from implemented policies.
""",
    "education": """
Consider country, education system, learner population, education level,
research methodology, and learning context. Do not generalize findings
from one educational setting to every setting.
""",
    "law": """
Consider jurisdiction, court hierarchy, binding legal authority,
precedential value, effective dates, amendments, and current legal status.
Distinguish binding decisions from persuasive opinions and secondary
legal commentary.
""",
    "technology": """
Compare the correct system versions and technical specifications. Distinguish
reproducible benchmarks from vendor claims, account for implementation
context, and consider security, performance, and documented limitations.
""",
    "automotive": """
Compare like-for-like vehicle models, model years, test conditions, and
regional safety requirements. Distinguish controlled test results from
manufacturer claims and assess real operating limitations.
""",
}


def compact_value(value: Any) -> Any:
    if isinstance(value, str):
        return value[:900]

    if isinstance(value, dict):
        return {
            str(key): compact_value(item)
            for key, item in list(value.items())[:12]
        }

    if isinstance(value, list):
        return [compact_value(item) for item in value[:8]]

    return value


def prepare_evidence(evidence: list[dict]) -> list[dict]:
    prepared = []

    if not isinstance(evidence, list):
        return prepared

    for item in evidence:
        if len(prepared) >= MAX_EVIDENCE_ITEMS:
            break

        if not isinstance(item, dict):
            continue

        eid = str(
            item.get("id")
            or item.get("evidence_id")
            or ""
        ).strip().upper()

        if not eid:
            continue

        record = build_agent_evidence_record(
            {**item, "evidence_id": eid},
            index=len(prepared) + 1,
            max_content_chars=MAX_CONTENT_LENGTH,
            id_key="id",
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

    result = []

    for item in value:
        if isinstance(item, str):
            cleaned = item.strip()

        elif isinstance(item, dict):
            cleaned = (
                item.get("description")
                or item.get("reason")
                or item.get("claim")
                or ""
            )
            cleaned = str(cleaned).strip()

        else:
            continue

        if cleaned:
            result.append(cleaned[:500])

    return result


def normalize_evidence_id_list(
    value: Any,
    valid_ids: set[str],
) -> list[str]:
    """
    Normalize E/M evidence references.

    Bare numeric references are accepted as E IDs for compatibility
    with model outputs, but only when that exact E ID exists.
    """
    raw = normalize_string_list(value)
    seen = set()
    result = []

    for raw_id in raw:
        eid = raw_id.strip().upper()

        if eid.isdigit():
            eid = f"E{int(eid)}"

        if not EVIDENCE_ID_PATTERN.fullmatch(eid):
            continue

        if eid in valid_ids and eid not in seen:
            seen.add(eid)
            result.append(eid)

    return result


def _is_predatory(item: dict) -> bool:
    url = str(item.get("url") or "").lower()
    doi = str(item.get("doi") or "").lower()
    venue = str(item.get("venue") or "").lower()

    haystack = url + " " + doi

    if any(prefix in haystack for prefix in PREDATORY_DOI_PREFIXES):
        return True

    if any(name in venue for name in PREDATORY_VENUES):
        return True

    return False


def _is_retracted(item: dict) -> tuple[bool, str]:
    status = (
        item.get("retraction_status")
        or item.get("status")
    )

    if status:
        normalized_status = str(status).strip().casefold()

        if normalized_status in {"retracted", "withdrawn"}:
            return True, f"retraction_status={status}"

    title = str(item.get("title") or "").casefold()

    if (
        "retract" in title
        or "withdrawn" in title
        or "expression of concern" in title
    ):
        return True, "retracted/withdrawn source title"

    return False, ""


def deterministic_screen(
    evidence: list[dict],
    valid_evidence_ids: set[str],
) -> tuple[list[str], list[str], dict[str, str]]:
    """
    Reject sources with deterministic quality problems.

    All other sources remain eligible for consideration. This function
    does not claim that every accepted source is verified or relevant.
    """
    rejected = []
    reasons = {}

    for item in evidence:
        if not isinstance(item, dict):
            continue

        eid = str(
            item.get("id")
            or item.get("evidence_id")
            or ""
        ).strip().upper()

        if not eid or eid not in valid_evidence_ids:
            continue

        is_retracted, retraction_reason = _is_retracted(item)

        if is_retracted:
            rejected.append(eid)
            reasons[eid] = retraction_reason
            continue

        if _is_predatory(item):
            rejected.append(eid)
            reasons[eid] = (
                "predatory publisher (configured source-quality blocklist)"
            )

    rejected = sorted(set(rejected))
    accepted = sorted(valid_evidence_ids - set(rejected))

    return accepted, rejected, reasons


def normalize_conflict_decisions(
    value: Any,
    valid_evidence_ids: set[str],
) -> list[dict]:
    if not isinstance(value, list):
        return []

    normalized = []

    for item in value[:6]:
        if not isinstance(item, dict):
            continue

        claim = str(item.get("claim", "")).strip()
        decision = str(item.get("decision", "")).strip()
        explanation = str(
            item.get("explanation", item.get("reasoning", ""))
        ).strip()

        if not claim:
            continue

        supporting_ids = normalize_evidence_id_list(
            item.get("supporting_evidence")
            or item.get("supporting_evidence_ids"),
            valid_evidence_ids,
        )

        contradicting_ids = normalize_evidence_id_list(
            item.get("contradicting_evidence")
            or item.get("contradicting_evidence_ids"),
            valid_evidence_ids,
        )

        normalized.append({
            "claim": claim[:700],
            "decision": decision[:300] or "Unresolved",
            "supporting_evidence": supporting_ids,
            "contradicting_evidence": contradicting_ids,
            "explanation": explanation[:900],
        })

    return normalized


def normalize_judge_result(
    data: dict,
    valid_evidence_ids: set[str],
) -> dict:
    if not isinstance(data, dict):
        data = {}

    conflict_decisions = normalize_conflict_decisions(
        data.get("conflict_decisions"),
        valid_evidence_ids,
    )

    preferred_evidence = normalize_evidence_id_list(
        data.get("preferred_evidence"),
        valid_evidence_ids,
    )

    unresolved_conflicts = normalize_string_list(
        data.get("unresolved_conflicts")
    )

    reasoning = data.get("reasoning")

    if not isinstance(reasoning, str) or not reasoning.strip():
        reasoning = (
            "The available evidence does not support a definitive decision."
        )

    confidence = str(
        data.get("confidence", "insufficient")
    ).strip().lower()

    if confidence not in VALID_CONFIDENCE:
        confidence = "insufficient"

    accepted_evidence = normalize_evidence_id_list(
        data.get("accepted_evidence_ids"),
        valid_evidence_ids,
    )

    rejected_evidence = normalize_evidence_id_list(
        data.get("rejected_evidence_ids"),
        valid_evidence_ids,
    )

    return {
        "conflict_decisions": conflict_decisions,
        "preferred_evidence": preferred_evidence,
        "unresolved_conflicts": unresolved_conflicts,
        "reasoning": reasoning.strip()[:1500],
        "confidence": confidence,
        "accepted_evidence_ids": accepted_evidence,
        "rejected_evidence_ids": rejected_evidence,
    }


def _is_json_generation_error(exc: Exception) -> bool:
    text = str(exc).lower()

    return (
        "failed to generate json" in text
        or "json_validate_failed" in text
        or "failed_generation" in text
    )


def _build_fallback(
    verification_results: dict,
    evidence: list[dict],
    valid_evidence_ids: set[str],
) -> dict:
    base_accepted, base_rejected, base_reasons = deterministic_screen(
        evidence,
        valid_evidence_ids,
    )

    contradicted = verification_results.get("contradicted_claims", [])

    if not isinstance(contradicted, list):
        contradicted = []

    unresolved = []

    for item in contradicted[:6]:
        if not isinstance(item, dict):
            continue

        claim = item.get("claim")

        if not isinstance(claim, str) or not claim.strip():
            continue

        supporting = normalize_evidence_id_list(
            item.get("supporting_evidence_ids"),
            valid_evidence_ids,
        )

        contradicting = normalize_evidence_id_list(
            item.get("contradicting_evidence_ids"),
            valid_evidence_ids,
        )

        unresolved.append(
            f"Claim '{claim[:120]}' has supporting evidence "
            f"({', '.join(supporting) or 'none'}) and contradicting "
            f"evidence ({', '.join(contradicting) or 'none'}); "
            "automated judge could not resolve it."
        )

    return JudgeResult(
        execution_status="fallback",
        reasoning=(
            "Automated judge fallback preserved conflicts identified "
            "by the Fact Verification Agent without forcing a resolution. "
            "Deterministically rejected sources were excluded."
        ),
        confidence="insufficient",
        unresolved_conflicts=unresolved or [
            "Automated judge fallback produced no conflict descriptions."
        ],
        accepted_evidence_ids=base_accepted,
        rejected_evidence_ids=base_rejected,
        rejected_reasons=base_reasons,
    ).model_dump()


def run_judge(
    query: str,
    domain: str,
    verification_results: dict,
    evidence: list[dict],
    research_plan: dict | None = None,
) -> dict:
    domain = normalize_domain_name(domain)
    if not isinstance(evidence, list) or not evidence:
        return JudgeResult(
            execution_status="insufficient",
            reasoning=(
                "No evidence was available for comparing conflicting claims."
            ),
            confidence="insufficient",
            unresolved_conflicts=[
                "Conflicts cannot be evaluated without supporting evidence."
            ],
        ).model_dump()

    if not isinstance(verification_results, dict):
        verification_results = {}

    valid_evidence_ids = {
        str(
            item.get("id")
            or item.get("evidence_id")
            or ""
        ).strip().upper()
        for item in evidence
        if isinstance(item, dict)
        and (
            item.get("id") is not None
            or item.get("evidence_id") is not None
        )
    }

    valid_evidence_ids.discard("")

    if not valid_evidence_ids:
        return JudgeResult(
            execution_status="insufficient",
            reasoning="Evidence was supplied without usable evidence IDs.",
            confidence="insufficient",
            unresolved_conflicts=[
                "Evidence could not be evaluated because its IDs were missing."
            ],
        ).model_dump()

    base_accepted, base_rejected, base_reasons = deterministic_screen(
        evidence,
        valid_evidence_ids,
    )

    requires_judge = verification_results.get("requires_judge", False)

    contradicted_claims = verification_results.get(
        "contradicted_claims",
        [],
    )

    if not isinstance(contradicted_claims, list):
        contradicted_claims = []

    # No conflicts: skip the LLM but still enforce deterministic screening.
    if not requires_judge and not contradicted_claims:
        return JudgeResult(
            reasoning=(
                "No meaningful evidence conflict requiring a Judge decision "
                "was identified. Deterministic source screening was applied; "
                "all remaining sources are eligible for the report."
            ),
            confidence="moderate",
            accepted_evidence_ids=base_accepted,
            rejected_evidence_ids=base_rejected,
            rejected_reasons=base_reasons,
        ).model_dump()

    verification_summary = compact_value(verification_results)
    compact_evidence = prepare_evidence(evidence)

    domain_policy = DOMAIN_POLICIES.get(
        domain,
        """
Evaluate source reliability, relevance, methodology, authority,
recency where relevant, and the context of each claim.
""",
    )
    research_plan = research_plan if isinstance(research_plan, dict) else {}
    plan_context = build_agent_quality_brief(
        research_plan.get("domains") or domain,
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
            "subject_terms",
        ),
    )

    prompt = f"""
You are the Judge Agent in a multi-agent research system.

Your task is to evaluate meaningful conflicts identified by the
Fact Verification Agent and determine which sources must be excluded.

RESEARCH QUESTION:
{query}

RESEARCH PLAN:
{json.dumps(plan_context, ensure_ascii=False)}

SHARED QUALITY FRAMEWORK:
Assess relevance, source credibility and provenance, accuracy, consistency,
contextual correctness, uncertainty, limitations, and verification status.
Apply the plan's domain criteria to the conflicting claim.

DOMAIN:
{domain}

DOMAIN-SPECIFIC EVALUATION POLICY:
{domain_policy}

FACT VERIFICATION RESULTS:
{json.dumps(verification_summary, ensure_ascii=False)}

AVAILABLE EVIDENCE:
{json.dumps(compact_evidence, ensure_ascii=False)}

JUDGING RULES:

1. Evaluate the actual evidence supporting each conflicting claim.
2. Consider source authority, methodology, relevance, reliability,
   completeness, and context.
3. Do not automatically prefer newer sources.
4. Do not automatically prefer the claim supported by more sources.
5. Do not assume that a source is reliable merely because it is
   well-known or professionally presented.
6. In law, distinguish binding legal authority from persuasive
   opinions and secondary commentary.
7. In science and medicine, consider methodology and quality of results.
8. In agriculture, consider regional and crop-specific conditions.
9. In government policy, consider issuing authority and implementation.
   Do not treat proposals, passage, enactment, notification, effective dates,
   and actual rollout as interchangeable. Prefer the status established by
   primary evidence; leave it unclear when sources do not resolve it.
10. In education, consider population and learning context.
11. Never invent evidence IDs or facts.
12. Preserve the source's population, geography, time period, and
    circumstances. Do not generalize a finding beyond its scope.
13. Distinguish genuine contradiction from scope disagreement (for example,
    different study populations, regions, or years). When findings differ due to
    context rather than error, explain the contextual difference and keep both sources.
14. If evidence is insufficient to resolve a conflict, preserve it
    as unresolved instead of guessing.
15. Only select preferred evidence when there is a clear,
    evidence-based reason. Do not discard useful unverified information
    when it adds relevant context without contradicting higher-quality sources.

EVIDENCE ID RULE:
- Use exact IDs from AVAILABLE EVIDENCE.
- Use E1, E2, M1, etc.
- Never invent IDs or use bare numbers.

EVIDENCE EXCLUSION RULES:
- Return rejected_evidence_ids containing sources that must not be
  used because they are irrelevant, unreliable, retracted, predatory,
  or inappropriate for the domain.
- Do not reject a source merely because it was not selected as
  preferred evidence.
- Do not reject a source solely because it is not cited by a
  particular verified claim.
- Sources not explicitly rejected remain eligible for the final report.
- The deterministic screening layer will also enforce its own
  source-quality exclusions.

ACCEPTED EVIDENCE RULE:
- accepted_evidence_ids may list sources you explicitly approve.
- However, the system will retain all valid sources that are not
  rejected by either the LLM or deterministic screening.
- Do not use accepted_evidence_ids as a shortlist of preferred sources.

GROUNDING RULES:
- Conflict decisions must cite evidence IDs in supporting_evidence
  and contradicting_evidence.
- Do not invent support or contradiction.
- Keep each explanation under 50 words.
- Keep overall reasoning under 150 words.
- Limit conflict_decisions to 6 entries.
- Limit unresolved_conflicts to 6 entries.

Return ONLY valid JSON with exactly these fields:

{{
  "conflict_decisions": [
    {{
      "claim": "The disputed claim",
      "decision": "Which position is better supported, or Unresolved",
      "supporting_evidence": ["E1"],
      "contradicting_evidence": ["E2"],
      "explanation": "Why this decision was reached"
    }}
  ],
  "preferred_evidence": ["E1"],
  "unresolved_conflicts": [],
  "reasoning": "Overall explanation of the evaluation",
  "confidence": "high | moderate | low | insufficient",
  "accepted_evidence_ids": ["E1", "E3"],
  "rejected_evidence_ids": ["E2"]
}}

If no conflict can be resolved, use an empty preferred_evidence list.
"""

    for attempt in range(2):
        request = {
            "role": "judge",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an evidence judge. Preserve uncertainty. "
                        "Return one valid JSON object only."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0,
            "max_tokens": JUDGE_MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }

        try:
            response = create_chat_completion(**request)

            if not response.choices:
                logger.warning(
                    "Judge attempt %s returned no choices.",
                    attempt + 1,
                )
                continue

            content = response.choices[0].message.content

            if not isinstance(content, str) or not content.strip():
                logger.warning(
                    "Judge returned empty content on attempt %s.",
                    attempt + 1,
                )
                continue

            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                logger.warning(
                    "Judge JSON parse failed on attempt %s.",
                    attempt + 1,
                )
                continue

            normalized_data = normalize_judge_result(
                data,
                valid_evidence_ids,
            )

            # Rejection takes precedence.
            #
            # The accepted list is not treated as an exclusive shortlist.
            # All valid evidence not explicitly rejected remains eligible.
            llm_rejected = set(
                normalized_data["rejected_evidence_ids"]
            )

            rejected = sorted(
                llm_rejected | set(base_rejected)
            )

            reasons = dict(base_reasons)

            for eid in llm_rejected:
                reasons.setdefault(
                    eid,
                    "rejected by Judge Agent",
                )

            accepted = sorted(
                valid_evidence_ids - set(rejected)
            )

            normalized_data["accepted_evidence_ids"] = accepted
            normalized_data["rejected_evidence_ids"] = rejected
            normalized_data["rejected_reasons"] = reasons

            result = JudgeResult.model_validate(normalized_data)

            result_data = result.model_dump()
            exec_meta = extract_execution_metadata(response)
            if exec_meta:
                result_data["execution_metadata"] = exec_meta
            return result_data

        except BadRequestError as exc:
            if not _is_json_generation_error(exc):
                raise

            logger.warning(
                "Judge JSON mode failed on attempt %s: %s",
                attempt + 1,
                exc,
            )

            if attempt == 0:
                request.pop("response_format", None)

        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning(
                "Judge attempt %s failed: %s",
                attempt + 1,
                exc,
            )

    return _build_fallback(
        verification_results,
        evidence,
        valid_evidence_ids,
    )
