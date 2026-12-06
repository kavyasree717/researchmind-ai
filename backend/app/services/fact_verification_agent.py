
import json
import logging
import re
from typing import Literal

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
    normalize_verification_status,
    research_information_context,
)
from app.services.research_quality import (
    build_agent_quality_brief,
    build_research_quality_context,
)

logger = logging.getLogger(__name__)

VERIFICATION_MAX_TOKENS = 4000
MAX_EVIDENCE_ITEMS = 25
MAX_CONTENT_LENGTH = 1100
MAX_CLAIM_LENGTH = 400
MAX_VERIFICATION_CLAIMS = 15
MAX_EXPLANATION_LENGTH = 200
DEVELOPMENT_STATUSES = {
    "proposed",
    "introduced",
    "passed",
    "enacted",
    "notified",
    "effective",
    "implemented",
    "status_unclear",
}

RETRACTION_TERMS = (
    "retraction",
    "retracted",
    "withdrawn",
    "expression of concern",
)


class ClaimResult(BaseModel):
    claim: str = Field(max_length=MAX_CLAIM_LENGTH)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(default="", max_length=MAX_EXPLANATION_LENGTH)
    confidence: Literal["high", "moderate", "low"] = "low"
    verification_status: Literal[
        "Verified",
        "Partially Supported",
        "Unsupported",
        "Contradicted",
        "Unverified",
        "Verification Failed",
    ] = "Unverified"
    development_status: Literal[
        "proposed",
        "introduced",
        "passed",
        "enacted",
        "notified",
        "effective",
        "implemented",
        "status_unclear",
    ] | None = None
    status_evidence_ids: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    verified_claims: list[ClaimResult] = Field(default_factory=list)
    contradicted_claims: list[ClaimResult] = Field(default_factory=list)
    insufficient_evidence_claims: list[ClaimResult] = Field(default_factory=list)
    overall_assessment: str = (
        "The available evidence was not sufficient for a complete assessment."
    )
    requires_judge: bool = False


def empty_verification_result(reason: str) -> dict:
    return {
        **VerificationResult(overall_assessment=reason).model_dump(),
        "execution_status": "failed",
    }


def prepare_evidence(evidence: list[dict]) -> list[dict]:
    """
    Prepare evidence for the verification LLM.

    IDs are canonicalized to uppercase and duplicate IDs are removed.
    Retraction metadata is preserved so structured source status is
    not lost before the retraction check.
    """
    prepared = []
    seen_ids = set()

    if not isinstance(evidence, list):
        return prepared

    for item in evidence:
        if len(prepared) >= MAX_EVIDENCE_ITEMS:
            break

        if not isinstance(item, dict):
            continue

        evidence_id = item.get("evidence_id") or item.get("id")

        if evidence_id is None:
            continue

        eid = str(evidence_id).strip().upper()

        if not eid:
            continue

        if eid in seen_ids:
            logger.warning("Duplicate evidence ID %s skipped.", eid)
            continue

        seen_ids.add(eid)

        per_item_chars = min(
            MAX_CONTENT_LENGTH,
            max(320, 7500 // max(1, min(len(evidence), MAX_EVIDENCE_ITEMS))),
        )
        record = build_agent_evidence_record(
            {**item, "evidence_id": eid},
            index=len(prepared) + 1,
            max_content_chars=per_item_chars,
            id_key="evidence_id",
        )
        if record is not None:
            prepared.append(record)

    return prepared


def extract_json_object(content: str) -> dict:
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "Fact Verification Agent returned an empty response."
        )

    cleaned = content.strip()
    cleaned = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end <= start:
            raise ValueError(
                "No JSON object found in Fact Verification response."
            )

        data = json.loads(cleaned[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError(
            "Fact Verification response must be a JSON object."
        )

    return data


def get_message_content(message) -> str:
    content = getattr(message, "content", None)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            else:
                text = getattr(part, "text", None)

                if text:
                    parts.append(text)

        return "\n".join(parts)

    return ""


def normalize_confidence(value) -> str:
    confidence = str(value or "low").strip().lower()

    return (
        confidence
        if confidence in {"high", "moderate", "low"}
        else "low"
    )


def _merge_confidence(a: str, b: str) -> str:
    """Preserve the lower confidence when merging duplicate claims."""
    order = {
        "high": 3,
        "moderate": 2,
        "low": 1,
    }

    return (
        a
        if order.get(a, 0) <= order.get(b, 0)
        else b
    )


def normalize_evidence_ids(values, valid_ids: set[str]) -> list[str]:
    """Normalize scalar, list, and object-form references to known evidence IDs."""
    if isinstance(values, dict):
        values = [
            values.get("evidence_id")
            or values.get("id")
            or values.get("source_id")
        ]
    elif isinstance(values, (str, int)):
        values = [values]
    elif not isinstance(values, list):
        return []

    normalized = []
    seen = set()
    id_pattern = re.compile(r"^[EM]\d+$", re.IGNORECASE)

    for value in values:
        if isinstance(value, dict):
            value = (
                value.get("evidence_id")
                or value.get("id")
                or value.get("source_id")
            )
        if value is None:
            continue

        raw_value = str(value).strip()
        matches = (
            [raw_value]
            if id_pattern.fullmatch(raw_value.strip("[] "))
            else re.findall(r"\b[EM]\d+\b", raw_value, re.IGNORECASE)
        )

        if not matches:
            logger.warning("Invalid evidence ID format: %s", value)

        for match in matches:
            eid = match.strip("[] ").upper()
            if not id_pattern.fullmatch(eid):
                continue
            if eid in valid_ids and eid not in seen:
                seen.add(eid)
                normalized.append(eid)

    return normalized


def merge_claim_evidence(
    first: dict,
    second: dict,
    *,
    force_low: bool = False,
) -> dict:
    """
    Merge two claims with the same normalized key.

    Within-category duplicates preserve the lower confidence.
    Cross-category conflicts are forced to low confidence.
    """
    supporting = list(dict.fromkeys(
        first.get("supporting_evidence_ids", [])
        + second.get("supporting_evidence_ids", [])
    ))

    contradicting = list(dict.fromkeys(
        first.get("contradicting_evidence_ids", [])
        + second.get("contradicting_evidence_ids", [])
    ))

    explanations = [
        first.get("explanation", ""),
        second.get("explanation", ""),
    ]

    new_confidence = (
        "low"
        if force_low
        else _merge_confidence(
            first.get("confidence", "low"),
            second.get("confidence", "low"),
        )
    )

    return {
        "claim": first["claim"],
        "supporting_evidence_ids": supporting,
        "contradicting_evidence_ids": contradicting,
        "explanation": " ".join(
            value.strip()
            for value in explanations
            if value and value.strip()
        )[:MAX_EXPLANATION_LENGTH],
        "confidence": new_confidence,
        "development_status": (
            first.get("development_status")
            if first.get("development_status") == second.get("development_status")
            else "status_unclear"
            if first.get("development_status") and second.get("development_status")
            else first.get("development_status") or second.get("development_status")
        ),
        "status_evidence_ids": list(dict.fromkeys(
            first.get("status_evidence_ids", [])
            + second.get("status_evidence_ids", [])
        )),
    }


def claim_key(claim: str) -> str:
    return " ".join(claim.casefold().split())


def _is_retracted_source(item: dict) -> tuple[bool, str]:
    """
    Check structured source status first, then title keywords.
    """
    retraction_status = (
        item.get("retraction_status")
        or item.get("status")
    )

    if retraction_status:
        status_lower = str(retraction_status).strip().casefold()

        if status_lower in {"retracted", "withdrawn"}:
            return True, f"retraction_status={retraction_status}"

    title = str(item.get("title") or "").casefold()

    for term in RETRACTION_TERMS:
        if term in title:
            return True, f"title contains '{term}'"

    return False, ""


def _strip_retracted_ids(
    item: dict,
    retracted_ids: set[str],
) -> dict:
    """Remove retracted IDs from supporting and contradicting references."""
    original_supporting = item.get("supporting_evidence_ids", [])
    original_contradicting = item.get("contradicting_evidence_ids", [])

    stripped_supporting = [
        sid
        for sid in original_supporting
        if sid not in retracted_ids
    ]

    stripped_contradicting = [
        cid
        for cid in original_contradicting
        if cid not in retracted_ids
    ]

    explanation = item.get("explanation", "")

    if len(stripped_supporting) < len(original_supporting):
        explanation += " Supporting evidence excluded due to retraction status."

    if len(stripped_contradicting) < len(original_contradicting):
        explanation += " Contradicting evidence excluded due to retraction status."

    return {
        **item,
        "supporting_evidence_ids": stripped_supporting,
        "contradicting_evidence_ids": stripped_contradicting,
        "explanation": explanation.strip()[:MAX_EXPLANATION_LENGTH],
    }


def reconcile_claims(
    verified: list[dict],
    contradicted: list[dict],
    insufficient: list[dict],
    retracted_ids: dict[str, str],
) -> tuple[list[dict], list[dict], list[dict], bool]:
    """
    Reconcile claims across classifications.

    Guarantees:
    - Duplicate claims within a category are merged.
    - Cross-category conflicts move to insufficient.
    - Retracted evidence references are removed.
    - Verified claims without surviving support are demoted.
    - Surviving contradicted claims require Judge review.
    """
    judge_required = False
    retracted_id_set = set(retracted_ids.keys())

    verified = [
        _strip_retracted_ids(item, retracted_id_set)
        for item in verified
    ]

    contradicted = [
        _strip_retracted_ids(item, retracted_id_set)
        for item in contradicted
    ]

    insufficient = [
        _strip_retracted_ids(item, retracted_id_set)
        for item in insufficient
    ]

    insufficient_by_key = {}

    for item in insufficient:
        key = claim_key(item["claim"])

        if key in insufficient_by_key:
            insufficient_by_key[key] = merge_claim_evidence(
                insufficient_by_key[key],
                item,
                force_low=True,
            )
        else:
            insufficient_by_key[key] = item

    def move_to_insufficient(item: dict, reason: str):
        key = claim_key(item["claim"])

        updated = {
            **item,
            "confidence": "low",
            "explanation": (
                item.get("explanation", "") + " " + reason
            ).strip()[:MAX_EXPLANATION_LENGTH],
        }

        if key in insufficient_by_key:
            insufficient_by_key[key] = merge_claim_evidence(
                insufficient_by_key[key],
                updated,
                force_low=True,
            )
        else:
            insufficient_by_key[key] = updated

    verified_by_key = {}

    for item in verified:
        key = claim_key(item["claim"])

        if not item.get("supporting_evidence_ids"):
            reason = "No valid supporting evidence references."

            if item.get("contradicting_evidence_ids"):
                reason += " Has contradicting evidence."
                judge_required = True

            move_to_insufficient(item, reason)
            continue

        if item.get("contradicting_evidence_ids"):
            move_to_insufficient(
                item,
                "Has both supporting and contradicting evidence.",
            )
            judge_required = True
            continue

        if item.get("confidence") == "low":
            move_to_insufficient(
                item,
                "Model assigned low confidence.",
            )
            continue

        if key in verified_by_key:
            verified_by_key[key] = merge_claim_evidence(
                verified_by_key[key],
                item,
                force_low=False,
            )
        else:
            verified_by_key[key] = item

    contradicted_by_key = {}

    for item in contradicted:
        key = claim_key(item["claim"])

        if not item.get("contradicting_evidence_ids"):
            move_to_insufficient(
                item,
                "No valid contradicting evidence references.",
            )
            continue

        if item.get("supporting_evidence_ids"):
            move_to_insufficient(
                item,
                "Has both supporting and contradicting evidence.",
            )
            judge_required = True
            continue

        if item.get("confidence") == "low":
            move_to_insufficient(
                item,
                "Evidence too weak to classify as contradicted.",
            )
            continue

        if key in contradicted_by_key:
            contradicted_by_key[key] = merge_claim_evidence(
                contradicted_by_key[key],
                item,
                force_low=False,
            )
        else:
            contradicted_by_key[key] = item

    all_keys_ordered = list(dict.fromkeys(
        list(verified_by_key.keys())
        + list(contradicted_by_key.keys())
        + list(insufficient_by_key.keys())
    ))

    final_verified = []
    final_contradicted = []

    for key in all_keys_ordered:
        in_verified = key in verified_by_key
        in_contradicted = key in contradicted_by_key
        in_insufficient = key in insufficient_by_key

        count = sum([
            in_verified,
            in_contradicted,
            in_insufficient,
        ])

        if count > 1:
            merged = None

            if in_verified:
                merged = verified_by_key[key]

            if in_contradicted:
                merged = (
                    merge_claim_evidence(
                        merged,
                        contradicted_by_key[key],
                        force_low=True,
                    )
                    if merged
                    else contradicted_by_key[key]
                )

            if in_insufficient:
                merged = (
                    merge_claim_evidence(
                        merged,
                        insufficient_by_key[key],
                        force_low=True,
                    )
                    if merged
                    else insufficient_by_key[key]
                )

            merged["confidence"] = "low"
            merged["explanation"] = (
                merged.get("explanation", "")
                + " Appeared in multiple classifications."
            ).strip()[:MAX_EXPLANATION_LENGTH]

            insufficient_by_key[key] = merged
            judge_required = True

            verified_by_key.pop(key, None)
            contradicted_by_key.pop(key, None)

        else:
            if in_verified:
                final_verified.append(verified_by_key[key])
            elif in_contradicted:
                final_contradicted.append(contradicted_by_key[key])

    if final_contradicted:
        judge_required = True

    insufficient_list = list(insufficient_by_key.values())
    for item in final_verified:
        if item.get("verification_status") != "Partially Supported":
            item["verification_status"] = "Verified"
    for item in final_contradicted:
        item["verification_status"] = "Contradicted"
    for item in insufficient_list:
        if item.get("supporting_evidence_ids") and item.get("contradicting_evidence_ids"):
            item["verification_status"] = "Contradicted"
        elif item.get("supporting_evidence_ids"):
            item["verification_status"] = "Partially Supported"
        else:
            item["verification_status"] = normalize_verification_status(
                item.get("verification_status") or "Unverified"
            )

    total_claims = (
        len(final_verified)
        + len(final_contradicted)
        + len(insufficient_list)
    )

    if total_claims > MAX_VERIFICATION_CLAIMS:
        logger.warning(
            "Received %d verification claims (cap %d); prioritizing verified/contradicted claims.",
            total_claims,
            MAX_VERIFICATION_CLAIMS,
        )
        # Keep contradicted and verified claims first, then trim remaining budget cleanly.
        remaining = MAX_VERIFICATION_CLAIMS
        final_contradicted = final_contradicted[:remaining]
        remaining -= len(final_contradicted)
        final_verified = final_verified[:max(0, remaining)]
        remaining -= len(final_verified)
        insufficient_list = insufficient_list[:max(0, remaining)]

    return (
        final_verified,
        final_contradicted,
        insufficient_list,
        judge_required,
    )


def _is_json_generation_error(exc: Exception) -> bool:
    text = str(exc).lower()

    return (
        "failed to generate json" in text
        or "json_validate_failed" in text
        or "failed_generation" in text
    )


def build_prompt(
    query: str,
    domain: str,
    compact_evidence: list[dict],
    retry: bool = False,
    research_plan: dict | None = None,
) -> str:
    retry_instruction = (
        "\nRETRY: Return a concise, complete JSON object. "
        "Do not include Markdown. Check that all evidence IDs "
        "are copied exactly."
        if retry
        else ""
    )
    research_plan = research_plan if isinstance(research_plan, dict) else {}
    normalized_domain = normalize_domain_name(domain)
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
            "subject_terms",
            "needs_latest",
        ),
    )

    return f"""
You are the Fact Verification Agent of ResearchMind AI.

Research question: {query}
Research domain: {normalized_domain}

RESEARCH PLAN:
{json.dumps(plan_context, ensure_ascii=False, default=str)}

SHARED QUALITY FRAMEWORK:
Assess relevance, accuracy, source credibility and provenance, recency,
contextual correctness, completeness, consistency, uncertainty,
limitations, and verification status. Apply the contextual criteria in the
plan to each claim.

EVIDENCE:
{json.dumps(compact_evidence, ensure_ascii=False, default=str)}

YOUR TASKS:
1. Identify important factual claims relevant to the question.
2. Compare each claim with the supplied evidence.
3. Classify every claim into exactly one category:
   verified_claims, contradicted_claims, or insufficient_evidence_claims.
4. Explain why the evidence supports or fails to support each claim.

CLAIM COUNT:
- Identify up to 10 distinct, atomic claims.
- Aim for 3 when sufficient evidence exists.
- If the evidence supports fewer than 3 findings, return only those.
- Do not invent or split claims to reach a target number.
- Break a multi-part question into its requested aspects and assess each
  aspect separately. Verify a directly relevant claim for each aspect
  when the supplied evidence supports one.
- Respect explicit population, geography, time period, and context in the
  question and research plan. Do not generalize a source-specific result
  beyond the population, setting, or dates the source studied.
- For current or time-sensitive claims, check the publication date and
  whether the evidence actually establishes the requested period. Older
  research may support durable background but not current status by itself.
- Distinguish direct findings from interpretation, association, causation,
  prediction, and recommendation. Do not upgrade one into another.
- Prioritize claims that directly explain the subject, its operation, or
  the requested development over loosely related statistics or forecasts.
- A metric or trend does not substitute for a requested definition or
  explanation. Mark unsupported aspects insufficient instead of guessing.
- For any claim about a law, bill, regulation, or government policy, classify
  its development_status as exactly one of proposed, introduced, passed,
  enacted, notified, effective, implemented, or status_unclear. Supply
  status_evidence_ids that directly establish that status. Implemented means
  evidence of actual rollout or operation; passage, enactment, notification,
  an announced launch, or an effective date alone does not establish
  implementation. If status cannot be established, use status_unclear.
- For claims unrelated to a legal or policy development, set
  development_status to null and status_evidence_ids to [].

EVIDENCE ID FORMAT:
- Use exact evidence IDs from the supplied evidence.
- Use E1, E2, M1, etc.
- Never use bare numbers or invent IDs.

CLASSIFICATION:
- VERIFIED: Supplied evidence directly supports the factual claim.
- CONTRADICTED: Supplied evidence directly and meaningfully conflicts
  with the claim.
- INSUFFICIENT: Evidence is absent, unrelated, or does not establish
  the claim.
- If an evidence passage explicitly states a claim, classify that claim
  as verified with moderate confidence even when the source is not
  peer-reviewed. Source credibility is assessed separately; do not
  erase a directly supported statement just because its source is a
  blog or commercial publication.

SOURCE QUALITY:
- Trade publications, reputable news sites, and industry reports
  may support verified claims.
- Do not use retracted, withdrawn, or expression-of-concern sources.
- For numerical claims, check that the relevant number or metric
  appears in the supplied evidence.

CONFIDENCE:
- HIGH: Strong support from multiple credible sources.
- MODERATE: The claim is directly and explicitly stated in the
  supplied evidence.
- LOW: The claim is weakly supported, speculative, or not established.
- Low-confidence claims must be placed in insufficient_evidence_claims.
- Do not upgrade confidence based only on wording in an explanation.

IMPORTANT:
- Every verified claim must have at least one supporting evidence ID.
- Every contradicted claim must have at least one contradicting ID.
- Do not cite a source that does not actually support the claim.
- If both supporting and contradicting evidence exist, preserve
  the conflict for Judge review.
- Do not treat a source's title alone as proof of a factual claim.

OUTPUT SIZE:
- Up to 10 claims total across all categories.
- Each claim under 60 words.
- Each explanation under 40 words.

Return ONLY valid JSON with exactly these keys:
{{
  "verified_claims": [
    {{
      "claim": "A concise factual claim supported by the evidence.",
      "supporting_evidence_ids": ["E1"],
      "contradicting_evidence_ids": [],
      "explanation": "The cited evidence directly states this.",
      "confidence": "moderate",
      "development_status": null,
      "status_evidence_ids": []
    }}
  ],
  "contradicted_claims": [
    {{
      "claim": "A claim directly contradicted by the evidence.",
      "supporting_evidence_ids": [],
      "contradicting_evidence_ids": ["E2"],
      "explanation": "The cited evidence states the opposite.",
      "confidence": "moderate",
      "development_status": null,
      "status_evidence_ids": []
    }}
  ],
  "insufficient_evidence_claims": [
    {{
      "claim": "A claim the supplied evidence cannot establish.",
      "supporting_evidence_ids": [],
      "contradicting_evidence_ids": [],
      "explanation": "No supplied passage establishes this claim.",
      "confidence": "low",
      "development_status": null,
      "status_evidence_ids": []
    }}
  ],
  "overall_assessment": "Assessment of the available evidence.",
  "requires_judge": false
}}
Each claim must be an object with all five shown fields. Evidence ID fields
must always be arrays, even when there is only one ID. Copy IDs exactly from
the evidence. Do not leave an ID blank when a passage directly supports a claim.
{retry_instruction}
"""


def run_fact_verification(
    query: str,
    domain: str,
    evidence: list[dict],
    research_plan: dict | None = None,
) -> dict:
    if not evidence:
        return empty_verification_result(
            "No evidence was available for fact verification."
        )

    compact_evidence = prepare_evidence(evidence)

    if not compact_evidence:
        return empty_verification_result(
            "No usable evidence was available for fact verification."
        )

    valid_ids = {
        item["evidence_id"]
        for item in compact_evidence
        if item.get("evidence_id")
    }

    retracted_ids = {}

    for item in compact_evidence:
        is_retracted, reason = _is_retracted_source(item)

        if is_retracted:
            retracted_ids[item["evidence_id"]] = reason
            logger.info(
                "Source %s excluded: %s",
                item["evidence_id"],
                reason,
            )

    for attempt in range(2):
        prompt = build_prompt(
            query=query,
            domain=domain,
            compact_evidence=compact_evidence,
            retry=(attempt == 1),
            research_plan=research_plan,
        )

        request = {
            "role": "fact_verification",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise research fact verification agent. "
                        "Evaluate claims objectively using the supplied "
                        "evidence. Return one valid JSON object only."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0,
            "max_tokens": VERIFICATION_MAX_TOKENS,
        }

        if attempt == 0:
            request["response_format"] = {"type": "json_object"}

        try:
            response = create_chat_completion(**request)

            if not response.choices:
                logger.warning(
                    "Fact Verification returned no choices on attempt %s.",
                    attempt + 1,
                )
                continue

            choice = response.choices[0]
            content = get_message_content(choice.message)

            if not content.strip():
                logger.warning(
                    "Fact Verification returned empty content on attempt %s.",
                    attempt + 1,
                )
                continue

            data = extract_json_object(content)

            def parse_claims(raw, category):
                output = []

                if not isinstance(raw, list):
                    return output

                for item in raw:
                    if not isinstance(item, dict):
                        continue

                    claim = (
                        item.get("claim")
                        or item.get("text")
                        or item.get("statement")
                    )

                    if not isinstance(claim, str) or not claim.strip():
                        continue

                    supporting_ids = item.get(
                        "supporting_evidence_ids"
                    ) or item.get("supporting_ids")
                    contradicting_ids = item.get(
                        "contradicting_evidence_ids"
                    ) or item.get("contradicting_ids")

                    if category == "contradicted":
                        contradicting_ids = (
                            contradicting_ids
                            or item.get("evidence_ids")
                            or item.get("citations")
                            or item.get("sources")
                        )
                    else:
                        supporting_ids = (
                            supporting_ids
                            or item.get("evidence_ids")
                            or item.get("citations")
                            or item.get("sources")
                        )

                    raw_development_status = item.get("development_status")
                    development_status = (
                        str(raw_development_status)
                        .strip()
                        .casefold()
                        .replace(" ", "_")
                        if raw_development_status
                        else None
                    )
                    if development_status not in DEVELOPMENT_STATUSES:
                        development_status = None
                    status_evidence_ids = normalize_evidence_ids(
                        item.get("status_evidence_ids") or [],
                        valid_ids,
                    )
                    if (
                        development_status
                        not in (None, "status_unclear")
                        and not status_evidence_ids
                    ):
                        development_status = "status_unclear"
                    if (
                        development_status is None
                        and re.search(
                            r"\b(?:law|laws|legal|policy|policies|bill|bills|"
                            r"act|acts|regulation|regulations|scheme|schemes|"
                            r"implemented|enacted|notified)\b",
                            query,
                            re.IGNORECASE,
                        )
                    ):
                        development_status = "status_unclear"

                    default_status = (
                        "Verified"
                        if category == "verified"
                        else "Contradicted"
                        if category == "contradicted"
                        else "Unverified"
                    )
                    explicit_v_status = item.get("verification_status")
                    output.append({
                        "claim": claim.strip()[:MAX_CLAIM_LENGTH],
                        "supporting_evidence_ids": normalize_evidence_ids(
                            supporting_ids or [],
                            valid_ids,
                        ),
                        "contradicting_evidence_ids": normalize_evidence_ids(
                            contradicting_ids or [],
                            valid_ids,
                        ),
                        "explanation": str(
                            item.get("explanation", "")
                        )[:MAX_EXPLANATION_LENGTH],
                        "confidence": normalize_confidence(
                            item.get("confidence")
                        ),
                        "verification_status": normalize_verification_status(
                            explicit_v_status or default_status
                        ),
                        "development_status": development_status,
                        "status_evidence_ids": status_evidence_ids,
                    })

                return output

            verified = parse_claims(
                data.get("verified_claims"),
                "verified",
            )
            contradicted = parse_claims(
                data.get("contradicted_claims"),
                "contradicted",
            )
            insufficient = parse_claims(
                data.get("insufficient_evidence_claims"),
                "insufficient",
            )

            (
                verified,
                contradicted,
                insufficient,
                judge_required,
            ) = reconcile_claims(
                verified,
                contradicted,
                insufficient,
                retracted_ids,
            )

            assessment = data.get("overall_assessment")

            if not isinstance(assessment, str) or not assessment.strip():
                assessment = (
                    "The available evidence did not support a complete "
                    "verification assessment."
                )

            model_requires_judge = data.get("requires_judge", False)

            if not isinstance(model_requires_judge, bool):
                model_requires_judge = False

            result = VerificationResult(
                verified_claims=verified,
                contradicted_claims=contradicted,
                insufficient_evidence_claims=insufficient,
                overall_assessment=assessment.strip()[:300],
                requires_judge=judge_required or model_requires_judge,
            )

            result_data = {
                **result.model_dump(),
                "execution_status": "completed",
            }
            exec_meta = extract_execution_metadata(response)
            if exec_meta:
                result_data["execution_metadata"] = exec_meta
            return result_data

        except BadRequestError as exc:
            if not _is_json_generation_error(exc):
                raise

            logger.warning(
                "Fact Verification JSON mode failed on attempt %s: %s",
                attempt + 1,
                exc,
            )

            if attempt == 0:
                request.pop("response_format", None)

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning(
                "Fact Verification attempt %s failed: %s",
                attempt + 1,
                exc,
            )

    return empty_verification_result(
        "Fact verification could not be completed because the LLM "
        "returned empty or invalid output."
    )
