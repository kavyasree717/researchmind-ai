import logging
import re
import time
from urllib.parse import urlsplit
from typing import TypedDict, Any
from uuid import UUID

from sqlalchemy.orm import Session
from langgraph.graph import StateGraph, START, END

from app.models.user import User
from app.services.query_analyzer import (
    QueryAnalysis,
    analyze_query,
    fallback_analysis,
    validate_followup_queries,
)
from app.services.research_agent import run_research
from app.services.critic_agent import run_critic
from app.services.trend_agent import run_trend_analysis
from app.services.fact_verification_agent import run_fact_verification
from app.services.judge_agent import run_judge
from app.services.report_agent import (
    generate_research_report,
    select_judged_evidence,
)
from app.services.research_memory import (
    inspect_research_memory,
    search_relevant_memory_evidence,
)
from app.services.research_information import normalize_research_evidence
from app.services.research_quality import (
    build_agent_quality_brief,
    build_research_quality_context,
)

logger = logging.getLogger(__name__)

TRACE_DEFINITIONS = {
    "analyzer": "infrastructure", "memory": "infrastructure",
    "coverage": "infrastructure",
    "research": "always_on", "critic": "selectable", "trend": "selectable",
    "fact_verification": "selectable", "judge": "selectable", "report": "always_on",
}
STATUS_PENDING, STATUS_SKIPPED = "pending", "skipped"
STATUS_OK, STATUS_DEGRADED = "succeeded", "degraded"
STATUS_FAILED, STATUS_INVALID = "failed", "invalid"
STATUS_INSUFFICIENT = "insufficient_evidence"

STOP = {"the","a","an","and","or","of","in","on","for","to","is","are","how","what",
        "why","which","do","does","did","has","have","with","by","as","it","this"}


def _new_trace_entry(name: str) -> dict:
    kind = TRACE_DEFINITIONS.get(name, "selectable")
    return {"name": name, "kind": kind, "selected": kind != "selectable",
            "executed": False, "succeeded": False, "status": STATUS_PENDING,
            "skip_reason": None, "model": None, "provider": None,
            "model_source": "unreported", "duration_ms": 0, "fallback": False,
            "error": None, "summary": {}}


class ResearchState(TypedDict, total=False):
    query: str
    domain: str
    user: User
    db: Session
    use_web: bool | None
    use_documents: bool | None
    session_id: UUID | None
    analysis: Any
    planned_analysis: dict | None
    memory: dict
    research: dict
    evidence: list
    accepted_evidence: list
    critic_results: dict
    trend_results: dict
    verification_results: dict
    judge_results: dict
    report: dict
    trace: dict
    started_at: float
    coverage_attempted: bool
    follow_up_queries: list[str]
    coverage_added_count: int


def to_dict(result):
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    return result or {}


def get_selected_agents(analysis) -> list[str]:
    sel = analysis.get("selected_agents", []) if isinstance(analysis, dict) else getattr(analysis, "selected_agents", [])
    return [str(a).strip().lower() for a in sel if isinstance(a, str)] if isinstance(sel, list) else []


def get_analysis_value(analysis, key, default=None):
    v = analysis.get(key, default) if isinstance(analysis, dict) else getattr(analysis, key, default)
    return default if v is None else v


def _execution_metadata(result) -> dict:
    data = to_dict(result)
    meta = data.get("execution_metadata") if isinstance(data, dict) else None
    if isinstance(meta, dict) and meta.get("model"):
        return {"model": meta["model"], "provider": meta.get("provider"),
                "model_source": "agent_reported", "fallback": bool(meta.get("fallback", False))}
    return {"model": None, "provider": None, "model_source": "unreported", "fallback": False}


def normalize_evidence(
    evidence: list[dict],
    domains: list[str] | None = None,
) -> list[dict]:
    normalized, seen = [], set()
    for index, item in enumerate(evidence, start=1):
        if not isinstance(item, dict):
            continue
        eid = str(item.get("id") or item.get("evidence_id") or f"E{index}")
        prefix = "M" if eid.upper().startswith("M") else "E"
        while eid in seen:
            eid = f"{prefix}{index}"
            index += 1
        seen.add(eid)
        normalized.append({
            **item, "id": eid, "evidence_id": eid,
            "source_type": item.get("source_type") or item.get("evidence_type") or "unknown",
            "title": item.get("title") or "Untitled source",
            "url": item.get("url"),
            "content": str(item.get("content") or ""),
            "published_date": item.get("published_date") or item.get("published_at"),
        })
    return normalize_research_evidence(
        normalized,
        domains=domains or ["general"],
    )


def _update_trace(state: dict, name: str, **fields) -> dict:
    trace = dict(state.get("trace") or {})
    entry = dict(trace.get(name) or _new_trace_entry(name))
    entry.update(fields)
    trace[name] = entry
    return trace


def _init_trace() -> dict:
    return {n: _new_trace_entry(n) for n in TRACE_DEFINITIONS}


def _mark_selection(trace: dict, selected: list[str]) -> dict:
    for name, entry in trace.items():
        if entry.get("kind") == "selectable":
            entry["selected"] = name in selected
            if name not in selected:
                entry["status"] = STATUS_SKIPPED
                entry["skip_reason"] = "not_selected_by_analyzer"
    return trace


def _resolved_flags(state) -> tuple[bool, bool | None]:
    a = state.get("analysis")
    web = get_analysis_value(a, "requires_web", None)
    docs = state.get("use_documents")
    if docs is None:
        docs_from_analysis = get_analysis_value(a, "requires_documents", None)
        docs = True if docs_from_analysis else None
    else:
        docs = bool(docs)
    if web is None:
        web = True if state.get("use_web") is None else bool(state["use_web"])
    return bool(web), docs


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", str(text or "").lower()) if w not in STOP}


def analyzer_node(state):
    t0 = time.time()
    query = state["query"]
    degraded = False
    try:
        if state.get("planned_analysis"):
            analysis = QueryAnalysis.model_validate(state["planned_analysis"])
        else:
            analysis = analyze_query(query, selected_domain=state.get("domain"),
                                     use_web=state.get("use_web"),
                                     use_documents=state.get("use_documents"))
        degraded = bool(get_analysis_value(analysis, "analyzer_fallback", False))
    except Exception as e:
        logger.error("Analyzer failed: %s. Shared fallback.", e)
        analysis = fallback_analysis(query, selected_domain=state.get("domain"),
                                     reason=f"analyzer_exception: {e}",
                                     use_web=state.get("use_web"),
                                     use_documents=state.get("use_documents"))
        degraded = True

    domain = get_analysis_value(analysis, "domain") or state.get("domain") or "general"
    selected = get_selected_agents(analysis)
    trace = _mark_selection(dict(state.get("trace") or {}), selected)
    trace["analyzer"].update({
        "executed": True, "succeeded": True,
        "status": STATUS_DEGRADED if degraded else STATUS_OK,
        "model_source": "unreported (router selects per call)",
        "duration_ms": int((time.time() - t0) * 1000), "fallback": degraded,
        "summary": {
            "domain": domain,
            "domains": get_analysis_value(analysis, "domains", [domain]),
            "contextual_criteria": get_analysis_value(
                analysis,
                "contextual_criteria",
                [],
            ),
            "domain_resolution": get_analysis_value(analysis, "domain_resolution"),
            "intent": get_analysis_value(analysis, "intent"),
            "semantic_available": get_analysis_value(analysis, "semantic_available"),
            "requires_web": get_analysis_value(analysis, "requires_web"),
            "requires_documents": get_analysis_value(analysis, "requires_documents"),
            "needs_latest": get_analysis_value(analysis, "needs_latest"),
            "selected_agents": selected,
            "allocation_reasons": get_analysis_value(analysis, "allocation_reasons", {}),
            "search_queries": get_analysis_value(analysis, "search_queries", []),
            "subject_terms": get_analysis_value(analysis, "subject_terms", []),
            "fallback_reason": get_analysis_value(analysis, "fallback_reason"),
        },
    })
    return {"analysis": analysis, "domain": domain, "trace": trace}


def memory_node(state):
    t0 = time.time()
    db, user = state.get("db"), state.get("user")
    if db is None or user is None:
        trace = _update_trace(state, "memory", executed=False, status=STATUS_SKIPPED,
                              skip_reason="no_db_or_user_context",
                              duration_ms=int((time.time() - t0) * 1000),
                              summary={"action": "RESEARCH"})
        return {"memory": {"action": "RESEARCH"}, "trace": trace}
    try:
        memory = inspect_research_memory(db=db, user=user, query=state["query"], domain=state["domain"])
        if str(memory.get("action", "")).upper() != "REUSE":
            try:
                related = search_relevant_memory_evidence(
                    db=db,
                    user=user,
                    query=state["query"],
                    domain=state.get("domain"),
                )
                if related:
                    memory["related_evidence"] = related
            except Exception as rel_exc:
                logger.warning("Evidence-level memory search failed: %s", rel_exc)
        trace = _update_trace(state, "memory", executed=True, succeeded=True, status=STATUS_OK,
                              duration_ms=int((time.time() - t0) * 1000),
                              summary={
                                  "action": memory.get("action", "RESEARCH"),
                                  "related_candidates": len(memory.get("related_evidence") or []),
                              })
        return {"memory": memory, "trace": trace}
    except Exception as e:
        trace = _update_trace(state, "memory", executed=True, status=STATUS_FAILED,
                              fallback=True, error=str(e),
                              duration_ms=int((time.time() - t0) * 1000))
        return {"memory": {"action": "RESEARCH", "reason": str(e)}, "trace": trace}


def _mem_content(p): return str(p.get("evidence_text") or p.get("content") or "")
def _mem_type(p): return str(p.get("evidence_type") or p.get("source_type") or "").lower()
def _mem_id(p): return str(p.get("evidence_id") or p.get("id") or p.get("source_url") or "")


def _freshness_per_item(memory: dict, previous: list) -> tuple[bool, list[str]]:
    """
    EVERY reused item must be individually confirmed fresh. Unknown or
    unmatched freshness records block reuse (fail-safe).
    """
    results = memory.get("freshness_results") or []
    if not isinstance(results, list) or not results:
        return False, ["no_freshness_records"]
    by_id = {}
    for r in results:
        if not isinstance(r, dict):
            continue
        key = str(r.get("evidence_id") or r.get("id") or r.get("source_url") or "")
        if key:
            normalized_key = key.strip()
            if re.fullmatch(r"[EM]\d+", normalized_key, re.IGNORECASE):
                normalized_key = normalized_key.upper()
            else:
                normalized_key = normalized_key.casefold().rstrip("/")
            by_id.setdefault(normalized_key, []).append(r)
    if not by_id:
        return False, ["freshness_records_have_no_evidence_ids"]
    bad = []
    for p in previous:
        pid = _mem_id(p).strip()
        normalized_pid = (
            pid.upper()
            if re.fullmatch(r"[EM]\d+", pid, re.IGNORECASE)
            else pid.casefold().rstrip("/")
        )
        records = by_id.get(normalized_pid)
        if not records:
            bad.append(f"unmatched:{pid}")
            continue
        # Duplicate records must all be fresh; a later duplicate cannot mask
        # a stale or unverified assessment.
        fresh = all(
            str(record.get("status", "")).lower() == "fresh"
            for record in records
        )
        if not fresh:
            bad.append(f"stale:{pid}")
    return (not bad), bad


def memory_reuse_blockers(state, memory: dict) -> list[str]:
    if str(memory.get("action", "")).upper() != "REUSE":
        return ["action_not_reuse"]
    blockers = []
    previous = [p for p in (memory.get("previous_evidence") or []) if isinstance(p, dict)]
    if not previous:
        return ["no_previous_evidence"]

    # Query relevance — domain match alone is NOT sufficient.
    matched = memory.get("matched_memory") or {}
    prev_query = ""
    if isinstance(matched, dict):
        for k in ("query", "original_query", "research_query", "normalized_query", "question"):
            if matched.get(k):
                prev_query = str(matched[k]); break
    if not prev_query:
        blockers.append("previous_query_unknown")
    else:
        a, b = _tokens(state["query"]), _tokens(prev_query)
        overlap = len(a & b) / max(1, len(a | b))
        if overlap < 0.60:      # PROVISIONAL — conservative; blocks rather than risks
            blockers.append(f"query_similarity_low:{overlap:.2f}")
        mem_domain = str(matched.get("domain") or "").lower()
        cur = str(state.get("domain") or "").lower()
        if mem_domain and cur and mem_domain != cur:
            blockers.append(f"domain_mismatch:{mem_domain}!={cur}")

    fresh_ok, fresh_bad = _freshness_per_item(memory, previous)
    if not fresh_ok:
        blockers.append("freshness_not_confirmed_for_all:" + ",".join(fresh_bad[:3]))

    web, docs = _resolved_flags(state)
    types = {_mem_type(p) for p in previous}
    if docs and not (types & {"document", "document_chunk", "uploaded_document"}):
        # Only block reuse for missing document chunks when web is disabled or
        # the user actually has stored documents in the database.
        has_user_docs = False
        db = state.get("db")
        user = state.get("user")
        if db is not None and user is not None:
            try:
                from app.models.document import Document
                has_user_docs = (
                    db.query(Document.id)
                    .filter(Document.user_id == user.id)
                    .first()
                    is not None
                )
            except Exception:
                has_user_docs = True
        if not web or has_user_docs:
            blockers.append("requested_document_source_missing")
    if web and not (types & {"web", "scholarly"}):
        blockers.append("requested_external_source_missing")

    usable = [p for p in previous if len(_mem_content(p).strip()) >= 80]
    if len(usable) < 2:
        blockers.append("insufficient_usable_memory_evidence")
    return blockers


def route_after_memory(state):
    memory = state.get("memory", {}) or {}
    blockers = memory_reuse_blockers(state, memory)
    trace = dict(state.get("trace") or {})
    trace.setdefault("memory", _new_trace_entry("memory"))
    trace["memory"]["summary"] = {**trace["memory"].get("summary", {}),
                                  "reuse_blockers": blockers,
                                  "route": "research" if blockers else "reuse"}
    state["trace"] = trace
    return "research" if blockers else "reuse"


def reuse_memory_node(state):
    t0 = time.time()
    previous = (state.get("memory", {}) or {}).get("previous_evidence", []) or []
    evidence = []
    for index, item in enumerate(previous, start=1):
        if not isinstance(item, dict):
            continue
        content = _mem_content(item)
        if len(content.strip()) < 80:
            continue
        eid = f"M{index}"
        evidence.append({
            "id": eid, "evidence_id": eid,
            "source_type": _mem_type(item) or "previous_memory",
            "title": item.get("source_title") or item.get("title") or "Previous research evidence",
            "url": item.get("source_url") or item.get("url"),
            "content": content,
            "published_date": item.get("published_date"),
            "from_memory": True,
            "original_evidence_id": item.get("evidence_id") or item.get("id"),
            "original_research_run_id": item.get("research_run_id"),
        })
    analysis = state.get("analysis")
    research = {"query": state["query"], "domain": state["domain"],
                "intent": get_analysis_value(analysis, "intent"),
                "selected_agents": get_selected_agents(analysis),
                "evidence_count": len(evidence), "evidence": evidence, "memory_reused": True,
                "retrieval_metrics": {"sources": ["memory"], "reused": len(evidence)}}
    ok = len(evidence) >= 2
    trace = _update_trace(state, "research", executed=True, succeeded=ok,
                          status=STATUS_OK if ok else STATUS_INSUFFICIENT,
                          duration_ms=int((time.time() - t0) * 1000),
                          summary={"sources": ["memory"], "evidence_count": len(evidence)})
    return {
        "research": research,
        "evidence": normalize_evidence(
            evidence,
            get_analysis_value(analysis, "domains", [state["domain"]]),
        ),
        "trace": trace,
    }


def _usable_memory_items(memory: dict | None) -> list[dict]:
    if not isinstance(memory, dict):
        return []
    candidates = list(memory.get("previous_evidence") or [])
    if not candidates:
        candidates = list(memory.get("related_evidence") or [])
    freshness_by_id = {}
    for rec in memory.get("freshness_results") or []:
        if isinstance(rec, dict) and (rec.get("evidence_id") or rec.get("id")):
            key = str(rec.get("evidence_id") or rec.get("id")).strip().upper()
            freshness_by_id[key] = str(rec.get("status") or "").lower()
    usable = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("evidence_id") or item.get("id") or "").strip().upper()
        f_status = str(item.get("freshness_status") or freshness_by_id.get(eid) or "").lower()
        if f_status == "stale":
            continue
        usable.append({**item, "freshness_status": f_status or "unverified"})
    return usable


def research_node(state):
    t0 = time.time()
    analysis = state.get("analysis")
    web, docs = _resolved_flags(state)
    memory_items = _usable_memory_items(state.get("memory"))
    try:
        research = run_research(query=state["query"], domain=state["domain"],
                                user=state.get("user"), db=state.get("db"),
                                use_web=web, use_documents=docs,
                                session_id=state.get("session_id"), analysis_result=analysis,
                                memory_evidence=memory_items)
        evidence = normalize_evidence(
            research.get("evidence", []),
            get_analysis_value(analysis, "domains", [state["domain"]]),
        )
        research["evidence"] = evidence
        research["evidence_count"] = len(evidence)
        metrics = research.get("retrieval_metrics", {}) or {}
        incomplete = bool(metrics.get("retrieval_incomplete"))
        status = STATUS_OK if evidence else STATUS_INSUFFICIENT
        if incomplete:
            status = STATUS_DEGRADED
        trace = _update_trace(state, "research", executed=True,
                              succeeded=bool(evidence), status=status,
                              duration_ms=int((time.time() - t0) * 1000),
                              summary={"resolved_use_web": web, "resolved_use_documents": docs,
                                       "sources": metrics.get("sources", []),
                                       "evidence_count": len(evidence),
                                       "retrieval_incomplete": incomplete,
                                       "required_sources_missing": metrics.get("required_sources_missing", []),
                                       "retrieval_metrics": metrics})
        return {"research": research, "evidence": evidence, "trace": trace}
    except Exception as e:
        logger.error("Research failed: %s", e)
        trace = _update_trace(state, "research", executed=True, status=STATUS_FAILED,
                              fallback=True, error=str(e),
                              duration_ms=int((time.time() - t0) * 1000))
        return {"research": {"evidence": [], "evidence_count": 0}, "evidence": [], "trace": trace}


def _research_plan(analysis) -> dict:
    keys = (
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
        "domains",
        "contextual_criteria",
        "needs_latest",
    )
    raw_plan = {
        key: get_analysis_value(analysis, key)
        for key in keys
        if get_analysis_value(analysis, key)
    }
    return build_agent_quality_brief(
        raw_plan.get("domains") or get_analysis_value(analysis, "domain"),
        raw_plan.get("contextual_criteria"),
        raw_plan,
        keys=keys,
    )


def _optional_agent(state, name, runner, summary_fn):
    t0 = time.time()
    if name not in get_selected_agents(state.get("analysis", {})):
        return {"trace": _update_trace(state, name, selected=False, executed=False,
                                       status=STATUS_SKIPPED,
                                       skip_reason="not_selected_by_analyzer")}
    try:
        kwargs = {
            "query": state["query"],
            "domain": state["domain"],
            "evidence": state.get("evidence", []),
        }
        if name in {"critic", "trend"}:
            kwargs["research_plan"] = _research_plan(
                state.get("analysis", {})
            )
        result = runner(**kwargs)
        data = to_dict(result)
        reported_status = data.get("execution_status")
        fallback = reported_status == "fallback"
        insufficient = reported_status == "insufficient"
        valid = (
            isinstance(data, dict)
            and not data.get("error")
            and bool(data)
            and reported_status not in {"failed", "insufficient"}
        )
        metadata = _execution_metadata(result)
        metadata["fallback"] = fallback
        trace = _update_trace(state, name, selected=True, executed=True, succeeded=valid,
                              status=(
                                  STATUS_DEGRADED
                                  if fallback
                                  else (
                                      STATUS_INSUFFICIENT
                                      if insufficient
                                      else STATUS_OK if valid else STATUS_INVALID
                                  )
                              ),
                              duration_ms=int((time.time() - t0) * 1000),
                              **metadata)
        trace[name]["summary"] = summary_fn(data)
        return {f"{name}_results": data, "trace": trace}
    except Exception as e:
        trace = _update_trace(state, name, selected=True, executed=True, status=STATUS_FAILED,
                              fallback=True, error=str(e),
                              duration_ms=int((time.time() - t0) * 1000))
        return {f"{name}_results": {"error": str(e)}, "trace": trace}


def critic_node(state):
    return _optional_agent(state, "critic", run_critic, lambda d: {
        "strength": d.get("evidence_strength"),
        "evidence_coverage": len(d.get("evidence_coverage", [])),
        "background_needed": len(d.get("background_needed", [])),
        "weaknesses": len(d.get("weaknesses", [])),
        "missing_information": len(d.get("missing_information", [])),
        "follow_up_queries": len(d.get("follow_up_search_queries", [])),
    })


def _coverage_follow_up_queries(state):
    critic = state.get("critic_results", {}) or {}
    analysis = state.get("analysis", {})
    existing_queries = get_analysis_value(analysis, "search_queries", []) or []
    return validate_followup_queries(
        critic.get("follow_up_search_queries", []),
        get_analysis_value(analysis, "subject_terms", []) or [],
        state["query"],
        existing_queries,
    )


def _coverage_skip_reason(state):
    if state.get("coverage_attempted"):
        return "bounded_coverage_retry_already_used"
    if "critic" not in get_selected_agents(state.get("analysis", {})):
        return "critic_not_selected"

    critic = state.get("critic_results", {}) or {}
    if not critic.get("needs_more_research"):
        return "critic_found_no_material_gap"
    web, _ = _resolved_flags(state)
    if not web:
        return "web_retrieval_disabled"
    return (
        "no_valid_targeted_queries"
        if not _coverage_follow_up_queries(state)
        else None
    )


def route_after_critic(state):
    if _coverage_skip_reason(state):
        return "skip_coverage"

    return "coverage"


def coverage_prepare_node(state):
    return {"follow_up_queries": _coverage_follow_up_queries(state)}


def coverage_skipped_node(state):
    reason = (
        _coverage_skip_reason(state)
        or "no_actionable_gaps_or_retry_already_used"
    )
    trace = _update_trace(
        state,
        "coverage",
        selected=False,
        executed=False,
        succeeded=True,
        status=STATUS_SKIPPED,
        skip_reason=reason,
    )
    return {"trace": trace}


def _source_identity(item: dict) -> set[str]:
    identities = set()
    doi = str(item.get("doi") or "").strip().lower()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    if doi:
        identities.add(f"doi:{doi}")

    url = str(item.get("url") or "").strip()
    if url:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        path = parsed.path.rstrip("/").lower()
        if host:
            identities.add(f"url:{host}{path}")

    document_chunk_id = str(item.get("document_chunk_id") or "").strip()
    if document_chunk_id:
        identities.add(f"document_chunk:{document_chunk_id}")

    title = re.sub(
        r"[^a-z0-9]+",
        " ",
        str(item.get("title") or "").casefold(),
    ).strip()
    if len(title) >= 20:
        identities.add(f"title:{title}")
    return identities


def _merge_coverage_evidence(existing: list[dict], supplemental: list[dict]):
    merged = [dict(item) for item in existing if isinstance(item, dict)]
    identity_to_index = {}
    for index, item in enumerate(merged):
        for identity in _source_identity(item):
            identity_to_index.setdefault(identity, index)

    next_external_id = max(
        (
            int(match.group(1))
            for item in merged
            if (match := re.fullmatch(
                r"E(\d+)",
                str(item.get("id") or item.get("evidence_id") or ""),
                re.IGNORECASE,
            ))
        ),
        default=0,
    ) + 1
    added = 0

    for raw_item in supplemental:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        identities = _source_identity(item)
        duplicate_index = next(
            (
                identity_to_index[key]
                for key in sorted(identities)
                if key in identity_to_index
            ),
            None,
        )
        if duplicate_index is not None:
            survivor = merged[duplicate_index]
            for key, value in item.items():
                if survivor.get(key) in (None, "") and value not in (None, ""):
                    survivor[key] = value
            continue

        evidence_id = f"E{next_external_id}"
        next_external_id += 1
        item["id"] = evidence_id
        item["evidence_id"] = evidence_id
        merged.append(item)
        added += 1
        for identity in identities:
            identity_to_index[identity] = len(merged) - 1

    return merged, added


def coverage_research_node(state):
    t0 = time.time()
    follow_up_queries = state.get("follow_up_queries", [])
    trace = _update_trace(
        state,
        "coverage",
        executed=True,
        selected=True,
    )
    if not follow_up_queries or state.get("coverage_attempted"):
        trace = _update_trace(
            {**state, "trace": trace},
            "coverage",
            succeeded=True,
            status=STATUS_SKIPPED,
            skip_reason="no_actionable_gaps_or_retry_already_used",
            duration_ms=int((time.time() - t0) * 1000),
        )
        return {
            "coverage_attempted": True,
            "coverage_added_count": 0,
            "trace": trace,
        }

    web, docs = _resolved_flags(state)
    if not web:
        trace = _update_trace(
            {**state, "trace": trace},
            "coverage",
            succeeded=True,
            status=STATUS_SKIPPED,
            skip_reason="web_retrieval_disabled",
            duration_ms=int((time.time() - t0) * 1000),
        )
        return {
            "coverage_attempted": True,
            "coverage_added_count": 0,
            "trace": trace,
        }

    try:
        supplemental = run_research(
            query=state["query"],
            domain=state["domain"],
            user=state.get("user"),
            db=state.get("db"),
            use_web=True,
            use_documents=docs,
            session_id=state.get("session_id"),
            analysis_result=state.get("analysis"),
            search_queries_override=follow_up_queries,
        )
        existing = state.get("evidence", []) or []
        supplemental_evidence = supplemental.get("evidence", []) or []
        merged, added = _merge_coverage_evidence(
            existing,
            supplemental_evidence,
        )
        merged = normalize_evidence(
            merged,
            get_analysis_value(
                state.get("analysis"),
                "domains",
                [state["domain"]],
            ),
        )

        research = dict(state.get("research", {}) or {})
        metrics = dict(research.get("retrieval_metrics", {}) or {})
        supplemental_metrics = supplemental.get("retrieval_metrics", {}) or {}
        source_types = {
            str(item.get("source_type") or "").lower()
            for item in merged
            if isinstance(item, dict)
        }
        coverage_summary = {
            "queries": follow_up_queries,
            "candidates": supplemental_metrics.get("candidates_deduped", 0),
            "sources_added": added,
            "retrieved_source_types": sorted(source_types),
            "retrieval_metrics": supplemental_metrics,
        }
        metrics["coverage_follow_up"] = coverage_summary
        metrics["coverage_passes"] = 1
        metrics["evidence_count"] = len(merged)
        metrics["sources"] = sorted({
            *(metrics.get("sources") or []),
            *(supplemental_metrics.get("sources") or []),
        })
        research.update({
            "evidence": merged,
            "evidence_count": len(merged),
            "retrieval_metrics": metrics,
            "coverage_follow_up": coverage_summary,
        })
        trace = _update_trace(
            {**state, "trace": trace},
            "coverage",
            succeeded=True,
            status=STATUS_OK if added else STATUS_INSUFFICIENT,
            duration_ms=int((time.time() - t0) * 1000),
            summary=coverage_summary,
        )
        research_trace = dict(trace.get("research") or _new_trace_entry("research"))
        research_trace["summary"] = {
            **research_trace.get("summary", {}),
            "evidence_count": len(merged),
            "coverage_added": added,
        }
        trace["research"] = research_trace
        return {
            "research": research,
            "evidence": merged,
            "coverage_attempted": True,
            "coverage_added_count": added,
            "trace": trace,
        }
    except Exception as exc:
        logger.exception("Targeted coverage retrieval failed.")
        trace = _update_trace(
            {**state, "trace": trace},
            "coverage",
            succeeded=False,
            status=STATUS_FAILED,
            fallback=True,
            error=str(exc),
            duration_ms=int((time.time() - t0) * 1000),
        )
        return {
            "coverage_attempted": True,
            "coverage_added_count": 0,
            "trace": trace,
        }


def route_after_coverage(state):
    return "review" if state.get("coverage_added_count", 0) > 0 else "continue"


def critic_review_node(state):
    result = critic_node(state)
    critic = result.get("critic_results")
    if isinstance(critic, dict):
        critic["coverage_follow_up"] = {
            "queries": state.get("follow_up_queries", []),
            "sources_added": state.get("coverage_added_count", 0),
        }
        result["critic_results"] = critic
    return result


def trend_node(state):
    return _optional_agent(state, "trend", run_trend_analysis,
                           lambda d: {"trends": len(d.get("trends", []))})


def verification_node(state):
    t0 = time.time()
    if "fact_verification" not in get_selected_agents(state.get("analysis", {})):
        trace = _update_trace(
            state,
            "fact_verification",
            selected=False,
            executed=False,
            status=STATUS_SKIPPED,
            skip_reason="not_selected_by_analyzer",
            duration_ms=int((time.time() - t0) * 1000),
        )
        return {
            "verification_results": {"execution_status": "not_selected"},
            "trace": trace,
        }
    if not state.get("evidence"):
        trace = _update_trace(state, "fact_verification", executed=False, status=STATUS_SKIPPED,
                              skip_reason="no_evidence_to_verify",
                              duration_ms=int((time.time() - t0) * 1000))
        return {"verification_results": {"execution_status": "skipped_no_evidence"}, "trace": trace}
    try:
        result = run_fact_verification(query=state["query"], domain=state["domain"],
                                       evidence=state["evidence"],
                                       research_plan=_research_plan(
                                           state.get("analysis", {})
                                       ))
        data = to_dict(result)
        verification_status = data.get("execution_status")
        if verification_status != "completed":
            data["execution_status"] = (
                verification_status
                if verification_status in {"failed", "skipped"}
                else "failed"
            )
            trace = _update_trace(
                state,
                "fact_verification",
                executed=True,
                succeeded=False,
                status=STATUS_FAILED,
                fallback=True,
                error=data.get("overall_assessment")
                or "Fact verification returned no completed result.",
                duration_ms=int((time.time() - t0) * 1000),
            )
            trace["fact_verification"]["summary"] = {
                "verified": len(data.get("verified_claims", [])),
                "contradicted": len(data.get("contradicted_claims", [])),
                "insufficient": len(
                    data.get("insufficient_evidence_claims", [])
                ),
                "execution_status": data["execution_status"],
            }
            return {"verification_results": data, "trace": trace}

        trace = _update_trace(state, "fact_verification", executed=True, succeeded=True,
                              status=STATUS_OK, duration_ms=int((time.time() - t0) * 1000),
                              **_execution_metadata(result))
        trace["fact_verification"]["summary"] = {
            "verified": len(data.get("verified_claims", [])),
            "contradicted": len(data.get("contradicted_claims", [])),
            "insufficient": len(data.get("insufficient_evidence_claims", [])),
            "execution_status": "completed",
        }
        return {"verification_results": data, "trace": trace}
    except Exception as e:
        trace = _update_trace(state, "fact_verification", executed=True, status=STATUS_FAILED,
                              fallback=True, error=str(e),
                              duration_ms=int((time.time() - t0) * 1000))
        return {"verification_results": {"error": str(e), "execution_status": "failed"},
                "trace": trace}


def judge_node(state):
    t0 = time.time()
    evidence = state.get("evidence", [])
    if not evidence:
        trace = _update_trace(state, "judge", executed=False, status=STATUS_SKIPPED,
                              skip_reason="no_evidence_to_judge",
                              duration_ms=int((time.time() - t0) * 1000),
                              summary={"accepted": 0})
        return {"judge_results": {}, "accepted_evidence": [], "trace": trace}

    verification = dict(state.get("verification_results", {}) or {})
    vstatus = verification.get("execution_status", "unknown")
    verification["_execution_status"] = vstatus
    verification["_verification_available"] = vstatus == "completed"
    selected = "judge" in get_selected_agents(state.get("analysis", {}))
    conflicts_found = bool(
        verification.get("requires_judge")
        or verification.get("contradicted_claims")
    )
    if not selected and not conflicts_found:
        trace = _update_trace(
            state,
            "judge",
            selected=False,
            executed=False,
            status=STATUS_SKIPPED,
            skip_reason="no_conflicting_findings_to_resolve",
            duration_ms=int((time.time() - t0) * 1000),
            summary={"accepted": len(evidence), "passed_through": True},
        )
        return {
            "judge_results": {"accepted_evidence_ids": [
                str(item.get("id") or item.get("evidence_id"))
                for item in evidence
                if isinstance(item, dict)
            ]},
            "accepted_evidence": evidence,
            "trace": trace,
        }

    if conflicts_found and not selected:
        analysis = state.get("analysis")
        selected_agents = get_selected_agents(analysis)
        if isinstance(analysis, dict):
            analysis["selected_agents"] = [*selected_agents, "judge"]
            reasons = dict(analysis.get("allocation_reasons") or {})
            reasons["judge"] = "selected: fact verification identified conflicting findings"
            analysis["allocation_reasons"] = reasons
        elif hasattr(analysis, "selected_agents"):
            analysis.selected_agents = [*selected_agents, "judge"]
            reasons = dict(getattr(analysis, "allocation_reasons", {}) or {})
            reasons["judge"] = "selected: fact verification identified conflicting findings"
            analysis.allocation_reasons = reasons
        trace = dict(state.get("trace") or {})
        trace.setdefault("judge", _new_trace_entry("judge"))
        trace["judge"]["selected"] = True
        state["trace"] = trace

    try:
        result = run_judge(query=state["query"], domain=state["domain"],
                           verification_results=verification, evidence=evidence,
                           research_plan=_research_plan(
                               state.get("analysis", {})
                           ))
        jd = to_dict(result)
        accepted, unknown, gate_error = select_judged_evidence(
            evidence,
            jd,
        )

        if gate_error:
            trace = _update_trace(state, "judge", executed=True, succeeded=False,
                                  status=STATUS_INVALID, error=gate_error,
                                  duration_ms=int((time.time() - t0) * 1000),
                                  summary={"accepted": 0, "unknown_ids": unknown,
                                           "fail_closed": True, "verification_status": vstatus})
            return {"judge_results": {**jd, "invalid": True}, "accepted_evidence": [], "trace": trace}

        rejected = jd.get("rejected_evidence_ids", [])
        rejected_ids = (
            [str(value) for value in rejected]
            if isinstance(rejected, list)
            else []
        )
        judge_fallback = jd.get("execution_status") == "fallback"
        metadata = _execution_metadata(result)
        metadata["fallback"] = judge_fallback
        trace = _update_trace(
            state,
            "judge",
            executed=True,
            succeeded=True,
            status=STATUS_DEGRADED if judge_fallback else STATUS_OK,
            duration_ms=int((time.time() - t0) * 1000),
            **metadata,
        )
        trace["judge"]["summary"] = {
            "accepted": len(accepted), "rejected": len(rejected_ids),
            "rejected_ids": rejected_ids,
            "rejected_reasons": jd.get("rejected_reasons", {}),
            "all_rejected": not accepted, "verification_status": vstatus,
            "confidence": jd.get("confidence"),
        }
        return {"judge_results": jd, "accepted_evidence": accepted, "trace": trace}
    except Exception as e:
        logger.error("Judge failed: %s. FAIL CLOSED.", e)
        trace = _update_trace(state, "judge", executed=True, status=STATUS_FAILED,
                              fallback=True, error=str(e),
                              duration_ms=int((time.time() - t0) * 1000),
                              summary={"accepted": 0, "fail_closed": True})
        return {"judge_results": {"error": str(e), "fail_closed": True},
                "accepted_evidence": [], "trace": trace}


def report_node(state):
    t0 = time.time()
    report_evidence = state.get("accepted_evidence", [])
    try:
        result = generate_research_report(
            query=state["query"], domain=state["domain"],
            evidence=report_evidence,
            critic_results=state.get("critic_results", {}),
            trend_results=state.get("trend_results", {}),
            verification_results=state.get("verification_results", {}),
            judge_results=state.get("judge_results", {}),
            analysis=state.get("analysis", {}),
            research_results=state.get("research", {}),
        )
        data = to_dict(result)
        data["retrieval_metrics"] = (state.get("research", {}) or {}).get("retrieval_metrics", {})
        valid = bool(data.get("report_markdown"))
        trace = _update_trace(state, "report", executed=True, succeeded=valid,
                              status=STATUS_OK if valid else STATUS_INVALID,
                              duration_ms=int((time.time() - t0) * 1000),
                              **_execution_metadata(result))
        report_sources = data.get("sources", [])
        cited_sources = [
            source for source in report_sources
            if isinstance(source, dict) and source.get("cited")
        ] if isinstance(report_sources, list) else []
        report_evidence_status = data.get("evidence_status", {})
        trace["report"]["summary"] = {
            "evidence_used": len(cited_sources),
            "evidence_provided": len(report_evidence),
            "evidence_available": len(state.get("evidence", [])),
            "evidence_sufficient": data.get("evidence_sufficient", False),
            "citation_support_status": (
                report_evidence_status.get("citation_support_status")
                if isinstance(report_evidence_status, dict)
                else None
            ),
            "unsupported_statements_removed": (
                report_evidence_status.get("unsupported_statements_removed", 0)
                if isinstance(report_evidence_status, dict)
                else 0
            ),
        }
        return {"report": data, "trace": trace}
    except Exception as e:
        logger.error("Report failed: %s", e)
        trace = _update_trace(state, "report", executed=True, status=STATUS_FAILED,
                              fallback=True, error=str(e),
                              duration_ms=int((time.time() - t0) * 1000))
        return {
            "report": {
                "title": state["query"],
                "report_markdown": "",
                "error": "Report generation failed. Check backend logs.",
            },
            "trace": trace,
        }


def build_research_graph():
    g = StateGraph(ResearchState)
    for n, f in [("analyzer", analyzer_node), ("memory", memory_node),
                 ("reuse_memory", reuse_memory_node), ("research", research_node),
                 ("critic", critic_node),
                 ("coverage_prepare", coverage_prepare_node),
                 ("coverage_skipped", coverage_skipped_node),
                 ("coverage_research", coverage_research_node),
                 ("critic_review", critic_review_node),
                 ("trend", trend_node),
                 ("verification", verification_node), ("judge", judge_node),
                 ("report", report_node)]:
        g.add_node(n, f)
    g.add_edge(START, "analyzer")
    g.add_edge("analyzer", "memory")
    g.add_conditional_edges("memory", route_after_memory,
                            {"reuse": "reuse_memory", "research": "research"})
    g.add_edge("reuse_memory", "critic")
    g.add_edge("research", "critic")
    g.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "coverage": "coverage_prepare",
            "skip_coverage": "coverage_skipped",
        },
    )
    g.add_edge("coverage_prepare", "coverage_research")
    g.add_edge("coverage_skipped", "trend")
    g.add_conditional_edges(
        "coverage_research",
        route_after_coverage,
        {"review": "critic_review", "continue": "trend"},
    )
    g.add_edge("critic_review", "trend")
    g.add_edge("trend", "verification")
    g.add_edge("verification", "judge")
    g.add_edge("judge", "report")
    g.add_edge("report", END)
    return g.compile()


_compiled = build_research_graph()


def research_workflow_invoke(initial_state: dict) -> dict:
    state = dict(initial_state)
    state["trace"] = _init_trace()
    state["started_at"] = time.time()
    result = _compiled.invoke(state)
    tr = result.get("trace", {})
    tr["_total_ms"] = int((time.time() - state["started_at"]) * 1000)
    tr["_query"] = state["query"]
    result["trace"] = tr
    return result


class _WorkflowAdapter:
    @staticmethod
    def invoke(state: dict) -> dict:
        return research_workflow_invoke(state)


research_workflow = _WorkflowAdapter()