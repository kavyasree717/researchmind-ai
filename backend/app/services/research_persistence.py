
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.research import ResearchSession, ResearchRun, Source
from app.models.evidence import Evidence
from app.models.agent import AgentOutput
from app.models.report import Report

from app.services.embeddings import embed_texts


def to_dict(value: Any) -> Any:
    """Convert Pydantic models into dictionaries."""

    if value is None:
        return {}

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return value

    return {}


def parse_published_date(value):
    """Parse an ISO date without failing research execution."""

    if not value:
        return None

    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )
        except (ValueError, TypeError):
            return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed


def parse_uuid(value):
    """Convert a UUID string into a UUID object safely."""

    if not value:
        return None

    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def prepare_evidence_items(evidence_items: list[dict]) -> list[dict]:
    """Keep only valid evidence records with non-empty content."""

    prepared = []

    for index, item in enumerate(evidence_items, start=1):
        if not isinstance(item, dict):
            continue

        content = item.get("content", "")

        if not isinstance(content, str) or not content.strip():
            continue

        evidence_id = (
            item.get("id")
            or item.get("evidence_id")
            or f"E{index}"
        )

        prepared.append({
            **item,
            "id": str(evidence_id),
            "evidence_id": str(evidence_id),
            "content": content.strip(),
        })

    return prepared


def generate_evidence_embeddings(
    evidence_items: list[dict],
) -> list:
    """Generate embeddings and verify their alignment with evidence."""

    if not evidence_items:
        return []

    texts = [
        f"{item.get('title') or ''}\n{item['content']}".strip()
        for item in evidence_items
    ]

    vectors = embed_texts(texts)

    if vectors is None:
        raise ValueError(
            "Embedding service returned no embeddings."
        )

    vectors = list(vectors)

    if len(vectors) != len(evidence_items):
        raise ValueError(
            "Embedding count does not match evidence count. "
            f"Expected {len(evidence_items)}, received {len(vectors)}."
        )

    return vectors


def save_or_update_source(
    db: Session,
    session: ResearchSession,
    item: dict,
    domain: str,
    *,
    verified_ids: set[str] | None = None,
) -> Source | None:
    """Create or update a web or scholarly source within the research session."""

    source_type = str(item.get("source_type") or "").lower()
    if source_type not in {"web", "scholarly"} or not item.get("url"):
        return None

    url = str(item["url"]).strip()

    if not url:
        return None

    # Evidence reused from memory should not reset the original
    # source's freshness status or retrieval timestamp.
    if item.get("from_memory"):
        return (
            db.query(Source)
            .filter(
                Source.session_id == session.id,
                Source.url == url,
            )
            .first()
        )

    content = item["content"]

    content_hash = sha256(
        content.encode("utf-8")
    ).hexdigest()

    source = (
        db.query(Source)
        .filter(
            Source.session_id == session.id,
            Source.url == url,
        )
        .first()
    )

    now = datetime.now(timezone.utc)

    published_date = parse_published_date(
        item.get("published_date")
        or item.get("published_at")
    )

    item_id = str(item.get("evidence_id") or item.get("id") or "").strip().upper()
    is_verified = bool(verified_ids and item_id in verified_ids)

    if source is None:
        source = Source(
            session_id=session.id,
            title=item.get("title") or "Untitled source",
            url=url,
            source_type=source_type,
            domain=domain,
            published_at=published_date,
            retrieved_at=now,
            last_verified_at=now if is_verified else None,
            freshness_status="fresh" if is_verified else "unverified",
            content_hash=content_hash,
            source_metadata={
                "relevance_score": item.get("relevance_score"),
            },
        )

        db.add(source)
        db.flush()

    else:
        source.title = item.get("title") or source.title
        source.source_type = source_type
        source.domain = domain
        source.retrieved_at = now
        source.content_hash = content_hash

        if published_date is not None:
            source.published_at = published_date

        source_metadata = dict(source.source_metadata or {})
        source_metadata["relevance_score"] = item.get(
            "relevance_score"
        )
        source.source_metadata = source_metadata

        if is_verified:
            source.last_verified_at = now
            source.freshness_status = "fresh"
        else:
            # Newly retrieved content needs freshness assessment unless verified in this run.
            source.freshness_status = "unverified"

        db.flush()

    return source


def save_research_sources(
    db: Session,
    session: ResearchSession,
    run: ResearchRun,
    evidence_items: list[dict],
    domain: str,
    *,
    verified_ids: set[str] | None = None,
):
    """
    Save sources and evidence.

    Duplicate web URLs within the same session reuse their Source record.
    Each research run receives its own Evidence record.
    """

    prepared_items = prepare_evidence_items(evidence_items)

    if not prepared_items:
        return []

    vectors = generate_evidence_embeddings(prepared_items)

    saved_evidence = []

    for item, vector in zip(prepared_items, vectors):
        source = save_or_update_source(
            db=db,
            session=session,
            item=item,
            domain=domain,
            verified_ids=verified_ids,
        )

        document_chunk_id = parse_uuid(
            item.get("document_chunk_id")
        )

        evidence_metadata = {
            "id": item["id"],
            "evidence_id": item["evidence_id"],
            "title": item.get("title"),
            "url": item.get("url"),
            "doi": item.get("doi"),
            "authors": item.get("authors"),
            "venue": item.get("venue"),
            "page_number": item.get("page_number"),
            "published_date": item.get(
                "published_date",
                item.get("published_at"),
            ),
            "retrieval_date": item.get("retrieval_date"),
            "relevance_score": item.get("relevance_score"),
            "freshness_status": (
                "fresh"
                if verified_ids and str(item["evidence_id"]).strip().upper() in verified_ids
                else item.get("freshness_status")
            ),
            "from_memory": item.get("from_memory", False),
            "document_id": item.get("document_id"),
            "document_chunk_id": (
                str(document_chunk_id)
                if document_chunk_id else None
            ),
            "is_public": item.get("is_public", False),
            "source_key": item.get("source_key"),
            "license": item.get("license"),
            "license_url": item.get("license_url"),
            "attribution": item.get("attribution"),
        }

        evidence = Evidence(
            session_id=session.id,
            research_run_id=run.id,
            source_id=source.id if source else None,
            document_chunk_id=document_chunk_id,
            evidence_text=item["content"],
            evidence_type=item.get("source_type", "unknown"),
            # Search relevance is not factual confidence.
            # Keep confidence unset until verification assigns it.
            confidence=None,
            embedding=vector,
            evidence_metadata=evidence_metadata,
        )

        db.add(evidence)
        saved_evidence.append(evidence)

    db.flush()

    return saved_evidence


def save_agent_output(
    db: Session,
    session: ResearchSession,
    run: ResearchRun,
    agent_name: str,
    output: dict[str, Any],
    query: str,
):
    """Save one agent's result."""

    output = to_dict(output)

    if not output:
        return None

    allowed_statuses = {
        "completed",
        "fallback",
        "insufficient",
        "failed",
        "not_selected",
        "skipped",
        "skipped_no_evidence",
    }
    status = output.get("execution_status")
    if not isinstance(status, str) or status not in allowed_statuses:
        status = (
            "failed"
            if output.get("error") or output.get("invalid") is True
            else "completed"
        )

    error_message = (
        output.get("error_message")
        or output.get("error")
        or output.get("failure_reason")
    )
    if error_message is not None:
        error_message = str(error_message)[:2000]

    record = AgentOutput(
        session_id=session.id,
        research_run_id=run.id,
        agent_name=agent_name,
        status=status,
        input_summary=query[:1000],
        output=output,
        error_message=error_message,
        completed_at=datetime.now(timezone.utc),
    )

    db.add(record)

    return record


def save_research_report(
    db: Session,
    session: ResearchSession,
    run: ResearchRun,
    report_data: dict,
):
    """Save the final structured and Markdown report."""

    report_data = to_dict(report_data)

    if not report_data:
        return None

    latest_version = (
        db.query(func.max(Report.version))
        .filter(Report.research_run_id == run.id)
        .scalar()
    )

    report = Report(
        session_id=session.id,
        research_run_id=run.id,
        title=report_data.get("title") or "Research Report",
        content=report_data,
        markdown_content=report_data.get(
            "report_markdown", ""
        ),
        version=(latest_version or 0) + 1,
    )

    db.add(report)

    return report


def _execution_trace_summary(trace: Any) -> dict[str, Any]:
    """Keep useful per-agent execution metadata without persisting raw errors."""

    trace = to_dict(trace)
    if not isinstance(trace, dict):
        return {}

    retained_fields = (
        "name",
        "kind",
        "selected",
        "executed",
        "succeeded",
        "status",
        "skip_reason",
        "model",
        "provider",
        "model_source",
        "duration_ms",
        "fallback",
        "summary",
    )

    return {
        name: {
            key: entry[key]
            for key in retained_fields
            if key in entry
        }
        for name, entry in trace.items()
        if isinstance(name, str) and isinstance(entry, dict)
    }


def persist_research_execution(
    db: Session,
    session: ResearchSession,
    run: ResearchRun,
    query: str,
    domain: str,
    research: dict[str, Any],
    critic_results: dict[str, Any],
    trend_results: dict[str, Any],
    verification_results: dict[str, Any],
    judge_results: dict[str, Any],
    report: dict[str, Any],
    analysis: Any = None,
    trace: dict[str, Any] | None = None,
    run_status: str = "completed",
) -> dict[str, Any]:
    """
    Persist all outputs from one research execution atomically.

    The caller creates and commits the running record before invoking this
    function. Result records and the final run state are committed together.
    """

    try:
        if run_status not in {"completed", "failed"}:
            raise ValueError("Research run status must be completed or failed.")

        research = to_dict(research)
        critic_results = to_dict(critic_results)
        trend_results = to_dict(trend_results)
        verification_results = to_dict(verification_results)
        judge_results = to_dict(judge_results)
        report = to_dict(report)

        evidence_items = research.get("evidence", [])

        if not isinstance(evidence_items, list):
            raise ValueError(
                "Research evidence must be a list."
            )

        verified_ids: set[str] = set()
        if verification_results.get("execution_status") == "completed":
            for claim in verification_results.get("verified_claims") or []:
                if isinstance(claim, dict):
                    for eid in claim.get("supporting_evidence_ids") or []:
                        if eid:
                            verified_ids.add(str(eid).strip().upper())

        # Cited sources confirmed by a completed citation-support audit were
        # also verified in this run and can be reused while within interval.
        ev_status = report.get("evidence_status") if isinstance(report, dict) else None
        if isinstance(ev_status, dict) and ev_status.get("citation_support_status") == "completed":
            for src in (report.get("sources") or []):
                if isinstance(src, dict) and src.get("cited") and src.get("id"):
                    verified_ids.add(str(src["id"]).strip().upper())

        saved_evidence = save_research_sources(
            db=db,
            session=session,
            run=run,
            evidence_items=evidence_items,
            domain=domain,
            verified_ids=verified_ids,
        )

        agent_outputs = {
            "research": research,
            "critic": critic_results,
            "trend": trend_results,
            "fact_verification": verification_results,
            "judge": judge_results,
        }

        saved_agent_outputs = 0

        for agent_name, output in agent_outputs.items():
            record = save_agent_output(
                db=db,
                session=session,
                run=run,
                agent_name=agent_name,
                output=output,
                query=query,
            )

            if record is not None:
                saved_agent_outputs += 1

        saved_report = save_research_report(
            db=db,
            session=session,
            run=run,
            report_data=report,
        )

        execution_plan = to_dict(run.execution_plan)
        if not isinstance(execution_plan, dict):
            execution_plan = {}

        analysis_data = to_dict(analysis)
        if isinstance(analysis_data, dict):
            execution_plan.update(analysis_data)
        if trace is not None:
            execution_plan["trace"] = _execution_trace_summary(trace)
        run.execution_plan = execution_plan
        run.status = run_status
        run.completed_at = datetime.now(timezone.utc)

        db.commit()

        return {
            "status": run_status,
            "research_run_id": str(run.id),
            "evidence_saved": len(saved_evidence),
            "agent_outputs_saved": saved_agent_outputs,
            "report_saved": saved_report is not None,
        }

    except Exception:
        db.rollback()
        raise


def mark_research_run_failed(
    db: Session,
    run: ResearchRun,
):
    """Mark a failed run so it is not treated as completed memory."""

    try:
        run.status = "failed"
        run.completed_at = datetime.now(timezone.utc)

        db.commit()

    except Exception:
        db.rollback()
        raise
