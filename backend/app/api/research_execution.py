import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.core.security import get_current_user, verify_research_plan_token
from app.database import get_db
from app.models.research import ResearchRun
from app.models.user import User

from app.services.query_analyzer import normalize_domain
from app.services.research_graph import research_workflow
from app.services.research_memory import (
    create_or_get_research_session,
    start_research_run,
    inspect_research_memory,
)
from app.services.research_persistence import (
    persist_research_execution,
    mark_research_run_failed,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/research",
    tags=["Research Workflow"],
)


class ResearchExecutionRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    domain: str | None = Field(default=None, max_length=80)
    use_web: bool | None = None
    use_documents: bool | None = None
    session_id: UUID | None = None
    analysis_token: str | None = Field(default=None, max_length=8192)
    @field_validator("domain", mode="before")
    @classmethod
    def _normalize_domain(cls, value: object) -> str | None:
        normalized = normalize_domain(value)
        if normalized is not None or value is None:
            return normalized
        if str(value).strip().lower() in {
            "", "auto", "automatic", "none", "null", "detect", "auto_detect",
        }:
            return None
        return str(value)


def get_selected_agents(analysis) -> list[str]:
    """Support both Pydantic models and dictionaries."""

    if isinstance(analysis, dict):
        selected = analysis.get("selected_agents", [])
    else:
        selected = getattr(analysis, "selected_agents", [])

    if not isinstance(selected, list):
        return []

    return selected


def get_analysis_value(analysis, key, default=None):
    """Read an analysis field from a model or a dictionary."""

    if isinstance(analysis, dict):
        return analysis.get(key, default)

    return getattr(analysis, key, default)


def _report_has_content(report: Any) -> bool:
    if isinstance(report, dict):
        markdown = report.get("report_markdown")
    else:
        markdown = getattr(report, "report_markdown", None)

    return isinstance(markdown, str) and bool(markdown.strip())


def _mark_failed_if_running(
    db: Session,
    run: ResearchRun | None,
) -> None:
    if run is None or str(getattr(run, "status", "")).lower() != "running":
        return

    try:
        mark_research_run_failed(db, run)
    except Exception:
        logger.exception("Could not mark research run as failed")


@router.post("/execute")
def execute_research(
    request: ResearchExecutionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    run: ResearchRun | None = None

    try:
        planned_analysis = None
        if request.analysis_token:
            try:
                planned_analysis = verify_research_plan_token(
                    token=request.analysis_token,
                    user_id=str(current_user.id),
                    query=request.query,
                    domain=request.domain,
                    use_web=request.use_web,
                    use_documents=request.use_documents,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Research plan is invalid or expired. Analyze the query again.",
                ) from exc

        # 1. Create or retrieve the research session.
        try:
            session = create_or_get_research_session(
                db=db,
                user=current_user,
                query=request.query,
                domain=request.domain or "auto",
                session_id=request.session_id,
            )

        except ValueError:
            raise HTTPException(
                status_code=404,
                detail="Research session not found.",
            )

        # 2. Create a research run.
        run = start_research_run(
            db=db,
            session=session,
            query=request.query,
            domain=request.domain or "auto",
            analysis=planned_analysis,
        )
        # Keep the running record durable so failures during graph execution
        # or result persistence can still be recorded against this run.
        db.commit()

        # 3. Prepare the initial graph state.
        initial_state = {
            "query": request.query,
            "domain": request.domain,
            "user": current_user,
            "db": db,
            "use_web": request.use_web,
            "use_documents": request.use_documents,
            "session_id": session.id,
            "planned_analysis": planned_analysis,
        }

        # 4. Execute the complete LangGraph workflow.
        result = research_workflow.invoke(initial_state)

        # 5. Collect graph outputs.
        analysis = result.get("analysis")

        research = result.get("research", {})
        critic_results = result.get("critic_results", {})
        trend_results = result.get("trend_results", {})
        verification_results = result.get("verification_results", {})
        judge_results = result.get("judge_results", {})
        report = result.get("report", {})

        evidence = result.get("evidence", [])
        trace = result.get("trace", {})

        selected_agents = get_selected_agents(analysis)

        # 6. Resolve the final domain from the analyzer and store it
        resolved_domain = (
            normalize_domain(get_analysis_value(analysis, "domain"))
            or request.domain
            or "general"
        )
        resolved_domains = get_analysis_value(analysis, "domains", [resolved_domain])
        if not isinstance(resolved_domains, list):
            resolved_domains = [resolved_domain]

        domain_detected = bool(
            get_analysis_value(
                analysis,
                "domain_detected",
                request.domain is None,
            )
        )

        session.domain = resolved_domain
        run.domain = resolved_domain
        db.flush()

        # 7. Persist research results.
        persistence_result = persist_research_execution(
            db=db,
            session=session,
            run=run,
            query=request.query,
            domain=resolved_domain,
            research=research,
            critic_results=critic_results,
            trend_results=trend_results,
            verification_results=verification_results,
            judge_results=judge_results,
            report=report,
            analysis=analysis,
            trace=trace,
            run_status="completed" if _report_has_content(report) else "failed",
        )

        # 8. Return the persisted research execution.
        return {
            "status": persistence_result["status"],
            "session_id": str(session.id),
            "research_run_id": str(run.id),
            "query": request.query,
            "domain": resolved_domain,
            "domains": resolved_domains,
            "domain_detected": domain_detected,
            "selected_agents": selected_agents,
            "evidence_count": len(evidence),
            "evidence": evidence,
            "critic_results": critic_results,
            "trend_results": trend_results,
            "verification_results": verification_results,
            "judge_results": judge_results,
            "report": report,
            "persistence": persistence_result,
            "trace": trace,
        }

    except HTTPException:
        _mark_failed_if_running(db, run)
        raise

    except Exception:
        logger.exception("Research workflow execution failed")
        _mark_failed_if_running(db, run)

        raise HTTPException(
            status_code=502,
            detail="Research workflow failed. Check backend logs.",
        )


class MemoryCheckRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    domain: str | None = None

    @field_validator("domain", mode="before")
    @classmethod
    def _normalize_domain(cls, value):
        return normalize_domain(value)


@router.post("/memory-check")
def check_research_memory(
    request: MemoryCheckRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        result = inspect_research_memory(
            db=db,
            user=current_user,
            query=request.query,
            domain=request.domain,
        )

        action = result.get("action", "RESEARCH")

        return {
            "query": request.query,
            "domain": request.domain,
            "memory": result.get("memory", {}),
            "memory_reused": action == "REUSE",
            "memory_decision": action,
            "reason": result.get("reason", "No memory decision explanation was provided."),
            "matched_memory": result.get("matched_memory"),
            "freshness_results": result.get("freshness_results", []),
            "previous_evidence": result.get("previous_evidence", []),
        }

    except Exception:
        logger.exception("Research memory check failed")

        raise HTTPException(
            status_code=500,
            detail="Research memory check failed. Check backend logs.",
        )