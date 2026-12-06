from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session

from app.api import research_execution
from app.models.research import ResearchRun, ResearchSession
from app.services import research_persistence


class FakeDB:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0
        self.records: list[Any] = []
        self.events: list[str] = []

    def add(self, record: Any) -> None:
        self.records.append(record)

    def commit(self):
        self.commits += 1
        self.events.append("commit")

    def flush(self):
        pass

    def rollback(self):
        self.rollbacks += 1


class FakeWorkflow:
    def __init__(self, result=None, error=None, events=None):
        self.result = result
        self.error = error
        self.events = events if events is not None else []

    def invoke(self, state):
        self.events.append("invoke")
        self.state = state
        if self.error:
            raise self.error
        return self.result


def _execution_request(**overrides):
    values = {
        "query": "Explain current AI developments",
        "domain": "general",
        "use_web": True,
        "use_documents": False,
        "analysis_token": "signed-plan",
    }
    values.update(overrides)
    return research_execution.ResearchExecutionRequest(**values)


def _install_execution_mocks(
    monkeypatch,
    *,
    result,
    planned_analysis=None,
    persist_result=None,
    workflow_error=None,
):
    session = SimpleNamespace(id=uuid4(), domain="general")
    run = SimpleNamespace(
        id=uuid4(),
        domain="general",
        status="running",
        execution_plan={},
    )
    db = FakeDB()
    events = db.events
    calls = {}

    monkeypatch.setattr(
        research_execution,
        "verify_research_plan_token",
        lambda **_kwargs: planned_analysis or {"selected_agents": ["research"]},
    )
    monkeypatch.setattr(
        research_execution,
        "create_or_get_research_session",
        lambda **_kwargs: session,
    )

    def start_run(**kwargs):
        calls["start_analysis"] = kwargs.get("analysis")
        events.append("start")
        return run

    monkeypatch.setattr(research_execution, "start_research_run", start_run)

    def persist_execution(**kwargs):
        calls["persist"] = kwargs
        events.append("persist")
        if persist_result is not None:
            return persist_result(kwargs)
        run.status = kwargs["run_status"]
        return {"status": kwargs["run_status"]}

    monkeypatch.setattr(
        research_execution,
        "persist_research_execution",
        persist_execution,
    )
    monkeypatch.setattr(
        research_execution,
        "research_workflow",
        FakeWorkflow(result, workflow_error, events),
    )
    return db, session, run, calls


def test_execute_persists_plan_and_trace_and_serializes_result(monkeypatch):
    plan = {"domain": "general", "selected_agents": ["research"]}
    analysis = {
        "domain": "general",
        "domains": ["general"],
        "domain_detected": False,
        "selected_agents": ["research"],
    }
    evidence = [{
        "id": "E1",
        "source_type": "web",
        "content": "A verified research finding.",
        "published_date": datetime(2026, 1, 2, tzinfo=timezone.utc),
    }]
    result = {
        "analysis": analysis,
        "research": {"evidence": evidence},
        "critic_results": {"findings": ["supported"]},
        "trend_results": {},
        "verification_results": {},
        "judge_results": {},
        "report": {
            "title": "AI developments",
            "report_markdown": "A cited report.",
            "references": [{"id": "E1"}],
        },
        "evidence": evidence,
        "trace": {
            "research": {
                "status": "succeeded",
                "summary": {"source_count": 1},
            },
        },
    }
    db, _session, _run, calls = _install_execution_mocks(
        monkeypatch,
        result=result,
        planned_analysis=plan,
    )

    response = research_execution.execute_research(
        _execution_request(),
        db=db,
        current_user=SimpleNamespace(id=uuid4()),
    )

    encoded = jsonable_encoder(response)
    assert calls["start_analysis"] == plan
    assert calls["persist"]["analysis"] == analysis
    assert calls["persist"]["trace"] == result["trace"]
    assert calls["persist"]["run_status"] == "completed"
    assert encoded["evidence"][0]["content"] == evidence[0]["content"]
    assert encoded["evidence"][0]["published_date"] == "2026-01-02T00:00:00+00:00"
    assert encoded["report"] == result["report"]
    assert encoded["trace"] == result["trace"]
    assert encoded["status"] == "completed"
    assert db.events == ["start", "commit", "invoke", "persist"]


def test_execute_records_http_exception_as_failed_run(monkeypatch):
    db, _session, run, _calls = _install_execution_mocks(
        monkeypatch,
        result=None,
        workflow_error=HTTPException(status_code=429, detail="Rate limited"),
    )

    def mark_failed(_db, failed_run):
        failed_run.status = "failed"
        _db.commit()

    monkeypatch.setattr(
        research_execution,
        "mark_research_run_failed",
        mark_failed,
    )

    with pytest.raises(HTTPException) as error:
        research_execution.execute_research(
            _execution_request(analysis_token=None),
            db=db,
            current_user=SimpleNamespace(id=uuid4()),
        )

    assert error.value.status_code == 429
    assert run.status == "failed"
    assert db.commits == 2


def test_execute_marks_run_failed_when_result_persistence_rolls_back(monkeypatch):
    result = {
        "analysis": {"domain": "general", "selected_agents": []},
        "research": {},
        "report": {"report_markdown": "Research results."},
        "trace": {},
    }

    def fail_persistence(_kwargs):
        raise RuntimeError("persistence failed")

    db, _session, run, _calls = _install_execution_mocks(
        monkeypatch,
        result=result,
        persist_result=fail_persistence,
    )

    def mark_failed(_db, failed_run):
        failed_run.status = "failed"
        _db.commit()

    monkeypatch.setattr(
        research_execution,
        "mark_research_run_failed",
        mark_failed,
    )

    with pytest.raises(HTTPException) as error:
        research_execution.execute_research(
            _execution_request(analysis_token=None),
            db=db,
            current_user=SimpleNamespace(id=uuid4()),
        )

    assert error.value.status_code == 502
    assert run.status == "failed"
    assert db.commits == 2


def test_execute_reports_failed_when_graph_returns_no_report(monkeypatch):
    result = {
        "analysis": {
            "domain": "general",
            "domains": ["general"],
            "selected_agents": [],
        },
        "research": {},
        "report": {"report_markdown": "", "error": "Report generation failed"},
        "trace": {},
    }
    _db, _session, _run, calls = _install_execution_mocks(
        monkeypatch,
        result=result,
    )

    response = research_execution.execute_research(
        _execution_request(analysis_token=None),
        db=_db,
        current_user=SimpleNamespace(id=uuid4()),
    )

    assert calls["persist"]["run_status"] == "failed"
    assert response["status"] == "failed"
    assert response["persistence"]["status"] == "failed"


def test_agent_output_persists_degraded_and_failure_statuses():
    db = FakeDB()
    session = SimpleNamespace(id=uuid4())
    run = SimpleNamespace(id=uuid4())

    fallback = research_persistence.save_agent_output(
        db,
        session,
        run,
        "critic",
        {"execution_status": "fallback"},
        "query",
    )
    failed = research_persistence.save_agent_output(
        db,
        session,
        run,
        "judge",
        {"invalid": True, "error": "Invalid evidence assessment"},
        "query",
    )

    assert fallback.status == "fallback"
    assert failed.status == "failed"
    assert failed.error_message == "Invalid evidence assessment"


def test_persist_execution_saves_plan_trace_and_final_status(monkeypatch):
    db = FakeDB()
    session = ResearchSession(
        id=uuid4(),
        user_id=uuid4(),
        title="query",
        query="query",
        domain="general",
    )
    run = ResearchRun(
        id=uuid4(),
        session_id=session.id,
        query_text="query",
        domain="general",
        status="running",
        execution_plan={"selected_agents": ["research"]},
    )
    monkeypatch.setattr(
        research_persistence,
        "save_research_sources",
        lambda **_kwargs: [object()],
    )
    monkeypatch.setattr(
        research_persistence,
        "save_research_report",
        lambda **_kwargs: object(),
    )

    result = research_persistence.persist_research_execution(
        db=cast(Session, db),
        session=session,
        run=run,
        query="query",
        domain="general",
        research={"execution_status": "completed"},
        critic_results={"execution_status": "fallback"},
        trend_results={"execution_status": "insufficient"},
        verification_results={"error": "Verification failed"},
        judge_results={"invalid": True},
        report={"title": "Incomplete report"},
        analysis={"domain": "general", "selected_agents": ["research"]},
        trace={
            "research": {
                "status": "succeeded",
                "error": "Do not persist raw errors",
                "summary": {"source_count": 1},
            },
        },
        run_status="failed",
    )

    agent_statuses = {
        record.agent_name: record.status
        for record in db.records
    }
    assert result["status"] == "failed"
    assert run.status == "failed"
    assert run.execution_plan["domain"] == "general"
    assert run.execution_plan["trace"]["research"]["summary"] == {
        "source_count": 1,
    }
    assert "error" not in run.execution_plan["trace"]["research"]
    assert agent_statuses == {
        "research": "completed",
        "critic": "fallback",
        "trend": "insufficient",
        "fact_verification": "failed",
        "judge": "failed",
    }
    assert db.commits == 1
    assert db.rollbacks == 0


def test_persist_execution_rolls_back_all_result_writes_on_failure(monkeypatch):
    db = FakeDB()

    def raise_database_error(**_kwargs):
        raise RuntimeError("database error")

    monkeypatch.setattr(
        research_persistence,
        "save_research_sources",
        raise_database_error,
    )

    with pytest.raises(RuntimeError, match="database error"):
        research_persistence.persist_research_execution(
            db=cast(Session, db),
            session=ResearchSession(
                id=uuid4(),
                user_id=uuid4(),
                title="query",
                query="query",
                domain="general",
            ),
            run=ResearchRun(
                id=uuid4(),
                session_id=uuid4(),
                query_text="query",
                domain="general",
                status="running",
                execution_plan={},
            ),
            query="query",
            domain="general",
            research={},
            critic_results={},
            trend_results={},
            verification_results={},
            judge_results={},
            report={},
        )

    assert db.commits == 0
    assert db.rollbacks == 1
