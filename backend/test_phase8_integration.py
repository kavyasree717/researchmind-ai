"""Phase 8 integration tests: analyzer, execute, history API contracts and clean frontend alignment."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from app.api import analyzer as analyzer_api
from app.api import research_execution as exec_api
from app.api import research_history as history_api


class _DummySession:
    def commit(self):
        return None

    def flush(self):
        return None


class _ModelDump:
    def __init__(self, payload: dict):
        self._payload = payload

    def model_dump(self) -> dict:
        return dict(self._payload)


def _dummy_user():
    return SimpleNamespace(id=uuid4(), email="researcher@example.com")


def test_analyzer_accepts_all_frontend_domain_chips_and_generates_plan_token(monkeypatch):
    monkeypatch.setattr(
        analyzer_api,
        "analyze_query",
        lambda query, selected_domain=None, use_web=True, use_documents=None: _ModelDump({
            "domain": selected_domain or "technology",
            "domains": [selected_domain or "technology"],
            "domain_detected": selected_domain is None,
            "intent": "explanation",
            "complexity": "moderate",
            "research_focus": query,
            "research_dimensions": ["overview", "mechanisms"],
            "search_queries": [query],
            "needs_latest": False,
            "selected_agents": ["research", "critic", "fact_verification", "judge", "report"],
            "allocation_reasons": {"research": "always-on"},
            "use_web": True if use_web is None else use_web,
            "use_documents": True if use_documents is None else use_documents,
        }),
    )

    user = _dummy_user()
    db = _DummySession()
    chips = (
        "auto",
        "technology",
        "scientific",
        "medical",
        "automotive",
        "agriculture",
        "government_policy",
        "education",
        "law",
        "economics",
    )
    for chip in chips:
        req = analyzer_api.AnalyzeRequest(
            query="How do distributed systems handle consensus?",
            domain=None if chip == "auto" else chip,
            use_web=True,
            use_documents=True,
        )
        payload = analyzer_api.analyze(req, current_user=user, db=db)
        assert payload["analysis_token"]
        assert payload["selected_agents"]
        assert payload["domain"]


def test_execute_endpoint_verifies_plan_token_and_serializes_clean_report(monkeypatch):
    session_id = uuid4()
    run_id = uuid4()
    user = _dummy_user()
    db = _DummySession()

    monkeypatch.setattr(
        analyzer_api,
        "analyze_query",
        lambda query, selected_domain=None, use_web=True, use_documents=None: _ModelDump({
            "domain": selected_domain or "technology",
            "domains": [selected_domain or "technology"],
            "domain_detected": selected_domain is None,
            "intent": "explanation",
            "complexity": "moderate",
            "research_focus": query,
            "research_dimensions": ["architecture", "safety"],
            "search_queries": [query],
            "needs_latest": False,
            "selected_agents": ["research", "critic", "trend", "fact_verification", "judge", "report"],
            "allocation_reasons": {"research": "always-on"},
            "use_web": True,
            "use_documents": True,
        }),
    )
    plan_req = analyzer_api.AnalyzeRequest(
        query="How does Raft consensus work?",
        domain=None,
        use_web=True,
        use_documents=True,
    )
    plan = analyzer_api.analyze(plan_req, current_user=user, db=db)

    monkeypatch.setattr(
        exec_api,
        "create_or_get_research_session",
        lambda **_kwargs: SimpleNamespace(id=session_id, domain="technology"),
    )
    monkeypatch.setattr(
        exec_api,
        "start_research_run",
        lambda **_kwargs: SimpleNamespace(id=run_id, session_id=session_id, status="running", domain="technology"),
    )
    monkeypatch.setattr(
        exec_api,
        "persist_research_execution",
        lambda **_kwargs: {"status": "saved", "run_id": str(run_id)},
    )
    monkeypatch.setattr(
        exec_api,
        "research_workflow",
        SimpleNamespace(
            invoke=lambda _state: {
                "analysis": {
                    "domain": "technology",
                    "domains": ["technology"],
                    "domain_detected": True,
                    "selected_agents": plan["selected_agents"],
                },
                "research": {"retrieval_metrics": {"sources_count": 1}},
                "critic_results": {"evidence_coverage": ["Core concepts covered."]},
                "trend_results": {"trends": []},
                "verification_results": {"execution_status": "completed"},
                "judge_results": {"accepted_evidence_ids": ["E1"]},
                "evidence": [{"id": "E1"}],
                "trace": {"report": {"status": "ok"}},
                "report": {
                    "title": "Distributed Consensus Architecture",
                    "domain": "technology",
                    "research_question": "How does Raft consensus work?",
                    "explanation": ["Raft elects a single leader to serialize replicated log entries [E1]."],
                    "key_points": ["Randomized election timeouts avoid split votes during leader failure [E1]."],
                    "conclusion": "Raft achieves linearizable state replication through leader-driven log consensus [E1].",
                    "sources": [{"id": "E1", "title": "Raft Paper", "url": "https://raft.github.io/raft.pdf", "cited": True}],
                    "references": [{"id": "E1", "title": "Raft Paper", "url": "https://raft.github.io/raft.pdf", "cited": True}],
                    "evidence_sufficient": True,
                    "evidence_status": {
                        "sufficient": True,
                        "validation_notes": [],
                        "output_validation_issues": [],
                    },
                    "metadata": {
                        "domain": "technology",
                        "scope_note": "Scope note: Focuses on crash-fault tolerance rather than Byzantine faults.",
                    },
                    "report_markdown": (
                        "# Distributed Consensus Architecture\n\n"
                        "## 1. Clear Explanation\n\nRaft elects a single leader [E1].\n\n"
                        "## 2. Key Insights\n\n• Randomized election timeouts avoid split votes [E1].\n\n"
                        "## 3. Conclusion\n\nRaft achieves linearizable replication [E1].\n\n"
                        "## 4. References\n\n1. [E1] [Raft Paper](https://raft.github.io/raft.pdf)"
                    ),
                },
            }
        ),
    )

    exec_req = exec_api.ResearchExecutionRequest(
        query="How does Raft consensus work?",
        domain=None,
        use_web=True,
        use_documents=True,
        analysis_token=plan["analysis_token"],
    )
    body = exec_api.execute_research(exec_req, db=db, current_user=user)
    assert body["domain"] == "technology"
    assert body["research_run_id"] == str(run_id)
    report = body["report"]
    assert "Scope note:" not in report["report_markdown"]
    assert "Evidence quality notice" not in report["report_markdown"]
    assert "Scope note:" in report["metadata"]["scope_note"]
    assert report["sources"][0]["id"] == "E1"


def test_history_detail_preserves_report_and_metadata(monkeypatch):
    run_id = uuid4()
    session_id = uuid4()
    now = datetime.now(timezone.utc)
    fake_run = SimpleNamespace(
        id=run_id,
        session_id=session_id,
        query_text="How does Raft consensus work?",
        domain="technology",
        status="completed",
        execution_plan={"domain": "technology"},
        started_at=now,
        completed_at=now,
        created_at=now,
    )
    fake_report = SimpleNamespace(
        title="Raft Report",
        version=1,
        content={"title": "Raft Report", "explanation": ["Clean body [E1]."], "key_points": ["Key insight [E1]."]},
        markdown_content="# Raft Report",
        created_at=now,
    )

    class _Query:
        def __init__(self, rows):
            self._rows = rows

        def filter(self, *_args, **_kwargs):
            return self

        def order_by(self, *_args, **_kwargs):
            return self

        def all(self):
            return self._rows

    class _HistoryDB:
        def query(self, model):
            if model is history_api.Report:
                return _Query([fake_report])
            return _Query([])

        def get(self, *_args):
            return None

    monkeypatch.setattr(history_api, "get_user_run", lambda _db, _user, _rid: fake_run)
    detail = history_api.get_research_history_detail(run_id=run_id, db=_HistoryDB(), current_user=_dummy_user())
    assert detail["run"]["run_id"] == str(run_id)
    assert detail["reports"][0]["content"]["explanation"] == ["Clean body [E1]."]


def test_frontend_report_and_research_pages_clean_of_notices_and_enable_documents():
    root = Path(__file__).resolve().parent.parent
    report_jsx = (root / "frontend" / "src" / "pages" / "Report.jsx").read_text(encoding="utf-8")
    research_jsx = (root / "frontend" / "src" / "pages" / "Research.jsx").read_text(encoding="utf-8")

    assert "Evidence quality notice" not in report_jsx
    assert "## Evidence Quality" not in report_jsx
    assert "qualityNotes" not in report_jsx
    assert "useState(true)" in research_jsx
    assert 'value: "technology"' in research_jsx
    assert 'value: "automotive"' in research_jsx
