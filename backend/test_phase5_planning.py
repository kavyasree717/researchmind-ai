import json
from types import SimpleNamespace
from uuid import uuid4

from app.api.analyzer import AnalyzeRequest
from app.api.research_execution import ResearchExecutionRequest
from app.core.security import create_research_plan_token, verify_research_plan_token
from app.services import query_analyzer, research_graph


def test_historical_review_selects_trend_agent():
    selected, reasons = query_analyzer.select_agents(
        domain="technology",
        intent="historical_review",
        complexity="moderate",
        needs_latest=False,
        query="How did relational databases evolve?",
    )
    assert "trend" in selected
    assert "historical_review" in reasons["trend"]


def test_fallback_analysis_produces_intent_adaptive_dimensions(monkeypatch):
    monkeypatch.setattr(query_analyzer, "semantic_scores", lambda _q: ({}, {}))

    comp = query_analyzer.fallback_analysis("Compare drip irrigation vs sprinkler irrigation")
    assert comp.intent == "comparison"
    assert len(comp.research_dimensions) == 2

    hist = query_analyzer.fallback_analysis("How has vaccine technology evolved over time?")
    assert hist.intent == "historical_review"
    assert "trend" in hist.selected_agents
    assert len(hist.research_dimensions) == 2

    prob = query_analyzer.fallback_analysis("How to reduce soil salinity in agriculture?")
    assert prob.intent == "problem_solving"
    assert len(prob.research_dimensions) == 2


def test_auto_documents_flag_is_preserved_across_requests_and_tokens():
    req_analyze = AnalyzeRequest(query="What is CRISPR gene editing?")
    req_exec = ResearchExecutionRequest(query="What is CRISPR gene editing?")
    assert req_analyze.use_documents is None
    assert req_exec.use_documents is None

    uid = str(uuid4())
    token = create_research_plan_token(
        user_id=uid,
        query=req_analyze.query,
        domain=None,
        use_web=None,
        use_documents=None,
        analysis={"domain": "scientific_research", "selected_agents": ["research", "report"]},
    )
    verified = verify_research_plan_token(
        token=token,
        user_id=uid,
        query=req_exec.query,
        domain=None,
        use_web=None,
        use_documents=None,
    )
    assert verified["domain"] == "scientific_research"

    web_auto, docs_auto = research_graph._resolved_flags({
        "analysis": {"requires_web": True, "requires_documents": False},
        "use_documents": None,
    })
    assert web_auto is True
    assert docs_auto is None

    _, docs_disabled = research_graph._resolved_flags({
        "analysis": {"requires_web": True, "requires_documents": True},
        "use_documents": False,
    })
    assert docs_disabled is False


def test_selected_domain_preserves_interdisciplinary_secondary_domains(monkeypatch):
    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps({
                    "normalized_query": "How does AI improve clinical diagnosis in hospitals?",
                    "domain": "healthcare",
                    "domain_evidence": ["clinical", "hospitals"],
                    "intent": "research",
                    "intent_evidence": ["How does"],
                    "requires_web": True,
                    "requires_documents": False,
                    "needs_latest": False,
                    "complexity": "moderate",
                    "selected_agents": [],
                    "search_queries": ["AI clinical diagnosis hospitals accuracy"],
                    "research_focus": "AI clinical diagnosis in hospitals",
                    "research_dimensions": ["diagnostic accuracy", "clinical workflow integration"],
                    "scope_constraints": [],
                    "expected_answer_type": "research overview",
                    "query_interpretation": "How AI supports clinical diagnosis.",
                    "material_ambiguities": [],
                    "missing_context": [],
                    "assumptions": [],
                    "suggested_sections": ["Clinical AI Overview"],
                    "subject_terms": ["AI", "clinical diagnosis", "hospitals"],
                }))
            )]
        ),
    )
    monkeypatch.setattr(query_analyzer, "semantic_scores", lambda _q: ({}, {}))
    monkeypatch.setattr(query_analyzer, "score_search_queries", lambda _qs, _q: [])

    analysis = query_analyzer.analyze_query(
        "How does AI improve clinical diagnosis in hospitals?",
        selected_domain="healthcare",
    )
    assert analysis.domain == "healthcare"
    assert "healthcare" in analysis.domains
    assert "technology" in analysis.domains
    assert "critic" in analysis.selected_agents
    assert "fact_verification" in analysis.selected_agents
