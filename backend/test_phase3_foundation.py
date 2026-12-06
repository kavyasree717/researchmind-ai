import json
import sys
from types import SimpleNamespace

from app.services import (
    critic_agent,
    fact_verification_agent,
    judge_agent,
    llm,
    query_analyzer,
    report_agent,
    trend_agent,
)
from app.services.research_information import (
    build_agent_evidence_record,
    map_epistemic_origin,
    normalize_claim_record,
)
from app.services.research_quality import build_agent_quality_brief


def _mock_response(payload: dict, *, model: str = "openai/gpt-oss-120b", provider: str = "groq"):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload)),
            )
        ]
    )
    response._rm_model = model
    response._rm_provider = provider
    return response


def test_embeddings_does_not_eagerly_import_sentence_transformers():
    import app.services as services_pkg

    previous = sys.modules.pop("app.services.embeddings", None)
    was_loaded = "sentence_transformers" in sys.modules
    try:
        import app.services.embeddings  # noqa: F401

        if not was_loaded:
            assert "sentence_transformers" not in sys.modules
    finally:
        if previous is not None:
            sys.modules["app.services.embeddings"] = previous
            services_pkg.embeddings = previous


def test_epistemic_origin_mapping_covers_all_knowledge_categories():
    assert map_epistemic_origin("verified_claim", "Verified") == "independently_verified"
    assert map_epistemic_origin("web_retrieved", "Unverified") == "source_supported"
    assert map_epistemic_origin("uploaded_document", "Unverified") == "stored_document"
    assert map_epistemic_origin("rag_retrieved", "Unverified") == "stored_document"
    assert map_epistemic_origin("research_memory", "Unverified") == "research_memory"
    assert map_epistemic_origin("background_knowledge", "Unverified") == "background_knowledge"
    assert map_epistemic_origin("interpretation", "Unverified") == "interpretation"
    assert map_epistemic_origin("prediction", "Unverified") == "prediction"
    assert map_epistemic_origin("disputed_claim", "Contradicted") == "conflicting_or_unverified"
    assert map_epistemic_origin("web_retrieved", "Unsupported") == "conflicting_or_unverified"


def test_build_agent_evidence_record_preserves_provenance():
    raw_item = {
        "id": "E4",
        "source_type": "document",
        "title": "Climate Agronomy Report",
        "url": "https://example.org/climate.pdf",
        "doi": "10.1000/test-doi",
        "authors": ["A. Researcher", "B. Scientist"],
        "venue": "Agronomy Journal",
        "published_date": "2025-05-10",
        "retrieval_date": "2026-12-01",
        "page_number": 12,
        "document_id": "doc-123",
        "document_chunk_id": "chunk-456",
        "freshness_status": "fresh",
        "verification_status": "Partially Supported",
        "content": "Soil moisture retention improved by 18% under drip irrigation.",
    }
    record = build_agent_evidence_record(raw_item, index=4)
    assert record is not None
    assert record["evidence_id"] == "E4"
    assert record["source_category"] == "document"
    assert record["epistemic_origin"] == "stored_document"
    assert record["verification_status"] == "Partially Supported"
    assert record["freshness_status"] == "fresh"
    assert record["page_number"] == 12
    assert record["document_id"] == "doc-123"
    assert record["document_chunk_id"] == "chunk-456"
    assert record["doi"] == "10.1000/test-doi"


def test_normalize_claim_record_and_quality_brief():
    verified = normalize_claim_record(
        {
            "claim": "Drip irrigation reduces water loss.",
            "supporting_evidence_ids": ["e1"],
            "confidence": "high",
        },
        default_status="Verified",
        index=1,
    )
    assert verified is not None
    assert verified["epistemic_origin"] == "independently_verified"
    assert verified["verification_status"] == "Verified"
    assert verified["supporting_evidence_ids"] == ["E1"]

    contradicted = normalize_claim_record(
        {
            "claim": "Policy X is implemented nationwide.",
            "contradicting_evidence_ids": ["e2"],
            "confidence": "moderate",
        },
        default_status="Contradicted",
        index=2,
    )
    assert contradicted is not None
    assert contradicted["epistemic_origin"] == "conflicting_or_unverified"
    assert contradicted["verification_status"] == "Contradicted"

    brief = build_agent_quality_brief(
        ["agriculture", "technology"],
        research_plan={
            "intent": "research",
            "research_dimensions": ["water efficiency"],
            "needs_latest": True,
        },
    )
    assert brief["domains"] == ["agriculture", "technology"]
    assert "geography" in brief["contextual_criteria"]
    assert "technical_specification" in brief["contextual_criteria"]
    assert brief["research_dimensions"] == ["water efficiency"]


def test_all_agents_route_via_role_and_capture_execution_metadata(monkeypatch):
    calls = []

    def fake_completion(**kwargs):
        calls.append({
            "role": kwargs.get("role"),
            "model": kwargs.get("model"),
        })
        if kwargs.get("role") == "analyzer":
            return _mock_response({
                "normalized_query": "How does drip irrigation work?",
                "domain": "agriculture",
                "domain_evidence": ["irrigation"],
                "intent": "explanation",
                "intent_evidence": ["How does"],
                "requires_web": True,
                "requires_documents": False,
                "needs_latest": False,
                "complexity": "simple",
                "selected_agents": [],
                "search_queries": ["drip irrigation mechanism"],
                "research_focus": "Drip irrigation mechanism",
                "research_dimensions": ["water delivery mechanism"],
                "scope_constraints": [],
                "expected_answer_type": "explanation",
                "query_interpretation": "How drip irrigation works.",
                "material_ambiguities": [],
                "missing_context": [],
                "assumptions": [],
                "suggested_sections": ["Overview"],
                "subject_terms": ["drip irrigation"],
            })
        if kwargs.get("role") == "critic":
            return _mock_response({
                "overall_assessment": "Adequate.",
                "evidence_strength": "moderate",
                "weaknesses": [],
                "missing_dimensions": [],
                "missing_information": [],
                "unsupported_claims": [],
                "recommendations": [],
                "follow_up_search_queries": [],
                "needs_more_research": False,
            })
        if kwargs.get("role") == "trend":
            return _mock_response({
                "trends": [],
                "emerging_patterns": [],
                "future_directions": [],
                "research_gaps": [],
                "overall_assessment": "No recent shifts.",
            })
        if kwargs.get("role") == "fact_verification":
            return _mock_response({
                "verified_claims": [{
                    "claim": "Drip irrigation delivers water directly to roots.",
                    "supporting_evidence_ids": ["E1"],
                    "contradicting_evidence_ids": [],
                    "explanation": "Stated in E1.",
                    "confidence": "moderate",
                }],
                "contradicted_claims": [],
                "insufficient_evidence_claims": [],
                "overall_assessment": "Verified.",
                "requires_judge": False,
            })
        if kwargs.get("role") == "judge":
            return _mock_response({
                "conflict_decisions": [],
                "preferred_evidence": ["E1"],
                "unresolved_conflicts": [],
                "reasoning": "E1 is clear.",
                "confidence": "moderate",
                "accepted_evidence_ids": ["E1"],
                "rejected_evidence_ids": [],
            })
        return _mock_response({
            "title": "Drip Irrigation",
            "explanation": ["Drip irrigation delivers water slowly to plant roots [E1]."],
            "key_points": ["Direct root delivery minimizes evaporation [E1]."],
            "conclusion": "Drip irrigation improves water efficiency [E1].",
            "uncertainties": [],
        })

    monkeypatch.setattr(query_analyzer, "create_chat_completion", fake_completion)
    monkeypatch.setattr(query_analyzer, "semantic_scores", lambda _q: ({}, {}))
    monkeypatch.setattr(query_analyzer, "score_search_queries", lambda _qs, _q: [])
    monkeypatch.setattr(critic_agent, "create_chat_completion", fake_completion)
    monkeypatch.setattr(trend_agent, "create_chat_completion", fake_completion)
    monkeypatch.setattr(fact_verification_agent, "create_chat_completion", fake_completion)
    monkeypatch.setattr(judge_agent, "create_chat_completion", fake_completion)
    monkeypatch.setattr(report_agent, "create_chat_completion", fake_completion)

    evidence = [{
        "id": "E1",
        "source_type": "web",
        "title": "Drip irrigation guide",
        "url": "https://example.org/drip",
        "content": "Drip irrigation delivers water directly to plant roots to reduce evaporation.",
    }]

    query_analyzer.analyze_query("How does drip irrigation work?", use_web=True)
    critic_res = critic_agent.run_critic("How does drip irrigation work?", "agriculture", evidence)
    trend_res = trend_agent.run_trend_analysis("How does drip irrigation work?", "agriculture", evidence)
    ver_res = fact_verification_agent.run_fact_verification("How does drip irrigation work?", "agriculture", evidence)
    judge_res = judge_agent.run_judge(
        "How does drip irrigation work?",
        "agriculture",
        {"requires_judge": True, "contradicted_claims": [{"claim": "test"}]},
        evidence,
    )
    report_agent.request_report_json("Return JSON")
    report_agent._request_citation_support_decisions([], [])

    roles = [c["role"] for c in calls]
    assert roles == [
        "analyzer",
        "critic",
        "trend",
        "fact_verification",
        "judge",
        "report",
        "report",
    ]
    assert all(c["model"] is None for c in calls)
    for res in (critic_res, trend_res, ver_res, judge_res):
        assert res["execution_metadata"]["model"] == "openai/gpt-oss-120b"
        assert res["execution_metadata"]["provider"] == "groq"

    assert llm.model_for_role("research")


def test_gemini_is_primary_then_groq_then_openrouter(monkeypatch):
    monkeypatch.setattr(llm.settings, "gemini_api_key", "test-gemini-key")
    monkeypatch.setattr(llm.settings, "groq_api_key", "test-groq-key")
    monkeypatch.setattr(llm.settings, "openrouter_api_key", "test-or-key")
    monkeypatch.setattr(llm, "_ensure_catalog", lambda: None)

    chain = llm._build_fallback_chain()
    providers_in_order = []
    for provider, _model in chain:
        if not providers_in_order or providers_in_order[-1] != provider:
            providers_in_order.append(provider)

    assert providers_in_order[:3] == ["gemini", "groq", "openrouter"]
    assert chain[0] == ("gemini", "gemini-3.5-flash-lite")
    assert llm.model_for_role("report") == "gemini-3.5-flash-lite"
    assert llm.model_for_role("trend") == "gemini-flash-lite-latest"
    assert llm._provider_for("gemini-3.5-flash-lite") == "gemini"
    assert llm.model_for_role("report")
