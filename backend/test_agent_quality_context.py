import json
from types import SimpleNamespace

from app.services import (
    critic_agent,
    fact_verification_agent,
    judge_agent,
    research_graph,
    report_agent,
    trend_agent,
)
from app.services.research_information import normalize_research_evidence
from app.services.research_quality import (
    COMMON_QUALITY_DIMENSIONS,
    build_research_quality_context,
)


def _response(data):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(data)),
            )
        ]
    )


def _evidence():
    return normalize_research_evidence(
        [{
            "id": "E1",
            "source_type": "document",
            "title": "Vehicle safety study",
            "content": "The study reports vehicle safety test results.",
            "document_id": "D1",
            "document_chunk_id": "C1",
            "page_number": 4,
            "research_dimension": "vehicle safety",
            "limitations": ["One model year was tested."],
        }],
        domains=["automotive", "technology"],
    )


def test_shared_quality_context_normalizes_domains_and_merges_criteria():
    context = build_research_quality_context(
        ["automotive", "healthcare"],
        ["custom_context"],
    )

    assert context["domains"] == ["automotive", "healthcare"]
    assert "vehicle_specification" in context["contextual_criteria"]
    assert "clinical_context" in context["contextual_criteria"]
    assert "custom_context" in context["contextual_criteria"]
    assert context["quality_dimensions"] == list(COMMON_QUALITY_DIMENSIONS)


def test_graph_evidence_boundary_preserves_shared_provenance_and_domains():
    evidence = _evidence()
    normalized = research_graph.normalize_evidence(
        [evidence[0], {**evidence[0], "content": "A second passage."}],
        domains=["automotive", "technology"],
    )

    assert [item["id"] for item in normalized] == ["E1", "E2"]
    assert normalized[0]["research_information"]["domains"] == [
        "automotive",
        "technology",
    ]
    assert normalized[0]["research_information"]["source"]["page_number"] == 4
    assert normalized[0]["research_information"]["source"]["document_chunk_id"] == "C1"
    assert normalized[0]["research_information"]["limitations"] == [
        "One model year was tested."
    ]
    report_sources = report_agent._source_records(normalized)
    assert report_sources[0]["research_context"]["domains"] == [
        "automotive",
        "technology",
    ]
    report_context = report_agent._report_context(
        {},
        {
            "domains": ["automotive", "technology"],
            "contextual_criteria": ["vehicle_specification"],
            "quality_dimensions": ["source_provenance"],
        },
        {},
        {},
        {},
        {},
    )
    assert report_context["research_plan"]["contextual_criteria"] == [
        "vehicle_specification"
    ]


def test_graph_research_plan_carries_interpretation_and_missing_context():
    plan = research_graph._research_plan({
        "research_dimensions": ["labor-market outlook"],
        "query_interpretation": "The question asks about job prospects.",
        "material_ambiguities": ["The target occupation is unspecified."],
        "missing_context": ["geographic labor market"],
        "assumptions": ["a general overview is requested"],
    })

    assert plan["query_interpretation"] == (
        "The question asks about job prospects."
    )
    assert plan["material_ambiguities"] == [
        "The target occupation is unspecified."
    ]
    assert plan["missing_context"] == ["geographic labor market"]
    assert plan["assumptions"] == ["a general overview is requested"]


def test_critic_uses_canonical_domain_and_shared_quality_context(monkeypatch):
    prompts = []

    def fake_completion(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        return _response({
            "overall_assessment": "The evidence is relevant but limited.",
            "evidence_strength": "moderate",
            "weaknesses": [],
            "missing_dimensions": [],
            "missing_information": [],
            "unsupported_claims": [],
            "recommendations": [],
            "follow_up_search_queries": [],
            "needs_more_research": False,
        })

    monkeypatch.setattr(critic_agent, "create_chat_completion", fake_completion)
    result = critic_agent.run_critic(
        "How safe are these vehicles?",
        "medical",
        _evidence(),
        {
            "domains": ["healthcare", "automotive"],
            "contextual_criteria": ["clinical_context", "vehicle_specification"],
            "research_dimensions": ["vehicle safety"],
            "query_interpretation": "The user asks about vehicle safety.",
            "material_ambiguities": ["The vehicle class is unspecified."],
            "missing_context": ["model year"],
            "assumptions": ["a general safety overview is requested"],
        },
    )

    assert result["execution_status"] == "completed"
    assert "DOMAIN:\nhealthcare" in prompts[0]
    assert "clinical endpoints" in prompts[0]
    assert "vehicle_specification" in prompts[0]
    assert "source_provenance" in prompts[0]
    assert '"research_context"' in prompts[0]
    assert "The vehicle class is unspecified." in prompts[0]
    assert "model year" in prompts[0]


def test_trend_agent_uses_canonical_automotive_policy_and_plan(monkeypatch):
    prompts = []

    def fake_completion(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        return _response({
            "trends": [{
                "trend_name": "Safety testing",
                "description": "A source describes vehicle safety testing.",
                "supporting_evidence_ids": ["E1"],
            }],
            "emerging_patterns": [],
            "future_directions": [],
            "research_gaps": [],
            "overall_assessment": "One supported development was identified.",
        })

    monkeypatch.setattr(trend_agent, "create_chat_completion", fake_completion)
    result = trend_agent.run_trend_analysis(
        "What is changing in vehicle safety?",
        "automotive",
        _evidence(),
        {
            "domains": ["automotive", "technology"],
            "contextual_criteria": ["vehicle_specification"],
            "research_dimensions": ["vehicle safety"],
            "query_interpretation": "The user asks about vehicle safety.",
            "material_ambiguities": ["The vehicle class is unspecified."],
            "missing_context": ["model year"],
            "assumptions": ["a general safety overview is requested"],
        },
    )

    assert result["execution_status"] == "completed"
    assert result["trends"][0]["supporting_evidence_ids"] == ["E1"]
    assert "model-year or regional differences" in prompts[0]
    assert "vehicle_specification" in prompts[0]
    assert '"research_context"' in prompts[0]
    assert "The vehicle class is unspecified." in prompts[0]


def test_trend_agent_traces_evolution_from_history_to_present(monkeypatch):
    prompts = []

    def fake_completion(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        return _response({
            "trends": [{
                "trend_name": "Current development",
                "description": "A source describes a current development.",
                "supporting_evidence_ids": ["E1"],
            }],
            "emerging_patterns": [],
            "future_directions": [],
            "research_gaps": [],
            "overall_assessment": "The evidence supports a current development.",
        })

    monkeypatch.setattr(trend_agent, "create_chat_completion", fake_completion)
    trend_agent.run_trend_analysis(
        "How has solar energy evolved?",
        "technology",
        _evidence(),
        {
            "intent": "historical_review",
            "research_dimensions": [
                "historical stages and key transitions in solar energy",
                "current state and emerging trends in solar energy",
            ],
        },
    )

    assert "historical-review request" in prompts[0]
    assert "major transitions to the present" in prompts[0]


def test_verifier_and_judge_receive_contextual_quality_standards(monkeypatch):
    evidence = _evidence()
    plan = {
        "domains": ["automotive", "technology"],
        "contextual_criteria": ["vehicle_specification", "model_year"],
        "research_dimensions": ["vehicle safety"],
        "query_interpretation": "The user asks about vehicle safety.",
        "material_ambiguities": ["The vehicle class is unspecified."],
        "missing_context": ["model year"],
        "assumptions": ["a general safety overview is requested"],
    }

    verification_prompt = fact_verification_agent.build_prompt(
        "How safe are these vehicles?",
        "automotive",
        fact_verification_agent.prepare_evidence(evidence),
        research_plan=plan,
    )
    assert "vehicle_specification" in verification_prompt
    assert "contextual correctness" in verification_prompt
    assert '"research_context"' in verification_prompt
    assert "The vehicle class is unspecified." in verification_prompt

    prompts = []

    def fake_completion(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        return _response({
            "conflict_decisions": [],
            "preferred_evidence": ["E1"],
            "unresolved_conflicts": [],
            "reasoning": "The source describes a relevant test.",
            "confidence": "moderate",
            "accepted_evidence_ids": ["E1"],
            "rejected_evidence_ids": [],
            "rejected_reasons": {},
        })

    monkeypatch.setattr(judge_agent, "create_chat_completion", fake_completion)
    result = judge_agent.run_judge(
        "How safe are these vehicles?",
        "automotive",
        {
            "requires_judge": True,
            "contradicted_claims": [{"claim": "Safety results differ."}],
        },
        evidence,
        plan,
    )

    assert result["execution_status"] == "completed"
    assert "model years" in prompts[0]
    assert "vehicle_specification" in prompts[0]
    assert '"research_context"' in prompts[0]
    assert "The vehicle class is unspecified." in prompts[0]


def test_optional_agent_fallback_is_traced_as_degraded():
    state = {
        "query": "What does this evidence show?",
        "domain": "general",
        "analysis": {"selected_agents": ["critic"]},
        "trace": research_graph._init_trace(),
    }

    result = research_graph._optional_agent(
        state,
        "critic",
        lambda **_kwargs: {
            "execution_status": "fallback",
            "evidence_strength": "insufficient",
            "weaknesses": [],
            "missing_information": [],
            "follow_up_search_queries": [],
        },
        lambda data: {"strength": data.get("evidence_strength")},
    )

    assert result["trace"]["critic"]["status"] == research_graph.STATUS_DEGRADED
    assert result["trace"]["critic"]["fallback"] is True
    assert result["trace"]["critic"]["succeeded"] is True


def test_judge_fallback_is_traced_as_degraded_and_keeps_screened_evidence(
    monkeypatch,
):
    evidence = [{"id": "E1", "content": "Relevant source passage."}]
    monkeypatch.setattr(
        research_graph,
        "run_judge",
        lambda **_kwargs: {
            "execution_status": "fallback",
            "accepted_evidence_ids": ["E1"],
            "rejected_evidence_ids": [],
            "rejected_reasons": {},
            "confidence": "insufficient",
        },
    )
    state = {
        "analysis": {"selected_agents": ["judge"]},
        "evidence": evidence,
        "verification_results": {"execution_status": "completed"},
        "query": "What do these sources show?",
        "domain": "general",
        "trace": research_graph._init_trace(),
    }

    result = research_graph.judge_node(state)

    assert result["accepted_evidence"] == evidence
    assert result["trace"]["judge"]["status"] == research_graph.STATUS_DEGRADED
    assert result["trace"]["judge"]["fallback"] is True
