import json
from types import SimpleNamespace

from app.services import (
    critic_agent,
    fact_verification_agent,
    judge_agent,
    research_graph,
    trend_agent,
)


def _response(payload: dict):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload)),
            )
        ]
    )


def _twenty_five_sources():
    return [
        {
            "id": f"E{i}",
            "source_type": "web" if i % 2 else "scholarly",
            "title": f"Evidence Source {i}",
            "url": f"https://example.org/source-{i}",
            "content": f"Detailed research evidence content for source {i}.",
            "published_date": "2026-01-15",
        }
        for i in range(1, 26)
    ]


def test_all_agents_receive_all_twenty_five_evidence_items():
    items = _twenty_five_sources()
    assert len(critic_agent.prepare_evidence(items)) == 25
    assert len(trend_agent.prepare_evidence(items)) == 25
    assert len(fact_verification_agent.prepare_evidence(items)) == 25
    assert len(judge_agent.prepare_evidence(items)) == 25


def test_critic_evaluates_both_web_coverage_and_background_needed_without_forcing_retry(monkeypatch):
    monkeypatch.setattr(
        critic_agent,
        "create_chat_completion",
        lambda **_kwargs: _response({
            "overall_assessment": "Web sources cover current deployments; conceptual mechanism needs background.",
            "evidence_strength": "moderate",
            "evidence_coverage": [
                "E1 and E2 describe real-world clinical AI triage benchmarks."
            ],
            "background_needed": [
                "Explain supervised calibration and receiver-operating tradeoffs conceptually."
            ],
            "weaknesses": [],
            "missing_dimensions": [],
            "missing_information": [],
            "unsupported_claims": [],
            "recommendations": [],
            "follow_up_search_queries": [],
            "needs_more_research": False,
        }),
    )

    result = critic_agent.run_critic(
        "How does AI clinical triage work?",
        "healthcare",
        [
            {
                "id": "E1",
                "source_type": "news",
                "title": "Hospital AI triage report",
                "url": "https://example.org/news/ai-triage",
                "content": "Emergency departments using AI triage reduced intake wait times by 14%.",
            },
            {
                "id": "E2",
                "source_type": "blog",
                "title": "Clinical engineering overview",
                "url": "https://medium.com/clinical-ai",
                "content": "Workflow integration relies on EHR alerts and nurse review.",
            },
        ],
    )

    assert result["execution_status"] == "completed"
    assert result["evidence_coverage"] == [
        "E1 and E2 describe real-world clinical AI triage benchmarks."
    ]
    assert result["background_needed"] == [
        "Explain supervised calibration and receiver-operating tradeoffs conceptually."
    ]
    assert result["needs_more_research"] is False
    assert result["evidence_strength"] == "moderate"


def test_trend_agent_preserves_development_kind_across_25_items(monkeypatch):
    monkeypatch.setattr(
        trend_agent,
        "create_chat_completion",
        lambda **_kwargs: _response({
            "trends": [
                {
                    "trend_name": "Solid-state prototypes",
                    "description": "Pilot lines are running in 2026.",
                    "development_kind": "emerging",
                    "supporting_evidence_ids": ["E24"],
                },
                {
                    "trend_name": "2035 full-fleet forecast",
                    "description": "Analysts project wide adoption by 2035.",
                    "development_kind": "prediction",
                    "supporting_evidence_ids": ["E25"],
                },
            ],
            "emerging_patterns": [],
            "future_directions": [],
            "research_gaps": [],
            "overall_assessment": "Distinguished emerging vs predicted trends.",
        }),
    )

    result = trend_agent.run_trend_analysis(
        "What are the latest trends in EV batteries?",
        "automotive",
        _twenty_five_sources(),
    )
    assert len(result["trends"]) == 2
    assert result["trends"][0]["development_kind"] == "emerging"
    assert result["trends"][0]["supporting_evidence_ids"] == ["E24"]
    assert result["trends"][1]["development_kind"] == "prediction"


def test_fact_verification_handles_over_ten_claims_without_crashing(monkeypatch):
    claims = [
        {
            "claim": f"Atomic verified research claim number {i}.",
            "supporting_evidence_ids": [f"E{i}"],
            "contradicting_evidence_ids": [],
            "explanation": f"Directly supported by E{i}.",
            "confidence": "moderate",
        }
        for i in range(1, 17)
    ]
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: _response({
            "verified_claims": claims,
            "contradicted_claims": [],
            "insufficient_evidence_claims": [],
            "overall_assessment": "Many atomic claims extracted.",
            "requires_judge": False,
        }),
    )

    result = fact_verification_agent.run_fact_verification(
        "Summarize findings across sources.",
        "technology",
        _twenty_five_sources(),
    )

    assert result["execution_status"] == "completed"
    assert len(result["verified_claims"]) == fact_verification_agent.MAX_VERIFICATION_CLAIMS
    assert result["verified_claims"][0]["verification_status"] == "Verified"


def test_critic_node_traces_coverage_and_background_counts(monkeypatch):
    monkeypatch.setattr(
        research_graph,
        "run_critic",
        lambda **_kwargs: {
            "execution_status": "completed",
            "evidence_strength": "moderate",
            "evidence_coverage": ["E1 covers mechanism"],
            "background_needed": ["Define baseline concepts"],
            "weaknesses": [],
            "missing_information": [],
            "follow_up_search_queries": [],
        },
    )
    out = research_graph.critic_node({
        "query": "How does CRISPR work?",
        "domain": "scientific_research",
        "analysis": {"selected_agents": ["research", "critic", "report"]},
        "evidence": [{"id": "E1", "content": "CRISPR uses Cas9."}],
        "trace": research_graph._init_trace(),
    })
    assert out["trace"]["critic"]["summary"]["evidence_coverage"] == 1
    assert out["trace"]["critic"]["summary"]["background_needed"] == 1
