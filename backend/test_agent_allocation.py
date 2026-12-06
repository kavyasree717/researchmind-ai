import pytest

from app.services import research_graph
from app.services.query_analyzer import detect_recency, select_agents


@pytest.mark.parametrize(
    ("domain", "intent", "complexity", "needs_latest", "expected_optional"),
    [
        ("education", "explanation", "simple", False, []),
        (
            "education",
            "trend_analysis",
            "simple",
            True,
            ["trend", "fact_verification"],
        ),
        (
            "general",
            "comparison",
            "simple",
            False,
            ["critic", "fact_verification"],
        ),
        (
            "law",
            "explanation",
            "simple",
            False,
            ["critic", "fact_verification"],
        ),
        (
            "general",
            "research",
            "complex",
            False,
            ["critic", "fact_verification"],
        ),
    ],
)
def test_agent_selection_changes_with_query_requirements(
    domain,
    intent,
    complexity,
    needs_latest,
    expected_optional,
):
    selected, reasons = select_agents(
        domain,
        intent,
        complexity,
        needs_latest,
    )

    assert selected == [
        "research",
        *expected_optional,
        "report",
    ]
    assert all(agent in reasons for agent in ("critic", "trend"))


def test_simple_explanation_skips_fact_verification_and_judging():
    selected, reasons = select_agents(
        "education",
        "explanation",
        "simple",
        False,
        "What is photosynthesis?",
    )

    assert selected == ["research", "report"]
    assert reasons["fact_verification"].startswith("skipped:")
    assert reasons["judge"].startswith("skipped:")


def test_conflicting_information_selects_verification_and_judging():
    selected, _ = select_agents(
        "general",
        "research",
        "moderate",
        False,
        "Why do sources disagree about this policy?",
    )

    assert selected == [
        "research",
        "critic",
        "fact_verification",
        "judge",
        "report",
    ]


def test_graph_executes_the_signed_plan_without_reanalyzing(monkeypatch):
    planned_analysis = {
        "normalized_query": "What is photosynthesis?",
        "domain": "education",
        "intent": "explanation",
        "selected_agents": [
            "research",
            "fact_verification",
            "judge",
            "report",
        ],
    }

    def unexpected_analysis(*_args, **_kwargs):
        raise AssertionError("The workflow should reuse its verified plan.")

    monkeypatch.setattr(
        research_graph,
        "analyze_query",
        unexpected_analysis,
    )
    result = research_graph.analyzer_node({
        "query": "What is photosynthesis?",
        "planned_analysis": planned_analysis,
        "trace": research_graph._init_trace(),
    })

    assert result["analysis"].selected_agents == planned_analysis["selected_agents"]
    assert result["trace"]["critic"]["selected"] is False
    assert result["trace"]["trend"]["selected"] is False


@pytest.mark.parametrize(
    ("model_flag", "query", "expected"),
    [
        (
            True,
            "Compare solar and wind energy for electricity generation, including tradeoffs.",
            False,
        ),
        (
            False,
            "What is agentic AI and how will it evolve in 2026?",
            True,
        ),
        (
            False,
            "What are the latest developments in agentic AI?",
            True,
        ),
    ],
)
def test_recency_requires_query_evidence(model_flag, query, expected):
    assert detect_recency(model_flag, query, 2026) is expected


def test_unselected_verification_and_judge_are_skipped_and_evidence_passes_through(
    monkeypatch,
):
    evidence = [{"id": "E1", "content": "A retrieved source passage."}]
    state = {
        "analysis": {"selected_agents": ["research", "report"]},
        "evidence": evidence,
        "query": "What is photosynthesis?",
        "domain": "education",
        "trace": research_graph._init_trace(),
    }

    def unexpected_call(*_args, **_kwargs):
        raise AssertionError("An unselected agent must not be run.")

    monkeypatch.setattr(
        research_graph,
        "run_fact_verification",
        unexpected_call,
    )
    monkeypatch.setattr(research_graph, "run_judge", unexpected_call)

    verified = research_graph.verification_node(state)
    state.update(verified)
    judged = research_graph.judge_node(state)

    assert verified["verification_results"]["execution_status"] == "not_selected"
    assert judged["accepted_evidence"] == evidence
    assert judged["trace"]["judge"]["status"] == research_graph.STATUS_SKIPPED


def test_research_without_evidence_is_not_marked_successful(monkeypatch):
    monkeypatch.setattr(
        research_graph,
        "run_research",
        lambda **_kwargs: {
            "evidence": [],
            "retrieval_metrics": {
                "retrieval_incomplete": False,
                "required_sources_missing": [],
            },
        },
    )
    state = {
        "query": "What is photosynthesis?",
        "domain": "education",
        "analysis": {
            "requires_web": True,
            "requires_documents": False,
        },
        "trace": research_graph._init_trace(),
    }

    result = research_graph.research_node(state)

    assert result["trace"]["research"]["succeeded"] is False
    assert result["trace"]["research"]["status"] == (
        research_graph.STATUS_INSUFFICIENT
    )


def test_verification_empty_result_is_reported_as_failed(monkeypatch):
    monkeypatch.setattr(
        research_graph,
        "run_fact_verification",
        lambda **_kwargs: {
            "execution_status": "failed",
            "overall_assessment": "The verifier returned no valid result.",
            "verified_claims": [],
            "contradicted_claims": [],
            "insufficient_evidence_claims": [],
        },
    )
    state = {
        "query": "What is photosynthesis?",
        "domain": "education",
        "analysis": {
            "selected_agents": ["research", "fact_verification", "report"],
        },
        "evidence": [{"id": "E1", "content": "A source passage."}],
        "trace": research_graph._init_trace(),
    }

    result = research_graph.verification_node(state)

    assert result["verification_results"]["execution_status"] == "failed"
    assert result["trace"]["fact_verification"]["succeeded"] is False
    assert result["trace"]["fact_verification"]["status"] == (
        research_graph.STATUS_FAILED
    )


def test_duplicate_freshness_records_are_resolved_conservatively():
    memory = {
        "freshness_results": [
            {"evidence_id": "E1", "status": "FRESH"},
            {"evidence_id": "e1", "status": "STALE"},
            {"evidence_id": "E2", "status": "FRESH"},
        ],
    }
    previous = [
        {"id": "e1"},
        {"id": "E2"},
    ]

    fresh, blockers = research_graph._freshness_per_item(memory, previous)

    assert fresh is False
    assert blockers == ["stale:e1"]


def test_judge_is_activated_when_verification_finds_conflicting_claims(
    monkeypatch,
):
    evidence = [
        {"id": "E1", "content": "Supporting source."},
        {"id": "E2", "content": "Conflicting source."},
    ]
    analysis = {
        "selected_agents": ["research", "fact_verification", "report"],
        "allocation_reasons": {},
    }
    state = {
        "analysis": analysis,
        "evidence": evidence,
        "verification_results": {
            "execution_status": "completed",
            "contradicted_claims": [{"claim": "Sources disagree."}],
        },
        "query": "What do the sources say?",
        "domain": "general",
        "trace": research_graph._init_trace(),
    }
    monkeypatch.setattr(
        research_graph,
        "run_judge",
        lambda **_kwargs: {
            "accepted_evidence_ids": ["E1"],
            "rejected_evidence_ids": ["E2"],
            "confidence": "high",
        },
    )

    result = research_graph.judge_node(state)

    assert analysis["selected_agents"][-1] == "judge"
    assert result["accepted_evidence"] == [evidence[0]]
    assert result["trace"]["judge"]["selected"] is True
    assert result["trace"]["judge"]["executed"] is True


def test_critic_feedback_requests_only_relevant_unsearched_dimensions():
    state = {
        "query": "How effective is climate adaptation for coastal communities in India?",
        "analysis": {
            "selected_agents": ["research", "critic", "report"],
            "requires_web": True,
            "subject_terms": ["climate adaptation", "coastal communities", "India"],
            "search_queries": ["climate adaptation evidence for coastal cities"],
        },
        "critic_results": {
            "needs_more_research": True,
            "follow_up_search_queries": [
                "climate adaptation outcomes for coastal communities in India",
                "unrelated semiconductor market forecast",
            ],
        },
        "trace": research_graph._init_trace(),
    }

    assert research_graph.route_after_critic(state) == "coverage"
    assert "follow_up_queries" not in state
    prepared = research_graph.coverage_prepare_node(state)
    assert prepared["follow_up_queries"] == [
        "climate adaptation outcomes for coastal communities in India",
    ]

    state["coverage_attempted"] = True
    assert research_graph.route_after_critic(state) == "skip_coverage"
    skipped = research_graph.coverage_skipped_node(state)
    assert skipped["trace"]["coverage"]["status"] == research_graph.STATUS_SKIPPED
    assert (
        skipped["trace"]["coverage"]["skip_reason"]
        == "bounded_coverage_retry_already_used"
    )


def test_critic_without_actionable_queries_marks_coverage_skipped():
    state = {
        "query": "What changed recently in renewable energy?",
        "analysis": {
            "selected_agents": ["research", "critic", "trend", "report"],
            "requires_web": True,
            "subject_terms": ["renewable energy"],
            "search_queries": ["recent renewable energy developments"],
        },
        "critic_results": {
            "needs_more_research": True,
            "follow_up_search_queries": [],
        },
        "trace": research_graph._init_trace(),
    }

    assert research_graph.route_after_critic(state) == "skip_coverage"
    skipped = research_graph.coverage_skipped_node(state)

    assert skipped["trace"]["coverage"]["status"] == research_graph.STATUS_SKIPPED
    assert skipped["trace"]["coverage"]["skip_reason"] == "no_valid_targeted_queries"


def test_coverage_retry_merges_new_sources_and_deduplicates_existing(
    monkeypatch,
):
    existing = [{
        "id": "E1",
        "evidence_id": "E1",
        "source_type": "web",
        "title": "Climate adaptation overview",
        "url": "https://example.org/adaptation",
        "content": "The original source passage.",
    }]
    captured = {}

    def fake_research(**kwargs):
        captured.update(kwargs)
        return {
            "evidence": [
                {
                    "id": "E1",
                    "source_type": "web",
                    "title": "Climate adaptation overview",
                    "url": "https://example.org/adaptation",
                    "venue": "Example Institute",
                    "content": "Duplicate source with additional provenance.",
                },
                {
                    "id": "E2",
                    "source_type": "web",
                    "title": "Regional coastal resilience findings",
                    "url": "https://example.org/coastal-resilience",
                    "content": "A new source about coastal resilience.",
                },
            ],
            "retrieval_metrics": {
                "sources": ["web"],
                "candidates_deduped": 2,
            },
        }

    monkeypatch.setattr(research_graph, "run_research", fake_research)
    state = {
        "query": "How effective is climate adaptation for coastal communities in India?",
        "domain": "general",
        "analysis": {
            "requires_web": True,
            "subject_terms": [
                "climate adaptation",
                "coastal communities",
                "India",
            ],
            "search_queries": [
                "climate adaptation evidence for coastal cities",
            ],
        },
        "critic_results": {
            "needs_more_research": True,
            "follow_up_search_queries": [
                "coastal adaptation outcomes in India",
            ],
        },
        "evidence": existing,
        "research": {
            "evidence": existing,
            "evidence_count": 1,
            "retrieval_metrics": {"sources": ["web"]},
        },
        "trace": research_graph._init_trace(),
    }
    state.update(research_graph.coverage_prepare_node(state))

    result = research_graph.coverage_research_node(state)

    assert [item["id"] for item in result["evidence"]] == ["E1", "E2"]
    assert result["evidence"][0]["venue"] == "Example Institute"
    assert result["coverage_added_count"] == 1
    assert result["coverage_attempted"] is True
    assert captured["search_queries_override"] == [
        "coastal adaptation outcomes in India",
    ]
    assert result["research"]["retrieval_metrics"]["coverage_passes"] == 1


def test_report_receives_no_evidence_when_judge_fails_closed(monkeypatch):
    evidence = [
        {"id": "E1", "title": "Source one", "content": "Relevant passage one."},
        {"id": "E2", "title": "Source two", "content": "Relevant passage two."},
    ]
    captured = {}

    def fake_report(**kwargs):
        captured.update(kwargs)
        return {
            "report_markdown": "A complete report.",
            "sources": [],
            "evidence_sufficient": False,
        }

    monkeypatch.setattr(research_graph, "generate_research_report", fake_report)
    state = {
        "query": "What do these sources explain?",
        "domain": "general",
        "evidence": evidence,
        "accepted_evidence": [],
        "judge_results": {"error": "Judge service unavailable", "fail_closed": True},
        "research": {"retrieval_metrics": {}},
        "trace": research_graph._init_trace(),
    }

    result = research_graph.report_node(state)

    assert captured["evidence"] == []
    assert result["trace"]["report"]["summary"]["evidence_provided"] == 0
    assert result["trace"]["report"]["summary"]["evidence_available"] == 2
    assert result["trace"]["report"]["summary"]["evidence_used"] == 0


def test_report_receives_only_judge_accepted_evidence(monkeypatch):
    evidence = [
        {"id": "E1", "title": "Accepted source", "content": "Accepted passage."},
        {"id": "E2", "title": "Rejected source", "content": "Rejected passage."},
    ]
    captured = {}

    def fake_report(**kwargs):
        captured.update(kwargs)
        return {
            "report_markdown": "A complete report.",
            "sources": [{"id": "E1", "cited": True}],
            "evidence_sufficient": True,
        }

    monkeypatch.setattr(research_graph, "generate_research_report", fake_report)
    state = {
        "query": "What do these sources explain?",
        "domain": "general",
        "evidence": evidence,
        "accepted_evidence": [evidence[0]],
        "judge_results": {"accepted_evidence_ids": ["E1"]},
        "research": {"retrieval_metrics": {}},
        "trace": research_graph._init_trace(),
    }

    result = research_graph.report_node(state)

    assert captured["evidence"] == [evidence[0]]
    assert result["trace"]["report"]["summary"]["evidence_provided"] == 1
    assert result["trace"]["report"]["summary"]["evidence_available"] == 2
