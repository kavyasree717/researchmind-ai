import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from app.services import query_analyzer, research_agent, web_search


def test_query_analysis_prompt_separates_definition_and_dated_searches(
    monkeypatch,
):
    query = "What is agentic AI and how has it evolved in 2026?"
    captured = {}
    response_data = {
        "normalized_query": query,
        "domain": "technology",
        "domain_evidence": ["agentic AI"],
        "intent": "trend_analysis",
        "intent_evidence": ["how has it evolved in 2026"],
        "requires_web": True,
        "requires_documents": False,
        "needs_latest": True,
        "complexity": "moderate",
        "selected_agents": [],
        "search_queries": [
            "agentic AI definition and how it works",
            "agentic AI developments in 2026",
            "agentic AI adoption trends in 2026",
        ],
        "research_focus": "Definition and 2026 developments of agentic AI",
        "suggested_sections": [
            "Agentic AI definition",
            "Agentic AI developments in 2026",
            "Agentic AI evidence gaps",
        ],
        "subject_terms": ["agentic AI"],
    }

    def fake_completion(**kwargs):
        captured["prompt"] = kwargs["messages"][1]["content"]
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(response_data),
                ),
            )],
        )

    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        fake_completion,
    )
    monkeypatch.setattr(
        query_analyzer,
        "semantic_scores",
        lambda *_args: ({}, {}),
    )
    monkeypatch.setattr(
        query_analyzer,
        "score_search_queries",
        lambda *_args: [],
    )

    query_analyzer.analyze_query(
        query,
        selected_domain="technology",
        use_web=True,
    )

    prompt = " ".join(captured["prompt"].split())
    assert "cover distinct requested aspects" in prompt
    assert "query_interpretation" in prompt
    assert "material_ambiguities" in prompt
    assert "missing_context" in prompt
    assert "evergreen definition/how-it-works query without a year" in prompt
    assert "accessible web sources" in prompt
    assert "scholarly_search_queries" not in prompt


def test_query_analyzer_normalizes_structured_query_objects(monkeypatch):
    query = "What are current teaching changes in education?"
    response_data = {
        "normalized_query": query,
        "domain": "education",
        "domain_evidence": ["education"],
        "intent": "trend_analysis",
        "intent_evidence": ["current"],
        "requires_web": True,
        "requires_documents": False,
        "needs_latest": True,
        "complexity": "moderate",
        "selected_agents": [],
        "search_queries": [
            {
                "query": "education teaching changes in 2026",
                "date_scope": "2026",
            },
        ],
        "research_focus": "Current changes in teaching",
        "query_interpretation": "The question asks about current teaching changes.",
        "material_ambiguities": ["The intended meaning of changes is unclear."],
        "missing_context": ["the applicable school system"],
        "assumptions": ["the user wants a general overview"],
        "research_dimensions": ["teaching changes"],
        "scope_constraints": [],
        "expected_answer_type": "Trend overview",
        "suggested_sections": ["Teaching changes"],
        "subject_terms": ["education", "teaching"],
    }

    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(response_data),
                ),
            )],
        ),
    )
    monkeypatch.setattr(
        query_analyzer,
        "semantic_scores",
        lambda *_args: ({}, {}),
    )
    monkeypatch.setattr(
        query_analyzer,
        "score_search_queries",
        lambda *_args: [],
    )

    planned = query_analyzer.analyze_query(
        query,
        selected_domain="education",
        use_web=True,
    )

    assert planned.analyzer_fallback is False
    assert planned.search_queries == ["education teaching changes in 2026"]
    assert not hasattr(planned, "scholarly_search_queries")
    assert planned.query_interpretation == response_data["query_interpretation"]
    assert planned.material_ambiguities == response_data["material_ambiguities"]
    assert planned.missing_context == response_data["missing_context"]
    assert planned.assumptions == response_data["assumptions"]


def test_query_plan_preserves_dimensions_and_explicit_scope(monkeypatch):
    query = (
        "What effects did drought policy have on smallholder farmers "
        "in Kenya from 2018 to 2024?"
    )
    analysis = query_analyzer.QueryAnalysis(
        normalized_query=query,
        domain="economics",
        intent="research",
        complexity="complex",
        subject_terms=["drought policy", "smallholder farmers", "Kenya"],
        search_queries=[
            "drought policy outcomes in Kenya",
            "smallholder farmer adaptation in Kenya",
            "drought response implementation in Kenya 2018 to 2024",
            "drought policy evidence for Kenya farmers 2018 2024",
        ],
        research_dimensions=[
            "drought policy outcomes",
            "smallholder farmers in Kenya",
        ],
        scope_constraints=["Kenya", "2018 to 2024"],
        expected_answer_type="Causal explanation",
    )
    monkeypatch.setattr(
        query_analyzer,
        "semantic_scores",
        lambda *_args: ({}, {}),
    )
    monkeypatch.setattr(
        query_analyzer,
        "score_search_queries",
        lambda *_args: [],
    )

    planned = query_analyzer._finalize(analysis, query, datetime.now().year)

    assert planned.research_dimensions == [
        "drought policy outcomes",
        "smallholder farmers in Kenya",
    ]
    assert planned.scope_constraints == ["Kenya", "2018 to 2024"]
    assert planned.expected_answer_type == "Causal explanation"
    assert len(planned.search_queries) == 4


def test_evolution_query_plans_historical_and_current_research(monkeypatch):
    query = "How has quantum physics evolved from its origins to current trends?"
    analysis = query_analyzer.QueryAnalysis(
        normalized_query=query,
        domain="scientific_research",
        intent="research",
        complexity="simple",
        subject_terms=["quantum physics"],
        search_queries=["quantum physics evolution timeline"],
        research_dimensions=["quantum physics developments"],
    )
    monkeypatch.setattr(
        query_analyzer,
        "semantic_scores",
        lambda *_args: ({}, {}),
    )
    monkeypatch.setattr(
        query_analyzer,
        "score_search_queries",
        lambda *_args: [],
    )

    planned = query_analyzer._finalize(analysis, query, 2026)

    assert planned.intent == "historical_review"
    assert planned.needs_latest is True
    assert planned.expected_answer_type == (
        "chronological development from past milestones to current trends"
    )
    assert len(planned.search_queries) >= 2
    assert any("timeline" in item or "evolution" in item for item in planned.search_queries)
    assert any("2026" in item for item in planned.search_queries)
    assert any("historical" in item for item in planned.research_dimensions)
    assert any("current state" in item for item in planned.research_dimensions)
    assert "trend" in planned.selected_agents


def test_new_in_query_is_current_trend_analysis():
    query = "What new in quantum physics?"

    intent, _ = query_analyzer.discourse_intent(query)
    queries, _ = query_analyzer.validate_search_queries(
        ["quantum physics emerging directions"],
        ["quantum physics"],
        query,
        intent,
        2026,
        limit=1,
    )

    assert intent == "trend_analysis"
    assert query_analyzer.detect_recency(False, query, 2026) is True
    assert len(queries) == 1
    assert "2026" in queries[0]


def test_time_filter_applies_only_to_time_bound_search_queries():
    assert research_agent._time_range_for_search_query(
        "agentic AI definition and how it works",
        "year",
    ) is None
    assert research_agent._time_range_for_search_query(
        "agentic AI developments in 2026",
        "year",
    ) == "year"


def test_web_search_uses_free_wikipedia_and_google_news_without_an_api_key(monkeypatch):
    captured = {}

    def fake_wiki(query, max_results=4):
        captured["wiki_query"] = query
        return [{
            "title": "Official policy overview - Wikipedia",
            "url": "https://en.wikipedia.org/wiki/Official_policy",
            "raw_content": "A detailed encyclopedic overview of the policy framework " * 4,
            "score": 0.85,
            "published_date": None,
        }]

    def fake_news(query, max_results=5, time_range=None):
        captured["news_time_range"] = time_range
        captured["news_max"] = max_results
        return [{
            "title": "Official policy update 2026",
            "url": "https://example.gov/policy-update",
            "raw_content": "A detailed current news update on policy implementation " * 4,
            "score": 0.80,
            "published_date": "2026-01-02",
        }]

    monkeypatch.setattr(web_search, "search_wikipedia", fake_wiki)
    monkeypatch.setattr(web_search, "search_google_news_rss", fake_news)
    monkeypatch.setattr(web_search.settings, "tavily_api_key", "")

    results = web_search.search_web(
        "Telangana policy implementation 2026",
        max_results=5,
        time_range="year",
    )

    assert len(results) == 2
    urls = {item["url"] for item in results}
    assert "https://example.gov/policy-update" in urls
    assert "https://en.wikipedia.org/wiki/Official_policy" in urls
    assert captured["news_time_range"] == "year"


@pytest.mark.parametrize(
    ("query", "intent", "subject_terms", "web_query"),
    [
        (
            "What is photosynthesis and how does it work?",
            "explanation",
            ["photosynthesis"],
            "photosynthesis process light energy",
        ),
        (
            "What are the latest developments in battery recycling?",
            "trend_analysis",
            ["battery recycling"],
            "battery recycling latest developments",
        ),
        (
            "How does CRISPR affect crop disease resistance?",
            "research",
            ["CRISPR", "crop disease resistance"],
            "CRISPR crop disease resistance study",
        ),
        (
            "Compare solar and wind power tradeoffs.",
            "comparison",
            ["solar", "wind power"],
            "solar wind power storage tradeoffs",
        ),
    ],
)
def test_search_planning_preserves_queries_across_research_intents(
    query,
    intent,
    subject_terms,
    web_query,
):
    current_year = datetime.now().year
    web_queries, _ = query_analyzer.validate_search_queries(
        [web_query],
        subject_terms,
        query,
        intent,
        current_year,
    )
    expected_queries = (
        [f"{web_query} {current_year}", web_query]
        if intent == "trend_analysis"
        else [web_query]
    )
    assert web_queries == expected_queries


def test_search_plan_removes_near_duplicate_angles_but_keeps_distinct_ones():
    queries, rejected = query_analyzer.validate_search_queries(
        [
            "solar power grid storage tradeoffs",
            "storage tradeoffs for solar power grid",
            "solar power intermittency patterns",
        ],
        ["solar power"],
        "Compare solar power storage and intermittency tradeoffs.",
        "comparison",
        datetime.now().year,
    )

    assert queries == [
        "solar power grid storage tradeoffs",
        "solar power intermittency patterns",
    ]
    assert rejected == [{
        "query": "storage tradeoffs for solar power grid",
        "reason": "duplicate or near-duplicate research angle",
    }]


def test_job_example_does_not_trigger_topic_specific_search_planning(monkeypatch):
    query = "What are the best jobs to apply now a days?"
    web_query = "jobs and career market current information"
    analysis = query_analyzer.QueryAnalysis(
        normalized_query=query,
        domain="general",
        intent="research",
        complexity="simple",
        search_queries=[web_query],
        subject_terms=["jobs", "careers", "employment"],
    )
    monkeypatch.setattr(query_analyzer, "semantic_scores", lambda *_args: ({}, {}))
    monkeypatch.setattr(query_analyzer, "score_search_queries", lambda *_args: [])

    planned = query_analyzer._finalize(
        analysis,
        query,
        datetime.now().year,
    )

    assert planned.intent == "explanation"
    assert planned.domain == "general"
    assert planned.needs_latest is True
    assert planned.search_queries == [web_query]
def test_unambiguous_query_field_terms_correct_semantic_domain_drift():
    query = "What are the best jobs to apply for today?"

    domain, _, resolution, _ = query_analyzer.resolve_domain(
        "technology",
        [],
        query,
        dom_scores={"technology": 0.28, "economics": 0.18},
    )

    assert domain == "general"
    assert resolution == "neutral_fallback"


def test_explicit_terms_for_multiple_fields_leave_domain_resolution_ambiguous():
    query = "What are the best jobs in technology?"

    domain, _, resolution, _ = query_analyzer.resolve_domain(
        "technology",
        [],
        query,
        dom_scores={"technology": 0.28, "economics": 0.18},
    )

    assert domain == "technology"
    assert resolution == "detected_lexical"


def test_semantically_relevant_source_survives_lexical_subject_mismatch(
    monkeypatch,
):
    source = {
        "source_type": "web",
        "title": "Plant energy mechanisms",
        "url": "https://example.org/plant-energy",
        "content": (
            "Light-driven carbon fixation transfers captured energy into "
            "chemical bonds, supporting the formation of sugars from water "
            "and carbon dioxide in green plants."
        ),
    }

    monkeypatch.setattr(
        research_agent,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(
        research_agent,
        "_collect_web",
        lambda *_args: (
            [dict(source)],
            {
                "queries_attempted": 1,
                "queries_failed": 0,
                "failures": [],
                "partially_degraded": False,
                "candidates": 1,
            },
        ),
    )
    monkeypatch.setattr(
        research_agent,
        "_collect_academic",
        lambda *_args: ([], {"queries_attempted": 1, "candidates": 0}),
    )
    monkeypatch.setattr(
        research_agent,
        "_collect_domain",
        lambda *_args: ([], {"queries_attempted": 1, "candidates": 0, "providers_used": []}),
    )
    result = research_agent.run_research(
        query="How do plants store captured light energy?",
        domain="scientific_research",
        user=None,
        db=None,
        use_web=True,
        use_documents=False,
        analysis_result={
            "domain": "scientific_research",
            "intent": "explanation",
            "requires_web": True,
            "requires_documents": False,
            "needs_latest": False,
            "subject_terms": ["photosynthesis"],
            "search_queries": ["photosynthesis energy conversion"],
            "selected_agents": ["research", "report"],
        },
    )

    assert result["evidence_count"] == 1
    assert result["evidence"][0]["title"] == "Plant energy mechanisms"


def test_current_retrieval_keeps_relevance_ahead_of_freshness():
    candidates = [
        {
            "source_type": "scholarly",
            "title": "Older labor market study",
            "url": "https://doi.org/10.1000/example",
            "published_date": f"{datetime.now().year - 3}-01-01",
            "venue": "Labor Economics Journal",
            "subject_score": 0.95,
        },
        {
            "source_type": "web",
            "title": "Current hiring outlook",
            "url": "https://example.org/hiring-outlook",
            "published_date": f"{datetime.now().year}-01-01",
            "subject_score": 0.55,
        },
    ]

    ranked = research_agent.rank_candidates(
        candidates,
        needs_latest=True,
        current_year=datetime.now().year,
        domain="economics",
    )

    assert ranked[0]["title"] == "Older labor market study"


def test_current_retrieval_uses_freshness_within_a_relevance_band():
    current_year = datetime.now().year
    candidates = [
        {
            "source_type": "web",
            "title": "Older overview",
            "url": "https://example.org/older",
            "published_date": f"{current_year - 3}-01-01",
            "subject_score": 0.7,
        },
        {
            "source_type": "web",
            "title": "Recent overview",
            "url": "https://example.org/recent",
            "published_date": f"{current_year}-01-01",
            "subject_score": 0.7,
        },
    ]

    ranked = research_agent.rank_candidates(
        candidates,
        needs_latest=True,
        current_year=current_year,
        domain="general",
    )

    assert ranked[0]["title"] == "Recent overview"
