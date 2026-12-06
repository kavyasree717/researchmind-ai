import json
from types import SimpleNamespace

import pytest

from app.services import report_agent

_audit_report_citations = report_agent._audit_report_citations


SOURCE_CONTENT = (
    "Agentic AI systems can plan sequences of actions, use tools, and "
    "complete multi-step tasks. They can observe feedback from each action "
    "and adjust a later step when the result differs from the intended goal. "
    "The source describes these systems as an emerging approach to software "
    "that coordinates several tasks rather than responding to one prompt."
)
VERIFIED_CLAIM = (
    "Agentic AI systems can plan sequences of actions, use tools, "
    "and complete multi-step tasks."
)


@pytest.fixture(autouse=True)
def isolate_report_citation_audit(monkeypatch):
    def accept_supplied_citations(
        explanation,
        key_points,
        conclusion,
        uncertainties,
        _sources,
    ):
        return {
            "explanation": explanation,
            "key_points": key_points,
            "conclusion": conclusion,
            "uncertainties": uncertainties,
            "citation_support_status": "completed",
            "unsupported_statement_count": 0,
            "redundant_statement_count": 0,
        }

    monkeypatch.setattr(
        report_agent,
        "_audit_report_citations",
        accept_supplied_citations,
    )


def _generate(
    monkeypatch,
    generated,
    source_content=SOURCE_CONTENT,
    sources=None,
    return_prompts=False,
    research_results=None,
    agent_context=None,
    query="What is agentic AI and how does it work?",
    analysis=None,
):
    captured = {}
    responses = generated if isinstance(generated, list) else [generated]

    def fake_request(prompt):
        captured["prompt"] = prompt
        captured.setdefault("prompts", []).append(prompt)
        if len(responses) > 1:
            return responses.pop(0)
        return responses[0]

    monkeypatch.setattr(
        report_agent,
        "request_report_json",
        fake_request,
    )
    context = agent_context or {}
    evidence = sources or [{
        "id": "E1",
        "source_type": "web",
        "title": "Agentic AI overview",
        "url": "https://example.org/agentic-ai",
        "published_date": "2025-03-01",
        "venue": "Example Research",
        "content": source_content,
    }]
    result = report_agent.generate_research_report(
        query=query,
        domain="technology",
        evidence=evidence,
        critic_results=context.get("critic_results", {}),
        trend_results=context.get("trend_results", {}),
        verification_results=context.get("verification_results") or {
            "verified_claims": [{
                "claim": VERIFIED_CLAIM,
                "supporting_evidence_ids": ["E1"],
                "confidence": "moderate",
            }],
            "insufficient_evidence_claims": [],
        },
        judge_results=context.get("judge_results") or {"accepted_count": 1},
        analysis=analysis or context.get("analysis", {}),
        research_results=research_results or context.get("research_results"),
    )
    return result, captured["prompts"] if return_prompts else captured["prompt"]


def _rich_sources():
    return [
        {
            "id": f"E{index}",
            "source_type": "scholarly",
            "title": f"Agentic AI evidence strand {index}",
            "url": f"https://example.org/agentic-ai/{index}",
            "published_date": "2025-03-01",
            "venue": "Example Research",
            "content": (
                f"{SOURCE_CONTENT} Strand {index} examines a distinct "
                "dimension of planning, tool selection, feedback, and "
                "evaluation in multi-step systems. "
            ) * 3,
        }
        for index in range(1, 4)
    ]


def test_report_prompt_includes_full_passage_and_requests_developed_prose(
    monkeypatch,
):
    _, prompt = _generate(
        monkeypatch,
        {
            "title": "Understanding Agentic AI",
            "explanation": ["A cited explanation paragraph [E1]."],
            "key_points": ["Agentic systems plan tasks [E1]."],
            "conclusion": "A cited conclusion [E1].",
            "uncertainties": [],
        },
    )

    assert SOURCE_CONTENT in prompt
    assert "Evidence is limited" in prompt
    assert "do not pad to meet it" in prompt
    assert "up to 2 distinct insights" in prompt
    assert "QUERY INTERPRETATION AND SCOPE" in prompt
    assert "dangling attributions" in prompt
    assert "citations must appear at the end" in prompt.casefold()
    assert "do not use weak or unclassified sources" in prompt.casefold()
    assert "every key insight must be a distinct finding" in prompt.casefold()
    assert "sources from across the retrieved pool" in prompt.casefold()
    assert "use background knowledge to clarify the explanation" in prompt.casefold()
    assert "do not use it as evidence for key insights" in prompt.casefold()
    assert "synthesize insights from both retrieved source evidence and general background" not in prompt.casefold()
    assert "Published: 2025-03-01" in prompt
    assert "verification status is a supporting signal" in prompt.casefold()


def test_report_depth_targets_keep_the_standard_report_structure():
    sparse = report_agent._report_targets(
        {"research_plan": {"complexity": "simple"}},
        claims_count=1,
        source_count=1,
        source_word_count=100,
    )
    rich = report_agent._report_targets(
        {
            "research_plan": {
                "intent": "analysis",
                "complexity": "complex",
                "research_dimensions": ["scope", "mechanism", "risks", "impact"],
            },
        },
        claims_count=8,
        source_count=3,
        source_word_count=900,
    )

    assert sparse == {
        "paragraphs": 2,
        "words": 180,
        "insights": 2,
        "insight_sources": 0,
        "evidence_rich": False,
        "insight_target_required": False,
    }
    assert rich == {
        "paragraphs": 5,
        "words": 600,
        "insights": 15,
        "insight_sources": 3,
        "evidence_rich": True,
        "insight_target_required": True,
    }


def test_current_plural_policy_query_targets_fifteen_without_evidence_padding():
    targets = report_agent._report_targets(
        {
            "research_question": (
                "What new legal policies were implemented in 2026 in Telangana?"
            ),
            "research_plan": {
                "intent": "trend_analysis",
                "needs_latest": True,
                "complexity": "moderate",
                "research_dimensions": [
                    "enacted laws",
                    "effective dates",
                    "implementation status",
                ],
            },
        },
        claims_count=4,
        source_count=2,
        source_word_count=300,
    )

    assert targets["insights"] == 15
    assert targets["insight_sources"] == 2
    assert targets["insight_target_required"] is True
    assert targets["evidence_rich"] is False


def test_current_information_query_reaches_report_depth_target(monkeypatch):
    result, prompt = _generate(
        monkeypatch,
        {
            "title": "Recent Quantum Physics Developments",
            "explanation": ["A source-supported explanation [E1]."],
            "key_points": ["A distinct source-supported finding [E1]."],
            "conclusion": "The evidence supports this conclusion [E1].",
            "uncertainties": [],
        },
        query="What is new in quantum physics?",
        analysis={"intent": "research", "complexity": "simple"},
    )

    assert "Target 15–20 distinct insights" in prompt
    assert result["evidence_status"]["insight_target"] == 15
    assert result["research_question"] == "What is new in quantum physics?"


def test_evolution_report_prompt_requires_past_to_present_chronology(monkeypatch):
    _, prompt = _generate(
        monkeypatch,
        {
            "title": "How Solar Energy Evolved",
            "explanation": ["A source-supported explanation [E1]."],
            "key_points": ["A distinct source-supported finding [E1]."],
            "conclusion": "The evidence supports this conclusion [E1].",
            "uncertainties": [],
        },
        query="How has solar energy evolved?",
        analysis={
            "intent": "historical_review",
            "needs_latest": True,
            "complexity": "moderate",
            "research_dimensions": [
                "historical stages and key transitions in solar energy",
                "current state and emerging trends in solar energy",
            ],
        },
    )

    assert "chronologically from the earliest evidence-supported stage" in prompt
    assert "distinguish early foundations" in prompt


def test_broad_report_source_coverage_targets_trusted_sources_only():
    targets = report_agent._report_targets(
        {
            "research_question": "What new developments are there?",
            "research_plan": {
                "intent": "trend_analysis",
                "needs_latest": True,
                "complexity": "moderate",
            },
        },
        claims_count=8,
        source_count=7,
        source_word_count=1400,
        trusted_source_count=2,
    )

    assert targets["insights"] == 18
    assert targets["insight_sources"] == 2


def test_unclassified_sources_do_not_satisfy_trusted_insight_coverage():
    targets = {
        "paragraphs": 3,
        "words": 260,
        "insights": 2,
        "insight_sources": 2,
        "evidence_rich": False,
        "insight_target_required": True,
    }

    issues = report_agent._report_quality_issues(
        ["An explanation with enough detail."],
        ["A distinct finding [E3].", "Another distinct finding [E4]."],
        "A conclusion that adds synthesis.",
        targets,
        [],
        trusted_source_ids={"E1", "E2"},
    )

    assert "insight_source_coverage_not_met" in issues


def test_cleanup_removes_dangling_attribution_phrases():
    assert report_agent._clean_statement_text(
        "According to, AI reshapes work [E1]."
    ) == "AI reshapes work."
    assert report_agent._clean_statement_text(
        "Furthermore, notes that scientists observed a transition."
    ) == "scientists observed a transition."
    assert report_agent._clean_statement_text(
        "Additionally, reports on the development of new materials."
    ) == ""


def test_report_source_records_keep_all_sources_returned_by_retrieval():
    evidence = [
        {
            "id": f"E{index}",
            "title": f"Source {index}",
            "url": f"https://example.org/source/{index}",
            "content": (
                f"Independent source number {index} provides distinct "
                "evidence about the effects of automation on workers."
            ),
        }
        for index in range(1, 26)
    ]

    sources = report_agent._source_records(evidence)

    assert len(sources) == 25
    assert sources[-1]["id"] == "E25"


def test_bullet_only_text_is_not_accepted_as_an_insight():
    assert report_agent._unique_points(["•"], {"E1"}) == []
    assert report_agent._unique_points(["• A supported insight [E1]."], {"E1"}) == [
        "A supported insight [E1].",
    ]


def test_short_broad_report_exposes_unmet_insight_target_without_filler():
    targets = {
        "paragraphs": 3,
        "words": 260,
        "insights": 15,
        "evidence_rich": False,
        "insight_target_required": True,
    }

    issues = report_agent._report_quality_issues(
        ["A source-supported explanation."],
        ["One distinct finding [E1]."],
        "The evidence establishes one finding.",
        targets,
        [],
    )

    assert "insight_target_not_met_without_padding" in issues
    assert any(
        "15–20 insight target was not met" in note
        for note in report_agent._validation_notes(issues)
    )


def test_report_requires_insights_to_use_multiple_available_sources():
    targets = {
        "paragraphs": 3,
        "words": 260,
        "insights": 15,
        "insight_sources": 3,
        "evidence_rich": False,
        "insight_target_required": True,
    }

    issues = report_agent._report_quality_issues(
        ["A source-supported explanation [E1]."],
        ["A distinct finding from one source [E1]."],
        "The sources establish a finding [E1].",
        targets,
        [],
    )

    assert "insight_source_coverage_not_met" in issues


def test_repair_keeps_more_supported_insights_and_source_coverage(monkeypatch):
    initial_points = [
        "Planning strategies organize dependent steps [E1].",
        "Tool selection determines access to external resources [E1].",
        "Feedback signals can revise later actions [E1].",
        "Memory preserves useful state across tasks [E1].",
        "Monitoring can detect execution errors early [E1].",
        "Evaluation compares outcomes against stated goals [E1].",
    ]
    repaired_points = [
        *initial_points,
        "Fallback procedures maintain progress after service failures [E2].",
    ]
    initial = {
        "title": "Agentic AI research",
        "explanation": ["A source-supported explanation [E1]."],
        "key_points": initial_points,
        "conclusion": "The evidence establishes these findings [E1].",
        "uncertainties": [],
    }
    repaired = {
        **initial,
        "key_points": repaired_points,
    }

    result, prompts = _generate(
        monkeypatch,
        [initial, repaired],
        sources=_rich_sources(),
        return_prompts=True,
        agent_context={
            "analysis": {
                "intent": "analysis",
                "complexity": "complex",
                "research_dimensions": ["an uncovered dimension"],
            },
        },
    )

    assert len(prompts) == 2
    assert "source IDs not yet used" in prompts[1]
    assert result["key_points"] == repaired_points
    assert result["evidence_status"]["insights_provided"] == 7
    assert result["evidence_status"]["insight_sources_used"] == 2


def test_citation_audit_removes_semantically_redundant_key_insights(
    monkeypatch,
):
    key_points = [
        "AI changes tasks within jobs before whole roles disappear [E1].",
        "AI affects tasks before entire job titles disappear [E2].",
        "Women face higher automation risk than men [E3].",
    ]
    response_content = {
        "decisions": [
            {
                "statement_index": 0,
                "classification": "source_supported",
                "supported_source_ids": ["E1"],
                "redundant": False,
            },
            {
                "statement_index": 1,
                "classification": "source_supported",
                "supported_source_ids": ["E2"],
                "redundant": True,
            },
            {
                "statement_index": 2,
                "classification": "source_supported",
                "supported_source_ids": ["E3"],
                "redundant": False,
            },
        ],
    }
    monkeypatch.setattr(
        report_agent,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(response_content),
                ),
            )],
        ),
    )

    audited = _audit_report_citations(
        explanation=[],
        key_points=key_points,
        conclusion="",
        uncertainties=[],
        sources=_rich_sources(),
    )

    assert audited["key_points"] == [key_points[0], key_points[2]]
    assert audited["redundant_statement_count"] == 1


def test_clean_audited_key_insights_excludes_uncited_background():
    context_point = "Context: automation affects tasks in different ways."
    supported_point = "Automation exposure differs by occupation [E1]."

    cleaned, _ = report_agent._clean_audited_content(
        {
            "explanation": ["A general explanation."],
            "key_points": [context_point, supported_point],
            "conclusion": "The evidence shows different exposure [E1].",
            "uncertainties": [],
        },
        {"E1"},
    )

    assert cleaned["key_points"] == [supported_point]


def test_under_supported_broad_report_reports_its_shortfall(monkeypatch):
    result, prompts = _generate(
        monkeypatch,
        {
            "title": "Current policy developments",
            "explanation": ["A source-supported explanation [E1]."],
            "key_points": ["One distinct finding [E1]."],
            "conclusion": "The evidence supports one finding [E1].",
            "uncertainties": [],
        },
        return_prompts=True,
        agent_context={
            "analysis": {
                "intent": "trend_analysis",
                "complexity": "moderate",
                "needs_latest": True,
                "research_dimensions": [
                    "enacted changes",
                    "effective dates",
                    "implementation status",
                    "affected groups",
                ],
            },
        },
    )

    assert len(prompts) == 2
    assert result["evidence_status"]["insight_target"] == 15
    assert result["evidence_status"]["insights_provided"] == 1
    assert result["evidence_status"]["insight_target_met"] is False
    assert any(
        "15–20 insight target was not met" in note
        for note in result["evidence_status"]["validation_notes"]
    )
    assert not any(
        "15–20 insight target was not met" in note
        for note in result["uncertainties"]
    )


def test_policy_status_and_its_evidence_reach_report_instructions():
    source = {
        "id": "E1",
        "source_type": "web",
        "title": "Official implementation update",
        "url": "https://example.gov/program",
        "content": "The program began operating in local offices in January.",
        "tier": "primary",
        "retrieved_for_queries": ["program implementation"],
    }
    claims = report_agent._verified_claims(
        {
            "verified_claims": [{
                "claim": "The program is operating.",
                "supporting_evidence_ids": ["E1"],
                "development_status": "implemented",
                "status_evidence_ids": ["E1"],
            }],
        },
        [source],
    )

    prompt = report_agent._build_report_prompt(
        "Which government programs were implemented?",
        "government_policy",
        [source],
        claims,
        [],
        {"research_plan": {"needs_latest": True}},
        [],
    )

    assert "development status: implemented" in prompt
    assert "status evidence: E1" in prompt
    assert "rollout or operation" in " ".join(prompt.split())


def test_simple_query_prompt_keeps_standard_targets_without_encouraging_padding(
    monkeypatch,
):
    _, prompt = _generate(
        monkeypatch,
        {
            "title": "Agentic AI",
            "explanation": ["A concise source-grounded explanation [E1]."],
            "key_points": ["One useful distinction [E1]."],
            "conclusion": "A concise answer [E1].",
            "uncertainties": [],
        },
        agent_context={
            "analysis": {
                "complexity": "simple",
                "research_dimensions": ["agentic AI"],
            },
        },
    )

    flattened_prompt = " ".join(prompt.split())
    assert "about 2 substantial, connected paragraphs" in flattened_prompt
    assert "up to 2 distinct insights" in flattened_prompt
    assert "do not pad to meet it" in flattened_prompt


def test_report_prompt_receives_plan_retrieval_and_agent_analysis(monkeypatch):
    _, prompt = _generate(
        monkeypatch,
        {
            "title": "Agentic AI research",
            "explanation": ["A developed explanation [E1]."],
            "key_points": [],
            "conclusion": "A conclusion [E1].",
            "uncertainties": [],
        },
        research_results={
            "evidence_count": 1,
            "selected_agents": ["research", "critic", "trend", "report"],
            "retrieval_metrics": {"sources": ["web"]},
        },
        agent_context={
            "analysis": {
                "intent": "trend_analysis",
                "research_focus": "recent agentic AI developments",
            },
            "critic_results": {
                "overall_assessment": "The evidence has geographic limitations.",
            },
            "trend_results": {
                "emerging_patterns": ["Tool use across multi-step workflows"],
            },
            "verification_results": {
                "overall_assessment": "The source supports the core mechanism.",
                "verified_claims": [{
                    "claim": "Systems use tools to complete tasks.",
                    "supporting_evidence_ids": ["E1"],
                }],
            },
            "judge_results": {
                "unresolved_conflicts": ["Deployment outcomes vary by setting."],
            },
        },
    )

    assert "recent agentic AI developments" in prompt
    assert '"retrieval_metrics"' in prompt
    assert "web" in prompt
    assert "geographic limitations" in prompt
    assert "Tool use across multi-step workflows" in prompt
    assert "scholarly_search_queries" not in prompt
    assert "Deployment outcomes vary by setting." in prompt
    assert "evidence_count" in prompt


def test_report_synthesizes_source_passages_without_verified_claims(monkeypatch):
    report, prompt = _generate(
        monkeypatch,
        {
            "title": "Agentic AI research",
            "explanation": ["A source-grounded explanation [E1]."],
            "key_points": [],
            "conclusion": "A source-grounded conclusion [E1].",
            "uncertainties": [],
        },
        agent_context={
            "verification_results": {
                "verified_claims": [],
                "execution_status": "not_selected",
                "overall_assessment": "No claim was independently verified.",
            },
            "trend_results": {
                "emerging_patterns": ["Tool use across multi-step workflows"],
            },
        },
    )

    flattened_prompt = " ".join(prompt.split()).casefold()
    assert SOURCE_CONTENT.casefold() in flattened_prompt
    assert "verification status is a supporting signal" in flattened_prompt
    assert "source-anchored findings" in flattened_prompt
    assert "tool use across multi-step workflows" in flattened_prompt
    assert report["evidence_status"]["verified_claims"] == 0
    assert report["evidence_status"]["source_anchored_claims"] > 0
    assert report["evidence_status"]["verification_status"] == "not_selected"


def test_verified_paraphrase_is_not_rejected_by_lexical_overlap_heuristic():
    claims = report_agent._verified_claims(
        {
            "verified_claims": [
                {
                    "claim": (
                        "Photosynthetic systems convert captured light "
                        "into carbohydrates."
                    ),
                    "supporting_evidence_ids": ["E1"],
                },
                {
                    "claim": "This claim names a missing source.",
                    "supporting_evidence_ids": ["E99"],
                },
            ],
        },
        [{
            "id": "E1",
            "content": (
                "Green leaves transform incident radiation into chemical "
                "potential stored in sugars."
            ),
        }],
    )

    assert claims == [{
        "claim": (
            "Photosynthetic systems convert captured light "
            "into carbohydrates."
        ),
        "supporting_evidence_ids": ["E1"],
        "confidence": "moderate",
    }]


def test_citation_audit_filters_unsupported_ids_and_keeps_context(monkeypatch):
    response_content = {
        "decisions": [
            {
                "statement_index": 0,
                "classification": "source_supported",
                "supported_source_ids": ["E1"],
            },
            {
                "statement_index": 1,
                "classification": "unsupported",
                "supported_source_ids": [],
            },
            {
                "statement_index": 2,
                "classification": "background_context",
                "supported_source_ids": [],
            },
            {
                "statement_index": 3,
                "classification": "source_supported",
                "supported_source_ids": ["E1"],
            },
            {
                "statement_index": 4,
                "classification": "unsupported",
                "supported_source_ids": [],
            },
            {
                "statement_index": 5,
                "classification": "unsupported",
                "supported_source_ids": [],
            },
        ],
    }
    monkeypatch.setattr(
        report_agent,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(response_content),
                ),
            )],
        ),
    )

    result = _audit_report_citations(
        explanation=[
            "The passage describes light capture [E1]. "
            "An unsupported extension appears here [E2]. "
            "For context, plants store energy in chemical bonds."
        ],
        key_points=["The source explains light capture [E1]."],
        conclusion="An unsupported conclusion is attached [E2].",
        uncertainties=["An unsupported uncertainty statement [E2]."],
        sources=[
            {
                "id": "E1",
                "title": "Photosynthesis",
                "url": "https://example.org/photosynthesis",
                "source_type": "scholarly",
                "published_date": "2024-01-01",
                "content": "The passage describes light capture by plants.",
            },
            {
                "id": "E2",
                "title": "Unrelated source",
                "url": "https://example.org/unrelated",
                "source_type": "web",
                "published_date": None,
                "content": "The passage discusses an unrelated topic.",
            },
        ],
    )

    assert result["citation_support_status"] == "completed"
    assert result["unsupported_statement_count"] == 3
    assert result["explanation"] == [
        "The passage describes light capture [E1]. "
        "Plants store energy in chemical bonds."
    ]
    assert result["key_points"] == ["The source explains light capture [E1]."]
    assert result["conclusion"] == ""
    assert result["uncertainties"] == []


def test_failed_citation_audit_drops_cited_statements_but_keeps_context(
    monkeypatch,
):
    monkeypatch.setattr(
        report_agent,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        ),
    )

    result = _audit_report_citations(
        explanation=[
            "A claim with a citation [E1]. "
            "This concept has a basic mechanism. "
            "For context, this concept has a basic mechanism."
        ],
        key_points=[],
        conclusion="",
        uncertainties=[],
        sources=[{
            "id": "E1",
            "title": "Source",
            "url": "https://example.org/source",
            "source_type": "web",
            "published_date": None,
            "content": "A source passage.",
        }],
    )

    assert result["citation_support_status"] == "failed"
    assert result["unsupported_statement_count"] == 1
    assert result["explanation"] == [
        "This concept has a basic mechanism.",
    ]


def test_citation_audit_adds_source_id_to_supported_uncited_statement(
    monkeypatch,
):
    monkeypatch.setattr(
        report_agent,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({
                        "decisions": [{
                            "statement_index": 0,
                            "classification": "source_supported",
                            "supported_source_ids": ["E1"],
                        }],
                    }),
                ),
            )],
        ),
    )

    result = _audit_report_citations(
        explanation=["The study reports a result."],
        key_points=[],
        conclusion="",
        uncertainties=[],
        sources=[{
            "id": "E1",
            "title": "Study",
            "url": "https://example.org/study",
            "source_type": "scholarly",
            "published_date": "2025-01-01",
            "content": "The study reports the stated result.",
        }],
    )

    assert result["explanation"] == ["The study reports a result [E1]."]
    assert result["citation_support_status"] == "completed"


def test_generated_report_uses_citation_audit_before_building_references(
    monkeypatch,
):
    monkeypatch.setattr(
        report_agent,
        "_audit_report_citations",
        _audit_report_citations,
    )

    def fake_audit_completion(**kwargs):
        prompt = kwargs["messages"][1]["content"]
        statements_text = prompt.split("STATEMENTS:\n", 1)[1].split(
            "\n\nSOURCES:",
            1,
        )[0]
        statements = json.loads(statements_text)
        decisions = [
            {
                "statement_index": item["statement_index"],
                "classification": (
                    "unsupported"
                    if "unsupported assertion" in item["statement"].casefold()
                    else "source_supported"
                ),
                "supported_source_ids": (
                    []
                    if "unsupported assertion" in item["statement"].casefold()
                    else ["E1"]
                ),
            }
            for item in statements
        ]
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({"decisions": decisions}),
                ),
            )],
        )

    monkeypatch.setattr(
        report_agent,
        "create_chat_completion",
        fake_audit_completion,
    )
    paragraph_one = (
        "Agentic systems plan a sequence of actions, call tools to perform "
        "steps, and inspect feedback before deciding what to do next [E1]. "
        "They differ from a single-turn chatbot because behavior can span "
        "connected actions, with intermediate results influencing later "
        "choices. This mechanism helps complete goals that require gathering "
        "information and checking results. Unsupported assertion: they "
        "always complete every task without error [E1]."
    )
    paragraph_two = (
        "These capabilities depend on how the system represents the task, "
        "selects available tools, and interprets outputs. Tool calls can "
        "produce incomplete or unexpected information, so systems need "
        "safeguards that detect errors and keep actions within intended "
        "boundaries. The source describes observing feedback and adjusting "
        "later steps; it does not establish that every deployment is "
        "reliable or autonomous in an unrestricted sense [E1]."
    )

    result, _ = _generate(
        monkeypatch,
        {
            "title": "Agentic AI",
            "explanation": [paragraph_one, paragraph_two],
            "key_points": [
                "Planning links subtasks into a larger goal [E1].",
                "Tool use enables actions beyond a single response [E1].",
                "Feedback can shape later actions [E1].",
                "The source does not establish universal reliability [E1].",
            ],
            "conclusion": (
                "The evidence supports planning, tool use, and feedback "
                "as connected capabilities [E1]."
            ),
            "uncertainties": [],
        },
        agent_context={
            "analysis": {
                "complexity": "simple",
                "research_dimensions": ["agentic AI"],
            },
        },
    )

    assert "Unsupported assertion" not in result["report_markdown"]
    assert result["evidence_status"]["citation_support_status"] == "completed"
    assert [source["id"] for source in result["sources"]] == ["E1"]


def test_report_keeps_long_explanation_insights_and_conclusion(monkeypatch):
    first_paragraph = (
        "Agentic AI systems can organize a task into a sequence of actions, "
        "use tools to carry out those actions, and respond to feedback as "
        "work proceeds [E1]. This lets the system handle a multi-step goal "
        "rather than producing only a single response to one prompt [E1]."
    )
    second_paragraph = (
        "The supplied source describes this approach as a way to coordinate "
        "several tasks and adjust later actions when earlier results differ "
        "from the intended goal [E1]. That description is useful for "
        "distinguishing agentic behavior from a one-turn assistant, while "
        "the source does not establish how consistently such systems perform "
        "in real deployments [E1]."
    )
    insight = (
        "Agentic systems can use feedback to adjust later actions "
        "during a multi-step task [E1]."
    )
    conclusion = (
        "Overall, the evidence describes agentic AI as a tool-using approach "
        "for completing multi-step goals, with feedback helping shape later "
        "actions [E1]. The available source does not establish deployment "
        "reliability across settings [E1]."
    )

    result, _ = _generate(
        monkeypatch,
        {
            "title": "Understanding Agentic AI",
            "explanation": [first_paragraph, second_paragraph],
            "key_points": [insight],
            "conclusion": conclusion,
            "uncertainties": ["Deployment reliability is not established."],
        },
    )
    assert result["explanation"] == [first_paragraph, second_paragraph]
    assert result["key_points"] == [insight]
    assert result["conclusion"] == conclusion
    assert len(result["sources"]) == 1
    assert result["sources"][0]["id"] == "E1"
    headings = [
        line
        for line in result["report_markdown"].splitlines()
        if line.startswith("## ")
    ]
    assert headings == [
        "## 1. Clear Explanation",
        "## 2. Key Insights",
        "## 3. Conclusion",
        "## 4. References",
    ]
    assert first_paragraph in result["report_markdown"]
    assert second_paragraph in result["report_markdown"]
    assert conclusion in result["report_markdown"]


def test_report_does_not_misattribute_context_as_a_source_finding(monkeypatch):
    background = (
        "For context, agentic systems are commonly described as a move "
        "from one-turn responses toward goal-directed action."
    )
    sourced = "Agentic AI systems can plan sequences of actions [E1]."
    result, _ = _generate(
        monkeypatch,
        {
            "title": "Understanding Agentic AI",
            "explanation": [background, sourced],
            "key_points": [
                background,
                "The source describes multi-step planning [E1].",
            ],
            "conclusion": (
                "In summary, the cited source describes action planning [E1]."
            ),
            "uncertainties": [],
        },
    )

    assert f"{background}\n\n{sourced}" == result["details"][0]["body"]
    assert result["key_points"] == ["The source describes multi-step planning [E1]."]
    assert "[E1]" in result["key_points"][0]
    assert result["sources"][0]["id"] == "E1"


def test_query_ambiguity_and_missing_context_are_visible_in_report(monkeypatch):
    result, _ = _generate(
        monkeypatch,
        {
            "title": "Understanding Diabetes Staging",
            "explanation": ["A concise source-grounded explanation [E1]."],
            "key_points": ["One supported finding [E1]."],
            "conclusion": "A concise conclusion [E1].",
            "uncertainties": [],
        },
        agent_context={
            "analysis": {
                "query_interpretation": (
                    "The question asks about the meaning of stage 2 diabetes."
                ),
                "material_ambiguities": [
                    "Stage 2 may refer to a disease stage or be confused with type 2 diabetes."
                ],
                "missing_context": [
                    "the intended classification system and clinical context"
                ],
                "assumptions": ["no individual diagnosis is being requested"],
            },
        },
    )

    assert result["metadata"]["query_interpretation"].startswith(
        "The question asks about the meaning"
    )
    assert result["metadata"]["material_ambiguities"]
    assert result["metadata"]["missing_context"]
    assert result["metadata"]["assumptions"]
    assert result["metadata"]["scope_note"].startswith("Scope note:")
    assert not result["explanation"][0].startswith("Scope note:")
    assert "Scope note:" not in result["report_markdown"]


def test_generated_report_removes_page_artifacts_and_long_source_copy():
    artifact_text, artifact_issues = report_agent._clean_generated_item(
        "![chart](https://example.org/chart) A useful finding remains. "
        "Reviewed by Example Editor",
        [],
    )
    copied_text, copied_issues = report_agent._clean_generated_item(
        SOURCE_CONTENT,
        [{"content": SOURCE_CONTENT}],
    )

    assert artifact_text == "A useful finding remains."
    assert "source_artifact" in artifact_issues
    assert copied_text == ""
    assert "verbatim_source_text" in copied_issues


def test_duplicate_passages_do_not_inflate_evidence_depth():
    source = {"content": SOURCE_CONTENT}

    assert report_agent._source_depth([source, source]) == (
        1,
        report_agent._word_count(SOURCE_CONTENT),
    )


def test_cited_reference_retains_retrieval_provenance(monkeypatch):
    source = {
        "id": "E1",
        "source_type": "web",
        "title": "Agentic AI overview",
        "url": "https://example.org/agentic-ai",
        "content": SOURCE_CONTENT,
        "retrieval_date": "2025-03-02",
        "retrieved_for_queries": ["agentic AI planning"],
    }
    result, _ = _generate(
        monkeypatch,
        {
            "title": "Understanding Agentic AI",
            "explanation": ["A source-grounded explanation [E1]."],
            "key_points": ["One supported insight [E1]."],
            "conclusion": "A source-grounded conclusion [E1].",
            "uncertainties": [],
        },
        sources=[source],
    )

    reference = result["references"][0]
    assert reference["retrieval_date"] == "2025-03-02"
    assert reference["retrieved_for_queries"] == ["agentic AI planning"]
    assert "2025-03-02" in result["report_markdown"]


def test_citations_are_at_sentence_ends_without_dangling_attribution():
    normalized = report_agent._valid_citations(
        "According to [E1], the source notes that the system adapts [E1].",
        {"E1"},
    )

    assert normalized == "the system adapts [E1]."


def test_report_retries_to_expand_short_explanation_when_sources_are_rich(
    monkeypatch,
):
    short = {
        "title": "Understanding Agentic AI",
        "explanation": ["Agentic systems can plan and use tools [E1]."],
        "key_points": ["Agentic systems can use tools [E1]."],
        "conclusion": "The source describes tool use [E1].",
        "uncertainties": [],
    }
    expanded = {
        "title": "Understanding Agentic AI",
        "explanation": [
            (
                "Agentic AI is best understood as a system organized to pursue "
                "a goal through a sequence of steps rather than only composing "
                "a one-turn response. A typical workflow begins by interpreting "
                "the requested outcome, breaking it into manageable subtasks, "
                "selecting tools or information sources, carrying out actions, "
                "and checking the returned results. The system can then revise "
                "its plan when tools fail or provide unexpected information. "
                "This approach lets software handle longer workflows, although "
                "it does not make the system infallible or remove the need for "
                "appropriate oversight [E1]."
            ),
            (
                "For context, this kind of system can be understood as a loop: "
                "a goal guides a plan, actions produce observations, and those "
                "observations inform the next step. This differs from a simple "
                "single-turn exchange because the system can continue working "
                "after its first response, but the boundary is not absolute: "
                "ordinary assistants may also use tools, and an agent may still "
                "depend on a person to approve consequential actions. The useful "
                "distinction is therefore the degree of goal-directed, multi-step "
                "control, not a claim that every agent is fully autonomous. "
                "Different designs may rely on explicit rules or learned models "
                "to select actions. Reliability still depends on useful feedback, "
                "appropriate permissions, and recognizing when human review is "
                "needed."
            ),
            (
                "The practical value of this design depends on matching the "
                "system's scope to the task. Repetitive workflows with clear "
                "success criteria can be easier to structure than open-ended "
                "work requiring broad judgment. A useful design therefore "
                "makes intermediate results visible and provides ways to "
                "recover when a tool or step fails. Clear checkpoints also "
                "make it easier for a person to review progress and intervene "
                "before a consequential action is taken."
            ),
            (
                "A complete evaluation should also consider the quality of "
                "the information available to the system, the permissions it "
                "receives, and the consequences of its actions. These factors "
                "help explain why multi-step capability alone is not enough "
                "to establish that an agent is dependable or appropriate for "
                "every setting. The same design also needs an explicit way to "
                "stop, report uncertainty, and request help when observations "
                "are incomplete. These boundaries matter because longer action "
                "sequences can compound early mistakes, making monitoring and "
                "clear recovery behavior part of reliability."
            ),
        ],
        "key_points": [
            "Planning decomposes goals into ordered subtasks [E1].",
            "Tool access retrieves information from external systems [E1].",
            "Feedback observations can revise later actions [E1].",
            "Memory stores useful state across a workflow [E1].",
            "Permissions constrain which operations an agent may perform [E1].",
            "Monitoring can expose failures during execution [E1].",
            "Evaluation compares outcomes with predefined success criteria [E1].",
            "Recovery strategies help workflows respond to tool errors [E1].",
            "Human review is valuable before consequential actions [E1].",
            "Transparency makes intermediate decisions easier to inspect [E1].",
            "Latency grows when a task requires many sequential steps [E1].",
            "Operating costs depend partly on tool and model usage [E1].",
            "Narrow task boundaries can simplify reliability testing [E1].",
            "Data quality shapes the usefulness of retrieved evidence [E1].",
            "Fallback paths can preserve progress when services fail [E1].",
        ],
        "conclusion": "The source describes tool use [E1].",
        "uncertainties": [],
    }
    result, prompts = _generate(
        monkeypatch,
        [short, expanded],
        sources=_rich_sources(),
        return_prompts=True,
        agent_context={
            "analysis": {
                "intent": "analysis",
                "complexity": "complex",
                "research_dimensions": [
                    "planning",
                    "tool use",
                    "feedback",
                    "evaluation",
                ],
            },
        },
    )

    assert len(prompts) == 2
    assert "BOUNDED REPORT REPAIR" in prompts[1]
    assert len(result["explanation"]) == 4
    assert len(" ".join(result["explanation"]).split()) >= 360
    assert len(result["key_points"]) == 15
    assert result["details"][0]["body"] == "\n\n".join(expanded["explanation"])


def test_report_preserves_fifteen_to_twenty_distinct_insight_bullets(monkeypatch):
    key_points = [
        "Planning decomposes goals into ordered subtasks [E1].",
        "Tool access retrieves information from external systems [E1].",
        "Feedback observations can revise later actions [E1].",
        "Memory stores useful state across a workflow [E1].",
        "Permissions constrain which operations an agent may perform [E1].",
        "Monitoring can expose failures during execution [E1].",
        "Evaluation compares outcomes with predefined success criteria [E1].",
        "Recovery strategies help workflows respond to tool errors [E1].",
        "Human review is valuable before consequential actions [E1].",
        "Transparency makes intermediate decisions easier to inspect [E1].",
        "Latency grows when a task requires many sequential steps [E1].",
        "Operating costs depend partly on tool and model usage [E1].",
        "Narrow task boundaries can simplify reliability testing [E1].",
        "Data quality shapes the usefulness of retrieved evidence [E1].",
        "Fallback paths can preserve progress when services fail [E1].",
    ]
    result, _ = _generate(
        monkeypatch,
        {
            "title": "Understanding Agentic AI",
            "explanation": ["A developed explanation [E1]."],
            "key_points": key_points,
            "conclusion": "The source supports the report findings [E1].",
            "uncertainties": [],
        },
    )

    assert result["key_points"] == key_points
    insight_section = result["report_markdown"].split(
        "## 2. Key Insights\n\n", 1
    )[1].split("\n\n## 3. Conclusion", 1)[0]
    assert insight_section.splitlines() == [f"• {point}" for point in key_points]


def test_report_keeps_better_draft_when_bounded_repair_does_not_help(
    monkeypatch,
):
    initial = {
        "title": "Understanding Agentic AI",
        "explanation": [
            "Agentic systems can plan and use tools [E1].",
            "Feedback can guide later actions [E1].",
        ],
        "key_points": ["Systems can use tools to act [E1]."],
        "conclusion": "The evidence describes planning and tool use [E1].",
        "uncertainties": [],
    }
    worse = {
        **initial,
        "explanation": [],
        "key_points": [],
        "conclusion": "",
    }
    result, prompts = _generate(
        monkeypatch,
        [initial, worse],
        sources=_rich_sources(),
        return_prompts=True,
        agent_context={
            "analysis": {
                "research_dimensions": ["geographic deployment evidence"],
            },
        },
    )

    assert len(prompts) == 2
    assert result["evidence_status"]["report_repair_attempted"] is True
    assert result["key_points"] == initial["key_points"]
    assert result["conclusion"] == initial["conclusion"]


def test_repeated_conclusion_is_removed_before_rendering():
    repeated = "Systems plan tasks and use tools [E1]."

    cleaned, removed = report_agent._clean_audited_content(
        {
            "explanation": [repeated],
            "key_points": [],
            "conclusion": repeated,
            "uncertainties": [],
        },
        {"E1"},
    )

    assert cleaned["explanation"] == [repeated]
    assert cleaned["conclusion"] == ""
    assert removed >= 1


def test_empty_generated_insights_do_not_copy_source_claims_as_fallback(
    monkeypatch,
):
    result, _ = _generate(
        monkeypatch,
        {
            "title": "Understanding Agentic AI",
            "explanation": ["A source-grounded explanation [E1]."],
            "key_points": [],
            "conclusion": "A source-grounded conclusion [E1].",
            "uncertainties": [],
        },
    )

    assert result["key_points"] == []
    assert "The available evidence did not establish distinct insights." in (
        result["report_markdown"]
    )


def test_report_uses_accepted_passages_when_verifier_returns_no_claims(monkeypatch):
    captured = {}

    def fake_request(prompt):
        captured["prompt"] = prompt
        return {
            "title": "Solar and wind electricity tradeoffs",
            "explanation": [
                "Solar generation varies with sunlight [E1].",
                "Wind generation varies with wind conditions [E2].",
            ],
            "key_points": [
                "Solar output depends on daylight [E1].",
                "Wind output depends on wind availability [E2].",
            ],
            "conclusion": (
                "Solar and wind differ in resource availability and operating tradeoffs [E1][E2]."
            ),
            "uncertainties": [],
        }

    monkeypatch.setattr(report_agent, "request_report_json", fake_request)

    result = report_agent.generate_research_report(
        query="Compare solar and wind energy",
        domain="scientific_research",
        evidence=[
            {
                "id": "E1",
                "source_type": "web",
                "title": "Solar electricity",
                "url": "https://example.org/solar",
                "content": (
                    "Solar photovoltaic systems convert sunlight into electricity "
                    "and produce less power when clouds or nighttime reduce irradiance."
                ),
            },
            {
                "id": "E2",
                "source_type": "web",
                "title": "Wind electricity",
                "url": "https://example.org/wind",
                "content": (
                    "Wind turbines convert moving air into electricity and have "
                    "variable output depending on wind speed and location."
                ),
            },
        ],
        critic_results={},
        trend_results={},
        verification_results={"verified_claims": []},
        judge_results={"rejected_evidence_ids": ["E2"]},
        analysis={},
    )

    assert "supported by relevant source passage" in captured["prompt"]
    assert "[E1] Solar electricity" in captured["prompt"]
    assert "[E2] Wind electricity" not in captured["prompt"]
    assert [source["id"] for source in result["sources"]] == ["E1"]
    assert result["evidence_sufficient"] is False
    assert "No accepted source material" not in result["answer"]


def test_no_source_report_can_return_labeled_context_fallback(monkeypatch):
    captured = {}

    def fake_request(prompt):
        captured["prompt"] = prompt
        return {
            "title": "Photosynthesis",
            "explanation": [
                "Photosynthesis converts light energy into chemical energy.",
                "Plants use this process to build sugars from water and carbon dioxide.",
            ],
            "key_points": ["Light is an energy input.", "The process stores energy in sugars."],
            "conclusion": "Photosynthesis lets plants store captured light energy in chemical form.",
            "uncertainties": ["Live or uploaded evidence was unavailable."],
        }

    monkeypatch.setattr(
        report_agent,
        "request_report_json",
        fake_request,
    )

    result = report_agent.generate_research_report(
        query="What is photosynthesis?",
        domain="scientific_research",
        evidence=[],
        critic_results={},
        trend_results={},
        verification_results={},
        judge_results={},
        analysis={"intent": "explanation"},
        research_results={
            "retrieval_metrics": {"required_sources_missing": ["web"]},
        },
    )

    assert result["answer_grounded"] is False
    assert result["evidence_sufficient"] is False
    assert result["sources"] == []
    assert "Photosynthesis converts light energy" in result["answer"]
    assert result["key_points"][0] == "Light is an energy input."
    assert not result["key_points"][0].startswith("Context:")
    assert result["evidence_status"]["report_validation_issues"] == [
        "no_retrieved_source_evidence"
    ]
    assert "required_sources_missing" in captured["prompt"]
    assert "not independent source verification" in " ".join(
        captured["prompt"].split()
    )
    assert "Use only stable, well-established general knowledge." in captured["prompt"]


def test_insufficient_evidence_report_does_not_claim_a_supported_finding():
    result = report_agent._insufficient_report(
        "What is agentic AI?",
        "technology",
    )

    assert result["sources"] == []
    assert "No accepted source material was available" in result["answer"]
    assert "does not support a reliable answer" in result["conclusion"]
    assert "supports the cited finding" not in result["report_markdown"]
    headings = [
        line
        for line in result["report_markdown"].splitlines()
        if line.startswith("## ")
    ]
    assert headings == [
        "## 1. Clear Explanation",
        "## 2. Key Insights",
        "## 3. Conclusion",
        "## 4. References",
    ]
