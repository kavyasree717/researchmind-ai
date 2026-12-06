import json
from types import SimpleNamespace

from app.services import fact_verification_agent, judge_agent


def test_normalize_evidence_ids_accepts_scalar_and_object_forms():
    valid_ids = {"E1", "M2"}

    assert fact_verification_agent.normalize_evidence_ids(
        "E1",
        valid_ids,
    ) == ["E1"]
    assert fact_verification_agent.normalize_evidence_ids(
        {"source_id": "M2"},
        valid_ids,
    ) == ["M2"]
    assert fact_verification_agent.normalize_evidence_ids(
        ["[E1]", {"evidence_id": "M2"}, "E99"],
        valid_ids,
    ) == ["E1", "M2"]


def test_fact_verifier_preserves_supported_claim_and_source_id(monkeypatch):
    response_content = {
        "verified_claims": [{
            "text": "Agentic AI coordinates tasks across tools.",
            "supporting_ids": {"source_id": "E1"},
            "explanation": "The passage directly describes this capability.",
            "confidence": "moderate",
        }],
        "contradicted_claims": [],
        "insufficient_evidence_claims": [],
        "overall_assessment": "The evidence directly supports this claim.",
        "requires_judge": False,
    }
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=json.dumps(response_content),
            ),
        )],
    )
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: response,
    )

    result = fact_verification_agent.run_fact_verification(
        query="What is agentic AI?",
        domain="education",
        evidence=[{
            "id": "E1",
            "source_type": "web",
            "title": "Agentic AI capabilities",
            "url": "https://example.org/agentic-ai",
            "content": (
                "Agentic AI coordinates tasks across tools, maintains "
                "state, and checks its work before responding."
            ),
        }],
    )

    assert len(result["verified_claims"]) == 1
    assert result["verified_claims"][0]["supporting_evidence_ids"] == ["E1"]
    assert result["insufficient_evidence_claims"] == []
    assert result["execution_status"] == "completed"


def test_verification_prompt_specifies_evidence_id_array_schema():
    prompt = fact_verification_agent.build_prompt(
        query="What is agentic AI?",
        domain="education",
        compact_evidence=[{
            "evidence_id": "E1",
            "source_type": "web",
            "title": "Agentic AI",
            "url": "https://example.org",
            "content": "Agentic systems use tools to carry out tasks.",
        }],
    )

    assert '"supporting_evidence_ids": ["E1"]' in prompt
    assert "must always be arrays" in prompt


def test_verification_prompt_covers_each_aspect_of_a_question():
    prompt = fact_verification_agent.build_prompt(
        query="What is agentic AI and how has it evolved in 2026?",
        domain="technology",
        compact_evidence=[],
    )

    assert "Break a multi-part question into its requested aspects" in prompt
    assert "A metric or trend does not substitute" in prompt


def test_policy_status_is_structured_and_requires_status_evidence(monkeypatch):
    response_content = {
        "verified_claims": [
            {
                "claim": "A program has started operating.",
                "supporting_evidence_ids": ["E1"],
                "contradicting_evidence_ids": [],
                "explanation": "The passage describes its rollout.",
                "confidence": "moderate",
                "development_status": "implemented",
                "status_evidence_ids": ["E1"],
            },
            {
                "claim": "A second program is implemented.",
                "supporting_evidence_ids": ["E1"],
                "contradicting_evidence_ids": [],
                "explanation": "The passage does not establish rollout.",
                "confidence": "moderate",
                "development_status": "implemented",
                "status_evidence_ids": [],
            },
        ],
        "contradicted_claims": [],
        "insufficient_evidence_claims": [],
        "overall_assessment": "The first status is supported.",
        "requires_judge": False,
    }
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=json.dumps(response_content),
            ),
        )],
    )
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: response,
    )

    result = fact_verification_agent.run_fact_verification(
        query="Which government programs were implemented?",
        domain="government_policy",
        evidence=[{
            "id": "E1",
            "source_type": "web",
            "title": "Official implementation update",
            "url": "https://example.gov/program-update",
            "content": (
                "The program began operating in local offices in January."
            ),
        }],
    )

    assert result["verified_claims"][0]["development_status"] == "implemented"
    assert result["verified_claims"][0]["status_evidence_ids"] == ["E1"]
    assert result["verified_claims"][1]["development_status"] == "status_unclear"
    assert "actual rollout or operation" in fact_verification_agent.build_prompt(
        query="Which government programs were implemented?",
        domain="government_policy",
        compact_evidence=[],
    )


def test_verification_prompt_and_parser_allow_ten_distinct_claims(monkeypatch):
    claims = [
        "Agentic systems can plan tasks.",
        "Agentic systems can use tools.",
        "Agentic systems can adapt actions.",
        "Agentic systems can coordinate workflows.",
        "Agentic systems can observe environments.",
        "Agentic systems can complete multistep work.",
    ]
    response_content = {
        "verified_claims": [{
            "claim": claim,
            "supporting_evidence_ids": ["E1"],
            "contradicting_evidence_ids": [],
            "explanation": "The evidence directly describes this.",
            "confidence": "moderate",
        } for claim in claims],
        "contradicted_claims": [],
        "insufficient_evidence_claims": [],
        "overall_assessment": "Six distinct claims were directly supported.",
        "requires_judge": False,
    }
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=json.dumps(response_content),
            ),
        )],
    )
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: response,
    )

    prompt = fact_verification_agent.build_prompt(
        query="What can agentic systems do?",
        domain="education",
        compact_evidence=[],
    )
    result = fact_verification_agent.run_fact_verification(
        query="What can agentic systems do?",
        domain="education",
        evidence=[{
            "id": "E1",
            "source_type": "web",
            "title": "Agentic systems",
            "url": "https://example.org/agents",
            "content": (
                "Agentic systems plan tasks, use tools, adapt actions, "
                "coordinate workflows, observe environments, and complete "
                "multistep work."
            ),
        }],
    )

    assert "up to 10 distinct, atomic claims" in prompt
    assert len(result["verified_claims"]) == 6


def test_invalid_verification_responses_keep_failed_execution_status(monkeypatch):
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: SimpleNamespace(choices=[]),
    )

    result = fact_verification_agent.run_fact_verification(
        query="What is agentic AI?",
        domain="technology",
        evidence=[{
            "id": "E1",
            "source_type": "web",
            "title": "Agentic AI",
            "url": "https://example.org/agentic-ai",
            "content": "Agentic AI plans and performs tasks using tools.",
        }],
    )

    assert result["execution_status"] == "failed"
    assert result["verified_claims"] == []


def test_verification_and_judging_receive_all_eleven_retrieved_sources():
    evidence = [
        {
            "id": f"E{index}",
            "source_type": "document" if index > 8 else "web",
            "title": f"Source {index}",
            "url": f"https://example.org/source-{index}",
            "content": f"Relevant source passage number {index}.",
            "page_number": index if index > 8 else None,
        }
        for index in range(1, 12)
    ]

    verification_evidence = fact_verification_agent.prepare_evidence(evidence)
    judge_evidence = judge_agent.prepare_evidence(evidence)

    expected_ids = [f"E{index}" for index in range(1, 12)]
    assert [item["evidence_id"] for item in verification_evidence] == expected_ids
    assert [item["id"] for item in judge_evidence] == expected_ids
    assert [item["page_number"] for item in verification_evidence[-3:]] == [
        9, 10, 11,
    ]
