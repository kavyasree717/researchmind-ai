import pytest
from pydantic import ValidationError

from app.api.analyzer import AnalyzeRequest
from app.api.agents import AgentRequest
from app.api.research_agent import ResearchRequest
from app.services.research_information import (
    CANONICAL_DOMAINS,
    clean_source_text,
    normalize_domain_name,
    normalize_research_evidence,
    normalize_verification_status,
)
from app.services.research_quality import (
    COMMON_QUALITY_DIMENSIONS,
    get_contextual_verification_criteria,
)
from app.services.query_analyzer import (
    analyze_query,
    detect_domains,
    fallback_analysis,
    normalize_domain,
    select_agents,
)


def test_target_domains_are_available_with_general_fallback():
    assert set(CANONICAL_DOMAINS) == {
        "scientific_research",
        "agriculture",
        "government_policy",
        "education",
        "law",
        "healthcare",
        "technology",
        "automotive",
        "general",
    }
    assert normalize_domain_name("unknown topic") == "general"


def test_domain_aliases_preserve_legacy_compatibility():
    assert normalize_domain_name("Health") == "healthcare"
    assert normalize_domain_name("Medical") == "healthcare"
    assert normalize_domain_name("EV Engineering") == "general"
    assert normalize_domain_name("Automotive") == "automotive"
    assert normalize_domain("medical") == "healthcare"
    assert normalize_domain("economics") == "general"
    assert normalize_domain("history") == "general"


def test_domain_detection_covers_all_supported_specialist_domains():
    cases = {
        "scientific_research": "How do quantum physics experiments test matter?",
        "agriculture": "How can crop irrigation improve farming?",
        "government_policy": "How does government policy affect public spending?",
        "education": "How should schools design a curriculum?",
        "law": "What does contract law say about legal rights?",
        "healthcare": "How does clinical treatment help patients?",
        "technology": "How does artificial intelligence software work?",
        "automotive": "How do electric vehicles use powertrains?",
    }

    for domain, query in cases.items():
        assert detect_domains(query) == [domain]
    assert detect_domains("What makes a good career choice?") == ["general"]


def test_domain_detection_keeps_interdisciplinary_context_and_primary_domain():
    domains = detect_domains(
        "How can artificial intelligence optimize electric vehicle battery management?",
        primary_domain="automotive",
    )

    assert domains == ["automotive", "technology"]


def test_agent_routing_considers_secondary_high_stakes_domains():
    agents, reasons = select_agents(
        domain="technology",
        intent="explanation",
        complexity="simple",
        needs_latest=False,
        domains=["healthcare"],
    )

    assert "critic" in agents
    assert "fact_verification" in agents
    assert "healthcare" in reasons["critic"]


def test_shared_quality_dimensions_and_contextual_criteria():
    assert len(COMMON_QUALITY_DIMENSIONS) == 12
    criteria = get_contextual_verification_criteria(
        ["healthcare", "law"]
    )
    assert "clinical_context" in criteria
    assert "jurisdiction" in criteria


def test_verification_status_normalization_preserves_supported_statuses():
    assert normalize_verification_status("verified") == "Verified"
    assert normalize_verification_status("partially_supported") == "Partially Supported"
    assert normalize_verification_status("contradicted") == "Contradicted"
    assert normalize_verification_status("verification_failed") == "Verification Failed"
    assert normalize_verification_status("failed") == "Verification Failed"
    assert normalize_verification_status(None) == "Unverified"


def test_research_evidence_normalization_preserves_provenance():
    evidence = normalize_research_evidence([
        {
            "id": "E1",
            "source_type": "document",
            "title": "Uploaded report",
            "document_id": "D1",
            "document_chunk_id": "C1",
            "page_number": 7,
            "content": "A document passage.",
            "domain": "education",
        }
    ], domains=["education"])

    assert evidence[0]["source_category"] == "document"
    assert evidence[0]["information_category"] == "uploaded_document"
    assert evidence[0]["verification_status"] == "Unverified"
    assert evidence[0]["research_information"]["source"]["page_number"] == 7
    assert evidence[0]["research_information"]["source"]["document_chunk_id"] == "C1"


def test_source_text_cleanup_removes_markup_but_keeps_readable_passage():
    cleaned = clean_source_text(
        "## Findings\n<p>Readable evidence &amp; context.</p> "
        "![figure](https://example.org/figure) "
        "[Study link](https://example.org/study)"
    )

    assert " ".join(cleaned.split()) == "Findings Readable evidence & context. Study link"


def test_fallback_uses_query_without_audience_personalization():
    analysis = fallback_analysis(
        "What is an electric vehicle battery?",
        selected_domain="automotive",
    )
    assert "audience" not in analysis.model_dump()
    assert "explanation_level" not in analysis.model_dump()
    assert analysis.domains == ["automotive", "technology"]


def test_manual_domain_selection_updates_domains_and_context(monkeypatch):
    import app.services.query_analyzer as query_analyzer

    def fail_analyzer(**_kwargs):
        raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(query_analyzer, "create_chat_completion", fail_analyzer)
    monkeypatch.setattr(query_analyzer, "semantic_scores", lambda _query: ({}, {}))

    analysis = analyze_query(
        "What are the effects of sleep deprivation?",
        selected_domain="healthcare",
        use_web=False,
    )

    assert analysis.domain == "healthcare"
    assert analysis.domains == ["healthcare"]
    assert "clinical_context" in analysis.contextual_criteria


def test_invalid_domain_is_controlled_and_legacy_audience_input_is_ignored(monkeypatch):
    import app.services.query_analyzer as query_analyzer

    def fail_analyzer(**_kwargs):
        raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(query_analyzer, "create_chat_completion", fail_analyzer)
    monkeypatch.setattr(query_analyzer, "semantic_scores", lambda _query: ({}, {}))

    request = AnalyzeRequest(
        query="What are the effects of sleep deprivation?",
        domain="not-a-supported-domain",
    )
    analysis = analyze_query(request.query, selected_domain=request.domain)

    assert analysis.domain == "general"
    assert analysis.domains == ["general"]
    assert analysis.domain_resolution == "invalid_user_domain"
    assert analysis.invalid_domain_input == "not-a-supported-domain"

    request_with_legacy_field = AnalyzeRequest(
        query="What are the effects of sleep deprivation?",
        audience="unrecognized_audience",
    )
    assert "audience" not in request_with_legacy_field.model_dump()

    assert AgentRequest(
        query="What are the effects of sleep deprivation?",
        domain="medical",
        evidence=[],
    ).domain == "healthcare"
    assert ResearchRequest(
        query="How do vehicles use electric power?",
        domain="automotive",
    ).domain == "automotive"
    with pytest.raises(ValidationError):
        AgentRequest(
            query="What are the effects of sleep deprivation?",
            domain="unsupported",
            evidence=[],
        )


def test_multi_domain_context_for_ev_ai_question():
    analysis = analyze_query(
        "How do artificial intelligence systems improve electric vehicle battery management?",
        selected_domain="automotive",
        use_web=False,
        use_documents=False,
    )
    assert "automotive" in analysis.domains
    assert "technology" in analysis.domains
    assert "technical_specification" in analysis.contextual_criteria
    assert "vehicle_specification" in analysis.contextual_criteria
