from app.services.report_agent import (
    _references,
    _render_markdown,
    classify_tier,
)


def test_recognizes_industry_and_education_trade_sources_as_secondary():
    assert classify_tier({
        "source_type": "web",
        "url": "https://www.mordorintelligence.com/industry-reports/example",
    }) == "secondary"
    assert classify_tier({
        "source_type": "web",
        "url": "https://www.insidehighered.com/news/example",
    }) == "secondary"


def test_unclassified_vendor_blogs_are_not_promoted_by_domain():
    assert classify_tier({
        "source_type": "web",
        "url": "https://8allocate.com/blog/agentic-ai",
    }) == "unknown"


def test_scholarly_source_with_publication_provenance_is_primary():
    assert classify_tier({
        "source_type": "scholarly",
        "url": "https://doi.org/10.1000/example",
        "venue": "Research Journal",
    }) == "primary"


def test_cited_public_source_reference_preserves_license_and_attribution():
    source = {
        "id": "E1",
        "title": "Open research source",
        "url": "https://europepmc.org/articles/PMC0000001",
        "authors": ["A. Author"],
        "source_type": "document",
        "published_date": None,
        "venue": None,
        "tier": "primary",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "A. Author, Europe PMC record PMC0000001",
        "retrieval_date": None,
    }
    references = _references([source], "A supported finding [E1].")
    markdown = _render_markdown({
        "title": "Research report",
        "domain": "scientific_research",
        "generated_at": "",
        "explanation": [],
        "key_points": [],
        "conclusion": "",
        "sources": references,
    })

    assert "CC-BY-4.0" in markdown
    assert "https://creativecommons.org/licenses/by/4.0/" in markdown
    assert "A. Author, Europe PMC record PMC0000001" in markdown
