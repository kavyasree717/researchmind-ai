from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.models.document import Document, DocumentChunk
from app.services import (
    open_academic_search,
    public_corpus,
    research_agent,
    research_graph,
    research_persistence,
    source_freshness,
)


def test_openalex_reconstructs_abstract_and_preserves_provenance(monkeypatch):
    payload = {
        "results": [{
            "id": "https://openalex.org/W12345",
            "doi": "https://doi.org/10.1234/agronomy.2025",
            "title": "Drip Irrigation Efficiency in Semi-Arid Crops",
            "publication_date": "2025-04-12",
            "publication_year": 2025,
            "abstract_inverted_index": {
                "Drip": [0],
                "irrigation": [1, 8],
                "reduces": [2],
                "evaporation": [3],
                "losses": [4],
                "by": [5],
                "thirty": [6],
                "percent": [7],
                "across": [9],
                "semi-arid": [10],
                "field": [11],
                "trials": [12],
                "in": [13],
                "southern": [14],
                "regions.": [15],
            },
            "authorships": [
                {"author": {"display_name": "Dr. A. Rao"}},
                {"author": {"display_name": "Dr. M. Chen"}},
            ],
            "primary_location": {
                "landing_page_url": "https://journal.example.org/drip-2025",
                "source": {"display_name": "Agricultural Water Journal"},
            },
            "open_access": {"oa_status": "gold"},
        }]
    }

    monkeypatch.setattr(
        open_academic_search.requests,
        "get",
        lambda *_args, **_kwargs: SimpleNamespace(status_code=200, json=lambda: payload),
    )

    results = open_academic_search.search_openalex("drip irrigation efficiency", max_results=3)

    assert len(results) == 1
    paper = results[0]
    assert paper["source_type"] == "scholarly"
    assert paper["doi"] == "10.1234/agronomy.2025"
    assert paper["authors"] == ["Dr. A. Rao", "Dr. M. Chen"]
    assert paper["venue"] == "Agricultural Water Journal"
    assert paper["published_date"] == "2025-04-12"
    assert "Drip irrigation reduces evaporation losses" in paper["content"]


def test_arxiv_fallback_parses_atom_and_handles_errors_gracefully(monkeypatch):
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2601.00001v1</id>
        <published>2026-01-10T00:00:00Z</published>
        <title>Agentic Retrieval Architectures for Multi-Step Research</title>
        <summary>We evaluate hybrid retrieval and citation verification across multi-agent research pipelines with measurable accuracy gains across benchmarks.</summary>
        <author><name>Jane Researcher</name></author>
      </entry>
    </feed>"""

    def fake_get(url, **_kwargs):
        if "openalex" in url:
            raise RuntimeError("OpenAlex offline")
        return SimpleNamespace(status_code=200, text=atom_xml)

    monkeypatch.setattr(open_academic_search.requests, "get", fake_get)

    papers = open_academic_search.search_open_academic(
        "agentic retrieval architectures",
        domain="technology",
        max_results=3,
    )
    assert len(papers) == 1
    assert papers[0]["venue"] == "arXiv preprint"
    assert papers[0]["published_date"] == "2026-01-10"
    assert papers[0]["authors"] == ["Jane Researcher"]


def test_openalex_429_budget_triggers_cooldown_and_crossref_fallback(monkeypatch):
    open_academic_search.reset_openalex_cooldown()
    calls = {"openalex": 0, "crossref": 0}

    def fake_get(url, **_kwargs):
        if "openalex" in url:
            calls["openalex"] += 1
            return SimpleNamespace(
                status_code=429,
                headers={"Retry-After": "27000"},
                text='{"error":"Rate limit exceeded","message":"Insufficient budget. shared daily budget used up"}',
            )
        if "crossref" in url:
            calls["crossref"] += 1
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "message": {
                        "items": [{
                            "title": ["Platform Worker Welfare Law in India"],
                            "abstract": "<jats:p>This study analyzes state-level social security frameworks and statutory registration boards for platform-based gig workers.</jats:p>",
                            "DOI": "10.1000/gig.2026",
                            "URL": "https://doi.org/10.1000/gig.2026",
                            "author": [{"given": "A.", "family": "Mehta"}],
                            "container-title": ["Indian Labor Law Review"],
                            "issued": {"date-parts": [[2026, 5, 1]]},
                        }]
                    }
                },
            )
        return SimpleNamespace(status_code=404, text="")

    monkeypatch.setattr(open_academic_search.requests, "get", fake_get)

    try:
        p1 = open_academic_search.search_open_academic("gig worker welfare law", domain="government_policy", max_results=3)
        p2 = open_academic_search.search_open_academic("advocates protection act", domain="law", max_results=3)
        assert calls["openalex"] == 1  # Cooldown prevented hammering OpenAlex on the second call
        assert calls["crossref"] == 2
        assert len(p1) == 1
        assert p1[0]["doi"] == "10.1000/gig.2026"
        assert p1[0]["venue"] == "Indian Labor Law Review"
        assert "<jats:p>" not in p1[0]["content"]
    finally:
        open_academic_search.reset_openalex_cooldown()


def test_source_freshness_covers_all_domains_and_documents():
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    for domain in ("healthcare", "technology", "automotive", "general", "scientific_research"):
        fresh_source = SimpleNamespace(
            published_at=now - timedelta(days=30),
            last_verified_at=now - timedelta(days=5),
        )
        assert source_freshness.assess_source_freshness(fresh_source, domain, now=now)["status"] == "FRESH"

    stale_doc = SimpleNamespace(
        created_at=now - timedelta(days=400),
        source_license_verified_at=None,
    )
    assert source_freshness.assess_document_freshness(stale_doc, "technology", now=now)["status"] == "STALE"

    fresh_doc = SimpleNamespace(
        created_at=now - timedelta(days=10),
        source_license_verified_at=now - timedelta(days=2),
    )
    assert source_freshness.assess_document_freshness(fresh_doc, "technology", now=now)["status"] == "FRESH"


def test_persistence_updates_last_verified_at_for_verified_sources():
    class FakeDB:
        def __init__(self):
            self.added = []

        def query(self, *_args):
            return SimpleNamespace(filter=lambda *_a: SimpleNamespace(first=lambda: None))

        def add(self, obj):
            self.added.append(obj)

        def flush(self):
            pass

    db = FakeDB()
    session = SimpleNamespace(id=uuid4())
    source = research_persistence.save_or_update_source(
        db=db,
        session=session,
        item={
            "id": "E1",
            "evidence_id": "E1",
            "source_type": "scholarly",
            "title": "Verified Paper",
            "url": "https://example.org/paper",
            "content": "Verified content.",
        },
        domain="scientific_research",
        verified_ids={"E1"},
    )
    assert source is not None
    assert source.freshness_status == "fresh"
    assert source.last_verified_at is not None


def test_rag_first_skips_covered_queries_and_filters_stale_memory(monkeypatch):
    now = datetime.now(timezone.utc)
    chunk = SimpleNamespace(
        id=uuid4(),
        content=(
            "Drip irrigation delivers water directly to plant root zones, "
            "reducing surface evaporation and improving water-use efficiency "
            "in arid crop systems by 30 percent."
        ),
        chunk_metadata={"page_number": 3},
    )
    doc = SimpleNamespace(
        id=uuid4(),
        filename="agronomy_handbook.pdf",
        source_url="https://example.org/agronomy.pdf",
        source_license="CC-BY-4.0",
        source_license_url="https://creativecommons.org/licenses/by/4.0/",
        source_attribution="Agronomy Institute",
        is_public=True,
        source_key="agronomy:1",
        created_at=now - timedelta(days=10),
        source_license_verified_at=now - timedelta(days=5),
    )

    class FakeDocQuery:
        def join(self, *_args):
            return self

        def filter(self, *_args):
            return self

        def count(self):
            return 2

        def with_entities(self, *_args):
            return self

        def order_by(self, *_args):
            return self

        def limit(self, *_args):
            return self

        def all(self):
            return [(chunk, doc, 0.08)]

    fake_db = SimpleNamespace(query=lambda *_args: FakeDocQuery())

    monkeypatch.setattr(research_agent, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])
    web_queries_called = []
    monkeypatch.setattr(
        research_agent,
        "_collect_web",
        lambda analysis, *_args: (web_queries_called.extend(analysis["search_queries"]) or [], {
            "queries_attempted": len(analysis["search_queries"]),
            "queries_failed": 0,
            "failures": [],
            "partially_degraded": False,
            "candidates": 0,
        }),
    )
    monkeypatch.setattr(
        research_agent,
        "_collect_academic",
        lambda *_args: ([], {"queries_attempted": 0, "candidates": 0}),
    )

    memory_items = [
        {
            "id": "M1",
            "source_type": "web",
            "title": "Fresh drip irrigation trial",
            "url": "https://example.org/fresh-drip",
            "content": "Drip irrigation reduces evaporation and improves water efficiency in arid crop farming.",
            "freshness_status": "fresh",
            "relevance_score": 0.85,
        },
        {
            "id": "M2",
            "source_type": "web",
            "title": "Stale drip note",
            "url": "https://example.org/stale-drip",
            "content": "Old drip irrigation statistics from a decade ago.",
            "freshness_status": "stale",
            "relevance_score": 0.90,
        },
    ]

    result = research_agent.run_research(
        query="How does drip irrigation improve water efficiency?",
        domain="agriculture",
        user=SimpleNamespace(id=uuid4()),
        db=fake_db,
        use_web=True,
        use_documents=True,
        analysis_result={
            "domain": "agriculture",
            "domains": ["agriculture"],
            "intent": "explanation",
            "requires_web": True,
            "requires_documents": True,
            "needs_latest": False,
            "subject_terms": ["drip irrigation"],
            "search_queries": ["drip irrigation water efficiency"],
            "selected_agents": ["research", "report"],
        },
        memory_evidence=memory_items,
    )

    assert result["retrieval_metrics"]["memory"]["accepted"] == 1
    assert result["retrieval_metrics"]["memory"]["stale_skipped"] == 1
    assert "drip irrigation water efficiency" in result["retrieval_metrics"]["skipped_covered_queries"]
    assert web_queries_called == []
    assert any(item["source_type"] == "rag" and item["page_number"] == 3 for item in result["evidence"])
    assert any(item.get("from_memory") for item in result["evidence"])


def test_usable_memory_items_filters_stale_items():
    items = research_graph._usable_memory_items({
        "previous_evidence": [
            {"id": "M1", "content": "Fresh memory item."},
            {"id": "M2", "content": "Stale memory item."},
        ],
        "freshness_results": [
            {"evidence_id": "M1", "status": "FRESH"},
            {"evidence_id": "M2", "status": "STALE"},
        ],
    })
    assert [i["id"] for i in items] == ["M1"]


def test_public_corpus_allows_explicit_refresh_update(monkeypatch):
    record = {
        "provider_id": "europe-pmc-open-access",
        "record_id": "PMC999999",
        "title": "Updated Open Record",
        "source_url": "https://europepmc.org/articles/PMC999999",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Authors, Europe PMC PMC999999",
        "rights_verified": True,
        "domains": ["scientific_research"],
    }
    existing = Document(
        id=uuid4(),
        filename="Old Title",
        storage_path="public://europe-pmc-open-access:PMC999999",
        mime_type="text/plain",
        file_size=10,
        status="processed",
        content_hash="old-hash",
        is_public=True,
        source_key=record["source_key"] if "source_key" in record else "europe-pmc-open-access:PMC999999",
        source_url=record["source_url"],
        source_license="CC-BY-4.0",
        source_license_url=record["license_url"],
        source_attribution=record["attribution"],
        source_license_verified_at=datetime.now(timezone.utc),
        document_metadata={"index_version": 1},
    )

    class RefreshDB:
        def __init__(self):
            self.added = []
            self.deleted = False

        def scalar(self, _stmt):
            return existing

        def query(self, _model):
            return SimpleNamespace(
                filter=lambda *_a: SimpleNamespace(
                    delete=lambda **_kw: setattr(self, "deleted", True)
                )
            )

        def add(self, obj):
            self.added.append(obj)

        def flush(self):
            pass

    db = RefreshDB()
    monkeypatch.setattr(public_corpus, "embed_texts", lambda texts: [[0.0] * 384 for _ in texts])

    doc, updated = public_corpus.ingest_public_document(
        db,
        record,
        "Refreshed open-access scientific evidence text.",
        allow_update=True,
    )
    assert updated is True
    assert db.deleted is True
    assert doc.document_metadata["index_version"] == 2
    assert any(isinstance(item, DocumentChunk) for item in db.added)


def test_domain_sources_routes_all_canonical_domains_and_auto_ingests_open_license_rag(monkeypatch):
    from app.services import domain_sources
    from app.services.research_information import CANONICAL_DOMAINS

    for dom in CANONICAL_DOMAINS:
        connectors = domain_sources._connectors_for_domain(dom, "test query")
        assert len(connectors) >= 2

    def fake_get(url, **_kwargs):
        if "doaj.org" in url:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "results": [{
                        "id": "doaj-art-101",
                        "bibjson": {
                            "title": "Smart Drip Irrigation Optimization with IoT Sensors",
                            "abstract": "Field experiments across semi-arid farms show IoT soil-moisture scheduling reduces water consumption by 34 percent while preserving crop yield.",
                            "year": "2025",
                            "month": "04",
                            "author": [{"name": "P. Kumar"}],
                            "identifier": [{"type": "doi", "id": "10.5555/doaj.101"}],
                            "journal": {
                                "title": "Open Agriculture Engineering",
                                "license": [{"type": "CC BY"}],
                            },
                        },
                    }]
                },
            )
        if "api.ies.ed.gov" in url:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "response": {
                        "docs": [{
                            "id": "EJ998877",
                            "title": "Adaptive AI Tutoring in Undergraduate STEM Courses",
                            "description": "Randomized evaluation of intelligent tutoring scaffolding across three semesters shows significant problem-solving gains in large university classes.",
                            "author": ["S. Lin"],
                            "source": "Journal of Educational Technology",
                            "publicationdateyear": 2026,
                        }]
                    }
                },
            )
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(domain_sources.requests, "get", fake_get)

    edu_rows, edu_meta = domain_sources.search_domain_sources(["AI tutoring higher education"], domain="education")
    assert len(edu_rows) >= 2
    assert "eric" in edu_meta["providers_used"]
    assert "doaj" in edu_meta["providers_used"]
    doaj_item = next(r for r in edu_rows if r.get("public_corpus_record"))
    assert doaj_item["license"] == "CC-BY-4.0"

    class InMemoryPublicDB:
        def __init__(self):
            self.items = []

        def scalar(self, _stmt):
            return None

        def add(self, obj):
            self.items.append(obj)

        def flush(self):
            for obj in self.items:
                if isinstance(obj, Document) and obj.id is None:
                    obj.id = uuid4()

    mem_db = InMemoryPublicDB()
    monkeypatch.setattr(public_corpus, "embed_texts", lambda texts: [[0.02] * 384 for _ in texts])

    added = public_corpus.auto_ingest_public_candidates(
        mem_db,
        [{**doaj_item, "content": doaj_item["content"] * 3}],
        max_new_docs=2,
    )
    assert added == 1
    assert any(isinstance(x, Document) and x.is_public is True for x in mem_db.items)
    assert any(isinstance(x, DocumentChunk) for x in mem_db.items)


def test_public_corpus_hybrid_ranking_accepts_relevant_abstracts_and_rejects_noise():
    from app.services.document_retrieval import hybrid_rank_document_candidates

    public_doc = SimpleNamespace(is_public=True)
    private_doc = SimpleNamespace(is_public=False)

    relevant_public_chunk = SimpleNamespace(
        id="c1",
        content="Clinical study evaluating metformin and glycemic control in type 2 diabetes management.",
    )
    noisy_public_chunk = SimpleNamespace(
        id="c2",
        content="Historical shipping tariffs and maritime insurance treaties in the nineteenth century.",
    )
    low_private_chunk = SimpleNamespace(
        id="c3",
        content="Diabetes treatment overview and monitoring notes.",
    )

    ranked = hybrid_rank_document_candidates(
        "type 2 diabetes glycemic management",
        [
            (relevant_public_chunk, public_doc, 0.52),  # sem=0.48, high lexical -> accepted for public
            (noisy_public_chunk, public_doc, 0.55),     # sem=0.45, lex=0.0 -> rejected
            (low_private_chunk, private_doc, 0.52),     # sem=0.48 < 0.65 -> private stays strict
        ],
        limit=5,
        minimum_score=0.65,
    )
    ids = [chunk.id for chunk, *_ in ranked]
    assert "c1" in ids
    assert "c2" not in ids
    assert "c3" not in ids

