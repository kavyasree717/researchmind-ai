"""Seed the shared public domain RAG corpus (documents.is_public = true) across all 9 canonical domains.

Fetches explicitly open-licensed (CC-BY-4.0, CC0-1.0, PDM-1.0) records from:
- DOAJ Open Access Journals
- NIH ClinicalTrials.gov v2 (U.S. Public Domain)
- U.S. Federal Register (U.S. Public Domain)
- World Bank Open Knowledge & Documents (CC BY 4.0)

Usage (from backend/):
    python seed_domain_corpus.py
"""

from __future__ import annotations

import logging
from collections import Counter

from sqlalchemy import func, select

from app.database import SessionLocal
from app.models.document import Document, DocumentChunk
from app.services.domain_sources import (
    search_clinical_trials,
    search_doaj,
    search_federal_register,
    search_world_bank,
)
from app.services.public_corpus import auto_ingest_public_candidates

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Curated multi-angle seed topics across all 9 canonical domains
DOMAIN_SEED_TOPICS: dict[str, list[str]] = {
    "technology": [
        "retrieval augmented generation large language models",
        "cloud computing distributed systems architecture",
        "cybersecurity machine learning anomaly detection",
    ],
    "scientific_research": [
        "CRISPR gene editing mechanisms applications",
        "quantum error correction fault tolerant computing",
        "climate change ocean acidification marine ecosystems",
    ],
    "healthcare": [
        "type 2 diabetes pharmacotherapy glycemic management",
        "artificial intelligence medical imaging cancer screening",
        "cardiovascular risk prevention clinical outcomes",
    ],
    "automotive": [
        "lithium iron phosphate battery electric vehicles",
        "autonomous vehicle sensor fusion safety",
        "solid state battery electrolyte electric mobility",
    ],
    "agriculture": [
        "precision agriculture IoT smart irrigation",
        "sustainable crop rotation soil health",
        "machine learning crop yield prediction",
    ],
    "education": [
        "generative artificial intelligence higher education learning",
        "adaptive intelligent tutoring systems student outcomes",
        "digital literacy STEM curriculum pedagogy",
    ],
    "government_policy": [
        "digital public infrastructure governance policy",
        "artificial intelligence regulation governance framework",
        "clean energy transition public policy",
    ],
    "law": [
        "artificial intelligence copyright intellectual property",
        "data privacy regulation genomic health law",
        "algorithmic accountability administrative law",
    ],
    "general": [
        "global supply chain resilience nearshoring trade",
        "renewable energy storage grid economics",
        "sustainable urban water resource management",
    ],
}


def seed_all_domains(max_per_domain: int = 8) -> dict[str, int]:
    domain_counts: dict[str, int] = {}
    with SessionLocal() as db:
        for domain, topics in DOMAIN_SEED_TOPICS.items():
            candidates = []
            for topic in topics:
                candidates.extend(search_doaj(topic, domain=domain, max_results=6))
                if domain in {"healthcare", "scientific_research"}:
                    candidates.extend(search_clinical_trials(topic, max_results=3))
                if domain in {"government_policy", "agriculture", "education", "technology", "general"}:
                    candidates.extend(search_world_bank(topic, domain=domain, max_results=3))
                if domain in {"law", "government_policy", "automotive", "technology", "scientific_research"}:
                    candidates.extend(search_federal_register(topic, domain=domain, max_results=3))

            added = auto_ingest_public_candidates(
                db,
                candidates,
                max_new_docs=max_per_domain,
            )
            db.commit()
            domain_counts[domain] = added
            logger.info(
                "Domain %-20s: fetched=%2d candidates, newly_indexed=%2d public RAG docs",
                domain,
                len(candidates),
                added,
            )

        total_public_docs = db.scalar(
            select(func.count(Document.id)).where(Document.is_public.is_(True))
        ) or 0
        total_public_chunks = db.scalar(
            select(func.count(DocumentChunk.id))
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.is_public.is_(True))
        ) or 0
        logger.info(
            "Public RAG Corpus Totals: %d public documents, %d embedded chunks across domains.",
            total_public_docs,
            total_public_chunks,
        )
    return domain_counts


if __name__ == "__main__":
    summary = seed_all_domains(max_per_domain=8)
    print("Seed summary by domain:", dict(Counter(summary)))
