import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict, cast
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document, DocumentChunk
from app.services.embeddings import embed_texts
from app.services.pdf_processor import (
    ExtractedPage,
    create_chunks,
    hash_extracted_content,
)
from app.services.research_information import CANONICAL_DOMAINS


MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "public_sources.json"
LICENSE_URLS = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "PDM-1.0": "https://creativecommons.org/publicdomain/mark/1.0/",
}


class PublicSourceProvider(TypedDict):
    id: str
    domains: list[str]
    full_text_policy: str
    allowed_licenses: list[str]
    allowed_hosts: list[str]


class PublicSourceManifest(TypedDict):
    version: int
    full_text_license_allowlist: list[str]
    sources: list[PublicSourceProvider]


class PublicDocumentProvenance(TypedDict):
    source_key: str
    title: str
    source_url: str
    source_license: str
    source_license_url: str
    source_attribution: str
    domains: list[str]


def _json_object(value: object, description: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object with string keys.")
    raw_object = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in raw_object):
        raise ValueError(f"{description} must be a JSON object with string keys.")
    return {
        key: item
        for key, item in raw_object.items()
        if isinstance(key, str)
    }


def _string_list(value: object, description: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a list of strings.")
    raw_values = cast(list[object], value)
    values = [
        item
        for item in raw_values
        if isinstance(item, str)
    ]
    if len(values) != len(raw_values):
        raise ValueError(f"{description} must be a list of strings.")
    return values


def load_public_source_manifest() -> PublicSourceManifest:
    with MANIFEST_PATH.open(encoding="utf-8") as manifest_file:
        payload: object = json.load(manifest_file)
    manifest_data = _json_object(payload, "Public-source manifest")
    raw_sources = manifest_data.get("sources")
    raw_licenses = manifest_data.get("full_text_license_allowlist")
    if not isinstance(raw_sources, list):
        raise ValueError(
            "Public-source manifest must contain sources and a license allowlist."
        )
    licenses = _string_list(
        raw_licenses,
        "Public-source license allowlist",
    )

    sources: list[PublicSourceProvider] = []
    for item in cast(list[object], raw_sources):
        provider_data = _json_object(item, "Public-source provider")
        provider_id = provider_data.get("id")
        domains = _string_list(
            provider_data.get("domains"),
            "Provider domains",
        )
        policy = provider_data.get("full_text_policy")
        allowed_licenses = _string_list(
            provider_data.get("allowed_licenses", []),
            "Provider allowed_licenses",
        )
        allowed_hosts = _string_list(
            provider_data.get("allowed_hosts", []),
            "Provider allowed_hosts",
        )
        if (
            not isinstance(provider_id, str)
            or not isinstance(policy, str)
        ):
            raise ValueError("A public-source provider has invalid metadata.")
        sources.append({
            "id": provider_id,
            "domains": domains,
            "full_text_policy": policy,
            "allowed_licenses": allowed_licenses,
            "allowed_hosts": allowed_hosts,
        })

    version = manifest_data.get("version")
    if not isinstance(version, int):
        raise ValueError("The public-source manifest must declare an integer version.")
    return {
        "version": version,
        "full_text_license_allowlist": licenses,
        "sources": sources,
    }


def validate_public_document_record(
    record: Mapping[str, object],
) -> PublicDocumentProvenance:
    manifest = load_public_source_manifest()
    providers = {item["id"]: item for item in manifest["sources"]}
    provider_id = str(record.get("provider_id") or "").strip()
    provider = providers.get(provider_id)
    if provider is None:
        raise ValueError(f"Unknown public-source provider: {provider_id or '(empty)'}")
    if provider.get("full_text_policy") != "per_record_license":
        raise ValueError(
            f"{provider_id} is metadata-only; its full text cannot be ingested."
        )

    allowed_licenses = set(manifest.get("full_text_license_allowlist", []))
    allowed_licenses &= set(provider.get("allowed_licenses", []))
    license_id = str(record.get("license") or "").strip()
    if license_id not in allowed_licenses or license_id not in LICENSE_URLS:
        raise ValueError(
            "Full-text ingestion requires an explicitly allowlisted "
            "CC0, CC BY 4.0, or public-domain-mark license."
        )
    if record.get("license_url") != LICENSE_URLS[license_id]:
        raise ValueError("The license URL does not match the declared license.")
    if record.get("rights_verified") is not True:
        raise ValueError(
            "Set rights_verified only after confirming the individual "
            "record's license and attribution."
        )

    source_url = str(record.get("source_url") or "").strip()
    parsed_source_url = urlparse(source_url)
    if (
        parsed_source_url.scheme != "https"
        or parsed_source_url.hostname not in set(provider["allowed_hosts"])
    ):
        raise ValueError("A valid HTTPS source_url is required.")
    title = str(record.get("title") or "").strip()
    attribution = str(record.get("attribution") or "").strip()
    record_id = str(record.get("record_id") or "").strip()
    if not title or not attribution or not record_id:
        raise ValueError("title, record_id, and attribution are required.")

    domains = _string_list(record.get("domains"), "Document domains")
    if not domains:
        raise ValueError("At least one canonical domain is required.")
    domains = list(dict.fromkeys(domains))
    if not set(domains).issubset(CANONICAL_DOMAINS):
        raise ValueError("All source domains must be canonical research domains.")
    if not set(domains).issubset(set(provider.get("domains", []))):
        raise ValueError("The source provider is not approved for those domains.")

    source_key = f"{provider_id}:{record_id}"
    if len(source_key) > 255:
        raise ValueError("The provider and record ID exceed the source-key limit.")

    return {
        "source_key": source_key,
        "title": title[:255],
        "source_url": source_url,
        "source_license": license_id,
        "source_license_url": LICENSE_URLS[license_id],
        "source_attribution": attribution,
        "domains": domains,
    }


def ingest_public_document(
    db: Session,
    record: Mapping[str, object],
    text: str,
    *,
    allow_update: bool = False,
) -> tuple[Document, bool]:
    provenance = validate_public_document_record(record)
    normalized_text = str(text or "").strip()
    if not normalized_text:
        raise ValueError("Public-source text cannot be empty.")

    pages: list[ExtractedPage] = [
        {"page_number": 1, "text": normalized_text}
    ]
    content_hash = hash_extracted_content(pages)
    existing = db.scalar(
        select(Document).where(
            Document.source_key == provenance["source_key"]
        )
    )
    if existing is not None:
        if existing.content_hash != content_hash:
            if not allow_update:
                raise ValueError(
                    "The source record already exists with different text. "
                    "Use a new record_id for a revised source snapshot."
                )
            chunks = create_chunks(pages)
            vectors = embed_texts([chunk["content"] for chunk in chunks])
            if len(vectors) != len(chunks):
                raise ValueError("Embedding count does not match source chunk count.")
            db.query(DocumentChunk).filter(
                DocumentChunk.document_id == existing.id
            ).delete(synchronize_session=False)
            for chunk, vector in zip(chunks, vectors):
                db.add(
                    DocumentChunk(
                        document_id=existing.id,
                        chunk_index=chunk["chunk_index"],
                        content=chunk["content"],
                        chunk_metadata={
                            "page_number": chunk["page_number"],
                            "domains": provenance["domains"],
                        },
                        embedding=vector,
                    )
                )
            existing.filename = provenance["title"]
            existing.file_size = len(normalized_text.encode("utf-8"))
            existing.content_hash = content_hash
            existing.source_license_verified_at = datetime.now(timezone.utc)
            existing.document_metadata = {
                "public_corpus": True,
                "domains": provenance["domains"],
                "index_version": int((existing.document_metadata or {}).get("index_version", 1)) + 1,
            }
            db.flush()
            return existing, True
        return existing, False

    chunks = create_chunks(pages)
    vectors = embed_texts([chunk["content"] for chunk in chunks])
    if len(vectors) != len(chunks):
        raise ValueError("Embedding count does not match source chunk count.")

    document = Document(
        user_id=None,
        session_id=None,
        filename=provenance["title"],
        storage_path=f"public://{provenance['source_key']}",
        mime_type="text/plain",
        file_size=len(normalized_text.encode("utf-8")),
        status="processed",
        content_hash=content_hash,
        is_public=True,
        source_key=provenance["source_key"],
        source_url=provenance["source_url"],
        source_license=provenance["source_license"],
        source_license_url=provenance["source_license_url"],
        source_attribution=provenance["source_attribution"],
        source_license_verified_at=datetime.now(timezone.utc),
        document_metadata={
            "public_corpus": True,
            "domains": provenance["domains"],
            "index_version": 1,
        },
    )
    db.add(document)
    db.flush()

    for chunk, vector in zip(chunks, vectors):
        db.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                chunk_metadata={
                    "page_number": chunk["page_number"],
                    "domains": provenance["domains"],
                },
                embedding=vector,
            )
        )
    return document, True


def auto_ingest_public_candidates(
    db: Session | None,
    candidates: list[dict[str, object]],
    *,
    max_new_docs: int = 4,
) -> int:
    """Safely index verified open-license (CC-BY-4.0 / CC0 / PDM-1.0) retrieved items into shared RAG."""
    if db is None or not candidates or max_new_docs <= 0:
        return 0

    added = 0
    seen_keys: set[str] = set()
    for item in candidates:
        if added >= max_new_docs or not isinstance(item, dict):
            break
        rec = item.get("public_corpus_record")
        text = str(item.get("content") or "").strip()
        if not isinstance(rec, dict) or len(text) < 180:
            continue
        provider_id = str(rec.get("provider_id") or "").strip()
        record_id = str(rec.get("record_id") or "").strip()
        source_key = f"{provider_id}:{record_id}"
        if not provider_id or not record_id or source_key in seen_keys:
            continue
        seen_keys.add(source_key)

        try:
            existing = db.scalar(
                select(Document.id).where(Document.source_key == source_key)
            )
            if existing is not None:
                continue
            begin_nested = getattr(db, "begin_nested", None)
            if callable(begin_nested):
                with begin_nested():
                    _, created = ingest_public_document(db, rec, text)
            else:
                _, created = ingest_public_document(db, rec, text)
            if created:
                added += 1
        except Exception:
            # Never fail a live research run if optional public RAG indexing skips an item.
            continue

    return added

