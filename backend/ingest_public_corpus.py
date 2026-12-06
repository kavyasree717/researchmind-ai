import argparse
import json
from pathlib import Path
from typing import Any

from app.database import SessionLocal
from app.services.public_corpus import ingest_public_document


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as manifest_file:
        payload = json.load(manifest_file)
    records = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("Ingestion manifest must contain a documents list.")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Every public-corpus document entry must be an object.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest locally supplied, explicitly licensed public text."
    )
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    records = _read_manifest(manifest_path)

    created = 0
    unchanged = 0
    with SessionLocal() as db:
        with db.begin():
            for record in records:
                text_path = Path(str(record.get("text_path") or ""))
                if not text_path.is_absolute():
                    text_path = manifest_path.parent / text_path
                text = text_path.read_text(encoding="utf-8")
                _, was_created = ingest_public_document(db, record, text)
                if was_created:
                    created += 1
                else:
                    unchanged += 1

    print(f"Public corpus ingestion complete: {created} added, {unchanged} unchanged.")


if __name__ == "__main__":
    main()
