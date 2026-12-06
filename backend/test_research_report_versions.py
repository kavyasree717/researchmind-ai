from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.database import _normalize_database_url
from app.services.research_persistence import save_research_report


@pytest.mark.parametrize(
    ("database_url", "expected"),
    [
        (
            "postgres://user:pass@localhost/db",
            "postgresql+psycopg://user:pass@localhost/db",
        ),
        (
            "postgresql://user:pass@localhost/db",
            "postgresql+psycopg://user:pass@localhost/db",
        ),
        (
            "postgresql+psycopg://user:pass@localhost/db",
            "postgresql+psycopg://user:pass@localhost/db",
        ),
    ],
)
def test_database_url_uses_installed_psycopg_driver(database_url, expected):
    assert _normalize_database_url(database_url) == expected


class FakeQuery:
    def __init__(self, value):
        self.value = value

    def filter(self, *_args):
        return self

    def scalar(self):
        return self.value


class FakeDB:
    def __init__(self, latest_version):
        self.latest_version = latest_version
        self.saved_report = None

    def query(self, *_args):
        return FakeQuery(self.latest_version)

    def add(self, report):
        self.saved_report = report


@pytest.mark.parametrize(
    ("latest_version", "expected_version"),
    [(None, 1), (1, 2), (4, 5)],
)
def test_saving_report_increments_version_for_the_run(
    latest_version,
    expected_version,
):
    db = FakeDB(latest_version)
    session = SimpleNamespace(id=uuid4())
    run = SimpleNamespace(id=uuid4())

    report = save_research_report(
        db=db,
        session=session,
        run=run,
        report_data={
            "title": "Agentic AI report",
            "report_markdown": "Updated report",
        },
    )

    assert report is db.saved_report
    assert report.version == expected_version
    assert report.research_run_id == run.id
