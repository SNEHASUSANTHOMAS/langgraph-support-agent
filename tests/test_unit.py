from fastapi.testclient import TestClient

from src.agent import SENSITIVE_PATTERNS
from src.ingest import chunk_markdown_by_heading
from src.main import app


def test_chunk_markdown_by_heading_preserves_section_path():
    md_text = (
        "# Installation\n\n"
        "Install uv using curl or pipx for fast Python package management.\n\n"
        "## macOS and Linux\n\n"
        "Run the official installer script from astral.sh to set up uv.\n"
    )
    chunks = chunk_markdown_by_heading("https://docs.astral.sh/uv/getting-started/", "uv", md_text)
    assert len(chunks) == 2
    assert chunks[0]["section"] == "uv > Installation"
    assert chunks[1]["section"] == "uv > Installation > macOS and Linux"


def test_sensitive_patterns_trigger_handoff():
    assert SENSITIVE_PATTERNS.search("Can you delete my account and all my data right now?")
    assert SENSITIVE_PATTERNS.search("I want to talk to a human please")
    assert not SENSITIVE_PATTERNS.search("How do I install uv on Ubuntu?")


def test_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

