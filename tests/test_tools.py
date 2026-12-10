import json

import httpx
from fastapi.testclient import TestClient

from support_agent.api import app
from support_agent.config import get_settings
from support_agent.retriever import DocIndex, split_markdown
from support_agent.tools import fetch_ticket, make_tools


def tool_by_name(tools, name):
    return next(t for t in tools if t.name == name)


def test_ticket_found_through_api():
    # TestClient is an httpx.Client, so the real FastAPI app answers without a network
    result = fetch_ticket("TCK-1001", "http://ticket-api.test", 5, client=TestClient(app))
    assert result["result"] == "found"
    assert result["ticket"]["status"] == "in_progress"


def test_ticket_not_found():
    result = fetch_ticket("TCK-9999", "http://ticket-api.test", 5, client=TestClient(app))
    assert result == {"result": "not_found", "ticket_id": "TCK-9999"}


def test_api_unreachable_is_not_reported_as_not_found():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    result = fetch_ticket("TCK-1001", "http://ticket-api.test", 5, client=client)
    assert result["result"] == "api_error"
    assert "unreachable" in result["error"]


def test_api_timeout():
    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(slow))
    result = fetch_ticket("TCK-1001", "http://ticket-api.test", 5, client=client)
    assert result["result"] == "api_error"
    assert "timed out" in result["error"]


def test_api_server_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    result = fetch_ticket("TCK-1001", "http://ticket-api.test", 5, client=client)
    assert result["result"] == "api_error"


def test_timeout_is_passed_to_request():
    seen = {}

    def handler(request):
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetch_ticket("TCK-1", "http://ticket-api.test", 2.5, client=client)
    assert seen["timeout"]["read"] == 2.5


def test_split_markdown_keeps_doc_name_and_sections():
    text = "# Title\n\nintro\n\n## First\n\nhello\n\n## Second\n\nworld\n"
    chunks = split_markdown("guide.md", text)
    assert [c.section for c in chunks] == ["Title", "Title - First", "Title - Second"]
    assert all(c.doc == "guide.md" for c in chunks)


def test_search_docs_returns_doc_names(fake_embeddings):
    settings = get_settings()
    tools = make_tools(settings, DocIndex(settings.docs_dir, fake_embeddings))
    out = json.loads(tool_by_name(tools, "search_support_docs").invoke({"query": "how to upload attachment file to ticket"}))
    assert out["result"] == "ok"
    assert out["results"][0]["doc"] == "attachments.md"
    assert all("text" in r and "section" in r for r in out["results"])


def test_ticket_tool_returns_json(monkeypatch, fake_embeddings):
    settings = get_settings()
    tools = make_tools(settings, DocIndex(settings.docs_dir, fake_embeddings), client=TestClient(app))
    out = json.loads(tool_by_name(tools, "get_ticket_status").invoke({"ticket_id": "TCK-1003"}))
    assert out["result"] == "found"
    assert out["ticket"]["status"] == "resolved"
