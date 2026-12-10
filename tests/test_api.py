from fastapi.testclient import TestClient

from support_agent.api import app

client = TestClient(app)


def test_get_existing_ticket():
    resp = client.get("/tickets/TCK-1001")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ticket_id"] == "TCK-1001"
    assert body["status"] == "in_progress"


def test_ticket_id_is_case_insensitive():
    assert client.get("/tickets/tck-1002").json()["ticket_id"] == "TCK-1002"


def test_unknown_ticket_returns_404():
    resp = client.get("/tickets/TCK-9999")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]
