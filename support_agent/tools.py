import json

import httpx
from langchain_core.tools import BaseTool, tool

from .config import Settings

TICKET_TOOL = "get_ticket_status"


def fetch_ticket(ticket_id: str, base_url: str, timeout: float, client: httpx.Client | None = None) -> dict:
    """Call the ticket API. Not found and API errors give different results."""
    ticket_id = ticket_id.strip().upper()
    url = f"{base_url}/tickets/{ticket_id}"
    try:
        if client is not None:
            resp = client.get(url, timeout=timeout)
        else:
            resp = httpx.get(url, timeout=timeout)
    except httpx.TimeoutException:
        return {"result": "api_error", "ticket_id": ticket_id, "error": "ticket API timed out"}
    except httpx.HTTPError as e:
        return {"result": "api_error", "ticket_id": ticket_id, "error": f"ticket API unreachable ({type(e).__name__})"}

    if resp.status_code == 404:
        return {"result": "not_found", "ticket_id": ticket_id}
    if resp.status_code != 200:
        return {"result": "api_error", "ticket_id": ticket_id, "error": f"ticket API returned {resp.status_code}"}

    try:
        data = resp.json()
    except ValueError:
        return {"result": "api_error", "ticket_id": ticket_id, "error": "ticket API returned invalid JSON"}
    return {"result": "found", "ticket": data}


def make_tools(settings: Settings, client: httpx.Client | None = None) -> list[BaseTool]:
    @tool(TICKET_TOOL)
    def get_ticket_status(ticket_id: str) -> str:
        """Look up a support ticket by its id (e.g. TCK-1001) and return its current status."""
        result = fetch_ticket(ticket_id, settings.ticket_api_url, settings.http_timeout, client)
        return json.dumps(result, ensure_ascii=False)

    return [get_ticket_status]
