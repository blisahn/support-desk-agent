import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from .config import get_settings
from .schemas import Ticket

app = FastAPI(title="Support Desk Ticket API")


@lru_cache
def load_tickets() -> dict[str, Ticket]:
    path = get_settings().tickets_file
    records = json.loads(path.read_text(encoding="utf-8"))
    return {r["ticket_id"]: Ticket(**r) for r in records}


@app.get("/tickets/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: str) -> Ticket:
    ticket = load_tickets().get(ticket_id.strip().upper())
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    return ticket
