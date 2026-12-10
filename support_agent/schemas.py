from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, model_validator


class Ticket(BaseModel):
    ticket_id: str
    subject: str
    status: str
    priority: str
    assigned_team: str
    created_at: str
    updated_at: str
    last_note: str = ""


class TicketInfo(BaseModel):
    ticket_id: str
    status: str


class AgentAnswer(BaseModel):
    """Final answer shown to the user."""

    answer: str = Field(description="Answer text, written in the same language as the question.")
    language: Literal["tr", "en"] = Field(description="Language of the question.")
    ticket: TicketInfo | None = Field(
        default=None,
        description="Only set if get_ticket_status returned a found ticket. Copy id and status exactly.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Document names (e.g. attachments.md) returned by search_support_docs that the answer uses.",
    )

    @model_validator(mode="after")
    def check_against_evidence(self, info: ValidationInfo) -> "AgentAnswer":
        # evidence is passed as validation context: what the tools really returned in this run
        evidence = info.context
        if not evidence:
            return self

        retrieved = evidence.get("docs", set())
        unknown = [s for s in self.sources if s not in retrieved]
        if unknown:
            raise ValueError(f"sources not retrieved in this run: {unknown}")

        if self.ticket is not None:
            found = evidence.get("tickets", {})
            status = found.get(self.ticket.ticket_id.upper())
            if status is None:
                raise ValueError(f"ticket {self.ticket.ticket_id} was not returned by the ticket API")
            if status != self.ticket.status:
                raise ValueError(
                    f"ticket status {self.ticket.status!r} does not match API status {status!r}"
                )
        return self
