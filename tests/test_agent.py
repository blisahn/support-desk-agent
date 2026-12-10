import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from support_agent.agent import ask, build_graph
from support_agent.api import app
from support_agent.config import get_settings
from support_agent.retriever import DocIndex
from support_agent.schemas import AgentAnswer
from support_agent.tools import make_tools

from .conftest import ScriptedChatModel


def call(name, args, id="call_1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


def final(**answer):
    return call("AgentAnswer", answer, id="final")


def make_graph(responses, fake_embeddings, client=None):
    settings = get_settings()
    index = DocIndex(settings.docs_dir, fake_embeddings)
    tools = make_tools(settings, index, client=client or TestClient(app))
    return build_graph(ScriptedChatModel(responses=responses), tools)


# --- validation of the final answer ---

def test_answer_without_evidence_context_is_valid():
    AgentAnswer(answer="ok", language="en", sources=["anything.md"])


def test_source_not_retrieved_is_rejected():
    with pytest.raises(ValidationError, match="not retrieved"):
        AgentAnswer.model_validate(
            {"answer": "...", "language": "en", "sources": ["refund_policy.md"]},
            context={"docs": {"attachments.md"}, "tickets": {}},
        )


def test_ticket_status_must_match_api():
    with pytest.raises(ValidationError, match="does not match"):
        AgentAnswer.model_validate(
            {"answer": "...", "language": "tr", "ticket": {"ticket_id": "TCK-1001", "status": "resolved"}},
            context={"docs": set(), "tickets": {"TCK-1001": "in_progress"}},
        )


def test_ticket_that_was_not_found_cannot_appear():
    with pytest.raises(ValidationError, match="not returned"):
        AgentAnswer.model_validate(
            {"answer": "...", "language": "tr", "ticket": {"ticket_id": "TCK-9999", "status": "open"}},
            context={"docs": set(), "tickets": {}},
        )


# --- full graph runs with a scripted model (no network, no key) ---

def test_ticket_question(fake_embeddings):
    graph = make_graph(
        [
            call("get_ticket_status", {"ticket_id": "TCK-1001"}),
            AIMessage(content="done"),
            final(
                answer="TCK-1001 kaydınız işlemde (in_progress).",
                language="tr",
                ticket={"ticket_id": "TCK-1001", "status": "in_progress"},
            ),
        ],
        fake_embeddings,
    )
    answer, used = ask(graph, "TCK-1001 kaydım ne durumda?")
    assert used == ["get_ticket_status"]
    assert answer.ticket.status == "in_progress"
    assert answer.sources == []


def test_both_tools(fake_embeddings):
    graph = make_graph(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_ticket_status", "args": {"ticket_id": "TCK-1001"}, "id": "a"},
                    {"name": "search_support_docs", "args": {"query": "upload attachment to ticket"}, "id": "b"},
                ],
            ),
            AIMessage(content="done"),
            final(
                answer="Your ticket is in progress. Use Add attachment in the portal.",
                language="en",
                ticket={"ticket_id": "TCK-1001", "status": "in_progress"},
                sources=["attachments.md"],
            ),
        ],
        fake_embeddings,
    )
    answer, used = ask(graph, "What is the status of TCK-1001 and how do I send an attachment?")
    assert sorted(used) == ["get_ticket_status", "search_support_docs"]
    assert answer.sources == ["attachments.md"]


def test_ticket_not_found(fake_embeddings):
    graph = make_graph(
        [
            call("get_ticket_status", {"ticket_id": "TCK-9999"}),
            AIMessage(content="done"),
            final(answer="TCK-9999 numaralı kayıt bulunamadı.", language="tr"),
        ],
        fake_embeddings,
    )
    answer, _ = ask(graph, "TCK-9999 kaydım ne durumda?")
    assert answer.ticket is None


def test_made_up_status_for_missing_ticket_is_rejected(fake_embeddings):
    graph = make_graph(
        [
            call("get_ticket_status", {"ticket_id": "TCK-9999"}),
            AIMessage(content="done"),
            final(answer="Kaydınız çözüldü.", language="tr", ticket={"ticket_id": "TCK-9999", "status": "resolved"}),
        ],
        fake_embeddings,
    )
    with pytest.raises(ValidationError):
        ask(graph, "TCK-9999 kaydım ne durumda?")


def test_invented_source_is_rejected(fake_embeddings):
    graph = make_graph(
        [
            call("search_support_docs", {"query": "upload attachment"}),
            AIMessage(content="done"),
            final(answer="...", language="en", sources=["attachments.md", "upload_faq.md"]),
        ],
        fake_embeddings,
    )
    with pytest.raises(ValidationError, match="upload_faq.md"):
        ask(graph, "How do I upload a file?")


def test_api_down_reaches_the_model_as_error(fake_embeddings):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    model_answer = final(answer="The ticket service is not reachable right now.", language="en")
    graph = make_graph(
        [call("get_ticket_status", {"ticket_id": "TCK-1001"}), AIMessage(content="done"), model_answer],
        fake_embeddings,
        client=httpx.Client(transport=httpx.MockTransport(refuse)),
    )
    state = graph.invoke({"messages": [("user", "Status of TCK-1001?")]})
    tool_msg = state["messages"][2]
    assert '"api_error"' in tool_msg.content
    assert state["answer"].ticket is None
