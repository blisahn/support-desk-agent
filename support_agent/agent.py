import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from .schemas import AgentAnswer
from .tools import DOCS_TOOL, TICKET_TOOL

SYSTEM_PROMPT = """You are a support desk assistant.

You have two tools:
- get_ticket_status: look up a ticket by id.
- search_support_docs: search the support documentation.

Use the tools to answer. If a question needs both a ticket status and a procedure, call both.
Only use facts that come from tool results. Never guess a ticket status or invent documents.
If the ticket is not found or the ticket API is unreachable, say so clearly; these are different cases.
If the docs have nothing relevant, say you could not find it.
Always reply in the language of the user's question (Turkish or English)."""

FINAL_PROMPT = """Write the final answer for the user based on the conversation above.
- Same language as the user's question.
- `ticket`: fill only if get_ticket_status returned "found"; copy ticket_id and status exactly. Otherwise null.
- `sources`: names of documents (the "doc" field) from search_support_docs results you actually used. Empty if none."""


class State(MessagesState):
    answer: AgentAnswer | None


def collect_evidence(messages) -> dict:
    """What the tools actually returned during this run."""
    docs: set[str] = set()
    tickets: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            data = json.loads(msg.content)
        except (TypeError, json.JSONDecodeError):
            continue
        if msg.name == DOCS_TOOL and data.get("result") == "ok":
            docs.update(r["doc"] for r in data["results"])
        elif msg.name == TICKET_TOOL and data.get("result") == "found":
            t = data["ticket"]
            tickets[t["ticket_id"].upper()] = t["status"]
    return {"docs": docs, "tickets": tickets}


def build_graph(llm: BaseChatModel, tools: list[BaseTool]):
    llm_with_tools = llm.bind_tools(tools)
    structured_llm = llm.with_structured_output(AgentAnswer, method="function_calling")

    def agent(state: State):
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [llm_with_tools.invoke(messages)]}

    def route(state: State):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "respond"

    def respond(state: State):
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"], HumanMessage(FINAL_PROMPT)]
        draft = structured_llm.invoke(messages)
        # validate again, this time against what the tools returned
        answer = AgentAnswer.model_validate(
            draft.model_dump(), context=collect_evidence(state["messages"])
        )
        return {"answer": answer}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("respond", respond)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", "respond"])
    graph.add_edge("tools", "agent")
    graph.add_edge("respond", END)
    return graph.compile()


def ask(graph, question: str) -> tuple[AgentAnswer, list[str]]:
    """Run the graph. Returns the answer and the names of tools that were called."""
    state = graph.invoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 10})
    used = [m.name for m in state["messages"] if isinstance(m, ToolMessage)]
    return state["answer"], used
