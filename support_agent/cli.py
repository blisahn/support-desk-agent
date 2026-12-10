import argparse
import sys

import openai
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import ValidationError

from .agent import ask, build_graph
from .config import get_settings
from .retriever import DocIndex
from .tools import make_tools


def create_agent():
    settings = get_settings()
    if not settings.openai_api_key:
        sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")

    llm = ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, temperature=0, timeout=30)
    embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key, timeout=30)
    index = DocIndex(settings.docs_dir, embeddings)
    return build_graph(llm, make_tools(settings, index))


def print_answer(graph, question: str, verbose: bool) -> None:
    try:
        answer, used = ask(graph, question)
    except openai.AuthenticationError:
        # the error text contains part of the key, don't print it
        print("Error: OpenAI rejected the API key. Check OPENAI_API_KEY in .env.")
        return
    except ValidationError as e:
        print(f"Rejected answer, it did not match the tool results:\n{e}")
        return
    except Exception as e:  # openai / network errors
        print(f"Error: {type(e).__name__}: {e}")
        return

    print(answer.answer)
    if answer.ticket:
        print(f"\nTicket: {answer.ticket.ticket_id} ({answer.ticket.status})")
    if answer.sources:
        print("Sources: " + ", ".join(answer.sources))
    if verbose:
        print(f"Tools used: {', '.join(used) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the support desk agent.")
    parser.add_argument("question", nargs="?", help="question to ask; starts a prompt if empty")
    parser.add_argument("-v", "--verbose", action="store_true", help="show which tools were called")
    args = parser.parse_args()

    graph = create_agent()

    if args.question:
        print_answer(graph, args.question, args.verbose)
        return

    print("Support desk agent. Type 'q' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"q", "quit", "exit"}:
            break
        if question:
            print_answer(graph, question, args.verbose)


if __name__ == "__main__":
    main()
