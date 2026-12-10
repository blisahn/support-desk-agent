# Support Desk AI Agent

A small support desk agent you talk to from the command line. It can look up the status of a
support ticket and answer "how do I..." questions from the support docs. It replies in the
language you ask in (Turkish or English).

Built with LangGraph, FastAPI and OpenAI (chat model + embeddings, one API key).

## How it works

```
CLI question
   │
   ▼
LangGraph ──► agent node (ChatOpenAI with tools bound)
   ▲               │ model decides: no tool / one tool / both
   │               ▼
   └──────── tools node
                 ├─ get_ticket_status(ticket_id) ── HTTP GET /tickets/{id} ──► FastAPI (data/tickets.json)
                 └─ search_support_docs(query)   ── in-memory embedding search over docs/*.md
   │
   ▼
respond node ── structured output (Pydantic AgentAnswer)
             ── validated against this run's tool results
   │
   ▼
answer + ticket status + sources
```

- **Ticket tool** calls the API over HTTP with a 5 second timeout. It returns three different
  results: `found`, `not_found` (API answered 404) and `api_error` (API down, timeout, 5xx).
- **Docs tool** splits the Markdown files under `docs/` into sections, embeds them once on the
  first search and keeps the vectors in memory. A query returns the top matching passages with
  their document name.
- **Tool choice** is made by the model through tool calling. There is no keyword routing.
- **Answer validation**: the final answer is a Pydantic model. It is validated again with the
  evidence collected in the run as context. A source that `search_support_docs` didn't return
  in this run, or a ticket/status that didn't come from the API, makes validation fail. The CLI
  shows the answer as rejected instead of printing it.

## Project layout

```
support_agent/
  api.py         FastAPI ticket API
  tools.py       get_ticket_status, search_support_docs
  retriever.py   markdown chunking + in-memory vector search
  agent.py       LangGraph graph and prompts
  schemas.py     Pydantic models and answer validation
  cli.py         command line entry point
  config.py      settings from environment
data/tickets.json   sample tickets (TCK-1001, TCK-1002, TCK-1003)
docs/               support docs used for search
tests/              pytest suite (runs offline)
```

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=sk-...                         # your key, only needed for the CLI
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
TICKET_API_URL=http://127.0.0.1:8000
```

`.env` is in `.gitignore`. The key is never printed or logged.

## Run

Start the ticket API in one terminal:

```bash
uvicorn support_agent.api:app --port 8000
```

Check it:

```bash
curl http://127.0.0.1:8000/tickets/TCK-1001
curl http://127.0.0.1:8000/tickets/TCK-9999   # 404
```

Ask the agent in another terminal (`-v` prints which tools were called):

```bash
# ticket status from the API
python -m support_agent.cli -v "TCK-1001 kaydım ne durumda?"

# answer based on the docs, with source
python -m support_agent.cli -v "Destek kaydına nasıl ek dosya yüklerim?"

# both tools in one question
python -m support_agent.cli -v "TCK-1001 ne durumda ve destek ekibine nasıl ek dosya gönderirim?"

# ticket that doesn't exist
python -m support_agent.cli -v "TCK-9999 kaydım ne durumda?"
```

Run it without a question for an interactive prompt:

```bash
python -m support_agent.cli
```

Expected output, roughly (exact wording comes from the model):

```
$ python -m support_agent.cli -v "TCK-1001 ne durumda ve destek ekibine nasıl ek dosya gönderirim?"
TCK-1001 numaralı kaydınız şu anda işlemde (in_progress). Ek dosya göndermek için destek
portalında My Tickets > ilgili kayıt > Add attachment adımlarını izleyebilirsiniz...

Ticket: TCK-1001 (in_progress)
Sources: attachments.md
Tools used: get_ticket_status, search_support_docs
```

If the API is not running, the agent says the ticket service is unreachable. It doesn't say the
ticket doesn't exist.

## Tests

```bash
pytest -q
```

The tests don't need an API key or network access. The ticket API is called through FastAPI's
`TestClient`, API failures are simulated with `httpx.MockTransport`, embeddings are replaced by a
small hashing embedder, and the graph runs with a scripted chat model that returns tool calls.

Covered: ticket found, ticket not found, API unreachable / timeout / 5xx, timeout passed to the
request, doc search returning document names, both tools in one run, and rejected answers
(source not retrieved in the run, made-up ticket status).
