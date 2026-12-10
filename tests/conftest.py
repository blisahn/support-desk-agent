import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    # make sure nothing in the tests can use a real key or a real server
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TICKET_API_URL", "http://ticket-api.test")
    monkeypatch.setenv("TICKETS_FILE", str(ROOT / "data" / "tickets.json"))
    monkeypatch.setenv("DOCS_DIR", str(ROOT / "docs"))


class FakeEmbeddings(Embeddings):
    """Bag of words hashed into a fixed size vector. Good enough to rank our docs."""

    dim = 256

    def _embed(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for word in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self.dim] += 1
        return v.tolist()

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written AI messages in order, ignores the input."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        # base class does not accept method=..., which ChatOpenAI needs
        return super().with_structured_output(schema)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.responses[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()
