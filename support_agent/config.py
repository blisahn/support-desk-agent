import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    chat_model: str
    embedding_model: str
    ticket_api_url: str
    tickets_file: Path
    docs_dir: Path
    http_timeout: float = 5.0


def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        ticket_api_url=os.getenv("TICKET_API_URL", "http://127.0.0.1:8000").rstrip("/"),
        tickets_file=Path(os.getenv("TICKETS_FILE", ROOT / "data" / "tickets.json")),
        docs_dir=Path(os.getenv("DOCS_DIR", ROOT / "docs")),
    )
