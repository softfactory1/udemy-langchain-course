import json
from pathlib import Path
from typing import Annotated, Any, TypeVar

from pydantic import BeforeValidator
from pydantic_settings import BaseSettings, SettingsConfigDict, NoDecode

from schemas import Question

T = TypeVar("T")


def _read_json_file(value: Any) -> Any:
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text(encoding="utf-8"))
    return value


JsonFile = Annotated[T, NoDecode, BeforeValidator(_read_json_file)]


class _Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_API_KEY: str = "12345"
    OLLAMA_MODEL: str
    OLLAMA_EMBEDDINGS_MODEL: str
    OLLAMA_MODEL_KEEP_ALIVE: int | str | None
    OLLAMA_NUM_CTX: int | None = None
    OLLAMA_EMBEDDINGS_USE_TIKTOKEN_ENCODER: bool = False
    OLLAMA_JEV_MODEL: str | None = None

    TAVILY_API_KEY: str | None = None

    SEARX_HOST: str
    SEARXNG_MAX_RESULTS: int = 5

    PHOENIX_PROJECT_NAME: str = "udemy-langchain-course"
    PHOENIX_RAG_GIST_PROJECT_NAME: str = "rag-gist"
    PHOENIX_LANGGRAPH_PROJECT_NAME: str = "reflection-agent"
    PHOENIX_REFLEXION_AGENT_PROJECT_NAME: str = "reflexion-agent"
    PHOENIX_AGENTIC_RAG_SYSTEM_PROJECT_NAME: str = "agentic-rag"
    PHOENIX_MCP_HANDS_ON_PROJECT_NAME: str = "mcp-hands-on"
    PHOENIX_TRACES_ENDPOINT: str = "http://localhost:6006/v1/traces"
    PHOENIX_AUTO_INSTRUMENT: bool = True

    EMBEDDINGS_INDEX_NAME: str
    DB_CONNECTION_URL: str
    SOURCE_FILE_PATH: str
    LOADER_MAX_CHARACTERS: int = 1_000_000
    CHUNKING_STRATEGY: str = "basic"
    SPLITTER_CHUNK_SIZE: int = 1000

    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_BASE_URL: str | None = None

    EXAMPLE_QUESTIONS: JsonFile[dict[str, Question]] | None = None

Settings = _Settings()
