from langchain_ollama import OllamaEmbeddings
from langchain_postgres import Column

from settings import Settings

EMBEDDING_TABLE = Settings.EMBEDDINGS_INDEX_NAME
EMBEDDING_MODEL = Settings.OLLAMA_EMBEDDINGS_MODEL
EMBEDDINGS = OllamaEmbeddings(model=EMBEDDING_MODEL)
EMBEDDING_SIZE = len(EMBEDDINGS.embed_query("test"))
METADATA_COLUMNS = [
    Column("source", "TEXT"),
    Column("page", "INTEGER"),
]
METADATA_NAMES = ["source", "page"]