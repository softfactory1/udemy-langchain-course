from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from loguru import logger

from settings import SETTINGS
from embeddings_vector_store import get_vector_store_from_documents


def ingest_documents() -> VectorStore:
    logger.info("Ingesting...")
    loader = UnstructuredLoader(
        file_path=SETTINGS.SOURCE_FILE_PATH,
        chunking_strategy=SETTINGS.CHUNKING_STRATEGY,
        max_characters=SETTINGS.LOADER_MAX_CHARACTERS,
    )
    documents = loader.load()
    logger.info(f"Loaded document {documents}")

    text_splitter = CharacterTextSplitter(
        chunk_size=SETTINGS.SPLITTER_CHUNK_SIZE,
        chunk_overlap=0,
    )
    texts = text_splitter.split_documents(documents)
    return get_vector_store_from_documents(texts)


if __name__ == '__main__':
    ingest_documents()
