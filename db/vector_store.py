from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_postgres import PGVectorStore

from db.engine import ENGINE
from db.embeddings import EMBEDDING_TABLE, EMBEDDINGS


def get_vector_store_from_documents(documents: list[Document]) -> VectorStore:
    vector_store = create_vector_store()
    #source = documents[0].metadata["source"]
    vector_store.delete() #filter={"source": source})
    vector_store = PGVectorStore.from_documents(documents, EMBEDDINGS, ENGINE, EMBEDDING_TABLE)
    return vector_store


def create_vector_store() -> VectorStore:
    return PGVectorStore.create_sync(ENGINE, EMBEDDINGS, EMBEDDING_TABLE)
