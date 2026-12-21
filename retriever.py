from langchain_core.vectorstores import VectorStoreRetriever

from db.vector_store import create_vector_store


def get_retriever(number_of_docs: int | None = None) -> VectorStoreRetriever:
    vector_store = create_vector_store()  # the assumption data is in vector store already
    search_kwargs = {"search_kwargs": {"k": number_of_docs}} if number_of_docs else {}
    return vector_store.as_retriever(**search_kwargs)
