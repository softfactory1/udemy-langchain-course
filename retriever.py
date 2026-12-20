from db.vector_store import create_vector_store

vector_store = create_vector_store()  # the assumption data is in vector store already
retriever = vector_store.as_retriever()
