from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import CharacterTextSplitter
from loguru import logger
from phoenix.otel import register

from ingestiation import ingest_documents
from settings import SETTINGS


tracer_provider = register(
    project_name=SETTINGS.PHOENIX_RAG_GIST_PROJECT_NAME,     # project name shown in Phoenix
    endpoint=SETTINGS.PHOENIX_TRACES_ENDPOINT,    # OTLP over HTTP
    auto_instrument=SETTINGS.PHOENIX_AUTO_INSTRUMENT,  # picks up openinference-instrumentation-langchain
    batch=True,
)
tracer = tracer_provider.get_tracer(__name__)


def get_llm() -> BaseChatModel:
    return ChatOllama(model=SETTINGS.OLLAMA_MODEL)


def simple_llm_call(query: str):
    llm = get_llm()
    return llm.invoke([HumanMessage(content=query)])


def format_docs(docs: list[Document]):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ============================================================================
# IMPLEMENTATION 1: Without LCEL (Simple Function-Based Approach)
# ============================================================================
def retrieval_chain_without_lcel(query: str) -> str:
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """

    vector_store = ingest_documents()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    query_docs = retriever.invoke(query)
    context = format_docs(query_docs)
    messages = get_messages_from_context(context=context, query=query)
    llm = get_llm()
    response = llm.invoke(messages)
    return response.content


def get_messages_from_context(context: str, query: str) -> list[BaseMessage]:
    template = ChatPromptTemplate.from_template(
        """
Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:
        """
    )
    return template.format_messages(context=context, question=query)


def chunk_documents(documents: list[Document]) -> list[Document]:
    text_splitter = CharacterTextSplitter(
        chunk_size=SETTINGS.SPLITTER_CHUNK_SIZE,
        chunk_overlap=0,
    )
    texts = text_splitter.split_documents(documents)
    logger.info(f"Checked documents into {len(texts)} chunks")
    return texts


query = "What is Pinecone in machine learning?"
# response = simple_llm_call(query)
# logger.info(f"Simple LLM response: {response}")


response = retrieval_chain_without_lcel(query)
logger.info(f"Call RAG without LCEL response: {response}")