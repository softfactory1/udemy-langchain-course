from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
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


def format_docs(docs: list[Document]) -> str:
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


prompt_template = ChatPromptTemplate.from_template(
    """
Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:
    """
)


def get_messages_from_context(context: str, query: str) -> list[BaseMessage]:
    return prompt_template.format_messages(context=context, question=query)


def chunk_documents(documents: list[Document]) -> list[Document]:
    text_splitter = CharacterTextSplitter(
        chunk_size=SETTINGS.SPLITTER_CHUNK_SIZE,
        chunk_overlap=0,
    )
    texts = text_splitter.split_documents(documents)
    logger.info(f"Checked documents into {len(texts)} chunks")
    return texts


# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ============================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    vector_store = ingest_documents()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = get_llm()
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain


def invoke_retrieval_chain_with_lcel(query: str):
    retrieval_chain = create_retrieval_chain_with_lcel()
    return retrieval_chain.invoke({"question": query})


query = "What is Pinecone in machine learning?"
# response = simple_llm_call(query)
# logger.info(f"Simple LLM response: {response}")


# response = retrieval_chain_without_lcel(query)
# logger.info(f"Call RAG without LCEL, response: {response}")

response = invoke_retrieval_chain_with_lcel(query)
logger.info(f"Call RAG with LCEL, response: {response}")
