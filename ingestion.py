from langchain_community.document_loaders import WebBaseLoader
#from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_unstructured import UnstructuredLoader

from splitter import get_text_splitter
from vector_store import create_vector_store, get_vector_store_from_documents

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]


# docs = [
#     UnstructuredLoader(
#         web_url=url, chunking_strategy="basic", max_characters=1000000
#     ).load()
#     for url in urls
# ]
docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]


text_splitter = get_text_splitter()
doc_splits = text_splitter.split_documents(docs_list)
vector_store = get_vector_store_from_documents(doc_splits)
# vector_store = create_vector_store()
#retriever = vector_store.as_retriever()
