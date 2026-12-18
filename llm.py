from langchain_ollama import ChatOllama

from settings import Settings

llm = ChatOllama(model=Settings.OLLAMA_MODEL)
