from langchain_ollama import ChatOllama

from settings import Settings


def get_llm():
    return ChatOllama(model=Settings.OLLAMA_MODEL)
