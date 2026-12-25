from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama

from settings import Settings


def get_llm():
    return ChatOllama(model=Settings.OLLAMA_MODEL)


def init_model():
    return init_chat_model(
        model_provider="ollama",
        model=Settings.OLLAMA_MODEL,
        reasoning_effort="medium",
    )
