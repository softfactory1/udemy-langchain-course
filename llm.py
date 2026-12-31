from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama
from langchain_typesafe import TypeSafeClassifier

from settings import Settings


def get_llm():
    return ChatOllama(model=Settings.OLLAMA_MODEL)


def init_model():
    return init_chat_model(
        model_provider="ollama",
        model=Settings.OLLAMA_MODEL,
        reasoning_effort="medium",
    )


def get_jev_llm():
    # Managed Jev:
    # return TypeSafeClassifier()

    # Local Jev on Ollama. Same class, same API.
    return TypeSafeClassifier(
        base_url=Settings.OLLAMA_BASE_URL, model=Settings.OLLAMA_JEV_MODEL, api_key=Settings.OLLAMA_API_KEY
    )
