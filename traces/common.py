from langfuse import Langfuse

from settings import Settings

langfuse = Langfuse(
    public_key=Settings.LANGFUSE_PUBLIC_KEY,
    secret_key=Settings.LANGFUSE_SECRET_KEY,
    base_url=Settings.LANGFUSE_BASE_URL,
)
