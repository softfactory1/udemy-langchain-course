#from typing import Callable
#from llama_cpp import Llama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from settings import Settings

# an example of splitter length function
# def _get_splitter_length_function() -> Callable | None:
#     if not Settings.OLLAMA_EMBEDDINGS_TEXT_SPLITTER_PATH:
#         return None
#     tokenizer = Llama(
#         model_path=Settings.OLLAMA_EMBEDDINGS_TEXT_SPLITTER_PATH,
#         vocab_only=True, verbose=False
#     )
#
#     def count_tokens(text: str) -> int:
#         return len(tokenizer.tokenize(text.encode("utf-8"), add_bos=False))
#     return count_tokens

def get_text_splitter(chunk_size: int = 250, chunk_overlap: int = 0):
    # en example of splitter length function usage
    # length_function = _get_splitter_length_function()
    # return RecursiveCharacterTextSplitter(
    #     chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=length_function
    # )

    if Settings.OLLAMA_EMBEDDINGS_USE_TIKTOKEN_ENCODER:
         return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    return RecursiveCharacterTextSplitter()
