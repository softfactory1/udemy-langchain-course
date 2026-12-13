from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from settings import Settings


reflection_prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content=(
                """
                You are a viral twitter influencer grading a tweet. Generate critique and recommendations for the user's tweet.
                Always provide detailed recommendations, including requests for length, virality, style, etc.
                Never gives empty response. If you have nothing to add response with answer: I have nothing to add.                
                """
            )
        ),
        MessagesPlaceholder(variable_name="messages"),
        # a quite important human message as the last one, without it sometimes reflection chain gives empty response
        HumanMessage(content="Critique the latest tweet above and give detailed recommendations."),
    ]
)

generation_prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content=(
                """
            You are a twitter techie influencer assistant tasked with writing excellent twitter posts.
            Generate the best twitter post possible for the user's request.
            If the user provides critique, respond with a revised version of your previous attempts.    
                """
            )
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)


llm = ChatOllama(model=Settings.OLLAMA_MODEL, num_ctx=Settings.OLLAMA_NUM_CTX)
generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm
