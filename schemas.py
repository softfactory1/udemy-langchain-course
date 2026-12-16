from pydantic import BaseModel, Field


class ReflectionAnswer(BaseModel):
    """
    Your reflection answer on the initial answer.
    """
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous")


class AnswerQuestion(BaseModel):
    """Answer the question."""
    answer: str = Field(description="~250 word detailed answer to the question.")
    reflection: ReflectionAnswer = Field(
        description=(
            "Your reflection answer on the initial answer."
            # the following description is because of Ollama usage where langchain ollama formats the response for
            # the reflection field as a one string not suitable for conversion to ReflectionAnswer pydantic type
            # so the following is explicit procedure to do it
            "It should be a JSON object (not a string) with two string keys: "
            "'missing' (critique of what is missing) and 'superfluous' (critique of what is superfluous)"
        )
    )
    search_queries: list[str] = Field(
        description="1-3 search queries for researching improvements to address the critique of your current answer."
    )


class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question."""

    references: list[str] = Field(
        description="Citations motivating your updated answer."
    )
