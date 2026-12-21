from langchain_core.messages.base import TextAccessor

from graph.chains.generation import generation_chain
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader

# using already loaded data, better approach would be load data to a test database?
from retriever import get_retriever
from settings import Settings
from tests.utils import TestCase, TestCaseGenerator, check_by_model
from tracer import get_tracer

tracer = get_tracer(__name__, Settings.PHOENIX_AGENTIC_RAG_SYSTEM_PROJECT_NAME)

TEST_CASES = [
    TestCase(
        "retriever: agent memory, grader: agent memory, answer yes",
        retriever_question="agent memory",
        grader_question="agent memory",
        answer="yes",
    ),
    TestCase(
        "retriever: agent memory, grader: pizza, answer no",
        retriever_question="agent memory",
        grader_question="pizza",
        answer="no",
    ),
    TestCase(
        "retriever: pizza, grader: pizza, answer no",
        retriever_question="pizza",
        grader_question="pizza",
        answer="no",
    ),
    TestCase(
        "retriever: pizza, grader: agent memory, answer no",
        retriever_question="pizza",
        grader_question="agent memory",
        answer="no",
    ),
]
TEST_CASE_GENERATOR = TestCaseGenerator(*TEST_CASES)


@TEST_CASE_GENERATOR.generate("retriever_question, grader_question, answer")
def test_retrival_grader(retriever_question: str, grader_question: str, answer: str) -> None:
    docs = get_retriever().invoke(retriever_question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": grader_question, "document": doc_txt}
    )

    assert res.binary_score == answer


TEST_CASES = [
    TestCase(
        "generation chain question: agent memory, answer yes",
        question="agent memory",
        generated=True,
    ),
    TestCase(
        "generation chain question: pizza, answer no",
        question="pizza",
        generated=False,
    ),
]
TEST_CASE_GENERATOR = TestCaseGenerator(*TEST_CASES)


@tracer.chain
@TEST_CASE_GENERATOR.generate("question, generated")
def test_generation_chain(question: str, generated: bool) -> None:
    docs = get_retriever().invoke(question)
    response: TextAccessor = generation_chain.invoke({"context": docs, "question": question})
    assert check_by_model(question, response) == generated
