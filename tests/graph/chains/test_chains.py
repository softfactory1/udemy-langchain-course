from typing import Literal

from langchain_core.messages.base import TextAccessor

from graph.chains.answer_grader import answer_grader, GradeAnswer
from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import hallucination_grader, GradeHallucinations
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.router import question_router, RouteQuery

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


@tracer.chain
@TEST_CASE_GENERATOR.generate("retriever_question, grader_question, answer")
def test_retrival_grader(retriever_question: str, grader_question: str, answer: str) -> None:
    docs = get_retriever(number_of_docs=10).invoke(retriever_question)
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



TEST_CASES = [
    TestCase(
        "hallucination grader question: agent memory, answer yes",
        question="agent memory",
        generation=None,
        no_hallucination=True,
    ),
    TestCase(
        "hallucination grader question: agent memory, answer no",
        question="agent memory",
        generation="In order to make pizza we need to first start with the dough",
        no_hallucination=False,
    ),
]
TEST_CASE_GENERATOR = TestCaseGenerator(*TEST_CASES)


@tracer.chain
@TEST_CASE_GENERATOR.generate("question, generation, no_hallucination")
def test_hallucination_grader(question: str, generation: str, no_hallucination: bool) -> None:
    docs = get_retriever().invoke(question)

    generation = generation or generation_chain.invoke({"context": docs, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": docs, "generation": generation}
    )
    assert res.binary_score == no_hallucination



TEST_CASES = [
    TestCase(
        "answer grader question: agent memory, answer yes",
        question="agent memory",
        generation=None,
        answered=True,
    ),
    TestCase(
        "answer grader question: agent memory, answer no",
        question="agent memory",
        generation="In order to make pizza we need to first start with the dough",
        answered=False,
    ),
]
TEST_CASE_GENERATOR = TestCaseGenerator(*TEST_CASES)


@tracer.chain
@TEST_CASE_GENERATOR.generate("question, generation, answered")
def test_answer_grader_chain(question: str, generation: str, answered: bool) -> None:
    docs = get_retriever().invoke(question)
    generation = generation or generation_chain.invoke({"context": docs, "question": question})
    res: GradeAnswer = answer_grader.invoke({"question": question, "generation": generation})
    assert res.binary_score == answered


TEST_CASES = [
    TestCase(
        "question router for vectorstore",
        question="agent memory",
        datasource="vectorstore",
    ),
    TestCase(
        "question router for websearch",
        question="how to make pizza",
        datasource="websearch",
    ),
]
TEST_CASE_GENERATOR = TestCaseGenerator(*TEST_CASES)

@tracer.chain
@TEST_CASE_GENERATOR.generate("question, datasource")
def test_question_router(question: str, datasource: Literal["vectorstore", "websearch"]) -> None:
    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == datasource
