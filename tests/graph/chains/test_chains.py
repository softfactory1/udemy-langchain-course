from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader

# using already loaded data, better approach would be load data to a test database?
from retriever import retriever
from tests.utils import TestCase, TestCaseGenerator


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
    docs = retriever.invoke(retriever_question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": grader_question, "document": doc_txt}
    )

    assert res.binary_score == answer
