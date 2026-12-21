from typing import Any, Callable

import pytest

from llm import get_llm


llm = get_llm()

class TestCase(dict):
    """Single test case, as dict of test params, used by TestCaseGenerator."""

    __test__ = False  # prevents pytest from collecting this class as a test class

    def __init__(self, description: str = "", **items: Any):
        """
        Args:
            description (str): description of the test case, displayed when test is invoked
            items: collection of keyword value arguments
        """
        self.description = description
        super().__init__(**items)


class TestCaseGenerator:
    """'Wrapper' class for pytest.mark.parametrize which allows to specify test cases by param names.

    Example of usage:

    # import
    from tests.utils2 import TestCase, TestCaseGenerator

    # in test class a property of the following structure could be defined
    TEST_CASE_GENERATOR = TestCaseGenerator(
        TestCase("description 1", param_1=<value_1_1>, param_2=<value_1_2>),
        TestCase("description 2", param_1=<value_2_1>, param_2=<value_2_2>),
        ...
    )

    # apply TEST_CASE_GENERATOR to test method
    @TEST_CASE_GENERATOR.generate("param_1, param_2, ...")
    def test_method(self, param_1, param_2, ...):
        ...

    Notes:
        Order of param names in call of generate decorator should be the same
        as order of parameters in test function signature.
        TestCase object should have all params used in
        generate decorator and order of these params can be arbitrary.
    """

    __test__ = False  # prevents pytest from collecting this class as a test class

    def __init__(self, *test_cases: TestCase):
        """
        Args:
            test_cases (TestCase): a collection of TestCase objects
        """
        self.test_cases = test_cases

    def generate(self, params_names: str | list[str], **kwargs: dict) -> Callable:
        """Decorator method as wrapper for pytest.mark.parametrize.

        Method uses collection of test cases, included in self.test_cases passed to pytest.mark.parametrize decorator.

        Args:
            params_names: comma-separated arguments for test params names, can be also a list of arguments.
            kwargs: additional arguments passed to pytest.mark.parametrize

        Returns:
            Test function decorated by pytest.mark.parametrize decorator.

        """

        if isinstance(params_names, list):
            params_names = ", ".join(params_names)

        def _generate(test_function: Callable) -> Callable:
            all_params_names = [name.strip() for name in params_names.split(",")]
            params_names_set = set(all_params_names)
            pytest_params = []
            for idx, test_case in enumerate(self.test_cases, start=1):
                if not params_names_set == set(test_case.keys()):
                    raise ValueError(
                        f"TestCase at position: {idx} [{test_case.description}] "
                        f"should have specified exactly these fields: {params_names}."
                    )
                values = [test_case[name] for name in all_params_names]
                pytest_params.append(pytest.param(*values, id=test_case.description))

            return pytest.mark.parametrize(params_names, pytest_params, **kwargs)(test_function)  # type: ignore[arg-type]

        return _generate


def check_by_model(question: str, response: str) -> bool:
    prompt = f"""
    Having the following question: \n'{question}'\n and response: \n'{response}'\n
    check if the response includes information asked by question in a positive way,
    answer with one word, 'yes' if that's true, 'no' otherwise. 
    """
    check_response = llm.invoke(prompt)
    return check_response.content == "yes"
