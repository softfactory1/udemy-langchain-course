from functools import partial

from langchain_community.tools.searx_search.tool import SearxSearchResults
from langchain_community.utilities import SearxSearchWrapper
from langchain_core.runnables import RunnableLambda

from loguru import logger
#from pyserxng import LocalSearXNGClient

from settings import Settings


class SearXNGClient:
    def __init__(self):
        #self.searxng_client = LocalSearXNGClient(Settings.SEARX_HOST)

        # self.searxng_client = SearxSearchResults(
        #     wrapper=SearxSearchWrapper(searx_host=Settings.SEARX_HOST),
        #     num_results=Settings.SEARXNG_MAX_RESULTS,
        # )

        # with self.searxng_client as client:
        #     if not client.test_connection():
        #         raise ConnectionError("Could not connect to SearXNG")
        # if not self.searxng_client.test_connection():
        #     raise ConnectionError("Could not connect to SearXNG")
        self.query_history: list[str | list[str]] = []

    def search(self, queries: str | list[str]) -> str:
        # with self.searxng_client as client:
        #     results = client.search(query)
        #     contents = [r.content for r in results.results[:SETTINGS.SEARXNG_MAX_RESULTS]]
        #     return "\n".join(contents)
        #     raise Exception("Could not connect to SearXNG")

        queries  = [queries] if isinstance(queries, str) else queries
        # if queries in self.query_history:
        #     logger.info(f"Searing query {queries} repeated, skipping!")
        #     return ""
        self.query_history.append(queries)

        wrapper = SearxSearchWrapper(searx_host=Settings.SEARX_HOST)
        self.searxng_client = RunnableLambda(
            partial(wrapper.results, num_results=Settings.SEARXNG_MAX_RESULTS)
        )

        results = self.searxng_client.batch(queries, config={"max_concurrency": 5})
        logger.info(f"Getting {len(results)} results from SearXNG")
        return results
        # import json
        # r = json.load(results[0])
        # json.
        ok = 1
        #results = self.searxng_client.search(query)
        # contents = [r.content for r in results.results[:Settings.SEARXNG_MAX_RESULTS]]
        # return "\n".join(contents)

    def close(self):
        ...
        #self.searxng_client.close()
