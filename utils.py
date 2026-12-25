import functools
from functools import partial
from urllib.parse import urlparse

#from langchain_community.tools.searx_search.tool import SearxSearchResults
from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_community.document_transformers import Html2TextTransformer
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

    def search(self, queries: str | list[str], join_results: bool = False) -> str:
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

        results = self.searxng_client.batch(
            queries, config={"max_concurrency": Settings.SEARXNG_MAX_RESULTS})
        self._prepare_full_pages(results)

        logger.info(f"Getting {len(results)} results from SearXNG")
        if join_results:
            return "\n".join(
                [str(item.get('content') or item.get('snippet')) for result in results for item in result])
        return results
        #results = self.searxng_client.search(query)
        # contents = [r.content for r in results.results[:Settings.SEARXNG_MAX_RESULTS]]
        # return "\n".join(contents)

    def close(self):
        ...
        #self.searxng_client.close()

    def _prepare_full_pages(self, results):
        for snippets in results:
            links = [snippet['link'] for snippet in snippets]
            # using RunnableLambda allows content to be present in phoenix traces
            full_pages = RunnableLambda(fetch_full_text).invoke(links)
            for snippet in snippets:
                snippet['content'] = full_pages.get(snippet['link'], snippet['snippet'])


def fetch_full_text(urls: list[str], max_chars: int = 4000) -> dict:
    # ignore_load_errors in AsyncHtmlLoader doesn't catch not accessible local urls; so is_https is used.
    if not (urls := [url for url in urls if is_https_url(url)]):
        return {}
    docs = AsyncHtmlLoader(urls, ignore_load_errors=True).load()
    docs = Html2TextTransformer().transform_documents(docs)  # needs: html2text
    return {d.metadata.get("source"): d.page_content[:max_chars] for d in docs}


def is_https_url(url: str) -> bool:
    p = urlparse(url)
    return p.scheme.lower() in ("https",) and bool(p.netloc)


def get_web_response(prompt: str) -> str:
    client = SearXNGClient()
    return client.search(prompt, join_results=True)
