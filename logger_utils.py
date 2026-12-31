import time
from contextlib import contextmanager

from loguru import logger

@contextmanager
def log_latency():
    start = time.perf_counter()
    yield
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(f"latency:  {elapsed_ms:.0f} ms/{elapsed_ms/1000:.0f} s")