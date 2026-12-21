import sys

from loguru import logger
from tqdm import tqdm

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end="", file=sys.stderr), colorize=True)
