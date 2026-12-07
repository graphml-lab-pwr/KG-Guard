import logging
import os
from pathlib import Path

from tenacity import before_sleep_log, retry, stop_after_attempt, wait_incrementing

logger = logging.getLogger(__name__)

ROOT_PATH = Path(os.path.dirname(__file__)).parent.absolute()

LANGCHAIN_CACHE_PATH = ROOT_PATH / ".langchain.db"
LLM_RETRIES = 2

retry_llm_call = retry(
    stop=stop_after_attempt(5),
    wait=wait_incrementing(increment=1),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
