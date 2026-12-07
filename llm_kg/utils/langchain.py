import os
from pathlib import Path
from typing import Any

from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from llm_kg.defaults import LANGCHAIN_CACHE_PATH, LLM_RETRIES


def setup_langchain_llm_cache(cache_path: Path = LANGCHAIN_CACHE_PATH) -> None:
    set_llm_cache(SQLiteCache(database_path=str(cache_path)))


def get_llm(env_base_url: str, env_key: str, temperature: float, model_id: str, max_tokens: int) -> ChatOpenAI:
    base_url = os.getenv(env_base_url) if env_base_url else None
    api_key = os.getenv(env_key)
    assert api_key
    return ChatOpenAI(
        temperature=temperature,
        model=model_id,
        base_url=base_url,
        max_retries=LLM_RETRIES,
        api_key=SecretStr(api_key),
        max_tokens=max_tokens,  # type: ignore[call-arg]  # pydantic alias of max_completion_tokens
    )


def get_prompt(
    system_prompt: str,
    human_prompt: str,
) -> ChatPromptTemplate:
    messages: list[Any] = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))

    prompt_template = PromptTemplate.from_template(human_prompt)
    messages.append(HumanMessagePromptTemplate(prompt=prompt_template))
    return ChatPromptTemplate.from_messages(messages)
