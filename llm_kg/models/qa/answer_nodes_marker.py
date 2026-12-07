import asyncio
import logging
from asyncio import Semaphore
from typing import Any

from langchain.base_language import BaseLanguageModel
from langchain.prompts import ChatPromptTemplate
from openai import BadRequestError
from pydantic import create_model
from tqdm.asyncio import tqdm as tqdm_asyncio

from llm_kg.data.kg import graph_desc_to_nodes_triples_desc, nodes_desc_to_dict
from llm_kg.defaults import retry_llm_call
from llm_kg.utils.kg_utils import truncate_lines_to_tokens
from llm_kg.utils.prediction_cache import AnswerNodesCache

logger = logging.getLogger(__name__)


def _is_context_window_error(exc: BadRequestError) -> bool:
    return "ContextWindowExceededError" in str(exc)


class AnswerNodesMarker:
    def __init__(
        self,
        llm: BaseLanguageModel,
        prompt: ChatPromptTemplate,
        n_jobs: int,
        max_graph_tokens: int | None = None,
        cache: AnswerNodesCache | None = None,
    ) -> None:
        self.prompt = prompt
        self.llm = llm
        self.n_jobs = n_jobs
        self.max_graph_tokens = max_graph_tokens
        self.cache = cache

    def _build_chain(self, nodes: list[str], method: str):
        struct_dict: dict[str, Any]
        if method == "json_schema":
            struct_dict = {node: bool for node in nodes}
        else:
            struct_dict = {node: (bool, False) for node in nodes}
        NodesStruct = create_model("Nodes", **struct_dict)  # type: ignore[call-overload]  # dynamic pydantic fields
        structured_llm = self.llm.with_structured_output(NodesStruct, method=method)
        return self.prompt | structured_llm

    @retry_llm_call
    def mark(self, llm_answer: str, nodes_desc: str) -> str:
        nodes_only_desc, _ = graph_desc_to_nodes_triples_desc(nodes_desc)
        nodes = [node.replace('"', "") for node in nodes_desc_to_dict(nodes_only_desc) if node]
        inputs = {"llm_answer": llm_answer, "nodes": nodes_desc}
        try:
            output = self._build_chain(nodes, "json_schema").invoke(inputs)
        except BadRequestError:
            logger.warning("Falling back to function_calling due to invalid json_schema")
            output = self._build_chain(nodes, "function_calling").invoke(inputs)
        return output

    @retry_llm_call
    async def amark(self, llm_answer: str, nodes_desc: str, semaphore: Semaphore) -> dict[str, bool]:
        async with semaphore:
            cache_key = None
            if self.cache is not None:
                model_name = getattr(self.llm, "model_name")
                temperature = getattr(self.llm, "temperature")
                cache_key = AnswerNodesCache.make_key(model_name, temperature, str(self.prompt), llm_answer, nodes_desc)
                cached = self.cache.get(cache_key)
                if cached is not None:
                    logger.info("cache hit")
                    return cached

            nodes_only_desc, _ = graph_desc_to_nodes_triples_desc(nodes_desc)
            if self.max_graph_tokens is not None:
                nodes_only_desc = truncate_lines_to_tokens(nodes_only_desc, self.max_graph_tokens)
            nodes = [node.replace('"', "") for node in nodes_desc_to_dict(nodes_only_desc) if node]
            inputs = {"llm_answer": llm_answer, "nodes": nodes_only_desc}
            try:
                output = await self._build_chain(nodes, "json_schema").ainvoke(inputs)
            except BadRequestError as exc:
                if _is_context_window_error(exc):
                    logger.warning("Context window exceeded, skipping example (%d nodes)", len(nodes))
                    return {node: False for node in nodes}
                logger.warning("Falling back to function_calling due to invalid json_schema")
                try:
                    output = await self._build_chain(nodes, "function_calling").ainvoke(inputs)
                except BadRequestError as exc2:
                    if _is_context_window_error(exc2):
                        logger.warning("Context window exceeded, skipping example (%d nodes)", len(nodes))
                        return {node: False for node in nodes}
                    raise
            marks = output.model_dump()

            if self.cache is not None and cache_key is not None:
                self.cache.put(cache_key, marks)
            return marks

    def mark_many(self, llm_answers: list[str], nodes_descs: list[str]) -> list[dict[str, bool]]:
        semaphore = Semaphore(self.n_jobs)
        tasks = [
            self.amark(llm_answer, nodes_desc, semaphore) for llm_answer, nodes_desc in zip(llm_answers, nodes_descs)
        ]
        return asyncio.run(tqdm_asyncio.gather(*tasks))
