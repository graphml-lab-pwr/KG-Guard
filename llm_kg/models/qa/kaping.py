import asyncio
import logging
import warnings
from asyncio import Semaphore
from enum import Enum
from functools import partial
from typing import Any

import openai
from langchain.base_language import BaseLanguageModel
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, field_validator
from tqdm.asyncio import tqdm as tqdm_asyncio

from llm_kg.data.kg import desc_to_entries, graph_desc_to_nodes_triples_desc, nodes_desc_to_dict
from llm_kg.defaults import retry_llm_call
from llm_kg.models.qa.qa_predictor import QAPredictor
from llm_kg.utils.kg_utils import truncate_to_tokens
from llm_kg.utils.prediction_cache import QACache

logger = logging.getLogger(__name__)


class StructuredKaping(QAPredictor[str]):
    REASONING_DESCRIPTION = "summary of the reasoning for the answer"
    ANSWER_DESCRIPTION = "list of node names that are the answer"
    TRIPLES_DESCRIPTION = "list of triples that were used to answer the question"
    MAX_ENUM_COUNT = 1000
    MAX_ENUM_VALUE_LENGTH = 100

    def __init__(
        self,
        llm: BaseLanguageModel,
        prompt: ChatPromptTemplate,
        n_jobs: int,
        max_graph_tokens: int | None = None,
        include_raw: bool = False,
        cache: QACache | None = None,
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.n_jobs = n_jobs
        self.max_graph_tokens = max_graph_tokens
        self.include_raw = include_raw
        self.cache = cache

    @retry_llm_call
    async def apredict(
        self, question: str, graph: str, semaphore: Semaphore
    ) -> tuple[str | None, list[str], list[str]] | tuple[str | None, list[str], list[str], str | None]:
        async with semaphore:
            cache_key = None
            if self.cache is not None and not self.include_raw:
                model_name = getattr(self.llm, "model_name")
                temperature = getattr(self.llm, "temperature")
                cache_key = QACache.make_key(model_name, temperature, str(self.prompt), question, graph)
                cached = self.cache.get(cache_key)
                if cached is not None:
                    logger.info("cache hit")
                    return cached

            answer_options, triples = self._extract_entities_triples_from_graph(graph)
            answer_options = answer_options + ["unknown"]
            triples = triples + ["unknown"]

            use_answer_enum, use_triple_enum = self._determine_enum_usage(answer_options, triples)

            model = self._create_dynamic_model(
                answer_options,
                triples,
                use_answer_enum=use_answer_enum,
                use_triple_enum=use_triple_enum,
            )

            structured_llm = self.llm.with_structured_output(model, include_raw=self.include_raw)
            chain = self.prompt | structured_llm

            if self.max_graph_tokens is not None:
                graph = truncate_to_tokens(graph, self.max_graph_tokens)

            try:
                result: Any = await chain.ainvoke({"question_input": question, "graph": graph})
            except openai.InternalServerError:
                print(f"InternalServerError for question: {question}, returning None")
                return (None, [], [], None) if self.include_raw else (None, [], [])

            parsed: Any
            if self.include_raw:
                raw_text = result["raw"].content
                assert raw_text is not None, f"raw_text is None for question: {question}"
                parsed = result.get("parsed")
                assert parsed is not None, f"parsed is None for question: {question}"
            else:
                parsed = result

            assert parsed is not None, f"Result is None for question: {question}"
            reasoning = parsed.reasoning

            answers = [a.value if hasattr(a, "value") else a for a in parsed.answer]
            triples = [t.value if hasattr(t, "value") else t for t in parsed.triples]
            answers = self._remove_duplicates_preserve_order(answers)
            triples = self._remove_duplicates_preserve_order(triples)

            if self.include_raw:
                return reasoning, answers, triples, raw_text

            if self.cache is not None and cache_key is not None:
                self.cache.put(cache_key, reasoning, answers, triples)
            return reasoning, answers, triples

    def predict_many(
        self, questions: list[str], graphs: list[str]
    ) -> list[tuple[str | None, list[str], list[str]] | tuple[str | None, list[str], list[str], str | None]]:
        semaphore = Semaphore(self.n_jobs)
        tasks = [self.apredict(question, graph, semaphore) for question, graph in zip(questions, graphs)]
        return asyncio.run(tqdm_asyncio.gather(*tasks))

    def build_answer_model(self, graph: str):
        answer_options, triples = self._extract_entities_triples_from_graph(graph)
        answer_options = answer_options + ["unknown"]
        triples = triples + ["unknown"]
        use_answer_enum, use_triple_enum = self._determine_enum_usage(answer_options, triples)
        return self._create_dynamic_model(
            answer_options, triples, use_answer_enum=use_answer_enum, use_triple_enum=use_triple_enum
        )

    def _extract_entities_triples_from_graph(self, graph: str) -> tuple[list[str], list[str]]:
        nodes_desc, triples_desc = graph_desc_to_nodes_triples_desc(graph)
        nodes = list(nodes_desc_to_dict(nodes_desc).keys())
        triples = desc_to_entries(triples_desc)
        return nodes, triples

    def _determine_enum_usage(self, answer_options: list[str], triples: list[str]) -> tuple[bool, bool]:
        total_enum_count = len(answer_options) + len(triples)

        if total_enum_count <= self.MAX_ENUM_COUNT:
            use_answer_enum, use_triple_enum = True, True
        elif len(answer_options) <= self.MAX_ENUM_COUNT:
            use_answer_enum, use_triple_enum = True, False
        else:
            use_answer_enum, use_triple_enum = False, False

        return use_answer_enum, use_triple_enum

    def _create_dynamic_model(
        self,
        answer_options: list[str],
        triples: list[str],
        use_answer_enum: bool,
        use_triple_enum: bool,
    ):
        answer_options_set = set(answer_options)
        triples_set = set(triples)

        answer_enum = self._create_enum_from_options(answer_options, "AnswerEnum") if use_answer_enum else None
        triple_enum = self._create_enum_from_options(triples, "TripleEnum") if use_triple_enum else None

        answer_type, answer_description = self._get_field_type_and_description(
            answer_options, use_answer_enum, answer_enum, self.ANSWER_DESCRIPTION
        )
        triple_type, triple_description = self._get_field_type_and_description(
            triples, use_triple_enum, triple_enum, self.TRIPLES_DESCRIPTION
        )

        namespace = self._create_model_namespace(answer_type, triple_type, answer_description, triple_description)

        self._add_validators_to_namespace(
            namespace,
            answer_enum,
            triple_enum,
            answer_options_set,
            triples_set,
            use_answer_enum,
            use_triple_enum,
        )

        return type("AnswerWithReasoning", (BaseModel,), namespace)

    def _create_enum_from_options(self, options: list[str], enum_name: str):
        return Enum(enum_name, {name: name for name in options}, type=str)

    def _get_field_type_and_description(
        self,
        options: list[str],
        use_enum: bool,
        enum_obj,
        base_description: str,
    ) -> tuple[type, str]:
        field_type: Any
        if use_enum:
            field_type = list[enum_obj]
            description = base_description
        else:
            field_type = list[str]
            description = base_description + f" (possible values: {'; '.join(options)})"
        return field_type, description

    def _validate_enum_field(
        self,
        v: Any,
        enum_obj,
        options_set: set[str],
        field_name: str,
    ) -> list[Any]:
        if not isinstance(v, list):
            v = [v]

        if enum_obj is None:
            return v

        valid_values = []
        for item in v:
            item_str = item.value if hasattr(item, "value") else str(item)
            if item_str in options_set:
                try:
                    valid_values.append(enum_obj[item_str])
                except (KeyError, ValueError):
                    warnings.warn(
                        f"Warning: {field_name} value '{item_str}' not in allowed options '{options_set}', skipping"
                    )
            else:
                warnings.warn(
                    f"Warning: {field_name} value '{item_str}' not in allowed options '{options_set}', skipping"
                )

        return valid_values if valid_values else []

    def _create_model_namespace(
        self,
        answer_type: type,
        triple_type: type,
        answer_description: str,
        triple_description: str,
    ) -> dict:
        return {
            "__annotations__": {
                "reasoning": str,
                "answer": answer_type,
                "triples": triple_type,
            },
            "reasoning": Field(..., description=self.REASONING_DESCRIPTION),
            "answer": Field(..., description=answer_description),
            "triples": Field(..., description=triple_description),
        }

    def _add_validators_to_namespace(
        self,
        namespace: dict,
        answer_enum,
        triple_enum,
        answer_options_set: set[str],
        triples_set: set[str],
        use_answer_enum: bool,
        use_triple_enum: bool,
    ) -> None:
        if use_answer_enum:
            answer_validator_func = partial(
                self._validate_enum_field,
                enum_obj=answer_enum,
                options_set=answer_options_set,
                field_name="answer",
            )
            namespace["validate_answer"] = field_validator("answer", mode="before")(
                classmethod(lambda cls, v: answer_validator_func(v))
            )

        if use_triple_enum:
            triple_validator_func = partial(
                self._validate_enum_field,
                enum_obj=triple_enum,
                options_set=triples_set,
                field_name="triples",
            )
            namespace["validate_triples"] = field_validator("triples", mode="before")(
                classmethod(lambda cls, v: triple_validator_func(v))
            )

    def _remove_duplicates_preserve_order(self, items: list[str]) -> list[str]:
        return list(dict.fromkeys(items))
