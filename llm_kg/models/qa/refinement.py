import asyncio
from asyncio import Semaphore
from typing import Any

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from tqdm.asyncio import tqdm as tqdm_asyncio

from llm_kg.defaults import retry_llm_call
from llm_kg.models.qa.kaping import StructuredKaping
from llm_kg.utils.kg_utils import truncate_to_tokens


class KapingRefiner:
    def __init__(
        self,
        llm: BaseLanguageModel,
        kaping: StructuredKaping,
        system_prompt: str,
        human_prompt_template: str,
        feedback_prompt_template: str,
    ) -> None:
        self.llm = llm
        self.kaping = kaping
        self.system_prompt = system_prompt
        self.human_prompt_template = human_prompt_template
        self.feedback_prompt_template = feedback_prompt_template

    @retry_llm_call
    async def _arefine_one(
        self,
        question: str,
        graph: str,
        raw_text: str,
        hallucinated_answers: list[str],
        semaphore: Semaphore,
    ) -> tuple[str, list[str], list[str], str, str]:
        assert raw_text is not None, "raw_text must not be None for refinement"
        async with semaphore:
            model = self.kaping.build_answer_model(graph)
            structured_llm = self.llm.with_structured_output(model, include_raw=True)

            if self.kaping.max_graph_tokens is not None:
                graph = truncate_to_tokens(graph, self.kaping.max_graph_tokens)

            human_text = self.human_prompt_template.format(graph=graph, question_input=question)
            feedback_text = self.feedback_prompt_template.format(hallucinated_answers=", ".join(hallucinated_answers))
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=human_text),
                AIMessage(content=raw_text),
                HumanMessage(content=feedback_text),
            ]
            result: Any = await structured_llm.ainvoke(messages)

            raw_new = result["raw"].content
            assert raw_new is not None, f"raw_new is None for question: {question}"
            parsed = result.get("parsed")
            assert parsed is not None, f"parsed is None for question: {question}"

            answers = [a.value if hasattr(a, "value") else a for a in parsed.answer]
            triples = [t.value if hasattr(t, "value") else t for t in parsed.triples]
            answers = list(dict.fromkeys(answers))
            triples = list(dict.fromkeys(triples))
            return parsed.reasoning, answers, triples, raw_new, feedback_text

    async def _safe_arefine_one(self, *args) -> tuple:
        try:
            return await self._arefine_one(*args)
        except Exception:
            return (None, [], [], None, None)

    def refine_batch(
        self,
        questions: list[str],
        graphs: list[str],
        raw_texts: list[str],
        hallucinated_per_example: list[list[str]],
    ) -> list[tuple[str, list[str], list[str], str, str]]:
        semaphore = Semaphore(self.kaping.n_jobs)
        tasks = [
            self._safe_arefine_one(q, g, raw, hall, semaphore)
            for q, g, raw, hall in zip(questions, graphs, raw_texts, hallucinated_per_example)
        ]
        return asyncio.run(tqdm_asyncio.gather(*tasks))
