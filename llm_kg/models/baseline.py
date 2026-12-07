import asyncio
from asyncio import Semaphore

from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import Field, create_model
from tqdm.asyncio import tqdm as tqdm_asyncio

from llm_kg.defaults import retry_llm_call
from llm_kg.models.predictor import BasePredictor
from llm_kg.utils.kg_utils import truncate_to_tokens
from llm_kg.utils.prediction_cache import PredictionCache


class LLMPredictor(BasePredictor):
    def __init__(
        self,
        llm: BaseLanguageModel,
        prompt: ChatPromptTemplate,
        n_jobs: int,
        max_graph_tokens: int | None = None,
        cache: PredictionCache | None = None,
        qa_method_llm_name: str | None = None,
    ) -> None:
        self.prompt = prompt
        self.llm = llm
        self.n_jobs = n_jobs
        self.max_graph_tokens = max_graph_tokens
        self.cache = cache
        self.qa_method_llm_name = qa_method_llm_name

    @retry_llm_call
    async def apredict(self, question: str, answers: list[str], semaphore: Semaphore, **context) -> list[float]:
        assert len(set(answers)) == len(answers)
        if self.max_graph_tokens is not None and "graph" in context:
            context = {**context, "graph": truncate_to_tokens(context["graph"], self.max_graph_tokens)}

        cache_key = None
        if self.cache is not None:
            model_name = str(getattr(self.llm, "model_name", None) or getattr(self.llm, "model", ""))
            cache_key = PredictionCache.make_key(
                model_name, self.qa_method_llm_name, str(self.prompt), question, answers, context
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        dynamic_model = self._create_dynamic_model(answers)
        structured_llm = self.llm.with_structured_output(dynamic_model)
        chain = self.prompt | structured_llm
        async with semaphore:
            response = await chain.ainvoke(
                {
                    "question": question,
                    "answers": answers,
                    "output_schema": dynamic_model.model_json_schema(),
                    **context,
                }
            )
            result = []
            for a in answers:
                assert hasattr(response, a) and isinstance(getattr(response, a), bool)
                if getattr(response, a):
                    result.append(0.0)
                else:
                    result.append(1.0)
            if self.cache is not None and cache_key is not None:
                self.cache.put(cache_key, result)
            return result

    def predict_many(self, questions: list[str], answers: list[list[str]], **context_lists) -> list[float]:
        semaphore = Semaphore(self.n_jobs)
        tasks = [
            self.apredict(questions[i], answers[i], semaphore, **{k: v[i] for k, v in context_lists.items()})
            for i in range(len(questions))
        ]
        return asyncio.run(tqdm_asyncio.gather(*tasks))

    def _create_dynamic_model(self, answers: list[str]):
        fields = {a: (bool, Field(..., description=f"whether '{a}' is the correct answer")) for a in answers}
        return create_model("OutputModel", **fields)  # type: ignore[call-overload]  # dynamic pydantic fields
