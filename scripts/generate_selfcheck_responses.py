import asyncio
import random
from asyncio import Semaphore
from typing import cast

import hydra
from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from omegaconf import DictConfig
from tqdm.asyncio import tqdm as tqdm_asyncio

from llm_kg.data.load import get_dataset
from llm_kg.data.transform import fix_desc
from llm_kg.defaults import ROOT_PATH
from llm_kg.models.qa.kaping import StructuredKaping
from llm_kg.utils.langchain import get_prompt
from llm_kg.utils.langchain_config import get_llm_from_config
from llm_kg.utils.response_cache import ResponseCache

load_dotenv()

PUGG_SYSTEM_PROMPT_SUFFIX = '\n\n**Important: "Reasoning" should be in English, even if the input is in Polish.**'

WEBQUESTIONS_TOTAL = 400
SEED = 17


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="selfcheck_responses")
def main(cfg: DictConfig) -> None:
    assert cfg.temperature == 1, "SelfCheck requires temperature 1 for response diversity"
    cfg.llm.temperature = cfg.temperature
    llm = get_llm_from_config(cfg.llm)
    llm.extra_body = {"cache": {"no-cache": True}}

    prompt_cfg = cfg.qa_method.prompt
    system_prompt = prompt_cfg.system_prompt
    if cfg.dataset.name == "PUGG":
        system_prompt += PUGG_SYSTEM_PROMPT_SUFFIX
    prompt = get_prompt(system_prompt, prompt_cfg.human_prompt)

    max_graph_tokens = cfg.llm.get("max_input_tokens", None)
    model = StructuredKaping(llm, prompt, cfg.llm.num_proc, max_graph_tokens=max_graph_tokens)

    dataset = cast(DatasetDict, get_dataset(cfg.dataset, return_hf_dataset=True)).map(fix_desc)

    splits = _select_splits(dataset, cfg.dataset.name)

    cache = ResponseCache(cfg.cache_path)
    dataset_name = cfg.dataset.name

    for run_idx in range(cfg.n_samples):
        print(f"\n=== run {run_idx + 1}/{cfg.n_samples} ===")
        for subset_name, (questions, graphs) in splits.items():
            missing = [
                (i, q, g)
                for i, (q, g) in enumerate(zip(questions, graphs))
                if cache.get(dataset_name, subset_name, i, run_idx) is None
            ]
            if not missing:
                print(f"  {subset_name}: all cached, skipping")
                continue
            print(f"  {subset_name}: {len(missing)} to generate (of {len(questions)})")
            asyncio.run(_predict_missing(model, cache, dataset_name, subset_name, missing, run_idx))

    results = _build_dataset(cache, dataset_name, splits, cfg.n_samples)
    results.save_to_disk(cfg.output_dir)
    cache.close()


async def _predict_missing(
    model: StructuredKaping,
    cache: ResponseCache,
    dataset_name: str,
    subset_name: str,
    missing: list[tuple[int, str, str]],
    run_idx: int,
) -> None:
    semaphore = Semaphore(model.n_jobs)
    tasks = [
        _predict_and_cache(model, cache, dataset_name, subset_name, i, q, g, run_idx, semaphore) for i, q, g in missing
    ]
    await tqdm_asyncio.gather(*tasks, desc=f"{subset_name} run={run_idx}")


async def _predict_and_cache(
    model: StructuredKaping,
    cache: ResponseCache,
    dataset_name: str,
    subset_name: str,
    example_id: int,
    question: str,
    graph: str,
    run_idx: int,
    semaphore: Semaphore,
) -> None:
    reasoning, answers, triples, *_ = await model.apredict(question, graph, semaphore)
    cache.put(dataset_name, subset_name, example_id, run_idx, reasoning, answers, triples)


def _build_dataset(
    cache: ResponseCache,
    dataset_name: str,
    splits: dict[str, tuple[list, list]],
    n_samples: int,
) -> DatasetDict:
    result = {}
    for subset_name, (questions, _) in splits.items():
        rows: dict[str, list] = {"reasoning": [], "answers": [], "triples": []}
        for i in range(len(questions)):
            sample_reasoning, sample_answers, sample_triples = [], [], []
            for run_idx in range(n_samples):
                cached = cache.get(dataset_name, subset_name, i, run_idx)
                assert cached is not None, f"missing cached response: {subset_name} {i} run {run_idx}"
                reasoning, answers, triples = cached
                sample_reasoning.append(reasoning)
                sample_answers.append(answers)
                sample_triples.append(triples)
            rows["reasoning"].append(sample_reasoning)
            rows["answers"].append(sample_answers)
            rows["triples"].append(sample_triples)
        result[subset_name] = Dataset.from_dict(rows)
    return DatasetDict(result)


def _select_splits(dataset, dataset_name: str) -> dict[str, tuple[list, list]]:
    splits = {}
    for split in ["val", "test"]:
        questions, descs = dataset[split]["question"], dataset[split]["desc"]
        if split == "val" and dataset_name != "PUGG" and len(questions) > WEBQUESTIONS_TOTAL:
            indices = random.Random(SEED).sample(range(len(questions)), WEBQUESTIONS_TOTAL)
            questions = [questions[i] for i in indices]
            descs = [descs[i] for i in indices]
        splits[split] = (questions, descs)

    if dataset_name in ("WebQuestionsSP", "WebQuestionsSP_topk"):
        n_train = WEBQUESTIONS_TOTAL - len(dataset["val"]["question"])
        if n_train > 0:
            splits["train_subset"] = (
                dataset["train"]["question"][:n_train],
                dataset["train"]["desc"][:n_train],
            )

    return splits


if __name__ == "__main__":
    main()
