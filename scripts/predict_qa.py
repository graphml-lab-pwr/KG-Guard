from typing import cast

import hydra
from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from omegaconf import DictConfig

from llm_kg.data.load import get_dataset
from llm_kg.data.transform import fix_desc
from llm_kg.defaults import ROOT_PATH
from llm_kg.models.qa.kaping import StructuredKaping
from llm_kg.utils.langchain import get_prompt
from llm_kg.utils.langchain_config import get_llm_from_config
from llm_kg.utils.prediction_cache import QACache

load_dotenv()


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="predict_qa")
def main(cfg: DictConfig) -> None:
    cache_name = f"{cfg.dataset.name}_{cfg.llm.name}.db"
    cache = QACache(ROOT_PATH / "data" / "cache" / cache_name)
    model = get_model(cfg, cache)
    dataset = cast(DatasetDict, get_dataset(cfg.dataset, return_hf_dataset=True)).map(fix_desc)

    results = DatasetDict()
    for i, (split_name, split_dataset) in enumerate(dataset.items()):
        predictions = model.predict_many(split_dataset["question"], split_dataset["desc"])
        reasoning, answers, triples = zip(*predictions)
        results[split_name] = Dataset.from_dict(
            {"qa_answer": answers, "qa_reasoning_triples": triples, "qa_reasoning": reasoning}
        )

    results.save_to_disk(cfg.output_dir)
    cache.close()


PUGG_SYSTEM_PROMPT_SUFFIX = '\n\n**Important: "Reasoning" should be in English, even if the input is in Polish.**'


def get_model(cfg: DictConfig, cache: QACache | None = None) -> StructuredKaping:
    llm = get_llm_from_config(cfg.llm)
    prompt_cfg = cfg.qa_method.prompt
    system_prompt = prompt_cfg.system_prompt
    if cfg.dataset.name == "PUGG":
        system_prompt += PUGG_SYSTEM_PROMPT_SUFFIX
    prompt = get_prompt(system_prompt, prompt_cfg.human_prompt)
    max_graph_tokens = cfg.llm.get("max_input_tokens", None)
    if cfg.qa_method.name == "structured_kaping":
        return StructuredKaping(llm, prompt, cfg.llm.num_proc, max_graph_tokens=max_graph_tokens, cache=cache)
    else:
        raise ValueError(f"Unknown QA method: {cfg.qa_method.name}")


if __name__ == "__main__":
    main()
