import hydra
import pandas as pd
from dotenv import load_dotenv
from omegaconf import DictConfig

from llm_kg.data.load import get_processed_dataset
from llm_kg.defaults import ROOT_PATH
from llm_kg.models.baseline import LLMPredictor
from llm_kg.utils.langchain_config import get_llm_from_config, get_prompt_from_config
from llm_kg.utils.prediction_cache import PredictionCache

load_dotenv()


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="baseline_llm")
def main(cfg: DictConfig) -> None:
    llm = get_llm_from_config(cfg.llm)
    prompt = get_prompt_from_config(cfg.prompt)
    cache = PredictionCache(cfg.cache_path)
    predictor = LLMPredictor(
        llm,
        prompt,
        n_jobs=cfg.llm.num_proc,
        max_graph_tokens=cfg.llm.get("max_input_tokens"),
        cache=cache,
        qa_method_llm_name=cfg.qa_method.get("llm_name"),
    )
    dataset = get_processed_dataset(cfg.processed_dataset)

    col_mapping = {"desc": "graph", "qa_reasoning": "reasoning", "qa_reasoning_triples": "triples"}

    remove_columns = next(iter(dataset.column_names.values()))
    for name, subset in dataset.items():
        if name == cfg.dataset.test_split_name:
            df = pd.DataFrame(subset)
            context = {key: df[col].tolist() for col, key in col_mapping.items() if col in df.columns}
            predictions = predictor.predict_many(df["question"].tolist(), df["qa_answer"].tolist(), **context)
            dataset[name] = subset.add_column("baseline_llm", predictions)
        else:
            none_predictions = [[None] * len(nodes) for nodes in subset["qa_answer"]]
            dataset[name] = subset.add_column("baseline_llm", none_predictions)

    dataset = dataset.remove_columns(remove_columns)
    dataset.save_to_disk(cfg.output_path)
    cache.close()


if __name__ == "__main__":
    main()
