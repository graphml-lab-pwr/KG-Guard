from pathlib import Path

import hydra
import torch
from datasets import load_dataset
from loguru import logger
from omegaconf import DictConfig

from llm_kg.data.load import get_dataset, get_processed_dataset
from llm_kg.data.transform import (
    add_answer_mask,
    add_q_entities_to_dataset,
    add_reasoning_triples_mask,
    add_y,
    fix_desc,
    prepare_graph_data,
    split_label,
    tag_hallucinated_nodes,
)
from llm_kg.defaults import ROOT_PATH

SPLITS = ["train", "val", "test"]


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="preprocess_gnn")
def main(cfg: DictConfig) -> None:
    dataset = get_dataset(cfg.dataset)
    logger.info(f"Dataset loaded with {len(dataset['train'])} training graphs")

    processed_dataset = get_processed_dataset(cfg.processed_dataset)
    processed_dataset = processed_dataset.map(fix_desc, num_proc=None, desc="Apply fix_desc")
    processed_dataset = processed_dataset.map(split_label, num_proc=None, desc="Split label into list")
    processed_dataset = processed_dataset.map(tag_hallucinated_nodes, num_proc=None, desc="Tag hallucinated nodes")
    processed_dataset = processed_dataset.map(add_y, num_proc=None, desc="Add y labels")
    processed_dataset = processed_dataset.map(add_answer_mask, num_proc=None, desc="Add answer mask")
    processed_dataset = processed_dataset.map(
        add_reasoning_triples_mask, num_proc=None, desc="Add reasoning triples mask"
    )
    processed_dataset = add_q_entities_to_dataset(processed_dataset, load_dataset(cfg.dataset.hfhub_dataset))

    data_lists = prepare_graph_data(dataset, processed_dataset, SPLITS)

    for split in SPLITS:
        for i, graph in enumerate(data_lists[split]):
            graph.qa_reasoning = processed_dataset[split][i]["qa_reasoning"]

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "preprocessed.pt"
    torch.save(data_lists, output_path)
    logger.info(f"Preprocessed data saved to {output_path}")


if __name__ == "__main__":
    main()
