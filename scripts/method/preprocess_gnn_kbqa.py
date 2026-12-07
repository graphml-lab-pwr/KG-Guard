from pathlib import Path

import hydra
import torch
from datasets import load_dataset
from loguru import logger
from omegaconf import DictConfig

from llm_kg.data.load import get_dataset, get_processed_dataset
from llm_kg.data.transform import (
    add_answer_mask_from_qa,
    add_kbqa_y,
    add_q_entities_to_dataset,
    add_zero_reasoning_triples_mask,
    fix_desc,
    prepare_graph_data,
    split_label,
)
from llm_kg.defaults import ROOT_PATH

SPLITS = ["train", "val", "test"]


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="preprocess_gnn_kbqa")
def main(cfg: DictConfig) -> None:
    dataset = get_dataset(cfg.dataset)
    logger.info(f"Dataset loaded with {len(dataset['train'])} training graphs")

    processed_dataset = get_processed_dataset(cfg.processed_dataset)
    processed_dataset = processed_dataset.map(fix_desc, num_proc=10, desc="Apply fix_desc")
    processed_dataset = processed_dataset.map(split_label, num_proc=10, desc="Split label into list")
    processed_dataset = processed_dataset.map(add_kbqa_y, num_proc=10, desc="Add vanilla KBQA y labels")
    processed_dataset = processed_dataset.map(add_answer_mask_from_qa, num_proc=10, desc="Add LLM answer mask")
    processed_dataset = processed_dataset.map(
        add_zero_reasoning_triples_mask, num_proc=10, desc="Add zero reasoning triples mask"
    )
    processed_dataset = add_q_entities_to_dataset(processed_dataset, load_dataset(cfg.dataset.hfhub_dataset))

    data_lists = prepare_graph_data(dataset, processed_dataset, SPLITS)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "preprocessed.pt"
    torch.save(data_lists, output_path)
    logger.info(f"Preprocessed data saved to {output_path}")


if __name__ == "__main__":
    main()
