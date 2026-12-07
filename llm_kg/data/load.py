import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from omegaconf import DictConfig
from torch_geometric.data.dataset import Dataset as TorchGeometricDataset
from torch_geometric.datasets.web_qsp_dataset import CWQDataset, WebQSPDataset

from llm_kg.data.pugg_dataset import PUGGDataset
from llm_kg.data.topk_dataset import TopKCWQDataset, TopKPUGGDataset, TopKWebQSPDataset

DATASETS = {
    "WebQuestionsSP": WebQSPDataset,
    "ComplexWebQuestions": CWQDataset,
    "PUGG": PUGGDataset,
    "WebQuestionsSP_topk": TopKWebQSPDataset,
    "ComplexWebQuestions_topk": TopKCWQDataset,
    "PUGG_topk": TopKPUGGDataset,
}


def get_dataset(
    cfg: DictConfig, return_hf_dataset: bool = False
) -> DatasetDict | Dataset | dict[str, TorchGeometricDataset]:
    if cfg.name in ["WebQuestionsSP", "ComplexWebQuestions", "WebQuestionsSP_topk", "ComplexWebQuestions_topk"]:
        dataset = get_wq_cwq_dataset(cfg)
    elif cfg.name in ["PUGG", "PUGG_topk"]:
        dataset = get_pugg_dataset(cfg)
    else:
        raise ValueError(f"Unknown dataset: {cfg.name}")
    if return_hf_dataset:
        dataset = _convert_to_hf_dataset(dataset)
    else:
        dataset = dataset
    return dataset


def _convert_to_hf_dataset(dataset: dict[str, TorchGeometricDataset]) -> DatasetDict:
    hf_dataset = DatasetDict()
    for split, torch_dataset in dataset.items():
        data_dict = {}
        for key in torch_dataset[0].keys():
            values = [data[key] for data in torch_dataset]
            if key in ["edge_idx", "node_idx"]:
                values = [np.array(x, dtype=np.dtype("int64")) if isinstance(x, list) else x for x in values]
            data_dict[key] = values
        hf_dataset[split] = Dataset.from_dict(data_dict)
    return hf_dataset


def get_wq_cwq_dataset(cfg: DictConfig) -> dict[str, TorchGeometricDataset]:
    dataset = {}
    dataset_class = DATASETS[cfg.name]
    for split in ["train", "val", "test"]:
        split_ds = dataset_class(root=cfg.path, split=split)
        dataset[split] = split_ds
    return dataset


def get_pugg_dataset(cfg: DictConfig) -> dict[str, TorchGeometricDataset]:
    dataset_class = DATASETS[cfg.name]
    return {split: dataset_class(root=cfg.path, split=split) for split in ["train", "val", "test"]}


def get_processed_dataset(cfg: DictConfig) -> DatasetDict | Dataset:
    ds = get_dataset(cfg.dataset, return_hf_dataset=True)
    other_datasets = []
    for path_name in [
        "qa_answers",
        "qa_answer_nodes",
    ]:
        if path_name in cfg:
            other_datasets.append(load_from_disk(cfg[path_name]))
    for subset, ds_ in ds.items():
        to_concat = [ds_]
        for other_dataset in other_datasets:
            to_concat.append(other_dataset[subset])
        ds[subset] = concatenate_datasets(to_concat, axis=1)
    return ds
