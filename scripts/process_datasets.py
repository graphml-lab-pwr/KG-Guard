import os

import typer
from loguru import logger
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


def main(dataset_name: str = typer.Option(...)):
    dataset_class = DATASETS[dataset_name]
    dataset = dataset_class(root=f"data/datasets/{dataset_name}")
    logger.info(f"Dataset loaded with {len(dataset)} graphs")
    # The topk variants spawn worker process pools for parallel candidate-subgraph building and
    # retrieval; a lingering background process/thread (observed even after terminate()+join()
    # and after all work completes) can prevent a normal Python interpreter exit. Since all work
    # is already done and saved at this point, force an immediate OS-level exit rather than wait.
    os._exit(0)


if __name__ == "__main__":
    typer.run(main)
