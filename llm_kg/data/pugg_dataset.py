# Portions adapted from PyTorch Geometric, Copyright (c) 2023 PyG Team <team@pyg.org>
# MIT License: https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/LICENSE

import gc
import os
from typing import Any, Dict, List, Optional

import torch
from pandas import DataFrame
from torch_geometric.datasets.web_qsp_dataset import (
    KGQABaseDataset,
    preprocess_triplet,
)
from torch_geometric.llm.large_graph_indexer import (
    LargeGraphIndexer,
    get_features_for_triplets_groups,
)
from torch_geometric.llm.models import SentenceTransformer
from torch_geometric.llm.utils.backend_utils import retrieval_via_pcst
from tqdm import tqdm


class PUGGDataset(KGQABaseDataset):
    """Polish KBQA dataset based on PUGG (clarin-pl/PUGG_KBQA + clarin-pl/PUGG_KG),
    converted to the WebQSP-compatible PyG format and hosted on HuggingFace.

    Extends :class:`KGQABaseDataset` from ``torch_geometric.datasets.web_qsp_dataset``
    (adapted from the G-Retriever paper: https://arxiv.org/abs/2402.07630).

    **Why methods are overridden** (the base class provides no hooks for these):

    - ``process()``: copied from the base class with one change — the sentence
      encoder is ``sdadas/mmlw-retrieval-roberta-large`` instead of the
      hardcoded ``sentence-transformers/all-roberta-large-v1``.
    - ``_retrieve_subgraphs()``: copied from the base class with one change —
      questions are prefixed with ``"zapytanie: "`` as required by the mmlw
      retrieval model (see https://huggingface.co/sdadas/mmlw-retrieval-roberta-large).

    If ``torch_geometric`` updates ``KGQABaseDataset.process()`` or
    ``KGQABaseDataset._retrieve_subgraphs()``, the overrides here must be
    synced manually.
    """

    _DATASET_NAME = "graphml-lab-pwr/PUGG-PyG"
    _MODEL_NAME = "sdadas/mmlw-retrieval-roberta-large"
    _QUERY_PREFIX = "zapytanie: "

    def __init__(
        self,
        root: str,
        split: str = "train",
        force_reload: bool = False,
        verbose: bool = False,
        use_pcst: bool = True,
        load_dataset_kwargs: Optional[Dict[str, Any]] = None,
        retrieval_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            self._DATASET_NAME,
            root,
            split,
            force_reload,
            verbose,
            use_pcst,
            load_dataset_kwargs,
            retrieval_kwargs,
        )

    @property
    def processed_file_names(self) -> List[str]:
        return ["train_data.pt", "val_data.pt", "test_data.pt"]

    def process(self) -> None:
        import datasets

        self.raw_dataset = datasets.load_from_disk(self.raw_paths[0])

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: SentenceTransformer = SentenceTransformer(self._MODEL_NAME).to(device)
        self.model.eval()

        self.indexer_path = os.path.join(self.processed_dir, "large_graph_indexer")
        if self.force_reload or not os.path.exists(self.indexer_path):
            self._build_graph()
        else:
            print("Loading graph...")
            self.indexer = LargeGraphIndexer.from_disk(self.indexer_path)

        self.textual_nodes = DataFrame.from_dict({"node_attr": self.indexer.get_node_features()})
        self.textual_nodes["node_id"] = self.textual_nodes.index
        self.textual_nodes = self.textual_nodes[["node_id", "node_attr"]]

        self.textual_edges = DataFrame(self.indexer.get_edge_features(), columns=["src", "edge_attr", "dst"])
        self.textual_edges["src"] = [
            self.indexer._nodes[h] for h in tqdm(self.textual_edges["src"], desc="Indexing edge src")
        ]
        self.textual_edges["dst"] = [
            self.indexer._nodes[h] for h in tqdm(self.textual_edges["dst"], desc="Indexing edge dst")
        ]

        self._retrieve_subgraphs()

        gc.collect()
        torch.cuda.empty_cache()

    def _retrieve_subgraphs(self) -> None:
        raw_splits = [self.raw_dataset[split] for split in self.required_splits]
        for split_name, dataset, path in zip(self.required_splits, raw_splits, self.processed_paths):
            print(f"Processing {split_name} split...")

            print("\tEncoding questions...")
            split_questions = [
                self._QUERY_PREFIX + str(e["question"]) for e in tqdm(dataset, desc="Building questions")
            ]
            split_q_embs = self.model.encode(split_questions, batch_size=256, output_device="cpu")

            print("\tRetrieving subgraphs...")
            retrieval_kwargs = {
                **self.retrieval_kwargs,
                "pre_transform": preprocess_triplet,
                "verbose": self.verbose,
            }
            graph_gen = get_features_for_triplets_groups(
                self.indexer, (e["graph"] for e in dataset), **retrieval_kwargs
            )

            results_graphs = []
            for index in tqdm(range(len(dataset)), desc="Retrieving subgraphs"):
                data_i = dataset[index]
                graph = next(graph_gen)
                textual_nodes = self.textual_nodes.iloc[graph["node_idx"]].reset_index()
                textual_edges = self.textual_edges.iloc[graph["edge_idx"]].reset_index()

                if self.use_pcst and len(textual_nodes) > 0 and len(textual_edges) > 0:
                    subgraph, desc = retrieval_via_pcst(graph, split_q_embs[index], textual_nodes, textual_edges)
                else:
                    desc = (
                        textual_nodes.to_csv(index=False)
                        + "\n"
                        + textual_edges.to_csv(index=False, columns=["src", "edge_attr", "dst"])
                    )
                    subgraph = graph

                subgraph["question"] = f"Question: {data_i['question']}\nAnswer: "
                subgraph["label"] = "|".join(data_i["answer"]).lower()
                subgraph["desc"] = desc
                results_graphs.append(subgraph.to("cpu"))

            print("\tSaving subgraphs...")
            self.save(results_graphs, path)
