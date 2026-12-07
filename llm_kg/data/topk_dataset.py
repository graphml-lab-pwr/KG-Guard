# Portions adapted from PyTorch Geometric, Copyright (c) 2023 PyG Team <team@pyg.org>
# MIT License: https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/LICENSE

import os
from collections.abc import Callable
from multiprocessing import current_process
from typing import Any

# Must be set before any tokenizer gets loaded (including in spawned worker processes, which
# inherit the parent's environment): avoids tokenizers' internal thread-based parallelism, which
# is unnecessary here (we already batch via model.encode(..., batch_size=...) and parallelize at
# the process level) and is the library's own recommended setting when forking/spawning after a
# tokenizer has been used. setdefault() so an explicit external value is still respected.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.multiprocessing as mp
from loguru import logger
from torch_geometric.datasets.web_qsp_dataset import CWQDataset, WebQSPDataset, preprocess_triplet
from torch_geometric.llm.large_graph_indexer import get_features_for_triplets_groups
from tqdm import tqdm

from llm_kg.data.pugg_dataset import PUGGDataset
from llm_kg.data.retrieval import retrieval_via_topk_triples

# Default ("file_descriptor") strategy opens one shared-memory FD per CPU tensor sent between
# processes; with thousands of examples x several tensors each, that exceeds the default
# ulimit -n. "file_system" avoids the FD accounting entirely (PyTorch's documented fix for this).
mp.set_sharing_strategy("file_system")

_worker_model = None
_cpu_indexer = None
_cpu_textual_nodes = None
_cpu_textual_edges = None

_CHECKPOINT_INTERVAL = 500  # examples between incremental checkpoint saves


def _save_checkpoint(checkpoint_path: str, results_graphs: list) -> None:
    # Write-then-rename so a crash (e.g. disk full) mid-write can't corrupt the last good
    # checkpoint — os.replace() is atomic, unlike writing checkpoint_path directly.
    progress = {i: g for i, g in enumerate(results_graphs) if g is not None}
    tmp_path = checkpoint_path + ".tmp"
    torch.save(progress, tmp_path)
    os.replace(tmp_path, checkpoint_path)


def _init_gpu_worker(model_name: str) -> None:
    """Pool initializer — runs once per worker process (not once per task), so the model is
    loaded onto that worker's GPU exactly once and reused for every example it handles.
    """
    global _worker_model
    from torch_geometric.llm.models import SentenceTransformer

    worker_index = current_process()._identity[0] - 1  # 0-based index within this Pool
    gpu_id = worker_index % torch.cuda.device_count()
    _worker_model = SentenceTransformer(model_name).to(f"cuda:{gpu_id}")
    _worker_model.eval()


def _process_one(item):
    index, data_i, graph, textual_nodes, textual_edges, q_emb, topk = item
    if len(textual_nodes) > 0 and len(textual_edges) > 0:
        subgraph, desc = retrieval_via_topk_triples(
            graph, q_emb, textual_nodes, textual_edges, _worker_model, topk=topk
        )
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
    return index, subgraph.to("cpu")


def _init_cpu_worker(indexer_path: str) -> None:
    """Pool initializer for candidate-subgraph building — runs once per worker process. Each
    worker loads its own copy of the (already cached on disk) KG indexer, since CUDA is already
    initialized in the main process by this point, which rules out sharing it via fork().
    """
    global _cpu_indexer, _cpu_textual_nodes, _cpu_textual_edges
    from pandas import DataFrame
    from torch_geometric.llm.large_graph_indexer import LargeGraphIndexer

    _cpu_indexer = LargeGraphIndexer.from_disk(indexer_path)
    _cpu_textual_nodes = DataFrame.from_dict({"node_attr": _cpu_indexer.get_node_features()})
    _cpu_textual_nodes["node_id"] = _cpu_textual_nodes.index
    _cpu_textual_nodes = _cpu_textual_nodes[["node_id", "node_attr"]]
    _cpu_textual_edges = DataFrame(_cpu_indexer.get_edge_features(), columns=["src", "edge_attr", "dst"])
    _cpu_textual_edges["src"] = [_cpu_indexer._nodes[h] for h in _cpu_textual_edges["src"]]
    _cpu_textual_edges["dst"] = [_cpu_indexer._nodes[h] for h in _cpu_textual_edges["dst"]]


def _build_chunk(args):
    """Runs the (CPU-bound, per-example ``LargeGraphIndexer.from_triplets``) candidate-subgraph
    construction for one contiguous chunk of examples, using this worker's own indexer copy.
    """
    indices, raw_graphs, retrieval_kwargs = args
    assert _cpu_indexer is not None and _cpu_textual_nodes is not None and _cpu_textual_edges is not None
    graph_gen = get_features_for_triplets_groups(_cpu_indexer, raw_graphs, **retrieval_kwargs)
    results = []
    for index, graph in zip(indices, graph_gen):
        textual_nodes = _cpu_textual_nodes.iloc[graph["node_idx"]].reset_index()
        textual_edges = _cpu_textual_edges.iloc[graph["edge_idx"]].reset_index()
        results.append((index, graph, textual_nodes, textual_edges))
    return results


class EmbeddingTopKMixin:
    """Retrieval strategy: embed every triple in the candidate subgraph and keep the top-K most
    similar to the question (KAPING-style), instead of the base classes' PCST selection.

    Overrides only ``_retrieve_subgraphs`` — ``process()`` (and thus the text encoder / question
    prefix, e.g. PUGG's "zapytanie: ") is inherited unchanged from the other base class.

    Two persistent worker pools form a streaming pipeline:
      1. A CPU pool builds candidate subgraphs (``_NUM_CPU_WORKERS`` workers, each with its own
         copy of the KG indexer loaded from disk — CUDA is already initialized in the main process
         by this point, ruling out sharing it via fork()). This is the actual bottleneck for
         datasets like CWQ (per-example ``LargeGraphIndexer.from_triplets`` over thousands of
         triples, single-threaded in the underlying library), not the GPU step.
      2. A GPU pool (``_NUM_GPU_WORKERS``, default: autodetect ``torch.cuda.device_count()``)
         consumes those subgraphs via ``imap_unordered`` to embed triples and pick the top-K.
    Neither stage materializes more than a chunk's worth of examples at once, since each one
    already holds real embedding tensors.
    """

    # Attributes provided by the other base class this mixin is combined with (declared for type checking only).
    raw_dataset: Any
    required_splits: list[str]
    processed_paths: list[str]
    model: Any
    retrieval_kwargs: dict[str, Any]
    verbose: bool
    indexer: Any
    indexer_path: str
    textual_nodes: Any
    textual_edges: Any
    save: Callable[..., Any]

    _TOPK = 100
    _NUM_GPU_WORKERS: int | None = None  # None -> autodetect torch.cuda.device_count()
    _NUM_CPU_WORKERS: int | None = None  # None -> autodetect, capped at 8
    _CPU_CHUNK_SIZE = 200  # examples per candidate-subgraph-building task
    _POOL_CHUNKSIZE = 4  # examples handed to a GPU worker per internal task fetch

    def _retrieve_subgraphs(self) -> None:
        query_prefix = getattr(self, "_QUERY_PREFIX", "")
        raw_splits = [self.raw_dataset[split] for split in self.required_splits]
        for split_name, dataset, path in zip(self.required_splits, raw_splits, self.processed_paths):
            print(f"Processing {split_name} split...")

            checkpoint_path = path + ".checkpoint"
            reused: dict = {}
            if os.path.exists(checkpoint_path):
                reused = torch.load(checkpoint_path, weights_only=False)
                logger.info(f"Resuming '{split_name}' from checkpoint: {len(reused)} examples already done")

            remaining_indices = [i for i in range(len(dataset)) if i not in reused]

            print("\tEncoding questions...")
            split_questions = [query_prefix + str(e["question"]) for e in tqdm(dataset, desc="Building questions")]
            split_q_embs = self.model.encode(split_questions, batch_size=256, output_device="cpu")

            retrieval_kwargs = {
                **self.retrieval_kwargs,
                "pre_transform": preprocess_triplet,
                "verbose": self.verbose,
            }

            num_cpu_workers = self._NUM_CPU_WORKERS or min(8, os.cpu_count() or 1)
            num_gpu_workers = self._NUM_GPU_WORKERS or torch.cuda.device_count()
            results_graphs = [None] * len(dataset)
            for i, data in reused.items():
                results_graphs[i] = data

            def chunk_spec_generator():
                for start in range(0, len(remaining_indices), self._CPU_CHUNK_SIZE):
                    indices = remaining_indices[start : start + self._CPU_CHUNK_SIZE]
                    raw_graphs = [dataset[i]["graph"] for i in indices]
                    yield (indices, raw_graphs, retrieval_kwargs)

            ctx = mp.get_context("spawn")

            if not remaining_indices:
                print("\tAll examples reused — skipping retrieval.")
            elif num_cpu_workers <= 1:
                # Fallback: build candidate subgraphs directly in the main process, one at a time.
                graph_gen = get_features_for_triplets_groups(
                    self.indexer, (dataset[i]["graph"] for i in remaining_indices), **retrieval_kwargs
                )

                def built_item_generator():
                    for index in remaining_indices:
                        graph = next(graph_gen)
                        textual_nodes = self.textual_nodes.iloc[graph["node_idx"]].reset_index()
                        textual_edges = self.textual_edges.iloc[graph["edge_idx"]].reset_index()
                        yield (
                            index,
                            dataset[index],
                            graph,
                            textual_nodes,
                            textual_edges,
                            split_q_embs[index],
                            self._TOPK,
                        )

                _run_gpu_stage(
                    built_item_generator(),
                    len(remaining_indices),
                    num_gpu_workers,
                    self,
                    results_graphs,
                    checkpoint_path,
                )
            else:
                print(f"\tBuilding candidate subgraphs across {num_cpu_workers} CPU workers...")
                cpu_pool = ctx.Pool(
                    processes=num_cpu_workers, initializer=_init_cpu_worker, initargs=(self.indexer_path,)
                )
                try:

                    def built_item_generator():
                        for chunk_results in cpu_pool.imap_unordered(_build_chunk, chunk_spec_generator()):
                            for index, graph, textual_nodes, textual_edges in chunk_results:
                                yield (
                                    index,
                                    dataset[index],
                                    graph,
                                    textual_nodes,
                                    textual_edges,
                                    split_q_embs[index],
                                    self._TOPK,
                                )

                    _run_gpu_stage(
                        built_item_generator(),
                        len(remaining_indices),
                        num_gpu_workers,
                        self,
                        results_graphs,
                        checkpoint_path,
                    )
                finally:
                    # terminate() (not close()+join()) — a graceful join has been observed to hang
                    # indefinitely in this environment (likely a multiprocessing/tokenizers-thread
                    # interaction) even after all work has already completed and been collected.
                    # Since results_graphs is already fully populated by this point, we don't need
                    # to wait around for a clean pool shutdown before saving them.
                    cpu_pool.terminate()

            print("\tSaving subgraphs...")
            self.save(results_graphs, path)
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)


def _run_gpu_stage(
    built_items,
    total: int,
    num_gpu_workers: int,
    dataset_obj,
    results_graphs: list,
    checkpoint_path: str,
) -> None:
    done_since_checkpoint = 0

    def _maybe_checkpoint() -> None:
        nonlocal done_since_checkpoint
        done_since_checkpoint += 1
        if done_since_checkpoint >= _CHECKPOINT_INTERVAL:
            _save_checkpoint(checkpoint_path, results_graphs)
            done_since_checkpoint = 0

    if num_gpu_workers <= 1:
        print("\tRetrieving subgraphs...")
        for item in tqdm(built_items, total=total, desc="Retrieving subgraphs"):
            index, data_i, graph, textual_nodes, textual_edges, q_emb, topk = item
            if len(textual_nodes) > 0 and len(textual_edges) > 0:
                subgraph, desc = retrieval_via_topk_triples(
                    graph, q_emb, textual_nodes, textual_edges, dataset_obj.model, topk=topk
                )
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
            results_graphs[index] = subgraph.to("cpu")
            _maybe_checkpoint()
    else:
        print(f"\tRetrieving subgraphs across {num_gpu_workers} persistent GPU workers...")
        model_name = dataset_obj.model.model_name
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=num_gpu_workers, initializer=_init_gpu_worker, initargs=(model_name,))
        try:
            for index, subgraph in tqdm(
                pool.imap_unordered(_process_one, built_items, chunksize=dataset_obj._POOL_CHUNKSIZE),
                total=total,
                desc="Retrieving subgraphs",
            ):
                results_graphs[index] = subgraph
                _maybe_checkpoint()
        finally:
            # See comment on the CPU pool above: terminate() instead of a graceful join, which has
            # been observed to hang indefinitely even after all results were already collected.
            pool.terminate()


class TopKWebQSPDataset(EmbeddingTopKMixin, WebQSPDataset):
    pass


class TopKCWQDataset(EmbeddingTopKMixin, CWQDataset):
    pass


class TopKPUGGDataset(EmbeddingTopKMixin, PUGGDataset):
    pass
