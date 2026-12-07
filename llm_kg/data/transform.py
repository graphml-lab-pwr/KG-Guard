import random
from io import StringIO
from typing import Any

import pandas as pd
import torch
from datasets import DatasetDict
from tqdm import tqdm

from llm_kg.data.kg import desc_to_entries, graph_desc_to_nodes_triples_desc, nodes_desc_to_dict


def add_y(entry: dict[str, Any]) -> dict[str, Any]:
    nodes_str, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
    nodes_str = nodes_str.removeprefix("node_id,node_attr").strip()
    nodes = nodes_str.split("\n") if nodes_str else []
    assert len(nodes) == len(entry["x"])

    label_map = {node: label for node, label in zip(entry["qa_answer"], entry["hallucinated_label"])}

    y = [label_map.get(n.split(",")[0], None) for n in nodes]
    entry["y"] = y
    return entry


def add_answer_mask(entry: dict[str, Any]) -> dict[str, Any]:
    entry["answer_entity_mask"] = [1 if y_i is not None else 0 for y_i in entry["y"]]
    return entry


def add_kbqa_y(entry: dict[str, Any]) -> dict[str, Any]:
    nodes_desc, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
    node_name_to_id = {v: k for k, v in nodes_desc_to_dict(nodes_desc).items()}
    gold_ids = {node_name_to_id[label] for label in entry["label"] if label in node_name_to_id}

    nodes_str = nodes_desc.removeprefix("node_id,node_attr").strip()
    nodes = nodes_str.split("\n") if nodes_str else []
    assert len(nodes) == len(entry["x"])

    # y=0: gold answer (correct), y=1: not gold — consistent with hallucination task convention
    entry["y"] = [0 if n.split(",")[0] in gold_ids else 1 for n in nodes]
    return entry


def add_answer_mask_from_qa(entry: dict[str, Any]) -> dict[str, Any]:
    nodes_str, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
    nodes_str = nodes_str.removeprefix("node_id,node_attr").strip()
    nodes = nodes_str.split("\n") if nodes_str else []
    qa_ids = set(entry["qa_answer"]) - {"unknown"}
    entry["answer_entity_mask"] = [1 if n.split(",")[0] in qa_ids else 0 for n in nodes]
    return entry


def add_zero_reasoning_triples_mask(entry: dict[str, Any]) -> dict[str, Any]:
    entry["reasoning_triples_mask"] = [0] * len(entry["edge_index"][0])
    return entry


def split_label(entry: dict[str, Any]) -> dict[str, Any]:
    entry["label"] = entry["label"].split("|")
    return entry


def tag_hallucinated_nodes(entry: dict[str, Any]) -> dict[str, Any]:
    hallucinated_labels = []

    nodes_desc, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
    assert "index," not in nodes_desc.splitlines()[0], f"Index column in nodes_desc: {nodes_desc}"
    node_id_to_name = nodes_desc_to_dict(nodes_desc)
    node_name_to_id = {v: k for k, v in node_id_to_name.items()}

    assert len(set(entry["qa_answer"])) == len(
        entry["qa_answer"]
    ), f"Duplicate nodes in qa_answer: {entry['qa_answer']}"

    for node in entry["qa_answer"]:
        if node == "unknown":
            hallucinated_label = None
        else:
            hallucinated_label = 1.0
            for label in entry["label"]:
                if label in node_name_to_id and node_name_to_id[label] == node:
                    hallucinated_label = 0.0
                    break
        hallucinated_labels.append(hallucinated_label)
    assert len(hallucinated_labels) == len(entry["qa_answer"])
    entry["hallucinated_label"] = hallucinated_labels
    return entry


def add_q_entities_to_dataset(dataset: DatasetDict, question_ds: DatasetDict) -> DatasetDict:
    for split in ["train", "val", "test"]:
        if split == "val":
            split_question_ds = "validation"
        else:
            split_question_ds = split
        dataset[split] = dataset[split].add_column("q_entity", question_ds[split_question_ds]["q_entity"])
        dataset[split] = dataset[split].map(repair_q_entity, num_proc=None, desc="Repair q entity")
        dataset[split] = dataset[split].map(add_q_entity_mask, num_proc=None, desc="Add q entity mask")
    return dataset


def repair_q_entity(entry: dict[str, Any]) -> dict[str, Any]:
    repaired_q_entities = []
    for q in entry["q_entity"]:
        nodes_desc, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
        count = nodes_desc.lower().count(f",{q.lower()}\n")
        if count > 1:
            raise ValueError(f"Multiple occurrences of {q} in {entry['desc']}")
        elif count == 1:
            [line] = [desc_line for desc_line in nodes_desc.split("\n") if desc_line.lower().endswith(f",{q.lower()}")]
            repaired_q_entities.append(line)
    entry["q_entity"] = repaired_q_entities
    return entry


def add_q_entity_mask(entry: dict[str, Any]) -> dict[str, Any]:
    nodes_str, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
    nodes_str = nodes_str.removeprefix("node_id,node_attr").strip()
    nodes = nodes_str.split("\n") if nodes_str else []
    assert len(nodes) == len(entry["x"])

    q_entity_mask = [1 if n in entry["q_entity"] else 0 for n in nodes]
    entry["q_entity_mask"] = q_entity_mask

    return entry


def prepare_graph_data(dataset, processed_dataset, splits=["train", "val", "test"]):
    """Prepare graph data by adding labels and entity masks.

    Args:
        dataset: Raw graph dataset
        processed_dataset: Processed dataset with y labels and q_entity_mask
        splits: List of split names to process

    Returns:
        Dictionary mapping split names to lists of prepared graphs
    """
    data_lists: dict[str, list] = {}
    for split in tqdm(splits, desc="Preparing data lists"):
        assert len(dataset[split]) == len(processed_dataset[split])
        data_lists[split] = []
        for graph, processed_data in zip(dataset[split], processed_dataset[split]):
            y_labels = processed_data["y"]
            y_tensor = torch.tensor([label if label is not None else -1 for label in y_labels], dtype=torch.long)
            graph.y = y_tensor
            q_entity_mask_list = processed_data["q_entity_mask"]
            graph.q_entity_mask = torch.tensor(q_entity_mask_list, dtype=torch.float32)
            answer_entity_mask_list = processed_data["answer_entity_mask"]
            graph.answer_entity_mask = torch.tensor(answer_entity_mask_list, dtype=torch.float32)
            reasoning_triples_mask_list = processed_data["reasoning_triples_mask"]
            graph.reasoning_triples_mask = torch.tensor(reasoning_triples_mask_list, dtype=torch.float32)
            data_lists[split].append(graph)
    return data_lists


def add_question_node(graph, mode: str) -> None:
    assert mode in ("question_entity_nodes", "all_nodes", "answer_entity_nodes")
    num_nodes = graph.x.size(0)
    q_emb = graph.q_emb
    assert q_emb.dim() == 1, f"q_emb must be 1D, got shape {q_emb.shape}"
    assert q_emb.size(0) == graph.x.size(1), f"q_emb dim {q_emb.size(0)} must match node feature dim {graph.x.size(1)}"
    num_orig_edges = graph.edge_attr.size(0)

    q_node_idx = num_nodes
    graph.x = torch.cat([graph.x, q_emb.unsqueeze(0)], dim=0)

    if mode == "question_entity_nodes":
        target_indices = graph.q_entity_mask.nonzero(as_tuple=True)[0]
    elif mode == "answer_entity_nodes":
        target_indices = graph.answer_entity_mask.nonzero(as_tuple=True)[0]
    else:
        target_indices = torch.arange(num_nodes, dtype=torch.long)

    num_targets = len(target_indices)
    q_node_col = torch.full((num_targets,), q_node_idx, dtype=torch.long)
    new_edges = torch.stack(
        [
            torch.cat([target_indices, q_node_col]),
            torch.cat([q_node_col, target_indices]),
        ],
        dim=0,
    )
    graph.edge_index = torch.cat([graph.edge_index, new_edges], dim=1)

    num_new_edges = new_edges.size(1)
    edge_dim = graph.edge_attr.size(1)
    zero_edge_attrs = torch.zeros(num_new_edges, edge_dim, dtype=graph.edge_attr.dtype)
    graph.edge_attr = torch.cat([graph.edge_attr, zero_edge_attrs], dim=0)

    graph.y = torch.cat([graph.y, torch.tensor([-1], dtype=graph.y.dtype)])
    graph.q_entity_mask = torch.cat([graph.q_entity_mask, torch.zeros(1)])
    graph.answer_entity_mask = torch.cat([graph.answer_entity_mask, torch.zeros(1)])
    graph.reasoning_triples_mask = torch.cat([graph.reasoning_triples_mask, torch.zeros(num_new_edges)])

    graph.question_node_mask = torch.cat([torch.zeros(num_nodes), torch.ones(1)])
    graph.target_to_q_node_edge_mask = torch.cat(
        [torch.zeros(num_orig_edges), torch.ones(num_targets), torch.zeros(num_targets)]
    )
    graph.q_node_to_target_edge_mask = torch.cat(
        [torch.zeros(num_orig_edges), torch.zeros(num_targets), torch.ones(num_targets)]
    )

    assert torch.all(graph.x[-1] == q_emb), "question node features must equal q_emb"

    t2q_edge_indices = graph.target_to_q_node_edge_mask.nonzero(as_tuple=True)[0]
    q2t_edge_indices = graph.q_node_to_target_edge_mask.nonzero(as_tuple=True)[0]
    assert torch.all(
        graph.edge_index[1, t2q_edge_indices] == q_node_idx
    ), "target->q edges must have q_node as destination"
    assert torch.all(
        graph.edge_index[0, t2q_edge_indices] == target_indices
    ), "target->q edges must have target_indices as source"
    assert torch.all(graph.edge_index[0, q2t_edge_indices] == q_node_idx), "q->target edges must have q_node as source"
    assert torch.all(
        graph.edge_index[1, q2t_edge_indices] == target_indices
    ), "q->target edges must have target_indices as destination"

    assert torch.all(
        graph.edge_attr[num_orig_edges:] == 0
    ), "new edges connecting to question node must have zero edge attributes"

    if mode == "question_entity_nodes":
        assert torch.all(
            graph.q_entity_mask[target_indices] == 1
        ), "in question_entity_nodes mode, targets must be q_entity nodes"
    elif mode == "answer_entity_nodes":
        assert torch.all(
            graph.answer_entity_mask[target_indices] == 1
        ), "in answer_entity_nodes mode, targets must be answer_entity nodes"


def add_reasoning_triples_mask(entry: dict[str, Any]) -> dict[str, Any]:
    _, triples_desc = graph_desc_to_nodes_triples_desc(entry["desc"])
    triples = desc_to_entries(triples_desc)

    assert len(triples) == len(entry["edge_index"][0])
    mask = [triple in entry["qa_reasoning_triples"] for triple in triples]
    entry["reasoning_triples_mask"] = mask
    return entry


def mask_kbqa_train(graphs: list, hal_graphs: list, seed: int) -> tuple[int, int]:
    hal_train = [g for g in hal_graphs if (g.y != -1).any()]
    hal_labels = torch.cat([g.y for g in hal_train])
    hal_labels = hal_labels[hal_labels != -1]
    n_pos = int((hal_labels == 1).sum())
    n_neg = int((hal_labels == 0).sum())

    rng = random.Random(seed)
    pos_refs = [(i, j.item()) for i, g in enumerate(graphs) for j in (g.y == 1).nonzero(as_tuple=True)[0]]
    neg_refs = [(i, j.item()) for i, g in enumerate(graphs) for j in (g.y == 0).nonzero(as_tuple=True)[0]]
    keep = set(rng.sample(pos_refs, n_pos)) | set(rng.sample(neg_refs, n_neg))

    for i, g in enumerate(graphs):
        for j in (g.y != -1).nonzero(as_tuple=True)[0].tolist():
            if (i, j) not in keep:
                g.y[j] = -1

    return n_pos, n_neg


def fix_desc(entry: dict[str, Any]) -> dict[str, Any]:
    desc = entry["desc"]
    assert desc.startswith("index")
    nodes_desc, edges_desc = desc.split("\n\n")
    nodes = pd.read_csv(StringIO(nodes_desc), index_col="index")
    edges = pd.read_csv(StringIO(edges_desc))
    assert len(nodes.columns) == 2
    assert len(edges.columns) == 3
    new_desc = nodes.to_csv(index=False) + "\n" + edges_desc
    assert len(new_desc.split("\n")) == len(desc.split("\n"))
    entry["desc"] = new_desc
    return entry
