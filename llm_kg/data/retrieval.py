from typing import Any, Tuple

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.llm.models import SentenceTransformer


def retrieval_via_topk_triples(
    data: Data,
    q_emb: Tensor,
    textual_nodes: Any,
    textual_edges: Any,
    model: SentenceTransformer,
    topk: int = 100,
) -> Tuple[Data, str]:
    """KAPING-style retrieval: embed every triple in ``data`` and keep the ``topk`` most similar
    to the question embedding (by cosine similarity), instead of PCST's prize-collecting selection.
    """
    booly = data.edge_attr is None or data.edge_attr.numel() == 0
    booly = booly or data.x is None or data.x.numel() == 0
    booly = booly or data.edge_index is None or data.edge_index.numel() == 0

    if not booly:
        src_pos, dst_pos = data.edge_index[0].tolist(), data.edge_index[1].tolist()
        triples = [
            f"{textual_nodes.iloc[s]['node_attr']} {textual_edges.iloc[i]['edge_attr']} {textual_nodes.iloc[d]['node_attr']}"
            for i, (s, d) in enumerate(zip(src_pos, dst_pos))
        ]
        triple_embs = model.encode(triples, batch_size=256, output_device="cpu")
        sims = torch.nn.CosineSimilarity(dim=-1)(q_emb, triple_embs)
        k = min(topk, len(triples))
        _, topk_edges = torch.topk(sims, k, largest=True)
        selected_edges = topk_edges.numpy()

        edge_index = data.edge_index[:, selected_edges]
        selected_nodes = np.unique(np.concatenate([edge_index[0].numpy(), edge_index[1].numpy()]))

        n = textual_nodes.iloc[selected_nodes]
        e = textual_edges.iloc[selected_edges]
    else:
        n = textual_nodes
        e = textual_edges

    desc = n.to_csv(index=False) + "\n" + e.to_csv(index=False, columns=["src", "edge_attr", "dst"])

    if booly:
        return data, desc

    mapping = {n_id: i for i, n_id in enumerate(selected_nodes.tolist())}
    src = [mapping[i] for i in edge_index[0].tolist()]
    dst = [mapping[i] for i in edge_index[1].tolist()]

    node_idx = np.array(data.node_idx)[selected_nodes]
    edge_idx = np.array(data.edge_idx)[selected_edges]

    subgraph = Data(
        x=data.x[selected_nodes],
        edge_index=torch.tensor([src, dst]).to(torch.long),
        edge_attr=data.edge_attr[selected_edges],
        node_idx=node_idx,
        edge_idx=edge_idx,
    )

    return subgraph, desc
