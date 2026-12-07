from pathlib import Path

import torch
from torch_geometric.data import Data

from llm_kg.data.kg import graph_desc_to_nodes_triples_desc, nodes_desc_to_dict
from llm_kg.models.gnn.lightning import GNNLightningModule


class HallucinationClassifier:
    def __init__(self, model: torch.nn.Module, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path, model: torch.nn.Module) -> "HallucinationClassifier":
        lightning_module = GNNLightningModule.load_from_checkpoint(str(ckpt_path), model=model)
        return cls(lightning_module.model)

    @torch.inference_mode()
    def predict(self, graph: Data, fixed_desc: str) -> dict[str, bool]:
        g = graph.to(self.device)
        answer_mask = g.answer_entity_mask.bool()
        if answer_mask.sum() == 0:
            return {}

        nodes_desc, _ = graph_desc_to_nodes_triples_desc(fixed_desc)
        node_ids = list(nodes_desc_to_dict(nodes_desc).keys())

        q_emb = g.q_emb.to(self.device)
        reasoning_emb = g.reasoning_emb.to(self.device) if hasattr(g, "reasoning_emb") else None

        logits, _ = self.model(
            g.x,
            g.edge_index,
            g.edge_attr,
            q_emb=q_emb,
            reasoning_emb=reasoning_emb,
            q_entity_mask=g.q_entity_mask if hasattr(g, "q_entity_mask") else None,
            answer_entity_mask=g.answer_entity_mask if hasattr(g, "answer_entity_mask") else None,
            batch_index=torch.zeros(g.num_nodes, dtype=torch.long, device=self.device),
            reasoning_triples_mask=g.reasoning_triples_mask if hasattr(g, "reasoning_triples_mask") else None,
            question_node_mask=g.question_node_mask if hasattr(g, "question_node_mask") else None,
            target_to_q_node_edge_mask=g.target_to_q_node_edge_mask
            if hasattr(g, "target_to_q_node_edge_mask")
            else None,
            q_node_to_target_edge_mask=g.q_node_to_target_edge_mask
            if hasattr(g, "q_node_to_target_edge_mask")
            else None,
        )
        masked_indices = answer_mask.cpu().nonzero(as_tuple=True)[0].tolist()
        preds = logits[answer_mask].argmax(dim=1).cpu().tolist()
        return {node_ids[i]: bool(p) for i, p in zip(masked_indices, preds)}

    def hallucinated_answers(self, graph: Data, fixed_desc: str, qa_answers: list[str]) -> list[str]:
        pred = self.predict(graph, fixed_desc)
        non_unknown = [a for a in qa_answers if a != "unknown"]
        return [a for a in non_unknown if pred.get(a, True)]
