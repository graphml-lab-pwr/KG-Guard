from typing import cast

import torch


class GNNClassifier(torch.nn.Module):
    def __init__(
        self,
        gnn_model: torch.nn.Module,
    ):
        super().__init__()
        self.gnn_model = gnn_model
        self.classifier = torch.nn.Linear(cast(int, gnn_model.out_channels), 2)

    def forward(
        self,
        x,
        adj_t,
        edge_attr,
        q_emb,
        batch_index,
        q_entity_mask=None,
        answer_entity_mask=None,
        **kwargs,
    ):
        gnn_out, edge_attr = self.gnn_model(
            x,
            adj_t,
            edge_attr,
            q_emb=q_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            batch_index=batch_index,
            **kwargs,
        )
        assert q_emb.dim() == 1
        logits = self.classifier(gnn_out)
        return logits, edge_attr
