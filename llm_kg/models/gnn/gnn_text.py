from typing import cast

import torch


class GNNText(torch.nn.Module):
    def __init__(
        self,
        gnn_model: torch.nn.Module,
        q_emb_dim: int,
        text_fields: list[str],
        classifier_hidden_dim: int | None = None,
        classifier_dropout: float = 0.0,
    ):
        super().__init__()
        self.gnn_model = gnn_model
        self.q_emb_dim = q_emb_dim
        self.text_fields = text_fields
        in_dim = cast(int, gnn_model.out_channels) + len(text_fields) * q_emb_dim
        self.classifier: torch.nn.Module
        if classifier_hidden_dim is not None:
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_dim, classifier_hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(classifier_dropout),
                torch.nn.Linear(classifier_hidden_dim, 2),
            )
        else:
            self.classifier = torch.nn.Linear(in_dim, 2)

    def forward(
        self,
        x,
        adj_t,
        edge_attr,
        q_emb,
        batch_index,
        reasoning_emb=None,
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
        parts = [gnn_out]
        if "question" in self.text_fields:
            assert q_emb.dim() == 1
            q = q_emb.view(-1, self.q_emb_dim).to(gnn_out.device)
            parts.append(q[batch_index])
        if "qa_reasoning" in self.text_fields:
            assert reasoning_emb is not None, "reasoning_emb required when qa_reasoning in text_fields"
            assert reasoning_emb.dim() == 1
            r = reasoning_emb.view(-1, self.q_emb_dim).to(gnn_out.device)
            parts.append(r[batch_index])
        logits = self.classifier(torch.cat(parts, dim=1))
        return logits, edge_attr
