import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GINEConv, SAGEConv, TransformerConv


class GNNBase(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        question_marking_strategy=None,
        answer_marking_strategy=None,
        reasoning_triples_marking_strategy=None,
        q_emb_dim=0,
        question_node=None,
        question_node_edge_attr="zero",
        per_layer_marking=False,
        mark_emb_dim=20,
    ):
        super().__init__()
        assert question_marking_strategy in [None, "binary_flag", "trainable_mask", "graftnet", "lookup", "lookup_add"]
        assert answer_marking_strategy in [None, "binary_flag", "trainable_mask", "lookup", "lookup_add"]
        assert reasoning_triples_marking_strategy in [None, "binary_flag", "trainable_mask", "lookup", "lookup_add"]
        assert question_node in [None, "question_entity_nodes", "all_nodes", "answer_entity_nodes"]
        assert question_node_edge_attr in ["zero", "learnable"]
        self.question_marking_strategy = question_marking_strategy
        self.answer_marking_strategy = answer_marking_strategy
        self.reasoning_triples_marking_strategy = reasoning_triples_marking_strategy
        self.question_node = question_node
        self.question_node_edge_attr = question_node_edge_attr
        self.in_channels = in_channels
        self.q_emb_dim = q_emb_dim
        self.per_layer_marking = per_layer_marking
        self.mark_emb_dim = mark_emb_dim

        if per_layer_marking:
            bad = [
                s
                for s in [question_marking_strategy, answer_marking_strategy, reasoning_triples_marking_strategy]
                if s in ("trainable_mask", "graftnet")
            ]
            assert not bad, f"per_layer_marking incompatible with: {bad}"

        if question_marking_strategy == "trainable_mask":
            self.question_mask_embedding = torch.nn.Parameter(torch.randn(in_channels))
        elif question_marking_strategy == "lookup":
            self.question_lookup = torch.nn.Embedding(2, mark_emb_dim)
        elif question_marking_strategy == "lookup_add":
            self.question_lookup_add = torch.nn.Embedding(2, mark_emb_dim)
            self.question_lookup_add_proj = torch.nn.Linear(mark_emb_dim, in_channels, bias=False)

        if answer_marking_strategy == "trainable_mask":
            self.answer_mask_embedding = torch.nn.Parameter(torch.randn(in_channels))
        elif answer_marking_strategy == "lookup":
            self.answer_lookup = torch.nn.Embedding(2, mark_emb_dim)
        elif answer_marking_strategy == "lookup_add":
            self.answer_lookup_add = torch.nn.Embedding(2, mark_emb_dim)
            self.answer_lookup_add_proj = torch.nn.Linear(mark_emb_dim, in_channels, bias=False)

        if reasoning_triples_marking_strategy == "trainable_mask":
            self.reasoning_triples_mask_embedding = torch.nn.Parameter(torch.randn(in_channels))
        elif reasoning_triples_marking_strategy == "lookup":
            self.reasoning_lookup = torch.nn.Embedding(2, mark_emb_dim)
        elif reasoning_triples_marking_strategy == "lookup_add":
            self.reasoning_lookup_add = torch.nn.Embedding(2, mark_emb_dim)
            self.reasoning_lookup_add_proj = torch.nn.Linear(mark_emb_dim, in_channels, bias=False)

        if question_node is not None and question_node_edge_attr == "learnable":
            self.target_to_q_node_edge_embedding = torch.nn.Parameter(torch.randn(in_channels))
            self.q_node_to_target_edge_embedding = torch.nn.Parameter(torch.randn(in_channels))

        node_concat_dim = 0
        if question_marking_strategy == "binary_flag":
            node_concat_dim += 1
        elif question_marking_strategy == "lookup":
            node_concat_dim += mark_emb_dim
        elif question_marking_strategy == "graftnet":
            assert q_emb_dim is not None and q_emb_dim > 0
            node_concat_dim += q_emb_dim

        if answer_marking_strategy == "binary_flag":
            node_concat_dim += 1
        elif answer_marking_strategy == "lookup":
            node_concat_dim += mark_emb_dim

        if question_node is not None:
            node_concat_dim += 1

        edge_concat_dim = 0
        if reasoning_triples_marking_strategy == "binary_flag":
            edge_concat_dim += 1
        elif reasoning_triples_marking_strategy == "lookup":
            edge_concat_dim += mark_emb_dim

        self.effective_in_channels = in_channels + node_concat_dim
        self.effective_edge_dim = in_channels + edge_concat_dim
        self.per_layer_node_extra = node_concat_dim if per_layer_marking else 0
        self.per_layer_edge_extra = edge_concat_dim if per_layer_marking else 0

    def _apply_additive_marking(
        self,
        x,
        edge_attr,
        q_entity_mask=None,
        answer_entity_mask=None,
        reasoning_triples_mask=None,
        target_to_q_node_edge_mask=None,
        q_node_to_target_edge_mask=None,
    ):
        if self.question_marking_strategy == "trainable_mask":
            x = x + self.question_mask_embedding * q_entity_mask.view(-1, 1).float()
        elif self.question_marking_strategy == "lookup_add":
            x = x + self.question_lookup_add_proj(self.question_lookup_add(q_entity_mask.long()))
        if self.answer_marking_strategy == "trainable_mask":
            x = x + self.answer_mask_embedding * answer_entity_mask.view(-1, 1).float()
        elif self.answer_marking_strategy == "lookup_add":
            x = x + self.answer_lookup_add_proj(self.answer_lookup_add(answer_entity_mask.long()))
        if self.reasoning_triples_marking_strategy == "trainable_mask":
            edge_attr = edge_attr + self.reasoning_triples_mask_embedding * reasoning_triples_mask.view(-1, 1).float()
        elif self.reasoning_triples_marking_strategy == "lookup_add":
            edge_attr = edge_attr + self.reasoning_lookup_add_proj(
                self.reasoning_lookup_add(reasoning_triples_mask.long())
            )
        if self.question_node is not None and self.question_node_edge_attr == "learnable":
            t2q = target_to_q_node_edge_mask.view(-1, 1).float()
            q2t = q_node_to_target_edge_mask.view(-1, 1).float()
            edge_attr = (
                edge_attr + self.target_to_q_node_edge_embedding * t2q + self.q_node_to_target_edge_embedding * q2t
            )
        return x, edge_attr

    def _build_node_concat(
        self,
        x,
        q_emb=None,
        q_entity_mask=None,
        answer_entity_mask=None,
        batch_index=None,
        question_node_mask=None,
    ):
        parts = []
        if self.question_marking_strategy == "binary_flag":
            parts.append(q_entity_mask.view(-1, 1).float())
        elif self.question_marking_strategy == "lookup":
            parts.append(self.question_lookup(q_entity_mask.long()))
        elif self.question_marking_strategy == "graftnet":
            q_emb_expanded = q_emb.view(-1, self.q_emb_dim).to(x.device)[batch_index]
            parts.append(q_emb_expanded * q_entity_mask.view(-1, 1))

        if self.answer_marking_strategy == "binary_flag":
            parts.append(answer_entity_mask.view(-1, 1).float())
        elif self.answer_marking_strategy == "lookup":
            parts.append(self.answer_lookup(answer_entity_mask.long()))

        if self.question_node is not None:
            parts.append(question_node_mask.view(-1, 1).float())

        return torch.cat(parts, dim=1) if parts else None

    def _build_edge_concat(self, reasoning_triples_mask=None):
        parts = []
        if self.reasoning_triples_marking_strategy == "binary_flag":
            parts.append(reasoning_triples_mask.view(-1, 1).float())
        elif self.reasoning_triples_marking_strategy == "lookup":
            parts.append(self.reasoning_lookup(reasoning_triples_mask.long()))
        return torch.cat(parts, dim=1) if parts else None


class GraphTransformer(GNNBase):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        num_heads=-1,
        question_marking_strategy=None,
        answer_marking_strategy=None,
        reasoning_triples_marking_strategy=None,
        q_emb_dim=None,
        question_node=None,
        question_node_edge_attr="zero",
        per_layer_marking=False,
        mark_emb_dim=20,
        **kwargs,
    ):
        super().__init__(
            in_channels,
            question_marking_strategy,
            answer_marking_strategy,
            reasoning_triples_marking_strategy,
            q_emb_dim if q_emb_dim else 0,
            question_node,
            question_node_edge_attr,
            per_layer_marking,
            mark_emb_dim,
        )
        self.out_channels = out_channels
        hidden_in = hidden_channels + self.per_layer_node_extra

        self.convs = torch.nn.ModuleList()
        self.convs.append(
            TransformerConv(
                in_channels=self.effective_in_channels,
                out_channels=hidden_channels // num_heads,
                heads=num_heads,
                edge_dim=self.effective_edge_dim,
                dropout=dropout,
            )
        )
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(
                TransformerConv(
                    in_channels=hidden_in,
                    out_channels=hidden_channels // num_heads,
                    heads=num_heads,
                    edge_dim=self.effective_edge_dim,
                    dropout=dropout,
                )
            )
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(
            TransformerConv(
                in_channels=hidden_in,
                out_channels=out_channels // num_heads,
                heads=num_heads,
                edge_dim=self.effective_edge_dim,
                dropout=dropout,
            )
        )
        self.dropout = dropout

        if per_layer_marking:
            if self.per_layer_node_extra > 0:
                self.node_mark_linears = torch.nn.ModuleList(
                    [torch.nn.Linear(self.per_layer_node_extra, self.per_layer_node_extra) for _ in range(num_layers)]
                )
            if self.per_layer_edge_extra > 0:
                self.edge_mark_linears = torch.nn.ModuleList(
                    [torch.nn.Linear(self.per_layer_edge_extra, self.per_layer_edge_extra) for _ in range(num_layers)]
                )

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(
        self,
        x,
        adj_t,
        edge_attr,
        q_emb=None,
        q_entity_mask=None,
        answer_entity_mask=None,
        reasoning_triples_mask=None,
        batch_index=None,
        question_node_mask=None,
        target_to_q_node_edge_mask=None,
        q_node_to_target_edge_mask=None,
        **kwargs,
    ):
        x, edge_attr = self._apply_additive_marking(
            x,
            edge_attr,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )
        node_concat = self._build_node_concat(
            x,
            q_emb=q_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            batch_index=batch_index,
            question_node_mask=question_node_mask,
        )
        edge_concat = self._build_edge_concat(reasoning_triples_mask=reasoning_triples_mask)

        if not self.per_layer_marking:
            if node_concat is not None:
                x = torch.cat([x, node_concat], dim=1)
                node_concat = None
            if edge_concat is not None:
                edge_attr = torch.cat([edge_attr, edge_concat], dim=1)
                edge_concat = None

        def node_in(h, i):
            if node_concat is None:
                return h
            nc = self.node_mark_linears[i](node_concat) if hasattr(self, "node_mark_linears") else node_concat
            return torch.cat([h, nc], dim=1)

        def edge_in(i):
            if edge_concat is None:
                return edge_attr
            ec = self.edge_mark_linears[i](edge_concat) if hasattr(self, "edge_mark_linears") else edge_concat
            return torch.cat([edge_attr, ec], dim=1)

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(node_in(x, i), edge_index=adj_t, edge_attr=edge_in(i))
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](node_in(x, len(self.convs) - 1), edge_index=adj_t, edge_attr=edge_in(len(self.convs) - 1))
        return x, edge_attr


class GAT(GNNBase):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        num_heads=4,
        question_marking_strategy=None,
        answer_marking_strategy=None,
        reasoning_triples_marking_strategy=None,
        q_emb_dim=0,
        question_node=None,
        question_node_edge_attr="zero",
        per_layer_marking=False,
        mark_emb_dim=20,
        **kwargs,
    ):
        super().__init__(
            in_channels,
            question_marking_strategy,
            answer_marking_strategy,
            reasoning_triples_marking_strategy,
            q_emb_dim,
            question_node,
            question_node_edge_attr,
            per_layer_marking,
            mark_emb_dim,
        )
        self.out_channels = out_channels
        hidden_in = hidden_channels + self.per_layer_node_extra

        self.convs = torch.nn.ModuleList()
        self.convs.append(
            GATConv(
                self.effective_in_channels,
                hidden_channels // num_heads,
                heads=num_heads,
                concat=True,
                edge_dim=self.effective_edge_dim,
            )
        )
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(
                    hidden_in,
                    hidden_channels // num_heads,
                    heads=num_heads,
                    concat=True,
                    edge_dim=self.effective_edge_dim,
                )
            )
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(
            GATConv(
                hidden_in, out_channels // num_heads, heads=num_heads, concat=True, edge_dim=self.effective_edge_dim
            )
        )
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(
        self,
        x,
        adj_t,
        edge_attr,
        q_emb=None,
        q_entity_mask=None,
        answer_entity_mask=None,
        reasoning_triples_mask=None,
        batch_index=None,
        question_node_mask=None,
        target_to_q_node_edge_mask=None,
        q_node_to_target_edge_mask=None,
        **kwargs,
    ):
        x, edge_attr = self._apply_additive_marking(
            x,
            edge_attr,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )
        node_concat = self._build_node_concat(
            x,
            q_emb=q_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            batch_index=batch_index,
            question_node_mask=question_node_mask,
        )
        edge_concat = self._build_edge_concat(reasoning_triples_mask=reasoning_triples_mask)

        if not self.per_layer_marking:
            if node_concat is not None:
                x = torch.cat([x, node_concat], dim=1)
                node_concat = None
            if edge_concat is not None:
                edge_attr = torch.cat([edge_attr, edge_concat], dim=1)
                edge_concat = None

        edge_in = torch.cat([edge_attr, edge_concat], dim=1) if edge_concat is not None else edge_attr

        def node_in(h):
            return torch.cat([h, node_concat], dim=1) if node_concat is not None else h

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(node_in(x), edge_index=adj_t, edge_attr=edge_in)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](node_in(x), edge_index=adj_t, edge_attr=edge_in)
        return x, edge_attr


class VanillaConv(GNNBase):
    """Off-the-shelf GCN / GraphSAGE: graph structure + node features only.

    Neither GCNConv nor SAGEConv has a native edge-feature mechanism, so edge-level
    marking (reasoning-triple marks, learnable question-node edge embeddings) has no
    way to reach these architectures. Node-level marking (question/answer entity
    flags, question-node membership) still works, since it lives on x, not edge_attr.
    """

    conv_cls: type[GCNConv] | type[SAGEConv]  # set by subclasses

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        num_heads=None,
        question_marking_strategy=None,
        answer_marking_strategy=None,
        reasoning_triples_marking_strategy=None,
        q_emb_dim=None,
        question_node=None,
        question_node_edge_attr="zero",
        per_layer_marking=False,
        mark_emb_dim=20,
        **kwargs,
    ):
        assert (
            reasoning_triples_marking_strategy is None
        ), f"{type(self).__name__} has no edge-feature mechanism; reasoning_triples_marking_strategy must be None"
        assert (
            question_node_edge_attr == "zero"
        ), f"{type(self).__name__} has no edge-feature mechanism; question_node_edge_attr must be 'zero'"
        super().__init__(
            in_channels,
            question_marking_strategy,
            answer_marking_strategy,
            reasoning_triples_marking_strategy,
            q_emb_dim if q_emb_dim else 0,
            question_node,
            question_node_edge_attr,
            per_layer_marking,
            mark_emb_dim,
        )
        self.out_channels = out_channels
        hidden_in = hidden_channels + self.per_layer_node_extra

        in_dims = [self.effective_in_channels] + [hidden_in] * (num_layers - 1)
        out_dims = [hidden_channels] * (num_layers - 1) + [out_channels]

        self.convs = torch.nn.ModuleList([self.conv_cls(d_in, d_out) for d_in, d_out in zip(in_dims, out_dims)])
        self.bns = torch.nn.ModuleList([torch.nn.BatchNorm1d(d) for d in out_dims[:-1]])
        self.dropout = dropout

        if per_layer_marking and self.per_layer_node_extra > 0:
            self.node_mark_linears = torch.nn.ModuleList(
                [torch.nn.Linear(self.per_layer_node_extra, self.per_layer_node_extra) for _ in range(num_layers)]
            )

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(
        self,
        x,
        adj_t,
        edge_attr,
        q_emb=None,
        q_entity_mask=None,
        answer_entity_mask=None,
        reasoning_triples_mask=None,
        batch_index=None,
        question_node_mask=None,
        target_to_q_node_edge_mask=None,
        q_node_to_target_edge_mask=None,
        **kwargs,
    ):
        x, edge_attr = self._apply_additive_marking(
            x,
            edge_attr,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )
        node_concat = self._build_node_concat(
            x,
            q_emb=q_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            batch_index=batch_index,
            question_node_mask=question_node_mask,
        )

        if not self.per_layer_marking and node_concat is not None:
            x = torch.cat([x, node_concat], dim=1)
            node_concat = None

        def node_in(h, i):
            if node_concat is None:
                return h
            nc = self.node_mark_linears[i](node_concat) if hasattr(self, "node_mark_linears") else node_concat
            return torch.cat([h, nc], dim=1)

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(node_in(x, i), edge_index=adj_t)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](node_in(x, len(self.convs) - 1), edge_index=adj_t)
        return x, edge_attr


class GCN(VanillaConv):
    conv_cls = GCNConv


class GraphSAGE(VanillaConv):
    conv_cls = SAGEConv


class GINE(GNNBase):
    """GINEConv-based encoder: uses edge_attr like GAT/GraphTransformer, but without
    attention -- the message aggregation is a fixed sum, not a learned weighting.
    Isolates whether attention (vs. plain edge-aware message passing) is what
    matters, holding the marking mechanism constant.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        num_heads=None,
        question_marking_strategy=None,
        answer_marking_strategy=None,
        reasoning_triples_marking_strategy=None,
        q_emb_dim=None,
        question_node=None,
        question_node_edge_attr="zero",
        per_layer_marking=False,
        mark_emb_dim=20,
        **kwargs,
    ):
        super().__init__(
            in_channels,
            question_marking_strategy,
            answer_marking_strategy,
            reasoning_triples_marking_strategy,
            q_emb_dim if q_emb_dim else 0,
            question_node,
            question_node_edge_attr,
            per_layer_marking,
            mark_emb_dim,
        )
        self.out_channels = out_channels
        hidden_in = hidden_channels + self.per_layer_node_extra

        def mlp(d_in, d_out):
            return torch.nn.Sequential(torch.nn.Linear(d_in, d_out), torch.nn.ReLU(), torch.nn.Linear(d_out, d_out))

        in_dims = [self.effective_in_channels] + [hidden_in] * (num_layers - 1)
        out_dims = [hidden_channels] * (num_layers - 1) + [out_channels]

        self.convs = torch.nn.ModuleList(
            [
                GINEConv(mlp(d_in, d_out), edge_dim=self.effective_edge_dim, train_eps=True)
                for d_in, d_out in zip(in_dims, out_dims)
            ]
        )
        self.bns = torch.nn.ModuleList([torch.nn.BatchNorm1d(d) for d in out_dims[:-1]])
        self.dropout = dropout

        if per_layer_marking:
            if self.per_layer_node_extra > 0:
                self.node_mark_linears = torch.nn.ModuleList(
                    [torch.nn.Linear(self.per_layer_node_extra, self.per_layer_node_extra) for _ in range(num_layers)]
                )
            if self.per_layer_edge_extra > 0:
                self.edge_mark_linears = torch.nn.ModuleList(
                    [torch.nn.Linear(self.per_layer_edge_extra, self.per_layer_edge_extra) for _ in range(num_layers)]
                )

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(
        self,
        x,
        adj_t,
        edge_attr,
        q_emb=None,
        q_entity_mask=None,
        answer_entity_mask=None,
        reasoning_triples_mask=None,
        batch_index=None,
        question_node_mask=None,
        target_to_q_node_edge_mask=None,
        q_node_to_target_edge_mask=None,
        **kwargs,
    ):
        x, edge_attr = self._apply_additive_marking(
            x,
            edge_attr,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )
        node_concat = self._build_node_concat(
            x,
            q_emb=q_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            batch_index=batch_index,
            question_node_mask=question_node_mask,
        )
        edge_concat = self._build_edge_concat(reasoning_triples_mask=reasoning_triples_mask)

        if not self.per_layer_marking:
            if node_concat is not None:
                x = torch.cat([x, node_concat], dim=1)
                node_concat = None
            if edge_concat is not None:
                edge_attr = torch.cat([edge_attr, edge_concat], dim=1)
                edge_concat = None

        def node_in(h, i):
            if node_concat is None:
                return h
            nc = self.node_mark_linears[i](node_concat) if hasattr(self, "node_mark_linears") else node_concat
            return torch.cat([h, nc], dim=1)

        def edge_in(i):
            if edge_concat is None:
                return edge_attr
            ec = self.edge_mark_linears[i](edge_concat) if hasattr(self, "edge_mark_linears") else edge_concat
            return torch.cat([edge_attr, ec], dim=1)

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(node_in(x, i), edge_index=adj_t, edge_attr=edge_in(i))
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](node_in(x, len(self.convs) - 1), edge_index=adj_t, edge_attr=edge_in(len(self.convs) - 1))
        return x, edge_attr
