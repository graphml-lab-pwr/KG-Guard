import torch
from torch_geometric.llm.models.g_retriever import GRetriever as PyGGRetriever
from torch_geometric.llm.models.llm import LLM
from torch_geometric.nn.models import GAT


def build_gretriever(
    llm_model_name: str,
    num_node_features: int,
    hidden_channels: int = 1024,
    out_channels: int = 1024,
    num_layers: int = 4,
    heads: int = 4,
    n_gpus: int = 1,
) -> PyGGRetriever:
    """Frozen-LLM + prompt-tuned GAT variant of G-Retriever (arXiv:2402.07630).

    Only the GAT encoder and its projector are trainable; the LLM backbone is frozen,
    matching the paper's "Frozen LLM + Prompt Tuning" setup (no LoRA).
    """
    llm = LLM(model_name=llm_model_name, dtype=torch.bfloat16, n_gpus=n_gpus)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False

    gnn = GAT(
        in_channels=num_node_features,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        heads=heads,
    )

    return PyGGRetriever(llm=llm, gnn=gnn, use_lora=False)
