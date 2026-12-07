import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from transformers import BatchEncoding, PreTrainedTokenizerBase

from llm_kg.data.kg import graph_desc_to_nodes_triples_desc, nodes_desc_to_dict
from llm_kg.data.transform import fix_desc


def build_answer_examples(data_list: list[Data]) -> list[dict]:
    """Flatten graphs into one (text, label) example per labeled answer node.

    Mirrors the GNN pipeline's supervision exactly: `graph.y[i] != -1` marks node `i` as an
    LLM-proposed answer, labeled 1 (hallucinated) / 0 (correct). Node order in `graph.desc`'s
    nodes block matches `graph.x`/`graph.y` order (see `llm_kg.data.transform.add_y`).

    `graph.desc` on the PyG object is the raw description (still has the leading `index` column
    that `preprocess_gnn.py` only stripped on its separate HF-dataset copy), so it's fixed here.
    """
    examples = []
    for graph in data_list:
        desc = fix_desc({"desc": graph.desc})["desc"]
        nodes_desc, _ = graph_desc_to_nodes_triples_desc(desc)
        node_id_to_attr = nodes_desc_to_dict(nodes_desc)
        node_ids = list(node_id_to_attr.keys())
        assert len(node_ids) == graph.y.size(0)

        answer_indices = (graph.y != -1).nonzero(as_tuple=True)[0].tolist()
        for i in answer_indices:
            answer_text = node_id_to_attr[node_ids[i]]
            text = f"{graph.question}\n{answer_text}\n\n{desc}"
            examples.append({"text": text, "label": int(graph.y[i])})
    return examples


class AnswerNodeTextDataset(Dataset):
    def __init__(
        self,
        examples: list[dict],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        example = self.examples[idx]
        encoding = self.tokenizer(
            example["text"],
            truncation=True,
            max_length=self.max_length,
        )
        encoding["labels"] = example["label"]
        return encoding


class Collator:
    """Dynamic padding collator; wraps HF's DataCollatorWithPadding to also stack `labels`."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict]) -> BatchEncoding:
        labels = torch.tensor([item.pop("labels") for item in batch], dtype=torch.long)
        padded = self.tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = labels
        return padded
