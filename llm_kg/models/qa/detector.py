import torch
from tqdm import tqdm

from llm_kg.data.kg import graph_desc_to_nodes_triples_desc, nodes_desc_to_dict
from llm_kg.models.gnn.inference import HallucinationClassifier


def update_answer_mask(graph, fixed_desc: str, answers: list[str]) -> None:
    nodes_desc, _ = graph_desc_to_nodes_triples_desc(fixed_desc)
    node_ids = list(nodes_desc_to_dict(nodes_desc).keys())
    ans_set = set(answers) - {"unknown"}
    mask = [1.0 if nid in ans_set else 0.0 for nid in node_ids]
    if graph.answer_entity_mask.shape[0] > len(node_ids):
        mask += [0.0]
    graph.answer_entity_mask = torch.tensor(mask, dtype=torch.float32)


class GNNDetector:
    def __init__(self, classifier: HallucinationClassifier) -> None:
        self.classifier = classifier

    def flag_batch(
        self,
        indices: list[int],
        questions: list[str],
        graphs: list,
        fixed_descs: list[str],
        current_answers: list[list[str]],
    ) -> dict[int, list[str]]:
        result = {}
        for i in tqdm(indices, desc="classify"):
            update_answer_mask(graphs[i], fixed_descs[i], current_answers[i])
            result[i] = self.classifier.hallucinated_answers(graphs[i], fixed_descs[i], current_answers[i])
        return result
