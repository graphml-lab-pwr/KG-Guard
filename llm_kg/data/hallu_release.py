"""Shared schema and local inputs for the KG-Guard release commands."""

import csv
import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from datasets import Features, Value

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs" / "kg-guard-release-v1"


class ReleaseDataset(StrEnum):
    WEBQSP = "webqsp"
    CWQ = "cwq"
    PUGG = "pugg"


DatasetOption = Annotated[list[ReleaseDataset], typer.Option("--dataset", help="Dataset to process; repeat as needed.")]
ExtraDatasets = Annotated[list[ReleaseDataset] | None, typer.Argument(help="Additional datasets after --dataset.")]


class ReleaseModel(StrEnum):
    LLAMA = "llama-4-scout"
    GEMMA = "gemma-4-e4b-it"
    GPT_OSS = "gpt-oss-20b"

    @property
    def run_name(self) -> str:
        return "Llama-4-Scout-17B-16E-Instruct" if self == ReleaseModel.LLAMA else self.value

    @property
    def hub_config(self) -> str:
        return "default" if self == ReleaseModel.LLAMA else self.value


DEFAULT_MODEL = ReleaseModel.LLAMA
ModelOption = Annotated[
    list[ReleaseModel] | None,
    typer.Option("--model", help="Answering LLM; repeat for multiple models. Defaults to llama-4-scout."),
]

SOURCES: dict[str, str] = {
    ReleaseDataset.WEBQSP: "WebQuestionsSP",
    ReleaseDataset.CWQ: "ComplexWebQuestions",
    ReleaseDataset.PUGG: "PUGG",
}
SPLITS = ("train", "val", "test")
LABELS = ("hallucinated", "correct", "abstained")
FEATURES = Features(
    {
        "id": Value("string"),
        "question": Value("string"),
        "gold_answers": [Value("string")],
        "answers": [{"node_id": Value("string"), "text": Value("string"), "label": Value("string")}],
        "nodes": [{"id": Value("string"), "text": Value("string")}],
        "triples": [{"source": Value("string"), "relation": Value("string"), "target": Value("string")}],
    }
)


def qa_answers_subpath(model: ReleaseModel) -> Path:
    return Path("structured_kaping") / model.run_name / "structured_kaping"


def release_path(output: Path, key: str, model: ReleaseModel) -> Path:
    return output / key if model == DEFAULT_MODEL else output / model.value / key


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_row(graph, proposed: list[str], row_id: str) -> dict:
    from llm_kg.data.kg import graph_desc_to_nodes_triples_desc, nodes_desc_to_dict
    from llm_kg.data.transform import split_label, tag_hallucinated_nodes

    node_desc, edge_desc = graph.desc.split("\n\n")
    # Strip the first field as in notebook 13, preserving the text used in gold-name matching.
    desc = "\n".join(line.split(",", 1)[1] for line in node_desc.splitlines()) + "\n\n" + edge_desc
    nodes = nodes_desc_to_dict(graph_desc_to_nodes_triples_desc(desc)[0])
    entry = tag_hallucinated_nodes(split_label({"desc": desc, "label": graph.label, "qa_answer": proposed}))
    known = {
        node: int(label) for node, label in zip(proposed, entry["hallucinated_label"], strict=True) if label is not None
    }
    reader = csv.reader(edge_desc.splitlines())
    next(reader)
    return {
        "id": row_id,
        "question": graph.question.removeprefix("Question: ").removesuffix("\nAnswer: "),
        "gold_answers": entry["label"],
        "answers": [
            {
                "node_id": node if node in known else None,
                "text": nodes.get(node) if node in known else None,
                "label": ("hallucinated" if known[node] else "correct") if node in known else "abstained",
            }
            for node in proposed
        ],
        "nodes": [{"id": node, "text": text} for node, text in nodes.items()],
        "triples": [{"source": source, "relation": relation, "target": target} for source, relation, target in reader],
    }


def load_inputs(data: Path, key: str, model: ReleaseModel):
    from datasets import load_from_disk
    from omegaconf import OmegaConf

    from llm_kg.data.load import get_dataset

    name = SOURCES[key]
    graph_root = data / "datasets" / name
    prediction_path = data / "predictions/qa_answers" / name / qa_answers_subpath(model)
    dependencies = [prediction_path / "dataset_dict.json"]
    dependencies.extend(graph_root / "processed" / f"{s}_data.pt" for s in SPLITS)
    for path in dependencies:
        if not path.is_file():
            raise FileNotFoundError(path)
    graphs = get_dataset(OmegaConf.create({"name": name, "path": str(graph_root)}))
    predictions = load_from_disk(str(prediction_path))
    return graphs, predictions
