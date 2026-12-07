"""Verify local KG-Guard datasets against the manifest and paper statistics."""

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Annotated

import pyarrow.parquet as pq
import torch
import typer
from datasets import load_dataset
from hydra import compose, initialize_config_dir

from llm_kg.data.hallu_release import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT,
    FEATURES,
    LABELS,
    ROOT,
    SOURCES,
    SPLITS,
    DatasetOption,
    ExtraDatasets,
    ModelOption,
    ReleaseModel,
    build_row,
    file_hash,
    load_inputs,
    release_path,
)

# Paper Table 1: questions, answer entries, and percentages in LABELS order.
PAPER_STATS = {
    "webqsp": {
        "train": (2826, 9179, (50.0, 44.5, 5.5)),
        "val": (246, 807, (54.0, 41.0, 5.0)),
        "test": (1628, 4842, (46.2, 47.9, 5.8)),
    },
    "cwq": {
        "train": (27639, 43795, (47.6, 28.3, 24.2)),
        "val": (3519, 6001, (55.1, 24.1, 20.8)),
        "test": (3531, 5840, (55.1, 21.7, 23.1)),
    },
    "pugg": {
        "train": (3589, 6372, (63.6, 24.3, 12.1)),
        "val": (700, 1078, (58.6, 28.9, 12.4)),
        "test": (1081, 1884, (62.9, 24.9, 12.2)),
    },
}


def summarize(rows, key: str, split: str) -> dict:
    counts: Counter = Counter()
    for index, row in enumerate(rows):
        row_id = f"{key}-{split}-{index:06d}"
        if row["id"] != row_id:
            raise ValueError(f"{row_id}: row ID or split ordering changed")
        nodes = {node["id"]: node["text"] for node in row["nodes"]}
        if len(nodes) != len(row["nodes"]):
            raise ValueError(f"{row_id}: duplicate graph nodes")
        if any(t["source"] not in nodes or t["target"] not in nodes for t in row["triples"]):
            raise ValueError(f"{row_id}: invalid triple endpoints")
        seen = set()
        for answer in row["answers"]:
            label, node, text = answer["label"], answer["node_id"], answer["text"]
            if label == "abstained":
                valid = node is None and text is None
            elif node in nodes:
                valid = label in LABELS[:2] and text == nodes[node]
            else:
                # Above StructuredKaping.MAX_ENUM_COUNT answers are free text, so they may not be node IDs.
                valid = label == "hallucinated" and isinstance(node, str) and node != "unknown" and text is None
                counts["out_of_graph_answers"] += 1
            if not valid or node in seen:
                raise ValueError(f"{row_id}: invalid or duplicate answer")
            seen.add(node)
            counts[label] += 1
        counts["questions"] += 1
    total = sum(counts[label] for label in LABELS)
    return {
        "questions": counts["questions"],
        "answers": total,
        "out_of_graph_answers": counts["out_of_graph_answers"],
        "labels": {label: counts[label] for label in LABELS},
        "percent": {label: round(100 * counts[label] / total, 1) for label in LABELS},
    }


def read_split(path: Path, split: str):
    return load_dataset("parquet", data_files={split: str(path)}, split=split, features=FEATURES)


def verify_split(path: Path, key: str, split: str, model: ReleaseModel) -> dict:
    if not pq.read_schema(path).equals(FEATURES.arrow_schema):
        raise ValueError(f"{key}/{split}: unexpected Parquet schema")
    result = summarize(read_split(path, split), key, split)
    actual = (result["questions"], result["answers"], tuple(result["percent"].values()))
    expected = PAPER_STATS[key][split]
    if model == DEFAULT_MODEL and actual != expected:
        raise ValueError(f"{key}/{split}: actual {actual} != Table 1 {expected}")
    if result["questions"] != expected[0]:
        raise ValueError(f"{key}/{split}: expected {expected[0]} original questions, got {result['questions']}")
    return {**result, "sha256": file_hash(path)}


def verify_source_row(row, graph, prediction, checkpoint, row_id: str) -> None:
    if (graph.question, graph.desc, graph.label) != (checkpoint.question, checkpoint.desc, checkpoint.label):
        raise ValueError(f"{row_id}: graph and checkpoint are not aligned")
    if prediction["qa_reasoning"] != checkpoint.qa_reasoning:
        raise ValueError(f"{row_id}: prediction and checkpoint are not aligned")
    node_desc, edge_desc = graph.desc.split("\n\n")
    if node_desc.splitlines()[0] != "index,node_id,node_attr" or edge_desc.splitlines()[0] != "src,edge_attr,dst":
        raise ValueError(f"{row_id}: unexpected graph description format")
    if row != build_row(graph, prediction["qa_answer"], row_id):
        raise ValueError(f"{row_id}: exported row does not match local inputs")
    node_ids = [str(i) for i in graph.node_idx]
    if node_ids != [node["id"] for node in row["nodes"]]:
        raise ValueError(f"{row_id}: node IDs do not match tensor ordering")
    src_indices, dst_indices = graph.edge_index.tolist()
    for triple, src, dst in zip(row["triples"], src_indices, dst_indices, strict=True):
        if (triple["source"], triple["target"]) != (node_ids[src], node_ids[dst]):
            raise ValueError(f"{row_id}: triple endpoints do not match edge tensor")
    known = {
        answer["node_id"]: int(answer["label"] == "hallucinated")
        for answer in row["answers"]
        if answer["label"] != "abstained"
    }
    if [known.get(node, -1) for node in node_ids] != checkpoint.y.tolist():
        raise ValueError(f"{row_id}: regenerated labels do not match the preprocessed checkpoint")
    if [int(node in known) for node in node_ids] != checkpoint.answer_entity_mask.tolist():
        raise ValueError(f"{row_id}: regenerated answer mask does not match the preprocessed checkpoint")


def verify_sources(data: Path, target: Path, key: str, model: ReleaseModel) -> None:
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base="1.3"):
        cfg = compose(
            config_name="train_gnn",
            overrides=[
                f"dataset={SOURCES[key]}",
                f"llm=api/{model.run_name}",
                "+sweep=new_variants_exp/graph_text_GINE_lookup",
            ],
        )
    preprocessed_dir = data / Path(cfg.preprocessed_dir).relative_to("data")
    checkpoints = torch.load(preprocessed_dir / "preprocessed.pt", weights_only=False)
    graphs, predictions = load_inputs(data, key, model)
    for split in SPLITS:
        for i, (row, graph, prediction, checkpoint) in enumerate(
            zip(
                read_split(target / "data" / f"{split}.parquet", split),
                graphs[split],
                predictions[split].select_columns(["qa_answer", "qa_reasoning"]),
                checkpoints[split],
                strict=True,
            )
        ):
            verify_source_row(row, graph, prediction, checkpoint, f"{key}-{split}-{i:06d}")
        print(f"{model}/{key}/{split}: matches the original training input ({len(checkpoints[split])} graphs)")


def verify(output: Path, key: str, *, data: Path | None = None, model: ReleaseModel = DEFAULT_MODEL) -> None:
    target = release_path(output, key, model)
    manifest_path = target / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    manifest = {}
    for split in SPLITS:
        report = verify_split(target / "data" / f"{split}.parquet", key, split, model)
        if existing is not None and report != existing.get(split):
            raise ValueError(f"{key}/{split}: manifest mismatch")
        manifest[split] = report
        print(
            f"{model}/{key}/{split}: {report['questions']} questions, {report['answers']} answers, {report['percent']}"
        )
    if data is not None or model != DEFAULT_MODEL:
        verify_sources(data if data is not None else ROOT / "data", target, key, model)
    if existing is None:
        with tempfile.TemporaryDirectory(dir=target) as temp:
            staged = Path(temp) / manifest_path.name
            staged.write_text(json.dumps(manifest, indent=2) + "\n")
            staged.rename(manifest_path)
        print(f"Wrote {manifest_path}")


def main(
    dataset: DatasetOption,
    output: Path = DEFAULT_OUTPUT,
    data: Annotated[
        Path | None, typer.Option(help="Compare with local artifacts. For non-default models, defaults to data/.")
    ] = None,
    model: ModelOption = None,
    extra_datasets: ExtraDatasets = None,
) -> None:
    """Verify local KG-Guard datasets and write their manifests."""
    for selected_model in dict.fromkeys(model or [DEFAULT_MODEL]):
        for key in dataset + (extra_datasets or []):
            verify(output, key.value, data=data, model=selected_model)


if __name__ == "__main__":
    typer.run(main)
