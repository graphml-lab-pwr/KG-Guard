"""Create and save KG-Guard datasets from local experiment artifacts."""

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer

from llm_kg.data.hallu_release import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT,
    FEATURES,
    ROOT,
    SPLITS,
    DatasetOption,
    ExtraDatasets,
    ModelOption,
    ReleaseModel,
    build_row,
    load_inputs,
    release_path,
)


def build(data: Path, output: Path, key: str, model: ReleaseModel = DEFAULT_MODEL) -> None:
    target = release_path(output, key, model)
    if target.exists():
        raise FileExistsError(f"{target} exists. Choose a fresh output directory to rebuild.")
    graphs, predictions = load_inputs(data, key, model)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        dest = Path(temp)
        (dest / "data").mkdir()
        for split in SPLITS:
            print(f"Building {model}/{key}/{split}", flush=True)
            path = dest / "data" / f"{split}.parquet"
            with pq.ParquetWriter(path, FEATURES.arrow_schema, compression="zstd") as writer:
                batch = []
                for i, (graph, proposed) in enumerate(zip(graphs[split], predictions[split]["qa_answer"], strict=True)):
                    batch.append(build_row(graph, proposed, f"{key}-{split}-{i:06d}"))
                    if len(batch) == 256:
                        writer.write_table(pa.Table.from_pylist(batch, schema=FEATURES.arrow_schema))
                        batch.clear()
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=FEATURES.arrow_schema))
        dest.rename(target)


def main(
    dataset: DatasetOption,
    output: Path = DEFAULT_OUTPUT,
    data: Path = ROOT / "data",
    model: ModelOption = None,
    extra_datasets: ExtraDatasets = None,
) -> None:
    """Create and save KG-Guard datasets locally."""
    for selected_model in dict.fromkeys(model or [DEFAULT_MODEL]):
        for key in dataset + (extra_datasets or []):
            build(data, output, key.value, selected_model)


if __name__ == "__main__":
    typer.run(main)
