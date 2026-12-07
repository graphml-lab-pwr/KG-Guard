"""Publish verified KG-Guard datasets to their existing Hugging Face repositories."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

import typer
from datasets import load_dataset
from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi
from huggingface_hub.utils import EntryNotFoundError

from llm_kg.data.hallu_release import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT,
    ROOT,
    SPLITS,
    DatasetOption,
    ExtraDatasets,
    ModelOption,
    ReleaseModel,
    file_hash,
    release_path,
)


def split_path(model: ReleaseModel, split: str) -> str:
    if model == DEFAULT_MODEL:
        return f"data/{split}.parquet"
    return f"data/{model.value}/{split}.parquet"


def manifest_name(model: ReleaseModel) -> str:
    return "manifest.json" if model == DEFAULT_MODEL else f"manifests/{model.value}.json"


def dataset_card(key: str, models: set[ReleaseModel]) -> bytes:
    card = DatasetCard.load(ROOT / "docs" / "dataset_cards" / f"{key}.md")
    card.data["configs"] = [
        {
            "config_name": model.hub_config,
            **({"default": True} if model == DEFAULT_MODEL else {}),
            "data_files": [{"split": split, "path": split_path(model, split)} for split in SPLITS],
        }
        for model in ReleaseModel
        if model in models
    ]
    return str(card).encode()


def model_files(output: Path, key: str, model: ReleaseModel) -> tuple[dict[str, Path], dict]:
    target = release_path(output, key, model)
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{model}/{key}: run scripts.hf_datasets.verify before publishing")
    manifest = json.loads(manifest_path.read_text())
    if set(manifest) != set(SPLITS):
        raise ValueError(f"{model}/{key}: manifest does not describe the expected splits")
    files = {manifest_name(model): manifest_path}
    for split in SPLITS:
        path = target / "data" / f"{split}.parquet"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty release file: {path}")
        if file_hash(path) != manifest[split]["sha256"]:
            raise ValueError(f"{model}/{key}/{split}: Parquet does not match the verified manifest")
        files[split_path(model, split)] = path
    return files, manifest


def digest(content: Path | bytes) -> str:
    return file_hash(content) if isinstance(content, Path) else hashlib.sha256(content).hexdigest()


def publish(
    output: Path, key: str, *, dry_run: bool = False, models: tuple[ReleaseModel, ...] = (DEFAULT_MODEL,)
) -> None:
    card_root = ROOT / "docs" / "dataset_cards"
    license_path = card_root / ("GPL-3.0.txt" if key == "cwq" else "CC-BY-SA-4.0.txt")
    if not license_path.is_file() or license_path.stat().st_size == 0:
        raise ValueError(f"Missing or empty release file: {license_path}")
    files: dict[str, Path | bytes] = {"LICENSE": license_path}
    manifests = {}
    for model in models:
        variant_files, manifests[model] = model_files(output, key, model)
        files.update(variant_files)

    repo = f"graphml-lab-pwr/kg-guard-{key}-hallu"
    if dry_run:
        files["README.md"] = dataset_card(key, set(models) | {DEFAULT_MODEL})
        print(f"Would publish to https://huggingface.co/datasets/{repo}: {', '.join(files)}")
        if DEFAULT_MODEL not in models:
            print("This requires the Llama 4 Scout default config to already be on the Hub.")
        return

    api = HfApi()
    info = api.dataset_info(repo)
    if info.private or info.sha is None:
        raise ValueError(f"Expected an existing public dataset: {repo}")
    existing_files = {file.rfilename for file in info.siblings or []}
    all_files = existing_files | files.keys()
    published_models = {
        model
        for model in ReleaseModel
        if manifest_name(model) in all_files and all(split_path(model, split) in all_files for split in SPLITS)
    }
    if DEFAULT_MODEL not in published_models:
        raise ValueError(f"{repo}: include --model llama-4-scout when publishing for the first time")
    files["README.md"] = dataset_card(key, published_models)
    # Skip identical files and never replace published data; parent_commit rejects concurrent changes.
    operations = []
    hashes = {name: digest(content) for name, content in files.items()}
    for name, content in files.items():
        try:
            remote = api.hf_hub_download(repo, name, repo_type="dataset", revision=info.sha)
        except EntryNotFoundError:
            remote = None
        if remote is not None and file_hash(Path(remote)) == hashes[name]:
            continue
        if remote is not None and name.startswith("data/"):
            raise ValueError(f"{repo}: refusing to replace different existing data at {name}")
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))
    revision = info.sha
    if operations:
        commit = api.create_commit(
            repo, operations, repo_type="dataset", parent_commit=revision, commit_message="Publish KG-Guard dataset"
        )
        revision = commit.oid
    for name, expected_hash in hashes.items():
        remote = api.hf_hub_download(repo, name, token=False, repo_type="dataset", revision=revision)
        if file_hash(Path(remote)) != expected_hash:
            raise ValueError(f"{repo}: anonymous file hash mismatch at {revision}: {name}")
    for model, manifest in manifests.items():
        remote_data = load_dataset(
            repo, None if model == DEFAULT_MODEL else model.hub_config, revision=revision, token=False
        )
        if set(remote_data) != set(SPLITS) or any(len(remote_data[s]) != manifest[s]["questions"] for s in SPLITS):
            raise ValueError(f"{repo}/{model.hub_config}: anonymous dataset load differs from verified release")
    print(f"Verified https://huggingface.co/datasets/{repo}/tree/{revision}")


def main(
    dataset: DatasetOption,
    output: Path = DEFAULT_OUTPUT,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Check the verified payload without Hub access.")] = False,
    model: ModelOption = None,
    extra_datasets: ExtraDatasets = None,
) -> None:
    """Publish verified KG-Guard datasets to Hugging Face."""
    for key in dataset + (extra_datasets or []):
        publish(output, key.value, dry_run=dry_run, models=tuple(dict.fromkeys(model or [DEFAULT_MODEL])))


if __name__ == "__main__":
    typer.run(main)
