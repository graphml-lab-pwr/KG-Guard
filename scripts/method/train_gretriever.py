import math
from pathlib import Path

import hydra
import torch
from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from loguru import logger
from omegaconf import DictConfig
from torch.nn.utils import clip_grad_norm_
from torch_geometric.llm.models.g_retriever import GRetriever
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from llm_kg.data.load import get_dataset
from llm_kg.defaults import ROOT_PATH
from llm_kg.models.qa.gretriever import build_gretriever

load_dotenv()

SPLITS = ["train", "val", "test"]


def normalize_batch_dtype(batch) -> None:
    batch.x = batch.x.float()
    if getattr(batch, "edge_attr", None) is not None:
        batch.edge_attr = batch.edge_attr.float()


def adjust_learning_rate(param_group: dict, lr: float, epoch: float, num_epochs: int) -> float:
    """Half-cycle cosine decay after a 1-epoch warmup (matches PyG's G-Retriever example)."""
    min_lr = 5e-6
    warmup_epochs = 1
    if epoch < warmup_epochs:
        new_lr = lr
    else:
        new_lr = min_lr + (lr - min_lr) * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - warmup_epochs) / (num_epochs - warmup_epochs))
        )
    param_group["lr"] = new_lr
    return new_lr


def trainable_state_dict(model: torch.nn.Module) -> dict:
    grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    return {k: v for k, v in model.state_dict().items() if grad_flags.get(k, False)}


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="train_gretriever")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.training.seed)

    logger.info(f"Loading dataset {cfg.dataset.name}")
    dataset = get_dataset(cfg.dataset)

    model = build_gretriever(
        llm_model_name=cfg.llm.full_name,
        num_node_features=cfg.dataset.num_features,
        hidden_channels=cfg.gnn.hidden_channels,
        out_channels=cfg.gnn.out_channels,
        num_layers=cfg.gnn.num_layers,
        heads=cfg.gnn.heads,
        n_gpus=cfg.llm.n_gpus,
    )

    train_loader = DataLoader(
        dataset["train"],
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
    )
    val_loader = DataLoader(
        dataset["val"],
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": trainable_params, "lr": cfg.training.learning_rate, "weight_decay": cfg.training.weight_decay}],
        betas=(0.9, 0.95),
    )

    wandb_run = None
    if cfg.wandb.get("enabled", True):
        import wandb

        wandb_run = wandb.init(project=cfg.wandb.project, name=cfg.wandb.get("name"), tags=cfg.wandb.tags)

    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "model.pt"

    best_val_loss = float("inf")
    lr = cfg.training.learning_rate
    for epoch in range(cfg.training.max_epochs):
        model.train()
        epoch_loss = 0.0
        num_oom = 0
        loader = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.training.max_epochs}")
        for step, batch in enumerate(loader):
            normalize_batch_dtype(batch)
            optimizer.zero_grad()
            try:
                loss = model(
                    batch.question,
                    batch.x,
                    batch.edge_index,
                    batch.batch,
                    batch.label,
                    batch.edge_attr,
                    batch.desc,
                )
                loss.backward()
                clip_grad_norm_(optimizer.param_groups[0]["params"], 0.1)
                if (step + 1) % 2 == 0:
                    lr = adjust_learning_rate(
                        optimizer.param_groups[0],
                        cfg.training.learning_rate,
                        step / len(train_loader) + epoch,
                        cfg.training.max_epochs,
                    )
                optimizer.step()
                epoch_loss += float(loss.detach())
                if wandb_run and (step + 1) % cfg.training.log_steps == 0:
                    wandb_run.log({"train/loss": float(loss.detach()), "train/lr": lr})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                num_oom += 1
                logger.warning(f"OOM at epoch {epoch + 1}, step {step + 1}")

        train_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, oom_rate={num_oom / len(train_loader):.2%}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                normalize_batch_dtype(batch)
                loss = model(
                    batch.question,
                    batch.x,
                    batch.edge_index,
                    batch.batch,
                    batch.label,
                    batch.edge_attr,
                    batch.desc,
                )
                val_loss += float(loss.detach())
        val_loss /= len(val_loader)
        logger.info(f"Epoch {epoch + 1}: val_loss={val_loss:.4f}")
        if wandb_run:
            wandb_run.log({"train/epoch_loss": train_loss, "val/loss": val_loss, "epoch": epoch + 1})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(trainable_state_dict(model), checkpoint_path)
            logger.info(f"Saved new best checkpoint (val_loss={val_loss:.4f}) to {checkpoint_path}")

    if wandb_run:
        wandb_run.finish()

    logger.info(f"Loading best checkpoint from {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True), strict=False)

    generate_answers(model, dataset, cfg)


def generate_answers(model: GRetriever, dataset: dict, cfg: DictConfig) -> None:
    model.eval()
    results = DatasetDict()
    for split in SPLITS:
        loader = DataLoader(dataset[split], batch_size=cfg.training.eval_batch_size, shuffle=False)
        questions, raw_answers = [], []
        for batch in tqdm(loader, desc=f"Generating answers ({split})"):
            normalize_batch_dtype(batch)
            preds = model.inference(
                batch.question,
                batch.x,
                batch.edge_index,
                batch.batch,
                batch.edge_attr,
                batch.desc,
                max_out_tokens=cfg.training.max_out_tokens,
            )
            questions.extend(batch.question)
            raw_answers.extend(preds)
        results[split] = Dataset.from_dict({"question": questions, "qa_answer_raw": raw_answers})

    logger.info(f"Saving raw G-Retriever answers to {cfg.output_dir}")
    results.save_to_disk(cfg.output_dir)


if __name__ == "__main__":
    main()
