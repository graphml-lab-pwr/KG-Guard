import json
from pathlib import Path
from typing import cast

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from llm_kg.defaults import ROOT_PATH
from llm_kg.models.text_encoder.dataset import AnswerNodeTextDataset, Collator, build_answer_examples
from llm_kg.models.text_encoder.lightning import TextEncoderLightningModule


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="train_text_encoder")
def main(cfg: DictConfig) -> float:
    try:
        return _main(cfg)
    except Exception:
        logger.exception("Job failed")
        raise


def _main(cfg: DictConfig) -> float:
    print(f"cfg: {cfg}")

    if seed := cfg.training.get("seed", None):
        L.seed_everything(seed, workers=True)

    splits = ["train", "val", "test"]

    preprocessed_path = Path(cfg.preprocessed_dir) / "preprocessed.pt"
    logger.info(f"Loading preprocessed data from {preprocessed_path}")
    data_lists = torch.load(preprocessed_path, weights_only=False)

    examples = {split: build_answer_examples(data_lists[split]) for split in splits}
    for split in splits:
        labels = [ex["label"] for ex in examples[split]]
        pos, neg = sum(labels), len(labels) - sum(labels)
        logger.info(f"{split}: {len(examples[split])} answer examples — pos: {pos}, neg: {neg}")
        assert pos > 0 and neg > 0

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.path)
    max_length = cfg.model.max_length

    datasets = {split: AnswerNodeTextDataset(examples[split], tokenizer, max_length) for split in splits}
    collator = Collator(tokenizer)
    dataloaders = {
        split: DataLoader(
            datasets[split],
            batch_size=cfg.training.batch_size,
            shuffle=(split == "train"),
            num_workers=cfg.training.get("num_workers", 4),
            collate_fn=collator,
        )
        for split in splits
    }

    model = AutoModelForSequenceClassification.from_pretrained(cfg.model.path, num_labels=2)
    num_params = sum(p.numel() for p in model.parameters())

    train_labels = [ex["label"] for ex in examples["train"]]
    pos_count = sum(train_labels)
    neg_count = len(train_labels) - pos_count
    pos_weight = neg_count / pos_count
    logger.info(f"Train pos_weight (if enabled): {pos_weight:.4f}")
    if not cfg.training.get("use_pos_weight", False):
        pos_weight = None

    lightning_module = TextEncoderLightningModule(
        model=model,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_ratio=cfg.training.get("warmup_ratio", 0.06),
        pos_weight=pos_weight,
    )

    hydra_cfg = HydraConfig.get()
    run_output_dir = hydra_cfg.runtime.output_dir

    if cfg.wandb.get("enabled", True):
        wandb_logger = WandbLogger(
            project=cfg.wandb.project,
            name=cfg.wandb.get("name", None),
            tags=cfg.wandb.get("tags", []),
            save_dir=run_output_dir,
        )
        wandb_logger.log_hyperparams(
            {
                **cast(dict, OmegaConf.to_container(cfg, resolve=True)),
                "model/num_params": num_params,
            }
        )
        logger_to_use: WandbLogger | bool = wandb_logger
    else:
        logger_to_use = False

    callbacks: list[Callback] = [
        ModelCheckpoint(
            dirpath=run_output_dir,
            filename="best-{epoch}",
            monitor="val/f1_macro",
            mode="max",
            save_top_k=1,
        )
    ]

    if patience := cfg.training.get("early_stopping_patience", None):
        callbacks.append(EarlyStopping(monitor="val/f1_macro", patience=patience, mode="max"))

    trainer_kwargs = {
        "max_epochs": cfg.training.max_epochs,
        "logger": logger_to_use,
        "callbacks": callbacks,
        "accelerator": "auto",
        "devices": 1,
        "precision": cfg.training.get("precision", "bf16-mixed"),
        "accumulate_grad_batches": cfg.training.get("accumulate_grad_batches", 1),
        "log_every_n_steps": cfg.training.get("log_every_n_steps", 10),
        "limit_train_batches": cfg.training.get("limit_train_batches", None) or 1.0,
        "limit_val_batches": cfg.training.get("limit_val_batches", None) or 1.0,
        "limit_test_batches": cfg.training.get("limit_test_batches", None) or 1.0,
    }

    trainer = Trainer(**trainer_kwargs)

    logger.info("Starting training...")
    trainer.fit(
        lightning_module,
        train_dataloaders=dataloaders["train"],
        val_dataloaders=[dataloaders["val"], dataloaders["test"]],
    )

    assert isinstance(trainer.checkpoint_callback, ModelCheckpoint)
    best_ckpt = trainer.checkpoint_callback.best_model_path
    best_epoch = int(Path(best_ckpt).stem.split("epoch=")[1].split("-")[0])
    logger.info(f"Loading best checkpoint from {best_ckpt} (epoch {best_epoch})")
    lightning_module = TextEncoderLightningModule.load_from_checkpoint(best_ckpt, model=model)

    logger.info("Evaluating on val and test sets...")
    results = trainer.test(
        lightning_module,
        dataloaders=[dataloaders["val"], dataloaders["test"]],
    )

    tuning_split = cfg.dataset.hyperparam_tuning_split
    metric_key = f"{tuning_split}_final/f1_macro"
    metric = trainer.callback_metrics[metric_key]
    logger.info(f"{tuning_split} F1 score: {metric}")
    score = float(metric)

    output_path = Path(run_output_dir) / "results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(
            {
                "overrides": sorted(hydra_cfg.overrides.task),
                "num_params": num_params,
                "best_epoch": best_epoch,
                "results": results,
                "score": score,
            },
            f,
            indent=2,
        )

    pred_path = Path(run_output_dir) / "predictions.json"
    with open(pred_path, "w") as f:
        json.dump(
            {
                "val": {"pred": lightning_module.val_preds, "y": lightning_module.val_gt},
                "test": {"pred": lightning_module.test_preds, "y": lightning_module.test_gt},
            },
            f,
        )

    logger.info(f"Results saved to {output_path}")

    if cfg.wandb.get("enabled", True):
        import wandb

        wandb.finish()

    return score


if __name__ == "__main__":
    main()
