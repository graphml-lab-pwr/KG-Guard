import json
import random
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
from torch_geometric.llm.models.sentence_transformer import SentenceTransformer
from tqdm import tqdm

from llm_kg.data.datamodule import GraphDataModule
from llm_kg.data.transform import add_question_node, mask_kbqa_train
from llm_kg.defaults import ROOT_PATH
from llm_kg.models.gnn.classifiers import GNNClassifier
from llm_kg.models.gnn.gnn import GAT, GCN, GINE, GraphSAGE, GraphTransformer
from llm_kg.models.gnn.gnn_text import GNNText
from llm_kg.models.gnn.lightning import GNNLightningModule
from llm_kg.models.gnn.text import Text

MODEL_CLASSES = {
    "GAT": GAT,
    "GraphTransformer": GraphTransformer,
    "GCN": GCN,
    "GraphSAGE": GraphSAGE,
    "GINE": GINE,
}


def resolve_sweep_nones(cfg: DictConfig) -> None:
    if cfg.model.type == "text":
        return
    gm = cfg.model.graph_model
    for field in ("question_marking_strategy", "answer_marking_strategy", "reasoning_triples_marking_strategy"):
        if gm.get(field) == "none":
            gm[field] = None
    qn = gm.get("question_node")
    if qn == "none":
        gm["question_node"] = None
    elif qn and "__" in qn:
        node, edge_attr = qn.split("__")
        gm["question_node"] = node
        gm["question_node_edge_attr"] = edge_attr
    if cfg.training.get("min_val_size") == "none":
        cfg.training["min_val_size"] = None


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="train_gnn")
def main(cfg: DictConfig) -> float:
    try:
        return _main(cfg)
    except Exception:
        logger.exception("Job failed")
        raise


def prepare_run(cfg: DictConfig) -> tuple[GraphDataModule, torch.nn.Module]:
    """Rebuild the datamodule and model architecture for a given (resolved) config.

    Shared by training (`_main`) and post-hoc analysis (e.g. reloading a checkpoint
    to recompute predictions) so both stay in sync with the exact preprocessing used.
    """
    resolve_sweep_nones(cfg)
    splits = ["train", "val", "test"]

    preprocessed_path = Path(cfg.preprocessed_dir) / "preprocessed.pt"
    logger.info(f"Loading preprocessed data from {preprocessed_path}")
    data_lists = torch.load(preprocessed_path, weights_only=False)

    question_node_mode = None
    if cfg.model.type in ["graph", "graph_text"]:
        question_node_mode = cfg.model.graph_model.question_node

    if (
        cfg.model.type in ["graph_text", "text"]
        or cfg.model.graph_model.question_marking_strategy == "graftnet"
        or question_node_mode is not None
    ):
        text_model = init_text_model(cfg.model.text_model)
        text_model.eval()
        text_fields = OmegaConf.select(cfg, "model.text_model.text_input", default="question").split("__")
        cfg_q_model = OmegaConf.select(cfg, "dataset.question_model", default=None)
        if cfg_q_model is not None:
            question_model = init_text_model(cfg_q_model)
            question_model.eval()
            query_prefix = cfg_q_model.get("query_prefix", "")
        else:
            question_model = text_model
            query_prefix = ""
        with torch.inference_mode():
            for split in tqdm(splits, desc="Encoding text"):
                questions = [query_prefix + graph.question for graph in data_lists[split]]
                question_embs = question_model.encode(questions, batch_size=256, output_device="cpu")
                field_embs = {"question": question_embs}
                if "qa_reasoning" in text_fields:
                    reasonings = [graph.qa_reasoning for graph in data_lists[split]]
                    field_embs["qa_reasoning"] = text_model.encode(reasonings, batch_size=256, output_device="cpu")
                for i, graph in enumerate(data_lists[split]):
                    graph.q_emb = question_embs[i].detach().clone()
                    if "qa_reasoning" in text_fields:
                        graph.reasoning_emb = field_embs["qa_reasoning"][i].detach().clone()
    else:
        for split in splits:
            for i, graph in enumerate(data_lists[split]):
                graph.q_emb = torch.empty(0)

    if question_node_mode is not None:
        for split in splits:
            for graph in data_lists[split]:
                add_question_node(graph, question_node_mode)

    task = cfg.get("task", "hallucination")
    if task == "hallucination":
        data_lists["train"] = [g for g in data_lists["train"] if (g.y != -1).any()]
        logger.info(f"Filtered training set to {len(data_lists['train'])} graphs with at least one labeled node")

    if task == "kbqa" and (hal_dir := cfg.training.get("hallucination_preprocessed_dir")):
        hal_data = torch.load(Path(hal_dir) / "preprocessed.pt", weights_only=False)
        n_pos, n_neg = mask_kbqa_train(data_lists["train"], hal_data["train"], cfg.training.seed)
        logger.info(f"KBQA node masking: kept {n_pos} pos + {n_neg} neg = {n_pos + n_neg} labeled nodes")

    min_val_size = cfg.training.get("min_val_size", None)
    if min_val_size and len(data_lists["val"]) < min_val_size:
        rng = random.Random(cfg.training.val_sampling_seed)
        n_needed = min_val_size - len(data_lists["val"])
        sampled = rng.sample(data_lists["train"], n_needed)
        data_lists["val"] = data_lists["val"] + sampled
        logger.info(f"Augmented val with {n_needed} train samples (min_val_size={min_val_size})")

    datamodule = GraphDataModule(
        train_data_list=data_lists["train"],
        val_data_list=data_lists["val"],
        test_data_list=data_lists["test"],
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.get("num_workers", 4),
    )

    model = init_model(cfg)
    return datamodule, model


def _main(cfg: DictConfig) -> float:
    print(f"cfg: {cfg}")

    if seed := cfg.training.get("seed", None):
        L.seed_everything(seed, workers=True)

    splits = ["train", "val", "test"]
    datamodule, model = prepare_run(cfg)
    data_lists = {
        "train": datamodule.train_data_list,
        "val": datamodule.val_data_list,
        "test": datamodule.test_data_list,
    }
    num_params = sum(p.numel() for p in model.parameters())

    for split in splits:
        labels = torch.cat([graph.y for graph in data_lists[split]])
        labels = labels[labels != -1]
        pos = int((labels == 1).sum())
        neg = int((labels == 0).sum())
        logger.info(f"{split} class distribution — pos: {pos}, neg: {neg}")
        assert pos > 0 and neg > 0

    train_labels = torch.cat([graph.y for graph in data_lists["train"]])
    train_labels = train_labels[train_labels != -1]
    pos_count = (train_labels == 1).sum().float()
    neg_count = (train_labels == 0).sum().float()
    computed_pos_weight = float(neg_count / pos_count)
    logger.info(f"Train pos_weight (if enabled): {computed_pos_weight:.4f}")
    pos_weight = computed_pos_weight if cfg.training.get("use_pos_weight", False) else None
    lightning_module = GNNLightningModule(
        model=model,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        pos_weight=pos_weight,
        test_eval_on_answer_mask=cfg.training.get("test_eval_on_answer_mask", False),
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
        # "precision": "16-mixed",
        "log_every_n_steps": cfg.training.get("log_every_n_steps", 10),
    }

    trainer = Trainer(**trainer_kwargs)

    logger.info("Starting training...")
    trainer.fit(lightning_module, datamodule)

    assert isinstance(trainer.checkpoint_callback, ModelCheckpoint)
    best_ckpt = trainer.checkpoint_callback.best_model_path
    best_epoch = int(Path(best_ckpt).stem.split("epoch=")[1].split("-")[0])
    logger.info(f"Loading best checkpoint from {best_ckpt} (epoch {best_epoch})")
    lightning_module = GNNLightningModule.load_from_checkpoint(best_ckpt, model=model)

    logger.info("Evaluating on val and test sets...")
    results = trainer.test(
        lightning_module,
        dataloaders=datamodule.val_dataloader(),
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


def init_model(cfg: DictConfig) -> torch.nn.Module:
    cfg_model = cfg.model
    if cfg_model.type == "graph":
        model = init_graph_model(cfg_model.graph_model, cfg.dataset.num_features)
    elif cfg_model.type == "graph_text":
        model = init_graph_text_model(cfg_model.graph_model, cfg.dataset.num_features, cfg_model.text_model)
    elif cfg_model.type == "text":
        text_fields = cfg_model.text_model.text_input.split("__")
        model = Text(
            cfg_model.text_model.q_emb_dim,
            text_fields,
            classifier_hidden_dim=cfg_model.text_model.get("classifier_hidden_dim"),
            classifier_dropout=cfg_model.text_model.get("classifier_dropout", 0.0),
        )
    else:
        raise NotImplementedError
    return model


def init_graph_model(cfg_graph_model: DictConfig, graph_num_features: int) -> torch.nn.Module:
    gnn_model = init_gnn_model(cfg_graph_model, graph_num_features)
    classifier = GNNClassifier(gnn_model)
    return classifier


def init_graph_text_model(
    cfg_graph_model: DictConfig, graph_num_features: int, cfg_text_model: DictConfig
) -> torch.nn.Module:
    gnn_model = init_gnn_model(cfg_graph_model, graph_num_features)
    text_fields = cfg_text_model.text_input.split("__")
    return GNNText(
        gnn_model,
        cfg_text_model.q_emb_dim,
        text_fields,
        classifier_hidden_dim=cfg_text_model.get("classifier_hidden_dim"),
        classifier_dropout=cfg_text_model.get("classifier_dropout", 0.0),
    )


def init_text_model(cfg_text_model: DictConfig) -> SentenceTransformer:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_model = SentenceTransformer(cfg_text_model.path).to(device)
    return text_model


def init_gnn_model(cfg_graph_model: DictConfig, graph_num_features: int) -> torch.nn.Module:
    model_class = MODEL_CLASSES[cfg_graph_model.name]
    gnn_model = model_class(
        in_channels=graph_num_features,
        hidden_channels=cfg_graph_model.hidden_channels,
        out_channels=cfg_graph_model.out_channels,
        num_layers=cfg_graph_model.num_layers,
        dropout=cfg_graph_model.dropout,
        num_heads=cfg_graph_model.get("num_heads", None),
        question_marking_strategy=cfg_graph_model.question_marking_strategy,
        answer_marking_strategy=cfg_graph_model.answer_marking_strategy,
        reasoning_triples_marking_strategy=cfg_graph_model.reasoning_triples_marking_strategy,
        q_emb_dim=cfg_graph_model.q_emb_dim,
        question_node=cfg_graph_model.question_node,
        question_node_edge_attr=cfg_graph_model.question_node_edge_attr,
        per_layer_marking=cfg_graph_model.get("per_layer_marking", False),
        mark_emb_dim=cfg_graph_model.get("mark_emb_dim", 20),
    )
    return gnn_model


if __name__ == "__main__":
    main()
