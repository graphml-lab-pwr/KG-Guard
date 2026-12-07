import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)
from transformers import get_linear_schedule_with_warmup


class TextEncoderLightningModule(L.LightningModule):
    """Fine-tunes an `AutoModelForSequenceClassification` on (question, answer, linearized
    subgraph) -> hallucinated/correct. Mirrors the metric/logging conventions of
    `llm_kg.models.gnn.lightning.GNNLightningModule` (same `{split}/{metric}` and
    `{split}_final/{metric}` keys, `val/f1_macro` as the checkpoint/tuning metric) so results are
    directly comparable to KG-Guard's table.
    """

    def __init__(
        self,
        model,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.06,
        pos_weight: float | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        if pos_weight is not None:
            self.register_buffer("ce_weight", torch.tensor([1.0, pos_weight]))
        else:
            self.ce_weight = None

        self.train_f1 = BinaryF1Score()
        self.val_f1 = BinaryF1Score()
        self.test_f1 = BinaryF1Score()
        self.train_precision = BinaryPrecision()
        self.val_precision = BinaryPrecision()
        self.test_precision = BinaryPrecision()
        self.train_recall = BinaryRecall()
        self.val_recall = BinaryRecall()
        self.test_recall = BinaryRecall()
        self.val_auroc = BinaryAUROC()
        self.test_auroc = BinaryAUROC()
        self.val_auprc = BinaryAveragePrecision()
        self.test_auprc = BinaryAveragePrecision()

        self.val_preds: list[int] = []
        self.val_gt: list[int] = []
        self.test_preds: list[int] = []
        self.test_gt: list[int] = []

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    def on_test_epoch_start(self):
        assert not self.val_preds and not self.val_gt and not self.test_preds and not self.test_gt

    def training_step(self, batch, batch_idx):
        labels = batch["labels"]
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = F.cross_entropy(logits, labels, weight=self.ce_weight)

        pred = logits.argmax(dim=1)
        n = labels.size(0)
        acc = (pred == labels).float().mean()

        kw = dict(on_step=False, on_epoch=True, prog_bar=True, batch_size=n)
        self.log("train/loss", loss, **kw)
        self.log("train/acc", acc, **kw)
        self.log("train/f1_macro", self.train_f1(pred, labels), **kw)
        self.log("train/precision", self.train_precision(pred, labels), **kw)
        self.log("train/recall", self.train_recall(pred, labels), **kw)

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        labels = batch["labels"]
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = F.cross_entropy(logits, labels)

        pred = logits.argmax(dim=1)
        n = labels.size(0)
        acc = (pred == labels).float().mean()

        # dataloader_idx=0 -> validation set, dataloader_idx=1 -> test set
        if dataloader_idx == 0:
            prefix = "val"
            f1 = self.val_f1(pred, labels)
            precision = self.val_precision(pred, labels)
            recall = self.val_recall(pred, labels)
        else:
            prefix = "test"
            f1 = self.test_f1(pred, labels)
            precision = self.test_precision(pred, labels)
            recall = self.test_recall(pred, labels)

        kw = dict(on_step=False, on_epoch=True, prog_bar=True, batch_size=n, add_dataloader_idx=False)
        self.log(f"{prefix}/loss", loss, **kw)
        self.log(f"{prefix}/acc", acc, **kw)
        self.log(f"{prefix}/f1_macro", f1, **kw)
        self.log(f"{prefix}/precision", precision, **kw)
        self.log(f"{prefix}/recall", recall, **kw)

        return loss

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        labels = batch["labels"]
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = F.cross_entropy(logits, labels)

        pred = logits.argmax(dim=1)
        prob = logits.softmax(dim=1)[:, 1]
        n = labels.size(0)
        acc = (pred == labels).float().mean()

        if dataloader_idx == 0:
            prefix = "val_final"
            f1 = self.val_f1(pred, labels)
            precision = self.val_precision(pred, labels)
            recall = self.val_recall(pred, labels)
            auroc = self.val_auroc(prob, labels)
            auprc = self.val_auprc(prob, labels)
            self.val_preds.extend(pred.cpu().tolist())
            self.val_gt.extend(labels.cpu().tolist())
        else:
            prefix = "test_final"
            f1 = self.test_f1(pred, labels)
            precision = self.test_precision(pred, labels)
            recall = self.test_recall(pred, labels)
            auroc = self.test_auroc(prob, labels)
            auprc = self.test_auprc(prob, labels)
            self.test_preds.extend(pred.cpu().tolist())
            self.test_gt.extend(labels.cpu().tolist())

        kw = dict(on_step=False, on_epoch=True, batch_size=n, add_dataloader_idx=False)
        self.log(f"{prefix}/loss", loss, prog_bar=True, **kw)
        self.log(f"{prefix}/acc", acc, prog_bar=True, **kw)
        self.log(f"{prefix}/f1_macro", f1, prog_bar=True, **kw)
        self.log(f"{prefix}/precision", precision, prog_bar=True, **kw)
        self.log(f"{prefix}/recall", recall, prog_bar=True, **kw)
        self.log(f"{prefix}/auroc", auroc, prog_bar=False, **kw)
        self.log(f"{prefix}/auprc", auprc, prog_bar=False, **kw)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
