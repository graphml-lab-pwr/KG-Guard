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


class GNNLightningModule(L.LightningModule):
    def __init__(
        self,
        model,
        learning_rate=0.01,
        weight_decay=5e-4,
        pos_weight: float | None = None,
        test_eval_on_answer_mask: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.pos_weight = pos_weight
        self.test_eval_on_answer_mask = test_eval_on_answer_mask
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
        self.val_probs: list[float] = []
        self.test_preds: list[int] = []
        self.test_gt: list[int] = []
        self.test_probs: list[float] = []

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        q_emb,
        batch_index,
        reasoning_emb=None,
        q_entity_mask=None,
        answer_entity_mask=None,
        reasoning_triples_mask=None,
        question_node_mask=None,
        target_to_q_node_edge_mask=None,
        q_node_to_target_edge_mask=None,
    ):
        return self.model(
            x,
            edge_index,
            edge_attr,
            q_emb=q_emb,
            reasoning_emb=reasoning_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            batch_index=batch_index,
            reasoning_triples_mask=reasoning_triples_mask,
            question_node_mask=question_node_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )

    def training_step(self, batch, batch_idx):
        x, edge_index, edge_attr, q_emb, y = (
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.q_emb,
            batch.y,
        )
        reasoning_emb = batch.reasoning_emb if hasattr(batch, "reasoning_emb") else None
        q_entity_mask = batch.q_entity_mask if hasattr(batch, "q_entity_mask") else None
        answer_entity_mask = batch.answer_entity_mask if hasattr(batch, "answer_entity_mask") else None
        reasoning_triples_mask = batch.reasoning_triples_mask if hasattr(batch, "reasoning_triples_mask") else None
        question_node_mask = batch.question_node_mask if hasattr(batch, "question_node_mask") else None
        target_to_q_node_edge_mask = (
            batch.target_to_q_node_edge_mask if hasattr(batch, "target_to_q_node_edge_mask") else None
        )
        q_node_to_target_edge_mask = (
            batch.q_node_to_target_edge_mask if hasattr(batch, "q_node_to_target_edge_mask") else None
        )
        out, _ = self(
            x,
            edge_index,
            edge_attr,
            q_emb,
            batch.batch,
            reasoning_emb=reasoning_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            question_node_mask=question_node_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )

        mask = y != -1
        loss = F.cross_entropy(out[mask], y[mask], weight=self.ce_weight)

        pred = out[mask].argmax(dim=1)
        n = mask.sum().item()

        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)

        if n > 0:
            acc = (pred == y[mask]).float().mean()
            self.log("train/acc", acc, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)
            self.log(
                "train/f1_macro",
                self.train_f1(pred, y[mask]),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=n,
            )
            self.log(
                "train/precision",
                self.train_precision(pred, y[mask]),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=n,
            )
            self.log(
                "train/recall",
                self.train_recall(pred, y[mask]),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=n,
            )

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        x, edge_index, edge_attr, q_emb, y = (
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.q_emb,
            batch.y,
        )
        reasoning_emb = batch.reasoning_emb if hasattr(batch, "reasoning_emb") else None
        q_entity_mask = batch.q_entity_mask if hasattr(batch, "q_entity_mask") else None
        answer_entity_mask = batch.answer_entity_mask if hasattr(batch, "answer_entity_mask") else None
        reasoning_triples_mask = batch.reasoning_triples_mask if hasattr(batch, "reasoning_triples_mask") else None
        question_node_mask = batch.question_node_mask if hasattr(batch, "question_node_mask") else None
        target_to_q_node_edge_mask = (
            batch.target_to_q_node_edge_mask if hasattr(batch, "target_to_q_node_edge_mask") else None
        )
        q_node_to_target_edge_mask = (
            batch.q_node_to_target_edge_mask if hasattr(batch, "q_node_to_target_edge_mask") else None
        )
        out, _ = self(
            x,
            edge_index,
            edge_attr,
            q_emb,
            batch.batch,
            reasoning_emb=reasoning_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            question_node_mask=question_node_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )

        mask = y != -1
        loss = F.cross_entropy(out[mask], y[mask])

        pred = out[mask].argmax(dim=1)
        acc = (pred == y[mask]).float().mean()
        n = mask.sum().item()

        # dataloader_idx=0 -> validation set, dataloader_idx=1 -> test set
        if dataloader_idx == 0:
            prefix = "val"
            f1 = self.val_f1(pred, y[mask])
            precision = self.val_precision(pred, y[mask])
            recall = self.val_recall(pred, y[mask])
        else:
            prefix = "test"
            f1 = self.test_f1(pred, y[mask])
            precision = self.test_precision(pred, y[mask])
            recall = self.test_recall(pred, y[mask])

        kw = dict(on_step=False, on_epoch=True, batch_size=n, add_dataloader_idx=False)
        self.log(f"{prefix}/loss", loss, prog_bar=True, **kw)
        self.log(f"{prefix}/acc", acc, prog_bar=True, **kw)
        self.log(f"{prefix}/f1_macro", f1, prog_bar=True, **kw)
        self.log(f"{prefix}/precision", precision, prog_bar=True, **kw)
        self.log(f"{prefix}/recall", recall, prog_bar=True, **kw)

        return loss

    def on_test_epoch_start(self):
        assert not self.val_preds and not self.val_gt and not self.val_probs
        assert not self.test_preds and not self.test_gt and not self.test_probs

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, edge_index, edge_attr, q_emb, y = (
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.q_emb,
            batch.y,
        )
        reasoning_emb = batch.reasoning_emb if hasattr(batch, "reasoning_emb") else None
        q_entity_mask = batch.q_entity_mask if hasattr(batch, "q_entity_mask") else None
        answer_entity_mask = batch.answer_entity_mask if hasattr(batch, "answer_entity_mask") else None
        reasoning_triples_mask = batch.reasoning_triples_mask if hasattr(batch, "reasoning_triples_mask") else None
        question_node_mask = batch.question_node_mask if hasattr(batch, "question_node_mask") else None
        target_to_q_node_edge_mask = (
            batch.target_to_q_node_edge_mask if hasattr(batch, "target_to_q_node_edge_mask") else None
        )
        q_node_to_target_edge_mask = (
            batch.q_node_to_target_edge_mask if hasattr(batch, "q_node_to_target_edge_mask") else None
        )
        out, _ = self(
            x,
            edge_index,
            edge_attr,
            q_emb,
            batch.batch,
            reasoning_emb=reasoning_emb,
            q_entity_mask=q_entity_mask,
            answer_entity_mask=answer_entity_mask,
            reasoning_triples_mask=reasoning_triples_mask,
            question_node_mask=question_node_mask,
            target_to_q_node_edge_mask=target_to_q_node_edge_mask,
            q_node_to_target_edge_mask=q_node_to_target_edge_mask,
        )

        if self.test_eval_on_answer_mask and dataloader_idx == 1 and answer_entity_mask is not None:
            mask = answer_entity_mask.bool()
        else:
            mask = y != -1
        if mask.sum() == 0:
            return None
        loss = F.cross_entropy(out[mask], y[mask])

        pred = out[mask].argmax(dim=1)
        prob = out[mask].softmax(dim=1)[:, 1]
        acc = (pred == y[mask]).float().mean()
        n = mask.sum().item()

        if dataloader_idx == 0:
            prefix = "val_final"
            f1 = self.val_f1(pred, y[mask])
            precision = self.val_precision(pred, y[mask])
            recall = self.val_recall(pred, y[mask])
            auroc = self.val_auroc(prob, y[mask])
            auprc = self.val_auprc(prob, y[mask])
            self.val_preds.extend(pred.cpu().tolist())
            self.val_gt.extend(y[mask].cpu().tolist())
            self.val_probs.extend(prob.cpu().tolist())
        else:
            prefix = "test_final"
            f1 = self.test_f1(pred, y[mask])
            precision = self.test_precision(pred, y[mask])
            recall = self.test_recall(pred, y[mask])
            auroc = self.test_auroc(prob, y[mask])
            auprc = self.test_auprc(prob, y[mask])
            self.test_preds.extend(pred.cpu().tolist())
            self.test_gt.extend(y[mask].cpu().tolist())
            self.test_probs.extend(prob.cpu().tolist())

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
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        return optimizer
