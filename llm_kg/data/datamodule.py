import lightning as L
from torch_geometric.loader import DataLoader


class GraphDataModule(L.LightningDataModule):
    """PyTorch Lightning DataModule for graph datasets."""

    def __init__(
        self,
        train_data_list,
        val_data_list=None,
        test_data_list=None,
        batch_size=32,
        num_workers=4,
    ):
        super().__init__()
        self.train_data_list = train_data_list
        self.val_data_list = val_data_list
        self.test_data_list = test_data_list
        self.batch_size = batch_size
        self.num_workers = num_workers

    def train_dataloader(self):
        return DataLoader(
            self.train_data_list,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            multiprocessing_context="fork",
        )

    def val_dataloader(self):
        """Return both validation and test dataloaders for evaluation during training."""
        dataloaders = []

        if self.val_data_list is not None:
            dataloaders.append(
                DataLoader(
                    self.val_data_list,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=self.num_workers,
                    pin_memory=True,
                    persistent_workers=self.num_workers > 0,
                    multiprocessing_context="fork",
                )
            )

        if self.test_data_list is not None:
            dataloaders.append(
                DataLoader(
                    self.test_data_list,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=self.num_workers,
                    pin_memory=True,
                    persistent_workers=self.num_workers > 0,
                    multiprocessing_context="fork",
                )
            )

        return dataloaders if dataloaders else None

    def test_dataloader(self):
        if self.test_data_list is None:
            return None
        return DataLoader(
            self.test_data_list,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            multiprocessing_context="fork",
        )
