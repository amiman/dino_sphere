import os
import sys

import pytorch_lightning as pl
from torch.utils.data import DataLoader

# Ensure project package imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from project.dataset.dataset import SphereDataset


class FlowMatchingDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, split: str, batch_size: int, num_workers: int):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.dataset = SphereDataset(root_dir=self.data_root, split=self.split)
        self.num_classes = 102 # Default for Flowers102

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.dataset._dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers)
