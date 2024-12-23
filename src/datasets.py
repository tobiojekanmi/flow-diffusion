"""
Dataset management.

DataManager is the main entry point.  All supported datasets are loaded
through datasetup.py, which downloads and preprocesses them into a
canonical metadata.csv + images/ layout.  This ensures consistent
preprocessing across all datasets.

Supported datasets (via datasetup):
    mnist | cifar10 | stl10 | flowers102 | food101 | celeba_hq | afhq
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torchvision import transforms


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------

# Datasets that support class-conditional generation
_DATASET_NUM_CLASSES: dict = {
    "mnist":      10,
    "cifar10":    10,
    "stl10":      10,    # labeled split only; unlabeled uses label=-1
    "flowers102": 102,
    "food101":    101,
    "celeba_hq":  None,  # unconditional
    "afhq":       3,
}

# Datasets with grayscale images
_GRAYSCALE_DATASETS = {"mnist"}

# Datasets supported by datasetup.py
SUPPORTED_DATASETS = {
    "mnist", "cifar10", "stl10", "flowers102", "food101", "celeba_hq", "afhq"
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    """Configuration for dataset loading."""

    dataset_type: str = "cifar10"
    data_dir:     str = "./data"
    image_size:   int = 32
    batch_size:   int = 64
    num_workers:  int = 4

    normalize:    bool = True
    norm_mean:    Optional[List[float]] = None
    norm_std:     Optional[List[float]] = None

    shuffle:      bool = True
    pin_memory:   bool = True

    random_flip:     bool = True
    random_crop:     bool = False
    random_crop_pad: int  = 4


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class PreprocessedImageDataset(Dataset):
    """Loads from a metadata.csv produced by datasetup.py.

    Expected layout::

        data_dir/
            images/
            metadata.csv   (columns: image_path, label)

    Rows with label=-1 are treated as unlabeled (returned with label -1).
    """

    def __init__(
        self,
        data_dir: str,
        image_size: Optional[int] = None,
        normalize: bool = True,
        norm_mean: Optional[List[float]] = None,
        norm_std:  Optional[List[float]] = None,
        augment:    bool = False,
        random_flip: bool = False,
        random_crop: bool = False,
        random_crop_pad: int = 4,
    ):
        self.data_dir = data_dir
        self.metadata = self._load_metadata(os.path.join(data_dir, "metadata.csv"))

        # Detect grayscale from the first image
        sample_path = os.path.join(data_dir, self.metadata[0][0])
        with Image.open(sample_path) as img:
            self.grayscale = (img.mode == "L")

        channels  = 1 if self.grayscale else 3
        mean = norm_mean or ([0.5] * channels)
        std  = norm_std  or ([0.5] * channels)

        t_list = []
        if image_size:
            t_list.append(transforms.Resize((image_size, image_size)))
        if augment and random_crop:
            t_list.append(transforms.RandomCrop(image_size, padding=random_crop_pad))
        if augment and random_flip:
            t_list.append(transforms.RandomHorizontalFlip())
        t_list.append(transforms.ToTensor())
        if normalize:
            t_list.append(transforms.Normalize(mean, std))
        self.transform = transforms.Compose(t_list)

    @staticmethod
    def _load_metadata(csv_path: str) -> List[Tuple[str, int]]:
        rows = []
        with open(csv_path) as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                rows.append((row[0], int(row[1])))
        return rows

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.metadata[idx]
        img = Image.open(os.path.join(self.data_dir, img_path))
        img = img.convert("L" if self.grayscale else "RGB")
        return self.transform(img), label


# ---------------------------------------------------------------------------
# DataManager
# ---------------------------------------------------------------------------

class DataManager:
    """Unified dataset manager.

    All datasets are loaded via datasetup.py which handles downloading and
    converting to the canonical metadata.csv + images/ format.  If the
    preprocessed directory does not exist, datasetup is called automatically.
    """

    def __init__(self, config: DatasetConfig):
        self.config      = config
        self.image_size  = config.image_size
        self.in_channels = 1 if config.dataset_type in _GRAYSCALE_DATASETS else 3
        self.num_classes = _DATASET_NUM_CLASSES.get(config.dataset_type)

        if config.dataset_type not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unknown dataset_type: {config.dataset_type!r}. "
                f"Supported: {sorted(SUPPORTED_DATASETS)}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_dataloader(
        self,
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
    ) -> DataLoader:
        dataset = self._build_dataset(split)
        return self._make_loader(dataset, split=split, rank=rank, world_size=world_size)

    # ------------------------------------------------------------------
    # Dataset building
    # ------------------------------------------------------------------

    def _build_dataset(self, split: str) -> Dataset:
        cfg      = self.config
        data_dir = os.path.join(cfg.data_dir, cfg.dataset_type)
        csv_path = os.path.join(data_dir, "metadata.csv")

        if not os.path.isdir(data_dir) or not os.path.exists(csv_path):
            print(
                f"[DataManager] Preprocessed data not found at {data_dir}. "
                f"Running datasetup for '{cfg.dataset_type}'..."
            )
            from .utils.datasetup import setup_dataset
            setup_dataset(cfg.dataset_type, cfg.data_dir)

        is_train = (split == "train")
        return PreprocessedImageDataset(
            data_dir=data_dir,
            image_size=cfg.image_size,
            normalize=cfg.normalize,
            norm_mean=cfg.norm_mean,
            norm_std=cfg.norm_std,
            augment=is_train,
            random_flip=(is_train and cfg.random_flip),
            random_crop=(is_train and cfg.random_crop),
            random_crop_pad=cfg.random_crop_pad,
        )

    def _make_loader(
        self,
        dataset: Dataset,
        split: str,
        rank: int,
        world_size: int,
    ) -> DataLoader:
        cfg      = self.config
        is_train = (split == "train")

        if world_size > 1:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=(is_train and cfg.shuffle),
            )
            shuffle = False
        else:
            sampler = None
            shuffle = is_train and cfg.shuffle

        return DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=is_train,
            persistent_workers=(cfg.num_workers > 0),
        )
