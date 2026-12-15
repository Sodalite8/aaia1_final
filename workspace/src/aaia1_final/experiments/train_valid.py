#!python3.14
from collections.abc import Sized
from typing import cast

import lightning as L
import torch
from lightning import seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import (
    EarlyStopping,
    EarlyStoppingReason,
)
from lightning.pytorch.loggers import CSVLogger
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from aaia1_final.model_modules.model import LitAutoEncoder


def split_train_valid(
    dataset: Dataset,
    train_size: int,
    valid_size: int,
    generator: torch.Generator | None = None,
) -> tuple[Subset, Subset]:
    """Randomly sample disjoint train and valid subsets from dataset.

    Args:
        dataset: Source dataset.
        train_size: Number of items in the train subset.
        valid_size: Number of items in the valid subset.
        generator: Random generator for reproducibility.

    Returns:
        Train subset and valid subset of the source dataset.
    """

    # Validate that the requested sizes fit in the dataset
    dataset_size: int = len(cast(Sized, dataset))
    if train_size < 0 or valid_size < 0:
        raise ValueError(
            "train_size and valid_size must be non-negative, "
            f"but got {train_size} and {valid_size}"
        )
    if train_size + valid_size > dataset_size:
        raise ValueError(
            f"train_size + valid_size must be at most {dataset_size}, "
            f"but got {train_size + valid_size}"
        )

    # Shuffle all indices once
    # indices: (dataset_size,), dtype=int64
    indices: torch.Tensor = torch.randperm(dataset_size, generator=generator)

    # Take the head for train and the following part for valid
    # train_indices: (train_size,), valid_indices: (valid_size,)
    train_indices: list[int] = indices[:train_size].tolist()
    valid_indices: list[int] = indices[
        train_size : train_size + valid_size
    ].tolist()

    return Subset(dataset, train_indices), Subset(dataset, valid_indices)


def train_and_valid_model(seed: int = 8):
    # Set random seed
    seed_everything(seed)

    # setup data
    mnist_train = datasets.MNIST(
        root="data/raw/MNIST",
        download=True,
        train=True,
        transform=transforms.ToTensor(),
    )

    # Use 10% of MNIST train data, split into train:valid = 8:2
    train_valid_set_size: int = int(len(mnist_train) * 0.1)
    train_set_size: int = int(train_valid_set_size * 0.8)
    valid_set_size: int = train_valid_set_size - train_set_size

    # Sample disjoint train and valid sets with the given seed
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    train_set: Subset
    valid_set: Subset
    train_set, valid_set = split_train_valid(
        mnist_train, train_set_size, valid_set_size, generator=generator
    )

    train_loader = DataLoader(train_set)
    valid_loader = DataLoader(valid_set)

    # Infer the input size from a transformed sample
    # sample: (1, 28, 28), dtype=float32
    sample: Tensor = mnist_train[0][0]
    in_features: int = sample.numel()

    # init the autoencoder
    model = LitAutoEncoder(
        in_features=in_features,
        hidden_dim=3,
        hidden_dim_enc=64,
        hidden_dim_dec=64,
        lr=1e-3,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        min_delta=0.00,
        patience=3,
        verbose=False,
        mode="min",
    )

    # explicitly set checkpoint directory
    model_checkpoint = ModelCheckpoint(
        dirpath="models/",
        filename="best",
        monitor="val_loss",
        save_top_k=1,
        mode="min",
    )

    # train the model
    # (hint: here are some helpful Trainer arguments for rapid idea iteration)
    trainer = L.Trainer(
        logger=CSVLogger("logs", "my_experiment"),
        callbacks=[early_stopping, model_checkpoint],
        max_epochs=10,
    )
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=valid_loader,
    )

    # Check why training stopped
    if early_stopping.stopping_reason == EarlyStoppingReason.PATIENCE_EXHAUSTED:
        print("Training stopped due to patience exhaustion")
    elif (
        early_stopping.stopping_reason == EarlyStoppingReason.STOPPING_THRESHOLD
    ):
        print("Training stopped due to reaching stopping threshold")
    elif early_stopping.stopping_reason == EarlyStoppingReason.NOT_STOPPED:
        print("Training completed normally without early stopping")

    # Access human-readable message
    if early_stopping.stopping_reason_message:
        print(f"Details: {early_stopping.stopping_reason_message}")
