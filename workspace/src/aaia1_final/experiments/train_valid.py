#!python3.14
from collections.abc import Sized
from pathlib import Path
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
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from aaia1_final.model_modules.model import LitAutoEncoder

DEFAULT_DATA_DIR: Path = Path("/workspace/data/raw/")
DEFAULT_MODEL_DIR: Path = Path("/workspace/models/")
DEFAULT_LOG_DIR: Path = Path("/workspace/logs/")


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


def train_and_valid_model(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    experiment_name: str = "my_experiment",
    seed: int = 8,
    data_ratio: float = 0.1,
    train_ratio: float = 0.8,
    batch_size: int = 1,
    hidden_dim: int = 3,
    hidden_dim_enc: int = 64,
    hidden_dim_dec: int = 64,
    lr: float = 1e-3,
    min_delta: float = 0.0,
    patience: int = 3,
    max_epochs: int = 10,
) -> None:
    """Train the autoencoder on MNIST and keep the best checkpoint.

    Args:
        data_dir: Directory where MNIST is downloaded.
        model_dir: Directory where the best checkpoint is saved under
            the experiment_name subdirectory.
        log_dir: Directory where the CSV logs are saved under
            the experiment_name subdirectory.
        experiment_name: Name of the subdirectory of model_dir and log_dir.
        seed: Random seed for training and data splitting.
        data_ratio: Ratio of MNIST train data to use.
        train_ratio: Ratio of train data within the used data.
            The rest is used for validation.
        batch_size: Number of samples per batch.
        hidden_dim: Dimension of the latent representation.
        hidden_dim_enc: Number of hidden units in the encoder.
        hidden_dim_dec: Number of hidden units in the decoder.
        lr: Learning rate of the Adam optimizer.
        min_delta: Minimum improvement of val_loss for early stopping.
        patience: Number of epochs without improvement before stopping.
        max_epochs: Maximum number of training epochs.
    """
    # Set random seed
    seed_everything(seed)

    # setup data
    mnist_train = datasets.MNIST(
        root=data_dir,
        download=True,
        train=True,
        transform=transforms.ToTensor(),
    )

    # Use data_ratio of MNIST train data, split it by train_ratio
    train_valid_set_size: int = int(len(mnist_train) * data_ratio)
    train_set_size: int = int(train_valid_set_size * train_ratio)
    valid_set_size: int = train_valid_set_size - train_set_size

    # Sample disjoint train and valid sets with the given seed
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    train_set: Subset
    valid_set: Subset
    train_set, valid_set = split_train_valid(
        mnist_train, train_set_size, valid_set_size, generator=generator
    )

    train_loader = DataLoader(train_set, batch_size=batch_size)
    valid_loader = DataLoader(valid_set, batch_size=batch_size)

    # Infer the input size from a transformed sample
    # sample: (1, 28, 28), dtype=float32
    sample: Tensor = mnist_train[0][0]
    in_features: int = sample.numel()

    # init the autoencoder
    model = LitAutoEncoder(
        in_features=in_features,
        hidden_dim=hidden_dim,
        hidden_dim_enc=hidden_dim_enc,
        hidden_dim_dec=hidden_dim_dec,
        lr=lr,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        min_delta=min_delta,
        patience=patience,
        verbose=False,
        mode="min",
    )

    # explicitly set checkpoint directory
    model_checkpoint = ModelCheckpoint(
        dirpath=Path(model_dir) / experiment_name,
        filename="best",
        monitor="val_loss",
        save_top_k=1,
        mode="min",
    )

    # train the model
    # (hint: here are some helpful Trainer arguments for rapid idea iteration)
    trainer = L.Trainer(
        logger=CSVLogger(log_dir, experiment_name),
        callbacks=[early_stopping, model_checkpoint],
        max_epochs=max_epochs,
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
