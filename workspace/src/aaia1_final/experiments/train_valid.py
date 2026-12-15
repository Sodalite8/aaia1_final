#!python3.14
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
from torch.utils import data
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from aaia1_final.model_modules.model import LitAutoEncoder


def train_and_valid_model(seed: int = 8):
    # Set random seed
    seed_everything(seed)

    # setup data
    transform = transforms.ToTensor()
    mnist_train = datasets.MNIST(
        root="data/raw/MNIST", download=True, train=True, transform=transform
    )

    # use 10% of training data for validation
    train_valid_set_size = int(len(mnist_train) * 0.1)
    train_set_size = int(train_valid_set_size * 0.8)
    valid_set_size = train_valid_set_size - train_set_size

    g0 = torch.Generator().manual_seed(42)
    # Extract 20% data of MNIST train data
    train_valid_set, _ = data.random_split(
        mnist_train,
        [train_valid_set_size, len(mnist_train) - train_valid_set_size],
        generator=g0,
    )
    # Split 20% data into train set and valid set
    train_set, valid_set = data.random_split(
        train_valid_set, [train_set_size, valid_set_size], generator=g0
    )

    train_loader = DataLoader(train_set)
    valid_loader = DataLoader(valid_set)

    # define any number of nn.Modules
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))

    # init the autoencoder
    model = LitAutoEncoder(encoder, decoder)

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
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best",
    )

    # train the model
    # (hint: here are some helpful Trainer arguments for rapid idea iteration)
    trainer = L.Trainer(
        callbacks=[early_stopping, model_checkpoint],
        logger=CSVLogger("logs", "my_experiment"),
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
