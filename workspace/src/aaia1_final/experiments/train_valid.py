#!python3.14
import lightning as L
import torch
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


def train_and_valid_model():
    # setup data
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(
        root="data/raw/MNIST", download=True, train=True, transform=transform
    )

    # use 20% of training data for validation
    train_set_size = int(len(train_set) * 0.8)
    valid_set_size = len(train_set) - train_set_size

    # split the train set into two
    seed = torch.Generator().manual_seed(42)
    train_set, valid_set = data.random_split(
        train_set, [train_set_size, valid_set_size], generator=seed
    )

    train_loader = DataLoader(train_set)
    valid_loader = DataLoader(valid_set)

    # define any number of nn.Modules
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))

    # init the autoencoder
    model = LitAutoEncoder(encoder, decoder)

    early_stopping = EarlyStopping(
        monitor="val_accuracy",
        min_delta=0.00,
        patience=3,
        verbose=False,
        mode="max",
    )

    # explicitly set checkpoint directory
    model_checkpoint = ModelCheckpoint(
        dirpath="models/",
        save_top_k=1,
        mode="min",
        monitor="val_acuracy",
        filename="best.ckpt",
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
