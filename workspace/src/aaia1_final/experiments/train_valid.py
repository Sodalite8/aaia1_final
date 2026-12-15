#!python3.14
import lightning as L
import torch
from torch import nn
from torch.utils import data
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from aaia1_final.model_modules.model import LitAutoEncoder


def train_and_valid_model():
    # define any number of nn.Modules (or use your current ones)
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))

    # init the autoencoder
    model = LitAutoEncoder(encoder, decoder)

    # setup data
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(
        root="MNIST", download=True, train=True, transform=transform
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

    # train the model
    # (hint: here are some helpful Trainer arguments for rapid idea iteration)
    trainer = L.Trainer()
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=valid_loader,
    )
