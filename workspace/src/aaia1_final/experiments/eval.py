#!python3.14
from lightning import Trainer, seed_everything
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from aaia1_final.model_modules.model import LitAutoEncoder


def eval_model(seed: int = 8):
    # Set random seed
    seed_everything(seed)
    
    # setup data
    transform = transforms.ToTensor()
    test_set = datasets.MNIST(
        root="data/raw/MNIST", download=True, train=False, transform=transform
    )

    # define any number of nn.Modules
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))

    # load checkpoint
    checkpoint = "./models/best.ckpt"
    model = LitAutoEncoder.load_from_checkpoint(
        checkpoint, encoder=encoder, decoder=decoder
    )

    # initialize the Trainer
    trainer = Trainer()

    # test the model
    trainer.test(model=model, dataloaders=DataLoader(test_set))
