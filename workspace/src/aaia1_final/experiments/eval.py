#!python3.14
from pathlib import Path

from lightning import Trainer, seed_everything
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from aaia1_final.model_modules.model import LitAutoEncoder
from aaia1_final.utils.default_paths import (
    DEFAULT_DATA_DIR,
    DEFAULT_LOG_DIR,
    DEFAULT_MODEL_DIR,
)


def eval_model(
    batch_size: int,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: str | Path | None = None,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    experiment_name: str = "my_experiment",
    seed: int = 8,
):
    # Use the best checkpoint of the experiment if not specified
    if model_path is None:
        model_path = DEFAULT_MODEL_DIR / experiment_name / "best.ckpt"

    # Set random seed
    seed_everything(seed)

    # setup data
    mnist_test = datasets.MNIST(
        root=data_dir,
        download=True,
        train=False,
        transform=transforms.ToTensor(),
    )
    test_loader: DataLoader = DataLoader(
        mnist_test, batch_size=batch_size, shuffle=False
    )

    # load checkpoint
    model = LitAutoEncoder.load_from_checkpoint(checkpoint_path=model_path)

    # Initialize the Trainer with logs under experiment_name/test
    logger: CSVLogger = CSVLogger(
        save_dir=Path(log_dir) / experiment_name, name="test"
    )
    trainer = Trainer(logger=logger)

    # test the model
    trainer.test(model=model, dataloaders=test_loader)
