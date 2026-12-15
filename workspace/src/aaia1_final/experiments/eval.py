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
) -> None:
    """Evaluate a trained autoencoder on MNIST test data.

    Args:
        batch_size: Number of samples per batch.
        data_dir: Directory where MNIST is downloaded.
        model_path: Path to the checkpoint. If None, the best checkpoint
            of experiment_name under the default model directory is used.
        log_dir: Directory where the CSV logs are saved under
            the experiment_name/test subdirectory.
        experiment_name: Name of the experiment to evaluate.
        seed: Random seed.
    """

    # Use the best checkpoint of the experiment if not specified
    if model_path is None:
        model_path = DEFAULT_MODEL_DIR / experiment_name / "best.ckpt"

    # Set random seed
    seed_everything(seed)

    # Load MNIST test data as tensors
    # each item: (x: (1, 28, 28) float32 in [0, 1], y: int)
    mnist_test: datasets.MNIST = datasets.MNIST(
        root=data_dir,
        download=True,
        train=False,
        transform=transforms.ToTensor(),
    )

    # Build a data loader for the test set
    # each batch: (x: (batch_size, 1, 28, 28) float32, y: (batch_size,) int64)
    test_loader: DataLoader = DataLoader(
        mnist_test, batch_size=batch_size, shuffle=False
    )

    # Load the trained model from the checkpoint
    model: LitAutoEncoder = LitAutoEncoder.load_from_checkpoint(
        checkpoint_path=model_path
    )

    # Initialize the Trainer with logs under experiment_name/test
    logger: CSVLogger = CSVLogger(
        save_dir=Path(log_dir) / experiment_name, name="test"
    )
    trainer: Trainer = Trainer(logger=logger)

    # Evaluate the model on the test set
    trainer.test(model=model, dataloaders=test_loader)
