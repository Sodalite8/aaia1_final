#!python3.14
import csv
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from lightning import Trainer
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, TensorDataset

import aaia1_final.experiments.eval as eval_module
from aaia1_final.experiments.eval import eval_model
from aaia1_final.model_modules.model import LitAutoEncoder

NUM_SAMPLES: int = 8
IMAGE_SHAPE: tuple[int, int, int] = (1, 4, 4)
IN_FEATURES: int = 16
BATCH_SIZE: int = 4
EXPERIMENT_NAME: str = "exp"

# IMAGES: (NUM_SAMPLES, 1, 4, 4), dtype=float32, values in [0, 1)
IMAGES: Tensor = torch.rand(
    NUM_SAMPLES, *IMAGE_SHAPE, generator=torch.Generator().manual_seed(0)
)
# LABELS: (NUM_SAMPLES,), dtype=int64
LABELS: Tensor = torch.arange(NUM_SAMPLES) % 10


class FakeMNIST(Dataset):
    """Small in-memory stand-in for torchvision.datasets.MNIST."""

    def __init__(self, **kwargs: Any) -> None:
        """Keep the constructor arguments for later inspection."""
        self.kwargs: dict[str, Any] = kwargs

    def __len__(self) -> int:
        return NUM_SAMPLES

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        # image: (1, 4, 4), dtype=float32
        image: Tensor = IMAGES[index]
        label: int = int(LABELS[index])
        return image, label


@pytest.fixture(autouse=True)
def fake_mnist(monkeypatch: pytest.MonkeyPatch) -> list[FakeMNIST]:
    """Replace MNIST with FakeMNIST and record the created datasets."""
    records: list[FakeMNIST] = []

    def factory(**kwargs: Any) -> FakeMNIST:
        dataset: FakeMNIST = FakeMNIST(**kwargs)
        records.append(dataset)
        return dataset

    monkeypatch.setattr(eval_module.datasets, "MNIST", factory)
    return records


@pytest.fixture(autouse=True)
def default_model_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Redirect the default model directory into tmp_path."""
    model_dir: Path = tmp_path / "models"
    monkeypatch.setattr(eval_module, "DEFAULT_MODEL_DIR", model_dir)
    return model_dir


@pytest.fixture
def checkpoint(default_model_dir: Path) -> Path:
    """Train a small model for one step and save it as best.ckpt."""

    # Build a small model matching the fake images
    torch.manual_seed(0)
    model: LitAutoEncoder = LitAutoEncoder(
        in_features=IN_FEATURES,
        hidden_dim=2,
        hidden_dim_enc=4,
        hidden_dim_dec=4,
    )

    # Train for one step so that the Trainer can save a checkpoint
    trainer: Trainer = Trainer(
        accelerator="cpu",
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    loader: DataLoader = DataLoader(
        TensorDataset(IMAGES, LABELS), batch_size=BATCH_SIZE
    )
    trainer.fit(model, loader)

    # Save it where eval_model looks by default
    path: Path = default_model_dir / EXPERIMENT_NAME / "best.ckpt"
    path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(path)
    return path


def run_eval(tmp_path: Path, model_path: Path | None = None) -> None:
    """Run eval_model with all outputs under tmp_path."""
    eval_model(
        batch_size=BATCH_SIZE,
        data_dir=tmp_path / "data",
        model_path=model_path,
        log_dir=tmp_path / "logs",
        experiment_name=EXPERIMENT_NAME,
    )


def metrics_path(tmp_path: Path, version: int = 0) -> Path:
    """Path to the metrics file of the given evaluation version."""
    return (
        tmp_path
        / "logs"
        / EXPERIMENT_NAME
        / "test"
        / f"version_{version}"
        / "metrics.csv"
    )


def read_test_loss(path: Path) -> float:
    """Read the logged test_loss from a metrics file."""
    with path.open() as file:
        rows: list[dict[str, str]] = list(csv.DictReader(file))
    return float(rows[-1]["test_loss"])


def expected_test_loss(checkpoint_path: Path) -> float:
    """Compute the reconstruction MSE over all fake images by hand."""

    # Load the same model as eval_model
    model: LitAutoEncoder = LitAutoEncoder.load_from_checkpoint(
        checkpoint_path
    )
    model.eval()

    # flat: (NUM_SAMPLES, IN_FEATURES), dtype=float32
    flat: Tensor = IMAGES.reshape(NUM_SAMPLES, IN_FEATURES)
    with torch.no_grad():
        # reconstruction: (NUM_SAMPLES, IN_FEATURES), dtype=float32
        reconstruction: Tensor = model.decoder(model.encoder(flat))
    return F.mse_loss(reconstruction, flat).item()


def test_eval_loads_mnist_test_split(
    tmp_path: Path, fake_mnist: list[FakeMNIST], checkpoint: Path
) -> None:
    # Run the evaluation
    run_eval(tmp_path)

    # MNIST must be loaded once from data_dir as the test split
    assert len(fake_mnist) == 1
    assert fake_mnist[0].kwargs["root"] == tmp_path / "data"
    assert fake_mnist[0].kwargs["train"] is False


def test_eval_uses_default_checkpoint_of_experiment(
    tmp_path: Path, checkpoint: Path
) -> None:
    # Run the evaluation without model_path
    run_eval(tmp_path)

    # The loss must come from the checkpoint of the experiment
    assert read_test_loss(metrics_path(tmp_path)) == pytest.approx(
        expected_test_loss(checkpoint), rel=1e-5
    )


def test_eval_uses_given_checkpoint(
    tmp_path: Path, checkpoint: Path
) -> None:
    # Move the checkpoint away from the default location
    given_path: Path = tmp_path / "elsewhere" / "model.ckpt"
    given_path.parent.mkdir()
    checkpoint.rename(given_path)

    # Run the evaluation with the moved checkpoint
    run_eval(tmp_path, model_path=given_path)

    # The loss must come from the given checkpoint
    assert read_test_loss(metrics_path(tmp_path)) == pytest.approx(
        expected_test_loss(given_path), rel=1e-5
    )


def test_eval_writes_logs_under_experiment_test_dir(
    tmp_path: Path, checkpoint: Path
) -> None:
    # Run the evaluation
    run_eval(tmp_path)

    # Logs must be at log_dir/experiment_name/test/version_0
    path: Path = metrics_path(tmp_path)
    assert path.is_file()
    with path.open() as file:
        header: list[str] = next(csv.reader(file))
    assert "test_loss" in header


def test_eval_keeps_previous_results(
    tmp_path: Path, checkpoint: Path
) -> None:
    # Run the evaluation twice
    run_eval(tmp_path)
    run_eval(tmp_path)

    # Both results must remain as separate versions
    assert metrics_path(tmp_path, version=0).is_file()
    assert metrics_path(tmp_path, version=1).is_file()


def test_eval_raises_for_missing_checkpoint(tmp_path: Path) -> None:
    # A checkpoint that does not exist must be rejected
    with pytest.raises(FileNotFoundError):
        run_eval(tmp_path, model_path=tmp_path / "missing.ckpt")
