#!python3.14
import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn, optim

from aaia1_final.model_modules.model import LitAutoEncoder

IN_FEATURES: int = 12
HIDDEN_DIM: int = 3
HIDDEN_DIM_ENC: int = 8
HIDDEN_DIM_DEC: int = 10
LR: float = 5e-4
BATCH_SIZE: int = 4


@pytest.fixture
def model() -> LitAutoEncoder:
    """Small autoencoder whose layer dimensions are all distinct."""
    torch.manual_seed(0)
    return LitAutoEncoder(
        in_features=IN_FEATURES,
        hidden_dim=HIDDEN_DIM,
        hidden_dim_enc=HIDDEN_DIM_ENC,
        hidden_dim_dec=HIDDEN_DIM_DEC,
        lr=LR,
    )


@pytest.fixture
def batch() -> tuple[Tensor, Tensor]:
    """Image-like batch of inputs and labels before flattening."""
    generator: torch.Generator = torch.Generator().manual_seed(1)

    # inputs: (BATCH_SIZE, 1, 3, 4), dtype=float32
    inputs: Tensor = torch.rand(BATCH_SIZE, 1, 3, 4, generator=generator)
    # labels: (BATCH_SIZE,), dtype=int64
    labels: Tensor = torch.randint(0, 10, (BATCH_SIZE,), generator=generator)
    return inputs, labels


@pytest.fixture
def logged(
    model: LitAutoEncoder, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Tensor]:
    """Replace model.log to collect logged values without a Trainer."""
    records: dict[str, Tensor] = {}

    def fake_log(name: str, value: Tensor, **kwargs: Any) -> None:
        records[name] = value

    monkeypatch.setattr(model, "log", fake_log)
    return records


def expected_mse(model: LitAutoEncoder, inputs: Tensor) -> Tensor:
    """Compute the reconstruction MSE of the model by hand."""

    # flat: (batch_size, in_features), dtype=float32
    flat: Tensor = inputs.reshape(inputs.shape[0], -1)
    with torch.no_grad():
        # reconstruction: (batch_size, in_features), dtype=float32
        reconstruction: Tensor = model.decoder(model.encoder(flat))
    return F.mse_loss(reconstruction, flat)


def linear_layers(model: LitAutoEncoder) -> list[nn.Linear]:
    """Collect all linear layers of the model in order."""
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def test_init_builds_layers_with_given_dimensions(
    model: LitAutoEncoder,
) -> None:
    # Check (in_features, out_features) of each linear layer in order
    actual: list[tuple[int, int]] = [
        (layer.in_features, layer.out_features)
        for layer in linear_layers(model)
    ]
    expected: list[tuple[int, int]] = [
        (IN_FEATURES, HIDDEN_DIM_ENC),
        (HIDDEN_DIM_ENC, HIDDEN_DIM),
        (HIDDEN_DIM, HIDDEN_DIM_DEC),
        (HIDDEN_DIM_DEC, IN_FEATURES),
    ]
    assert actual == expected


def test_init_saves_hyperparameters(model: LitAutoEncoder) -> None:
    # Check the typed attribute and the saved hyperparameters
    assert model.lr == LR
    assert dict(model.hparams) == {
        "in_features": IN_FEATURES,
        "hidden_dim": HIDDEN_DIM,
        "hidden_dim_enc": HIDDEN_DIM_ENC,
        "hidden_dim_dec": HIDDEN_DIM_DEC,
        "lr": LR,
    }


def test_init_weights_sets_biases_to_zero(model: LitAutoEncoder) -> None:
    # Every linear bias must be exactly zero after initialization
    for layer in linear_layers(model):
        assert layer.bias is not None
        assert torch.all(layer.bias == 0)


def test_init_weights_follows_he_initialization() -> None:
    # Use large layers so that the sample std is close to the theory
    torch.manual_seed(0)
    large_model: LitAutoEncoder = LitAutoEncoder(
        in_features=512,
        hidden_dim=256,
        hidden_dim_enc=512,
        hidden_dim_dec=512,
    )

    # Compare the std of each weight with sqrt(2 / fan_in)
    for layer in linear_layers(large_model):
        expected_std: float = math.sqrt(2.0 / layer.in_features)
        actual_std: float = layer.weight.std().item()
        assert actual_std == pytest.approx(expected_std, rel=0.05)


def test_init_weights_ignores_unsupported_modules() -> None:
    # Modules other than nn.Linear must pass through without error
    LitAutoEncoder._init_weights(nn.ReLU())
    LitAutoEncoder._init_weights(nn.Sequential())

    # A linear layer without bias must be initialized without error
    layer: nn.Linear = nn.Linear(4, 2, bias=False)
    LitAutoEncoder._init_weights(layer)
    assert layer.bias is None


def test_training_step_returns_mse_and_logs_it(
    model: LitAutoEncoder,
    batch: tuple[Tensor, Tensor],
    logged: dict[str, Tensor],
) -> None:
    # Run one training step
    loss: Tensor = model.training_step(batch, 0)

    # loss: (), dtype=float32
    assert loss.shape == torch.Size([])
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss.detach(), expected_mse(model, batch[0]))

    # The same loss must be logged as "train_loss"
    assert logged.keys() == {"train_loss"}
    assert logged["train_loss"] is loss


def test_training_step_accepts_flattened_inputs(
    model: LitAutoEncoder,
    batch: tuple[Tensor, Tensor],
    logged: dict[str, Tensor],
) -> None:
    # Flatten the image-like inputs in advance
    inputs: Tensor
    labels: Tensor
    inputs, labels = batch
    # flat_inputs: (BATCH_SIZE, IN_FEATURES), dtype=float32
    flat_inputs: Tensor = inputs.reshape(BATCH_SIZE, IN_FEATURES)

    # Image-like and flattened inputs must give the same loss
    image_loss: Tensor = model.training_step(batch, 0)
    flat_loss: Tensor = model.training_step((flat_inputs, labels), 0)
    torch.testing.assert_close(flat_loss, image_loss)


def test_training_step_produces_gradients_for_all_parameters(
    model: LitAutoEncoder,
    batch: tuple[Tensor, Tensor],
    logged: dict[str, Tensor],
) -> None:
    # Backpropagate the training loss
    loss: Tensor = model.training_step(batch, 0)
    loss.backward()

    # Every parameter must receive a gradient
    for name, param in model.named_parameters():
        assert param.grad is not None, name


@pytest.mark.parametrize(
    ("step_name", "log_name"),
    [("validation_step", "val_loss"), ("test_step", "test_loss")],
)
def test_eval_steps_log_mse(
    model: LitAutoEncoder,
    batch: tuple[Tensor, Tensor],
    logged: dict[str, Tensor],
    step_name: str,
    log_name: str,
) -> None:
    # Run the validation or test step
    result: None = getattr(model, step_name)(batch, 0)
    assert result is None

    # The loss must be logged under the expected name
    assert logged.keys() == {log_name}
    torch.testing.assert_close(
        logged[log_name].detach(), expected_mse(model, batch[0])
    )


def test_configure_optimizers_returns_adam(model: LitAutoEncoder) -> None:
    # Build the optimizer
    optimizer: optim.Optimizer = model.configure_optimizers()

    # It must be Adam with the given learning rate
    assert isinstance(optimizer, optim.Adam)
    assert optimizer.param_groups[0]["lr"] == LR

    # It must cover all parameters of the model
    optimized_ids: set[int] = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }
    model_ids: set[int] = {id(param) for param in model.parameters()}
    assert optimized_ids == model_ids
