#!python3.14
import importlib.util
import inspect
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from aaia1_final.experiments.eval import eval_model
from aaia1_final.experiments.train_valid import train_and_valid_model

SCRIPT_PATH: Path = (
    Path(__file__).parents[2] / "scripts" / "run_train_valid_eval.py"
)

CONFIG_TEXT: str = """\
# comment that must be kept by save_config
experiment_name: "test_experiment"

seed: 3

data:
  batch_size: 16
  data_ratio: 0.05
  train_ratio: 0.75

model:
  hidden_dim: 2
  hidden_dim_enc: 8
  hidden_dim_dec: 10

train:
  max_epochs: 2
  lr: 1.0e-3
  patience: 1
  min_delta: 0.01
"""


@pytest.fixture
def script() -> ModuleType:
    """Load the script as a module from its file path."""
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "run_train_valid_eval", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Write a test config file into tmp_path."""
    path: Path = tmp_path / "configs" / "my_config.yaml"
    path.parent.mkdir()
    path.write_text(CONFIG_TEXT)
    return path


@pytest.fixture
def calls(
    script: ModuleType,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, dict[str, Any]]]:
    """Prepare main to run without training and record the calls."""
    records: list[tuple[str, dict[str, Any]]] = []
    log_dir: Path = tmp_path / "logs"
    saved_path: Path = log_dir / "test_experiment" / "config.yaml"

    # Record the arguments and whether the config was already saved
    def fake_train(**kwargs: Any) -> None:
        records.append(("train", kwargs))
        records.append(("config_saved", {"exists": saved_path.is_file()}))

    def fake_eval(**kwargs: Any) -> None:
        records.append(("eval", kwargs))

    # Replace the heavy functions, the log directory and the CLI args
    monkeypatch.setattr(script, "train_and_valid_model", fake_train)
    monkeypatch.setattr(script, "eval_model", fake_eval)
    monkeypatch.setattr(script, "DEFAULT_LOG_DIR", log_dir)
    monkeypatch.setattr(
        "sys.argv",
        ["run_train_valid_eval.py", "--config", str(config_path)],
    )
    return records


def test_load_config_returns_nested_dict(
    script: ModuleType, config_path: Path
) -> None:
    # Load the test config
    config: dict[str, Any] = script.load_config(config_path)

    # Sections must be nested and numbers must keep their types
    assert config["experiment_name"] == "test_experiment"
    assert config["data"]["batch_size"] == 16
    assert config["model"]["hidden_dim"] == 2
    assert isinstance(config["train"]["lr"], float)
    assert config["train"]["lr"] == pytest.approx(1e-3)


def test_save_config_copies_file_as_it_is(
    script: ModuleType, config_path: Path, tmp_path: Path
) -> None:
    # Save into a directory that does not exist yet
    save_dir: Path = tmp_path / "logs" / "exp"
    saved_path: Path = script.save_config(config_path, save_dir)

    # The file must be copied byte by byte under the name config.yaml
    assert saved_path == save_dir / "config.yaml"
    assert saved_path.read_bytes() == config_path.read_bytes()


def test_save_config_overwrites_existing_file(
    script: ModuleType, config_path: Path, tmp_path: Path
) -> None:
    # Prepare an old config file at the destination
    save_dir: Path = tmp_path / "logs" / "exp"
    save_dir.mkdir(parents=True)
    (save_dir / "config.yaml").write_text("old: true\n")

    # Saving must replace the old file with the new one
    saved_path: Path = script.save_config(config_path, save_dir)
    assert saved_path.read_text() == CONFIG_TEXT


def test_main_passes_all_hyperparameters_to_train(
    script: ModuleType,
    calls: list[tuple[str, dict[str, Any]]],
    tmp_path: Path,
) -> None:
    # Run the script
    script.main()

    # Every hyperparameter in the config must reach the train function
    train_kwargs: dict[str, Any] = dict(calls)["train"]
    assert train_kwargs == {
        "log_dir": tmp_path / "logs",
        "experiment_name": "test_experiment",
        "seed": 3,
        "batch_size": 16,
        "data_ratio": 0.05,
        "train_ratio": 0.75,
        "hidden_dim": 2,
        "hidden_dim_enc": 8,
        "hidden_dim_dec": 10,
        "max_epochs": 2,
        "lr": 1e-3,
        "patience": 1,
        "min_delta": 0.01,
    }


def test_main_passes_settings_to_eval(
    script: ModuleType,
    calls: list[tuple[str, dict[str, Any]]],
    tmp_path: Path,
) -> None:
    # Run the script
    script.main()

    # The eval function must receive the same experiment settings
    eval_kwargs: dict[str, Any] = dict(calls)["eval"]
    assert eval_kwargs == {
        "batch_size": 16,
        "log_dir": tmp_path / "logs",
        "experiment_name": "test_experiment",
        "seed": 3,
    }


def test_main_saves_config_then_trains_then_evaluates(
    script: ModuleType,
    calls: list[tuple[str, dict[str, Any]]],
    config_path: Path,
    tmp_path: Path,
) -> None:
    # Run the script
    script.main()

    # Train and eval must each be called once in this order
    names: list[str] = [name for name, _ in calls]
    assert names == ["train", "config_saved", "eval"]

    # The config must already be saved when training starts
    assert dict(calls)["config_saved"] == {"exists": True}
    saved_path: Path = tmp_path / "logs" / "test_experiment" / "config.yaml"
    assert saved_path.read_bytes() == config_path.read_bytes()


def test_default_config_matches_function_signatures(
    script: ModuleType,
) -> None:
    # The default config file must exist next to the script
    default_path: Path = script.DEFAULT_CONFIG_PATH
    assert default_path.is_file()
    config: dict[str, Any] = script.load_config(default_path)

    # Build the same keyword arguments as main
    train_kwargs: dict[str, Any] = {
        "experiment_name": config["experiment_name"],
        "seed": config["seed"],
        **config["data"],
        **config["model"],
        **config["train"],
    }
    eval_kwargs: dict[str, Any] = {
        "batch_size": config["data"]["batch_size"],
        "experiment_name": config["experiment_name"],
        "seed": config["seed"],
    }

    # Every key must be an argument of the real functions
    train_signature: inspect.Signature = inspect.signature(
        train_and_valid_model
    )
    train_signature.bind(**train_kwargs)
    inspect.signature(eval_model).bind(**eval_kwargs)

    # Every value must match the annotated type of the argument
    for name, value in train_kwargs.items():
        annotation: Any = train_signature.parameters[name].annotation
        if annotation is float:
            assert isinstance(value, (int, float)), name
        elif annotation in (int, str):
            assert isinstance(value, annotation), name
