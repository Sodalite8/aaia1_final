#!python3.14
import argparse
import shutil
from pathlib import Path
from typing import Any

import yaml

from aaia1_final.experiments.eval import eval_model
from aaia1_final.experiments.train_valid import train_and_valid_model
from aaia1_final.utils.default_paths import DEFAULT_LOG_DIR

DEFAULT_CONFIG_PATH: Path = Path(__file__).parent / "config" / "config.yaml"


def load_config(path: Path) -> dict[str, Any]:
    """Load the experiment configuration from a YAML file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Nested dictionary of the configuration.
    """
    with path.open() as file:
        config: dict[str, Any] = yaml.safe_load(file)
    return config


def save_config(config_path: Path, save_dir: Path) -> Path:
    """Copy the config file into save_dir for reproducibility.

    Args:
        config_path: Path to the YAML config file used.
        save_dir: Directory where the config file is saved.

    Returns:
        Path to the saved config file.
    """

    # Create the directory and copy the file as it is
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_path: Path = save_dir / "config.yaml"
    shutil.copy2(config_path, saved_path)
    return saved_path


def main() -> None:
    """Train, validate and evaluate the model with a config file."""

    # Parse the path to the config file
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Train, validate and evaluate the autoencoder."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML config file.",
    )
    args: argparse.Namespace = parser.parse_args()

    # Load hyperparameters from the config file
    config: dict[str, Any] = load_config(args.config)

    # Save the config file used for this experiment
    log_dir: Path = DEFAULT_LOG_DIR
    save_config(args.config, log_dir / config["experiment_name"])

    # Train and validate with all hyperparameters
    train_and_valid_model(
        log_dir=log_dir,
        experiment_name=config["experiment_name"],
        seed=config["seed"],
        **config["data"],
        **config["model"],
        **config["train"],
    )

    # Evaluate the trained model of the same experiment
    eval_model(
        batch_size=config["data"]["batch_size"],
        log_dir=log_dir,
        experiment_name=config["experiment_name"],
        seed=config["seed"],
    )


if __name__ == "__main__":
    main()
