#!python3.14
import pytest
import torch
from torch import Tensor
from torch.utils.data import Subset, TensorDataset

from aaia1_final.experiments.train_valid import split_train_valid

DATASET_SIZE: int = 100
TRAIN_SIZE: int = 30
VALID_SIZE: int = 20


@pytest.fixture
def dataset() -> TensorDataset:
    """Dataset whose items are their own indices."""
    # values: (DATASET_SIZE,), dtype=int64
    values: Tensor = torch.arange(DATASET_SIZE)
    return TensorDataset(values)


def split_indices(
    dataset: TensorDataset, seed: int
) -> tuple[list[int], list[int]]:
    """Split dataset with the given seed and return the indices."""
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    train_set: Subset
    valid_set: Subset
    train_set, valid_set = split_train_valid(
        dataset, TRAIN_SIZE, VALID_SIZE, generator=generator
    )
    return list(train_set.indices), list(valid_set.indices)


def test_split_returns_subsets_of_given_sizes(dataset: TensorDataset) -> None:
    # Split the dataset
    train_set: Subset
    valid_set: Subset
    train_set, valid_set = split_train_valid(dataset, TRAIN_SIZE, VALID_SIZE)

    # Both subsets must refer to the source dataset with the given sizes
    assert train_set.dataset is dataset
    assert valid_set.dataset is dataset
    assert len(train_set) == TRAIN_SIZE
    assert len(valid_set) == VALID_SIZE


def test_split_returns_disjoint_unique_indices(
    dataset: TensorDataset,
) -> None:
    # Split the dataset
    train_indices: list[int]
    valid_indices: list[int]
    train_indices, valid_indices = split_indices(dataset, seed=0)

    # Indices must be unique, in range and disjoint between subsets
    all_indices: list[int] = train_indices + valid_indices
    assert len(set(all_indices)) == TRAIN_SIZE + VALID_SIZE
    assert all(0 <= index < DATASET_SIZE for index in all_indices)
    assert set(train_indices).isdisjoint(valid_indices)


def test_split_is_reproducible_with_same_seed(
    dataset: TensorDataset,
) -> None:
    # The same seed must give the same split
    assert split_indices(dataset, seed=0) == split_indices(dataset, seed=0)


def test_split_differs_with_different_seeds(dataset: TensorDataset) -> None:
    # Different seeds must give different splits
    assert split_indices(dataset, seed=0) != split_indices(dataset, seed=1)


def test_split_allows_using_whole_dataset(dataset: TensorDataset) -> None:
    # Using all items must cover every index exactly once
    train_set: Subset
    valid_set: Subset
    train_set, valid_set = split_train_valid(
        dataset, DATASET_SIZE - VALID_SIZE, VALID_SIZE
    )
    all_indices: list[int] = list(train_set.indices) + list(valid_set.indices)
    assert sorted(all_indices) == list(range(DATASET_SIZE))


@pytest.mark.parametrize(
    ("train_size", "valid_size"),
    [
        (DATASET_SIZE, 1),
        (DATASET_SIZE + 1, 0),
        (-1, VALID_SIZE),
        (TRAIN_SIZE, -1),
    ],
)
def test_split_raises_for_invalid_sizes(
    dataset: TensorDataset, train_size: int, valid_size: int
) -> None:
    # Sizes that are negative or exceed the dataset must be rejected
    with pytest.raises(ValueError):
        split_train_valid(dataset, train_size, valid_size)
