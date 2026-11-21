"""Shared fixtures for the src/kitaev/training/ test suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from accelerate import Accelerator
from sesh import Session
from torch.utils.data import DataLoader, TensorDataset

from kitaev import Problem
from kitaev.models import SirenPINN


@pytest.fixture
def accelerator() -> Accelerator:
    """A real, freshly constructed Accelerator for a single test."""
    return Accelerator()


@pytest.fixture
def n_sites() -> int:
    """The default lattice size used across trainer tests."""
    return 2


@pytest.fixture
def problem(n_sites: int) -> Problem:
    """The chain the trainer tests' losses are built for."""
    return Problem(n_sites=n_sites)


@pytest.fixture
def tiny_model_factory(accelerator: Accelerator):
    """Factory for small, real `SirenPINN` models on-device.

    `n_sites` is the physical site count N; the model outputs a 2N vector.
    """

    def _make(n_sites: int = 2, hidden_features: int = 4) -> SirenPINN:
        model = SirenPINN(
            n_sites=2 * n_sites, hidden_features=hidden_features, hidden_layers=1
        )
        return model.to(accelerator.device)

    return _make


@pytest.fixture
def tiny_loader_factory():
    """Factory for small, real mu-only DataLoaders.

    Loaders are deliberately left on the CPU, unplaced: `fit()` calls
    `accelerator.prepare(loader)` itself, which is how batch placement
    happens in the experiment scripts too.
    """

    def _make(
        n_samples: int = 8,
        batch_size: int = 4,
        shuffle: bool = False,
        low: float = -3.0,
        high: float = 3.0,
    ) -> DataLoader:
        mu = torch.rand(n_samples, 1) * (high - low) + low
        return DataLoader(TensorDataset(mu), batch_size=batch_size, shuffle=shuffle)

    return _make


@pytest.fixture
def make_session(tmp_path: Path):
    """Factory for real, filesystem-isolated `sesh.Session` instances.

    `output_root=tmp_path` keeps every write inside pytest's per-test
    temporary directory instead of the real repository, and
    `enable_mlflow=False` avoids an mlflow filesystem-backend exception
    in this environment.
    Both are ordinary constructor parameters, not a mock.
    """

    def _make(name: str = "test-session", enable_mlflow: bool = False) -> Session:
        return Session(name=name, output_root=tmp_path, enable_mlflow=enable_mlflow)

    return _make
