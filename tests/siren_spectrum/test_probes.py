"""Tests for the SpectrumEvaluationProbe full-spectrum callback."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from kitaev import MU_GRID, Problem
from siren_spectrum import (
    ChiralFullToBdGAdapter,
    SirenPINNChiralFull,
    SpectrumEvaluationProbe,
)
from trainkit import TrainingHistory

N_SITES = 8
HOPPING = 1.0
PAIRING = 0.5
PROBLEM = Problem(N_SITES, HOPPING, PAIRING)


class _RecordingSession:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str) -> None:
        self.messages.append(message)


SPECTRUM_PROBE_KEYS = {
    "probe_spectrum_epoch",
    "probe_spectrum_mae",
    "probe_spectrum_mae_nearzero",
    "probe_spectrum_mae_bulk",
    "probe_spectrum_max_abs",
}


def _exact_spectrum(model: torch.nn.Module, mu_tensor: torch.Tensor) -> torch.Tensor:
    """Ignores the model; returns the exact sorted 2N spectrum per mu."""
    del model
    ham = PROBLEM.hamiltonian()
    rows = [
        np.sort(np.linalg.eigvalsh(ham.build(float(mu))))
        for mu in mu_tensor.reshape(-1).tolist()
    ]
    return torch.tensor(np.array(rows), dtype=mu_tensor.dtype)


def _exact_spectrum_but_inner_pair_wrong(
    model: torch.nn.Module, mu_tensor: torch.Tensor
) -> torch.Tensor:
    # Nudge only the innermost +-lambda_1 pair, by a margin small enough
    # that the sorted order is unchanged (kept below the bulk gap ~ t).
    spectrum = _exact_spectrum(model, mu_tensor)
    spectrum[:, N_SITES - 1] -= 0.01
    spectrum[:, N_SITES] += 0.01
    return spectrum


def _spectrum_probe(**overrides) -> SpectrumEvaluationProbe:
    kwargs = {
        "spectrum": _exact_spectrum,
        "problem": PROBLEM,
        # Topological phase only: the innermost pair is well below the bulk
        # gap, so a small nudge cannot reorder the sorted spectrum.
        "mu_grid": np.linspace(0.1, 1.9, 30),
        "every": 3,
    }
    kwargs.update(overrides)
    return SpectrumEvaluationProbe(**kwargs)


def _dummy_model() -> torch.nn.Module:
    return SirenPINNChiralFull(PROBLEM, hidden_features=8, hidden_layers=1)


def test_spectrum_probe_default_grid_is_the_study_grid() -> None:
    probe = SpectrumEvaluationProbe(_exact_spectrum, PROBLEM, every=1)
    np.testing.assert_array_equal(probe.mu_grid, MU_GRID)


def test_spectrum_probe_caches_the_exact_2n_spectrum() -> None:
    grid = np.linspace(0.1, 4.0, 20)
    probe = _spectrum_probe(mu_grid=grid)
    ham = PROBLEM.hamiltonian()

    assert probe._spectrum_exact.shape == (20, 2 * N_SITES)
    expected = np.sort(np.linalg.eigvalsh(ham.build(float(grid[7]))))
    assert np.allclose(probe._spectrum_exact[7], expected)


def test_spectrum_probe_fires_on_first_epoch_then_every_interval() -> None:
    probe = _spectrum_probe(every=3)
    model = _dummy_model()
    history = TrainingHistory()

    for epoch in range(1, 8):
        probe.on_epoch_end(epoch, model, history)

    assert history["probe_spectrum_epoch"] == [1.0, 3.0, 6.0]


def test_spectrum_probe_records_every_key_and_is_zero_for_exact_spectrum() -> None:
    probe = _spectrum_probe(every=1)
    model = _dummy_model()
    history = TrainingHistory()

    probe.on_epoch_end(1, model, history)

    for key in SPECTRUM_PROBE_KEYS:
        assert key in history
    # float32 mu rounding in the probe forward leaves a ~1e-7 floor.
    assert history["probe_spectrum_mae"][-1] == pytest.approx(0.0, abs=1e-6)
    assert history["probe_spectrum_mae_bulk"][-1] == pytest.approx(0.0, abs=1e-6)
    assert history["probe_spectrum_mae_nearzero"][-1] == pytest.approx(0.0, abs=1e-6)
    assert history["probe_spectrum_max_abs"][-1] == pytest.approx(0.0, abs=1e-6)


def test_spectrum_probe_evaluates_in_the_models_dtype() -> None:
    """float64 model -> float64 grid -> match tighter than the fp32 rounding floor."""
    probe = _spectrum_probe(every=1)
    model = _dummy_model().double()
    history = TrainingHistory()

    probe.on_epoch_end(1, model, history)

    assert history["probe_spectrum_mae"][-1] == pytest.approx(0.0, abs=1e-11)


def test_spectrum_probe_isolates_the_near_zero_pair_error() -> None:
    probe = _spectrum_probe(every=1, spectrum=_exact_spectrum_but_inner_pair_wrong)
    model = _dummy_model()
    history = TrainingHistory()

    probe.on_epoch_end(1, model, history)

    # Only the innermost +-lambda_1 pair is off, by 0.01 each.
    assert history["probe_spectrum_mae_bulk"][-1] == pytest.approx(0.0, abs=1e-6)
    assert history["probe_spectrum_mae_nearzero"][-1] == pytest.approx(0.01, abs=1e-6)
    assert history["probe_spectrum_max_abs"][-1] == pytest.approx(0.01, abs=1e-6)


def test_spectrum_probe_scores_the_full_svd_model_through_its_adapter() -> None:
    def spectrum(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return ChiralFullToBdGAdapter(model, PROBLEM).full_spectrum(x)

    probe = _spectrum_probe(every=1, spectrum=spectrum)
    model = _dummy_model()
    history = TrainingHistory()

    probe.on_epoch_end(1, model, history)

    for key in SPECTRUM_PROBE_KEYS:
        assert math.isfinite(history[key][-1])


def test_spectrum_probe_writes_to_session_and_restores_training_flag() -> None:
    session = _RecordingSession()
    probe = _spectrum_probe(every=1, session=session)
    model = _dummy_model()

    model.train()
    probe.on_epoch_end(1, model, history=TrainingHistory())
    assert model.training is True
    assert len(session.messages) == 1
    assert "spectrum probe" in session.messages[0]

    model.eval()
    probe.on_epoch_end(2, model, history=TrainingHistory())
    assert model.training is False


def test_the_recorded_epoch_is_the_trainers_not_a_call_count() -> None:
    probe = _spectrum_probe(every=4)
    history = TrainingHistory()

    probe.on_epoch_end(4, _dummy_model(), history)

    assert history["probe_spectrum_epoch"] == [4.0]


if __name__ == "__main__":
    pytest.main()
