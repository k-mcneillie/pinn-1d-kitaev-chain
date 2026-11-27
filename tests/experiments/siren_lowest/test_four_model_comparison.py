"""Tests for the four-model comparison script's presets and scoring helpers."""

from __future__ import annotations

from pathlib import Path

import _harness
import four_model_comparison as fmc
import numpy as np
import pytest
import torch


class _ExactAdapter(torch.nn.Module):
    """Returns the exact lowest non-negative eigenpair at the study's N."""

    def __init__(self) -> None:
        super().__init__()
        self.register_parameter("_dummy", torch.nn.Parameter(torch.zeros(1)))
        self._hamiltonian = fmc.PROBLEM.hamiltonian()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energies, states = [], []
        for mu in x.reshape(-1).tolist():
            eigenvalues, eigenvectors = np.linalg.eigh(self._hamiltonian.build(mu))
            energies.append(eigenvalues[fmc.N])
            states.append(eigenvectors[:, fmc.N])
        energy = torch.tensor(energies, dtype=x.dtype, device=x.device)
        psi = torch.tensor(np.array(states), dtype=x.dtype, device=x.device)
        return energy, psi


def _row(model: str, e_mae: float, infidelity: float, **extra: object) -> dict:
    row = {
        "model": model,
        "e_mae_full": e_mae,
        "e_mae_topological": e_mae,
        "subspace_infidelity_max": infidelity,
        "subspace_infidelity_mean": infidelity,
        "pair_density_mae_topo": 1e-3,
        "raw_density_mae_topo": 2e-3,
        "completed": True,
        "converged": True,
        "infidelity_tail_decades": 0.1,
        "var_tail_decades": 0.1,
    }
    row.update(extra)
    return row


def test_model_order_lists_every_preset_once() -> None:
    assert list(fmc.MODEL_ORDER) == list(fmc.PRESETS)
    assert all(fmc.PRESETS[name].name == name for name in fmc.MODEL_ORDER)


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_every_model_is_scored_at_the_final_epoch(name: str) -> None:
    # The fixed-budget protocol: no early stopping, no best-validation
    # rollback, for every preset alike (semi_supervised included).
    trainer = fmc.PRESETS[name].trainer
    assert trainer.restore_best is False
    assert trainer.patience is None


def test_each_model_trains_at_its_own_budget_and_smoke_at_the_shared_one() -> None:
    full = fmc.study_presets(smoke=False)
    smoke = fmc.study_presets(smoke=True)

    assert {n: p.two_phase.adam_epochs for n, p in full.items()} == {
        "semi_supervised": 4000,
        "nambu_baseline": 9000,
        "structural_nambu": 9000,
        "chiral": 12000,
    }
    assert all(p.two_phase == fmc.base_schedule(smoke=True) for p in smoke.values())
    assert fmc.base_schedule(smoke=False).adam_epochs == 9000


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_preset_builds_a_model_whose_adapter_returns_e_and_psi(name: str) -> None:
    preset = fmc.PRESETS[name]
    torch.manual_seed(0)
    adapter = preset.adapt(preset.build_model())

    energy, psi = adapter(torch.linspace(-4.0, 4.0, 5)[:, None])

    assert energy.reshape(-1).shape == (5,)
    assert psi.shape == (5, 2 * fmc.N)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5), atol=1e-5)


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_preset_loss_gives_a_finite_scalar_on_its_model(name: str) -> None:
    preset = fmc.PRESETS[name].smoke()
    torch.manual_seed(0)
    model = preset.build_model()
    loss_fn = preset.build_loss(preset.two_phase)
    total, metrics = loss_fn(model, (torch.rand(8, 1) * 4.0,), 0)

    assert total.shape == ()
    assert torch.isfinite(total)
    assert set(preset.figures.component_keys) <= set(metrics)
    assert preset.residual_key in metrics


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_load_adapter_restores_the_weights_in_the_checkpoint_dtype(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    preset = fmc.PRESETS["chiral"]
    torch.manual_seed(0)
    model = preset.build_model().to(dtype)
    checkpoint = tmp_path / "seed_0.pt"
    torch.save(model.state_dict(), checkpoint)

    adapter = _harness.load_adapter(preset, checkpoint)
    mu = torch.linspace(-4.0, 4.0, 5, dtype=dtype)[:, None]

    assert next(adapter.parameters()).dtype == dtype
    assert not any(m.training for m in adapter.children())
    assert torch.equal(adapter(mu)[1], preset.adapt(model)(mu)[1])


def test_tail_decades_is_zero_for_short_flat_or_non_positive_series() -> None:
    assert fmc._tail_decades([1.0] * 7) == 0.0
    assert fmc._tail_decades([1.0] * 100) == pytest.approx(0.0)
    assert fmc._tail_decades([0.0] * 100) == 0.0


def test_tail_decades_measures_descent_over_the_final_quarter() -> None:
    # Four decades over 100 points: the tail's two averaging windows are
    # centred 19 points apart, i.e. 0.76 decades.
    falling = [10.0 ** (-k / 25) for k in range(100)]

    assert fmc._tail_decades(falling) == pytest.approx(0.76, abs=0.02)
    assert fmc._tail_decades(falling[::-1]) == pytest.approx(-0.76, abs=0.02)


def test_topo_density_maes_vanish_for_the_exact_eigenvector() -> None:
    pair_mae, raw_mae = _harness.topo_density_maes(_ExactAdapter(), device="cpu")

    assert pair_mae < 1e-6
    assert raw_mae < 1e-6


def test_state_dict_sha256_tracks_the_weights() -> None:
    torch.manual_seed(0)
    model = fmc.PRESETS["chiral"].build_model()
    digest = fmc._state_dict_sha256(model)

    assert fmc._state_dict_sha256(model) == digest
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    assert fmc._state_dict_sha256(model) != digest


def test_summarise_reports_seed_spread_and_pass_rate() -> None:
    rows = [
        _row("chiral", 1e-6, 1e-4),
        _row("chiral", 2e-6, 1e-4),
        _row("chiral", 1e-3, 1e-4),  # fails the energy bar
        _row("structural_nambu", 1e-5, 0.5),  # fails the infidelity bar
    ]

    table = fmc.summarise(rows)

    assert "median [q25, q75] max" in table
    chiral_line = next(
        line for line in table.splitlines() if line.startswith("chiral") and "/" in line
    )
    assert chiral_line.split()[1:4] == ["3/3", "3/3", "2/3"]
    nambu_line = next(
        line
        for line in table.splitlines()
        if line.startswith("structural_nambu") and "/" in line
    )
    assert nambu_line.split()[3] == "0/1"


def test_summarise_budget_sweep_has_one_line_per_model_and_budget() -> None:
    rows = [
        _row("chiral", 1e-6, 1e-4, adam_epochs=1000),
        _row("chiral", 1e-6, 1e-4, adam_epochs=2000, converged=False),
        _row("chiral", 1e-6, 1e-4, adam_epochs=2000),
    ]

    lines = fmc.summarise_budget_sweep(rows).splitlines()

    assert len(lines) == 3
    assert lines[1].split()[:2] == ["chiral", "1000"]
    assert lines[2].split()[:2] == ["chiral", "2000"]
    assert lines[2].endswith("1/2")
