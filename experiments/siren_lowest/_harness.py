"""The study's chain, presets, checkpoint helpers and scoring, shared by both scripts.

``four_model_comparison.py`` and ``chiral_n_sweep.py`` train the presets of
``siren_lowest`` with ``trainkit.train``; see ``src/siren_lowest/presets/README.md``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch

from analysis.visualisation import (
    model_dtype,
    near_zero_pair_density,
    predicted_pair_density,
)
from kitaev import EigenpairModel, Problem
from siren_lowest import Chiral, EigenpairPreset, Nambu, SemiSupervised, Structural
from siren_lowest.presets.defaults import MU_GRID
from trainkit import Run

__all__ = [
    "DELTA",
    "MU_GRID",
    "PRESETS",
    "PROBLEM",
    "SUMMARY_COL",
    "TRANSITION",
    "N",
    "T",
    "group_by",
    "load_adapter",
    "save_checkpoint",
    "seed_agg",
    "topo_density_maes",
    "write_csv",
]

# --------------------------------------------------------------------------
# The study's chain and models
# --------------------------------------------------------------------------
#: The study's chain, the presets' default problem.
PROBLEM = Problem()
N = PROBLEM.n_sites
T = PROBLEM.hopping
DELTA = PROBLEM.pairing
TRANSITION = PROBLEM.transition

#: The four models at the study's defaults, keyed by name in the study's order.
PRESETS: dict[str, EigenpairPreset] = {
    preset.name: preset
    for preset in (SemiSupervised(), Nambu(), Structural(), Chiral())
}


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------
def save_checkpoint(run: Run[Any], *path: str) -> Path:
    """Save a run's final weights to ``checkpoints/<path...>/seed_<seed>.pt``.

    Args:
        run: The trained run; its session sets the root directory.
        *path: Path segments under ``checkpoints/``, for example the model name.

    Returns:
        The path of the written state dict.
    """
    checkpoint = run.session.path("checkpoints", *path) / f"seed_{run.seed}.pt"
    torch.save(run.model.state_dict(), checkpoint)
    return checkpoint


def load_adapter(
    preset: EigenpairPreset, checkpoint: Path, *, device: str = "cpu"
) -> EigenpairModel:
    """Rebuild a checkpointed model in its own dtype, as an eigenpair model.

    The model is cast to the dtype of the checkpoint's first tensor before
    loading, since ``load_state_dict`` would otherwise silently downcast a
    float64 checkpoint.

    Args:
        preset: The preset the checkpoint was trained from, at the same problem.
        checkpoint: A state dict written by :func:`save_checkpoint`.
        device: Device for the model and its adapter.

    Returns:
        ``preset.adapt`` of the loaded model, in eval mode, on ``device``.
    """
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    dtype = next(iter(state.values())).dtype
    model = preset.build_model().to(device=device, dtype=dtype)
    model.load_state_dict(state)
    model.eval()
    return preset.adapt(model).to(device)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def topo_density_maes(
    adapter: Any,
    *,
    problem: Problem = PROBLEM,
    device: Any = "cpu",
) -> tuple[float, float]:
    """Return the topological-phase site-density errors, gauge-invariant and raw.

    Both are MAEs over the ``|mu| < 2t`` points of ``MU_GRID`` with each
    state unit-normalised: the projector diagonal onto ``span{psi, Xi psi}``
    against the two smallest-``|E|`` exact eigenvectors, and the raw sector
    densities against one ``eigh`` representative. See
    ``src/siren_lowest/README.md``, Design notes.

    Args:
        adapter: An eigenpair model returning ``(energy, psi)``, ``psi`` of
            shape ``(batch, 2 * n_sites)``.
        problem: The chain the adapter was trained for.
        device: Device of the adapter.

    Returns:
        ``(pair_density_mae, raw_density_mae)``.
    """
    adapter.eval()
    n_sites = problem.n_sites
    hamiltonian = problem.hamiltonian()
    mu = MU_GRID[np.abs(MU_GRID) < problem.transition]
    with torch.no_grad():
        mu_tensor = torch.tensor(mu[:, None], dtype=model_dtype(adapter), device=device)
        psi = adapter(mu_tensor)[1].detach().cpu().numpy()
    psi = psi / np.linalg.norm(psi, axis=1, keepdims=True)

    raw_gap = np.empty((mu.size, n_sites))
    pair_gap = np.empty((mu.size, n_sites))
    for i, m in enumerate(mu):
        w, vecs = np.linalg.eigh(hamiltonian.build(float(m)))
        # projector diagonal (particle sector) vs one eigh representative
        p_exact, _ = near_zero_pair_density(w, vecs, n_sites)
        ref = vecs[:, n_sites] ** 2
        p_pred, _ = predicted_pair_density(psi[i], n_sites)
        pair_gap[i] = np.abs(p_pred - p_exact)
        raw_gap[i] = np.abs(psi[i, :n_sites] ** 2 - ref[:n_sites]) + np.abs(
            psi[i, n_sites:] ** 2 - ref[n_sites:]
        )
    return float(np.mean(pair_gap)), float(np.mean(raw_gap))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
#: Column width for one ``seed_agg`` cell in the printed summaries.
SUMMARY_COL = 40


def group_by(rows: list[dict], *keys: str) -> dict[tuple[Any, ...], list[dict]]:
    """Group metric rows by the values of ``keys``, in first-seen order.

    Args:
        rows: Metric rows, one per run.
        *keys: Row keys to group on.

    Returns:
        A mapping from each tuple of key values to its rows.
    """
    groups: dict[tuple[Any, ...], list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def seed_agg(rows: list[dict], key: str) -> str:
    """Format ``median [q25, q75] max`` of ``key`` over ``rows``.

    Args:
        rows: Metric rows; a row without ``key`` (an older CSV, a budget-sweep
            row) counts as ``nan``.
        key: The metric to aggregate.

    Returns:
        The formatted cell.
    """
    a = np.asarray([r.get(key, float("nan")) for r in rows], dtype=float)
    lo, hi = (float(x) for x in np.percentile(a, [25, 75]))
    return f"{float(np.median(a)):.2e} [{lo:.2e}, {hi:.2e}] {a.max():.2e}"


def write_csv(rows: list[dict], path: Path) -> None:
    """Write ``rows`` as a CSV, creating the parent directory if absent.

    Args:
        rows: Rows sharing the keys of the first, which become the header.
        path: Where to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
