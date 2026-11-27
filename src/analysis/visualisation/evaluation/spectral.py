"""Energy and spectrum sweeps over ``mu``, against exact diagonalisation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import (
    KitaevChainHamiltonian,
    edge_weight,
    exact_reference,
)

from .model import (
    LowSpectrumSweep,
    ModelErrorBand,
    MuReflectionSweep,
    SpectralSweep,
)


def model_dtype(model: torch.nn.Module) -> torch.dtype:
    """Return the model's parameter dtype, or the default if it is parameter-free.

    Args:
        model: The model to inspect.

    Returns:
        The dtype of the first parameter, or ``torch.get_default_dtype()``.
    """
    param = next(model.parameters(), None)
    return param.dtype if param is not None else torch.get_default_dtype()


def sweep_spectrum(
    model: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    *,
    device: torch.device | str = "cpu",
    n_edge_sites: int = 2,
) -> SpectralSweep:
    """Sweep energy, edge weight and eigenvector fidelity over a mu grid.

    See README.md, Design notes: sweep_spectrum.

    Args:
        model: A trained model (or adapter) that returns an
            ``(E_pred, psi_pred)`` tuple, with ``psi_pred`` a
            ``(batch, 2N)`` Nambu-basis vector. Switched to eval mode and
            run under ``torch.no_grad()``.
        hamiltonian: The exact Hamiltonian to diagonalise at each mu.
        mu_grid: 1D array of mu values to evaluate at.
        device: Device for the model forward pass.
        n_edge_sites: Sites counted at each end of the chain for the edge
            weight.

    Returns:
        The populated :class:`SpectralSweep`.
    """
    mu_grid = np.asarray(mu_grid, dtype=float)
    energy_exact, edge_weight_exact, near_zero = exact_reference(
        hamiltonian, mu_grid, n_edge_sites
    )

    model.eval()
    with torch.no_grad():
        mu_tensor = torch.tensor(
            mu_grid[:, None], dtype=model_dtype(model), device=device
        )
        e_pred_t, psi_pred_t = model(mu_tensor)
    energy_pred_signed = e_pred_t.detach().cpu().numpy().reshape(-1)
    psi_pred = psi_pred_t.detach().cpu().numpy()

    psi_norm = np.linalg.norm(psi_pred, axis=1, keepdims=True)
    psi_unit = psi_pred / np.clip(psi_norm, 1e-12, None)

    energy_pred = np.abs(energy_pred_signed)
    abs_error = np.abs(energy_pred - energy_exact)

    edge_weight_pred = edge_weight(psi_unit, n_edge_sites)

    projection = np.einsum("gij,gi->gj", near_zero, psi_unit)
    subspace_fidelity = np.linalg.norm(projection, axis=1)

    return SpectralSweep(
        mu=mu_grid,
        energy_exact=energy_exact,
        energy_pred_signed=energy_pred_signed,
        energy_pred=energy_pred,
        abs_error=abs_error,
        edge_weight_exact=edge_weight_exact,
        edge_weight_pred=edge_weight_pred,
        subspace_fidelity=subspace_fidelity,
        transition=2.0 * hamiltonian.hopping,
        n_edge_sites=n_edge_sites,
    )


def sweep_low_spectrum(
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    *,
    n_levels: int = 3,
) -> LowSpectrumSweep:
    """Exact-diagonalise over ``mu_grid`` and keep the smallest ``sigma_k``.

    Purely analytical, no model involved. The ``+-`` pairing of the BdG
    spectrum means the raw ``|E_k|`` are duplicated, so this returns the
    distinct non-negative half.

    Args:
        hamiltonian: The exact Hamiltonian to diagonalise at each mu.
        mu_grid: 1D array of mu values.
        n_levels: How many of the smallest distinct levels to keep.

    Returns:
        The populated :class:`LowSpectrumSweep`.
    """
    mu_grid = np.asarray(mu_grid, dtype=float)
    split = hamiltonian.n_sites
    levels = np.zeros((mu_grid.size, n_levels))
    for i, mu in enumerate(mu_grid):
        eigenvalues = np.linalg.eigvalsh(hamiltonian.build(float(mu)))
        levels[i] = eigenvalues[split : split + n_levels]
    return LowSpectrumSweep(
        mu=mu_grid, levels=levels, transition=2.0 * hamiltonian.hopping
    )


def build_model_error_band(
    label: str,
    sweeps: Sequence[SpectralSweep],
) -> ModelErrorBand:
    """Reduce one model's per-seed :class:`SpectralSweep` set to a band.

    Args:
        label: Short model name.
        sweeps: One :class:`SpectralSweep` per seed, all on the same mu
            grid. Must be non-empty.

    Returns:
        The populated :class:`ModelErrorBand`.

    Raises:
        ValueError: If ``sweeps`` is empty.
    """
    if not sweeps:
        raise ValueError("need at least one SpectralSweep to build a band")
    mu = sweeps[0].mu
    stack = np.stack([s.abs_error for s in sweeps])  # (n_seeds, n_mu)
    topological = np.abs(mu) < sweeps[0].transition
    lo, hi = np.percentile(stack, [25, 75], axis=0)
    return ModelErrorBand(
        label=label,
        mu=mu,
        abs_error_median=np.median(stack, axis=0),
        abs_error_lo=lo,
        abs_error_hi=hi,
        mae_trivial=[float(s.abs_error[~topological].mean()) for s in sweeps],
        mae_topological=[float(s.abs_error[topological].mean()) for s in sweeps],
        transition=sweeps[0].transition,
        n_seeds=len(sweeps),
    )


def fsm_convergence_floor(
    hamiltonian: KitaevChainHamiltonian,
    mu_samples: npt.NDArray[np.float64],
    *,
    factor: float = 1.0,
    components: int = 1,
    weights: npt.NDArray[np.float64] | None = None,
) -> float:
    """Return the value the logged folded-spectrum loss term approaches.

    The floor is ``factor * <E_1(mu)^2> / components``, averaged over the
    training ``mu`` distribution. See README.md, Design notes:
    fsm_convergence_floor.

    Args:
        hamiltonian: The exact Hamiltonian.
        mu_samples: Points of the training ``mu`` distribution, shape
            ``(n,)``.
        factor: Number of residual terms the loss sums (``2`` for the
            chiral loss, ``1`` for the Nambu folded-spectrum losses).
        components: Entries each residual vector is averaged over (``2N``
            in the Nambu basis, ``N`` in the chiral basis).
        weights: Non-negative weight of each point, shape ``(n,)``; equal
            weights when omitted.

    Returns:
        ``factor * average(E_1(mu)^2, weights) / components``.

    Raises:
        ValueError: If ``components`` is not positive.
    """
    if components < 1:
        raise ValueError(f"components must be positive; got {components}.")
    split_index = hamiltonian.n_sites
    e1 = np.array(
        [
            np.linalg.eigvalsh(hamiltonian.build(float(mu)))[split_index]
            for mu in np.asarray(mu_samples, dtype=float)
        ]
    )
    return float(factor * np.average(e1**2, weights=weights) / components)


def sweep_mu_reflection(
    model: torch.nn.Module,
    *,
    device: torch.device | str = "cpu",
    mu_max: float = 4.0,
    n_points: int = 300,
) -> MuReflectionSweep:
    """Compare the model's ``|E(+mu)|`` and ``|E(-mu)|`` over ``[0, mu_max]``.

    Args:
        model: A trained model (or adapter) returning ``(E_pred,
            psi_pred)``.
        device: Device for the model forward pass.
        mu_max: Upper end of the non-negative mu range probed.
        n_points: Number of points in ``[0, mu_max]``.

    Returns:
        The populated :class:`MuReflectionSweep`.
    """
    mu_half = np.linspace(0.0, mu_max, n_points)
    model.eval()
    with torch.no_grad():
        pos = torch.tensor(mu_half[:, None], dtype=model_dtype(model), device=device)
        energy_pos = np.abs(model(pos)[0].detach().cpu().numpy().reshape(-1))
        energy_neg = np.abs(model(-pos)[0].detach().cpu().numpy().reshape(-1))
    return MuReflectionSweep(
        mu_half=mu_half,
        energy_pos=energy_pos,
        energy_neg=energy_neg,
        max_abs_diff=float(np.abs(energy_pos - energy_neg).max()),
    )
