"""Scalar scores of a model's lowest pair, near-zero sector and frame."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from kitaev import Problem
from kitaev.analytical import (
    KitaevChainHamiltonian,
    exact_reference,
    subspace_fidelity,
)

from .model import SpectralSweep
from .spectral import (
    model_dtype,
    predict_eigenpair,
    sweep_mu_reflection,
    sweep_spectrum,
)
from .svd import SVDSpectrumSweep

#: Points of the ``mu`` reflection sweep over ``[0, 4 t]``.
REFLECTION_POINTS = 200


def lowest_pair_metrics(
    adapter: torch.nn.Module,
    problem: Problem,
    mu_grid: npt.NDArray[np.float64],
    *,
    device: torch.device | str = "cpu",
    sweep: SpectralSweep | None = None,
) -> dict[str, float]:
    """Score a model's lowest eigenpair against ``eigh`` on ``mu_grid``.

    The one scorer of the lowest-pair columns of every results CSV. The energy
    is ``|E|`` and the eigenvector is unit-normalised in float64, as in
    :func:`~analysis.visualisation.sweep_spectrum`; the phase split is on
    ``|mu|`` against the transition.

    Args:
        adapter: An eigenpair model returning ``(energy, psi)``, ``psi`` of
            shape ``(batch, 2 * n_sites)``.
        problem: The chain the model was trained for.
        mu_grid: The evaluation grid, shape ``(n_mu,)``.
        device: Device of the adapter.
        sweep: The model's ``sweep_spectrum`` on ``mu_grid``, if the caller has
            it; computed otherwise.

    Returns:
        The keys ``e_mae_full``, ``e_mae_topological``, ``e_mae_trivial``,
        ``subspace_infidelity_mean``, ``subspace_infidelity_max``,
        ``edge_mae``, ``psi_norm`` (the mean norm of the raw output) and
        ``reflection_residual`` (the largest ``| |E(mu)| - |E(-mu)| |`` over
        ``[0, 4 t]``). The energy MAE of a phase with no grid point is NaN.
    """
    hamiltonian = problem.hamiltonian()
    if sweep is None:
        sweep = sweep_spectrum(adapter, hamiltonian, mu_grid, device=device)
    topological = np.abs(sweep.mu) < problem.transition
    infidelity = 1.0 - sweep.subspace_fidelity

    def _mae(mask: npt.NDArray[np.bool_]) -> float:
        return float(sweep.abs_error[mask].mean()) if mask.any() else float("nan")

    with torch.no_grad():
        mu = torch.tensor(sweep.mu[:, None], dtype=model_dtype(adapter), device=device)
        psi_norm = torch.linalg.vector_norm(adapter(mu)[1], dim=1).mean().item()
    reflection = sweep_mu_reflection(
        adapter, hamiltonian, device=device, n_points=REFLECTION_POINTS
    )
    return {
        "e_mae_full": float(sweep.abs_error.mean()),
        "e_mae_topological": _mae(topological),
        "e_mae_trivial": _mae(~topological),
        "subspace_infidelity_mean": float(infidelity.mean()),
        "subspace_infidelity_max": float(infidelity.max()),
        "edge_mae": float(
            np.abs(sweep.edge_weight_pred - sweep.edge_weight_exact).mean()
        ),
        "psi_norm": psi_norm,
        "reflection_residual": reflection.max_abs_diff,
    }


def det_sign_agreement(sweep: SVDSpectrumSweep) -> float:
    """Return the fraction of the grid on which the frame's ``sign det h`` is exact.

    Args:
        sweep: A full-SVD sweep from :func:`sweep_svd_spectrum`.

    Returns:
        The fraction in ``[0, 1]`` of mu points where ``det_sign_pred`` equals
        ``det_sign_exact``.
    """
    return float(np.mean(sweep.det_sign_pred == sweep.det_sign_exact))


def near_zero_criteria(
    adapter: torch.nn.Module,
    model: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    mus: npt.ArrayLike,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Score the near-zero subspace, the ``sigma`` gap and the Majorana localisation.

    Gauge-robust criteria for the topological phase, reported beside the raw
    spectrum error.

    Args:
        adapter: The model as a dual-head module mapping ``mu`` of shape
            ``(n_mu, 1)`` to ``(E, psi)``, ``psi`` of shape ``(n_mu, 2N)``.
        model: The full-SVD model behind ``adapter``, mapping ``mu`` to
            ``(U, sigma, V)`` of shapes ``(n_mu, N, N)``, ``(n_mu, N)`` and
            ``(n_mu, N, N)``.
        hamiltonian: The exact Hamiltonian the model was trained against.
        mus: The mu values to score, inside the topological phase,
            shape ``(n_mu,)``.
        device: Device for the forward passes; each model is fed its own dtype.

    Returns:
        ``infidelity_topological`` (mean of ``1 - ||P psi||`` with ``P`` the
        exact two-dimensional near-zero subspace, in ``[0, 1]``),
        ``sigma_gap_ratio`` (median of ``sigma_1 / sigma_2``) and
        ``majorana_localisation`` (mean one-end weight of ``u_1^2`` and
        ``v_1^2``, in ``[0.5, 1]``).

    Raises:
        ValueError: If ``mus`` is not a non-empty one-dimensional array.
    """
    mu = np.asarray(mus, dtype=float)
    if mu.ndim != 1 or mu.size == 0:
        raise ValueError(f"mus must be a non-empty 1-D array, got shape {mu.shape}")
    x = torch.tensor(mu[:, None], dtype=model_dtype(model), device=device)
    psi = predict_eigenpair(adapter, mu, device=device)[1]
    with torch.no_grad():
        u_mat, sigma_t, v_mat = model(x)
    sigma = sigma_t.abs().cpu().numpy()
    half = hamiltonian.n_sites // 2

    near_zero = exact_reference(hamiltonian, mu).near_zero
    infidelity = 1.0 - subspace_fidelity(near_zero, psi)
    ratios, locs = [], []
    for i in range(mu.size):
        ordered = np.sort(sigma[i])
        ratios.append(ordered[0] / max(ordered[1], 1e-30))
        k = int(sigma[i].argmin())
        u_sq = (u_mat[i, :, k].cpu().numpy()) ** 2
        v_sq = (v_mat[i, :, k].cpu().numpy()) ** 2
        locs.append(
            0.5 * max(u_sq[:half].sum(), u_sq[half:].sum())
            + 0.5 * max(v_sq[:half].sum(), v_sq[half:].sum())
        )
    return {
        "infidelity_topological": float(np.mean(infidelity)),
        "sigma_gap_ratio": float(np.median(ratios)),
        "majorana_localisation": float(np.mean(locs)),
    }


if __name__ == "__main__":
    from kitaev import Problem
    from kitaev.analytical import chiral_block_batched, exact_spectrum

    problem = Problem(n_sites=8)
    ham = problem.hamiltonian()

    class _Frame(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            u, s, vt = torch.linalg.svd(chiral_block_batched(x, 8, 1.0, 0.5))
            return u, s, vt.transpose(1, 2)

    class _Exact(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            w, v = exact_spectrum(ham, x.ravel(), eigenvectors=True)
            psi = [v[i][:, np.argsort(np.abs(w[i]))[0]] for i in range(len(w))]
            return x.ravel(), torch.tensor(np.array(psi), dtype=x.dtype)

    scores = near_zero_criteria(_Exact(), _Frame(), ham, [0.3, 0.9, 1.5])
    print(scores)
    assert scores["infidelity_topological"] < 1e-6
    assert scores["sigma_gap_ratio"] < 1e-2 and scores["majorana_localisation"] > 0.9
