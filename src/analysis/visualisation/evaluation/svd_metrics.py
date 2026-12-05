"""Scalar pass criteria of a full-SVD model's near-zero sector and frame."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import KitaevChainHamiltonian, exact_spectrum

from .spectral import model_dtype
from .svd import SVDSpectrumSweep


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
    spectrum error. See README.md, Design notes: near_zero_criteria.

    Args:
        adapter: The model as a dual-head module mapping ``mu`` of shape
            ``(n_mu, 1)`` to ``(E, psi)``, ``psi`` of shape ``(n_mu, 2N)``.
        model: The full-SVD model behind ``adapter``, mapping ``mu`` to
            ``(U, sigma, V)`` of shapes ``(n_mu, N, N)``, ``(n_mu, N)`` and
            ``(n_mu, N, N)``.
        hamiltonian: The exact Hamiltonian the model was trained against.
        mus: The mu values to score, inside the topological phase,
            shape ``(n_mu,)``.
        device: Device for the forward passes; inputs take ``model``'s dtype.

    Returns:
        ``infidelity_topological`` (mean of ``1 - ||P psi||`` with ``P`` the
        exact two-dimensional near-zero subspace), ``sigma_gap_ratio`` (median
        of ``sigma_1 / sigma_2``) and ``majorana_localisation`` (mean one-end
        weight of ``u_1^2`` and ``v_1^2``, in ``[0.5, 1]``).

    Raises:
        ValueError: If ``mus`` is not a non-empty one-dimensional array.
    """
    mu = np.asarray(mus, dtype=float)
    if mu.ndim != 1 or mu.size == 0:
        raise ValueError(f"mus must be a non-empty 1-D array, got shape {mu.shape}")
    x = torch.tensor(mu[:, None], dtype=model_dtype(model), device=device)
    with torch.no_grad():
        _e, psi_t = adapter(x)
        u_mat, sigma_t, v_mat = model(x)
    psi = psi_t.cpu().numpy()
    psi = psi / np.clip(np.linalg.norm(psi, axis=1), 1e-12, None)[:, None]
    sigma = sigma_t.cpu().numpy()
    half = hamiltonian.n_sites // 2

    spectra, frames = exact_spectrum(hamiltonian, mu, eigenvectors=True)
    infids, ratios, locs = [], [], []
    for i, (w, vecs) in enumerate(zip(spectra, frames, strict=True)):
        near = vecs[:, np.argsort(np.abs(w))[:2]]
        infids.append(1.0 - float(np.linalg.norm(near.T @ psi[i])))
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
        "infidelity_topological": float(np.mean(infids)),
        "sigma_gap_ratio": float(np.median(ratios)),
        "majorana_localisation": float(np.mean(locs)),
    }


if __name__ == "__main__":
    from kitaev import Problem
    from kitaev.analytical import chiral_block_batched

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
