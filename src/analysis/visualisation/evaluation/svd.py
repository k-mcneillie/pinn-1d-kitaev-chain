"""Full-SVD sweeps of a frame ``(U, sigma, V)`` against exact, and their results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import (
    KitaevChainHamiltonian,
    chiral_block,
    chiral_block_det_sign,
    exact_spectrum,
    svd_determinant_sign,
)
from siren_spectrum import SigmaSource, SirenPINNChiralFull

from .spectral import model_dtype


@dataclass
class SVDSpectrumSweep:
    """A full-SVD model's ``2N`` spectrum and ``Z2`` datum against exact values.

    Attributes:
        mu: The mu grid swept over, shape ``(n_mu,)``.
        spectrum_pred: Predicted ``{+-sigma_k}``, sorted, shape ``(n_mu, 2N)``.
        spectrum_exact: Exact BdG eigenvalues, sorted, shape ``(n_mu, 2N)``.
        det_sign_pred: Predicted determinant sign, shape ``(n_mu,)``. For signed
            Rayleigh this includes the signs of the diagonal entries.
        det_sign_exact: ``sign det h(mu)`` of the exact chiral block; an
            exactly singular block counts as ``+1``.
        sigma_min_pred: The smallest predicted singular value at each mu.
        sigma_min_exact: The smallest exact ``|E|`` at each mu.
        transition: The topological transition, ``|mu| = 2t``.
        det_sign_imposed: Whether the readout imposes the analytic orientation.
    """

    mu: npt.NDArray[np.float64]
    spectrum_pred: npt.NDArray[np.float64]
    spectrum_exact: npt.NDArray[np.float64]
    det_sign_pred: npt.NDArray[np.float64]
    det_sign_exact: npt.NDArray[np.float64]
    sigma_min_pred: npt.NDArray[np.float64]
    sigma_min_exact: npt.NDArray[np.float64]
    transition: float
    det_sign_imposed: bool = False


@dataclass
class MajoranaDensitySweep:
    """The left and right end-mode site densities of the smallest triple.

    Each pair is ordered by relative left-edge weight, even when the predicted
    pair fails to localise at opposite ends.

    Attributes:
        mu: The mu values probed, shape ``(n_mu,)``.
        left_pred: Predicted left end-mode density, shape ``(n_mu, n_sites)``.
        right_pred: Predicted right end-mode density, same shape.
        left_exact: Exact left end-mode density, same shape.
        right_exact: Exact right end-mode density, same shape.
    """

    mu: npt.NDArray[np.float64]
    left_pred: npt.NDArray[np.float64]
    right_pred: npt.NDArray[np.float64]
    left_exact: npt.NDArray[np.float64]
    right_exact: npt.NDArray[np.float64]


def _frame(
    model: torch.nn.Module, mu: npt.ArrayLike, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``model(mu)`` for a ``mu`` column in the model's dtype, without grad."""
    x = torch.tensor(
        np.asarray(mu, dtype=float)[:, None], dtype=model_dtype(model), device=device
    )
    with torch.no_grad():
        u_mat, sigma, v_mat = model(x)
    return u_mat, sigma, v_mat


def sweep_svd_spectrum(
    model: SirenPINNChiralFull,
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.ArrayLike,
    *,
    device: torch.device | str = "cpu",
) -> SVDSpectrumSweep:
    """Compare a full-SVD model's spectrum, ``sigma_min`` and ``sign det h`` with exact.

    Args:
        model: A model mapping ``mu`` of shape ``(n_mu, 1)`` to ``(U, sigma,
            V)`` of shapes ``(n_mu, N, N)``, ``(n_mu, N)`` and ``(n_mu, N, N)``.
        hamiltonian: The exact Hamiltonian the model was trained against.
        mu_grid: The mu values, shape ``(n_mu,)``.
        device: Device for the model forward pass.

    Returns:
        The predicted and exact spectra, determinant signs and ``sigma_min``.
    """
    mu = np.asarray(mu_grid, dtype=float)
    u_mat, sigma, v_mat = _frame(model, mu, device)
    spectrum_pred = torch.sort(torch.cat([sigma, -sigma], dim=1), dim=1).values
    signed = model.sigma_source is SigmaSource.SIGNED_RAYLEIGH
    diagonal = sigma if signed else None
    det_sign_pred = svd_determinant_sign(u_mat, v_mat, diagonal)
    spectrum_exact = exact_spectrum(hamiltonian, mu)
    n, t, delta = hamiltonian.n_sites, hamiltonian.hopping, hamiltonian.pairing
    det_sign_exact = chiral_block_det_sign(
        torch.as_tensor(mu, dtype=torch.float64), n, t, delta
    ).numpy()
    return SVDSpectrumSweep(
        mu=mu,
        spectrum_pred=spectrum_pred.cpu().numpy(),
        spectrum_exact=spectrum_exact,
        det_sign_pred=det_sign_pred.cpu().numpy(),
        det_sign_exact=det_sign_exact,
        sigma_min_pred=sigma.abs().min(dim=1).values.cpu().numpy(),
        sigma_min_exact=np.abs(spectrum_exact).min(axis=1),
        transition=hamiltonian.transition,
        det_sign_imposed=not signed,
    )


def _majorana_pair(
    u_col: np.ndarray, v_col: np.ndarray, exact_a: np.ndarray, exact_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the predicted and exact density pairs, each ordered left first.

    Each pair is ranked by left-minus-right weight, ignoring the middle site
    on odd chains. The exact pair is never used to order the prediction.
    """
    pred_a, pred_b = u_col, v_col
    half = exact_a.shape[0] // 2

    def _imbalance(density: np.ndarray) -> float:
        return float(density[:half].sum() - density[-half:].sum())

    if _imbalance(pred_a) < _imbalance(pred_b):
        pred_a, pred_b = pred_b, pred_a
    if _imbalance(exact_a) < _imbalance(exact_b):
        exact_a, exact_b = exact_b, exact_a
    return pred_a, pred_b, exact_a, exact_b


def sweep_majorana_densities(
    model: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    mus: Sequence[float],
    *,
    device: torch.device | str = "cpu",
) -> MajoranaDensitySweep:
    """Read the two end-mode densities ``|u_1|^2``, ``|v_1|^2`` off the smallest triple.

    Each is compared with the smallest singular vectors of the exact chiral
    block.

    Args:
        model: A full-SVD model, as for :func:`sweep_svd_spectrum`.
        hamiltonian: The exact Hamiltonian the model was trained against.
        mus: The mu values to probe, inside the topological phase.
        device: Device for the model forward pass.

    Returns:
        The matched predicted and exact left and right densities.
    """
    mu = np.asarray(mus, dtype=float)
    u_mat, sigma, v_mat = _frame(model, mu, device)
    n, t, delta = hamiltonian.n_sites, hamiltonian.hopping, hamiltonian.pairing
    rows = []
    for i, m in enumerate(mu):
        k = int(torch.argmin(sigma[i].abs()))
        u_ex, s_ex, vt_ex = np.linalg.svd(chiral_block(float(m), n, t, delta))
        j = int(np.argmin(s_ex))
        rows.append(
            _majorana_pair(
                (u_mat[i, :, k] ** 2).cpu().numpy(),
                (v_mat[i, :, k] ** 2).cpu().numpy(),
                u_ex[:, j] ** 2,
                vt_ex[j, :] ** 2,
            )
        )
    left_pred, right_pred, left_exact, right_exact = (
        np.stack(c) for c in zip(*rows, strict=True)
    )
    return MajoranaDensitySweep(
        mu=mu,
        left_pred=left_pred,
        right_pred=right_pred,
        left_exact=left_exact,
        right_exact=right_exact,
    )


def frame_dispersions(
    models: Sequence[torch.nn.Module],
    mu_grid: npt.ArrayLike,
    *,
    device: torch.device | str = "cpu",
    align_signs: bool = True,
) -> tuple[float, float]:
    """Measure how far seeds agree on the gauge-invariant density and on the frame.

    Args:
        models: Two or more full-SVD models, one per seed, as for
            :func:`sweep_svd_spectrum`.
        mu_grid: The mu values, shape ``(n_mu,)``.
        device: Device for the model forward passes.
        align_signs: Fit the simultaneous column signs separately for each seed pair.

    Returns:
        ``(density, frame)``: the mean inter-seed std of each triple's site
        density ``u_k^2 + v_k^2``, and the mean over seed pairs and mu of the
        RMS of the left and right Frobenius distances. Frames are ranked by
        ``|sigma|`` with diagonal signs moved into ``V`` before comparison.
        This measures rank-matched columns, including rotations in degenerate
        subspaces. ``frame`` is ``0.0`` for a single model.
    """
    densities, frames = [], []
    for model in models:
        u_mat, sigma, v_mat = _frame(model, np.asarray(mu_grid), device)
        orientation = torch.where(sigma < 0, -1.0, 1.0).to(v_mat.dtype)
        v_mat = v_mat * orientation.unsqueeze(1)
        order = sigma.abs().argsort(dim=1).unsqueeze(1).expand(-1, u_mat.shape[1], -1)
        u_sorted, v_sorted = (
            torch.gather(u_mat, 2, order),
            torch.gather(v_mat, 2, order),
        )
        densities.append((u_sorted**2 + v_sorted**2).cpu().numpy())
        frames.append(torch.cat((u_sorted, v_sorted), dim=1).cpu().numpy())
    density = float(np.mean(np.std(np.stack(densities), axis=0)))
    pairs = []
    for first, second in combinations(frames, 2):
        if align_signs:
            signs = np.where(
                (first * second).sum(axis=1, keepdims=True) < 0, -1, 1
            ).astype(second.dtype)
            second = second * signs
        pairs.append(float(np.linalg.norm(first - second, axis=(1, 2)).mean()))
    return density, float(np.mean(pairs) / np.sqrt(2.0)) if pairs else 0.0
