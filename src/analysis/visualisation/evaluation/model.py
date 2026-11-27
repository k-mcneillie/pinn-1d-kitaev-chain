"""The result dataclasses the sweeps return and the figures consume."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kitaev.analytical import (
    edge_sites,
)


@dataclass
class WavefunctionSweep:
    """Exact-vs-model particle/hole probability density profiles at chosen mu values.

    Attributes:
        probe_mus: The mu values probed.
        sites: Physical site indices, shape ``(n_sites,)``.
        particle_exact: Reference particle-sector density, shape
            ``(len(probe_mus), n_sites)``. Trivial phase (``|mu| >= 2t``):
            ``|psi_n|^2`` of the single lowest non-negative ``eigh``
            eigenvector. Topological phase (``|mu| < 2t``): the
            gauge-invariant pair density ``rho/2``, since a single
            eigenvector of the near-degenerate ``+-lambda_1`` pair is an
            arbitrary member of the doublet.
        hole_exact: Reference hole-sector density, same convention.
        particle_pred: Model particle-sector density, same convention (the
            projector diagonal of ``span{psi, Xi psi}`` halved, in the
            topological phase).
        hole_pred: Model hole-sector density, same convention.
        manifold_density: Optional gauge-invariant near-zero manifold
            density ``rho(n) = |psi_+(n)|^2 + |psi_-(n)|^2`` (un-halved)
            split into ``[particle, hole]`` halves, shape
            ``(len(probe_mus), 2, n_sites)``. Rows for trivial-phase mu
            values (where the ``+-lambda_1`` pair is not degenerate) are
            ``np.nan``. ``None`` when the sweep did not compute it (see
            :func:`sweep_wavefunction_grid`).
        branch: Optional per-mu record of whether the raw model eigenvector
            was kept (``"keep"``) or particle/hole-swapped (``"Xi-flip"``)
            to align its branch with the reference, one entry per probe mu.
            ``None`` when no branch alignment was applied.
    """

    probe_mus: Sequence[float]
    sites: npt.NDArray[np.int64]
    particle_exact: npt.NDArray[np.float64]
    hole_exact: npt.NDArray[np.float64]
    particle_pred: npt.NDArray[np.float64]
    hole_pred: npt.NDArray[np.float64]
    manifold_density: npt.NDArray[np.float64] | None = None
    branch: list[str] | None = None


@dataclass
class SpectralSweep:
    """Exact-vs-model spectrum, edge weight and eigenvector fidelity over a mu grid.

    The data behind the project's standard "energy sweep" and "eigenvector
    agreement" figures: one exact-diagonalisation pass and one batched
    model forward over the same grid.

    Attributes:
        mu: The mu grid swept over, shape ``(n_points,)``.
        energy_exact: Exact lowest non-negative eigenvalue at each mu.
        energy_pred_signed: Model energy at each mu, sign as returned by the
            adapter (a model without a resolved ``+-E`` branch may return
            either sign).
        energy_pred: ``|energy_pred_signed|`` -- ``E`` and ``-E`` are the
            same physical state, so this is what the error is measured on.
        abs_error: ``|energy_pred - energy_exact|`` at each mu.
        edge_weight_exact: Exact combined (particle + hole) weight on the
            outermost ``n_edge_sites`` sites of each end.
        edge_weight_pred: Model combined edge weight, from the unit-norm
            predicted eigenvector.
        subspace_fidelity: ``||P psi_pred||`` at each mu, where ``P``
            projects onto the span of the two exact eigenvectors of
            smallest ``|E|`` -- the eigenvector-accuracy measure that stays
            well defined where the ``+-lambda_1`` pair is degenerate.
        transition: The topological transition, ``2 * hopping``.
        n_edge_sites: Sites counted at each end for the edge weight.
    """

    mu: npt.NDArray[np.float64]
    energy_exact: npt.NDArray[np.float64]
    energy_pred_signed: npt.NDArray[np.float64]
    energy_pred: npt.NDArray[np.float64]
    abs_error: npt.NDArray[np.float64]
    edge_weight_exact: npt.NDArray[np.float64]
    edge_weight_pred: npt.NDArray[np.float64]
    subspace_fidelity: npt.NDArray[np.float64]
    transition: float
    n_edge_sites: int


@dataclass
class LowSpectrumSweep:
    """The lowest few distinct exact levels ``sigma_k(mu)`` across a mu grid.

    See README.md, Design notes: LowSpectrumSweep.

    Attributes:
        mu: The mu grid swept over, shape ``(n_points,)``.
        levels: The ``n_levels`` smallest ``sigma_k`` at each mu,
            ascending, shape ``(n_points, n_levels)``.
        transition: The topological transition, ``2 * hopping``.
    """

    mu: npt.NDArray[np.float64]
    levels: npt.NDArray[np.float64]
    transition: float


@dataclass
class ModelErrorBand:
    """One model's ``|E_pred - E_exact|(mu)`` reduced over its seeds.

    See README.md, Design notes: ModelErrorBand.

    Attributes:
        label: Short model name for legends and bar ticks.
        mu: The shared mu grid, shape ``(n_points,)``.
        abs_error_median: Median over seeds of ``|E_pred - E_exact|`` at
            each mu.
        abs_error_lo: 25th percentile over seeds at each mu.
        abs_error_hi: 75th percentile over seeds at each mu.
        mae_trivial: Per-seed mean absolute energy error over ``|mu| >=
            2t``.
        mae_topological: Per-seed mean absolute energy error over ``|mu| <
            2t``.
        transition: The topological transition, ``2 * hopping``.
        n_seeds: Number of seeds the band was built from.
    """

    label: str
    mu: npt.NDArray[np.float64]
    abs_error_median: npt.NDArray[np.float64]
    abs_error_lo: npt.NDArray[np.float64]
    abs_error_hi: npt.NDArray[np.float64]
    mae_trivial: list[float]
    mae_topological: list[float]
    transition: float
    n_seeds: int


@dataclass
class MuReflectionSweep:
    """Model spectrum at ``+mu`` vs ``-mu``, to show evenness in ``mu``.

    Attributes:
        mu_half: The non-negative mu values probed, shape ``(n_points,)``.
        energy_pos: ``|E_pred(+mu)|`` at each ``mu_half`` value.
        energy_neg: ``|E_pred(-mu)|`` at each ``mu_half`` value.
        max_abs_diff: ``max |energy_pos - energy_neg|`` -- zero when
            evenness in ``mu`` is structural, small but non-zero when it is
            only learned.
    """

    mu_half: npt.NDArray[np.float64]
    energy_pos: npt.NDArray[np.float64]
    energy_neg: npt.NDArray[np.float64]
    max_abs_diff: float


@dataclass
class SeedDensitySweep:
    """Per-seed site densities of one model over a dense ``mu`` grid, two ways.

    See README.md, Design notes: SeedDensitySweep.

    Attributes:
        mu: The chemical-potential grid, shape ``(n_mu,)``.
        sites: Physical site indices, shape ``(n_sites,)``.
        transition: The topological transition, ``2 * hopping``.
        model_label: Name of the model these seeds belong to.
        n_seeds: Number of seeds stacked.
        raw_particle: Raw particle-sector density per seed, shape
            ``(n_seeds, n_mu, n_sites)``.
        raw_hole: Raw hole-sector counterpart, same shape.
        raw_particle_exact: Reference raw particle density, shape
            ``(n_mu, n_sites)`` -- the single lowest non-negative ``eigh``
            eigenvector's density (an arbitrary member of the pair inside
            the topological phase; shown only to make the gauge spread
            legible, not as a target there).
        raw_hole_exact: Hole counterpart, same shape.
        pair_particle: Gauge-invariant ``rho^p_n / 2`` per seed, shape
            ``(n_seeds, n_mu, n_sites)``.
        pair_hole: Hole counterpart, same shape.
        pair_particle_exact: Exact ``rho^p_n / 2``
            (:func:`near_zero_pair_density`), shape ``(n_mu, n_sites)``,
            well defined at every ``mu``.
        pair_hole_exact: Hole counterpart, same shape.
    """

    mu: npt.NDArray[np.float64]
    sites: npt.NDArray[np.int64]
    transition: float
    model_label: str
    n_seeds: int
    raw_particle: npt.NDArray[np.float64]
    raw_hole: npt.NDArray[np.float64]
    raw_particle_exact: npt.NDArray[np.float64]
    raw_hole_exact: npt.NDArray[np.float64]
    pair_particle: npt.NDArray[np.float64]
    pair_hole: npt.NDArray[np.float64]
    pair_particle_exact: npt.NDArray[np.float64]
    pair_hole_exact: npt.NDArray[np.float64]

    def raw_density_std(self) -> npt.NDArray[np.float64]:
        """Return the inter-seed std of the raw total site density.

        Returns:
            An array of shape ``(n_mu, n_sites)``.
        """
        return (self.raw_particle + self.raw_hole).std(axis=0)

    def pair_density_std(self) -> npt.NDArray[np.float64]:
        """Return the inter-seed std of the gauge-invariant site density.

        Returns:
            An array of shape ``(n_mu, n_sites)``.
        """
        return (self.pair_particle + self.pair_hole).std(axis=0)

    def edge_weight(
        self, which: str, *, n_edge_sites: int = 2, end: str = "both"
    ) -> npt.NDArray[np.float64]:
        """Return the per-seed edge weight against ``mu``.

        See README.md, Design notes: SeedDensitySweep.edge_weight.

        Args:
            which: ``"raw"`` for the raw densities, ``"pair"`` for the
                gauge-invariant pair densities.
            n_edge_sites: Number of outermost sites counted at each end.
            end: ``"both"``, ``"left"`` or ``"right"``.

        Returns:
            The total density on the chosen edge sites, shape
            ``(n_seeds, n_mu)``.

        Raises:
            ValueError: If ``which`` or ``end`` is not one of the values above.
        """
        n_sites = len(self.sites)
        if end == "both":
            cols = edge_sites(n_sites, n_edge_sites)
        elif end == "left":
            cols = np.arange(n_edge_sites)
        elif end == "right":
            cols = np.arange(n_sites - n_edge_sites, n_sites)
        else:  # pragma: no cover - guard
            raise ValueError(f"end must be 'both', 'left' or 'right', got {end!r}")
        if which == "raw":
            p, h = self.raw_particle, self.raw_hole
        elif which == "pair":
            p, h = self.pair_particle, self.pair_hole
        else:  # pragma: no cover - guard
            raise ValueError(f"which must be 'raw' or 'pair', got {which!r}")
        return p[:, :, cols].sum(axis=2) + h[:, :, cols].sum(axis=2)


@dataclass
class SVDSpectrumSweep:
    """A full-SVD model's ``2N`` spectrum and ``Z2`` datum against exact values.

    Attributes:
        mu: The mu grid swept over, shape ``(n_mu,)``.
        spectrum_pred: Predicted ``{+-sigma_k}``, sorted, shape ``(n_mu, 2N)``.
        spectrum_exact: Exact BdG eigenvalues, sorted, shape ``(n_mu, 2N)``.
        det_sign_pred: ``sign det U * sign det V`` of the frame, shape ``(n_mu,)``.
        det_sign_exact: ``sign det h(mu)`` of the exact chiral block.
        sigma_min_pred: The smallest predicted singular value at each mu.
        sigma_min_exact: The smallest exact ``|E|`` at each mu.
    """

    mu: npt.NDArray[np.float64]
    spectrum_pred: npt.NDArray[np.float64]
    spectrum_exact: npt.NDArray[np.float64]
    det_sign_pred: npt.NDArray[np.float64]
    det_sign_exact: npt.NDArray[np.float64]
    sigma_min_pred: npt.NDArray[np.float64]
    sigma_min_exact: npt.NDArray[np.float64]


@dataclass
class MajoranaDensitySweep:
    """The left and right end-mode site densities of the smallest triple.

    Predicted pairs are matched to the exact pair by overlap and ordered so
    the first is the left-localised mode. See README.md, Design notes:
    The full-SVD figures.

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
