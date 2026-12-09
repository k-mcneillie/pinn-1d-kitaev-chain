"""The result dataclasses the ``(E, psi)`` sweeps return and the figures consume."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def shared_transition(transitions: Iterable[float]) -> float:
    """Return the one topological transition a set of results shares.

    Args:
        transitions: The ``transition`` of each result drawn together.

    Returns:
        The common value.

    Raises:
        ValueError: If the values differ, or there are none.
    """
    unique = set(transitions)
    if len(unique) != 1:
        raise ValueError(f"results must share one transition, got {sorted(unique)}")
    return unique.pop()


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
        transition: The topological transition, ``|mu| = 2t``.
        branch: Optional per-mu record of whether the raw model eigenvector
            was kept (``"keep"``) or particle/hole-swapped (``"Xi-flip"``)
            onto the non-negative Rayleigh-quotient branch, one entry per probe mu.
            ``None`` when no branch rule was applied.
    """

    probe_mus: Sequence[float]
    sites: npt.NDArray[np.int64]
    particle_exact: npt.NDArray[np.float64]
    hole_exact: npt.NDArray[np.float64]
    particle_pred: npt.NDArray[np.float64]
    hole_pred: npt.NDArray[np.float64]
    transition: float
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
        energy_pred: ``|E|`` of the model energy at each mu -- ``E`` and
            ``-E`` are the same physical state, so this is what the error
            is measured on.
        abs_error: ``|energy_pred - energy_exact|`` at each mu.
        edge_weight_exact: Exact combined (particle + hole) weight on the
            outermost ``n_edge_sites`` sites of each end.
        edge_weight_pred: Model combined edge weight, from the unit-norm
            predicted eigenvector.
        subspace_fidelity: ``||P psi_pred||`` at each mu, where ``P``
            projects onto the span of the two exact eigenvectors of
            smallest ``|E|`` -- the eigenvector-accuracy measure that stays
            well defined where the ``+-lambda_1`` pair is degenerate; in
            ``[0, 1]``.
        transition: The topological transition, ``|mu| = 2t``.
        n_edge_sites: Sites counted at each end for the edge weight.
    """

    mu: npt.NDArray[np.float64]
    energy_exact: npt.NDArray[np.float64]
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

    Attributes:
        mu: The mu grid swept over, shape ``(n_points,)``.
        levels: The ``n_levels`` smallest ``sigma_k`` at each mu,
            ascending, shape ``(n_points, n_levels)``.
        transition: The topological transition, ``|mu| = 2t``.
    """

    mu: npt.NDArray[np.float64]
    levels: npt.NDArray[np.float64]
    transition: float


@dataclass
class ModelErrorBand:
    """One model's ``|E_pred - E_exact|(mu)`` reduced over its seeds.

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
        transition: The topological transition, ``|mu| = 2t``.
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
        transition: The topological transition, ``|mu| = 2t``.
    """

    mu_half: npt.NDArray[np.float64]
    energy_pos: npt.NDArray[np.float64]
    energy_neg: npt.NDArray[np.float64]
    max_abs_diff: float
    transition: float


@dataclass
class SeedDensitySweep:
    """Per-seed site densities of one model over a dense ``mu`` grid, two ways.

    Attributes:
        mu: The chemical-potential grid, shape ``(n_mu,)``.
        sites: Physical site indices, shape ``(n_sites,)``.
        transition: The topological transition, ``|mu| = 2t``.
        model_label: Name of the model these seeds belong to.
        n_seeds: Number of seeds stacked.
        raw_particle: Raw particle-sector density per seed, shape
            ``(n_seeds, n_mu, n_sites)``. Trivial-phase rows keep the
            branch with a non-negative Rayleigh quotient.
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

    def raw_left_weight(self, n_edge_sites: int = 2) -> npt.NDArray[np.float64]:
        """Return the per-seed left-end weight of the raw densities against ``mu``.

        Args:
            n_edge_sites: Number of leftmost sites counted.

        Returns:
            The total raw density on the leftmost sites, shape
            ``(n_seeds, n_mu)``.
        """
        return _left_weight(self.raw_particle, self.raw_hole, n_edge_sites)

    def pair_left_weight(self, n_edge_sites: int = 2) -> npt.NDArray[np.float64]:
        """Return the per-seed left-end weight of the pair densities against ``mu``.

        Args:
            n_edge_sites: Number of leftmost sites counted.

        Returns:
            The total gauge-invariant pair density on the leftmost sites,
            shape ``(n_seeds, n_mu)``.
        """
        return _left_weight(self.pair_particle, self.pair_hole, n_edge_sites)

    def pair_left_weight_exact(self, n_edge_sites: int = 2) -> npt.NDArray[np.float64]:
        """Return the exact left-end weight of the pair density against ``mu``.

        Args:
            n_edge_sites: Number of leftmost sites counted.

        Returns:
            The exact gauge-invariant pair density summed over the leftmost
            sites, shape ``(n_mu,)``.
        """
        return _left_weight(
            self.pair_particle_exact, self.pair_hole_exact, n_edge_sites
        )


def _left_weight(
    particle: npt.NDArray[np.float64],
    hole: npt.NDArray[np.float64],
    n_edge_sites: int,
) -> npt.NDArray[np.float64]:
    """Sum two ``(..., n_sites)`` densities over the leftmost sites.

    Args:
        particle: The particle-sector densities.
        hole: The hole-sector densities.
        n_edge_sites: Number of leftmost sites counted.

    Returns:
        The summed density, shape ``(...)``.
    """
    cols = np.arange(n_edge_sites)
    return particle[..., cols].sum(axis=-1) + hole[..., cols].sum(axis=-1)
