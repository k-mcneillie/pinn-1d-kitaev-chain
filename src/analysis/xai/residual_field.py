"""A model's own physics residual, resolved per chemical potential."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from analysis.visualisation.evaluation import model_dtype
from kitaev import RESIDUAL_TERMS, Basis, EigenpairModel, Problem, pointwise_residual


@dataclass
class ResidualField:
    """One model's per-``mu`` physics residual, summarised over seeds.

    Attributes:
        mu: The chemical-potential grid, shape ``(n_points,)``.
        residual_median: Median non-negative residual across seeds at each
            ``mu``.
        residual_min: Smallest residual across seeds at each ``mu``.
        residual_max: Largest residual across seeds at each ``mu``.
        n_seeds: Number of seeds the summary was taken over.
        basis: The basis the residual is expressed in.
        label: A short human-readable name for the model.
        transition: The topological transition, ``|mu| = 2t``.
    """

    mu: npt.NDArray[np.float64]
    residual_median: npt.NDArray[np.float64]
    residual_min: npt.NDArray[np.float64]
    residual_max: npt.NDArray[np.float64]
    n_seeds: int
    basis: Basis
    label: str
    transition: float


def sweep_residual_field(
    models: Sequence[EigenpairModel],
    *,
    basis: Basis,
    label: str,
    problem: Problem,
    mu_grid: npt.NDArray[np.float64],
    device: torch.device | str = "cpu",
) -> ResidualField:
    """Evaluate every seed's pointwise residual across ``mu_grid`` and summarise.

    Args:
        models: One trained, adapted model per seed, all of the same
            architecture. A single model may be passed as a one-element
            sequence, in which case the band has zero width.
        basis: The basis the residual is expressed in: the Nambu residual
            of each model's ``psi``, times the basis's residual terms.
        label: A short name for the model, used in figures.
        problem: The chain the models were trained on.
        mu_grid: 1D array of chemical-potential values.
        device: Device for the forward passes.

    Returns:
        The populated :class:`ResidualField`.

    Raises:
        ValueError: If ``models`` is empty.
    """
    if not models:
        raise ValueError("need at least one model")

    mu_grid = np.asarray(mu_grid, dtype=float)
    terms = RESIDUAL_TERMS[basis]

    curves = []
    for model in models:
        model.eval()
        mu_tensor = torch.tensor(
            mu_grid[:, None], dtype=model_dtype(model), device=device
        )
        with torch.no_grad():
            residual = terms * pointwise_residual(model, mu_tensor, problem)
        curves.append(residual.detach().cpu().numpy())

    stack = np.stack(curves)  # (n_seeds, n_mu)
    return ResidualField(
        mu=mu_grid,
        residual_median=np.median(stack, axis=0),
        residual_min=stack.min(axis=0),
        residual_max=stack.max(axis=0),
        n_seeds=len(models),
        basis=basis,
        label=label,
        transition=problem.transition,
    )
