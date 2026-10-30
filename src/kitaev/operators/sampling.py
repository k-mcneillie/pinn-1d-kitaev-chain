"""Streaming parameter batches ``(mu, delta, N)`` for neural-operator training.

The operator counterpart of the ``mode="infinite"`` sampler in
:mod:`kitaev.training.sampling`: every optimiser step sees a freshly drawn
batch, so the residual is never evaluated twice on the same points. One
chain length ``N`` is drawn per batch (the output length depends on it);
``mu`` comes from the project's usual region mixture and ``delta`` uniformly
from an interval.

With ``labels=True`` each batch also carries the exact smallest singular
triple of ``h(mu; delta, N)``, which the supervised baseline
:class:`kitaev.operators.ChiralOperatorSupervisedLoss` trains against. The
labelled rows are drawn from a fixed pool of ``label_pool_size`` rows per
``N``, diagonalised once at construction: a finite labelled training set,
as in standard operator learning, and the only affordable way to label
every step (a batched SVD costs far more than an operator step). The
label-free losses need no labels and keep streaming fresh points.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from kitaev.analytical import chiral_block_batched
from kitaev.data.mu_sampler import MuSampler
from kitaev.data.sampling_region import SamplingRegion

from .params import make_params, split_params


def exact_singular_pair(
    params: Tensor,
    *,
    hopping: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Smallest singular triple of ``h(mu; delta, N)`` for a parameter batch.

    ``h = U diag(S) V^T`` gives ``h v_k = sigma_k u_k``, so the pair the
    operators learn is the last column of ``U`` and the last row of
    ``V^T``. The decomposition runs in float64 on the CPU; the signs of
    ``u`` and ``v`` are whatever the SVD returns, and the supervised loss is
    invariant to both.

    Args:
        params: A ``(batch_size, 3)`` parameter batch.
        hopping: Nearest-neighbour hopping amplitude, ``t``.

    Returns:
        ``(sigma, uv)``: the smallest singular value, shape
        ``(batch_size, 1)``, and the concatenated pair ``(u, v)``, shape
        ``(batch_size, 2N)``, both in the dtype of ``params``.
    """
    mu, delta, n_sites = split_params(params.detach().cpu().double())
    h_batch = chiral_block_batched(mu, n_sites, hopping, delta)
    left, singular, right_t = torch.linalg.svd(h_batch)
    sigma = singular[:, -1:]
    uv = torch.cat([left[:, :, -1], right_t[:, -1, :]], dim=1)
    return sigma.to(params.dtype), uv.to(params.dtype)


class OperatorParamSampler:
    """Draws parameter batches ``(mu, delta, N)``, optionally with labels.

    Attributes:
        mu_sampler: The ``mu`` region mixture.
        n_values: Chain lengths to draw from, one per batch, uniformly.
        delta_range: ``(low, high)`` interval ``delta`` is drawn from.
        hopping: Hopping ``t`` used for the exact labels.
        labels: Whether :meth:`draw` attaches the exact singular triple.
        label_pool_size: Labelled rows held per ``N`` when ``labels`` is set.
    """

    def __init__(
        self,
        mu_regions: Sequence[SamplingRegion],
        n_values: Sequence[int],
        delta_range: tuple[float, float],
        *,
        hopping: float = 1.0,
        labels: bool = False,
        label_pool_size: int = 65536,
    ) -> None:
        """Initialise the sampler.

        Args:
            mu_regions: Weighted ``mu`` intervals, as for
                :class:`~kitaev.data.mu_sampler.MuSampler`.
            n_values: Chain lengths to draw from.
            delta_range: ``(low, high)`` for the uniform ``delta`` draw.
            hopping: Hopping ``t`` for the exact labels.
            labels: Attach ``(sigma, uv)`` from :func:`exact_singular_pair`
                to every batch, drawing the rows from a labelled pool.
            label_pool_size: Rows per ``N`` in the labelled pool, which is
                built here from the same ``mu`` and ``delta`` distributions.

        Raises:
            ValueError: If ``n_values`` is empty or contains a length below
                two, or if ``delta_range`` is not increasing.
        """
        if not n_values or min(n_values) < 2:
            raise ValueError(f"n_values must be lengths >= 2, got {n_values!r}.")
        if delta_range[1] < delta_range[0]:
            raise ValueError(f"delta_range must be increasing, got {delta_range}.")
        self.mu_sampler = MuSampler(mu_regions)
        self.n_values = tuple(int(n) for n in n_values)
        self.delta_range = delta_range
        self.hopping = hopping
        self.labels = labels
        self.label_pool_size = label_pool_size
        self._pools: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
        if labels:
            for n_sites in self.n_values:
                params = self._fresh_params(label_pool_size, n_sites)
                self._pools[n_sites] = (
                    params,
                    *exact_singular_pair(params, hopping=hopping),
                )

    def _fresh_params(self, batch_size: int, n_sites: int) -> Tensor:
        """Draw ``batch_size`` fresh rows at chain length ``n_sites``."""
        mu = self.mu_sampler.sample(batch_size)
        low, high = self.delta_range
        delta = torch.rand(batch_size, 1) * (high - low) + low
        return make_params(mu, delta, n_sites)

    def draw(self, batch_size: int) -> tuple[Tensor, ...]:
        """Draw one batch at a single, randomly chosen ``N``.

        Args:
            batch_size: Number of parameter rows.

        Returns:
            ``(params,)`` of fresh rows, or ``(params, sigma, uv)`` drawn
            from the labelled pool when ``labels`` is set. The labels reach
            a loss as ``energy_batch`` and ``psi_batch`` through
            :class:`kitaev.training.UnifiedTrainer`.
        """
        index = int(torch.randint(len(self.n_values), (1,)).item())
        n_sites = self.n_values[index]
        if not self.labels:
            return (self._fresh_params(batch_size, n_sites),)
        params, sigma, uv = self._pools[n_sites]
        rows = torch.randint(self.label_pool_size, (batch_size,))
        return (params[rows], sigma[rows], uv[rows])


class OperatorParamDataset(IterableDataset):
    """Yields ``steps_per_epoch`` fresh parameter batches per epoch.

    Attributes:
        sampler: The parameter sampler queried for every batch.
        batch_size: Rows per batch.
        steps_per_epoch: Batches per epoch.
    """

    def __init__(
        self,
        sampler: OperatorParamSampler,
        *,
        batch_size: int,
        steps_per_epoch: int,
    ) -> None:
        """Initialise the dataset.

        Args:
            sampler: The :class:`OperatorParamSampler` to draw from.
            batch_size: Rows per batch.
            steps_per_epoch: Batches per epoch.
        """
        super().__init__()
        self.sampler = sampler
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        """Yield ``steps_per_epoch`` freshly drawn batches."""
        for _ in range(self.steps_per_epoch):
            yield self.sampler.draw(self.batch_size)


def operator_dataloader(
    sampler: OperatorParamSampler,
    *,
    batch_size: int,
    steps_per_epoch: int,
) -> DataLoader:
    """Build a ``DataLoader`` over an :class:`OperatorParamDataset`.

    Args:
        sampler: The parameter sampler to stream from.
        batch_size: Rows per batch.
        steps_per_epoch: Batches (optimiser steps) per epoch.

    Returns:
        A ``DataLoader`` with ``batch_size=None``, since the dataset batches
        internally.
    """
    dataset = OperatorParamDataset(
        sampler, batch_size=batch_size, steps_per_epoch=steps_per_epoch
    )
    return DataLoader(dataset, batch_size=None)
