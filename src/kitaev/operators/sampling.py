"""Parameter batches ``(mu, pairing, N)`` for neural-operator training.

A :class:`trainkit.sampling.Sampler`, streamed with
:func:`trainkit.sampling.stream` so that every optimiser step sees a freshly
drawn batch and the residual is never evaluated twice on the same points. One
chain length ``N`` is drawn per batch (the output length depends on it);
``mu`` comes from the project's usual region mixture and ``pairing`` uniformly
from an interval.

With ``labels=True`` each batch also carries the exact smallest singular
triple of ``h(mu; pairing, N)``, which the supervised baseline
:class:`kitaev.operators.ChiralOperatorSupervisedLoss` trains against. The
labelled rows are drawn from a fixed pool of ``label_pool_size`` rows per
``N``, diagonalised once at construction: a finite labelled training set,
as in standard operator learning, and the only affordable way to label
every step (a batched SVD costs far more than an operator step). The
label-free losses need no labels and keep streaming fresh points.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from kitaev.analytical import chiral_block_batched
from trainkit.sampling import MuSampler, Sampler, SamplingRegion

from .params import make_params, split_params


def exact_singular_pair(
    params: Tensor,
    *,
    hopping: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Smallest singular triple of ``h(mu; pairing, N)`` for a parameter batch.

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
    mu, pairing, n_sites = split_params(params.detach().cpu().double())
    h_batch = chiral_block_batched(mu, n_sites, hopping, pairing)
    left, singular, right_t = torch.linalg.svd(h_batch)
    sigma = singular[:, -1:]
    uv = torch.cat([left[:, :, -1], right_t[:, -1, :]], dim=1)
    return sigma.to(params.dtype), uv.to(params.dtype)


class OperatorParamSampler(Sampler):
    """Draws parameter batches ``(mu, pairing, N)``, optionally with labels.

    Attributes:
        mu_sampler: The ``mu`` region mixture.
        n_values: Chain lengths to draw from, one per batch, uniformly.
        pairing_range: ``(low, high)`` interval ``pairing`` is drawn from.
        hopping: Hopping ``t`` used for the exact labels.
        labels: Whether :meth:`sample` attaches the exact singular triple.
        label_pool_size: Labelled rows held per ``N`` when ``labels`` is set.
    """

    def __init__(
        self,
        mu_regions: Sequence[SamplingRegion],
        n_values: Sequence[int],
        pairing_range: tuple[float, float],
        *,
        hopping: float = 1.0,
        labels: bool = False,
        label_pool_size: int = 65536,
    ) -> None:
        """Initialise the sampler.

        Args:
            mu_regions: Weighted ``mu`` intervals, as for
                :class:`~trainkit.sampling.MuSampler`.
            n_values: Chain lengths to draw from.
            pairing_range: ``(low, high)`` for the uniform ``pairing`` draw.
            hopping: Hopping ``t`` for the exact labels.
            labels: Attach ``(sigma, uv)`` from :func:`exact_singular_pair`
                to every batch, drawing the rows from a labelled pool.
            label_pool_size: Rows per ``N`` in the labelled pool, which is
                built here from the same ``mu`` and ``pairing`` distributions.

        Raises:
            ValueError: If ``n_values`` is empty or contains a length below
                two, or if ``pairing_range`` is not increasing.
        """
        if not n_values or min(n_values) < 2:
            raise ValueError(f"n_values must be lengths >= 2, got {n_values!r}.")
        if pairing_range[1] < pairing_range[0]:
            raise ValueError(f"pairing_range must be increasing, got {pairing_range}.")
        self.mu_sampler = MuSampler(mu_regions)
        self.n_values = tuple(int(n) for n in n_values)
        self.pairing_range = pairing_range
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
        low, high = self.pairing_range
        pairing = torch.rand(batch_size, 1) * (high - low) + low
        return make_params(mu, pairing, n_sites)

    def sample(self, n: int) -> tuple[Tensor, ...]:
        """Draw one batch at a single, randomly chosen ``N``.

        Args:
            n: Number of parameter rows.

        Returns:
            ``(params,)`` of fresh rows, or ``(params, sigma, uv)`` drawn
            from the labelled pool when ``labels`` is set. The labels reach
            a loss as ``energy_batch`` and ``psi_batch`` through
            :class:`kitaev.training.UnifiedTrainer`.
        """
        index = int(torch.randint(len(self.n_values), (1,)).item())
        n_sites = self.n_values[index]
        if not self.labels:
            return (self._fresh_params(n, n_sites),)
        params, sigma, uv = self._pools[n_sites]
        rows = torch.randint(self.label_pool_size, (n,))
        return (params[rows], sigma[rows], uv[rows])


if __name__ == "__main__":
    from trainkit.sampling import stream

    torch.manual_seed(0)
    sampler = OperatorParamSampler(
        [SamplingRegion(0.05, 4.0, 1.0)],
        [8, 12],
        (0.2, 0.8),
        labels=True,
        label_pool_size=64,
    )
    params, sigma, uv = next(iter(stream(sampler, batch_size=16, steps_per_epoch=1)))
    n_sites = split_params(params)[2]
    print(f"N = {n_sites}: params {tuple(params.shape)}, uv {tuple(uv.shape)}")
    assert params.shape == (16, 3) and sigma.shape == (16, 1)
    assert n_sites in (8, 12) and uv.shape == (16, 2 * n_sites)
