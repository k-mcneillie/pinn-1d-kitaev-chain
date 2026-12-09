"""The study's collocation regions and the loaders the four presets train on."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from kitaev import Problem
from kitaev.data import SupervisedKitaevDataset
from trainkit import LoaderConfig, Loaders
from trainkit.sampling import MuSampler, SamplingRegion, frozen

#: The folded models' mixture on ``[0.01 t, 4 t]``, dense on the transition
#: shoulder and the deep interior.
HALF_REGIONS = (
    SamplingRegion(low=0.01, high=4.0, weight=1.0),
    SamplingRegion(low=1.7, high=2.6, weight=1.5),
    SamplingRegion(low=2.0, high=4.0, weight=0.5),
)
#: The mirror of :data:`HALF_REGIONS` on ``[-4 t, 4 t]``, for the two-sided models.
FULL_REGIONS = (
    SamplingRegion(low=-4.0, high=4.0, weight=1.0),
    SamplingRegion(low=-2.6, high=-1.7, weight=1.5),
    SamplingRegion(low=1.7, high=2.6, weight=1.5),
    SamplingRegion(low=-4.0, high=-2.0, weight=0.5),
    SamplingRegion(low=2.0, high=4.0, weight=0.5),
)


def full_domain_config() -> LoaderConfig:
    """Return the two-sided models' loader sizes: twice the half-domain ones.

    Returns:
        A :class:`~trainkit.LoaderConfig` with batches of 2048, a validation
        pool of 2048 and an L-BFGS pool of 4096.
    """
    return LoaderConfig(batch_size=2048, val_size=2048, lbfgs_size=4096)


class _WithUnlabelled(Dataset[tuple[Tensor, ...]]):
    """A labelled set whose every batch also carries the next label-free rows.

    A batch is ``(cat[mu, unlabelled_mu], energy, psi)``, the label-free rows
    coming from an endlessly cycled pool that each instance walks on its own.
    Served in batches only and single-process: the live pool iterator can be
    neither pickled (``num_workers > 0``) nor deep-copied.
    """

    def __init__(self, labelled: SupervisedKitaevDataset, pool: DataLoader) -> None:
        super().__init__()
        self.labelled = labelled
        self._cycle = _cycle(pool)

    def __len__(self) -> int:
        return len(self.labelled)

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        raise TypeError("_WithUnlabelled is served in batches only (__getitems__).")

    def __getitems__(self, indices: list[int]) -> tuple[Tensor, ...]:
        """Return the labelled rows at ``indices`` with the next label-free batch."""
        rows = torch.as_tensor(indices, dtype=torch.long)
        unlabelled = next(self._cycle)[0]
        return (
            torch.cat([self.labelled.mu[rows], unlabelled]),
            self.labelled.energy[rows],
            self.labelled.psi[rows],
        )


def _cycle(loader: DataLoader) -> Iterator[tuple[Tensor, ...]]:
    """Yield ``loader``'s batches forever, reshuffling each pass if it shuffles."""
    while True:
        yield from loader


def _labelled_loader(
    labelled: SupervisedKitaevDataset,
    pool: DataLoader,
    *,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Return a loader of labelled batches, each followed by label-free rows."""
    return DataLoader(
        _WithUnlabelled(labelled, pool),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=tuple,
    )


def semisupervised_loaders(
    problem: Problem,
    regions: tuple[SamplingRegion, ...],
    config: LoaderConfig,
    *,
    n_train: int,
    n_val: int,
    labelled_batch_size: int,
) -> Loaders:
    """Build a small labelled set beside a matched label-free collocation pool.

    Args:
        problem: The chain the labels are diagonalised for.
        regions: The mixture the labelled and label-free ``mu`` are drawn from.
        config: The label-free batch shape and pool sizes.
        n_train: Labelled training rows.
        n_val: Labelled validation rows, served as one batch.
        labelled_batch_size: Labelled rows per training batch.

    Returns:
        :class:`~trainkit.Loaders` whose ``train``, ``val`` and ``lbfgs_train``
        yield ``(mu, energy, psi)``: the labelled rows' ``mu`` followed by
        label-free rows, and their labels. ``train`` and ``val`` append
        batches of ``config.batch_size`` rows from a pool of ``batch_size *
        steps_per_epoch``; ``lbfgs_train`` appends one pool of
        ``config.lbfgs_size`` rows, as its single batch, or is ``None`` when
        ``lbfgs_size`` is 0 (the L-BFGS phase then reuses ``train``).

    Raises:
        ValueError: If ``config.val_size`` is 0 or ``config.lbfgs_size`` is
            negative. Validation always carries label-free rows, so a size of
            0 is refused; any other ``val_size`` is not read, as the labelled
            validation set and ``config.batch_size`` fix the batch.
    """
    if config.val_size == 0:
        raise ValueError(
            "The semi-supervised preset always validates, so val_size must not be 0."
        )
    if config.lbfgs_size < 0:
        raise ValueError(f"lbfgs_size must not be negative, got {config.lbfgs_size}.")
    hamiltonian = problem.hamiltonian()
    train_set = SupervisedKitaevDataset(
        sampler=MuSampler(regions), total_samples=n_train, hamiltonian=hamiltonian
    )
    val_set = SupervisedKitaevDataset(
        sampler=MuSampler(regions), total_samples=n_val, hamiltonian=hamiltonian
    )
    pool = frozen(
        MuSampler(regions),
        total_samples=config.batch_size * config.steps_per_epoch,
        batch_size=config.batch_size,
    )
    lbfgs_train = None
    if config.lbfgs_size > 0:
        lbfgs_pool = frozen(
            MuSampler(regions),
            total_samples=config.lbfgs_size,
            batch_size=config.lbfgs_size,
        )
        lbfgs_train = _labelled_loader(
            train_set, lbfgs_pool, batch_size=n_train, shuffle=False
        )
    return Loaders(
        train=_labelled_loader(
            train_set, pool, batch_size=labelled_batch_size, shuffle=True
        ),
        val=_labelled_loader(val_set, pool, batch_size=n_val, shuffle=False),
        lbfgs_train=lbfgs_train,
    )
