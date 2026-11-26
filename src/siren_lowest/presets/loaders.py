"""The study's collocation regions and the loaders the four presets train on.

See README.md, Design notes: Sampling regions and Loaders.
"""

from __future__ import annotations

from kitaev import Problem
from kitaev.data import SupervisedKitaevDataset
from trainkit import LoaderConfig, Loaders
from trainkit.sampling import MuSampler, SamplingRegion, frozen, stream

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


def unsupervised_loaders(
    regions: tuple[SamplingRegion, ...], config: LoaderConfig
) -> Loaders:
    """Build a streaming collocation loader with frozen validation and L-BFGS pools.

    Args:
        regions: The mixture every ``mu`` is drawn from.
        config: The batch shape and pool sizes.

    Returns:
        :class:`~trainkit.Loaders` with ``train``, ``val`` and
        ``lbfgs_train``, each yielding ``(mu,)`` with ``mu`` of shape
        ``(rows, 1)``.
    """
    return Loaders(
        train=stream(
            MuSampler(regions),
            batch_size=config.batch_size,
            steps_per_epoch=config.steps_per_epoch,
        ),
        val=frozen(
            MuSampler(regions),
            total_samples=config.val_size,
            batch_size=config.val_size,
        ),
        lbfgs_train=frozen(
            MuSampler(regions),
            total_samples=config.lbfgs_size,
            batch_size=config.lbfgs_size,
        ),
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
        :class:`~trainkit.Loaders` whose ``train``, ``val`` and
        ``lbfgs_train`` yield labelled ``(mu, energy, psi)`` and whose
        ``unlabeled`` and ``lbfgs_unlabeled`` yield ``(mu,)``.
    """
    hamiltonian = problem.hamiltonian()
    train_set = SupervisedKitaevDataset(
        sampler=MuSampler(regions), total_samples=n_train, hamiltonian=hamiltonian
    )
    val_set = SupervisedKitaevDataset(
        sampler=MuSampler(regions), total_samples=n_val, hamiltonian=hamiltonian
    )
    unlabeled = frozen(
        MuSampler(regions),
        total_samples=config.batch_size * config.steps_per_epoch,
        batch_size=config.batch_size,
    )
    lbfgs_unlabeled = frozen(
        MuSampler(regions),
        total_samples=config.lbfgs_size,
        batch_size=config.lbfgs_size,
    )
    return Loaders(
        train=train_set.dataloader(batch_size=labelled_batch_size, shuffle=True),
        val=val_set.dataloader(batch_size=n_val, shuffle=False),
        lbfgs_train=train_set.dataloader(batch_size=n_train, shuffle=False),
        unlabeled=unlabeled,
        lbfgs_unlabeled=lbfgs_unlabeled,
    )
