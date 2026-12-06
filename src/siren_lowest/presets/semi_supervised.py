"""Model 1: the semi-supervised SIREN, anchored by a small set of exact labels."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

import torch

from kitaev import EigenpairModel, FigureSpec
from trainkit import LoaderConfig, Loaders, Loss, TwoPhaseConfig
from trainkit.sampling import SamplingRegion

from ..losses import SemiSupervisedFSMLoss
from ..models import RayleighEnergyAdapter, SirenPINN
from .defaults import study_two_phase
from .interface import EigenpairPreset
from .loaders import FULL_REGIONS, full_domain_config, semisupervised_loaders


@dataclass(frozen=True, kw_only=True)
class SemiSupervised(EigenpairPreset):
    """``SirenPINN`` with ``SemiSupervisedFSMLoss``: exact labels plus physics.

    The physics weight anneals over the first third of ``adam_epochs``. See
    README.md, Design notes: The four presets.

    Attributes:
        n_labelled_train: Labelled training rows.
        n_labelled_val: Labelled validation rows, served as one batch.
        labelled_batch_size: Labelled rows per training batch.
    """

    name: str = "semi_supervised"
    figures: FigureSpec = FigureSpec(
        plot_label="semi-sup (Rayleigh)",
        component_keys=("e", "psi", "fsm", "var"),
        weight_key="physics_wt",
    )
    regions: tuple[SamplingRegion, ...] = FULL_REGIONS
    loaders: LoaderConfig = field(default_factory=full_domain_config)
    two_phase: TwoPhaseConfig = field(
        default_factory=lambda: study_two_phase(adam_epochs=4000)
    )
    n_labelled_train: int = 700
    n_labelled_val: int = 140
    labelled_batch_size: int = 70

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINN`` with ``2 * problem.n_sites`` outputs.

        Returns:
            The untrained model, returning ``psi`` of shape ``(batch, 2N)``.
        """
        return self._siren(SirenPINN, 2 * self.problem.n_sites)

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the semi-supervised loss, its physics weight annealed over a third.

        Args:
            two_phase: The resolved schedule; sets the anneal length.

        Returns:
            A :class:`~siren_lowest.SemiSupervisedFSMLoss` for ``problem``.
        """
        anneal = max(1, two_phase.adam_epochs // 3)
        return SemiSupervisedFSMLoss(self.problem, anneal_duration=anneal)

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        """Build the labelled loaders beside a matched label-free pool.

        Args:
            config: The label-free batch shape and pool sizes.

        Returns:
            Labelled ``train``, ``val`` and ``lbfgs_train`` loaders yielding
            ``(mu, energy, psi)``, and label-free ``unlabeled`` and
            ``lbfgs_unlabeled`` ones yielding ``(mu,)``.
        """
        return semisupervised_loaders(
            self.problem,
            self.regions,
            config,
            n_train=self.n_labelled_train,
            n_val=self.n_labelled_val,
            labelled_batch_size=self.labelled_batch_size,
        )

    def adapt(self, model: torch.nn.Module) -> EigenpairModel:
        """Wrap the model in a :class:`~siren_lowest.RayleighEnergyAdapter`.

        Args:
            model: A model built by :meth:`build_model`.

        Returns:
            The adapter, returning the Rayleigh-quotient energy and ``psi``.
        """
        return RayleighEnergyAdapter(model, self.problem)

    def smoke(self) -> Self:
        """Return this preset at the smoke budget, with a smaller labelled set.

        Returns:
            The base smoke copy with 28 training and 14 validation labels, in
            batches of 14.
        """
        return replace(
            super().smoke(),
            n_labelled_train=28,
            n_labelled_val=14,
            labelled_batch_size=14,
        )


if __name__ == "__main__":
    from trainkit import train

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = SemiSupervised().smoke()
    run = train(preset, session=Quiet(), cpu=True)
    loss, mae = run.history["train_loss"], run.history["probe_e_mae"]
    print(
        f"{run.preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, E MAE {mae[-1]:.2e}"
    )
    assert len(loss) == 10 and loss[-1] < loss[0]
