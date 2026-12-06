"""The full-SVD chiral SIREN as a preset: the whole spectrum of ``h(mu)``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Literal, Self, cast

import numpy as np
import numpy.typing as npt
import torch

from kitaev import FigureSpec, Problem
from trainkit import (
    Callback,
    LoaderConfig,
    Loaders,
    Loss,
    Preset,
    TrainerConfig,
    TwoPhaseConfig,
)
from trainkit.sampling import MuSampler, SamplingRegion, frozen, stream

from ..loss import ChiralSVDLoss
from ..probes import SpectrumEvaluationProbe
from ..siren_chiral_full import ChiralFullToBdGAdapter, SirenPINNChiralFull

if TYPE_CHECKING:
    from sesh import Session

#: The half-domain collocation mixture on ``[0.05 t, 4 t]``, dense on the
#: transition shoulder and the deep interior.
SVD_REGIONS = (
    SamplingRegion(low=0.05, high=4.0, weight=1.0),
    SamplingRegion(low=1.7, high=2.6, weight=1.5),
    SamplingRegion(low=2.0, high=4.0, weight=0.5),
)
#: The ``mu`` grid both probes and the figures evaluate on.
MU_GRID = np.linspace(-4.0, 4.0, 240)


def svd_trainer() -> TrainerConfig:
    """Return the full-SVD run's trainer settings: fixed budget, best state restored.

    Returns:
        A :class:`~trainkit.TrainerConfig` with no early stopping, gradient
        clipping at norm 1, a log line every 2000 epochs and
        ``restore_best=True``.
    """
    return TrainerConfig(print_freq=2000, patience=None, grad_clip_norm=1.0)


def svd_two_phase() -> TwoPhaseConfig:
    """Return the full-SVD run's schedule: 3000 AdamW epochs, then 300 of L-BFGS.

    Returns:
        A :class:`~trainkit.TwoPhaseConfig`: AdamW at ``8e-4`` with weight
        decay ``1e-6``, then L-BFGS epochs of 25 strong-Wolfe iterations
        with a history of 20.
    """
    return TwoPhaseConfig(
        adam_epochs=3000,
        adam_lr=8e-4,
        adam_weight_decay=1e-6,
        lbfgs_epochs=300,
        lbfgs_max_iter=25,
        lbfgs_history_size=20,
        lbfgs_line_search_fn="strong_wolfe",
    )


@dataclass(frozen=True, kw_only=True)
class ChiralSVD(Preset):
    """``SirenPINNChiralFull`` with ``ChiralSVDLoss`` on ``[0.05 t, 4 t]``.

    ``problem`` is the one positional field. See README.md, Design notes:
    ChiralSVD.

    Attributes:
        cpu_only: Class attribute; ``True`` when MPS is the only GPU, since
            ``torch.matrix_exp`` has no MPS kernel.
        problem: The chain the model, loss, probe and adapter are built for.
        figures: The labels and annotations of the standard run figures.
        regions: The ``mu`` mixture the collocation points are drawn from.
        mu_grid: The probe's and the figures' ``mu`` grid.
        probe_every: Epoch interval between probe evaluations.
        hidden_features: Width of each hidden SIREN layer.
        hidden_layers: Number of hidden SIREN layers after the first.
        input_scale: Factor the SIREN divides ``|mu|`` by before its first layer.
        sigma_source: The model's singular-value readout, ``"head"`` or
            ``"rayleigh"``.
        gauge_weight: Weight of the loss's frame-smoothness term.
        reweight_eps: Floor of the loss's per-column reweighting, or ``None``.
        curriculum_triples: Smallest triples under the loss's curriculum.
        curriculum_hold: Epochs the curriculum weight is held.
        curriculum_ramp: Epochs the curriculum weight ramps over.
    """

    cpu_only: ClassVar[bool] = (
        torch.backends.mps.is_available() and not torch.cuda.is_available()
    )

    problem: Problem = field(default=Problem(), kw_only=False)
    name: str = "chiral_svd"
    figures: FigureSpec = FigureSpec(
        plot_label="chiral full SVD",
        component_keys=("svd",),
        structural_fold=True,
        fsm_floor_factor=0.0,
        basis="chiral",
    )
    regions: tuple[SamplingRegion, ...] = SVD_REGIONS
    mu_grid: npt.NDArray[np.float64] = field(
        default_factory=MU_GRID.copy, compare=False
    )
    probe_every: int = 50
    hidden_features: int = 64
    hidden_layers: int = 2
    input_scale: float = 4.0
    sigma_source: Literal["head", "rayleigh"] = "head"
    gauge_weight: float = 0.0
    reweight_eps: float | None = None
    curriculum_triples: int = 0
    curriculum_hold: int = 500
    curriculum_ramp: int = 1000
    trainer: TrainerConfig = field(default_factory=svd_trainer)
    two_phase: TwoPhaseConfig = field(default_factory=svd_two_phase)

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINNChiralFull`` for ``problem``.

        Returns:
            The untrained model, returning ``(U, sigma, V)`` of shapes
            ``(batch, N, N)``, ``(batch, N)`` and ``(batch, N, N)``.
        """
        return SirenPINNChiralFull(
            self.problem,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            input_scale=self.input_scale,
            sigma_source=self.sigma_source,
        )

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the full-SVD Frobenius loss with this preset's optional terms.

        Args:
            two_phase: The resolved schedule (unused).

        Returns:
            A :class:`~siren_spectrum.ChiralSVDLoss` for ``problem``.
        """
        del two_phase
        return ChiralSVDLoss(
            self.problem,
            gauge_weight=self.gauge_weight,
            reweight_eps=self.reweight_eps,
            curriculum_triples=self.curriculum_triples,
            curriculum_hold=self.curriculum_hold,
            curriculum_ramp=self.curriculum_ramp,
        )

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        """Build a streaming collocation loader and frozen pools over ``regions``.

        Args:
            config: The resolved batch shape and pool sizes.

        Returns:
            Label-free loaders yielding ``(mu,)``, ``mu`` of shape ``(rows, 1)``.
        """
        return Loaders(
            train=stream(
                MuSampler(self.regions),
                batch_size=config.batch_size,
                steps_per_epoch=config.steps_per_epoch,
            ),
            val=frozen(
                MuSampler(self.regions),
                total_samples=config.val_size,
                batch_size=config.val_size,
            ),
            lbfgs_train=frozen(
                MuSampler(self.regions),
                total_samples=config.lbfgs_size,
                batch_size=config.lbfgs_size,
            ),
        )

    def build_callbacks(self, session: Session) -> list[Callback]:
        """Build the probe that scores the whole ``2N`` spectrum on ``mu_grid``.

        Args:
            session: The run's session, which receives the probe's log lines.

        Returns:
            A single :class:`~siren_spectrum.SpectrumEvaluationProbe`.
        """
        return [
            SpectrumEvaluationProbe(
                self._full_spectrum,
                self.problem,
                mu_grid=self.mu_grid,
                every=self.probe_every,
                session=session,
            )
        ]

    def adapt(self, model: torch.nn.Module) -> ChiralFullToBdGAdapter:
        """Wrap the model in a :class:`~siren_spectrum.ChiralFullToBdGAdapter`.

        Args:
            model: A ``SirenPINNChiralFull`` built by :meth:`build_model`.

        Returns:
            The adapter, returning ``(energy, psi)`` of the smallest triple
            and exposing ``full_spectrum`` and ``det_sign``.
        """
        return ChiralFullToBdGAdapter(cast(SirenPINNChiralFull, model), self.problem)

    def smoke(self) -> Self:
        """Return this preset at the smoke budget, a wiring check of about a minute.

        Returns:
            A copy with 40 AdamW and 5 L-BFGS epochs, the curriculum held 5
            and ramped over 10 epochs, and the probe every 2 epochs.
        """
        return replace(
            self,
            two_phase=replace(self.two_phase, adam_epochs=40, lbfgs_epochs=5),
            curriculum_hold=5,
            curriculum_ramp=10,
            probe_every=2,
        )

    def _full_spectrum(self, model: torch.nn.Module, mu: torch.Tensor) -> torch.Tensor:
        """Return the model's sorted ``2N`` spectrum, shape ``(n_mu, 2N)``."""
        return self.adapt(model).full_spectrum(mu)


if __name__ == "__main__":
    from trainkit import train

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = ChiralSVD(Problem(n_sites=6)).smoke()
    run = train(
        preset,
        session=Quiet(),
        cpu=True,
        adam_epochs=8,
        lbfgs_epochs=2,
        lbfgs_max_iter=5,
        steps_per_epoch=2,
        batch_size=128,
        val_size=128,
        lbfgs_size=256,
    )
    loss, mae = run.history["train_loss"], run.history["probe_spectrum_mae"]
    print(
        f"{preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, "
        f"spectrum MAE {mae[-1]:.2e}"
    )
    assert len(loss) == 10 and loss[-1] < loss[0] and run.device.type == "cpu"
    assert preset.adapt(run.model).full_spectrum(torch.zeros(1, 1)).shape == (1, 12)
