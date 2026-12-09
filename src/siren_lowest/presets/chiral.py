"""Model 4: the chiral SIREN, trained on the folded spectrum of ``h(mu)``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import torch

from kitaev import EigenpairModel, FigureSpec
from trainkit import Loss, TwoPhaseConfig

from ..losses import ChiralFSMLoss
from ..models import ChiralToBdGAdapter, SirenPINNChiral
from .defaults import study_two_phase
from .interface import EigenpairPreset


@dataclass(frozen=True, kw_only=True)
class Chiral(EigenpairPreset):
    """``SirenPINNChiral`` with ``ChiralFSMLoss`` on the half domain ``[0.01 t, 4 t]``.

    Attributes:
        consistency_weight: Multiplier of the loss's eigenvector-consistency term.
    """

    name: str = "chiral"
    consistency_weight: float = 1.0
    figures: FigureSpec = FigureSpec(
        plot_label="chiral PINN",
        component_keys=("fsm", "var", "lam_mean"),
        structural_fold=True,
        basis="chiral",
    )
    two_phase: TwoPhaseConfig = field(
        default_factory=lambda: study_two_phase(adam_epochs=12000)
    )

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINNChiral`` for ``problem.n_sites`` sites.

        Returns:
            The untrained model, returning ``(u, v)``, each ``(batch, N)``.
        """
        return self._siren(SirenPINNChiral)

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the chiral folded-spectrum loss.

        Args:
            two_phase: The resolved schedule (unused).

        Returns:
            A :class:`~siren_lowest.ChiralFSMLoss` for ``problem``.
        """
        del two_phase
        return ChiralFSMLoss(self.problem, consistency_weight=self.consistency_weight)

    def adapt(self, model: torch.nn.Module) -> EigenpairModel:
        """Wrap the model in a :class:`~siren_lowest.ChiralToBdGAdapter`.

        Args:
            model: A ``SirenPINNChiral`` built by :meth:`build_model`.

        Returns:
            The adapter, returning ``(energy, psi)``, ``psi`` in the Nambu basis.
        """
        return ChiralToBdGAdapter(cast(SirenPINNChiral, model), self.problem)


if __name__ == "__main__":
    from trainkit import train

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    run = train(Chiral().smoke(), session=Quiet(), cpu=True)
    loss, mae = run.history["train_loss"], run.history["probe_e_mae"]
    print(
        f"{run.preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, E MAE {mae[-1]:.2e}"
    )
    assert len(loss) == 10 and loss[-1] < loss[0]
