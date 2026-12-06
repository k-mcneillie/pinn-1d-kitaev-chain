"""Model 3: the structural-Nambu SIREN, with its ``mu``-parity in the architecture."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kitaev import EigenpairModel, FigureSpec
from trainkit import Loss, TwoPhaseConfig

from ..losses import NambuFSMLoss
from ..models import RayleighEnergyAdapter, SirenPINNNambuFolded
from .interface import EigenpairPreset


@dataclass(frozen=True, kw_only=True)
class Structural(EigenpairPreset):
    """``SirenPINNNambuFolded`` with ``NambuFSMLoss`` on the half domain.

    See README.md, Design notes: The four presets.
    """

    name: str = "structural_nambu"
    figures: FigureSpec = FigureSpec(
        plot_label="structural Nambu",
        component_keys=("fsm", "var"),
        structural_fold=True,
    )

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINNNambuFolded`` with ``2 * problem.n_sites`` outputs.

        Returns:
            The untrained model, returning ``psi`` of shape ``(batch, 2N)``.
        """
        return self._siren(SirenPINNNambuFolded, 2 * self.problem.n_sites)

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the minimal Nambu folded-spectrum loss.

        Args:
            two_phase: The resolved schedule (unused).

        Returns:
            A :class:`~siren_lowest.NambuFSMLoss` for ``problem``.
        """
        del two_phase
        return NambuFSMLoss(self.problem)

    def adapt(self, model: torch.nn.Module) -> EigenpairModel:
        """Wrap the model in a :class:`~siren_lowest.RayleighEnergyAdapter`.

        Args:
            model: A model built by :meth:`build_model`.

        Returns:
            The adapter, returning the Rayleigh-quotient energy and ``psi``.
        """
        return RayleighEnergyAdapter(model, self.problem)


if __name__ == "__main__":
    from trainkit import train

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = Structural().smoke()
    run = train(preset, session=Quiet(), cpu=True)
    loss, mae = run.history["train_loss"], run.history["probe_e_mae"]
    print(
        f"{run.preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, E MAE {mae[-1]:.2e}"
    )
    assert len(loss) == 10 and loss[-1] < loss[0]
