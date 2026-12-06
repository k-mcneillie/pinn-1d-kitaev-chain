"""Ablation control: the chiral preset with the structural model's symmetrised fold."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kitaev import FigureSpec
from trainkit import TwoPhaseConfig

from ..models import SirenPINNChiralSymmetrised
from .chiral import Chiral
from .defaults import study_two_phase


@dataclass(frozen=True, kw_only=True)
class ChiralSymmetrised(Chiral):
    """``SirenPINNChiralSymmetrised`` with ``ChiralFSMLoss``, matched to ``Structural``.

    An ablation control, not a study model: the fold, sampling and AdamW
    budget are ``Structural``'s, so the basis is the one difference. See
    README.md, Design notes: The fold-matched chiral control.
    """

    name: str = "chiral_symmetrised"
    figures: FigureSpec = FigureSpec(
        plot_label="chiral PINN (symmetrised fold)",
        component_keys=("fsm", "var", "lam_mean"),
        structural_fold=True,
        fsm_floor_factor=2.0,
        basis="chiral",
    )
    two_phase: TwoPhaseConfig = field(default_factory=study_two_phase)

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINNChiralSymmetrised`` for ``problem.n_sites`` sites.

        Returns:
            The untrained model, returning ``(u, v)``, each ``(batch, N)``.

        Raises:
            ValueError: If ``problem.n_sites`` is odd.
        """
        return self._siren(SirenPINNChiralSymmetrised, self.problem.n_sites)


if __name__ == "__main__":
    from trainkit import train

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    run = train(ChiralSymmetrised().smoke(), session=Quiet(), cpu=True)
    loss, mae = run.history["train_loss"], run.history["probe_e_mae"]
    print(
        f"{run.preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, E MAE {mae[-1]:.2e}"
    )
    assert len(loss) == 10 and loss[-1] < loss[0]
