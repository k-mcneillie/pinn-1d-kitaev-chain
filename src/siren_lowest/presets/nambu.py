"""Model 2: the Nambu-basis FSM baseline, with a pinned-eigenstate term."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kitaev import EigenpairModel, FigureSpec
from trainkit import LoaderConfig, Loss, TwoPhaseConfig
from trainkit.sampling import SamplingRegion

from ..losses import PinnedFSMLoss
from ..models import RayleighEnergyAdapter, SirenPINN
from .interface import EigenpairPreset
from .loaders import FULL_REGIONS, full_domain_config


@dataclass(frozen=True, kw_only=True)
class Nambu(EigenpairPreset):
    """``SirenPINN`` with ``PinnedFSMLoss`` on the full domain ``[-4 t, 4 t]``.

    The pin weight anneals over the first two thirds of ``adam_epochs``. See
    README.md, Design notes: The four presets.
    """

    name: str = "nambu_baseline"
    figures: FigureSpec = FigureSpec(
        plot_label="FSM baseline",
        component_keys=("fsm", "var", "ph", "pin"),
        weight_key="pin_wt",
    )
    regions: tuple[SamplingRegion, ...] = FULL_REGIONS
    loaders: LoaderConfig = field(default_factory=full_domain_config)

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINN`` with ``2 * problem.n_sites`` outputs.

        Returns:
            The untrained model, returning ``psi`` of shape ``(batch, 2N)``.
        """
        return self._siren(SirenPINN, 2 * self.problem.n_sites)

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the pinned loss, its pin annealed over two thirds of AdamW.

        Args:
            two_phase: The resolved schedule; sets the anneal length.

        Returns:
            A :class:`~siren_lowest.PinnedFSMLoss` for ``problem``.
        """
        anneal = max(1, int(two_phase.adam_epochs * 2 / 3))
        return PinnedFSMLoss(self.problem, anneal_duration=anneal)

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

    run = train(Nambu().smoke(), session=Quiet(), cpu=True)
    loss, mae = run.history["train_loss"], run.history["probe_e_mae"]
    print(
        f"{run.preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, E MAE {mae[-1]:.2e}"
    )
    assert len(loss) == 10 and loss[-1] < loss[0]
