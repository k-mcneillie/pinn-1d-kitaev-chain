"""The DeepONet: a SIREN branch over the parameters, a gated trunk over the sites."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..models import ChiralDeepONet
from .interface import OperatorPreset


@dataclass(frozen=True, kw_only=True)
class DeepONet(OperatorPreset):
    """:class:`~operators.ChiralDeepONet` at the study's size.

    See README.md, Design notes: The presets.

    Attributes:
        n_basis: Trunk basis functions, ``p``.
        branch_hidden: Width of the branch SIREN.
        branch_layers: Hidden SIREN layers after the first.
        trunk_hidden: Width of the trunk modified MLP.
        trunk_layers: Gated hidden layers of the trunk.
        n_ref: Reference chain length that scales ``N`` and the end distances.
    """

    name: str = "deeponet"
    n_basis: int = 64
    branch_hidden: int = 64
    branch_layers: int = 3
    trunk_hidden: int = 64
    trunk_layers: int = 3
    n_ref: int = 32

    def build_operator(self) -> torch.nn.Module:
        """Build a :class:`~operators.ChiralDeepONet`.

        Returns:
            The untrained operator, returning unit-norm ``(u, v)``, each
            ``(batch, N)``.
        """
        return ChiralDeepONet(
            n_basis=self.n_basis,
            branch_hidden=self.branch_hidden,
            branch_layers=self.branch_layers,
            trunk_hidden=self.trunk_hidden,
            trunk_layers=self.trunk_layers,
            n_ref=self.n_ref,
            represent=self.represent,
        )


if __name__ == "__main__":
    from trainkit import train

    from ..evaluation import OperatorCase
    from .config import Supervised

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = DeepONet(
        n_basis=16,
        objective=Supervised(label_pool_size=256),
        probe_cases=(OperatorCase(12, 0.5),),
    )
    run = train(
        preset,
        session=Quiet(),
        cpu=True,
        adam_epochs=6,
        batch_size=128,
        steps_per_epoch=2,
    )
    loss, rel_l2 = run.history["train_loss"], run.history["probe_train_rel_l2"]
    print(
        f"{run.preset.name}: loss {loss[0]:.2e} -> {loss[-1]:.2e}, "
        f"rel L2 {rel_l2[-1]:.2e}"
    )
    assert len(loss) == 6 and loss[-1] < loss[0]
