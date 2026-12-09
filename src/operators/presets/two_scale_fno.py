"""The two-scale FNO: a chain-scale and a site-scale Fourier path, summed."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..evaluation import OperatorCase
from ..layers import Padding
from ..models import ChainBranch, EdgeBranch, TwoScaleFNO1d
from .defaults import N_HELD_OUT
from .interface import OperatorPreset

#: The two-scale study's probe chains at ``pairing = 0.5 t``, with a far band.
TWO_SCALE_PROBE_CASES = (
    *(OperatorCase(n, 0.5, "train") for n in (12, 24, 32)),
    *(OperatorCase(n, 0.5, "held-out") for n in N_HELD_OUT),
    *(OperatorCase(n, 0.5, "extrapolation") for n in (48, 64)),
    OperatorCase(128, 0.5, "far"),
)


@dataclass(frozen=True, kw_only=True)
class TwoScaleFNO(OperatorPreset):
    """:class:`~operators.TwoScaleFNO1d` with both paths, or one for an ablation.

    ``TwoScaleFNO(edge=None)`` is the chain path alone and
    ``TwoScaleFNO(chain=None)`` the site path alone.

    Attributes:
        width: Latent channels of each path.
        n_layers: Fourier blocks per path.
        chain: The chain-scale path, or ``None`` to leave it out.
        edge: The site-scale path, or ``None`` to leave it out.
        tie_reflection: Whether ``u = R v`` is imposed.
    """

    name: str = "two_scale_fno"
    probe_cases: tuple[OperatorCase, ...] = TWO_SCALE_PROBE_CASES
    width: int = 48
    n_layers: int = 4
    chain: ChainBranch | None = ChainBranch()
    edge: EdgeBranch | None = EdgeBranch()
    tie_reflection: bool = True

    def build_operator(self) -> torch.nn.Module:
        """Build a :class:`~operators.TwoScaleFNO1d`.

        Returns:
            The untrained operator, returning unit-norm ``(u, v)``, each
            ``(batch, N)``.
        """
        return TwoScaleFNO1d(
            width=self.width,
            n_layers=self.n_layers,
            chain=self.chain,
            edge=self.edge,
            fold=self.fold,
            tie_reflection=self.tie_reflection,
        )


if __name__ == "__main__":
    from trainkit import train

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = TwoScaleFNO(
        width=16,
        n_layers=2,
        edge=EdgeBranch(padding=Padding(0.0, 8)),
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
