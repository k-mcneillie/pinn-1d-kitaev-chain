"""The two-scale FNO: a chain-scale and a site-scale Fourier path, summed."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..evaluation import OperatorCase
from ..models import TwoScaleFNO1d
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

    ``TwoScaleFNO(edge=False)`` is the chain path alone and
    ``TwoScaleFNO(chain=False)`` the site path alone. See README.md, Design
    notes: The presets.

    Attributes:
        width: Latent channels of each path.
        n_layers: Fourier blocks per path.
        chain: Whether the chain-scale path is built.
        edge: Whether the site-scale path is built.
        chain_n_modes: Retained FFT bins of the chain path.
        chain_padding_fraction: Chain-path padding, as a fraction of ``N``.
        edge_n_modes: Wavenumber nodes of the site path.
        edge_local_kernel: Local convolution width of the site path, or
            ``None`` for none.
        edge_padding: Site-path padding per side, in sites.
        tie_reflection: Whether ``u = R v`` is imposed.
    """

    name: str = "two_scale_fno"
    probe_cases: tuple[OperatorCase, ...] = TWO_SCALE_PROBE_CASES
    width: int = 48
    n_layers: int = 4
    chain: bool = True
    edge: bool = True
    chain_n_modes: int = 16
    chain_padding_fraction: float = 0.25
    edge_n_modes: int = 13
    edge_local_kernel: int | None = 3
    edge_padding: int = 24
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
            chain_n_modes=self.chain_n_modes,
            chain_padding_fraction=self.chain_padding_fraction,
            edge_n_modes=self.edge_n_modes,
            edge_local_kernel=self.edge_local_kernel,
            edge_padding=self.edge_padding,
            represent=self.represent,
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
        edge_padding=8,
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
