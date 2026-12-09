"""The Fourier neural operator over the site axis, by FFT bin or by wavenumber."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..layers import Padding
from ..models import ChiralFNO1d
from ..spectral import IndexBasis, ModeBasis
from .interface import OperatorPreset


@dataclass(frozen=True, kw_only=True)
class FNO(OperatorPreset):
    """:class:`~operators.ChiralFNO1d` at the study's width and depth.

    The defaults are the reference FNO; ``FNO(basis=WavenumberBasis(33),
    grid_embedding=False)`` is FNO-k.

    Attributes:
        width: Latent channels.
        n_layers: Fourier blocks.
        basis: How the spectral weights are indexed, and how many are stored.
        local_kernel: Width of the local convolution, or ``None`` for none.
        padding: Rule for the zero padding per side of the latent field.
        grid_embedding: Whether the grid coordinate ``n / (N - 1)`` is an input.
        tie_reflection: Whether ``u = R v`` is imposed.
    """

    name: str = "fno"
    width: int = 64
    n_layers: int = 4
    basis: ModeBasis = IndexBasis(16)
    local_kernel: int | None = 3
    padding: Padding = Padding(0.25, 8)
    grid_embedding: bool = True
    tie_reflection: bool = False

    def build_operator(self) -> torch.nn.Module:
        """Build a :class:`~operators.ChiralFNO1d`.

        Returns:
            The untrained operator, returning unit-norm ``(u, v)``, each
            ``(batch, N)``.
        """
        return ChiralFNO1d(
            width=self.width,
            n_layers=self.n_layers,
            basis=self.basis,
            local_kernel=self.local_kernel,
            padding=self.padding,
            grid_embedding=self.grid_embedding,
            fold=self.fold,
            tie_reflection=self.tie_reflection,
        )


if __name__ == "__main__":
    from trainkit import train

    from ..evaluation import OperatorCase

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = FNO(
        width=16,
        n_layers=2,
        basis=IndexBasis(8),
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
