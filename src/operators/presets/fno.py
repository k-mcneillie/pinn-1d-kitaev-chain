"""The Fourier neural operator over the site axis, by FFT bin or by wavenumber."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ..models import ChiralFNO1d
from .interface import OperatorPreset


@dataclass(frozen=True, kw_only=True)
class FNO(OperatorPreset):
    """:class:`~operators.ChiralFNO1d` at the study's width and depth.

    The defaults are the reference FNO; ``FNO(n_modes=33,
    mode_basis="wavenumber", grid_embedding=False)`` is FNO-k. See README.md,
    Design notes: The presets.

    Attributes:
        width: Latent channels.
        n_layers: Fourier blocks.
        n_modes: Retained real-FFT bins, or wavenumber nodes.
        local_kernel: Width of the local convolution, or ``None`` for none.
        mode_basis: How the spectral weights are indexed.
        grid_embedding: Whether the grid coordinate ``n / (N - 1)`` is an input.
    """

    name: str = "fno"
    width: int = 64
    n_layers: int = 4
    n_modes: int = 16
    local_kernel: int | None = 3
    mode_basis: Literal["index", "wavenumber"] = "index"
    grid_embedding: bool = True

    def build_operator(self) -> torch.nn.Module:
        """Build a :class:`~operators.ChiralFNO1d`.

        Returns:
            The untrained operator, returning unit-norm ``(u, v)``, each
            ``(batch, N)``.
        """
        return ChiralFNO1d(
            width=self.width,
            n_layers=self.n_layers,
            n_modes=self.n_modes,
            local_kernel=self.local_kernel,
            mode_basis=self.mode_basis,
            grid_embedding=self.grid_embedding,
            represent=self.represent,
        )


if __name__ == "__main__":
    from trainkit import train

    from ..evaluation import OperatorCase

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    preset = FNO(width=16, n_layers=2, n_modes=8, probe_cases=(OperatorCase(12, 0.5),))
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
