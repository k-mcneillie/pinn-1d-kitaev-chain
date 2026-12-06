"""The spectral convolution of the Fourier neural operators."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


class SpectralConv1d(nn.Module):
    """Fourier-space linear operator with per-frequency complex weights.

    See README.md, Design notes: SpectralConv1d.

    Attributes:
        n_modes: Number of stored weights per channel pair: retained bins
            (``"index"``) or wavenumber nodes on ``[0, pi]``
            (``"wavenumber"``).
        mode_basis: ``"index"`` or ``"wavenumber"``.
        weight: Spectral weights as ``(in, out, n_modes, 2)`` real/imaginary
            parts.
        bias: Per-channel output bias, shape ``(out_channels, 1)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes: int,
        *,
        mode_basis: Literal["index", "wavenumber"] = "index",
    ) -> None:
        """Initialise with the reference library's ``N(0, 2 / (in + out))`` weights.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            n_modes: Stored weights per channel pair; see the class
                docstring. At least two for the wavenumber basis.
            mode_basis: ``"index"`` or ``"wavenumber"``.

        Raises:
            ValueError: For an unknown ``mode_basis``, or fewer than two
                wavenumber nodes.
        """
        super().__init__()
        if mode_basis not in ("index", "wavenumber"):
            raise ValueError(f"Unknown mode_basis {mode_basis!r}.")
        if mode_basis == "wavenumber" and n_modes < 2:
            raise ValueError("The wavenumber basis needs at least two nodes.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_modes = n_modes
        self.mode_basis = mode_basis
        std = math.sqrt(2.0 / (in_channels + out_channels))
        self.weight = nn.Parameter(
            std * torch.randn(in_channels, out_channels, n_modes, 2)
        )
        self.bias = nn.Parameter(std * torch.randn(out_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the spectral convolution.

        Args:
            x: Input of shape ``(batch, in_channels, length)``.

        Returns:
            Output of shape ``(batch, out_channels, length)``.
        """
        length = x.shape[-1]
        x_ft = torch.fft.rfft(x, norm="forward")
        weight = self.bin_weights(length)
        modes = weight.shape[-1]
        out_ft = x_ft.new_zeros(x.shape[0], self.out_channels, x_ft.shape[-1])
        out_ft[:, :, :modes] = torch.einsum("bix,iox->box", x_ft[:, :, :modes], weight)
        out: torch.Tensor = torch.fft.irfft(out_ft, n=length, norm="forward")
        return out + self.bias

    def bin_weights(self, length: int) -> torch.Tensor:
        """Complex weights for the real-FFT bins of a grid of ``length`` points.

        Args:
            length: Grid length ``L``.

        Returns:
            A complex ``(in, out, k)`` tensor for the first ``k`` bins:
            ``k = min(n_modes, L // 2 + 1)`` for the index basis and
            ``L // 2 + 1`` for the wavenumber basis.
        """
        n_bins = length // 2 + 1
        if self.mode_basis == "index":
            modes = min(self.n_modes, n_bins)
            return torch.view_as_complex(self.weight[:, :, :modes].contiguous())
        # Bin j sits at k_j = 2 pi j / L; node m at kappa_m = m pi / (M - 1).
        nodes = self.n_modes - 1
        position = torch.arange(
            n_bins, device=self.weight.device, dtype=self.weight.dtype
        ) * (2.0 * nodes / length)
        lower = position.floor().long().clamp(max=nodes - 1)
        frac = (position - lower.to(position.dtype))[:, None]
        # Interpolation as a fixed (n_bins, n_modes) matrix product: its
        # backward pass is a plain matmul, deterministic on every backend,
        # where indexing the weights by `lower` would scatter-add gradients.
        interp = (1.0 - frac) * F.one_hot(lower, self.n_modes).to(frac.dtype)
        interp = interp + frac * F.one_hot(lower + 1, self.n_modes).to(frac.dtype)
        interpolated = torch.einsum("iomc,jm->iojc", self.weight, interp)
        return torch.view_as_complex(interpolated.contiguous())
