"""The spectral convolution of the Fourier neural operators."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


@dataclass(frozen=True)
class ModeBasis(ABC):
    """How a spectral convolution's stored weights map onto the real-FFT bins.

    Attributes:
        n_modes: Number of stored weights per channel pair.
    """

    n_modes: int

    @abstractmethod
    def bin_weights(self, weight: torch.Tensor, length: int) -> torch.Tensor:
        """Complex weights for the real-FFT bins of a grid of ``length`` points.

        Args:
            weight: The stored weights, shape ``(in, out, n_modes, 2)`` as
                real and imaginary parts.
            length: Grid length ``L``.

        Returns:
            A complex ``(in, out, k)`` tensor for the first ``k`` bins.
        """


@dataclass(frozen=True)
class IndexBasis(ModeBasis):
    """One stored weight per retained FFT bin, shared by every grid length.

    Attributes:
        n_modes: Retained bins; a grid with fewer bins uses all of them.
    """

    def bin_weights(self, weight: torch.Tensor, length: int) -> torch.Tensor:
        """Return the first ``min(n_modes, L // 2 + 1)`` stored weights.

        Args:
            weight: The stored weights, shape ``(in, out, n_modes, 2)``.
            length: Grid length ``L``.

        Returns:
            A complex ``(in, out, k)`` tensor, ``k = min(n_modes, L // 2 + 1)``.
        """
        modes = min(self.n_modes, length // 2 + 1)
        return torch.view_as_complex(weight[:, :, :modes].contiguous())


@dataclass(frozen=True)
class WavenumberBasis(ModeBasis):
    """Weights at ``n_modes`` wavenumber nodes on ``[0, pi]``, interpolated.

    Attributes:
        n_modes: Wavenumber nodes, at least two.
    """

    def __post_init__(self) -> None:
        """Check the node table has an interval to interpolate over.

        Raises:
            ValueError: If ``n_modes`` is below two.
        """
        if self.n_modes < 2:
            raise ValueError("The wavenumber basis needs at least two nodes.")

    def bin_weights(self, weight: torch.Tensor, length: int) -> torch.Tensor:
        """Interpolate the node table linearly onto every bin of the grid.

        Args:
            weight: The stored weights, shape ``(in, out, n_modes, 2)``.
            length: Grid length ``L``.

        Returns:
            A complex ``(in, out, L // 2 + 1)`` tensor.
        """
        n_bins = length // 2 + 1
        # Bin j sits at k_j = 2 pi j / L; node m at kappa_m = m pi / (M - 1).
        nodes = self.n_modes - 1
        position = torch.arange(n_bins, device=weight.device, dtype=weight.dtype) * (
            2.0 * nodes / length
        )
        lower = position.floor().long().clamp(max=nodes - 1)
        frac = (position - lower.to(position.dtype))[:, None]
        # Interpolation as a fixed (n_bins, n_modes) matrix product: its
        # backward pass is a plain matmul, deterministic on every backend,
        # where indexing the weights by `lower` would scatter-add gradients.
        interp = (1.0 - frac) * F.one_hot(lower, self.n_modes).to(frac.dtype)
        interp = interp + frac * F.one_hot(lower + 1, self.n_modes).to(frac.dtype)
        interpolated = torch.einsum("iomc,jm->iojc", weight, interp)
        return torch.view_as_complex(interpolated.contiguous())


class SpectralConv1d(nn.Module):
    """Fourier-space linear operator with per-frequency complex weights.

    Attributes:
        basis: How the stored weights map onto the FFT bins.
        out_channels: Output channels.
        weight: Spectral weights as ``(in, out, n_modes, 2)`` real/imaginary
            parts.
        bias: Per-channel output bias, shape ``(out_channels, 1)``.
    """

    def __init__(self, in_channels: int, out_channels: int, basis: ModeBasis) -> None:
        """Initialise with the reference library's ``N(0, 2 / (in + out))`` weights.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            basis: Weight basis, which fixes the stored modes per channel pair.
        """
        super().__init__()
        self.out_channels = out_channels
        self.basis = basis
        std = math.sqrt(2.0 / (in_channels + out_channels))
        self.weight = nn.Parameter(
            std * torch.randn(in_channels, out_channels, basis.n_modes, 2)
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
            A complex ``(in, out, k)`` tensor for the first ``k`` bins, as the
            basis defines them.
        """
        return self.basis.bin_weights(self.weight, length)
