"""One-dimensional Fourier neural operator layers.

The layout mirrors the defaults of the reference implementation,
``neuraloperator`` (``neuralop.models.FNO`` and ``neuralop.layers``), so that
the model built from these layers is a standard FNO rather than a
project-specific variant:

- lifting and projection are two-layer pointwise :class:`ChannelMLP` maps
  whose hidden width is twice the latent width;
- each :class:`FNOBlock1d` computes ``spectral conv + linear 1x1 skip``,
  a GELU, then a pointwise :class:`ChannelMLP` (expansion ``0.5``) added to
  a :class:`SoftGating` skip of the block input, then a GELU; the two
  activations are dropped on the last block;
- spectral convolutions use ``norm="forward"`` FFTs, so a retained Fourier
  coefficient has the same scale at every grid length.

One convention differs in form: ``n_modes`` here counts the retained
real-FFT bins, zero frequency included. The reference library's ``n_modes``
counts all modes and keeps ``n_modes // 2 + 1`` bins, so ``n_modes = 16``
here corresponds to about ``30`` there.

:class:`SpectralConv1d` also offers a second weight basis,
``mode_basis="wavenumber"``, for operators applied to grids of different
length at fixed spacing (here, chains of different ``N``). The library's
weights are indexed by FFT bin, and bin ``j`` of a grid of length ``L`` is
the wavenumber ``2 pi j / L``; a weight therefore means a different physical
wavenumber on every grid, and a fixed number of bins covers a band that
narrows as the grid grows. The wavenumber basis stores the weights on a fixed
grid of wavenumbers in ``[0, pi]`` and interpolates them to each grid's bins,
so the layer is the same translation-equivariant convolution, defined in
site units, at every length.

One addition follows Liu-Schaffer et al. (ICML 2024), who pair the global
Fourier kernel with a local one: an optional kernel-3 ``Conv1d`` summed
with the spectral and skip paths. For the Kitaev chain it matches the
nearest-neighbour operator ``h`` and resolves the Majorana edge decay, whose
length is fixed in sites, which the low Fourier modes alone cannot.

The spectral weights are stored as real tensors with a trailing ``(re, im)``
axis and viewed as complex in the forward pass, so optimiser state and
gradient clipping see ordinary real parameters on every backend.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


class ChannelMLP(nn.Module):
    """Pointwise multi-layer perceptron over the channel axis.

    ``(batch, in_channels, length) -> (batch, out_channels, length)`` with
    1x1 convolutions and a GELU between layers (none after the last).

    Attributes:
        layers: The 1x1 convolutions, applied in order.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_layers: int = 2,
    ) -> None:
        """Initialise the MLP.

        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            hidden_channels: Width of every hidden layer.
            n_layers: Number of 1x1 convolutions, at least one.
        """
        super().__init__()
        widths = [in_channels] + [hidden_channels] * (n_layers - 1) + [out_channels]
        self.layers = nn.ModuleList(
            nn.Conv1d(widths[i], widths[i + 1], kernel_size=1) for i in range(n_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP at every grid point."""
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = F.gelu(x)
        return x


class SoftGating(nn.Module):
    """Learned per-channel scaling, the default channel-MLP skip.

    Attributes:
        weight: Per-channel gain, shape ``(1, channels, 1)``, initialised to
            one so the skip starts as the identity.
    """

    def __init__(self, channels: int) -> None:
        """Initialise the gate at the identity.

        Args:
            channels: Number of channels gated.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale each channel by its learned gain."""
        return self.weight * x


class SpectralConv1d(nn.Module):
    """Fourier-space linear operator with per-frequency complex weights.

    ``y = irfft(W . rfft(x)) + b`` on a grid of length ``L``, with ``W`` a
    complex ``(in_channels, out_channels)`` matrix per frequency. Two bases
    for ``W``:

    - ``mode_basis="index"`` (the reference library's): ``n_modes`` weights,
      one per real-FFT bin ``j < n_modes``; higher bins are dropped. On a
      grid with fewer than ``n_modes`` bins only the first ones are used.
    - ``mode_basis="wavenumber"``: ``n_modes`` weights at the equally spaced
      wavenumbers ``kappa_m = m pi / (n_modes - 1)``. Every bin
      ``j = 0, ..., L // 2`` is used, with the weight linearly interpolated
      to its wavenumber ``k_j = 2 pi j / L``. A weight then means the same
      physical wavenumber on every grid. On ``L = 2 (n_modes - 1)`` the bins
      fall on the nodes and the two bases coincide.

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


class FNOBlock1d(nn.Module):
    """One Fourier layer in the reference post-activation form.

    ``x -> act(K x + W x [+ C x]) -> act(MLP(.) + G x)``, with ``K`` the
    :class:`SpectralConv1d`, ``W`` a bias-free 1x1 convolution, ``C`` the
    optional local convolution, ``G`` a :class:`SoftGating` skip of the block
    input and ``act`` a GELU that is dropped when ``last`` is set.

    Attributes:
        spectral: The global Fourier kernel.
        skip: The linear 1x1 skip.
        local: The optional kernel-``local_kernel`` convolution, or ``None``.
        channel_mlp: The pointwise channel MLP.
        mlp_skip: The soft-gating skip around ``channel_mlp``.
        last: Whether this is the final block (no activations).
    """

    def __init__(
        self,
        channels: int,
        n_modes: int,
        *,
        channel_mlp_expansion: float = 0.5,
        local_kernel: int | None = 3,
        mode_basis: Literal["index", "wavenumber"] = "index",
        last: bool = False,
    ) -> None:
        """Initialise the block.

        Args:
            channels: Width of the latent field, in and out.
            n_modes: Stored spectral weights per channel pair (see
                :class:`SpectralConv1d`).
            channel_mlp_expansion: Hidden width of the channel MLP as a
                fraction of ``channels``.
            local_kernel: Odd kernel size of the local convolution, or
                ``None`` for the plain FNO block.
            mode_basis: Weight basis of the spectral convolution.
            last: Drop both activations, as the reference model does on its
                final block.
        """
        super().__init__()
        self.spectral = SpectralConv1d(
            channels, channels, n_modes, mode_basis=mode_basis
        )
        self.skip = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.local = (
            nn.Conv1d(
                channels, channels, kernel_size=local_kernel, padding=local_kernel // 2
            )
            if local_kernel is not None
            else None
        )
        hidden = max(1, round(channels * channel_mlp_expansion))
        self.channel_mlp = ChannelMLP(channels, channels, hidden)
        self.mlp_skip = SoftGating(channels)
        self.last = last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block to a ``(batch, channels, length)`` field."""
        gated = self.mlp_skip(x)
        y: torch.Tensor = self.spectral(x) + self.skip(x)
        if self.local is not None:
            y = y + self.local(x)
        if not self.last:
            y = F.gelu(y)
        y = self.channel_mlp(y) + gated
        if not self.last:
            y = F.gelu(y)
        return y


class FNOStack1d(nn.Module):
    """Lift, Fourier blocks and projection over a zero-padded grid.

    The reference FNO body as one module: a :class:`ChannelMLP` lift,
    ``n_layers`` :class:`FNOBlock1d` blocks (the last without activations)
    and a :class:`ChannelMLP` projection. The latent field is zero-padded by
    ``padding`` points per side after the lift and cropped back before the
    projection; the padding is an argument of the forward pass, so the
    caller sets the rule (a fixed number of points, or a fraction of the
    grid).

    Attributes:
        lifting: The lifting channel MLP.
        blocks: The Fourier blocks.
        projection: The projection channel MLP.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        width: int,
        n_layers: int,
        n_modes: int,
        local_kernel: int | None,
        mode_basis: Literal["index", "wavenumber"],
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
    ) -> None:
        """Initialise the stack.

        Args:
            in_channels: Channels of the input field.
            out_channels: Channels of the output field.
            width: Latent channel width.
            n_layers: Number of Fourier blocks.
            n_modes: Stored spectral weights per block (see
                :class:`SpectralConv1d`).
            local_kernel: Kernel size of each block's local path, or
                ``None``.
            mode_basis: Weight basis of every spectral convolution.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
        """
        super().__init__()
        self.lifting = ChannelMLP(in_channels, width, round(lifting_ratio * width))
        self.blocks = nn.ModuleList(
            FNOBlock1d(
                width,
                n_modes,
                channel_mlp_expansion=channel_mlp_expansion,
                local_kernel=local_kernel,
                mode_basis=mode_basis,
                last=index == n_layers - 1,
            )
            for index in range(n_layers)
        )
        self.projection = ChannelMLP(
            width, out_channels, round(projection_ratio * width)
        )

    def forward(self, field: torch.Tensor, padding: int) -> torch.Tensor:
        """Map a ``(batch, in_channels, L)`` field to ``(batch, out_channels, L)``.

        Args:
            field: The input field.
            padding: Zero padding per side of the latent field, in grid
                points.

        Returns:
            The output field on the original ``L`` points.
        """
        length = field.shape[-1]
        x = F.pad(self.lifting(field), (padding, padding))
        for block in self.blocks:
            x = block(x)
        out: torch.Tensor = self.projection(x[:, :, padding : padding + length])
        return out
