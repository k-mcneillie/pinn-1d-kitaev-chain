"""One-dimensional Fourier neural operator layers.

See README.md, Design notes: The FNO layers.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from .spectral import SpectralConv1d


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
        """Apply the MLP at every grid point.

        Args:
            x: Field of shape ``(batch, channels, length)``.

        Returns:
            The transformed field, shape ``(batch, out_channels, length)``.
        """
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
        """Scale each channel by its learned gain.

        Args:
            x: Field of shape ``(batch, channels, length)``.

        Returns:
            The scaled field, the same shape.
        """
        return self.weight * x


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
        """Apply the block to a field.

        Args:
            x: Field of shape ``(batch, channels, length)``.

        Returns:
            The block's output field, the same shape.
        """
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

    See README.md, Design notes: FNOStack1d.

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
