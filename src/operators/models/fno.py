"""The chiral Fourier neural operator over the site axis."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

from ..layers import FNOStack1d
from ..params import split_params
from .fields import _end_channels, _grid_channel, _pair_from_output, _scalar_channels
from .fold import Representation, apply_mu_fold

_LEGACY_FNO_PARTS = ("lifting", "blocks", "projection")


def _rename_legacy_fno_keys(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    *args: object,
) -> None:
    """Load-state-dict pre-hook: map the pre-:class:`FNOStack1d` key layout.

    :class:`ChiralFNO1d` once held its lift, blocks and projection directly
    (``lifting.*``, ``blocks.*``, ``projection.*``); they now sit in
    ``stack``. Checkpoints saved before the change load unchanged.
    """
    del module, args
    for key in list(state_dict):
        local = key[len(prefix) :]
        if key.startswith(prefix) and local.split(".")[0] in _LEGACY_FNO_PARTS:
            state_dict[f"{prefix}stack.{local}"] = state_dict.pop(key)


class ChiralFNO1d(nn.Module):
    """Fourier neural operator on the chain's site axis, ``-> (u, v)``.

    See README.md, Design notes: ChiralFNO1d.

    Attributes:
        width: Latent channel width.
        n_modes: Stored spectral weights per channel pair: retained bins for
            the index basis, wavenumber nodes on ``[0, pi]`` for the
            wavenumber basis.
        mode_basis: ``"index"`` or ``"wavenumber"``.
        represent: Half of the ``mu`` axis the network represents.
        grid_embedding: Whether the grid coordinate is an input channel.
        padding_fraction: Padding per side as a fraction of ``N``.
        min_padding: Lower bound on the padding per side, in sites.
        mu_scale: Divides ``|mu|``.
        tie_reflection: Whether ``u = R v`` is imposed (one output channel).
        stack: The FNO body.
    """

    def __init__(
        self,
        *,
        width: int = 64,
        n_layers: int = 4,
        n_modes: int = 16,
        local_kernel: int | None = 3,
        grid_embedding: bool = True,
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
        padding_fraction: float = 0.25,
        min_padding: int = 8,
        mu_scale: float = 4.0,
        mode_basis: Literal["index", "wavenumber"] = "index",
        represent: Representation = "positive",
        tie_reflection: bool = False,
    ) -> None:
        """Initialise the lift, the Fourier blocks and the projection.

        Args:
            width: Latent channel width.
            n_layers: Number of Fourier blocks.
            n_modes: Stored spectral weights per block (see the class
                attributes).
            local_kernel: Kernel size of the local path, or ``None`` for the
                plain FNO block.
            grid_embedding: Append the grid coordinate as an input channel.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
            padding_fraction: Padding per side as a fraction of ``N``.
            min_padding: Minimum padding per side, in sites.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
            mode_basis: Weight basis of every spectral convolution.
            represent: ``"positive"`` or ``"negative"``; see the module
                docstring.
            tie_reflection: Predict ``v`` only and set ``u = R v`` (see the
                module docstring).
        """
        super().__init__()
        self.width = width
        self.mode_basis = mode_basis
        self.represent: Representation = represent
        self.n_modes = n_modes
        self.grid_embedding = grid_embedding
        self.padding_fraction = padding_fraction
        self.min_padding = min_padding
        self.mu_scale = mu_scale
        self.tie_reflection = tie_reflection
        self.stack = FNOStack1d(
            5 if grid_embedding else 4,
            1 if tie_reflection else 2,
            width=width,
            n_layers=n_layers,
            n_modes=n_modes,
            local_kernel=local_kernel,
            mode_basis=mode_basis,
            lifting_ratio=lifting_ratio,
            projection_ratio=projection_ratio,
            channel_mlp_expansion=channel_mlp_expansion,
        )
        self.register_load_state_dict_pre_hook(_rename_legacy_fno_keys)

    def padding(self, n_sites: int) -> int:
        """Return the zero padding per side for a chain of ``n_sites`` sites.

        Args:
            n_sites: Chain length ``N``.

        Returns:
            The padding, in sites.
        """
        return max(math.ceil(self.padding_fraction * n_sites), self.min_padding)

    def input_field(
        self, mu: torch.Tensor, pairing: torch.Tensor, n_sites: int
    ) -> torch.Tensor:
        """Build the input field over the sites.

        Args:
            mu: Chemical potentials, shape ``(batch_size, 1)``.
            pairing: Pairings, shape ``(batch_size, 1)``.
            n_sites: Chain length ``N``.

        Returns:
            The field, shape ``(batch_size, channels, N)``.
        """
        channels = _scalar_channels(mu, pairing, n_sites, self.mu_scale)
        channels += _end_channels(mu, n_sites)
        if self.grid_embedding:
            channels.append(_grid_channel(mu, n_sites))
        return torch.stack(channels, dim=1)

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the singular pair for a parameter batch.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N``.

        Returns:
            ``(u, v)``, each of shape ``(batch_size, N)`` and unit norm.
        """
        mu, pairing, n_sites = split_params(params)
        out = self.stack(self.input_field(mu, pairing, n_sites), self.padding(n_sites))
        u, v = _pair_from_output(out, tie_reflection=self.tie_reflection)
        return apply_mu_fold(mu, u, v, represent=self.represent)


if __name__ == "__main__":
    from ..params import make_params

    torch.manual_seed(0)
    model = ChiralFNO1d(width=16, n_layers=2, n_modes=6)
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    for n_sites in (8, 13):  # one network, any chain length
        with torch.no_grad():
            u, v = model(make_params(mu, 0.5, n_sites))
        assert u.shape == v.shape == (5, n_sites)
        assert torch.allclose(u.norm(dim=1), torch.ones(5), atol=1e-5)
        assert torch.allclose(v.norm(dim=1), torch.ones(5), atol=1e-5)
    print(f"{type(model).__name__}: unit-norm (u, v) for N = 8 and N = 13")
