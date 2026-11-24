"""The two-scale FNO: a chain-scale and a site-scale path."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

from ..layers import FNOStack1d
from ..params import split_params
from .fields import _end_channels, _grid_channel, _pair_from_output, _scalar_channels
from .fold import Representation, apply_mu_fold


class TwoScaleFNO1d(nn.Module):
    """Two-coordinate FNO: a chain-scale and a site-scale branch, summed.

    See README.md, Design notes: TwoScaleFNO1d.

    Attributes:
        chain: The chain-scale :class:`~operators.layers.FNOStack1d`,
            or ``None``.
        edge: The site-scale :class:`~operators.layers.FNOStack1d`,
            or ``None``.
        chain_padding_fraction: Chain-branch padding per side, as a fraction
            of ``N``.
        edge_padding: Site-branch padding per side, in sites.
        mu_scale: Divides ``|mu|``.
        represent: Half of the ``mu`` axis the network represents.
        tie_reflection: Whether ``u = R v`` is imposed (one output channel).
    """

    def __init__(
        self,
        *,
        width: int = 48,
        n_layers: int = 4,
        chain: bool = True,
        edge: bool = True,
        chain_n_modes: int = 16,
        chain_padding_fraction: float = 0.25,
        edge_n_modes: int = 13,
        edge_local_kernel: int | None = 3,
        edge_padding: int = 24,
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
        mu_scale: float = 4.0,
        represent: Representation = "negative",
        tie_reflection: bool = True,
    ) -> None:
        """Initialise the branches.

        Args:
            width: Latent channel width of each branch.
            n_layers: Fourier blocks per branch.
            chain: Build the chain-scale branch.
            edge: Build the site-scale branch.
            chain_n_modes: Retained FFT bins of the chain branch.
            chain_padding_fraction: Chain-branch padding per side as a
                fraction of ``N``, rounded up to whole sites.
            edge_n_modes: Wavenumber nodes on ``[0, pi]`` of the site branch.
            edge_local_kernel: Kernel size of the site branch's local path,
                or ``None``.
            edge_padding: Site-branch padding per side, in sites; at least
                the kernel extent ``2 (edge_n_modes - 1)`` keeps the ends
                from coupling through the FFT's wrap-around.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
            represent: ``"positive"`` or ``"negative"``; see the module
                docstring.
            tie_reflection: Predict ``v`` only and set ``u = R v``.

        Raises:
            ValueError: If both branches are switched off.
        """
        super().__init__()
        if not (chain or edge):
            raise ValueError("TwoScaleFNO1d needs at least one branch.")
        out_channels = 1 if tie_reflection else 2

        def _branch(
            in_channels: int,
            n_modes: int,
            local_kernel: int | None,
            mode_basis: Literal["index", "wavenumber"],
        ) -> FNOStack1d:
            return FNOStack1d(
                in_channels,
                out_channels,
                width=width,
                n_layers=n_layers,
                n_modes=n_modes,
                local_kernel=local_kernel,
                mode_basis=mode_basis,
                lifting_ratio=lifting_ratio,
                projection_ratio=projection_ratio,
                channel_mlp_expansion=channel_mlp_expansion,
            )

        self.chain = _branch(3, chain_n_modes, None, "index") if chain else None
        self.edge = (
            _branch(4, edge_n_modes, edge_local_kernel, "wavenumber") if edge else None
        )
        self.chain_padding_fraction = chain_padding_fraction
        self.edge_padding = edge_padding
        self.mu_scale = mu_scale
        self.represent: Representation = represent
        self.tie_reflection = tie_reflection

    def chain_padding(self, n_sites: int) -> int:
        """Return the chain-branch padding per side for ``n_sites`` sites.

        Args:
            n_sites: Chain length ``N``.

        Returns:
            The padding, in sites.
        """
        return math.ceil(self.chain_padding_fraction * n_sites)

    def branch_outputs(self, params: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the raw output field of each active branch, before the sum.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N``.

        Returns:
            ``{"chain": ..., "edge": ...}`` for the active branches, each of
            shape ``(batch_size, 1 or 2, N)``. The fields are those of the
            represented half of the ``mu`` axis (no reflection applied).
        """
        mu, pairing, n_sites = split_params(params)
        scalars = _scalar_channels(mu, pairing, n_sites, self.mu_scale)
        outputs = {}
        if self.chain is not None:
            field = torch.stack([*scalars, _grid_channel(mu, n_sites)], dim=1)
            outputs["chain"] = self.chain(field, self.chain_padding(n_sites))
        if self.edge is not None:
            field = torch.stack([*scalars, *_end_channels(mu, n_sites)], dim=1)
            outputs["edge"] = self.edge(field, self.edge_padding)
        return outputs

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the singular pair for a parameter batch.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N``.

        Returns:
            ``(u, v)``, each of shape ``(batch_size, N)`` and unit norm.
        """
        mu = params[:, 0:1]
        out = torch.stack(list(self.branch_outputs(params).values())).sum(dim=0)
        u, v = _pair_from_output(out, tie_reflection=self.tie_reflection)
        return apply_mu_fold(mu, u, v, represent=self.represent)


if __name__ == "__main__":
    from ..params import make_params

    torch.manual_seed(0)
    model = TwoScaleFNO1d(width=16, n_layers=2, edge_padding=8)
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    for n_sites in (8, 13):  # one network, any chain length
        with torch.no_grad():
            u, v = model(make_params(mu, 0.5, n_sites))
        assert u.shape == v.shape == (5, n_sites)
        assert torch.allclose(u.norm(dim=1), torch.ones(5), atol=1e-5)
        assert torch.allclose(v.norm(dim=1), torch.ones(5), atol=1e-5)
    print(f"{type(model).__name__}: unit-norm (u, v) for N = 8 and N = 13")
