"""The two-scale FNO: a chain-scale and a site-scale path."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..layers import FNOStack1d, Padding
from ..params import split_params
from ..spectral import IndexBasis, WavenumberBasis
from .fields import _end_channels, _grid_channel, _pair_from_output, _scalar_channels
from .fold import MuFold


@dataclass(frozen=True)
class ChainBranch:
    """The chain-scale path: the grid coordinate over the retained FFT bins.

    Attributes:
        n_modes: Retained FFT bins.
        padding: Padding rule, a fraction of ``N`` rounded up to whole sites.
    """

    n_modes: int = 16
    padding: Padding = Padding(0.25)


@dataclass(frozen=True)
class EdgeBranch:
    """The site-scale path: end indicators over wavenumber nodes.

    Attributes:
        n_modes: Wavenumber nodes on ``[0, pi]``.
        local_kernel: Kernel size of the local path, or ``None``.
        padding: Padding rule; a fixed padding of at least the kernel extent
            ``2 (n_modes - 1)`` keeps the ends from coupling through the FFT's
            wrap-around.
    """

    n_modes: int = 13
    local_kernel: int | None = 3
    padding: Padding = Padding(0.0, 24)


class TwoScaleFNO1d(nn.Module):
    """Two-coordinate FNO: a chain-scale and a site-scale branch, summed.

    Attributes:
        chain: The chain-scale :class:`~operators.layers.FNOStack1d`,
            or ``None``.
        edge: The site-scale :class:`~operators.layers.FNOStack1d`,
            or ``None``.
        mu_scale: Divides ``|mu|``.
        fold: Maps the network's pair to ``mu`` (the half of the ``mu`` axis
            the network represents).
        tie_reflection: Whether ``u = R v`` is imposed (one output channel).
    """

    def __init__(
        self,
        *,
        chain: ChainBranch | None,
        edge: EdgeBranch | None,
        fold: MuFold,
        tie_reflection: bool,
        width: int = 48,
        n_layers: int = 4,
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
        mu_scale: float = 4.0,
    ) -> None:
        """Initialise the branches.

        Args:
            chain: The chain-scale branch, or ``None`` to leave it out.
            edge: The site-scale branch, or ``None`` to leave it out.
            fold: Maps the network's pair to ``mu``; see
                :mod:`operators.models.fold`.
            tie_reflection: Predict ``v`` only and set ``u = R v``.
            width: Latent channel width of each branch.
            n_layers: Fourier blocks per branch.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.

        Raises:
            ValueError: If both branches are ``None``.
        """
        super().__init__()
        if chain is None and edge is None:
            raise ValueError("TwoScaleFNO1d needs at least one branch.")
        out_channels = 1 if tie_reflection else 2

        self.chain = (
            FNOStack1d(
                3,
                out_channels,
                width=width,
                n_layers=n_layers,
                basis=IndexBasis(chain.n_modes),
                local_kernel=None,
                padding=chain.padding,
                lifting_ratio=lifting_ratio,
                projection_ratio=projection_ratio,
                channel_mlp_expansion=channel_mlp_expansion,
            )
            if chain is not None
            else None
        )
        self.edge = (
            FNOStack1d(
                4,
                out_channels,
                width=width,
                n_layers=n_layers,
                basis=WavenumberBasis(edge.n_modes),
                local_kernel=edge.local_kernel,
                padding=edge.padding,
                lifting_ratio=lifting_ratio,
                projection_ratio=projection_ratio,
                channel_mlp_expansion=channel_mlp_expansion,
            )
            if edge is not None
            else None
        )
        self.mu_scale = mu_scale
        self.fold = fold
        self.tie_reflection = tie_reflection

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
            outputs["chain"] = self.chain(field)
        if self.edge is not None:
            field = torch.stack([*scalars, *_end_channels(mu, n_sites)], dim=1)
            outputs["edge"] = self.edge(field)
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
        return self.fold(mu, u, v)


if __name__ == "__main__":
    from ..params import make_params
    from .fold import fold_from_negative

    torch.manual_seed(0)
    model = TwoScaleFNO1d(
        chain=ChainBranch(),
        edge=EdgeBranch(padding=Padding(0.0, 8)),
        fold=fold_from_negative,
        tie_reflection=True,
        width=16,
        n_layers=2,
    )
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    for n_sites in (8, 13):  # one network, any chain length
        with torch.no_grad():
            u, v = model(make_params(mu, 0.5, n_sites))
        assert u.shape == v.shape == (5, n_sites)
        assert torch.allclose(u.norm(dim=1), torch.ones(5), atol=1e-5)
        assert torch.allclose(v.norm(dim=1), torch.ones(5), atol=1e-5)
    print(f"{type(model).__name__}: unit-norm (u, v) for N = 8 and N = 13")
