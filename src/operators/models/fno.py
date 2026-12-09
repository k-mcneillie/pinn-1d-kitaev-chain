"""The chiral Fourier neural operator over the site axis."""

from __future__ import annotations

import torch
from torch import nn

from ..layers import FNOStack1d, Padding
from ..params import split_params
from ..spectral import ModeBasis
from .fields import _end_channels, _grid_channel, _pair_from_output, _scalar_channels
from .fold import MuFold


class ChiralFNO1d(nn.Module):
    """Fourier neural operator on the chain's site axis, ``-> (u, v)``.

    Attributes:
        fold: Maps the network's pair to ``mu`` (the half of the ``mu`` axis
            the network represents).
        grid_embedding: Whether the grid coordinate is an input channel.
        mu_scale: Divides ``|mu|``.
        tie_reflection: Whether ``u = R v`` is imposed (one output channel).
        stack: The FNO body.
    """

    def __init__(
        self,
        *,
        basis: ModeBasis,
        padding: Padding,
        fold: MuFold,
        tie_reflection: bool,
        width: int = 64,
        n_layers: int = 4,
        local_kernel: int | None = 3,
        grid_embedding: bool = True,
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
        mu_scale: float = 4.0,
    ) -> None:
        """Initialise the lift, the Fourier blocks and the projection.

        Args:
            basis: Weight basis of every spectral convolution, which fixes the
                stored modes per block.
            padding: Rule for the zero padding per side.
            fold: Maps the network's pair to ``mu``; see
                :mod:`operators.models.fold`.
            tie_reflection: Predict ``v`` only and set ``u = R v``.
            width: Latent channel width.
            n_layers: Number of Fourier blocks.
            local_kernel: Kernel size of the local path, or ``None`` for the
                plain FNO block.
            grid_embedding: Append the grid coordinate as an input channel.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
        """
        super().__init__()
        self.fold = fold
        self.grid_embedding = grid_embedding
        self.mu_scale = mu_scale
        self.tie_reflection = tie_reflection
        self.stack = FNOStack1d(
            5 if grid_embedding else 4,
            1 if tie_reflection else 2,
            width=width,
            n_layers=n_layers,
            basis=basis,
            local_kernel=local_kernel,
            padding=padding,
            lifting_ratio=lifting_ratio,
            projection_ratio=projection_ratio,
            channel_mlp_expansion=channel_mlp_expansion,
        )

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
        out = self.stack(self.input_field(mu, pairing, n_sites))
        u, v = _pair_from_output(out, tie_reflection=self.tie_reflection)
        return self.fold(mu, u, v)


if __name__ == "__main__":
    from ..params import make_params
    from ..spectral import IndexBasis
    from .fold import fold_from_negative

    torch.manual_seed(0)
    model = ChiralFNO1d(
        basis=IndexBasis(6),
        padding=Padding(0.25, 8),
        fold=fold_from_negative,
        tie_reflection=False,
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
