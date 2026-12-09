"""SIREN-based PINN in the Majorana (chiral) basis for the Kitaev chain."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from trainkit.nn import init_siren_head_, siren_backbone

from ._input import validate_mu_batch


class SirenPINNChiral(nn.Module):
    """SIREN surrogate for the smallest singular triple of the chiral block.

    Attributes:
        net: Shared SIREN feature-extraction network.
        psi_head: Linear projection producing the concatenated
            ``(u, v)`` prediction of width ``2 * n_sites``.
        D: Buffer holding ``(-1)^n``, used for the ``mu -> -mu`` fold.
    """

    D: torch.Tensor

    def __init__(
        self,
        n_sites: int,
        *,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the chiral-basis SIREN PINN.

        Args:
            n_sites: Number of physical lattice sites, ``N``.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden SIREN
                layer (the first layer always uses ``30.0``).
            input_scale: Divides ``|mu|`` before it reaches the first SIREN
                layer; the default ``4.0`` matches the ``[0, 4 t]`` domain.
        """
        super().__init__()

        self.n_sites = n_sites
        self.input_scale = input_scale

        self.net = siren_backbone(1, hidden_features, hidden_layers, hidden_omega_0)

        # Single head producing the concatenated (u, v) singular pair.
        self.psi_head = nn.Linear(hidden_features, 2 * self.n_sites)
        init_siren_head_(self.psi_head, hidden_omega_0)

        signs = torch.tensor(
            [(-1.0) ** n for n in range(self.n_sites)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("D", signs)

    def _predict_unfolded_pair(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two raw head halves before reflection or normalisation."""
        head_output: torch.Tensor = self.psi_head(self.net(x / self.input_scale))
        u, v = head_output.chunk(2, dim=-1)
        return u, v

    @staticmethod
    def _normalise_pair(
        u: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalise along the site axis.

        Returns:
            The independently normalised vectors ``(u, v)``.
        """
        return (
            F.normalize(u, p=2, dim=1, eps=1e-12),
            F.normalize(v, p=2, dim=1, eps=1e-12),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the candidate singular pair ``(u, v)`` of ``h(mu)``.

        Only ``|mu|`` is passed through the SIREN backbone; the exact
        ``mu -> -mu`` transform ``u -> -D u``, ``v -> D v`` is applied
        row-wise wherever ``mu < 0``. Each half is divided by the greater
        of its row norm and ``1e-12``.

        Args:
            x: Input tensor of chemical-potential values, shape
                ``(batch_size, 1)``. Values may be negative.

        Returns:
            A tuple ``(u, v)``, each of shape ``(batch_size, n_sites)``.

        Raises:
            ValueError: If the input shape differs from ``(batch_size, 1)``.
        """
        validate_mu_batch(x)
        is_negative = x < 0
        u, v = self._normalise_pair(*self._predict_unfolded_pair(x.abs()))

        # Chemical-potential reflection: h(-mu) = -D h(mu) D, hence
        # u(-mu) = -D u(mu) and v(-mu) = D v(mu).
        u = torch.where(is_negative, -self.D * u, u)
        v = torch.where(is_negative, self.D * v, v)

        return u, v
