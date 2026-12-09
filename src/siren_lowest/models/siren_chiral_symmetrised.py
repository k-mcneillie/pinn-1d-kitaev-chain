"""The chiral SIREN with the structural model's symmetrised fold (ablation control)."""

from __future__ import annotations

import torch

from ._input import validate_mu_batch
from .siren_chiral import SirenPINNChiral


class SirenPINNChiralSymmetrised(SirenPINNChiral):
    """``SirenPINNChiral`` with a smooth symmetrised fold in place of the ``|mu|`` one.

    Uses the inherited layers with a two-evaluation ``mu -> -mu`` fold whose
    reflection depends on the parity of ``N``.

    Attributes:
        net: Shared SIREN feature-extraction network.
        psi_head: Linear projection producing the concatenated raw
            ``(u, v)`` of width ``2 * n_sites``.
        D: Buffer holding ``(-1)^n``, used to apply the reflection ``R_N``.
        u_sign: The sign ``(-1)^(N + 1)`` that ``R_N`` puts on ``D u``:
            ``-1`` for even ``N``, ``+1`` for odd ``N``.
    """

    def __init__(
        self,
        n_sites: int,
        *,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the symmetrised chiral-basis SIREN PINN.

        Args:
            n_sites: Number of physical lattice sites, ``N``.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden SIREN
                layer (the first layer always uses ``30.0``).
            input_scale: Divides the signed ``mu`` before it reaches the first
                SIREN layer; the default ``4.0`` matches ``|mu| <= 4 t``.
        """
        super().__init__(
            n_sites,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            hidden_omega_0=hidden_omega_0,
            input_scale=input_scale,
        )
        self.u_sign = 1.0 if n_sites % 2 else -1.0

    def _reflect(
        self, u: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the reflection ``R_N(u, v) = ((-1)^(N + 1) D u, D v)``.

        Args:
            u: Left vectors, shape ``(batch_size, n_sites)``.
            v: Right vectors, shape ``(batch_size, n_sites)``.

        Returns:
            ``R_N(u, v)``, two tensors of the input shapes.
        """
        return self.u_sign * self.D * u, self.D * v

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the symmetrised, normalised singular pair ``(u, v)`` of ``h(mu)``.

        With ``g`` the raw backbone-plus-head map and ``R_N`` from
        :meth:`_reflect`, returns the per-half normalisation of
        ``0.5 * [g(mu) + R_N g(-mu)]``, so ``(u, v)(-mu) = R_N (u, v)(mu)``
        holds exactly and ``u, v`` are continuous through ``mu = 0``. The
        output is smooth wherever both projected norms exceed ``1e-12``.

        Args:
            x: Input tensor of chemical-potential values, shape
                ``(batch_size, 1)``. Values may be negative.

        Returns:
            A tuple ``(u, v)``, each of shape ``(batch_size, n_sites)``.

        Raises:
            ValueError: If the input shape differs from ``(batch_size, 1)``.
        """
        validate_mu_batch(x)
        u, v = self._predict_unfolded_pair(x)
        u_ref, v_ref = self._reflect(*self._predict_unfolded_pair(-x))
        return self._normalise_pair(0.5 * (u + u_ref), 0.5 * (v + v_ref))
