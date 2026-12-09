"""The Nambu-basis SIREN with the ``mu -> -mu`` fold built in (model 3)."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from ._input import validate_mu_batch
from .siren_single import SirenPINN


class SirenPINNNambuFolded(SirenPINN):
    """SIREN surrogate for the near-zero BdG eigenvector, with a structural fold.

    Attributes:
        net: Shared SIREN feature-extraction network.
        psi_head: Linear projection producing the raw ``2N`` Nambu vector.
        D: Buffer holding ``(-1)^n`` of length ``N``, used to apply the
            reflection ``R_N``.
    """

    D: torch.Tensor

    def __init__(
        self,
        n_sites: int,
        *,
        hidden_features: int = 64,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the folded Nambu-basis SIREN PINN.

        Args:
            n_sites: Number of physical lattice sites, ``N``.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden SIREN
                layer (the first layer always uses ``30.0``).
            input_scale: Divides the raw input before it reaches the first
                SIREN layer. The default of ``4.0`` matches the
                ``|mu| <= 4 t`` domain.
        """
        super().__init__(
            n_sites,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            hidden_omega_0=hidden_omega_0,
            input_scale=input_scale,
        )

        signs = torch.tensor(
            [(-1.0) ** n for n in range(n_sites)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("D", signs)

    def _reflect(self, psi: torch.Tensor) -> torch.Tensor:
        """Apply the reflection ``R_N``: ``Gamma`` for even ``N``, ``D (+) D`` for odd.

        ``Gamma (p, h) = (-D h, -D p)`` maps ``H(mu)`` to ``H(-mu)``, and
        ``(D (+) D) (p, h) = (D p, D h)`` maps it to ``-H(-mu)``. Each is the
        Nambu image of the chiral model's ``R_N``.

        Args:
            psi: Nambu vectors, shape ``(batch_size, 2N)``, split into a
                particle block ``psi[:, :N]`` and a hole block
                ``psi[:, N:]``.

        Returns:
            ``R_N psi``, of the input shape.
        """
        particle, hole = psi.chunk(2, dim=-1)
        if self.n_sites % 2:
            return torch.cat((self.D * particle, self.D * hole), dim=1)
        return torch.cat((-self.D * hole, -self.D * particle), dim=1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the normalised, reflection-folded Nambu eigenvector.

        The backbone is evaluated at both ``+mu`` and ``-mu``; the two raw
        predictions are combined as ``0.5 * [ g(mu) + R_N g(-mu) ]`` and
        L2-normalised. The result satisfies ``psi(-mu) = R_N psi(mu)``
        exactly. ``x`` is divided by ``input_scale`` before the first SIREN
        layer.

        Args:
            x: Input tensor of chemical-potential values, shape
                ``(batch_size, 1)``. Values may be negative.

        Returns:
            Candidate vector of shape ``(batch_size, 2N)``, divided by the
            greater of its row norm and ``1e-12``.

        Raises:
            ValueError: If the input shape differs from ``(batch_size, 1)``.
        """
        validate_mu_batch(x)
        psi = self._predict_unfolded_vector(x)
        psi_ref = self._predict_unfolded_vector(-x)
        symmetrised = 0.5 * (psi + self._reflect(psi_ref))
        return F.normalize(symmetrised, p=2, dim=1, eps=1e-12)
