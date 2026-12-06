"""The Nambu-basis SIREN with the ``mu -> -mu`` fold built in (model 3)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from trainkit.nn import init_siren_head_, siren_backbone


class SirenPINNNambuFolded(nn.Module):
    """SIREN surrogate for the near-zero BdG eigenvector, with a structural fold.

    See README.md, Design notes: SirenPINNNambuFolded.

    Attributes:
        net: Shared SIREN feature-extraction network.
        psi_head: Linear projection producing the raw ``2N`` Nambu vector.
        D: Buffer holding ``(-1)^n`` of length ``N``, used to apply
            ``Gamma``.
    """

    D: torch.Tensor

    def __init__(
        self,
        n_sites: int,
        *,
        in_features: int = 1,
        hidden_features: int = 64,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the folded Nambu-basis SIREN PINN.

        Args:
            n_sites: Full BdG output dimension ``2N`` (must be even), the
                same convention as :class:`SirenPINN`.
            in_features: Number of input features.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden SIREN
                layer (the first layer always uses ``30.0``).
            input_scale: Divides the raw input before it reaches the first
                SIREN layer. The default of ``4.0`` matches the
                ``|mu| <= 4 t`` domain.

        Raises:
            ValueError: If ``n_sites`` is not even.
        """
        super().__init__()

        if n_sites % 2 != 0:
            raise ValueError(
                f"n_sites must be even (the full BdG dimension 2N); got {n_sites}"
            )

        self.n_sites = n_sites
        self.n_phys = n_sites // 2
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.hidden_omega_0 = hidden_omega_0
        self.input_scale = input_scale

        self.net = siren_backbone(
            self.in_features, self.hidden_features, hidden_layers, self.hidden_omega_0
        )

        # Single head producing the raw 2N Nambu vector.
        self.psi_head = nn.Linear(self.hidden_features, self.n_sites)
        init_siren_head_(self.psi_head, self.hidden_omega_0)

        signs = torch.tensor(
            [(-1.0) ** n for n in range(self.n_phys)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("D", signs)

    def _fold(self, psi: torch.Tensor) -> torch.Tensor:
        """Apply the reflection operator ``Gamma psi = (-D h, -D p)``.

        Args:
            psi: Nambu vectors, shape ``(batch_size, 2N)``, split into a
                particle block ``psi[:, :N]`` and a hole block
                ``psi[:, N:]``.

        Returns:
            ``Gamma psi`` of the same shape: the particle/hole blocks
            swapped, each multiplied by ``-D``.
        """
        particle = psi[:, : self.n_phys]
        hole = psi[:, self.n_phys :]
        return torch.cat((-self.D * hole, -self.D * particle), dim=1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the normalised, reflection-folded Nambu eigenvector.

        The backbone is evaluated at both ``+mu`` and ``-mu``; the two raw
        predictions are combined as ``0.5 * [ g(mu) + Gamma g(-mu) ]`` and
        L2-normalised. The result satisfies ``psi(-mu) = Gamma psi(mu)``
        exactly. ``x`` is divided by ``input_scale`` before the first SIREN
        layer. See README.md, Design notes: SirenPINNNambuFolded.

        Args:
            x: Input tensor of chemical-potential values, shape
                ``(batch_size, in_features)``. Values may be negative.

        Returns:
            L2-normalised predicted eigenvector, shape
            ``(batch_size, 2N)``.
        """
        raw_pos = self.psi_head(self.net(x / self.input_scale))
        raw_neg = self.psi_head(self.net(-x / self.input_scale))

        symmetrised = 0.5 * (raw_pos + self._fold(raw_neg))

        return F.normalize(symmetrised, p=2, dim=1, eps=1e-12)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = SirenPINNNambuFolded(n_sites=12)
    mu = torch.linspace(0.0, 4.0, 5).unsqueeze(-1)
    with torch.no_grad():
        psi, psi_reflected = model(mu), model(-mu)
    particle, hole = psi[:, :6], psi[:, 6:]
    gamma_psi = torch.cat([-model.D * hole, -model.D * particle], dim=1)
    error = (psi_reflected - gamma_psi).abs().max()
    print(f"max |psi(-mu) - Gamma psi(mu)| = {error:.1e}")
    assert torch.allclose(psi_reflected, gamma_psi, atol=1e-6)  # the fold is exact
    assert torch.allclose(psi.norm(dim=1), torch.ones(5))
