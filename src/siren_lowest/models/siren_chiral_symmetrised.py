"""The chiral SIREN with the structural model's symmetrised fold (ablation control)."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from .siren_chiral import SirenPINNChiral


class SirenPINNChiralSymmetrised(SirenPINNChiral):
    """``SirenPINNChiral`` with a smooth symmetrised fold in place of the ``|mu|`` one.

    An ablation control, not a study model. Construction is inherited
    unchanged; only the ``mu -> -mu`` fold differs. See README.md, Design
    notes: SirenPINNChiralSymmetrised.

    Attributes:
        net: Shared SIREN feature-extraction network.
        psi_head: Linear projection producing the concatenated raw
            ``(u, v)`` of width ``2 * n_sites``.
        D: Buffer holding ``(-1)^n``, used to apply the reflection ``R``.
    """

    def __init__(
        self,
        n_sites: int,
        *,
        in_features: int = 1,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the symmetrised chiral-basis SIREN PINN.

        Args:
            n_sites: Number of physical lattice sites, ``N`` (must be even).
            in_features: Number of input features.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden SIREN
                layer (the first layer always uses ``30.0``).
            input_scale: Divides the signed ``mu`` before it reaches the first
                SIREN layer; the default ``4.0`` matches ``|mu| <= 4 t``.

        Raises:
            ValueError: If ``n_sites`` is odd.
        """
        if n_sites % 2 != 0:
            raise ValueError(
                f"n_sites must be even (the fold forces u(0) onto the odd "
                f"sites, which misses the true pair at odd N); got {n_sites}"
            )
        super().__init__(
            n_sites,
            in_features=in_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            hidden_omega_0=hidden_omega_0,
            input_scale=input_scale,
        )

    def _raw(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the unnormalised head halves ``(u, v)`` at ``x``."""
        raw = self.psi_head(self.net(x / self.input_scale))
        return raw[:, : self.n_sites], raw[:, self.n_sites :]

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the symmetrised, normalised singular pair ``(u, v)`` of ``h(mu)``.

        With ``g`` the raw backbone-plus-head map and ``R(u, v) = (-D u, D v)``,
        returns the per-half normalisation of ``0.5 * [g(mu) + R g(-mu)]``, so
        ``u(-mu) = -D u(mu)`` and ``v(-mu) = D v(mu)`` hold exactly and
        ``u, v`` are continuous through ``mu = 0``. See README.md, Design
        notes: SirenPINNChiralSymmetrised.

        Args:
            x: Input tensor of chemical-potential values, shape
                ``(batch_size, in_features)``. Values may be negative.

        Returns:
            A tuple ``(u, v)``, each of shape ``(batch_size, n_sites)`` and
            unit L2 norm along ``dim=1``.
        """
        u_pos, v_pos = self._raw(x)
        u_neg, v_neg = self._raw(-x)

        u = 0.5 * (u_pos - self.D * u_neg)
        v = 0.5 * (v_pos + self.D * v_neg)

        u = F.normalize(u, p=2, dim=1, eps=1e-12)
        v = F.normalize(v, p=2, dim=1, eps=1e-12)
        return u, v


if __name__ == "__main__":
    from kitaev import Problem

    from .siren_chiral import ChiralToBdGAdapter

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINNChiralSymmetrised(n_sites=problem.n_sites)
    mu = torch.linspace(0.0, 4.0, 5).unsqueeze(-1)
    with torch.no_grad():
        u, v = model(mu)
        u_reflected, v_reflected = model(-mu)
        energy, psi = ChiralToBdGAdapter(model, problem)(mu)
    error = (u_reflected + model.D * u).abs().max()
    print(f"max |u(-mu) + D u(mu)| = {error:.1e}; u(0) = {u[0].tolist()}")
    assert u.shape == v.shape == (5, 6) and psi.shape == (5, 12)
    assert torch.allclose(u_reflected, -model.D * u, atol=1e-6)
    assert torch.allclose(v_reflected, model.D * v, atol=1e-6)
    assert torch.allclose(u[0, 0::2], torch.zeros(3), atol=1e-6)  # u(0) odd-site
