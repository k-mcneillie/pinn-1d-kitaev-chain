"""SIREN-based PINN in the Majorana (chiral) basis for the Kitaev chain."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from kitaev import EigenpairModel, Problem
from kitaev.analytical import chiral_block_batched, resolve_singular_branch
from trainkit.nn import init_siren_head_, siren_backbone


class SirenPINNChiral(nn.Module):
    """SIREN surrogate for the smallest singular triple of the chiral block.

    See README.md, Design notes: SirenPINNChiral.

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
        in_features: int = 1,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the chiral-basis SIREN PINN.

        Args:
            n_sites: Number of physical lattice sites, ``N`` (not ``2N``).
            in_features: Number of input features.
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
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.hidden_omega_0 = hidden_omega_0
        self.input_scale = input_scale

        self.net = siren_backbone(
            self.in_features, self.hidden_features, hidden_layers, self.hidden_omega_0
        )

        # Single head producing the concatenated (u, v) singular pair.
        self.psi_head = nn.Linear(self.hidden_features, 2 * self.n_sites)
        init_siren_head_(self.psi_head, self.hidden_omega_0)

        signs = torch.tensor(
            [(-1.0) ** n for n in range(self.n_sites)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("D", signs)

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the predicted singular pair ``(u, v)`` of ``h(mu)``.

        Only ``|mu|`` is passed through the SIREN backbone; the exact
        ``mu -> -mu`` transform ``u -> -D u``, ``v -> D v`` is applied
        row-wise wherever ``mu < 0``. Each head half is L2-normalised, so
        ``||u|| = ||v|| = 1`` by construction. See README.md, Design notes:
        SirenPINNChiral.

        Args:
            x: Input tensor of chemical-potential values, shape
                ``(batch_size, in_features)``. Values may be negative.

        Returns:
            A tuple ``(u, v)``, each of shape ``(batch_size, n_sites)`` and
            unit L2 norm along ``dim=1``.
        """
        magnitude = x.abs()
        is_negative = x < 0

        features = self.net(magnitude / self.input_scale)
        raw = self.psi_head(features)

        u = F.normalize(raw[:, : self.n_sites], p=2, dim=1, eps=1e-12)
        v = F.normalize(raw[:, self.n_sites :], p=2, dim=1, eps=1e-12)

        # Chemical-potential reflection: h(-mu) = -D h(mu) D, hence
        # u(-mu) = -D u(mu) and v(-mu) = D v(mu).
        u = torch.where(is_negative, -self.D * u, u)
        v = torch.where(is_negative, self.D * v, v)

        return u, v


class ChiralToBdGAdapter(EigenpairModel):
    """Presents a :class:`SirenPINNChiral` as an ``(E, psi)`` model.

    See README.md, Design notes: ChiralToBdGAdapter.

    Attributes:
        model: The wrapped :class:`SirenPINNChiral`.
        problem: The chain ``h(mu)`` is rebuilt for.
    """

    def __init__(self, model: SirenPINNChiral, problem: Problem = Problem()) -> None:
        """Wrap a chiral model in the ``(E, psi)`` interface.

        Args:
            model: The :class:`SirenPINNChiral` to wrap.
            problem: The chain the model was trained on.
        """
        super().__init__()
        self.model = model
        self.problem = problem

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(E_pred, psi_pred)`` for the wrapped chiral model.

        Args:
            x: Chemical-potential values, shape ``(batch_size, in_features)``.

        Returns:
            A tuple ``(E_pred, psi_pred)`` of shapes ``(batch_size, 1)`` and
            ``(batch_size, 2 * n_sites)``.
        """
        u, v = self.model(x)
        problem = self.problem
        h_batch = chiral_block_batched(
            x, problem.n_sites, problem.hopping, problem.pairing
        )
        u, v, _h_v, energy_pred = resolve_singular_branch(u, v, h_batch)
        psi_pred = torch.cat([(u + v) / 2.0, (u - v) / 2.0], dim=1)
        return energy_pred, psi_pred


if __name__ == "__main__":
    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINNChiral(n_sites=problem.n_sites)
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    sign = torch.tensor([(-1.0) ** n for n in range(problem.n_sites)])
    with torch.no_grad():
        u, v = model(mu)
        u_reflected, v_reflected = model(-mu)
        energy, psi = ChiralToBdGAdapter(model, problem)(mu)
    print("untrained energies on the +lambda branch:", energy.squeeze(-1).tolist())
    assert u.shape == v.shape == (5, 6) and psi.shape == (5, 12)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5), atol=1e-6)
    assert torch.allclose(u_reflected, -sign * u) and torch.allclose(
        v_reflected, sign * v
    )
