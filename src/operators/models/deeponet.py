"""The chiral DeepONet: a SIREN branch over ``(mu, pairing)`` and a site trunk."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from trainkit.nn import init_siren_head_, siren_backbone

from ..params import split_params
from .fold import Representation, apply_mu_fold


class ModifiedMLP(nn.Module):
    """The gated "modified MLP" of Wang, Wang & Perdikaris (2022).

    See README.md, Design notes: ModifiedMLP.

    Attributes:
        encoder_u: The ``U`` encoder.
        encoder_v: The ``V`` encoder.
        hidden: The gated hidden layers.
        head: The linear output layer.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        hidden_layers: int,
    ) -> None:
        """Initialise the network.

        Args:
            in_features: Input width.
            hidden_features: Width of every hidden layer and both encoders.
            out_features: Output width.
            hidden_layers: Number of gated hidden layers, at least one.
        """
        super().__init__()
        self.encoder_u = nn.Linear(in_features, hidden_features)
        self.encoder_v = nn.Linear(in_features, hidden_features)
        widths = [in_features] + [hidden_features] * hidden_layers
        self.hidden = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1]) for i in range(hidden_layers)
        )
        self.head = nn.Linear(hidden_features, out_features)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated network.

        Args:
            x: Inputs of shape ``(..., in_features)``.

        Returns:
            Outputs of shape ``(..., out_features)``.
        """
        enc_u = torch.tanh(self.encoder_u(x))
        enc_v = torch.tanh(self.encoder_v(x))
        h = x
        for layer in self.hidden:
            gate = torch.tanh(layer(h))
            h = (1.0 - gate) * enc_u + gate * enc_v
        out: torch.Tensor = self.head(h)
        return out


class ChiralDeepONet(nn.Module):
    """DeepONet for ``(mu, pairing, N) -> (u, v)``.

    See README.md, Design notes: ChiralDeepONet.

    Attributes:
        n_basis: Number of trunk basis functions, ``p``.
        n_ref: Reference chain length for scaling ``N`` and the edge
            distances; the largest training ``N`` is the natural choice.
        mu_scale: Divides ``|mu|`` before the branch.
        represent: Half of the ``mu`` axis the network represents (see the
            module docstring).
    """

    def __init__(
        self,
        *,
        n_basis: int = 64,
        branch_hidden: int = 64,
        branch_layers: int = 3,
        branch_omega_0: float = 1.0,
        trunk_hidden: int = 64,
        trunk_layers: int = 3,
        n_ref: int = 32,
        mu_scale: float = 4.0,
        represent: Representation = "positive",
    ) -> None:
        """Initialise the branch, trunk and output biases.

        Args:
            n_basis: Number of trunk basis functions, ``p``.
            branch_hidden: Width of the branch SIREN.
            branch_layers: Hidden SIREN layers after the first.
            branch_omega_0: Frequency of the hidden SIREN layers.
            trunk_hidden: Width of the trunk modified MLP.
            trunk_layers: Gated hidden layers of the trunk.
            n_ref: Reference chain length, see the class docstring.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
            represent: ``"positive"`` or ``"negative"``; see the module
                docstring.
        """
        super().__init__()
        self.n_basis = n_basis
        self.represent: Representation = represent
        self.n_ref = n_ref
        self.mu_scale = mu_scale
        self.branch = siren_backbone(3, branch_hidden, branch_layers, branch_omega_0)
        self.branch_head = nn.Linear(branch_hidden, 2 * n_basis)
        init_siren_head_(self.branch_head, branch_omega_0)
        self.trunk = ModifiedMLP(3, trunk_hidden, n_basis, trunk_layers)
        self.output_bias = nn.Parameter(torch.zeros(2))

    def site_features(
        self, n_sites: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Return the trunk inputs for ``n_sites`` sites.

        Args:
            n_sites: Chain length ``N``.
            dtype: The features' dtype.
            device: The features' device.

        Returns:
            The per-site features, shape ``(n_sites, 3)``.
        """
        site = torch.arange(n_sites, dtype=dtype, device=device)
        return torch.stack(
            [
                site / (n_sites - 1),
                site / self.n_ref,
                (n_sites - 1 - site) / self.n_ref,
            ],
            dim=1,
        )

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the singular pair for a parameter batch.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N`` (see :mod:`operators.params`).

        Returns:
            ``(u, v)``, each of shape ``(batch_size, N)`` and unit norm.
        """
        mu, pairing, n_sites = split_params(params)
        branch_in = torch.cat(
            [
                mu.abs() / self.mu_scale,
                pairing,
                torch.full_like(mu, n_sites / self.n_ref),
            ],
            dim=1,
        )
        coeff = self.branch_head(self.branch(branch_in))
        basis = self.trunk(
            self.site_features(n_sites, dtype=params.dtype, device=params.device)
        )
        p = self.n_basis
        u = coeff[:, :p] @ basis.T + self.output_bias[0]
        v = coeff[:, p:] @ basis.T + self.output_bias[1]
        u = F.normalize(u, p=2, dim=1, eps=1e-12)
        v = F.normalize(v, p=2, dim=1, eps=1e-12)
        return apply_mu_fold(mu, u, v, represent=self.represent)


if __name__ == "__main__":
    from ..params import make_params

    torch.manual_seed(0)
    model = ChiralDeepONet(n_basis=16, branch_hidden=16, trunk_hidden=16)
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    for n_sites in (8, 13):  # one network, any chain length
        with torch.no_grad():
            u, v = model(make_params(mu, 0.5, n_sites))
        assert u.shape == v.shape == (5, n_sites)
        assert torch.allclose(u.norm(dim=1), torch.ones(5), atol=1e-5)
        assert torch.allclose(v.norm(dim=1), torch.ones(5), atol=1e-5)
    print(f"{type(model).__name__}: unit-norm (u, v) for N = 8 and N = 13")
