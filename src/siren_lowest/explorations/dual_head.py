"""The dual-head SIREN: separate energy and eigenvector heads (superseded)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from kitaev import EigenpairModel
from trainkit.nn import init_siren_head_, siren_backbone


class SirenPINNDualHead(EigenpairModel):
    """SIREN-based neural network with separate energy and eigenvector heads.

    See README.md, Design notes: SirenPINNDualHead.

    Attributes:
        net: Shared SIREN feature-extraction network.
        energy_head: Linear projection producing the scalar energy
            prediction.
        psi_head: Linear projection producing the BdG eigenvector
            prediction.
    """

    def __init__(
        self,
        n_sites: int,
        *,
        in_features: int = 1,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        hidden_omega_0: float = 2.0,
        input_scale: float = 4.0,
        energy_softplus_beta: float = 10.0,
    ) -> None:
        """Initialise the dual-head SIREN PINN.

        Args:
            n_sites: Width of the eigenvector head, the full BdG dimension
                ``2N``.
            in_features: Number of input features.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden
                SIREN layer (the first layer always uses ``30.0``).
            input_scale: Divides the raw input before it reaches the
                first SIREN layer; the default ``4.0`` matches the ``mu``
                domain ``[-4t, 4t]``.
            energy_softplus_beta: Sharpness of the softplus applied to
                the energy head's raw output; higher values approach ReLU
                while staying smooth. See README.md, Design notes:
                SirenPINNDualHead.
        """
        super().__init__()

        self.n_sites = n_sites
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.hidden_omega_0 = hidden_omega_0
        self.input_scale = input_scale
        self.energy_softplus_beta = energy_softplus_beta

        self.net = siren_backbone(
            self.in_features, self.hidden_features, hidden_layers, self.hidden_omega_0
        )

        # Separate prediction heads.
        self.energy_head = nn.Linear(self.hidden_features, 1)
        self.psi_head = nn.Linear(self.hidden_features, self.n_sites)
        init_siren_head_(self.energy_head, self.hidden_omega_0)
        init_siren_head_(self.psi_head, self.hidden_omega_0)

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute predicted energy and normalised eigenvector.

        See README.md, Design notes: SirenPINNDualHead.forward.

        Args:
            x: Input tensor containing the chemical potential values.
                Expected shape is ``(batch_size, in_features)``.

        Returns:
            A tuple containing:

                E_pred:
                    Predicted energy with shape ``(batch_size, 1)``,
                    guaranteed non-negative.

                psi_pred:
                    L2-normalised predicted eigenvector with shape
                    ``(batch_size, 40)``.
        """
        features = self.net(x / self.input_scale)

        energy_pred = F.softplus(
            self.energy_head(features), beta=self.energy_softplus_beta
        )
        psi_pred = self.psi_head(features)

        # An eigenvector's scale is arbitrary, so unit norm is imposed here
        # rather than learnt; the residual still selects which eigenvector,
        # and the overall sign remains a gauge (psi and -psi).
        psi_pred = F.normalize(psi_pred, p=2, dim=1, eps=1e-12)

        return energy_pred, psi_pred


if __name__ == "__main__":
    torch.manual_seed(0)
    model = SirenPINNDualHead(n_sites=12)
    mu = torch.linspace(-4.0, 4.0, 5).unsqueeze(-1)
    with torch.no_grad():
        energy, psi = model(mu)
    print("untrained softplus energies:", [f"{e:.3f}" for e in energy.squeeze(-1)])
    assert energy.shape == (5, 1) and psi.shape == (5, 12)
    assert bool((energy >= 0).all())  # the softplus head
    assert torch.allclose(psi.norm(dim=1), torch.ones(5))
