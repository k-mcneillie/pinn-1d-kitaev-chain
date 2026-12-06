"""The Nambu-basis SIREN (models 1 and 2) and its Rayleigh-quotient adapter."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from kitaev import EigenpairModel, Problem
from kitaev.analytical import bdg_block_batched
from trainkit.nn import init_siren_head_, siren_backbone


class SirenPINN(nn.Module):
    """SIREN-based neural network with an eigenvector prediction head.

    See README.md, Design notes: SirenPINN.

    Attributes:
        net: Shared SIREN feature-extraction network.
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
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
    ) -> None:
        """Initialise the single-head SIREN PINN.

        Args:
            n_sites: Output width, the full BdG dimension ``2N``.
            in_features: Number of input features.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden
                SIREN layer (the first layer always uses ``30.0``).
            input_scale: Divides the raw input before it reaches the
                first SIREN layer; the default ``4.0`` matches the ``mu``
                domain ``[-4t, 4t]``. See README.md, Design notes: SirenPINN.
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

        # Single eigenvector prediction head.
        self.psi_head = nn.Linear(self.hidden_features, self.n_sites)
        init_siren_head_(self.psi_head, self.hidden_omega_0)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the predicted and normalised eigenvector.

        See README.md, Design notes: SirenPINN.forward.

        Args:
            x: Input tensor containing the chemical potential values.
                Expected shape is ``(batch_size, in_features)``.

        Returns:
            L2-normalised predicted eigenvector with shape
            ``(batch_size, n_sites)``.
        """
        features = self.net(x / self.input_scale)

        psi_pred = self.psi_head(features)

        # An eigenvector's scale is arbitrary, so unit norm is imposed here
        # rather than learnt; the residual still selects which eigenvector,
        # and the overall sign remains a gauge (psi and -psi).
        psi_pred = F.normalize(psi_pred, p=2, dim=1, eps=1e-12)

        return psi_pred


class RayleighEnergyAdapter(EigenpairModel):
    """Attach a Rayleigh-quotient energy to a model that returns only ``psi``.

    See README.md, Design notes: RayleighEnergyAdapter.

    Attributes:
        model: The wrapped model.
        problem: The chain ``H(mu)`` is rebuilt for. Its ``n_sites`` is the
            physical site count, not ``model.n_sites``, which for
            :class:`SirenPINN` is the output width ``2N``.
    """

    def __init__(self, model: nn.Module, problem: Problem = Problem()) -> None:
        """Wrap a bare-eigenvector model in the ``(E, psi)`` interface.

        Args:
            model: The model to wrap, returning a ``(batch, 2 * n_sites)``
                unit-norm eigenvector for a ``mu`` batch.
            problem: The chain the model was trained on.
        """
        super().__init__()
        self.model = model
        self.problem = problem

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(E_pred, psi_pred)`` for the wrapped model.

        Args:
            x: Chemical-potential values, shape ``(batch_size, in_features)``.

        Returns:
            A tuple ``(E_pred, psi_pred)`` with ``E_pred`` of shape
            ``(batch_size, 1)`` (the signed Rayleigh quotient) and
            ``psi_pred`` of shape ``(batch_size, 2 * n_sites)``.
        """
        psi_pred = self.model(x)
        problem = self.problem
        h_batch = bdg_block_batched(
            x, problem.n_sites, problem.hopping, problem.pairing
        )
        e_pred = torch.einsum("bi,bij,bj->b", psi_pred, h_batch, psi_pred)
        return e_pred.unsqueeze(-1), psi_pred


if __name__ == "__main__":
    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINN(n_sites=2 * problem.n_sites)
    mu = torch.linspace(-4.0, 4.0, 5).unsqueeze(-1)
    with torch.no_grad():
        energy, psi = RayleighEnergyAdapter(model, problem)(mu)
    print("untrained Rayleigh energies:", [f"{e:.3f}" for e in energy.squeeze(-1)])
    assert psi.shape == (5, 12) and energy.shape == (5, 1)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5))  # unit norm by construction
