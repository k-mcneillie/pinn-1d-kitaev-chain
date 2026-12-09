"""The Nambu-basis SIREN (models 1 and 2) and its Rayleigh-quotient adapter."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from kitaev import EigenpairModel, Problem
from kitaev.analytical import bdg_block_batched
from trainkit.nn import init_siren_head_, siren_backbone

from ._input import validate_mu_batch


class SirenPINN(nn.Module):
    """SIREN-based neural network with an eigenvector prediction head.

    Attributes:
        net: Shared SIREN feature-extraction network.
        psi_head: Linear projection producing the BdG eigenvector
            prediction.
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
        """Initialise the single-head SIREN PINN.

        Args:
            n_sites: Number of physical lattice sites, ``N``.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the
                first layer.
            hidden_omega_0: Frequency parameter used by every hidden
                SIREN layer (the first layer always uses ``30.0``).
            input_scale: Divides the raw input before it reaches the
                first SIREN layer; the default ``4.0`` matches the ``mu``
                domain ``[-4t, 4t]``.
        """
        super().__init__()

        self.n_sites = n_sites
        self.input_scale = input_scale

        self.net = siren_backbone(1, hidden_features, hidden_layers, hidden_omega_0)

        # Single eigenvector prediction head.
        self.psi_head = nn.Linear(hidden_features, 2 * n_sites)
        init_siren_head_(self.psi_head, hidden_omega_0)

    def _predict_unfolded_vector(self, x: torch.Tensor) -> torch.Tensor:
        """Return the raw Nambu vector before reflection or normalisation."""
        vector: torch.Tensor = self.psi_head(self.net(x / self.input_scale))
        return vector

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the normalised candidate BdG vector.

        Args:
            x: Input tensor containing the chemical potential values.
                Expected shape is ``(batch_size, 1)``.

        Returns:
            L2-normalised predicted eigenvector with shape
            ``(batch_size, 2 * n_sites)``. Normalisation divides by the
            greater of the row norm and ``1e-12``.

        Raises:
            ValueError: If the input shape differs from ``(batch_size, 1)``.
        """
        validate_mu_batch(x)

        # An eigenvector's scale is arbitrary, so unit norm is imposed here
        # rather than learnt; the residual still selects which eigenvector,
        # and the overall sign remains a gauge (psi and -psi).
        return F.normalize(self._predict_unfolded_vector(x), p=2, dim=1, eps=1e-12)


class RayleighEnergyAdapter(EigenpairModel):
    """Attach a Rayleigh-quotient energy to a model that returns only ``psi``.

    Attributes:
        model: The wrapped model.
        problem: The chain ``H(mu)`` is rebuilt for. Its ``n_sites`` is the
            physical site count, matching ``model.n_sites`` for
            :class:`SirenPINN`.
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
            x: Chemical-potential values, shape ``(batch_size, 1)``.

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
