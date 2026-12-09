"""The symmetrised full-SVD chiral SIREN as a preset."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kitaev import FigureSpec

from ..siren_chiral_full_symmetrised import SirenPINNChiralFullSymmetrised
from .chiral_svd import ChiralSVD


@dataclass(frozen=True, kw_only=True)
class ChiralSVDSymmetrised(ChiralSVD):
    """``SirenPINNChiralFullSymmetrised`` with ``ChiralSVDLoss`` on ``[0.05 t, 4 t]``.

    Every field is inherited from :class:`ChiralSVD`; only the name, the figure
    label and the model differ.
    """

    name: str = "chiral_svd_symmetrised"
    figures: FigureSpec = FigureSpec(
        plot_label="symmetrised chiral full SVD",
        component_keys=("svd",),
        structural_fold=True,
        has_fsm_floor=False,
        basis="chiral",
    )

    def build_model(self) -> torch.nn.Module:
        """Build a ``SirenPINNChiralFullSymmetrised`` for ``problem``.

        Returns:
            The untrained model, returning ``(U, sigma, V)`` of shapes
            ``(batch, N, N)``, ``(batch, N)`` and ``(batch, N, N)``.

        Raises:
            ValueError: If ``problem.n_sites`` is odd.
        """
        return SirenPINNChiralFullSymmetrised(
            self.problem,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            input_scale=self.input_scale,
            sigma_source=self.sigma_source,
        )
