"""SIREN PINN for the full SVD of ``h(mu)`` with the ``mu -> -mu`` fold built in."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from kitaev import Problem
from kitaev.analytical import chiral_block_batched, chiral_block_det_sign, fill_skew

from ._input import validate_mu_batch
from .sigma_source import SigmaSource
from .siren_chiral_full import SirenPINNChiralFull


class SirenPINNChiralFullSymmetrised(SirenPINNChiralFull):
    """Full-SVD SIREN whose frames obey ``h(-mu) = -D h(mu) D`` by construction.

    The skew generators are symmetrised in parameter form with the site
    parity ``D`` for ``U`` and the rotated parity ``V0.T @ D @ V0`` for ``V``.
    At odd ``N``, the last singular triple reverses its signed contribution
    under ``mu -> -mu``. Its magnitude vanishes at zero, so the reconstructed
    block is continuous there even when the last column changes orientation.

    Attributes:
        skew_sign: Left generator signs, in the index order of ``fill_skew``.
        v_skew_sign: Right generator signs in the same order.
        V0: Buffer holding the fixed block rotation with
            ``V0[2j, 2j + 1] = 1`` and ``V0[2j + 1, 2j] = -1`` for each pair.
            The final unpaired site at odd ``N`` has a unit diagonal entry.
    """

    skew_sign: torch.Tensor
    v_skew_sign: torch.Tensor
    V0: torch.Tensor

    def __init__(
        self,
        problem: Problem = Problem(),
        *,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        hidden_omega_0: float = 1.0,
        input_scale: float = 4.0,
        sigma_source: SigmaSource = SigmaSource.HEAD,
    ) -> None:
        """Initialise the symmetrised full-SVD chiral SIREN PINN.

        Args:
            problem: The chain whose ``h(mu)`` the model decomposes.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the first.
            hidden_omega_0: Frequency parameter of every hidden SIREN layer.
            input_scale: Divides ``mu`` before the first SIREN layer.
            sigma_source: The singular-value readout, as in
                :class:`SirenPINNChiralFull`.

        Raises:
            ValueError: If ``sigma_source`` is not a member or a member's value.
        """
        super().__init__(
            problem,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            hidden_omega_0=hidden_omega_0,
            input_scale=input_scale,
            sigma_source=sigma_source,
        )
        rows, cols = torch.triu_indices(self.n_sites, self.n_sites, offset=1)
        self.register_buffer("skew_sign", self.D[rows] * self.D[cols])
        v0 = self.D.new_zeros(self.n_sites, self.n_sites)
        for j in range(0, self.n_sites - 1, 2):
            v0[j, j + 1], v0[j + 1, j] = 1.0, -1.0
        v_parity = -self.D
        if self.n_sites % 2:
            v0[-1, -1] = 1.0
            v_parity[-1] = self.D[-1]
        self.register_buffer("V0", v0)
        self.register_buffer(
            "v_skew_sign", v_parity[rows] * v_parity[cols], persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the full SVD frames of ``h(mu)``.

        Args:
            x: Chemical-potential values, shape ``(batch_size, 1)``. Values
                may be negative.

        Returns:
            ``(U, diagonal, V)`` with orthogonal ``U`` and ``V`` of shape
            ``(batch_size, N, N)`` and an unsorted diagonal of shape
            ``(batch_size, N)``, satisfying
            ``U(-mu) Sigma(-mu) V(-mu)^T = -D U(mu) Sigma(mu) V(mu)^T D``.
            Only ``SigmaSource.SIGNED_RAYLEIGH`` can return negative diagonal
            entries.

        Raises:
            ValueError: If ``x`` is not a column.
        """
        validate_mu_batch(x)
        odd = self.n_sites % 2 == 1
        features = self.net(x / self.input_scale)
        mirrored = self.net(-x / self.input_scale)
        batch = features.shape[0]

        def _symmetrise(head: torch.nn.Linear, signs: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = 0.5 * (head(features) + signs * head(mirrored))
            return out

        u_mat = torch.matrix_exp(
            fill_skew(_symmetrise(self.head_u, self.skew_sign), self.n_sites)
        )
        v_mat = self.V0 @ torch.matrix_exp(
            fill_skew(_symmetrise(self.head_v, self.v_skew_sign), self.n_sites)
        )

        det_sign = None
        if self.sigma_source is not SigmaSource.SIGNED_RAYLEIGH:
            det_sign = chiral_block_det_sign(
                x if odd else x.abs(),
                self.n_sites,
                self.problem.hopping,
                self.problem.pairing,
                preserve_zero=odd,
            ).detach()
            orientation = torch.where(det_sign == 0, 1.0, det_sign)
            reflect = torch.cat(
                [orientation.new_ones(batch, self.n_sites - 1), orientation[:, None]],
                dim=1,
            )
            v_mat = v_mat * reflect.unsqueeze(1)

        if self.head_s is not None:
            sigma = F.softplus(0.5 * (self.head_s(features) + self.head_s(mirrored)))
        else:
            h_batch = chiral_block_batched(
                x, self.n_sites, self.problem.hopping, self.problem.pairing
            )
            sigma = torch.einsum("bik,bij,bjk->bk", u_mat, h_batch, v_mat)
            if self.sigma_source is SigmaSource.RAYLEIGH:
                sigma = sigma.abs()

        if odd and det_sign is not None:
            last = sigma[:, -1:]
            if self.head_s is not None:
                last = last * (x.abs() / self.input_scale)
            # Either orientation is valid at a determinant zero. Give the
            # reflected column zero weight there to preserve the fold.
            last = last.masked_fill(det_sign[:, None] == 0, 0.0)
            sigma = torch.cat((sigma[:, :-1], last), dim=1)

        return u_mat, sigma, v_mat
