"""SIREN PINN emitting the full SVD of the chiral block ``h(mu)``."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from kitaev import EigenpairModel, Problem
from kitaev.analytical import (
    chiral_block_batched,
    chiral_block_det_sign,
    chiral_pair_to_bdg,
    fill_skew,
    svd_determinant_sign,
)
from trainkit.nn import init_siren_head_, siren_backbone

from ._input import validate_mu_batch
from .sigma_source import SigmaSource


class SirenPINNChiralFull(nn.Module):
    """SIREN surrogate for the full SVD ``h(mu) = U Sigma V^T``.

    Attributes:
        net: Shared SIREN feature-extraction network.
        head_u: Linear head for the ``N (N - 1) / 2`` free parameters of the
            skew generator of ``U``.
        head_v: Linear head for the skew generator of ``V``.
        head_s: Linear head for the pre-``softplus`` singular values, or
            ``None`` for either Rayleigh readout.
        D: Buffer holding ``(-1)^n``, used for the ``mu -> -mu`` fold.
    """

    D: torch.Tensor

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
        """Initialise the full-SVD chiral SIREN PINN.

        Args:
            problem: The chain whose ``h(mu)`` the model decomposes. It is
                the argument, in place of ``n_sites``, because the model
                needs its ``hopping`` and ``pairing`` for the analytic
                ``sign(det h(mu))`` reflection of ``V`` and for the chiral
                block of the Rayleigh readouts.
            hidden_features: Width of the shared SIREN representation.
            hidden_layers: Number of hidden SIREN layers following the first.
            hidden_omega_0: Frequency parameter used by every hidden SIREN
                layer (the first layer always uses ``30.0``).
            input_scale: Divides ``|mu|`` before the first SIREN layer; the
                default ``4.0`` matches the ``[0, 4 t]`` domain.
            sigma_source: The singular-value readout; see
                :class:`~siren_spectrum.SigmaSource`. A member's value, such
                as ``"rayleigh"``, is converted to the member.

        Raises:
            ValueError: If ``sigma_source`` is not a member or a member's value.
        """
        super().__init__()

        self.sigma_source = SigmaSource(sigma_source)
        self.problem = problem
        self.n_sites = problem.n_sites
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.hidden_omega_0 = hidden_omega_0
        self.input_scale = input_scale
        self.skew_dim = self.n_sites * (self.n_sites - 1) // 2

        self.net = siren_backbone(1, hidden_features, hidden_layers, hidden_omega_0)

        self.head_u = nn.Linear(self.hidden_features, self.skew_dim)
        self.head_v = nn.Linear(self.hidden_features, self.skew_dim)
        self.head_s: nn.Linear | None = (
            nn.Linear(self.hidden_features, self.n_sites)
            if self.sigma_source is SigmaSource.HEAD
            else None
        )

        init_siren_head_(self.head_u, hidden_omega_0)
        init_siren_head_(self.head_v, hidden_omega_0)
        if self.head_s is not None:
            init_siren_head_(self.head_s, hidden_omega_0)

        signs = torch.tensor(
            [(-1.0) ** n for n in range(self.n_sites)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("D", signs)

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
            ``(batch_size, N)``. Its magnitude estimates the singular spectrum.
            Only ``SigmaSource.SIGNED_RAYLEIGH`` can return negative entries.

        Raises:
            ValueError: If ``x`` is not a column.
        """
        validate_mu_batch(x)
        magnitude = x.abs()
        features = self.net(magnitude / self.input_scale)
        batch = features.shape[0]

        u_mat = torch.matrix_exp(fill_skew(self.head_u(features), self.n_sites))
        v_mat = torch.matrix_exp(fill_skew(self.head_v(features), self.n_sites))

        if self.sigma_source is not SigmaSource.SIGNED_RAYLEIGH:
            # Non-negative diagonals carry the orientation in V at +|mu|.
            s = chiral_block_det_sign(
                magnitude, self.n_sites, self.problem.hopping, self.problem.pairing
            ).detach()
            reflect = torch.cat(
                [s.new_ones(batch, self.n_sites - 1), s.unsqueeze(1)], dim=1
            )
            v_mat = v_mat * reflect.unsqueeze(1)

        # mu -> -mu fold: h(-mu) = -D h(mu) D = (-D U) Sigma (D V)^T.
        is_negative = (x < 0).reshape(batch, 1, 1)
        d_row = self.D.reshape(1, self.n_sites, 1)
        u_mat = torch.where(is_negative, -(d_row * u_mat), u_mat)
        v_mat = torch.where(is_negative, d_row * v_mat, v_mat)

        if self.head_s is not None:
            sigma = F.softplus(self.head_s(features))
        else:
            # The folded frames give the same diagonal at either sign of mu.
            h_batch = chiral_block_batched(
                x, self.n_sites, self.problem.hopping, self.problem.pairing
            )
            sigma = torch.einsum("bik,bij,bjk->bk", u_mat, h_batch, v_mat)
            if self.sigma_source is SigmaSource.RAYLEIGH:
                sigma = sigma.abs()

        return u_mat, sigma, v_mat


class ChiralFullToBdGAdapter(EigenpairModel):
    """Presents :class:`SirenPINNChiralFull` as a dual-head ``(E, psi)`` model.

    Attributes:
        model: The wrapped :class:`SirenPINNChiralFull`.
        problem: The chain ``h(mu)`` is rebuilt for.
    """

    def __init__(
        self, model: SirenPINNChiralFull, problem: Problem = Problem()
    ) -> None:
        """Wrap a full-SVD chiral model in the dual-head interface.

        Args:
            model: The :class:`SirenPINNChiralFull` to wrap.
            problem: The chain the model was trained on.
        """
        super().__init__()
        self.model = model
        self.problem = problem

    def _smallest_pair(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the left and right singular vectors of the smallest singular value."""
        u_mat, sigma, v_mat = self.model(x)
        k = torch.argmin(sigma.abs(), dim=1)
        index = k.reshape(-1, 1, 1).expand(-1, self.model.n_sites, 1)
        u = torch.gather(u_mat, 2, index).squeeze(-1)
        v = torch.gather(v_mat, 2, index).squeeze(-1)
        return u, v

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(E_pred, psi_pred)`` for the smallest singular triple.

        Args:
            x: Chemical-potential values, shape ``(batch_size, 1)``.

        Returns:
            ``(E_pred, psi_pred)`` of shapes ``(batch_size, 1)`` and
            ``(batch_size, 2 * n_sites)``.
        """
        u, v = self._smallest_pair(x)
        problem = self.problem
        h_batch = chiral_block_batched(
            x, problem.n_sites, problem.hopping, problem.pairing
        )
        return chiral_pair_to_bdg(u, v, h_batch)

    def full_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """All ``2N`` BdG eigenvalues ``{+-sigma_k}``, sorted ascending.

        Args:
            x: Chemical-potential values, shape ``(batch_size, 1)``.

        Returns:
            A tensor of shape ``(batch_size, 2 * n_sites)``.
        """
        _u, sigma, _v = self.model(x)
        return torch.sort(torch.cat([sigma, -sigma], dim=1), dim=1).values

    def det_sign(self, x: torch.Tensor) -> torch.Tensor:
        """Read the determinant sign of the model's decomposition.

        Args:
            x: Chemical-potential values, shape ``(batch_size, 1)``.

        Returns:
            One detached sign per sample. Signed Rayleigh takes the diagonal
            signs into account and returns zero for a zero diagonal entry.
        """
        u_mat, sigma, v_mat = self.model(x)
        signed = self.model.sigma_source is SigmaSource.SIGNED_RAYLEIGH
        diagonal = sigma if signed else None
        return svd_determinant_sign(u_mat, v_mat, diagonal)


if __name__ == "__main__":
    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINNChiralFull(problem, hidden_features=16)
    adapter = ChiralFullToBdGAdapter(model, problem)
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    with torch.no_grad():
        u_mat, sigma, v_mat = model(mu)
        spectrum, frame_sign = adapter.full_spectrum(mu), adapter.det_sign(mu)
    identity = torch.eye(6).expand(5, 6, 6)
    print(f"spectrum {tuple(spectrum.shape)}; sign(det h) from the frame {frame_sign}")
    assert torch.allclose(u_mat.transpose(1, 2) @ u_mat, identity, atol=1e-5)
    assert torch.allclose(v_mat.transpose(1, 2) @ v_mat, identity, atol=1e-5)
    assert bool((sigma >= 0).all()) and spectrum.shape == (5, 12)
    assert torch.equal(frame_sign, chiral_block_det_sign(mu, 6))  # the Z2 datum
