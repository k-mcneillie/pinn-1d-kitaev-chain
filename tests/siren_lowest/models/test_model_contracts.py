"""Physical input and reflection contracts shared by the lowest-mode models."""

from __future__ import annotations

import pytest
import torch

from kitaev.analytical import (
    bdg_block_batched,
    chiral_block_batched,
    reconstruct_bdg_eigenvectors,
)
from siren_lowest import (
    SirenPINN,
    SirenPINNChiral,
    SirenPINNChiralSymmetrised,
    SirenPINNNambuFolded,
)


@pytest.mark.parametrize(
    "cls",
    [SirenPINN, SirenPINNNambuFolded, SirenPINNChiral, SirenPINNChiralSymmetrised],
)
@pytest.mark.parametrize("shape", [(), (4,), (4, 2), (4, 1, 1)])
def test_rejects_malformed_mu(
    cls: type[torch.nn.Module], shape: tuple[int, ...]
) -> None:
    model = cls(6)
    with pytest.raises(ValueError, match=r"\(batch_size, 1\)"):
        model(torch.zeros(shape))


@pytest.mark.parametrize("n_sites", [5, 6])
def test_both_folds_apply_one_reflection_in_two_bases(n_sites: int) -> None:
    torch.manual_seed(7)
    nambu = SirenPINNNambuFolded(n_sites).double()
    chiral = SirenPINNChiralSymmetrised(n_sites).double()
    u, v = torch.randn(2, 4, n_sites, dtype=torch.float64)
    psi = reconstruct_bdg_eigenvectors(u, v)
    psi_ref = reconstruct_bdg_eigenvectors(*chiral._reflect(u, v))
    torch.testing.assert_close(nambu._reflect(psi), psi_ref, rtol=0, atol=0)


@pytest.mark.parametrize("n_sites", [6, 7])
def test_symmetrised_derivatives_have_opposite_reflection_parity_at_zero(
    n_sites: int,
) -> None:
    torch.manual_seed(2)
    nambu = SirenPINNNambuFolded(n_sites).double()
    chiral = SirenPINNChiralSymmetrised(n_sites).double()
    zero = torch.zeros((1, 1), dtype=torch.float64)
    d_psi = torch.autograd.functional.jacobian(nambu, zero)[..., 0, 0]
    d_u, d_v = (
        derivative[..., 0, 0]
        for derivative in torch.autograd.functional.jacobian(chiral, zero)
    )
    assert d_psi.norm() > 0 and d_u.norm() > 0 and d_v.norm() > 0
    torch.testing.assert_close(d_psi, -nambu._reflect(d_psi), rtol=0, atol=1e-12)
    d_u_ref, d_v_ref = chiral._reflect(d_u, d_v)
    torch.testing.assert_close(d_u, -d_u_ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(d_v, -d_v_ref, rtol=0, atol=1e-12)


def test_normalisation_respects_epsilon_for_small_and_cancelled_projections() -> None:
    nambu = SirenPINNNambuFolded(2).double()
    chiral = SirenPINNChiralSymmetrised(2).double()
    zero = torch.zeros((1, 1), dtype=torch.float64)
    with torch.no_grad():
        for model in (nambu, chiral):
            model.psi_head.weight.zero_()
            model.psi_head.bias.zero_()
        nambu.psi_head.bias[[0, 2]] = torch.tensor([1.0, 1.0], dtype=zero.dtype)
        chiral.psi_head.bias[3] = 1
        chiral.psi_head.bias[1] = 5e-13
        torch.testing.assert_close(nambu(zero), torch.zeros((1, 4), dtype=zero.dtype))
        u, v = chiral(zero)
        assert u.norm().item() == 0.5 and v.norm().item() == 0.0
        nambu.psi_head.bias[[0, 2]] = torch.tensor([1.0, -1.0], dtype=zero.dtype) * (
            5e-13 / 2**0.5
        )
        assert nambu(zero).norm().item() == pytest.approx(0.5)


@pytest.mark.parametrize("n_sites", [5, 7, 9])
def test_odd_chain_can_represent_reflection_even_nambu_zero_mode(n_sites: int) -> None:
    zero = torch.zeros((1, 1), dtype=torch.float64)
    v = torch.zeros((1, n_sites), dtype=zero.dtype)
    v[0, ::2] = (-1 / 3) ** torch.arange((n_sites + 1) // 2, dtype=zero.dtype)
    psi = torch.cat((v, -v), dim=-1)
    psi = psi / psi.norm()
    model = SirenPINNNambuFolded(n_sites).double()
    with torch.no_grad():
        model.psi_head.weight.zero_()
        model.psi_head.bias.copy_(psi.squeeze(0))
        predicted = model(zero).squeeze(0)
    h = bdg_block_batched(zero, n_sites, 1.0, 0.5)[0]
    eigenvalues, basis = torch.linalg.eigh(h)
    zero_space = basis[:, eigenvalues.abs() < 1e-12]
    assert zero_space.shape[1] == 2
    assert (h @ predicted).norm().item() < 1e-15
    torch.testing.assert_close(zero_space @ (zero_space.T @ predicted), predicted)


@pytest.mark.parametrize("n_sites", [5, 6, 7, 20, 21])
def test_both_folds_leave_the_exact_zero_mode_at_mu_zero_unchanged(
    n_sites: int,
) -> None:
    zero = torch.zeros((1, 1), dtype=torch.float64)
    eigenvalues, basis = torch.linalg.eigh(
        bdg_block_batched(zero, n_sites, 1.0, 0.5)[0]
    )
    near_zero = basis[:, eigenvalues.abs().argsort()[:2]].T
    nambu = SirenPINNNambuFolded(n_sites).double()
    torch.testing.assert_close(nambu._reflect(near_zero), near_zero)

    left, _, right_t = torch.linalg.svd(
        chiral_block_batched(zero, n_sites, 1.0, 0.5)[0]
    )
    u, v = left[:, -1:].T, right_t[-1:]
    chiral = SirenPINNChiralSymmetrised(n_sites).double()
    u_ref, v_ref = chiral._reflect(u, v)
    torch.testing.assert_close(u_ref, u)
    torch.testing.assert_close(v_ref, v)


@pytest.mark.parametrize("n_sites", [5, 6])
def test_both_reflections_meet_the_averaging_conditions(n_sites: int) -> None:
    eye = torch.eye(n_sites, dtype=torch.float64)
    nambu = SirenPINNNambuFolded(n_sites).double()
    chiral = SirenPINNChiralSymmetrised(n_sites).double()
    reflection = nambu._reflect(torch.eye(2 * n_sites, dtype=torch.float64)).T
    left, right = (block.T for block in chiral._reflect(eye, eye))
    sign = (-1.0) ** n_sites
    mu = torch.tensor([[0.37]], dtype=torch.float64)
    h_pos, h_neg = (chiral_block_batched(m, n_sites, 1.0, 0.5)[0] for m in (mu, -mu))
    bdg_pos, bdg_neg = (bdg_block_batched(m, n_sites, 1.0, 0.5)[0] for m in (mu, -mu))
    for matrix in (reflection, left, right):
        # C1 involution and C2 orthogonality; C3 holds as left, right act per half.
        torch.testing.assert_close(matrix @ matrix, torch.eye(len(matrix)).double())
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(len(matrix)).double())
    # C5: one sign s = (-1)^N in both bases.
    torch.testing.assert_close(reflection @ bdg_pos @ reflection.T, sign * bdg_neg)
    torch.testing.assert_close(left.T @ h_neg @ right, sign * h_pos)
