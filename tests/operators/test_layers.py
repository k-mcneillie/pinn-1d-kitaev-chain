"""Tests for the one-dimensional FNO layers."""

from __future__ import annotations

import math

import pytest
import torch

from operators import (
    ChannelMLP,
    FNOBlock1d,
    FNOStack1d,
    IndexBasis,
    Padding,
    SoftGating,
    SpectralConv1d,
    WavenumberBasis,
)


def _dense_spectral_reference(layer: SpectralConv1d, x: torch.Tensor) -> torch.Tensor:
    """The spectral convolution written as an explicit real DFT sum."""
    length = x.shape[-1]
    modes = min(layer.basis.n_modes, length // 2 + 1)
    weight = torch.view_as_complex(layer.weight.detach().double())
    site = torch.arange(length, dtype=torch.float64)
    out = torch.zeros(x.shape[0], layer.out_channels, length, dtype=torch.float64)
    for k in range(modes):
        phase = torch.exp(-2j * math.pi * k * site / length)
        coeff = (x.double() * phase).sum(dim=-1) / length  # (batch, in)
        mixed = torch.einsum("bi,io->bo", coeff, weight[:, :, k])
        # Real-signal synthesis: the zero and Nyquist bins appear once, the
        # rest twice (as k and its conjugate -k).
        once = k == 0 or (length % 2 == 0 and k == length // 2)
        factor = 1.0 if once else 2.0
        wave = torch.exp(2j * math.pi * k * site / length)
        out += factor * (mixed[:, :, None] * wave).real
    return out + layer.bias.detach().double()


def test_spectral_conv_matches_dense_dft():
    """SpectralConv1d equals the explicit truncated Fourier sum."""
    torch.manual_seed(0)
    layer = SpectralConv1d(3, 4, IndexBasis(5))
    for length in (16, 17, 6):
        x = torch.randn(2, 3, length)
        got = layer(x).double()
        want = _dense_spectral_reference(layer, x)
        assert torch.allclose(got, want, atol=1e-5)


def test_spectral_conv_handles_grids_shorter_than_n_modes():
    """A grid with fewer frequencies than n_modes uses only those available."""
    layer = SpectralConv1d(2, 2, IndexBasis(16))
    out = layer(torch.randn(3, 2, 8))
    assert out.shape == (3, 2, 8)


def test_channel_mlp_is_pointwise():
    """ChannelMLP acts on each grid point independently."""
    torch.manual_seed(1)
    mlp = ChannelMLP(3, 2, 8)
    x = torch.randn(1, 3, 10)
    full = mlp(x)
    single = mlp(x[:, :, 4:5])
    assert torch.allclose(full[:, :, 4:5], single, atol=1e-6)


def test_soft_gating_starts_as_identity():
    """The soft-gating skip is the identity at initialisation."""
    x = torch.randn(2, 5, 7)
    assert torch.equal(SoftGating(5)(x), x)


def test_fno_block_shapes_and_local_path():
    """The block preserves shape; the local path is optional."""
    x = torch.randn(4, 8, 20)
    with_local = FNOBlock1d(8, IndexBasis(6))
    without_local = FNOBlock1d(8, IndexBasis(6), local_kernel=None, last=True)
    assert with_local(x).shape == x.shape
    assert without_local(x).shape == x.shape
    assert with_local.local is not None
    assert without_local.local is None


def test_wavenumber_basis_matches_index_basis_on_the_node_grid():
    """On L = 2(M - 1) the bins fall on the nodes and the two bases coincide."""
    torch.manual_seed(3)
    index = SpectralConv1d(3, 2, IndexBasis(9))
    wavenumber = SpectralConv1d(3, 2, WavenumberBasis(9))
    wavenumber.load_state_dict(index.state_dict())
    x = torch.randn(4, 3, 16)
    assert torch.allclose(index(x), wavenumber(x), atol=1e-6)


def test_wavenumber_weights_mean_the_same_wavenumber_on_every_grid():
    """Bin j of a grid L and bin 2j of a grid 2L share a wavenumber and a weight."""
    torch.manual_seed(4)
    layer = SpectralConv1d(2, 2, WavenumberBasis(17))
    short, long = layer.bin_weights(20), layer.bin_weights(40)
    assert short.shape[-1] == 11 and long.shape[-1] == 21
    assert torch.allclose(short, long[..., ::2], atol=1e-6)

    # The index basis reuses weight j for bin j on every grid, so the same
    # wavenumber gets a different weight on the two grids.
    index = SpectralConv1d(2, 2, IndexBasis(11))
    assert not torch.allclose(
        index.bin_weights(20)[..., 1:6], index.bin_weights(40)[..., 2:11:2]
    )


def test_wavenumber_interpolation_is_exact_for_a_linear_table():
    """A weight table linear in the wavenumber is reproduced at every bin."""
    layer = SpectralConv1d(1, 1, WavenumberBasis(5))
    nodes = torch.linspace(0.0, math.pi, 5)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, 0, :, 0] = 0.3 + 0.7 * nodes
    length = 22
    k = 2 * math.pi * torch.arange(length // 2 + 1) / length
    got = layer.bin_weights(length)[0, 0]
    assert torch.allclose(got.real, 0.3 + 0.7 * k, atol=1e-6)
    assert torch.allclose(got.imag, torch.zeros_like(k), atol=1e-7)


def test_a_one_node_wavenumber_table_is_rejected():
    """Interpolation needs an interval, so at least two nodes."""
    with pytest.raises(ValueError, match="two nodes"):
        WavenumberBasis(1)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_wavenumber_backward_is_deterministic_on_mps():
    """Training runs under sesh's deterministic mode; the backward must allow it."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        layer = SpectralConv1d(2, 2, WavenumberBasis(9)).to("mps")
        layer(torch.randn(3, 2, 20, device="mps")).sum().backward()
        assert layer.weight.grad is not None
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("padding", [Padding(0.0), Padding(0.5, 3)])
def test_fno_stack_maps_fields_and_crops_the_padding(padding):
    """The stack returns the input length whatever the padding."""
    torch.manual_seed(0)
    stack = FNOStack1d(
        3,
        2,
        width=8,
        n_layers=2,
        basis=IndexBasis(4),
        local_kernel=3,
        padding=padding,
    )
    assert stack(torch.randn(4, 3, 11)).shape == (4, 2, 11)


def test_fno_stack_padding_changes_the_output():
    """The padding enters the computation (it is not a no-op crop)."""
    field = torch.randn(1, 2, 10)
    outputs = []
    for padding in (Padding(0.0), Padding(0.0, 6)):
        torch.manual_seed(0)
        stack = FNOStack1d(
            2,
            1,
            width=8,
            n_layers=2,
            basis=IndexBasis(4),
            local_kernel=None,
            padding=padding,
        )
        outputs.append(stack(field))
    assert not torch.allclose(outputs[0], outputs[1])
