"""Tests for kitaev.eigenpair.EigenpairModel."""

from __future__ import annotations

import pytest
import torch

from kitaev import EigenpairModel, Problem
from operators import ChiralDeepONet, OperatorToBdGAdapter
from siren_lowest import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
)
from siren_lowest.explorations import SirenPINNDualHead
from siren_spectrum import ChiralFullToBdGAdapter, SirenPINNChiralFull


def test_cannot_be_instantiated_without_forward() -> None:
    with pytest.raises(TypeError):
        EigenpairModel()  # type: ignore[abstract]


def test_every_adapter_and_the_dual_head_present_the_interface() -> None:
    problem = Problem(n_sites=4)
    models = [
        ChiralToBdGAdapter(SirenPINNChiral(n_sites=4), problem),
        RayleighEnergyAdapter(SirenPINN(n_sites=8), problem),
        ChiralFullToBdGAdapter(SirenPINNChiralFull(problem), problem),
        SirenPINNDualHead(n_sites=8),
    ]
    mu = torch.linspace(0.1, 3.9, 5).unsqueeze(-1)
    for model in models:
        assert isinstance(model, EigenpairModel)
        energy, psi = model(mu)
        assert energy.shape == (5, 1)
        assert psi.shape == (5, 8)


def test_the_operator_adapter_presents_the_interface() -> None:
    adapter = OperatorToBdGAdapter(ChiralDeepONet(n_basis=4))
    assert isinstance(adapter, EigenpairModel)
