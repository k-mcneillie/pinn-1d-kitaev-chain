"""Pinned losses of short, seeded operator training runs.

A safety net for the re-organisation: each case trains for three optimiser
steps on the CPU through ``UnifiedTrainer``, and the recorded losses must
match the values below to ``rtol=1e-5``. A change of sampler, loss
signature or trainer that alters the numbers fails here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState
from sesh import Session

from operators import (
    ChainBranch,
    ChiralDeepONet,
    ChiralFNO1d,
    ChiralOperatorFSMLoss,
    ChiralOperatorRefinementLoss,
    ChiralOperatorSupervisedLoss,
    EdgeBranch,
    IndexBasis,
    OperatorParamSampler,
    Padding,
    TwoScaleFNO1d,
    fold_from_negative,
    fold_from_positive,
)
from trainkit import Loss, TrainerConfig, UnifiedTrainer
from trainkit.sampling import SamplingRegion, stream

REGIONS = (
    SamplingRegion(low=0.05, high=4.0, weight=1.0),
    SamplingRegion(low=1.8, high=2.2, weight=1.0),
)

#: (model factory, loss factory, labelled batches, pinned train_loss per step).
CASES: dict[
    str,
    tuple[Callable[[], torch.nn.Module], Callable[[], Loss], bool, list[float]],
] = {
    "deeponet_fsm": (
        lambda: ChiralDeepONet(
            fold=fold_from_positive, n_basis=4, branch_hidden=8, trunk_hidden=8
        ),
        ChiralOperatorFSMLoss,
        False,
        [37.56555, 34.44407, 26.62302],
    ),
    "deeponet_supervised": (
        lambda: ChiralDeepONet(
            fold=fold_from_positive, n_basis=4, branch_hidden=8, trunk_hidden=8
        ),
        ChiralOperatorSupervisedLoss,
        True,
        [3.609859, 3.661068, 3.505712],
    ),
    "fno_fsm": (
        lambda: ChiralFNO1d(
            basis=IndexBasis(4),
            padding=Padding(0.25, 8),
            fold=fold_from_positive,
            tie_reflection=False,
            width=8,
            n_layers=2,
        ),
        ChiralOperatorFSMLoss,
        False,
        [35.35334, 32.64836, 24.58396],
    ),
    "two_scale_refinement": (
        lambda: TwoScaleFNO1d(
            chain=ChainBranch(n_modes=4),
            edge=EdgeBranch(n_modes=5),
            fold=fold_from_negative,
            tie_reflection=True,
            width=8,
            n_layers=2,
        ),
        lambda: ChiralOperatorRefinementLoss(warmup_epochs=1),
        False,
        [4.023342, 3.281382, 3.090535],
    ),
}


@pytest.fixture
def cpu_accelerator() -> Iterator[Accelerator]:
    """A CPU ``Accelerator``, with the shared accelerate state reset around it."""
    AcceleratorState._reset_state(reset_partial_state=True)
    yield Accelerator(cpu=True)
    AcceleratorState._reset_state(reset_partial_state=True)


@pytest.mark.parametrize("case", sorted(CASES))
def test_three_step_losses_are_pinned(
    case: str, cpu_accelerator: Accelerator, tmp_path: Path
) -> None:
    """Three seeded steps reproduce the pinned per-step losses."""
    make_model, make_loss, labels, expected = CASES[case]
    torch.manual_seed(0)
    sampler = OperatorParamSampler(
        REGIONS, [5, 7], (0.2, 0.8), label_pool_size=64 if labels else None
    )
    loader = stream(sampler, batch_size=16, steps_per_epoch=1)
    model = make_model()
    trainer = UnifiedTrainer(
        Session(name=case, output_root=tmp_path, enable_mlflow=False),
        cpu_accelerator,
        model,
        make_loss(),
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=TrainerConfig(print_freq=100, patience=None, restore_best=False),
    )
    trainer.fit(loader, epochs=3)

    assert trainer.history["train_loss"] == pytest.approx(expected, rel=1e-5)
