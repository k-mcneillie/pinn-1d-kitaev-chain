"""Neural operators for the Kitaev chain: (mu, pairing, N) to (u, v). See README.md."""

from __future__ import annotations

from .evaluation import (
    OperatorCase,
    OperatorCaseScore,
    OperatorEvaluationProbe,
    OperatorScorer,
    summarise_by_band,
)
from .layers import ChannelMLP, FNOBlock1d, FNOStack1d, SoftGating
from .losses import (
    ChiralOperatorFSMLoss,
    ChiralOperatorRefinementLoss,
    ChiralOperatorSupervisedLoss,
)
from .models import (
    ChiralDeepONet,
    ChiralFNO1d,
    ModifiedMLP,
    OperatorToBdGAdapter,
    TwoScaleFNO1d,
    apply_mu_fold,
)
from .params import make_params, split_params
from .presets import (
    FNO,
    DeepONet,
    Functional,
    Objective,
    OperatorPreset,
    Refinement,
    Supervised,
    TwoScaleFNO,
)
from .refinement import (
    augmented_block,
    folded_energy,
    refine_operator_output,
    rqi_refine,
)
from .sampling import OperatorParamSampler, exact_singular_pair
from .spectral import SpectralConv1d

__all__ = [
    "FNO",
    "ChannelMLP",
    "ChiralDeepONet",
    "ChiralFNO1d",
    "ChiralOperatorFSMLoss",
    "ChiralOperatorRefinementLoss",
    "ChiralOperatorSupervisedLoss",
    "DeepONet",
    "FNOBlock1d",
    "FNOStack1d",
    "Functional",
    "ModifiedMLP",
    "Objective",
    "OperatorCase",
    "OperatorCaseScore",
    "OperatorEvaluationProbe",
    "OperatorParamSampler",
    "OperatorPreset",
    "OperatorScorer",
    "OperatorToBdGAdapter",
    "Refinement",
    "SoftGating",
    "SpectralConv1d",
    "Supervised",
    "TwoScaleFNO",
    "TwoScaleFNO1d",
    "apply_mu_fold",
    "augmented_block",
    "exact_singular_pair",
    "folded_energy",
    "make_params",
    "refine_operator_output",
    "rqi_refine",
    "split_params",
    "summarise_by_band",
]
