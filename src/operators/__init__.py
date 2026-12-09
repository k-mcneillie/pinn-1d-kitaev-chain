"""Neural operators for the Kitaev chain: (mu, pairing, N) to (u, v)."""

from __future__ import annotations

from .evaluation import (
    OperatorCase,
    OperatorCaseScore,
    OperatorEvaluationProbe,
    OperatorScorer,
    summarise_by_band,
)
from .layers import ChannelMLP, FNOBlock1d, FNOStack1d, Padding, SoftGating
from .losses import (
    ChiralOperatorFSMLoss,
    ChiralOperatorRefinementLoss,
    ChiralOperatorSupervisedLoss,
)
from .models import (
    ChainBranch,
    ChiralDeepONet,
    ChiralFNO1d,
    EdgeBranch,
    ModifiedMLP,
    MuFold,
    OperatorToBdGAdapter,
    TwoScaleFNO1d,
    fold_from_negative,
    fold_from_positive,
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
from .spectral import IndexBasis, ModeBasis, SpectralConv1d, WavenumberBasis

__all__ = [
    "FNO",
    "ChainBranch",
    "ChannelMLP",
    "ChiralDeepONet",
    "ChiralFNO1d",
    "ChiralOperatorFSMLoss",
    "ChiralOperatorRefinementLoss",
    "ChiralOperatorSupervisedLoss",
    "DeepONet",
    "EdgeBranch",
    "FNOBlock1d",
    "FNOStack1d",
    "Functional",
    "IndexBasis",
    "ModeBasis",
    "ModifiedMLP",
    "MuFold",
    "Objective",
    "OperatorCase",
    "OperatorCaseScore",
    "OperatorEvaluationProbe",
    "OperatorParamSampler",
    "OperatorPreset",
    "OperatorScorer",
    "OperatorToBdGAdapter",
    "Padding",
    "Refinement",
    "SoftGating",
    "SpectralConv1d",
    "Supervised",
    "TwoScaleFNO",
    "TwoScaleFNO1d",
    "WavenumberBasis",
    "augmented_block",
    "exact_singular_pair",
    "fold_from_negative",
    "fold_from_positive",
    "folded_energy",
    "make_params",
    "refine_operator_output",
    "rqi_refine",
    "split_params",
    "summarise_by_band",
]
