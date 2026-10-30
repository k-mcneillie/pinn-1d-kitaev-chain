"""Neural operators for the Kitaev chain: ``(mu, delta, N) -> (u, v)``."""

from .evaluation import (
    OperatorCase,
    OperatorCaseScore,
    OperatorEvaluationProbe,
    OperatorScorer,
    summarise_by_band,
)
from .layers import ChannelMLP, FNOBlock1d, FNOStack1d, SoftGating, SpectralConv1d
from .loss import (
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
from .refinement import (
    augmented_block,
    folded_energy,
    refine_operator_output,
    rqi_refine,
)
from .sampling import (
    OperatorParamDataset,
    OperatorParamSampler,
    exact_singular_pair,
    operator_dataloader,
)

__all__ = [
    "ChannelMLP",
    "ChiralDeepONet",
    "ChiralFNO1d",
    "ChiralOperatorFSMLoss",
    "ChiralOperatorRefinementLoss",
    "ChiralOperatorSupervisedLoss",
    "FNOBlock1d",
    "FNOStack1d",
    "ModifiedMLP",
    "OperatorCase",
    "OperatorCaseScore",
    "OperatorEvaluationProbe",
    "OperatorParamDataset",
    "OperatorParamSampler",
    "OperatorScorer",
    "OperatorToBdGAdapter",
    "SoftGating",
    "SpectralConv1d",
    "TwoScaleFNO1d",
    "apply_mu_fold",
    "augmented_block",
    "exact_singular_pair",
    "folded_energy",
    "make_params",
    "operator_dataloader",
    "refine_operator_output",
    "rqi_refine",
    "split_params",
    "summarise_by_band",
]
