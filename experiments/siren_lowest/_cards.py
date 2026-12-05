"""Log the four-model comparison's ``sesh`` dataset and model cards.

See README.md, Design notes: The sesh cards.
"""

from __future__ import annotations

import platform

import numpy as np
import torch
from _card_payloads import (
    eval_grid_metadata,
    frozen_pool_metadata,
    model_metadata,
    optimiser_metadata,
    sampling_metadata,
)
from _control_cards import CONTROL_CARDS
from _recipe_cards import CARDS
from accelerate import Accelerator
from sesh import Session

from siren_lowest import EigenpairPreset, SemiSupervised
from trainkit.preset import default_dtype

__all__ = ["STANDARD_FIGURES", "log_dataset_cards", "log_model_card"]

#: The per-seed figures every run writes, as listed on each model card.
STANDARD_FIGURES = (
    "loss_history.png -- total train/val loss + components (+ anneal weight)",
    "probe_history.png -- energy / edge-weight MAE + subspace infidelity vs epoch",
    "energy_sweep.png -- exact vs model E(mu) with a log-scale error inset",
    "eigenvector_agreement.png -- near-zero subspace fidelity + combined edge weight",
    "wavefunctions.png -- particle/hole density at 5 mu, model vs exact, with rho/2",
    "mu_reflection.png -- |E(+mu)| vs |E(-mu)|",
)


def log_dataset_cards(
    session: Session, presets: dict[str, EigenpairPreset], *, adam_epochs: int
) -> None:
    """Log one card per data source, each under its own ``data_artifacts/<slug>``.

    Args:
        session: The run's session.
        presets: Every preset by name, at the budget the run uses.
        adam_epochs: The shared base AdamW budget, for the sample counts.
    """
    half, full = presets["structural_nambu"], presets["nambu_baseline"]
    labelled = presets["semi_supervised"]
    assert isinstance(labelled, SemiSupervised)
    shared = {
        "domain_transition": "|mu| = 2t (independent of Delta)",
        "units": "energies and mu in units of the hopping t",
        "labels": "none (label-free collocation); only mu values are drawn",
        "rng": (
            "torch.manual_seed(seed) + np.random.seed(seed) per run; MuSampler "
            "draws via torch.rand / torch.randperm, so batches are "
            "seed-dependent"
        ),
        "evaluation_grid": eval_grid_metadata(),
    }
    for slug, regions, loaders, domain, blurb in (
        (
            "kitaev-collocation-half-domain",
            half.regions,
            half.loaders,
            "[0.05, 4] t  (folded models; mu < 0 is the exact structural image)",
            "SirenPINNChiral and SirenPINNNambuFolded train on the folded half-domain.",
        ),
        (
            "kitaev-collocation-full-domain",
            full.regions,
            full.loaders,
            "[-4, 4] t  (two-sided models with no mu-fold)",
            "Mirror of the half-domain mixture for the two-sided models "
            "(SirenPINN, including the semi-supervised model's label-free "
            "stream), which have no structural fold; batch doubled to match "
            "collocation density.",
        ),
    ):
        session.log_dataset_card(
            name=slug,
            sub_folder=f"data_artifacts/{slug}",
            parameters={
                **shared,
                "domain": domain,
                "train_sampler": sampling_metadata(
                    regions,
                    batch_size=loaders.batch_size,
                    steps_per_epoch=loaders.steps_per_epoch,
                    adam_epochs=adam_epochs,
                ),
                "validation_pool": frozen_pool_metadata(
                    regions,
                    loaders.val_size,
                    purpose="validation-loss curve / checkpoint selection",
                ),
                "lbfgs_pool": frozen_pool_metadata(
                    regions,
                    loaders.lbfgs_size,
                    purpose="stationary objective for the L-BFGS phase",
                ),
            },
            description=(
                f"{blurb} A uniform full-domain slice (weight 1.0), the "
                f"transition shoulder [1.7, 2.6] t oversampled (weight 1.5), "
                f"and the trivial phase [2, 4] t (weight 0.5). Every "
                f"per-region sample count is in the train_sampler.regions "
                f"block."
            ),
        )

    # The one labelled source: consumed only by semi_supervised, drawn from
    # the same FULL_REGIONS mixture as the two-sided collocation card.
    n_train, n_val = labelled.n_labelled_train, labelled.n_labelled_val
    session.log_dataset_card(
        name="kitaev-labelled-full-domain",
        sub_folder="data_artifacts/kitaev-labelled-full-domain",
        parameters={
            "domain_transition": "|mu| = 2t (independent of Delta)",
            "units": "energies and mu in units of the hopping t",
            "labels": (
                "exact numpy.linalg.eigh (mu, E, psi) triples; E is the "
                "lowest non-negative eigenvalue, psi its 2N Nambu eigenvector, "
                "sign-continuity gauge-fixed in mu-sorted order"
            ),
            "region_mixture": "FULL_REGIONS (same as the two-sided collocation card)",
            "consumed_by": "semi_supervised only",
            "train_samples": n_train,
            "val_samples": n_val,
            "train_batch_size": labelled.labelled_batch_size,
            "val_batch_size": n_val,
            "lbfgs_labelled_batch": "single frozen batch of all train_samples",
            "diagonalisations_up_front": n_train + n_val,
            "evaluation_grid": eval_grid_metadata(),
        },
        description=(
            "The small exact-label anchor set for the semi-supervised model. "
            "Every mu is diagonalised once at construction; the label-free "
            "physics residual still uses the matched full-domain collocation "
            "stream. Kept deliberately small -- the point of the "
            "semi-supervised rung is how little supervision is needed."
        ),
    )


def log_model_card(
    session: Session,
    preset: EigenpairPreset,
    seeds: list[int],
    *,
    smoke: bool,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Log one model's card under its own ``model_artifacts/<model>``.

    Args:
        session: The run's session.
        preset: The model, carrying its own schedule (the smoke one under ``smoke``).
        seeds: The seeds the model runs at.
        smoke: Whether this is a smoke run, recorded on the card.
        dtype: The run's dtype; the card's model is built in it.
    """
    with default_dtype(dtype):
        model = preset.build_model()
    card = {**CARDS, **CONTROL_CARDS}[preset.name]
    two_sided = min(r.low for r in preset.regions) < 0
    dataset_card: str | list[str]
    if preset.name == "semi_supervised":
        regime = "semi-supervised (few exact eigh labels + label-free physics residual)"
        dataset_card = [
            "kitaev-labelled-full-domain",
            "kitaev-collocation-full-domain (label-free stream)",
        ]
    else:
        regime = "label-free / unsupervised"
        dataset_card = (
            "kitaev-collocation-full-domain"
            if two_sided
            else "kitaev-collocation-half-domain"
        )
    session.log_model_card(
        name=preset.name,
        sub_folder=f"model_artifacts/{preset.name}",
        architecture=card.architecture,
        parameters={**card.static_parameters, **model_metadata(model)},
        intended_use=card.intended_use,
        limitations=card.limitations,
        description=card.description,
        training_metadata={
            "regime": regime,
            "loss": card.loss,
            "optimiser": optimiser_metadata(preset.trainer, preset.two_phase),
            "dataset_card": dataset_card,
            "evaluation": {
                "probe": "BdGEvaluationProbe on linspace(-4, 4, 240), every 50 epochs",
                "adapter": type(preset.adapt(model)).__name__,
                "metrics": [
                    "probe_e_mae (+ topological / trivial split)",
                    "probe_edge_mae (combined particle+hole weight, 2 outer sites/end)",
                    "probe_subspace_infidelity (mean / max): 1 - ||P_M psi||",
                    "probe_psi_norm",
                    "reflection_residual: max_mu | |E(mu)| - |E(-mu)| |",
                ],
                "figures_per_seed": list(STANDARD_FIGURES),
            },
            "seeds": seeds,
            "n_seeds": len(seeds),
            "smoke": smoke,
            "environment": {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                # trainkit.train's rule: float64 and cpu_only runs use the CPU.
                "device": (
                    "cpu"
                    if preset.cpu_only or dtype == torch.float64
                    else str(Accelerator().device)
                ),
            },
        },
    )
