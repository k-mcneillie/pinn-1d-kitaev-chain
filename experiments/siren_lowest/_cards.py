"""Log the four-model comparison's ``sesh`` dataset and model cards."""

from __future__ import annotations

import torch
from _card_payloads import (
    eval_grid_metadata,
    frozen_pool_metadata,
    model_metadata,
    optimiser_metadata,
    region_summary,
    sampling_metadata,
    training_samples_metadata,
)
from _control_cards import CONTROL_CARDS
from _recipe_cards import CARDS
from sesh import Session

from analysis.visualisation import STANDARD_FIGURES
from siren_lowest import EigenpairPreset, SemiSupervised
from trainkit import describe_environment
from trainkit.preset import default_dtype, train_device
from trainkit.sampling import MuSampler

__all__ = ["log_dataset_cards", "log_model_card"]


def log_dataset_cards(session: Session, presets: dict[str, EigenpairPreset]) -> None:
    """Log one card per data source, each under its own ``data_artifacts/<slug>``.

    The cards describe the samplers and pools only. What a model draws over its
    AdamW budget is on its model card, since the budgets differ.

    Args:
        session: The run's session.
        presets: Every preset by name, at the budget the run uses.
    """
    half, full = presets["structural_nambu"], presets["nambu_baseline"]
    labelled = presets["semi_supervised"]
    assert isinstance(labelled, SemiSupervised)
    problem = half.problem
    transition = (
        f"|mu| = {problem.transition / problem.hopping:g}t (independent of Delta)"
    )
    grid = eval_grid_metadata(half.mu_grid, problem.transition)
    shared = {
        "domain_transition": transition,
        "units": "energies and mu in units of the hopping t",
        "labels": "none (label-free collocation); only mu values are drawn",
        "rng": (
            "torch.manual_seed(seed) + np.random.seed(seed) per run; MuSampler "
            "draws via torch.rand / torch.randperm, so batches are "
            "seed-dependent"
        ),
        "evaluation_grid": grid,
    }
    for slug, regions, loaders, domain_note, blurb in (
        (
            "kitaev-collocation-half-domain",
            half.regions,
            half.loaders,
            "(folded models; mu < 0 is the exact structural image)",
            "The folded models train on the half-domain.",
        ),
        (
            "kitaev-collocation-full-domain",
            full.regions,
            full.loaders,
            "(two-sided models with no mu-fold)",
            "Mirror of the half-domain mixture for the two-sided models "
            "(SirenPINN, including the semi-supervised model's label-free "
            "stream), which have no structural fold; batch doubled to match "
            "collocation density.",
        ),
    ):
        low, high = MuSampler(regions).span
        session.log_dataset_card(
            name=slug,
            sub_folder=f"data_artifacts/{slug}",
            parameters={
                **shared,
                "domain": f"[{low:g}, {high:g}] t  {domain_note}",
                "train_sampler": sampling_metadata(
                    regions,
                    batch_size=loaders.batch_size,
                    steps_per_epoch=loaders.steps_per_epoch,
                    transition=problem.transition,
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
                f"{blurb} The mixture is {region_summary(regions)}. Every "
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
            "domain_transition": transition,
            "units": "energies and mu in units of the hopping t",
            "labels": (
                "exact numpy.linalg.eigh (mu, E, psi) triples; E is the "
                "lowest non-negative eigenvalue, psi its 2N Nambu eigenvector, "
                "sign-continuity gauge-fixed in mu-sorted order"
            ),
            "region_mixture": region_summary(labelled.regions),
            "consumed_by": "semi_supervised only",
            "train_samples": n_train,
            "val_samples": n_val,
            "train_batch_size": labelled.labelled_batch_size,
            "val_batch_size": n_val,
            "lbfgs_labelled_batch": "single frozen batch of all train_samples",
            "diagonalisations_up_front": n_train + n_val,
            "evaluation_grid": grid,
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
    low, high = MuSampler(preset.regions).span
    loss = dict(card.loss)
    dataset_card: str | list[str]
    if isinstance(preset, SemiSupervised):
        regime = "semi-supervised (few exact eigh labels + label-free physics residual)"
        dataset_card = [
            "kitaev-labelled-full-domain",
            "kitaev-collocation-full-domain (label-free stream)",
        ]
        loss["data"] = {
            "labelled_train": preset.n_labelled_train,
            "labelled_val": preset.n_labelled_val,
            "labelled_batch": preset.labelled_batch_size,
            "label_free_per_step": preset.loaders.batch_size,
            "labels": "exact eigh (mu, E, psi), sign-continuity gauge-fixed",
            "region_mixture": region_summary(preset.regions),
        }
    else:
        regime = "label-free / unsupervised"
        dataset_card = (
            "kitaev-collocation-full-domain"
            if two_sided
            else "kitaev-collocation-half-domain"
        )
    n_sites = preset.problem.n_sites
    session.log_model_card(
        name=preset.name,
        sub_folder=f"model_artifacts/{preset.name}",
        architecture=card.architecture,
        parameters={
            "backbone": "SIREN (sinusoidal representation network)",
            "hidden_features": preset.hidden_features,
            "hidden_layers": preset.hidden_layers,
            "input_scale": preset.input_scale,
            "in_features": 1,
            "n_sites": n_sites,
            "output_dim": 2 * n_sites,
            "train_domain": f"[{low:g}, {high:g}] t",
            **card.static_parameters,
            **model_metadata(model),
        },
        intended_use=card.intended_use,
        limitations=card.limitations,
        description=card.description,
        training_metadata={
            "regime": regime,
            "loss": loss,
            "optimiser": optimiser_metadata(preset.trainer, preset.two_phase),
            "training_samples": training_samples_metadata(preset),
            "dataset_card": dataset_card,
            "evaluation": {
                "probe": (
                    f"BdGEvaluationProbe on {preset.mu_grid.size} points over "
                    f"[{preset.mu_grid[0]:g}, {preset.mu_grid[-1]:g}], every "
                    f"{preset.probe_every} epochs"
                ),
                "adapter": type(preset.adapt(model)).__name__,
                "metrics": [
                    "probe_e_mae (+ topological / trivial split)",
                    "probe_edge_mae (combined particle+hole weight, 2 outer sites/end)",
                    "probe_subspace_infidelity (mean / max): 1 - ||P_M psi||",
                    "probe_psi_norm",
                    "reflection_residual: max_mu | |E(mu)| - |E(-mu)| |",
                ],
                "figures_per_seed": [f"{name}.png" for name in STANDARD_FIGURES],
            },
            "seeds": seeds,
            "n_seeds": len(seeds),
            "smoke": smoke,
            "environment": describe_environment(
                train_device(preset, dtype=dtype), dtype
            ),
        },
    )
