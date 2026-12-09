"""The computed blocks of the ``sesh`` cards: samplers, pools, grid, model."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from siren_lowest import EigenpairPreset
from trainkit import TrainerConfig, TwoPhaseConfig
from trainkit.sampling import MuSampler, SamplingRegion

__all__ = [
    "eval_grid_metadata",
    "frozen_pool_metadata",
    "model_metadata",
    "optimiser_metadata",
    "region_summary",
    "sampling_metadata",
    "training_samples_metadata",
]


def _phase_of(low: float, high: float, transition: float) -> str:
    """Return the phase of an interval relative to the transition at ``|mu| = 2t``."""
    if max(abs(low), abs(high)) < transition:
        return "topological"
    if min(abs(low), abs(high)) >= transition and low * high >= 0:
        return "trivial"
    return "transition/mixed"


def region_summary(regions: tuple[SamplingRegion, ...]) -> str:
    """Describe the weighted intervals of a sampler in one phrase.

    Args:
        regions: The sampler's regions.

    Returns:
        The intervals with their weights, separated by semicolons.
    """
    return "; ".join(
        f"[{r.low:g}, {r.high:g}] t at weight {r.weight:g}" for r in regions
    )


def sampling_metadata(
    regions: tuple[SamplingRegion, ...],
    *,
    batch_size: int,
    steps_per_epoch: int,
    transition: float,
) -> dict[str, Any]:
    """Describe the streaming train sampler, per region and in aggregate.

    Args:
        regions: The sampler's regions.
        batch_size: Points per batch.
        steps_per_epoch: Batches per epoch.
        transition: The chain's ``|mu|`` transition, which sets each region's phase.

    Returns:
        The card block, with one ``regions`` entry per region.
    """
    total_w = sum(r.weight for r in regions)
    counts = MuSampler(regions).allocate_counts(batch_size)
    per_region = []
    for r, c in zip(regions, counts, strict=True):
        width = r.high - r.low
        per_region.append(
            {
                "interval_t": f"[{r.low:g}, {r.high:g}]",
                "low": r.low,
                "high": r.high,
                "width": round(width, 6),
                "weight": r.weight,
                "weight_share": round(r.weight / total_w, 6),
                "phase": _phase_of(r.low, r.high, transition),
                "samples_per_batch": c,
                "samples_per_epoch": c * steps_per_epoch,
                "samples_per_unit_mu_per_batch": round(c / width, 3),
            }
        )
    return {
        "sampler_class": "MuSampler (via trainkit.sampling.stream / frozen)",
        "mode": "infinite (streaming: a fresh batch is drawn every optimiser step)",
        "allocation_rule": (
            "floor(batch_size * weight / total_weight) per region, remainder "
            "to the last region, then the whole batch is shuffled"
        ),
        "within_region_draw": "uniform(low, high) via torch.rand",
        "n_regions": len(regions),
        "total_weight": total_w,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "points_per_batch": batch_size,
        "points_per_epoch": batch_size * steps_per_epoch,
        "regions": per_region,
    }


def training_samples_metadata(preset: EigenpairPreset) -> dict[str, Any]:
    """Count the points one model's AdamW phase draws, per region and in total.

    Args:
        preset: The model, carrying its own sampler and AdamW budget.

    Returns:
        The card block.
    """
    batch_size = preset.loaders.batch_size
    steps = preset.loaders.steps_per_epoch * preset.two_phase.adam_epochs
    counts = MuSampler(preset.regions).allocate_counts(batch_size)
    return {
        "adam_epochs": preset.two_phase.adam_epochs,
        "steps_per_epoch": preset.loaders.steps_per_epoch,
        "points_adam_phase": batch_size * steps,
        "points_adam_phase_per_region": {
            f"[{r.low:g}, {r.high:g}]": c * steps
            for r, c in zip(preset.regions, counts, strict=True)
        },
    }


def frozen_pool_metadata(
    regions: tuple[SamplingRegion, ...], pool_size: int, *, purpose: str
) -> dict[str, Any]:
    """Describe a frozen pool, drawn once and reused, by region.

    Args:
        regions: The regions the pool is drawn from.
        pool_size: Points in the pool.
        purpose: What the pool is for, recorded verbatim.

    Returns:
        The card block.
    """
    counts = MuSampler(regions).allocate_counts(pool_size)
    return {
        "purpose": purpose,
        "mode": "frozen (drawn once; identical batch reused every epoch)",
        "pool_size": pool_size,
        "effective_unique_points": pool_size,
        "per_region_counts": {
            f"[{r.low:g},{r.high:g}]": c for r, c in zip(regions, counts, strict=True)
        },
    }


def eval_grid_metadata(
    mu_grid: npt.NDArray[np.float64], transition: float
) -> dict[str, Any]:
    """Describe the fixed grid the probe scores on, independent of the sampler.

    Args:
        mu_grid: The probe's grid, shape ``(n_mu,)``, evenly spaced.
        transition: The chain's ``|mu|`` transition.

    Returns:
        The card block.
    """
    topo = int((np.abs(mu_grid) < transition).sum())
    return {
        "grid": f"{mu_grid.size} evenly spaced points on "
        f"[{mu_grid[0]:g}, {mu_grid[-1]:g}]",
        "n_points": int(mu_grid.size),
        "spacing_mu": round(float(mu_grid[1] - mu_grid[0]), 6),
        "span_t": [float(mu_grid[0]), float(mu_grid[-1])],
        "n_topological": topo,
        "n_trivial": int(mu_grid.size) - topo,
        "reference": (
            "numpy.linalg.eigh(KitaevChainHamiltonian.build(mu)); the exact "
            "references are diagonalised once and cached at probe construction"
        ),
        "independent_of_training_sampler": True,
    }


def _layer_specs(model: Any) -> list[str]:
    """Return a SIREN's layers, then its heads, one line each."""
    specs = []
    for sine in model.net:  # Sequential of SineLayer
        lin = sine.linear
        specs.append(
            f"SineLayer({lin.in_features}->{lin.out_features}, "
            f"omega_0={sine.omega_0}, is_first={sine.is_first})"
        )
    head = model.psi_head
    specs.append(
        f"Linear({head.in_features}->{head.out_features}, "
        f"bias={head.bias is not None}) [psi head]"
    )
    if hasattr(model, "energy_head"):
        energy = model.energy_head
        specs.append(
            f"Linear({energy.in_features}->{energy.out_features}, "
            f"bias={energy.bias is not None}) [energy head -> softplus]"
        )
    return specs


def model_metadata(model: Any) -> dict[str, Any]:
    """Read the architecture facts straight off an instantiated model.

    Args:
        model: A freshly built SIREN.

    Returns:
        The card block: parameter counts, buffers, layers and dtype.
    """
    return {
        "class": type(model).__name__,
        "first_layer_omega_0": model.net[0].omega_0,
        "hidden_omega_0": model.net[1].omega_0,
        "param_count_total": sum(p.numel() for p in model.parameters()),
        "param_count_trainable": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "param_count_per_child": {
            name: sum(p.numel() for p in child.parameters())
            for name, child in model.named_children()
        },
        "buffers": {name: list(buf.shape) for name, buf in model.named_buffers()},
        "layers": _layer_specs(model),
        "float_dtype": str(next(model.parameters()).dtype),
        "normalisation": "F.normalize(p=2, dim=1, eps=1e-12) on the head output",
        "head_init": "uniform(-b, b), b = sqrt(6 / hidden_features) / hidden_omega_0",
    }


def optimiser_metadata(trainer: TrainerConfig, tp: TwoPhaseConfig) -> dict[str, Any]:
    """Describe the complete two-phase optimiser of one model.

    Args:
        trainer: The model's trainer settings.
        tp: The model's own schedule, so its AdamW budget is the one it ran.

    Returns:
        The card block, one entry per phase.
    """
    return {
        "strategy": (
            "two-phase (run_two_phase): AdamW warm-up, then L-BFGS fine-tune "
            "on the same model"
        ),
        "phase1_adamw": {
            "optimiser": "torch.optim.AdamW",
            "epochs": tp.adam_epochs,
            "lr": tp.adam_lr,
            "weight_decay": tp.adam_weight_decay,
            "betas": "(0.9, 0.999) [torch default]",
            "eps": "1e-8 [torch default]",
            "lr_scheduler": f"CosineAnnealingLR(T_max={max(1, tp.adam_epochs)})",
            "grad_clip_norm": trainer.grad_clip_norm,
            "train_loader": "streaming (mode=infinite): fresh batch every step",
        },
        "phase2_lbfgs": {
            "optimiser": "torch.optim.LBFGS",
            "epochs": tp.lbfgs_epochs,
            "lr": tp.lbfgs_lr,
            "max_iter": tp.lbfgs_max_iter,
            "history_size": tp.lbfgs_history_size,
            "line_search_fn": tp.lbfgs_line_search_fn,
            "grad_clip": "disabled in the L-BFGS phase",
            "train_loader": "frozen pool: one fixed batch reused every epoch",
            "start_epoch": (
                "adam_epochs + 1 (continuous epoch axis; these losses have no "
                "epoch-keyed schedule, so it is a no-op here)"
            ),
        },
        "early_stopping": (
            "disabled (patience=None); each phase runs its full budget"
            if trainer.patience is None
            else f"patience={trainer.patience} epochs without validation improvement"
        ),
        "checkpoint_selection": (
            "best-validation state (restore_best=True)"
            if trainer.restore_best
            else "final-epoch state (restore_best=False); the best validation "
            "epoch is recorded per run but not restored"
        ),
    }
