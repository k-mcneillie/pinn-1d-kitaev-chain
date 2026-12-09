r"""Matched-conditions, multi-seed comparison of the four Kitaev-chain models.

Trains each model to its own plateau under one evaluation harness, writes
cards, checkpoints, figures and a CSV, and prints a seed summary.

Usage:
    python experiments/siren_lowest/four_model_comparison.py --smoke
    python experiments/siren_lowest/four_model_comparison.py --seeds 0 1 2 3 4
    python experiments/siren_lowest/four_model_comparison.py --float64 \
        --models structural_nambu
    python experiments/siren_lowest/four_model_comparison.py --budget-sweep \
        --models chiral_symmetrised structural_nambu --seeds 0 1
    python experiments/siren_lowest/four_model_comparison.py --figures-only \
        results/logs/<session>
"""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from _cards import log_dataset_cards, log_model_card
from _harness import PRESETS, train_and_save
from _rerender import render_comparison_figures, rerender_comparison
from _scoring import comparison_columns
from _summaries import summarise_comparison, summarise_comparison_budgets
from sesh import Session

from analysis.visualisation import add_journal_flag, use_style
from siren_lowest import EigenpairPreset
from siren_lowest.presets.defaults import SMOKE_BUDGET_SWEEP
from trainkit import (
    add_run_flags,
    open_session,
    run_dtype,
    smoke_scope,
    write_csv,
)

#: The study's narrative order, the default ``--models`` and the summary order:
#: remove crutches (labels), localise the failure (the structural control),
#: then fix it by representation (the chiral basis under the structural fold).
MODEL_ORDER = (
    "semi_supervised",
    "nambu_baseline",
    "structural_nambu",
    "chiral_symmetrised",
)
#: AdamW budgets of the bare ``--budget-sweep`` flag; the L-BFGS tail is fixed.
BUDGET_SWEEP_DEFAULT = (1000, 2000, 3000, 6000)


def run_one(
    preset: EigenpairPreset,
    seed: int,
    *,
    session: Session,
    artefact_tag: str | None = None,
    **overrides: Any,
) -> dict:
    """Train and score one (model, seed); save its checkpoint and figures.

    Args:
        preset: The model to run, at the smoke budget for a smoke run.
        seed: Random seed for this run.
        session: The run's session.
        artefact_tag: A path segment between the model name and
            ``seed_<seed>`` (the budget sweep's ``adam_<budget>``); ``None``
            keeps the ``<model>/seed_<seed>`` layout the notebooks expect.
        **overrides: Flat config overrides for :func:`trainkit.train`.

    Returns:
        The run's metric row, in CSV column order.
    """
    path = (preset.name,) if artefact_tag is None else (preset.name, artefact_tag)
    run, adapter = train_and_save(preset, seed, session=session, path=path, **overrides)
    row = {
        "model": preset.name,
        "seed": seed,
        **comparison_columns(run, adapter, preset.residual_key),
    }
    session.log_metrics(
        {k: float(v) for k, v in row.items() if isinstance(v, (int, float))},
        step=seed,
    )
    session.info(
        f"[{preset.name} seed {seed}] "
        f"E MAE topo {row['e_mae_topological']:.3e} / triv "
        f"{row['e_mae_trivial']:.3e} | infid {row['subspace_infidelity_mean']:.3e} "
        f"| edge {row['edge_mae']:.3e} | refl {row['reflection_residual']:.2e} "
        f"| converged={row['converged']} "
        f"(var {row['var_tail_decades']:+.2f} dec, "
        f"infid {row['infidelity_tail_decades']:+.2f} dec)"
    )
    return row


def run_budget_sweep(
    session: Session,
    *,
    presets: dict[str, EigenpairPreset],
    models: list[str],
    seeds: list[int],
    budgets: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> list[dict]:
    """Train each (model, budget, seed) with a fixed L-BFGS tail.

    Args:
        session: The run's session.
        presets: Every preset by name, at the smoke budget for a smoke run.
        models: Model names to sweep.
        seeds: Seeds per (model, budget).
        budgets: AdamW epoch counts to try.
        dtype: The training and evaluation dtype.

    Returns:
        One metric row per (model, budget, seed), each with ``adam_epochs``.
    """
    rows: list[dict] = []
    for name, budget, seed in itertools.product(models, budgets, seeds):
        row = run_one(
            presets[name],
            seed,
            session=session,
            artefact_tag=f"adam_{budget}",
            adam_epochs=budget,
            dtype=dtype,
        )
        row["adam_epochs"] = budget
        rows.append(row)
        session.info(
            f"[sweep {name} budget {budget} seed {seed}] "
            f"E MAE triv {row['e_mae_trivial']:.3e} | "
            f"infid {row['subspace_infidelity_mean']:.3e}"
        )
    return rows


def _per_model(
    presets: dict[str, EigenpairPreset],
    models: list[str],
    get: Callable[[EigenpairPreset], object],
) -> str:
    """Return ``get`` of each model's preset as ``name=value, ...``."""
    return ", ".join(f"{name}={get(presets[name])}" for name in models)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=sorted(PRESETS),
        help=(
            "subset / reorder the models; default is the full journey order "
            f"({' '.join(MODEL_ORDER)}), or with --figures-only every model "
            "the session directory holds checkpoints for"
        ),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    add_run_flags(parser)
    add_journal_flag(parser)
    parser.add_argument(
        "--budget-sweep",
        nargs="*",
        type=int,
        default=None,
        metavar="EPOCHS",
        help=(
            "run the AdamW-budget ablation instead of the main comparison. The "
            f"bare flag uses {BUDGET_SWEEP_DEFAULT}; pass integers to override. "
            "Multiplies the run count by the number of budgets, so pair it with "
            "a reduced --models / --seeds."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "CSV path; default is <session dir>/<name>.csv, so a run never "
            "overwrites an earlier one"
        ),
    )
    parser.add_argument(
        "--figures-only",
        type=Path,
        default=None,
        metavar="SESSION_DIR",
        help=(
            "skip training; re-render the cross-model comparison figures and "
            "every per-seed checkpoint figure from the checkpoints already in "
            "this session directory"
        ),
    )
    return parser


def main() -> list[dict]:
    """Run the comparison (default) or the AdamW-budget sweep; return the rows.

    Returns:
        One metric row per run; the CSV goes into the session directory by default.
    """
    parser = _parser()
    args = parser.parse_args()
    use_style(args.journal)
    if args.figures_only is not None:
        try:
            written = rerender_comparison(args.figures_only, args.models)
        except ValueError as error:
            parser.error(str(error))
        for path in written:
            print(f"{path.stem:<24} {path}")
        return []

    args.models = args.models or list(MODEL_ORDER)
    sweep = args.budget_sweep is not None
    dtype = run_dtype(args.float64)
    presets, seeds = smoke_scope(PRESETS, args.seeds, smoke=args.smoke)
    session = open_session(
        "four-model-comparison-budget-sweep" if sweep else "four-model-comparison",
        output_root=args.output_root,
    )
    session_dir = session.path()  # session root -- the CSV lives here by default
    problem = presets[args.models[0]].problem
    chain = {"N": problem.n_sites, "t": problem.hopping, "delta": problem.pairing}
    tail = {
        "lbfgs_epochs": _per_model(
            presets, args.models, lambda p: p.two_phase.lbfgs_epochs
        ),
        "restore_best": _per_model(
            presets, args.models, lambda p: p.trainer.restore_best
        ),
        "seeds": seeds,
        "smoke": args.smoke,
        "float64": args.float64,
    }

    if sweep:
        budgets = tuple(args.budget_sweep) or (
            SMOKE_BUDGET_SWEEP if args.smoke else BUDGET_SWEEP_DEFAULT
        )
        session.info(
            f"budget sweep: models={args.models} seeds={seeds} "
            f"budgets={budgets} smoke={args.smoke} dtype={dtype}"
        )
        session.log_params({**chain, "budget_sweep": list(budgets), **tail})
        rows = run_budget_sweep(
            session,
            presets=presets,
            models=args.models,
            seeds=seeds,
            budgets=budgets,
            dtype=dtype,
        )
        out = args.out or (session_dir / "four_model_comparison_budget_sweep.csv")
        write_csv(rows, out)
        session.info(f"wrote {out}")
        print("\n" + summarise_comparison_budgets(rows) + "\n")
        print(f"budget-sweep rows: {out}")
        return rows

    adam = _per_model(presets, args.models, lambda p: p.two_phase.adam_epochs)
    session.info(
        f"models={args.models} seeds={seeds} smoke={args.smoke} dtype={dtype} "
        f"(adam {adam}, lbfgs {tail['lbfgs_epochs']})"
    )
    session.log_params({**chain, "adam_epochs": adam, **tail})
    log_dataset_cards(session, presets)

    rows = []
    for model_name in args.models:
        preset = presets[model_name]
        log_model_card(session, preset, seeds, smoke=args.smoke, dtype=dtype)
        for seed in seeds:
            rows.append(run_one(preset, seed, session=session, dtype=dtype))

    out = args.out or (session_dir / "four_model_comparison.csv")
    write_csv(rows, out)
    session.info(f"wrote {out}")

    figure_paths = render_comparison_figures(session_dir, models=args.models)
    for name, path in figure_paths.items():
        session.info(f"comparison figure {name}: {path}")

    print("\n" + summarise_comparison(rows) + "\n")
    print(f"per-run rows: {out}")
    return rows


if __name__ == "__main__":
    main()
