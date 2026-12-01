"""System-size ladder: the gauge-confined density error against chain length N.

Trains ``chiral`` and ``structural_nambu`` at several ``N`` and writes, per
(N, model, seed), the energy, infidelity and density errors and their gauge gap.
See README.md.

    python experiments/siren_lowest/chiral_n_sweep.py --float64
    python experiments/siren_lowest/chiral_n_sweep.py \\
        --n-values 10 20 40 --seeds 0 1 2
    python experiments/siren_lowest/chiral_n_sweep.py \\
        --figures-only results/logs/<session>
    python experiments/siren_lowest/chiral_n_sweep.py --scaling-figure \\
        results/logs/<session>/chiral_n_sweep.csv
    python experiments/siren_lowest/chiral_n_sweep.py --budget-sweep --float64
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from _harness import (
    DELTA,
    MU_GRID,
    PRESETS,
    TRANSITION,
    T,
    load_adapter,
    open_session,
    train_and_save,
    write_csv,
)
from _rerender import ladder_checkpoints, rerender_density_figures
from _scaling import render_budget_plateau_figure, render_scaling_figure
from _scoring import ladder_columns
from _summaries import summarise_ladder, summarise_ladder_budgets
from sesh import Session

from kitaev import Problem
from siren_lowest.presets.defaults import study_trainer, study_two_phase

#: Re-exported for the analysis notebooks, which import them from this script.
__all__ = ["DELTA", "MU_GRID", "TRANSITION", "T", "load_adapter"]

#: The two models on the ladder: both train on the folded half-domain.
MODELS = ("chiral", "structural_nambu")
#: Shared AdamW-epoch ladder for ``--budget-sweep``, applied to both models.
BUDGET_SWEEP_DEFAULT = (3000, 6000, 9000, 13500, 18000)
#: Every run trains its full fixed budget and is scored at the final epoch.
TRAINER_CONFIG = replace(study_trainer(), print_freq=2000)


def train_one(
    kind: str,
    n_sites: int,
    seed: int,
    budget: int,
    session: Session,
    *,
    delta: float = DELTA,
    dtype: torch.dtype = torch.float32,
    artefact_tag: str | None = None,
) -> dict[str, Any]:
    """Train and score one (model, N, seed); save its checkpoint and figures.

    Args:
        kind: The model name, one of :data:`MODELS`.
        n_sites: The chain length.
        seed: Random seed for this run.
        budget: AdamW epochs.
        session: The run's session.
        delta: The pairing amplitude.
        dtype: The training and evaluation dtype.
        artefact_tag: A path segment after ``N<n_sites>`` (the budget sweep's
            ``adam_<budget>``), so a sweep run cannot overwrite the ladder's.

    Returns:
        The run's metric row, in CSV column order.
    """
    problem = Problem(n_sites, T, delta)
    preset = replace(PRESETS[kind], problem=problem)
    session.info(
        f"--- {kind} N={n_sites} seed={seed} budget={budget} dtype={dtype} ---"
    )
    tag = (artefact_tag,) if artefact_tag else ()
    run, adapter = train_and_save(
        preset,
        seed,
        session=session,
        path=(kind, f"N{n_sites}", *tag),
        model_label=f"{preset.figures.plot_label} (N={n_sites})",
        dtype=dtype,
        trainer=TRAINER_CONFIG,
        adam_epochs=budget,
    )
    row = {
        "n_sites": n_sites,
        "model": kind,
        "seed": seed,
        "adam_epochs": budget,
        "delta": delta,
        "eval_dtype": "float64" if dtype == torch.float64 else "float32",
        **ladder_columns(adapter, problem, run.device),
        "wall_seconds": round(run.wall_seconds, 1),
    }
    session.info(
        f"[{kind} N={n_sites} seed={seed}] "
        f"E MAE topo {row['e_mae_topological']:.3e} | "
        f"infid {row['subspace_infidelity_mean']:.3e} | "
        f"pair {row['pair_density_mae_topo']:.3e} | "
        f"raw {row['raw_density_mae_topo']:.3e} | gap {row['gauge_gap']:.3e}"
    )
    return row


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        type=Path,
        default=None,
        metavar="SESSION_DIR",
        help=(
            "skip training; re-render just the per-seed wavefunctions.png in "
            "this session directory from its checkpoints"
        ),
    )
    parser.add_argument(
        "--scaling-figure",
        type=Path,
        default=None,
        metavar="CSV",
        help=(
            "skip training; (re)build the scaling figure and fit table from "
            "an existing chiral_n_sweep*.csv"
        ),
    )
    parser.add_argument(
        "--n-values", nargs="+", type=int, default=[8, 12, 16, 20, 28, 40, 56]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--chiral-epochs",
        type=int,
        default=9000,
        help="AdamW budget for the chiral model (pilot plateau).",
    )
    parser.add_argument(
        "--nambu-epochs",
        type=int,
        default=6000,
        help="AdamW budget for structural_nambu (energy/subspace converge early).",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=DELTA,
        help="pairing amplitude Delta (t is fixed at 1.0).",
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help=(
            "train and evaluate in double precision; needed once the "
            "selecting signal falls below the fp32 floor (N >~ 20)."
        ),
    )
    parser.add_argument(
        "--budget-sweep",
        nargs="*",
        type=int,
        default=None,
        metavar="EPOCHS",
        help=(
            "run the AdamW-budget plateau control at the top N instead of "
            f"the main ladder. The bare flag uses {BUDGET_SWEEP_DEFAULT}; "
            "pass integers to override. Applied to both models."
        ),
    )
    parser.add_argument(
        "--budget-sweep-n",
        type=int,
        default=None,
        help="N to run --budget-sweep at; default is max(--n-values).",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main() -> list[dict[str, Any]]:
    """Run the ladder (default), its budget sweep, or a re-render; return the rows.

    Returns:
        One metric row per run; empty for the re-render modes.
    """
    args = _parser().parse_args()
    dtype = torch.float64 if args.float64 else torch.float32
    if args.figures_only is not None:
        runs = ladder_checkpoints(args.figures_only, MODELS, args.delta)
        written = rerender_density_figures(runs)
        for path in written:
            print(f"wavefunctions  {path}")
        print(f"re-rendered {len(written)} density figures")
        return []
    if args.scaling_figure is not None:
        fig_path = render_scaling_figure(
            args.scaling_figure, args.scaling_figure.parent
        )
        print(f"scaling figure  {fig_path}")
        return []

    sweep = args.budget_sweep is not None
    session = open_session("chiral-n-sweep-budget" if sweep else "chiral-n-sweep")
    opts: dict[str, Any] = {"session": session, "delta": args.delta, "dtype": dtype}
    if sweep:
        # The plateau control at the top rung; see README.md, Design notes.
        budgets = tuple(args.budget_sweep) or BUDGET_SWEEP_DEFAULT
        n_sites = args.budget_sweep_n or max(args.n_values)
        session.info(
            f"budget sweep: N={n_sites} seeds={args.seeds} budgets={budgets} "
            f"delta={args.delta} dtype={dtype}"
        )
        session.log_params(
            {
                "t": T,
                "delta": args.delta,
                "n_sites": n_sites,
                "seeds": args.seeds,
                "budget_sweep": list(budgets),
                "lbfgs_epochs": study_two_phase().lbfgs_epochs,
                "float64": args.float64,
            }
        )
        rows = []
        for kind, budget, seed in itertools.product(MODELS, budgets, args.seeds):
            tag = f"adam_{budget}"
            row = train_one(kind, n_sites, seed, budget, artefact_tag=tag, **opts)
            rows.append(row)
            session.info(
                f"[budget-sweep {kind} N={n_sites} budget={budget} seed={seed}] "
                f"gap {row['gauge_gap']:.3e}"
            )
        out = args.out or (session.path() / "chiral_n_sweep_budget.csv")
        write_csv(rows, out)
        session.info(f"wrote {out}")
        print("\n" + summarise_ladder_budgets(rows) + "\n")
        fig_path = render_budget_plateau_figure(out, session.path("figures"))
        print(f"budget-sweep rows: {out}")
        print(f"budget plateau figure: {fig_path}")
        return rows

    session.info(
        f"N values={args.n_values} seeds={args.seeds} "
        f"chiral_epochs={args.chiral_epochs} nambu_epochs={args.nambu_epochs} "
        f"delta={args.delta} dtype={dtype}"
    )
    session.log_params(
        {
            "t": T,
            "delta": args.delta,
            "n_values": args.n_values,
            "seeds": args.seeds,
            "chiral_epochs": args.chiral_epochs,
            "nambu_epochs": args.nambu_epochs,
            "lbfgs_epochs": study_two_phase().lbfgs_epochs,
            "float64": args.float64,
        }
    )
    budget = {"chiral": args.chiral_epochs, "structural_nambu": args.nambu_epochs}
    rows = [
        train_one(kind, n, seed, budget[kind], **opts)
        for n, kind, seed in itertools.product(args.n_values, MODELS, args.seeds)
    ]
    out = args.out or (session.path() / "chiral_n_sweep.csv")
    write_csv(rows, out)
    session.info(f"wrote {out}")
    print("\n" + summarise_ladder(rows) + "\n")
    print(f"n-sweep rows: {out}")
    fig_path = render_scaling_figure(out, session.path("figures"))
    print(f"scaling figure: {fig_path}")
    return rows


if __name__ == "__main__":
    main()
