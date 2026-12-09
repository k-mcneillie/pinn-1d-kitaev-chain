r"""System-size ladder: the gauge-confined density error against chain length N.

Trains ``chiral_symmetrised`` and ``structural_nambu`` at several ``N`` and
writes, per (N, model, seed), the energy, infidelity and density errors and
their gauge gap. Each model trains at its preset's budget unless ``--epochs``
sets one for both.

    python experiments/siren_lowest/chiral_n_sweep.py --float64
    python experiments/siren_lowest/chiral_n_sweep.py \
        --n-values 10 20 40 --seeds 0 1 2
    python experiments/siren_lowest/chiral_n_sweep.py --smoke --n-values 8 12
    python experiments/siren_lowest/chiral_n_sweep.py --budget-sweep --float64
    python experiments/siren_lowest/chiral_n_sweep.py \
        --figures-only results/logs/<session>
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from _harness import PRESETS, train_and_save
from _rerender import rerender_ladder
from _scaling import (
    BUDGET_CSV,
    LADDER_CSV,
    render_budget_plateau_figure,
    render_scaling_figure,
)
from _scoring import ladder_columns
from _summaries import summarise_ladder, summarise_ladder_budgets
from sesh import Session

from analysis.visualisation import add_journal_flag, style_dir, use_style
from kitaev import Problem
from siren_lowest import EigenpairPreset
from siren_lowest.presets.defaults import SMOKE_BUDGET_SWEEP
from trainkit import add_run_flags, open_session, run_dtype, smoke_scope, write_csv

#: The two models on the ladder: both train on the folded half-domain.
MODELS = ("chiral_symmetrised", "structural_nambu")
#: Shared AdamW-epoch ladder for ``--budget-sweep``, applied to both models.
BUDGET_SWEEP_DEFAULT = (3000, 6000, 9000, 13500, 18000)


def train_one(
    preset: EigenpairPreset,
    n_sites: int,
    seed: int,
    session: Session,
    *,
    budget: int | None = None,
    delta: float,
    dtype: torch.dtype = torch.float32,
    artefact_tag: str | None = None,
) -> dict[str, Any]:
    """Train and score one (model, N, seed); save its checkpoint and figures.

    Args:
        preset: The model, at the smoke budget for a smoke run.
        n_sites: The chain length.
        seed: Random seed for this run.
        session: The run's session.
        budget: AdamW epochs; ``None`` keeps the preset's.
        delta: The pairing amplitude.
        dtype: The training and evaluation dtype.
        artefact_tag: A path segment after ``N<n_sites>`` (the budget sweep's
            ``adam_<budget>``), so a sweep run cannot overwrite the ladder's.

    Returns:
        The run's metric row, in CSV column order.
    """
    kind = preset.name
    problem = replace(preset.problem, n_sites=n_sites, pairing=delta)
    preset = replace(preset, problem=problem)
    session.info(f"--- {kind} N={n_sites} seed={seed} dtype={dtype} ---")
    tag = (artefact_tag,) if artefact_tag else ()
    run, adapter = train_and_save(
        preset,
        seed,
        session=session,
        path=(kind, f"N{n_sites}", *tag),
        model_label=f"{preset.figures.plot_label} (N={n_sites})",
        dtype=dtype,
        print_freq=2000,
        **({} if budget is None else {"adam_epochs": budget}),
    )
    row = {
        "n_sites": n_sites,
        "model": kind,
        "seed": seed,
        "adam_epochs": run.two_phase.adam_epochs,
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
            "skip training; re-render every per-seed figure, the scaling figure "
            "and the budget plateau from this session directory, reading delta "
            "from its CSV"
        ),
    )
    parser.add_argument(
        "--n-values", nargs="+", type=int, default=[8, 12, 16, 20, 28, 40, 56]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="AdamW epochs for both models (default: each preset's own)",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=None,
        help=(
            "pairing amplitude Delta, t being 1.0 (default: the study's); with "
            "--figures-only, the value for a run that recorded none"
        ),
    )
    add_run_flags(parser)
    add_journal_flag(parser)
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
        One metric row per run; empty for ``--figures-only``.
    """
    parser = _parser()
    args = parser.parse_args()
    use_style(args.journal)
    dtype = run_dtype(args.float64)
    if args.figures_only is not None:
        try:
            written = rerender_ladder(args.figures_only, delta=args.delta)
        except ValueError as error:
            parser.error(str(error))
        for path in written:
            print(f"{path.stem:<24} {path}")
        print(f"re-rendered {len(written)} figures")
        return []

    if args.delta is None:
        args.delta = Problem().pairing
    sweep = args.budget_sweep is not None
    if sweep and args.epochs is not None:
        parser.error("--epochs does not apply to --budget-sweep; pass the budgets")
    top_n = args.budget_sweep_n or max(args.n_values)
    presets, seeds = smoke_scope(
        {name: PRESETS[name] for name in MODELS}, args.seeds, smoke=args.smoke
    )
    session = open_session(
        "chiral-n-sweep-budget" if sweep else "chiral-n-sweep",
        output_root=args.output_root,
    )
    opts: dict[str, Any] = {"session": session, "delta": args.delta, "dtype": dtype}
    problem = presets[MODELS[0]].problem
    per_model = {
        "lbfgs_epochs": ", ".join(
            f"{name}={p.two_phase.lbfgs_epochs}" for name, p in presets.items()
        ),
        "t": problem.hopping,
        "delta": args.delta,
        "seeds": seeds,
        "smoke": args.smoke,
        "float64": args.float64,
    }
    if sweep:
        # The plateau control at the top rung.
        budgets = tuple(args.budget_sweep) or (
            SMOKE_BUDGET_SWEEP if args.smoke else BUDGET_SWEEP_DEFAULT
        )
        session.info(
            f"budget sweep: N={top_n} seeds={seeds} budgets={budgets} "
            f"delta={args.delta} dtype={dtype}"
        )
        session.log_params(
            {**per_model, "n_sites": top_n, "budget_sweep": list(budgets)}
        )
        rows = []
        for kind, budget, seed in itertools.product(MODELS, budgets, seeds):
            row = train_one(
                presets[kind],
                top_n,
                seed,
                budget=budget,
                artefact_tag=f"adam_{budget}",
                **opts,
            )
            rows.append(row)
            session.info(
                f"[budget-sweep {kind} N={top_n} budget={budget} seed={seed}] "
                f"gap {row['gauge_gap']:.3e}"
            )
        out = args.out or (session.path() / BUDGET_CSV)
        write_csv(rows, out)
        session.info(f"wrote {out}")
        print("\n" + summarise_ladder_budgets(rows) + "\n")
        fig_path = render_budget_plateau_figure(out, style_dir(session.path("figures")))
        print(f"budget-sweep rows: {out}")
        print(f"budget plateau figure: {fig_path}")
        return rows

    adam = ", ".join(
        f"{name}={p.two_phase.adam_epochs if args.epochs is None else args.epochs}"
        for name, p in presets.items()
    )
    session.info(
        f"N values={args.n_values} seeds={seeds} adam {adam} "
        f"delta={args.delta} dtype={dtype}"
    )
    session.log_params({**per_model, "n_values": args.n_values, "adam_epochs": adam})
    rows = [
        train_one(presets[kind], n, seed, budget=args.epochs, **opts)
        for n, kind, seed in itertools.product(args.n_values, MODELS, seeds)
    ]
    out = args.out or (session.path() / LADDER_CSV)
    write_csv(rows, out)
    session.info(f"wrote {out}")
    print("\n" + summarise_ladder(rows) + "\n")
    print(f"n-sweep rows: {out}")
    fig_path = render_scaling_figure(out, style_dir(session.path("figures")))
    print(f"scaling figure: {fig_path}")
    return rows


if __name__ == "__main__":
    main()
