"""System-size ladder: the gauge-confined density error vs chain length N.

Trains ``chiral`` (SirenPINNChiral + ChiralFSMLoss) and ``structural_nambu``
(SirenPINNNambuFolded + NambuFSMLoss) at several ``N`` and reports, per
(N, model, seed):

- ``e_mae_topological``            energy MAE over ``|mu| < 2t`` vs eigh
- ``subspace_infidelity_{mean,max}`` 1 - ||P_M psi_pred|| over the near-zero pair
- ``pair_density_mae_topo``        error of the gauge-invariant projector
                                   diagonal ``(P_M)_{nn}`` (basis-free)
- ``raw_density_mae_topo``         error of a single representative's per-site
                                   density vs one eigh eigenvector
- ``gauge_gap = raw - pair``       the part of the density error confined to
                                   the internal gauge of the degenerate
                                   subspace

The prediction (``docs/markdown/derivations/under-determination-and-n-scaling.md``):
``gauge_gap`` stays ~0 for ``chiral`` at every ``N`` (the smallest singular
value of ``h`` is simple, ``O(t)`` gap, N-independent) and decays as
``O(lambda_1^2) ~ exp(-2N/xi)`` for ``structural_nambu`` (the selecting
signal), with ``2/xi = 2 ln((t+Delta)/(t-Delta))`` a parameter-free
prediction from ``Delta`` alone. Budgets are per model, matched to the
plateau each showed in ``four_model_comparison.py --budget-sweep`` (and
checked directly at the top rung by ``--budget-sweep`` below); the point is
the trend in ``gauge_gap``, not ultimate precision. ``--float64`` trains and
evaluates in double precision, needed once the signal falls below the fp32
floor (``N >~ 20``; below float64 round-off itself by ``N >~ 30``).

    python experiments/chiral_n_sweep.py --float64
    python experiments/chiral_n_sweep.py --n-values 10 20 40 --seeds 0 1 2
    python experiments/chiral_n_sweep.py --figures-only results/logs/<session>
    python experiments/chiral_n_sweep.py --scaling-figure \\
        results/logs/<session>/chiral_n_sweep.csv
    python experiments/chiral_n_sweep.py --budget-sweep --float64
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from _harness import (
    DELTA,
    MU_GRID,
    RECIPES,
    SUMMARY_COL,
    TRANSITION,
    TWO_PHASE,
    TWO_PHASE_BASE,
    T,
    save_run_artefacts,
    seed_agg,
    topo_density_maes,
    train,
    write_csv,
)
from sesh import Session

from kitaev.analytical import (
    KitaevChainHamiltonian,
    exact_reference,
)
from kitaev.visualisation import (
    PALETTE,
    model_dtype,
    rerender_wavefunctions,
    use_house_style,
)

#: The two models on the ladder: both train on the folded half-domain.
MODELS = ("chiral", "structural_nambu")
#: Shared AdamW-epoch ladder for ``--budget-sweep``, applied to both models.
BUDGET_SWEEP_DEFAULT = (3000, 6000, 9000, 13500, 18000)
#: Below this, a measured ``gauge_gap`` is round-off, not signal (see
#: ``docs/markdown/derivations/under-determination-and-n-scaling.md`` §4).
NOISE_FLOOR = {"float64": 5e-13, "float32": 5e-7}
#: The comparison's trainer settings: every run trains its full fixed budget
#: and is scored at the final epoch, never rolled back to a best-validation
#: state (the label-free loss plateaus while the eigenvector still sharpens).
TRAINER_CONFIG = replace(TWO_PHASE_BASE, print_freq=2000)


def evaluate(
    adapter: Any, n_sites: int, device: str, delta: float
) -> tuple[float, float, float, float, float]:
    """One eigh sweep -> (e_mae_topo, infid_mean, infid_max, pair_mae, raw_mae).

    ``pair_mae`` / ``raw_mae`` are the gauge-invariant and single-
    representative density errors over ``|mu| < 2t``, exactly as the
    four-model comparison scores them (:func:`_harness.topo_density_maes`).
    The ``mu`` grid is built in the adapter's own dtype (see
    ``model_dtype``), matching the probe and the visualisation sweeps, so a
    ``--float64`` model is evaluated at full double precision rather than
    silently downcast.
    """
    adapter.eval()
    ham = KitaevChainHamiltonian(n_sites=n_sites, hopping=T, pairing=delta)
    reference = exact_reference(ham, MU_GRID)
    with torch.no_grad():
        e_t, psi_t = adapter(
            torch.tensor(MU_GRID[:, None], dtype=model_dtype(adapter), device=device)
        )
    e_pred = np.abs(e_t.detach().cpu().numpy().reshape(-1))
    psi = psi_t.detach().cpu().numpy()
    psi = psi / np.linalg.norm(psi, axis=1, keepdims=True)

    topo = np.abs(MU_GRID) < TRANSITION
    projection = np.einsum("gij,gi->gj", reference.near_zero, psi)
    infid = 1.0 - np.linalg.norm(projection, axis=1)
    pair_mae, raw_mae = topo_density_maes(
        adapter, n_sites=n_sites, delta=delta, device=device
    )
    return (
        float(np.abs(e_pred - reference.energy)[topo].mean()),
        float(infid.mean()),
        float(infid.max()),
        pair_mae,
        raw_mae,
    )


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
    """Train one (model, N, seed) under a two-phase budget; return a metric row.

    ``artefact_tag`` inserts an extra path segment between ``N<n_sites>`` and
    the checkpoint/figure files (e.g. ``"adam_9000"`` for ``--budget-sweep``)
    so a budget ablation at a given ``N`` cannot collide with the main
    ladder's own run at that ``N``.
    """
    recipe = RECIPES[kind]
    two_phase = replace(TWO_PHASE, adam_epochs=budget)
    session.info(
        f"--- {kind} N={n_sites} seed={seed} budget={budget} dtype={dtype} ---"
    )
    run = train(
        recipe,
        seed=seed,
        two_phase=two_phase,
        base_config=TRAINER_CONFIG,
        session=session,
        n_sites=n_sites,
        delta=delta,
        dtype=dtype,
    )
    e_mae, infid_mean, infid_max, pair_mae, raw_mae = evaluate(
        run.adapter, n_sites, run.device, delta
    )

    # The same per-run artefacts as four_model_comparison, keyed by N (and,
    # for the budget sweep, by artefact_tag) so nothing collides across the
    # ladder.
    tag = (artefact_tag,) if artefact_tag else ()
    save_run_artefacts(
        run,
        recipe,
        session,
        (kind, f"N{n_sites}", *tag),
        seed=seed,
        split_epoch=two_phase.adam_epochs,
        model_label=f"{recipe.plot_label} (N={n_sites})",
        n_sites=n_sites,
        delta=delta,
    )
    row = {
        "n_sites": n_sites,
        "model": kind,
        "seed": seed,
        "adam_epochs": budget,
        "delta": delta,
        "eval_dtype": "float64" if dtype == torch.float64 else "float32",
        "e_mae_topological": e_mae,
        "subspace_infidelity_mean": infid_mean,
        "subspace_infidelity_max": infid_max,
        "pair_density_mae_topo": pair_mae,
        "raw_density_mae_topo": raw_mae,
        "gauge_gap": raw_mae - pair_mae,
        "wall_seconds": round(run.wall_seconds, 1),
    }
    session.info(
        f"[{kind} N={n_sites} seed={seed}] E MAE topo {e_mae:.3e} | "
        f"infid {infid_mean:.3e} | pair {pair_mae:.3e} | raw {raw_mae:.3e} | "
        f"gap {raw_mae - pair_mae:.3e}"
    )
    return row


def summarise(rows: list[dict[str, Any]]) -> str:
    """``median [q25, q75] max`` over seeds of the headline columns, per (model, N)."""
    keys = (
        "e_mae_topological",
        "subspace_infidelity_max",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
        "gauge_gap",
    )
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["n_sites"]), []).append(r)

    sub = "median [q25, q75] max"
    lines = [
        f"{'model':<18}{'N':>5}  " + "  ".join(f"{k:>{SUMMARY_COL}}" for k in keys),
        f"{'':<23}  " + "  ".join(f"{sub:>{SUMMARY_COL}}" for _ in keys),
    ]
    for (model, n_sites), grp in sorted(groups.items()):
        cells = [seed_agg(grp, k) for k in keys]
        lines.append(
            f"{model:<18}{n_sites:>5}  "
            + "  ".join(f"{c:>{SUMMARY_COL}}" for c in cells)
        )
    return "\n".join(lines)


def _rebuild_adapter(
    kind: str, n_sites: int, checkpoint: Path, delta: float = DELTA
) -> Any:
    """Load one ``seed_*.pt`` for ``(kind, n_sites)`` into its (E, psi) adapter.

    The model is built and cast to the checkpoint's own dtype (read off its
    first tensor) before ``load_state_dict``, rather than assuming
    ``float32``: ``nn.Module.load_state_dict`` silently casts a mismatched
    dtype via ``Tensor.copy_``, which would quietly discard precision for a
    ``--float64`` checkpoint instead of raising.
    """
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dtype = next(iter(state_dict.values())).dtype
    recipe = RECIPES[kind]
    model = recipe.build_model(n_sites).to(dtype)
    model.load_state_dict(state_dict)
    model.eval()
    return recipe.build_adapt(model, n_sites=n_sites, delta=delta)


def render_figures_only(session_dir: Path, delta: float) -> list[Path]:
    """Re-render the per-seed ``wavefunctions.png`` from a finished sweep's checkpoints.

    Only the density figure is refreshed: it is the one that consumes
    ``sweep_wavefunction_grid``, and the training history the rest of the
    standard set needs is not checkpointed. Every
    ``figures/<kind>/N<n>/seed_<s>/`` directory with a matching checkpoint
    is rewritten in place. ``delta`` must match the value the run was
    trained with (it is not recoverable from the checkpoint weights).
    """
    two_sided = bool(MU_GRID.min() < 0)
    written: list[Path] = []
    for kind in MODELS:
        for ckpt in sorted((session_dir / "checkpoints" / kind).glob("N*/seed_*.pt")):
            n_sites = int(ckpt.parent.name[1:])
            out_dir = session_dir / "figures" / kind / ckpt.parent.name / ckpt.stem
            if not out_dir.is_dir():
                continue
            adapter = _rebuild_adapter(kind, n_sites, ckpt, delta)
            hamiltonian = KitaevChainHamiltonian(
                n_sites=n_sites, hopping=T, pairing=delta
            )
            written.append(
                rerender_wavefunctions(
                    adapter=adapter,
                    hamiltonian=hamiltonian,
                    out_dir=out_dir,
                    two_sided=two_sided,
                )
            )
    return written


def run_budget_sweep(
    session: Session,
    *,
    n_sites: int,
    seeds: list[int],
    budgets: tuple[int, ...],
    delta: float,
    dtype: torch.dtype,
) -> list[dict[str, Any]]:
    """Trains each (kind, budget, seed) at a fixed (top-rung) ``N``.

    The 9000/6000 AdamW budgets used by the main ladder were tuned at
    ``N = 20`` (``four_model_comparison.py --budget-sweep``); this repeats
    that check directly at the ladder's largest ``N``, so a flat
    ``gauge_gap`` over the last two budgets is evidence the scaling trend is
    the physics, not undertraining of the biggest matrices.
    """
    rows: list[dict[str, Any]] = []
    for kind in MODELS:
        for budget in budgets:
            for seed in seeds:
                row = train_one(
                    kind,
                    n_sites,
                    seed,
                    budget,
                    session,
                    delta=delta,
                    dtype=dtype,
                    artefact_tag=f"adam_{budget}",
                )
                rows.append(row)
                session.info(
                    f"[budget-sweep {kind} N={n_sites} budget={budget} seed={seed}] "
                    f"gap {row['gauge_gap']:.3e}"
                )
    return rows


def summarise_budget_sweep(rows: list[dict[str, Any]]) -> str:
    """``median [q25, q75] max`` over seeds, per (model, adam_epochs)."""
    keys = ("e_mae_topological", "subspace_infidelity_max", "gauge_gap")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["adam_epochs"]), []).append(r)

    sub = "median [q25, q75] max"
    lines = [
        f"{'model':<18}{'adam_epochs':>12}  "
        + "  ".join(f"{k:>{SUMMARY_COL}}" for k in keys),
        f"{'':<30}  " + "  ".join(f"{sub:>{SUMMARY_COL}}" for _ in keys),
    ]
    for (model, budget), grp in sorted(groups.items()):
        cells = [seed_agg(grp, k) for k in keys]
        lines.append(
            f"{model:<18}{budget:>12}  "
            + "  ".join(f"{c:>{SUMMARY_COL}}" for c in cells)
        )
    return "\n".join(lines)


def _iqr(values: list[float]) -> tuple[float, float]:
    """(Q1, Q3) of ``values``; degenerates to (v, v) for a single value."""
    if len(values) < 2:
        return values[0], values[0]
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q3


def fit_decay_constant(
    per_n: dict[int, dict[int, float]], floor: float
) -> tuple[float | None, float | None, float | None]:
    """Fits ``ln(gauge_gap) = a - b*N`` per seed; returns (median, min, max) of ``b``.

    Only ``(N, value)`` pairs above ``floor`` are used -- below it the
    metric is round-off, not signal (see ``NOISE_FLOOR``) -- and only seeds
    with at least two such points contribute a slope. Returns
    ``(None, None, None)`` if no seed has enough usable points.
    """
    seeds: set[int] = set()
    for per_seed in per_n.values():
        seeds.update(per_seed)

    slopes: list[float] = []
    for seed in sorted(seeds):
        points = [
            (n, per_seed[seed])
            for n, per_seed in per_n.items()
            if seed in per_seed and per_seed[seed] > floor
        ]
        if len(points) < 2:
            continue
        ns, gaps = zip(*sorted(points), strict=True)
        slope, _intercept = np.polyfit(ns, np.log(gaps), 1)
        slopes.append(float(-slope))

    if not slopes:
        return None, None, None
    return statistics.median(slopes), min(slopes), max(slopes)


def render_scaling_figure(csv_path: Path, out_dir: Path) -> Path:
    """Aggregates a ``chiral_n_sweep`` CSV into the scaling figure + fit table.

    Plots median (with an IQR band and worst-seed markers) ``gauge_gap`` vs
    ``N`` per model on a log axis, alongside the parameter-free prediction
    ``propto exp(-2N/xi)`` with ``2/xi = 2 ln((t+Delta)/(t-Delta))`` (no free
    parameter beyond the run's own ``Delta``, read from the CSV) anchored at
    the smallest-``N`` point. Also fits each model's own decay constant
    ``b`` (median and range across seeds) for direct comparison against
    ``2/xi`` in ``scaling_fit.csv``. Rungs at or below the run's numerical
    noise floor (float32 or float64, from the CSV's ``eval_dtype`` column)
    are excluded from the fit -- the signal vanishing there, exactly where
    predicted, is itself part of the result, not something to paper over
    with a spurious flat tail.
    """
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{csv_path} has no rows")

    delta = float(rows[0]["delta"])
    floor = NOISE_FLOOR[rows[0].get("eval_dtype", "float32")]
    xi_inv = math.log((T + delta) / (T - delta))
    predicted_slope = 2.0 * xi_inv

    by_model: dict[str, dict[int, dict[int, float]]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {}).setdefault(int(r["n_sites"]), {})[
            int(r["seed"])
        ] = float(r["gauge_gap"])

    use_house_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    colours = {"chiral": PALETTE["coral"], "structural_nambu": PALETTE["ink"]}
    fit_rows: list[dict[str, Any]] = []

    for model, per_n in sorted(by_model.items()):
        ns = sorted(per_n)
        values = [list(per_n[n].values()) for n in ns]
        medians = [statistics.median(v) for v in values]
        worst = [max(v) for v in values]
        lo, hi = zip(*(_iqr(v) for v in values), strict=True)

        colour = colours.get(model, PALETTE["slate"])
        ax.plot(ns, medians, "o-", color=colour, label=f"{model} (median)")
        ax.fill_between(ns, lo, hi, color=colour, alpha=0.15, label=f"{model} IQR")
        ax.scatter(
            ns,
            worst,
            marker="x",
            color=colour,
            alpha=0.7,
            label=f"{model} (worst seed)",
        )

        fitted_ns = [n for n, v in zip(ns, medians, strict=True) if v > floor]
        if len(fitted_ns) >= 2:
            fitted_medians = [v for v in medians if v > floor]
            slope, intercept = np.polyfit(fitted_ns, np.log(fitted_medians), 1)
            fitted_vals = [math.exp(intercept + slope * n) for n in fitted_ns]
            ax.plot(fitted_ns, fitted_vals, "--", color=colour, alpha=0.8)

        b_median, b_min, b_max = fit_decay_constant(per_n, floor)
        fit_rows.append(
            {
                "model": model,
                "b_fit_median": b_median,
                "b_fit_min": b_min,
                "b_fit_max": b_max,
                "predicted_2_over_xi": predicted_slope,
                "delta": delta,
            }
        )

    anchor_model = (
        "structural_nambu" if "structural_nambu" in by_model else next(iter(by_model))
    )
    anchor_ns = sorted(by_model[anchor_model])
    anchor_n0 = anchor_ns[0]
    anchor_val = statistics.median(by_model[anchor_model][anchor_n0].values())
    pred_ns = np.linspace(anchor_ns[0], anchor_ns[-1], 100)
    pred_vals = anchor_val * np.exp(-predicted_slope * (pred_ns - anchor_n0))
    ax.plot(
        pred_ns,
        pred_vals,
        ":",
        color=PALETTE["teal"],
        linewidth=2,
        label=f"parameter-free 2/xi = {predicted_slope:.3f}",
    )

    ax.set_yscale("log")
    ax.set_xlabel("N (chain length)")
    ax.set_ylabel("gauge_gap = raw - pair density MAE")
    ax.set_title(f"Selecting-signal decay vs system size (Delta = {delta})")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "scaling_gauge_gap.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_csv(fit_rows, out_dir / "scaling_fit.csv")

    return fig_path


def render_budget_plateau_figure(csv_path: Path, out_dir: Path) -> Path:
    """Plots ``gauge_gap`` vs AdamW budget at the ``--budget-sweep`` top rung.

    A flat line over the last two budgets is the plateau control: it shows
    the scaling trend in ``render_scaling_figure`` reflects the physics
    rather than undertraining of the largest chains.
    """
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{csv_path} has no rows")

    by_model: dict[str, dict[int, list[float]]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {}).setdefault(
            int(r["adam_epochs"]), []
        ).append(float(r["gauge_gap"]))

    use_house_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    colours = {"chiral": PALETTE["coral"], "structural_nambu": PALETTE["ink"]}
    for model, per_budget in sorted(by_model.items()):
        budgets = sorted(per_budget)
        medians = [statistics.median(per_budget[b]) for b in budgets]
        lo, hi = zip(*(_iqr(per_budget[b]) for b in budgets), strict=True)
        colour = colours.get(model, PALETTE["slate"])
        ax.plot(budgets, medians, "o-", color=colour, label=model)
        ax.fill_between(budgets, lo, hi, color=colour, alpha=0.15)

    ax.set_yscale("log")
    ax.set_xlabel("AdamW epochs")
    ax.set_ylabel("gauge_gap")
    ax.set_title(f"Budget-plateau control at N={rows[0]['n_sites']}")
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "budget_plateau.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def main() -> list[dict[str, Any]]:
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
    args = parser.parse_args()
    dtype = torch.float64 if args.float64 else torch.float32

    if args.figures_only is not None:
        written = render_figures_only(args.figures_only, args.delta)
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
    session = Session(
        name="chiral-n-sweep-budget" if sweep else "chiral-n-sweep",
        output_root=Path(__file__).resolve().parents[1] / "results" / "logs",
        enable_mlflow=False,
    )

    if sweep:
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
                "lbfgs_epochs": TWO_PHASE.lbfgs_epochs,
                "float64": args.float64,
            }
        )
        rows = run_budget_sweep(
            session,
            n_sites=n_sites,
            seeds=args.seeds,
            budgets=budgets,
            delta=args.delta,
            dtype=dtype,
        )
        out = args.out or (session.path() / "chiral_n_sweep_budget.csv")
        write_csv(rows, out)
        session.info(f"wrote {out}")

        print("\n" + summarise_budget_sweep(rows) + "\n")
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
            "lbfgs_epochs": TWO_PHASE.lbfgs_epochs,
            "float64": args.float64,
        }
    )

    budget = {"chiral": args.chiral_epochs, "structural_nambu": args.nambu_epochs}
    rows = []
    for n_sites in args.n_values:
        for kind in MODELS:
            for seed in args.seeds:
                rows.append(
                    train_one(
                        kind,
                        n_sites,
                        seed,
                        budget[kind],
                        session,
                        delta=args.delta,
                        dtype=dtype,
                    )
                )

    out = args.out or (session.path() / "chiral_n_sweep.csv")
    write_csv(rows, out)
    session.info(f"wrote {out}")

    print("\n" + summarise(rows) + "\n")
    print(f"n-sweep rows: {out}")

    fig_path = render_scaling_figure(out, session.path("figures"))
    print(f"scaling figure: {fig_path}")
    return rows


if __name__ == "__main__":
    main()
