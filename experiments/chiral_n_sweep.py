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
import contextlib
import csv
import math
import statistics
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator
from sesh import Session

from kitaev.analytical import KitaevChainHamiltonian
from kitaev.data.sampling_region import SamplingRegion
from kitaev.models import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINNChiral,
    SirenPINNNambuFolded,
)
from kitaev.training import BdGEvaluationProbe, TwoPhaseConfig, run_two_phase
from kitaev.training.config import TrainerConfig
from kitaev.training.loss import ChiralFSMLoss, NambuFSMLoss
from kitaev.training.sampling import SamplingConfig, build_sampling
from kitaev.training.trainer import _build_kitaev_operators
from kitaev.visualisation import (
    PALETTE,
    fsm_convergence_floor,
    rerender_wavefunctions,
    save_run_figures,
    use_house_style,
)
from kitaev.visualisation.evaluation import _model_dtype

T = 1.0
DEFAULT_DELTA = 0.5
TRANSITION = 2.0 * T
MU_GRID = np.linspace(-4.0, 4.0, 240)
#: Shared AdamW-epoch ladder for ``--budget-sweep``, applied to both models.
BUDGET_SWEEP_DEFAULT = (3000, 6000, 9000, 13500, 18000)
#: Below this, a measured ``gauge_gap`` is round-off, not signal (see
#: ``docs/markdown/derivations/under-determination-and-n-scaling.md`` §4).
NOISE_FLOOR = {"float64": 5e-13, "float32": 5e-7}

# The half-domain mixture from four_model_comparison.py; N-independent (mu
# ranges only), so it is reused verbatim for every rung of the ladder.
HALF_REGIONS = (
    SamplingRegion(low=0.01, high=4.0, weight=1.0),
    SamplingRegion(low=1.7, high=2.6, weight=1.5),
    SamplingRegion(low=2.0, high=4.0, weight=0.5),
)
HALF_BATCH = 1024
STEPS_PER_EPOCH = 8

# Per-model plot settings for save_run_figures, matching the recipes in
# four_model_comparison.py (both models here train on the folded half
# domain, so structural_fold is True for both).
PLOT_PARAMS: dict[str, dict[str, Any]] = {
    "chiral": {
        "model_label": "chiral PINN",
        "component_keys": ("fsm", "var", "lam_mean"),
        "fsm_floor_factor": 2.0,  # loss_fsm = mean||hv||^2 + mean||h^T u||^2
    },
    "structural_nambu": {
        "model_label": "structural Nambu",
        "component_keys": ("fsm", "var"),
        "fsm_floor_factor": 1.0,
    },
}


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Temporarily sets the global default dtype.

    ``MuSampler.sample`` (streaming ``mu`` batches drawn lazily during
    ``run_two_phase``, and the frozen val/L-BFGS pools built once by
    ``_loaders``) creates tensors with ``torch.rand`` and no explicit
    ``dtype``, so it always picks up ``torch.get_default_dtype()`` at call
    time. This is the one place that has to change for a model to actually
    train in double precision: the model's own parameters follow whatever
    dtype is in effect at construction, but the ``mu`` batches it is fed
    depend on the dtype in effect at *sampling* time, which happens
    throughout training, not just at construction.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def evaluate(
    adapter: Any, n_sites: int, device: str, delta: float
) -> tuple[float, float, float, float, float]:
    """One eigh sweep -> (e_mae_topo, infid_mean, infid_max, pair_mae, raw_mae).

    ``pair_mae`` uses the projector diagonal of the 2-D near-zero subspace
    (gauge-invariant); ``raw_mae`` compares a single predicted vector's
    per-site density against one eigh eigenvector (gauge-dependent). Both
    are averaged over ``|mu| < 2t``. The ``mu`` grid is built in the
    adapter's own dtype (see ``_model_dtype``), matching the probe
    (``kitaev.training.probes.BdGEvaluationProbe``) and the visualisation
    sweeps (``kitaev.visualisation.evaluation``) so a ``--float64`` model is
    evaluated at full double precision rather than silently downcast.
    """
    adapter.eval()
    ham = KitaevChainHamiltonian(n_sites=n_sites, hopping=T, pairing=delta)
    with torch.no_grad():
        e_t, psi_t = adapter(
            torch.tensor(MU_GRID[:, None], dtype=_model_dtype(adapter), device=device)
        )
    e_pred = np.abs(e_t.detach().cpu().numpy().reshape(-1))
    psi = psi_t.detach().cpu().numpy()
    psi = psi / np.linalg.norm(psi, axis=1, keepdims=True)

    topo = np.abs(MU_GRID) < TRANSITION
    e_exact = np.empty(MU_GRID.size)
    infid = np.empty(MU_GRID.size)
    pair_err: list[float] = []
    raw_err: list[float] = []
    for i, mu in enumerate(MU_GRID):
        w, vecs = np.linalg.eigh(ham.build(float(mu)))
        order = np.argsort(np.abs(w))
        e_exact[i] = np.abs(w[order[0]])
        near = vecs[:, order[:2]]
        infid[i] = 1.0 - np.linalg.norm(near.T @ psi[i])
        if not topo[i]:
            continue
        p_exact = (near[:n_sites, :] ** 2).sum(axis=1)
        ref = vecs[:, n_sites] ** 2
        u1 = psi[i]
        u2 = np.concatenate([psi[i, n_sites:], psi[i, :n_sites]])  # Xi @ psi
        u2 = u2 - (u1 @ u2) * u1
        nrm = np.linalg.norm(u2)
        u2 = u2 / nrm if nrm > 1e-9 else u2
        p_pred = u1[:n_sites] ** 2 + u2[:n_sites] ** 2
        pair_err.append(float(np.abs(p_pred - p_exact).mean()))
        raw_err.append(
            float(
                (
                    np.abs(psi[i, :n_sites] ** 2 - ref[:n_sites])
                    + np.abs(psi[i, n_sites:] ** 2 - ref[n_sites:])
                ).mean()
            )
        )
    return (
        float(np.abs(e_pred - e_exact)[topo].mean()),
        float(infid.mean()),
        float(infid.max()),
        float(np.mean(pair_err)),
        float(np.mean(raw_err)),
    )


def _loaders() -> tuple[Any, Any, Any]:
    train, _ = build_sampling(
        SamplingConfig(
            mode="infinite", batch_size=HALF_BATCH, steps_per_epoch=STEPS_PER_EPOCH
        ),
        HALF_REGIONS,
    )
    val, _ = build_sampling(
        SamplingConfig(mode="frozen", batch_size=HALF_BATCH, total_samples=HALF_BATCH),
        HALF_REGIONS,
    )
    lbfgs, _ = build_sampling(
        SamplingConfig(
            mode="frozen", batch_size=2 * HALF_BATCH, total_samples=2 * HALF_BATCH
        ),
        HALF_REGIONS,
    )
    return train, val, lbfgs


def train_one(
    kind: str,
    n_sites: int,
    seed: int,
    budget: int,
    session: Session,
    *,
    delta: float = DEFAULT_DELTA,
    dtype: torch.dtype = torch.float32,
    artefact_tag: str | None = None,
) -> dict[str, Any]:
    """Train one (model, N, seed) under a two-phase budget; return a metric row.

    ``artefact_tag`` inserts an extra path segment between ``N<n_sites>`` and
    the checkpoint/figure files (e.g. ``"adam_9000"`` for ``--budget-sweep``)
    so a budget ablation at a given ``N`` cannot collide with the main
    ladder's own run at that ``N``.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    # MPS (Apple Silicon) has no float64 support at all, so a --float64 run
    # is forced onto the CPU backend regardless of what's otherwise
    # available; CUDA and CPU both support double precision natively.
    acc = Accelerator(cpu=True) if dtype == torch.float64 else Accelerator()
    device = acc.device
    H_base, H_mu_diag, Xi = (
        x.to(device=device, dtype=dtype)
        for x in _build_kitaev_operators(n_sites, hopping=T, pairing=delta)
    )

    with _default_dtype(dtype):
        if kind == "chiral":
            model: torch.nn.Module = SirenPINNChiral(
                n_sites=n_sites, hidden_features=64, hidden_layers=2, input_scale=4.0
            )
            loss_fn: Any = ChiralFSMLoss(n_sites=n_sites, hopping=T, pairing=delta)

            def adapt(m: torch.nn.Module) -> Any:
                return ChiralToBdGAdapter(m, hopping=T, pairing=delta)
        else:
            model = SirenPINNNambuFolded(
                n_sites=2 * n_sites,
                hidden_features=64,
                hidden_layers=2,
                input_scale=4.0,
            )
            loss_fn = NambuFSMLoss()

            def adapt(m: torch.nn.Module) -> Any:
                return RayleighEnergyAdapter(
                    m, n_sites=n_sites, hopping=T, pairing=delta
                )

        train_loader, val_loader, lbfgs_loader = _loaders()
        two_phase = TwoPhaseConfig(
            adam_epochs=budget,
            adam_lr=8e-4,
            adam_weight_decay=1e-6,
            lbfgs_epochs=300,
            lbfgs_max_iter=25,
            lbfgs_history_size=20,
            lbfgs_line_search_fn="strong_wolfe",
        )
        base_config = TrainerConfig(
            epochs=1, print_freq=2000, patience=None, grad_clip_norm=1.0
        )
        probe = BdGEvaluationProbe(
            n_sites=n_sites,
            hopping=T,
            pairing=delta,
            mu_grid=MU_GRID,
            every=50,
            session=session,
            adapt=adapt,
        )

        session.info(
            f"--- {kind} N={n_sites} seed={seed} budget={budget} dtype={dtype} ---"
        )
        t0 = time.perf_counter()
        trained, history = run_two_phase(
            session=session,
            accelerator=acc,
            model=model,
            loss_fn=loss_fn,
            train_loader=train_loader,
            H_base=H_base,
            H_mu_diag=H_mu_diag,
            Xi=Xi,
            two_phase=two_phase,
            base_config=base_config,
            callbacks=[probe],
            val_loader=val_loader,
            lbfgs_train_loader=lbfgs_loader,
            lbfgs_callbacks=[probe],
        )
    wall = time.perf_counter() - t0

    adapter = adapt(trained).to(device)
    e_mae, infid_mean, infid_max, pair_mae, raw_mae = evaluate(
        adapter, n_sites, device, delta
    )

    # Same per-run artefacts as four_model_comparison: the trained weights
    # plus the standard figure set (loss_history, probe_history,
    # energy_sweep, eigenvector_agreement, wavefunctions, mu_reflection),
    # keyed by N (and, for the budget sweep, by artefact_tag) so nothing
    # collides across the ladder.
    plot = PLOT_PARAMS[kind]
    hamiltonian = KitaevChainHamiltonian(n_sites=n_sites, hopping=T, pairing=delta)
    tag = (artefact_tag,) if artefact_tag else ()
    ckpt_dir = session.path("checkpoints", kind, f"N{n_sites}", *tag)
    torch.save(trained.state_dict(), ckpt_dir / f"seed_{seed}.pt")
    save_run_figures(
        adapter=adapter,
        history=history,
        hamiltonian=hamiltonian,
        mu_grid=MU_GRID,
        out_dir=session.path("figures", kind, f"N{n_sites}", *tag, f"seed_{seed}"),
        model_label=f"{plot['model_label']} (N={n_sites})",
        component_keys=plot["component_keys"],
        weight_key=None,
        split_epoch=two_phase.adam_epochs,
        floor_value=fsm_convergence_floor(
            hamiltonian, MU_GRID, factor=plot["fsm_floor_factor"]
        ),
        structural_fold=True,
        device=device,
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
        "wall_seconds": round(wall, 1),
    }
    session.info(
        f"[{kind} N={n_sites} seed={seed}] E MAE topo {e_mae:.3e} | "
        f"infid {infid_mean:.3e} | pair {pair_mae:.3e} | raw {raw_mae:.3e} | "
        f"gap {raw_mae - pair_mae:.3e}"
    )
    return row


def summarise(rows: list[dict[str, Any]]) -> str:
    """Median over seeds of the headline columns, per (model, N)."""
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

    head = f"{'model':<18}{'N':>5}  " + "  ".join(f"{k:>24}" for k in keys)
    lines = [head, "-" * len(head)]
    for (model, n_sites), grp in sorted(groups.items()):
        cells = [f"{statistics.median(g[k] for g in grp):.3e}" for k in keys]
        lines.append(
            f"{model:<18}{n_sites:>5}  " + "  ".join(f"{c:>24}" for c in cells)
        )
    return "\n".join(lines)


def _rebuild_adapter(kind: str, n_sites: int, checkpoint: Path, delta: float) -> Any:
    """Load one ``seed_*.pt`` for ``(kind, n_sites)`` into its (E, psi) adapter.

    The model is built and cast to the checkpoint's own dtype (read off its
    first tensor) before ``load_state_dict``, rather than assuming
    ``float32``: ``nn.Module.load_state_dict`` silently casts a mismatched
    dtype via ``Tensor.copy_``, which would quietly discard precision for a
    ``--float64`` checkpoint instead of raising.
    """
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dtype = next(iter(state_dict.values())).dtype
    if kind == "chiral":
        model: torch.nn.Module = SirenPINNChiral(
            n_sites=n_sites, hidden_features=64, hidden_layers=2, input_scale=4.0
        ).to(dtype)
    else:
        model = SirenPINNNambuFolded(
            n_sites=2 * n_sites, hidden_features=64, hidden_layers=2, input_scale=4.0
        ).to(dtype)
    model.load_state_dict(state_dict)
    model.eval()
    if kind == "chiral":
        return ChiralToBdGAdapter(model, hopping=T, pairing=delta)
    return RayleighEnergyAdapter(model, n_sites=n_sites, hopping=T, pairing=delta)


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
    for kind in ("chiral", "structural_nambu"):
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
    for kind in ("chiral", "structural_nambu"):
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
    """Median over seeds of the headline columns, per (model, adam_epochs)."""
    keys = ("e_mae_topological", "subspace_infidelity_max", "gauge_gap")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["adam_epochs"]), []).append(r)

    head = f"{'model':<18}{'adam_epochs':>12}  " + "  ".join(f"{k:>24}" for k in keys)
    lines = [head, "-" * len(head)]
    for (model, budget), grp in sorted(groups.items()):
        cells = [f"{statistics.median(g[k] for g in grp):.3e}" for k in keys]
        lines.append(
            f"{model:<18}{budget:>12}  " + "  ".join(f"{c:>24}" for c in cells)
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

    fit_csv = out_dir / "scaling_fit.csv"
    with open(fit_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fit_rows)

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
        default=DEFAULT_DELTA,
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
                "lbfgs_epochs": 300,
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
        with open(out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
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
            "lbfgs_epochs": 300,
            "float64": args.float64,
        }
    )

    budget = {"chiral": args.chiral_epochs, "structural_nambu": args.nambu_epochs}
    rows = []
    for n_sites in args.n_values:
        for kind in ("chiral", "structural_nambu"):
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
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    session.info(f"wrote {out}")

    print("\n" + summarise(rows) + "\n")
    print(f"n-sweep rows: {out}")

    fig_path = render_scaling_figure(out, session.path("figures"))
    print(f"scaling figure: {fig_path}")
    return rows


if __name__ == "__main__":
    main()
