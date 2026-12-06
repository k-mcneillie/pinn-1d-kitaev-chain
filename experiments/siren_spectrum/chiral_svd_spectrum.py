r"""Full-SVD chiral PINN: the whole BdG spectrum and the individual Majoranas.

Trains the ``ChiralSVD`` preset (``SirenPINNChiralFull`` + ``ChiralSVDLoss``)
on the 1-D Kitaev chain (``N = 20``) and reports, per seed:

- the shared lowest-pair columns of ``four_model_comparison.csv``
  (``e_mae_{full,topological,trivial}``, ``subspace_infidelity_{mean,max}``,
  ``edge_mae``, ``reflection_residual``, ``psi_norm``), computed through
  ``ChiralFullToBdGAdapter`` with the same ``BdGEvaluationProbe``,
  ``MU_GRID`` and Hamiltonian, so a row drops straight into that table; and
- whole-spectrum columns only this model can produce:
  ``spectrum_mae``, ``spectrum_mae_bulk``, ``spectrum_mae_nearzero``,
  ``spectrum_max_abs`` and ``det_sign_agreement`` (fraction of the grid on
  which the frame's ``sign(det h)`` matches the analytic value); then
- after ``wall_seconds``, the run's environment from
  ``trainkit.describe_environment``: ``torch``, ``numpy``, ``python``,
  ``platform``, and the ``device`` and ``dtype`` the seed trained in.

Per-seed figures: the ``2N`` predicted spectrum over exact diagonalisation,
the reconstructed left/right Majorana densities across the topological
phase, and the ``sign(det h)`` invariant with ``sigma_min(mu)``. With two or
more seeds a frame-reproducibility panel contrasts the gauge-invariant
per-triple density dispersion (expected ~0) with the gauge-dependent frame
dispersion.

    python experiments/siren_spectrum/chiral_svd_spectrum.py
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 1 2 \
        --epochs 3000
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 \
        --gauge-weight 1e-3
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 \
        --reweight-eps 1e-2
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 \
        --curriculum-triples 2
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --sigma-source rayleigh --seeds 0
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --sigma-source rayleigh --float64
    python experiments/siren_spectrum/chiral_svd_spectrum.py --smoke
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --figures-only results/logs/<session>
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any

import torch
from _figures import render_figures_only, save_frame_reproducibility, save_svd_figures
from _metrics import (
    lowest_pair_metrics,
    physical_criteria,
    spectrum_metrics,
    write_rows,
)
from sesh import Session

from analysis import save_figures
from analysis.visualisation import add_journal_flag, style_dir, use_style
from siren_lowest import BdGEvaluationProbe
from siren_spectrum import ChiralSVD
from trainkit import describe_environment, train
from trainkit.preset import default_dtype


def train_one(
    preset: ChiralSVD,
    seed: int,
    session: Session,
    *,
    dtype: torch.dtype = torch.float32,
    **overrides: Any,
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Train one seed and save its checkpoint and figures.

    Args:
        preset: The preset to train.
        seed: The training seed.
        session: The session that receives logs, checkpoint and figures.
        dtype: The default dtype during training.
        **overrides: Flat config overrides passed to ``trainkit.train``.

    Returns:
        The seed's CSV row and the trained model.
    """
    if dtype == torch.float64:
        session.info("training in float64")
    epochs = overrides.get("adam_epochs", preset.two_phase.adam_epochs)
    session.info(
        f"--- chiral_svd seed={seed} epochs={epochs} gauge={preset.gauge_weight} ---"
    )
    probe = BdGEvaluationProbe(
        preset.problem,
        mu_grid=preset.mu_grid,
        every=preset.probe_every,
        session=session,
        adapt=preset.adapt,
    )
    run = train(
        preset, seed=seed, session=session, dtype=dtype, callbacks=[probe], **overrides
    )
    trained, device = run.model, run.device
    ckpt_dir = session.path("checkpoints", preset.name)
    torch.save(trained.state_dict(), ckpt_dir / f"seed_{seed}.pt")

    # Score in the training dtype: not every helper takes its dtype from the model.
    with default_dtype(dtype):
        fig_dir = save_figures(run)["loss_history"].parent
        save_svd_figures(trained, fig_dir, preset, device)

        adapter = preset.adapt(trained).to(device)
        reweight_eps = preset.reweight_eps
        row: dict[str, Any] = {
            "model": "chiral_svd",
            "seed": seed,
            "adam_epochs": run.two_phase.adam_epochs,
            "sigma_source": preset.sigma_source,
            "float64": dtype == torch.float64,
            "gauge_weight": preset.gauge_weight,
            "reweight_eps": reweight_eps if reweight_eps is not None else 0.0,
            "curriculum_triples": preset.curriculum_triples,
        }
        row.update(lowest_pair_metrics(run.history, adapter, str(device)))
        row.update(spectrum_metrics(run))
        row.update(physical_criteria(adapter, preset.mu_grid, device))
    row["wall_seconds"] = round(run.wall_seconds, 1)
    row.update(describe_environment(device, dtype))
    session.info(
        f"[chiral_svd seed={seed}] E MAE full {row['e_mae_full']:.3e} | "
        f"spectrum MAE {row['spectrum_mae']:.3e} "
        f"(bulk {row['spectrum_mae_bulk']:.3e}) | "
        f"topo infidelity {row['infidelity_topological']:.3e} | "
        f"sigma_1/sigma_2 {row['sigma_gap_ratio']:.2e} | "
        f"Majorana loc {row['majorana_localisation']:.3f} | "
        f"det-sign agree {row['det_sign_agreement']:.3f}"
    )
    return row, trained


def summarise(rows: list[dict[str, Any]]) -> str:
    """Return the median over seeds of the headline columns as a table.

    The physical near-zero criteria (topological subspace infidelity,
    ``sigma_1 / sigma_2``, Majorana localisation) lead; the raw spectrum
    MAE and its near-zero split follow as reference, since below the
    finite-size splitting the latter measures precision rather than physics.

    Args:
        rows: One CSV row per seed.

    Returns:
        A two-line table: column names, then medians.
    """
    keys = (
        "infidelity_topological",
        "sigma_gap_ratio",
        "majorana_localisation",
        "det_sign_agreement",
        "spectrum_mae_bulk",
        "spectrum_mae",
        "spectrum_mae_nearzero",
        "e_mae_full",
    )
    head = "  ".join(f"{k:>22}" for k in keys)
    cells = [f"{statistics.median(r[k] for r in rows):.3e}" for k in keys]
    return head + "\n" + "  ".join(f"{c:>22}" for c in cells)


def main() -> list[dict[str, Any]]:
    """Parse the command line, then train or re-render.

    Returns:
        The CSV rows written; empty for ``--figures-only``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        type=Path,
        default=None,
        metavar="SESSION_DIR",
        help="skip training; re-render the custom figures from this session",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument(
        "--sigma-source",
        choices=("head", "rayleigh"),
        default="head",
        help="softplus head (default) or the Rayleigh readout |u_k^T h v_k|",
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="train in double precision (CPU only; raises the sigma_min floor)",
    )
    parser.add_argument(
        "--lbfgs-epochs",
        type=int,
        default=300,
        help="L-BFGS refinement epochs after AdamW (0 to skip; for fast pilots)",
    )
    parser.add_argument("--gauge-weight", type=float, default=0.0)
    parser.add_argument(
        "--reweight-eps",
        type=float,
        default=None,
        metavar="EPS",
        help="per-column 1/max(sigma_k, EPS)^2 residual reweighting (default: off)",
    )
    parser.add_argument(
        "--curriculum-triples",
        type=int,
        default=0,
        metavar="K",
        help="down-weight the K smallest triples early in training (default: 0, off)",
    )
    parser.add_argument("--curriculum-hold", type=int, default=500)
    parser.add_argument("--curriculum-ramp", type=int, default=1000)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one seed, tiny budget, for an end-to-end shakedown",
    )
    parser.add_argument("--out", type=Path, default=None)
    add_journal_flag(parser)
    args = parser.parse_args()
    use_style(args.journal)

    if args.figures_only is not None:
        written = render_figures_only(args.figures_only)
        for path in written:
            print(f"figure  {path}")
        print(f"re-rendered {len(written)} figures")
        return []

    preset = ChiralSVD(
        sigma_source=args.sigma_source,
        gauge_weight=args.gauge_weight,
        reweight_eps=args.reweight_eps,
        curriculum_triples=args.curriculum_triples,
        curriculum_hold=args.curriculum_hold,
        curriculum_ramp=args.curriculum_ramp,
    )
    # The smoke copy carries its own budget, curriculum schedule and probe interval.
    budget = {"adam_epochs": args.epochs, "lbfgs_epochs": args.lbfgs_epochs}
    if args.smoke:
        preset, budget = preset.smoke(), {}
    seeds = [0] if args.smoke else args.seeds
    epochs = budget.get("adam_epochs", preset.two_phase.adam_epochs)
    dtype = torch.float64 if args.float64 else torch.float32

    session = Session(
        name="chiral-svd-spectrum",
        output_root=Path(__file__).resolve().parents[2] / "results" / "logs",
        enable_mlflow=False,
    )
    session.info(f"seeds={seeds} epochs={epochs} gauge_weight={args.gauge_weight}")
    session.log_params(
        {
            "t": preset.problem.hopping,
            "delta": preset.problem.pairing,
            "n_sites": preset.problem.n_sites,
            "seeds": seeds,
            "epochs": epochs,
            "gauge_weight": args.gauge_weight,
            "sigma_source": args.sigma_source,
            "float64": args.float64,
            "reweight_eps": args.reweight_eps,
            "curriculum_triples": args.curriculum_triples,
        }
    )

    rows: list[dict[str, Any]] = []
    models: list[torch.nn.Module] = []
    for seed in seeds:
        row, model = train_one(preset, seed, session, dtype=dtype, **budget)
        rows.append(row)
        models.append(model)

    out = args.out or (session.path() / "chiral_svd_spectrum.csv")
    write_rows(rows, out)
    session.info(f"wrote {out}")

    if len(rows) >= 2:
        repro_dir = style_dir(session.path("figures")) / preset.name
        device = next(models[0].parameters()).device
        save_frame_reproducibility(models, repro_dir, preset.mu_grid, device)

    print("\n" + summarise(rows) + "\n")
    print(f"chiral-svd rows: {out}")
    return rows


if __name__ == "__main__":
    main()
