"""Full-SVD chiral PINN: the whole BdG spectrum and the individual Majoranas.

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
  which the frame's ``sign(det h)`` matches the analytic value).

Per-seed figures: the ``2N`` predicted spectrum over exact diagonalisation,
the reconstructed left/right Majorana densities across the topological
phase, and the ``sign(det h)`` invariant with ``sigma_min(mu)``. With two or
more seeds a frame-reproducibility panel contrasts the gauge-invariant
per-triple density dispersion (expected ~0) with the gauge-dependent frame
dispersion.

    python experiments/siren_spectrum/chiral_svd_spectrum.py
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 1 2 \\
        --epochs 3000
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 \\
        --gauge-weight 1e-3
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 \\
        --reweight-eps 1e-2
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 \\
        --curriculum-triples 2
    python experiments/siren_spectrum/chiral_svd_spectrum.py \\
        --sigma-source rayleigh --seeds 0
    python experiments/siren_spectrum/chiral_svd_spectrum.py \\
        --sigma-source rayleigh --float64
    python experiments/siren_spectrum/chiral_svd_spectrum.py --smoke
    python experiments/siren_spectrum/chiral_svd_spectrum.py \\
        --figures-only results/logs/<session>
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sesh import Session

from analysis import save_figures
from analysis.visualisation import (
    frame_dispersions,
    plot_det_sign,
    plot_frame_reproducibility,
    plot_full_spectrum,
    plot_majorana_densities,
    sweep_majorana_densities,
    sweep_svd_spectrum,
)
from siren_lowest import BdGEvaluationProbe
from siren_spectrum import ChiralFullToBdGAdapter, ChiralSVD
from trainkit import Run, train
from trainkit.preset import default_dtype

# The preset the figures-only path re-renders with.
DEFAULT = ChiralSVD()

# mu values (topological phase) for the Majorana-density figure.
MAJORANA_MUS = (0.3, 0.9, 1.5, 1.9)


def _reflection_residual(adapter: torch.nn.Module, device: str) -> float:
    """max_mu | |E(mu)| - |E(-mu)| | over [0, 4t] -- 0 iff mu-parity is exact."""
    adapter.eval()
    half = np.linspace(0.0, 4.0, 200)[:, None]
    with torch.no_grad():
        pos = torch.tensor(half, dtype=torch.get_default_dtype(), device=device)
        e_pos = np.abs(adapter(pos)[0].detach().cpu().numpy().ravel())
        e_neg = np.abs(adapter(-pos)[0].detach().cpu().numpy().ravel())
    return float(np.abs(e_pos - e_neg).max())


def _lowest_pair_metrics(history: Any, adapter: torch.nn.Module, device: str) -> dict:
    """Shared columns, from the BdGEvaluationProbe history plus the reflection."""
    return {
        "e_mae_full": history["probe_e_mae"][-1],
        "e_mae_topological": history["probe_e_mae_topological"][-1],
        "e_mae_trivial": history["probe_e_mae_trivial"][-1],
        "subspace_infidelity_mean": history["probe_subspace_infidelity"][-1],
        "subspace_infidelity_max": history["probe_subspace_infidelity_max"][-1],
        "edge_mae": history["probe_edge_mae"][-1],
        "reflection_residual": _reflection_residual(adapter, device),
        "psi_norm": history["probe_psi_norm"][-1],
    }


def _spectrum_metrics(run: Run[ChiralSVD]) -> dict:
    """Whole-spectrum columns, from the SpectrumEvaluationProbe history."""
    history, problem = run.history, run.preset.problem
    sweep = sweep_svd_spectrum(
        run.model, problem.hamiltonian(), run.preset.mu_grid, device=run.device
    )
    agreement = np.mean(sweep.det_sign_pred == sweep.det_sign_exact)
    return {
        "spectrum_mae": history["probe_spectrum_mae"][-1],
        "spectrum_mae_bulk": history["probe_spectrum_mae_bulk"][-1],
        "spectrum_mae_nearzero": history["probe_spectrum_mae_nearzero"][-1],
        "spectrum_max_abs": history["probe_spectrum_max_abs"][-1],
        "det_sign_agreement": float(agreement),
    }


def _physical_criteria(
    adapter: ChiralFullToBdGAdapter, mu_grid: np.ndarray, device: torch.device
) -> dict:
    """Gauge-robust pass criteria for the near-zero sector (A3).

    Below the finite-size splitting the *value* of ``sigma_min`` is not
    physical -- what matters is that the near-zero subspace is right, that
    ``sigma_1 << sigma_2``, and that each individual Majorana localises on
    one end. Reported alongside (not instead of) the raw spectrum MAE.
    """
    problem = adapter.problem
    ham = problem.hamiltonian()
    mus = mu_grid[np.abs(mu_grid) < problem.transition]
    x = torch.tensor(mus[:, None], dtype=torch.get_default_dtype(), device=device)
    with torch.no_grad():
        _e, psi = adapter(x)
        u_mat, sigma, v_mat = adapter.model(x)
    psi = psi.cpu().numpy()
    psi = psi / np.clip(np.linalg.norm(psi, axis=1), 1e-12, None)[:, None]
    sigma = sigma.cpu().numpy()
    half = problem.n_sites // 2

    infids, ratios, locs = [], [], []
    for i, mu in enumerate(mus):
        w, vecs = np.linalg.eigh(ham.build(float(mu)))
        near = vecs[:, np.argsort(np.abs(w))[:2]]
        infids.append(1.0 - float(np.linalg.norm(near.T @ psi[i])))
        ordered = np.sort(sigma[i])
        ratios.append(ordered[0] / max(ordered[1], 1e-30))
        k = int(sigma[i].argmin())
        u_sq = (u_mat[i, :, k].cpu().numpy()) ** 2
        v_sq = (v_mat[i, :, k].cpu().numpy()) ** 2
        locs.append(
            0.5 * max(u_sq[:half].sum(), u_sq[half:].sum())
            + 0.5 * max(v_sq[:half].sum(), v_sq[half:].sum())
        )
    return {
        "infidelity_topological": float(np.mean(infids)),
        "sigma_gap_ratio": float(np.median(ratios)),
        "majorana_localisation": float(np.mean(locs)),
    }


def save_svd_figures(
    model: torch.nn.Module,
    out_dir: Path,
    preset: ChiralSVD = DEFAULT,
    device: torch.device | str = "cpu",
) -> list[Path]:
    """Save one seed's full-spectrum, Majorana-density and sign(det h) figures."""
    hamiltonian = preset.problem.hamiltonian()
    sweep = sweep_svd_spectrum(model, hamiltonian, preset.mu_grid, device=device)
    majoranas = sweep_majorana_densities(
        model, hamiltonian, MAJORANA_MUS, device=device
    )
    paths = [
        out_dir / "full_spectrum_vs_eigh.png",
        out_dir / "majorana_left_right_densities.png",
        out_dir / "det_sign_invariant.png",
    ]
    figures = (
        plot_full_spectrum(sweep, hopping=hamiltonian.hopping, save_path=paths[0]),
        plot_majorana_densities(majoranas, save_path=paths[1]),
        plot_det_sign(sweep, hopping=hamiltonian.hopping, save_path=paths[2]),
    )
    for fig in figures:
        plt.close(fig)
    return paths


def save_frame_reproducibility(
    models: list[torch.nn.Module],
    out_dir: Path,
    mu_grid: np.ndarray = DEFAULT.mu_grid,
    device: torch.device | str = "cpu",
) -> Path:
    """Write the inter-seed frame-reproducibility CSV and figure; return the figure."""
    density_std, frame_std = frame_dispersions(models, mu_grid, device=device)
    with open(out_dir / "frame_reproducibility.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerow(["frame_density_dispersion", density_std])
        writer.writerow(["frame_vector_dispersion", frame_std])
        writer.writerow(["gauge_gap", frame_std - density_std])
    out_png = out_dir / "frame_reproducibility.png"
    fig = plot_frame_reproducibility(
        density_std, frame_std, n_seeds=len(models), save_path=out_png
    )
    plt.close(fig)
    return out_png


def train_one(
    preset: ChiralSVD,
    seed: int,
    session: Session,
    *,
    dtype: torch.dtype = torch.float32,
    **overrides: Any,
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Train one seed, save its checkpoint and figures; return its row and model."""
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

    # Score in the training dtype: the helpers build their inputs in the default.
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
        row.update(_lowest_pair_metrics(run.history, adapter, str(device)))
        row.update(_spectrum_metrics(run))
        row.update(_physical_criteria(adapter, preset.mu_grid, device))
    row["wall_seconds"] = round(run.wall_seconds, 1)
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


def load_checkpoint(checkpoint: Path) -> torch.nn.Module:
    """Rebuild a seed's model from its checkpoint, inferring sigma_source and dtype."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sigma_source = "head" if "head_s.weight" in state else "rayleigh"
    with default_dtype(next(iter(state.values())).dtype):
        model = ChiralSVD(sigma_source=sigma_source).build_model()
    model.load_state_dict(state)
    model.eval()
    return model


def render_figures_only(session_dir: Path) -> list[Path]:
    """Re-render the three custom per-seed figures from a finished run's checkpoints."""
    written: list[Path] = []
    checkpoints = sorted((session_dir / "checkpoints" / "chiral_svd").glob("seed_*.pt"))
    models: list[torch.nn.Module] = []
    for ckpt in checkpoints:
        out_dir = session_dir / "figures" / "chiral_svd" / ckpt.stem
        if not out_dir.is_dir():
            continue
        model = load_checkpoint(ckpt)
        models.append(model)
        written.extend(save_svd_figures(model, out_dir))
    if len(models) >= 2:
        repro_dir = session_dir / "figures" / "chiral_svd"
        written.append(save_frame_reproducibility(models, repro_dir))
    return written


def summarise(rows: list[dict[str, Any]]) -> str:
    """Median over seeds of the headline columns.

    The physical near-zero criteria (topological subspace infidelity,
    ``sigma_1 / sigma_2``, Majorana localisation) lead; the raw spectrum
    MAE and its near-zero split follow as reference, since below the
    finite-size splitting the latter measures precision, not physics.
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
    args = parser.parse_args()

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
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    session.info(f"wrote {out}")

    if len(rows) >= 2:
        repro_dir = session.path("figures", preset.name)
        device = next(models[0].parameters()).device
        save_frame_reproducibility(models, repro_dir, preset.mu_grid, device)

    print("\n" + summarise(rows) + "\n")
    print(f"chiral-svd rows: {out}")
    return rows


if __name__ == "__main__":
    main()
