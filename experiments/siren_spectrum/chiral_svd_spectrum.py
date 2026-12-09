r"""Full-SVD chiral PINN: the whole BdG spectrum and the individual Majoranas.

Trains the ``ChiralSVD`` preset on the 20-site chain. Each seed reports the
lowest-pair and full-spectrum errors, determinant-sign agreement, and the run
environment. The figures show the spectrum, Majorana densities, and determinant
sign. Runs with multiple seeds also compare density, raw frame, and sign-aligned
frame dispersion.

    python experiments/siren_spectrum/chiral_svd_spectrum.py
    python experiments/siren_spectrum/chiral_svd_spectrum.py --seeds 0 1 2 \
        --epochs 3000
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --sigma-source rayleigh --seeds 0
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --smoke --sigma-source signed_rayleigh
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --sigma-source rayleigh --float64
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --preset chiral_svd_symmetrised --smoke
    python experiments/siren_spectrum/chiral_svd_spectrum.py \
        --figures-only results/logs/<session>
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import torch
from _figures import (
    PRESETS,
    SIGMA_SOURCE_FILE,
    render_figures_only,
    save_frame_reproducibility,
    save_svd_figures,
)
from _metrics import given, physical_criteria, spectrum_metrics, summarise
from _spectrum_history import save_spectrum_convergence
from sesh import Session

from analysis import save_figures
from analysis.visualisation import (
    add_journal_flag,
    lowest_pair_metrics,
    style_dir,
    use_style,
)
from siren_lowest import BdGEvaluationProbe
from siren_spectrum import ChiralSVD, SigmaSource, SirenPINNChiralFull
from siren_spectrum.probes import record_spectrum_probe
from trainkit import (
    add_run_flags,
    describe_environment,
    open_session,
    run_dtype,
    save_checkpoint,
    smoke_scope,
    train,
    write_csv,
)
from trainkit.preset import default_dtype


def train_one(
    preset: ChiralSVD,
    seed: int,
    session: Session,
    *,
    dtype: torch.dtype = torch.float32,
    **overrides: Any,
) -> tuple[dict[str, Any], SirenPINNChiralFull]:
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
    epochs = overrides.get("adam_epochs", preset.two_phase.adam_epochs)
    session.info(
        f"--- {preset.name} seed={seed} epochs={epochs} gauge={preset.gauge_weight} ---"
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
    trained, device = cast(SirenPINNChiralFull, run.model), run.device
    checkpoint = save_checkpoint(run, preset.name)
    checkpoint.with_name(SIGMA_SOURCE_FILE).write_text(f"{preset.sigma_source.value}\n")

    # Score in the training dtype: not every helper takes its dtype from the model.
    with default_dtype(dtype):
        fig_dir = save_figures(run)["loss_history"].parent
        save_svd_figures(trained, fig_dir, preset, device)
        adapter = preset.adapt(trained).to(device)
        row: dict[str, Any] = {
            "model": preset.name,
            "seed": seed,
            "adam_epochs": run.two_phase.adam_epochs,
            "sigma_source": preset.sigma_source.value,
            "float64": dtype == torch.float64,
            "gauge_weight": preset.gauge_weight or 0.0,
            "reweight_eps": preset.reweight_eps or 0.0,
            "curriculum_triples": preset.curriculum_triples or 0,
        }
        row.update(
            lowest_pair_metrics(adapter, preset.problem, preset.mu_grid, device=device)
        )
        spectrum = spectrum_metrics(run)
        row.update(spectrum)
        row.update(physical_criteria(adapter, preset.mu_grid, device))
        final_epoch = len(run.history["train_loss"])
        probe_epochs = run.history.get("probe_spectrum_epoch")
        if not probe_epochs or probe_epochs[-1] != final_epoch:
            record_spectrum_probe(run.history, spectrum, final_epoch, session=session)
        split = run.split_epoch if final_epoch > run.split_epoch else None
        save_spectrum_convergence(run.history, split, fig_dir)
    row["wall_seconds"] = round(run.wall_seconds, 1)
    row.update(describe_environment(device, dtype))
    session.info(
        f"[{preset.name} seed={seed}] E MAE full {row['e_mae_full']:.3e} | "
        f"spectrum MAE {row['spectrum_mae']:.3e} "
        f"(bulk {row['spectrum_mae_bulk']:.3e}) | "
        f"topo infidelity {row['infidelity_topological']:.3e} | "
        f"sigma_1/sigma_2 {row['sigma_gap_ratio']:.2e} | "
        f"Majorana loc {row['majorana_localisation']:.3f} | "
        f"det-sign agree {row['det_sign_agreement']:.3f}"
    )
    return row, trained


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
        help="skip training; re-render checkpoint figures and logged spectrum probes",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        default="chiral_svd",
        help="full SVD with a hard mu -> -mu fold (default) or the symmetrised one",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="AdamW epochs (default: the preset's)",
    )
    parser.add_argument(
        "--lbfgs-epochs",
        type=int,
        default=None,
        help="L-BFGS refinement epochs, 0 to skip (default: the preset's)",
    )
    parser.add_argument(
        "--sigma-source",
        type=SigmaSource,
        choices=list(SigmaSource),
        default=None,
        metavar="{" + ",".join(s.value for s in SigmaSource) + "}",
        help="softplus head, absolute Rayleigh or signed Rayleigh readout "
        "(default: the preset's)",
    )
    parser.add_argument("--gauge-weight", type=float, default=None)
    parser.add_argument(
        "--reweight-eps",
        type=float,
        default=None,
        metavar="EPS",
        help="per-column 1/(sigma_k^2 + EPS^2) residual reweighting (default: off)",
    )
    parser.add_argument(
        "--curriculum-triples",
        type=int,
        default=None,
        metavar="K",
        help="down-weight the K smallest triples early in training (default: off)",
    )
    parser.add_argument("--curriculum-hold", type=int, default=None)
    parser.add_argument("--curriculum-ramp", type=int, default=None)
    add_run_flags(parser)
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

    named = PRESETS[args.preset](
        **given(
            sigma_source=args.sigma_source,
            gauge_weight=args.gauge_weight,
            reweight_eps=args.reweight_eps,
            curriculum_triples=args.curriculum_triples,
            curriculum_hold=args.curriculum_hold,
            curriculum_ramp=args.curriculum_ramp,
        )
    )
    presets, seeds = smoke_scope({named.name: named}, args.seeds, smoke=args.smoke)
    preset = presets[named.name]
    budget = given(adam_epochs=args.epochs, lbfgs_epochs=args.lbfgs_epochs)
    epochs = budget.get("adam_epochs", preset.two_phase.adam_epochs)
    dtype = run_dtype(args.float64)

    session = open_session("chiral-svd-spectrum", output_root=args.output_root)
    session.info(f"seeds={seeds} epochs={epochs} gauge_weight={preset.gauge_weight}")
    session.log_params(
        {
            "t": preset.problem.hopping,
            "delta": preset.problem.pairing,
            "n_sites": preset.problem.n_sites,
            "seeds": seeds,
            "epochs": epochs,
            "gauge_weight": preset.gauge_weight,
            "preset": preset.name,
            "sigma_source": preset.sigma_source.value,
            "float64": args.float64,
            "reweight_eps": preset.reweight_eps,
            "curriculum_triples": preset.curriculum_triples,
            "smoke": args.smoke,
        }
    )

    rows: list[dict[str, Any]] = []
    models: list[SirenPINNChiralFull] = []
    for seed in seeds:
        row, model = train_one(preset, seed, session, dtype=dtype, **budget)
        rows.append(row)
        models.append(model)

    out = args.out or (session.path() / "chiral_svd_spectrum.csv")
    write_csv(rows, out)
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
