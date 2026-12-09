"""Save full-spectrum convergence plots from live probes or saved run logs."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.visualisation import plot_spectrum_convergence
from trainkit import TrainingHistory

_SEED = re.compile(r"--- (\w+) seed=(-?\d+) epochs=(\d+) ")
_NUMBER = r"([+-]?(?:\d*\.\d+|\d+\.?)(?:[eE][+-]?\d+)?)"
_PROBE = re.compile(
    rf"spectrum probe \| step\s+(\d+) \| MAE {_NUMBER} "
    rf"\(near-zero {_NUMBER}, bulk {_NUMBER}\) \| max {_NUMBER}"
)
_METRICS = (
    "probe_spectrum_epoch",
    "probe_spectrum_mae",
    "probe_spectrum_mae_nearzero",
    "probe_spectrum_mae_bulk",
    "probe_spectrum_max_abs",
)


def read_spectrum_histories(
    run_log: Path,
) -> dict[tuple[str, str], tuple[TrainingHistory, int | None]]:
    """Recover each seed's logged spectrum probes and optimiser handover.

    Args:
        run_log: The archived session log, which may be absent.

    Returns:
        Histories keyed by the preset name and checkpoint stem.
    """
    histories: dict[tuple[str, str], tuple[TrainingHistory, int | None]] = {}
    if not run_log.is_file():
        return histories

    key: tuple[str, str] | None = None
    history = TrainingHistory()
    budget = 0
    with run_log.open(encoding="utf-8") as stream:
        for line in stream:
            if header := _SEED.search(line):
                model, seed, epochs = header.groups()
                key, history = (model, f"seed_{seed}"), TrainingHistory()
                budget = int(epochs)
                histories[key] = (history, None)
            elif key is not None:
                if "--- Two-phase: L-BFGS fine-tuning ---" in line:
                    histories[key] = (history, budget)
                if probe := _PROBE.search(line):
                    for metric, value in zip(_METRICS, probe.groups(), strict=True):
                        history.record(metric, float(value))
    return histories


def save_spectrum_convergence(
    history: TrainingHistory, split_epoch: int | None, out_dir: Path
) -> list[Path]:
    """Write the spectrum convergence figure if the run recorded probe data.

    Args:
        history: Metrics recorded by the full-spectrum probe.
        split_epoch: AdamW to L-BFGS handover, if refinement ran.
        out_dir: Directory containing the seed's other figures.

    Returns:
        The figure path, or an empty list for a run without spectrum probes.
    """
    if "probe_spectrum_epoch" not in history:
        return []
    path = out_dir / "spectrum_convergence.png"
    fig = plot_spectrum_convergence(history, split_epoch=split_epoch, save_path=path)
    plt.close(fig)
    return [path]
