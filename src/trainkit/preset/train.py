"""Train a preset: seed, build, run the two-phase schedule, return a :class:`Run`.

See README.md, Design notes: train.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, PartialState
from sesh import Session

from ..callbacks import Callback
from ..config import TrainerConfig, TwoPhaseConfig
from ..two_phase import run_two_phase
from .config import LoaderConfig
from .interface import Preset
from .model import Run

#: ``TrainerConfig.epochs`` is set per phase by ``run_two_phase``, so it is
#: not a keyword of :func:`train`.
_NOT_ROUTED = frozenset({"epochs"})

#: Which config owns each flat keyword of :func:`train`.
_OWNER: dict[str, str] = {
    f.name: owner
    for owner, cls in (
        ("trainer", TrainerConfig),
        ("two_phase", TwoPhaseConfig),
        ("loaders", LoaderConfig),
    )
    for f in fields(cls)
    if f.name not in _NOT_ROUTED
}


@contextlib.contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Set the global default dtype for the duration of the block.

    See README.md, Design notes: default_dtype.

    Args:
        dtype: The floating-point dtype to make the default.

    Yields:
        Nothing; the previous default is restored on exit, also on error.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def default_output_root() -> Path:
    """Return ``results/logs`` under the project holding the working directory.

    The project is the nearest ancestor of the working directory, itself
    included, that holds a ``pyproject.toml``; without one it is the working
    directory.

    Returns:
        The directory new sessions are created in.
    """
    cwd = Path.cwd().resolve()
    root = next(
        (p for p in (cwd, *cwd.parents) if (p / "pyproject.toml").is_file()), cwd
    )
    return root / "results" / "logs"


def train[P: Preset](
    preset: P,
    *,
    seed: int = 0,
    session: Session | None = None,
    accelerator: Accelerator | None = None,
    cpu: bool = False,
    dtype: torch.dtype = torch.float32,
    callbacks: Sequence[Callback] = (),
    trainer: TrainerConfig | None = None,
    two_phase: TwoPhaseConfig | None = None,
    loaders: LoaderConfig | None = None,
    output_root: str | Path | None = None,
    **overrides: Any,
) -> Run[P]:
    """Seed, build and two-phase train one preset.

    Each flat keyword in ``overrides`` replaces the field of that name in
    whichever of the three configs owns it, applied on top of ``trainer``,
    ``two_phase`` and ``loaders`` (each defaulting to the preset's). See
    README.md, Design notes: train.

    Args:
        preset: The model to train.
        seed: Seed for torch and numpy, set before anything is built.
        session: The session to log to. Defaults to a new ``sesh.Session``
            named ``preset.name`` under ``output_root``.
        accelerator: Device placement. Defaults to the best device, or the
            CPU when ``cpu`` is set, for a float64 run or a ``cpu_only`` preset.
        cpu: Train on the CPU even when a GPU is available.
        dtype: Default dtype while building and training, so the model,
            the frozen pools and every streamed batch use it.
        callbacks: Callbacks to run after the preset's own, in both phases.
        trainer: Replaces ``preset.trainer``.
        two_phase: Replaces ``preset.two_phase``.
        loaders: Replaces ``preset.loaders``.
        output_root: Where the new session is created when ``session`` is
            not given. Defaults to :func:`default_output_root`.
        **overrides: Flat config fields, for example ``adam_epochs=500`` or
            ``batch_size=512``.

    Returns:
        The trained model with its history, preset, session and configs.

    Raises:
        TypeError: If a keyword names no field of the three configs, or
            names ``epochs``.
        ValueError: If both ``session`` and ``output_root`` are given, or if
            the run needs the CPU (``cpu``, float64 or a ``cpu_only`` preset)
            and ``accelerator`` is on another device.
    """
    if session is not None and output_root is not None:
        raise ValueError("Pass train() a session or an output_root, not both.")
    trainer, two_phase, loaders = _resolve_configs(
        preset, trainer=trainer, two_phase=two_phase, loaders=loaders, **overrides
    )
    needs_cpu = cpu or preset.cpu_only or dtype == torch.float64
    if accelerator is None:
        accelerator = _make_accelerator(cpu=needs_cpu)
    elif needs_cpu and accelerator.device.type != "cpu":
        raise ValueError(
            f"{type(preset).__name__} with cpu={cpu} and dtype={dtype} needs a CPU "
            f"accelerator, got {accelerator.device}."
        )
    if session is None:
        session = Session(
            name=preset.name,
            seed=seed,
            device=str(accelerator.device),
            output_root=Path(output_root or default_output_root()),
            enable_mlflow=False,
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    with default_dtype(dtype):
        model = preset.build_model()
        loss_fn = preset.build_loss(two_phase)
        data = preset.build_loaders(loaders)
        every = [*preset.build_callbacks(session), *callbacks]
        start = time.perf_counter()
        model, history = run_two_phase(
            session,
            accelerator,
            model,
            loss_fn,
            data.train,
            two_phase=two_phase,
            base_config=trainer,
            callbacks=every,
            val_loader=data.val,
            unlabeled_loader=data.unlabeled,
            lbfgs_train_loader=data.lbfgs_train,
            lbfgs_unlabeled_loader=data.lbfgs_unlabeled,
            lbfgs_callbacks=every,
        )
    return Run(
        model=model,
        history=history,
        preset=preset,
        session=session,
        device=accelerator.device,
        seed=seed,
        trainer=trainer,
        two_phase=two_phase,
        loaders=loaders,
        wall_seconds=time.perf_counter() - start,
    )


def _make_accelerator(*, cpu: bool) -> Accelerator:
    """Build an accelerator, resetting accelerate's process-wide state if needed.

    See README.md, Design notes: train (Device).

    Returns:
        An accelerator on the CPU if ``cpu``, otherwise on the default device.
    """
    if PartialState._shared_state and (PartialState().device.type == "cpu") != cpu:
        AcceleratorState._reset_state(reset_partial_state=True)
    return Accelerator(cpu=cpu)


def _resolve_configs(
    preset: Preset,
    *,
    trainer: TrainerConfig | None = None,
    two_phase: TwoPhaseConfig | None = None,
    loaders: LoaderConfig | None = None,
    **overrides: Any,
) -> tuple[TrainerConfig, TwoPhaseConfig, LoaderConfig]:
    """Apply full configs, then flat overrides, to the preset's defaults.

    Returns:
        The resolved ``(trainer, two_phase, loaders)`` configs.

    Raises:
        TypeError: If an override names no routable config field.
    """
    routed: dict[str, dict[str, Any]] = {"trainer": {}, "two_phase": {}, "loaders": {}}
    for name, value in overrides.items():
        if name not in _OWNER:
            hint = (
                " (each phase's epochs come from adam_epochs and lbfgs_epochs)"
                if name in _NOT_ROUTED
                else ""
            )
            raise TypeError(
                f"train() got an unexpected keyword argument {name!r}{hint}"
            )
        routed[_OWNER[name]][name] = value
    return (
        replace(trainer or preset.trainer, **routed["trainer"]),
        replace(two_phase or preset.two_phase, **routed["two_phase"]),
        replace(loaders or preset.loaders, **routed["loaders"]),
    )


if __name__ == "__main__":
    from dataclasses import dataclass

    from torch.utils.data import DataLoader, TensorDataset

    from ..loss import Loss
    from .model import Loaders

    class FitSquare(Loss):
        """Fit ``y = x^2`` at the batch inputs."""

        def __call__(
            self, model: torch.nn.Module, batch: tuple[torch.Tensor, ...], epoch: int
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
            """Return the mean squared error and its metric."""
            del epoch
            loss = (model(batch[0]) - batch[0] ** 2).pow(2).mean()
            return loss, {"mse": loss.detach()}

    @dataclass(frozen=True, kw_only=True)
    class Square(Preset):
        """A toy preset: a small MLP fitting ``x^2`` on ``[0, 1]``."""

        name: str = "square"

        def build_model(self) -> torch.nn.Module:
            """Return a one-hidden-layer MLP."""
            return torch.nn.Sequential(
                torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
            )

        def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
            """Return the squared-error loss."""
            del two_phase
            return FitSquare()

        def build_loaders(self, config: LoaderConfig) -> Loaders:
            """Return one frozen pool of ``batch_size`` points."""
            pool = TensorDataset(torch.rand(config.batch_size, 1))
            return Loaders(train=DataLoader(pool, batch_size=config.batch_size))

    class Quiet:
        """Discards log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Drop one line."""

    run = train(
        Square(),
        session=Quiet(),
        cpu=True,
        adam_epochs=40,
        lbfgs_epochs=5,
        batch_size=128,
    )
    losses = run.history["train_loss"]
    print(
        f"{run.preset.name}: {len(losses)} epochs, {losses[0]:.2e} -> {losses[-1]:.2e}"
    )
    assert len(losses) == 45 and run.split_epoch == 40 and losses[-1] < losses[0] / 10
