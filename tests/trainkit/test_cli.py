"""Tests for the flags the training scripts share."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from trainkit import add_run_flags, run_dtype, smoke_scope


@dataclass(frozen=True)
class _Budget:
    epochs: int = 1000

    def smoke(self) -> _Budget:
        return replace(self, epochs=2)


def test_the_flags_default_to_a_full_float32_run() -> None:
    parser = argparse.ArgumentParser()
    add_run_flags(parser)

    args = parser.parse_args([])

    assert (args.float64, args.smoke, args.output_root) == (False, False, None)
    assert run_dtype(args.float64) == torch.float32
    parsed = parser.parse_args(["--float64", "--smoke", "--output-root", "out"])
    assert run_dtype(parsed.float64) == torch.float64
    assert parsed.smoke and parsed.output_root == Path("out")


def test_smoke_shrinks_every_preset_and_keeps_the_first_seed() -> None:
    presets = {"a": _Budget(), "b": _Budget(500)}

    small, seeds = smoke_scope(presets, [3, 4, 5], smoke=True)
    full, all_seeds = smoke_scope(presets, [3, 4, 5], smoke=False)

    assert {n: p.epochs for n, p in small.items()} == {"a": 2, "b": 2}
    assert seeds == [3]
    assert full == presets and all_seeds == [3, 4, 5]
