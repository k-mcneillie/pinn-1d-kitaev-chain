"""How the full-SVD model reads its singular values."""

from __future__ import annotations

from enum import Enum


class SigmaSource(Enum):
    """The readout of the full-SVD model's singular values.

    The values are the spellings used in checkpoint sidecar files and on the
    command line.

    Attributes:
        HEAD: ``softplus`` of a learned linear head; non-negative.
        RAYLEIGH: ``|u_k^T h(mu) v_k|`` read off the frames; no head.
        SIGNED_RAYLEIGH: ``u_k^T h(mu) v_k`` with unreflected frames on the
            positive half-domain; entries may be negative.
    """

    HEAD = "head"
    RAYLEIGH = "rayleigh"
    SIGNED_RAYLEIGH = "signed_rayleigh"
