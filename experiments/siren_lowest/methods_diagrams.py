"""Render the lowest-mode SIREN methods figures in PRB style."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analysis.visualisation.style import INK, PHYS_REV_B, figure_size, style_context

OUTPUT = Path(__file__).resolve().parents[2] / "docs/figures/lowest_mode"
ACCENT = "#e5eff1"
NEUTRAL = "#f6f7f8"
EDGE = "#465768"
RULE = "#a8b4be"
CENTER = 3.375 / 2


def _canvas(
    height: float, columns: int = 2, footer: float = 0.0
) -> tuple[Figure, Axes]:
    """Create a fixed-width PRB canvas with manually chosen vertical proportions.

    Args:
        height: Height of the drawing area, in inches.
        columns: Journal columns the figure spans.
        footer: Extra height below ``y = 0`` for a footnote, in inches.

    Returns:
        A figure and a drawing surface with coordinates in inches.
    """
    width, _ = figure_size((7.0, height), columns=columns)
    fig = Figure(figsize=(width, height + footer))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(-footer, height))
    ax.set_axis_off()
    return fig, ax


def _label(
    ax: Axes,
    x: float,
    y: float,
    value: str,
    *,
    align: str = "center",
    bold: bool = False,
) -> None:
    ax.text(
        x,
        y,
        value,
        ha=align,
        va="center",
        color=INK,
        weight="bold" if bold else "normal",
        zorder=4,
    )


def _footnote(ax: Axes, value: str) -> None:
    ax.text(CENTER, -0.06, value, ha="center", va="center", color=INK, size="small")


def _node(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    detail: str = "",
    *,
    fill: str = NEUTRAL,
    linestyle: str = "-",
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=0.04",
            facecolor=fill,
            edgecolor=EDGE,
            linewidth=0.65,
            linestyle=linestyle,
            zorder=3,
        )
    )
    if detail:
        title_offset = 0.10 if "\n" not in detail else 0.157
        _label(ax, x, y + title_offset, title, bold=True)
        _label(ax, x, y - 0.08, detail)
    else:
        _label(ax, x, y, title, bold=True)


def _line(ax: Axes, *points: tuple[float, float], color: str = EDGE) -> None:
    xs, ys = zip(*points, strict=True)
    ax.plot(xs, ys, color=color, lw=0.65, zorder=2, solid_capstyle="butt")


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.65,
            color=EDGE,
            shrinkA=0,
            shrinkB=1,
            zorder=2,
        )
    )


def _heading(ax: Axes, left: float, right: float, y: float, label: str) -> None:
    _label(ax, left, y, label, align="left", bold=True)
    _line(ax, (left, y - 0.125), (right, y - 0.125), color=RULE)


def _connect_row(ax: Axes, y: float, boxes: Sequence[tuple[float, float]]) -> None:
    for (x0, w0), (x1, w1) in zip(boxes[:-1], boxes[1:], strict=True):
        _arrow(ax, (x0 + w0 / 2, y), (x1 - w1 / 2, y))


def _architecture() -> Figure:
    fig, ax = _canvas(1.70)
    _heading(ax, 0.17, 1.98, 1.49, "Chemical-potential input")
    _heading(ax, 2.13, 3.91, 1.49, "SIREN backbone")
    _heading(ax, 4.05, 4.88, 1.49, "Head")
    _heading(ax, 5.02, 6.11, 1.49, "State processing")
    _heading(ax, 6.25, 6.83, 1.49, "Readout")

    y, height = 0.91, 0.62
    nodes = (
        (0.55, 0.76, r"$\mu$", r"$B\times1$", NEUTRAL),
        (1.50, 0.96, "Route and scale", r"$x/s$", NEUTRAL),
        (2.55, 0.84, "First sine", "$1\\to d$\n$\\omega_0$", ACCENT),
        (3.48, 0.86, "Hidden sine", "$d\\to d$\n$\\omega_{\\mathrm{h}}$", ACCENT),
        (4.465, 0.83, "Linear", r"$d\to2N$", ACCENT),
        (5.565, 1.09, "Apply symmetry", r"$\ell_2$ normalisation", NEUTRAL),
    )
    for x, width, title, detail, fill in nodes:
        _node(ax, x, y, width, height, title, detail, fill=fill)
    _node(ax, 6.54, y, 0.58, height, "BdG", r"$(E,\psi)$", linestyle="--")
    _connect_row(ax, y, [(x, width) for x, width, *_ in nodes] + [(6.54, 0.58)])

    _label(ax, 1.50, 0.34, r"$x=T_{\mathrm{in}}(\mu)$")
    _label(ax, 3.48, 0.46, r"Repeat $L$ times")
    _label(ax, 3.02, 0.22, r"$z\mapsto\sin[\omega(Wz+b)]$")
    _label(ax, 5.565, 0.34, "Model-dependent order")
    return fig


def _optimisation() -> Figure:
    fig, ax = _canvas(2.28)
    y = 1.79
    stages = (
        (0.75, 1.10, "Initial weights", r"$\theta_0$", NEUTRAL),
        (2.42, 1.70, "AdamW", "Cosine learning-rate schedule", ACCENT),
        (4.48, 1.70, "L-BFGS", "Strong-Wolfe line search", ACCENT),
        (6.24, 1.12, "Trained weights", r"$\theta_\star$", NEUTRAL),
    )
    for x, width, title, detail, fill in stages:
        _node(ax, x, y, width, 0.57, title, detail, fill=fill)
    _connect_row(ax, y, [(x, width) for x, width, *_ in stages])

    _heading(ax, 0.20, 6.80, 1.28, "Loss and gradient evaluation in both phases")
    steps = (
        (0.89, 1.38, "Collocation batch"),
        (2.69, 1.89, "Predict and apply operator"),
        (4.53, 1.47, "Reduce physics loss"),
        (6.11, 1.38, r"Backpropagate $\nabla_\theta\mathcal{L}$"),
    )
    for x, width, title in steps:
        _node(ax, x, 0.82, width, 0.36, title)
    _connect_row(ax, 0.82, [(x, width) for x, width, _ in steps])
    _label(ax, 0.20, 0.31, "Monitoring", align="left", bold=True)
    _label(
        ax,
        1.04,
        0.31,
        "Held-out physics loss and an independent spectral probe",
        align="left",
    )
    return fig


def _sampling() -> Figure:
    fig, ax = _canvas(2.46)
    _heading(ax, 0.20, 2.13, 2.24, "Weighted sampling regions")
    _heading(ax, 4.88, 6.80, 2.24, "Independent loader draws")

    # A general schematic of overlapping intervals with configurable bounds.
    for y, left, right, label in (
        (1.74, 0.72, 2.13, r"$I_1, w_1$"),
        (1.34, 1.15, 1.68, r"$I_2, w_2$"),
        (0.94, 1.52, 2.13, r"$I_3, w_3$"),
    ):
        _label(ax, 0.20, y, label, align="left")
        ax.plot((left, right), (y, y), color=EDGE, lw=2.2, solid_capstyle="butt")
        _line(ax, (left, y - 0.061), (left, y + 0.061))
        _line(ax, (right, y - 0.061), (right, y + 0.061))
    _arrow(ax, (0.72, 0.54), (2.17, 0.54))
    _label(ax, 2.15, 0.36, r"$\mu$", align="right")

    _arrow(ax, (2.19, 1.34), (2.56, 1.34))
    _node(
        ax,
        3.40,
        1.34,
        1.68,
        0.76,
        "Sampling rule",
        "Allocate by weight\nDraw uniformly and shuffle",
        fill=ACCENT,
    )
    _line(ax, (4.24, 1.34), (4.57, 1.34))
    _line(ax, (4.57, 0.61), (4.57, 1.79))
    for y, title, detail in (
        (1.79, "Streaming training", "Fresh batch at each step"),
        (1.20, "Frozen refinement", "Reuse one pool"),
        (0.61, "Frozen validation", "Use a separate pool"),
    ):
        _arrow(ax, (4.57, y), (4.88, y))
        _node(ax, 5.84, y, 1.92, 0.48, title, detail)
    return fig


def _chemical_potential(ax: Axes, left: float, right: float) -> None:
    _label(ax, CENTER, 3.96, r"Chemical potential $\mu$", bold=True)
    _line(ax, (CENTER, 3.84), (CENTER, 3.75))
    _line(ax, (left, 3.75), (right, 3.75))


def _two_evaluations(ax: Axes, reflection: str) -> None:
    left, right = 0.88, 2.495
    _chemical_potential(ax, left, right)
    for x, scaled_input, raw_output in (
        (left, r"$+\mu/s$", r"$a_+$"),
        (right, r"$-\mu/s$", rf"$a_-\mapsto {reflection} a_-$"),
    ):
        _arrow(ax, (x, 3.75), (x, 3.63))
        _label(ax, x, 3.51, scaled_input)
        _arrow(ax, (x, 3.39), (x, 3.25))
        _arrow(ax, (x, 2.73), (x, 2.62))
        _label(ax, x, 2.48, raw_output)
        _line(ax, (x, 2.35), (x, 2.28))
    _node(
        ax,
        CENTER,
        2.99,
        2.98,
        0.52,
        "SIREN backbone + linear head",
        "Same weights for both evaluations",
        fill=ACCENT,
    )
    _line(ax, (left, 2.28), (right, 2.28))
    _arrow(ax, (CENTER, 2.28), (CENTER, 2.12))


def _chiral_readout(ax: Axes) -> None:
    _node(
        ax,
        CENTER,
        0.48,
        2.98,
        0.65,
        "BdG evaluation adapter",
        "$E=u^{\\mathsf{T}}h(\\mu)v_\\star$\n"
        "$\\psi=\\frac{1}{2}(u+v_\\star,\\,u-v_\\star)$",
        fill="white",
        linestyle="--",
    )


def _folded_nambu() -> Figure:
    fig, ax = _canvas(4.13, columns=1, footer=0.14)
    _two_evaluations(ax, "R_N")
    _node(
        ax,
        CENTER,
        1.85,
        2.98,
        0.54,
        "Average the two branches",
        r"$\widetilde{\psi}=\frac{1}{2}(a_++R_Na_-)$",
    )
    _arrow(ax, (CENTER, 1.58), (CENTER, 1.43))
    _node(
        ax,
        CENTER,
        1.17,
        2.98,
        0.52,
        "Normalise the full spinor",
        r"$\psi=\mathcal{N}_2(\widetilde{\psi})\in\mathbb{R}^{2N}$",
    )
    _arrow(ax, (CENTER, 0.91), (CENTER, 0.78))
    _node(
        ax,
        CENTER,
        0.48,
        2.98,
        0.60,
        "BdG evaluation adapter",
        r"$E=\psi^{\mathsf{T}}H_{\mathrm{BdG}}(\mu)\psi$",
        fill="white",
        linestyle="--",
    )
    _footnote(
        ax,
        r"$R_N=\Gamma$ for even $N$, $D\oplus D$ for odd $N$; "
        r"$\Gamma(p,q)=(-Dq,{-Dp})$",
    )
    return fig


def _chiral_symmetrised() -> Figure:
    fig, ax = _canvas(4.13, columns=1, footer=0.14)
    _two_evaluations(ax, "R_N")
    _node(
        ax,
        CENTER,
        1.85,
        2.98,
        0.54,
        "Average the two branches",
        r"$(\widetilde{u},\widetilde{v})=\frac{1}{2}(a_++R_Na_-)$",
    )
    _arrow(ax, (CENTER, 1.58), (CENTER, 1.43))
    _node(
        ax,
        CENTER,
        1.17,
        2.98,
        0.52,
        "Normalise each vector",
        r"$(u,v)=(\mathcal{N}_2(\widetilde{u}),\mathcal{N}_2(\widetilde{v}))$",
    )
    _arrow(ax, (CENTER, 0.91), (CENTER, 0.805))
    _chiral_readout(ax)
    _footnote(ax, r"$R_N(u,v)=((-1)^{N+1}Du,\,Dv)$, $D=\mathrm{diag}((-1)^n)$")
    return fig


def _chiral() -> Figure:
    fig, ax = _canvas(4.13, columns=1)
    left, right = 1.14, 2.66
    _chemical_potential(ax, left, right)
    _arrow(ax, (left, 3.75), (left, 3.63))
    _arrow(ax, (right, 3.75), (right, 3.63))
    _label(ax, left, 3.51, r"$|\mu|/s$")
    _label(ax, right, 3.51, r"Sign of $\mu$")
    _arrow(ax, (left, 3.39), (left, 3.25))
    _node(
        ax,
        left,
        2.99,
        1.89,
        0.52,
        "SIREN + linear head",
        r"Raw pair $(\widetilde{u},\widetilde{v})$",
        fill=ACCENT,
    )
    _arrow(ax, (left, 2.73), (left, 2.53))
    _node(
        ax,
        left,
        2.26,
        1.89,
        0.54,
        "Normalise each vector",
        r"$(u_0,v_0)=(\mathcal{N}_2(\widetilde{u}),\mathcal{N}_2(\widetilde{v}))$",
    )
    _arrow(ax, (left, 1.99), (left, 1.69))
    _arrow(ax, (right, 3.39), (right, 1.69))
    _node(
        ax,
        CENTER,
        1.34,
        2.98,
        0.70,
        "Reflect negative rows",
        r"$(u,v)=R(u_0,v_0)$ for $\mu<0$"
        "\n"
        r"$(u,v)=(u_0,v_0)$ for $\mu\geq0$",
    )
    _arrow(ax, (CENTER, 0.99), (CENTER, 0.805))
    _chiral_readout(ax)
    return fig


def _render(output: Path) -> None:
    figures = (
        ("01_architecture", "General lowest-mode SIREN architecture", _architecture),
        ("02_optimisation", "Two-phase optimisation", _optimisation),
        ("03_sampling", "Collocation sampling", _sampling),
        ("04_folded_nambu", "Structurally folded Nambu model", _folded_nambu),
        ("05_chiral_symmetrised", "Chiral symmetrised model", _chiral_symmetrised),
        ("06_chiral", "Chiral model with absolute-value fold", _chiral),
    )
    with style_context(PHYS_REV_B):
        for stem, title, draw in figures:
            destination = output / stem
            destination.mkdir(parents=True, exist_ok=True)
            fig = draw()
            name = stem.split("_", maxsplit=1)[1]
            # Preserve the hand-placed diagram bounds and exact journal width.
            for fmt in ("png", *PHYS_REV_B.vector_formats):
                fig.savefig(destination / f"{name}.{fmt}", metadata={"Title": title})
            fig.clear()


def main(argv: Sequence[str] | None = None) -> None:
    """Render six diagrams in the repository's PRB figure profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    _render(parser.parse_args(argv).output_dir)


if __name__ == "__main__":
    main()
