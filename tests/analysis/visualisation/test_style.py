"""Tests for analysis.visualisation.style: the house and journal figure styles."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

from analysis.visualisation.evaluation import (
    MajoranaDensitySweep,
    MuReflectionSweep,
    SpectralSweep,
)
from analysis.visualisation.figures import (
    plot_eigenvector_agreement,
    plot_majorana_densities,
    plot_mu_reflection,
)
from analysis.visualisation.style import (
    HOUSE,
    IEEE,
    MAX_HEIGHT,
    MIN_HEIGHT,
    PHYS_REV_B,
    STYLES,
    FigureStyle,
    active_style,
    add_journal_flag,
    figure_size,
    finish_figure,
    font_size,
    style_context,
    style_dir,
    use_house_style,
    use_style,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

JOURNALS = (PHYS_REV_B, IEEE)


@pytest.fixture(autouse=True)
def _restore_house_style():
    yield
    use_house_style()
    plt.close("all")


@pytest.fixture
def reflection() -> MuReflectionSweep:
    mu_half = np.linspace(0, 4, 30)
    return MuReflectionSweep(
        mu_half=mu_half,
        energy_pos=np.abs(mu_half),
        energy_neg=np.abs(mu_half) + 0.001,
        max_abs_diff=0.001,
    )


@pytest.fixture
def spectral() -> SpectralSweep:
    mu = np.linspace(-4, 4, 40)
    return SpectralSweep(
        mu=mu,
        energy_exact=np.abs(mu),
        energy_pred_signed=np.abs(mu) + 0.01,
        energy_pred=np.abs(mu) + 0.01,
        abs_error=np.full_like(mu, 0.01),
        edge_weight_exact=np.clip(1 - np.abs(mu) / 2, 0, 1),
        edge_weight_pred=np.clip(1 - np.abs(mu) / 2, 0, 1) + 0.01,
        subspace_fidelity=np.full_like(mu, 0.999),
        transition=2.0,
        n_edge_sites=2,
    )


def test_house_style_is_active_by_default() -> None:
    assert active_style() is HOUSE
    assert [s.name for s in STYLES] == ["house", "prb", "ieee"]


def test_figure_size_keeps_the_default_under_the_house_style() -> None:
    use_house_style()
    assert figure_size((12, 4.6), columns=2) == (12, 4.6)
    assert figure_size((9, 4.0)) == (9, 4.0)


@pytest.mark.parametrize("style", JOURNALS, ids=lambda s: s.name)
@pytest.mark.parametrize("columns", [1, 2])
def test_figure_size_uses_the_journal_column_width(
    style: FigureStyle, columns: int
) -> None:
    use_style(style)
    assert style.column_widths is not None
    width, height = figure_size((7, 5), columns=columns)
    assert width == style.column_widths[columns - 1]
    assert height == pytest.approx(max(width * 5 / 7, MIN_HEIGHT))


def test_figure_size_bounds_the_height_of_wide_and_tall_figures() -> None:
    use_style(PHYS_REV_B)
    assert figure_size((16, 2), columns=2)[1] == MIN_HEIGHT
    assert figure_size((2, 16), columns=2)[1] == MAX_HEIGHT


def test_figure_size_rejects_other_column_counts() -> None:
    with pytest.raises(ValueError, match="columns"):
        figure_size((7, 5), columns=3)


def test_font_size_follows_the_style() -> None:
    assert font_size(13) == 13
    use_style(IEEE)
    assert font_size(13) == font_size(7) == IEEE.font_pt


@pytest.mark.parametrize("style", JOURNALS, ids=lambda s: s.name)
def test_use_style_sets_the_journal_rc_params(style: FigureStyle) -> None:
    use_style(style)
    rc = matplotlib.rcParams
    assert rc["font.family"] == ["serif"]
    assert rc["mathtext.fontset"] == "stix"
    assert rc["pdf.fonttype"] == rc["ps.fonttype"] == 42
    assert rc["axes.labelsize"] == rc["xtick.labelsize"] == style.font_pt
    assert rc["savefig.dpi"] == style.dpi == 600


def test_house_style_after_a_journal_restores_the_house_rc_params() -> None:
    use_house_style()
    house = dict(matplotlib.rcParams)
    use_style(PHYS_REV_B)
    assert dict(matplotlib.rcParams) != house
    use_style(IEEE)
    use_house_style()
    assert dict(matplotlib.rcParams) == house


def test_use_style_without_a_style_reapplies_the_active_one() -> None:
    use_style(IEEE)
    matplotlib.rcParams["axes.labelsize"] = 20
    use_style()
    assert active_style() is IEEE
    assert matplotlib.rcParams["axes.labelsize"] == IEEE.font_pt


@pytest.mark.parametrize("style", STYLES, ids=lambda s: s.name)
def test_figures_take_the_width_of_the_active_style(
    style: FigureStyle, reflection: MuReflectionSweep, spectral: SpectralSweep
) -> None:
    use_style(style)
    single = plot_mu_reflection(reflection, hopping=1.0)
    double = plot_eigenvector_agreement(spectral, hopping=1.0, model_label="m")
    widths = style.column_widths or (9.0, 12.0)
    assert single.get_size_inches()[0] == pytest.approx(widths[0])
    assert double.get_size_inches()[0] == pytest.approx(widths[1])


@pytest.mark.parametrize(("n_mu", "columns"), [(1, 1), (3, 2)])
def test_a_panel_row_spans_one_column_per_panel_up_to_two(
    n_mu: int, columns: int
) -> None:
    use_style(PHYS_REV_B)
    profile = np.linspace(0.0, 1.0, 6)
    rows = np.tile(profile, (n_mu, 1))
    sweep = MajoranaDensitySweep(
        mu=np.linspace(0.3, 1.5, n_mu),
        left_pred=rows,
        right_pred=rows[:, ::-1],
        left_exact=rows,
        right_exact=rows[:, ::-1],
    )
    fig = plot_majorana_densities(sweep)
    assert PHYS_REV_B.column_widths is not None
    width = PHYS_REV_B.column_widths[columns - 1]
    assert fig.get_size_inches()[0] == pytest.approx(width)


@pytest.mark.parametrize("style", JOURNALS, ids=lambda s: s.name)
def test_a_journal_save_is_uncropped_with_a_vector_pdf(
    style: FigureStyle, reflection: MuReflectionSweep, tmp_path: Path
) -> None:
    use_style(style)
    png = tmp_path / "reflection.png"
    plot_mu_reflection(reflection, hopping=1.0, save_path=png)
    assert style.column_widths is not None and style.dpi is not None
    with Image.open(png) as image:
        assert image.size[0] == round(style.column_widths[0] * style.dpi)
    pdf = png.with_suffix(".pdf").read_bytes()
    box = re.search(rb"/MediaBox \[\s*0 0 ([\d.]+) ([\d.]+)", pdf)
    assert box is not None
    assert float(box.group(1)) == pytest.approx(style.column_widths[0] * 72)
    assert b"/Type3" not in pdf


def test_a_house_save_writes_no_pdf(
    reflection: MuReflectionSweep, tmp_path: Path
) -> None:
    png = tmp_path / "reflection.png"
    plot_mu_reflection(reflection, hopping=1.0, save_path=png)
    assert png.exists() and not png.with_suffix(".pdf").exists()


def test_finish_figure_moves_a_lone_title_to_the_metadata(tmp_path: Path) -> None:
    use_style(PHYS_REV_B)
    lone, ax = plt.subplots()
    ax.set_title("one panel")
    lone.suptitle("figure title")
    written = finish_figure(lone, tmp_path / "lone.png", dpi=300)
    assert ax.get_title() == "" and lone.get_suptitle() == ""
    assert written == [tmp_path / "lone.png", tmp_path / "lone.pdf"]
    with Image.open(written[0]) as image:
        assert image.info["Title"] == "figure title | one panel"


def test_finish_figure_letters_every_panel_once() -> None:
    use_style(PHYS_REV_B)
    multi, axes = plt.subplots(2, 2)
    axes[0, 0].set_title("left")
    axes[0, 1].set_title("right")
    axes[1, 1].twinx()
    multi.colorbar(axes[1, 0].imshow([[0.0, 1.0]]), ax=axes[1, 0])
    finish_figure(multi, None, dpi=300)
    titles = [a.get_title() for a in axes.ravel()]
    assert titles == ["(a) left", "(b) right", "(c)", "(d)"]
    assert sum(a.get_title().startswith("(") for a in multi.axes) == 4


def test_finish_figure_keeps_titles_under_the_house_style() -> None:
    fig, ax = plt.subplots()
    ax.set_title("kept")
    finish_figure(fig, None, dpi=300)
    assert ax.get_title() == "kept"


def test_add_journal_flag_parses_names_to_styles() -> None:
    parser = argparse.ArgumentParser()
    add_journal_flag(parser)
    assert parser.parse_args([]).journal is HOUSE
    assert parser.parse_args(["--journal", "ieee"]).journal is IEEE
    with pytest.raises(SystemExit):
        parser.parse_args(["--journal", "nature"])


@pytest.mark.parametrize("style", JOURNALS)
def test_style_dir_puts_a_journal_in_its_own_subdirectory(style: FigureStyle) -> None:
    assert style_dir("run/figures") == Path("run/figures")  # house: unchanged
    use_style(style)
    assert style_dir("run/figures") == Path("run/figures") / style.name


def test_style_context_reactivates_the_previous_style() -> None:
    use_style(PHYS_REV_B)
    journal_rc = {k: matplotlib.rcParams[k] for k in PHYS_REV_B.rc_params()}

    with style_context(HOUSE) as inside:
        assert inside is HOUSE and active_style() is HOUSE
        assert matplotlib.rcParams["font.family"] == ["sans-serif"]

    assert active_style() is PHYS_REV_B
    assert {k: matplotlib.rcParams[k] for k in journal_rc} == journal_rc


def test_style_context_reactivates_the_previous_style_after_an_error() -> None:
    @style_context(IEEE)
    def fail() -> None:
        assert active_style() is IEEE
        raise RuntimeError("drawing failed")

    with pytest.raises(RuntimeError, match="drawing failed"):
        fail()
    assert active_style() is HOUSE
