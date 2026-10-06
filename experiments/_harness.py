"""Study configuration, model recipes and loaders shared by the experiments.

``four_model_comparison.py`` (the matched four-model comparison at
``N = 20``) and ``chiral_n_sweep.py`` (the chiral / structural-Nambu ladder
over ``N``) train the same models under the same protocol. What they share
is defined here once: the physical parameters and ``mu`` grid, the
collocation mixture and two-phase schedule, the four model recipes, and the
loaders each recipe trains on.

Recipe builders take ``n_sites`` and ``delta`` with the study's ``N`` and
``DELTA`` as defaults, so ``recipe.build_model()`` rebuilds the canonical
model and ``recipe.build_model(n_sites)`` a rung of the ``N`` ladder.
"""

from __future__ import annotations

import contextlib
import csv
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from sesh import Session
from torch.utils.data import DataLoader

from kitaev.analytical import KitaevChainHamiltonian, bdg_operator_split
from kitaev.data import SupervisedKitaevDataset, UnsupervisedMuGenerator
from kitaev.data.mu_sampler import MuSampler
from kitaev.data.sampling_region import SamplingRegion
from kitaev.models import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
    SirenPINNNambuFolded,
)
from kitaev.training import BdGEvaluationProbe, TwoPhaseConfig, run_two_phase
from kitaev.training.config import TrainerConfig
from kitaev.training.loss import (
    ChiralFSMLoss,
    NambuFSMLoss,
    PinnedFSMLoss,
    SemiSupervisedFSMLoss,
)
from kitaev.training.sampling import SamplingConfig, build_sampling
from kitaev.training.utils import TrainingHistory
from kitaev.visualisation import (
    fsm_convergence_floor,
    model_dtype,
    near_zero_pair_density,
    predicted_pair_density,
    save_run_figures,
)

# --------------------------------------------------------------------------
# Shared physical parameters
# --------------------------------------------------------------------------
N = 20
T = 1.0
DELTA = 0.5
TRANSITION = 2.0 * T
MU_GRID = np.linspace(-4.0, 4.0, 240)

# --------------------------------------------------------------------------
# Shared, matched training configuration
# --------------------------------------------------------------------------
# adam_epochs here is only the fallback for a recipe that does not set its
# own Recipe.adam_epochs, and the base the --budget-sweep overrides. The
# converged run-of-record budgets are per model (see the RECIPES table),
# each taken from the 20260829 pilot sweep: structural_nambu plateaus by
# ~9k, chiral settles by ~12k, semi_supervised converges early (label
# driven, restore_best), nambu_baseline follows structural_nambu.
TWO_PHASE = TwoPhaseConfig(
    adam_epochs=9000,
    adam_lr=8e-4,
    adam_weight_decay=1e-6,
    lbfgs_epochs=300,
    lbfgs_max_iter=25,
    lbfgs_history_size=20,
    lbfgs_line_search_fn="strong_wolfe",
)
SMOKE_TWO_PHASE = TwoPhaseConfig(
    adam_epochs=6,
    adam_lr=8e-4,
    adam_weight_decay=1e-6,
    lbfgs_epochs=4,
    lbfgs_max_iter=5,
    lbfgs_history_size=10,
    lbfgs_line_search_fn="strong_wolfe",
)
# restore_best=False is the default: the label-free models run their full
# fixed budget and the final-epoch state is the one scored and
# checkpointed. Best-validation selection is unwanted for them because the
# label-free loss plateaus at its energy-squared floor long before the
# eigenvector stops sharpening, so a rollback would freeze a worse
# wavefunction. The best epoch is still recorded per run (see the
# provenance columns in run_one). Individual recipes override this via
# Recipe.restore_best -- semi_supervised does, being label-driven.
TWO_PHASE_BASE = TrainerConfig(
    epochs=1, print_freq=1000, patience=None, grad_clip_norm=1.0, restore_best=False
)

# One region mixture, dense on the transition shoulders and the deep
# interior. HALF is for the folded models (train on [0, 4t]); FULL is its
# mirror for the two-sided models, at 2x the batch to match density.
#
# The lower edge is 0.01t, not 0. Right at mu = 0 the smallest singular
# value sigma_1 -> 0, so the folded-spectrum objective has no gradient
# there and the folded models cannot be constrained in |mu| <~ 0.01t; the
# small residual bump seen at mu = 0 is that domain-edge degeneracy, not a
# model failure. The fold itself (psi(-mu) from psi(mu)) is exact, so the
# lower edge can sit as close to 0 as we like without breaking anything.
HALF_REGIONS = (
    SamplingRegion(low=0.01, high=4.0, weight=1.0),
    SamplingRegion(low=1.7, high=2.6, weight=1.5),
    SamplingRegion(low=2.0, high=4.0, weight=0.5),
)
FULL_REGIONS = (
    SamplingRegion(low=-4.0, high=4.0, weight=1.0),
    SamplingRegion(low=-2.6, high=-1.7, weight=1.5),
    SamplingRegion(low=1.7, high=2.6, weight=1.5),
    SamplingRegion(low=-4.0, high=-2.0, weight=0.5),
    SamplingRegion(low=2.0, high=4.0, weight=0.5),
)
HALF_BATCH = 1024
FULL_BATCH = 2048
STEPS_PER_EPOCH = 8
SMOKE_STEPS_PER_EPOCH = 3

# semi_supervised is the one method that also consumes exact labels. The
# label-free collocation budget is matched to the other two-sided models
# (FULL_REGIONS, FULL_BATCH); only this small labelled set is extra, and it
# is drawn from the same region mixture.
N_LABELLED_TRAIN = 700
N_LABELLED_VAL = 140
LABELLED_BATCH = 70
SMOKE_N_LABELLED_TRAIN = 28
SMOKE_N_LABELLED_VAL = 14
SMOKE_LABELLED_BATCH = 14


def default_two_phase(smoke: bool) -> TwoPhaseConfig:
    return SMOKE_TWO_PHASE if smoke else TWO_PHASE


def steps_per_epoch(smoke: bool) -> int:
    return SMOKE_STEPS_PER_EPOCH if smoke else STEPS_PER_EPOCH


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
@dataclass
class LoaderBundle:
    """The full set of loaders one recipe hands to :func:`run_two_phase`.

    ``unlabeled`` / ``lbfgs_unlabeled`` are only populated for a
    semi-supervised recipe, where ``train`` / ``val`` / ``lbfgs_train``
    carry the small labelled set and the large label-free collocation
    stream is separate; for a label-free recipe they are ``None`` and
    ``train`` is itself the (streaming) collocation loader.
    """

    train: DataLoader
    sampling_callbacks: list
    val: DataLoader
    lbfgs_train: DataLoader
    unlabeled: DataLoader | None = None
    lbfgs_unlabeled: DataLoader | None = None


def unsupervised_loaders(two_sided: bool, smoke: bool) -> LoaderBundle:
    """Streaming collocation loader + frozen val + frozen L-BFGS pool, matched."""
    regions = FULL_REGIONS if two_sided else HALF_REGIONS
    batch = FULL_BATCH if two_sided else HALF_BATCH
    steps = steps_per_epoch(smoke)
    train_loader, sampling_callbacks = build_sampling(
        SamplingConfig(mode="infinite", batch_size=batch, steps_per_epoch=steps),
        regions,
    )
    val_loader, _ = build_sampling(
        SamplingConfig(mode="frozen", batch_size=batch, total_samples=batch),
        regions,
    )
    lbfgs_loader, _ = build_sampling(
        SamplingConfig(mode="frozen", batch_size=2 * batch, total_samples=2 * batch),
        regions,
    )
    return LoaderBundle(
        train=train_loader,
        sampling_callbacks=list(sampling_callbacks),
        val=val_loader,
        lbfgs_train=lbfgs_loader,
    )


def semisupervised_loaders(
    smoke: bool, n_sites: int = N, delta: float = DELTA
) -> LoaderBundle:
    """Small labelled set + matched label-free collocation stream.

    Labels come from exact diagonalisation of the same ``FULL_REGIONS``
    mixture the other two-sided models sample; the label-free budget
    (``FULL_BATCH`` per step) matches them too. The L-BFGS phase gets both
    contributions as a single frozen batch each, so the quasi-Newton
    curvature estimate sees a stationary objective.
    """
    n_train = SMOKE_N_LABELLED_TRAIN if smoke else N_LABELLED_TRAIN
    n_val = SMOKE_N_LABELLED_VAL if smoke else N_LABELLED_VAL
    label_batch = SMOKE_LABELLED_BATCH if smoke else LABELLED_BATCH
    steps = steps_per_epoch(smoke)

    hamiltonian = KitaevChainHamiltonian(n_sites=n_sites, hopping=T, pairing=delta)
    train_dataset = SupervisedKitaevDataset(
        sampler=MuSampler(FULL_REGIONS),
        total_samples=n_train,
        hamiltonian=hamiltonian,
    )
    val_dataset = SupervisedKitaevDataset(
        sampler=MuSampler(FULL_REGIONS),
        total_samples=n_val,
        hamiltonian=hamiltonian,
    )
    unlabeled = UnsupervisedMuGenerator(sampler=MuSampler(FULL_REGIONS)).dataloader(
        total_samples=FULL_BATCH * steps, batch_size=FULL_BATCH
    )
    lbfgs_unlabeled = UnsupervisedMuGenerator(
        sampler=MuSampler(FULL_REGIONS)
    ).dataloader(total_samples=2 * FULL_BATCH, batch_size=2 * FULL_BATCH)
    return LoaderBundle(
        train=train_dataset.dataloader(batch_size=label_batch, shuffle=True),
        sampling_callbacks=[],
        val=val_dataset.dataloader(batch_size=n_val, shuffle=False),
        lbfgs_train=train_dataset.dataloader(batch_size=n_train, shuffle=False),
        unlabeled=unlabeled,
        lbfgs_unlabeled=lbfgs_unlabeled,
    )


# --------------------------------------------------------------------------
# Model recipes
# --------------------------------------------------------------------------
@dataclass
class Recipe:
    """How to build, train and plot one model of the study.

    The builders take ``n_sites`` / ``delta`` with the study's ``N`` /
    ``DELTA`` as defaults. The provenance text for each model's ``sesh``
    card lives in ``_recipe_cards.py``.
    """

    name: str
    two_sided: bool  # False -> trains on [0, 4t] with a structural fold
    # Builders. n_sites / delta are keyword-only in practice: each builder
    # takes the ones it needs and absorbs the rest.
    build_model: Callable[..., Any]  # (n_sites=N) -> nn.Module
    build_loss: Callable[..., Any]  # (TwoPhaseConfig, *, n_sites, delta)
    build_adapt: Callable[..., Any]  # (model, *, n_sites, delta) -> (E, psi)
    build_loaders: Callable[..., LoaderBundle]  # (smoke, *, n_sites, delta)
    loss_class: str
    plot_label: str  # legend label for the predicted curves in the figures
    component_keys: tuple[str, ...]  # loss-component series for plot_loss_history
    structural_fold: bool  # evenness in mu is by construction (figure titles)
    weight_key: str | None = None  # annealing-weight series, if the loss has one
    basis: str = "nambu"  # residual basis for the XAI pipeline: "nambu" | "chiral"
    # train-history key for the eigenvector-consistency term, whose tail
    # slope says whether the wavefunction was still sharpening at the budget
    # cut-off (see the convergence columns in run_one).
    residual_key: str = "var"
    # multiplier on <E_1(mu)^2> for the analytic floor line on the loss
    # figure. 1.0 for the Nambu folded-spectrum losses, 2.0 for the chiral
    # loss (it sums two residual terms), None for losses with no such floor
    # (semi_supervised's supervised residual bottoms out at zero).
    fsm_floor_factor: float | None = 1.0
    # Per-recipe override of the shared restore_best=False protocol. The
    # label-free structural models all run their full fixed budget and keep
    # the final-epoch state. semi_supervised is the exception: it is the
    # only model that consumes exact labels, its folded-spectrum-dominated
    # validation loss bottoms out long before the budget ends, and holding
    # it to restore_best=False measures a hobbled version of it rather than
    # the approach itself. It therefore keeps its best-validation state.
    restore_best: bool = False
    # Per-model AdamW epoch budget for the converged run of record, each set
    # to the model's own plateau from the --budget-sweep pilot. None falls
    # back to TWO_PHASE.adam_epochs. Ignored under --smoke and overridden by
    # --budget-sweep. See the module docstring for why the budget is not
    # shared across models.
    adam_epochs: int | None = None
    run_kwargs: dict = field(default_factory=dict)


def _siren(cls: type, n_outputs: int) -> Any:
    return cls(n_sites=n_outputs, hidden_features=64, hidden_layers=2, input_scale=4.0)


RECIPES: dict[str, Recipe] = {
    "structural_nambu": Recipe(
        name="structural_nambu",
        adam_epochs=9000,  # pilot: flat 9k -> 12k
        two_sided=False,
        build_model=lambda n_sites=N: _siren(SirenPINNNambuFolded, 2 * n_sites),
        build_loss=lambda _tp, **_: NambuFSMLoss(),
        build_adapt=lambda m, n_sites=N, delta=DELTA: RayleighEnergyAdapter(
            m, n_sites=n_sites, hopping=T, pairing=delta
        ),
        build_loaders=lambda smoke, **_: unsupervised_loaders(
            two_sided=False, smoke=smoke
        ),
        loss_class="NambuFSMLoss",
        plot_label="structural Nambu",
        component_keys=("fsm", "var"),
        structural_fold=True,
    ),
    "chiral": Recipe(
        name="chiral",
        # pilot: settles by ~12k (E MAE ~3e-6, two orders under the pass bar)
        adam_epochs=12000,
        two_sided=False,
        build_model=lambda n_sites=N: _siren(SirenPINNChiral, n_sites),
        build_loss=lambda _tp, n_sites=N, delta=DELTA: ChiralFSMLoss(
            n_sites=n_sites, hopping=T, pairing=delta
        ),
        build_adapt=lambda m, delta=DELTA, **_: ChiralToBdGAdapter(
            m, hopping=T, pairing=delta
        ),
        build_loaders=lambda smoke, **_: unsupervised_loaders(
            two_sided=False, smoke=smoke
        ),
        loss_class="ChiralFSMLoss",
        plot_label="chiral PINN",
        component_keys=("fsm", "var", "lam_mean"),
        structural_fold=True,
        basis="chiral",
        fsm_floor_factor=2.0,  # loss_fsm = mean||hv||^2 + mean||h^T u||^2
    ),
    "nambu_baseline": Recipe(
        name="nambu_baseline",
        # no direct pilot; follows structural_nambu (same basis, softer loss)
        adam_epochs=9000,
        two_sided=True,
        build_model=lambda n_sites=N: _siren(SirenPINN, 2 * n_sites),
        build_loss=lambda tp, **_: PinnedFSMLoss(
            anneal_duration=max(1, int(tp.adam_epochs * 2 / 3)),
        ),
        build_adapt=lambda m, n_sites=N, delta=DELTA: RayleighEnergyAdapter(
            m, n_sites=n_sites, hopping=T, pairing=delta
        ),
        build_loaders=lambda smoke, **_: unsupervised_loaders(
            two_sided=True, smoke=smoke
        ),
        loss_class="PinnedFSMLoss",
        plot_label="FSM baseline",
        component_keys=("fsm", "var", "ph", "pin"),
        weight_key="pin_wt",
        structural_fold=False,
    ),
    "semi_supervised": Recipe(
        name="semi_supervised",
        adam_epochs=4000,  # label-driven; converges early
        two_sided=True,
        build_model=lambda n_sites=N: _siren(SirenPINN, 2 * n_sites),
        build_loss=lambda tp, **_: SemiSupervisedFSMLoss(
            anneal_duration=max(1, tp.adam_epochs // 3),
        ),
        build_adapt=lambda m, n_sites=N, delta=DELTA: RayleighEnergyAdapter(
            m, n_sites=n_sites, hopping=T, pairing=delta
        ),
        build_loaders=semisupervised_loaders,
        loss_class="SemiSupervisedFSMLoss",
        plot_label="semi-sup (Rayleigh)",
        component_keys=("e", "psi", "fsm", "var"),
        weight_key="physics_wt",
        residual_key="var",
        fsm_floor_factor=1.0,  # Nambu single-term folded-spectrum floor <E_1^2>
        # The one label-consuming model, kept to show what a handful of exact
        # labels buys over a pure physics residual. Same SirenPINN backbone
        # and Rayleigh-quotient energy as nambu_baseline; only the loss
        # differs (labels + anneal vs the four-term pin). Scored at the
        # final epoch like the label-free models (restore_best=False): the
        # physics-weight anneal makes early epochs an artificial validation-loss
        # minimum (the physics residual is still discounted there), so
        # restore_best would roll back to a barely-physics-trained checkpoint.
        restore_best=False,
        structural_fold=False,
    ),
}


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
@contextlib.contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Temporarily sets the global default dtype.

    ``MuSampler.sample`` (streaming ``mu`` batches drawn lazily during
    ``run_two_phase``, and the frozen val/L-BFGS pools built once by
    ``unsupervised_loaders``) creates tensors with ``torch.rand`` and no explicit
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


@dataclass
class TrainedRun:
    """One trained (recipe, seed): the model, its ``(E, psi)`` view, and history."""

    model: torch.nn.Module
    adapter: torch.nn.Module
    history: TrainingHistory
    device: torch.device
    wall_seconds: float


def train(
    recipe: Recipe,
    *,
    seed: int,
    two_phase: TwoPhaseConfig,
    base_config: TrainerConfig,
    session: Session,
    n_sites: int = N,
    delta: float = DELTA,
    smoke: bool = False,
    dtype: torch.dtype = torch.float32,
) -> TrainedRun:
    """Seed, build and two-phase train one recipe, probing against ``eigh``.

    Everything that consumes the RNG -- model initialisation, the frozen
    validation and L-BFGS pools, the streaming batches -- happens after the
    seed and in a fixed order, so a (recipe, seed) pair is reproducible.
    A float64 run is built, sampled and trained under that default dtype
    and on the CPU, since MPS (Apple Silicon) has no float64 support.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    accelerator = Accelerator(cpu=dtype == torch.float64)
    device = accelerator.device
    H_base, H_mu_diag, Xi = (
        x.to(device)
        for x in bdg_operator_split(n_sites, hopping=T, pairing=delta, dtype=dtype)
    )

    def adapt(model: torch.nn.Module) -> Any:
        return recipe.build_adapt(model, n_sites=n_sites, delta=delta)

    with default_dtype(dtype):
        model = recipe.build_model(n_sites)
        loss_fn = recipe.build_loss(two_phase, n_sites=n_sites, delta=delta)
        loaders = recipe.build_loaders(smoke, n_sites=n_sites, delta=delta)
        probe = BdGEvaluationProbe(
            n_sites=n_sites,
            hopping=T,
            pairing=delta,
            mu_grid=MU_GRID,
            every=2 if smoke else 50,
            session=session,
            adapt=adapt,
        )
        t0 = time.perf_counter()
        trained, history = run_two_phase(
            session=session,
            accelerator=accelerator,
            model=model,
            loss_fn=loss_fn,
            train_loader=loaders.train,
            H_base=H_base,
            H_mu_diag=H_mu_diag,
            Xi=Xi,
            two_phase=two_phase,
            base_config=base_config,
            callbacks=[*loaders.sampling_callbacks, probe],
            val_loader=loaders.val,
            unlabeled_loader=loaders.unlabeled,
            lbfgs_train_loader=loaders.lbfgs_train,
            lbfgs_unlabeled_loader=loaders.lbfgs_unlabeled,
            lbfgs_callbacks=[probe],
            **recipe.run_kwargs,
        )
    wall = time.perf_counter() - t0
    return TrainedRun(
        model=trained,
        adapter=adapt(trained).to(device),
        history=history,
        device=device,
        wall_seconds=wall,
    )


def save_run_artefacts(
    run: TrainedRun,
    recipe: Recipe,
    session: Session,
    path: tuple[str, ...],
    *,
    seed: int,
    split_epoch: int,
    model_label: str,
    n_sites: int = N,
    delta: float = DELTA,
) -> None:
    """Checkpoint the trained weights and render the standard per-run figures.

    Writes ``checkpoints/<path...>/seed_<seed>.pt`` and the six standard
    figures under ``figures/<path...>/seed_<seed>/``, so the interpretability
    notebooks can rebuild the model without retraining.
    """
    checkpoint_dir = session.path("checkpoints", *path)
    torch.save(run.model.state_dict(), checkpoint_dir / f"seed_{seed}.pt")

    hamiltonian = KitaevChainHamiltonian(n_sites=n_sites, hopping=T, pairing=delta)
    floor_value = (
        fsm_convergence_floor(hamiltonian, MU_GRID, factor=recipe.fsm_floor_factor)
        if recipe.fsm_floor_factor is not None
        else None
    )
    save_run_figures(
        adapter=run.adapter,
        history=run.history,
        hamiltonian=hamiltonian,
        mu_grid=MU_GRID,
        out_dir=session.path("figures", *path, f"seed_{seed}"),
        model_label=model_label,
        component_keys=recipe.component_keys,
        weight_key=recipe.weight_key,
        split_epoch=split_epoch,
        floor_value=floor_value,
        structural_fold=recipe.structural_fold,
        device=run.device,
    )


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def topo_density_maes(
    adapter: Any,
    *,
    n_sites: int = N,
    delta: float = DELTA,
    device: Any = "cpu",
) -> tuple[float, float]:
    """Topological-phase site-density error: gauge-invariant vs raw.

    Returns ``(pair_density_mae, raw_density_mae)``, both MAEs over the
    ``|mu| < 2t`` grid of ``MU_GRID`` with each state unit-normalised:

    - ``pair_density_mae`` -- error of the gauge-invariant site density
      ``P_nn``, the particle-block diagonal of the projector onto the
      near-zero 2D subspace. For the model this is the diagonal of the
      projector onto ``span{psi, Xi psi}`` (Gram-Schmidt orthonormalised);
      for the reference it is the sum of squares of the two smallest-|E|
      exact eigenvectors. Basis-independent, so it is invariant to any
      rotation within the degenerate manifold; bounded by the subspace
      infidelity and expected to fall with the training budget for every
      model.
    - ``raw_density_mae`` -- per-site ``|Delta p_n| + |Delta h_n|`` of the
      raw sector densities ``|psi_k|^2`` against a single ``eigh``
      representative (``vecs[:, n_sites]``). Gauge-*dependent* in the
      topological phase: neither the folded-spectrum loss nor ``eigh``
      pins a representative within the near-degenerate ``+-sigma_1`` pair.
      Expected to plateau for the Nambu models (the flat direction is
      never resolved) and to fall for the chiral model (its ``N x N`` SVD
      residual has no flat direction).

    ``raw_density_mae - pair_density_mae`` is, to leading order, the part
    of the density error confined to the gauge degree of freedom.
    """
    adapter.eval()
    hamiltonian = KitaevChainHamiltonian(n_sites=n_sites, hopping=T, pairing=delta)
    mu = MU_GRID[np.abs(MU_GRID) < TRANSITION]
    with torch.no_grad():
        mu_tensor = torch.tensor(mu[:, None], dtype=model_dtype(adapter), device=device)
        psi = adapter(mu_tensor)[1].detach().cpu().numpy()
    psi = psi / np.linalg.norm(psi, axis=1, keepdims=True)

    raw_gap = np.empty((mu.size, n_sites))
    pair_gap = np.empty((mu.size, n_sites))
    for i, m in enumerate(mu):
        w, vecs = np.linalg.eigh(hamiltonian.build(float(m)))
        # projector diagonal (particle sector) vs one eigh representative
        p_exact, _ = near_zero_pair_density(w, vecs, n_sites)
        ref = vecs[:, n_sites] ** 2
        p_pred, _ = predicted_pair_density(psi[i], n_sites)
        pair_gap[i] = np.abs(p_pred - p_exact)
        raw_gap[i] = np.abs(psi[i, :n_sites] ** 2 - ref[:n_sites]) + np.abs(
            psi[i, n_sites:] ** 2 - ref[n_sites:]
        )
    return float(np.mean(pair_gap)), float(np.mean(raw_gap))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
#: Column width for one ``seed_agg`` cell in the printed summaries.
SUMMARY_COL = 40


def seed_agg(rows: list[dict], key: str) -> str:
    """``median [q25, q75] max`` of ``key`` over ``rows``, for the summaries.

    Missing keys (older CSVs, budget-sweep rows) aggregate to ``nan``
    rather than raising.
    """
    a = np.asarray([r.get(key, float("nan")) for r in rows], dtype=float)
    lo, hi = (float(x) for x in np.percentile(a, [25, 75]))
    return f"{float(np.median(a)):.2e} [{lo:.2e}, {hi:.2e}] {a.max():.2e}"


def write_csv(rows: list[dict], path: Path) -> None:
    """Write ``rows`` as a CSV at ``path`` (parent created if absent)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
