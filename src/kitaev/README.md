# kitaev

The Kitaev-chain physics core: the chain a model is trained on, the interface
every eigenpair model presents, and the per-`mu` physics residuals.

## Public API

| Name | What it is | File |
|---|---|---|
| `Problem` | One open chain: `n_sites`, `hopping`, `pairing`, with the study's values as defaults | `problem.py` |
| `EigenpairModel` | Abstract base class: `forward(x)` returns `(energy, psi)` | `eigenpair.py` |
| `FigureSpec` | The per-model labels and annotations the standard run figures read | `figure_spec.py` |
| `chiral_pointwise_residual` | Chiral folded-spectrum residual of each `mu`, unreduced | `residuals.py` |
| `nambu_pointwise_residual` | Nambu-basis folded-spectrum residual of each `mu`, unreduced | `residuals.py` |

The sub-packages export their own names:

| Package | What it is |
|---|---|
| `kitaev.analytical` | The BdG Hamiltonian, the Majorana (chiral) reduction and the exact reference |
| `kitaev.data` | `SupervisedKitaevDataset`: labelled `(mu, energy, psi)` from exact diagonalisation |

## How it fits

```
kitaev.analytical  (Hamiltonians and the chiral block, scalar arguments)
        │
        ▼
Problem ──> losses, probes, adapters, residuals, xai sweeps
EigenpairModel <── ChiralToBdGAdapter, RayleighEnergyAdapter,
                   ChiralFullToBdGAdapter, OperatorToBdGAdapter, SirenPINNDualHead
FigureSpec ──> the threads' presets ──> analysis.save_figures
```

- Imports: `torch` and `numpy`, and nothing above it in the project. The
  `.importlinter` contract `core-imports-nothing-above-it` checks this.
- Imported by: the three threads (`siren_lowest`, `siren_spectrum`,
  `operators`), `analysis`, the experiment scripts and the notebooks.
  `trainkit` does not import it: `trainkit.sampling.AdaptiveSampler`
  receives a residual as a function.

## Run

```bash
python -m kitaev.problem      # the study chain: transition, and |E| in each phase
python -m kitaev.residuals    # exact states: each residual equals its floor
```

Running a demo prints a harmless `RuntimeWarning`, since the package
`__init__` has already imported the module.

## Design notes

### Problem

`n_sites`, `hopping` and `pairing` used to travel as three separate
arguments through about twenty functions, with the pairing spelled both
`pairing` and `delta`. `Problem` carries them as one frozen dataclass, so a
loss, its probe and its adapter are built from the same object and cannot
disagree. It is frozen so that one instance can be shared, used as a
default argument and used as a cache key (the Nambu losses key their
operators on it).

The defaults are the study's chain, $N = 20$, $t = 1$, $\Delta = 0.5\,t$,
so `Problem()` is the chain of every headline result and a run sets only
what differs, for example `Problem(n_sites=40)` for a rung of the size
ladder.

`Problem` sits above `kitaev.analytical`, which keeps scalar arguments
(`chiral_block_batched(mu, n_sites, hopping, pairing)` and its siblings).
The neural operators call those kernels with a different pairing on every
row of a batch, which a single `Problem` cannot express, and the kernels
are the layer that `Problem.hamiltonian()` is built from.

`transition` is the topological transition $|\mu| = 2|t|$, used by the
probes, the residual field and the animations to split results by phase.

### EigenpairModel

Every model in the study is scored as a lowest non-negative BdG eigenpair:
an energy, shape `(batch, 1)`, and a unit-norm Nambu-basis eigenvector
`[particle | hole]`, shape `(batch, 2N)`. The architectures return
different things (a `2N` vector, a chiral singular pair `(u, v)`, a full
SVD `(U, sigma, V)`, an operator's `(u, v)` on a parameter batch), so each
is presented through an adapter that inherits `EigenpairModel`. The probes
and figures depend on this interface alone.

The input is whatever the wrapped model takes: `mu`, shape `(batch, 1)`, for
a SIREN, and the parameter rows `(mu, pairing, N)` for an operator.

The energy convention depends on the adapter. The chiral adapters resolve
the branch with `resolve_singular_branch`, so their energy is non-negative
wherever the branch is defined. `RayleighEnergyAdapter` returns the signed
Rayleigh quotient, because the Nambu models select the $+E$ branch only
softly or not at all; consumers that want a non-negative energy take the
absolute value. `SirenPINNDualHead` returns its softplus energy head.

### FigureSpec

The standard run figures need a few facts about the model that the model
itself does not carry: its legend label, which loss components and which
annealing weight to draw, whether it is even in `mu` by construction, and
the multiplier of the analytic folded-spectrum floor. Before phase 6 of the
re-organisation these sat in the experiment harness's `Recipe`, mixed with
the build instructions. `FigureSpec` holds them alone, and each thread's
preset carries one (`preset.figures`), so `analysis.save_figures(run)`
reads them from the run.

It lives in the core because both SIREN threads build presets that carry
one and `analysis` reads it, while the threads may import neither each other
nor `analysis`. It names nothing about plotting itself: the figures are
drawn in `analysis`.

| Field | Default | Meaning |
|---|---|---|
| `fsm_floor_factor` | `1.0` | Number of residual terms the folded-spectrum loss sums: `1.0` for the Nambu losses, `2.0` for the chiral loss ($\lVert h v\rVert^2 + \lVert h^\top u\rVert^2$), `None` for a loss with no such floor. The floor drawn is this factor times $\langle E_1(\mu)^2 \rangle$ over the training mixture, divided by the residual's entry count (see `analysis.visualisation.fsm_convergence_floor`) |
| `basis` | `"nambu"` | The residual basis: `"nambu"` ($2N$ entries) or `"chiral"` ($N$ entries). The interpretability pipeline scores the model in it, and the floor is normalised by its entry count |
| `structural_fold` | `False` | Evenness in `mu` is by construction; changes only the reflection figure's title |

### Pointwise residuals

The chiral and Nambu losses reduce a per-`mu` physics residual to a scalar.
The same quantities, kept per `mu`, drive residual-adaptive sampling
(`AdaptiveSampler`, which looks for the `mu` where the model currently does
worst) and the interpretability pipeline (`analysis.xai.sweep_residual_field`,
`analysis.visualisation.build_wavefunction_movie`). Both the SIREN threads and
the analysis code use them, so they live in the core.

For a chiral model returning the singular pair $(u, v)$ of $h(\mu)$, with
$\lambda_R = u^\top h v$,

$$
r(\mu) = \lVert h v\rVert^2 + \lVert h^\top u\rVert^2
       + \lVert h v - \lambda_R u\rVert^2 + \lVert h^\top u - \lambda_R v\rVert^2 .
$$

For a model returning a Nambu eigenvector $\psi$, with
$E_R = \psi^\top H \psi$,

$$
r(\mu) = \lVert H \psi\rVert^2 + \lVert H \psi - E_R\,\psi\rVert^2 .
$$

$H(\mu)$ is rebuilt from `mu` by `bdg_block_batched`, so no operator triple
has to be passed in. An `(energy, psi)` model must be wrapped so that it
returns `psi` alone (`analysis.xai.psi_only`).

Each residual sums over the sites, where the matching loss averages over
them as well, so the batch mean of the residual is `N` times the chiral loss
and `2N` times the Nambu loss. At the exact state only the folded-spectrum
floor remains: $2\sigma_1^2$ for the chiral residual and $\sigma_1^2$ for
the Nambu one.

The full-SVD residual, `chiral_svd_pointwise_residual`, stays beside
`ChiralSVDLoss` in `siren_spectrum`, since only that model uses it.
