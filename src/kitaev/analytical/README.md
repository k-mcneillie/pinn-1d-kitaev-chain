# kitaev.analytical

The exact physics of the open Kitaev chain: the Bogoliubov-de Gennes (BdG)
Hamiltonian, its Majorana (chiral) reduction, and the exact reference that
model predictions are scored against.

## Public API

| Name | What it is | File |
|---|---|---|
| `KitaevChainHamiltonian` | Builds the `2N x 2N` BdG matrix `H(mu)` in NumPy | `hamiltonian.py` |
| `bdg_block_batched` | `H(mu)` for a batch of `mu`, in Torch | `hamiltonian.py` |
| `bdg_operator_split` | The constant operators `(H_base, H_mu_diag, Xi)` with `H(mu) = H_base + mu H_mu_diag` | `hamiltonian.py` |
| `edge_sites`, `edge_weight` | The chain's end sites, and a state's probability on them | `hamiltonian.py` |
| `chiral_block`, `chiral_block_batched` | The `N x N` chiral block `h(mu)`, in NumPy and batched Torch | `chiral.py` |
| `chiral_block_matvec` | `h(mu) @ x` or `h(mu)^T @ x` without forming `h` | `chiral.py` |
| `chiral_block_det_sign` | The sign of `det h(mu)`, by the continuant recurrence | `chiral.py` |
| `majorana_basis_change` | The unitary `Omega` from the Nambu basis to Majoranas | `majorana.py` |
| `reconstruct_bdg_eigenvector(s)` | A singular pair of `h` mapped to a BdG eigenvector (single, batched) | `majorana.py` |
| `majorana_decay_rate` | The inverse localisation length `1 / xi` of the end mode | `majorana.py` |
| `resolve_singular_branch` | A predicted singular pair moved onto the `+lambda` branch | `majorana.py` |
| `resolve_svd_sign` | The per-column sign gauge of an SVD frame, fixed reproducibly | `majorana.py` |
| `fill_skew` | Free parameters mapped to real skew-symmetric generators | `majorana.py` |
| `exact_spectrum` | The eigenvalues (and optionally eigenvectors) of `H(mu)` over a `mu` grid | `reference.py` |
| `ExactReference`, `exact_reference` | The exact low-energy reference over a `mu` grid | `reference.py` |
| `subspace_fidelity` | The norm of a unit eigenvector projected onto a subspace, clamped to `[0, 1]` | `reference.py` |

## How it fits

- Imports: `numpy` and `torch` only.
- Imported by: `kitaev.Problem` (built on `KitaevChainHamiltonian`), the
  residuals and `kitaev.data`, the three threads, `analysis`, the
  experiment scripts and the notebooks.

Every function takes the chain as scalar arguments (`n_sites`, `hopping`,
`pairing`), not a `Problem`: the neural operators call the chiral-block
kernels with a different pairing on every row of a batch.

## Run

```bash
python -m kitaev.analytical.hamiltonian   # H(mu): symmetry, +-E pairing, batched builders agree
python -m kitaev.analytical.chiral        # h(mu): singular values are the BdG energies
python -m kitaev.analytical.majorana      # a singular pair of h reconstructs a BdG eigenvector
python -m kitaev.analytical.reference     # the exact spectrum and reference across the transition
```

## Design notes

### The Kitaev chain

The Kitaev chain is a toy model of a one-dimensional p-wave superconductor
made of $N$ spinless fermions. Physically, it is the simplest system that
hosts a topological phase transition and, in its non-trivial phase, a pair of
Majorana bound states (MBS) localised at the two ends of the chain. It plays
the same structural role for this project as the 2D
magnetic-impurity/superconductor lattice from the dissertation work, but at a
scale small enough that exact diagonalisation is trivial, making it a
convenient testbed for the PINN surrogate.

The second-quantised Hamiltonian is

$$
H = -\mu \sum_n c_n^\dagger c_n
    + \sum_n \left[ -t\, c_{n+1}^\dagger c_n + \Delta\, c_n c_{n+1} + \mathrm{h.c.} \right],
$$

where $c_n$ and $c_n^\dagger$ annihilate and create a spinless fermion on
site $n$, respectively. The parameters are the chemical potential $\mu$, the
nearest-neighbour hopping amplitude $t$ (`hopping`), and the p-wave pairing
amplitude $\Delta$ (`pairing`).

The pairing term, $\Delta\, c_n c_{n+1}$, is what makes this a
superconducting rather than a purely tight-binding problem. It creates and
annihilates pairs of particles rather than conserving particle number, so the
Hamiltonian cannot be diagonalised in the ordinary particle-number basis.

### Why a doubled (Nambu/BdG) basis is needed

Since the pairing term mixes creation and annihilation operators, the natural
basis for diagonalisation is the Nambu spinor basis, which treats particle and
hole degrees of freedom on an equal footing:

$$
\Psi = \left( c_1, \dots, c_N,\; c_1^\dagger, \dots, c_N^\dagger \right)^T .
$$

Writing $H$ in this doubled basis produces a $2N \times 2N$ matrix with a
built-in redundancy. For every eigenvalue $+E$ there is a partner eigenvalue
$-E$ due to particle-hole symmetry, and the corresponding eigenvectors are
related by swapping the particle and hole blocks.

This redundancy is a mathematical consequence of doubling the basis, rather
than additional physical degrees of freedom. However, it is precisely this
structure that allows zero-energy ($E = 0$) solutions to be interpreted as
Majorana modes: a state pinned to $E = 0$ is, in this basis, its own
particle-hole partner.

### Matrix structure

In the particle-block/hole-block layout used by `KitaevChainHamiltonian`, the
$2N \times 2N$ matrix is built from four $N \times N$ blocks:

$$
H = \begin{pmatrix} A & B \\ B^T & -A \end{pmatrix}.
$$

The blocks have the following physical interpretation:

- $A$: the particle-sector block. Its diagonal encodes the on-site chemical
  potential ($-\mu$ per site), while its off-diagonal elements encode ordinary
  nearest-neighbour hopping ($-t$).
- $-A$: the hole-sector block. It is the particle-hole-symmetric counterpart
  of the particle block, with the corresponding signs reversed.
- $B$: the off-diagonal particle-hole coupling block. It encodes the p-wave
  pairing amplitude $\Delta$ and couples particle and hole degrees of freedom
  on neighbouring sites.

The pairing structure contains opposite signs for the two orientations of
each nearest-neighbour bond. This antisymmetry is required by the fermionic
relation

$$
c_n c_{n+1} = -c_{n+1} c_n .
$$

The pairing term is therefore what couples the particle and hole sectors
together and is ultimately responsible for the topological phase transition
and the emergence of Majorana edge modes as $\mu$ is tuned through the phase
boundary.

The topological phase transition occurs at $|\mu| = 2|t|$. For
$|\mu| < 2|t|$, the chain is in the topologically non-trivial phase and, for
open boundary conditions, hosts a pair of near-zero-energy Majorana edge
modes. For $|\mu| > 2|t|$, the chain is topologically trivial.

This provides a simple one-dimensional setting in which the topological
superconductivity relevant to the dissertation work can be studied. The
resulting Hamiltonian is small enough for exact diagonalisation, making it
suitable as a ground-truth operator for the PINN surrogate.

### Assembling H(mu)

`KitaevChainHamiltonian.build` fills the matrix site by site. For each site
$n$, the on-site chemical potential contributes $-\mu$ to the particle sector
and $+\mu$ to the hole sector. The opposite signs reflect the particle-hole
structure of the BdG representation.

For each nearest-neighbour bond $(n, n + 1)$:

- The particle sector receives a hopping matrix element $-t$.
- The hole sector receives the corresponding $+t$ term.
- The pairing amplitude $\Delta$ couples a particle on one site to a hole on
  the neighbouring site.
- The opposite pairing signs on the two orientations of the bond enforce the
  antisymmetry required by fermionic pairing.

The resulting matrix is real and symmetric for the parameterisation used here
and can therefore be diagonalised directly using `numpy.linalg.eigh`.

The lowest non-negative eigenvalue and its corresponding eigenvector provide
exact ground-truth quantities for the PINN surrogate. In particular, the
dependence of these quantities on $\mu$ provides the spectral structure that
the surrogate is required to learn. `mu` is the control parameter for the
topological phase transition and the input variable for the PINN surrogate.
Calling the instance, `hamiltonian(mu)`, is shorthand for `build`.

### The batched builders

`bdg_block_batched` is the Torch, batch-vectorised counterpart of
`KitaevChainHamiltonian.build`, and the Nambu-basis analogue of
`chiral_block_batched`. Only the diagonal depends on $\mu$ ($-\mu$ in the
particle sector, $+\mu$ in the hole sector); the hopping and pairing blocks
are constant. The result matches
`KitaevChainHamiltonian(n_sites, hopping, pairing).build(mu)` to machine
precision. It is used to attach a Rayleigh-quotient energy to a
bare-eigenvector model via `siren_lowest.RayleighEnergyAdapter`; training
instead uses the fixed `(H_base, H_mu_diag, Xi)` triple from
`bdg_operator_split`.

$H(\mu) = H_\mathrm{base} + \mu\, H_\mu$ is affine in $\mu$, so the
Nambu-basis losses form the batched Hamiltonian from these two fixed
matrices. $\Xi$ is the particle-hole operator, which swaps the particle and
hole blocks. `bdg_operator_split` builds them on the CPU; callers move them to
their device.

### The Majorana (chiral) reduction

The $2N \times 2N$ BdG Hamiltonian built by `KitaevChainHamiltonian` is real
symmetric and, in the Nambu basis, has the particle-hole block structure
$\begin{pmatrix} A & B \\ B^T & -A \end{pmatrix}$. That representation exposes
only one of the chain's symmetries (particle-hole, $\Xi H \Xi = -H$).

Rotating to Majorana operators

$$
a_n = c_n + c_n^\dagger, \qquad b_n = -i\,(c_n - c_n^\dagger),
$$

ordered by sublattice as $\gamma = (a_1, \dots, a_N, b_1, \dots, b_N)^T$,
block-diagonalises the problem. With the fixed unitary basis change
(`majorana_basis_change`)

$$
\Omega = \frac{1}{\sqrt 2} \begin{pmatrix} I & I \\ -iI & iI \end{pmatrix},
\qquad \Omega\, \Omega^\dagger = I,
$$

the transformed Hamiltonian is purely imaginary and antisymmetric, and its
sublattice blocks vanish:

$$
\Omega\, H(\mu)\, \Omega^\dagger = i \begin{pmatrix} 0 & h(\mu) \\ -h(\mu)^T & 0 \end{pmatrix},
$$

where $h(\mu)$ is a real $N \times N$ bidiagonal matrix carrying the entire
content of the $2N$-dimensional spectral problem. This is a consequence of
the chiral symmetry of symmetry class BDI, to which the real Kitaev chain
belongs.

Consequences used elsewhere in the project:

- The singular values of $h(\mu)$ are exactly the non-negative eigenvalues of
  the full BdG Hamiltonian, so the $\pm E$ spectral pairing is structural
  rather than something a loss must learn.
- For a singular pair $h v = \lambda u$, $h^T u = \lambda v$ with unit $u$,
  $v$, the corresponding BdG eigenvector in the original $c$-basis is
  $\psi = \left( (u + v)/2,\ (u - v)/2 \right)$ (particle block, hole block),
  which is automatically unit-norm; its $-E$ partner is the particle/hole
  block swap $\Xi \psi$.
- A Majorana zero mode is a zero singular value of $h(\mu)$. Seeking a null
  vector $v_n \sim z^n$ gives $(t + \Delta) z^2 + \mu z + (t - \Delta) = 0$; a
  root crosses $|z| = 1$ exactly at $|\mu| = 2t$, the topological transition,
  independent of $\Delta$.
- $h(-\mu) = -D\, h(\mu)\, D$ with $D = \mathrm{diag}((-1)^n)$, so the
  spectrum is even in $\mu$ and only $\mu \ge 0$ needs to be solved.

### The chiral block h(mu)

$h(\mu)$ is the off-diagonal sublattice block of the Majorana-basis
Hamiltonian above. It is bidiagonal:

| Entry | Value |
|---|---|
| diagonal, `h[n, n]` | $-\mu$ |
| super-diagonal, `h[n, n+1]` | $-(t + \Delta)$ |
| sub-diagonal, `h[n+1, n]` | $-(t - \Delta)$ |

All entries scale linearly with the energy unit; the natural choice is
`hopping = t = 1` with `mu` and `pairing` expressed in units of $t$.

`chiral_block_batched` is the Torch, batch-vectorised counterpart of
`chiral_block`, used by the physics residual in `siren_lowest.ChiralFSMLoss`
and by `siren_lowest.ChiralToBdGAdapter`. Only the $-\mu$ diagonal depends on
$\mu$; the bidiagonal off-diagonals are constant. Its `pairing` may be a
`(batch_size, 1)` tensor giving each row its own $\Delta$, as the neural
operators in `operators` need.

### Applying h without forming it

$h(\mu)$ is bidiagonal, so $h(\mu)\, x$ is a three-term recurrence rather
than a dense matrix-vector product. `chiral_block_matvec` is the training
hot-path counterpart of `chiral_block_batched`: it returns exactly

```python
torch.bmm(chiral_block_batched(mu, N, hopping, pairing), vec.unsqueeze(-1)).squeeze(-1)
```

(or the same with `.transpose(1, 2)` when `adjoint=True`), but at
$O(\text{batch} \cdot N)$ cost and with no `(batch, N, N)` allocation or
`bmm`. On accelerators where many small batched matmul and scatter kernels
dominate, that difference is most of the per-step cost of a
`siren_lowest.ChiralFSMLoss` step. The dense `chiral_block_batched` is kept
for probes, analytics and tests.

With diagonal $-\mu$, super-diagonal $-(t + \Delta)$ and sub-diagonal
$-(t - \Delta)$,

$$
\begin{aligned}
(h x)_n   &= -\mu x_n - (t + \Delta)\, x_{n+1} - (t - \Delta)\, x_{n-1}, \\
(h^T x)_n &= -\mu x_n - (t - \Delta)\, x_{n+1} - (t + \Delta)\, x_{n-1},
\end{aligned}
$$

with out-of-range terms dropped at the chain ends.

### The sign of det h(mu)

$h(\mu)$ is bidiagonal, so its determinant obeys the continuant recurrence

$$
D_0 = 1, \qquad D_1 = -\mu, \qquad
D_k = -\mu\, D_{k-1} - (t^2 - \Delta^2)\, D_{k-2},
$$

with $\det h(\mu) = D_N$. Since the sub- and super-diagonals are constant, the
product $h_{k,k+1}\, h_{k+1,k} = t^2 - \Delta^2$ is the same at every step.
`chiral_block_det_sign` is therefore $O(N)$ per $\mu$ and allocates nothing.
An exact zero determinant is mapped to $+1$.

The determinant sign is the ingredient the full-SVD chiral model needs: a
frame $U, V \in SO(N)$ with $\Sigma \ge 0$ can only represent $\det h \ge 0$,
and $\det h(\mu)$ oscillates in sign across the topological phase (the
recurrence is a Chebyshev polynomial of the second kind). Feeding
$\mathrm{sign}(\det h(\mu))$ into a last-column reflection of $V$ restores
$V \in O(N)$ and makes every $\mu$ representable.

### Reconstructing a BdG eigenvector

Given left and right singular vectors $u$, $v$ of `chiral_block`
($h v = \lambda u$, $h^T u = \lambda v$) with $\|u\| = \|v\| = 1$, the
eigenvector of the full BdG Hamiltonian in the Nambu $c$-basis is, for the
$+\lambda$ branch,

$$
\psi = \left( \frac{u + v}{2},\ \frac{u - v}{2} \right),
$$

laid out as (particle block, hole block). It is automatically unit-norm. The
$-\lambda$ partner is the particle/hole block swap, obtained with `sign=-1`.

`reconstruct_bdg_eigenvectors` is the batched Torch counterpart of
`reconstruct_bdg_eigenvector`. It applies the same map along the last axis,
so a whole frame is reconstructed at once by passing the transposed
singular-vector matrices $U^T$, $V^T$ (shape `(..., N, N)`, with row $k$ the
$k$-th singular vector).

### The Majorana decay rate

A null vector $v_n \sim z^n$ of `chiral_block` requires
$(t + \Delta) z^2 + \mu z + (t - \Delta) = 0$. The end mode combines both
roots, so it decays at the rate of the slower one,
$1/\xi = -\ln \max |z_\pm|$. For $|\mu| < 2\sqrt{t^2 - \Delta^2}$ the roots
are a complex pair and the rate is the $\mu$-independent
$\tfrac12 \ln\!\big((t + \Delta)/(t - \Delta)\big)$; it falls to zero at the
transition $|\mu| = 2t$. A finite chain's smallest singular value scales as
$e^{-N/\xi}$. `majorana_decay_rate` returns `inf` at the sweet spot
$\mu = 0$, $\Delta = t$, and `nan` in the trivial phase $|\mu| > 2t$, where no
normalisable Majorana mode exists.

### Resolving the singular branch

The chiral folded-spectrum objective (`siren_lowest.ChiralFSMLoss`) is
invariant under $(u, v) \to (u, -v)$. That flip negates the Rayleigh quotient
$\lambda_R = u^T h v$ and swaps the reconstructed BdG eigenvector
$\psi = ((u + v)/2,\ (u - v)/2)$ with its particle-hole partner $\Xi \psi$
(the particle and hole blocks exchange). A network trained on that loss is
therefore free to pick either branch, and nothing stops the choice from
flipping as a function of $\mu$, which shows up as a spurious particle/hole
swap in the trivial phase, where $\lambda_R$ is safely non-zero.

`resolve_singular_branch` removes that freedom: wherever
$\lambda_R < -\mathrm{tol}$ it flips $v$ (and hence $h v$ and $\lambda_R$) so
that the returned $\lambda_R$ is non-negative. Points with
$|\lambda_R| \le \mathrm{tol}$ (the near-zero modes of the topological phase,
where $\psi$ and $\Xi \psi$ span the same degenerate eigenspace and the branch
is physically ambiguous) are left untouched, so the network's own smooth gauge
is preserved there. The flip sign is detached from the graph, so applying this
inside a loss does not change its gradient.

### Fixing the SVD sign gauge

A singular value decomposition is unique only up to a sign shared by each
matched left/right singular-vector pair (and, within a degenerate block, an
orthogonal rotation). Two training runs of the full-SVD chiral model therefore
settle on frames that differ by these signs even when every physical
observable agrees. `resolve_svd_sign` removes the sign freedom
deterministically: each column pair is flipped so that the first component of
$u_k$ whose magnitude exceeds `tol` is positive. Columns whose entries are all
within `tol` of zero are left as they are. The flip sign is detached from the
graph, and the map is idempotent, so it is safe to apply at evaluation time.

It does not touch the singular values and is not used inside the loss (all
$\sigma_k \ge 0$ structurally); it is a post-hoc canonicalisation for
cross-seed frame comparisons.

### Skew-symmetric generators

The strictly-upper-triangular entries of an $N \times N$ real antisymmetric
matrix are its $N(N - 1)/2$ independent degrees of freedom. `fill_skew`
scatters its input into that triangle (row-major, the order of
`torch.triu_indices` with `offset=1`) and antisymmetrises, giving a batch of
generators $A$ with $A = -A^T$ suitable for `torch.matrix_exp`, which sends a
real skew matrix to $SO(N)$. The operation is differentiable in its input and
runs on the input's device and dtype.

### The exact spectrum

`exact_spectrum` builds `H(mu)` at every point of a grid and diagonalises
it. The grid-wide eigendecompositions in the probes, the evaluation sweeps,
the animations and the experiment scoring all go through it, as does
`exact_reference`, so they cannot drift apart. It returns NumPy float64
arrays, with the eigenvalues in ascending order, so column `N` is the lowest
non-negative level.

- **Two LAPACK paths behind one flag.** `eigenvectors=False` calls
  `numpy.linalg.eigvalsh` and `eigenvectors=True` calls `numpy.linalg.eigh`.
  Their eigenvalues agree only to rounding, not bit for bit, so a caller that
  needs only the values keeps the `eigvalsh` path it always used.
- **A loop, not a batched call.** Each `H(mu)` is diagonalised on its own
  and written into preallocated output, so memory holds one matrix at a time
  plus the results, and each row is exactly what a direct call at that `mu`
  returns. The helper exists for consistency, not speed.
- **What does not use it.** `kitaev.data` keeps its own loop: its labels fix
  each eigenvector's sign against the previous `mu`, which needs the grid in
  sorted order, one point at a time. The Torch `eigh` stand-ins in module
  demos (an exact model fed a batch of `mu` tensors) stay in Torch, and the
  chiral-block SVDs and determinants are a different decomposition.

### The exact reference

`exact_reference` is the single exact reference behind the training probe and
the spectral sweep, so both score a model against the same quantities. It
keeps the two eigenvectors of smallest $|E|$ as well as the lowest
non-negative eigenpair: their span is well defined even where the pair is
degenerate and `eigh` returns an arbitrary basis of it.

`subspace_fidelity` scores a prediction against that span: `||P psi||`, with
`P` the projector onto the near-zero pair, so `1 - ||P psi||` is the
subspace infidelity every probe, sweep and scorer reports. For a unit `psi`
and an orthonormal basis the norm lies in `[0, 1]`, but rounding can push it
just past 1: in float32 a prediction that has the pair right reports an
infidelity of order `-1e-9`. The function clamps the norm to `[0, 1]`, so
no infidelity is negative. Before phase 9 each caller projected on its own
and none clamped: a per-`mu` value that was negative then is 0 now, so a
mean over a grid with such points rises by their magnitude over the grid
size, and nothing else changes.
