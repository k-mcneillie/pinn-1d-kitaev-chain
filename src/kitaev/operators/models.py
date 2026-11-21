"""Neural operators for the smallest singular pair of the Kitaev-chain block.

The models learn the map ``(mu, pairing, N) -> (u, v)``, the left and right
singular vectors of the smallest singular value of the ``N x N`` chiral
block ``h(mu; pairing, N)`` (see :func:`kitaev.analytical.chiral_block`). This
is the target of :class:`kitaev.models.SirenPINNChiral`, extended from one
fixed chain to a family of chains. The architectures differ in how they
treat the chain length:

- :class:`ChiralDeepONet` takes ``N`` as an input to its branch network and
  evaluates a learned continuous basis (its trunk) at the ``N`` sites. A new
  ``N`` is a new input value.
- :class:`ChiralFNO1d` treats the site axis as the grid it operates on, so
  ``N`` is never an input. A new ``N`` is a new grid length.
- :class:`TwoScaleFNO1d` does the same with two branches, one working in
  the normalised coordinate ``n / (N - 1)`` and one in site units, so that
  each of the target's two length scales is represented in the coordinate
  in which a longer chain is no extrapolation.

The chain's reflection ``R : n -> N - 1 - n`` gives ``R h R = h^T``, so the
smallest pair satisfies ``u = +-R v`` exactly. The FNOs can impose it
(``tie_reflection``): they then predict ``v`` alone and set ``u = R v``.
The sign is immaterial, since the losses, the energy ``|u^T h v|`` and the
reconstructed state are invariant under ``u -> -u`` up to the branch choice
that :func:`kitaev.analytical.resolve_singular_branch` fixes.

Shared structure, as in :class:`~kitaev.models.SirenPINNChiral`: ``u`` and
``v`` are L2-normalised in the forward pass, the energy is the Rayleigh
quotient ``u^T h v`` (formed by the loss and by
:class:`OperatorToBdGAdapter`, never by a network head), and the exact
reflection ``h(-mu) = -D h(mu) D``, ``D = diag((-1)^n)``, is applied in the
forward pass, so the network sees only ``|mu|``.

Which half the network represents is a choice (``represent``). The bulk
symbol of ``h``, ``-mu - 2t cos k - 2i delta sin k``, has its smallest
modulus at ``k = pi`` for ``mu > 0`` and at ``k = 0`` for ``mu < 0``. The
``mu > 0`` pair therefore alternates in sign from site to site, while the
``mu < 0`` pair is smooth (its dominant wavenumber is at most ``pi / 2``).
``represent="negative"`` lets the network produce the smooth pair and
obtains ``mu > 0`` by the reflection, which suits a network biased towards
low frequencies along the chain (a Fourier layer with truncated modes, a
smooth trunk). ``"positive"`` is the original convention of
:class:`~kitaev.models.SirenPINNChiral`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from kitaev import EigenpairModel
from kitaev.analytical import chiral_block_batched, resolve_singular_branch
from kitaev.models.layers import init_siren_head_, siren_backbone

from .layers import FNOStack1d
from .params import split_params

Representation = Literal["positive", "negative"]


def apply_mu_fold(
    mu: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    represent: Representation = "positive",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map the network's pair to ``mu`` through the exact reflection.

    ``h(-mu) = -D h(mu) D`` gives ``u(-mu) = -D u(mu)`` and
    ``v(-mu) = D v(mu)``. With ``represent="positive"`` the network's pair is
    the one at ``+|mu|`` and the reflection is applied where ``mu < 0``; with
    ``"negative"`` it is the pair at ``-|mu|`` and the reflection is applied
    where ``mu > 0``.

    Args:
        mu: Chemical potentials, shape ``(batch_size, 1)``.
        u: Left singular vectors from the network, shape
            ``(batch_size, N)``.
        v: Right singular vectors from the network.
        represent: Which half of the ``mu`` axis the network's pair belongs
            to.

    Returns:
        ``(u, v)`` at ``mu``.
    """
    n_sites = u.shape[1]
    signs = 1.0 - 2.0 * (torch.arange(n_sites, device=u.device) % 2).to(u.dtype)
    reflect = mu < 0 if represent == "positive" else mu > 0
    return (
        torch.where(reflect, -signs * u, u),
        torch.where(reflect, signs * v, v),
    )


class ModifiedMLP(nn.Module):
    """The gated "modified MLP" of Wang, Wang & Perdikaris (2022).

    Two encoders ``U = tanh(X W_u + b_u)`` and ``V = tanh(X W_v + b_v)`` are
    mixed into every hidden layer,
    ``H_{k+1} = (1 - Z_k) * U + Z_k * V`` with ``Z_k = tanh(H_k W_k + b_k)``.
    The authors report it is markedly more accurate than a plain MLP for
    physics-informed DeepONets, which they attribute to its resilience to
    vanishing gradients. Glorot-normal weights, zero biases.

    Attributes:
        encoder_u: The ``U`` encoder.
        encoder_v: The ``V`` encoder.
        hidden: The gated hidden layers.
        head: The linear output layer.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        hidden_layers: int,
    ) -> None:
        """Initialise the network.

        Args:
            in_features: Input width.
            hidden_features: Width of every hidden layer and both encoders.
            out_features: Output width.
            hidden_layers: Number of gated hidden layers, at least one.
        """
        super().__init__()
        self.encoder_u = nn.Linear(in_features, hidden_features)
        self.encoder_v = nn.Linear(in_features, hidden_features)
        widths = [in_features] + [hidden_features] * hidden_layers
        self.hidden = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1]) for i in range(hidden_layers)
        )
        self.head = nn.Linear(hidden_features, out_features)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated network to ``(..., in_features)`` inputs."""
        enc_u = torch.tanh(self.encoder_u(x))
        enc_v = torch.tanh(self.encoder_v(x))
        h = x
        for layer in self.hidden:
            gate = torch.tanh(layer(h))
            h = (1.0 - gate) * enc_u + gate * enc_v
        out: torch.Tensor = self.head(h)
        return out


class ChiralDeepONet(nn.Module):
    """DeepONet for ``(mu, pairing, N) -> (u, v)``.

    An unstacked DeepONet with the split-branch treatment of several outputs
    (Lu et al. 2022; DeepXDE's ``split_branch``): one branch network maps
    the parameters to ``2p`` coefficients, one trunk network maps a site to
    ``p`` basis values, and each output is a coefficient-weighted sum of the
    shared basis plus a learned bias,

        u_n = sum_k b^u_k(mu, pairing, N) tau_k(n; N) + b0_u,

    and likewise ``v`` with the second half of the coefficients.

    - **Branch:** a SIREN on ``(|mu| / mu_scale, pairing, N / n_ref)``, the
      backbone of :class:`~kitaev.models.SirenPINNChiral`. At a single
      ``(N, pairing)`` with a one-hot trunk (``p = N``, ``tau_k(n) = [k = n]``)
      this model is exactly that chiral PINN, so the operator strictly
      generalises it.
    - **Trunk:** a :class:`ModifiedMLP` on per-site features
      ``(n / (N - 1), n / n_ref, (N - 1 - n) / n_ref)``: the relative
      position and the distances to the two ends in units of ``n_ref``
      sites. The Majorana end modes decay over a fixed number of sites, the
      trivial-phase mode over a fixed fraction of the chain, and these
      features expose both scales.

    Attributes:
        n_basis: Number of trunk basis functions, ``p``.
        n_ref: Reference chain length for scaling ``N`` and the edge
            distances; the largest training ``N`` is the natural choice.
        mu_scale: Divides ``|mu|`` before the branch.
        represent: Half of the ``mu`` axis the network represents (see the
            module docstring).
    """

    def __init__(
        self,
        *,
        n_basis: int = 64,
        branch_hidden: int = 64,
        branch_layers: int = 3,
        branch_omega_0: float = 1.0,
        trunk_hidden: int = 64,
        trunk_layers: int = 3,
        n_ref: int = 32,
        mu_scale: float = 4.0,
        represent: Representation = "positive",
    ) -> None:
        """Initialise the branch, trunk and output biases.

        Args:
            n_basis: Number of trunk basis functions, ``p``.
            branch_hidden: Width of the branch SIREN.
            branch_layers: Hidden SIREN layers after the first.
            branch_omega_0: Frequency of the hidden SIREN layers.
            trunk_hidden: Width of the trunk modified MLP.
            trunk_layers: Gated hidden layers of the trunk.
            n_ref: Reference chain length, see the class docstring.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
            represent: ``"positive"`` or ``"negative"``; see the module
                docstring.
        """
        super().__init__()
        self.n_basis = n_basis
        self.represent: Representation = represent
        self.n_ref = n_ref
        self.mu_scale = mu_scale
        self.branch = siren_backbone(3, branch_hidden, branch_layers, branch_omega_0)
        self.branch_head = nn.Linear(branch_hidden, 2 * n_basis)
        init_siren_head_(self.branch_head, branch_omega_0)
        self.trunk = ModifiedMLP(3, trunk_hidden, n_basis, trunk_layers)
        self.output_bias = nn.Parameter(torch.zeros(2))

    def site_features(
        self, n_sites: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Trunk inputs for the ``n_sites`` sites, shape ``(n_sites, 3)``."""
        site = torch.arange(n_sites, dtype=dtype, device=device)
        return torch.stack(
            [
                site / (n_sites - 1),
                site / self.n_ref,
                (n_sites - 1 - site) / self.n_ref,
            ],
            dim=1,
        )

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the singular pair for a parameter batch.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N`` (see :mod:`kitaev.operators.params`).

        Returns:
            ``(u, v)``, each of shape ``(batch_size, N)`` and unit norm.
        """
        mu, pairing, n_sites = split_params(params)
        branch_in = torch.cat(
            [
                mu.abs() / self.mu_scale,
                pairing,
                torch.full_like(mu, n_sites / self.n_ref),
            ],
            dim=1,
        )
        coeff = self.branch_head(self.branch(branch_in))
        basis = self.trunk(
            self.site_features(n_sites, dtype=params.dtype, device=params.device)
        )
        p = self.n_basis
        u = coeff[:, :p] @ basis.T + self.output_bias[0]
        v = coeff[:, p:] @ basis.T + self.output_bias[1]
        u = F.normalize(u, p=2, dim=1, eps=1e-12)
        v = F.normalize(v, p=2, dim=1, eps=1e-12)
        return apply_mu_fold(mu, u, v, represent=self.represent)


def _scalar_channels(
    mu: torch.Tensor, pairing: torch.Tensor, n_sites: int, mu_scale: float
) -> list[torch.Tensor]:
    """The constant channels ``|mu| / mu_scale`` and ``pairing`` over ``N`` sites."""
    batch = mu.shape[0]
    return [
        (mu.abs() / mu_scale).expand(batch, n_sites),
        pairing.expand(batch, n_sites),
    ]


def _end_channels(mu: torch.Tensor, n_sites: int) -> list[torch.Tensor]:
    """Left-end and right-end indicator channels over ``N`` sites."""
    ends = mu.new_zeros(2, n_sites)
    ends[0, 0] = 1.0
    ends[1, -1] = 1.0
    batch = mu.shape[0]
    return [ends[0].expand(batch, n_sites), ends[1].expand(batch, n_sites)]


def _grid_channel(mu: torch.Tensor, n_sites: int) -> torch.Tensor:
    """The normalised coordinate ``x = n / (N - 1)`` over ``N`` sites."""
    grid = torch.linspace(0.0, 1.0, n_sites, dtype=mu.dtype, device=mu.device)
    return grid.expand(mu.shape[0], n_sites)


def _pair_from_output(
    out: torch.Tensor, *, tie_reflection: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit-norm ``(u, v)`` from a ``(B, 1 or 2, N)`` output field.

    With ``tie_reflection`` the field has one channel, ``v``, and
    ``u = R v`` with ``R : n -> N - 1 - n``: the chain's reflection gives
    ``R h R = h^T``, so the smallest pair satisfies ``u = +-R v`` exactly,
    and the losses do not depend on the sign of ``u``.
    """
    if tie_reflection:
        v = F.normalize(out[:, 0], p=2, dim=1, eps=1e-12)
        return v.flip(1), v
    u = F.normalize(out[:, 0], p=2, dim=1, eps=1e-12)
    v = F.normalize(out[:, 1], p=2, dim=1, eps=1e-12)
    return u, v


_LEGACY_FNO_PARTS = ("lifting", "blocks", "projection")


def _rename_legacy_fno_keys(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    *args: object,
) -> None:
    """Load-state-dict pre-hook: map the pre-:class:`FNOStack1d` key layout.

    :class:`ChiralFNO1d` once held its lift, blocks and projection directly
    (``lifting.*``, ``blocks.*``, ``projection.*``); they now sit in
    ``stack``. Checkpoints saved before the change load unchanged.
    """
    del module, args
    for key in list(state_dict):
        local = key[len(prefix) :]
        if key.startswith(prefix) and local.split(".")[0] in _LEGACY_FNO_PARTS:
            state_dict[f"{prefix}stack.{local}"] = state_dict.pop(key)


class ChiralFNO1d(nn.Module):
    """Fourier neural operator on the chain's site axis, ``-> (u, v)``.

    The input is a field over the ``N`` sites with channels
    ``(|mu| / mu_scale, pairing, left-end indicator, right-end indicator)``,
    plus the grid coordinate ``n / (N - 1)`` when ``grid_embedding`` is set
    (the reference library's default positional embedding). The chain
    length enters only as the length of this field.

    The network is the reference FNO layout, an
    :class:`~kitaev.operators.layers.FNOStack1d`: a channel-MLP lift,
    ``n_layers`` Fourier blocks with the optional local path, and a
    channel-MLP projection to the output channels, ``(u, v)``, or ``v``
    alone when ``tie_reflection`` is set.

    Open boundaries. The FFT treats the latent field as periodic, which
    would couple the chain's two ends and so the two Majorana end modes.
    The latent field is therefore zero-padded symmetrically after the lift,
    as the reference library's domain padding does, by
    ``max(ceil(padding_fraction * N), min_padding)`` sites per side, and
    cropped back before the projection. The padding is a buffer against
    wrap-around, not a boundary condition: after the first block, biases and
    skips make the padded region non-zero. The boundary information comes
    from the two end-indicator channels.

    Spectral basis. ``mode_basis="index"`` is the reference FNO, whose
    weights are indexed by FFT bin; ``"wavenumber"`` defines them on
    physical wavenumbers so that a weight means the same thing at every
    chain length (see :class:`~kitaev.operators.layers.SpectralConv1d`).
    For operators applied across chain lengths, the wavenumber basis with
    ``grid_embedding=False`` is translation-equivariant in site units away
    from the ends.

    Attributes:
        width: Latent channel width.
        n_modes: Stored spectral weights per channel pair: retained bins for
            the index basis, wavenumber nodes on ``[0, pi]`` for the
            wavenumber basis.
        mode_basis: ``"index"`` or ``"wavenumber"``.
        represent: Half of the ``mu`` axis the network represents.
        grid_embedding: Whether the grid coordinate is an input channel.
        padding_fraction: Padding per side as a fraction of ``N``.
        min_padding: Lower bound on the padding per side, in sites.
        mu_scale: Divides ``|mu|``.
        tie_reflection: Whether ``u = R v`` is imposed (one output channel).
        stack: The FNO body.
    """

    def __init__(
        self,
        *,
        width: int = 64,
        n_layers: int = 4,
        n_modes: int = 16,
        local_kernel: int | None = 3,
        grid_embedding: bool = True,
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
        padding_fraction: float = 0.25,
        min_padding: int = 8,
        mu_scale: float = 4.0,
        mode_basis: Literal["index", "wavenumber"] = "index",
        represent: Representation = "positive",
        tie_reflection: bool = False,
    ) -> None:
        """Initialise the lift, the Fourier blocks and the projection.

        Args:
            width: Latent channel width.
            n_layers: Number of Fourier blocks.
            n_modes: Stored spectral weights per block (see the class
                attributes).
            local_kernel: Kernel size of the local path, or ``None`` for the
                plain FNO block.
            grid_embedding: Append the grid coordinate as an input channel.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
            padding_fraction: Padding per side as a fraction of ``N``.
            min_padding: Minimum padding per side, in sites.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
            mode_basis: Weight basis of every spectral convolution.
            represent: ``"positive"`` or ``"negative"``; see the module
                docstring.
            tie_reflection: Predict ``v`` only and set ``u = R v`` (see the
                module docstring).
        """
        super().__init__()
        self.width = width
        self.mode_basis = mode_basis
        self.represent: Representation = represent
        self.n_modes = n_modes
        self.grid_embedding = grid_embedding
        self.padding_fraction = padding_fraction
        self.min_padding = min_padding
        self.mu_scale = mu_scale
        self.tie_reflection = tie_reflection
        self.stack = FNOStack1d(
            5 if grid_embedding else 4,
            1 if tie_reflection else 2,
            width=width,
            n_layers=n_layers,
            n_modes=n_modes,
            local_kernel=local_kernel,
            mode_basis=mode_basis,
            lifting_ratio=lifting_ratio,
            projection_ratio=projection_ratio,
            channel_mlp_expansion=channel_mlp_expansion,
        )
        self.register_load_state_dict_pre_hook(_rename_legacy_fno_keys)

    def padding(self, n_sites: int) -> int:
        """Zero padding per side for a chain of ``n_sites`` sites."""
        return max(math.ceil(self.padding_fraction * n_sites), self.min_padding)

    def input_field(
        self, mu: torch.Tensor, pairing: torch.Tensor, n_sites: int
    ) -> torch.Tensor:
        """The ``(batch_size, channels, N)`` input field."""
        channels = _scalar_channels(mu, pairing, n_sites, self.mu_scale)
        channels += _end_channels(mu, n_sites)
        if self.grid_embedding:
            channels.append(_grid_channel(mu, n_sites))
        return torch.stack(channels, dim=1)

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the singular pair for a parameter batch.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N``.

        Returns:
            ``(u, v)``, each of shape ``(batch_size, N)`` and unit norm.
        """
        mu, pairing, n_sites = split_params(params)
        out = self.stack(self.input_field(mu, pairing, n_sites), self.padding(n_sites))
        u, v = _pair_from_output(out, tie_reflection=self.tie_reflection)
        return apply_mu_fold(mu, u, v, represent=self.represent)


class TwoScaleFNO1d(nn.Module):
    """Two-coordinate FNO: a chain-scale and a site-scale branch, summed.

    The smallest singular pair of ``h`` is exactly a sum of four
    exponentials ``z^n`` at every ``N``, and the exponentials come in two
    kinds (FINDINGS Section 12, post-v2 analysis):

    - **site scale:** the Majorana end modes, and the sub-site boundary
      layers of the trivial phase, decay from each end over a fixed number
      of sites;
    - **chain scale:** the trivial-phase standing wave has the wavenumber
      ``~ pi / (N + 1)``, a fixed shape in ``x = n / (N - 1)``.

    Each kind has a coordinate in which a longer chain is no extrapolation,
    and each branch works in one of them:

    - the **chain branch** sees ``(|mu|, pairing, x)`` and uses the reference
      FNO's bin-indexed weights with padding proportional to ``N`` and no
      local path. In ``x`` a longer chain is a finer grid on the same
      domain, the refinement under which an FNO is discretisation-invariant
      (up to aliasing and the rounding of the padding to whole sites);
    - the **site branch** sees ``(|mu|, pairing, end indicators)`` and uses
      wavenumber-basis weights, a kernel-3 local path and a fixed padding in
      sites. It is translation-equivariant in site units away from the
      ends. With ``M`` wavenumber nodes each spectral kernel is concentrated
      within about ``2 (M - 1)`` sites, a locality bias rather than a
      guarantee, since stacked blocks widen the receptive field.

    No channel carries ``N``, and the branches exchange no features, so
    neither inherits the other's dependence on the chain length. Their
    output fields are summed before normalisation. Either branch can be
    switched off for ablations.

    Attributes:
        chain: The chain-scale :class:`~kitaev.operators.layers.FNOStack1d`,
            or ``None``.
        edge: The site-scale :class:`~kitaev.operators.layers.FNOStack1d`,
            or ``None``.
        chain_padding_fraction: Chain-branch padding per side, as a fraction
            of ``N``.
        edge_padding: Site-branch padding per side, in sites.
        mu_scale: Divides ``|mu|``.
        represent: Half of the ``mu`` axis the network represents.
        tie_reflection: Whether ``u = R v`` is imposed (one output channel).
    """

    def __init__(
        self,
        *,
        width: int = 48,
        n_layers: int = 4,
        chain: bool = True,
        edge: bool = True,
        chain_n_modes: int = 16,
        chain_padding_fraction: float = 0.25,
        edge_n_modes: int = 13,
        edge_local_kernel: int | None = 3,
        edge_padding: int = 24,
        lifting_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        channel_mlp_expansion: float = 0.5,
        mu_scale: float = 4.0,
        represent: Representation = "negative",
        tie_reflection: bool = True,
    ) -> None:
        """Initialise the branches.

        Args:
            width: Latent channel width of each branch.
            n_layers: Fourier blocks per branch.
            chain: Build the chain-scale branch.
            edge: Build the site-scale branch.
            chain_n_modes: Retained FFT bins of the chain branch.
            chain_padding_fraction: Chain-branch padding per side as a
                fraction of ``N``, rounded up to whole sites.
            edge_n_modes: Wavenumber nodes on ``[0, pi]`` of the site branch.
            edge_local_kernel: Kernel size of the site branch's local path,
                or ``None``.
            edge_padding: Site-branch padding per side, in sites; at least
                the kernel extent ``2 (edge_n_modes - 1)`` keeps the ends
                from coupling through the FFT's wrap-around.
            lifting_ratio: Lift hidden width as a multiple of ``width``.
            projection_ratio: Projection hidden width as a multiple of
                ``width``.
            channel_mlp_expansion: Per-block channel-MLP width as a fraction
                of ``width``.
            mu_scale: Divides ``|mu|``; ``4.0`` matches ``mu`` in ``[0, 4t]``.
            represent: ``"positive"`` or ``"negative"``; see the module
                docstring.
            tie_reflection: Predict ``v`` only and set ``u = R v``.

        Raises:
            ValueError: If both branches are switched off.
        """
        super().__init__()
        if not (chain or edge):
            raise ValueError("TwoScaleFNO1d needs at least one branch.")
        out_channels = 1 if tie_reflection else 2

        def branch(
            in_channels: int,
            n_modes: int,
            local_kernel: int | None,
            mode_basis: Literal["index", "wavenumber"],
        ) -> FNOStack1d:
            return FNOStack1d(
                in_channels,
                out_channels,
                width=width,
                n_layers=n_layers,
                n_modes=n_modes,
                local_kernel=local_kernel,
                mode_basis=mode_basis,
                lifting_ratio=lifting_ratio,
                projection_ratio=projection_ratio,
                channel_mlp_expansion=channel_mlp_expansion,
            )

        self.chain = branch(3, chain_n_modes, None, "index") if chain else None
        self.edge = (
            branch(4, edge_n_modes, edge_local_kernel, "wavenumber") if edge else None
        )
        self.chain_padding_fraction = chain_padding_fraction
        self.edge_padding = edge_padding
        self.mu_scale = mu_scale
        self.represent: Representation = represent
        self.tie_reflection = tie_reflection

    def chain_padding(self, n_sites: int) -> int:
        """Chain-branch padding per side for a chain of ``n_sites`` sites."""
        return math.ceil(self.chain_padding_fraction * n_sites)

    def branch_outputs(self, params: torch.Tensor) -> dict[str, torch.Tensor]:
        """The raw output field of each active branch, before the sum.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N``.

        Returns:
            ``{"chain": ..., "edge": ...}`` for the active branches, each of
            shape ``(batch_size, 1 or 2, N)``. The fields are those of the
            represented half of the ``mu`` axis (no reflection applied).
        """
        mu, pairing, n_sites = split_params(params)
        scalars = _scalar_channels(mu, pairing, n_sites, self.mu_scale)
        outputs = {}
        if self.chain is not None:
            field = torch.stack([*scalars, _grid_channel(mu, n_sites)], dim=1)
            outputs["chain"] = self.chain(field, self.chain_padding(n_sites))
        if self.edge is not None:
            field = torch.stack([*scalars, *_end_channels(mu, n_sites)], dim=1)
            outputs["edge"] = self.edge(field, self.edge_padding)
        return outputs

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the singular pair for a parameter batch.

        Args:
            params: A ``(batch_size, 3)`` batch ``(mu, pairing, N)`` with one
                shared ``N``.

        Returns:
            ``(u, v)``, each of shape ``(batch_size, N)`` and unit norm.
        """
        mu = params[:, 0:1]
        out = torch.stack(list(self.branch_outputs(params).values())).sum(dim=0)
        u, v = _pair_from_output(out, tie_reflection=self.tie_reflection)
        return apply_mu_fold(mu, u, v, represent=self.represent)


class OperatorToBdGAdapter(EigenpairModel):
    """Presents a chiral operator as an ``(E, psi)`` model.

    The operator counterpart of :class:`kitaev.models.ChiralToBdGAdapter`:
    ``E`` is the Rayleigh quotient ``u^T h v`` placed on the ``E >= 0``
    branch by :func:`kitaev.analytical.resolve_singular_branch`, and ``psi``
    the Nambu-basis eigenvector ``((u + v) / 2, (u - v) / 2)``, with ``h``
    rebuilt from each row's ``(mu, pairing)`` at the batch's ``N``.

    Attributes:
        model: The wrapped operator.
        hopping: Hopping ``t`` used to rebuild ``h``.
    """

    def __init__(self, model: nn.Module, *, hopping: float = 1.0) -> None:
        """Wrap ``model``.

        Args:
            model: A chiral operator returning ``(u, v)`` for a parameter
                batch.
            hopping: Hopping ``t``; must match the value trained against.
        """
        super().__init__()
        self.model = model
        self.hopping = hopping

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(E_pred, psi_pred)`` of shapes ``(B, 1)`` and ``(B, 2N)``."""
        mu, pairing, n_sites = split_params(params)
        u, v = self.model(params)
        h_batch = chiral_block_batched(mu, n_sites, self.hopping, pairing)
        u, v, _h_v, energy = resolve_singular_branch(u, v, h_batch)
        psi = torch.cat([(u + v) / 2.0, (u - v) / 2.0], dim=1)
        return energy, psi
