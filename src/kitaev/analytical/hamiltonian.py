"""The BdG Hamiltonian of the open Kitaev chain, in NumPy and batched Torch."""

from __future__ import annotations

import numpy as np
import torch


class KitaevChainHamiltonian:
    """Build the Bogoliubov-de Gennes (BdG) Hamiltonian of an open Kitaev chain.

    See README.md, Design notes: The Kitaev chain.

    Attributes:
        n_sites: Number of physical lattice sites in the chain.
        hopping: Nearest-neighbour hopping amplitude.
        pairing: P-wave pairing amplitude.
        dim: Dimension of the BdG matrix, equal to ``2 * n_sites``.
    """

    def __init__(
        self,
        n_sites: int = 20,
        hopping: float = 1.0,
        pairing: float = 0.5,
    ) -> None:
        """Initialise the Kitaev-chain Hamiltonian.

        Args:
            n_sites: Number of physical lattice sites in the chain. The
                resulting BdG Hamiltonian has dimension ``2 * n_sites``.
            hopping: Nearest-neighbour hopping amplitude, t.
            pairing: P-wave pairing amplitude, delta.
        """
        self.n_sites = n_sites
        self.hopping = hopping
        self.pairing = pairing
        self.dim = 2 * n_sites

    def build(self, mu: float) -> np.ndarray:
        """Assemble the ``2N x 2N`` BdG Hamiltonian at chemical potential ``mu``.

        See README.md, Design notes: Assembling H(mu).

        Args:
            mu: Chemical potential at which to evaluate the Hamiltonian.

        Returns:
            A real symmetric NumPy array of shape
            ``(2 * n_sites, 2 * n_sites)`` representing the BdG Hamiltonian
            at the specified chemical potential.
        """
        n_sites = self.n_sites
        hopping = self.hopping
        pairing = self.pairing

        hamiltonian = np.zeros(
            (self.dim, self.dim),
            dtype=float,
        )

        # On-site chemical potential: opposite signs in the particle
        # and hole sectors due to particle-hole symmetry.
        for site in range(n_sites):
            hamiltonian[site, site] = -mu
            hamiltonian[n_sites + site, n_sites + site] = mu

        # Nearest-neighbour hopping and p-wave pairing.
        for site in range(n_sites - 1):
            next_site = site + 1

            # Ordinary hopping:
            # particle sector (-t), hole-sector mirror (+t).
            hamiltonian[site, next_site] = -hopping
            hamiltonian[next_site, site] = -hopping

            hamiltonian[
                n_sites + site,
                n_sites + next_site,
            ] = hopping
            hamiltonian[
                n_sites + next_site,
                n_sites + site,
            ] = hopping

            # P-wave pairing:
            # couples a particle on one site to a hole on the neighbouring
            # site, with the antisymmetric sign pattern required by
            # fermionic statistics.
            hamiltonian[site, n_sites + next_site] = pairing
            hamiltonian[n_sites + next_site, site] = pairing

            hamiltonian[next_site, n_sites + site] = -pairing
            hamiltonian[n_sites + site, next_site] = -pairing

        return hamiltonian

    def __call__(self, mu: float) -> np.ndarray:
        """Build the Hamiltonian at ``mu``; shorthand for :meth:`build`.

        Args:
            mu: Chemical potential at which to evaluate the Hamiltonian.

        Returns:
            The BdG Hamiltonian evaluated at ``mu``.
        """
        return self.build(mu)


def bdg_block_batched(
    mu: torch.Tensor,
    n_sites: int,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> torch.Tensor:
    """Assemble the ``2N x 2N`` BdG Hamiltonian ``H(mu)`` for a batch of ``mu``.

    The batched Torch counterpart of :meth:`KitaevChainHamiltonian.build`,
    equal to it to machine precision. See README.md, Design notes: The
    batched builders.

    Args:
        mu: Chemical-potential values, shape ``(batch_size, 1)`` or
            ``(batch_size,)``.
        n_sites: Number of physical lattice sites, ``N``. The returned
            matrix is ``2N x 2N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.

    Returns:
        A tensor of shape ``(batch_size, 2 * n_sites, 2 * n_sites)``, on the
        same device and dtype as ``mu``.
    """
    mu = mu.reshape(-1)
    dim = 2 * n_sites
    device = mu.device
    block = mu.new_zeros(mu.shape[0], dim, dim)

    site = torch.arange(n_sites - 1, device=device)
    # Ordinary hopping: particle sector (-t), hole-sector mirror (+t).
    block[:, site, site + 1] = -hopping
    block[:, site + 1, site] = -hopping
    block[:, n_sites + site, n_sites + site + 1] = hopping
    block[:, n_sites + site + 1, n_sites + site] = hopping
    # P-wave pairing: antisymmetric across the two orientations of each bond.
    block[:, site, n_sites + site + 1] = pairing
    block[:, n_sites + site + 1, site] = pairing
    block[:, site + 1, n_sites + site] = -pairing
    block[:, n_sites + site, site + 1] = -pairing

    # On-site chemical potential.
    diag = torch.arange(n_sites, device=device)
    block[:, diag, diag] = -mu.unsqueeze(-1)
    block[:, n_sites + diag, n_sites + diag] = mu.unsqueeze(-1)

    return block


def bdg_operator_split(
    n_sites: int,
    hopping: float,
    pairing: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the constant operators ``(H_base, H_mu_diag, Xi)`` used in training.

    ``H(mu) = H_base + mu * H_mu_diag``, and ``Xi`` swaps the particle and
    hole blocks. Built on the CPU. See README.md, Design notes: The batched
    builders.

    Args:
        n_sites: Number of physical lattice sites, N.
        hopping: Hopping amplitude, t.
        pairing: Pairing amplitude, delta.
        dtype: Build in this dtype directly. Casting a float32 build up
            to float64 afterwards would keep float32 rounding of ``hopping``
            and ``pairing``.

    Returns:
        Tuple of ``(H_base, H_mu_diag, Xi)``, each of shape
        ``(2*n_sites, 2*n_sites)``.
    """
    dim = 2 * n_sites
    H_base = torch.zeros((dim, dim), dtype=dtype)
    for i in range(n_sites - 1):
        H_base[i, i + 1] = H_base[i + 1, i] = -hopping
        H_base[n_sites + i, n_sites + i + 1] = H_base[n_sites + i + 1, n_sites + i] = (
            hopping
        )
        H_base[i, n_sites + i + 1] = pairing
        H_base[n_sites + i + 1, i] = pairing
        H_base[i + 1, n_sites + i] = -pairing
        H_base[n_sites + i, i + 1] = -pairing

    mu_diag = torch.zeros(dim, dtype=dtype)
    mu_diag[:n_sites] = -1.0
    mu_diag[n_sites:] = 1.0
    H_mu_diag = torch.diag(mu_diag)

    Xi = torch.zeros((dim, dim), dtype=dtype)
    Xi[:n_sites, n_sites:] = torch.eye(n_sites, dtype=dtype)
    Xi[n_sites:, :n_sites] = torch.eye(n_sites, dtype=dtype)

    return H_base, H_mu_diag, Xi


def edge_sites(n_sites: int, n_edge_sites: int) -> np.ndarray:
    """Return the indices of the outermost ``n_edge_sites`` sites at each end.

    Args:
        n_sites: Number of physical lattice sites, ``N``.
        n_edge_sites: Sites counted at each end of the chain.

    Returns:
        The site indices, shape ``(2 * n_edge_sites,)``, left end first.
    """
    return np.concatenate(
        [np.arange(n_edge_sites), np.arange(n_sites - n_edge_sites, n_sites)]
    )


def edge_weight(psi: np.ndarray, n_edge_sites: int = 2) -> np.ndarray:
    """Return the probability on the chain's end sites, particle plus hole sector.

    Args:
        psi: Nambu-basis vectors laid out ``[particle | hole]``, shape
            ``(..., 2N)``.
        n_edge_sites: Sites counted at each end of the chain.

    Returns:
        The edge weight, shape ``psi.shape[:-1]``.
    """
    n_sites = psi.shape[-1] // 2
    sites = edge_sites(n_sites, n_edge_sites)
    density = psi**2
    particle = density[..., :n_sites][..., sites].sum(axis=-1)
    hole = density[..., n_sites:][..., sites].sum(axis=-1)
    weight: np.ndarray = particle + hole
    return weight


if __name__ == "__main__":
    hamiltonian = KitaevChainHamiltonian(n_sites=6)
    h = hamiltonian(0.5)
    energies = np.linalg.eigvalsh(h)
    mu = torch.tensor([[0.5], [3.0]], dtype=torch.float64)
    batched = bdg_block_batched(mu, n_sites=6)
    h_base, h_mu_diag, _ = bdg_operator_split(6, 1.0, 0.5, dtype=torch.float64)
    print(f"H(0.5) has shape {h.shape}; smallest |E| = {np.abs(energies).min():.3e}")
    assert np.allclose(h, h.T)
    assert np.allclose(np.sort(energies), np.sort(-energies))  # the +-E pairing
    assert np.allclose(batched[0].numpy(), h)
    assert torch.allclose(h_base + 3.0 * h_mu_diag, batched[1])
