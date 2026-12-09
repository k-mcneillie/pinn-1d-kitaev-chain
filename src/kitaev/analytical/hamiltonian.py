"""The BdG Hamiltonian of the open Kitaev chain, in NumPy and batched Torch."""

from __future__ import annotations

import numpy as np
import torch


class KitaevChainHamiltonian:
    """Build the Bogoliubov-de Gennes (BdG) Hamiltonian of an open Kitaev chain.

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

    @property
    def transition(self) -> float:
        """The topological transition, ``|mu| = 2 |t|``."""
        return 2.0 * abs(self.hopping)

    def build(self, mu: float) -> np.ndarray:
        """Assemble the ``2N x 2N`` BdG Hamiltonian at chemical potential ``mu``.

        Equal, bit for bit, to row zero of :func:`bdg_block_batched` in
        float64.

        Args:
            mu: Chemical potential at which to evaluate the Hamiltonian.

        Returns:
            A real symmetric NumPy array of shape
            ``(2 * n_sites, 2 * n_sites)`` representing the BdG Hamiltonian
            at the specified chemical potential.
        """
        mu_batch = torch.tensor([mu], dtype=torch.float64, device="cpu")
        block = bdg_block_batched(
            mu_batch, self.n_sites, float(self.hopping), float(self.pairing)
        )
        return block[0].numpy()


def bdg_block_batched(
    mu: torch.Tensor,
    n_sites: int,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> torch.Tensor:
    """Assemble the ``2N x 2N`` BdG Hamiltonian ``H(mu)`` for a batch of ``mu``.

    The single definition of the matrix: :meth:`KitaevChainHamiltonian.build`
    is its float64 row zero.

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

    site = torch.arange(max(n_sites - 1, 0), device=device)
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
    h = hamiltonian.build(0.5)
    energies = np.linalg.eigvalsh(h)
    mu = torch.tensor([[0.5], [3.0]], dtype=torch.float64)
    batched = bdg_block_batched(mu, n_sites=6)
    print(f"H(0.5) has shape {h.shape}; smallest |E| = {np.abs(energies).min():.3e}")
    assert np.allclose(h, h.T)
    assert np.allclose(np.sort(energies), np.sort(-energies))  # the +-E pairing
    assert np.array_equal(batched[0].numpy(), h)
