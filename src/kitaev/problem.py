"""The Kitaev chain a model is trained and scored on."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kitaev.analytical import KitaevChainHamiltonian, exact_spectrum

#: The ``mu`` grid, in units of ``t``, that probes and the standard figures
#: evaluate on: 240 points on ``[-4, 4]``.
MU_GRID = np.linspace(-4.0, 4.0, 240)


@dataclass(frozen=True)
class Problem:
    """One open Kitaev chain: its length and couplings.

    The defaults are the study's chain.

    Attributes:
        n_sites: Number of lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, in the units of ``hopping``.
    """

    n_sites: int = 20
    hopping: float = 1.0
    pairing: float = 0.5

    def __post_init__(self) -> None:
        """Check the chain is long enough to have a bond.

        Raises:
            ValueError: If ``n_sites`` is below two.
        """
        if self.n_sites < 2:
            raise ValueError(f"n_sites must be at least 2, got {self.n_sites}.")

    @property
    def transition(self) -> float:
        """The topological transition, ``|mu| = 2 |t|``."""
        return self.hamiltonian().transition

    def hamiltonian(self) -> KitaevChainHamiltonian:
        """Return the exact BdG Hamiltonian builder for this chain.

        Returns:
            A :class:`~kitaev.analytical.KitaevChainHamiltonian` with this
            chain's ``n_sites``, ``hopping`` and ``pairing``.
        """
        return KitaevChainHamiltonian(self.n_sites, self.hopping, self.pairing)


if __name__ == "__main__":
    problem = Problem()
    hamiltonian = problem.hamiltonian()
    print(f"{problem}, transition at |mu| = {problem.transition}")
    lowest = np.abs(exact_spectrum(hamiltonian, [0.5, 3.0])).min(axis=1)
    for mu, energy in zip((0.5, 3.0), lowest, strict=True):
        print(f"  mu = {mu}: lowest |E| = {energy:.1e}")
    assert hamiltonian.dim == 40
    # A Majorana pair near zero energy inside the transition, a gap outside it.
    assert lowest[0] < 1e-3
    assert lowest[1] > 0.5
