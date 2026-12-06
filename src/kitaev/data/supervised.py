"""A labelled ``(mu, E, psi)`` dataset from exact diagonalisation."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from kitaev.analytical import KitaevChainHamiltonian


class MuSource(Protocol):
    """Anything that draws ``mu`` values, such as ``trainkit.sampling.MuSampler``.

    See README.md, Design notes: MuSource.
    """

    def sample(self, n: int, /) -> Tensor:
        """Draw ``n`` values.

        Args:
            n: Number of values to draw.

        Returns:
            The values, shape ``(n, 1)``.
        """
        ...


class SupervisedKitaevDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """A labelled (mu, E, psi) dataset built by exact diagonalisation.

    Labels are the lowest non-negative eigenpair of each ``mu``, with the
    eigenvector's sign kept continuous in ``mu``. See README.md, Design notes:
    SupervisedKitaevDataset.

    Attributes:
        hamiltonian: The :class:`KitaevChainHamiltonian` used to
            generate ground-truth labels.
        mu: Chemical-potential values, shape ``(n_samples, 1)``, in
            original (pre-sort) order.
        energy: Lowest non-negative eigenvalues, shape
            ``(n_samples, 1)``, matching ``mu``'s order.
        psi: Gauge-fixed eigenvectors, shape ``(n_samples, 2*N)``,
            matching ``mu``'s order.
    """

    def __init__(
        self,
        sampler: MuSource,
        total_samples: int,
        hamiltonian: KitaevChainHamiltonian,
    ) -> None:
        """Sample ``mu`` and compute gauge-fixed exact labels for each value.

        Args:
            sampler: The source of the mu values to be labelled, typically a
                ``trainkit.sampling.MuSampler``.
            total_samples: Number of (mu, E, psi) triples to generate.
            hamiltonian: The Hamiltonian builder used to diagonalise
                each sampled mu.
        """
        self.sampler = sampler
        self.total_samples = total_samples
        self.hamiltonian = hamiltonian
        self.dim = self.hamiltonian.dim

        mu_flat = self.sampler.sample(self.total_samples).cpu().numpy().flatten()
        energy, psi = self._compute_gauge_fixed_labels(mu_flat)

        self.mu = torch.tensor(mu_flat[:, None], dtype=torch.float32)
        self.energy = torch.tensor(energy[:, None], dtype=torch.float32)
        self.psi = torch.tensor(psi, dtype=torch.float32)

    def _compute_gauge_fixed_labels(
        self, mu: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Diagonalise ``H(mu)`` at each ``mu``, with sign-continuity gauge fixing.

        Args:
            mu: 1D array of chemical-potential values, in arbitrary
                (unsorted) order.

        Returns:
            A tuple ``(energy, psi)`` where ``energy`` has shape
            ``(len(mu),)`` and ``psi`` has shape
            ``(len(mu), hamiltonian.dim)``, both restored to match the
            original order of ``mu``.
        """
        split_index = self.hamiltonian.n_sites

        sort_idx = np.argsort(mu)
        mu_sorted = mu[sort_idx]

        energy_sorted = np.zeros_like(mu_sorted)
        psi_sorted = np.zeros((len(mu_sorted), self.hamiltonian.dim))

        last_psi: npt.NDArray[np.float64] | None = None
        for i, mu_value in enumerate(mu_sorted):
            H = self.hamiltonian.build(mu_value)
            eigenvalues, eigenvectors = np.linalg.eigh(H)

            energy_sorted[i] = eigenvalues[split_index]
            psi = eigenvectors[:, split_index]

            if last_psi is not None and np.dot(psi, last_psi) < 0:
                psi = -psi
            last_psi = psi

            psi_sorted[i] = psi

        unsort_idx = np.argsort(sort_idx)
        return energy_sorted[unsort_idx], psi_sorted[unsort_idx]

    def __len__(self) -> int:
        """Return the number of ``(mu, E, psi)`` triples in the dataset."""
        return self.total_samples

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return the ``(mu, E, psi)`` triple at ``index``.

        Args:
            index: Index of the sample to retrieve.

        Returns:
            A tuple ``(mu, energy, psi)`` for the sample at ``index``.
        """
        return self.mu[index], self.energy[index], self.psi[index]

    def dataloader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        """Wrap this dataset in a ``DataLoader``.

        Args:
            batch_size: Batch size used by the returned ``DataLoader``.
            shuffle: Whether to shuffle samples each epoch.

        Returns:
            A ``DataLoader`` yielding ``(mu, energy, psi)`` batches.
        """
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":

    class Grid:
        """Evenly spaced ``mu`` over ``[-4, 4]``, drawn in a shuffled order."""

        def sample(self, n: int, /) -> Tensor:
            """Draw ``n`` values.

            Args:
                n: Number of values to draw.

            Returns:
                The values, shape ``(n, 1)``.
            """
            return torch.linspace(-4.0, 4.0, n)[torch.randperm(n)].unsqueeze(-1)

    torch.manual_seed(0)
    dataset = SupervisedKitaevDataset(Grid(), 64, KitaevChainHamiltonian(n_sites=8))
    mu, energy, psi = next(iter(dataset.dataloader(batch_size=64, shuffle=False)))
    order = mu.squeeze(-1).argsort()
    overlap = (psi[order][1:] * psi[order][:-1]).sum(dim=1)
    print(f"{len(dataset)} labels; smallest neighbour overlap {overlap.min():.3f}")
    assert mu.shape == (64, 1) and energy.shape == (64, 1) and psi.shape == (64, 16)
    assert bool((energy >= 0).all()) and bool((overlap > -1e-6).all())  # one sign
