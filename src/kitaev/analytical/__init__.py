"""The exact physics of the open Kitaev chain. See README.md."""

from .chiral import (
    chiral_block,
    chiral_block_batched,
    chiral_block_det_sign,
    chiral_block_matvec,
)
from .hamiltonian import (
    KitaevChainHamiltonian,
    bdg_block_batched,
    bdg_operator_split,
    edge_sites,
    edge_weight,
)
from .majorana import (
    fill_skew,
    majorana_basis_change,
    majorana_decay_rate,
    reconstruct_bdg_eigenvector,
    reconstruct_bdg_eigenvectors,
    resolve_singular_branch,
    resolve_svd_sign,
)
from .reference import ExactReference, exact_reference

__all__ = [
    "ExactReference",
    "KitaevChainHamiltonian",
    "bdg_block_batched",
    "bdg_operator_split",
    "chiral_block",
    "chiral_block_batched",
    "chiral_block_det_sign",
    "chiral_block_matvec",
    "edge_sites",
    "edge_weight",
    "exact_reference",
    "fill_skew",
    "majorana_basis_change",
    "majorana_decay_rate",
    "reconstruct_bdg_eigenvector",
    "reconstruct_bdg_eigenvectors",
    "resolve_singular_branch",
    "resolve_svd_sign",
]
