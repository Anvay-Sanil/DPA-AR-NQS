"""
src/lattice_utils.py — J1-J2 Custom PBC Geometry Logic
========================================================
Utility functions for constructing the frustrated Heisenberg Hamiltonian
on a 2D square lattice with periodic boundary conditions (PBC).

Separates the lattice geometry and Hamiltonian construction from the
training orchestrator for reuse across validation scripts, diagnostics,
and adiabatic ramp experiments.
"""
from __future__ import annotations

import numpy as np
import netket as nk


def square_lattice_nnn_edges(L: int) -> list[list[int]]:
    """Compute next-nearest-neighbor (diagonal) edges on an L×L square lattice.

    Each site (x, y) connects to:
        - (x+1, y+1) mod L  [+1,+1 diagonal]
        - (x-1, y+1) mod L  [-1,+1 diagonal]

    Uses row-major flattening: site (x, y) → index y*L + x.

    Args:
        L: Linear lattice dimension.

    Returns:
        List of [i, j] edge pairs.
    """
    edges = []
    for y in range(L):
        for x in range(L):
            site = y * L + x
            # (+1, +1) diagonal with PBC
            edges.append([site, ((y + 1) % L) * L + (x + 1) % L])
            # (-1, +1) diagonal with PBC
            edges.append([site, ((y + 1) % L) * L + (x - 1 + L) % L])
    return edges


def build_j1j2_hamiltonian(
    L: int,
    J1: float = 1.0,
    J2: float = 0.5,
) -> tuple:
    """Construct H = J1 Σ_{⟨ij⟩} S·S + J2 Σ_{⟨⟨ij⟩⟩} S·S on L×L square lattice.

    The J1-J2 model on the square lattice interpolates between:
        - J2=0:   unfrustrated Néel antiferromagnet (Marshall-positive)
        - J2=0.5: maximally frustrated regime (non-trivial sign structure)
        - J2>0.6: collinear striped phase

    At J2/J1 = 0.5, competing NN and NNN interactions destroy conventional
    magnetic order. The ground state may be a quantum spin liquid, a
    valence-bond solid, or a state with emergent conformal symmetry —
    the exact nature is still debated and is precisely what the DPA-AR-NQS
    is designed to resolve.

    Args:
        L:  Linear dimension of the L×L square lattice.
        J1: Nearest-neighbor exchange coupling (default: 1.0).
        J2: Next-nearest-neighbor exchange coupling (default: 0.5).

    Returns:
        Tuple of (H, hilbert, lattice):
            H:       NetKet LocalOperator for the full Hamiltonian.
            hilbert: NetKet Spin-1/2 Hilbert space.
            lattice: NetKet Square graph with PBC.
    """
    lattice = nk.graph.Square(L, pbc=True)
    hilbert = nk.hilbert.Spin(s=0.5, N=lattice.n_nodes)

    # J1: nearest-neighbor bonds
    H = nk.operator.Heisenberg(hilbert, graph=lattice, J=J1)

    # J2: next-nearest-neighbor (diagonal) bonds
    if abs(J2) > 1e-12:
        nnn_edges = square_lattice_nnn_edges(L)
        nnn_graph = nk.graph.Graph(edges=nnn_edges)
        H += nk.operator.Heisenberg(hilbert, graph=nnn_graph, J=J2)

    return H, hilbert, lattice


def lattice_site_to_coords(site: int, L: int) -> tuple[int, int]:
    """Convert a flat site index to (x, y) lattice coordinates.

    Uses row-major convention: site = y * L + x.
    """
    y, x = divmod(site, L)
    return x, y


def coords_to_lattice_site(x: int, y: int, L: int) -> int:
    """Convert (x, y) lattice coordinates to a flat site index."""
    return (y % L) * L + (x % L)


def manhattan_distance_pbc(i: int, j: int, L: int) -> int:
    """Compute the Manhattan distance between two sites under PBC."""
    x1, y1 = lattice_site_to_coords(i, L)
    x2, y2 = lattice_site_to_coords(j, L)
    dx = min(abs(x1 - x2), L - abs(x1 - x2))
    dy = min(abs(y1 - y2), L - abs(y1 - y2))
    return dx + dy


def chord_distance(r: int, L: int) -> float:
    """Conformal chord distance on a periodic lattice.

    d_chord(r) = (L / π) · sin(π r / L)

    This corrects for the compactification of the spatial direction
    on a cylinder, which is the relevant geometry for PBC CFT.
    """
    return (L / np.pi) * np.sin(np.pi * r / L)
