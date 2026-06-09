"""Spinless nearest-neighbor Lieb lattice model.

Source status:
- Directly from notes/model_equations.md: H_t is nearest-neighbor hopping on
  the Lieb lattice.
- Directly from user-provided Milestone 1 prompt: the Bloch Hamiltonian matrix
  used as the first target.
- Implemented in the paper convention from Eq. (2): upper-triangle elements
  -t(1 + exp(-2 i kx)) and -t(1 + exp(-2 i ky)), with the lower triangle
  filled by Hermitian conjugation.
- Paper basis: Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    from scipy.linalg import eigvalsh as _eigvalsh

    _EIGEN_SOLVER = "scipy.linalg.eigvalsh"
except ModuleNotFoundError:
    from numpy.linalg import eigvalsh as _eigvalsh

    _EIGEN_SOLVER = "numpy.linalg.eigvalsh (SciPy unavailable)"


Array = np.ndarray


@dataclass(frozen=True)
class HighSymmetryPath:
    """Sampled high-symmetry path for band-structure plots."""

    kpoints: Array
    distances: Array
    tick_positions: Array
    tick_labels: list[str]


def basis_convention() -> str:
    """Return the spinless basis convention used by this module."""

    return "spinless sublattice basis: (A, B, C)"


def eigen_solver_name() -> str:
    """Return the eigenvalue solver used by numeric_eigenvalues."""

    return _EIGEN_SOLVER


def h0_k(kx: float, ky: float, t: float = 1.0) -> Array:
    """Return the 3x3 spinless nearest-neighbor Lieb Hamiltonian H0(k).

    Matrix structure in basis (A, B, C):
        H_AB = -t (1 + exp(-2 i kx)).
        H_AC = -t (1 + exp(-2 i ky)).
        The lower triangle is filled by Hermitian conjugation.
        B and C do not couple directly in this Milestone 1 model.
    """

    ab = -t * (1.0 + np.exp(-2.0j * kx))
    ac = -t * (1.0 + np.exp(-2.0j * ky))
    return np.array(
        [
            [0.0, ab, ac],
            [np.conj(ab), 0.0, 0.0],
            [np.conj(ac), 0.0, 0.0],
        ],
        dtype=complex,
    )


def analytic_eigenvalues(kx: float, ky: float, t: float = 1.0) -> Array:
    """Return sorted analytic eigenvalues for H0(k)."""

    scale = 2.0 * abs(t) * np.sqrt(np.cos(kx) ** 2 + np.cos(ky) ** 2)
    return np.array([-scale, 0.0, scale], dtype=float)


def numeric_eigenvalues(kx: float, ky: float, t: float = 1.0) -> Array:
    """Return sorted numerical eigenvalues for H0(k)."""

    return _eigvalsh(h0_k(kx, ky, t=t))


def assert_hermitian(matrix: Array, atol: float = 1e-12) -> None:
    """Raise ValueError if a matrix is not Hermitian within tolerance."""

    if not np.allclose(matrix, matrix.conj().T, atol=atol):
        raise ValueError("Hamiltonian is not Hermitian.")


def make_high_symmetry_path(
    points: Sequence[tuple[str, tuple[float, float]]],
    samples_per_segment: int,
) -> HighSymmetryPath:
    """Sample a piecewise-linear high-symmetry path in momentum space."""

    if len(points) < 2:
        raise ValueError("At least two high-symmetry points are required.")
    if samples_per_segment < 2:
        raise ValueError("samples_per_segment must be at least 2.")

    sampled: list[Array] = []
    distances: list[float] = []
    tick_positions = [0.0]
    tick_labels = [points[0][0]]
    total_distance = 0.0

    for segment_index, ((_, start), (label, end)) in enumerate(
        zip(points[:-1], points[1:])
    ):
        start_vec = np.array(start, dtype=float)
        end_vec = np.array(end, dtype=float)
        segment = end_vec - start_vec
        segment_length = float(np.linalg.norm(segment))

        fractions = np.linspace(0.0, 1.0, samples_per_segment, endpoint=True)
        if segment_index > 0:
            fractions = fractions[1:]

        for fraction in fractions:
            sampled.append(start_vec + fraction * segment)
            distances.append(total_distance + fraction * segment_length)

        total_distance += segment_length
        tick_positions.append(total_distance)
        tick_labels.append(label)

    return HighSymmetryPath(
        kpoints=np.vstack(sampled),
        distances=np.array(distances, dtype=float),
        tick_positions=np.array(tick_positions, dtype=float),
        tick_labels=tick_labels,
    )
