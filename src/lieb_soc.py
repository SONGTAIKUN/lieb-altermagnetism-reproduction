"""Intrinsic SOC for the paper-convention Lieb lattice Hamiltonian.

Source status:
- Paper Eq. (3) defines H_k^lambda in the same sublattice basis as Eq. (2):
  Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T.
- Paper Eq. (3) has only the B-C upper-triangle element nonzero:
  i lambda (1 - exp(2 i kx)) (exp(-2 i ky) - 1).
- The lower triangle is filled by Hermitian conjugation.
- In the spinful block basis, spin-up uses H_k^0 + H_k^lambda and
  spin-down uses H_k^0 - H_k^lambda.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lieb_spinless import h0_k


Array = np.ndarray


@dataclass(frozen=True)
class NnnSocTerm:
    """One B-C next-nearest-neighbor SOC term in paper Bloch convention."""

    row_sublattice: str
    col_sublattice: str
    phase: str
    displacement: tuple[int, int]
    nu: int


def nnn_soc_terms() -> list[NnnSocTerm]:
    """Return the B-C NNN SOC terms encoded by paper Eq. (3).

    The displacement is the Bravais displacement multiplying the Bloch phase
    exp(i k . R) in the paper convention, where R components are in units that
    produce exp(+-2 i kx) and exp(+-2 i ky). Hermiticity gives the reverse C-B
    terms with opposite direction factor.
    """

    return [
        NnnSocTerm("B", "C", "1", (0, 0), -1),
        NnnSocTerm("B", "C", "exp(-2 i ky)", (0, -2), +1),
        NnnSocTerm("B", "C", "exp(2 i kx)", (2, 0), +1),
        NnnSocTerm("B", "C", "exp(2 i kx - 2 i ky)", (2, -2), -1),
    ]


def h_soc_sublattice_k(kx: float, ky: float, lam: float = 0.4) -> Array:
    """Return paper Eq. (3), H_k^lambda, in the sublattice basis (A, B, C)."""

    bc = 1.0j * lam * (1.0 - np.exp(2.0j * kx)) * (
        np.exp(-2.0j * ky) - 1.0
    )
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, bc],
            [0.0, np.conj(bc), 0.0],
        ],
        dtype=complex,
    )


def h_spinful_soc_k(
    kx: float,
    ky: float,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return spinful H_k with intrinsic SOC and no exchange or chemical potential."""

    h0 = h0_k(kx, ky, t=t)
    h_lambda = h_soc_sublattice_k(kx, ky, lam=lam)
    h_spin = np.zeros((6, 6), dtype=complex)
    h_spin[:3, :3] = h0 + h_lambda
    h_spin[3:, 3:] = h0 - h_lambda
    return h_spin


def analytic_soc_eigenvalues(
    kx: float,
    ky: float,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return sorted analytic SOC eigenvalues from paper Eq. (6), doubled by spin."""

    scale = 2.0 * np.sqrt(
        t**2 * (np.cos(kx) ** 2 + np.cos(ky) ** 2)
        + 4.0 * lam**2 * np.sin(kx) ** 2 * np.sin(ky) ** 2
    )
    return np.repeat(np.array([-scale, 0.0, scale], dtype=float), 2)


def h_strip_y_spin_block(
    kx: float,
    width: int,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return one spin block for a strip periodic in x and open in y.

    Basis for each spin block:
    (A_0, B_0, C_0, A_1, B_1, C_1, ..., A_{W-1}, B_{W-1}, C_{W-1}).
    The layer index is the open y direction. spin_sign is +1 for spin-up and
    -1 for spin-down, matching the paper's H_k^0 +/- H_k^lambda.
    """

    if spin_sign not in (-1, 1):
        raise ValueError("spin_sign must be +1 for up or -1 for down.")
    if width < 2:
        raise ValueError("width must be at least 2.")

    dim = 3 * width
    h = np.zeros((dim, dim), dtype=complex)

    def idx(layer: int, sublattice: int) -> int:
        return 3 * layer + sublattice

    def add_upper(row_sub: int, col_sub: int, col_minus_row: int, amp: complex) -> None:
        for row_layer in range(width):
            col_layer = row_layer + col_minus_row
            if 0 <= col_layer < width:
                row = idx(row_layer, row_sub)
                col = idx(col_layer, col_sub)
                h[row, col] += amp
                h[col, row] += np.conj(amp)

    ab = -t * (1.0 + np.exp(-2.0j * kx))
    add_upper(0, 1, 0, ab)
    add_upper(0, 2, 0, -t)
    add_upper(0, 2, -1, -t)

    bc_same_layer = spin_sign * 1.0j * lam * (-1.0 + np.exp(2.0j * kx))
    bc_lower_layer = spin_sign * 1.0j * lam * (1.0 - np.exp(2.0j * kx))
    add_upper(1, 2, 0, bc_same_layer)
    add_upper(1, 2, -1, bc_lower_layer)

    return h


def h_strip_y_spinful(
    kx: float,
    width: int,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return a spinful y-open strip Hamiltonian with intrinsic SOC."""

    h_up = h_strip_y_spin_block(kx, width, spin_sign=+1, t=t, lam=lam)
    h_down = h_strip_y_spin_block(kx, width, spin_sign=-1, t=t, lam=lam)
    dim = h_up.shape[0]
    h = np.zeros((2 * dim, 2 * dim), dtype=complex)
    h[:dim, :dim] = h_up
    h[dim:, dim:] = h_down
    return h


def strip_edge_weights(eigenvectors: Array, width: int, edge_layers: int = 2) -> Array:
    """Return edge probability weights for spinful strip eigenvectors."""

    if not 1 <= edge_layers <= width:
        raise ValueError("edge_layers must be between 1 and width.")
    layer_indices: list[int] = []
    for layer in range(edge_layers):
        layer_indices.extend([3 * layer + sub for sub in range(3)])
    for layer in range(width - edge_layers, width):
        layer_indices.extend([3 * layer + sub for sub in range(3)])

    one_spin_dim = 3 * width
    all_indices = layer_indices + [one_spin_dim + idx for idx in layer_indices]
    return np.sum(np.abs(eigenvectors[all_indices, :]) ** 2, axis=0)
