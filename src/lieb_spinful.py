"""Spinful extension of the paper-convention nearest-neighbor Lieb model.

Source status:
- Paper Eq. (2) defines the sublattice Hamiltonian H_k^0 in the basis
  Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T.
- Milestone 2 uses the full spin basis
  (A_up, B_up, C_up, A_down, B_down, C_down).
- No SOC, onsite exchange, or chemical potential is included here.
"""

from __future__ import annotations

import numpy as np

from lieb_spinless import analytic_eigenvalues, h0_k


Array = np.ndarray


def spinful_basis_convention() -> str:
    """Return the spinful basis convention used by this module."""

    return "spinful basis: (A_up, B_up, C_up, A_down, B_down, C_down)"


def h_spinful_k(kx: float, ky: float, t: float = 1.0) -> Array:
    """Return the 6x6 spinful nearest-neighbor Hamiltonian without SOC or AM.

    In the paper spin-resolved notation, H_k^0 acts on each
    Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T separately.
    With the full basis (A_up, B_up, C_up, A_down, B_down, C_down), the
    Hamiltonian is therefore diag(H_k^0, H_k^0).
    """

    h0 = h0_k(kx, ky, t=t)
    h_spin = np.zeros((6, 6), dtype=complex)
    h_spin[:3, :3] = h0
    h_spin[3:, 3:] = h0
    return h_spin


def analytic_spinful_eigenvalues(kx: float, ky: float, t: float = 1.0) -> Array:
    """Return sorted analytic spinful eigenvalues without SOC or AM."""

    return np.repeat(analytic_eigenvalues(kx, ky, t=t), 2)
