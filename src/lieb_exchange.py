r"""Z-direction altermagnetic exchange in the paper-convention Lieb model.

Source status:
- Paper Eq. (1) defines the onsite exchange term
  J sum_i c_i^\dagger (S_i . sigma) c_i.
- For the Fig. 2(c) altermagnetic configuration and z-direction moments,
  the paper states H_J = diag(0, -m, m), with m = J S, in the sublattice
  basis Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T.
- The paper momentum-space Hamiltonian is H_k = H_k^0 +/- H_k^lambda +/- H_J,
  where the plus/minus signs are for spin-up/spin-down.
"""

from __future__ import annotations

import numpy as np

from lieb_soc import h_soc_sublattice_k, h_strip_y_spin_block
from lieb_spinless import h0_k


Array = np.ndarray


def exchange_basis_convention() -> str:
    """Return the exchange basis convention used by this module."""

    return "paper AM exchange in sublattice basis (A, B, C): H_J = diag(0, -m, m)"


def h_exchange_sublattice(m: float = 0.4) -> Array:
    """Return the paper Fig. 2(c) z-direction AM exchange matrix H_J.

    The parameter m is the product J S used in the paper text.
    """

    return np.diag([0.0, -m, m]).astype(complex)


def h_spin_block_am_k(
    kx: float,
    ky: float,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.0,
    m: float = 0.4,
    mu: float = 0.0,
) -> Array:
    """Return one spin block with H0, intrinsic SOC, z-AM exchange, and mu.

    spin_sign is +1 for spin-up and -1 for spin-down, matching the paper
    statement H_k = H_k^0 +/- H_k^lambda +/- H_J.
    """

    if spin_sign not in (-1, 1):
        raise ValueError("spin_sign must be +1 for up or -1 for down.")

    h = (
        h0_k(kx, ky, t=t)
        + spin_sign * h_soc_sublattice_k(kx, ky, lam=lam)
        + spin_sign * h_exchange_sublattice(m=m)
    )
    if mu != 0.0:
        h = h - mu * np.eye(3, dtype=complex)
    return h


def h_spinful_am_k(
    kx: float,
    ky: float,
    t: float = 1.0,
    lam: float = 0.0,
    m: float = 0.4,
    mu: float = 0.0,
) -> Array:
    """Return the full spinful Hamiltonian in basis (A_up, B_up, C_up, A_down, B_down, C_down)."""

    h_up = h_spin_block_am_k(
        kx, ky, spin_sign=+1, t=t, lam=lam, m=m, mu=mu
    )
    h_down = h_spin_block_am_k(
        kx, ky, spin_sign=-1, t=t, lam=lam, m=m, mu=mu
    )
    h = np.zeros((6, 6), dtype=complex)
    h[:3, :3] = h_up
    h[3:, 3:] = h_down
    return h


def paper_eq4_polynomial(
    energy: float,
    kx: float,
    ky: float,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.0,
    m: float = 0.4,
    mu: float = 0.0,
) -> float:
    """Evaluate the paper Eq. (4) cubic polynomial for one eigenvalue.

    Eq. (4) is written for H_k without chemical-potential shift. If mu is
    included in the Hamiltonian as -mu I, the unshifted eigenvalue is
    x = energy + mu.
    """

    if spin_sign not in (-1, 1):
        raise ValueError("spin_sign must be +1 for up or -1 for down.")

    x = energy + mu
    cos_kx_sq = np.cos(kx) ** 2
    cos_ky_sq = np.cos(ky) ** 2
    c_plus = cos_kx_sq + cos_ky_sq
    c_minus = cos_kx_sq - cos_ky_sq
    c1 = np.sin(kx) * np.sin(ky)
    return float(
        x**3
        - (16.0 * lam**2 * c1**2 + 4.0 * t**2 * c_plus + m**2) * x
        + spin_sign * 4.0 * m * t**2 * c_minus
    )


def h_strip_y_spin_block_am(
    kx: float,
    width: int,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.4,
    m: float = 0.4,
    mu: float = 0.0,
) -> Array:
    """Return one spin block for a y-open strip with z-AM exchange."""

    h = h_strip_y_spin_block(
        kx=kx, width=width, spin_sign=spin_sign, t=t, lam=lam
    )

    onsite = spin_sign * np.array([0.0, -m, m], dtype=complex) - mu
    for layer in range(width):
        start = 3 * layer
        h[start : start + 3, start : start + 3] += np.diag(onsite)

    return h


def h_strip_y_spinful_am(
    kx: float,
    width: int,
    t: float = 1.0,
    lam: float = 0.4,
    m: float = 0.4,
    mu: float = 0.0,
) -> Array:
    """Return the full spinful y-open strip Hamiltonian with z-AM exchange."""

    h_up = h_strip_y_spin_block_am(
        kx, width=width, spin_sign=+1, t=t, lam=lam, m=m, mu=mu
    )
    h_down = h_strip_y_spin_block_am(
        kx, width=width, spin_sign=-1, t=t, lam=lam, m=m, mu=mu
    )
    dim = h_up.shape[0]
    h = np.zeros((2 * dim, 2 * dim), dtype=complex)
    h[:dim, :dim] = h_up
    h[dim:, dim:] = h_down
    return h


def h_strip_y_spinful_x_am(
    kx: float,
    width: int,
    t: float = 1.0,
    lam: float = 0.4,
    m: float = 0.4,
    mu: float = 0.0,
) -> Array:
    """Return the y-open strip Hamiltonian for x-direction AM.

    The paper writes the in-plane strip Hamiltonian as
    [[H_up^{t lambda}(kx), H_Jx], [H_Jx, H_down^{t lambda}(kx)]],
    where H_Jx = diag(0, JS, -JS, ...) couples opposite spin subsystems.
    This function implements the x-direction case used for Fig. 3(d).
    """

    if width < 2:
        raise ValueError("width must be at least 2.")

    h_up = h_strip_y_spin_block(kx, width=width, spin_sign=+1, t=t, lam=lam)
    h_down = h_strip_y_spin_block(kx, width=width, spin_sign=-1, t=t, lam=lam)
    if mu != 0.0:
        identity = np.eye(h_up.shape[0], dtype=complex)
        h_up = h_up - mu * identity
        h_down = h_down - mu * identity

    dim = h_up.shape[0]
    h_jx = np.zeros((dim, dim), dtype=complex)
    onsite = np.array([0.0, m, -m], dtype=complex)
    for layer in range(width):
        start = 3 * layer
        h_jx[start : start + 3, start : start + 3] = np.diag(onsite)

    h = np.zeros((2 * dim, 2 * dim), dtype=complex)
    h[:dim, :dim] = h_up
    h[dim:, dim:] = h_down
    h[:dim, dim:] = h_jx
    h[dim:, :dim] = h_jx
    return h
