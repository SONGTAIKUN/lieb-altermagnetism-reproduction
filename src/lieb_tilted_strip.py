"""Forty-five-degree tilted strip Hamiltonian in the paper convention.

The tilted strip used for Fig. 4(b) is periodic along a diagonal direction and
open along the perpendicular diagonal direction. We use integer cell
coordinates for the paper Eq. (2)-(3) convention:

- Periodic direction: p = (1, -1).
- Open layer coordinate: ell = n + m.
- Representative cell for layer ell: R_ell = (ell, 0).

For a hopping from a row cell R to a column cell R + delta, the column layer is
ell' = ell + delta_x + delta_y. The remaining displacement along p contributes
the Bloch phase exp(-i k delta_y).
"""

from __future__ import annotations

import numpy as np


Array = np.ndarray


def tilted45_basis_convention(width: int) -> str:
    """Return the basis convention for the tilted strip."""

    return (
        "45-degree strip basis per spin: "
        f"(A_0, B_0, C_0, ..., A_{width - 1}, B_{width - 1}, C_{width - 1}); "
        "spin-up block first, spin-down block second"
    )


def _add_tilted_upper_hopping(
    hamiltonian: Array,
    width: int,
    row_sub: int,
    col_sub: int,
    displacement: tuple[int, int],
    amplitude: complex,
    k_parallel: float,
) -> None:
    """Add one directed hopping and its Hermitian conjugate to a spin block."""

    delta_x, delta_y = displacement
    layer_shift = delta_x + delta_y
    phase = np.exp(-1.0j * k_parallel * delta_y)

    def idx(layer: int, sublattice: int) -> int:
        return 3 * layer + sublattice

    for row_layer in range(width):
        col_layer = row_layer + layer_shift
        if 0 <= col_layer < width:
            row = idx(row_layer, row_sub)
            col = idx(col_layer, col_sub)
            value = amplitude * phase
            hamiltonian[row, col] += value
            hamiltonian[col, row] += np.conj(value)


def h_tilted45_spin_block(
    k_parallel: float,
    width: int,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return one spin block for the 45-degree tilted strip.

    spin_sign is +1 for spin-up and -1 for spin-down, matching the SOC
    sigma_z sign convention.
    """

    if spin_sign not in (-1, 1):
        raise ValueError("spin_sign must be +1 for up or -1 for down.")
    if width < 2:
        raise ValueError("width must be at least 2.")

    h = np.zeros((3 * width, 3 * width), dtype=complex)

    # Nearest-neighbor H0 from paper Eq. (2).
    _add_tilted_upper_hopping(h, width, 0, 1, (0, 0), -t, k_parallel)
    _add_tilted_upper_hopping(h, width, 0, 1, (-1, 0), -t, k_parallel)
    _add_tilted_upper_hopping(h, width, 0, 2, (0, 0), -t, k_parallel)
    _add_tilted_upper_hopping(h, width, 0, 2, (0, -1), -t, k_parallel)

    # Intrinsic SOC H_lambda from paper Eq. (3), expanded into four B-C terms.
    for displacement, nu in [
        ((0, 0), -1),
        ((0, -1), +1),
        ((1, 0), +1),
        ((1, -1), -1),
    ]:
        _add_tilted_upper_hopping(
            h,
            width,
            1,
            2,
            displacement,
            spin_sign * 1.0j * lam * nu,
            k_parallel,
        )

    return h


def h_tilted45_spinful(
    k_parallel: float,
    width: int,
    t: float = 1.0,
    lam: float = 0.4,
    m: float = 0.0,
    in_plane_am: bool = False,
) -> Array:
    """Return the spinful tilted-strip Hamiltonian.

    With in_plane_am=False, the Hamiltonian contains hopping and SOC only.
    With in_plane_am=True, an x-direction AM exchange H_Jx = diag(0, m, -m, ...)
    is added as an off-diagonal spin block, matching paper Eq. (8).
    """

    h_up = h_tilted45_spin_block(
        k_parallel=k_parallel, width=width, spin_sign=+1, t=t, lam=lam
    )
    h_down = h_tilted45_spin_block(
        k_parallel=k_parallel, width=width, spin_sign=-1, t=t, lam=lam
    )
    dim = h_up.shape[0]
    h = np.zeros((2 * dim, 2 * dim), dtype=complex)
    h[:dim, :dim] = h_up
    h[dim:, dim:] = h_down

    if in_plane_am:
        h_jx = np.zeros((dim, dim), dtype=complex)
        onsite = np.array([0.0, m, -m], dtype=complex)
        for layer in range(width):
            start = 3 * layer
            h_jx[start : start + 3, start : start + 3] = np.diag(onsite)
        h[:dim, dim:] = h_jx
        h[dim:, :dim] = h_jx

    return h


def tilted45_layer_probabilities(eigenvectors: Array, width: int) -> Array:
    """Return layer-resolved probabilities for all eigenvectors."""

    dim = 3 * width
    probabilities = np.zeros((width, eigenvectors.shape[1]), dtype=float)
    for layer in range(width):
        up_slice = slice(3 * layer, 3 * layer + 3)
        down_slice = slice(dim + 3 * layer, dim + 3 * layer + 3)
        probabilities[layer, :] = np.sum(np.abs(eigenvectors[up_slice, :]) ** 2, axis=0)
        probabilities[layer, :] += np.sum(np.abs(eigenvectors[down_slice, :]) ** 2, axis=0)
    return probabilities


def tilted45_edge_weights(
    eigenvectors: Array,
    width: int,
    edge_layers: int = 2,
) -> Array:
    """Return edge weights for all eigenvectors in the tilted strip."""

    if not 1 <= edge_layers <= width:
        raise ValueError("edge_layers must be between 1 and width.")
    layer_probs = tilted45_layer_probabilities(eigenvectors, width=width)
    return np.sum(layer_probs[:edge_layers, :], axis=0) + np.sum(
        layer_probs[-edge_layers:, :], axis=0
    )
