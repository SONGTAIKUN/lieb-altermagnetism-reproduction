"""Finite 45-degree open-square Lieb lattice Hamiltonian.

This module uses the paper Eq. (2)-(3) convention in real space.  The finite
geometry is the tilted open square used after the Fig. 4(b) tilted strip:

    u = n + m,   v = n - m,
    -R <= u <= R,   -R <= v <= R.

The two boundary orientations are therefore the 45-degree directions of the
original (n, m) cell coordinates.  No Bloch momentum remains in this geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray
Cell = tuple[int, int]
Site = tuple[int, int, int]


@dataclass(frozen=True)
class TiltedSquareGeometry:
    """Container for a finite tilted open-square cell set."""

    radius: int
    cells: tuple[Cell, ...]
    cell_to_index: dict[Cell, int]
    diagonal_coordinates: Array
    corner_mask: Array


@dataclass(frozen=True)
class TiltedSiteSquareGeometry:
    """Container for a finite tilted open square cut at the site level."""

    radius: int
    boundary_shift: tuple[int, int]
    sites: tuple[Site, ...]
    site_to_index: dict[Site, int]
    positions: Array
    diagonal_coordinates: Array
    corner_mask: Array


def tilted_square_cells(radius: int) -> tuple[Cell, ...]:
    """Return cells inside the C4-symmetric tilted open square."""

    if radius < 2:
        raise ValueError("radius must be at least 2.")

    cells: list[Cell] = []
    for u in range(-radius, radius + 1):
        for v in range(-radius, radius + 1):
            if (u + v) % 2 != 0:
                continue
            n = (u + v) // 2
            m = (u - v) // 2
            cells.append((n, m))
    cells.sort(key=lambda cell: (cell[0] + cell[1], cell[0] - cell[1]))
    return tuple(cells)


def build_tilted_square_geometry(radius: int, corner_layers: int = 2) -> TiltedSquareGeometry:
    """Build geometry metadata for a finite tilted square."""

    cells = tilted_square_cells(radius)
    cell_to_index = {cell: index for index, cell in enumerate(cells)}
    diagonal_coordinates = np.array(
        [[n + m, n - m] for n, m in cells],
        dtype=float,
    )

    corners = np.array(
        [
            [radius, radius],
            [radius, -radius],
            [-radius, radius],
            [-radius, -radius],
        ],
        dtype=float,
    )
    distances = np.max(
        np.abs(diagonal_coordinates[:, None, :] - corners[None, :, :]),
        axis=2,
    )
    corner_mask = np.min(distances, axis=1) <= corner_layers

    return TiltedSquareGeometry(
        radius=radius,
        cells=cells,
        cell_to_index=cell_to_index,
        diagonal_coordinates=diagonal_coordinates,
        corner_mask=corner_mask,
    )


def finite_tilted_basis_convention(radius: int) -> str:
    """Return the basis convention for the finite tilted square."""

    num_cells = len(tilted_square_cells(radius))
    return (
        "45-degree open-square basis: spin-up cells first, spin-down cells second; "
        "within each spin block and each cell use (A, B, C). "
        f"Cells satisfy -R <= n+m <= R and -R <= n-m <= R with R = {radius}; "
        f"number of cells = {num_cells}."
    )


def _site_position(n: int, m: int, sublattice: int) -> tuple[int, int]:
    """Return physical integer coordinates in the paper Eq. (2) convention."""

    if sublattice == 0:  # A
        return 2 * n, 2 * m
    if sublattice == 1:  # B
        return 2 * n + 1, 2 * m
    if sublattice == 2:  # C
        return 2 * n, 2 * m + 1
    raise ValueError("sublattice must be 0 (A), 1 (B), or 2 (C).")


def build_tilted_site_square_geometry(
    radius: int,
    corner_layers: int = 3,
    boundary_shift: tuple[int, int] = (0, 0),
) -> TiltedSiteSquareGeometry:
    """Build a 45-degree open square by cutting individual sublattice sites.

    The square is defined in physical site coordinates (x, y) by
    |x + y - shift_u| <= radius and |x - y - shift_v| <= radius.  This avoids
    keeping boundary sublattice sites that lie outside the intended open square.
    The boundary shift fixes the termination relative to the A/B/C sites.
    """

    if radius < 4:
        raise ValueError("radius must be at least 4.")

    cell_limit = radius // 2 + 3
    sites: list[Site] = []
    positions: list[tuple[int, int]] = []
    diagonal_coordinates: list[tuple[int, int]] = []
    shift_u, shift_v = boundary_shift
    for n in range(-cell_limit, cell_limit + 1):
        for m in range(-cell_limit, cell_limit + 1):
            for sublattice in range(3):
                x, y = _site_position(n, m, sublattice)
                u = x + y - shift_u
                v = x - y - shift_v
                if abs(u) <= radius and abs(v) <= radius:
                    sites.append((n, m, sublattice))
                    positions.append((x, y))
                    diagonal_coordinates.append((u, v))

    sites_with_metadata = sorted(
        zip(sites, positions, diagonal_coordinates),
        key=lambda item: (item[2][0], item[2][1], item[0][2]),
    )
    sites = [item[0] for item in sites_with_metadata]
    positions = [item[1] for item in sites_with_metadata]
    diagonal_coordinates = [item[2] for item in sites_with_metadata]

    site_to_index = {site: index for index, site in enumerate(sites)}
    diagonal_array = np.array(diagonal_coordinates, dtype=float)
    corners = np.array(
        [
            [radius, radius],
            [radius, -radius],
            [-radius, radius],
            [-radius, -radius],
        ],
        dtype=float,
    )
    distances = np.max(np.abs(diagonal_array[:, None, :] - corners[None, :, :]), axis=2)
    corner_mask = np.min(distances, axis=1) <= corner_layers

    return TiltedSiteSquareGeometry(
        radius=radius,
        boundary_shift=boundary_shift,
        sites=tuple(sites),
        site_to_index=site_to_index,
        positions=np.array(positions, dtype=float),
        diagonal_coordinates=diagonal_array,
        corner_mask=corner_mask,
    )


def finite_tilted_site_basis_convention(
    radius: int,
    boundary_shift: tuple[int, int] = (0, 0),
) -> str:
    """Return the site-level basis convention for the finite tilted square."""

    num_sites = len(
        build_tilted_site_square_geometry(
            radius,
            boundary_shift=boundary_shift,
        ).sites
    )
    return (
        "45-degree site-cut open-square basis: spin-up sites first, spin-down "
        "sites second. Sites are individual A/B/C sublattice sites whose "
        "physical coordinates satisfy |x+y| <= R and |x-y| <= R. "
        f"R = {radius}; boundary shift = {boundary_shift}; "
        f"number of one-spin sites = {num_sites}."
    )


def _site_index(cell_index: int, sublattice: int) -> int:
    return 3 * cell_index + sublattice


def _add_spin_block_hopping(
    hamiltonian: Array,
    geometry: TiltedSquareGeometry,
    row_sub: int,
    col_sub: int,
    displacement: Cell,
    amplitude: complex,
) -> None:
    """Add one real-space hopping and its Hermitian conjugate."""

    delta_n, delta_m = displacement
    for row_cell, row_cell_index in geometry.cell_to_index.items():
        col_cell = (row_cell[0] + delta_n, row_cell[1] + delta_m)
        col_cell_index = geometry.cell_to_index.get(col_cell)
        if col_cell_index is None:
            continue
        row = _site_index(row_cell_index, row_sub)
        col = _site_index(col_cell_index, col_sub)
        hamiltonian[row, col] += amplitude
        hamiltonian[col, row] += np.conj(amplitude)


def h_finite_tilted_spin_block(
    geometry: TiltedSquareGeometry,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return one spin block for the tilted open square."""

    if spin_sign not in (-1, 1):
        raise ValueError("spin_sign must be +1 for up or -1 for down.")

    dim = 3 * len(geometry.cells)
    h = np.zeros((dim, dim), dtype=complex)

    # Nearest-neighbor H0 from paper Eq. (2), written in real space.
    _add_spin_block_hopping(h, geometry, 0, 1, (0, 0), -t)
    _add_spin_block_hopping(h, geometry, 0, 1, (-1, 0), -t)
    _add_spin_block_hopping(h, geometry, 0, 2, (0, 0), -t)
    _add_spin_block_hopping(h, geometry, 0, 2, (0, -1), -t)

    # Intrinsic SOC H_lambda from paper Eq. (3), expanded into four B-C terms.
    for displacement, nu in [
        ((0, 0), -1),
        ((0, -1), +1),
        ((1, 0), +1),
        ((1, -1), -1),
    ]:
        _add_spin_block_hopping(
            h,
            geometry,
            1,
            2,
            displacement,
            spin_sign * 1.0j * lam * nu,
        )

    return h


def h_finite_tilted_spinful(
    geometry: TiltedSquareGeometry,
    t: float = 1.0,
    lam: float = 0.4,
    m: float = 0.0,
    in_plane_am: bool = True,
) -> Array:
    """Return the spinful finite tilted-square Hamiltonian.

    With in_plane_am=True, the x-direction AM exchange appears as the
    off-diagonal spin block H_Jx = diag(0, m, -m, ...).
    """

    h_up = h_finite_tilted_spin_block(geometry, spin_sign=+1, t=t, lam=lam)
    h_down = h_finite_tilted_spin_block(geometry, spin_sign=-1, t=t, lam=lam)

    spinless_dim = h_up.shape[0]
    h = np.zeros((2 * spinless_dim, 2 * spinless_dim), dtype=complex)
    h[:spinless_dim, :spinless_dim] = h_up
    h[spinless_dim:, spinless_dim:] = h_down

    if in_plane_am:
        h_jx = np.zeros((spinless_dim, spinless_dim), dtype=complex)
        onsite = np.array([0.0, m, -m], dtype=complex)
        for cell_index in range(len(geometry.cells)):
            start = 3 * cell_index
            h_jx[start : start + 3, start : start + 3] = np.diag(onsite)
        h[:spinless_dim, spinless_dim:] = h_jx
        h[spinless_dim:, :spinless_dim] = h_jx

    return h


def cell_probabilities(eigenvectors: Array, num_cells: int) -> Array:
    """Return cell-resolved probabilities for all eigenvectors."""

    spinless_dim = 3 * num_cells
    probabilities = np.zeros((num_cells, eigenvectors.shape[1]), dtype=float)
    for cell_index in range(num_cells):
        up_slice = slice(3 * cell_index, 3 * cell_index + 3)
        down_slice = slice(spinless_dim + 3 * cell_index, spinless_dim + 3 * cell_index + 3)
        probabilities[cell_index, :] = np.sum(np.abs(eigenvectors[up_slice, :]) ** 2, axis=0)
        probabilities[cell_index, :] += np.sum(
            np.abs(eigenvectors[down_slice, :]) ** 2,
            axis=0,
        )
    return probabilities


def corner_weights(
    eigenvectors: Array,
    geometry: TiltedSquareGeometry,
) -> Array:
    """Return total probability in the selected corner cells."""

    probabilities = cell_probabilities(eigenvectors, num_cells=len(geometry.cells))
    return np.sum(probabilities[geometry.corner_mask, :], axis=0)


def spin_x_resolved_cell_probabilities(
    eigenvectors: Array,
    state_indices: Array,
    num_cells: int,
) -> tuple[Array, Array]:
    """Return cell probabilities projected onto local spin +/- x."""

    spinless_dim = 3 * num_cells
    rho_plus = np.zeros(num_cells, dtype=float)
    rho_minus = np.zeros(num_cells, dtype=float)

    for state_index in state_indices:
        vector = eigenvectors[:, state_index]
        for cell_index in range(num_cells):
            up = vector[3 * cell_index : 3 * cell_index + 3]
            down = vector[
                spinless_dim + 3 * cell_index : spinless_dim + 3 * cell_index + 3
            ]
            density = float(np.sum(np.abs(up) ** 2 + np.abs(down) ** 2))
            sx_density = float(2.0 * np.real(np.vdot(up, down)))
            rho_plus[cell_index] += 0.5 * (density + sx_density)
            rho_minus[cell_index] += 0.5 * (density - sx_density)

    rho_plus = np.clip(rho_plus, 0.0, None)
    rho_minus = np.clip(rho_minus, 0.0, None)
    return rho_plus, rho_minus


def _add_site_hopping(
    hamiltonian: Array,
    geometry: TiltedSiteSquareGeometry,
    row_sub: int,
    col_sub: int,
    displacement: Cell,
    amplitude: complex,
) -> None:
    """Add one real-space site-level hopping and its Hermitian conjugate."""

    delta_n, delta_m = displacement
    for row_site, row in geometry.site_to_index.items():
        n, m, sublattice = row_site
        if sublattice != row_sub:
            continue
        col_site = (n + delta_n, m + delta_m, col_sub)
        col = geometry.site_to_index.get(col_site)
        if col is None:
            continue
        hamiltonian[row, col] += amplitude
        hamiltonian[col, row] += np.conj(amplitude)


def h_finite_tilted_site_spin_block(
    geometry: TiltedSiteSquareGeometry,
    spin_sign: int,
    t: float = 1.0,
    lam: float = 0.4,
) -> Array:
    """Return one spin block for the site-cut tilted open square."""

    if spin_sign not in (-1, 1):
        raise ValueError("spin_sign must be +1 for up or -1 for down.")

    h = np.zeros((len(geometry.sites), len(geometry.sites)), dtype=complex)

    _add_site_hopping(h, geometry, 0, 1, (0, 0), -t)
    _add_site_hopping(h, geometry, 0, 1, (-1, 0), -t)
    _add_site_hopping(h, geometry, 0, 2, (0, 0), -t)
    _add_site_hopping(h, geometry, 0, 2, (0, -1), -t)

    for displacement, nu in [
        ((0, 0), -1),
        ((0, -1), +1),
        ((1, 0), +1),
        ((1, -1), -1),
    ]:
        _add_site_hopping(
            h,
            geometry,
            1,
            2,
            displacement,
            spin_sign * 1.0j * lam * nu,
        )

    return h


def h_finite_tilted_site_spinful(
    geometry: TiltedSiteSquareGeometry,
    t: float = 1.0,
    lam: float = 0.4,
    m: float = 0.0,
    in_plane_am: bool = True,
) -> Array:
    """Return the spinful site-cut finite tilted-square Hamiltonian."""

    h_up = h_finite_tilted_site_spin_block(geometry, spin_sign=+1, t=t, lam=lam)
    h_down = h_finite_tilted_site_spin_block(geometry, spin_sign=-1, t=t, lam=lam)

    dim = h_up.shape[0]
    h = np.zeros((2 * dim, 2 * dim), dtype=complex)
    h[:dim, :dim] = h_up
    h[dim:, dim:] = h_down

    if in_plane_am:
        h_jx = np.zeros((dim, dim), dtype=complex)
        onsite = np.array([0.0, m, -m], dtype=complex)
        for site, index in geometry.site_to_index.items():
            h_jx[index, index] = onsite[site[2]]
        h[:dim, dim:] = h_jx
        h[dim:, :dim] = h_jx

    return h


def site_probabilities(eigenvectors: Array, num_sites: int) -> Array:
    """Return site-resolved probabilities for all eigenvectors."""

    probabilities = np.abs(eigenvectors[:num_sites, :]) ** 2
    probabilities += np.abs(eigenvectors[num_sites:, :]) ** 2
    return probabilities


def site_corner_weights(
    eigenvectors: Array,
    geometry: TiltedSiteSquareGeometry,
) -> Array:
    """Return total probability in the selected corner sites."""

    probabilities = site_probabilities(eigenvectors, num_sites=len(geometry.sites))
    return np.sum(probabilities[geometry.corner_mask, :], axis=0)


def spin_x_resolved_site_probabilities(
    eigenvectors: Array,
    state_indices: Array,
    num_sites: int,
) -> tuple[Array, Array]:
    """Return site probabilities projected onto spin +/- x."""

    rho_plus = np.zeros(num_sites, dtype=float)
    rho_minus = np.zeros(num_sites, dtype=float)

    for state_index in state_indices:
        vector = eigenvectors[:, state_index]
        up = vector[:num_sites]
        down = vector[num_sites:]
        density = np.abs(up) ** 2 + np.abs(down) ** 2
        sx_density = 2.0 * np.real(np.conj(up) * down)
        rho_plus += 0.5 * (density + sx_density)
        rho_minus += 0.5 * (density - sx_density)

    rho_plus = np.clip(rho_plus, 0.0, None)
    rho_minus = np.clip(rho_minus, 0.0, None)
    return rho_plus, rho_minus
