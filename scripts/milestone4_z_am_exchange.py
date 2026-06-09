#!/usr/bin/env python3
"""Milestone 4: z-direction altermagnetic exchange in the paper convention."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lieb_exchange import (  # noqa: E402
    exchange_basis_convention,
    h_exchange_sublattice,
    h_spin_block_am_k,
    h_spinful_am_k,
    paper_eq4_polynomial,
)
from lieb_soc import h_soc_sublattice_k  # noqa: E402
from lieb_spinful import spinful_basis_convention  # noqa: E402
from lieb_spinless import assert_hermitian, h0_k, make_high_symmetry_path  # noqa: E402


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def spin_block_eigenvalues(
    kx: float,
    ky: float,
    spin_sign: int,
    t: float,
    lam: float,
    m: float,
    mu: float = 0.0,
) -> np.ndarray:
    """Return sorted eigenvalues for one spin block."""

    return np.linalg.eigvalsh(
        h_spin_block_am_k(
            kx=kx, ky=ky, spin_sign=spin_sign, t=t, lam=lam, m=m, mu=mu
        )
    )


def validate_bulk_grid(
    t: float,
    lam: float,
    m: float,
    mu: float,
    grid_n: int,
    tolerance: float,
) -> dict[str, float | bool]:
    """Validate z-AM exchange and the paper Eq. (4) polynomial."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    h_j = h_exchange_sublattice(m=m)

    max_hermiticity_error = 0.0
    max_spin_mixing_abs = 0.0
    max_exchange_sign_error = 0.0
    max_eq4_residual = 0.0
    split_values: list[float] = []

    for kx in k_values:
        for ky in k_values:
            h = h_spinful_am_k(kx=kx, ky=ky, t=t, lam=lam, m=m, mu=mu)
            assert_hermitian(h, atol=tolerance)
            max_hermiticity_error = max(
                max_hermiticity_error,
                float(np.max(np.abs(h - h.conj().T))),
            )
            max_spin_mixing_abs = max(
                max_spin_mixing_abs,
                float(max(np.max(np.abs(h[:3, 3:])), np.max(np.abs(h[3:, :3])))),
            )

            h0 = h0_k(kx, ky, t=t)
            h_lambda = h_soc_sublattice_k(kx, ky, lam=lam)
            h_up_expected = h0 + h_lambda + h_j - mu * np.eye(3)
            h_down_expected = h0 - h_lambda - h_j - mu * np.eye(3)
            max_exchange_sign_error = max(
                max_exchange_sign_error,
                float(
                    max(
                        np.max(np.abs(h[:3, :3] - h_up_expected)),
                        np.max(np.abs(h[3:, 3:] - h_down_expected)),
                    )
                ),
            )

            eig_up = np.linalg.eigvalsh(h[:3, :3])
            eig_down = np.linalg.eigvalsh(h[3:, 3:])
            split_values.append(float(np.max(np.abs(eig_up - eig_down))))
            for energy in eig_up:
                max_eq4_residual = max(
                    max_eq4_residual,
                    abs(
                        paper_eq4_polynomial(
                            energy=energy,
                            kx=kx,
                            ky=ky,
                            spin_sign=+1,
                            t=t,
                            lam=lam,
                            m=m,
                            mu=mu,
                        )
                    ),
                )
            for energy in eig_down:
                max_eq4_residual = max(
                    max_eq4_residual,
                    abs(
                        paper_eq4_polynomial(
                            energy=energy,
                            kx=kx,
                            ky=ky,
                            spin_sign=-1,
                            t=t,
                            lam=lam,
                            m=m,
                            mu=mu,
                        )
                    ),
                )

    split_array = np.array(split_values)
    return {
        "hermitian": max_hermiticity_error <= tolerance,
        "no_spin_mixing": max_spin_mixing_abs <= tolerance,
        "exchange_sign": max_exchange_sign_error <= tolerance,
        "eq4_polynomial": max_eq4_residual <= 1.0e-8,
        "momentum_dependent_splitting": float(np.std(split_array)) > 1.0e-3,
        "spin_splitting_found": float(np.max(split_array)) > 1.0e-3,
        "max_hermiticity_error": max_hermiticity_error,
        "max_spin_mixing_abs": max_spin_mixing_abs,
        "max_exchange_sign_error": max_exchange_sign_error,
        "max_eq4_residual": max_eq4_residual,
        "max_spin_splitting": float(np.max(split_array)),
        "std_spin_splitting": float(np.std(split_array)),
    }


def validate_diagonal_degeneracy(
    t: float,
    lam: float,
    m: float,
    grid_n: int,
    tolerance: float,
) -> dict[str, float | bool]:
    """Check spin degeneracy on the paper BZ diagonal lines."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    max_diag_error = 0.0
    for value in k_values:
        for kx, ky in ((value, value), (value, -value)):
            eig_up = spin_block_eigenvalues(
                kx, ky, spin_sign=+1, t=t, lam=lam, m=m
            )
            eig_down = spin_block_eigenvalues(
                kx, ky, spin_sign=-1, t=t, lam=lam, m=m
            )
            max_diag_error = max(
                max_diag_error,
                float(np.max(np.abs(eig_up - eig_down))),
            )

    return {
        "diagonal_spin_degeneracy": max_diag_error <= tolerance,
        "max_diagonal_spin_error": max_diag_error,
    }


def validate_d_wave_rotation(
    t: float,
    lam: float,
    m: float,
    grid_n: int,
    tolerance: float,
) -> dict[str, float | bool]:
    """Check E_up(kx, ky) = E_down(ky, kx), the 90-degree d-wave relation."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    max_rotation_error = 0.0
    for kx in k_values:
        for ky in k_values:
            eig_up = spin_block_eigenvalues(
                kx, ky, spin_sign=+1, t=t, lam=lam, m=m
            )
            eig_down_rotated = spin_block_eigenvalues(
                ky, kx, spin_sign=-1, t=t, lam=lam, m=m
            )
            max_rotation_error = max(
                max_rotation_error,
                float(np.max(np.abs(eig_up - eig_down_rotated))),
            )

    return {
        "d_wave_rotation": max_rotation_error <= tolerance,
        "max_rotation_error": max_rotation_error,
    }


def compute_spin_bands_on_path(
    t: float,
    lam: float,
    m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute spin-resolved bands on the paper high-symmetry path."""

    points = [
        ("Gamma", (0.0, 0.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
        ("X", (np.pi / 2.0, 0.0)),
        ("Gamma", (0.0, 0.0)),
        ("Y", (0.0, np.pi / 2.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
    ]
    path = make_high_symmetry_path(points, samples_per_segment=121)
    bands_up = np.array(
        [
            spin_block_eigenvalues(kx, ky, +1, t=t, lam=lam, m=m)
            for kx, ky in path.kpoints
        ]
    )
    bands_down = np.array(
        [
            spin_block_eigenvalues(kx, ky, -1, t=t, lam=lam, m=m)
            for kx, ky in path.kpoints
        ]
    )
    return bands_up, bands_down, path.distances, path.tick_positions, path.tick_labels


def compute_fermi_surface_grid(
    t: float,
    lam: float,
    m: float,
    grid_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute spin-resolved band energies on a 2D BZ grid."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    kx_grid, ky_grid = np.meshgrid(k_values, k_values, indexing="xy")
    energies_up = np.zeros((grid_n, grid_n, 3), dtype=float)
    energies_down = np.zeros((grid_n, grid_n, 3), dtype=float)

    for row in range(grid_n):
        for col in range(grid_n):
            kx = kx_grid[row, col]
            ky = ky_grid[row, col]
            energies_up[row, col] = spin_block_eigenvalues(
                kx, ky, +1, t=t, lam=lam, m=m
            )
            energies_down[row, col] = spin_block_eigenvalues(
                kx, ky, -1, t=t, lam=lam, m=m
            )

    return kx_grid, ky_grid, energies_up, energies_down


def save_band_plot(
    bands_up: np.ndarray,
    bands_down: np.ndarray,
    distances: np.ndarray,
    tick_positions: np.ndarray,
    tick_labels: list[str],
    figure_path: Path,
) -> None:
    """Save spin-resolved AM bulk bands."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    display_labels = [
        r"$\Gamma$" if label == "Gamma" else label for label in tick_labels
    ]
    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    for band_index in range(3):
        label_up = "spin up" if band_index == 0 else None
        label_down = "spin down" if band_index == 0 else None
        ax.plot(
            distances,
            bands_up[:, band_index],
            color="#b2182b",
            linewidth=1.2,
            label=label_up,
        )
        ax.plot(
            distances,
            bands_down[:, band_index],
            color="#2166ac",
            linewidth=1.2,
            linestyle="--",
            label=label_down,
        )
    for tick in tick_positions:
        ax.axvline(tick, color="0.82", linewidth=0.8)
    ax.axhline(0.0, color="0.55", linewidth=0.8, linestyle=":")
    ax.set_xlim(float(distances[0]), float(distances[-1]))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(display_labels)
    ax.set_ylabel("Energy")
    ax.set_title("Z-direction altermagnetic exchange, lambda = 0")
    ax.grid(axis="y", color="0.90", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def save_fermi_surface_plot(
    kx_grid: np.ndarray,
    ky_grid: np.ndarray,
    energies_up: np.ndarray,
    energies_down: np.ndarray,
    fermi_energy: float,
    figure_path: Path,
) -> None:
    """Save spin-resolved Fermi-surface contours at E = fermi_energy."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 5.2), constrained_layout=True)
    for band_index in range(3):
        ax.contour(
            kx_grid,
            ky_grid,
            energies_up[:, :, band_index],
            levels=[fermi_energy],
            colors=["#b2182b"],
            linewidths=1.2,
        )
        ax.contour(
            kx_grid,
            ky_grid,
            energies_down[:, :, band_index],
            levels=[fermi_energy],
            colors=["#2166ac"],
            linewidths=1.2,
            linestyles="--",
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-np.pi / 2.0, np.pi / 2.0)
    ax.set_ylim(-np.pi / 2.0, np.pi / 2.0)
    ax.set_xticks([-np.pi / 2.0, 0.0, np.pi / 2.0])
    ax.set_yticks([-np.pi / 2.0, 0.0, np.pi / 2.0])
    ax.set_xticklabels([r"$-\pi/2$", "0", r"$\pi/2$"])
    ax.set_yticklabels([r"$-\pi/2$", "0", r"$\pi/2$"])
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    ax.set_title(r"Fermi contours, $E=\mu=0.2$")
    ax.grid(color="0.90", linewidth=0.7)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#b2182b", lw=1.5, label="spin up"),
            Line2D([0], [0], color="#2166ac", lw=1.5, ls="--", label="spin down"),
        ],
        frameon=False,
        loc="upper right",
    )
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def main() -> int:
    """Run Milestone 4 validation and plotting."""

    t = 1.0
    m = 0.4
    lam_am_only = 0.0
    lam_soc_am = 0.4
    mu_band = 0.0
    mu_fermi = 0.2
    grid_n = 51
    fermi_grid_n = 241
    tolerance = 1.0e-10

    band_figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone4_z_am_bulk_bands.png"
    )
    fermi_figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone4_z_am_fermi_surfaces.png"
    )
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone4_z_am_results.npz"

    print("Milestone 4: z-direction altermagnetic exchange")
    print(f"Basis convention: {spinful_basis_convention()}")
    print(f"Exchange convention: {exchange_basis_convention()}")
    print("Momentum convention: paper kx, ky from Eq. (2)-(4)")
    print("Bulk Hamiltonian:")
    print("  H_up   = H0 + H_lambda + H_J - mu I")
    print("  H_down = H0 - H_lambda - H_J - mu I")
    print("  H_J = diag(0, -m, m), m = J S")
    print(
        "Parameters for AM-only splitting plot: "
        f"t = {t}, m = {m}, lambda = {lam_am_only}, mu = {mu_band}"
    )
    print(
        "Parameters for Fermi contours: "
        f"t = {t}, m = {m}, lambda = {lam_am_only}, E = mu = {mu_fermi}"
    )

    bands_up, bands_down, distances, tick_positions, tick_labels = (
        compute_spin_bands_on_path(t=t, lam=lam_am_only, m=m)
    )
    kx_grid, ky_grid, energies_up, energies_down = compute_fermi_surface_grid(
        t=t, lam=lam_am_only, m=m, grid_n=fermi_grid_n
    )

    am_checks = validate_bulk_grid(
        t=t,
        lam=lam_am_only,
        m=m,
        mu=mu_band,
        grid_n=grid_n,
        tolerance=tolerance,
    )
    soc_am_checks = validate_bulk_grid(
        t=t,
        lam=lam_soc_am,
        m=m,
        mu=mu_band,
        grid_n=grid_n,
        tolerance=tolerance,
    )
    diagonal_checks = validate_diagonal_degeneracy(
        t=t, lam=lam_am_only, m=m, grid_n=grid_n, tolerance=tolerance
    )
    rotation_checks = validate_d_wave_rotation(
        t=t, lam=lam_am_only, m=m, grid_n=grid_n, tolerance=tolerance
    )

    checks = {
        "AM-only Hermitian": bool(am_checks["hermitian"]),
        "AM-only no spin mixing": bool(am_checks["no_spin_mixing"]),
        "AM exchange signs": bool(am_checks["exchange_sign"]),
        "AM-only Eq. (4)": bool(am_checks["eq4_polynomial"]),
        "spin splitting found": bool(am_checks["spin_splitting_found"]),
        "momentum-dependent splitting": bool(
            am_checks["momentum_dependent_splitting"]
        ),
        "diagonal spin degeneracy": bool(
            diagonal_checks["diagonal_spin_degeneracy"]
        ),
        "d-wave 90-degree rotation": bool(rotation_checks["d_wave_rotation"]),
        "SOC+AM Eq. (4)": bool(soc_am_checks["eq4_polynomial"]),
    }

    print("\nValidation:")
    print(
        "  AM-only Hermiticity max error: "
        f"{am_checks['max_hermiticity_error']:.3e} "
        f"{pass_fail(checks['AM-only Hermitian'])}"
    )
    print(
        "  spin-mixing block max |H|: "
        f"{am_checks['max_spin_mixing_abs']:.3e} "
        f"{pass_fail(checks['AM-only no spin mixing'])}"
    )
    print(
        "  exchange sign max error: "
        f"{am_checks['max_exchange_sign_error']:.3e} "
        f"{pass_fail(checks['AM exchange signs'])}"
    )
    print(
        "  AM-only numeric spectrum vs paper Eq. (4) residual: "
        f"{am_checks['max_eq4_residual']:.3e} "
        f"{pass_fail(checks['AM-only Eq. (4)'])}"
    )
    print(
        "  SOC+AM numeric spectrum vs paper Eq. (4) residual: "
        f"{soc_am_checks['max_eq4_residual']:.3e} "
        f"{pass_fail(checks['SOC+AM Eq. (4)'])}"
    )
    print(
        "  max spin-up/down spectral splitting: "
        f"{am_checks['max_spin_splitting']:.3e} "
        f"{pass_fail(checks['spin splitting found'])}"
    )
    print(
        "  std of spin splitting over BZ: "
        f"{am_checks['std_spin_splitting']:.3e} "
        f"{pass_fail(checks['momentum-dependent splitting'])}"
    )
    print(
        "  diagonal-line spin degeneracy max |dE|: "
        f"{diagonal_checks['max_diagonal_spin_error']:.3e} "
        f"{pass_fail(checks['diagonal spin degeneracy'])}"
    )
    print(
        "  E_up(kx,ky) vs E_down(ky,kx) max |dE|: "
        f"{rotation_checks['max_rotation_error']:.3e} "
        f"{pass_fail(checks['d-wave 90-degree rotation'])}"
    )

    save_band_plot(
        bands_up,
        bands_down,
        distances,
        tick_positions,
        tick_labels,
        band_figure_path,
    )
    save_fermi_surface_plot(
        kx_grid,
        ky_grid,
        energies_up,
        energies_down,
        fermi_energy=mu_fermi,
        figure_path=fermi_figure_path,
    )

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        bulk_distances=distances,
        bulk_bands_up=bands_up,
        bulk_bands_down=bands_down,
        tick_positions=tick_positions,
        tick_labels=np.array(tick_labels),
        fermi_kx=kx_grid,
        fermi_ky=ky_grid,
        fermi_energies_up=energies_up,
        fermi_energies_down=energies_down,
        t=t,
        m=m,
        lam_am_only=lam_am_only,
        lam_soc_am=lam_soc_am,
        mu_fermi=mu_fermi,
    )

    print(f"\nSaved bulk figure: {band_figure_path}")
    print(f"Saved Fermi-surface figure: {fermi_figure_path}")
    print(f"Saved data: {data_path}")

    if all(checks.values()):
        print("\nMilestone 4 status: PASS")
        return 0

    print("\nMilestone 4 status: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
