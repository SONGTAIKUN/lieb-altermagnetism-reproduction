#!/usr/bin/env python3
"""Milestone 1: spinless nearest-neighbor Lieb lattice validation."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lieb_spinless import (  # noqa: E402
    analytic_eigenvalues,
    assert_hermitian,
    basis_convention,
    eigen_solver_name,
    h0_k,
    make_high_symmetry_path,
    numeric_eigenvalues,
)


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def validate_grid(t: float, grid_n: int, tolerance: float) -> dict[str, float | bool]:
    """Validate H0(k) on a square momentum grid."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    max_hermiticity_error = 0.0
    max_analytic_error = 0.0
    max_flat_band_abs = 0.0

    for kx in k_values:
        for ky in k_values:
            hamiltonian = h0_k(kx, ky, t=t)
            assert_hermitian(hamiltonian, atol=tolerance)
            max_hermiticity_error = max(
                max_hermiticity_error,
                float(np.max(np.abs(hamiltonian - hamiltonian.T.conj()))),
            )

            numerical = numeric_eigenvalues(kx, ky, t=t)
            analytic = analytic_eigenvalues(kx, ky, t=t)
            max_analytic_error = max(
                max_analytic_error,
                float(np.max(np.abs(numerical - analytic))),
            )
            max_flat_band_abs = max(max_flat_band_abs, float(abs(numerical[1])))

    return {
        "hermitian": max_hermiticity_error <= tolerance,
        "analytic_match": max_analytic_error <= tolerance,
        "flat_band": max_flat_band_abs <= tolerance,
        "max_hermiticity_error": max_hermiticity_error,
        "max_analytic_error": max_analytic_error,
        "max_flat_band_abs": max_flat_band_abs,
    }


def validate_dirac_like_crossing(t: float, tolerance: float) -> dict[str, float | bool]:
    """Check the zero-energy crossing and linear dispersion near M=(pi/2, pi/2)."""

    m_point = (np.pi / 2.0, np.pi / 2.0)
    m_eigs = numeric_eigenvalues(*m_point, t=t)
    max_m_abs = float(np.max(np.abs(m_eigs)))

    delta = 1.0e-3
    offsets = [
        (-delta, 0.0),
        (0.0, -delta),
        (-delta, -delta),
    ]
    max_slope_error = 0.0
    for dkx, dky in offsets:
        eigs = numeric_eigenvalues(np.pi / 2.0 + dkx, np.pi / 2.0 + dky, t=t)
        expected_positive = 2.0 * abs(t) * np.sqrt(dkx**2 + dky**2)
        max_slope_error = max(
            max_slope_error,
            float(abs(eigs[2] - expected_positive)),
        )

    return {
        "m_crossing": max_m_abs <= tolerance,
        "linear_near_m": max_slope_error <= 1.0e-6,
        "max_m_abs": max_m_abs,
        "max_slope_error": max_slope_error,
    }


def compute_path_bands(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute numerical bands on the paper Fig. 3(a) path Gamma-M-X-Gamma-Y-M."""

    points = [
        ("Gamma", (0.0, 0.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
        ("X", (np.pi / 2.0, 0.0)),
        ("Gamma", (0.0, 0.0)),
        ("Y", (0.0, np.pi / 2.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
    ]
    path = make_high_symmetry_path(points, samples_per_segment=121)
    bands = np.array([numeric_eigenvalues(kx, ky, t=t) for kx, ky in path.kpoints])
    return bands, path.distances, path.tick_positions, path.tick_labels


def save_band_plot(
    bands: np.ndarray,
    distances: np.ndarray,
    tick_positions: np.ndarray,
    tick_labels: list[str],
    figure_path: Path,
) -> None:
    """Save the Milestone 1 band-structure figure."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    display_labels = [
        r"$\Gamma$" if label == "Gamma" else label for label in tick_labels
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    for band_index in range(bands.shape[1]):
        ax.plot(distances, bands[:, band_index], color="black", linewidth=1.5)

    for tick in tick_positions:
        ax.axvline(tick, color="0.82", linewidth=0.8)
    ax.axhline(0.0, color="0.55", linewidth=0.8, linestyle="--")
    ax.set_xlim(float(distances[0]), float(distances[-1]))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(display_labels)
    ax.set_ylabel("Energy")
    ax.set_title("Spinless nearest-neighbor Lieb lattice (paper convention)")
    ax.grid(axis="y", color="0.90", linewidth=0.7)
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def main() -> int:
    """Run Milestone 1 validation and plotting."""

    t = 1.0
    grid_n = 51
    tolerance = 1.0e-10
    figure_path = PROJECT_ROOT / "outputs" / "figures" / "milestone1_spinless_lieb_bands.png"
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone1_spinless_lieb_bands.npz"

    print("Milestone 1: spinless nearest-neighbor Lieb lattice")
    print(f"Basis convention: {basis_convention()}")
    print("Lattice convention: square Bravais lattice, a = 1")
    print("Momentum convention: paper kx, ky from Eq. (2); BZ shown as [-pi/2, pi/2]")
    print("Boundary convention: periodic in x and y; bulk Bloch Hamiltonian H0(k)")
    print("Hamiltonian:")
    print("  H0(k) upper triangle:")
    print("    H_AB = -t * (1 + exp(-2 i kx))")
    print("    H_AC = -t * (1 + exp(-2 i ky))")
    print("    H_BC = 0")
    print("  lower triangle filled by Hermitian conjugation")
    print(f"Eigenvalue solver: {eigen_solver_name()}")
    print(f"Parameters: t = {t}, grid_n = {grid_n}, tolerance = {tolerance:.1e}")

    bands, distances, tick_positions, tick_labels = compute_path_bands(t=t)
    grid_checks = validate_grid(t=t, grid_n=grid_n, tolerance=tolerance)
    dirac_checks = validate_dirac_like_crossing(t=t, tolerance=tolerance)

    three_bands = bands.shape[1] == 3
    checks = {
        "three bands": three_bands,
        "Hermitian H0(k)": bool(grid_checks["hermitian"]),
        "flat band at E=0": bool(grid_checks["flat_band"]),
        "numeric eigenvalues match analytic eigenvalues": bool(
            grid_checks["analytic_match"]
        ),
        "M-point zero-energy crossing": bool(dirac_checks["m_crossing"]),
        "linear dispersion near M": bool(dirac_checks["linear_near_m"]),
    }

    print("\nValidation:")
    print(f"  three bands: {pass_fail(checks['three bands'])}")
    print(
        "  Hermiticity max error: "
        f"{grid_checks['max_hermiticity_error']:.3e} "
        f"{pass_fail(checks['Hermitian H0(k)'])}"
    )
    print(
        "  flat band max |E| on grid: "
        f"{grid_checks['max_flat_band_abs']:.3e} "
        f"{pass_fail(checks['flat band at E=0'])}"
    )
    print(
        "  numeric vs analytic max |dE| on grid: "
        f"{grid_checks['max_analytic_error']:.3e} "
        f"{pass_fail(checks['numeric eigenvalues match analytic eigenvalues'])}"
    )
    print(
        "  M=(pi/2, pi/2) max |E|: "
        f"{dirac_checks['max_m_abs']:.3e} "
        f"{pass_fail(checks['M-point zero-energy crossing'])}"
    )
    print(
        "  near-M linear slope error: "
        f"{dirac_checks['max_slope_error']:.3e} "
        f"{pass_fail(checks['linear dispersion near M'])}"
    )

    save_band_plot(bands, distances, tick_positions, tick_labels, figure_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        distances=distances,
        bands=bands,
        tick_positions=tick_positions,
        tick_labels=np.array(tick_labels),
        t=t,
    )
    print(f"\nSaved figure: {figure_path}")
    print(f"Saved data: {data_path}")

    if all(checks.values()):
        print("\nMilestone 1 status: PASS")
        return 0

    print("\nMilestone 1 status: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
