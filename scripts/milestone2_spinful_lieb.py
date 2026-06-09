#!/usr/bin/env python3
"""Milestone 2: spinful extension without SOC or altermagnetism."""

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

from lieb_spinful import (  # noqa: E402
    analytic_spinful_eigenvalues,
    h_spinful_k,
    spinful_basis_convention,
)
from lieb_spinless import (  # noqa: E402
    assert_hermitian,
    eigen_solver_name,
    make_high_symmetry_path,
    numeric_eigenvalues,
)


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def spinful_numeric_eigenvalues(kx: float, ky: float, t: float = 1.0) -> np.ndarray:
    """Return sorted numerical spinful eigenvalues."""

    return np.linalg.eigvalsh(h_spinful_k(kx, ky, t=t))


def validate_grid(t: float, grid_n: int, tolerance: float) -> dict[str, float | bool]:
    """Validate spinful extension on the paper Brillouin-zone grid."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    max_hermiticity_error = 0.0
    max_spin_mixing_abs = 0.0
    max_block_difference = 0.0
    max_spinless_copy_error = 0.0
    max_analytic_error = 0.0
    max_pair_splitting = 0.0

    for kx in k_values:
        for ky in k_values:
            hamiltonian = h_spinful_k(kx, ky, t=t)
            assert_hermitian(hamiltonian, atol=tolerance)

            h_up = hamiltonian[:3, :3]
            h_down = hamiltonian[3:, 3:]
            h_up_down = hamiltonian[:3, 3:]
            h_down_up = hamiltonian[3:, :3]

            max_hermiticity_error = max(
                max_hermiticity_error,
                float(np.max(np.abs(hamiltonian - hamiltonian.conj().T))),
            )
            max_spin_mixing_abs = max(
                max_spin_mixing_abs,
                float(max(np.max(np.abs(h_up_down)), np.max(np.abs(h_down_up)))),
            )
            max_block_difference = max(
                max_block_difference,
                float(np.max(np.abs(h_up - h_down))),
            )

            spinless = numeric_eigenvalues(kx, ky, t=t)
            spinful = spinful_numeric_eigenvalues(kx, ky, t=t)
            analytic = analytic_spinful_eigenvalues(kx, ky, t=t)
            expected = np.repeat(spinless, 2)

            max_spinless_copy_error = max(
                max_spinless_copy_error,
                float(np.max(np.abs(spinful - expected))),
            )
            max_analytic_error = max(
                max_analytic_error,
                float(np.max(np.abs(spinful - analytic))),
            )
            pair_splittings = [
                abs(spinful[0] - spinful[1]),
                abs(spinful[2] - spinful[3]),
                abs(spinful[4] - spinful[5]),
            ]
            max_pair_splitting = max(max_pair_splitting, float(max(pair_splittings)))

    return {
        "hermitian": max_hermiticity_error <= tolerance,
        "no_spin_mixing": max_spin_mixing_abs <= tolerance,
        "blocks_identical": max_block_difference <= tolerance,
        "spinless_copy": max_spinless_copy_error <= tolerance,
        "analytic_match": max_analytic_error <= tolerance,
        "double_degenerate": max_pair_splitting <= tolerance,
        "max_hermiticity_error": max_hermiticity_error,
        "max_spin_mixing_abs": max_spin_mixing_abs,
        "max_block_difference": max_block_difference,
        "max_spinless_copy_error": max_spinless_copy_error,
        "max_analytic_error": max_analytic_error,
        "max_pair_splitting": max_pair_splitting,
    }


def compute_path_bands(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute spinful bands on the paper Fig. 3(a) path."""

    points = [
        ("Gamma", (0.0, 0.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
        ("X", (np.pi / 2.0, 0.0)),
        ("Gamma", (0.0, 0.0)),
        ("Y", (0.0, np.pi / 2.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
    ]
    path = make_high_symmetry_path(points, samples_per_segment=121)
    bands = np.array(
        [spinful_numeric_eigenvalues(kx, ky, t=t) for kx, ky in path.kpoints]
    )
    return bands, path.distances, path.tick_positions, path.tick_labels


def save_band_plot(
    bands: np.ndarray,
    distances: np.ndarray,
    tick_positions: np.ndarray,
    tick_labels: list[str],
    figure_path: Path,
) -> None:
    """Save the Milestone 2 spinful band-structure figure."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    display_labels = [
        r"$\Gamma$" if label == "Gamma" else label for label in tick_labels
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    for band_index in range(bands.shape[1]):
        linestyle = "-" if band_index % 2 == 0 else "--"
        ax.plot(
            distances,
            bands[:, band_index],
            color="black",
            linewidth=1.2,
            linestyle=linestyle,
            alpha=0.95,
        )

    for tick in tick_positions:
        ax.axvline(tick, color="0.82", linewidth=0.8)
    ax.axhline(0.0, color="0.55", linewidth=0.8, linestyle=":")
    ax.set_xlim(float(distances[0]), float(distances[-1]))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(display_labels)
    ax.set_ylabel("Energy")
    ax.set_title("Spinful Lieb lattice without SOC or AM (paper convention)")
    ax.grid(axis="y", color="0.90", linewidth=0.7)
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def main() -> int:
    """Run Milestone 2 validation and plotting."""

    t = 1.0
    grid_n = 51
    tolerance = 1.0e-10
    figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone2_spinful_lieb_bands.png"
    )
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone2_spinful_lieb_bands.npz"

    print("Milestone 2: spinful nearest-neighbor Lieb lattice")
    print(f"Basis convention: {spinful_basis_convention()}")
    print("Paper spin-resolved basis: Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T")
    print("Momentum convention: paper kx, ky from Eq. (2); BZ shown as [-pi/2, pi/2]")
    print("Boundary convention: periodic in x and y; bulk Bloch Hamiltonian")
    print("Hamiltonian:")
    print("  H_spinful(k) = diag(H0(k), H0(k))")
    print("  H0(k) is paper Eq. (2), with no SOC, AM, or chemical potential")
    print(f"Eigenvalue solver: numpy.linalg.eigvalsh")
    print(f"Spinless solver used for comparison: {eigen_solver_name()}")
    print(f"Parameters: t = {t}, grid_n = {grid_n}, tolerance = {tolerance:.1e}")

    bands, distances, tick_positions, tick_labels = compute_path_bands(t=t)
    grid_checks = validate_grid(t=t, grid_n=grid_n, tolerance=tolerance)

    six_bands = bands.shape[1] == 6
    checks = {
        "six bands": six_bands,
        "Hermitian H_spinful(k)": bool(grid_checks["hermitian"]),
        "no spin mixing": bool(grid_checks["no_spin_mixing"]),
        "spin-up and spin-down blocks identical": bool(
            grid_checks["blocks_identical"]
        ),
        "spinful bands are two spinless copies": bool(
            grid_checks["spinless_copy"]
        ),
        "numeric eigenvalues match analytic double spectrum": bool(
            grid_checks["analytic_match"]
        ),
        "each band is twofold degenerate": bool(
            grid_checks["double_degenerate"]
        ),
    }

    print("\nValidation:")
    print(f"  six bands: {pass_fail(checks['six bands'])}")
    print(
        "  Hermiticity max error: "
        f"{grid_checks['max_hermiticity_error']:.3e} "
        f"{pass_fail(checks['Hermitian H_spinful(k)'])}"
    )
    print(
        "  spin-mixing block max |H|: "
        f"{grid_checks['max_spin_mixing_abs']:.3e} "
        f"{pass_fail(checks['no spin mixing'])}"
    )
    print(
        "  spin block max difference: "
        f"{grid_checks['max_block_difference']:.3e} "
        f"{pass_fail(checks['spin-up and spin-down blocks identical'])}"
    )
    print(
        "  spinful vs two spinless copies max |dE|: "
        f"{grid_checks['max_spinless_copy_error']:.3e} "
        f"{pass_fail(checks['spinful bands are two spinless copies'])}"
    )
    print(
        "  numeric vs analytic doubled spectrum max |dE|: "
        f"{grid_checks['max_analytic_error']:.3e} "
        f"{pass_fail(checks['numeric eigenvalues match analytic double spectrum'])}"
    )
    print(
        "  max pair splitting: "
        f"{grid_checks['max_pair_splitting']:.3e} "
        f"{pass_fail(checks['each band is twofold degenerate'])}"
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
        print("\nMilestone 2 status: PASS")
        return 0

    print("\nMilestone 2 status: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
