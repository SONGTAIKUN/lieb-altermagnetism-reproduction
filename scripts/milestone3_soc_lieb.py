#!/usr/bin/env python3
"""Milestone 3: intrinsic SOC in the paper convention."""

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

from lieb_soc import (  # noqa: E402
    analytic_soc_eigenvalues,
    h_soc_sublattice_k,
    h_spinful_soc_k,
    h_strip_y_spinful,
    nnn_soc_terms,
    strip_edge_weights,
)
from lieb_spinful import spinful_basis_convention  # noqa: E402
from lieb_spinless import assert_hermitian, h0_k, make_high_symmetry_path  # noqa: E402


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def numeric_eigenvalues(hamiltonian: np.ndarray) -> np.ndarray:
    """Return sorted eigenvalues of a Hermitian Hamiltonian."""

    return np.linalg.eigvalsh(hamiltonian)


def validate_bulk_grid(
    t: float,
    lam: float,
    grid_n: int,
    tolerance: float,
) -> dict[str, float | bool]:
    """Validate the paper Eq. (3) SOC term on a bulk momentum grid."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    max_hermiticity_error = 0.0
    max_spin_mixing_abs = 0.0
    max_soc_sign_error = 0.0
    max_analytic_error = 0.0
    max_forbidden_soc_abs = 0.0

    for kx in k_values:
        for ky in k_values:
            h = h_spinful_soc_k(kx, ky, t=t, lam=lam)
            assert_hermitian(h, atol=tolerance)
            max_hermiticity_error = max(
                max_hermiticity_error,
                float(np.max(np.abs(h - h.conj().T))),
            )
            max_spin_mixing_abs = max(
                max_spin_mixing_abs,
                float(max(np.max(np.abs(h[:3, 3:])), np.max(np.abs(h[3:, :3])))),
            )

            h_lambda = h_soc_sublattice_k(kx, ky, lam=lam)
            forbidden = h_lambda.copy()
            forbidden[1, 2] = 0.0
            forbidden[2, 1] = 0.0
            max_forbidden_soc_abs = max(
                max_forbidden_soc_abs,
                float(np.max(np.abs(forbidden))),
            )

            h0 = h0_k(kx, ky, t=t)
            h_up_soc = h[:3, :3] - h0
            h_down_soc = h[3:, 3:] - h0
            max_soc_sign_error = max(
                max_soc_sign_error,
                float(
                    max(
                        np.max(np.abs(h_up_soc - h_lambda)),
                        np.max(np.abs(h_down_soc + h_lambda)),
                    )
                ),
            )

            numerical = numeric_eigenvalues(h)
            analytic = analytic_soc_eigenvalues(kx, ky, t=t, lam=lam)
            max_analytic_error = max(
                max_analytic_error,
                float(np.max(np.abs(numerical - analytic))),
            )

    return {
        "hermitian": max_hermiticity_error <= tolerance,
        "no_spin_mixing": max_spin_mixing_abs <= tolerance,
        "opposite_spin_soc_sign": max_soc_sign_error <= tolerance,
        "soc_only_bc": max_forbidden_soc_abs <= tolerance,
        "analytic_match": max_analytic_error <= tolerance,
        "max_hermiticity_error": max_hermiticity_error,
        "max_spin_mixing_abs": max_spin_mixing_abs,
        "max_soc_sign_error": max_soc_sign_error,
        "max_forbidden_soc_abs": max_forbidden_soc_abs,
        "max_analytic_error": max_analytic_error,
    }


def validate_m_point_gap(t: float, lam: float, tolerance: float) -> dict[str, float | bool]:
    """Validate the SOC gap at the paper M point."""

    kx = np.pi / 2.0
    ky = np.pi / 2.0
    eigs = numeric_eigenvalues(h_spinful_soc_k(kx, ky, t=t, lam=lam))
    expected = np.array(
        [-4.0 * abs(lam), -4.0 * abs(lam), 0.0, 0.0, 4.0 * abs(lam), 4.0 * abs(lam)]
    )
    max_error = float(np.max(np.abs(eigs - expected)))
    positive_gap = float(eigs[4] - eigs[3])
    negative_gap = float(eigs[2] - eigs[1])
    return {
        "m_gap": max_error <= tolerance,
        "max_m_gap_error": max_error,
        "positive_gap": positive_gap,
        "negative_gap": negative_gap,
    }


def compute_bulk_path_bands(
    t: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute SOC bulk bands on the paper Fig. 3(a) path."""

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
        [
            numeric_eigenvalues(h_spinful_soc_k(kx, ky, t=t, lam=lam))
            for kx, ky in path.kpoints
        ]
    )
    return bands, path.distances, path.tick_positions, path.tick_labels


def compute_strip_spectrum(
    t: float,
    lam: float,
    width: int,
    kx_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute y-open strip spectrum and edge weights."""

    kx_values = np.linspace(0.0, np.pi, kx_n)
    spectra = []
    edge_weights = []
    for kx in kx_values:
        h = h_strip_y_spinful(kx, width=width, t=t, lam=lam)
        eigs, vecs = np.linalg.eigh(h)
        spectra.append(eigs)
        edge_weights.append(strip_edge_weights(vecs, width=width, edge_layers=2))
    return kx_values, np.array(spectra), np.array(edge_weights)


def validate_strip_edge_states(
    t: float,
    lam: float,
    width: int,
    tolerance: float,
) -> dict[str, float | bool]:
    """Check for localized finite-energy strip states near kx=pi/4."""

    kx = np.pi / 4.0
    h = h_strip_y_spinful(kx, width=width, t=t, lam=lam)
    assert_hermitian(h, atol=tolerance)
    eigs, vecs = np.linalg.eigh(h)
    weights = strip_edge_weights(vecs, width=width, edge_layers=2)

    in_gap = (np.abs(eigs) > 0.05) & (np.abs(eigs) < 4.0 * abs(lam) - 0.05)
    edge_like = weights > 0.6
    candidates = np.where(in_gap & edge_like)[0]
    max_candidate_edge_weight = float(np.max(weights[candidates])) if len(candidates) else 0.0
    return {
        "strip_hermitian": True,
        "edge_states_found": len(candidates) >= 2,
        "candidate_count": int(len(candidates)),
        "max_candidate_edge_weight": max_candidate_edge_weight,
        "candidate_energies": eigs[candidates],
    }


def save_bulk_plot(
    bands: np.ndarray,
    distances: np.ndarray,
    tick_positions: np.ndarray,
    tick_labels: list[str],
    figure_path: Path,
) -> None:
    """Save SOC bulk band plot."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    display_labels = [
        r"$\Gamma$" if label == "Gamma" else label for label in tick_labels
    ]
    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    for band_index in range(bands.shape[1]):
        ax.plot(distances, bands[:, band_index], color="black", linewidth=1.2)
    for tick in tick_positions:
        ax.axvline(tick, color="0.82", linewidth=0.8)
    ax.axhline(0.0, color="0.55", linewidth=0.8, linestyle=":")
    ax.set_xlim(float(distances[0]), float(distances[-1]))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(display_labels)
    ax.set_ylabel("Energy")
    ax.set_title("Bulk Lieb lattice with intrinsic SOC (paper convention)")
    ax.grid(axis="y", color="0.90", linewidth=0.7)
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def save_strip_plot(
    kx_values: np.ndarray,
    spectra: np.ndarray,
    edge_weights: np.ndarray,
    figure_path: Path,
) -> None:
    """Save strip spectrum colored by edge weight."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    kx_grid = np.repeat(kx_values[:, None], spectra.shape[1], axis=1)
    scatter = ax.scatter(
        kx_grid.ravel(),
        spectra.ravel(),
        c=edge_weights.ravel(),
        s=3.5,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.0,
    )
    ax.set_xlim(float(kx_values[0]), float(kx_values[-1]))
    ax.set_xticks([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, np.pi])
    ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.set_ylabel("Energy")
    ax.set_xlabel(r"$k_x$")
    ax.set_title("Y-open strip with intrinsic SOC")
    ax.grid(axis="y", color="0.90", linewidth=0.7)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("edge weight")
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def print_nnn_table() -> None:
    """Print the Eq. (3) NNN SOC table."""

    print("NNN SOC terms encoded by paper Eq. (3), for H_BC = i lambda sum nu_R exp(i k . R):")
    print("  row col  phase                    R        nu")
    for term in nnn_soc_terms():
        print(
            f"  {term.row_sublattice:>3} {term.col_sublattice:<3} "
            f"{term.phase:<24} {term.displacement!s:<10} {term.nu:+d}"
        )
    print("  Reverse C-B terms are fixed by Hermitian conjugation and have opposite direction factor.")


def main() -> int:
    """Run Milestone 3 validation and plotting."""

    t = 1.0
    lam = 0.4
    grid_n = 51
    strip_width = 40
    strip_kx_n = 181
    tolerance = 1.0e-10
    bulk_figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone3_soc_bulk_bands.png"
    )
    strip_figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone3_soc_strip_edge_states.png"
    )
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone3_soc_results.npz"

    print("Milestone 3: intrinsic SOC on the Lieb lattice")
    print(f"Basis convention: {spinful_basis_convention()}")
    print("Momentum convention: paper kx, ky from Eq. (2)-(3)")
    print("Bulk Hamiltonian: H_up = H0 + H_lambda, H_down = H0 - H_lambda")
    print("No onsite exchange and no chemical potential are included.")
    print(f"Parameters: t = {t}, lambda = {lam}, grid_n = {grid_n}")
    print_nnn_table()

    bulk_bands, distances, tick_positions, tick_labels = compute_bulk_path_bands(
        t=t, lam=lam
    )
    grid_checks = validate_bulk_grid(
        t=t, lam=lam, grid_n=grid_n, tolerance=tolerance
    )
    m_gap_checks = validate_m_point_gap(t=t, lam=lam, tolerance=tolerance)
    strip_checks = validate_strip_edge_states(
        t=t, lam=lam, width=strip_width, tolerance=tolerance
    )
    kx_values, strip_spectra, strip_weights = compute_strip_spectrum(
        t=t, lam=lam, width=strip_width, kx_n=strip_kx_n
    )

    checks = {
        "Hermitian bulk Hamiltonian": bool(grid_checks["hermitian"]),
        "SOC only connects B-C": bool(grid_checks["soc_only_bc"]),
        "no spin mixing": bool(grid_checks["no_spin_mixing"]),
        "opposite SOC sign for opposite spin": bool(
            grid_checks["opposite_spin_soc_sign"]
        ),
        "numeric spectrum matches paper Eq. (6)": bool(
            grid_checks["analytic_match"]
        ),
        "M-point SOC gap matches Eq. (6)": bool(m_gap_checks["m_gap"]),
        "strip edge states found": bool(strip_checks["edge_states_found"]),
    }

    print("\nValidation:")
    print(
        "  Hermiticity max error: "
        f"{grid_checks['max_hermiticity_error']:.3e} "
        f"{pass_fail(checks['Hermitian bulk Hamiltonian'])}"
    )
    print(
        "  forbidden SOC matrix max |H|: "
        f"{grid_checks['max_forbidden_soc_abs']:.3e} "
        f"{pass_fail(checks['SOC only connects B-C'])}"
    )
    print(
        "  spin-mixing block max |H|: "
        f"{grid_checks['max_spin_mixing_abs']:.3e} "
        f"{pass_fail(checks['no spin mixing'])}"
    )
    print(
        "  opposite-spin SOC sign max error: "
        f"{grid_checks['max_soc_sign_error']:.3e} "
        f"{pass_fail(checks['opposite SOC sign for opposite spin'])}"
    )
    print(
        "  numeric vs paper Eq. (6) max |dE|: "
        f"{grid_checks['max_analytic_error']:.3e} "
        f"{pass_fail(checks['numeric spectrum matches paper Eq. (6)'])}"
    )
    print(
        "  M-point eigenvalue max error: "
        f"{m_gap_checks['max_m_gap_error']:.3e} "
        f"{pass_fail(checks['M-point SOC gap matches Eq. (6)'])}"
    )
    print(
        "  M-point positive flat-to-dispersive gap: "
        f"{m_gap_checks['positive_gap']:.3e}"
    )
    print(
        "  strip edge candidates at kx=pi/4: "
        f"{strip_checks['candidate_count']} "
        f"{pass_fail(checks['strip edge states found'])}"
    )
    print(
        "  max candidate edge weight: "
        f"{strip_checks['max_candidate_edge_weight']:.3e}"
    )
    print(
        "  candidate energies: "
        + np.array2string(strip_checks["candidate_energies"], precision=6)
    )

    save_bulk_plot(bulk_bands, distances, tick_positions, tick_labels, bulk_figure_path)
    save_strip_plot(kx_values, strip_spectra, strip_weights, strip_figure_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        bulk_distances=distances,
        bulk_bands=bulk_bands,
        tick_positions=tick_positions,
        tick_labels=np.array(tick_labels),
        strip_kx=kx_values,
        strip_spectra=strip_spectra,
        strip_edge_weights=strip_weights,
        t=t,
        lam=lam,
        strip_width=strip_width,
    )
    print(f"\nSaved bulk figure: {bulk_figure_path}")
    print(f"Saved strip figure: {strip_figure_path}")
    print(f"Saved data: {data_path}")

    if all(checks.values()):
        print("\nMilestone 3 status: PASS")
        return 0

    print("\nMilestone 3 status: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
