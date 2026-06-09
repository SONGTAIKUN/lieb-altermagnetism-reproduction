#!/usr/bin/env python3
"""Milestone 6: 45-degree tilted strip and in-plane AM edge gap."""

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

from lieb_spinless import assert_hermitian  # noqa: E402
from lieb_tilted_strip import (  # noqa: E402
    h_tilted45_spinful,
    tilted45_basis_convention,
    tilted45_edge_weights,
)


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def compute_spectrum(
    k_values: np.ndarray,
    width: int,
    t: float,
    lam: float,
    m: float,
    in_plane_am: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tilted-strip spectra and edge weights."""

    spectra = []
    edge_weights = []
    for k_parallel in k_values:
        hamiltonian = h_tilted45_spinful(
            k_parallel=k_parallel,
            width=width,
            t=t,
            lam=lam,
            m=m,
            in_plane_am=in_plane_am,
        )
        eigs, vecs = np.linalg.eigh(hamiltonian)
        spectra.append(eigs)
        edge_weights.append(tilted45_edge_weights(vecs, width=width, edge_layers=2))
    return np.array(spectra), np.array(edge_weights)


def edge_energies_in_window(
    k_parallel: float,
    width: int,
    t: float,
    lam: float,
    m: float,
    in_plane_am: bool,
    energy_window: tuple[float, float],
    edge_threshold: float,
) -> np.ndarray:
    """Return edge-like eigenvalues inside an energy window at fixed k."""

    hamiltonian = h_tilted45_spinful(
        k_parallel=k_parallel,
        width=width,
        t=t,
        lam=lam,
        m=m,
        in_plane_am=in_plane_am,
    )
    assert_hermitian(hamiltonian)
    eigs, vecs = np.linalg.eigh(hamiltonian)
    weights = tilted45_edge_weights(vecs, width=width, edge_layers=2)
    low, high = energy_window
    mask = (eigs > low) & (eigs < high) & (weights > edge_threshold)
    return eigs[mask]


def gap_from_edge_energies(energies: np.ndarray) -> float:
    """Return the gap between the upper and lower edge branches."""

    if len(energies) < 2:
        return 0.0
    return float(np.max(energies) - np.min(energies))


def validate_edge_gaps(
    width: int,
    t: float,
    lam: float,
    m: float,
) -> dict[str, float | bool | np.ndarray]:
    """Validate that x-AM opens edge gaps at k=0 and k=pi."""

    edge_threshold = 0.5
    windows = {
        "k0_upper": (1.0, 1.8),
        "kpi_lower": (0.05, 0.6),
    }
    k0_no_am = edge_energies_in_window(
        0.0, width, t, lam, m, False, windows["k0_upper"], edge_threshold
    )
    k0_am = edge_energies_in_window(
        0.0, width, t, lam, m, True, windows["k0_upper"], edge_threshold
    )
    kpi_no_am = edge_energies_in_window(
        np.pi, width, t, lam, m, False, windows["kpi_lower"], edge_threshold
    )
    kpi_am = edge_energies_in_window(
        np.pi, width, t, lam, m, True, windows["kpi_lower"], edge_threshold
    )

    k0_gap_no_am = gap_from_edge_energies(k0_no_am)
    k0_gap_am = gap_from_edge_energies(k0_am)
    kpi_gap_no_am = gap_from_edge_energies(kpi_no_am)
    kpi_gap_am = gap_from_edge_energies(kpi_am)

    # Paper Eq. (10) gives 2 J S sqrt(a^2 + b^2) for the avoided crossing.
    expected_k0_gap = 2.0 * m * np.sqrt(0.8211**2 + (-0.2707) ** 2)
    expected_kpi_gap = 2.0 * m * np.sqrt(0.6624**2 + 0.2275**2)

    return {
        "k0_no_am_energies": k0_no_am,
        "k0_am_energies": k0_am,
        "kpi_no_am_energies": kpi_no_am,
        "kpi_am_energies": kpi_am,
        "k0_gap_no_am": k0_gap_no_am,
        "k0_gap_am": k0_gap_am,
        "kpi_gap_no_am": kpi_gap_no_am,
        "kpi_gap_am": kpi_gap_am,
        "expected_k0_gap": float(expected_k0_gap),
        "expected_kpi_gap": float(expected_kpi_gap),
        "k0_gap_opened": k0_gap_am > 0.05 and k0_gap_am > k0_gap_no_am + 0.05,
        "kpi_gap_opened": kpi_gap_am > 0.05 and kpi_gap_am > kpi_gap_no_am + 0.05,
    }


def save_figure4b_plot(
    k_values: np.ndarray,
    spectra_no_am: np.ndarray,
    spectra_am: np.ndarray,
    figure_path: Path,
    pdf_path: Path,
) -> None:
    """Save a Fig. 4(b)-style tilted strip spectrum."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    k_grid = np.repeat(k_values[:, None], spectra_no_am.shape[1], axis=1)

    fig, ax = plt.subplots(figsize=(4.2, 3.5), constrained_layout=True)
    positive_no_am = (spectra_no_am >= 0.0) & (spectra_no_am <= 2.05)
    positive_am = (spectra_am >= 0.0) & (spectra_am <= 2.05)
    ax.scatter(
        k_grid[positive_no_am],
        spectra_no_am[positive_no_am],
        s=2.2,
        color="#6aa0e8",
        alpha=0.62,
        linewidths=0.0,
        label="without AM",
    )
    ax.scatter(
        k_grid[positive_am],
        spectra_am[positive_am],
        s=2.2,
        color="#d73027",
        alpha=0.62,
        linewidths=0.0,
        label="with x-AM",
    )
    ax.axvline(np.pi, color="0.25", linestyle=":", linewidth=0.8)
    ax.set_xlim(0.0, 2.0 * np.pi)
    ax.set_ylim(0.0, 2.05)
    ax.set_xticks([0.0, np.pi, 2.0 * np.pi])
    ax.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$E/t$")
    ax.set_title(r"45$^\circ$ tilted strip")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, loc="upper right", markerscale=3.0)
    fig.savefig(figure_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)


def main() -> int:
    """Run Milestone 6."""

    t = 1.0
    lam = 0.4
    m = 0.1
    width = 32
    k_values = np.linspace(0.0, 2.0 * np.pi, 241)
    figure_path = PROJECT_ROOT / "outputs" / "figures" / "milestone6_figure4b_tilted_strip.png"
    pdf_path = PROJECT_ROOT / "outputs" / "figures" / "milestone6_figure4b_tilted_strip.pdf"
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone6_tilted_strip_results.npz"

    print("Milestone 6: 45-degree tilted strip edge gap")
    print(f"Basis convention: {tilted45_basis_convention(width)}")
    print("Geometry convention: periodic direction p=(1,-1), open layer ell=n+m")
    print("Hamiltonian: without AM = hopping + SOC; with AM = x-direction H_Jx")
    print("H_Jx = diag(0, m, -m, ...) as off-diagonal spin block")
    print(f"Parameters: t = {t}, lambda = {lam}, m = J S = {m}, width = {width}")

    spectra_no_am, edge_no_am = compute_spectrum(
        k_values=k_values,
        width=width,
        t=t,
        lam=lam,
        m=m,
        in_plane_am=False,
    )
    spectra_am, edge_am = compute_spectrum(
        k_values=k_values,
        width=width,
        t=t,
        lam=lam,
        m=m,
        in_plane_am=True,
    )
    checks = validate_edge_gaps(width=width, t=t, lam=lam, m=m)
    save_figure4b_plot(k_values, spectra_no_am, spectra_am, figure_path, pdf_path)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        k_values=k_values,
        spectra_no_am=spectra_no_am,
        edge_weights_no_am=edge_no_am,
        spectra_am=spectra_am,
        edge_weights_am=edge_am,
        t=t,
        lam=lam,
        m=m,
        width=width,
        **checks,
    )

    print("\nValidation:")
    print(
        "  k=0 no-AM edge energies: "
        + np.array2string(checks["k0_no_am_energies"], precision=6)
    )
    print(
        "  k=0 x-AM edge energies: "
        + np.array2string(checks["k0_am_energies"], precision=6)
    )
    print(
        "  k=0 edge gap: "
        f"no AM = {checks['k0_gap_no_am']:.6f}, "
        f"x-AM = {checks['k0_gap_am']:.6f}, "
        f"effective-model estimate = {checks['expected_k0_gap']:.6f} "
        f"{pass_fail(bool(checks['k0_gap_opened']))}"
    )
    print(
        "  k=pi no-AM edge energies: "
        + np.array2string(checks["kpi_no_am_energies"], precision=6)
    )
    print(
        "  k=pi x-AM edge energies: "
        + np.array2string(checks["kpi_am_energies"], precision=6)
    )
    print(
        "  k=pi edge gap: "
        f"no AM = {checks['kpi_gap_no_am']:.6f}, "
        f"x-AM = {checks['kpi_gap_am']:.6f}, "
        f"effective-model estimate = {checks['expected_kpi_gap']:.6f} "
        f"{pass_fail(bool(checks['kpi_gap_opened']))}"
    )

    print(f"\nSaved figure: {figure_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved data: {data_path}")

    if bool(checks["k0_gap_opened"]) and bool(checks["kpi_gap_opened"]):
        print("\nMilestone 6 status: PASS")
        return 0
    print("\nMilestone 6 status: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
