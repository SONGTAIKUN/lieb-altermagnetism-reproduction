#!/usr/bin/env python3
"""Milestone 7: tilted open-square geometry and corner modes."""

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

from lieb_finite_tilted import (  # noqa: E402
    build_tilted_site_square_geometry,
    finite_tilted_site_basis_convention,
    h_finite_tilted_site_spinful,
    site_corner_weights,
    spin_x_resolved_site_probabilities,
)
from lieb_spinless import assert_hermitian  # noqa: E402


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def diagonalize_system(
    radius: int,
    boundary_shift: tuple[int, int],
    t: float,
    lam: float,
    m: float,
    in_plane_am: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and diagonalize the finite tilted open-square Hamiltonian."""

    geometry = build_tilted_site_square_geometry(
        radius=radius,
        corner_layers=3,
        boundary_shift=boundary_shift,
    )
    hamiltonian = h_finite_tilted_site_spinful(
        geometry=geometry,
        t=t,
        lam=lam,
        m=m,
        in_plane_am=in_plane_am,
    )
    assert_hermitian(hamiltonian)
    eigs, vecs = np.linalg.eigh(hamiltonian)
    weights = site_corner_weights(vecs, geometry)
    return eigs, vecs, weights


def select_corner_modes(
    eigs: np.ndarray,
    weights: np.ndarray,
    energy_window: tuple[float, float],
    count: int = 4,
) -> np.ndarray:
    """Select the in-gap corner-mode candidates in a target edge gap."""

    low, high = energy_window
    candidate_indices = np.where((eigs >= low) & (eigs <= high))[0]
    if len(candidate_indices) == count:
        return np.sort(candidate_indices)

    target_energy = 0.5 * (low + high)
    if len(candidate_indices) < count:
        candidate_indices = np.argsort(np.abs(eigs - target_energy))[: max(count, 8)]

    scores = weights[candidate_indices] - 0.02 * np.abs(eigs[candidate_indices] - target_energy)
    ranked = candidate_indices[np.argsort(scores)[::-1]]
    selected = np.sort(ranked[:count])
    return selected


def plot_spectrum_window(
    ax: plt.Axes,
    eigs: np.ndarray,
    weights: np.ndarray,
    selected: np.ndarray,
    plot_window: tuple[float, float],
    panel_label: str,
) -> None:
    """Plot a finite spectrum window and highlight selected corner modes."""

    indices = np.arange(len(eigs))
    low, high = plot_window
    mask = (eigs >= low) & (eigs <= high)
    ax.scatter(
        indices[mask],
        eigs[mask],
        s=8,
        c=weights[mask],
        cmap="Greys",
        vmin=0.0,
        vmax=max(0.6, float(np.max(weights[mask])) if np.any(mask) else 0.6),
        linewidths=0.0,
    )
    ax.scatter(
        indices[selected],
        eigs[selected],
        s=36,
        color="#d73027",
        edgecolors="black",
        linewidths=0.35,
        zorder=5,
    )
    ax.axhspan(np.min(eigs[selected]), np.max(eigs[selected]), color="#d73027", alpha=0.08)
    ax.set_xlim(np.min(indices[mask]) - 4 if np.any(mask) else 0, np.max(indices[mask]) + 4 if np.any(mask) else len(eigs))
    ax.set_ylim(low, high)
    ax.set_xlabel("state index")
    ax.set_ylabel(r"$E/t$")
    ax.set_title(panel_label, loc="left", fontweight="bold")
    ax.tick_params(direction="in", top=True, right=True)


def plot_corner_distribution(
    ax: plt.Axes,
    geometry,
    eigvecs: np.ndarray,
    selected: np.ndarray,
    panel_label: str,
) -> None:
    """Plot spin-x-resolved density of selected corner modes."""

    coords = geometry.diagonal_coordinates
    rho_plus, rho_minus = spin_x_resolved_site_probabilities(
        eigvecs,
        selected,
        num_sites=len(geometry.sites),
    )
    scale = max(float(np.max(rho_plus)), float(np.max(rho_minus)), 1.0e-12)

    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=10,
        color="0.86",
        linewidths=0.0,
        zorder=1,
    )
    plus_norm = rho_plus / scale
    minus_norm = rho_minus / scale
    plus_mask = plus_norm > 0.01
    minus_mask = minus_norm > 0.01
    ax.scatter(
        coords[plus_mask, 0],
        coords[plus_mask, 1],
        s=520.0 * plus_norm[plus_mask] ** 1.35 + 5.0,
        color="#d73027",
        alpha=0.66,
        linewidths=0.0,
        label=r"$+s_x$",
        zorder=3,
    )
    ax.scatter(
        coords[minus_mask, 0],
        coords[minus_mask, 1],
        s=520.0 * minus_norm[minus_mask] ** 1.35 + 5.0,
        color="#2c7be5",
        alpha=0.66,
        linewidths=0.0,
        label=r"$-s_x$",
        zorder=2,
    )
    ax.set_aspect("equal", adjustable="box")
    margin = 1.0
    ax.set_xlim(-geometry.radius - margin, geometry.radius + margin)
    ax.set_ylim(-geometry.radius - margin, geometry.radius + margin)
    ax.set_xlabel(r"$u=x+y-\delta_u$")
    ax.set_ylabel(r"$v=x-y-\delta_v$")
    ax.set_title(panel_label, loc="left", fontweight="bold")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, loc="upper right", handletextpad=0.25)


def save_figure(
    geometry,
    eigs_am: np.ndarray,
    vecs_am: np.ndarray,
    weights_am: np.ndarray,
    lower_selected: np.ndarray,
    upper_selected: np.ndarray,
    lower_plot_window: tuple[float, float],
    upper_plot_window: tuple[float, float],
    figure_path: Path,
    pdf_path: Path,
) -> None:
    """Save a Fig. 4(c)-(f)-style reproduction."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 7.0), constrained_layout=True)
    plot_spectrum_window(
        axes[0, 0],
        eigs_am,
        weights_am,
        lower_selected,
        lower_plot_window,
        "(c) lower-gap spectrum",
    )
    plot_corner_distribution(
        axes[0, 1],
        geometry,
        vecs_am,
        lower_selected,
        "(d) lower-gap corner modes",
    )
    plot_spectrum_window(
        axes[1, 0],
        eigs_am,
        weights_am,
        upper_selected,
        upper_plot_window,
        "(e) upper-gap spectrum",
    )
    plot_corner_distribution(
        axes[1, 1],
        geometry,
        vecs_am,
        upper_selected,
        "(f) upper-gap corner modes",
    )

    fig.suptitle(
        r"45$^\circ$ tilted open square with $x$-direction AM",
        fontsize=12,
    )
    fig.savefig(figure_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)


def main() -> int:
    """Run Milestone 7."""

    t = 1.0
    lam = 0.4
    m = 0.1
    radius = 18
    boundary_shift = (1, 1)
    lower_gap_window = (0.210, 0.348)
    upper_gap_window = (1.344, 1.517)
    lower_plot_window = (0.15, 0.48)
    upper_plot_window = (1.24, 1.56)

    geometry = build_tilted_site_square_geometry(
        radius=radius,
        corner_layers=3,
        boundary_shift=boundary_shift,
    )
    figure_path = PROJECT_ROOT / "outputs" / "figures" / "milestone7_figure4cdef_corner_modes.png"
    pdf_path = PROJECT_ROOT / "outputs" / "figures" / "milestone7_figure4cdef_corner_modes.pdf"
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone7_tilted_open_square_corner_modes.npz"

    alias_figure_path = PROJECT_ROOT / "outputs" / "figures" / "figure4cdef_reproduction.png"
    alias_pdf_path = PROJECT_ROOT / "outputs" / "figures" / "figure4cdef_reproduction.pdf"
    alias_data_path = PROJECT_ROOT / "outputs" / "data" / "figure4cdef_reproduction.npz"

    print("Milestone 7: 45-degree tilted open square corner modes")
    print(f"Basis convention: {finite_tilted_site_basis_convention(radius, boundary_shift)}")
    print("Geometry convention: physical u = x + y - shift_u, v = x - y - shift_v, both open")
    print("Hamiltonian: real-space hopping + intrinsic SOC + x-direction AM")
    print("H_Jx = I_cells \\otimes diag(0, m, -m) as the off-diagonal spin block")
    print(f"Parameters: t = {t}, lambda = {lam}, m = J S = {m}, R = {radius}, shift = {boundary_shift}")
    print(f"Number of one-spin sites = {len(geometry.sites)}, matrix dimension = {2 * len(geometry.sites)}")

    eigs_am, vecs_am, weights_am = diagonalize_system(
        radius=radius,
        boundary_shift=boundary_shift,
        t=t,
        lam=lam,
        m=m,
        in_plane_am=True,
    )
    eigs_no_am, vecs_no_am, weights_no_am = diagonalize_system(
        radius=radius,
        boundary_shift=boundary_shift,
        t=t,
        lam=lam,
        m=m,
        in_plane_am=False,
    )

    lower_selected = select_corner_modes(
        eigs_am,
        weights_am,
        energy_window=lower_gap_window,
    )
    upper_selected = select_corner_modes(
        eigs_am,
        weights_am,
        energy_window=upper_gap_window,
    )

    no_am_lower_selected = select_corner_modes(
        eigs_no_am,
        weights_no_am,
        energy_window=lower_gap_window,
    )
    no_am_upper_selected = select_corner_modes(
        eigs_no_am,
        weights_no_am,
        energy_window=upper_gap_window,
    )

    save_figure(
        geometry,
        eigs_am,
        vecs_am,
        weights_am,
        lower_selected,
        upper_selected,
        lower_plot_window,
        upper_plot_window,
        figure_path,
        pdf_path,
    )

    alias_figure_path.write_bytes(figure_path.read_bytes())
    alias_pdf_path.write_bytes(pdf_path.read_bytes())

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        sites=np.array(geometry.sites, dtype=int),
        positions=geometry.positions,
        diagonal_coordinates=geometry.diagonal_coordinates,
        corner_mask=geometry.corner_mask,
        eigs_am=eigs_am,
        weights_am=weights_am,
        eigs_no_am=eigs_no_am,
        weights_no_am=weights_no_am,
        lower_selected=lower_selected,
        upper_selected=upper_selected,
        no_am_lower_selected=no_am_lower_selected,
        no_am_upper_selected=no_am_upper_selected,
        t=t,
        lam=lam,
        m=m,
        radius=radius,
        boundary_shift=np.array(boundary_shift, dtype=int),
        lower_gap_window=np.array(lower_gap_window),
        upper_gap_window=np.array(upper_gap_window),
    )
    alias_data_path.write_bytes(data_path.read_bytes())

    lower_corner_weight = float(np.mean(weights_am[lower_selected]))
    upper_corner_weight = float(np.mean(weights_am[upper_selected]))
    no_am_lower_corner_weight = float(np.mean(weights_no_am[no_am_lower_selected]))
    no_am_upper_corner_weight = float(np.mean(weights_no_am[no_am_upper_selected]))

    lower_candidate_count = int(
        np.sum((eigs_am >= lower_gap_window[0]) & (eigs_am <= lower_gap_window[1]))
    )
    upper_candidate_count = int(
        np.sum((eigs_am >= upper_gap_window[0]) & (eigs_am <= upper_gap_window[1]))
    )
    no_am_lower_candidate_count = int(
        np.sum((eigs_no_am >= lower_gap_window[0]) & (eigs_no_am <= lower_gap_window[1]))
    )
    no_am_upper_candidate_count = int(
        np.sum((eigs_no_am >= upper_gap_window[0]) & (eigs_no_am <= upper_gap_window[1]))
    )

    lower_pass = lower_candidate_count == 4 and lower_corner_weight > 0.20
    upper_pass = upper_candidate_count == 4 and upper_corner_weight > 0.18
    comparison_pass = no_am_lower_candidate_count != 4 or no_am_upper_candidate_count != 4

    print("\nValidation:")
    print(
        "  lower-gap selected energies: "
        + np.array2string(eigs_am[lower_selected], precision=6)
    )
    print(
        "  lower-gap corner weights: "
        + np.array2string(weights_am[lower_selected], precision=4)
        + f", mean = {lower_corner_weight:.4f}, in-gap count = {lower_candidate_count} "
        f"{pass_fail(lower_pass)}"
    )
    print(
        "  upper-gap selected energies: "
        + np.array2string(eigs_am[upper_selected], precision=6)
    )
    print(
        "  upper-gap corner weights: "
        + np.array2string(weights_am[upper_selected], precision=4)
        + f", mean = {upper_corner_weight:.4f}, in-gap count = {upper_candidate_count} "
        f"{pass_fail(upper_pass)}"
    )
    print(
        "  no-AM comparison: "
        f"lower in-gap count = {no_am_lower_candidate_count}, "
        f"upper in-gap count = {no_am_upper_candidate_count}; "
        f"fallback mean corner weights lower = {no_am_lower_corner_weight:.4f}, "
        f"upper = {no_am_upper_corner_weight:.4f} "
        f"{pass_fail(comparison_pass)}"
    )

    print(f"\nSaved figure: {figure_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved data: {data_path}")
    print(f"Saved aliases: {alias_figure_path}, {alias_pdf_path}, {alias_data_path}")

    if lower_pass and upper_pass:
        print("\nMilestone 7 status: PASS")
        return 0
    print("\nMilestone 7 status: NEEDS REVIEW")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
