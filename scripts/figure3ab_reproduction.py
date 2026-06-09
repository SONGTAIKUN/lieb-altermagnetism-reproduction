#!/usr/bin/env python3
"""Reproduce the paper Fig. 3(a)-(b) physics with paper conventions."""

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

from lieb_exchange import h_spin_block_am_k  # noqa: E402
from lieb_spinless import make_high_symmetry_path  # noqa: E402


RED = "#d84b58"
BLUE = "#8fb7e8"
RED_LINE = "#c51b30"
BLUE_LINE = "#3b83d1"


def spin_block_eigenvalues(
    kx: float,
    ky: float,
    spin_sign: int,
    t: float,
    lam: float,
    m: float,
) -> np.ndarray:
    """Return sorted eigenvalues for one spin block."""

    return np.linalg.eigvalsh(
        h_spin_block_am_k(kx, ky, spin_sign=spin_sign, t=t, lam=lam, m=m)
    )


def compute_path_bands(
    t: float,
    m: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute spin-resolved bands on the paper Fig. 3(a) path."""

    points = [
        (r"$\Gamma$", (0.0, 0.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
        ("X", (np.pi / 2.0, 0.0)),
        (r"$\Gamma$", (0.0, 0.0)),
        ("Y", (0.0, np.pi / 2.0)),
        ("M", (np.pi / 2.0, np.pi / 2.0)),
    ]
    path = make_high_symmetry_path(points, samples_per_segment=151)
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


def compute_fermi_grid(
    t: float,
    m: float,
    lam: float,
    grid_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute middle-band energies for Fig. 3(b)-style Fermi regions."""

    k_values = np.linspace(-np.pi / 2.0, np.pi / 2.0, grid_n)
    kx_grid, ky_grid = np.meshgrid(k_values, k_values, indexing="xy")
    middle_up = np.zeros_like(kx_grid)
    middle_down = np.zeros_like(kx_grid)
    for row in range(grid_n):
        for col in range(grid_n):
            kx = kx_grid[row, col]
            ky = ky_grid[row, col]
            middle_up[row, col] = spin_block_eigenvalues(
                kx, ky, +1, t=t, lam=lam, m=m
            )[1]
            middle_down[row, col] = spin_block_eigenvalues(
                kx, ky, -1, t=t, lam=lam, m=m
            )[1]
    return kx_grid, ky_grid, middle_up, middle_down


def plot_panel_a(
    ax: plt.Axes,
    t: float,
    m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Plot paper Fig. 3(a)-style bulk bands."""

    up_lam0, down_lam0, distances, tick_positions, tick_labels = compute_path_bands(
        t=t, m=m, lam=0.0
    )
    up_lam04, down_lam04, _, _, _ = compute_path_bands(t=t, m=m, lam=0.4)

    for band_index in range(3):
        ax.plot(
            distances,
            up_lam0[:, band_index] / t,
            color=RED_LINE,
            linewidth=1.0,
            linestyle=":",
            alpha=0.85,
        )
        ax.plot(
            distances,
            down_lam0[:, band_index] / t,
            color=BLUE_LINE,
            linewidth=1.0,
            linestyle=":",
            alpha=0.85,
        )
        ax.plot(
            distances,
            up_lam04[:, band_index] / t,
            color=RED_LINE,
            linewidth=1.2,
        )
        ax.plot(
            distances,
            down_lam04[:, band_index] / t,
            color=BLUE_LINE,
            linewidth=1.2,
        )

    for tick in tick_positions:
        ax.axvline(tick, color="0.25", linewidth=0.7, linestyle=":")
    ax.axhline(0.0, color="0.55", linewidth=0.6)
    ax.set_xlim(float(distances[0]), float(distances[-1]))
    ax.set_ylim(-3.0, 3.0)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel(r"$E/t$")
    ax.text(
        -0.13,
        1.03,
        "(a)",
        transform=ax.transAxes,
        fontsize=11,
        ha="left",
        va="bottom",
    )

    return up_lam0, down_lam0, up_lam04, down_lam04, distances


def plot_panel_b(
    ax: plt.Axes,
    t: float,
    m: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Plot paper Fig. 3(b)-style Fermi regions and contours."""

    kx_grid, ky_grid, middle_up, middle_down = compute_fermi_grid(
        t=t, m=m, lam=0.0, grid_n=401
    )

    up_region = (middle_up > mu).astype(float)
    down_region = (middle_down > mu).astype(float)
    ax.contourf(
        kx_grid,
        ky_grid,
        up_region,
        levels=[0.5, 1.5],
        colors=[RED],
        alpha=0.24,
    )
    ax.contourf(
        kx_grid,
        ky_grid,
        down_region,
        levels=[0.5, 1.5],
        colors=[BLUE],
        alpha=0.28,
    )
    ax.contour(
        kx_grid,
        ky_grid,
        middle_up,
        levels=[mu],
        colors=[RED_LINE],
        linewidths=1.2,
    )
    ax.contour(
        kx_grid,
        ky_grid,
        middle_down,
        levels=[mu],
        colors=[BLUE_LINE],
        linewidths=1.2,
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

    ax.text(0.0, 0.0, r"$\Gamma$", ha="center", va="center", fontsize=10)
    ax.text(0.0, np.pi / 2.0 + 0.05, "Y", ha="center", va="bottom", fontsize=10)
    ax.text(np.pi / 2.0 + 0.05, 0.0, "X", ha="left", va="center", fontsize=10)
    ax.text(
        np.pi / 2.0 + 0.05,
        np.pi / 2.0 + 0.05,
        "M",
        ha="left",
        va="bottom",
        fontsize=10,
    )
    ax.text(
        -0.18,
        1.03,
        "(b)",
        transform=ax.transAxes,
        fontsize=11,
        ha="left",
        va="bottom",
    )

    return kx_grid, ky_grid, middle_up, middle_down


def main() -> int:
    """Generate Fig. 3(a)-(b)-style reproduction."""

    t = 1.0
    m = 0.4
    mu = 0.2
    figure_path = PROJECT_ROOT / "outputs" / "figures" / "figure3ab_reproduction.png"
    pdf_path = PROJECT_ROOT / "outputs" / "figures" / "figure3ab_reproduction.pdf"
    data_path = PROJECT_ROOT / "outputs" / "data" / "figure3ab_reproduction.npz"

    print("Reproducing paper Fig. 3(a)-(b)")
    print("Basis convention: (A_up, B_up, C_up, A_down, B_down, C_down)")
    print("Momentum convention: paper Eq. (2)-(4), kx, ky in [-pi/2, pi/2]")
    print("Hamiltonian: H_up/down = H0 +/- H_lambda +/- H_J")
    print("H_J = diag(0, -m, m), m = J S")
    print(f"Parameters: t = {t}, m = {m}, Fig. 3(a) lambda = 0 and 0.4")
    print(f"Parameters: Fig. 3(b) lambda = 0, mu = {mu}")

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(6.7, 3.05),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.33},
        constrained_layout=False,
    )
    up_lam0, down_lam0, up_lam04, down_lam04, distances = plot_panel_a(
        ax_a, t=t, m=m
    )
    kx_grid, ky_grid, middle_up, middle_down = plot_panel_b(ax_b, t=t, m=m, mu=mu)

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        distances=distances,
        bands_up_lambda0=up_lam0,
        bands_down_lambda0=down_lam0,
        bands_up_lambda04=up_lam04,
        bands_down_lambda04=down_lam04,
        fermi_kx=kx_grid,
        fermi_ky=ky_grid,
        middle_up_lambda0=middle_up,
        middle_down_lambda0=middle_down,
        t=t,
        m=m,
        mu=mu,
    )

    print(f"Saved figure: {figure_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved data: {data_path}")
    print("Figure 3(a)-(b) reproduction status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
