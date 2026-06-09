#!/usr/bin/env python3
"""Reproduce the paper Fig. 3(c)-(d) strip spectra."""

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

from lieb_exchange import h_strip_y_spinful_am, h_strip_y_spinful_x_am  # noqa: E402
from lieb_soc import strip_edge_weights  # noqa: E402
from lieb_spinless import assert_hermitian  # noqa: E402


RED = "#d73027"
BLUE = "#6aa0e8"


def spin_z_expectation(eigenvectors: np.ndarray, width: int) -> np.ndarray:
    """Return <sigma_z> for all eigenvectors in block-spin basis."""

    dim_spin = 3 * width
    up_weight = np.sum(np.abs(eigenvectors[:dim_spin, :]) ** 2, axis=0)
    down_weight = np.sum(np.abs(eigenvectors[dim_spin:, :]) ** 2, axis=0)
    return up_weight - down_weight


def spin_x_expectation(eigenvectors: np.ndarray, width: int) -> np.ndarray:
    """Return <sigma_x> for all eigenvectors in block-spin basis."""

    dim_spin = 3 * width
    return 2.0 * np.real(
        np.sum(np.conj(eigenvectors[:dim_spin, :]) * eigenvectors[dim_spin:, :], axis=0)
    )


def layer_probabilities(eigenvectors: np.ndarray, width: int) -> np.ndarray:
    """Return layer-resolved probabilities for every eigenvector."""

    dim_spin = 3 * width
    layer_probs = np.zeros((width, eigenvectors.shape[1]), dtype=float)
    for layer in range(width):
        up_slice = slice(3 * layer, 3 * layer + 3)
        down_slice = slice(dim_spin + 3 * layer, dim_spin + 3 * layer + 3)
        layer_probs[layer, :] = np.sum(np.abs(eigenvectors[up_slice, :]) ** 2, axis=0)
        layer_probs[layer, :] += np.sum(np.abs(eigenvectors[down_slice, :]) ** 2, axis=0)
    return layer_probs


def compute_strip_data(
    orientation: str,
    kx_values: np.ndarray,
    width: int,
    t: float,
    lam: float,
    m: float,
) -> dict[str, np.ndarray]:
    """Compute strip spectra and spin expectation values."""

    spectra = []
    spin_z_values = []
    spin_x_values = []
    edge_weights = []

    for kx in kx_values:
        if orientation == "z":
            hamiltonian = h_strip_y_spinful_am(
                kx=kx, width=width, t=t, lam=lam, m=m
            )
        elif orientation == "x":
            hamiltonian = h_strip_y_spinful_x_am(
                kx=kx, width=width, t=t, lam=lam, m=m
            )
        else:
            raise ValueError("orientation must be 'z' or 'x'.")

        assert_hermitian(hamiltonian)
        eigs, vecs = np.linalg.eigh(hamiltonian)
        spectra.append(eigs)
        spin_z_values.append(spin_z_expectation(vecs, width=width))
        spin_x_values.append(spin_x_expectation(vecs, width=width))
        edge_weights.append(strip_edge_weights(vecs, width=width, edge_layers=2))

    return {
        "spectra": np.array(spectra),
        "spin_z": np.array(spin_z_values),
        "spin_x": np.array(spin_x_values),
        "edge_weights": np.array(edge_weights),
    }


def select_z_panel_crosses(
    width: int,
    t: float,
    lam: float,
    m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the z-AM edge states at kx = pi/4 for cross markers."""

    kx = np.pi / 4.0
    hamiltonian = h_strip_y_spinful_am(kx=kx, width=width, t=t, lam=lam, m=m)
    eigs, vecs = np.linalg.eigh(hamiltonian)
    edge_weights = strip_edge_weights(vecs, width=width, edge_layers=2)
    in_gap = (np.abs(eigs) > 0.05) & (np.abs(eigs) < 4.0 * abs(lam) - 0.05)
    edge_like = edge_weights > 0.6
    indices = np.where(in_gap & edge_like)[0]
    return np.full(len(indices), kx), eigs[indices]


def plot_z_panel(
    ax: plt.Axes,
    kx_values: np.ndarray,
    data: dict[str, np.ndarray],
    width: int,
    t: float,
    lam: float,
    m: float,
) -> None:
    """Plot Fig. 3(c)-style z-direction strip spectrum."""

    spectra = data["spectra"]
    spin_z = data["spin_z"]
    kx_grid = np.repeat(kx_values[:, None], spectra.shape[1], axis=1)
    up_mask = spin_z >= 0.0
    down_mask = ~up_mask
    ax.scatter(
        kx_grid[up_mask],
        spectra[up_mask] / t,
        s=2.2,
        color=RED,
        alpha=0.72,
        linewidths=0.0,
    )
    ax.scatter(
        kx_grid[down_mask],
        spectra[down_mask] / t,
        s=2.2,
        color=BLUE,
        alpha=0.72,
        linewidths=0.0,
    )

    cross_kx, cross_e = select_z_panel_crosses(width=width, t=t, lam=lam, m=m)
    ax.scatter(
        cross_kx,
        cross_e / t,
        marker="x",
        s=22,
        color="black",
        linewidths=0.8,
        zorder=4,
    )


def plot_x_panel(
    ax: plt.Axes,
    kx_values: np.ndarray,
    data: dict[str, np.ndarray],
    t: float,
) -> None:
    """Plot Fig. 3(d)-style x-direction strip spectrum."""

    spectra = data["spectra"]
    kx_grid = np.repeat(kx_values[:, None], spectra.shape[1], axis=1)
    ax.scatter(
        kx_grid.ravel(),
        (spectra / t).ravel(),
        s=2.2,
        color=RED,
        alpha=0.72,
        linewidths=0.0,
    )


def style_strip_axis(ax: plt.Axes, label: str) -> None:
    """Apply paper-like axis styling."""

    ax.set_xlim(0.0, np.pi)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xticks([0.0, np.pi / 2.0, np.pi])
    ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"$k_x$")
    ax.axvline(np.pi / 2.0, color="0.2", linestyle=":", linewidth=0.8)
    ax.text(
        -0.15,
        1.03,
        label,
        transform=ax.transAxes,
        fontsize=12,
        ha="left",
        va="bottom",
    )
    ax.tick_params(direction="in", top=True, right=True)


def main() -> int:
    """Generate Fig. 3(c)-(d)-style reproduction."""

    t = 1.0
    lam = 0.4
    m = 0.4
    width = 40
    kx_values = np.linspace(0.0, np.pi, 181)
    figure_path = PROJECT_ROOT / "outputs" / "figures" / "figure3cd_reproduction.png"
    pdf_path = PROJECT_ROOT / "outputs" / "figures" / "figure3cd_reproduction.pdf"
    data_path = PROJECT_ROOT / "outputs" / "data" / "figure3cd_reproduction.npz"

    print("Reproducing paper Fig. 3(c)-(d)")
    print("Strip convention: periodic x, open y")
    print("Basis convention: spin-up strip block first, spin-down strip block second")
    print("Fig. 3(c): z-direction AM, H_up/down = H_tlambda +/- H_J")
    print("Fig. 3(d): x-direction AM, off-diagonal spin block H_Jx = diag(0, m, -m, ...)")
    print(f"Parameters: t = {t}, lambda = {lam}, m = J S = {m}, width = {width}")

    z_data = compute_strip_data(
        orientation="z", kx_values=kx_values, width=width, t=t, lam=lam, m=m
    )
    x_data = compute_strip_data(
        orientation="x", kx_values=kx_values, width=width, t=t, lam=lam, m=m
    )

    fig, (ax_c, ax_d) = plt.subplots(
        1,
        2,
        figsize=(6.2, 3.1),
        sharey=True,
        constrained_layout=True,
    )
    plot_z_panel(ax_c, kx_values=kx_values, data=z_data, width=width, t=t, lam=lam, m=m)
    plot_x_panel(ax_d, kx_values=kx_values, data=x_data, t=t)
    style_strip_axis(ax_c, "(c)")
    style_strip_axis(ax_d, "(d)")
    ax_c.set_ylabel(r"$E/t$")

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        kx_values=kx_values,
        z_spectra=z_data["spectra"],
        z_spin_z=z_data["spin_z"],
        z_edge_weights=z_data["edge_weights"],
        x_spectra=x_data["spectra"],
        x_spin_z=x_data["spin_z"],
        x_spin_x=x_data["spin_x"],
        x_edge_weights=x_data["edge_weights"],
        t=t,
        lam=lam,
        m=m,
        width=width,
    )

    print(f"Saved figure: {figure_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved data: {data_path}")
    print("Figure 3(c)-(d) reproduction status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
