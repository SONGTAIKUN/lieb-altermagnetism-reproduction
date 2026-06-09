#!/usr/bin/env python3
"""Milestone 5: strip-geometry edge states in the paper convention."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lieb_exchange import h_strip_y_spinful_am  # noqa: E402
from lieb_soc import strip_edge_weights  # noqa: E402
from lieb_spinful import spinful_basis_convention  # noqa: E402
from lieb_spinless import assert_hermitian  # noqa: E402


@dataclass(frozen=True)
class StripCase:
    """One strip-spectrum case to compute and plot."""

    label: str
    lam: float
    m: float


def pass_fail(condition: bool) -> str:
    """Return a compact PASS/FAIL label."""

    return "PASS" if condition else "FAIL"


def spin_block_dim(width: int) -> int:
    """Return the dimension of one spin block."""

    return 3 * width


def layer_probabilities(eigenvectors: np.ndarray, width: int) -> np.ndarray:
    """Return layer-resolved probabilities for all eigenvectors."""

    dim_spin = spin_block_dim(width)
    probabilities = np.zeros((width, eigenvectors.shape[1]), dtype=float)
    for layer in range(width):
        up_slice = slice(3 * layer, 3 * layer + 3)
        down_slice = slice(dim_spin + 3 * layer, dim_spin + 3 * layer + 3)
        probabilities[layer, :] = np.sum(np.abs(eigenvectors[up_slice, :]) ** 2, axis=0)
        probabilities[layer, :] += np.sum(
            np.abs(eigenvectors[down_slice, :]) ** 2, axis=0
        )
    return probabilities


def spin_z_expectations(eigenvectors: np.ndarray, width: int) -> np.ndarray:
    """Return <sigma_z> for all strip eigenvectors."""

    dim_spin = spin_block_dim(width)
    up_weight = np.sum(np.abs(eigenvectors[:dim_spin, :]) ** 2, axis=0)
    down_weight = np.sum(np.abs(eigenvectors[dim_spin:, :]) ** 2, axis=0)
    return up_weight - down_weight


def edge_side_weights(
    layer_probs: np.ndarray,
    edge_layers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return lower- and upper-edge weights for all eigenvectors."""

    lower = np.sum(layer_probs[:edge_layers, :], axis=0)
    upper = np.sum(layer_probs[-edge_layers:, :], axis=0)
    return lower, upper


def compute_strip_spectrum(
    case: StripCase,
    width: int,
    kx_values: np.ndarray,
    edge_layers: int,
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strip energies, edge weights, and spin-z expectations."""

    spectra = []
    edge_weights = []
    spin_z_values = []
    for kx in kx_values:
        hamiltonian = h_strip_y_spinful_am(
            kx=kx, width=width, t=t, lam=case.lam, m=case.m
        )
        eigs, vecs = np.linalg.eigh(hamiltonian)
        spectra.append(eigs)
        edge_weights.append(strip_edge_weights(vecs, width=width, edge_layers=edge_layers))
        spin_z_values.append(spin_z_expectations(vecs, width=width))
    return np.array(spectra), np.array(edge_weights), np.array(spin_z_values)


def select_edge_candidates(
    eigs: np.ndarray,
    vecs: np.ndarray,
    width: int,
    edge_layers: int,
    lam_reference: float,
    edge_threshold: float,
) -> dict[str, object]:
    """Select finite-energy edge states in the SOC gap window."""

    edge_weights = strip_edge_weights(vecs, width=width, edge_layers=edge_layers)
    layer_probs = layer_probabilities(vecs, width=width)
    lower_weights, upper_weights = edge_side_weights(layer_probs, edge_layers=edge_layers)
    spin_z = spin_z_expectations(vecs, width=width)

    gap_upper = 4.0 * abs(lam_reference) - 0.05
    finite_gap = (np.abs(eigs) > 0.05) & (np.abs(eigs) < gap_upper)
    edge_like = edge_weights > edge_threshold
    candidate_indices = np.where(finite_gap & edge_like)[0]

    return {
        "indices": candidate_indices,
        "energies": eigs[candidate_indices],
        "edge_weights": edge_weights[candidate_indices],
        "lower_weights": lower_weights[candidate_indices],
        "upper_weights": upper_weights[candidate_indices],
        "spin_z": spin_z[candidate_indices],
        "layer_probs": layer_probs[:, candidate_indices],
    }


def validate_cases(
    cases: list[StripCase],
    width: int,
    edge_layers: int,
    t: float,
    tolerance: float,
) -> dict[str, object]:
    """Validate Milestone 5 expectations at kx = pi/4."""

    kx = np.pi / 4.0
    results: dict[str, object] = {}
    for case in cases:
        hamiltonian = h_strip_y_spinful_am(
            kx=kx, width=width, t=t, lam=case.lam, m=case.m
        )
        assert_hermitian(hamiltonian, atol=tolerance)
        eigs, vecs = np.linalg.eigh(hamiltonian)
        candidates = select_edge_candidates(
            eigs=eigs,
            vecs=vecs,
            width=width,
            edge_layers=edge_layers,
            lam_reference=0.4,
            edge_threshold=0.6,
        )
        lower_count = int(np.sum(candidates["lower_weights"] > candidates["upper_weights"]))
        upper_count = int(np.sum(candidates["upper_weights"] > candidates["lower_weights"]))
        results[case.label] = {
            "candidate_count": int(len(candidates["indices"])),
            "energies": candidates["energies"],
            "edge_weights": candidates["edge_weights"],
            "spin_z": candidates["spin_z"],
            "lower_count": lower_count,
            "upper_count": upper_count,
            "max_edge_weight": (
                float(np.max(candidates["edge_weights"]))
                if len(candidates["indices"])
                else 0.0
            ),
        }

    return results


def save_strip_comparison_plot(
    cases: list[StripCase],
    kx_values: np.ndarray,
    spectra_by_case: dict[str, np.ndarray],
    edge_weights_by_case: dict[str, np.ndarray],
    figure_path: Path,
) -> None:
    """Save a three-panel strip spectrum colored by edge weight."""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        1, len(cases), figsize=(11.2, 3.6), sharey=True, constrained_layout=True
    )
    scatter = None
    for ax, case in zip(axes, cases):
        spectra = spectra_by_case[case.label]
        edge_weights = edge_weights_by_case[case.label]
        kx_grid = np.repeat(kx_values[:, None], spectra.shape[1], axis=1)
        scatter = ax.scatter(
            kx_grid.ravel(),
            spectra.ravel(),
            c=edge_weights.ravel(),
            s=2.8,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            linewidths=0.0,
        )
        ax.set_xlim(float(kx_values[0]), float(kx_values[-1]))
        ax.set_ylim(-2.7, 2.7)
        ax.set_xticks([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, np.pi])
        ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
        ax.set_xlabel(r"$k_x$")
        ax.set_title(case.label)
        ax.grid(axis="y", color="0.90", linewidth=0.7)
        ax.axvline(np.pi / 4.0, color="0.25", linewidth=0.8, linestyle=":")
    axes[0].set_ylabel("Energy")
    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=axes, pad=0.015)
        cbar.set_label("edge weight")
    fig.savefig(figure_path, dpi=250)
    plt.close(fig)


def save_wavefunction_plot(
    eigs: np.ndarray,
    vecs: np.ndarray,
    width: int,
    edge_layers: int,
    figure_path: Path,
) -> dict[str, object]:
    """Save layer-resolved profiles of selected SOC+zAM edge states."""

    candidates = select_edge_candidates(
        eigs=eigs,
        vecs=vecs,
        width=width,
        edge_layers=edge_layers,
        lam_reference=0.4,
        edge_threshold=0.6,
    )
    indices = np.array(candidates["indices"], dtype=int)
    order = np.argsort(candidates["energies"])
    indices = indices[order]
    energies = np.array(candidates["energies"])[order]
    layer_probs = np.array(candidates["layer_probs"])[:, order]
    spin_z = np.array(candidates["spin_z"])[order]
    lower_weights = np.array(candidates["lower_weights"])[order]
    upper_weights = np.array(candidates["upper_weights"])[order]

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    layers = np.arange(width)
    colors = ["#2166ac", "#5aae61", "#d6604d", "#762a83", "#1b9e77", "#e7298a"]
    for state_number, state_index in enumerate(indices):
        side = "lower" if lower_weights[state_number] > upper_weights[state_number] else "upper"
        label = (
            f"state {int(state_index)}, E={energies[state_number]:+.3f}, "
            f"<sz>={spin_z[state_number]:+.0f}, {side}"
        )
        ax.semilogy(
            layers,
            layer_probs[:, state_number] + 1.0e-14,
            marker="o",
            markersize=2.4,
            linewidth=1.1,
            color=colors[state_number % len(colors)],
            label=label,
        )
    ax.axvspan(-0.5, edge_layers - 0.5, color="0.90", zorder=-1)
    ax.axvspan(width - edge_layers - 0.5, width - 0.5, color="0.90", zorder=-1)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_xlabel("open-y layer index")
    ax.set_ylabel(r"layer probability $|\psi(y)|^2$")
    ax.set_title(r"SOC+zAM edge-state profiles at $k_x=\pi/4$")
    ax.grid(axis="y", color="0.90", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(figure_path, dpi=250)
    plt.close(fig)

    return {
        "indices": indices,
        "energies": energies,
        "spin_z": spin_z,
        "lower_weights": lower_weights,
        "upper_weights": upper_weights,
        "layer_probs": layer_probs,
    }


def main() -> int:
    """Run Milestone 5 validation and plotting."""

    t = 1.0
    width = 40
    edge_layers = 2
    kx_values = np.linspace(0.0, np.pi, 181)
    tolerance = 1.0e-10
    cases = [
        StripCase("AM only: lambda=0, m=0.4", lam=0.0, m=0.4),
        StripCase("SOC only: lambda=0.4, m=0", lam=0.4, m=0.0),
        StripCase("SOC+zAM: lambda=0.4, m=0.4", lam=0.4, m=0.4),
    ]
    comparison_figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone5_strip_spectra.png"
    )
    wavefunction_figure_path = (
        PROJECT_ROOT / "outputs" / "figures" / "milestone5_edge_wavefunctions.png"
    )
    data_path = PROJECT_ROOT / "outputs" / "data" / "milestone5_strip_results.npz"

    print("Milestone 5: strip geometry edge states")
    print(f"Basis convention: {spinful_basis_convention()}")
    print("Strip convention: periodic x, open y")
    print(
        "Per-spin strip basis: "
        "(A_0, B_0, C_0, ..., A_{W-1}, B_{W-1}, C_{W-1})"
    )
    print("Full strip basis: spin-up block first, spin-down block second")
    print("Hamiltonian convention: H_up/down = H0 +/- H_lambda +/- H_J")
    print("H_J = diag(0, -m, m), m = J S")
    print(f"Parameters: t = {t}, width = {width}, edge_layers = {edge_layers}")

    spectra_by_case: dict[str, np.ndarray] = {}
    edge_weights_by_case: dict[str, np.ndarray] = {}
    spin_z_by_case: dict[str, np.ndarray] = {}
    for case in cases:
        spectra, edge_weights, spin_z = compute_strip_spectrum(
            case=case,
            width=width,
            kx_values=kx_values,
            edge_layers=edge_layers,
            t=t,
        )
        spectra_by_case[case.label] = spectra
        edge_weights_by_case[case.label] = edge_weights
        spin_z_by_case[case.label] = spin_z

    validation = validate_cases(
        cases=cases,
        width=width,
        edge_layers=edge_layers,
        t=t,
        tolerance=tolerance,
    )

    soc_am_h = h_strip_y_spinful_am(
        kx=np.pi / 4.0, width=width, t=t, lam=0.4, m=0.4
    )
    soc_am_eigs, soc_am_vecs = np.linalg.eigh(soc_am_h)
    selected_profiles = save_wavefunction_plot(
        eigs=soc_am_eigs,
        vecs=soc_am_vecs,
        width=width,
        edge_layers=edge_layers,
        figure_path=wavefunction_figure_path,
    )
    save_strip_comparison_plot(
        cases=cases,
        kx_values=kx_values,
        spectra_by_case=spectra_by_case,
        edge_weights_by_case=edge_weights_by_case,
        figure_path=comparison_figure_path,
    )

    am_only = validation["AM only: lambda=0, m=0.4"]
    soc_only = validation["SOC only: lambda=0.4, m=0"]
    soc_am = validation["SOC+zAM: lambda=0.4, m=0.4"]
    checks = {
        "AM-only has no finite-energy SOC-gap edge candidates": (
            am_only["candidate_count"] == 0
        ),
        "SOC-only has finite-energy edge candidates": (
            soc_only["candidate_count"] >= 2
        ),
        "SOC+zAM has finite-energy edge candidates": (
            soc_am["candidate_count"] >= 2
        ),
        "SOC+zAM has edge states on both boundaries": (
            soc_am["lower_count"] >= 1 and soc_am["upper_count"] >= 1
        ),
        "SOC+zAM selected wavefunctions localized": (
            len(selected_profiles["indices"]) >= 2
        ),
    }

    print("\nValidation at kx = pi/4:")
    for case in cases:
        item = validation[case.label]
        print(f"  {case.label}")
        print(f"    finite-energy edge candidates: {item['candidate_count']}")
        print(f"    lower/upper boundary counts: {item['lower_count']}/{item['upper_count']}")
        print(f"    max edge weight: {item['max_edge_weight']:.3e}")
        print(
            "    candidate energies: "
            + np.array2string(item["energies"], precision=6)
        )
        print(
            "    candidate <sigma_z>: "
            + np.array2string(item["spin_z"], precision=3)
        )

    print("\nChecks:")
    for name, condition in checks.items():
        print(f"  {name}: {pass_fail(bool(condition))}")

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_path,
        kx_values=kx_values,
        width=width,
        edge_layers=edge_layers,
        am_only_spectra=spectra_by_case[cases[0].label],
        am_only_edge_weights=edge_weights_by_case[cases[0].label],
        soc_only_spectra=spectra_by_case[cases[1].label],
        soc_only_edge_weights=edge_weights_by_case[cases[1].label],
        soc_am_spectra=spectra_by_case[cases[2].label],
        soc_am_edge_weights=edge_weights_by_case[cases[2].label],
        soc_am_spin_z=spin_z_by_case[cases[2].label],
        selected_indices=selected_profiles["indices"],
        selected_energies=selected_profiles["energies"],
        selected_spin_z=selected_profiles["spin_z"],
        selected_lower_weights=selected_profiles["lower_weights"],
        selected_upper_weights=selected_profiles["upper_weights"],
        selected_layer_probs=selected_profiles["layer_probs"],
        t=t,
    )

    print(f"\nSaved strip comparison figure: {comparison_figure_path}")
    print(f"Saved edge-wavefunction figure: {wavefunction_figure_path}")
    print(f"Saved data: {data_path}")

    if all(bool(condition) for condition in checks.values()):
        print("\nMilestone 5 status: PASS")
        return 0

    print("\nMilestone 5 status: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
