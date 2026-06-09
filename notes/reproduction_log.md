# Reproduction Log

## 2026-06-04 - Milestone 1: spinless nearest-neighbor Lieb lattice

Source status:
- Directly from notes/model_equations.md: H_t is nearest-neighbor hopping on the Lieb lattice.
- User-provided Milestone 1 prompt supplied the first target; the current implementation has been converted to the paper Eq. (2) Bloch gauge and momentum convention for one-to-one comparison with the paper.
- Checked against the paper:
  - Paper Eq. (2) uses Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T.
  - Paper Eq. (2) has H_AB = -t(1 + exp(-2 i k_x)) and H_AC = -t(1 + exp(-2 i k_y)), with the lower triangle filled by Hermitian conjugation.
  - Paper Eq. (5) gives E_0 = 0 and E_pm = +/- 2 t sqrt(cos^2(k_x) + cos^2(k_y)).
- Implementation convention: spinless sublattice basis is (A, B, C), and the script uses the paper momentum and Bloch gauge directly. No K = 2 k_paper relabeling is used in the current implementation.
- No chemical potential, SOC, or exchange term is included in this milestone.

Matrix structure:
- Basis: (A, B, C).
- Nonzero hoppings:
  - H_AB = -t(1 + exp(-2 i k_x)).
  - H_BA = -t(1 + exp(2 i k_x)).
  - H_AC = -t(1 + exp(-2 i k_y)).
  - H_CA = -t(1 + exp(2 i k_y)).
- No direct B-C coupling.
- Diagonal onsite terms are zero.

Conventions:
- Lattice convention: square Bravais lattice with a = 1.
- Momentum convention: kx and ky are the paper variables in Eq. (2); the plotted Brillouin-zone window is [-pi/2, pi/2] x [-pi/2, pi/2].
- Boundary convention: periodic in x and y; bulk Bloch Hamiltonian only.
- High-symmetry path used for the plot: Gamma -> M -> X -> Gamma -> Y -> M, matching paper Fig. 3(a), with X = (pi/2, 0), Y = (0, pi/2), and M = (pi/2, pi/2).

Validation:
- Numerical environment used: /opt/anaconda3/bin/python from Conda base.
- Eigenvalue solver: scipy.linalg.eigvalsh.
- Parameters: t = 1.0, grid_n = 51, tolerance = 1.0e-10.
- Number of bands: 3, PASS.
- Hermiticity max error: 0.000e+00, PASS.
- Flat band max |E| on grid: 0.000e+00, PASS.
- Numeric-vs-analytic max |dE| on grid: 8.882e-16, PASS.
- M = (pi/2, pi/2) max |E|: 1.732e-16, PASS.
- Near-M linear slope error: 4.714e-10, PASS.

Outputs:
- Figure: outputs/figures/milestone1_spinless_lieb_bands.png
- Data: outputs/data/milestone1_spinless_lieb_bands.npz

## 2026-06-04 - Milestone 2: spinful extension without SOC or AM

Source status:
- Directly from the paper:
  - Paper Eq. (2) uses the spin-resolved basis Psi_{k sigma} = (c_Ak_sigma, c_Bk_sigma, c_Ck_sigma)^T.
  - Paper writes H_k = H_k^0 +/- H_k^lambda +/- H_J for spin-up/spin-down sectors. In Milestone 2, lambda = 0 and J = 0, so both spin sectors reduce to H_k^0.
- Directly from notes/model_equations.md: no SOC, no onsite exchange, and no chemical potential are included in this milestone.

Matrix structure:
- Full basis: (A_up, B_up, C_up, A_down, B_down, C_down).
- H_spinful(k) = diag(H_k^0, H_k^0).
- In this paper block-spin basis, the matrix is block diagonal. The expression H_k^0 tensor I_2 would correspond to the interleaved basis (A_up, A_down, B_up, B_down, C_up, C_down), which is not used here.
- The first 3x3 block is spin-up in the paper sublattice basis.
- The second 3x3 block is spin-down in the paper sublattice basis.
- The off-diagonal spin-mixing blocks are exactly zero.

Conventions:
- Momentum convention: kx and ky are the paper variables in Eq. (2); the plotted Brillouin-zone window is [-pi/2, pi/2] x [-pi/2, pi/2].
- High-symmetry path used for the plot: Gamma -> M -> X -> Gamma -> Y -> M, matching paper Fig. 3(a).
- No Bloch-gauge or momentum relabeling is used.

Validation:
- Numerical environment used: /opt/anaconda3/bin/python from Conda base.
- Parameters: t = 1.0, grid_n = 51, tolerance = 1.0e-10.
- Number of bands: 6, PASS.
- Hermiticity max error: 0.000e+00, PASS.
- Spin-mixing block max |H|: 0.000e+00, PASS.
- Spin block max difference: 0.000e+00, PASS.
- Spinful-vs-two-spinless-copies max |dE|: 0.000e+00, PASS.
- Numeric-vs-analytic doubled spectrum max |dE|: 8.882e-16, PASS.
- Max pair splitting: 0.000e+00, PASS.

Outputs:
- Figure: outputs/figures/milestone2_spinful_lieb_bands.png
- Data: outputs/data/milestone2_spinful_lieb_bands.npz

## 2026-06-04 - Milestone 3: intrinsic SOC

Source status:
- Directly from the paper:
  - Paper Eq. (3) defines H_k^lambda in the sublattice basis (A, B, C).
  - Paper states H_k = H_k^0 +/- H_k^lambda +/- H_J, with + for spin-up and - for spin-down.
  - Paper Eq. (6) gives the analytic spectrum for m = 0 and lambda != 0.
- Directly from notes/model_equations.md: H_SOC is the intrinsic NNN SOC term with sigma_z.
- No onsite exchange H_J and no chemical potential H_mu are included in this milestone.

Matrix structure:
- Sublattice basis: (A, B, C).
- H_k^lambda has only the B-C upper-triangular element:
  - H_BC^lambda = i lambda (1 - exp(2 i k_x)) (exp(-2 i k_y) - 1).
  - H_CB^lambda = (H_BC^lambda)^*.
- Spinful basis: (A_up, B_up, C_up, A_down, B_down, C_down).
- H_spinful_SOC(k) = diag(H_k^0 + H_k^lambda, H_k^0 - H_k^lambda).
- The off-diagonal spin-mixing blocks are exactly zero because the SOC contains sigma_z only.

Equivalent NNN SOC table from paper Eq. (3):
- For H_BC^lambda = i lambda sum_R nu_R exp(i k . R):
  - R = (0, 0), phase 1, nu = -1.
  - R = (0, -2), phase exp(-2 i k_y), nu = +1.
  - R = (2, 0), phase exp(2 i k_x), nu = +1.
  - R = (2, -2), phase exp(2 i k_x - 2 i k_y), nu = -1.
- Reverse C-B terms are fixed by Hermitian conjugation and have the opposite direction factor.

Bulk validation:
- Numerical environment used: /opt/anaconda3/bin/python from Conda base.
- Parameters: t = 1.0, lambda = 0.4, grid_n = 51, tolerance = 1.0e-10.
- Hermiticity max error: 0.000e+00, PASS.
- Forbidden SOC matrix max |H| outside B-C/C-B: 0.000e+00, PASS.
- Spin-mixing block max |H|: 0.000e+00, PASS.
- Opposite-spin SOC sign max error: 0.000e+00, PASS.
- Numeric-vs-paper-Eq.(6) max |dE|: 2.220e-15, PASS.
- M-point eigenvalue max error: 4.441e-16, PASS.
- M-point positive flat-to-dispersive gap: 1.600e+00 for lambda = 0.4.

Strip validation:
- Geometry: periodic along x and open along y.
- Strip basis for each spin block: (A_0, B_0, C_0, ..., A_{W-1}, B_{W-1}, C_{W-1}), with spin-up block first and spin-down block second.
- Width: W = 40.
- At k_x = pi/4, finite-energy edge candidates found: 4, PASS.
- Candidate energies: [-1.414214, -0.550229, 0.550229, 1.414214].
- Max candidate edge weight: 9.993e-01.

Outputs:
- Bulk figure: outputs/figures/milestone3_soc_bulk_bands.png
- Strip figure: outputs/figures/milestone3_soc_strip_edge_states.png
- Data: outputs/data/milestone3_soc_results.npz

## 2026-06-04 - Milestone 4: z-direction altermagnetic exchange

Source status:
- Directly from the paper:
  - Paper Eq. (1) defines the onsite exchange term
    J sum_i c_i^\dagger (S_i . sigma) c_i.
  - For the Fig. 2(c) altermagnetic configuration, the paper states
    H_J = diag(0, -m, m), with m = J S, in the sublattice basis (A, B, C).
  - Paper states H_k = H_k^0 +/- H_k^lambda +/- H_J, with + for spin-up and
    - for spin-down.
  - Paper Eq. (4) gives the spin-resolved cubic polynomial used for validation.
- No extra exchange, ferromagnetic, ferrimagnetic, or antiferromagnetic term
  was introduced.

Matrix structure:
- Sublattice basis: (A, B, C).
- H_J = diag(0, -m, m):
  - A has zero onsite exchange in this paper model.
  - B and C have opposite onsite exchange potentials.
- Spinful basis: (A_up, B_up, C_up, A_down, B_down, C_down).
- H_up(k) = H_k^0 + H_k^lambda + H_J - mu I.
- H_down(k) = H_k^0 - H_k^lambda - H_J - mu I.
- The spin-mixing blocks are zero because the local moments are aligned along
  z and the exchange contains sigma_z only.

Validation:
- Numerical environment used: /opt/anaconda3/bin/python from Conda base.
- AM-only band parameters: t = 1.0, m = 0.4, lambda = 0.0, mu = 0.0.
- Fermi-contour parameters: t = 1.0, m = 0.4, lambda = 0.0, E = mu = 0.2.
- SOC+AM polynomial check also used lambda = 0.4.
- AM-only Hermiticity max error: 0.000e+00, PASS.
- Spin-mixing block max |H|: 0.000e+00, PASS.
- Exchange sign max error: 0.000e+00, PASS.
- AM-only numeric spectrum vs paper Eq. (4) residual: 2.887e-14, PASS.
- SOC+AM numeric spectrum vs paper Eq. (4) residual: 2.523e-14, PASS.
- Max spin-up/down spectral splitting: 8.000e-01, PASS.
- Standard deviation of spin splitting over BZ: 2.723e-01, PASS.
- Diagonal-line spin degeneracy max |dE|: 1.931e-15, PASS.
- E_up(kx, ky) vs E_down(ky, kx) max |dE|: 2.220e-15, PASS.

Interpretation:
- The spin splitting is not a constant ferromagnetic Zeeman shift. It depends
  on momentum through the d-wave factor cos^2(k_x) - cos^2(k_y).
- The splitting vanishes on the BZ diagonals, producing spin-degenerate nodal
  lines in the AM-only model.
- The spin-up and spin-down Fermi contours obey the 90-degree rotation
  relation E_up(kx, ky) = E_down(ky, kx), consistent with the paper's
  d_{x^2-y^2}-wave altermagnetic characterization.

Outputs:
- Bulk figure: outputs/figures/milestone4_z_am_bulk_bands.png
- Fermi-surface figure: outputs/figures/milestone4_z_am_fermi_surfaces.png
- Data: outputs/data/milestone4_z_am_results.npz

## 2026-06-04 - Milestone 5: strip geometry edge states

Source status:
- Directly from the paper:
  - The same H_k = H_k^0 +/- H_k^lambda +/- H_J convention is used.
  - Paper Fig. 3(c) discusses a strip spectrum with z-direction AM.
  - Paper text states that SOC+AM keeps spin-filtered gapless states
    associated with each edge, and Fig. 3(e) checks their spatial
    probability distributions.
- Implementation assumption:
  - The strip uses periodic x and open y.
  - No additional boundary potential or boundary hopping is introduced.
  - Edge localization is measured by probability weight in the first and last
    two open-y layers.

Matrix structure:
- Per-spin strip basis:
  (A_0, B_0, C_0, ..., A_{W-1}, B_{W-1}, C_{W-1}).
- Full strip basis: spin-up block first, spin-down block second.
- H_up/down(k_x) = H_0(k_x, open y) +/- H_lambda(k_x, open y)
  +/- H_J(open y).
- z-direction AM preserves spin-z, so the strip Hamiltonian remains block
  diagonal in spin.

Validation:
- Numerical environment used: /opt/anaconda3/bin/python from Conda base.
- Parameters: t = 1.0, width W = 40, edge_layers = 2.
- Cases:
  - AM only: lambda = 0.0, m = 0.4.
  - SOC only: lambda = 0.4, m = 0.0.
  - SOC+zAM: lambda = 0.4, m = 0.4.
- At k_x = pi/4:
  - AM-only finite-energy SOC-gap edge candidates: 0, PASS.
  - SOC-only finite-energy edge candidates: 4, PASS.
    Candidate energies: [-1.414214, -0.550229, 0.550229, 1.414214].
  - SOC+zAM finite-energy edge candidates: 4, PASS.
    Candidate energies: [-1.228286, -0.815977, 0.815977, 1.228286].
  - SOC+zAM candidate max edge weight: 9.907e-01.
  - SOC+zAM candidates occur on both open-y boundaries.

Interpretation:
- AM without SOC does not produce clear finite-energy topological edge
  channels in the SOC gap window.
- SOC creates edge states in the strip spectrum.
- z-direction AM reconstructs the edge-state spectrum but does not destroy the
  edge localization in this geometry.
- Selected SOC+zAM edge-state wavefunctions at k_x = pi/4 decay strongly away
  from the open-y boundaries. States localized on the same edge have nearly
  identical layer profiles, so their plotted curves can overlap.

Outputs:
- Strip comparison figure: outputs/figures/milestone5_strip_spectra.png
- Edge-wavefunction figure: outputs/figures/milestone5_edge_wavefunctions.png
- Data: outputs/data/milestone5_strip_results.npz

## 2026-06-04 - Figure 3(c)-(d) reproduction

Source status:
- Directly from the paper:
  - Fig. 3(c) is a strip spectrum with z-direction AM.
  - Fig. 3(d) is a strip spectrum with x-direction AM.
  - The parameters are t = 1, lambda = 0.4, and exchange coupling J = 0.4
    in panels (c) and (d).
  - For x-direction AM, the paper writes
    H(k_x) = [[H_up^{t lambda}(k_x), H_Jx],
              [H_Jx, H_down^{t lambda}(k_x)]],
    with H_Jx = diag(0, J S, -J S, ...).
- Implementation assumption:
  - The strip uses periodic x and open y with width W = 40.
  - No additional boundary potential or boundary hopping is introduced.
  - The z-direction panel marks finite-energy edge candidates at k_x = pi/4.

Outputs:
- Figure: outputs/figures/figure3cd_reproduction.png
- PDF: outputs/figures/figure3cd_reproduction.pdf
- Data: outputs/data/figure3cd_reproduction.npz
- Script: scripts/figure3cd_reproduction.py

## 2026-06-09 - Milestone 6: 45-degree tilted strip edge gap

Source status:
- Directly from the paper:
  - Fig. 4(a) defines the Lieb lattice geometry with edges oriented in the
    45-degree direction.
  - Fig. 4(b) compares the corresponding strip geometry with AM (red) and
    without AM (blue).
  - The paper uses t = 1, lambda = 0.4, and J = 0.1.
  - The text states that without AM the reconstructed edge states have linear
    crossings at k_x = 0 and k_x = pi, and x-direction AM opens gaps at those
    momenta.
  - Paper Eq. (8) writes the x-AM strip Hamiltonian as
    H(k) = [[H_up^{t lambda}(k), H_Jx],
            [H_Jx, H_down^{t lambda}(k)]],
    with H_Jx = diag(0, J S, -J S, ...).
- Implementation convention:
  - Integer cell coordinates are used.
  - Periodic direction: p = (1, -1).
  - Open layer coordinate: ell = n + m.
  - For displacement delta = (delta_x, delta_y), the column layer is
    ell' = ell + delta_x + delta_y and the periodic Bloch phase is
    exp(-i k delta_y).
  - Width W = 32.

Validation:
- Parameters: t = 1.0, lambda = 0.4, m = J S = 0.1, W = 32.
- At k = 0:
  - No-AM edge energies: [1.430346, 1.430346], gap = 0.000000.
  - x-AM edge energies: [1.343873, 1.516788], gap = 0.172914.
  - Paper effective-model estimate using Eq. (10) coefficients:
    2 J S sqrt(0.8211^2 + (-0.2707)^2) = 0.172914.
- At k = pi:
  - No-AM edge energies: [0.274771, 0.274771], gap = 0.000000.
  - x-AM edge energies: [0.210014, 0.347773], gap = 0.137759.
  - Paper effective-model estimate using Eq. (10) coefficients:
    2 J S sqrt(0.6624^2 + 0.2275^2) = 0.140076.
- Both targeted edge gaps open with x-direction AM, PASS.

Outputs:
- Figure: outputs/figures/milestone6_figure4b_tilted_strip.png
- PDF: outputs/figures/milestone6_figure4b_tilted_strip.pdf
- Data: outputs/data/milestone6_tilted_strip_results.npz
- Aliases:
  - outputs/figures/figure4b_reproduction.png
  - outputs/figures/figure4b_reproduction.pdf
  - outputs/data/figure4b_reproduction.npz
- Script: scripts/milestone6_tilted_strip_edge_gap.py

## 2026-06-09 - Milestone 7: 45-degree tilted open square corner modes

Source status:
- Directly from the paper:
  - Fig. 4(c) shows the finite open square spectrum around the lower gap.
  - Fig. 4(d) shows spin-resolved corner-mode distributions for the lower gap.
  - Fig. 4(e) and Fig. 4(f) show the corresponding upper-gap spectrum and
    corner-mode distributions.
  - The paper uses t = 1, lambda = 0.4, and J = 0.1.
  - The finite geometry is the open square corresponding to the 45-degree
    tilted edge geometry of Fig. 4(a)-(b).
- Implementation convention:
  - The finite Hamiltonian is built at the individual-site level, not by
    keeping full A/B/C unit cells at the boundary.
  - Physical site coordinates:
    A_(n,m) = (2n, 2m), B_(n,m) = (2n+1, 2m), C_(n,m) = (2n, 2m+1).
  - The open square keeps sites satisfying
    |x + y - delta_u| <= R and |x - y - delta_v| <= R.
  - The reproduction uses R = 18 and boundary shift
    (delta_u, delta_v) = (1, 1). This fixes the boundary termination relative
    to the A/B/C sites and is not an added Hamiltonian term.
  - The Hamiltonian uses the same real-space hopping and SOC tables as
    Milestone 6. There is no Bloch momentum in the finite open square.
  - x-direction AM is included as the off-diagonal spin block
    H_Jx = diag(0, m, -m, ...) over the finite site list.

Validation:
- Parameters: t = 1.0, lambda = 0.4, m = J S = 0.1, R = 18.
- Number of one-spin sites: 523.
- Matrix dimension: 1046.
- Lower-gap in-gap states:
  - Energies: [0.221459, 0.236563, 0.238162, 0.251498].
  - Corner weights: [0.2758, 0.2096, 0.3050, 0.2683].
  - Count in target lower edge gap: 4, PASS.
- Upper-gap in-gap states:
  - Energies: [1.481079, 1.486870, 1.492065, 1.500988].
  - Corner weights: [0.1908, 0.1887, 0.1913, 0.2112].
  - Count in target upper edge gap: 4, PASS.
- No-AM comparison:
  - The lower target window has lower corner weight than the AM-selected
    states.
  - The upper target window contains 8 states rather than the four isolated
    AM corner modes.

Outputs:
- Figure: outputs/figures/milestone7_figure4cdef_corner_modes.png
- PDF: outputs/figures/milestone7_figure4cdef_corner_modes.pdf
- Data: outputs/data/milestone7_tilted_open_square_corner_modes.npz
- Aliases:
  - outputs/figures/figure4cdef_reproduction.png
  - outputs/figures/figure4cdef_reproduction.pdf
  - outputs/data/figure4cdef_reproduction.npz
- Source:
  - src/lieb_finite_tilted.py
  - scripts/milestone7_tilted_open_square_corner_modes.py
