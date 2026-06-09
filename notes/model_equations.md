Target paper:
Altermagnetism and its induced higher-order topology on the Lieb lattice.

Main model:
H = H_t + H_J + H_mu + H_SOC

Terms:
1. H_t: nearest-neighbor hopping on Lieb lattice.
2. H_J: onsite exchange coupling J S_i · sigma.
3. H_mu: chemical potential.
4. H_SOC: next-nearest-neighbor intrinsic SOC with i lambda nu_ij sigma_z.

First reproduction target:
Reproduce the qualitative physics, not exact publication-quality figures.

Paper model audit:
The paper gives the real-space model in Eq. (1) and the momentum-space
spin-resolved Hamiltonian in Eq. (2)-(3), using
Psi_{k sigma} = (c_{A k sigma}, c_{B k sigma}, c_{C k sigma})^T.

Paper convention for the spinless nearest-neighbor part:
H_k^0 has upper-triangular elements
H_AB = -t(1 + exp(-2 i k_x)),
H_AC = -t(1 + exp(-2 i k_y)),
H_BC = 0,
with the lower triangle filled by Hermitian conjugation.

Paper analytic spinless spectrum:
E_0 = 0,
E_pm = +/- 2 t sqrt(cos^2(k_x) + cos^2(k_y)).

Milestone 1 implementation convention:
Use the paper convention directly:
H_AB = -t(1 + exp(-2 i k_x)),
H_AC = -t(1 + exp(-2 i k_y)),
H_BC = 0,
with the lower triangle filled by Hermitian conjugation.
The script momentum variables k_x and k_y are the paper variables.

Milestone 2 spinful extension:
Use the paper spin-resolved basis
Psi_{k sigma} = (c_{A k sigma}, c_{B k sigma}, c_{C k sigma})^T.
The full spinful basis is
(A_up, B_up, C_up, A_down, B_down, C_down).
Without SOC, onsite exchange, or chemical potential,
H_spinful(k) = diag(H_k^0, H_k^0)
in this basis.
The expression H_k^0 tensor I_2 would correspond to an interleaved basis
(A_up, A_down, B_up, B_down, C_up, C_down), not to the paper block-spin
basis used here.
Each spinless band is exactly twofold degenerate.

Milestone 3 intrinsic SOC:
Use the paper Eq. (3) convention directly. In the sublattice basis
(A, B, C),
H_k^lambda has only the B-C upper-triangular element
H_BC^lambda = i lambda (1 - exp(2 i k_x)) (exp(-2 i k_y) - 1),
with H_CB^lambda fixed by Hermitian conjugation.

In the spinful block basis
(A_up, B_up, C_up, A_down, B_down, C_down),
and with no exchange or chemical potential,
H_SOC_spinful(k) = diag(H_k^0 + H_k^lambda, H_k^0 - H_k^lambda).
The plus sign is for spin-up and the minus sign is for spin-down, as in
the paper statement H_k = H_k^0 +/- H_k^lambda +/- H_J.
The SOC term contains sigma_z only, so spin-up and spin-down do not mix.

Equivalent NNN SOC table from paper Eq. (3):
H_BC^lambda = i lambda sum_R nu_R exp(i k . R), with
- R = (0, 0), phase 1, nu = -1.
- R = (0, -2), phase exp(-2 i k_y), nu = +1.
- R = (2, 0), phase exp(2 i k_x), nu = +1.
- R = (2, -2), phase exp(2 i k_x - 2 i k_y), nu = -1.
Reverse C-B terms are fixed by Hermitian conjugation and have the opposite
direction factor.

Paper analytic SOC spectrum for m = 0 and lambda != 0:
E_0 = 0,
E_pm = +/- 2 sqrt(t^2 (cos^2 k_x + cos^2 k_y)
                  + 4 lambda^2 sin^2 k_x sin^2 k_y).

Milestone 4 z-direction altermagnetic exchange:
Use the paper Fig. 2(c) and Eq. (1)-(4) convention directly. The onsite
exchange term is
H_J = J sum_i c_i^\dagger (S_i . sigma) c_i.
For the z-direction magnetic moments used in Milestone 4,
S_i . sigma = S_i^z sigma_z, so spin-up and spin-down remain decoupled.

In the paper sublattice basis (A, B, C), the Fig. 2(c) altermagnetic exchange
matrix is
H_J = diag(0, -m, m), with m = J S.
The A sublattice has no exchange potential in this model, while B and C carry
opposite onsite exchange potentials.

In the full spinful basis
(A_up, B_up, C_up, A_down, B_down, C_down),
the bulk Hamiltonian with SOC, z-AM exchange, and chemical potential is
H_up(k) = H_k^0 + H_k^lambda + H_J - mu I,
H_down(k) = H_k^0 - H_k^lambda - H_J - mu I.
The opposite signs follow from sigma_z for both intrinsic SOC and z-direction
exchange. There is no spin-up/down mixing in this milestone.

The paper Eq. (4) cubic polynomial for the spin-resolved spectrum is
x^3 - (16 lambda^2 sin^2(k_x) sin^2(k_y)
       + 4 t^2 (cos^2(k_x) + cos^2(k_y)) + m^2) x
       +/- 4 m t^2 (cos^2(k_x) - cos^2(k_y)) = 0,
where the +/- sign is for spin-up/spin-down, and x is the eigenvalue before
the chemical-potential shift. The term proportional to
cos^2(k_x) - cos^2(k_y) is responsible for d_{x^2-y^2}-like spin splitting
and vanishes on the BZ diagonal lines.

Milestone 5 y-open strip geometry:
Use periodic x and open y. For each spin block, the finite-direction basis is
(A_0, B_0, C_0, A_1, B_1, C_1, ..., A_{W-1}, B_{W-1}, C_{W-1}),
where the layer index labels the open y direction. The full spinful strip basis
places the spin-up block first and the spin-down block second.

The strip Hamiltonian is the real-space finite-y version of the same paper
convention:
H_up/down(k_x) = H_0(k_x, open y) +/- H_lambda(k_x, open y)
                 +/- H_J(open y) - mu I.
No additional boundary term is introduced. Edge localization is checked by
the probability weight in the first and last few open-y layers.

For the paper Fig. 3(d) x-direction AM strip, sigma_z is no longer conserved.
The paper writes the strip Hamiltonian as a spin-block matrix
H(k_x) = [[H_up^{t lambda}(k_x), H_Jx],
          [H_Jx, H_down^{t lambda}(k_x)]],
where H_Jx = diag(0, J S, -J S, ...) in the finite-y strip basis. This term
couples the spin-up and spin-down strip blocks and corresponds to the local
moments being aligned along x.

Milestone 6 45-degree tilted strip:
Use the paper Fig. 4(a)-(b) tilted geometry. In integer cell coordinates, the
implementation uses periodic direction p = (1, -1) and open layer coordinate
ell = n + m. For a hopping displacement delta = (delta_x, delta_y), the column
layer is ell' = ell + delta_x + delta_y, and the remaining periodic
displacement contributes the Bloch phase exp(-i k delta_y).

The tilted strip Hamiltonian without AM contains hopping and SOC only. With
x-direction AM, the Hamiltonian follows the paper Eq. (8) structure:
H(k) = [[H_up^{t lambda}(k), H_Jx],
        [H_Jx, H_down^{t lambda}(k)]],
with H_Jx = diag(0, m, -m, 0, m, -m, ...), m = J S. This off-diagonal spin
block opens edge gaps at the tilted-strip edge crossings near k = 0 and k = pi.

Milestone 7 45-degree tilted open square:
Use the paper Fig. 4(c)-(f) open square geometry corresponding to the
45-degree tilted strip. The finite Hamiltonian has no Bloch momentum. It is a
real-space site-level Hamiltonian built from the same paper Eq. (2)-(3)
hopping and SOC terms plus the x-direction AM exchange.

Physical site coordinates used for the site cut:
A_(n,m) = (2 n, 2 m),
B_(n,m) = (2 n + 1, 2 m),
C_(n,m) = (2 n, 2 m + 1).

The tilted open square keeps individual A/B/C sites satisfying
|x + y - delta_u| <= R and |x - y - delta_v| <= R.
For the Fig. 4(c)-(f) reproduction, the implementation uses R = 18 and
(delta_u, delta_v) = (1, 1). This boundary shift is an implementation
termination choice made to match the finite 45-degree geometry in Fig. 4(a);
it is not a new Hamiltonian term.

The spinful basis places all spin-up sites first and all spin-down sites
second. The finite Hamiltonian is
H_finite = [[H_up^{t lambda}, H_Jx],
            [H_Jx, H_down^{t lambda}]],
where H_Jx is onsite and diagonal in the finite site index, with entries
0 on A sites, +m on B sites, and -m on C sites. The selected corner modes are
the four in-gap eigenstates in the lower and upper edge gaps opened by
x-direction AM.
