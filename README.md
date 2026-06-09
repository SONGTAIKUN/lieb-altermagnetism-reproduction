# Lieb Altermagnetism Reproduction

Selected tight-binding reproductions for the paper:

> **Altermagnetism and its induced higher-order topology on the Lieb lattice**  
> Xingmin Huo, Xingchuan Zhu, Chang-An Li, Shiping Feng, Song-Bo Zhang, Shengyuan A. Yang, Huaiming Guo.

This repository is an independent educational reproduction project. The goal is
not to reproduce every publication-quality panel exactly, but to implement the
paper's model conventions carefully and verify the main physics:

```text
Lieb lattice
  -> intrinsic SOC opens topological gaps and gives edge states
  -> altermagnetic exchange gives momentum-dependent spin splitting
  -> in-plane AM opens tilted-edge gaps
  -> finite open geometry shows corner modes
```

## Main Results

The project follows the paper's basis, Bloch gauge, momentum convention, SOC
matrix structure, altermagnetic exchange matrix, strip geometries, and tilted
open-square geometry as closely as possible.

| Stage | Reproduced result | Main validation |
| --- | --- | --- |
| Spinless Lieb lattice | Three bands, flat band, Dirac-like crossing | Matches analytic eigenvalues |
| Spinful extension | Two spin copies of the spinless spectrum | Spin degeneracy |
| Intrinsic SOC | Bulk gap and strip edge states | Hermiticity and opposite SOC sign for spin sectors |
| z-direction AM | Momentum-dependent spin splitting | Fig. 3(a)(b)-style reproduction |
| Strip geometry | Edge states in periodic-x/open-y strip | Fig. 3(c)(d)-style reproduction |
| 45-degree tilted strip | In-plane AM opens edge gaps | Fig. 4(b)-style reproduction |
| 45-degree open square | Four in-gap corner modes | Fig. 4(c)-(f)-style reproduction |

## Representative Figures

### Bulk bands and Fermi contours

![Fig. 3(a)(b)-style reproduction](outputs/figures/figure3ab_reproduction.png)

### Strip spectra

![Fig. 3(c)(d)-style reproduction](outputs/figures/figure3cd_reproduction.png)

### Tilted strip edge gap

![Fig. 4(b)-style reproduction](outputs/figures/figure4b_reproduction.png)

### Tilted open-square corner modes

![Fig. 4(c)-(f)-style reproduction](outputs/figures/figure4cdef_reproduction.png)

## Model Convention

The main Hamiltonian is

```text
H = H_t + H_SOC + H_J
```

The implementation uses the paper convention:

- Sublattice basis: `(A, B, C)`.
- Spinful basis: `(A_up, B_up, C_up, A_down, B_down, C_down)`.
- Paper Bloch gauge:

```text
H_AB = -t (1 + exp(-2 i k_x))
H_AC = -t (1 + exp(-2 i k_y))
```

- Intrinsic SOC:

```text
(H_lambda)_BC = i lambda (1 - exp(2 i k_x)) (exp(-2 i k_y) - 1)
```

- Fig. 2(c) altermagnetic exchange in sublattice space:

```text
H_J = diag(0, -m, m),  m = J S
```

For in-plane AM, the exchange appears as an off-diagonal spin block because it
is proportional to `sigma_x`.

More detailed derivations and convention notes are in
[notes/model_equations.md](notes/model_equations.md) and
[notes/reproduction_log.md](notes/reproduction_log.md).

## Repository Layout

```text
src/
  lieb_spinless.py          # spinless H0 and analytic checks
  lieb_spinful.py           # spinful extension
  lieb_soc.py               # intrinsic SOC and y-open strip
  lieb_exchange.py          # z-AM and x-AM exchange terms
  lieb_tilted_strip.py      # 45-degree tilted strip
  lieb_finite_tilted.py     # 45-degree open-square finite system

scripts/
  milestone1_spinless_lieb.py
  milestone2_spinful_lieb.py
  milestone3_soc_lieb.py
  milestone4_z_am_exchange.py
  figure3ab_reproduction.py
  milestone5_strip_edge_states.py
  figure3cd_reproduction.py
  milestone6_tilted_strip_edge_gap.py
  milestone7_tilted_open_square_corner_modes.py

notes/
  model_equations.md
  reproduction_log.md
  *.tex                    # selected derivation notes

outputs/
  figures/                 # representative reproduced figures
  data/                    # saved numerical spectra and parameters
  docs/                    # generated derivation PDFs
```

The paper PDF is not redistributed in this repository. Add it locally under
`paper/` if needed for private reference.

## Quick Start

Create an environment with NumPy, SciPy, and Matplotlib:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the main reproduction scripts:

```bash
python scripts/figure3ab_reproduction.py
python scripts/figure3cd_reproduction.py
python scripts/milestone6_tilted_strip_edge_gap.py
python scripts/milestone7_tilted_open_square_corner_modes.py
```

Each script prints the basis convention and parameter values used, saves figures
to `outputs/figures`, and saves numerical data to `outputs/data`.

## Selected Numerical Checks

Milestone 7 uses the 45-degree tilted open-square geometry corresponding to
the tilted strip in Fig. 4. With `t = 1`, `lambda = 0.4`, `m = J S = 0.1`,
and the site-level open-square termination used in this project:

```text
lower-gap in-gap states:
E/t = [0.221459, 0.236563, 0.238162, 0.251498]

upper-gap in-gap states:
E/t = [1.481079, 1.486870, 1.492065, 1.500988]
```

The selected states have probability density concentrated near the four corners
and are plotted in `outputs/figures/figure4cdef_reproduction.png`.

## Scope and Limitations

- This is a selected, convention-faithful reproduction, not a full replacement
  for the paper's calculations.
- The target is qualitative physics and transparent implementation.
- Finite-boundary termination affects the detailed corner-mode visualization;
  the termination used here is recorded in `notes/model_equations.md`.
- All paper-specific Hamiltonian terms are traced to the paper equations or to
  explicit notes in this repository.

## Possible Follow-Up Directions

- finite-size scaling of corner-mode localization;
- boundary-termination dependence of corner modes;
- comparison between AM, FM, and ferrimagnetic exchange patterns;
- extension to other altermagnetic configurations discussed in the paper;
- local density of states calculations for possible experimental signatures.
