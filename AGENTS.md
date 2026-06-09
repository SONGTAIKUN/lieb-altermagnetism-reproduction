# Project instructions

This project reproduces selected tight-binding results from a paper on altermagnetism-induced higher-order topology on the Lieb lattice.

Main priority:
- Correct physics and transparent implementation are more important than fast coding.

Rules:
1. Do not invent paper-specific Hamiltonian terms.
2. Every Hamiltonian term must be traced to notes/model_equations.md or a user-provided paper excerpt.
3. Clearly distinguish:
   - directly from the paper;
   - derived from the model;
   - implementation assumption.
4. Use Python with numpy, scipy, and matplotlib unless explicitly instructed otherwise.
5. Keep functions small and modular.
6. Every numerical script should save figures into outputs/figures.
7. Every script should print the basis convention and parameter values used.
8. Before implementing a new physics term, explain its matrix structure.
9. Validate each stage before moving to the next.
10. Do not optimize performance before correctness.
