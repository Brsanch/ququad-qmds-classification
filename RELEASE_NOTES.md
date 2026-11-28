# Release notes: v1.0.4

**Preprint. Not peer reviewed.**

Companion release for *Existence and Sporadic Non-GRS Construction of F16- and F4-Linear Ququart Quantum MDS Codes* (Bryan Sanchez, Independent Researcher).

## Contents
- The manuscript (PDF and LaTeX source, with its two figures) under `paper/`.
- Verification code, standalone zero-dependency verifiers, tests, machine-readable JSON results and the compact CNF+LRAT proof bundle, as in v1.0.3.
- README, MIT LICENSE, CITATION.cff, .zenodo.json, llms.txt and SHA256SUMS.

## Changes since v1.0.3
- Added the manuscript to the repository and labelled it "Preprint. Not peer reviewed." on the title page and in the README.
- Added CITATION.cff, .zenodo.json, llms.txt, RELEASE_NOTES.md and a top-level SHA256SUMS.
- Removed two scripts and three result files that neither the manuscript, the tests nor the README use (`solve_f16_m8.py`, `validate_ame_f4.py`, `solve_f16_m8_tower.json`, `validate_ame_f4.json`, `f4_g0_t6_classes.json`); `results/certificates/SHA256SUMS` updated to match.
- Tidied wording in docstrings and in the manuscript's AI-use statement. No mathematical content, code logic or results changed.

Raw multi-gigabyte LRAT traces are not included; they are reproducible from the archived scripts.
