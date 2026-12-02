# Existence and Sporadic Non-GRS Construction of $\mathbb{F}_{16}$- and $\mathbb{F}_4$-Linear Ququart Quantum MDS Codes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24613225.svg)](https://doi.org/10.5281/zenodo.24613225)

Companion code, archived SAT/LRAT proof certificates, standalone code verifiers, and machine-readable data for:

> Bryan Sanchez, *Existence and Sporadic Non-GRS Construction of $\mathbb{F}_{16}$- and $\mathbb{F}_4$-Linear Ququart Quantum MDS Codes* (2026).  
> Permanent archival snapshot (`v1.0.4`): [https://doi.org/10.5281/zenodo.24613225](https://doi.org/10.5281/zenodo.24613225) (concept DOI, all versions).

**Preprint. Not peer reviewed.**

Manuscript: [paper/ququad_qmds_classification.pdf](paper/ququad_qmds_classification.pdf) (LaTeX source alongside). Release notes: [RELEASE_NOTES.md](RELEASE_NOTES.md). Machine-readable overview: [llms.txt](llms.txt).

**Data in CertBounds:** the bounds in this repository are also tracked, with their certificate status, as cells and per-paper claims in [CertBounds](https://brsanch.github.io/certbounds/) ([scorecard for this paper](https://brsanch.github.io/certbounds/papers/doi/10.5281/zenodo.24613225/), [source](https://github.com/Brsanch/certbounds)).

## Main Results

1. **Sporadic Non-GRS `[[11, 3, 5]]_4` Code and Two Derived Table Entries (Theorem 1 & Corollary 1):**
   - Explicit $\mathrm{Sym}_3$-symmetric Hermitian self-orthogonal $[11, 4, 8]_{16}$ MDS code $G_{11} = [I_4 \mid A_{11}]$ yielding a pure $[[11, 3, 5]]_4$ QMDS code (Schur-square dimension $10$, complete $11$-arc in $\mathrm{PG}(3, 16)$, $|\mathrm{Aut}(C_{11})| = 6$ in $\mathrm{Sym}_{11}$, $\mathrm{PGL}(4, 16)$, and $\mathrm{P}\Gamma\mathrm{L}(4, 16)$, unique up to Hermitian isometry over $\mathbb{F}_{16}$ via an exact orbit-counting identity $\sum \mathrm{mult}(r_0) N'(r_0) = 4{,}435{,}200 = 11! \cdot 4 / 36$ and a rank-$10$ Hermitian-weight lemma, and unique up to local-Clifford equivalence among $\mathbb{F}_4$-linear codes). Its columns form the second of the three complete $11$-arcs of $\mathrm{PG}(3, 16)$ in Kéri's 2006 classification, and the only one of the three admitting a Hermitian scaling.
   - This raises the `[[11, 3]]_4` entry of Grassl's table (`codetables.de`, under the `q = 16` index) from $4$ to the optimal value $5$, and the $D = 4$, $n + k = 14$ QMDS lower bound in Huber–Grassl (Table 3) from $[[10, 4, 4]]_4$ to $[[11, 3, 5]]_4$. The neighbouring entries $[[11, 2, 5]]_4$ (pure) and $[[12, 3, 5]]_4$ (degenerate) follow by the standard subcode and one-qudit extension rules; they are derived codes, not separate constructions.
2. **Three-Tier Nonexistence and Symplectic Rigidity at `[[10, 2, 5]]_4` (Theorem 2):**
   - No $[[10, 2, 5]]_4$ code exists over $\mathbb{F}_{16}$ (direct algebraic Cube-and-Conquer SAT proof across $4/4$ completeness formulas and $1{,}972/1{,}972$ cubes verified by both `lrat-check` and the formally verified CakeML checker `cake_lpr`; per-proof CNF/LRAT SHA-256 manifest in `results/cake_lpr_m6.json`; independently corroborated by the zero-dependency pure-Python verifier `scripts/verify_f16_direct.py`), over $\mathbb{F}_4$, or over $\Gamma\mathrm{L}(2, \mathbb{F}_4)$-block systematic codes.
   - Sharp symplectic rigidity collapse between $m = 5$ ($[[9, 1, 5]]_4$: strictly non-$\mathbb{F}_{16}$-linear $\mathbb{F}_4$-linear codes exist; $1{,}536$ of the normalized solutions, counting normal forms rather than equivalence classes) and $m = 6$ ($[[10, 2, 5]]_4$: $0$ non-$\mathbb{F}_{16}$-linear compatible $3$-row-block pairs out of $305{,}856$ directly verified pairs across all $4/4$ canonical determinant tuples).
3. **Existence of $\mathbb{F}_{16}$-Linear and $\mathbb{F}_4$-Linear $q = 4$ QMDS Codes for $d \ge 5$ and $9 \le n \le 17$ (Theorem 3, Propositions 1 & 2):**
   - Independent $\mathrm{PG}(2, 16) \to \mathrm{PG}(3, 16)$ complete-arc lifting ($n \ge 13$ implies GRS via exact $(18 - n)\binom{17}{n-1}$ twisted-cubic counting; no $18$-arc, corroborating Casse 1969, Casse–Glynn 1982, and Kéri 2006), exact $H_{17}^{(k)}$ Hermitian nullspace spectrum, direct $1$-row `lrat-check`/`cake_lpr` non-extendability of $G_{11}$ (corroborated directly by enumerating the $3$-dimensional Hermitian nullspace of $A_{11}$: $695$ norm-$1$ vectors, $0$ surviving order-$2$ MDS minors), complete `6/6` two-level direct algebraic Cube-and-Conquer SAT refutation at $(m, k) = (8, 4)$ (`6/6` Level-1 proofs checked by `lrat-check` and `cake_lpr`, `19,530` Level-2 cubes checked by `lrat-check`, `152.22 GB` transient LRAT verified on the fly; corroborating the compatibility-graph `lrat-check` refutation at $(m, k) = (7, 5)$ and the exhaustive C search at $(8, 4)$), Theorem 14 (preprint-version numbering) and Table 5 of Ball–Gamboa–Lavrauw (2023), and a norm-surjectivity symplectic-to-Hermitian bridge.
   - Independent $\mathrm{PG}(5, 4)$ line-arc classification for $n \in \{8, 9, 10, 11\}$ reproducing Ball–Gamboa–Lavrauw (2023) (`203` non-linear $\mathrm{P}\Gamma\mathrm{L}(6, 4)$-classes at $n = 10$, of which `20` admit symplectic weights; `1` unique class at $n = 11$ with `0` symplectic weights), revealing non-monotonic symplectic rigidity at $k = 3$. Exhaustive symplectic lifting across all `4,253` raw non-$\mathbb{F}_{16}$-linear symplectic $(10, 16^3, 8)_{16}$ arcs (`4,657` weight vectors; `4,657 x 21,845 = 101,732,165` projective cosets) finds `max |P| = 0` and `0` lifts to `[[11, 3, 5]]_4`, and direct coset enumeration on $S_8$ (`1,365` projective cosets in $\mathrm{PG}(S_8^\perp / S_8)$, `875` full-weight-7 cosets all eliminated at `w_sys = 1`, `|P| = 0`) proves no stabilizer $[[12, 2, 6]]_4$ code (even strictly $\mathbb{F}_2$-additive) shortens to $S_8$, closing `[[12, 2, 6]]_4`, `[[13, 1, 7]]_4`, and $\mathrm{AME}(14, 4) = [[14, 0, 8]]_4$ among all $\mathbb{F}_4$-linear codes.
   - Together, all $29$ Singleton-admissible ququart QMDS parameters with $5 \le d \le 9$ and $9 \le n \le 17$ are resolved among $\mathbb{F}_{16}$-linear and $\mathbb{F}_4$-linear codes: codes exist iff $(n, k, d) \in \{(9, 1, 5), (10, 0, 6), (11, 3, 5), (17, 9, 5)\}$.

## Quick Verification

### 1. Standalone Zero-Dependency Pure-Python Verifiers (< 10 s, stock Python 3)

Verify the explicit constructions (`[[11, 3, 5]]_4` and derived `[[11, 2, 5]]_4`, `[[12, 3, 5]]_4`), Schur-square dimension $10$, completeness of the $11$-arc in $\mathrm{PG}(3, 16)$, and all $\binom{11}{4} = 330$ four-ququart submatrix ranks; plus direct brute-force verification of $\mathbb{F}_{16}$-linear `[[10, 2, 5]]_4` nonexistence, the $3$-dimensional Hermitian nullspace of $A_{11}$, and the orbit-counting uniqueness identity:

```bash
python3 verifiers/verify_q4_constructions.py
python3 scripts/verify_f16_direct.py
python3 scripts/verify_keri_11arcs.py
```

A Magma transcription (`verifiers/verify_q4_constructions.m`) is also provided for convenience (not executed as part of the trusted base).

### 2. Verify Archived Compact CNF + LRAT Proof Certificates & Checksums (< 2 s)

Checks SHA-256 digests of all archived JSON summaries and proof archives, then checks all 11 compact CNF+LRAT proofs (`G_11` 1-row non-extendability, `4/4` $m = 6$ completeness covers, and `6/6` $m = 8$ Level-1 completeness covers) with standalone `lrat-check` and `cake_lpr`:

```bash
shasum -a 256 -c results/certificates/SHA256SUMS
python3 scripts/verify_compact_lrat_bundle.py
```

### 3. Automated Regression & Witness Suite (~15 s)

Builds every C library it needs from its embedded C source (a failed build fails the suite) and checks all constructions, the rank-$10$ Hermitian-weight uniqueness lemma, the $H_{17}^{(k)}$ GRS spectrum, non-$\mathbb{F}_{16}$-linear $[[9, 1, 5]]_4$ and $[[10, 4, 4]]_4$ witnesses, the $\mathrm{SL}(2, \mathbb{F}_4)$ orbit-stabilizer identity, the $17 \to 18$-arc zero-lift check, live NumPy verification of shortened $G_{11}$ (`|P| = 5`), exotic $[[10, 4, 4]]_4$ (`|P| = 0`), and direct coset non-extendability of $S_8$ (`|P| = 0`), Kéri's complete $11$-arc identification, the standalone pure-Python $\mathbb{F}_{16}$ direct verifier, the $\mathrm{PG}(5, 4)$ / BGL class artifacts, all `4/4` $m = 6$ rigidity tuples, all `6/6` $m = 8, k = 4$ two-level direct LRAT certificates, the full `m = 6` `cake_lpr` manifest (`results/cake_lpr_m6.json`), and live `CaDiCaL` + `lrat-check`/`cake_lpr` checks. ($\mathbb{F}_{16}$ arithmetic is re-implemented in the test file; $\mathbb{F}_4$ matrix arithmetic, CNF builders, and coset enumerators are imported from the code under test, so this is a regression suite; the independent zero-dependency checks are in Section 1 above.)

```bash
PYTHONPATH=src pytest -v
```

### 4. Reproducing Full Proofs & Figures

Every command below builds any C library it requires from its embedded source (requires `clang`); none depends on binaries left by another command.

- **Direct algebraic Cube-and-Conquer SAT proofs for $\mathbb{F}_{16}$-linear `[[10, 2, 5]]_4` (`m = 6`, `lrat-check` + `cake_lpr`) and `[[12, 4, 5]]_4` (`m = 8`, all `6/6` cases, `CaDiCaL` 3.1.0 + `lrat-check`):**
  ```bash
  PYTHONPATH=. python3 scripts/certify_f16_10_2_5_direct_cnc_lrat.py --mode m6_all --workers 4
  PYTHONPATH=. python3 scripts/certify_cake_lpr_m6.py --workers 6
  PYTHONPATH=. python3 scripts/certify_f16_m8_all6_direct_lrat.py --workers 6
  ```
- **Companion direct LRAT proofs (Hermitian-weight uniqueness, $G_{11}$ 1-row non-extendability, simultaneous 2-row $r_0 = (4, 2^7)$ cross-check):**
  ```bash
  PYTHONPATH=. python3 scripts/polish_z5_and_certify_m7_m8_spot.py
  ```
- **Exhaustive $\mathbb{F}_4$-linear, rigidity (`4/4` $m = 6$ tuples), and $\Gamma\mathrm{L}(2, \mathbb{F}_4)$-block `[[10, 2, 5]]_4` proofs:**
  ```bash
  PYTHONPATH=src python3 scripts/probe_f4_10_2_5.py
  PYTHONPATH=src python3 scripts/solve_f4_10_2_5.py
  PYTHONPATH=. python3 scripts/verify_f4_rigidity.py
  PYTHONPATH=src python3 scripts/solve_gammal2_10_2_5.py
  ```
- **Independent $\mathrm{PG}(2, 16) \to \mathrm{PG}(3, 16)$ arc classification ($n \ge 13$) and $G_{11}$ uniqueness:**
  ```bash
  PYTHONPATH=. python3 scripts/classify_pg2_16_and_lift_pg3.py
  PYTHONPATH=. python3 scripts/complete_pg3_16_n13_to_n17.py
  PYTHONPATH=. python3 scripts/classify_11_3_5_uniqueness.py
  ```
- **Independent $\mathrm{PG}(5, 4)$ line-arc classification, $S_8$ direct non-extendability, and $\mathbb{F}_4$-linear $m = 7$ tower closure (including $\mathrm{AME}(14, 4)$):**
  ```bash
  PYTHONPATH=. python3 scripts/classify_pg5_4_f4_m7.py
  PYTHONPATH=. python3 scripts/lift_pg5_4_f4_m7.py
  PYTHONPATH=. python3 scripts/verify_pg5_4_bgl_classes.py
  PYTHONPATH=. python3 scripts/verify_s8_f4_non_extendable.py
  ```
- **Publication figures:**
  ```bash
  python3 scripts/make_figures.py
  ```

## Repository Structure

- `paper/` — The manuscript (PDF and LaTeX source) and its two figures.
- `src/ququad_qmds/` — Core library modules for exact weight enumerators, rational Farkas verification, ququart symplectic local-Clifford gadgets (`pynauty`), and odd-length $\mathbb{F}_4$ AME utilities.
- `scripts/` — Reproducible proof, classification, figure-generation, proof-bundle checking, Kéri $11$-arc verification, direct pure-Python $\mathbb{F}_{16}$ verification, and frontier diagnostic drivers.
- `tests/` — Automated regression and witness test suite (`test_ququad_qmds.py`, `test_core_sanity.py`).
- `results/` — Machine-readable JSON summary artifacts for every computational result (including `results/cake_lpr_m6.json` and `results/verify_keri_11arcs.json`), plus `results/certificates/compact_lrat_proofs.tar.xz` (all 11 compact `cake_lpr`-verified CNF+LRAT proofs) and `results/certificates/SHA256SUMS`. A top-level `SHA256SUMS` covers every file in the repository (`shasum -a 256 -c SHA256SUMS`). Multi-gigabyte cube LRAT traces (`18.55 GB` at $m = 6$, verified by both `lrat-check` and `cake_lpr`; `152.22 GB` at $m = 8$, verified by `lrat-check`) are verified on the fly and deterministically reproducible from the archived scripts.
- `verifiers/` — Standalone zero-dependency Python 3 (`verify_q4_constructions.py`) and Magma (`verify_q4_constructions.m`) verifiers for the explicit codes.

## Software Environment

- Python 3.11+ (`pytest`, `numpy`, `scipy`, `highspy`, `python-sat`, `pynauty`; `matplotlib` for figures)
- C compiler: `clang` (scripts invoke `clang -O3 -shared -fPIC`)
- `CaDiCaL` 3.1.0, `lrat-check`, and `cake_lpr` (for SAT proof generation, independent LRAT checking, and formally verified CakeML checking)

## License

MIT License (see `LICENSE`).
