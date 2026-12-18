# Concrete Cost Estimates, Optimizations, and Potential Improvements for Anthropic's Quasi-Polynomial-Time Quantum Lattice Algorithms

This repository provides a concrete parameter-to-cost calculator, self-contained mathematical derivations and proved/heuristic optimizations, and open research directions for the algorithms introduced in:

> Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026, <https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf> (commit `6bb031d7ecd6f25331359cd20e5d4333f389da9b`, 283 pages; metadata in [paper_anchor.json](paper_anchor.json)).

> **Note:** This repository was largely AI-generated and is provided as-is as a research aid. It should not be taken as gospel and may contain errors, oversights, or flawed modeling assumptions. In addition, its runtime figures are estimates and upper bounds on the specific optimized and heuristic variants we analyzed—not lower bounds or the final word on how far these techniques can be pushed—so users should independently verify anything they rely on.

---

## Quick Start

The repository supports two main workflows (automated tools can also consult the schema reference in [AGENTS.md](AGENTS.md)):

### 1. Evaluate Concrete Costs & Applicability (`evaluator/query_costs.py`)

Because the 283-page manuscript's runtime bounds nest many levels of representation dimensions, precision schedules, and recursive subfield calls, evaluating concrete gate counts by hand is impractical. `evaluator/query_costs.py` (`Python 3.10+`) takes a named preset or custom parameter set and outputs its applicability status together with concrete quantum gate bounds (incorporating optimizations proved in `modules/` alongside heuristic variants and rough `BKZ` ballpark baselines):

```bash
# Install dependencies:
python3 -m pip install mpmath numpy

# List catalogue entries and their published aliases
python3 -I -B -O evaluator/query_costs.py --list-presets

# Evaluate NIST ML-KEM-512, uncompressed ML-DSA-44, or rank-8192 Unit-SVP:
python3 -I -B -O evaluator/query_costs.py --preset ml-kem-512 --beta 396 --show-beta-sweep
python3 -I -B -O evaluator/query_costs.py --preset ml-dsa-44-uncompressed --json
python3 -I -B -O evaluator/query_costs.py --preset unit-svp-8192 --json

# Evaluate any of the 44 Bossuat et al. (IACR CiC 2025 Table 5.2) FHE Ring-LWE parameter sets:
python3 -I -B -O evaluator/query_costs.py --preset fhe-rlwe-cic2025-128-32768-ternary --json

# Evaluate a custom parameter specification:
python3 -I -B -O evaluator/query_costs.py --custom '{"problem_family": "ideal_svp", "parameters": {"n": 4096, "field_type": "cyclotomic_power_of_two"}}' --json

# Run the evaluator tests (these include three of the six frontier harnesses)
python3 -I -B -O -W error evaluator/test_query_costs.py -v
```

### 2. Understand the Derivations & Explore Further Improvements (`modules/` & `frontier/`)

The module writeups and frontier scripts document how our proved optimizations and heuristic estimates are derived, where naive shortcuts break down, and where major room for improvement remains:

- **Explore open research directions:** [frontier/POTENTIAL_IMPROVEMENTS.md](frontier/POTENTIAL_IMPROVEMENTS.md) outlines non-exhaustive directions for lowering the concrete and asymptotic costs of both parts of the algorithm, paired with standalone test scripts in `frontier/harnesses/`.
- **Check specific algebraic pitfalls:** [frontier/OBSTRUCTIONS.md](frontier/OBSTRUCTIONS.md) (verified by `python3 -I -B -O frontier/verify_obstructions.py`) records six concrete algebraic counterexamples to naive shortcuts encountered during our analysis.
- **Inspect per-problem derivations and verifiers:** Each directory under `modules/` pairs a self-contained mathematical note (`NOTE.md`) with a standalone verification script (`verify_*.py`) and reference output (`stdout.json`).

---

## The Two Main Parts of the Algorithm

At a high level, the November 2026 manuscript has two main parts whose concrete costs sit in completely different regimes:

1. **Quantum Core on Integral Lattices (`Parts 1 & 5`, plus `Part 4` `Approx Ideal-SVP`):**
   Given a rank-$M$ lattice $(L, b)$ equipped with a $\mathbb{Z}$-valued inner product ($b(L, L) \subseteq \mathbb{Z}$), the core algorithm uses a Kuperberg-style quantum collimation tree of depth $O(\log M)$ and branching factor $\Theta(M^2)$ to sample discrete Gaussians in the dual lattice at width $\Theta(\sqrt{M})$ (`Dual DGS`) and to extract unit-norm orthogonal lattice vectors (`Unit-SVP`, `Search Z-LIP`, `Barnes-Wall LIP`). Its gate count scales as $2^{2(\log_2 M)^2 + O(\log_2 M \log_2 \log_2 M)}$ for `Dual DGS` and even-complement `Unit-SVP` (and $2^{4(\log_2 M)^2 + O(\log_2 M \log_2 \log_2 M)}$ for general integral `Unit-SVP`, assuming $\mathrm{poly}(M)$ input bit-length), putting our concrete bounds at ranks $M \approx 10^3\text{–}10^4$ in the $2^{200}\text{–}2^{675}$ gate range. (`Part 4` reduces $\mathrm{poly}(n, \mathrm{rd}_K)$-approximate `Ideal-SVP`—on number fields Galois over a totally real subfield, with root discriminant $\mathrm{rd}_K$—to $O(\log n)$ calls to this core sampler at dimension $M \le n$.)

2. **Module-Lattice Reduction via Tensor Powers (`Parts 2 & 3`):**
   For module lattices of small rank $k \ge 2$ over number rings such as $R = \mathbb{Z}[x]/(x^n + 1)$, the algorithm searches for unusually dense $R$-submodules. The manuscript uses this problem to analyze certain regimes of `Ring-LWE`, `Module-LWE`, homogeneous `Module-SIS`, and weak-key `NTRU` / `Falcon`. To amplify a small density advantage enough for Part 1 to detect it, `Parts 2 & 3` pass to high-degree tensor (Schur/Weyl) powers of the module, recursively constructing well-conditioned $\mathbb{Z}$-valued inner products on them and invoking Part 1 at $\mathbb{Z}$-rank $M \gg n$. For fixed rank $k$, $\log_2 M = O_k(\log_2 n)$, keeping the asymptotic runtime quasi-polynomial in $n$; concretely, however, $M$ is already $\approx 2^{16{,}000}$ on `ML-KEM-512` ($n = 256, k = 5$), pushing $2^{2(\log_2 M)^2}$ into the $2^{10^6}\text{–}2^{10^{13}}$ gate range across the module benchmarks we evaluate.

---

## Cost Tiers & Conventions

- **`[Proved]`:** Rigorous upper bounds (`<=`, rounded upward via interval arithmetic) on the expected number of elementary quantum gates for a complete end-to-end algorithm, incorporating optimizations we proved on top of the manuscript (classical operations are tracked separately). For bounds that use Module 01's schoolbook `Prep` routine, we take the numerical constants in its Stage P2 gate count as assumptions.
  - *Worst-case problems* (`Unit-SVP`, `Dual DGS`, `Approx Ideal-SVP`, `Search Z-LIP`, and `Barnes-Wall LIP`): holds for **every** admissible input, with expectation taken over the algorithm's internal randomness.
  - *Average-case cryptographic problems* (`ML-KEM` and uncompressed-$t$ `ML-DSA`, modeling `SHAKE`-expanded matrices and secrets as truly random): recovers the secret with certified probability $> 0.996$ over random key generation (see Direction 6 of [frontier/POTENTIAL_IMPROVEMENTS.md](frontier/POTENTIAL_IMPROVEMENTS.md) on whether allowing a smaller success probability can reduce the running time).
- **`[Heuristic]`:** Concrete runtime estimates obtained by replacing worst-case union bounds and padding with explicit typical-case concentration assumptions, reported in two variants:
  - *Without `BKZ`*: runs the algorithm's subroutines without `BKZ` lattice reduction.
  - *With `BKZ-\beta`*: uses `BKZ-\beta` basis reduction as preprocessing or an inner subroutine to shrink the parameters passed to the quantum sampler. *(Using `BKZ` as a subroutine is natural, provided it isn't trivially doing all the work: on the Part 1 problems we restrict $\beta$ below blocksizes where `BKZ` alone solves the problem and include the `BKZ-\beta` cost in the total, whereas on the Part 2/3 cryptographic rows—where standalone `BKZ` is already orders of magnitude faster—these entries simply show how much `BKZ` on inner low-rank subproblems reduces the `Part 3` overhead.)*
- **`BKZ` Baselines:** Rough Core-SVP ballpark estimates (`[CL21]` $0.257\beta$ quantum and `[BDGL16]` $0.292\beta$ classical Core-SVP exponents, omitting polynomial/tour overheads) included for scale comparison rather than as precision benchmarks.
- **`Subroutine only` and `[Cond. CM]` entries & log notation:** For several cryptographic problems (`FHE Ring-LWE`, `ML-DSA` `Module-SIS` forgery, compressed-key `ML-DSA`, and weak-key `Falcon`), we bound the `Part 3` module subroutine but did not work out a complete proved reduction from that subroutine output to the end-to-end problem (and for `ML-DSA-87` `Module-SIS` at rank $k = 16$, extending `Module 04`'s proved $k \le 12$ envelope to $k = 16$ is also left open); those rows list the subroutine figure as `Subroutine only` rather than claiming an end-to-end `[Proved]` bound. Similarly, `[Cond. CM]` marks heuristic rows that extrapolate our `Module 03` CM reduction beyond free power-of-two cyclotomic modules. Throughout this repository, $\log_2$ and $\ln$ denote base-$2$ and natural logarithms (the manuscript writes unsubscripted $\log$ for $\log_2$).

---

## Some Concrete Cost Estimates

The proved and heuristic columns report **$\log_2$ of elementary quantum gates**. The BKZ column reports rough Core-SVP proxies for comparison.

Under the cost assumptions above, `422.07` in the proved column means at most $2^{422.07}$ gates in expectation. A cell marked `Subroutine only` gives no end-to-end bound. A dash means that we report no value. We round upper bounds upward to two decimal places for standalone rows and to three significant figures for large exponents. Standalone `Part 1 / 4 / 5` rows use input bit-length $\beta_{\mathrm{in}} = 2 n^2$.

| Problem & Parameters | Applicability | Proved Upper Bound ($\log_2$ gates) | Heuristic Estimate ($\log_2$ gates) | `BKZ` Baseline ($\log_2$) | Notes |
|---|:---:|---:|---:|---:|---|
| **Unit-SVP** ($n = 1024$, general integral) | `applicable` | `422.07` | `348.12` (no `BKZ`); `258.13` (`BKZ-511`) | `131.58` (`[BN24]` `BKZ-512`); `263.17` (`BKZ-1024`) | General odd/even integral lattice; at $n = 1024$, standalone `BKZ-512` (`131.58`) remains smaller. |
| **Unit-SVP** ($n = 8192$, general integral) | `applicable` | `672.34` | `597.67` (no `BKZ`) | `1052.67` (`[BN24]` `BKZ-4096`); `2105.34` (`BKZ-8192`) | Both proved (`672.34`) and no-`BKZ` heuristic (`597.67`) sit well below the `[BN24]` proxy (`1052.67`). |
| **Unit-SVP** ($n = 1024$, even complement) | `applicable` | `407.26` | `322.01` (no `BKZ`); `221.63` (`BKZ-511`) | `131.58` (`[BN24]` `BKZ-512`); `263.17` (`BKZ-1024`) | Orthogonal complement of the target unit vector is an even lattice. |
| **Unit-SVP** ($n = 8192$, even complement) | `applicable` | `573.10` | `487.98` (no `BKZ`) | `1052.67` (`[BN24]` `BKZ-4096`); `2105.34` (`BKZ-8192`) | Both proved (`573.10`) and no-`BKZ` heuristic (`487.98`) sit well below the `[BN24]` proxy (`1052.67`). |
| **Dual DGS** ($n = 1024$, $\varepsilon = 1/4$) | `applicable` | `407.26` (`318.14` per extra sample) | `322.01` (`256.67` per extra sample, no `BKZ`); `188.70` (`BKZ-663`, $1$ sample) | `263.17` (`BKZ-1024` `[CL21]`) | $1$-sample cost includes one-time basis preprocessing; extra samples reuse that basis. |
| **Approx Ideal-SVP** ($n = 1024$, $\mathbb{Q}(\zeta_{2048})$) | `applicable` | `377.24` | `295.99` (no `BKZ`) | `40.09` (`LLL` / `BKZ-20`) | Hermite factor $\gamma_{\mathrm{H}} = \|y\|_2 / \det(I)^{1/n} \approx 2^{19.4}\text{–}2^{21.4}$, where `LLL` already suffices at $n = 1024$. |
| **Approx Ideal-SVP** ($n = 16384$, $\mathbb{Q}(\zeta_{32768})$) | `applicable` | `600.75` | `517.64` (no `BKZ`) | `543.34` (`BKZ-2048` `[CL21]`) | Hermite factor $\gamma_{\mathrm{H}} \approx 2^{27.7}\text{–}2^{29.2}$; no-`BKZ` heuristic crosses below same-Hermite-factor `BKZ-2048` at $n = 16{,}384$. |
| **Search $\mathbb{Z}$-LIP** ($n = 3000$, $L \cong \mathbb{Z}^{3000}$) | `applicable` | `530.50` | `466.85` (no `BKZ`); `380.87` (`BKZ-1373`) | `385.50` (`[CL21]` `BKZ-1500`; `400.05` w/ tours) | Half-rank `BKZ-1500` baseline via `[DPPvW22; Duc24]`; `BKZ-1373` + quantum (`380.87`) edges below `385.50`. |
| **Barnes-Wall LIP** ($m = 4096$, even $l = 12$) | `applicable` | `602.89` | `548.02` (no `BKZ`) | `1052.67` (`BKZ-4096` `[CL21]`) | Both proved (`602.89`) and heuristic (`548.02`) bounds sit well below the `BKZ-4096` proxy (`1052.67`). |
| **ML-KEM-512** (`FIPS 203`, $n = 256, q = 3329$) | `applicable` | `5.27e+08` | `1.31e+08` (no `BKZ`); `1.05e+08` (`BKZ-396`) | `104.3` (`BKZ-406` `[CL21]`) | Average-case random key ($\Pr[G] \ge 0.998489$, CM Kannan rank $k = 5$). |
| **ML-KEM-768** (`FIPS 203`, $n = 256, q = 3329$) | `applicable` | `4.82e+09` | `1.01e+09` (no `BKZ`); `8.36e+08` (`BKZ-615`) | `160.6` (`BKZ-625` `[CL21]`) | Average-case random key ($\Pr[G] \ge 0.999854$, CM Kannan rank $k = 7$). |
| **ML-KEM-1024** (`FIPS 203`, $n = 256, q = 3329$) | `applicable` | `2.97e+10` | `4.77e+09` (no `BKZ`); `4.02e+09` (`BKZ-768`) | `225.6` (`BKZ-878` `[CL21]`) | Average-case random key ($\Pr[G] \ge 0.996572$, CM Kannan rank $k = 9$). |
| **ML-DSA-44** (`uncompressed t supplied`, $q = 8380417$)$^*$ | `applicable` | `4.82e+09` | `1.01e+09` (no `BKZ`); `8.49e+08` (`BKZ-414`) | `109.0` (`BKZ-424` `[CL21]`) | Average-case `Module-LWE` ($\Pr[G] \ge 0.999998$, CM rank $k = 7$). |
| **ML-DSA-65** (`uncompressed t supplied`, $q = 8380417$)$^*$ | `applicable` | `2.97e+10` | `4.77e+09` (no `BKZ`); `4.09e+09` (`BKZ-614`) | `160.4` (`BKZ-624` `[CL21]`) | Average-case `Module-LWE` ($\Pr[G] \ge 0.9999998$, CM rank $k = 9$). |
| **ML-DSA-87** (`uncompressed t supplied`, $q = 8380417$)$^*$ | `applicable` | `1.55e+11` | `1.70e+10` (no `BKZ`); `1.48e+10` (`BKZ-768`) | `221.8` (`BKZ-863` `[CL21]`) | Average-case `Module-LWE` ($\Pr[G] \ge 0.999999999$, CM rank $k = 11$). |
| **ML-DSA-44** (`Section 13 Module-SIS` forgery) | `applicable` | Subroutine only (CM): `2.97e+10` | `4.77e+09` (CM, no `BKZ`); `4.12e+09` (CM, `BKZ-500`) | `131.1` (`BKZ-510` `[DKL+18]`) | Homogeneous CM `MSIS` kernel subroutine ($k_{\mathrm{SIS}} = 9$); inhomogeneous Fiat–Shamir forgery is heuristic. |
| **ML-DSA-65** (`Section 13 Module-SIS` forgery) | `applicable` | Subroutine only (CM): `3.25e+11` | `2.96e+10` (CM, no `BKZ`); `2.63e+10` (CM, `BKZ-696`) | `181.4` (`BKZ-706` `[DKL+18]`) | Homogeneous CM `MSIS` kernel subroutine ($k_{\mathrm{SIS}} = 12$); Fiat–Shamir forgery is heuristic. |
| **ML-DSA-87** (`Section 13 Module-SIS` forgery) | `applicable` | Subroutine only (CM, cond.): `3.57e+12` | `1.90e+11` (CM, no `BKZ`); `1.74e+11` (CM, `BKZ-768`) | `257.8` (`BKZ-1003` `[DKL+18]`) | Homogeneous CM `MSIS` kernel subroutine ($k_{\mathrm{SIS}} = 16$; also conditional on extending `Module 04`'s $k \le 12$ envelope). |
| **FHE Ring-LWE** (`Bossuat et al. 2025`, $44$ sets) | `applicable` | Subroutine only (real): `1.99e+08`..`2.74e+08` | `8.28e+06`..`1.34e+07` (no `BKZ` `[Cond. CM]`); `4.99e+06`..`7.44e+06` (inner `HKZ` `[Cond. CM]`) | `81.7`..`219.0` (`[CL21]`) | All $44$ parameter sets ($n \in [1024, 131072]$); short principal-ideal generator recovery is unclosed. |
| **Falcon-512** (standard `NTRUgen` keys) | `unknown` | — | — | `124.1` key / `105.6` forgery (`[CL21]`) | The typical Euclidean norm alone does not certify $\mathrm{nd}_R(R(f,g)) < \sqrt{q}$ for $J = 1$; higher-$J$ / other reductions unanalyzed. |
| **Falcon-1024** (standard `NTRUgen` keys) | `unknown` | — | — | `250.6` key / `244.2` forgery (`[CL21]`) | Euclidean norm alone does not certify $\mathrm{nd}_R(R(f,g)) < \sqrt{q}$ for $J = 1$; higher-$J$ / other reductions unanalyzed. |
| **Falcon-512** (weak-key regime, $\approx 1.82\%$ of simulated keys) | `applicable` | Subroutine only (real): `1.92e+07` | `4.99e+06` (no `BKZ` `[Cond. CM]`); `6.91e+05` (`BKZ-512` `[Cond. CM]`) | `115.9` (`BKZ-451` `[CL21]`) | Keys satisfying $\mathrm{nd}_R(R(f,g)) < \sqrt{q}$ ($91/5000$ in `Module 07` simulation at $q = 12289$; `RankTwo_{256}` dominates). |
| **Falcon-1024** (weak-key regime, $\approx 0.15\%$ of simulated keys) | `applicable` | Subroutine only (real): `2.05e+07` | `5.47e+06` (no `BKZ` `[Cond. CM]`); `7.57e+05` (`BKZ-1024` `[Cond. CM]`) | `237.0` (`BKZ-922` `[CL21]`) | Keys satisfying $\mathrm{nd}_R(R(f,g)) < \sqrt{q}$ ($12/8000$ in `Module 07` simulation at $q = 12289$; `RankTwo_{512}` dominates). |
| **NTRU-HPS-2048-509** ($p = 509, q = 2048$) | `unknown` | — | — | `93.8` (`[CL21]`) | Prime-conductor cyclotomic ring (`(p-1)/2 = 2 \cdot 127`); `Remark 23.10` non-dyadic subfield descent is unclosed here. |
| **NTRU-HRSS-701** ($p = 701, q = 8192$) | `unknown` | — | — | `121.0` (`[CL21]`) | Prime-conductor cyclotomic ring with smooth real degree `(p-1)/2 = 2 \cdot 5^2 \cdot 7`; non-dyadic `Remark 23.10` tower unclosed here. |

$^*$**Note on `ML-DSA` public keys (`uncompressed t supplied` vs. `FIPS 204` compressed $t_1$):** The `ML-DSA` key-recovery rows above assume the uncompressed Module-LWE vector $t = A s_1 + s_2 \bmod q$ is supplied (matching Dilithium's standard security reduction). Deployed `FIPS 204` public keys drop the $13$ low bits $t_0$ of $t$. Typically $\|t_0\|_2 \gg \sqrt{q}$. In that regime, absorbing $t_0$ into the error term prevents us from establishing the required dense-submodule condition for this direct reduction (see [modules/06_mldsa_and_msis/NOTE.md](modules/06_mldsa_and_msis/NOTE.md) for $t_0$-enumeration and list-decoding discussions).

---

## Repository Structure

- **[paper_anchor.json](paper_anchor.json)** — Pinned manuscript citation metadata (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`, PDF `sha256`, and notation conventions).
- **[AGENTS.md](AGENTS.md)** — CLI and JSON schema reference for automated tools and AI assistants.
- **[LICENSE](LICENSE)** — MIT License.
- **`evaluator/`** — Cost and applicability calculator:
  - [evaluator/query_costs.py](evaluator/query_costs.py) — Standalone CLI (`--list-presets`, `--preset`, `--custom`, `--spec`, `--beta`, `--show-beta-sweep`, `--json`).
  - [evaluator/presets.json](evaluator/presets.json) — Built-in lattice and cryptographic benchmark presets.
  - [evaluator/test_query_costs.py](evaluator/test_query_costs.py) — `unittest` suite for the evaluator.
- **`common/`** — Shared interval and decimal formatting utilities ([common/numfmt.py](common/numfmt.py) and [common/formatting_smoke_check.py](common/formatting_smoke_check.py)).
- **`modules/`** — Self-contained mathematical notes and verification scripts (`NOTE.md`, `verify_*.py`, `stdout.json`):
  - [modules/01_core_collimation_and_dgs/NOTE.md](modules/01_core_collimation_and_dgs/NOTE.md) — Core quantum collimation, leaf preparation, `Unit-SVP`, `Dual DGS`, `Z-LIP`, and `Approx Ideal-SVP` (`Parts 1, 4, 5`).
  - [modules/02_generalized_integral_lattices/NOTE.md](modules/02_generalized_integral_lattices/NOTE.md) — Generalized-integral lattices ($2^\kappa L \subseteq L^*$), `Barnes-Wall LIP`, Schur-complement gluing, and the $\mathcal{S}_{\ge 1}$ hardness barrier.
  - [modules/03_cm_bishape_part3/NOTE.md](modules/03_cm_bishape_part3/NOTE.md) — Direct CM bi-shape reduction for `Part 3` on free power-of-two cyclotomic modules (avoiding real-subfield rank doubling).
  - [modules/04_rankl_section22_descent/NOTE.md](modules/04_rankl_section22_descent/NOTE.md) — `Part 3` dense-submodule subroutine bounds, `RankTwo_N` subfield recursion, and `Section 22` higher-rank / `BKZ-\beta` descent models.
  - [modules/05_mlkem_rlwe_and_fhe/NOTE.md](modules/05_mlkem_rlwe_and_fhe/NOTE.md) — Random-key `ML-KEM-512/768/1024` key-recovery bounds and `Bossuat et al. (2025)` FHE `Ring-LWE` parameter sets.
  - [modules/06_mldsa_and_msis/NOTE.md](modules/06_mldsa_and_msis/NOTE.md) — `ML-DSA-44/65/87` key recovery (`uncompressed t supplied` vs. `FIPS 204` compressed $t_1$) and `Module-SIS` forgery analysis.
  - [modules/07_falcon_ntru_and_orders/NOTE.md](modules/07_falcon_ntru_and_orders/NOTE.md) — `Falcon-512/1024` (standard vs. weak-key regime), `NTRU-HPS/HRSS`, and lattices over non-maximal orders.
  - [modules/08_number_fields_and_codes/NOTE.md](modules/08_number_fields_and_codes/NOTE.md) — General number-field towers (`Remark 23.10`, radical fields, `NTRU Prime`) and code-based schemes.
  - [modules/09_gl4_specht_murphy_ranktwo/NOTE.md](modules/09_gl4_specht_murphy_ranktwo/NOTE.md) — Integral $\mathrm{GL}_4$ Weyl-module structure and rank-$4$ Asai reduction for `RankTwo_N`.
- **`frontier/`** — Known pitfalls and open algorithmic directions:
  - [frontier/POTENTIAL_IMPROVEMENTS.md](frontier/POTENTIAL_IMPROVEMENTS.md) — Candidate directions for improving the algorithms.
  - [frontier/OBSTRUCTIONS.md](frontier/OBSTRUCTIONS.md) & [frontier/verify_obstructions.py](frontier/verify_obstructions.py) — Specific naive algebraic shortcuts that fail.
  - `frontier/harnesses/` — Standalone small-dimension test harnesses for the directions in [frontier/POTENTIAL_IMPROVEMENTS.md](frontier/POTENTIAL_IMPROVEMENTS.md).

---

## References

- **Anthropic (Nov 2026)** — Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026 (`283` pp., `commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`).
- **`[BDGL16]`** — A. Becker, L. Ducas, N. Gama, and T. Laarhoven, *"New directions in nearest neighbor searching with applications to lattice sieving"*, SODA 2016, 10–24.
- **`[BN24]`** — H. Bambury and P. Q. Nguyen, *"Improved provable reduction of NTRU and hypercubic lattices"*, PQCrypto 2024 (`ePrint 2024/601`).
- **`[CL21]`** — A. Chailloux and J. Loyer, *"Lattice sieving via quantum random walks"*, ASIACRYPT 2021, LNCS 13093, 63–91.
- **`[CN11]`** — Y. Chen and P. Q. Nguyen, *"BKZ 2.0: Better lattice security estimates"*, ASIACRYPT 2011, LNCS 7073, 1–20.
- **`[DKL+18]`** — L. Ducas, E. Kiltz, T. Lepoint, V. Lyubashevsky, P. Schwabe, G. Seiler, and D. Stehlé, *"CRYSTALS-Dilithium: A lattice-based digital signature scheme"*, IACR TCHES 2018(1), 238–268.
- **`[DPPvW22]`** — L. Ducas, E. W. Postlethwaite, L. N. Pulles, and W. van Woerden, *"Hawk: Module LIP makes lattice signatures fast, compact and simple"*, ASIACRYPT 2022, LNCS 13794, 65–94 (`ePrint 2022/1155`, Section 4.2).
- **`[Duc24]`** — L. Ducas, *"Provable lattice reduction of $\mathbb{Z}^n$ with blocksize $n/2$"*, Des. Codes Cryptogr. 92, 909–916 (2024) (`ePrint 2023/447`, Section 1).
- **`[LLL82]`** — A. K. Lenstra, H. W. Lenstra Jr., and L. Lovász, *"Factoring polynomials with rational coefficients"*, Math. Ann. 261(4), 515–534 (1982).
