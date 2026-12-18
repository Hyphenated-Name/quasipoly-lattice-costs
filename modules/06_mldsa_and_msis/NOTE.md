# Module 06: ML-DSA-44 / 65 / 87 and Module-SIS Admissibility, Cost, and Forgery Analysis

**Canonical Reference:** Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026 (`283` pp.), [`01-quasi-polynomial-quantum-algorithms.pdf`](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf) (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`, `sha256 7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22`).
**Standalone Verifier:** `verify_mldsa_and_msis.py` (`OMP_NUM_THREADS=1 python3 -I -B -O -W error`, byte-identical across `gmpy` and `MPMATH_NOGMPY=1`)
**Precomputed Reference Output:** `stdout.json`
**Query-Costs Provider:** `provider.py`

> **Logarithm Convention.** Throughout this note, $\log_2$ denotes the base-$2$ logarithm and $\ln$ denotes the natural logarithm, whereas the cited paper writes $\log$ for $\log_2$ and $\ln$ for the natural logarithm.

---

## 0. Overview and Cost Estimates by Problem

This module studies three problems at the NIST `ML-DSA-44`, `ML-DSA-65`, and `ML-DSA-87` (`FIPS 204`) parameter sets ($n = 256$ over $R_q = \mathbb{Z}_q[X]/(X^{256}+1)$ with prime $q = 8{,}380{,}417 = 2^{23} - 2^{13} + 1$). What can be proved depends on what input is available and what the algorithm is trying to recover:

- **Key recovery with full $t$ supplied (`uncompressed t supplied`, `estimates.complete_proved`).** Given $A$ and $t = A s_1 + s_2 \bmod q$ (the `Module-LWE` input in the Dilithium / `ML-DSA` security reduction), we prove an average-case expected-work upper bound for recovering the modeled short secret $(s_1, s_2)$ on a certified $\ge 99.9998\%\text{–}99.9999999\%$ fraction of random keys (`problem_model = "average_case_random_key"`). Every headline row states **`uncompressed t supplied`** explicitly so it is never conflated with deployed compressed public keys. See Section 1.
- **Signature forgery vs. homogeneous `Module-SIS` kernel (`standard pk = (rho, t_1)`).** Finding a short vector in the homogeneous `Module-SIS` kernel $A z_1 + z_2 \equiv 0 \pmod q$ (`Theorem D(a)`) and producing a valid hash-coupled Fiat-Shamir `SelfTargetMSIS` / `MakeHint` signature are separate problems. We report homogeneous kernel subroutine bounds (`estimates.withheld_pending_transfer`; proved at the subroutine level for `ML-DSA-44/65` at $k_{\mathrm{SIS}} \in \{9, 12\}$, and additionally conditional on extending `Module 04`'s $k \le 12$ classical caller/return envelopes to $k_{\mathrm{SIS}} = 16$ on `ML-DSA-87`) alongside heuristic estimates for signature forgery (`estimates.complete_heuristic`). See Section 3.
- **Key recovery from a deployed public key (`pk = (rho, t_1)`, `Power2Round` $d = 13$).** `FIPS 204` publishes only $t_1$, dropping the $13$ low bits $t_0$ of $t$. We give conditional subroutine cost bounds (`estimates.withheld_pending_transfer`) for two routes from $t_1$ (outer $t_0$-enumeration and direct $J \ge 2$ ring-halving); an end-to-end key-recovery bound from $t_1$ remains open here. See Section 4.

### Cost Estimates by Problem ($n = 256, q = 8{,}380{,}417$)

Cost entries below are base-$2$ logarithms ($\log_2$) unless a row notes otherwise. The row label and evidence column specify the unit and status: elementary quantum gate upper bounds (`<=`), composed classical bit-operation upper bounds (`<=`, $\log_2$ bit-ops), algorithm-class lower bounds (`>=`, $\log_2$ gates or $\log_2$ leaves), heuristic quantum gate estimates, and standalone `BKZ` Core-SVP proxies use distinct units.

| Problem Formulation & Algorithm (Sec. A: uncompressed t supplied; Secs. B-C: standard pk) | Evidence & Model | `ML-DSA-44` | `ML-DSA-65` | `ML-DSA-87` |
| :--- | :--- | :---: | :---: | :---: |
| **A. Key Recovery (`uncompressed t supplied`: $t = A s_1 + s_2 \bmod q$, $m_{\mathrm{sub}}=2/3/3, k=7/9/11$)** | | | | |
| Classical Primal `uSVP` `BKZ` (`[BDGL16]`, $0.292\beta$ core-SVP proxy) | `[Heuristic]` (`estimate`, classical) | `123.81` ($\beta=424$) | `182.21` ($\beta=624$) | `252.00` ($\beta=863$) |
| Quantum Primal `uSVP` `BKZ` (`[CL21]`, $0.257\beta$ core-SVP proxy) | `[Heuristic]` (`estimate`, quantum) | `108.97` ($\beta=424$) | `160.37` ($\beta=624$) | `221.79` ($\beta=863$) |
| Single-Tree Section 34 Dual-Basis Floor ($m_{\mathbb{Z}}=1280/1536/2048$, $\log_2$ gates) | `[Proved]` (`>=`, $\log_2$ gates, 1-tree class) | `>= 139.49` | `>= 143.29` | `>= 170.21` |
| `Part-3` Schur Syntactic Degree Floor (`Prop. 24.1(a)`, $\delta=2k$, $k=5/6/8$, $\log_2$ leaves) | `[Cited]` + `[Proved]` (`>=`, $\log_2$ leaves) | `>= 27,852.34` | `>= 62,722.30` | `>= 228,095.28` |
| `Single-Scale Real-Subfield O_128` (`uncompressed t supplied`, $\delta=14/18/22$, $\Pr[G] \ge 0.999998486+$) | `[Proved]` (`<=`, avg-case random key) | `5.224346064e10` | `3.555666193e11` | `1.800944798e12` |
| `Multi-Scale Real-Subfield O_128` (`uncompressed t supplied`, $\delta=14/18/22$, $\Pr[G] \ge 0.999998486+$) | `[Proved]` (`<=`, avg-case random key) | `5.137576202e10` | `3.534777249e11` | `1.793358507e12` |
| `Single-Scale CM Bi-Shape` (`uncompressed t supplied`, $k=7/9/11$, $\Pr[G] \ge 0.999998486+$) | `[Proved]` (`<=`, avg-case random key) | `4.924596450e9` | `2.991977134e10` | `1.559414385e11` |
| **`Multi-Scale CM Bi-Shape`** (`uncompressed t supplied`, $k=7/9/11$, $\Pr[G] \ge 0.999998486+$) | **`[Proved]` (`<=`, avg-case random key)** | **`4.815825536e9`** | **`2.966690526e10`** | **`1.549866495e11`** |
| Composed Classical Bit-Ops (`log2 B_C`, `Multi-Scale CM` / `Multi-Scale Real`, incl. Bareiss extraction) | `[Proved]` (`<=`, $\log_2$ bit-ops) | `1.279612002e6` / `4.012955002e6` | `3.171444002e6` / `1.051811602e7` | `7.244258002e6` / `2.368399902e7` |
| Without `BKZ`: `4-Assumption CM Bi-Shape` (`uncompressed t supplied`, $\ell=2, k=7/9/11$) | `[Heuristic]` (`estimate`) | `1.162e9` | `5.374e9` | `1.884e10` |
| Without `BKZ`: `Section 22 Rank-ell Quantum Approx` (`uncompressed t supplied`, $\ell^*=4$) | `[Heuristic]` (`estimate`) | `1.014e9` | `4.770e9` | `1.697e10` |
| `Section 22 Rank-ell [CN11] BKZ-100` (`uncompressed t supplied`, $\ell^*=7$, `[cl/visit: 60.8]`) | `[Heuristic]` (`estimate`, quantum gates) | `9.177e8` | `4.401e9` | `1.588e10` |
| `Section 22 Sub-Direct [CN11] BKZ` (`uncompressed t supplied`, $\beta=414/614/696$) | `[Heuristic]` (`estimate`, quantum gates) | `8.489e8` (`[cl/visit: 152.9]`) | `4.094e9` (`[cl/visit: 211.3]`) | `1.495e10` (`[cl/visit: 235.2]`) |
| `Section 22 Full HKZ-768 Sieve` (`uncompressed t supplied`, $\ell=6$, `[cl/visit: 242.8]`) | `[Heuristic]` (`estimate`, quantum gates) | `8.166e8` | `4.022e9` | `1.479e10` |
| **B. Section 13 `Module-SIS` Analysis & Forgery (`standard pk = (rho, t_1)`)** | | | | |
| Quantum `[DKL+18]` Strong `sUF-CMA` / `UF-CMA` (`[CL21]` core-SVP proxy) | `[Heuristic]` (`estimate`) | `107.17` / `108.71` | `154.97` / `163.97` | `223.08` / `233.61` |
| Quantum `[DKL+18]` Direct `MakeHint` Signature Forgery (`[CL21]` core-SVP proxy) | `[Heuristic]` (`estimate`) | `131.07` ($\beta=510$) | `181.44` ($\beta=706$) | `257.77` ($\beta=1003$) |
| Homogeneous `MSIS` Kernel (`Theorem D(a)` + `Real-Subfield O_128`, $\delta=18/24/32$) | `[Conditional Subroutine]` (withheld) | `3.560e11` | `3.680e12` | `4.071e13` |
| Homogeneous `MSIS` Kernel (`Theorem D(a)` + `Multi-Scale CM Bi-Shape`, $\zeta,\zeta'$) | `[Conditional Subroutine]` (withheld) | `2.967e10` | `3.241e11` | `3.569e12` |
| Section 13 Direct Signature (`Without BKZ` $\ell=2$ / `[CN11] BKZ-100`, $k_{\mathrm{SIS}}=9/12/16$) | `[Heuristic]` (`estimate`) | `5.374e9` / `4.401e9` | `3.260e10` / `2.782e10` | `2.056e11` / `1.819e11` |
| **C. Deployed `FIPS 204` Compressed Key Recovery (`pk = (rho, t_1)`, $d=13$)** | | | | |
| Classical / Quantum `[BG14]` Rounded `BKZ` ($\tau = 1$ core-SVP proxy) | `[Heuristic]` (`estimate`) | `266.01` / `234.13` | `371.13` / `326.65` | `501.66` / `441.53` |
| Exact $t_0$-Enumeration + `Multi-Scale CM Bi-Shape` (`0` LWR hyp., $+6656/9984/13312$ branch bits, $k=7/9/12$) | `[Conditional Subroutine]` (withheld) | `4.816e9` | `2.967e10` | `3.241e11` |
| Direct $J \ge 2$ Ring-Halving (`Theorem M06.7`, $J=25/60/39, k_*=49/119/77$; requires $k_* > 12$ `M04` envelope ext.) | `[Conditional Subroutine]` (withheld) | `4.289e17` | `6.826e20` | `1.868e19` |

```provider-row-inventory
preset complete_proved withheld_pending_transfer
mldsa44_uncompressed_t 4 0
mldsa65_uncompressed_t 4 0
mldsa87_uncompressed_t 4 0
mldsa44_msis_forgery 0 3
mldsa65_msis_forgery 0 3
mldsa87_msis_forgery 0 3
mldsa44_fips204_rounded_t1 0 2
mldsa65_fips204_rounded_t1 0 2
mldsa87_fips204_rounded_t1 0 2
```

---

## 1. Uncompressed-$t$ Module-LWE (`uncompressed t supplied`)

### 1.1 Algebraic Foundations & Explicit $n = 256$ Admissibility (`Lemma M06.1`, `Proposition M06.2`)

- **Lemma M06.1 (Sub-Gaussian Moment Generating Functions, `[Proved]`).** By Euler-Weierstrass product majorization of $\sinh((2\eta+1)\lambda/2)/((2\eta+1)\sinh(\lambda/2))$, discrete uniform secrets $X \sim \mathrm{Unif}(\{-\eta, \dots, \eta\})$ satisfy $\mathbb{E}[\exp(\lambda X)] \le \exp(\lambda^2 \sigma^2 / 2)$ for all $\lambda \in \mathbb{R}$ with exact variance $\sigma^2 = \eta(\eta+1)/3$ (`2` for $\eta = 2$ on `ML-DSA-44 / 87`, `2.0x` sharper than Hoeffding proxy `4`; `20/3` for $\eta = 4$ on `ML-DSA-65`, `2.4x` sharper than Hoeffding proxy `16`), verified in $80$-digit `mpmath.iv` arithmetic.
- **Proposition M06.2 (Full CRT Splitting, Row-Rank Determinant, and Concrete $n = 256$ Admissibility, `[Proved]`).**
  1. Because $q - 1 = 8{,}380{,}416 = 512 \times 16{,}368$, $\Phi_{512}(X) = X^{256}+1$ splits completely over $\mathbb{F}_q$ into $256$ linear factors (`smallest primitive root` $10$, $\zeta_{512} \equiv 1{,}921{,}994 \pmod q$). Across **all $16{,}368$ cosets** of $\mu_{512}$ in $\mathbb{F}_q^\times$, exact $4{,}096$-bin Lipschitz midpoint outward pruning plus $60$-digit `mpmath.iv` interval refinement (`zero float preselection`) certifies $\Pr[s(u) \equiv 0 \pmod q] \le \frac{1}{q} + 2^{-507.6}$ for $\eta = 2$ and $\le \frac{1}{q} + 2^{-704.9}$ for $\eta = 4$.
  2. Using the radial semistable-ideal bound on $R = \mathbb{Z}[X]/(X^{256}+1)$, every ideal $\mathfrak{a} \mid qR$ satisfies `Definition 12.5` with **`t_0(256) = 6.805694`** (`large-modulus step threshold` $\sqrt{2}\,t_0(256) = 9.624705$), replacing `Lemma 12.13`'s asymptotic *"sufficiently large $n$"* hypothesis at concrete $n = 256$.

### 1.2 Random-Key $J = 1$ Certificates (`Theorem M06.3`), Full $7$-Step `RankTwo_{128}` Composition (`Theorem M06.4`), & 3-Step Consumer Bridge (`Theorem M06.4b`)

1. **Certified $J = 1$ Random-Key Coverage Event $G$ (`Theorem M06.3`, `[Proved]`):** Under the repository's [README.md](../../README.md) pseudorandom-as-random input convention ($A \sim \mathrm{Unif}(R_q^{k_{\mathrm{pub}} \times d_{\mathrm{cols}}})$ independent of $(s_1, s_2) \sim \mathrm{Unif}([-\eta, \eta]^{d_{\mathrm{cols}}} \times [-\eta, \eta]^{k_{\mathrm{pub}}})$, recovering the modeled algebraic short vectors $(s_1, s_2)$ rather than `FIPS 204` seed bytes), $80$-digit `mpmath.iv` tail and divisor-sum union bounds certify $J = 1$ and positive planted-line slope gap across all $g \in \{1, \dots, r_Q\}$ on:
   - **`ML-DSA-44` ($m_{\mathrm{sub}} = 2, r_Q = 6, k = 7, w = 24.66 = 1233/50$):** $\Pr[G] \ge 0.999998486$, $\Delta_{\min} \ge 0.933380$ nats.
   - **`ML-DSA-65` ($m_{\mathrm{sub}} = 3, r_Q = 8, k = 9, w = 43.87 = 4387/100$):** $\Pr[G] \ge 0.999999824$, $\Delta_{\min} \ge 0.940509$ nats.
   - **`ML-DSA-87` ($m_{\mathrm{sub}} = 3, r_Q = 10, k = 11, w = 23.87 = 2387/100$):** $\Pr[G] \ge 0.999999999$ (`downward binary64 floor 0.9999999989999999`), $\Delta_{\min} \ge 0.245817$ nats.
2. **Full $7$-Step `RankTwo_{128}` Quantum & Classical Composition (`Theorem M06.4`, `[Proved]`):** Both the unconditional totally real $\mathcal{O}_{128}$ route ($\delta = 2k \in \{14, 18, 22\}$) and the conjugate-invariant CM bi-shape route ($k \in \{7, 9, 11\}$, via `Module 03` off-diagonal closure with cubed two-copy snapping factor $3200 (1025/1024)^3 < 3216$) compose local `Part 3 + Part 5` costs with the full $7$-step degree-halving `RankTwo_{128}` tower down to $J = 1$ (`propagating Definition C.2 restricted-shear child bit-lengths and 2 recursive calls per Stage-2 visit at every level`), using the same full 7-step `RankTwo_{128}` quantum and classical recurrence as `Module 04` (evaluated at rank-specific root input cap `30 n k` and `exact_small_schur_cap = 6`).
3. **3-Step End-to-End Average-Case Consumer Bridge (`Theorem M06.4b`, `[Proved Here]`):**
   - **Step 1 (Unweighted Graph-Extension Free Basis & Common-Cleared Metric Height):** The block-triangular free $R$-basis $B_{\mathrm{DSA}}$ of $M = \{(e_{\mathrm{sub}}, x, w a) : e_{\mathrm{sub}} \equiv t_{\mathrm{sub}} a - A_{\mathrm{sub}} x \pmod q\}$ has `Steinitz class 0`, constant positive rational factor determinant $q^{m_{\mathrm{sub}}} w$, and place-independent Hermitian Gram determinant $q^{2 m_{\mathrm{sub}}} w^2$ across all $128$ complex places for **every** $A_{\mathrm{sub}}$ and $t_{\mathrm{sub}}$ (`zero invertible-minor side condition`). Clearing by $d_w \in \{50, 100\}$ gives common-cleared metric height $b_{\mathrm{req}} = 3\max(\mathrm{bits}(d_w), \mathrm{bits}(a_w), \mathrm{bits}(q d_w)) + \lceil\log_2(n k)\rceil + 2 \in \{100, 104\}$ bits, strictly below the $4$ per-route caps $30 n k \in \{53{,}760,\, 69{,}120,\, 84{,}480\}$ (`minimum headroom 53,660 bits`).
   - **Step 2 (Canonical-Wrapper First-Term Isolation):** At priced accuracy $\eta_{\mathrm{app}} = \frac{1}{2N} = \frac{1}{256}$ (`polygon tolerance` $\varepsilon_{\mathrm{poly}} = \frac{3}{16}\eta_{\mathrm{app}} = \frac{3}{4096}$), every level satisfies $\Delta_{\min} \ge 0.245817 > \eta_{\mathrm{app}} > 2\varepsilon_{\mathrm{poly}} = \frac{3}{2048}$ (`2 Delta_min > 3/2048` in CM twice-degree normalization, isolating the planted rank-$1$ $R$-line $M_1 = R \cdot (s_{2,\mathrm{sub}}, s_1, w)$; on the totally real $\mathcal{O}_{128}$ restriction, the restricted submodule has rank $2$ over $\mathcal{O}_{128}$ with the same slope gap $\Delta_{\min}$ and even-rank polygon deficit $\ge \Delta_{\min} > \varepsilon_{\mathrm{poly}} = \frac{3}{4096}$), isolating $M_1$ (exact $\mathbb{Z}$-rank $n = 256$) as the unique first nonzero term of `Theorem 14.1(b)` / `Theorem 17.16`'s output chain on event $G$.
   - **Step 3 (Deterministic Bareiss Unimodular Secret Extraction, Bit-Operation Pricing, & Fail-Safe Bounded Abort):** Given `Approx`'s returned canonical-chain first term $M_1$ (`represented in B_DSA R power-basis coordinates {1, zeta, ..., zeta^(n-1)} on CM, or in the paired restricted O_128 integral coordinates (theta_0, ..., theta_{N-1}, zeta * theta_0, ..., zeta * theta_{N-1}) with theta_0 = 1 and theta_j = zeta^j - zeta^(2N-j) on Real, which expands into the R power basis via an exact sparse unimodular Z-matrix of row l_1-norm <= 2 costing at most +1 coefficient bit`) with entry bit-length cap exponent $h = \lceil\log_2 H_{\mathrm{out}}\rceil$ (`138 + 18 log2 N + 8 log2_P + log2_S` on Real; `145 + 28 log2 N + 18 log2_P + log2_S` on CM, so every entry has bit-length $\le H_{\mathrm{out}} \le 2^h$), the consumer screens $\mathbb{Z}$-rank $n$ and entry bit-length $\le 2^h$, maps restricted real coordinates into the $R$ power basis (`on the Real route`) and multiplies by $d_w B_{\mathrm{DSA}}$ to convert to common-cleared ambient coordinates of bit-length $\le H_{\mathrm{amb}} = 2^h + H_{\mathrm{payload}} + \lceil\log_2(n k)\rceil + 2$ (`W_conv <= 2^16 (k n)^3 H_amb^2` bit operations, covering both the `<= +1`-bit real basis expansion and $d_w B_{\mathrm{DSA}}$, and dividing the last $R$-block by $a_w$ to recover $\tilde{\Pi}_{\mathrm{last}}$), solves $\tilde{\Pi}_{\mathrm{last}} c = e_1$ via exact fraction-free integer Bareiss elimination (`verifying det in {+1, -1}`), recovers $\hat{s}_1$ and the full $k_{\mathrm{pub}}$-row error $\hat{s}_2 = (t - A \hat{s}_1) \bmod^{\pm} q$, and checks $\|(\hat{s}_1, \hat{s}_2)\|_\infty \le \eta$ (guaranteeing recovery of $(s_1, s_2)$ on event $G$ and terminating with a bounded fail-safe abort $\perp$ whenever extraction or validation fails). Its total bit-operation cost
     $$W_{\mathrm{extract}} \le 2^{16} (k n)^3 H_{\mathrm{amb}}^2 + 2^{20} n^5 (H_{\mathrm{amb}} + \lceil\log_2(n+1)\rceil + 2)^2 + 2^{18} ((d_{\mathrm{cols}} + k_{\mathrm{pub}} + 1)n)^3 (H_{\mathrm{amb}} + \mathrm{bits}(q) + 4)^2$$
     satisfies $\log_2 W_{\mathrm{extract}} \in [8.861820045 \times 10^5,\, 1.519154803 \times 10^7]$, sitting $\ge 393{,}429$ `log_2` bits below `Module 04` / `Theorem M06.4`'s composed classical ceiling $\log_2 B_{C,\mathrm{M04}}$ on every route and outward `log2`-summed into $B_C = B_{C,\mathrm{M04}} + W_{\mathrm{extract}}$ (`verified alongside positive unit-and-SL_8(Z)-scrambled fixtures in both R power-basis and restricted (theta_j, zeta * theta_j) B_DSA coordinates and 4 negative-control abort fixtures`).

> **Without-`BKZ` Regimes vs. With-`[CN11]`-`BKZ-beta` Tradeoff Curve (`Section 22`).** `verify_mldsa_and_msis.py` and `provider.py` separate **Without-`BKZ` regimes** (`without_bkz_regimes`: $\ell = 2$ multi-scale and recursive quantum `Approx` at $\ell^* = 4$) from the **With-`[CN11]`-`BKZ-beta` tradeoff curve** (`bkz_beta_curve` across $\beta \in [100, 1024]$). Outer quantum circuit costs (`log2_elementary_quantum_gates`) and inner classical `BKZ-beta` / `HKZ` costs (`inner_classical_ops_per_visit_log2`, `inner_classical_ops_log2`) are reported separately in their native units.

---

## 2. Algorithm-Class Lower Bounds (`Section 2`, `95`-Digit `ROUND_FLOOR`)

All lower bounds below apply strictly within their stated algorithmic classes (they are **not** unconditional lower bounds across arbitrary quantum circuits):

1. **Single-Tree Section 34 Dual-Basis Floors (`>=`, `[Proved]` within no-BKZ Section 34 + Section 37 $2$-bit collimation):** Evaluating the Section 37 $2$-bit collimation tree under the Section 34 no-BKZ dual-basis window $\kappa = \lceil \log_2(3 m_{\mathbb{Z}}^2 / (64\pi^2)) \rceil$ yields `>= 139.49 / >= 143.29 / >= 170.21` $\log_2$ gates at least-favorable `Module-LWE` ranks $m_{\mathbb{Z}} = 1280 / 1536 / 2048$ (`>= 172.93 / >= 179.67 / >= 209.41` at full `Module-SIS` ranks $m_{\mathbb{Z}} = 2304 / 3072 / 4096$).
2. **`Part-3` Schur-Module Floors (`>=`, `[Cited]` + `[Proved]` within `Construction 17.13` / `Part 3` + `Section 34/37`):** Under the real-subfield embedding rank $\delta = 2k$ and syntactic degree floor `Proposition 24.1(a)` ($m_{\min} = \delta^2 = (2k)^2$), any `Part-3` instantiation in this class requires `>= 27,852.34 / >= 62,722.30 / >= 228,095.28` $\log_2$ leaves even at least-favorable rank $k = 5 / 6 / 8$.

---

## 3. Section 13 Module-SIS Kernel Bounds vs. Signature Forgery (`Theorem M06.5`)

- **Exhaustive `FIPS 204` Residue Windows & `[DKL+18]` Baselines:** Exhaustive verification over all $q = 8{,}380{,}417$ residues confirms interior `Decompose` / `UseHint` $h = 0$ width $2\gamma_2$ (`190,464` on `ML-DSA-44`, `523,776` on `ML-DSA-65 / 87`), with `[DKL+18]` `MakeHint` direct existential forgery at `BKZ-510 / 706 / 1003` (`131.07 / 181.44 / 257.77` quantum `[CL21]` bits).
- **Theorem M06.5(a) (`[Proved]` Steinitz Freeness $h_{\mathrm{Steinitz}} = 0$):** Because `FIPS 204` verification carries an explicit identity block $I_{k_{\mathrm{pub}}}$ on $z_2 = -r_0$, both $X_w$ and $X_w^\vee$ are strictly free $R$-modules (`Steinitz class 0`) with rational place-independent determinant across all $128$ complex places (`relative error < 10^{-55}`).
- **Theorem M06.5(b) (Homogeneous `MSIS` Kernel Subroutine Bounds vs. `[Heuristic]` Direct Signature Forgery):** `Theorem D(a)` covers homogeneous kernel thresholds $\zeta, \zeta'$ across all three levels at $J = 1$ ($k_{\mathrm{SIS}} \in \{9, 12, 16\}$), with real-subfield $\mathcal{O}_{128}$ homogeneous kernel bounds `3.560e11 / 3.680e12 / 4.071e13` and multi-scale CM bi-shape homogeneous kernel bounds `2.967e10 / 3.241e11 / 3.569e12` $\log_2$ gates (`withheld in withheld_pending_transfer as [Conditional Subroutine] pending homogeneous-to-inhomogeneous hash-coupled SelfTargetMSIS / MakeHint transfer, plus extending Module 04's proved k <= 12 / delta <= 24 classical caller and return-height envelopes to k_SIS = 16 / delta = 32 on ML-DSA-87`). Direct Fiat-Shamir signature forgery via Section 13 coset Gaussian sampling remains `[Heuristic]` (`direct_accepted_signature_proved_via_sec13_alone = False`).
- **Non-Free Ambient Projective CM Modules & Potential Improvements:** Extending ambient bi-shape `Part 3` directly to general non-free projective CM $R$-modules $X \cong R^{k-1} \oplus \mathfrak{a}$ with $[\mathfrak{a}] \ne 0 \in \mathrm{Cl}(K)$ lies outside the proof given here. Candidate directions for lowering `Part 3` costs are outlined in [POTENTIAL_IMPROVEMENTS.md](../../frontier/POTENTIAL_IMPROVEMENTS.md).

---

## 4. Deployed Compressed FIPS 204 Public Keys `pk = (rho, t_1)` (`Proposition M06.6`, `Theorem M06.7`)

1. **Exact `Power2Round` Residue Law (`[Proved]`):** Over $u \sim \mathrm{Unif}(\mathbb{Z}_q)$, $t_0 = u \bmod^{\pm} 2^{13}$ has exact mean $\mu = \frac{4{,}190{,}208}{8{,}380{,}417}$, $+1/2$-centered second moment $\frac{187{,}466{,}729{,}742{,}337}{33{,}521{,}668}$, and $80$-digit certified sub-Gaussian proxy $\tau_{\mathrm{sg}}^2 = \frac{89{,}478{,}485}{16}$.
2. **Proposition M06.6 (Proper Row-Subsampling Obstruction, `[Proved]`):** Every proper row subsample $1 \le m_{\mathrm{sub}} < k_{\mathrm{pub}}$ on $\mathsf{pk} = (\rho, t_1)$ satisfies $\Gamma_{\mathrm{BG14}} \le 0.836164 < 1$ and is `Theorem C`-inadmissible without guessing (`0/1,500 genuine FIPS 204 Algorithm 6 SHAKE keys achieve positive unguessed J = 1 gap`).
3. **Theorem M06.7 (Withheld Compressed-Key Subroutine Routes, `[Conditional Subroutine]`):** Both exact $t_0$-enumeration + `Multi-Scale CM Bi-Shape` (`4.816e9 / 2.967e10 / 3.241e11` $\log_2$ gates across $2^{13 n m_{\mathrm{sub}}}$ branches at $k = 7 / 9 / 12$) and direct $J \ge 2$ ring-halving (`4.289e17 / 6.826e20 / 1.868e19` $\log_2$ gates at $J = 25 / 60 / 39, k_* = 49 / 119 / 77$) remain in `estimates.withheld_pending_transfer` (`[Conditional Subroutine]`) pending outer non-gap branch termination, $J \ge 2$ consumer extraction transfer, and—on the direct $J \ge 2$ ring-halving route—extending `Module 04`'s proved $k \le 12$ ($\delta \le 24$) classical caller and return-height envelopes to $k_* \in \{49, 119, 77\}$ ($\delta \in \{98, 238, 154\}$).

---

## 5. Standalone Reproduction

From the repository root:

```bash
OMP_NUM_THREADS=1 python3 -I -B -O -W error modules/06_mldsa_and_msis/verify_mldsa_and_msis.py
```

Recomputes all `80`-digit `mpmath.iv` certificates, Bareiss extraction fixtures, and `15` negative controls from scratch, verifies exact UTF-8 LF byte-for-byte agreement with `stdout.json` for the selected arithmetic backend, and prints a one-line `OK` summary. For a cross-backend check, run once with `gmpy` enabled and again with `MPMATH_NOGMPY=1`. Use `--out <path>` to save a separate report or `--write-stdout` to replace the reference file.

---

## 6. Citations

- Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026 (`283` pp., `commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`).
- NIST, *FIPS 204: Module-Lattice-Based Digital Signature Standard*, August 2024.
- `[CN11]` Y. Chen and P. Q. Nguyen, *"BKZ 2.0: Better Lattice Security Estimates"*, ASIACRYPT 2011, LNCS 7073, 1--20.
- `[DKL+18]` L. Ducas, E. Kiltz, T. Lepoint, V. Lyubashevsky, P. Schwabe, G. Seiler, D. Stehle, *"CRYSTALS-Dilithium: A Lattice-Based Digital Signature Scheme"*, IACR TCHES 2018(1), 238--268.
- `[BDGL16]` A. Becker, L. Ducas, N. Gama, T. Laarhoven, *"New directions in nearest neighbor searching with applications to lattice sieving"*, SODA 2016, 10--24.
- `[CL21]` A. Chailloux, J. Loyer, *"Lattice sieving via quantum random walks"*, ASIACRYPT 2021, LNCS 13093, 63--91.
- `[Laa15]` T. Laarhoven, *"Search problems in cryptography: From fingerprinting to lattice sieving"*, PhD thesis, Eindhoven University of Technology, 2015 (`see also CRYPTO 2015, LNCS 9215, 3--22`).
- `[BG14]` S. Bai, S. D. Galbraith, *"Lattice decoding attacks on binary LWE"*, ACISP 2014, LNCS 8544, 322--337.
