# Module 01: Core Quantum Collimation, Dual Gaussian Sampling, `Unit-SVP`, `Z-LIP`, and Tensor-Free `Ideal-SVP`

**Companion verifier:** [`verify_core_collimation_and_dgs.py`](verify_core_collimation_and_dgs.py) | **Committed output:** [`stdout.json`](stdout.json)

**Primary manuscript reference:** Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026 (`https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf`, commit `6bb031d7ecd6f25331359cd20e5d4333f389da9b`), Parts 1, 4, and 5 (`Theorem 1.4`, `Corollary 1.5`, `Theorem 5.2`, `Propositions 7.3–7.5`, `Theorem 26.3`, `Section 28`, `Section 29`, `Section 30`, `Theorem 31.2`, `Section 34`, `Section 37`, `Proposition 38.1`, `Theorem 38.3`, `Corollary 38.4`, `Theorem 38.5`, `Appendix A`, and `Appendix B`).

> **Logarithm Convention:** Throughout this repository, $\log_2$ (`log2_*` in code/JSON) denotes the base-$2$ logarithm and $\ln$ (`ln_*` in code/JSON) denotes the natural logarithm; by contrast, the November 2026 manuscript (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`) writes unsubscripted $\log$ for $\log_2$ and $\ln$ for the natural logarithm.

---

## 1. Scope and Overview

This module provides a self-contained mathematical synthesis and zero-table first-principles verifier for the integer-lattice and ideal-lattice quantum core of the November 2026 manuscript:

1. **`Section 34` Fourier State Preparation (`Prep`, `[Proved]`) and `Prep-RNS-MW01` (`[Heuristic]`):** Exact non-asymptotic `Definition A.8` elementary quantum gate accounting for `Theorem 34.3`. All `complete_proved` upper bounds use the baseline schoolbook/Bareiss `Prep` circuit (`accounting for the full b_Y + b_mant integer-plus-mantissa bit-length of rational Gram-Schmidt coefficients \mu_{j,i}` in Stage P1 center inner products, `Definition A.8` reversible schoolbook multiplication $10 b^2$, and the unscaled short-dual norm $R_1^2$ rather than $\tau R_1^2$ in `Definition 34.4` / `Lemma 34.5` `s_*` and `\varpi_{\min}`). Alongside baseline schoolbook `Prep`, we model a residue-number-system (`RNS`) plus Domich–Kannan–Trotter / Micciancio–Warinschi `[DKT87, MW01]` shrinking-modulus Hermite Normal Form (`HNF`) leaf circuit (`Prep-RNS-MW01`, `[Heuristic]`, active strictly in `complete_heuristic` / `conditioned_babai` evaluations, while its classical `<= 512`-prime HNF algorithm is constructively verified in `verify_prep_rns_mw01_exact_hnf()`).
2. **Tightened `Section 28` / `Appendix A–B` Dual-Norm Certification, `Section 37` 2-Bit $\mathbb{Z}/4\mathbb{Z}$ Collimation, `[YLC14]` AA, and Two-Phase `Form-4b` $A_0$ (`[Proved]` & `[Heuristic / Conjecture]`):**
   - **Exact Isotropic `Lemma 28.1` Short-Shell Bounds ($k = 1 \dots 8$, Every $m \ge 1$) and Even-Form `Lemma A.6(b)` Subspace Scaling (`[Proved]`):** Certifies short-dual output norms $R_{1,2b}(m) = c_0(m) m$ in outward-rounded 60-digit `mpmath.iv` interval arithmetic across all $m \ge 1$ (`including exact certification R_{1,b}(1) = 2.084544 \ge 1 at m = 1`) via the exact `Lemma 28.1` Steps 1–3 isotropic ($A = I_m$) polynomial shell upper bounds $N_{b=k}(\Lambda) \le \frac{2|K|}{(2k-1)!}\sum_{\ell \in K} p_\ell (k m)^\ell$ (`giving N_{b=1} \le 2m, N_{b=2} \le \frac{8}{3}m^3, N_{b=3} \le \frac{81}{10}m^5 + \frac{2}{5}m` across $k = 1 \dots 8$), even-form `Lemma A.6(b)` subspace avoidance under $T_\alpha u = \alpha u$ (`\alpha \in (1, \sqrt{2}]`, scaling $2b \mapsto b$ at effective width $s_{\mathrm{eff}} = s\sqrt{2}/\alpha \ge s$), and direct `Proposition B.2` statistical-distance certification $\sqrt{2\delta_C + 3\delta_\Lambda} + \frac{1}{2}\varepsilon_{\mathrm{B.1}}$. This tightens $c_0(n)$ at $\tau_a = 1/64$ to `0.1108..0.0843` and lowers the discrete collimation modulus $\kappa = \lceil \log_2(3.5 R) \rceil$ by **`1` full bit** across $n \in \{2048, 3000, 4096, 8192\}$.
   - **`Section 37` Collimation, `[YLC14]` AA, and Two-Phase `Form-4b` $A_0$ (`[Proved]`):** Exact level-by-level `Theorem 37.13` / `Theorem 37.14` collimation DAG (`W_{\mathrm{top}}, W_i, W_{\mathrm{base}}`) over $\Gamma^{\mathrm{qorth}}$ (`using full w = D_{\mathrm{mid}} + 1 width per 1-bit level in [Proved] mode when \mu_b = D_{\mathrm{mid}}, while keeping 0.5 D_{\mathrm{mid}} + 1 pool reuse strictly in [Heuristic / Conjecture]`), Yoder–Low–Chuang `[YLC14]` Chebyshev fixed-point amplitude amplification on unique-decoding calls, and two-phase `Form-4b` $A_0$ (`Proposition 38.1(a)` + `Proposition 7.5`) at coarse slack $\tau_I = 0.30$, explicitly accounting for the full $(4 a_1)^n$ rescaled Gram determinant on $(L, 4 a_1 b)$ (`\frac{1}{2}(\log_2 \det G_b + n\log_2(4 a_1) + n)` Phase I rounds) and `1` `Phase II` polishing round at $a = 1$ (`since R_{1,\mathrm{out},I} \le \sqrt{2.01}\,R_{1,\mathrm{out},II}` across all $n \ge 16$). All quantum gate metrics count strictly `Definition A.8` elementary quantum gates (`classical [LLL82] preprocessing operations are reported separately in classical_ops_log2_ub`).
3. **Achievable-Runtime Benchmarks Across Core Lattice Problems (`[Proved]` `<=` & `[Heuristic / Conjecture]`):**
   - **Almost-Even `Unit-SVP` (`Theorem 5.2` / `Theorem 31.2(a)`, $k = 1$, $n = 256 \dots 16384$)** and **Search `Z-LIP` ($k = n$, $n = 3000$)**, plus an exhaustive $\mathbb{F}_2^k$ verification (`k \in \{2, 3, 4\}`) of the mod-2 sublattice index obstruction $[L : L'] \ge 2^{\lceil (k-1)/2 \rceil}$.
   - **Dual Discrete Gaussian Sampling (`Dual DGS`, `Corollary 1.5` / `Corollary 38.4` vs. `Proposition 38.2(a)` at $\tau = 1/2$, $n = 256 \dots 8192$).**
   - **Tensor-Free `Ideal-SVP` (`Theorem 26.3` & `Theorem 38.5`, $n = 256 \dots 16384$ and crossovers $n^*$):** Incorporating exact rational polynomial-time `[LLL82]` (`\delta = 3/4`) basis reduction + `[Ban93]` transference (`reducing outer Prep input Gram bit-length \beta_{\mathrm{in}} from 8n^3 to O(n^2)` and bounding dual basis norms $\|e_i^\sharp\|_{b_\theta} \le n(3/\sqrt{2})^{n-1}$ in `[Proved]` mode), tightened `Proposition 30.4` inner depth $j_1 = \lceil \log_2(m + 2\log_2 m) \rceil$, explicit summation of both the inner rank-$m$ `Algorithm 30.3` squaring tree and outer rank-$n$ extraction, and exact `fractions.Fraction` verification of the `Lemma 29.7` / `Lemma 29.8` Riesz bijection $\Psi_\theta : \mathfrak{m}^{\sharp, b_\theta} \xrightarrow{\sim} I$ (`|\det_I \Psi_\theta| = 1`) on $\mathbb{Q}(\zeta_8)$, $\mathbb{Q}(\zeta_{16})$, and $\mathbb{Q}(\zeta_3, 2^{1/3})$.

Every runtime entry below is a **complete, oracle-free algorithm** (`complete_proved` `<=`, `complete_heuristic`, or `bkz_proxy`). Specific algebraic pitfalls and failed naive shortcuts are documented separately in [`../../frontier/OBSTRUCTIONS.md`](../../frontier/OBSTRUCTIONS.md), and potential algorithmic improvements are in [`../../frontier/POTENTIAL_IMPROVEMENTS.md`](../../frontier/POTENTIAL_IMPROVEMENTS.md).

---

## 2. `Section 34` Leaf State Preparation (`[Proved]`) and `Prep-RNS-MW01` (`[Heuristic]`)

At each leaf of the collimation tree on a lattice pair $N_{\mathrm{pair}} \subseteq L_{\mathrm{pair}}$ of rank $r$ and modulus $2^\kappa$, `Theorem 34.3` prepares a coherent superposition over short Gaussian samples $Y \in L_{\mathrm{pair}}^\nu$, computes the canonical invariant $F(Y) = (\psi(B_Y), \mathrm{Gram}(B_Y), T_Y)$ via column-style HNF (`Definition 3.2`), reconstructs a canonical frame via `Definition 34.4` (`F'(F(Y))`), and uncomputes $Y$ after embedding into the regular representation (`Lemma 32.11`).

Unconditionally on an unrestricted $\beta_{\mathrm{in}}$-bit input Gram matrix ($\sum_i \log_2 G_{ii} \le \beta_{\mathrm{in}}$), Cramer's rule bounds the unimodular HNF multiplier entries by $|(T_Y)_{ik}| \le r s_*^r / \sqrt{\det G(L_{\mathrm{pair}})}$, requiring bit-length $b_T = \Theta(r \log_2 r - \frac{1}{2}\log_2 \det G(L_{\mathrm{pair}}))$, where `Lemma 34.5` evaluates $s_*^2 = \frac{1}{3} a_2 (r + 2 d_{\mathrm{prep}}) R_1^2$ and $\varpi_{\min} \ge a_2 R_1^2 2^{-(4\pi / (49\ln 2)) a_2}$ at the full unscaled short-dual norm $R_1^2$ (`never \tau R_1^2 when \tau < 1`). In Stage P1, because the sampled integer coordinates satisfy $|z_j| < 2^{b_Y}$, keeping the center inner-product error $|\sum_{j > i} (\mu_{j,i} - \tilde{\mu}_{j,i}) z_j|$ below $2^{-b_{\mathrm{mant}}}$ requires $b_Y + b_{\mathrm{mant}}$ total fixed-point bits on each rational Gram–Schmidt coefficient $\mu_{j,i}$, so baseline schoolbook arithmetic (`active on every [Proved] / complete_proved row`) costs $O(r^2 b_Y (b_Y + b_{\mathrm{mant}}))$ in Stage P1 and $O(r^2 \nu b_T \max(2 b_T, b_Y) + r^4 \nu b_T^2)$ in Stage P2/P3.

**`Prep-RNS-MW01` (`[Heuristic]` leaf-circuit model; classical HNF `[Checked Numerically]`):** In `complete_heuristic` (`conditioned_babai`) mode, we model replacing multi-precision schoolbook arithmetic inside `Prep` by:
1. **62-bit prime RNS channels (`\le 512` constructively certified channels, or Rosser–Schoenfeld `[RS62]` octave supply in heuristic sweeps) and dynamic-word three-octave prime bands $(2^{w-1}, 2^{w+2})$ above cap:** Multi-prime column- and row-rank pivot selection (`J = (j_1, \dots, j_{\mathrm{rk}})` across all RNS channels simultaneously so primes dividing intermediate minors never misidentify pivots), modular fused multiply-adds for Stage P1 centers (`B_c = b_Y + b_{\mathrm{mant}} + \lceil \log_2 r \rceil + 8` bits) and Stage P2 $T_Y = H_J M_J^{-1} Y$ (`covering |T_Y| \le r 2^{2 b_T} plus prime divisors of d_0 = |\det M_J| \le 2^{b_T}`), and explicit CRT reconstruction; and
2. **Detached `[DKT87, MW01]` shrinking-modulus HNF on the pivot minor $M_J$:** Computing $d_0 = |\det M_J|$ via CRT from $\prod_{k=1}^r U_{kk}^{(p_\ell)} \pmod{p_\ell}$, followed by reversible extended-GCD elimination modulo the shrinking divisor chain $d_{i+1} \mid d_i$ ($0 \le i < r$, ending at $d_r = 1$ in full rank, `using bounded (\log_2 m_{\mathrm{mod}} + 4)-iteration 2-adic/odd-part unit stabilization valid for arbitrary \kappa \ge 1`) and Karatsuba / Harvey–van der Hoeven `[KO62, HvdH21]` fast multiplication in `complete_heuristic`.

The underlying classical `<= 512`-prime fixed-pool HNF helper `rns_mw01_row_hnf` is verified constructively in `verify_prep_rns_mw01_exact_hnf()` (`stdout.json`): on a rank-$4$ integer sample matrix $Y \in \mathbb{Z}^{4 \times 9}$ whose column `2` is linearly dependent on columns `0, 1`, `rns_mw01_row_hnf` selects `[0, 3, 4, 5]` (`|\det M_J| = 22`, HNF diagonal `[2, 1, 1, 11]`), matches big-integer HNF and $T_Y$ identically (`exact_match_with_big_int_hnf = true`), handles $p_0$-divisible pivots (`p0_divisible_pivot_match = true`), rank-deficient inputs (`rank_deficient_hnf_match = true`), $\kappa = 70$ unit stabilization (`unit_stabilizer_kappa70_verified = true`), and constructive 512-prime 62-bit pool cap enforcement (`certified_62bit_rns_primes_verified = 512`, `certified_62bit_rns_cap_enforced = true`, including clean rejection on `[[1 << 11000]]` requesting `553 > 512` primes). Across $n = 256 \dots 16384$, the `Prep-RNS-MW01` leaf model (`[Heuristic]`) estimates **`1.87` to `12.36` $\log_2$ gate bits saved per leaf** relative to baseline schoolbook `Prep` (`recorded in prep_rns_mw01_leaf_bits_saved` of `stdout.json`, while all `complete_proved` totals report baseline schoolbook `Prep`). Total collimation-tree gate complexity is $\log_2(N_{\mathrm{copy}} \cdot G_{\mathrm{Prep}} + G_{\mathrm{collim}})$, where internal `Lemma 37.10` / $\Gamma^{\mathrm{qorth}}$ node gates $G_{\mathrm{collim}}$ scale as $O(r^3 \kappa^3 + \mu_b^4 d^2)$ per node.

---

## 3. Tightened `c_0(m)` Dual Norms, `Section 37` Collimation, `[YLC14]` AA, and Two-Phase `Form-4b` $A_0$

1. **Exact Isotropic `Lemma 28.1` Shells + Even-Form `Lemma A.6(b)` Subspace Bound (`[Proved]`):** In `Construction 28.3` / `Proposition 28.4` (and `Proposition 38.2`), the operator relating $b$ to itself on $(\Lambda_{\mathbb{R}}, b)$ is $A = I_m$ (`\mathrm{Tr}\,A = m, \|A\| = 1`). Specializing `Lemma 28.1` Steps 1–3 (`with the exact interpolation polynomial P(t) = \frac{2}{(2k-1)!} t \prod_{j=1}^{k-1}(t^2 - j^2) = \sum_{\ell \in K} (-1)^{(2k-1-\ell)/2} p_\ell t^\ell` and $S = \sum_{\ell \in K} p_\ell k^\ell I_m^{\otimes \ell}$) yields the exact polynomial shell upper bounds for all integers $m \ge 1$:
   $$|\{y \in \Lambda : b(y, y) = k\}| \le |K| \sum_{\ell \in K} p_\ell (k m)^\ell \qquad (k = 1 \dots 8),$$
   giving $N_{b=1}(\Lambda) \le 2m$, $N_{b=2}(\Lambda) \le \frac{8}{3}m^3$, and $N_{b=3}(\Lambda) \le \frac{81}{10}m^5 + \frac{2}{5}m$ (`2.5x to 3.3x` tighter than the generic non-isotropic operator bound). Furthermore, on an even form $b_{\mathrm{even}} = 2b$ ($b(\Lambda, \Lambda) \subseteq \mathbb{Z}$), applying `Lemma A.6(b)` with $T_\alpha u = \alpha u$ ($\alpha \in (1, \sqrt{2}]$) gives $b_{\mathrm{even}}(\Lambda \setminus \{0\}) \subseteq \{0\} \cup [2, \infty)$ so $2b(T_\alpha^{-1} x, T_\alpha^{-1} x) = \frac{2}{\alpha^2} b(x, x) \ge 1$ on $\Lambda \setminus \{0\}$, scaling the subspace tail to $\rho_{\alpha/s,\,2b}(\Lambda \setminus \{0\}) = \rho_{1/(s\sqrt{2}/\alpha),\,b}(\Lambda \setminus \{0\})$ at width $s_{\mathrm{eff}} = s\sqrt{2}/\alpha \ge s$. Combined with direct `Proposition B.2` statistical distance $\sqrt{2\delta_C + 3\delta_\Lambda} + \frac{1}{2}\varepsilon_{\mathrm{B.1}}$, outward 60-digit `mpmath.iv` certification holds for every $m \ge 1$, lowers $c_0(n)$ at $\tau_a = 1/64$ to `0.1108..0.0843`, and drops online $\kappa$ by `1` bit (`20 -> 19` at $n = 3000$; `19 -> 18, 21 -> 20, 23 -> 22` on `Dual DGS` at $n = 2048, 4096, 8192$, and `19 -> 18, 21 -> 20` on `Unit-SVP` at $n = 2048, 4096$).
2. **2-Bit $\mathbb{Z}/4\mathbb{Z}$ Collimation (`Theorem 37.13` / `Theorem 37.14`, `[Proved]`):** On $\Gamma^{\mathrm{qorth}}$ of dimension $D_{\mathrm{mid}} = \binom{r}{2}$ with $\mu_b = \min(D_{\mathrm{mid}}, k r - \binom{k+1}{2})$ and $\mu_c = D_{\mathrm{mid}} - \mu_b$, consecutive levels pair via `W_top`, `W_i` (`width 5\mu_c + 2\mu_b^2 + (2d_i + 4)\mu_b + 5d_i`), and `W_base` whenever $1 \le \mu_b < D_{\mathrm{mid}}$ and $\kappa \ge i_{\min} + 4$, achieving asymptotic exponent **`2(\log_2 n)^2`** for $k = O(1)$ (`and reverting to proved w = D_{\mathrm{mid}} + 1 1-bit collimation at 4(\log_2 n)^2 when k = n`).
3. **`[YLC14]` AA and Two-Phase `Form-4b` Short-Dual $A_0$ (`[Proved]` & `[Heuristic / Conjecture]`):** In `Phase I` (`Proposition 38.1(a)` + `Proposition 7.5`), rescaling $b \mapsto 4 a_1 b$ at coarse slack $\tau_I = 0.30$ satisfies both `Form-4b` $i_{\min} = 2$ ($2(1 - 0.30)^2 = 0.98 < 0.998$) and unique decoding ($1 - 0.30 = 0.70 < 1/\sqrt{2}$, enabling `[YLC14]` Chebyshev fixed-point AA); on `[LLL82]`-reduced $(L, b)$, the rescaled Gram determinant $\det G_{4 a_1 b} = (4 a_1)^n \det G_b$ yields $\lceil\frac{1}{2}(\log_2 \det G_b + n\log_2(4 a_1) + n) / \log_2(1/\rho_{\mathrm{round}})\rceil$ `Phase I` rounds (`with full worst-case sublattice step cost in [Proved] mode`), followed by **`1` fine polishing round** at $a = 1$ in `Phase II` ($\tau_{II} = 1/64$ on $2b$, since $R_{1,\mathrm{out},I}(n) \le \sqrt{2.01}\,R_{1,\mathrm{out},II}(n)$ across all $n \ge 16$). Under conditioned Babai / Gaussian-heuristic collimation (`conditioned_babai`, `[Heuristic / Conjecture]`), empirical Fourier overlap (`2^\kappa \ge 2.25 R`, $d_{\mathrm{heur}} = 2$), sub-Gaussian conditioned Babai coset concentration ($Q_{\mathrm{Babai}} = \Theta(R_1 \sqrt{\ln n})$), basis-update round scaling, and `0.5 D_{\mathrm{mid}} + 1` 1-bit pool reuse replace worst-case union-bound slacks.

---

## 4. `Unit-SVP`, Mod-2 Sublattice Obstruction, and `Z-LIP`

### 4.1 Almost-Even `Unit-SVP` ($k = 1$, `Theorem 5.2` / `Theorem 31.2(a)`)

Given a rank-$n$ integral lattice $(L, b)$ with $\mathrm{rk}_{\mathbb{F}_2}(G(L) \bmod 2) = 1$ and $\beta_{\mathrm{in}} = 2n^2$ input Gram bits (`such as Kannan-embedded unique-BDD instances`), at most one $\pm u$ unit vector ($b(u, u) = 1$) exists (`L = \mathbb{Z}u \perp L_{\mathrm{even}}`). Because rescaling $b \mapsto 2b$ sends $b(u, u) = 1$ to $2$, online `Unit-SVP` uses strict $i_{\min} = 3$ with $R_{1,b} = \sqrt{2}\,R_{1,2b}$, while offline short-dual preprocessing $A_0$ uses `Form-4b` $i_{\min} = 2$ in `Phase I` + `1` polishing round in `Phase II`. Under Theorem 1 of `[BN24]` (Bambury and Nguyen), hybrid `BKZ-beta*` reduction is capped strictly at $45 \le \beta^* < n/2$ and includes the `8n`-tour `BKZ` factor (`+ \log_2(8n)`) on both copy and gate counts.

**Table 1: Almost-Even `Unit-SVP` ($k = 1$, $\beta_{\mathrm{in}} = 2n^2$) — Log2 `Definition A.8` Quantum Gates (`stdout.json`)**

| Rank $n$ | $c_0(n)$ (`<=`) / $\kappa$ | `complete_proved` Online Copies ($\le$) | `complete_proved` E2E Gates ($\le$, schoolbook `Prep`) | `complete_heuristic` Without `BKZ` Gates | `complete_heuristic` With `BKZ-\beta^*` ($\beta^* < n/2$) Gates | `bkz_proxy` Rank-$n$ `[CL21]` `0.257n` (`[CLS]` `0.292n`) | `bkz_proxy` Half-Rank `[BN24]` `0.1285n` (`+8n` tours) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `256` | `0.1108` / `13` | `137.36` | `300.63` | `232.57` | `160.33` (`126`) | `65.79` (`74.75`) | `32.90` (`43.90`) |
| `512` | `0.1016` / `15` | `173.15` | `351.90` | `275.42` | `198.91` (`255`) | `131.58` (`149.50`) | `65.79` (`77.79`) |
| `1024` | `0.0953` / `17` | `212.97` | `407.26` | `322.01` | **`221.63`** (`511`) | `263.17` (`299.01`) | `131.58` (`144.58`) |
| `2048` | `0.0909` / `18` | `253.55` | **`447.00`** | `372.87` | **`276.65`** (`1022`) | `526.34` (`598.02`) | `263.17` (`277.17`) |
| `4096` | `0.0879` / `20` | `301.56` | **`507.85`** | **`427.69`** | **`385.66`** (`1378`) | `1052.67` (`1196.03`) | `526.34` (`541.34`) |
| `8192` | `0.0858` / `22` | `353.60` | **`573.10`** | **`487.98`** | **`487.98`** (`no BKZ`) | `2105.34` (`2392.06`) | `1052.67` (`1068.67`) |
| `16384` | `0.0843` / `24` | `409.69` | **`642.89`** | **`550.83`** | **`550.83`** (`no BKZ`) | `4210.69` (`4784.13`) | `2105.34` (`2122.34`) |

**Key Crossover Regimes (`[Checked Numerically]`):**
- At **$n = 1024$**, the `[BN24]`-admissible `complete_heuristic` `With BKZ-\beta^*` hybrid (`221.63` gates at $\beta^* = 511 < 512$) falls `41.5` bits below full-rank quantum `BKZ` (`0.257 n = 263.17`), while remaining above the standalone `[BN24]` half-rank `Z-LIP` proxy (`131.58` single-sieve / `144.58` with `8n` tours).
- At **$n = 2048$**, pure-quantum `complete_proved` (`<= 447.00` gates) already beats full-rank quantum `BKZ` (`526.34`) by `79.3` bits, and `[BN24]` hybrid `complete_heuristic` (`276.65` gates) edges `0.5` bits below the tour-inclusive `[BN24]` half-rank proxy (`277.17`, and within `13.5` bits of bare `0.1285 n = 263.17`).
- At **$n \ge 4096$**, **both** pure-quantum `complete_proved` (`<= 507.85` at $n = 4096$; `<= 573.10` at $n = 8192$; `<= 642.89` at $n = 16384$) and `complete_heuristic` (`385.66`, `487.98`, `550.83`) fall strictly below **both** full-rank quantum `BKZ` and the half-rank `[BN24]` `0.1285 n` proxy (`526.34`, `1052.67`, `2105.34`).

### 4.2 Mod-2 Sublattice Obstruction for Odd `Unit-SVP` ($k = n$) and Search `Z-LIP` (`n = 3000`)

**Theorem M01.1 (Mod-2 Sublattice Index Obstruction, `[Proved Here]`).** Over $\mathbb{F}_2^k$ equipped with the standard dot product, any subspace $W \subseteq \mathbb{F}_2^k$ on which the restricted bilinear form has $\mathbb{F}_2$-rank $\le 1$ contains an isotropic hyperplane of dimension $\ge \dim W - 1$ and therefore satisfies $\dim W \le \lfloor (k + 1)/2 \rfloor$, forcing sublattice index $[L : L'] \ge 2^{\lceil (k - 1)/2 \rceil}$. `verify_mod2_sublattice_obstruction_f2()` exhaustively checks all `5, 16, 67` subspaces of $\mathbb{F}_2^k$ for $k \in \{2, 3, 4\}$, confirming `max_dim_with_gram_rank_le_1 = 1, 2, 2` and minimum index `2, 2, 4`.

At the cryptographic benchmark rank **$n = 3000$** for Search `Z-LIP` ($k = 3000$, `stdout.json`):
- **`complete_proved` (`<=`):** `397.82` $\log_2$ end-to-end copies (`\kappa = 19`, proved $w = D_{\mathrm{mid}} + 1$ per level) and **`530.50`** $\log_2$ `Definition A.8` quantum gates (`baseline Section 34 schoolbook Prep`, plus `111.28` $\log_2$ classical `[LLL82]` ops).
- **`complete_heuristic` (`With BKZ-\beta^*` Hybrid $\beta^* < 1500$, including `8n` BKZ tours):** **`336.83`** $\log_2$ copies (`\beta^* = 1254`) and **`380.87`** $\log_2$ gates (`\beta^* = 1373`) — **falling strictly below the classical `[CLS]` half-rank sieve proxy (`0.146 n = 438.00`, by `57.1` bits), the bare quantum `[CL21]` half-rank single-sieve proxy (`0.1285 n = 385.50`, by `4.6` bits), and the tour-inclusive `[CL21]` half-rank proxy (`400.05`, by `19.2` bits) right at $n = 3000$!**

---

## 5. Dual Discrete Gaussian Sampling (`Dual DGS`, $n = 256 \dots 8192$)

Given $(L, b)$ of rank $n$ (`\beta_{\mathrm{in}} = 2n^2`), `Dual DGS` prepares samples within statistical distance $\varepsilon = 1/4$ of $D_{L^\sharp, \sqrt{\Sigma}, c}$ (`Corollary 1.5`). Table 2 compares literal `Corollary 38.4` (`\tau = 0` on $2b$, $2n + 1$ shifts, $i_{\min} = 3$, classical repetition) against unique-decoding `Proposition 38.2(a)` at $\tau = 1/2$ (`Form-4b` $i_{\min} = 2$ + `[YLC14]` AA), reporting both marginal online per-sample gates and 1-sample from-scratch end-to-end (`A_0` or `BKZ-\beta^*` + `A_1`) quantum gates.

**Table 2: `Dual DGS` ($\varepsilon = 1/4$, $\beta_{\mathrm{in}} = 2n^2$) — Log2 `Definition A.8` Quantum Gates (`stdout.json`)**

| Rank $n$ | `complete_proved` Online `Cor. 38.4` ($\tau = 0$, $\le$) | `complete_proved` Online $\tau = 1/2$ (`Form-4b`+`[YLC14]`, $\le$) | `complete_proved` 1-Sample E2E ($\le$, schoolbook `Prep`) | `complete_heuristic` Without `BKZ` E2E | `complete_heuristic` With `BKZ-\beta^*` E2E ($\beta^*$) | `bkz_proxy` Rank-$n$ `[CL21]` `0.257n` |
|---:|---:|---:|---:|---:|---:|---:|
| `256` | `286.52` | `225.50` | `300.63` | `232.57` | `115.26` (`251`) | `65.79` |
| `512` | `320.04` | `269.78` | `351.90` | `275.42` | `142.40` (`479`) | `131.58` |
| `1024` | `369.59` | `318.14` | `407.26` | `322.01` | **`188.70`** (`663`) | `263.17` |
| `2048` | `405.66` | `349.59` | **`447.00`** | `372.87` | **`253.17`** (`921`) | `526.34` |
| `4096` | `464.96` | `404.17` | **`507.85`** | **`427.69`** | **`370.17`** (`1382`) | `1052.67` |
| `8192` | `528.42` | `462.84` | **`573.10`** | **`487.98`** | **`487.98`** (`no BKZ`) | `2105.34` |

At $\tau = 1/2$, `Form-4b` + `[YLC14]` AA saves **`50.3` to `65.6` $\log_2$ online gate bits** over literal `Corollary 38.4` (`\tau = 0`). End-to-end 1-sample `Dual DGS` crosses below rank-$n$ `[CL21]` `BKZ` at **$n = 1024$** under `complete_heuristic` `With BKZ-\beta^*` (`188.70` vs. `263.17`) and at **$n = 2048$** under `complete_proved` (`<= 447.00` vs. `526.34`).

---

## 6. Tensor-Free `Ideal-SVP` (`Theorem 26.3` & `Theorem 38.5`)

### 6.1 Exact Algebraic Verification and `[LLL82]` Input-Bit & Dual-Basis Reduction (`[Proved]` & `[Checked Numerically]`)

Given a fractional ideal $I \subset K$ of a number field $K/\mathbb{Q}$ of degree $n = k m d_c$ that is Galois over a totally real subfield $K_0$ of degree $m$, `Algorithm 30.3` and `Theorem 38.5` construct a totally positive multiplier $\theta$ via the rank-$m$ dyadic Gaussian-adjustment tree (`Proposition 30.4` depth $j_1 = \lceil \log_2(m + 2\log_2 m) \rceil$ proved, or $j_1 \in [5, 9]$ on a small-block `BKZ-\beta` base, e.g. $\beta = 60$) so that $b_\theta$ is integral and well-conditioned on $\mathfrak{m} = I^\vee$.

**Theorem M01.2 (`[LLL82]` Ideal-SVP Gram Bit-Length, Determinant, and Dual-Basis Bound, `[Proved Here]`).** Let $\langle u, v\rangle_{\|\cdot\|} = \sum_\sigma u_\sigma \overline{v_\sigma} = \mathrm{Tr}_{K/\mathbb{Q}}(u \overline{v})$ be the canonical Euclidean inner product on $K_{\mathbb{R}}$. Because coordinatewise complex conjugation $J_{\mathbb{R}}(z) = \overline{z}$ is an $\|\cdot\|$-orthogonal involution satisfying $\langle J_{\mathbb{R}}(z), w\rangle_{\|\cdot\|} = \mathrm{Tr}_{K/\mathbb{Q}}(z w)$, $J_{\mathbb{R}}(I^\vee) = I^{*,\|\cdot\|}$ isometrically, so $\det_{\|\cdot\|}(I^\vee)^{1/2} = \det_{\|\cdot\|}(I)^{-1/2} = |\mathrm{disc}(\mathcal{O}_K)|^{-1/2}\mathrm{Nm}(I)^{-1}$. Scaling $I$ by a dyadic rational $2^s$ so that $\mathrm{Nm}(I)^{1/n} \in [1, 2)$ (`leaving the Ideal-SVP Hermite factor invariant`) and running exact rational polynomial-time `[LLL82]` reduction (`\delta = 3/4`) on $(\mathfrak{m}, b_\theta)$ before invoking outer $A_0$ reduces the outer `Prep` input Gram bit-length from unreduced $\beta_{\mathrm{in}} \le 8n^3$ to **`\beta_{\mathrm{LLL}} = O(n^2)`**: by `(29.1)` ($\lambda_1(I)^2 \ge n\,\mathrm{Nm}(I)^{2/n}$) and Banaszczyk's transference theorem `[Ban93]` ($\lambda_n(\mathfrak{m}, \|\cdot\|)\,\lambda_1(I, \|\cdot\|) \le n$), every `[LLL82]`-reduced basis $(e_i)$ of $(\mathfrak{m}, b_\theta)$ (`with b_\theta \le 3 k A_K \mathrm{rd}_K^2 \mathrm{Nm}(I)^{2/n} \|\cdot\|^2`) satisfies `[LLL82, Prop. (1.12)]`:
$$b_\theta(e_i, e_i) \le 2^{n-1} \lambda_n(\mathfrak{m}, b_\theta)^2 \le 2^{n-1} \cdot 12 k n A_K \mathrm{rd}_K^2 \implies \beta_{\mathrm{LLL}} = \sum_{i=1}^n \lceil \log_2 b_\theta(e_i, e_i) \rceil \le n(n - 1) + n \lceil \log_2(12 k n A_K \mathrm{rd}_K^2) \rceil,$$
while the dual basis $X_0 = (e_i^\sharp)$ supplied to `Proposition 7.5` satisfies $\|e_i^\sharp\|_{b_\theta} \le n (3/\sqrt{2})^{n-1}$ (`since \|b_j^*\| \ge (3/\sqrt{2})^{-(i-j)} \|b_i^*\|` and $\|e_1\|_{b_\theta} \ge \lambda_1(\mathfrak{m}, b_\theta) \ge 1$), saving **`54.2` to `90.6` $\log_2$ proved gate bits** over raw $\beta_{\mathrm{in}} = 8n^3$ schoolbook `Prep` across $n = 256 \dots 16384$ (`Table 3`).

`verify_ideal_svp_riesz_bijection_exact_fraction()` verifies in exact `fractions.Fraction` arithmetic that $\Psi_\theta : \mathfrak{m}^{\sharp, b_\theta} \xrightarrow{\sim} I$ is an integral unimodular bijection (`|\det_I \Psi_\theta| = 1`) across three representative number fields (`stdout.json`):
- **$K = \mathbb{Q}(\zeta_8)$** ($n = 4, k = 1, d_c = 2$, $\mathrm{disc}(\mathcal{O}_K) = 256$): $\mathrm{Nm}(I) = 289$, $T = 128$, $\det G_{b_\theta} = 16$, $|\det_I \Psi_\theta| = 1$.
- **$K = \mathbb{Q}(\zeta_{16})$** ($n = 8, k = 1, d_c = 2$, $\mathrm{disc}(\mathcal{O}_K) = 16{,}777{,}216$): $\mathrm{Nm}(I) = 17$, $T = 256$, $\det G_{b_\theta} = 6{,}179{,}217{,}664$, $|\det_I \Psi_\theta| = 1$.
- **$K = \mathbb{Q}(\zeta_3, 2^{1/3})$** ($n = 6, k = 3, d_c = 2$, non-abelian $S_3$ Galois closure with $\mathrm{disc}(\mathcal{O}_K) = -34{,}992$): $\mathrm{Nm}(I) = 25$, $T = 1024$, $\det G_{b_\theta} = 56{,}400{,}746{,}988$, $|\det_I \Psi_\theta| = 1$.

### 6.2 Concrete Hermite Factors and Same-Factor `BKZ` Crossovers ($n = 256 \dots 16384$ and $n^*$)

On power-of-two cyclotomics $K = \mathbb{Q}(\zeta_{2n}) = \mathbb{Q}[x]/(x^n + 1)$, `Proposition 30.6` gives $|\mathrm{disc}(\mathcal{O}_K)| = n^n$ (`root discriminant \mathrm{rd}_K = n`), whereas bounded-root-discriminant CM towers satisfy $\mathrm{rd}_K = O(1)$. Table 3 compares `Theorem 38.5` (`summing both the inner rank-m Algorithm 30.3 squaring tree and outer rank-n Phase-I A_0 extraction at \tau_I = 0.30`) against `[CL21]` quantum `BKZ-beta_eq(n)` (`with [NS09] floating-point LLL for \beta_{\mathrm{eq}} < 36`) at the **exact Chen–Nguyen `[CN11]` block size $\beta_{\mathrm{eq}}(n)$ achieving the same Hermite factor $\delta_{\beta_{\mathrm{eq}}}^{n - 1} = \gamma_{\mathrm{Herm}}(n)$**.

**Table 3: Tensor-Free `Ideal-SVP` on $K = \mathbb{Q}(\zeta_{2n})$ ($k = 1, d_c = 2, m = n/2$) vs. Same-Hermite `[CL21]` `BKZ` (`stdout.json`)**

| Degree $n$ (`m = n/2`) | `C_2^{(1)}` ($\le$) | $\log_2 \gamma_{\mathrm{Herm}}$ (`proved <=` / `heur`) | `complete_proved` Gates ($\le$, `[LLL82]+SB` / `raw 8n^3 SB`) | `complete_heuristic` Without `BKZ` Gates | Same-Factor $\beta_{\mathrm{eq}}(n)$ (`cyc proved` / `cyc heur` / `rd=2 heur`) | `bkz_proxy` `[CL21]` Gates (`cyc proved` / `cyc heur` / `rd=2 heur`) |
|---:|---:|---:|---:|---:|---:|---:|
| `256` (`128`) | `0.6189` | `17.69` / `15.29` | `276.82` (`331.04`) | `205.36` | `2` / `2` / `2` | `32.32` / `32.32` / `32.32` |
| `512` (`256`) | `0.6109` | `19.49` / `17.37` | `324.96` (`385.32`) | `250.02` | `2` / `2` / `20` | `36.17` / `36.17` / `36.17` |
| `1024` (`512`) | `0.6041` | `21.35` / `19.44` | `377.24` (`443.68`) | `295.99` | `20` / `20` / `82` | `40.09` / `40.09` / `40.11` |
| `2048` (`1024`) | `0.5982` | `23.26` / `21.50` | `413.95` (`486.41`) | `345.26` | `136` / `156` / `240` | `49.00` / `54.09` / `75.68` |
| `4096` (`2048`) | `0.5929` | `25.20` / `23.56` | `471.75` (`550.26`) | `398.57` | `361` / `399` / `580` | `107.78` / `117.54` / `164.06` |
| `8192` (`4096`) | `0.5882` | `27.16` / `25.61` | `533.98` (`618.52`) | `455.78` | `855` / `924` / `1311` | `235.74` / `253.47` / `352.93` |
| `16384` (`8192`) | `0.5840` | `29.15` / `27.67` | `600.75` (`691.30`) | **`517.64`** | `1917` / `2048` / `2862` | `509.67` / **`543.34`** / **`752.53`** |

**Interpolated crossover estimates against same-Hermite-factor `[CL21]` `BKZ-beta_eq(n)` (`stdout.json`).** The model uses the grid $n=1024j$ for $8\le j\le25$ and linearly interpolates the cost difference between bracketing grid points. Only $8{,}192$ and $16{,}384$ are powers of two on this grid. Other points in the cyclotomic comparison evaluate a cost formula extended off the admissible degrees. In particular, $20{,}480$ is a model point. The next dyadic degree, $32{,}768$, is outside the grid. The proved-cost row compares an upper bound with a modeled classical cost and does not prove a speedup.
- Across cryptographic ring degrees $n \in [256, 8192]$, polynomial Hermite factors $\gamma_{\mathrm{Herm}}(n) \approx 2^{15.3 \dots 27.2}$ correspond to moderate `BKZ` block sizes $\beta_{\mathrm{eq}} = \Theta(n / \log_2 n) \le 924$, so `[LLL82]` / `[NS09]` LLL ($n \le 1024$) and moderate-block `BKZ` remain faster than `Theorem 38.5`.
- The three interpolated crossings and winning grid points are as follows.
  * **$n^* \approx 11{,}012.4$** (`winning on grid at n = 11,264`: **`495.39`** Routine-C gates vs. `500.39` `[CL21]` gates at $\beta_{\mathrm{eq}} = 1883$) for bounded-root-discriminant CM fields ($\mathrm{rd}_K = 2$, `complete_heuristic`);
  * **$n^* \approx 15{,}490.4$** (`already winning at power-of-two cyclotomic degree n = 16,384`: **`517.64`** vs. **`543.34`** gates at $\beta_{\mathrm{eq}} = 2048$) for $K = \mathbb{Q}(\zeta_{2n})$ (`complete_heuristic`); and
  * **$n^* \approx 20{,}163.7$** (`winning on grid at n = 20,480`: **`640.50`** vs. `650.57` gates at $\beta_{\mathrm{eq}} = 2464$) for the cost model of $K = \mathbb{Q}(\zeta_{2n})$ under `complete_proved` (`<=`).

---

## 7. Reproducing All Verification Checks

From the repository root:

```bash
python3 -I -B -O -W error modules/01_core_collimation_and_dgs/verify_core_collimation_and_dgs.py
```

---

## References

- **[Anthropic26]** Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026 (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`).
- **[Ban93]** W. Banaszczyk, *"New bounds in some transference theorems in the geometry of numbers"*, Math. Ann. 296(4), 625–635 (1993).
- **[Ben73]** C. H. Bennett, *"Logical reversibility of computation"*, IBM J. Res. Dev. 17(6), 525–532 (1973).
- **[BN24]** H. Bambury and P. Q. Nguyen, *"Improved provable reduction of NTRU and hypercubic lattices"*, PQCrypto 2024, Cryptology ePrint Archive 2024/601 (`45 <= beta < n/2` dimension-halving barrier).
- **[CL21]** A. Chailloux and J. Loyer, *"Lattice sieving via quantum random walks"*, ASIACRYPT 2021 (`0.257 * beta` quantum sieve exponent).
- **[CLS / BDGL16]** A. Becker, L. Ducas, N. Gama, and T. Laarhoven, *"New directions in nearest neighbor searching with applications to lattice sieving"*, SODA 2016, 10–24 (`0.292 * beta` classical sieve exponent).
- **[CN11]** Y. Chen and P. Q. Nguyen, *"BKZ 2.0: Better lattice security estimates"*, ASIACRYPT 2011, 1–20.
- **[DKT87]** P. D. Domich, R. Kannan, and L. E. Trotter, *"Hermite normal form computation using modulo determinant arithmetic"*, Math. Oper. Res. 12(1), 50–59 (1987).
- **[HvdH21]** D. Harvey and J. van der Hoeven, *"Integer multiplication in time O(n log n)"*, Ann. of Math. 193(2), 563–617 (2021).
- **[KO62]** A. Karatsuba and Y. Ofman, *"Multiplication of many-digital numbers by automatic computers"*, Dokl. Akad. Nauk SSSR 145, 293–294 (1962).
- **[LLL82]** A. K. Lenstra, H. W. Lenstra Jr., and L. Lovász, *"Factoring polynomials with rational coefficients"*, Math. Ann. 261(4), 515–534 (1982).
- **[MW01]** D. Micciancio and B. Warinschi, *"A linear space algorithm for computing the Hermite Normal Form"*, ISSAC 2001.
- **[NS09]** P. Q. Nguyen and D. Stehlé, *"An LLL algorithm with quadratic complexity"*, SIAM J. Comput. 39(3), 874–903 (2009).
- **[RS16]** N. J. Ross and P. Selinger, *"Optimal ancilla-free Clifford+T approximation of z-rotations"*, Quantum Inf. Comput. 16, 901–953 (2016).
- **[YLC14]** T. J. Yoder, G. H. Low, and I. L. Chuang, *"Fixed-point quantum search with an optimal number of queries"*, Phys. Rev. Lett. 113, 210501 (2014).
