# Specific Algebraic Pitfalls and Failed Naive Shortcuts

While exploring ways to simplify or speed up the algorithms in Anthropic's November 2026 manuscript (*"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, [`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf)), several natural-looking algebraic shortcuts turned out to fail for specific technical reasons.

This note records **six concrete counterexamples and pitfalls** (each checked constructively in [verify_obstructions.py](verify_obstructions.py) and `frontier/harnesses/`) so researchers and automated tools exploring [POTENTIAL_IMPROVEMENTS.md](POTENTIAL_IMPROVEMENTS.md) do not waste time rediscovering the same dead ends. Each item applies **only to the specific naive shortcut stated**—none of them is an unconditional lower bound against modifying the algorithm in a smarter way. And, as always, all of this should be independently verified and not taken as gospel.

---

## 1. Naive $3$-Bit Pairwise Merging and Base-$3$ Parity in `Section 37` Collimation

In `Section 37`, $2$-bit collimation clears $2^i \mathfrak{c} \to 2^{i+2}\mathfrak{c}$ per tree level using quadratic carry linearization ($\mu_b = O(M)$, leading exponent $2(\log_2 M)^2$). Trying to clear $b = 3$ bits per pairwise step—or simply replacing base $2$ by base $3$—hits two immediate algebraic snags:

1. **Loss of commutator centrality modulo $2^{i+3}$:** Multiplying $2^i \mathfrak{c}$ by the base congruence ideal $2\mathfrak{r}$ gains only one extra factor of $2$ ($2^{i+2}\mathfrak{r}$, not $2^{i+3}\mathfrak{r}$). Explicitly, at level $i = 3$, Cayley-transformed modular orthogonal matrices $U_1, U_2 \in O_3(\mathbb{Z}/64\mathbb{Z})$ with $U_1 \equiv I_3 \pmod 8$ and $U_2 \equiv I_3 \pmod 2$ commute modulo $32$ (`central for` $b = 2$) but fail to commute modulo $64$ (`non-central for` $b = 3$).
2. **Binary carry degree jump ($2 \to 4$) and odd-prime cross terms:** Over $\mathbb{F}_2$, bit $(b - 1)$ of a binary subset sum $\sum_{p=1}^w o_p$ equals $\binom{\sum_{p=1}^w o_p}{2^{b-1}} \bmod 2$, which by Lucas's theorem has exact Algebraic Normal Form degree $2^{b-1}$ (`1, 2, 4` for $b = 1, 2, 3$). Naive monomial linearization at $b = 3$ jumps from quadratic width $\binom{D}{2}$ to quartic width $\binom{D}{4}$ ($\frac{16}{3}(\log_2 M)^2 > 2(\log_2 M)^2$). Switching to $\mathbb{Z}/3\mathbb{Z}$ loses the factor-of-$2$ quadratic-form parity bonus altogether because $2 \in (\mathbb{Z}/3\mathbb{Z})^\times$ in $(x + 3^t y)^\top G (x + 3^t y) = x^\top G x + 2\cdot 3^t x^\top G y + 3^{2t} y^\top G y$.

*What this does not rule out:* Multi-list ($k$-tree) collimation, non-monomial carry-lookahead filtering, or reducing leaf depth $\kappa$ via smaller-modulus `Section 34` state preparation (`Direction 1` of [POTENTIAL_IMPROVEMENTS.md](POTENTIAL_IMPROVEMENTS.md)).

---

## 2. Modulus $q = 2$ Sign Collision and Ungauged First-Order Taylor Inversion in `Section 34` `Prep`

In `Section 34`, each leaf uncomputes the integer basis change $U \in \mathrm{GL}_M(\mathbb{Z})$ from its Gram matrix $M_{\mathrm{Gram}} = U^\top G_E U$ and congruence coset $U_0 \equiv U \pmod q$:

1. **Collision at $q = 2$ vs. uniqueness for all $q \ge 3$:** At $q = 2$, $-U \equiv +U \pmod 2$ shares the exact same Gram matrix $(-U)^\top G_E (-U) = M_{\mathrm{Gram}}$, creating at least a $2$-to-$1$ sign collision (and up to $2^M$-to-$1$ under coordinate sign flips on orthogonal frames). By Minkowski's theorem on congruence subgroups of $\mathrm{GL}_M(\mathbb{Z})$, $\mathrm{Aut}(L) \cap \Gamma(q) = \{I_M\}$ for every integer $q \ge 3$, so $(U \bmod q,\, M_{\mathrm{Gram}})$ determines $U$ uniquely once $q \ge 3$.
2. **$\binom{M}{2}$-dimensional skew kernel of ungauged primal+dual Taylor linearization:** Writing $U = U_0 + q W$ and taking the first-order Taylor expansion of *both* $(U_0 + q W)^\top G_E (U_0 + q W) = M_{\mathrm{Gram}}$ and the inverse Gram equation $(U_0 + q W)^{-1} G_E^{-1} (U_0 + q W)^{-\top} = M_{\mathrm{Gram}}^{-1}$ around $U_0$ yields the exact same linear operator up to congruence, leaving the $\binom{M}{2}$-dimensional continuous orthogonal-Lie-algebra kernel
   $$\ker \mathcal{L}_{\mathrm{primal+dual}} = \mathfrak{so}_{G_E}\cdot U_0 = \bigl\{W \in \mathbb{R}^{M \times M} : W^\top G_E U_0 + U_0^\top G_E W = 0\bigr\}$$
   (nullity $6, 15, 28$ at $M = 4, 6, 8$; tested in [harness_prep_uncomputation.py](harnesses/harness_prep_uncomputation.py)).

*What this does not rule out:* Nonlinear / higher-order $p$-adic lifting, canonical HNF or lattice-reduction gauge-fixing that breaks the continuous $\mathrm{SO}_{G_E}(\mathbb{R})$ symmetry using integrality $W \in \mathbb{Z}^{M \times M}$, or smaller-modulus Fourier/non-Fourier uncomputation at a smaller leaf modulus $q' \ge 3$.

---

## 3. Iterated Same-Shape Wishart Covariance Re-Inversion

By `Definition 9.5`, invoking the dual discrete-Gaussian sampler on a fixed lattice $(L, b_t)$ at width $s$ above smoothing returns dual vectors $y \sim D_{L^\sharp, s}$ with second moment
$$\mathbb{E}_{y \sim D_{L^\sharp, s}}\bigl[y y^\top\bigr] = \frac{s^2}{2\pi}\, b_t^{-1} + O\bigl(\mathrm{poly}(s, M)\,e^{-\pi s^2 \lambda_1(L, b_t)^2}\bigr)$$
(exponentially close in operator/Frobenius matrix norm to the continuous Gaussian covariance $\frac{s^2}{2\pi} b_t^{-1}$). If one tries to iteratively "balance" an anisotropic metric $b_0$ on the *same* ambient module simply by sampling $y_{t,1}, \dots, y_{t,K} \sim D_{L^\sharp, s}$ and setting $b_{t+1} \propto \bigl(\frac{1}{K}\sum_{i=1}^K y_{t,i} y_{t,i}^\top\bigr)^{-1}$, the population update map is $(b_t^{-1})^{-1} = b_t$: **every** anisotropic metric is an approximate fixed point up to exponentially small smoothing error.

*What this does not rule out:* Non-Wishart metric updates that detect dense submodules via exterior/Weyl flags, thresholded short-vector projections, or classical/quantum basis-reduction preconditioning (`Direction 2` of [POTENTIAL_IMPROVEMENTS.md](POTENTIAL_IMPROVEMENTS.md); tested in [harness_non_wishart_sym_m.py](harnesses/harness_non_wishart_sym_m.py)).

---

## 4. Two-Sided Loewner Conditioning Pitfalls When Dropping Off-Cone, Off-Diagonal, or Tail Blocks

Three different dimension-saving shortcuts inside `Part 3` break different halves of `Definition 9.5`'s two-sided operator sandwich $\frac{1}{3}G \preceq \widehat{G} \preceq C G$ if applied naively:

1. **Pure-cone sketches vanish on spin-$\ge 4$ off-cone matrices (`Veronese kernel`):** On $V_{6,1} = \mathrm{Sym}^6(\mathbb{R}^2)$ ($\dim = 7$), the unit-Frobenius-norm spin-$4$ symmetric matrix $U_{\mathrm{hw}} \in \mathrm{Sym}^2(V_{6,1}^*)$ with $(U_{\mathrm{hw}})_{0,2} = (U_{\mathrm{hw}})_{2,0} = \sqrt{3/11}$ and $(U_{\mathrm{hw}})_{1,1} = -\sqrt{5/11}$ satisfies $p(c, s)^\top U_{\mathrm{hw}}\, p(c, s) = 0$ identically for **every** pure tensor power $p(c, s) = \bigl(\sqrt{\binom{6}{r}}\, c^{6-r} s^r\bigr)_{r=0}^6$, while having negative ambient eigenvalues $-\sqrt{5/11} \approx -0.6742$ (`+U_hw`) and $-\sqrt{3/11} \approx -0.5222$ (`-U_hw`). Thus sampling or sketching purely along rank-$1$ tensor powers cannot by itself control off-cone eigenvalues without a positive-definite regularizer.
2. **Three-block CM diagonal pinching loses the uniform upper bound, while zeroing tail Schur blocks loses the lower bound:**
   - *Off-diagonal CM bi-shape omission (`upper-bound blowup`):* On $X \otimes_{\mathcal{O}_N} \mathbb{C} \cong X^+ \oplus X^-$, pinching $G = \mathrm{Sym}^2\begin{psmallmatrix}1 & b\\ b & 1\end{psmallmatrix}$ to its three pure bi-shape diagonal blocks $G_{\mathrm{diag}}$ preserves positive definiteness and the lower bound $\frac{1}{3}G \preceq G_{\mathrm{diag}}$ (by Cauchy–Schwarz across the three blocks), but **loses any uniform upper bound** $G_{\mathrm{diag}} \preceq C G$ as $b \to 1^-$ ($\lambda_{\min}(G_{\mathrm{diag}} - G) \approx -2.53 < 0$ and generalized condition ratio $> 4.44 \times 10^4$ at $b = 0.99$, diverging as $b \to 1^-$).
   - *Zeroing tail representations $|\alpha| \ge e_*$ (lower-bound failure):* Simply setting tail Schur blocks to zero makes $\widehat{G}$ rank-deficient ($\lambda_{\min}(\widehat{G} - \frac{1}{3}G) = -\frac{1}{3} < 0$; tested in [harness_s_ge_1_and_cm_barriers.py](harnesses/harness_s_ge_1_and_cm_barriers.py) and [harness_call3b_tail_truncation.py](harnesses/harness_call3b_tail_truncation.py)).

*What this does not rule out:* Cone-accurate form approximations paired with a cheap positive-definite off-cone background floor (`Direction 3` of [POTENTIAL_IMPROVEMENTS.md](POTENTIAL_IMPROVEMENTS.md)), or `Module 03`'s division-free $R$-Hermitian off-diagonal CM bi-shape lift (which retains the off-diagonal bi-shape couplings while halving the Weyl exponent from $\binom{2k}{2}$ to $k(k-1)$).

---

## 5. Pre-Kannan vs. Post-Kannan Real-Subfield $\mathcal{O}_{128}$ Restriction on `ML-KEM-512`

At $n = 256$ ($R = \mathbb{Z}[\zeta_{512}]$, maximal real subring $\mathcal{O}_{128} = \mathbb{Z}[\zeta_{512} + \zeta_{512}^{-1}]$), *where* one restricts scalars from $R$ to $\mathcal{O}_{128}$ changes the ambient lattice determinant normalization:

- Restricting `ML-KEM-512` ($q = 3329, \sigma^2 = 3/2$) to $\mathcal{O}_{128}$ **before** Kannan embedding (forming a rank-$9$ $\mathcal{O}_{128}$-module with a single real Kannan offset coordinate rather than an $R$-rank-$1$ Kannan coordinate) introduces the index factor $2^{127/256} \approx 1.4104$, shifting the normalized ambient slope by $-\frac{8}{9}\frac{127}{256}\ln 2 \approx -0.3057\text{ nats}$ and flipping the `ML-KEM-512` planted slope gap negative (`-0.0858 nats` at $q = 3329$ in the Gaussian-DFT expectation, crossing zero only at $q \ge 4039$—or $q \ge 4032$ for the $200$-key $\mathrm{CBD}_3$ sample mean and $q \ge 4524$ in the RMS model).
- By contrast, forming the rank-$5$ CM Kannan module over $R$ first and **then** restricting scalars $R^5 \to \mathcal{O}_{128}^{10}$ (the $\delta = 2k = 10$ real-subfield route used in `Modules 04` and `05`), or working directly over $R^5$ via `Module 03`'s CM bi-shape route, preserves the positive `ML-KEM-512` slope gap at $q = 3329$.

*What this does not rule out:* Post-Kannan $\mathcal{O}_N$ restriction ($\delta = 2k = 10$) or full CM bi-shape reduction over $R^5$.

---

## 6. Linear $\mathrm{SL}_2$-Equivariant `Form` Intertwiner from the Rank-$4$ Asai Sublattice

In `Section 23`, restricting a rank-$2$ $\mathcal{O}_N$-module $\Pi$ to $\mathcal{O}_{N/2}$ produces a rank-$4$ module whose exterior square has rank $\binom{4}{2} = 6$. Inside $\bigwedge^2_{\mathcal{O}_{N/2}} \mathrm{Res}(\Pi)$ sits a natural rank-$4$ saturated Asai sublattice $W_{\mathrm{Asai}}(\Pi)$, which suffices to detect destabilizing rank-$1$ $\mathcal{O}_N$-lines (`Module 09`, Theorem M09.4). However, if one tries to reconstruct the target metric pair on $(3 \otimes 1) \oplus (1 \otimes 3)$ by a **linear $\mathrm{SL}_2(\mathbb{R}) \times \mathrm{SL}_2(\mathbb{R})$-equivariant map** from symmetric bilinear forms on $W_{\mathrm{Asai}}(\Pi) \otimes \mathbb{R} \cong 2 \otimes 2$:
$$\mathrm{Sym}^2(2 \otimes 2) \cong (3 \otimes 3) \oplus (1 \otimes 1), \qquad \dim_{\mathbb{R}} \mathrm{Hom}_{\mathfrak{sl}_2 \oplus \mathfrak{sl}_2}\bigl((3 \otimes 3) \oplus (1 \otimes 1),\, (3 \otimes 1) \oplus (1 \otimes 3)\bigr) = 0.$$
Every linear $\mathrm{SL}_2 \times \mathrm{SL}_2$-equivariant intertwiner vanishes identically, and naive trace-averaged or matrix-square-root inversion blows up in condition number on units with opposite real-place signs (`Pell pairs` $R^2 - 2 M^2 = 1$; tested in [harness_ranktwo_form_sl2.py](harnesses/harness_ranktwo_form_sl2.py)).

*What this does not rule out:* Non-linear, Galois-twisted, or basis-preconditioned `RankTwo_N` metric constructions that use the $\mathcal{O}_N$-action (rather than pure linear $\mathrm{SL}_2 \times \mathrm{SL}_2$-equivariance on $W_{\mathrm{Asai}}$ alone) to improve `RankTwo_N` (`Direction 4` of [POTENTIAL_IMPROVEMENTS.md](POTENTIAL_IMPROVEMENTS.md)).
