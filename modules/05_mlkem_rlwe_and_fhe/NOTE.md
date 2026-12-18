# Module 05 -- ML-KEM, Ring-LWE and FHE Ring-LWE

## Notation convention

We write `log_2` for the base-two logarithm and `ln` for the natural
logarithm. Code identifiers use `log2` and `ln` respectively. The paper
uses an unsubscripted logarithm for base two.

Anchor: `01-quasi-polynomial-quantum-algorithms.pdf`, 283 pp., at commit
`6bb031d7ecd6f25331359cd20e5d4333f389da9b`, SHA-256
`7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22`.

## The headline, before any numbers

Breaking a public-key encryption scheme is an average-case problem over its
key-generation distribution. Under this repository's `README.md`
pseudorandom-as-random input convention -- modeling the public matrix `A` as
uniform over `R_q^(m x d)` and independent of the centered-binomial secret and
error pair `(s, e_LWE)` -- this module establishes end-to-end average-case
expected-work upper bounds (`[Proved]`, `problem_model = "average_case_random_key"`) across all three deployed ML-KEM parameter sets
(`ML-KEM-512`, `ML-KEM-768`, and `ML-KEM-1024`, recovering the modeled algebraic
short vectors `(s, e_LWE)` in `R^d x R^m`, not raw `FIPS 203` seed or
serialization bytes):

- **Parameter admissibility (`Sections 1-2`):** The generic `t_0 = 10(ln n + 2)`
  of Definition 12.5 fails Theorem C's `(Large modulus)` hypothesis at `q = 3329` by four orders of magnitude, whereas a certified Banaszczyk Gaussian
  tail bound gives `t_0(256) = 6.805694`, placing all three ML-KEM sets strictly
  inside `(Large modulus)`.
- **Single-call quotient-gap certificates (`Section 3`):** At seven operating
  points across `ML-KEM-512` (`k = 5`), `ML-KEM-768` (`k = 7`), and
  `ML-KEM-1024` (`k = 9`), every saturated submodule of the Kannan quotient has
  normalized determinant strictly above the planted line `L = R * (s, -e_LWE, -w)` with certified joint probability lower bounds up to `0.998489`,
  `0.999854`, and `0.996572`.
- **Three-step consumer-closure bridge (`Section 4`):** Connecting Section 3 to
  `modules/04_rankl_section22_descent` closes the unweighted free graph-basis
  representation and common-cleared metric height `b_req in [49, 73]` bits
  (`headroom >= 38,327 bits` below all four per-route caps), `3 * eta_app / 16`
  canonical-wrapper first-term isolation (`Delta > 3/2048` on all `7/7`
  certified operating points at priced accuracy `eta_app = 1/256`), and
  bit-bounded fail-safe fraction-free Bareiss unimodular last-block extraction
  outward-summed into total classical bit-operations.

The resulting proved upper bounds are quasi-polynomial in the ring degree and
concretely huge at `n = 256`: on `ML-KEM-512` (`Pr[G] >= 0.998489`), at most
`2^526395313.7` expected elementary quantum gates by the multi-scale CM bi-shape
route (using `modules/03_cm_bishape_part3`'s proved free rational-determinant
off-diagonal CM Hermitian lift) and `2^5529515321` by the unconditional totally
real `O_128` route (for rough scale comparison, the standalone quantum `BKZ-406`
core-SVP estimate is `~2^104.3`).

By contrast, on the 44 `Bossuat et al. (CiC 2025 Table 5.2)` FHE Ring-LWE
parameter sets (`d = 1`, handled in `evaluator/query_costs.py`), recovering a
short secret from a `Z`-HNF basis of a non-unit principal ideal without a
Principal Ideal Problem (`PIP`) solver remains an open consumer step, so those
44 presets keep `complete_proved = []` and report subroutine figures under
`withheld_pending_transfer`.

## Section 1 -- the parameter sets and the generic bound on `t_0`

All three deployed ML-KEM sets of FIPS 203 Table 2 use ring degree `n = 256`
(`R = Z[x]/(x^256 + 1)`, `N = 128` complex places) and prime modulus `q = 3329`. They differ in module rank `d = m in {2, 3, 4}`, so the unweighted
Kannan graph-extension module has rank `s = d + m + 1 in {5, 7, 9}`. The
modulus splits with residue degree `f = 2`, giving `128` primes above `q`. The
centered binomial parameter `eta_cbd` (`eta_1` in FIPS 203) is `3` at
`ML-KEM-512` and `2` at `ML-KEM-768` and `ML-KEM-1024`.

| set | module rank `d = m` | Kannan rank `s` | `eta_cbd` | `t_0` needed at most |
| --- | ---: | ---: | ---: | ---: |
| ML-KEM-512 | 2 | 5 | 3 | `6.96545` |
| ML-KEM-768 | 3 | 7 | 2 | `7.16956` |
| ML-KEM-1024 | 4 | 9 | 2 | `7.27384` |

Theorem C's `(Large modulus)` hypothesis needs a bound on `t_0`, and
`ML-KEM-512` is the binding case at `6.96545`:

- The generic `10(ln n + 2)` of Definition 12.5 gives **75.4518** at `n = 256`
  and misses `(Large modulus)` by four orders of magnitude.
- Three elementary packing and kissing-number bounds at `n = 256` also fall
  short: `11.4617` (packing bound `(1 + 2r)^n` at `r = 2`), `9.4733` (packing
  bound at `r = 1`), and `7.5448` (classical kissing-number diagnostic
  `2(2^n - 1)` on minimal vectors alone).

## Section 2 -- a certified `t_0`, and admissibility

Definition 12.5 defines `t_0` by display `(12.2)` rather than fixing the
generic formula, and Lemma 12.6 propagates any valid `t_0` into Theorem C.
Applying Banaszczyk's Gaussian tail inequality (`[Ban93, Lemma 1.5]`) via
Poisson summation and width rescaling certifies `t_0(256) = 6.805694` in
outward-rounded interval arithmetic, enforcing the tilt precondition
`y = 2 pi t_0^2 / n > 1` by exception before evaluating `beta(y) = (y e^(1 - y))^(n / 2) < 1/3`.

With `t_0 = 6.805694` and `theta_q = sqrt(2)`, `(Large modulus)` holds across
all three ML-KEM parameter sets:

| set | margin on the powered side, `1 - R/L` | margin in `q` |
| --- | ---: | ---: |
| ML-KEM-512 | 8.8638% | 8.8638% |
| ML-KEM-768 | 26.8391% | 18.8069% |
| ML-KEM-1024 | 41.2691% | 23.3639% |

The left column compares `R = theta_q t_0^k` against `L = q^(d m / k)` (`k = d + m`), whereas the right column measures how far `q` itself could fall before
`(Large modulus)` failed (`taking the k / (d m) root`). They coincide at
`ML-KEM-512` because `d m / k = 1` there.

## Section 3 -- seven planted-line quotient-gap certificates

In the idealized independent-input Module-LWE model (`A` uniform over
`R_q^(m x d)` and independent of centered-binomial `(s, e_LWE)`), Section 3
certifies directly on the rank-`(d + m)` quotient lattice `Lambda_A` -- using
the smaller of a Sherman-Morrison Schur-dual Poisson envelope and a primal
eigenvalue-floor envelope controlled by an exact Hoeffding / Hubbard-Stratonovich
place-norm proxy, combined with exact rational convolution for
`Pr[||(s, e_LWE)||_2^2 <= cap]` and 80-digit outward interval arithmetic --
that every nonzero saturated quotient submodule has normalized determinant
strictly above the planted line `L = R * (s, -e_LWE, -w)` at seven operating
points:

| operating point | Kannan rank `s` | exact weight `w` | `b_req` (bits) | certified gap lower bound `Delta` (nats) | `Delta > 3/2048` | `Pr[G]` lower bound |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| `ML-KEM-512 high-gap` | 5 | `19.935 = 3987/200` | 73 | `0.0473107` | yes | `0.804490` |
| `ML-KEM-512 high-coverage` | 5 | `20.55 = 411/20` | 64 | `0.0164988` | yes | `0.991824` |
| `ML-KEM-512 tail-coverage` | 5 | `20.83 = 2083/100` | 70 | `0.00335945` | yes | `0.998489` |
| `ML-KEM-768 high-gap` | 7 | `16.25 = 65/4` | 55 | `0.123428` | yes | `0.843633` |
| `ML-KEM-768 high-coverage` | 7 | `17.00 = 17/1` | 49 | `0.0793439` | yes | `0.999854` |
| `ML-KEM-1024 high-gap` | 9 | `16.24 = 406/25` | 65 | `0.0457913` | yes | `0.903594` |
| `ML-KEM-1024 high-coverage` | 9 | `16.58 = 829/50` | 68 | `0.00469638` | yes | `0.996572` |

Three negative controls run alongside Section 3 (`shifting width far below the nominal quotient scale`, `raising eta_cbd with cap fixed`, and `tightening cap below distributional support`); all three refuse as required.

**Stronger `Delta > eta_app` diagnostic comparison vs. exact `3 * eta_app / 16`
polygon detection.** Section 3's `accuracy_matching` block also reports the
stronger sufficient diagnostic threshold `Delta > eta_app = 1/256`, which holds
on `6/7` points (`all except ML-KEM-512 tail-coverage`, whose `log_2`
reciprocal-accuracy ratio against `1/512` is `1`). As Section 4 verifies from
Theorem 14.1(b) / Theorem 17.16 and `Module 03`'s twice-degree CM shape bound,
the theorem's actual first-term detection threshold at priced accuracy
`eta_app = 1/256` is `Delta > 3 * eta_app / 8 = 3/2048` (`~0.00146484`), which
**all `7/7` operating points clear** without altering `eta_app` or repricing
any schedule.

## Section 4 -- End-to-End Average-Case Key-Recovery Bridge (`J = 1`)

To keep symbols collision-free across the consumer-to-subroutine interface,
write `e_LWE` for the LWE error vector, `eta_cbd in {2, 3}` for the centered
binomial parameter, `eta_app = 1/(2N) = 1/256` for `Approx`'s priced accuracy
parameter, and `varepsilon_poly = (3/16) * eta_app = 3/4096` for the polygon
interpolation error. Section 4 (`section_4_end_to_end_average_case_bridge` in
`stdout.json`) verifies all three consumer-closure links:

1. **Unweighted Kannan graph-extension free basis and common-cleared metric
   height (`28/28` route comparisons).** For the unweighted graph-extension
   module
   `M = {(x, y, w a) : y == A x + a b (mod q)} subset R^d x R^m x w R`
   with exact rational `w = a_w / d_w > 0` in lowest terms, writing
   `y = A x + a b + q z` (`z in R^m`) gives a block-triangular free `R`-basis
   `B_graph` of rank `s = d + m + 1`, Steinitz class `0`, constant positive
   rational factor determinant `q^m w`, and constant Hermitian Gram determinant
   `(q^m w)^2 = q^(2m) w^2` across all `N = 128` places for **every** matrix
   `A` and vector `b` (spot-checked placewise to `< 10^(-60)` relative error).
   Because `tr_K(zeta^i conj(zeta^j)) = delta_ij` on the power basis of `R`,
   coefficient Euclidean norm equals normalized CM trace norm and its `O_128`
   restriction. Clearing `B_graph` by `d_w` yields integer payload bit-length
   `H = max(bits(d_w), bits(a_w), bits(q d_w))` and sufficient common-cleared
   metric height
   `b_req = 3 H + ceil(log_2(n s)) + 2 in [49, 73]`,
   strictly below all four per-route common-cleared caps (`38,400` at `s = 5`,
   `53,760` at `s = 7`, `69,120` at `s = 9` for CM and Real, multi-scale and
   single-scale, distinct from total `Definition C.2` matrix bit-length, with
   minimum headroom `38,327` bits and dense entry expansion absorbed inside
   `Module 04`'s caller classical envelope).
2. **`3 * eta_app / 16` canonical-wrapper first-term isolation (`7/7`
   operating points).** By Corollary 10.8 and Lemma 10.5, a saturated rank-1
   submodule `L subset M` with `mu_max(M / L) <= mu(L) - Delta` (`Delta > 0`)
   is the unique first nonzero canonical filtration term of `M`. Under piecewise
   linear interpolation error `p_W <= p <= p_W + varepsilon_poly` with
   `varepsilon_poly = (3/16) * eta_app = 3/4096` (Theorem 14.1(b) / Theorem
   17.16 on Real; twice-degree `p_cm = 2 deg_K` shape certificate in CM), any
   omitted corner of adjacent slope gap `Delta_p` incurs deficit `>= Delta_p / 2`
   (and `>= Delta` at even rank `2` on restricted CM-origin chains). Hence
   `Delta > (3/8) * eta_app = 3/2048` (`2 Delta > 3/2048` in CM twice-degree
   normalization) forces `L = R * (s, -e_LWE, -w)` (rank-1 `R`-submodule on CM;
   rank-2 `O_128`-submodule on Real; both of exact `Z`-rank `n = 256`) to be the
   unique first nonzero term of `Approx`'s returned canonical subchain on `G`.
3. **Explicit bit-operation bound and deterministic fail-safe Bareiss
   extraction.** In `B_graph`, the planted generator `v_0 = (s, -e_LWE, -w)` has
   last `R`-block coordinate `-1_R = (-1, 0, ..., 0) in Z^n`, so
   `L = K v_0 intersect M = R v_0` is saturated and on `G` the last-block
   projection `Pi_last in Z^(n x n)` of `Approx`'s returned `Z`-basis
   `(u_1, ..., u_n)` (represented in `B_graph` coordinates `(x, z, a)`) is
   unimodular (`det(Pi_last) = +-1`). In `Module 04`, each per-route
   `h = hnf_out_height_log2_ub` (`147,069` to `3,376,093`) is
   `ceil(log_2 H_out)`, so every returned `Z`-HNF entry has bit-length
   `<= H_out <= 2^h`. On the CM route, `(u_1, ..., u_n)` is already in `B_graph`
   `R` power-basis coordinates `{1, zeta, ..., zeta^(n-1)}`; on the Real
   `O_128` route, `Approx` returns its `Z`-HNF in the paired restricted integral
   coordinates `(theta_0, ..., theta_{N-1}, zeta * theta_0, ..., zeta * theta_{N-1})`
   (`theta_0 = 1`, `theta_j = zeta^j - zeta^(2N - j)` for `1 <= j < N` under
   `zeta^(2N) = -1`), which expands into the `R` power basis via an exact sparse
   unimodular `Z`-matrix of row `l_1`-norm `<= 2` (`costing at most +1`
   coefficient bit). On **every** execution, the fail-safe post-processor
   checks `Z`-rank `n` and entry bit-length `<= 2^h`, maps restricted real
   coordinates into the `R` power basis (`on the Real route`), and multiplies
   by `d_w B_graph` to obtain common-cleared ambient coordinates
   `(d_w x, d_w (A x + q z) + d_w b a, a_w a)` of bit-length
   `<= H_amb = 2^h + H + ceil(log_2(n s)) + 2` (`W_conv <= 2^16 (s n)^3 H_amb^2`
   bit operations, covering both the `<= +1`-bit real basis expansion and the
   `d_w B_graph` product, and recovering `a` by exact division of the last
   `R`-block by `a_w`), runs exact fraction-free Bareiss elimination on
   `Pi_last c = -e_1` requiring `det(Pi_last) in {+1, -1}`, reconstructs
   `(s_hat, e_hat)` from `sum_i c_i u_i`, and checks `A s_hat + e_hat == b (mod q)`
   and `||s_hat||_inf, ||e_hat||_inf <= eta_cbd` (guaranteeing recovery of
   `(s, e_LWE)` on `G` and terminating with a bounded fail-safe abort `None`
   whenever extraction or validation fails), in at most
   `W_extract <= 2^16 (s n)^3 H_amb^2 + 2^20 n^5 (H_amb + ceil(log_2(n + 1)) + 2)^2 + 2^18 (s n)^3 (H_amb + bits(q) + 4)^2`
   bit operations (`log_2 W_extract in [2.941980009e+05, 6.752246006e+06]`,
   sitting `>= 130,645` `log_2` bits below `Module 04`'s composed classical
   ceiling `log_2 B_(C,M04)` on every route; verified on scrambled `n = 8`
   `R^x x SL_8(Z)` positive fixtures in both `R` power-basis and restricted
   `(theta_j, zeta * theta_j)` `B_graph` coordinates plus `4` negative-control
   abort fixtures). Because both `Approx` (Proposition 17.14) and the fail-safe
   post-processor obey uniform per-input expected-work bounds `(B_Q, B_C)`
   across **all** admissible inputs, outward-summing `B_C = B_(C,M04) + W_extract`
   yields unconditional expected-work upper bounds over the `README.md`
   idealized random-key distribution, guaranteeing recovery of `(s, e_LWE)` on
   `G` (`probability >= Pr[G]`) and bounded fail-safe termination otherwise.

### End-to-End Average-Case `[Proved]` Cost Summary (`problem_model = "average_case_random_key"`)

| parameter set (operating point) | Kannan rank `s` | certified `Pr[G]` lower bound | route | evidence | expected `log_2` quantum gates (`<=`) | composed `log_2` classical bit-ops (`<=`) | `log_2 W_extract` (`<=`) |
| --- | ---: | ---: | --- | :---: | ---: | ---: | ---: |
| `ML-KEM-512` (`tail-coverage`) | 5 | `0.998489` | Multi-scale CM Bi-Shape | `[Proved]` | `5.263953137e+08` | `4.248440002e+05` | `2.941980009e+05` |
| `ML-KEM-512` (`tail-coverage`) | 5 | `0.998489` | Single-scale CM Bi-Shape | `[Proved]` | `5.414872596e+08` | `4.308460002e+05` | `2.983600009e+05` |
| `ML-KEM-512` (`tail-coverage`) | 5 | `0.998489` | Multi-scale Real-Subfield `O_128` | `[Proved]` | `5.529515321e+09` | `1.319440002e+06` | `8.440780009e+05` |
| `ML-KEM-512` (`tail-coverage`) | 5 | `0.998489` | Single-scale Real-Subfield `O_128` | `[Proved]` | `5.655243112e+09` | `1.334341002e+06` | `8.536240009e+05` |
| `ML-KEM-768` (`high-coverage`) | 7 | `0.999854` | Multi-scale CM Bi-Shape | `[Proved]` | `4.811060145e+09` | `1.278934002e+06` | `8.857120024e+05` |
| `ML-KEM-768` (`high-coverage`) | 7 | `0.999854` | Single-scale CM Bi-Shape | `[Proved]` | `4.919760423e+09` | `1.293312002e+06` | `8.956740024e+05` |
| `ML-KEM-768` (`high-coverage`) | 7 | `0.999854` | Multi-scale Real-Subfield `O_128` | `[Proved]` | `5.137576202e+10` | `4.012955002e+06` | `2.568356003e+06` |
| `ML-KEM-768` (`high-coverage`) | 7 | `0.999854` | Single-scale Real-Subfield `O_128` | `[Proved]` | `5.224346063e+10` | `4.046660002e+06` | `2.589938003e+06` |
| `ML-KEM-1024` (`high-coverage`) | 9 | `0.996572` | Multi-scale CM Bi-Shape | `[Proved]` | `2.966714881e+10` | `3.171444002e+06` | `2.196238006e+06` |
| `ML-KEM-1024` (`high-coverage`) | 9 | `0.996572` | Single-scale CM Bi-Shape | `[Proved]` | `2.992001593e+10` | `3.184926002e+06` | `2.205576006e+06` |
| `ML-KEM-1024` (`high-coverage`) | 9 | `0.996572` | Multi-scale Real-Subfield `O_128` | `[Proved]` | `3.534777249e+11` | `1.051811602e+07` | `6.732374006e+06` |
| `ML-KEM-1024` (`high-coverage`) | 9 | `0.996572` | Single-scale Real-Subfield `O_128` | `[Proved]` | `3.555674626e+11` | `1.054915702e+07` | `6.752246006e+06` |

**Model boundary (seed-expanded keys).** Under the repository's `README.md`
pseudorandom-as-random convention, `A` and `(s, e_LWE)` follow their target
independent uniform and centered-binomial distributions. In deployed `FIPS 203`
key generation, `A` is expanded from a 32-byte seed via `SHAKE-128` and `(s, e_LWE)` from a 32-byte seed via `SHAKE-256`; transferring `Pr[G]` from the
idealized product law to deterministic finite-seed byte expansion would require
an explicit joint/conditional event bound on `(A, s, e_LWE)` beyond marginal
indistinguishability, and is not claimed as an unconditional theorem about
`SHAKE`.

## The cost tables, and where the numbers come from

### What the provider actually emits, per preset

The machine-readable inventory below summarizes the exact row counts emitted
per preset by `provider.py` (`serving mlkem512/768/1024 as well as canonical ml-kem-512/768/1024 and kyber512/768/1024 aliases`):

```provider-row-inventory
preset kannan_rank complete_proved withheld_pending_transfer withheld_using_cm_lift complete_heuristic bkz_baselines
mlkem512 5 4 0 0 14 3
mlkem768 7 4 0 0 14 3
mlkem1024 9 4 0 0 14 3
```

Reading it: at each preset `complete_proved` carries the four certified
average-case expected-gate upper bounds (`multi-scale and single-scale CM Bi-Shape and Real-Subfield O_128`, with `withheld_pending_transfer` empty when
`modules/03_cm_bishape_part3` affirms off-diagonal CM closure; if that contract
were absent or out of scope, the two Real-Subfield rows would remain `[Proved]`
and only the two CM rows would fall back to `withheld_pending_transfer`). The
fourteen `complete_heuristic` rows lead with the two Real-Subfield
no-preprocessing variants, followed by the two CM no-preprocessing variants and
ten points of the classical preprocessing curve; the three `bkz_baselines` rows
are the `[BDGL16]`, `[CL21]`, and `[Laa15]` core-SVP proxies.

All upstream gate ceilings and `bkz_beta_curve` points are read at run time from
`modules/04_rankl_section22_descent/stdout.json` (authenticated by SHA-256
digest `da2e082caac79ebea13377e36f5a4bd36207533d76de6b62dc1134c68b91a76e`)
rather than copied into `provider.py`, so the two modules cannot drift silently.

### Heuristic estimates with and without `BKZ`

The heuristic rows come in two kinds:

- **Without `BKZ`.** Concentration estimates using no `BKZ` subroutine beyond
  polynomial-time `LLL` (and thus no root-Hermite-factor assumption).
- **With `BKZ-beta`.** Estimates invoking classical `BKZ` at block size `beta`
  as an inner subroutine (`[CN11]`), reporting outer quantum gates and per-call
  classical `BKZ` operations separately in their own units.

`ML-KEM-512`, Kannan rank `5` (`[Heuristic]` estimates, `log_2` quantum gates vs.
per-call classical preprocessing operations):

| configuration | evidence | `log_2` quantum gates | inner classical ops per call |
| --- | :---: | ---: | ---: |
| no preprocessing, recursive quantum approximation (CM) | `[Heuristic]` | `131380740` | none |
| no preprocessing, four-assumption model (CM) | `[Heuristic]` | `145995800` | none |
| `beta = 100` | `[Heuristic]` | `115460420` | `2^60.37` |
| `beta = 200` | `[Heuristic]` | `109310630` | `2^90.01` |
| `beta = 300` | `[Heuristic]` | `106140680` | `2^119.60` |
| `beta = 396` | `[Heuristic]` | `104282220` | `2^147.63` |
| `beta = 414` | `[Heuristic]` | `104002310` | `2^152.89` |
| `beta = 614` | `[Heuristic]` | `101901390` | `2^211.29` |
| `beta = 768` | `[Heuristic]` | `98424552` | `2^242.84` |
| `beta = 1024` | `[Heuristic]` | `95523546` | `2^318.01` |

`beta = 768` is the inner dimension at column count `6`, where classical
preprocessing switches from `bkz_beta` to full `sieve_hkz` reduction of the
inner block (`0.292 * N * ell + 16 + log_2(ell)`, charging `ell` sieve calls).
At fixed `beta` these `BKZ`-assisted variants carry `scaling_in_n = "exponential"` (or
`"not_established"` where unlabeled) and are never labeled quasi-polynomial. The
BKZ comparator implementation reproduces the ML-KEM specification core-SVP block
sizes `406`, `625`, and `878`.

## How to run

From the repository root:

```
OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python3 -I -B -O -W error \
  modules/05_mlkem_rlwe_and_fhe/verify_mlkem_rlwe_and_fhe.py
```

It recomputes every Section 1-4 certificate and negative control from scratch,
verifies exact UTF-8 LF byte-for-byte agreement with the committed
`stdout.json` in this directory for the selected `mpmath` backend, and prints
a one-line `OK` summary
(pass `--write-stdout` to regenerate `stdout.json`, or `--out <path>` to write
the JSON report to a separate path). For a cross-backend check, run once with
`gmpy` enabled and again with `MPMATH_NOGMPY=1`.

## Pointers

- Specific algebraic pitfalls and failed naive shortcuts: [OBSTRUCTIONS.md](../../frontier/OBSTRUCTIONS.md)
- Potential improvements and open directions: [POTENTIAL_IMPROVEMENTS.md](../../frontier/POTENTIAL_IMPROVEMENTS.md)
- Off-diagonal CM Hermitian lift closure and uniform sampler majorization:
  [M03/NOTE.md](../03_cm_bishape_part3/NOTE.md)
- Recursive `RankTwo_N` quantum and classical descent ceilings:
  [M04/NOTE.md](../04_rankl_section22_descent/NOTE.md)

## References

- Anthropic, *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*, November 2026 (`283` pp., `commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`).
- NIST, *FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard*, August 2024.
- J.-P. Bossuat et al., *"Security Guidelines for Implementing Homomorphic Encryption"*, IACR Communications in Cryptology 1(4), 2025 (`Table 5.2`).
- `[ADPS16]` E. Alkim, L. Ducas, T. Poppelmann, and P. Schwabe, *"Post-quantum key exchange -- a new hope"*, USENIX Security 2016, 327--343.
- `[Ban93]` W. Banaszczyk, *"New bounds in some transference theorems in the geometry of numbers"*, Math. Ann. 296(4), 625--635, 1993.
- `[BDGL16]` A. Becker, L. Ducas, N. Gama, and T. Laarhoven, *"New directions in nearest neighbor searching with applications to lattice sieving"*, SODA 2016, 10--24.
- `[CL21]` A. Chailloux and J. Loyer, *"Lattice sieving via quantum random walks"*, ASIACRYPT 2021, LNCS 13093, 63--91.
- `[CN11]` Y. Chen and P. Q. Nguyen, *"BKZ 2.0: Better Lattice Security Estimates"*, ASIACRYPT 2011, LNCS 7073, 1--20.
- `[Laa15]` T. Laarhoven, *"Search problems in cryptography: From fingerprinting to lattice sieving"*, PhD thesis, Eindhoven University of Technology, 2015 (`see also CRYPTO 2015, LNCS 9215, 3--22`).
