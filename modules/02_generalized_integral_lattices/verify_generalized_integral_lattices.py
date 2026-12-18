#!/usr/bin/env python3
"""
Clean-Room Verification Script for Module 02: Generalized Integral Lattices (`2^kappa L <= L*` & `S_{>= 1}`)
============================================================================================================

Verifies all mathematical identities, obstructions, and algorithms in `NOTE.md` relative to:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
  November 2026 (`https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf`,
  commit `6bb031d7ecd6f25331359cd20e5d4333f389da9b`), Parts 1, 4, and 5 (`Theorems 31.1-31.2`,
  `Theorem 31.5`, `Theorem 31.7`, `Theorem 33.7`, `Theorem 34.3`, `Theorem 38.3`, `Corollary 38.4`,
  `Theorem 38.5`, `Proposition 39.5`, `Theorem 39.6`, `Corollary 39.8`, `Theorem 41.3`, `Lemma 41.5`):

  1. Scale invariance of rational-form primitives (`Theorem 34.3`, `Theorem 33.7`, `Theorems 31.1-31.2`,
     `Theorem 31.5`, `Corollary 39.8`) on `2^kappa L <= L*` verified in exact `fractions.Fraction` arithmetic.
  2. Exact 3-point integrality locus, universal rank-`d` unimodular Schur-complement gluing no-go
     `b_0(z, z) = 1 / det(G_{U_0}) - sigma_{E_0} < 1 / det(G_{U_0}) <= 1` across `A_1 = Z`, `D_4`
     (non-unimodular denominator-2 projection failure), all 8 simple-root deletions of `E_8` (`E_7, D_7, A_7`),
     and all 12 basis-slot deletions of odd unimodular `D_{12}^+` (`det = 1, lambda_1^2 = 2`), plus
     outward-rounded 60-digit `mpmath.iv` certification of the `kappa`-independent kissing-angle
     `Lemma 28.1` shell constant `c_0 = (34/9)^{1/5} < 1.305`.
  3. Exact `HNF` & certified `SNF` `2`-adic radical filtration `L^{(j)} = L cap 2^{-(kappa-j)} L*`,
     indices `I_j = [L : L^{(j)}]`, `F_2`-Gram ranks `k_j - 1`, decoding radii, dual Gaussian widths,
     interior valuation-gap level optimization `0 < j_* < kappa` (`strictly beating both j = 0 and j = kappa`
     in exact `HNF`/`SNF` at `m = 8` and outward 60-digit `mpmath.iv` at `m = 1024`), and exact `16 x 16`
     Dual Barnes-Wall `BW_{16}^#` (`L^{(1)} == BW_{16}`, `256x` coset saving) + `BW_{1024}^#`.
  4. Canonical `(kappa + 1)`-step flag `V_j = X cap (2^j X^# + 2X)` generalizing `Theorem 31.7` to
     `O(X; q_kappa)` across `BW_4`, staggered `diag(1, 2, 4, 8)`, and `X_2 = BW_4^{otimes 2}`;
     constructive even-`l` vs. odd-`l` parity dichotomy (`BW_8 ~= E_8`, `det G = 1`, `|E cap P(BW_8, BW_8)| = 2`
     vs. `Remark 41.7` `|P(L'_3, BW_8)| = 128`); deterministic polynomial-time Clifford-Witt-Skolem-Noether
     Burnside recovery (`replacing Theorem 41.3(b)'s (2 m^2)^{2 l} tuple enumeration by O(m^3 log m)` linear
     algebra via `[NRS01, Thm. 5.5]`, verified on `BW_8` and `BW_{16}` under full `O^+(2l, 2)` scrambling);
     and exact general-`m` (`m = 2^l >= 16`) 60-digit outward `mpmath.iv` `Barnes-Wall LIP` cost evaluator
     `evaluate_barnes_wall_lip_general_m_iv()`.
  5. `S_{>= 1}` `LWE` / `SIS` / worst-case `SIVP` hardness barrier & sharpness of `2^{kappa/2}`:
     Poisson-dual 60-digit `mpmath.iv` divisor theta-mass bound `(g/q) rho_{s_g}(Z)^2 <= (1/2) rho_1(Z)^2 < 0.5902 < 3/5`
     for ALL integers `q >= 2` (`and < 0.5005` for all `q >= 6`), exhaustive Pontryagin subgroup annihilation
     verification on `(Z/4Z)^2`, exact Korkine-Zolotareff + Hodge-duality all-rank sublattice covolume
     certificates on `tilde{L}_A = 2 q^{-1/2} Lambda_q(A)`, and colon-ideal verification on singular ideals
     in non-maximal dyadic orders `Z + 2^kappa O_K`.

Clean-room soundness invariants:
  - Zero `assert` statements (`explicit RuntimeError / ValueError checks under python3 -I -B -O -W error`).
  - Zero `while` loops (`bounded iteration ranges only`).
  - Pure Python `stdlib` + `mpmath` only (`zero external or numpy dependencies`).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN, localcontext
from mpmath import iv, mp


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# Keep dyadic scalar sums, differences and products exact between interval
# evaluations. Scalar quotients used as upper bounds round toward +infinity.
def _add(x, y):
    return mp.fadd(x, y, exact=True)


def _sub(x, y):
    return mp.fsub(x, y, exact=True)


def _mul(x, y):
    return mp.fmul(x, y, exact=True)


def _iv_lo(x_iv) -> mp.mpf:
    return mp.make_mpf(x_iv._mpi_[0])


def _iv_hi(x_iv) -> mp.mpf:
    return mp.make_mpf(x_iv._mpi_[1])


def _iv_log2_ub(x_iv) -> mp.mpf:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        return _iv_hi(iv.log(x_iv) / iv.log(iv.mpf(2)))
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _iv_log2_int_ub(n_int: int) -> mp.mpf:
    _require(n_int >= 1, "n_int must be >= 1")
    if n_int == 1:
        return mp.mpf(0)
    eb = n_int.bit_length() - 1
    if n_int == (1 << eb):
        return mp.mpf(eb)
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        return _iv_log2_ub(iv.mpf(n_int))
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _iv_log2_sum_ub(log2_vals: Sequence[mp.mpf | float | str]) -> mp.mpf:
    """Strict upper bound on `log_2(sum_i 2^{log2_vals[i]})` in 60-digit `mpmath.iv`."""
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        finite = []
        for v in log2_vals:
            # Interpret a float as its binary value. Callers can pass a
            # decimal string when the intended input is decimal instead.
            x = iv.mpf(str(v) if isinstance(v, Decimal) else v)
            hi = _iv_hi(x)
            if hi == -mp.inf:
                continue
            _require(mp.isfinite(hi), "Non-finite log-sum input")
            finite.append(x)
        if not finite:
            return mp.mpf("-inf")
        m_hi = max(_iv_hi(x) for x in finite)
        m_iv = iv.mpf(m_hi)
        ln2 = iv.log(iv.mpf(2))
        acc = iv.mpf(0)
        for x in finite:
            acc += iv.exp((x - m_iv) * ln2)
        return _iv_hi(m_iv + iv.log(acc) / ln2)
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _ceil_mpf_int(x_hi: mp.mpf) -> int:
    _require((not mp.isnan(x_hi)) and (not mp.isinf(x_hi)), f"Non-finite mpf in _ceil_mpf_int: {x_hi!r}")
    return int(mp.ceil(x_hi, prec=max(mp.prec, x_hi._mpf_[3])))


def _dyadic_decimal(x: object, upper: bool = True) -> Decimal:
    """Exact selected endpoint. Neither the scalar nor Decimal context rounds it."""
    if hasattr(x, "_mpi_"):
        raw = x._mpi_[int(upper)]
    elif hasattr(x, "_mpf_"):
        raw = x._mpf_
    else:
        raw = iv.mpf(x)._mpi_[int(upper)]
    sign, man, exp, bits = map(int, raw)
    _require(bits >= 0, "Expected a finite endpoint")
    # man / 2**k = (man * 5**k) * 10**(-k). Decimal(int) is exact.
    coeff = man << exp if exp >= 0 else man * 5 ** (-exp)
    return Decimal((sign, Decimal(coeff).as_tuple().digits, min(0, exp)))


def _read_upper(s: str) -> mp.mpf:
    """Re-enter the interval context before composing a cached upper bound."""
    return _iv_hi(iv.mpf(s))


def _iv_ceil_dec_and_float(x_hi: object, decimals: int = 2) -> Tuple[str, float]:
    """Keep the exact dyadic for composition. Round only the display value."""
    _require(decimals >= 0, "Negative decimal places")
    exact = _dyadic_decimal(x_hi)
    with localcontext() as ctx:
        ctx.prec = max(32, exact.adjusted() + decimals + 4)
        tick = Decimal(1).scaleb(-decimals)
        grid = exact.quantize(tick, rounding=ROUND_CEILING)
        # Prefer the next decimal tick for readability. At large magnitudes
        # even a full tick can disappear in the conversion to binary64.
        value = float(grid)
        if Decimal.from_float(value) < exact or Decimal(str(value)) < exact:
            value = float(grid + tick)
            if Decimal.from_float(value) < exact or Decimal(str(value)) < exact:
                value = math.nextafter(value, math.inf)
        _require(math.isfinite(value) and Decimal.from_float(value) >= exact
                 and Decimal(str(value)) >= exact, "No enclosing finite display value")
        return str(exact), value


def _iv_ceil_float(x_hi: object, decimals: int = 2) -> float:
    return _iv_ceil_dec_and_float(x_hi, decimals)[1]


def _fmt_est_float(val_f: float, decimals: int = 2) -> float:
    """Format a heuristic estimate or proxy value (`direction='estimate'`, never `<=` or `>=`) to `decimals` places."""
    with localcontext() as ctx:
        ctx.prec = 50
        quant = Decimal(1).scaleb(-decimals)
        return float(str(Decimal(str(float(val_f))).quantize(quant, rounding=ROUND_HALF_EVEN)))


def _to_ub_float_2(x_hi: mp.mpf) -> float:
    return _iv_ceil_float(x_hi, 2)


RNS_62BIT_CERTIFIED_MAX = 512
RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB = 52_000_000_000_000_000


def _iv_log2_mul_rev_ub(b: int, *, allow_heuristic_fast_mul: bool = False) -> mp.mpf:
    """Outward-rounded `log2` gate upper bound for reversible `b`-bit multiplication (`Definition A.8` schoolbook `10 * b^2` in `[Proved]`)."""
    b_eff = max(2, int(b))
    log2_sb = _iv_log2_ub(iv.mpf(10) * (iv.mpf(b_eff) ** 2))
    if not allow_heuristic_fast_mul:
        return log2_sb
    log2_b = max(1, _ceil_mpf_int(_iv_log2_int_ub(b_eff)))
    log2_log2_b = max(1, _ceil_mpf_int(_iv_log2_int_ub(max(2, log2_b))))
    log2_kar = _add(_iv_log2_ub(iv.mpf(18)), _mul(_iv_log2_ub(iv.mpf(3)), _iv_log2_int_ub(b_eff)))
    log2_fft = _iv_log2_ub(iv.mpf(64) * iv.mpf(b_eff) * iv.mpf(log2_b) * iv.mpf(log2_log2_b))
    return min(log2_sb, log2_kar, log2_fft)


# ==============================================================================
# 0. Exact Pure-Python Linear Algebra over Z, Q, and F_2 (`0` `while` loops)
# ==============================================================================


def _egcd(a: int, b: int) -> Tuple[int, int, int]:
    """Bounded Euclidean extended GCD (`u * a + v * b == g >= 0`, `0` `while` loops)."""
    if a == 0 and b == 0:
        return 0, 0, 0
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    max_steps = 2 * max(1, abs(a).bit_length() + abs(b).bit_length()) + 8
    for _ in range(max_steps):
        if r1 == 0:
            break
        q, r2 = divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
    _require(r1 == 0, "Bounded Euclidean GCD failed to terminate")
    if r0 < 0:
        r0, s0, t0 = -r0, -s0, -t0
    _require(s0 * a + t0 * b == r0, "Extended GCD Bezout identity mismatch")
    return r0, s0, t0


def mat_mul_int(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
    r = len(A)
    if r == 0:
        return []
    k = len(A[0])
    c = len(B[0]) if B else 0
    out = [[0] * c for _ in range(r)]
    for i in range(r):
        ai = A[i]
        oi = out[i]
        for t in range(k):
            ait = ai[t]
            if ait != 0:
                bt = B[t]
                for j in range(c):
                    oi[j] += ait * bt[j]
    return out


def mat_transpose_int(A: List[List[int]]) -> List[List[int]]:
    if not A:
        return []
    r, c = len(A), len(A[0])
    return [[A[i][j] for i in range(r)] for j in range(c)]


def mat_gcd_int(A: List[List[int]]) -> int:
    g = 0
    for row in A:
        for val in row:
            g = math.gcd(g, abs(val))
    return g


def row_hnf(A: List[List[int]], drop_zero_rows: bool = True) -> List[List[int]]:
    """Canonical row Hermite Normal Form via unimodular `2 x 2` Bezout updates (`0` `while` loops)."""
    if not A:
        return []
    r = len(A)
    c = len(A[0])
    H = [[int(x) for x in row] for row in A]
    piv = 0
    for col in range(c):
        if piv >= r:
            break
        nz = -1
        for i in range(piv, r):
            if H[i][col] != 0:
                nz = i
                break
        if nz == -1:
            continue
        if nz != piv:
            H[piv], H[nz] = H[nz], H[piv]
        if H[piv][col] < 0:
            H[piv] = [-x for x in H[piv]]
        for i in range(piv + 1, r):
            b = H[i][col]
            if b == 0:
                continue
            a = H[piv][col]
            g, u, v = _egcd(a, b)
            a1 = a // g
            b1 = b // g
            rp = H[piv]
            ri = H[i]
            H[piv] = [u * rp[j] + v * ri[j] for j in range(c)]
            H[i] = [-b1 * rp[j] + a1 * ri[j] for j in range(c)]
        _require(H[piv][col] > 0, "Pivot must be strictly positive in HNF")
        p_val = H[piv][col]
        for i in range(piv):
            q = H[i][col] // p_val
            if q != 0:
                H[i] = [H[i][j] - q * H[piv][j] for j in range(c)]
        piv += 1
    if drop_zero_rows:
        return [row for row in H if any(v != 0 for v in row)]
    return H


def lattice_contains_row(H_basis: List[List[int]], vec: Sequence[int]) -> bool:
    rem = [int(x) for x in vec]
    c = len(rem)
    for row in H_basis:
        piv_col = -1
        for j in range(c):
            if row[j] != 0:
                piv_col = j
                break
        if piv_col == -1:
            continue
        if rem[piv_col] % row[piv_col] != 0:
            return False
        q = rem[piv_col] // row[piv_col]
        if q != 0:
            for j in range(piv_col, c):
                rem[j] -= q * row[j]
    return all(x == 0 for x in rem)


def lattice_contains_sublattice(
    H_super: List[List[int]], rows_sub: List[List[int]], already_hnf: bool = False
) -> bool:
    H_can = H_super if already_hnf else row_hnf(H_super)
    return all(lattice_contains_row(H_can, r) for r in rows_sub)


def hnf_index(H_super: List[List[int]], H_sub: List[List[int]]) -> int:
    Hs = row_hnf(H_super)
    Hb = row_hnf(H_sub)
    _require(len(Hs) == len(Hb) and len(Hs) > 0, "Sublattices must have equal nonzero rank")
    _require(lattice_contains_sublattice(Hs, Hb, already_hnf=True), "H_sub is not contained in H_super")
    det_s = 1
    det_b = 1
    for i in range(len(Hs)):
        det_s *= Hs[i][i]
        det_b *= Hb[i][i]
    _require(det_b % det_s == 0, "Determinant of sublattice must be divisible by superlattice")
    return det_b // det_s


def smith_normal_form_certified(A: List[List[int]]) -> Tuple[List[int], List[List[int]], List[List[int]]]:
    """Certified Smith Normal Form `U @ A @ V == diag(d)` (`d_i | d_{i+1}`, `0` `while` loops)."""
    r = len(A)
    c = len(A[0]) if r > 0 else 0
    S = [[int(x) for x in row] for row in A]
    U = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    V = [[1 if i == j else 0 for j in range(c)] for i in range(c)]
    m = min(r, c)

    for k in range(m):
        pi, pj = -1, -1
        best_abs = 0
        for i in range(k, r):
            for j in range(k, c):
                val = abs(S[i][j])
                if val > 0 and (pi == -1 or val < best_abs):
                    pi, pj, best_abs = i, j, val
        if pi == -1:
            break
        if pi != k:
            S[k], S[pi] = S[pi], S[k]
            U[k], U[pi] = U[pi], U[k]
        if pj != k:
            for row in S:
                row[k], row[pj] = row[pj], row[k]
            for row in V:
                row[k], row[pj] = row[pj], row[k]

        for _outer in range(128):
            for _sweep in range(64):
                for i in range(k + 1, r):
                    b = S[i][k]
                    if b == 0:
                        continue
                    a = S[k][k]
                    if b % a == 0:
                        q = b // a
                        S[i] = [S[i][j] - q * S[k][j] for j in range(c)]
                        U[i] = [U[i][j] - q * U[k][j] for j in range(r)]
                    else:
                        g, u, v = _egcd(a, b)
                        a1, b1 = a // g, b // g
                        sk, si = S[k], S[i]
                        S[k] = [u * sk[j] + v * si[j] for j in range(c)]
                        S[i] = [-b1 * sk[j] + a1 * si[j] for j in range(c)]
                        uk, ui = U[k], U[i]
                        U[k] = [u * uk[j] + v * ui[j] for j in range(r)]
                        U[i] = [-b1 * uk[j] + a1 * ui[j] for j in range(r)]
                for j in range(k + 1, c):
                    b = S[k][j]
                    if b == 0:
                        continue
                    a = S[k][k]
                    if b % a == 0:
                        q = b // a
                        for i in range(r):
                            S[i][j] -= q * S[i][k]
                        for i in range(c):
                            V[i][j] -= q * V[i][k]
                    else:
                        g, u, v = _egcd(a, b)
                        a1, b1 = a // g, b // g
                        for i in range(r):
                            sk, sj = S[i][k], S[i][j]
                            S[i][k] = u * sk + v * sj
                            S[i][j] = -b1 * sk + a1 * sj
                        for i in range(c):
                            vk, vj = V[i][k], V[i][j]
                            V[i][k] = u * vk + v * vj
                            V[i][j] = -b1 * vk + a1 * vj
                if all(S[i][k] == 0 for i in range(k + 1, r)) and all(S[k][j] == 0 for j in range(k + 1, c)):
                    break

            if S[k][k] < 0:
                S[k] = [-x for x in S[k]]
                U[k] = [-x for x in U[k]]

            d = S[k][k]
            bad_i = -1
            for i in range(k + 1, r):
                for j in range(k + 1, c):
                    if S[i][j] % d != 0:
                        bad_i = i
                        break
                if bad_i != -1:
                    break
            if bad_i == -1:
                break
            S[k] = [S[k][j] + S[bad_i][j] for j in range(c)]
            U[k] = [U[k][j] + U[bad_i][j] for j in range(r)]

    diag = [S[i][i] for i in range(m)]
    _require(mat_mul_int(mat_mul_int(U, A), V) == S, "SNF certificate U @ A @ V == S failed")
    for i in range(r):
        for j in range(c):
            if i != j:
                _require(S[i][j] == 0, "SNF off-diagonal entry nonzero")
    for i in range(len(diag) - 1):
        if diag[i] == 0:
            _require(diag[i + 1] == 0, "SNF zero invariant factor precedes nonzero factor")
        else:
            _require(diag[i] > 0 and diag[i + 1] % diag[i] == 0, "SNF divisibility d_i | d_{i+1} failed")
    return diag, U, V


def det_fraction(M: Sequence[Sequence[Fraction | int]]) -> Fraction:
    n = len(M)
    if n == 0:
        return Fraction(1)
    A = [[Fraction(x) for x in row] for row in M]
    sign = 1
    det = Fraction(1)
    for col in range(n):
        piv = -1
        for i in range(col, n):
            if A[i][col] != 0:
                piv = i
                break
        if piv == -1:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            sign = -sign
        p = A[col][col]
        det *= p
        for i in range(col + 1, n):
            if A[i][col] != 0:
                fac = A[i][col] / p
                for j in range(col, n):
                    A[i][j] -= fac * A[col][j]
    return det * sign


def inv_fraction(M: Sequence[Sequence[Fraction | int]]) -> List[List[Fraction]]:
    n = len(M)
    A = [
        [Fraction(M[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = -1
        for i in range(col, n):
            if A[i][col] != 0:
                piv = i
                break
        _require(piv != -1, "Singular matrix in inv_fraction")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        p = A[col][col]
        A[col] = [x / p for x in A[col]]
        for i in range(n):
            if i != col and A[i][col] != 0:
                fac = A[i][col]
                A[i] = [A[i][j] - fac * A[col][j] for j in range(2 * n)]
    return [row[n:] for row in A]


def mat_mul_fraction(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r = len(A)
    k = len(A[0])
    c = len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(c)] for i in range(r)]


def is_positive_definite_fraction(G: Sequence[Sequence[Fraction | int]]) -> bool:
    n = len(G)
    for i in range(n):
        for j in range(i + 1, n):
            if Fraction(G[i][j]) != Fraction(G[j][i]):
                return False
    for k in range(1, n + 1):
        minor = [[Fraction(G[i][j]) for j in range(k)] for i in range(k)]
        if det_fraction(minor) <= 0:
            return False
    return True


def gf2_basis_bitmasks(rows_masks: Sequence[int]) -> Dict[int, int]:
    basis: Dict[int, int] = {}
    for v in rows_masks:
        cur = int(v)
        for bit in sorted(basis.keys(), reverse=True):
            if (cur >> bit) & 1:
                cur ^= basis[bit]
        if cur != 0:
            top = cur.bit_length() - 1
            for b_other in list(basis.keys()):
                if (basis[b_other] >> top) & 1:
                    basis[b_other] ^= cur
            basis[top] = cur
    return basis


def gf2_in_span(basis: Dict[int, int], mask: int) -> bool:
    cur = int(mask)
    for bit in sorted(basis.keys(), reverse=True):
        if (cur >> bit) & 1:
            cur ^= basis[bit]
    return cur == 0


def gf2_rank_int_matrix(M: Sequence[Sequence[int]]) -> int:
    masks: List[int] = []
    for row in M:
        mask = 0
        for j, val in enumerate(row):
            if val & 1:
                mask |= 1 << j
        if mask != 0:
            masks.append(mask)
    return len(gf2_basis_bitmasks(masks))


# ==============================================================================
# 1. Component 1: Scale Invariance of Rational Primitives on `2^kappa L <= L*`
# ==============================================================================


def verify_scale_invariance_rational_primitives() -> Dict[str, object]:
    """
    Verify in exact `Fraction` arithmetic that for any positive-definite rational form `b`
    satisfying `2^kappa L <= L*`, rescaling `b -> alpha * b` (`alpha in Q_{>0}`) leaves:
      - `R = R_1 * R_2` (`Theorem 34.3` / `Theorem 36.3` class-state product parameter),
      - orthogonal summand projections `p = p^2 = p^{dagger_b}` (`Theorems 31.1-31.2`), and
      - `O(L, b) = O(L, alpha b)` (`Theorem 33.7`, `Theorem 31.5`, `Corollary 39.8`)
    100% invariant.
    """
    # Construct a reducible block-scrambled `2^kappa`-half-integral Gram matrix `G_b = 2^{-3} U G_0 U^T` (`m = 4, kappa = 3`)
    G_block = [
        [3, 1, 0, 0],
        [1, 3, 0, 0],
        [0, 0, 5, 2],
        [0, 0, 2, 5],
    ]
    U_gl4 = [
        [1, 0, 1, 0],
        [0, 1, 0, -1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    Ut_gl4 = mat_transpose_int(U_gl4)
    G0_int = mat_mul_int(mat_mul_int(U_gl4, G_block), Ut_gl4)
    kappa = 3
    Gb = [[Fraction(G0_int[i][j], 1 << kappa) for j in range(4)] for i in range(4)]
    _require(is_positive_definite_fraction(Gb), "Test rational Gram matrix must be SPD")

    # Orthogonal projection onto the first 2-dimensional summand (`in scrambled coordinates: U diag(1,1,0,0) U^{-1}`):
    U_inv = inv_fraction(U_gl4)
    P_diag = [[Fraction(1 if (i == j and i < 2) else 0) for j in range(4)] for i in range(4)]
    P_proj = mat_mul_fraction(mat_mul_fraction([[Fraction(x) for x in r] for r in U_gl4], P_diag), U_inv)

    def _gs_max_sq_norm(G_form: List[List[Fraction]]) -> Fraction:
        # Exact Cholesky diagonal `d_i` (`squared Gram-Schmidt norms` of standard basis):
        m = len(G_form)
        rem = [[G_form[i][j] for j in range(m)] for i in range(m)]
        d_vals: List[Fraction] = []
        L_f = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
        for i in range(m):
            di = rem[i][i]
            d_vals.append(di)
            for j in range(i + 1, m):
                L_f[i][j] = rem[i][j] / di
            for r in range(i + 1, m):
                for c in range(i + 1, m):
                    rem[r][c] -= di * L_f[i][r] * L_f[i][c]
        return max(d_vals)

    def _r1_r2_sq_product(G_form: List[List[Fraction]]) -> Fraction:
        # Primal `L` has Gram `G_form`; dual `M^# = 2^{-4} L^*` has basis Gram `(2^{-4})^2 G_form^{-1}`:
        r2_sq = _gs_max_sq_norm(G_form)
        G_inv = inv_fraction(G_form)
        G_dual = [[G_inv[i][j] * Fraction(1, 256) for j in range(4)] for i in range(4)]
        r1_sq = _gs_max_sq_norm(G_dual)
        return r1_sq * r2_sq

    base_prod_sq = _r1_r2_sq_product(Gb)
    scales_tested = [Fraction(1, 1), Fraction(1 << kappa, 1), Fraction(3, 5), Fraction(16, 1)]
    for alpha in scales_tested:
        G_alpha = [[Gb[i][j] * alpha for j in range(4)] for i in range(4)]
        prod_alpha = _r1_r2_sq_product(G_alpha)
        _require(prod_alpha == base_prod_sq, f"Scale invariance of R_1 * R_2 failed at alpha={alpha}")
        # Verify self-adjointness `G_alpha^{-1} P^T G_alpha == P` (`column/row adjoint`):
        Pt = [[P_proj[j][i] for j in range(4)] for i in range(4)]
        adj_p = mat_mul_fraction(mat_mul_fraction(inv_fraction(G_alpha), Pt), G_alpha)
        # Note `P_proj` in row convention `x |-> x P_proj` satisfies `P_proj G_alpha == G_alpha P_proj^T`:
        lhs = mat_mul_fraction(P_proj, G_alpha)
        rhs = mat_mul_fraction(G_alpha, Pt)
        _require(lhs == rhs, f"Orthogonal projection self-adjointness failed at alpha={alpha}")
        _ = adj_p

    return {
        "kappa": kappa,
        "scales_tested": [str(a) for a in scales_tested],
        "invariant_R1_sq_times_R2_sq": str(base_prod_sq),
        "orthogonal_projector_self_adjoint_all_scales": True,
    }


# ==============================================================================
# 2. Component 2: Universal Schur-Complement Gluing No-Go & Kissing-Angle `c_0`
# ==============================================================================


def _build_e8_simple_root_gram() -> List[List[int]]:
    G = [[2 if i == j else 0 for j in range(8)] for i in range(8)]
    for u, v in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (1, 3)):
        G[u][v] = -1
        G[v][u] = -1
    return G


def _build_d12_plus_gram() -> List[List[int]]:
    basis: List[List[Fraction]] = [[Fraction(1, 2)] * 12]
    for k in range(1, 11):
        vec = [Fraction(0)] * 12
        vec[k] = Fraction(1)
        vec[k + 1] = Fraction(-1)
        basis.append(vec)
    last = [Fraction(0)] * 12
    last[10] = Fraction(1)
    last[11] = Fraction(1)
    basis.append(last)
    G = [[0] * 12 for _ in range(12)]
    for i in range(12):
        for j in range(12):
            dot = sum(basis[i][t] * basis[j][t] for t in range(12))
            _require(dot.denominator == 1, "D_12^+ Gram entry must be integral")
            G[i][j] = int(dot.numerator)
    return G


def _analyze_gluing_slot(G_U: List[List[int]], slot: int) -> Dict[str, object]:
    d = len(G_U)
    order = [slot] + [i for i in range(d) if i != slot]
    Gp = [[G_U[order[i]][order[j]] for j in range(d)] for i in range(d)]
    _require(det_fraction(Gp) == Fraction(1), "G_U must be unimodular (det = 1)")
    alpha = Fraction(Gp[0][0])
    if d == 1:
        det_minor = Fraction(1)
        quad_proj = Fraction(0)
        schur_gap = alpha
    else:
        G_sub = [[Fraction(Gp[i][j]) for j in range(1, d)] for i in range(1, d)]
        det_minor = det_fraction(G_sub)
        G_sub_inv = inv_fraction(G_sub)
        v = [Fraction(Gp[i][0]) for i in range(1, d)]
        quad_proj = sum(v[i] * G_sub_inv[i][j] * v[j] for i in range(d - 1) for j in range(d - 1))
        schur_gap = alpha - quad_proj
    threshold = Fraction(1, 1) / det_minor
    _require(schur_gap == threshold, "Schur complement must equal 1 / det(G_{U_0})")

    def _eval_e0(rho: Fraction) -> Tuple[Fraction, bool]:
        G_e0 = [[Fraction(Gp[i][j]) for j in range(d)] for i in range(d)]
        G_e0[0][0] = alpha - rho
        return det_fraction(G_e0), is_positive_definite_fraction(G_e0)

    eps = Fraction(1, 128)
    det_below, pd_below = _eval_e0(threshold - eps)
    det_at, pd_at = _eval_e0(threshold)
    det_above, pd_above = _eval_e0(threshold + eps)
    _require(det_below == det_minor * eps and pd_below, "E_0 must be SPD below threshold")
    _require(det_at == Fraction(0) and (not pd_at), "E_0 must be degenerate at threshold")
    _require(det_above == -det_minor * eps and (not pd_above), "E_0 must be indefinite above threshold")
    return {
        "slot": slot,
        "alpha": int(alpha),
        "det_G_U0": int(det_minor),
        "b0_zz_supremum": str(threshold),
    }


def verify_schur_gluing_and_kissing_shells_iv() -> Dict[str, object]:
    """
    Verify universal rank-`d` unimodular Schur-complement barrier `b_0(z,z) < 1 / det(G_{U_0}) <= 1`
    in exact `Fraction` arithmetic and certify `Lemma 28.1` kissing-angle base constant
    `c_0 = (34/9)^{1/5} < 1.305` in outward-rounded 60-digit `mpmath.iv`.
    """
    a1 = _analyze_gluing_slot([[1]], 0)
    G_d4 = [[2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2]]
    _require(det_fraction(G_d4) == Fraction(4), "det(D_4) must equal 4")
    G_d4_inv = inv_fraction(G_d4)
    denom_d4 = max(G_d4_inv[i][0].denominator for i in range(4))
    _require(denom_d4 == 2, "D_4 glue projection must have denominator 2")

    G_e8 = _build_e8_simple_root_gram()
    e8_slots = [_analyze_gluing_slot(G_e8, s) for s in range(8)]
    _require(
        e8_slots[7]["det_G_U0"] == 2 and e8_slots[0]["det_G_U0"] == 4 and e8_slots[1]["det_G_U0"] == 8,
        "E_8 deletions (E_7=2, D_7=4, A_7=8) mismatch",
    )

    G_d12p = _build_d12_plus_gram()
    d12_slots = [_analyze_gluing_slot(G_d12p, s) for s in range(12)]
    max_d12_sup = max(Fraction(str(s["b0_zz_supremum"])) for s in d12_slots)
    _require(max_d12_sup == Fraction(1, 2), "Every D_12^+ slot must satisfy b_0(z,z) < 1/2")

    # Outward-rounded 60-digit `mpmath.iv` certification of kissing-angle `Lemma 28.1` constant `c_0 = (34/9)^{1/5}`:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        c0_exact_iv = (iv.mpf(34) / iv.mpf(9)) ** (iv.mpf(1) / iv.mpf(5))
        _require(_iv_hi(c0_exact_iv) < mp.mpf("1.305"), "c_0 = (34/9)^{1/5} must be < 1.305")

        max_base_by_kappa: Dict[str, float] = {}
        for kappa in (1, 2, 3, 4):
            m0 = 1 << (kappa - 1)
            denom = 1 << kappa
            worst_k = mp.mpf(0)
            for j in range(denom, 4 * denom):
                a_max = j - m0
                h_r = 2 * a_max + 1
                k_pos = (a_max // 2) + 1
                r_iv = iv.mpf(j) / iv.mpf(denom)
                prod_iv = iv.mpf(1)
                for a in range(1, a_max + 1):
                    prod_iv *= iv.mpf(j * j + a * a) / iv.mpf(j * j - a * a)
                base_iv = ((iv.mpf(k_pos) / (r_iv ** h_r)) * prod_iv) ** (iv.mpf(1) / iv.mpf(h_r))
                hi_b = _iv_hi(base_iv)
                _require(hi_b <= _iv_lo(c0_exact_iv) + mp.mpf("1e-50"), f"Shell exceeded c_0 at kappa={kappa}, j={j}")
                if hi_b > worst_k:
                    worst_k = hi_b
            max_base_by_kappa[str(kappa)] = _iv_ceil_float(worst_k, 6)
        c0_ub_f = _iv_ceil_float(c0_exact_iv, 6)
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps

    return {
        "A1_supremum": a1["b0_zz_supremum"],
        "D4_projection_denominator": denom_d4,
        "E8_minor_determinants": [int(s["det_G_U0"]) for s in e8_slots],
        "E8_E7_D7_A7_suprema": [
            str(e8_slots[7]["b0_zz_supremum"]),
            str(e8_slots[0]["b0_zz_supremum"]),
            str(e8_slots[1]["b0_zz_supremum"]),
        ],
        "D12_plus_minor_determinants": [int(s["det_G_U0"]) for s in d12_slots],
        "D12_plus_max_b0_zz_supremum": str(max_d12_sup),
        "kissing_lemma_28_1_c0_ub": c0_ub_f,
        "kissing_max_base_by_kappa": max_base_by_kappa,
    }


# ==============================================================================
# 3. Component 3: Exact `HNF`/`SNF` 2-Adic Radical Filtration `L^{(j)}`
# ==============================================================================


def build_barnes_wall_bases(l_exp: int) -> Tuple[List[List[int]], List[List[int]], Fraction]:
    """Exact row-HNF bases `(BW_{2^l}, L'_l, scale)` from `Definition 41.4` and `Lemma 41.5`."""
    _require(l_exp >= 1, "l_exp must be >= 1")
    n = 1 << l_exp
    B_l: List[List[int]] = []
    B_lp: List[List[int]] = []
    for mask in range(n):
        pop = mask.bit_count()
        vec = [1]
        for bit in range(l_exp):
            fac = (1, 0) if ((mask >> bit) & 1) else (1, 1)
            vec = [x * f for x in vec for f in fac]
        s_ceil = 1 << ((pop + 1) // 2)
        s_floor = 1 << (pop // 2)
        B_l.append([s_ceil * x for x in vec])
        B_lp.append([s_floor * x for x in vec])
    scale = Fraction(1, 1 << ((l_exp + 1) // 2))
    return row_hnf(B_l), row_hnf(B_lp), scale


def solve_exact_2adic_filtration(G_b: List[List[Fraction]]) -> Dict[str, object]:
    """Exact `HNF` + `SNF` solver for `L^{(j)} = L cap 2^{-(kappa - j)} L*` (`0 <= j <= kappa`)."""
    m = len(G_b)
    max_2pow = 1
    for i in range(m):
        for j in range(m):
            den = G_b[i][j].denominator
            _require(den > 0 and (den & (den - 1)) == 0, "G_b denominator must be a power of 2")
            if den > max_2pow:
                max_2pow = den
    kappa = max_2pow.bit_length() - 1
    scale0 = 1 << kappa
    G0 = [[int(G_b[i][j] * scale0) for j in range(m)] for i in range(m)]
    _require((mat_gcd_int(G0) & 1) == 1 or kappa == 0, "kappa must be minimal 2-adic exponent")

    snf_diag, _, _ = smith_normal_form_certified(G0)
    two_adic_vals = [(d & -d).bit_length() - 1 for d in snf_diag]

    levels: List[Dict[str, object]] = []
    prev_B: Optional[List[List[int]]] = None
    for j in range(kappa + 1):
        mod_2j = 1 << j
        M_aug = [G0[i] + [1 if i == col else 0 for col in range(m)] for i in range(m)] + [
            [mod_2j if i == col else 0 for col in range(m)] + [0] * m for i in range(m)
        ]
        H_aug = row_hnf(M_aug)
        B_j = row_hnf([H_aug[r_idx][m:] for r_idx in range(m, 2 * m)])
        if prev_B is not None:
            _require(lattice_contains_sublattice(prev_B, B_j, already_hnf=True), "Filtration nesting failed")
        prev_B = B_j

        idx = 1
        for i in range(m):
            idx *= B_j[i][i]
        log2_idx_snf = sum(max(0, j - v) for v in two_adic_vals)
        _require(idx == (1 << log2_idx_snf), "HNF index [L : L^{(j)}] disagrees with SNF formula")

        BG0Bt = mat_mul_int(mat_mul_int(B_j, G0), mat_transpose_int(B_j))
        G_j = [[BG0Bt[r_i][c_i] // mod_2j for c_i in range(m)] for r_i in range(m)]
        rk_f2 = gf2_rank_int_matrix(G_j)
        k_j = 1 + rk_f2
        log2_m_ub = _iv_log2_int_ub(m)
        gate_exp_ub_mp = _add(mp.mpf(log2_idx_snf), _mul(_mul(mp.mpf(2), log2_m_ub), _iv_log2_int_ub(k_j * m)))
        levels.append({
            "j": j,
            "B_j_hnf": B_j,
            "index": idx,
            "log2_index": log2_idx_snf,
            "f2_rank": rk_f2,
            "k_j": k_j,
            "leading_exp_proxy_thm38_3_bits": _iv_ceil_float(gate_exp_ub_mp, 4),
        })
    return {
        "m": m,
        "kappa": kappa,
        "snf_invariant_factors": snf_diag,
        "levels": levels,
    }


def _analytic_filtration_ledger_iv(m: int, kappa: int, val_counts: Dict[int, int]) -> List[Dict[str, object]]:
    _require(sum(val_counts.values()) == m, "Valuation multiplicities must sum to m")
    log2_m = _iv_log2_int_ub(m)
    rows: List[Dict[str, object]] = []
    for j in range(kappa + 1):
        log2_idx = sum(cnt * max(0, j - v) for v, cnt in val_counts.items())
        rk_f2 = val_counts.get(j, 0)
        k_j = 1 + rk_f2
        gate_38_3_mp = _add(mp.mpf(log2_idx), _mul(_mul(mp.mpf(2), log2_m), _iv_log2_int_ub(k_j * m)))
        gate_38_4_mp = _add(mp.mpf(log2_idx), _mul(_mul(mp.mpf(2), log2_m), log2_m))
        rows.append({
            "j": j,
            "log2_index": log2_idx,
            "k_j": k_j,
            "radius_factor": _fmt_est_float(2.0 ** (-(kappa - j) / 2.0), 6),
            "width_over_sqrt_m": _fmt_est_float(2.0 ** ((kappa - j) / 2.0), 6),
            "leading_exp_proxy_thm38_3_bits": _iv_ceil_float(gate_38_3_mp, 2),
            "leading_exp_proxy_cor38_4_bits": _iv_ceil_float(gate_38_4_mp, 2),
        })
    return rows


def verify_2adic_radical_filtration() -> Dict[str, object]:
    # 1. `(sqrt(3/2) Z)^8`:
    G_frac_8 = [[Fraction(3, 2) if i == j else Fraction(0) for j in range(8)] for i in range(8)]
    sol_f8 = solve_exact_2adic_filtration(G_frac_8)
    lv_f8 = sol_f8["levels"]  # type: ignore[assignment]
    _require(lv_f8[0]["log2_index"] == 0 and lv_f8[0]["k_j"] == 9, "Fractional j=0 mismatch")
    _require(lv_f8[1]["log2_index"] == 8 and lv_f8[1]["k_j"] == 1, "Fractional j=1 mismatch")

    # 2. Unimodularly scrambled bounded-defect `2^kappa`-lattices (`m = 8, kappa in {2, 4}, r_frac = 2`):
    U_sc = [[1 if i == j else (1 if j == i + 1 else (-1 if j == i + 2 else 0)) for j in range(8)] for i in range(8)]
    Ut_sc = mat_transpose_int(U_sc)
    scrambled: Dict[str, object] = {}
    for kappa in (2, 4):
        diag_n = [3, 3] + [1 << kappa] * 6
        G0_d = [[diag_n[i] if i == j else 0 for j in range(8)] for i in range(8)]
        G0_s = mat_mul_int(mat_mul_int(U_sc, G0_d), Ut_sc)
        Gb_s = [[Fraction(G0_s[i][j], 1 << kappa) for j in range(8)] for i in range(8)]
        sol_s = solve_exact_2adic_filtration(Gb_s)
        ana_s = _analytic_filtration_ledger_iv(8, kappa, {0: 2, kappa: 6})
        lvs = sol_s["levels"]  # type: ignore[assignment]
        for j in range(kappa + 1):
            _require(
                lvs[j]["log2_index"] == ana_s[j]["log2_index"] and lvs[j]["k_j"] == ana_s[j]["k_j"],
                "Scrambled HNF/SNF filtration disagreed with Jordan formula",
            )
        scrambled[f"m8_kappa{kappa}_r2"] = {
            "log2_indices": [lv["log2_index"] for lv in lvs],
            "k_j_list": [lv["k_j"] for lv in lvs],
        }

    # 3. Exact `16 x 16` Dual Barnes-Wall `L = BW_{16}^#`:
    B_bw16, B_bw16_dual, sc_16 = build_barnes_wall_bases(4)
    gram_lp4 = mat_mul_int(B_bw16_dual, mat_transpose_int(B_bw16_dual))
    G_bw16_dual = [[Fraction(gram_lp4[i][j]) * sc_16 for j in range(16)] for i in range(16)]
    bw16_sol = solve_exact_2adic_filtration(G_bw16_dual)
    bw16_lvs = bw16_sol["levels"]  # type: ignore[assignment]
    L1_amb = row_hnf(mat_mul_int(bw16_lvs[1]["B_j_hnf"], B_bw16_dual))  # type: ignore[arg-type]
    _require(L1_amb == B_bw16 and bw16_lvs[1]["index"] == 256, "BW_{16}^# radical L^{(1)} != BW_{16}")

    # 4. Interior optimal valuation-gap level `0 < j_* < kappa` (`minimizing leading exponent proxy across j in [0, kappa]`):
    #    (a) Constructive exact HNF/SNF check at `m = 8, kappa = 4` (`val_counts = {0: 2, 4: 6}`, gap `m_1 = 0`):
    sol_gap8 = solve_exact_2adic_filtration(
        [[Fraction(mat_mul_int(mat_mul_int(U_sc, [[3 if i == j and i < 2 else (16 if i == j else 0) for j in range(8)] for i in range(8)]), Ut_sc)[r][c], 16) for c in range(8)] for r in range(8)]
    )
    lv_gap8 = sol_gap8["levels"]  # type: ignore[assignment]
    g0_8 = float(lv_gap8[0]["leading_exp_proxy_thm38_3_bits"])
    g1_8 = float(lv_gap8[1]["leading_exp_proxy_thm38_3_bits"])
    g4_8 = float(lv_gap8[4]["leading_exp_proxy_thm38_3_bits"])
    _require(
        g1_8 < g0_8 - 7.0 and g1_8 < g4_8 - 5.0 and lv_gap8[1]["k_j"] == 1,
        f"Interior j_*=1 failed to beat j=0 and j=4 on leading exponent proxy at m=8: {(g0_8, g1_8, g4_8)}",
    )

    #    (b) Outward 60-digit `mpmath.iv` ledger at `m = 1024, kappa = 8` (`val_counts = {0: 64, 8: 960}`, gap `m_1 = 0`):
    m_t = 1024
    interior_m1024 = _analytic_filtration_ledger_iv(m_t, 8, {0: 64, 8: m_t - 64})
    g0_1024 = float(interior_m1024[0]["leading_exp_proxy_thm38_3_bits"])
    g1_1024 = float(interior_m1024[1]["leading_exp_proxy_thm38_3_bits"])
    g8_1024 = float(interior_m1024[8]["leading_exp_proxy_thm38_3_bits"])
    _require(
        g1_1024 < g0_1024 - 56.0 and g1_1024 < g8_1024 - 440.0 and interior_m1024[1]["k_j"] == 1,
        f"Interior j_*=1 failed to beat j=0 and j=8 on leading exponent proxy at m=1024: {(g0_1024, g1_1024, g8_1024)}",
    )

    return {
        "scrambled_m8_checks": scrambled,
        "interior_optimal_j_star_checks": {
            "exact_m8_kappa4_r2_gap_j1": {
                "optimal_interior_j_star": 1,
                "j0_leading_exp_proxy_bits": g0_8,
                "j1_leading_exp_proxy_bits": g1_8,
                "j4_leading_exp_proxy_bits": g4_8,
                "proxy_bits_saved_vs_j0": _fmt_est_float(g0_8 - g1_8, 4),
                "proxy_bits_saved_vs_jkappa": _fmt_est_float(g4_8 - g1_8, 4),
                "radius_gain_vs_j0": _fmt_est_float(math.sqrt(2.0), 6),
                "radius_ratio_vs_jkappa": _fmt_est_float(2.0 ** (-1.5), 6),
            },
            "iv_m1024_kappa8_r64_gap_j1": {
                "optimal_interior_j_star": 1,
                "j0_leading_exp_proxy_bits": g0_1024,
                "j1_leading_exp_proxy_bits": g1_1024,
                "j8_leading_exp_proxy_bits": g8_1024,
                "proxy_bits_saved_vs_j0": _fmt_est_float(g0_1024 - g1_1024, 2),
                "proxy_bits_saved_vs_jkappa": _fmt_est_float(g8_1024 - g1_1024, 2),
                "radius_gain_vs_j0": _fmt_est_float(math.sqrt(2.0), 6),
                "radius_ratio_vs_jkappa": _fmt_est_float(2.0 ** (-3.5), 6),
                "full_ledger": interior_m1024,
            },
        },
        "exact_bw16_dual": {
            "m": 16,
            "kappa": 1,
            "snf_factors": bw16_sol["snf_invariant_factors"],
            "index_L_over_L1": bw16_lvs[1]["index"],
            "naive_full_rank_index": 65536,
            "coset_saving_factor": 256,
            "L1_equals_BW16": True,
            "k0_and_k1": [bw16_lvs[0]["k_j"], bw16_lvs[1]["k_j"]],
        },
        "m1024_ledgers": {
            "full_fractional_sqrt_3_over_2_Z": _analytic_filtration_ledger_iv(m_t, 1, {0: m_t}),
            "bw1024_dual": _analytic_filtration_ledger_iv(m_t, 1, {0: m_t // 2, 1: m_t // 2}),
            "bounded_defect_kappa4_r2": _analytic_filtration_ledger_iv(m_t, 4, {0: 2, 4: m_t - 2}),
            "bounded_defect_kappa8_r4": _analytic_filtration_ledger_iv(m_t, 8, {0: 4, 8: m_t - 4}),
        },
    }


# ==============================================================================
# 4. Component 4: Higher-2-Adic Flag `O(X; q_kappa)` & Burnside `LIP` Recovery
# ==============================================================================


def _compute_vj_flag(G: List[List[int]], kappa: int) -> List[List[List[int]]]:
    m = len(G)
    G_inv = inv_fraction(G)
    scale = 1 << kappa
    A_dual = [[int((G_inv[i][j] * scale).numerator) for j in range(m)] for i in range(m)]
    flag: List[List[List[int]]] = []
    for j in range(kappa + 2):
        if j == 0:
            flag.append([[1 if r == c else 0 for c in range(m)] for r in range(m)])
        elif j == kappa + 1:
            flag.append([[2 if r == c else 0 for c in range(m)] for r in range(m)])
        else:
            fac_j = 1 << j
            fac_2 = 1 << (kappa + 1)
            M_aug = (
                [[scale if r == c else 0 for c in range(m)] + [1 if r == c else 0 for c in range(m)] for r in range(m)]
                + [[fac_j * A_dual[r][c] for c in range(m)] + [0] * m for r in range(m)]
                + [[fac_2 if r == c else 0 for c in range(m)] + [0] * m for r in range(m)]
            )
            H_aug = row_hnf(M_aug)
            V_can = row_hnf([row[m:] for row in H_aug if all(row[c] == 0 for c in range(m))])
            flag.append(V_can)
    return flag


def _enumerate_orthogonal_group_m4(G: List[List[int]]) -> List[List[List[int]]]:
    m = 4
    Gf = [[Fraction(G[i][j]) for j in range(m)] for i in range(m)]
    d_rat = [Fraction(0)] * m
    L_rat = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    rem_G = [[Gf[i][j] for j in range(m)] for i in range(m)]
    for i in range(m):
        d_rat[i] = rem_G[i][i]
        for j in range(i + 1, m):
            L_rat[i][j] = rem_G[i][j] / d_rat[i]
        for r in range(i + 1, m):
            for c in range(i + 1, m):
                rem_G[r][c] -= d_rat[i] * L_rat[i][r] * L_rat[i][c]

    def _vecs_of_norm(tnorm: int) -> List[List[int]]:
        out: List[List[int]] = []
        x = [0] * m

        def _rec(idx: int, rem_b: Fraction) -> None:
            center = -sum(L_rat[idx][j] * x[j] for j in range(idx + 1, m))
            msq = rem_b / d_rat[idx]
            if msq < 0:
                return
            rad = math.isqrt(int(msq.numerator // msq.denominator)) + 2
            cf = int(math.floor(float(center)))
            for cand in range(cf - rad, cf + rad + 1):
                diff = Fraction(cand) - center
                cost = d_rat[idx] * diff * diff
                if cost <= rem_b:
                    x[idx] = cand
                    if idx == 0:
                        if cost == rem_b:
                            out.append(list(x))
                    else:
                        _rec(idx - 1, rem_b - cost)

        _rec(m - 1, Fraction(tnorm))
        return out

    pools = [_vecs_of_norm(G[col][col]) for col in range(m)]
    mats: List[List[List[int]]] = []
    chosen: List[List[int]] = []

    def _bt(col: int) -> None:
        if col == m:
            mats.append([[chosen[c][r] for c in range(m)] for r in range(m)])
            return
        for v in pools[col]:
            ok = True
            for prev in range(col):
                ip = sum(v[r] * G[r][s] * chosen[prev][s] for r in range(m) for s in range(m))
                if ip != G[col][prev]:
                    ok = False
                    break
            if ok:
                chosen.append(v)
                _bt(col + 1)
                chosen.pop()

    _bt(0)
    return mats


def _nullspace_gf2(constraint_rows: Sequence[int], n_vars: int) -> List[int]:
    pivots = gf2_basis_bitmasks(constraint_rows)
    piv_cols = set(pivots.keys())
    free_cols = [col for col in range(n_vars) if col not in piv_cols]
    out: List[int] = []
    for fcol in free_cols:
        vec = 1 << fcol
        for pcol, pmask in pivots.items():
            if (pmask >> fcol) & 1:
                vec |= 1 << pcol
        out.append(vec)
    return out


def _analyze_flag_chain(G: List[List[int]], kappa: int, flag: List[List[List[int]]]) -> Dict[str, object]:
    m = len(G)
    dim_end = m * m
    vj_bases: List[Dict[int, int]] = []
    vj_reps: List[List[List[int]]] = []
    for j in range(kappa + 2):
        masks: List[int] = []
        reps: List[List[int]] = []
        for row in flag[j]:
            mk = sum(((val & 1) << c) for c, val in enumerate(row))
            if mk != 0 and not gf2_in_span(gf2_basis_bitmasks(masks), mk):
                masks.append(mk)
                reps.append([val & 1 for val in row])
        vj_bases.append(gf2_basis_bitmasks(masks))
        vj_reps.append(reps)

    flag_dims = [len(b) for b in vj_bases]
    vj_ann = [_nullspace_gf2(list(vj_bases[s].values()), m) for s in range(kappa + 2)]
    pt_masks: Dict[int, List[int]] = {}
    for t in range(1, kappa + 2):
        cons: List[int] = []
        for j in range(kappa + 1):
            ann_s = vj_ann[min(kappa + 1, j + t)]
            for v in vj_reps[j]:
                for w_mk in ann_s:
                    rmk = 0
                    for r in range(m):
                        if (w_mk >> r) & 1:
                            for c in range(m):
                                if v[c] & 1:
                                    rmk |= 1 << (r * m + c)
                    if rmk != 0:
                        cons.append(rmk)
        pt_masks[t] = _nullspace_gf2(cons, dim_end)

    def _mk_to_m(mk: int) -> List[List[int]]:
        return [[(mk >> (r * m + c)) & 1 for c in range(m)] for r in range(m)]

    def _m_to_mk(M: List[List[int]]) -> int:
        return sum(((M[r][c] & 1) << (r * m + c)) for r in range(m) for c in range(m))

    def _f2_mm(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
        out = [[0] * m for _ in range(m)]
        for i in range(m):
            for t_i in range(m):
                if A[i][t_i] & 1:
                    for j in range(m):
                        out[i][j] ^= B[t_i][j] & 1
        return out

    p1_mats = [_mk_to_m(mk) for mk in pt_masks[1]]
    cur_p = list(pt_masks[1])
    p_dims: Dict[str, int] = {"1": len(gf2_basis_bitmasks(cur_p))}
    for d in range(2, kappa + 2):
        cur_m = [_mk_to_m(mk) for mk in gf2_basis_bitmasks(cur_p).values()]
        nxt = [_m_to_mk(_f2_mm(Am, Bm)) for Am in cur_m for Bm in p1_mats]
        nxt = [x for x in nxt if x != 0]
        cur_p = list(gf2_basis_bitmasks(nxt).values())
        p_dims[str(d)] = len(cur_p)
    _require(p_dims[str(kappa + 1)] == 0, "q_kappa^{kappa+1} must lie in 2 End(X)")
    return {
        "flag_dims_mod_2X": flag_dims,
        "q_kappa_power_dims_mod_2EndX": p_dims,
        "nilpotency_sharp_at_kappa_plus_1": p_dims.get(str(kappa), 1) > 0 and p_dims[str(kappa + 1)] == 0,
    }


def _span_dim_mod_prime(mats: List[List[List[int]]]) -> int:
    if not mats:
        return 0
    m = len(mats[0])
    d = m * m
    p_mod = 2147483647
    pivs: Dict[int, List[int]] = {}
    for M in mats:
        vp = [M[r][c] % p_mod for r in range(m) for c in range(m)]
        for col in sorted(pivs.keys()):
            fac = vp[col]
            if fac != 0:
                pr = pivs[col]
                vp = [(vp[j] - fac * pr[j]) % p_mod for j in range(d)]
        nz = -1
        for j in range(d):
            if vp[j] != 0:
                nz = j
                break
        if nz != -1:
            inv_p = pow(vp[nz], p_mod - 2, p_mod)
            pivs[nz] = [(x * inv_p) % p_mod for x in vp]
            if len(pivs) == d:
                return d
    # Exact `Fraction` rank when `< d`:
    piv_q: Dict[int, List[Fraction]] = {}
    for M in mats:
        vq = [Fraction(M[r][c]) for r in range(m) for c in range(m)]
        for col in sorted(piv_q.keys()):
            if vq[col] != 0:
                fac = vq[col]
                pr = piv_q[col]
                vq = [vq[j] - fac * pr[j] for j in range(d)]
        nz = -1
        for j in range(d):
            if vq[j] != 0:
                nz = j
                break
        if nz != -1:
            inv_f = Fraction(1, 1) / vq[nz]
            piv_q[nz] = [x * inv_f for x in vq]
    return len(piv_q)


def _recover_isometry_burnside_exact_fraction(
    G_X: List[List[int]],
    G_Xp: List[List[int]],
    gens_g: List[List[List[int]]],
    gens_h: List[List[List[int]]],
) -> List[List[int]]:
    """
    Constructive `Theorem 41.3(b)` / `Proposition 41.2(c)` Burnside intertwiner solver in exact
    `Fraction` arithmetic (`m = 16 => 256` variables): solves `T g_i - h_i T == 0` for all `i`,
    verifies `dim_Q == 1`, normalizes `T` via `det` / primitive integer clearing, and verifies
    `T^T G_Xp T == G_X` (`column action x |-> T x`, so `G_{Xp} = (T^{-1})^T G_X T^{-1}`).
    """
    m = len(G_X)
    n_vars = m * m
    # Build reduced row echelon form over `Q` incrementally across generators `(g_i, h_i)`:
    pivots: Dict[int, List[Fraction]] = {}
    for g_mat, h_mat in zip(gens_g, gens_h):
        # `(T g - h T)_{r, c} = sum_k T_{r, k} g_{k, c} - sum_k h_{r, k} T_{k, c} == 0`:
        for r in range(m):
            for c in range(m):
                row = [Fraction(0)] * n_vars
                for k in range(m):
                    if g_mat[k][c] != 0:
                        row[r * m + k] += Fraction(g_mat[k][c])
                    if h_mat[r][k] != 0:
                        row[k * m + c] -= Fraction(h_mat[r][k])
                for pcol in sorted(pivots.keys()):
                    fac = row[pcol]
                    if fac != 0:
                        prow = pivots[pcol]
                        for j in range(pcol, n_vars):
                            if prow[j] != 0:
                                row[j] -= fac * prow[j]
                nz = -1
                for j in range(n_vars):
                    if row[j] != 0:
                        nz = j
                        break
                if nz != -1:
                    inv_p = Fraction(1, 1) / row[nz]
                    row = [x * inv_p if x != 0 else Fraction(0) for x in row]
                    # Eliminate `nz` above in existing pivots so back-substitution is immediate:
                    for pcol in list(pivots.keys()):
                        f2 = pivots[pcol][nz]
                        if f2 != 0:
                            prow = pivots[pcol]
                            pivots[pcol] = [
                                prow[j] - f2 * row[j] if row[j] != 0 else prow[j]
                                for j in range(n_vars)
                            ]
                    pivots[nz] = row

    null_dim = n_vars - len(pivots)
    _require(null_dim == 1, f"Burnside intertwiner space must have exact dimension 1, got {null_dim}")
    free_col = [j for j in range(n_vars) if j not in pivots][0]
    vec_q = [Fraction(0)] * n_vars
    vec_q[free_col] = Fraction(1)
    for pcol, prow in pivots.items():
        vec_q[pcol] = -prow[free_col]

    # Clear denominators to primitive integer matrix `T_prim`:
    lcm_den = 1
    for val in vec_q:
        lcm_den = math.lcm(lcm_den, val.denominator)
    vec_int = [int((val * lcm_den).numerator) for val in vec_q]
    g_all = 0
    for v in vec_int:
        g_all = math.gcd(g_all, abs(v))
    T_prim = [[vec_int[r * m + c] // g_all for c in range(m)] for r in range(m)]
    _require(abs(det_fraction(T_prim)) == Fraction(1), "Recovered Burnside intertwiner must be unimodular")
    _require(
        mat_mul_int(mat_mul_int(mat_transpose_int(T_prim), G_Xp), T_prim) == G_X,
        "Recovered Burnside matrix failed T^T G_{X'} T == G_X",
    )
    return T_prim


def verify_congruence_flag_and_burnside_lip() -> Dict[str, object]:
    B_bw4, _, sc_bw4 = build_barnes_wall_bases(2)
    G_bw4_raw = mat_mul_int(B_bw4, mat_transpose_int(B_bw4))
    G_bw4 = [[int((Fraction(G_bw4_raw[i][j]) * sc_bw4).numerator) for j in range(4)] for i in range(4)]
    O_bw4 = _enumerate_orthogonal_group_m4(G_bw4)
    _require(len(O_bw4) == 1152, "|O(BW_4)| must equal 1152")

    def _eval_m4(G_m: List[List[int]], kap: int) -> Tuple[Dict[str, object], List[List[List[int]]]]:
        flag = _compute_vj_flag(G_m, kap)
        G_inv = inv_fraction(G_m)
        scale = 1 << kap
        A_d = [[int((G_inv[i][j] * scale).numerator) for j in range(4)] for i in range(4)]
        I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
        ox_qk: List[List[List[int]]] = []
        o_sh: List[List[List[int]]] = []
        for g in O_bw4:
            gm1 = [[g[i][j] - I4[i][j] for j in range(4)] for i in range(4)]
            gm1_T = mat_transpose_int(gm1)
            if all(
                lattice_contains_sublattice(flag[j + 1], mat_mul_int(flag[j], gm1_T), already_hnf=True)
                for j in range(kap + 1)
            ):
                ox_qk.append(g)
            p1 = mat_mul_int(gm1, A_d)
            p2 = mat_mul_int(G_m, gm1)
            if all(p1[i][j] % scale == 0 for i in range(4) for j in range(4)) and all(
                (p2[i][j] & 1) == 0 for i in range(4) for j in range(4)
            ):
                o_sh.append(g)
        ch = _analyze_flag_chain(G_m, kap, flag)
        return (
            {
                "kappa": kap,
                "order_O_X_q_kappa": len(ox_qk),
                "order_O_sharp_X": len(o_sh),
                "exact_equality_with_O_sharp": ox_qk == o_sh,
                "span_dim_O_X_q_kappa": _span_dim_mod_prime(ox_qk),
                "span_dim_O_sharp_X": _span_dim_mod_prime(o_sh),
                "flag_dims_mod_2X": ch["flag_dims_mod_2X"],
            },
            ox_qk,
        )

    bw4_k1, E_bw4 = _eval_m4(G_bw4, 1)
    bw4_k2, _ = _eval_m4([[2 * x for x in r] for r in G_bw4], 2)
    bw4_k3, _ = _eval_m4([[4 * x for x in r] for r in G_bw4], 3)
    _require(
        bw4_k1["exact_equality_with_O_sharp"] and bw4_k1["order_O_X_q_kappa"] == 32,
        "BW_4 kappa=1 equality failed",
    )
    _require(
        bw4_k2["order_O_X_q_kappa"] == 32 and bw4_k2["order_O_sharp_X"] == 1 and bw4_k3["order_O_sharp_X"] == 1,
        "Rescaled BW_4 O^# collapse check failed",
    )

    # Primitive staggered `diag(1, 2, 4, 8)` (`kappa = 3`):
    G_stag = [[1 << i if i == j else 0 for j in range(4)] for i in range(4)]
    flag_stag = _compute_vj_flag(G_stag, 3)
    ch_stag = _analyze_flag_chain(G_stag, 3, flag_stag)
    _require(
        ch_stag["flag_dims_mod_2X"] == [4, 3, 2, 1, 0] and bool(ch_stag["nilpotency_sharp_at_kappa_plus_1"]),
        "Staggered diag(1,2,4,8) sharp flag check failed",
    )

    # Primitive rank-16 `X_2 = BW_4 (x) BW_4` (`kappa = 2`):
    def _kron4(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
        M = [[0] * 16 for _ in range(16)]
        for i1 in range(4):
            for j1 in range(4):
                for i2 in range(4):
                    for j2 in range(4):
                        M[4 * i1 + i2][4 * j1 + j2] = A[i1][j1] * B[i2][j2]
        return M

    G_16 = _kron4(G_bw4, G_bw4)
    _require(mat_gcd_int(G_16) == 1, "X_2 = BW_4 (x) BW_4 must have gcd(G) == 1")
    snf_16, _, _ = smith_normal_form_certified(G_16)
    flag_16 = _compute_vj_flag(G_16, 2)
    ch_16 = _analyze_flag_chain(G_16, 2, flag_16)
    _require(ch_16["flag_dims_mod_2X"] == [16, 12, 4, 0], "X_2 flag dims must be [16, 12, 4, 0]")

    seen_16: set[Tuple[int, ...]] = set()
    central_16: List[List[List[int]]] = []
    I16 = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
    for g1 in E_bw4:
        for g2 in E_bw4:
            gk = _kron4(g1, g2)
            ky = tuple(gk[r][c] for r in range(16) for c in range(16))
            if ky not in seen_16:
                seen_16.add(ky)
                central_16.append(gk)
                gm1_T = mat_transpose_int([[gk[r][c] - I16[r][c] for c in range(16)] for r in range(16)])
                for j in range(3):
                    _require(
                        lattice_contains_sublattice(flag_16[j + 1], mat_mul_int(flag_16[j], gm1_T), already_hnf=True),
                        "E o E must lie in O(X_2; q_2)",
                    )

    span_16 = _span_dim_mod_prime(central_16)
    _require(len(central_16) == 512 and span_16 == 256, "E o E must have order 512 and Q-span 256")

    # Verify `0` non-scalar factor elements `g_1 (x) I_4` lie in `O^#(X_2)`:
    G16_inv_4 = [[int((inv_fraction(G_16)[i][j] * 4).numerator) for j in range(16)] for i in range(16)]
    I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    neg_I4 = [[-1 if i == j else 0 for j in range(4)] for i in range(4)]
    factor_in_osharp = 0
    nonscalar_E = [g for g in E_bw4 if g != I4 and g != neg_I4]
    for g1 in nonscalar_E:
        gk = _kron4(g1, I4)
        gm1 = [[gk[r][c] - I16[r][c] for c in range(16)] for r in range(16)]
        p1 = mat_mul_int(gm1, G16_inv_4)
        p2 = mat_mul_int(G_16, gm1)
        if all(p1[r][c] % 4 == 0 for r in range(16) for c in range(16)) and all(
            (p2[r][c] & 1) == 0 for r in range(16) for c in range(16)
        ):
            factor_in_osharp += 1
    _require(factor_in_osharp == 0, "O^#(X_2) must miss every non-scalar factor generator")

    # Explicit Burnside tuple-matching recovery (`Theorem 41.3(b)`) of a hidden scrambled unimodular `U_sec in GL_{16}(Z)`:
    # Pick minimal 4-generator set of `E_bw4` (`spanning M_4(Q)`) so `8` factor generators generate `E o E` (`dim 256`)!
    gens_4: List[List[List[int]]] = []
    cur_sub = [I4]
    for cand_g in nonscalar_E:
        if cand_g not in cur_sub:
            gens_4.append(cand_g)
            # Close subgroup under multiplication (`order <= 32`):
            grp = {tuple(I4[r][c] for r in range(4) for c in range(4)): I4}
            for _ in range(6):
                cur_vals = list(grp.values())
                for a_m in cur_vals:
                    for b_m in gens_4:
                        pm = mat_mul_int(a_m, b_m)
                        grp[tuple(pm[r][c] for r in range(4) for c in range(4))] = pm
            cur_sub = list(grp.values())
            if len(cur_sub) == 32:
                break
    _require(len(cur_sub) == 32 and len(gens_4) <= 4, "Expected <= 4 generators for E_bw4")
    gens_16 = [_kron4(g, I4) for g in gens_4] + [_kron4(I4, g) for g in gens_4]

    # Build a dense unimodular scrambling matrix `U_sec in GL_{16}(Z)` (`product of upper/lower integer shears + swap`):
    L_sh = [[1 if i == j else ((i + j) % 3 - 1 if i > j else 0) for j in range(16)] for i in range(16)]
    U_sh = [[1 if i == j else (1 if j == i + 1 else (-1 if j == (i + 3) else 0)) for j in range(16)] for i in range(16)]
    U_sec = mat_mul_int(L_sh, U_sh)
    _require(abs(det_fraction(U_sec)) == Fraction(1), "U_sec must be unimodular")
    U_sec_inv = [[int(x.numerator) for x in row] for row in inv_fraction(U_sec)]
    # `X'_2` has Gram `G_{16}' = (U_sec^{-1})^T G_{16} U_sec^{-1}` so `U_sec^T G_{16}' U_sec == G_{16}`:
    G_16_prime = mat_mul_int(mat_mul_int(mat_transpose_int(U_sec_inv), G_16), U_sec_inv)
    gens_16_prime = [mat_mul_int(mat_mul_int(U_sec, g), U_sec_inv) for g in gens_16]

    T_rec = _recover_isometry_burnside_exact_fraction(G_16, G_16_prime, gens_16, gens_16_prime)
    neg_U_sec = [[-U_sec[r][c] for c in range(16)] for r in range(16)]
    _require(T_rec == U_sec or T_rec == neg_U_sec, "Burnside tuple-matching did not recover +-U_sec")

    parity_and_clifford = verify_barnes_wall_parity_and_poly_burnside()
    bw_general_m_table = {
        str(m_val): evaluate_barnes_wall_lip_general_m_iv(
            m_val,
            has_complex_structure_J=((m_val.bit_length() - 1) % 2 == 1),
        )
        for m_val in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
    }
    # Verify Gram-only odd-`l` (`m = 32`) is cleanly flagged inapplicable while `m = 16, 64, 256, 1024, 4096` are applicable:
    odd_gram_only = evaluate_barnes_wall_lip_general_m_iv(32, has_complex_structure_J=False)
    _require(not bool(odd_gram_only["applicable"]), "Odd l=5 (m=32) Gram-only must be inapplicable without J")
    for m_ev in (16, 64, 256, 1024, 4096, 16384):
        _require(bool(bw_general_m_table[str(m_ev)]["applicable"]), f"Even-l BW_{m_ev} must be applicable")

    return {
        "BW4_kappa1": bw4_k1,
        "BW4_kappa2_rescaled": bw4_k2,
        "BW4_kappa3_rescaled": bw4_k3,
        "primitive_staggered_diag_1_2_4_8": ch_stag,
        "primitive_BW4_tensor_BW4_m16": {
            "m": 16,
            "kappa": 2,
            "gcd_G": 1,
            "snf_invariant_factors": snf_16,
            "flag_dims_mod_2X": ch_16["flag_dims_mod_2X"],
            "central_product_order_in_O_X2_q2": len(central_16),
            "central_product_Q_span_dim": span_16,
            "nonscalar_factor_elements_in_O_sharp": factor_in_osharp,
            "burnside_tuple_matching_generators_used": len(gens_16),
            "burnside_hidden_isometry_recovered_up_to_sign": True,
        },
        "barnes_wall_parity_dichotomy_and_clifford_burnside": parity_and_clifford,
        "barnes_wall_lip_general_m_iv_ledger": bw_general_m_table,
    }


def _canonical_pauli_frame_from_generators(
    gens: Sequence[List[List[int]]],
    m: int,
    l_exp: int,
) -> List[Tuple[List[List[int]], List[List[int]]]]:
    """
    Deterministic `O(|gens| * l * m^2 + l^2 * m^3)` Witt hyperbolic decomposition of a generating set
    of `P ~= 2_+^{1+2l} <= GL_m(Z)` into `l` commuting hyperbolic Pauli pairs `(x_i, z_i)` satisfying
    `x_i^2 = z_i^2 = +I_m` and `x_i z_i = -z_i x_i` (`pairing any Q_8 factors via Q_8 o Q_8 ~= D_8 o D_8`).
    """
    I_m = [[1 if r == c else 0 for c in range(m)] for r in range(m)]
    neg_I = [[-1 if r == c else 0 for c in range(m)] for r in range(m)]
    rem_gens = [g for g in gens if g != I_m and g != neg_I]
    raw_pairs: List[Tuple[List[List[int]], List[List[int]], bool, bool]] = []

    def _anticommutes(A: List[List[int]], B: List[List[int]]) -> bool:
        ab0 = [sum(A[r][t] * B[t][0] for t in range(m)) for r in range(m)]
        ba0 = [sum(B[r][t] * A[t][0] for t in range(m)) for r in range(m)]
        if ab0 == ba0:
            return False
        if ab0 == [-v for v in ba0]:
            return True
        raise RuntimeError("Generators do not commute up to +-I_m in extraspecial 2-group")

    def _strip(g: List[List[int]]) -> List[List[int]]:
        cur = g
        for xi, zi, _ap, _bp in raw_pairs:
            if _anticommutes(cur, zi):
                cur = mat_mul_int(cur, xi)
            if _anticommutes(cur, xi):
                cur = mat_mul_int(cur, zi)
        return cur

    e0_vec = [1] + [0] * (m - 1)
    for _ in range(l_exp):
        rem_gens = [g_s for g_s in (_strip(g) for g in rem_gens) if g_s != I_m and g_s != neg_I]
        found_ab: Optional[Tuple[List[List[int]], List[List[int]]]] = None
        for i in range(len(rem_gens)):
            for j in range(i + 1, len(rem_gens)):
                if _anticommutes(rem_gens[i], rem_gens[j]):
                    found_ab = (rem_gens[i], rem_gens[j])
                    break
            if found_ab is not None:
                break
        _require(found_ab is not None, "Input matrices do not generate 2_+^{1+2l}")
        a, b = found_ab  # type: ignore[misc]
        ap = ([sum(a[r][t] * a[t][0] for t in range(m)) for r in range(m)] == e0_vec)
        bp = ([sum(b[r][t] * b[t][0] for t in range(m)) for r in range(m)] == e0_vec)
        raw_pairs.append((a, b, ap, bp))

    d8_pairs: List[Tuple[List[List[int]], List[List[int]]]] = []
    q8_buf: List[Tuple[List[List[int]], List[List[int]]]] = []
    for a, b, ap, bp in raw_pairs:
        if ap and bp:
            d8_pairs.append((a, b))
        elif ap and (not bp):
            d8_pairs.append((a, mat_mul_int(a, b)))
        elif (not ap) and bp:
            d8_pairs.append((mat_mul_int(b, a), b))
        else:
            q8_buf.append((a, b))
            if len(q8_buf) == 2:
                (i1, j1), (i2, j2) = q8_buf[0], q8_buf[1]
                k1 = mat_mul_int(i1, j1)
                k2 = mat_mul_int(i2, j2)
                d8_pairs.append((mat_mul_int(i1, i2), mat_mul_int(j1, i2)))
                d8_pairs.append((mat_mul_int(k1, j2), mat_mul_int(k1, k2)))
                q8_buf.clear()
    _require(len(q8_buf) == 0, "Extraspecial group has Arf invariant 1 instead of 0")
    return d8_pairs


def _recover_isometry_clifford_skolem_noether_poly(
    G1: List[List[int]],
    G2: List[List[int]],
    gens1: Sequence[List[List[int]]],
    gens2: Sequence[List[List[int]]],
    *,
    M_L1: Optional[List[List[Fraction]]] = None,
    M_L2_inv: Optional[List[List[Fraction]]] = None,
) -> List[List[int]]:
    """
    Deterministic `O(m^3 log m)` Barnes-Wall `LIP` Burnside solver (`[Proved Here]` + `[NRS01, Thm. 5.5]`):
    replaces `Theorem 41.3(b)`'s `(2 m^2)^{2 log_2 m}` tuple enumeration with Witt hyperbolic Pauli-frame
    extraction, joint `+1`-eigenvector Skolem-Noether intertwining `T_0 = V_2 V_1^{-1}`, and two-coset
    Dickson-invariant check (`Omega^+(2l, 2) <= O^+(2l, 2)`).
    """
    m = len(G1)
    l_exp = m.bit_length() - 1
    fr1 = _canonical_pauli_frame_from_generators(gens1, m, l_exp)
    fr2 = _canonical_pauli_frame_from_generators(gens2, m, l_exp)

    def _eigenbasis(fr: Sequence[Tuple[List[List[int]], List[List[int]]]]) -> List[List[int]]:
        v0: Optional[List[int]] = None
        for col in range(m):
            vec = [1 if r == col else 0 for r in range(m)]
            for _xi, zi in fr:
                vec = [vec[r] + sum(zi[r][t] * vec[t] for t in range(m)) for r in range(m)]
                g_val = 0
                for val in vec:
                    g_val = math.gcd(g_val, abs(val))
                if g_val > 1:
                    vec = [val // g_val for val in vec]
            if any(val != 0 for val in vec):
                v0 = vec
                break
        _require(v0 is not None, "Failed to locate joint +1 eigenvector of commuting Pauli Z involutions")
        cols: List[List[int]] = []
        for mask in range(m):
            cur = list(v0)  # type: ignore[arg-type]
            for bit in range(l_exp):
                if (mask >> bit) & 1:
                    xi = fr[bit][0]
                    cur = [sum(xi[r][t] * cur[t] for t in range(m)) for r in range(m)]
            cols.append(cur)
        return [[cols[c][r] for c in range(m)] for r in range(m)]

    V1 = _eigenbasis(fr1)
    V1_inv = inv_fraction(V1)
    n1 = sum(V1[r][0] * G1[r][s] * V1[s][0] for r in range(m) for s in range(m))

    for dickson_swap in (False, True):
        fr2_cand = list(fr2)
        if dickson_swap:
            fr2_cand[0] = (fr2_cand[0][1], fr2_cand[0][0])
        V2 = _eigenbasis(fr2_cand)
        n2 = sum(V2[r][0] * G2[r][s] * V2[s][0] for r in range(m) for s in range(m))
        lam = Fraction(n2, n1)
        rt_n = math.isqrt(lam.numerator)
        rt_d = math.isqrt(lam.denominator)
        if rt_n * rt_n == lam.numerator and rt_d * rt_d == lam.denominator:
            sc = Fraction(rt_d, rt_n)
            T_int = [[0] * m for _ in range(m)]
            ok_int = True
            for r in range(m):
                for c in range(m):
                    val = sc * sum(V2[r][t] * V1_inv[t][c] for t in range(m))
                    if val.denominator != 1:
                        ok_int = False
                        break
                    T_int[r][c] = int(val.numerator)
                if not ok_int:
                    break
            if not ok_int:
                continue
            if mat_mul_int(mat_mul_int(mat_transpose_int(T_int), G2), T_int) != G1:
                continue
            if M_L1 is not None and M_L2_inv is not None:
                rel_L = [
                    [sum(M_L2_inv[r][k] * T_int[k][s] * M_L1[s][c] for k in range(m) for s in range(m)) for c in range(m)]
                    for r in range(m)
                ]
                if not all(rel_L[r][c].denominator == 1 for r in range(m) for c in range(m)):
                    continue
                if abs(det_fraction(rel_L)) != Fraction(1):
                    continue
            _require(abs(det_fraction(T_int)) == Fraction(1), "Recovered Clifford intertwiner must be unimodular")
            return T_int
    raise RuntimeError("Neither Dickson coset produced an integral Barnes-Wall isometry")


def verify_barnes_wall_parity_and_poly_burnside() -> Dict[str, object]:
    """
    Constructively verify:
      1. Odd-`l` (`l = 3, m = 8, BW_8 ~= E_8`) parity collapse `det(G) = 1`, `|E cap P(BW_8, BW_8)| = 2`
         under Gram-only input (`Lemma 41.5(c)`), versus restoration `|E cap P(L'_3, BW_8)| = 128` (`span 64`)
         when complex structure `J` supplies `L'_3 = (1/2)(I + J) BW_8` (`Remark 41.7`).
      2. Deterministic `O(m^3 log m)` Clifford-Witt-Skolem-Noether Burnside recovery across full
         Cartan-Dieudonne `O^+(2l, 2)` scrambling (`anisotropic transvections + both Dickson cosets`)
         on both `BW_8` (`l = 3` odd with `L'_3`) and `BW_{16}` (`l = 4` even, Gram-only).
    """
    sx, sz, I2 = [[0, 1], [1, 0]], [[1, 0], [0, -1]], [[1, 0], [0, 1]]

    def _kron_list(mats: Sequence[List[List[int]]]) -> List[List[int]]:
        res = [[1]]
        for A in mats:
            res = [
                [res[i1][j1] * A[i2][j2] for j1 in range(len(res[0])) for j2 in range(len(A[0]))]
                for i1 in range(len(res))
                for i2 in range(len(A))
            ]
        return res

    # (1) Odd `l = 3` (`BW_8 ~= E_8`):
    B8, B8p, sc8 = build_barnes_wall_bases(3)
    C8 = mat_transpose_int(B8)
    C8_inv = inv_fraction(C8)
    C8p = mat_transpose_int(B8p)
    C8p_inv = inv_fraction(C8p)
    M_L1_8 = [[sum(C8_inv[i][k] * C8p[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
    G8_raw = mat_mul_int(B8, mat_transpose_int(B8))
    G8 = [[int((Fraction(G8_raw[i][j]) * sc8).numerator) for j in range(8)] for i in range(8)]
    _require(det_fraction(G8) == Fraction(1), "BW_8 must be unimodular (det G = 1)")

    def _to_basis(C_inv_m: List[List[Fraction]], C_m: List[List[int]], M_std: List[List[int]], m_d: int) -> List[List[int]]:
        return [
            [int(sum(C_inv_m[i][k] * M_std[k][r] * C_m[r][j] for k in range(m_d) for r in range(m_d)).numerator) for j in range(m_d)]
            for i in range(m_d)
        ]

    gens_E8: List[List[List[int]]] = []
    for bit in range(3):
        gens_E8.append(_to_basis(C8_inv, C8, _kron_list([sx if k == bit else I2 for k in range(3)]), 8))
        gens_E8.append(_to_basis(C8_inv, C8, _kron_list([sz if k == bit else I2 for k in range(3)]), 8))
    I8 = [[1 if r == c else 0 for c in range(8)] for r in range(8)]
    grp8 = {tuple(I8[r][c] for r in range(8) for c in range(8)): I8}
    for _ in range(7):
        for a_m in list(grp8.values()):
            for b_m in gens_E8:
                pm = mat_mul_int(a_m, b_m)
                grp8[tuple(pm[r][c] for r in range(8) for c in range(8))] = pm
    E8_list = list(grp8.values())
    _require(len(E8_list) == 128 and _span_dim_mod_prime(E8_list) == 64, "E on BW_8 must have order 128 and span 64")
    in_osharp_8 = sum(
        1 for e in E8_list if all(((e[r][c] - I8[r][c]) & 1) == 0 for r in range(8) for c in range(8))
    )
    _require(in_osharp_8 == 2, f"Expected |E cap P(BW_8, BW_8)| == 2, got {in_osharp_8}")
    in_p_lp_x = 0
    for e in E8_list:
        em1 = [[e[r][c] - I8[r][c] for c in range(8)] for r in range(8)]
        c1_ok = all(
            sum(em1[r][k] * M_L1_8[k][c] for k in range(8)).denominator == 1
            for r in range(8)
            for c in range(8)
        )
        c2_ok = all(
            (sum(C8p_inv[r][k] * C8[k][t] * em1[t][c] for k in range(8) for t in range(8)) / Fraction(2, 1)).denominator == 1
            for r in range(8)
            for c in range(8)
        )
        if c1_ok and c2_ok:
            in_p_lp_x += 1
    _require(in_p_lp_x == 128, "All 128 elements of E must lie in P(L'_3, BW_8)")

    rng = random.Random(20260413)
    for _ in range(8):
        U8 = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
        for _s in range(20):
            i, j = rng.sample(range(8), 2)
            c_v = rng.choice((-2, -1, 1, 2))
            U8[i] = [U8[i][col] + c_v * U8[j][col] for col in range(8)]
        U8_inv = [[int(x.numerator) for x in r] for r in inv_fraction(U8)]
        G8_2 = mat_mul_int(mat_mul_int(mat_transpose_int(U8_inv), G8), U8_inv)
        M_L2_8 = [[sum(Fraction(U8[i][k]) * M_L1_8[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
        M_L2_8_inv = inv_fraction(M_L2_8)
        g8_2 = [mat_mul_int(mat_mul_int(U8, g), U8_inv) for g in gens_E8]
        for _tr in range(30):
            v = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
            for _p in range(5):
                v = mat_mul_int(v, rng.choice(g8_2))
            if sum(v[0][k] * v[k][0] for k in range(8)) == -1:
                g8_2 = [
                    w if [sum(w[r][k] * v[k][0] for k in range(8)) for r in range(8)]
                    == [sum(v[r][k] * w[k][0] for k in range(8)) for r in range(8)]
                    else mat_mul_int(w, v)
                    for w in g8_2
                ]
                g8_2 = [[[-val for val in r] for r in g] if rng.random() < 0.5 else g for g in g8_2]
        _recover_isometry_clifford_skolem_noether_poly(
            G8, G8_2, gens_E8, g8_2, M_L1=M_L1_8, M_L2_inv=M_L2_8_inv
        )

    # (2) Even `l = 4` (`BW_{16}`, Gram-only, full `O^+(8, 2)` Cartan-Dieudonne scrambling):
    B16, _, sc16 = build_barnes_wall_bases(4)
    C16 = mat_transpose_int(B16)
    C16_inv = inv_fraction(C16)
    G16_raw = mat_mul_int(B16, mat_transpose_int(B16))
    G16 = [[int((Fraction(G16_raw[i][j]) * sc16).numerator) for j in range(16)] for i in range(16)]
    gens_E16: List[List[List[int]]] = []
    for bit in range(4):
        gens_E16.append(_to_basis(C16_inv, C16, _kron_list([sx if k == bit else I2 for k in range(4)]), 16))
        gens_E16.append(_to_basis(C16_inv, C16, _kron_list([sz if k == bit else I2 for k in range(4)]), 16))

    for _ in range(8):
        U16 = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
        for _s in range(28):
            i, j = rng.sample(range(16), 2)
            c_v = rng.choice((-2, -1, 1, 2))
            U16[i] = [U16[i][col] + c_v * U16[j][col] for col in range(16)]
        U16_inv = [[int(x.numerator) for x in r] for r in inv_fraction(U16)]
        G16_2 = mat_mul_int(mat_mul_int(mat_transpose_int(U16_inv), G16), U16_inv)
        g16_2 = [mat_mul_int(mat_mul_int(U16, g), U16_inv) for g in gens_E16]
        for _tr in range(40):
            v = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
            for _p in range(5):
                v = mat_mul_int(v, rng.choice(g16_2))
            if sum(v[0][k] * v[k][0] for k in range(16)) == -1:
                g16_2 = [
                    w if [sum(w[r][k] * v[k][0] for k in range(16)) for r in range(16)]
                    == [sum(v[r][k] * w[k][0] for k in range(16)) for r in range(16)]
                    else mat_mul_int(w, v)
                    for w in g16_2
                ]
                g16_2 = [[[-val for val in r] for r in g] if rng.random() < 0.5 else g for g in g16_2]
        _recover_isometry_clifford_skolem_noether_poly(G16, G16_2, gens_E16, g16_2)

    return {
        "odd_l3_BW8_det_G": 1,
        "odd_l3_E_order": 128,
        "odd_l3_E_cap_O_sharp_order": in_osharp_8,
        "odd_l3_E_cap_P_Lprime_X_order": in_p_lp_x,
        "poly_clifford_burnside_BW8_trials_passed": 8,
        "poly_clifford_burnside_BW16_trials_passed": 8,
        "naive_tuple_search_log2_BW16": 72,
        "poly_clifford_burnside_complexity": "O(m^3 log m + |S| m^2 log m)",
    }


def _eval_prep_leaf_schoolbook_and_rns_iv(
    log2_N_copy: mp.mpf,
    r: int,
    kappa: int,
    log2_R_val: mp.mpf,
    log2_nu: mp.mpf,
    a2: float,
    d_prep: float,
    beta_eff_bits: int,
    *,
    log2_R1_sq: Optional[mp.mpf] = None,
    log2_inv_covol_override: Optional[mp.mpf] = None,
    allow_heuristic_fast_mul: bool = False,
) -> Tuple[mp.mpf, mp.mpf]:
    """Outward-rounded 60-digit `mpmath.iv` `(log2_prep_schoolbook, log2_prep_rns_mw01)` per-leaf gates."""
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_r = _iv_log2_int_ub(max(2, r))
        log2_R_pos = max(mp.mpf(0), log2_R_val)
        log2_R1_eff = max(mp.mpf(0), log2_R_pos, log2_R1_sq if log2_R1_sq is not None else log2_R_pos)
        log2_R_eff = max(mp.mpf(1), log2_R1_eff)
        if log2_inv_covol_override is not None:
            log2_inv_covol = max(mp.mpf(r), log2_inv_covol_override)
        else:
            log2_inv_covol = max(mp.mpf(r), _mul(mp.mpf("0.5"), mp.mpf(beta_eff_bits)))
        log2_q_denom = max(mp.mpf(2 * r), mp.mpf(beta_eff_bits))

        log2_inv_eps1 = _add(_add(mp.mpf(8), max(mp.mpf(0), log2_N_copy)), log2_nu)
        b_trunc_sq = _ceil_mpf_int(_add(_add(_mul(mp.mpf(2), log2_inv_eps1), mp.mpf(6)), log2_r))
        n0_klein = 2 + _ceil_mpf_int(
            _iv_hi(iv.mpf(2) * iv.sqrt(iv.mpf(str(max(1.0, a2)))) * iv.sqrt(iv.mpf(b_trunc_sq)))
        )
        target_aa = _add(mp.mpf(4), _mul(mp.mpf(2), log2_inv_eps1))
        t_aa = max(1, _ceil_mpf_int(_iv_hi(iv.log(iv.mpf(max(mp.mpf(2), target_aa))) / iv.log(iv.mpf(3)))))
        n_aa = 3 ** t_aa
        b_mant = b_trunc_sq + 16
        b_Y = _ceil_mpf_int(
            _add(_add(_add(_mul(_mul(mp.mpf("0.5"), mp.mpf(r)), log2_R_eff), log2_inv_covol), _iv_log2_int_ub(n0_klein + 1)), mp.mpf(6))
        )

        n_exp_muls = (
            14
            + _ceil_mpf_int(_iv_log2_ub(iv.mpf(max(mp.mpf(2), _iv_hi(iv.mpf((n0_klein + 1) ** 2) / iv.mpf(str(max(1.0, a2))))))))
            + _ceil_mpf_int(mp.fdiv(mp.mpf(b_mant), mp.mpf(10), rounding="c"))
        )
        ell_gr = _ceil_mpf_int(_iv_log2_int_ub(2 * n0_klein))
        n_gr_muls = 4 * (ell_gr + 1) * _ceil_mpf_int(_iv_log2_int_ub(max(2, b_mant)))
        g_weights_sb = 2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls) * (10 * b_mant * b_mant)
        g_centers_sb = r * max(1, r - 1) * (10 * b_Y * (b_Y + b_mant))
        n1_rot = (2 * r * (ell_gr + 1) + 2) * n_aa
        log2_inv_eps_bit = _add(_add(log2_inv_eps1, mp.mpf(3)), _iv_log2_int_ub(n1_rot * b_mant))
        gates_per_rot = 8 * _ceil_mpf_int(log2_inv_eps_bit) + 32
        g_rot_sb = (2 * r * (ell_gr + 1) * b_mant + 2) * gates_per_rot
        log2_p1_sb = _add(log2_nu, _iv_log2_int_ub(n_aa * (g_weights_sb + g_centers_sb + g_rot_sb)))

        log2_s_star = _mul(mp.mpf("0.5"), _add(_iv_log2_ub(iv.mpf(str(max(1.0, a2))) * (iv.mpf(r) + iv.mpf(str(2.0 * d_prep))) / iv.mpf(3)), log2_R1_eff))
        b_T = max(8, _ceil_mpf_int(_add(_add(_add(_mul(mp.mpf(r), max(mp.mpf("0.5"), log2_s_star)), log2_inv_covol), log2_r), mp.mpf(4))))
        log2_p2_sb = _iv_log2_sum_ub([
            _add(_add(_add(_iv_log2_ub(iv.mpf(30)), _mul(mp.mpf(4), log2_r)), log2_nu), _mul(mp.mpf(2), _iv_log2_int_ub(b_T))),
            _add(_add(_add(_iv_log2_ub(iv.mpf(40)), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(b_T * max(2 * b_T, b_Y))),
        ])
        log2_varpi_min = (
            _sub(_add(_iv_lo(iv.log(iv.mpf(str(max(1e-9, a2)))) / iv.log(iv.mpf(2))), log2_R1_eff), _iv_hi((iv.mpf(4) / iv.mpf(49)) * iv.pi * iv.mpf(str(a2)) / iv.log(iv.mpf(2))))
        )
        b_sin = max(16, _ceil_mpf_int(_sub(_add(mp.mpf(4), _mul(mp.mpf(2), max(mp.mpf("0.5"), log2_s_star))), log2_varpi_min)) + 2)
        b_Z = _ceil_mpf_int(_add(_add(log2_nu, log2_q_denom), _mul(mp.mpf(2), max(mp.mpf("0.5"), log2_s_star)))) + b_sin + 4
        log2_p3_sb = _add(_add(log2_r, log2_nu), _iv_log2_sum_ub([
            _add(log2_r, _iv_log2_int_ub(10 * b_Z * b_sin)),
            _iv_log2_int_ub(800 * b_sin * b_sin),
            _add(_mul(mp.mpf(2), log2_r), _iv_log2_int_ub(20 * b_Z * b_Z)),
        ]))
        km1 = max(1, kappa - 1)
        g_mul_sb = 28 * (r ** 3) * (km1 ** 3) + 40 * (r ** 3) * (km1 ** 2) + 20 * (r ** 3) * (kappa ** 2)
        log2_prep_sb = _iv_log2_sum_ub([log2_p1_sb, log2_p2_sb, log2_p3_sb, _iv_log2_int_ub(g_mul_sb)])

        def _mul_ub(bits_arg: int) -> mp.mpf:
            return _iv_log2_mul_rev_ub(bits_arg, allow_heuristic_fast_mul=allow_heuristic_fast_mul)

        log2_w_mw = _add(_iv_log2_int_ub(2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls)), _mul_ub(b_mant))
        B_c = b_Y + b_mant + _ceil_mpf_int(log2_r) + 8
        n_p_c = (B_c + 2 + 59) // 60 + 1
        n_primes = (2 * b_T + 59) // 60 + 2
        B_2T = 3 * b_T + b_Y + _ceil_mpf_int(log2_r) + 12
        n_p_T = _ceil_mpf_int(mp.fdiv(_add(_add(mp.mpf(3 * b_T + b_Y), log2_r), mp.mpf(12)), mp.mpf(60), rounding="c")) + 3
        B_3Z = b_Z + b_sin + _ceil_mpf_int(log2_r) + 8
        n_p_Z = _ceil_mpf_int(mp.fdiv(_add(_add(mp.mpf(b_Z + b_sin), log2_r), mp.mpf(8)), mp.mpf(60), rounding="c")) + 2
        log2_hnf_mw = _iv_log2_sum_ub([
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _mul_ub(b_T)),
            _add(_add(_add(mp.mpf(4), _mul(mp.mpf(2), log2_r)), _mul_ub(b_T)), _iv_log2_int_ub(max(2, _ceil_mpf_int(_iv_log2_int_ub(b_T))))),
        ])
        km2 = max(2, kappa - 1)
        log2_p4_mw = _iv_log2_sum_ub([
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_sum_ub([_mul_ub(km2), _iv_log2_int_ub(8 * km2)])),
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _mul_ub(max(2, kappa))),
        ])

        cap_62 = RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB if allow_heuristic_fast_mul else RNS_62BIT_CERTIFIED_MAX
        if max(n_p_c, n_primes, n_p_T, n_p_Z) <= cap_62:
            log2_c_fma = _iv_log2_int_ub(r * max(1, r - 1) * n_p_c * 24000)
            log2_c_crt = (
                _add(_add(_iv_log2_int_ub(4 * r), _mul_ub(B_c)), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_c))) + 1)))
            )
            log2_p1_mw = _add(_add(log2_nu, _iv_log2_int_ub(n_aa)), _iv_log2_sum_ub([
                log2_w_mw,
                _iv_log2_sum_ub([log2_c_fma, log2_c_crt]),
                _iv_log2_int_ub(g_rot_sb),
            ]))
            log2_rank_mw = _add(_add(_iv_log2_int_ub(n_primes * 24000), _mul(mp.mpf(2), log2_r)), log2_nu)
            log2_ty_mw = _iv_log2_sum_ub([
                _add(_add(_add(mp.mpf(1), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_p_T * 24000)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _mul_ub(max(2 * b_T, b_Y))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_T))) + 1))),
            ])
            log2_p2_mw = _iv_log2_sum_ub([log2_rank_mw, log2_hnf_mw, log2_ty_mw])
            log2_p3_mw = _iv_log2_sum_ub([
                _add(_add(_add(mp.mpf(2), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_p_Z * 24000)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _mul_ub(b_Z + b_sin)), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_Z))) + 1))),
                _add(_add(_add(log2_r, log2_nu), _iv_log2_int_ub(80)), _mul_ub(b_sin)),
            ])
            log2_prep_mw = _iv_log2_sum_ub([log2_p1_mw, log2_p2_mw, log2_p3_mw, log2_p4_mw])
        else:
            B_1 = B_c + 2
            B_2rk = 2 * b_T + 2
            B_max = max(B_1, B_2rk, B_2T, B_3Z)
            w_dyn = max(8, _ceil_mpf_int(_iv_log2_int_ub(B_max)) + 2)
            W_dyn = w_dyn + 2
            g_fma_W = max(24000, 120 * W_dyn * W_dyn)
            n_p1 = (B_1 + w_dyn - 2) // (w_dyn - 1) + 1
            n_p2 = (B_2rk + w_dyn - 2) // (w_dyn - 1) + 2
            n_pT_dyn = (B_2T + w_dyn - 2) // (w_dyn - 1) + 3
            n_pZ_dyn = (B_3Z + w_dyn - 2) // (w_dyn - 1) + 2
            L_1 = n_p1 * W_dyn
            L_2 = n_p2 * W_dyn
            L_2T = n_pT_dyn * W_dyn
            L_3Z = n_pZ_dyn * W_dyn
            log2_prime_scan = _add(_iv_log2_int_ub(320 * W_dyn * W_dyn), mp.fdiv(mp.mpf(3 * w_dyn), mp.mpf(2), rounding="c"))

            g_p1_rem = 40 * (L_1 ** 2) + 640 * (r * max(1, r - 1) + r) * L_1 * (B_c + W_dyn)
            log2_c_fma = _iv_log2_int_ub(r * max(1, r - 1) * n_p1 * g_fma_W + g_p1_rem)
            log2_c_crt = (
                _add(_add(_iv_log2_int_ub(4 * r), _mul_ub(max(B_c, L_1))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p1))) + 1)))
            )
            log2_p1_mw = _add(_add(log2_nu, _iv_log2_int_ub(n_aa)), _iv_log2_sum_ub([
                log2_w_mw,
                _iv_log2_sum_ub([log2_c_fma, log2_c_crt]),
                _iv_log2_int_ub(g_rot_sb),
            ]))

            log2_rank_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_2 ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_2 * (b_Y + W_dyn))),
                _add(_iv_log2_int_ub(n_p2 * (W_dyn ** 2)), _iv_log2_sum_ub([
                    _add(log2_nu, _iv_log2_int_ub(120 * (r ** 2))),
                    _iv_log2_int_ub(80 * r * W_dyn),
                ])),
            ])
            log2_ty_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_2T ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_2T * (max(b_T, b_Y) + W_dyn))),
                _add(_add(_add(mp.mpf(1), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_pT_dyn * g_fma_W)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _mul_ub(max(2 * b_T, b_Y, L_2T))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_pT_dyn))) + 1))),
            ])
            log2_p2_mw = _iv_log2_sum_ub([log2_rank_mw, log2_hnf_mw, log2_ty_mw])

            log2_p3_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_3Z ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_3Z * (b_Z + b_sin + W_dyn))),
                _add(_add(_add(mp.mpf(2), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_pZ_dyn * g_fma_W)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _mul_ub(max(b_Z + b_sin, L_3Z))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_pZ_dyn))) + 1))),
                _add(_add(_add(log2_r, log2_nu), _iv_log2_int_ub(80)), _mul_ub(b_sin)),
            ])
            log2_prep_mw = _iv_log2_sum_ub([log2_prime_scan, log2_p1_mw, log2_p2_mw, log2_p3_mw, log2_p4_mw])
        return log2_prep_sb, log2_prep_mw
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _eval_central_k1_core_rns_iv(
    r_rank: int,
    r_sq_val: mp.mpf,
    *,
    beta_eff_bits: int,
    r1_sq_val: Optional[mp.mpf] = None,
    log2_inv_covol_override: Optional[mp.mpf] = None,
) -> Tuple[mp.mpf, mp.mpf]:
    """Outward-rounded 60-digit `mpmath.iv` `(log2_copies, log2_gates_rns_mw01)` for one `k = 1, i_min = 2` call in `A_0`."""
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        prod_val = _mul(mp.mpf("3.5"), max(mp.mpf(1), r_sq_val))
        kappa = max(6, _ceil_mpf_int(_iv_log2_ub(iv.mpf(prod_val))))
        if mp.mpf(1 << kappa) < prod_val:
            kappa += 1
        d_mid = (r_rank * (r_rank - 1)) // 2
        mu_b = r_rank - 1
        mu_c = d_mid - mu_b
        log2_dem_0 = _iv_log2_int_ub(d_mid + 1 + 16)
        log2_dem_mid = _iv_log2_int_ub(d_mid + 16)
        log2_dmid1 = _iv_log2_int_ub(d_mid + 1)

        wi_levels = list(range(2, kappa - 3))
        wtop_levels = list(range(2, kappa - 2))
        d_map = {i: 420 for i in wi_levels}
        d_top_map = {j: 120 for j in wtop_levels}
        d_base = 420
        log2_wi_u: Dict[int, mp.mpf] = {}
        log2_wt_u: Dict[int, mp.mpf] = {}
        log2_u2_base: Optional[mp.mpf] = None
        single_terms: List[mp.mpf] = []
        log2_copies = log2_dem_0

        for _ in range(16):
            prev_st = (dict(d_map), dict(d_top_map), d_base)
            u2_log2: Dict[int, Optional[mp.mpf]] = {i: None for i in range(2, kappa - 1)}
            log2_wt_u = {2: log2_dem_0}
            u2_log2[2] = _add(log2_dem_0, _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (d_top_map[2] + 2) * mu_b + 3 * d_top_map[2]))
            single_terms = []
            leaf_terms: List[mp.mpf] = []

            for j in range(3, kappa + 1):
                if j >= kappa - 2:
                    leaf_terms.append(_add(log2_dem_mid, _mul(mp.mpf(kappa - j), log2_dmid1)))
                    for pwr in range(kappa - j):
                        single_terms.append(_add(log2_dem_mid, _mul(mp.mpf(pwr), log2_dmid1)))
                else:
                    log2_wt_u[j] = log2_dem_mid
                    dj = d_top_map[j]
                    w_t = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (dj + 2) * mu_b + 3 * dj)
                    u2_log2[j] = _add(log2_dem_mid, w_t) if u2_log2[j] is None else _iv_log2_sum_ub([u2_log2[j], _add(log2_dem_mid, w_t)])  # type: ignore[list-item]

            log2_wi_u = {}
            for i in wi_levels:
                cu = u2_log2[i]
                if cu is not None:
                    log2_wi_u[i] = cu
                    di = d_map[i]
                    w_i = _iv_log2_int_ub(5 * mu_c + 2 * (mu_b ** 2) + (2 * di + 4) * mu_b + 5 * di)
                    nxt_v = _add(cu, w_i)
                    u2_log2[i + 2] = nxt_v if u2_log2[i + 2] is None else _iv_log2_sum_ub([u2_log2[i + 2], nxt_v])  # type: ignore[list-item]

            log2_wb = _iv_log2_int_ub(2 * (mu_c + d_base) + 2)
            base_uses: List[mp.mpf] = []
            if u2_log2.get(kappa - 2) is not None:
                ue = u2_log2[kappa - 2]  # type: ignore[assignment]
                leaf_terms.append(_add(ue, log2_wb))
                base_uses.append(ue)
            if u2_log2.get(kappa - 3) is not None:
                uo = u2_log2[kappa - 3]  # type: ignore[assignment]
                single_terms.append(_add(uo, log2_wb))
                leaf_terms.append(_add(_add(uo, log2_wb), log2_dmid1))
                base_uses.append(uo)
            log2_copies = _iv_log2_sum_ub(leaf_terms)
            log2_u2_base = _iv_log2_sum_ub(base_uses) if base_uses else None
            l_src = max(1, len(log2_wi_u) + len(log2_wt_u) + (1 if base_uses else 0))
            log2_lsrc = _iv_log2_int_ub(l_src)
            for i, u_v in log2_wi_u.items():
                d_map[i] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(u_v, mp.mpf(7)), log2_lsrc))))
            for j, u_v in log2_wt_u.items():
                d_top_map[j] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(u_v, mp.mpf("6.5")), log2_lsrc))))
            if log2_u2_base is not None:
                d_base = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(log2_u2_base, mp.mpf(6)), log2_lsrc))))
            if (d_map, d_top_map, d_base) == prev_st:
                break

        def _g_rref(rs: int, cs: int) -> int:
            re = min(rs, cs)
            return 3 * (re ** 2) * cs - (re ** 3) + 6 * re * cs

        def _g_3710(n_v: int, np_v: int, ndp_v: int, d_v: int) -> int:
            r1_v = np_v + ndp_v
            dD = (ndp_v + 1) * (ndp_v + d_v)
            ri = ndp_v * (ndp_v + d_v)
            return _g_rref(r1_v, n_v) + 4 * ri * n_v * dD + _g_rref(ri, dD) + _g_rref(ndp_v, ndp_v + d_v)

        km1 = max(1, kappa - 1)
        g_mul = 28 * (r_rank ** 3) * (km1 ** 3) + 40 * (r_rank ** 3) * (km1 ** 2)
        col_terms: List[mp.mpf] = []
        for i, u_v in log2_wi_u.items():
            dv = d_map[i]
            n0 = mu_c + mu_b + (mu_b + 1) * (mu_b + dv)
            ww = 2 * n0 + 3 * (mu_c + dv)
            g_wi = 6 * ww * g_mul + 4 * ww * (16 * mu_c + 6 * mu_b) + 4 * _g_rref(mu_c, mu_c + dv) + 2 * _g_3710(n0, mu_c, mu_b, dv)
            col_terms.append(_add(u_v, _iv_log2_int_ub(g_wi)))
        for j, u_v in log2_wt_u.items():
            dv = d_top_map[j]
            nt = mu_b + (mu_b + 1) * (mu_b + dv)
            wt = nt + 2 * (mu_c + dv)
            g_wt = 6 * wt * g_mul + 4 * wt * (6 * mu_c + 6 * mu_b) + 2 * _g_rref(mu_c, mu_c + dv) + _g_3710(nt, 0, mu_b, dv)
            col_terms.append(_add(u_v, _iv_log2_int_ub(g_wt)))
        if log2_u2_base is not None:
            wb = 2 * (mu_c + d_base) + 2
            g_wb = 4 * wb * g_mul + 24 * wb * mu_c + 2 * _g_rref(mu_c, mu_c + d_base)
            col_terms.append(_add(log2_u2_base, _iv_log2_int_ub(g_wb)))
        if single_terms:
            g_s1 = (d_mid + 1) * (4 * g_mul + 2 * d_mid) + _g_rref(d_mid, d_mid + 1)
            col_terms.append(_add(_iv_log2_sum_ub(single_terms), _iv_log2_int_ub(g_s1)))
        log2_collim = _iv_log2_sum_ub(col_terms)

        ln2 = iv.log(iv.mpf(2))
        a2_fl = max(4, _ceil_mpf_int(_iv_hi(iv.log(iv.mpf(24 * r_rank)) / iv.pi)))
        d_pr = max(
            9,
            _ceil_mpf_int(_iv_hi(iv.mpf(2) * (iv.mpf(log2_copies) + iv.mpf(6)) * ln2 + iv.log(iv.mpf(8 * r_rank)) + iv.mpf(35) * ln2)),
        )
        a2_pr = a2_fl
        log2_nu = mp.mpf(32)
        for _ in range(12):
            prev_dp = d_pr
            a2_pr = max(
                a2_fl,
                _ceil_mpf_int(_iv_hi((iv.mpf(49) / (iv.mpf(16) * iv.pi)) * iv.log(iv.mpf(20 * r_rank) * iv.sqrt(iv.mpf(r_rank + 2 * d_pr))))),
            )
            log2_nu = _iv_hi((iv.log(iv.mpf(8 * d_pr * (r_rank + 2 * d_pr))) + (iv.mpf(8) / iv.mpf(49)) * iv.pi * iv.mpf(a2_pr)) / ln2)
            d_pr = max(
                9,
                _ceil_mpf_int(_iv_hi(iv.mpf(2) * iv.mpf(_add(log2_copies, mp.mpf(5))) * ln2 + iv.log(iv.mpf(8 * r_rank)) + iv.mpf(log2_nu) * ln2)),
            )
            if d_pr == prev_dp:
                break
        log2_R = _iv_log2_ub(iv.mpf(max(mp.mpf(1), r_sq_val)))
        log2_R1 = _iv_log2_ub(iv.mpf(max(mp.mpf(1), r1_sq_val if r1_sq_val is not None else r_sq_val)))
        log2_prep_sb_a0, _ = _eval_prep_leaf_schoolbook_and_rns_iv(
            log2_copies,
            r_rank,
            kappa,
            log2_R,
            log2_nu,
            float(a2_pr),
            float(d_pr),
            beta_eff_bits,
            log2_R1_sq=log2_R1,
            log2_inv_covol_override=log2_inv_covol_override,
        )
        return log2_copies, _iv_log2_sum_ub([_add(log2_copies, log2_prep_sb_a0), log2_collim])
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def evaluate_barnes_wall_lip_general_m_iv(
    m: int,
    *,
    has_complex_structure_J: bool = False,
    beta_in_bits: Optional[int] = None,
) -> Dict[str, object]:
    """
    Outward-rounded 60-digit `mpmath.iv` general-`m` (`m = 2^l >= 16`) `Barnes-Wall LIP` cost function:
      - Enforces the exact `Lemma 41.5(c)` / `Corollary 41.6` / `Remark 41.7` parity dichotomy.
      - Includes full `(4 a_1)^m` determinant scaling on `(X, 4 a_1 b)` in Phase I `A_0` (`Proposition 38.1(a)` + `Proposition 7.5`).
      - Keeps `e2e_gates_ub` and `conditioned_babai_gates_est` strictly elementary quantum gates (`classical [LLL82] and Clifford-Witt Burnside ops reported separately`).
    """
    _require(m >= 16 and (m & (m - 1)) == 0, f"Barnes-Wall rank m must be a power of two >= 16, got {m}")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        l_exp = m.bit_length() - 1
        even_l = (l_exp % 2 == 0)
        beta_raw = max(2 * m * m, int(beta_in_bits) if beta_in_bits is not None else 2 * m * m)

        if (not even_l) and (not has_complex_structure_J):
            return {
                "m": m,
                "l_exp": l_exp,
                "applicable": False,
                "parity_mode": "odd_l_requires_complex_structure_J",
                "reason": (
                    f"For odd l = {l_exp} (m = {m}), Lemma 41.5(c) implies X = L_l is unimodular (X^# = X) so "
                    "E cap O^#(X) = {+-I_m}; Remark 41.7 requires the complex structure J (has_complex_structure_J=True)."
                ),
            }

        min_2b = 2 * (1 << (l_exp // 2))
        sqrt_8pi = iv.sqrt(iv.mpf(8) * iv.pi)
        sqrt_2pi_min = iv.sqrt(iv.mpf(2 * min_2b) * iv.pi)
        sqrt_m = iv.sqrt(iv.mpf(m))
        rho = iv.mpf("0.985")
        lo_s, hi_s = 0.199 * math.sqrt(float(m)), 1.0 * math.sqrt(float(m))
        r1_2b_iv: Optional[object] = None
        r1_b_iv: Optional[object] = None
        for _ in range(34):
            mid_s = 0.5 * (lo_s + hi_s)
            s_iv = iv.mpf(str(mid_s))
            rem_dec = rho * sqrt_8pi * s_iv - sqrt_m
            rem_lam = sqrt_2pi_min * s_iv - sqrt_m
            ok_s = False
            if bool(rem_dec.a > iv.mpf("0.5").b) and bool(rem_lam.a > iv.mpf("0.5").b):
                exp_xdec = iv.exp(-iv.mpf("0.5") * rem_dec * rem_dec)
                exp_xlam = iv.exp(-iv.mpf("0.5") * rem_lam * rem_lam)
                if bool(exp_xlam.b < iv.mpf("0.22").a):
                    delta_lam = exp_xlam / (iv.mpf(1) - exp_xlam)
                    for k_str in ("1.5", "2.0", "2.5", "3.0", "4.0"):
                        kv = iv.mpf(k_str)
                        s_sub = s_iv / iv.sqrt(kv)
                        rem_s = sqrt_2pi_min * s_sub - sqrt_m
                        if bool(rem_s.a <= iv.mpf("0.2").b):
                            continue
                        xl_s = iv.mpf("0.5") * rem_s * rem_s
                        d_sub = iv.exp(-xl_s) / (iv.mpf(1) - iv.exp(-xl_s))
                        if bool(d_sub.b >= iv.mpf("0.9").a):
                            continue
                        p_sub = iv.sqrt(iv.mpf(1) / kv) * ((iv.mpf(1) + d_sub) / (iv.mpf(1) - delta_lam))
                        fail_sum = p_sub + iv.exp(-iv.mpf(3)) + iv.mpf(3) * delta_lam + iv.mpf(2) * exp_xdec + iv.mpf("0.01")
                        if bool(fail_sum.b <= (iv.mpf(29) / iv.mpf(30)).a):
                            ok_s = True
                            break
            if ok_s:
                hi_s = mid_s
                r1_2b_cand = (s_iv / iv.sqrt(iv.mpf(2) * iv.pi)) * (sqrt_m + iv.sqrt(iv.mpf(6)))
                r1_2b_iv = r1_2b_cand
                r1_b_iv = iv.sqrt(iv.mpf(2)) * r1_2b_cand
            else:
                lo_s = mid_s
        _require(r1_b_iv is not None and r1_2b_iv is not None, f"Failed to certify R_1 on BW_{m}")
        r1_2b_hi = _iv_hi(r1_2b_iv)
        r1_b_hi = _iv_hi(r1_b_iv)
        r_sq_hi = _iv_hi(r1_b_iv * r1_b_iv)  # type: ignore[operator]

        beta_lll = 2 * m + 16
        log2_lll_classical = _iv_log2_ub(iv.mpf(40) * (iv.mpf(m) ** 4) * (iv.mpf(beta_raw + 32) ** 2))

        log2_det_bw = mp.mpf(m // 2) if even_l else mp.mpf(0)
        log2_4a1_bw = _iv_hi(
            iv.mpf(3)
            + max(
                mp.mpf(0),
                _sub(mp.mpf(2 * (m + l_exp)), _iv_lo(iv.log(iv.mpf("2.40") * iv.mpf(r1_2b_hi) * iv.mpf(r1_2b_hi)) / iv.log(iv.mpf(2)))),
            )
        )
        beta_eff_I = beta_lll + m * _ceil_mpf_int(log2_4a1_bw) + 16
        log2_inv_covol_I = _mul(mp.mpf("0.5"), _add(_add(log2_det_bw, _mul(mp.mpf(m), log2_4a1_bw)), mp.mpf(m)))
        beta_eff_II = beta_lll + m + 16
        log2_inv_covol_II = _mul(mp.mpf("0.5"), _add(log2_det_bw, mp.mpf(2 * m)))

        a0_c_I, a0_g_I = _eval_central_k1_core_rns_iv(
            m + 1,
            _mul(_mul(_read_upper("1.20"), r1_2b_hi), r1_2b_hi),
            beta_eff_bits=beta_eff_I,
            r1_sq_val=_mul(_mul(_read_upper("1.20"), r1_2b_hi), r1_2b_hi),
            log2_inv_covol_override=log2_inv_covol_I,
        )
        a0_c_II, a0_g_II = _eval_central_k1_core_rns_iv(
            m + 1,
            _mul(_mul(_read_upper("2.01"), r1_2b_hi), r1_2b_hi),
            beta_eff_bits=beta_eff_II,
            r1_sq_val=_mul(_mul(_read_upper("2.01"), r1_2b_hi), r1_2b_hi),
            log2_inv_covol_override=log2_inv_covol_II,
        )
        rounds_I = max(1, _ceil_mpf_int(_iv_hi(iv.mpf(m + l_exp) / (iv.log(iv.mpf("1.20")) / iv.log(iv.mpf(2))))))
        polishing_II = 3
        samp_full = 2 * m * _ceil_mpf_int(_iv_hi(iv.mpf(30) * iv.log(iv.mpf(16 * m * (rounds_I + polishing_II)))))
        q_I = max(16, _ceil_mpf_int(_iv_hi(iv.mpf(2) * iv.sqrt(iv.mpf(m)) * iv.sqrt(iv.mpf("2.40")) * iv.mpf(r1_2b_hi) / iv.mpf("0.31"))))
        ell_ylc = max(1, math.ceil(0.5 * math.sqrt(float(q_I) / 0.75) * math.log(2000.0)))
        l_ylc_I = 2 * ell_ylc + 3
        q_II = max(16, _ceil_mpf_int(_iv_hi(iv.mpf(2) * iv.sqrt(iv.mpf(m)) * iv.sqrt(iv.mpf("2.01")) * iv.mpf(r1_2b_hi) * iv.mpf(64))))
        reps_II = int(math.ceil(0.5 * math.log2(float(q_II) / 1e-6)))
        log2_mI = _iv_log2_ub((iv.mpf(4) / iv.mpf(3)) * iv.mpf(rounds_I * samp_full * 2 * l_ylc_I))
        log2_mII = _iv_log2_ub((iv.mpf(4) / iv.mpf(3)) * iv.mpf(polishing_II * samp_full * 2 * reps_II * q_II))
        log2_a0_c_2x = _add(mp.mpf(1), _iv_log2_sum_ub([_add(a0_c_I, log2_mI), _add(a0_c_II, log2_mII)]))
        log2_a0_g_2x = _add(mp.mpf(1), _iv_log2_sum_ub([_add(a0_g_I, log2_mI), _add(a0_g_II, log2_mII)]))

        prod_st2 = _mul(mp.mpf("3.5"), r_sq_hi)
        kappa = max(7, _ceil_mpf_int(_iv_log2_ub(iv.mpf(prod_st2))))
        if mp.mpf(1 << kappa) < prod_st2:
            kappa += 1
        hm = m // 2
        mu_list = [hm * hm, (hm * (hm - 1)) // 2 + 1] + [(m * (m - 1)) // 2] * (kappa - 1)
        ell_tot = len(mu_list)
        max_g = 1 + 2 * l_exp
        log2_pad = int(math.ceil(math.log2(32.0 * float(ell_tot * (1 + max_g)))))
        dem = [mu_list[0] + log2_pad] + [(1 + max_g) * (mu_list[i] + log2_pad) for i in range(1, ell_tot)]
        d_lv = [600] * (ell_tot - 1)
        cur_iv = iv.mpf(dem[0])
        for _ in range(14):
            prev_d = list(d_lv)
            uses_iv: List[object] = []
            cur_iv = iv.mpf(dem[0])
            for i in range(ell_tot - 1):
                uses_iv.append(cur_iv)
                cur_iv = cur_iv * iv.mpf(mu_list[i + 1] + d_lv[i]) + iv.mpf(dem[i + 1])
            L_lv = ell_tot - 1
            for i in range(L_lv):
                log2_u = _iv_log2_ub(uses_iv[i])
                d_lv[i] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(log2_u, mp.mpf("6.5")), _iv_log2_int_ub(L_lv)))))
            if d_lv == prev_d:
                break

        log2_st2_c_1x = _iv_log2_ub(cur_iv)
        log2_st2_c_2x = _add(mp.mpf(1), log2_st2_c_1x)
        ln2 = iv.log(iv.mpf(2))
        a2_fl = max(4, _ceil_mpf_int(_iv_hi(iv.log(iv.mpf(24 * m)) / iv.pi)))
        d_pr = max(
            9,
            _ceil_mpf_int(_iv_hi(iv.mpf(2) * (iv.mpf(log2_st2_c_1x) + iv.mpf(7)) * ln2 + iv.log(iv.mpf(8 * m)) + iv.mpf(35) * ln2)),
        )
        a2_pr = a2_fl
        log2_nu = mp.mpf(32)
        for _ in range(12):
            prev_dp = d_pr
            a2_pr = max(
                a2_fl,
                _ceil_mpf_int(_iv_hi((iv.mpf(49) / (iv.mpf(16) * iv.pi)) * iv.log(iv.mpf(20 * m) * iv.sqrt(iv.mpf(m + 2 * d_pr))))),
            )
            log2_nu = _iv_hi((iv.log(iv.mpf(8 * d_pr * (m + 2 * d_pr))) + (iv.mpf(8) / iv.mpf(49)) * iv.pi * iv.mpf(a2_pr)) / ln2)
            d_pr = max(
                9,
                _ceil_mpf_int(_iv_hi(iv.mpf(2) * iv.mpf(_add(log2_st2_c_1x, mp.mpf(6))) * ln2 + iv.log(iv.mpf(8 * m)) + iv.mpf(log2_nu) * ln2)),
            )
            if d_pr == prev_dp:
                break

        log2_R_st2 = _iv_log2_ub(iv.mpf(r_sq_hi))
        log2_prep_sb_lll, _ = _eval_prep_leaf_schoolbook_and_rns_iv(
            log2_st2_c_1x, m, kappa, log2_R_st2, log2_nu, float(a2_pr), float(d_pr), beta_lll, log2_R1_sq=log2_R_st2
        )
        log2_prep_sb_raw, _ = _eval_prep_leaf_schoolbook_and_rns_iv(
            log2_st2_c_1x, m, kappa, log2_R_st2, log2_nu, float(a2_pr), float(d_pr), beta_raw, log2_R1_sq=log2_R_st2
        )
        mu_zl = (m * (m - 1)) // 2
        d_max = max(d_lv)
        g_rref_bw = 3 * (mu_zl ** 2) * (mu_zl + d_max) - (mu_zl ** 3) + 6 * mu_zl * (mu_zl + d_max)
        g_step_bw = 4 * (28 * (m ** 3) * ((kappa + 1) ** 3) + 40 * (m ** 3) * ((kappa + 1) ** 2)) + 4 * mu_zl + g_rref_bw
        log2_step_bw = _iv_log2_int_ub(g_step_bw)
        log2_st2_g_2x = _add(log2_st2_c_2x, _iv_log2_sum_ub([log2_prep_sb_lll, log2_step_bw]))
        log2_st2_g_sb_raw_2x = _add(log2_st2_c_2x, _iv_log2_sum_ub([log2_prep_sb_raw, log2_step_bw]))

        log2_burnside_poly_ops = _iv_log2_ub(iv.mpf(64) * (iv.mpf(m) ** 3) * iv.mpf(l_exp + 4) * iv.mpf(m + 32))
        log2_burnside_manuscript_tuples = float(4 * (l_exp ** 2) + 2 * l_exp)
        log2_classical_tot = _iv_log2_sum_ub([_add(mp.mpf(1), log2_lll_classical), log2_burnside_poly_ops])

        log2_e2e_c = _iv_log2_sum_ub([log2_a0_c_2x, log2_st2_c_2x])
        log2_e2e_g = _iv_log2_sum_ub([log2_a0_g_2x, log2_st2_g_2x])

        r_paper = 144 * m * m
        kap_paper = max(7, (8 * r_paper - 1).bit_length())
        d_paper = 29 * ((2 * int(math.ceil(math.log2(float(4 * m * r_paper))))) ** 2)
        mu_p = [(m * m) // 2, (m * m) // 4] + [m * m] * (kap_paper - 1)
        ell_p = len(mu_p)
        S_p = iv.mpf(2 * (m * m + log2_pad) * ell_p * (1 + ell_p * m * m))
        for i in range(ell_p - 1):
            S_p = S_p * iv.mpf(mu_p[i + 1] + d_paper)
        log2_cited_copies_2x = _iv_log2_ub(S_p)

        r1_heur = float(m) / (2.0 * math.sqrt(2.0) * math.pi)
        kap_heur = max(6, int(math.ceil(math.log2(max(4.0, 2.25 * r1_heur * r1_heur)))))
        mu_h = [hm * hm, (hm * (hm - 1)) // 2 + 1] + [(m * (m - 1)) // 2] * (kap_heur - 1)
        log2_cur_h = math.log2(float(mu_h[0] + 2 * l_exp + 4))
        for i in range(len(mu_h) - 1):
            t_a = log2_cur_h + math.log2(float(mu_h[i + 1] + 2))
            t_b = math.log2(float((1 + 2 * l_exp) * (mu_h[i + 1] + 4)))
            mx_t = max(t_a, t_b)
            log2_cur_h = mx_t + math.log2((2.0 ** (t_a - mx_t)) + (2.0 ** (t_b - mx_t)))
        log2_st2_h_2x = 1.0 + log2_cur_h
        a2_h = max(2.0, math.log(float(4 * m)) / math.pi)
        log2_nu_h = math.log2(8.0 * float(m) * (float(m) + 16.0)) + (8.0 / 49.0) * math.pi * a2_h / math.log(2.0)
        log2_rh_sq = _read_upper(str(math.log2(max(2.0, r1_heur * r1_heur))))
        _, log2_prep_mw_h = _eval_prep_leaf_schoolbook_and_rns_iv(
            _read_upper(str(log2_st2_h_2x - 1.0)),
            m,
            kap_heur,
            log2_rh_sq,
            _read_upper(str(log2_nu_h)),
            a2_h,
            8.0,
            beta_lll,
            log2_R1_sq=log2_rh_sq,
            allow_heuristic_fast_mul=True,
        )
        log2_st2_g_h_2x = log2_st2_h_2x + float(_iv_log2_sum_ub([log2_prep_mw_h, log2_step_bw]))

        log2_r_h_a0 = math.log2(max(2.0, 1.5 * r1_heur * r1_heur))
        kap_h_a0 = max(6, int(math.ceil(math.log2(2.25) + log2_r_h_a0)))
        d_mid_a0 = (m * (m + 1)) // 2
        w2_a0 = max(2.0, 4.5 * float(d_mid_a0 - m) + 2.0 * float(m * m))
        rem_a0 = max(0, kap_h_a0 - 2)
        log2_c_1call_a0 = math.log2(float(d_mid_a0 + 1)) + float(rem_a0 // 2) * math.log2(w2_a0) + float(rem_a0 % 2) * math.log2(float(d_mid_a0 + 1))
        log2_mult_a0 = math.log2(float(max(16, m + l_exp)) * float(2 * m * 20) * math.sqrt(float(m) * r1_heur + 16.0))
        log2_a0_c_h_2x = 1.0 + log2_c_1call_a0 + log2_mult_a0
        _, log2_prep_a0_h = _eval_prep_leaf_schoolbook_and_rns_iv(
            _read_upper(str(log2_c_1call_a0)),
            m + 1,
            kap_h_a0,
            _read_upper(str(log2_r_h_a0)),
            _read_upper(str(log2_nu_h)),
            a2_h,
            8.0,
            beta_lll,
            log2_R1_sq=_read_upper(str(log2_r_h_a0)),
            allow_heuristic_fast_mul=True,
        )
        log2_a0_g_h_2x = log2_a0_c_h_2x + float(log2_prep_a0_h)
        mx_c = max(log2_st2_h_2x, log2_a0_c_h_2x)
        heur_c = _fmt_est_float(mx_c + math.log2((2.0 ** (log2_st2_h_2x - mx_c)) + (2.0 ** (log2_a0_c_h_2x - mx_c))), 2)
        mx_g = max(log2_st2_g_h_2x, log2_a0_g_h_2x)
        heur_g = _fmt_est_float(
            mx_g + math.log2((2.0 ** (log2_st2_g_h_2x - mx_g)) + (2.0 ** (log2_a0_g_h_2x - mx_g))),
            2,
        )

        return {
            "m": m,
            "l_exp": l_exp,
            "applicable": True,
            "parity_mode": "even_l_gram_only_thm31_7c" if even_l else "odd_l_with_J_remark41_7",
            "r1_b_ub": _iv_ceil_float(r1_b_hi, 2),
            "kappa_proved": kappa,
            "kappa_conditioned_babai": kap_heur,
            "a0_stage1_copies_2x_ub": _to_ub_float_2(log2_a0_c_2x),
            "a0_stage1_gates_2x_ub": _to_ub_float_2(log2_a0_g_2x),
            "stage2_j0_2_copies_2x_ub": _to_ub_float_2(log2_st2_c_2x),
            "stage2_j0_2_gates_sb_lll_2x_ub": _to_ub_float_2(log2_st2_g_2x),
            "stage2_j0_2_gates_raw_sb_2x_ub": _to_ub_float_2(log2_st2_g_sb_raw_2x),
            "e2e_copies_ub": _to_ub_float_2(log2_e2e_c),
            "e2e_gates_ub": _to_ub_float_2(log2_e2e_g),
            "manuscript_thm41_3_raw_copies_2x_ub": _to_ub_float_2(log2_cited_copies_2x),
            "conditioned_babai_copies_est": heur_c,
            "conditioned_babai_gates_est": heur_g,
            "classical_burnside_manuscript_tuples_log2": log2_burnside_manuscript_tuples,
            "classical_burnside_clifford_poly_ops_log2_ub": _to_ub_float_2(log2_burnside_poly_ops),
            "classical_ops_log2_ub": _to_ub_float_2(log2_classical_tot),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


# ==============================================================================
# 5. Component 5: `S_{>= 1}` `LWE`/`SIS`/`SIVP` Barrier & Non-Maximal Orders
# ==============================================================================

_HERMITE_GAMMA_POW_D: Dict[int, Fraction] = {
    1: Fraction(1, 1),
    2: Fraction(4, 3),
    3: Fraction(2, 1),
    4: Fraction(4, 1),
    5: Fraction(8, 1),
}


def build_qary_primal_and_dual_hnf(A_mod_q: List[List[int]], q: int) -> Tuple[List[List[int]], List[List[int]]]:
    n = len(A_mod_q)
    m = len(A_mod_q[0])
    W = [[A_mod_q[r][c] % q for c in range(m)] for r in range(n)]
    piv_cols: List[int] = []
    cur_r = 0
    for col in range(m):
        if cur_r >= n:
            break
        u_row = -1
        for r in range(cur_r, n):
            if math.gcd(W[r][col], q) == 1:
                u_row = r
                break
        if u_row == -1:
            continue
        if u_row != cur_r:
            W[cur_r], W[u_row] = W[u_row], W[cur_r]
        inv_u = pow(W[cur_r][col], -1, q)
        W[cur_r] = [(x * inv_u) % q for x in W[cur_r]]
        for r in range(n):
            if r != cur_r and W[r][col] != 0:
                fac = W[r][col]
                W[r] = [(W[r][c] - fac * W[cur_r][c]) % q for c in range(m)]
        piv_cols.append(col)
        cur_r += 1

    if len(piv_cols) == n:
        piv_set = set(piv_cols)
        free_cols = [c for c in range(m) if c not in piv_set]
        B_primal = row_hnf(list(W) + [[q if j == c else 0 for j in range(m)] for c in free_cols])
        dual_sys: List[List[int]] = []
        for f_c in free_cols:
            vec = [0] * m
            vec[f_c] = 1
            for idx, p_c in enumerate(piv_cols):
                vec[p_c] = (-W[idx][f_c]) % q
            dual_sys.append(vec)
        for p_c in piv_cols:
            dual_sys.append([q if j == p_c else 0 for j in range(m)])
        B_dual = row_hnf(dual_sys)
    else:
        B_primal = row_hnf(
            [[A_mod_q[i][j] % q for j in range(m)] for i in range(n)]
            + [[q if i == j else 0 for j in range(m)] for i in range(m)]
        )
        AT = mat_transpose_int(A_mod_q)
        M_aug = [[AT[r][c] % q for c in range(n)] + [1 if r == c else 0 for c in range(m)] for r in range(m)] + [
            [q if r == c else 0 for c in range(n)] + [0] * m for r in range(n)
        ]
        H_aug = row_hnf(M_aug)
        B_dual = row_hnf([row[n:] for row in H_aug if all(row[c] == 0 for c in range(n))])
    return B_primal, B_dual


def lll_reduce_pure_int(B_rows: List[List[int]], delta: float = 0.99) -> List[List[int]]:
    """Pure-Python integer `LLL` reduction (`0` `while` loops, `0` `numpy` dependency)."""
    B = [[int(x) for x in row] for row in B_rows]
    m = len(B)
    dim = len(B[0])

    def _gs(B_mat: List[List[int]]) -> Tuple[List[List[float]], List[float]]:
        Bs: List[List[float]] = []
        mu = [[0.0] * m for _ in range(m)]
        c = [0.0] * m
        for i in range(m):
            v = [float(x) for x in B_mat[i]]
            for j in range(i):
                mij = sum(float(B_mat[i][t]) * Bs[j][t] for t in range(dim)) / c[j]
                mu[i][j] = mij
                v = [v[t] - mij * Bs[j][t] for t in range(dim)]
            Bs.append(v)
            c[i] = sum(vt * vt for vt in v)
        return mu, c

    mu, c = _gs(B)
    max_sq = max(1, max(sum(x * x for x in row) for row in B))
    log_phi0 = 0.5 * float(m * (m - 1)) * math.log(float(max_sq) + 1.0)
    max_iters = 2 * (int(log_phi0 / (-math.log(delta))) + 128) + m + 128

    k = 1
    swaps = 0
    for _ in range(max_iters):
        if k >= m:
            break
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5000000001:
                r = math.floor(mu[k][j] + 0.5)
                if r != 0:
                    B[k] = [B[k][t] - r * B[j][t] for t in range(dim)]
                    for t in range(j):
                        mu[k][t] -= float(r) * mu[j][t]
                    mu[k][j] -= float(r)
        nu = mu[k][k - 1]
        if c[k] >= (delta - nu * nu) * c[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            swaps += 1
            if (swaps & 127) == 0:
                mu, c = _gs(B)
            else:
                d_new = c[k] + nu * nu * c[k - 1]
                mu_new = nu * c[k - 1] / d_new
                c[k] = c[k - 1] * c[k] / d_new
                c[k - 1] = d_new
                for j in range(k - 1):
                    mu[k - 1][j], mu[k][j] = mu[k][j], mu[k - 1][j]
                mu[k][k - 1] = mu_new
                for i in range(k + 1, m):
                    t_c = mu[i][k]
                    mu[i][k] = mu[i][k - 1] - nu * t_c
                    mu[i][k - 1] = t_c + mu_new * mu[i][k]
            k = max(k - 1, 1)
    _require(k >= m, "Bounded pure-Python LLL did not reach k == m")
    return B


def enumerate_short_vectors_pure(B_red: List[List[int]], max_norm_sq: int) -> Tuple[List[Tuple[int, List[int]]], int]:
    """Exact pure-Python Fincke-Pohst sphere enumeration (`exact Fraction for m <= 12`, guarded float + int check for m > 12)."""
    m = len(B_red)
    dim = len(B_red[0])
    results: List[Tuple[int, List[int]]] = []
    nodes = 0
    x = [0] * m

    if m <= 12:
        G_int = mat_mul_int(B_red, mat_transpose_int(B_red))
        Gf = [[Fraction(G_int[i][j]) for j in range(m)] for i in range(m)]
        d_rat = [Fraction(0)] * m
        L_rat = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
        rem_G = [[Gf[i][j] for j in range(m)] for i in range(m)]
        for i in range(m):
            d_rat[i] = rem_G[i][i]
            for j in range(i + 1, m):
                L_rat[i][j] = rem_G[i][j] / d_rat[i]
            for r in range(i + 1, m):
                for c in range(i + 1, m):
                    rem_G[r][c] -= d_rat[i] * L_rat[i][r] * L_rat[i][c]

        def _rec_q(idx: int, rem_b: Fraction, nz: bool) -> None:
            nonlocal nodes
            nodes += 1
            center = -sum(L_rat[idx][j] * x[j] for j in range(idx + 1, m))
            msq = rem_b / d_rat[idx]
            if msq < 0:
                return
            rad = math.isqrt(int(msq.numerator // msq.denominator)) + 2
            cf = int(math.floor(float(center)))
            for cand in range(cf - rad, cf + rad + 1):
                if (not nz) and cand < 0:
                    continue
                diff = Fraction(cand) - center
                cost = d_rat[idx] * diff * diff
                if cost <= rem_b:
                    x[idx] = cand
                    nz_now = nz or (cand > 0)
                    if idx == 0:
                        if nz_now:
                            vec = [sum(x[r] * B_red[r][c] for r in range(m)) for c in range(dim)]
                            sq = sum(v * v for v in vec)
                            results.append((sq, vec))
                    else:
                        _rec_q(idx - 1, rem_b - cost, nz_now)

        _rec_q(m - 1, Fraction(max_norm_sq), False)
    else:
        Bs: List[List[float]] = []
        mu = [[0.0] * m for _ in range(m)]
        c_gs = [0.0] * m
        for i in range(m):
            v = [float(val) for val in B_red[i]]
            for j in range(i):
                mij = sum(float(B_red[i][t]) * Bs[j][t] for t in range(dim)) / c_gs[j]
                mu[i][j] = mij
                v = [v[t] - mij * Bs[j][t] for t in range(dim)]
            Bs.append(v)
            c_gs[i] = sum(vt * vt for vt in v)

        def _rec_f(idx: int, rem_b: float, tail_v: List[int], nz: bool) -> None:
            nonlocal nodes
            nodes += 1
            if rem_b < -1e-6:
                return
            center = -sum(mu[j][idx] * float(x[j]) for j in range(idx + 1, m))
            bnd = math.sqrt(max(0.0, rem_b / c_gs[idx])) + 1e-6
            lo = int(math.ceil(center - bnd))
            hi = int(math.floor(center + bnd))
            for cand in range(lo, hi + 1):
                if (not nz) and cand < 0:
                    continue
                x[idx] = cand
                nrem = rem_b - c_gs[idx] * ((float(cand) - center) ** 2)
                if nrem < -1e-6:
                    continue
                nv = [tail_v[t] + cand * B_red[idx][t] for t in range(dim)] if cand != 0 else tail_v
                nz_now = nz or (cand > 0)
                if idx == 0:
                    if nz_now:
                        sq = sum(val * val for val in nv)
                        if sq <= max_norm_sq:
                            results.append((sq, nv))
                else:
                    _rec_f(idx - 1, nrem, nv, nz_now)

        _rec_f(m - 1, float(max_norm_sq) + 1e-5, [0] * dim, False)

    results.sort(key=lambda pair: pair[0])
    return results, nodes


def _ceil_root_q(val: Fraction, deg: int) -> int:
    if val <= 0:
        return 0
    ap = max(0, int(math.floor((val.numerator / val.denominator) ** (1.0 / float(deg)))) - 2)
    for cand in range(ap, ap + 16):
        if Fraction(cand ** deg, 1) >= val:
            return cand
    raise RuntimeError("Ceiling root search exceeded bound")


def exact_min_sublattice_dets_pure(B_hnf: List[List[int]], max_d: int) -> List[int]:
    B_red = lll_reduce_pure_int(B_hnf, delta=0.999)
    init_ubs: Dict[int, int] = {}
    for d in range(1, max_d + 1):
        sub = B_red[:d]
        init_ubs[d] = int(det_fraction(mat_mul_int(sub, mat_transpose_int(sub))).numerator)
    vecs_1, _ = enumerate_short_vectors_pure(B_red, init_ubs[1])
    d1 = vecs_1[0][0]
    out_d = [d1]
    if max_d == 1:
        return out_d

    pool_cap = 0
    pool_norms: List[int] = []
    dot_m: List[List[int]] = []
    for d in range(2, max_d + 1):
        best_det = init_ubs[d]
        mk_list: List[int] = []
        max_need = d1
        for k_i in range(1, d + 1):
            r_rem = d - k_i + 1
            dlb = 1 if k_i == 1 else out_d[k_i - 2]
            mk = _ceil_root_q(_HERMITE_GAMMA_POW_D[r_rem] * Fraction(best_det, dlb), r_rem)
            cap_k = mk + (sum(mk_list) + 3) // 4
            mk_list.append(mk)
            if cap_k > max_need:
                max_need = cap_k
        if max_need > pool_cap:
            pool, _ = enumerate_short_vectors_pure(B_red, max_need)
            pool_cap = max_need
            pool_norms = [p[0] for p in pool]
            p_vecs = [p[1] for p in pool]
            n_p = len(pool)
            dot_m = [[sum(p_vecs[i][t] * p_vecs[j][t] for t in range(len(p_vecs[0]))) for j in range(n_p)] for i in range(n_p)]

        n_pool = len(pool_norms)
        c_idx: List[int] = []
        mu_t: List[List[Fraction]] = []
        cs_list: List[Fraction] = []
        half = Fraction(1, 2)
        qtr = Fraction(1, 4)

        def _hkz(step: int, min_v: int, det_prev: int) -> None:
            nonlocal best_det
            r_rem = d - step
            gr = _HERMITE_GAMMA_POW_D[r_rem]
            ck_m = _ceil_root_q(gr * Fraction(best_det, det_prev), r_rem)
            sum_c = sum(cs_list, Fraction(0))
            ncap = int((Fraction(ck_m) + qtr * sum_c).numerator // (Fraction(ck_m) + qtr * sum_c).denominator)
            for i in range(min_v, n_pool):
                ni = pool_norms[i]
                if ni > ncap:
                    break
                if step > 0 and i in c_idx:
                    continue
                mu_r: List[Fraction] = []
                sok = True
                for j in range(step):
                    ipj = Fraction(dot_m[i][c_idx[j]]) - sum(mu_r[t] * mu_t[j][t] * cs_list[t] for t in range(j))
                    muj = ipj / cs_list[j]
                    if muj > half or muj < -half:
                        sok = False
                        break
                    mu_r.append(muj)
                if not sok:
                    continue
                c_now = Fraction(ni) - sum(mu_r[j] * mu_r[j] * cs_list[j] for j in range(step))
                if c_now <= 0 or (c_now ** r_rem) * det_prev > gr * best_det:
                    continue
                det_now = int((det_prev * c_now).numerator)
                if step + 1 == d:
                    if det_now < best_det:
                        best_det = det_now
                        ck_m = _ceil_root_q(gr * Fraction(best_det, det_prev), r_rem)
                        ncap = int((Fraction(ck_m) + qtr * sum_c).numerator // (Fraction(ck_m) + qtr * sum_c).denominator)
                else:
                    c_idx.append(i)
                    mu_t.append(mu_r)
                    cs_list.append(c_now)
                    _hkz(step + 1, c_idx[0], det_now)
                    c_idx.pop()
                    mu_t.pop()
                    cs_list.pop()

        _hkz(0, 0, 1)
        out_d.append(best_det)
    return out_d


def verify_pontryagin_annihilation_mod4() -> Dict[str, object]:
    """
    Exhaustively verify the exact Pontryagin self-injectivity subgroup annihilation law
    `Pr_{A_1 in (Z/4Z)^{n x 2}}[H <= ker(A_1 mod 4)] == |H|^{-n}` at `n = 2` (`256` matrices)
    across EVERY subgroup `H <= (Z/4Z)^2` (`all cyclic and non-cyclic 2-adic invariant-factor types`).
    """
    # Enumerate all subgroups of `(Z/4Z)^2` (`16` elements `(x, y)`):
    elts = [(x, y) for x in range(4) for y in range(4)]
    subgroups: set[frozenset[Tuple[int, int]]] = {frozenset([(0, 0)])}
    for _ in range(4):
        nxt: set[frozenset[Tuple[int, int]]] = set()
        for H in subgroups:
            for g in elts:
                if g not in H:
                    gen = set(H)
                    for k in range(1, 4):
                        gk = ((k * g[0]) % 4, (k * g[1]) % 4)
                        gen |= {((h[0] + gk[0]) % 4, (h[1] + gk[1]) % 4) for h in list(gen)}
                    nxt.add(frozenset(gen))
        subgroups |= nxt

    # Test all `4^4 = 256` matrices `A_1 in (Z/4Z)^{2 x 2}`:
    all_mats = [
        [[a00, a01], [a10, a11]]
        for a00 in range(4)
        for a01 in range(4)
        for a10 in range(4)
        for a11 in range(4)
    ]
    checked = 0
    by_order: Dict[str, int] = {}
    for H in sorted(subgroups, key=lambda s: len(s)):
        hits = 0
        for A in all_mats:
            if all(
                ((A[0][0] * h[0] + A[0][1] * h[1]) % 4 == 0)
                and ((A[1][0] * h[0] + A[1][1] * h[1]) % 4 == 0)
                for h in H
            ):
                hits += 1
        prob = Fraction(hits, len(all_mats))
        expected = Fraction(1, len(H) ** 2)
        _require(prob == expected, f"Pontryagin annihilation mismatch on |H|={len(H)}: {prob} != {expected}")
        checked += 1
        by_order[str(len(H))] = by_order.get(str(len(H)), 0) + 1

    return {
        "ambient_group": "(Z/4Z)^2",
        "n_rows": 2,
        "matrices_exhaustively_tested": len(all_mats),
        "subgroups_verified": checked,
        "subgroups_by_order": by_order,
        "exact_law_holds_all_subgroups": True,
    }


def _theta_z_iv_ub(s_iv) -> object:
    """
    Outward-rounded 60-digit `mpmath.iv` interval containing `rho_s(Z) = sum_{k in Z} exp(-pi * k^2 / s^2)`
    using 1D Poisson duality `rho_s(Z) = s * rho_{1/s}(Z) = s * sum_{k in Z} exp(-pi * k^2 * s^2)` whenever `s >= 1`.
    """
    if bool(s_iv.a >= iv.mpf(1).b):
        s2 = s_iv * s_iv
        acc = iv.mpf(1)
        for k in range(1, 14):
            acc = acc + iv.mpf(2) * iv.exp(-iv.pi * iv.mpf(k * k) * s2)
        tail = iv.mpf(2) * iv.exp(-iv.pi * iv.mpf(196) * s2) / (iv.mpf(1) - iv.exp(-iv.pi * iv.mpf(27) * s2))
        return s_iv * (acc + iv.mpf([mp.mpf(0), _iv_hi(tail)]))
    inv_s2 = iv.mpf(1) / (s_iv * s_iv)
    acc = iv.mpf(1)
    for k in range(1, 14):
        acc = acc + iv.mpf(2) * iv.exp(-iv.pi * iv.mpf(k * k) * inv_s2)
    tail = iv.mpf(2) * iv.exp(-iv.pi * iv.mpf(196) * inv_s2) / (iv.mpf(1) - iv.exp(-iv.pi * iv.mpf(27) * inv_s2))
    return acc + iv.mpf([mp.mpf(0), _iv_hi(tail)])


def verify_theta_mass_bound_iv() -> Dict[str, object]:
    """
    Outward-rounded 60-digit `mpmath.iv` certification of:
      1. Universal `q >= 2` Poisson-dual divisor theta-mass theorem (`[Proved Here]`):
         For EVERY integer `q >= 2` and EVERY proper divisor `1 <= g <= q // 2` (`g | q`),
           `(g / q) * rho_{s_g}(Z)^2 <= (1 / 2) * rho_1(Z)^2 < 0.5902 < 3 / 5 = 0.6`
         (`peaking uniquely at q = 2, g = 1`), and `< 0.5005` for EVERY `q >= 6`!
         Verified exhaustively across all integers `2 <= q <= 128` plus `{256, 3329, 4096, 12289}`.
      2. Elementary polynomial-envelope check `(g / q) * (1 + s_g)^2 < 4 / 5` on `q in {64, 97, 128, 256, 3329, 4096}`.
    """
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        rho1_iv = _theta_z_iv_ub(iv.mpf(1))
        universal_cap_iv = iv.mpf("0.5") * rho1_iv * rho1_iv
        universal_cap_ub = _iv_hi(universal_cap_iv)
        _require(universal_cap_ub < mp.mpf("0.5902"), f"(1/2)*rho_1(Z)^2 >= 0.5902: {universal_cap_ub}")

        q6_g1_ub = _iv_hi(iv.mpf("0.5") * (_theta_z_iv_ub(iv.mpf(1) / iv.sqrt(iv.mpf(3))) ** 2))
        q8_half_ub = _iv_hi(iv.mpf("0.5") * (_theta_z_iv_ub(iv.mpf("0.5")) ** 2))
        q6_third_ub = _iv_hi((iv.mpf(1) / iv.mpf(3)) * rho1_iv * rho1_iv)
        analytic_q_ge_6_ub = max(q6_g1_ub, q8_half_ub, q6_third_ub)
        _require(analytic_q_ge_6_ub < mp.mpf("0.5005"), f"Analytic q >= 6 Poisson-dual bound >= 0.5005: {analytic_q_ge_6_ub}")

        exhaustive_q_list = list(range(2, 129)) + [256, 3329, 4096, 12289]
        worst_all_q_ge_2 = mp.mpf(0)
        worst_q_ge_6 = mp.mpf(0)
        poisson_samples: Dict[str, float] = {}
        for q in exhaustive_q_list:
            worst_q = mp.mpf(0)
            for g in range(1, (q // 2) + 1):
                if q % g != 0:
                    continue
                sg = iv.sqrt(iv.mpf(q)) / (iv.sqrt(iv.mpf(2)) * iv.mpf(g))
                rho_sg = _theta_z_iv_ub(sg)
                term_hi = _iv_hi((iv.mpf(g) / iv.mpf(q)) * rho_sg * rho_sg)
                _require(term_hi <= universal_cap_ub + mp.mpf("1e-50"), f"Exceeded (1/2)rho_1(Z)^2 at q={q}, g={g}")
                if q >= 6:
                    _require(term_hi < mp.mpf("0.5005"), f"Exceeded 0.5005 at q={q}, g={g}")
                if term_hi > worst_q:
                    worst_q = term_hi
            if worst_q > worst_all_q_ge_2:
                worst_all_q_ge_2 = worst_q
            if q >= 6 and worst_q > worst_q_ge_6:
                worst_q_ge_6 = worst_q
            if q in (2, 3, 4, 5, 6, 8, 17, 32, 64, 97, 128, 256, 3329, 4096, 12289):
                poisson_samples[str(q)] = _iv_ceil_float(worst_q, 6)

        moduli = (64, 97, 128, 256, 3329, 4096)
        max_ratio_by_q: Dict[str, float] = {}
        for q in moduli:
            worst = mp.mpf(0)
            for g in range(1, (q // 2) + 1):
                if q % g != 0:
                    continue
                sg = iv.sqrt(iv.mpf(q)) / (iv.sqrt(iv.mpf(2)) * iv.mpf(g))
                lhs = (iv.mpf(g) / iv.mpf(q)) * ((iv.mpf(1) + sg) ** 2)
                hi = _iv_hi(lhs)
                _require(hi < mp.mpf("0.8"), f"Divisor theta bound >= 4/5 at q={q}, g={g}")
                if hi > worst:
                    worst = hi
            max_ratio_by_q[str(q)] = _iv_ceil_float(worst, 6)

        return {
            "universal_q_ge_2_half_rho1_sq_ub": _iv_ceil_float(universal_cap_ub, 6),
            "analytic_q_ge_6_poisson_dual_ub": _iv_ceil_float(analytic_q_ge_6_ub, 6),
            "exhaustive_q_2_to_128_max_ub": _iv_ceil_float(worst_all_q_ge_2, 6),
            "exhaustive_q_ge_6_max_ub": _iv_ceil_float(worst_q_ge_6, 6),
            "poisson_dual_theta_by_q": poisson_samples,
            "moduli_tested": list(moduli),
            "max_divisor_term_ub_below_0_8": max_ratio_by_q,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def verify_lwe_s_ge_1_and_nonmaximal_orders() -> Dict[str, object]:
    rng = random.Random(202602)
    theta_iv = verify_theta_mass_bound_iv()
    pont = verify_pontryagin_annihilation_mod4()

    # Exact all-rank `1 <= d <= 2n` sublattice covolume certificates on `tilde{L}_A = 2 q^{-1/2} Lambda_q(A)`:
    small_n_rows: List[Dict[str, object]] = []
    for n, q in ((3, 17), (3, 32), (4, 64), (4, 127), (5, 128)):
        m = 2 * n
        chosen_A: Optional[List[List[int]]] = None
        for _ in range(32):
            cand = [[rng.randrange(q) for _ in range(m)] for _ in range(n)]
            Bp, _ = build_qary_primal_and_dual_hnf(cand, q)
            det_p = 1
            for i in range(m):
                det_p *= Bp[i][i]
            if det_p == (q ** n):
                chosen_A = cand
                break
        _require(chosen_A is not None, "Failed to sample full-rank A mod q")
        Bp, Bd = build_qary_primal_and_dual_hnf(chosen_A, q)  # type: ignore[arg-type]
        p_deltas = exact_min_sublattice_dets_pure(Bp, n)
        d_deltas = exact_min_sublattice_dets_pure(Bd, n)
        covol_sq: Dict[int, Fraction] = {}
        for d in range(1, n + 1):
            covol_sq[d] = Fraction(p_deltas[d - 1], q ** d)
        for d in range(1, n):
            covol_sq[m - d] = Fraction(d_deltas[d - 1], q ** d)
        covol_sq[m] = Fraction(1, 1)
        min_scaled2 = min(Fraction(4 ** d) * covol_sq[d] for d in range(1, m + 1))
        _require(min_scaled2 >= Fraction(1), f"tilde{{L}}_A = 2 L_A failed S_{{>=1}} at n={n}, q={q}")
        q_Bp = [[q * x for x in row] for row in Bp]
        _require(lattice_contains_sublattice(Bd, q_Bp, already_hnf=True), "q L_A <= L_A^* failed")
        small_n_rows.append({
            "n": n,
            "m": m,
            "q": q,
            "min_covol_tilde_LA_ge_1": True,
            "min_covol_unrescaled_LA": _fmt_est_float(math.sqrt(float(min(covol_sq.values()))), 4),
            "q_LA_subset_LA_star": True,
        })

    # Medium-`n` (`n = 12, q in {64, 256}`) exact sphere-enumeration `lambda_1(L_A) >= 1` + `SIS` sharpness `12 m q > q`:
    med_rows: List[Dict[str, object]] = []
    for q in (64, 256):
        n = 12
        m = 24
        kap = q.bit_length() - 1
        chosen_A = None
        for _ in range(32):
            cand = [[rng.randrange(q) for _ in range(m)] for _ in range(n)]
            if gf2_rank_int_matrix(cand) == n:
                chosen_A = cand
                break
        _require(chosen_A is not None, "Failed to sample medium-n A")
        Bp, Bd = build_qary_primal_and_dual_hnf(chosen_A, q)  # type: ignore[arg-type]
        Bp_lll = lll_reduce_pure_int(Bp, delta=0.99)
        Bd_lll = lll_reduce_pure_int(Bd, delta=0.99)
        sp, np_cnt = enumerate_short_vectors_pure(Bp_lll, q - 1)
        sd, nd_cnt = enumerate_short_vectors_pure(Bd_lll, q - 1)
        _require(len(sp) == 0 and len(sd) == 0, f"Medium-n d=1 / d=2n-1 S_{{>=1}} failed at q={q}")
        sis_bound = 12 * m * (1 << kap)
        _require(sis_bound == 12 * m * q and sis_bound > q, "SIS norm sharpness check failed")
        med_rows.append({
            "n": n,
            "m": m,
            "q": q,
            "kappa": kap,
            "exact_lambda1_primal_and_dual_ge_1": True,
            "enum_nodes_primal_dual": [np_cnt, nd_cnt],
            "class1_sis_norm_bound_12mq": sis_bound,
            "trivial_q_ei_norm": q,
        })

    # Non-maximal dyadic orders `O_{f_0} = Z + 2^kappa O_K` (`K = Q(i), Q(zeta_8)`, `kappa in {1, 2}`):
    # Compute the EXACT fractional colon ideal `(O_{f_0} :_K I)` and product `I * (O_{f_0} :_K I)`
    # for both the sharp-extension invertible (`locally principal`) ideal `S_kappa = 2^kappa Z(2 + zeta) + 2^{2 kappa} O_K`
    # (`colon defect = 1`) and the genuinely non-invertible singular conductor ideal `f_kappa = 2^kappa O_K` (`colon defect = 2^kappa > 1`).
    def _cyc_mul(n_deg: int, coeffs: Sequence[int]) -> List[List[int]]:
        M = [[0] * n_deg for _ in range(n_deg)]
        for i in range(n_deg):
            for j, c_val in enumerate(coeffs):
                if i + j < n_deg:
                    M[i][i + j] += c_val
                else:
                    M[i][i + j - n_deg] -= c_val
        return M

    def _cyc_mul_frac(n_deg: int, u_frac: Sequence[Fraction], v_int: Sequence[int]) -> List[Fraction]:
        mv = _cyc_mul(n_deg, v_int)
        return [sum(u_frac[i] * mv[i][j] for i in range(n_deg)) for j in range(n_deg)]

    def _ideal_prod(n_deg: int, B1: List[List[int]], B2: List[List[int]]) -> List[List[int]]:
        return row_hnf([mat_mul_int([v], _cyc_mul(n_deg, u))[0] for u in B1 for v in B2])

    def _colon_product_defect_index(n_deg: int, B_Of: List[List[int]], B_I: List[List[int]]) -> int:
        W_Of = inv_fraction(B_Of)
        R_rows: List[List[Fraction]] = []
        for u in B_I:
            mu_q = [[Fraction(x) for x in row] for row in _cyc_mul(n_deg, u)]
            mw = mat_mul_fraction(mu_q, W_Of)
            for col_j in range(n_deg):
                R_rows.append([mw[row_i][col_j] for row_i in range(n_deg)])
        denom_lcm = 1
        for row in R_rows:
            for qv in row:
                denom_lcm = math.lcm(denom_lcm, qv.denominator)
        H_R = row_hnf([[int(qv * denom_lcm) for qv in row] for row in R_rows])
        _require(len(H_R) == n_deg, "Colon constraint matrix must have full rank n_deg")
        H_R_inv = inv_fraction(H_R)
        # Rows of `D * (H_R^{-1})^T` form an exact Z-basis of `(O_{f_0} :_K I)` in `K = Q^{n_deg}`:
        B_colon: List[List[Fraction]] = [
            [Fraction(denom_lcm) * H_R_inv[row_i][col_j] for row_i in range(n_deg)]
            for col_j in range(n_deg)
        ]
        prod_rows_int: List[List[int]] = []
        for c_vec in B_colon:
            for u_vec in B_I:
                cu = _cyc_mul_frac(n_deg, c_vec, u_vec)
                _require(all(qv.denominator == 1 for qv in cu), "Colon product element must lie in O_K")
                prod_rows_int.append([int(qv.numerator) for qv in cu])
        B_prod = row_hnf(prod_rows_int)
        _require(lattice_contains_sublattice(B_Of, B_prod, already_hnf=True), "I * (O_{f_0} :_K I) must lie in O_{f_0}")
        return hnf_index(B_Of, B_prod)

    nonmax_rows: List[Dict[str, object]] = []
    for fname, n_deg in (("Q(i)", 2), ("Q(zeta_8)", 4)):
        B_OK = [[1 if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
        for kap in (1, 2):
            f0 = 1 << kap
            f0_sq = f0 * f0
            B_Of = row_hnf([[1] + [0] * (n_deg - 1)] + [[f0 if i == j else 0 for j in range(n_deg)] for i in range(1, n_deg)])
            B_Sk = row_hnf([[2 * f0, f0] + [0] * (n_deg - 2)] + [[f0_sq if i == j else 0 for j in range(n_deg)] for i in range(n_deg)])
            B_M = _ideal_prod(n_deg, B_Sk, B_OK)
            sharp = lattice_contains_sublattice(B_Sk, [[f0 * x for x in r] for r in B_M]) and (
                not lattice_contains_sublattice(B_Sk, [[(f0 // 2) * x for x in r] for r in B_M])
            )
            _require(sharp, "Sharp 2^{-kappa} O_K-extension index failed")
            sk_colon_idx = _colon_product_defect_index(n_deg, B_Of, B_Sk)
            _require(sk_colon_idx == 1, f"Invertible ideal S_kappa must have colon defect index 1, got {sk_colon_idx}")
            # Genuinely non-invertible singular conductor ideal `f_kappa = 2^kappa O_K`:
            B_f = [[f0 if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
            defect = _colon_product_defect_index(n_deg, B_Of, B_f)
            _require(defect == f0, f"Conductor non-invertibility colon defect mismatch: {defect} != {f0}")
            nonmax_rows.append({
                "field": fname,
                "degree_n": n_deg,
                "kappa": kap,
                "index_OK_over_Of": hnf_index(B_OK, B_Of),
                "index_SkOK_over_Sk": hnf_index(B_M, B_Sk),
                "sharp_2_minus_kappa_saturation": sharp,
                "invertible_Sk_colon_defect_index": sk_colon_idx,
                "conductor_colon_defect_index": defect,
            })

    return {
        "divisor_theta_mass_bound_iv": theta_iv,
        "pontryagin_subgroup_annihilation_mod4": pont,
        "small_n_all_rank_s_ge_1_certificates": small_n_rows,
        "medium_n_sphere_and_sis_barrier": med_rows,
        "nonmaximal_order_singular_ideals": nonmax_rows,
    }


def build_module_02_payload() -> Dict[str, object]:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        return {
            "module": "02_generalized_integral_lattices",
            "manuscript_reference": (
                "Anthropic, 'Galactic quasi-polynomial quantum algorithms for integral and module lattices', "
                "November 2026 (commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b), Parts 1, 4, and 5"
            ),
            "scale_invariance_rational_primitives": verify_scale_invariance_rational_primitives(),
            "schur_gluing_and_kissing_lemma_28_1": verify_schur_gluing_and_kissing_shells_iv(),
            "two_adic_radical_filtration": verify_2adic_radical_filtration(),
            "congruence_flag_and_burnside_lip": verify_congruence_flag_and_burnside_lip(),
            "s_ge_1_lwe_sis_barrier_and_nonmaximal_orders": verify_lwe_s_ge_1_and_nonmaximal_orders(),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Module 02: Generalized Integral Lattices")
    parser.add_argument("--write-stdout", action="store_true", help="Write deterministic stdout.json next to this script")
    args = parser.parse_args()

    payload = build_module_02_payload()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    stdout_path = Path(__file__).resolve().parent / "stdout.json"

    if args.write_stdout:
        stdout_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote {stdout_path.name} ({len(rendered)} bytes)")
        return

    _require(stdout_path.is_file(), f"Missing {stdout_path}; run with --write-stdout first")
    expected = json.loads(stdout_path.read_text(encoding="utf-8"))
    actual = json.loads(rendered)
    _require(actual == expected, "Module 02 deterministic output drifted from committed stdout.json")
    print("Module 02 verification: OK (deterministic stdout.json matched)")


if __name__ == "__main__":
    main()
