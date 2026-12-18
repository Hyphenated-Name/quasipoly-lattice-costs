#!/usr/bin/env python3
"""
Standalone Clean-Room Verification Suite for Module 09:
GL_4 Specht-Murphy Integral Structure & Rank-2 Asai Reduction
=============================================================================
Verifies all proved claims and constructive witnesses in `NOTE.md` relative to:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and
  module lattices", November 2026
  (https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf,
   commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b).

Covered theorems and identities:
  1. Exact Akin-Buchsbaum-Weyman unitriangular straightening on the dual Schur
     quotient nabla_Z(m, m, 0, 0) = S^m(Lambda^2 Z^4) / I_{2,m} (torsion-free of
     rank d_m = (m+1)(m+2)^2(m+3)/12 with non-equivariant standard-bitableau
     Z-basis complement, Z-SNF (1^{d_m}) for m = 1..4), the Definition 15.10
     saturated Weyl sublattice L_{m,2}(Z^4) subset (Lambda^2 Z^4)^{otimes m},
     the (g, m) = (2, 2) invariant contraction c : S^2(Lambda^2 Z^4) -> Z with
     c(q) = 3 ([S^2 : ker(c) (+) Z q] = 3, precluding any GL_4(Z)-equivariant
     integral direct-summand splitting), and unimodular Specht-to-Murphy
     transition det(M_std^{(m)}) = +1.
  2. Integral Kronecker factorization Theta_{lambda,mu} = oplus_{j=0}^m (B_{mu,j}^Z (x) C_{std,m,j}^Z),
     corrected binomial entry formula B_{mu,j}^Z[S, Q] = prod_{i=1}^4 binom(c_{1,i}(S), c_{1,i}(Q))
     (including explicit discrepancy vs. naive row-2 binomials at m = 4, mu = (3,3,1,1), j = 1),
     Howe polarization D_{1->2}^{(j)} mod-p Dist(GL_4)-equivariance iff j = p^r - 1,
     Vandermonde-Lucas kernel nesting ker B_{mu, p^{r_1}-1} subseteq ker B_{mu, p^{r_2}-1},
     Donkin two-part Specht multiplicity [S^{(m,m)} : D^{(m+j, m-j)}]_p = 1_{j = p^r - 1},
     and 4-letter MIX impossibility (2 p^r - 4 < p^{r+1} - 1).
  3. Symplectic self-duality psi_J : X -> X^v (M_psi = antidiag(-1, -1, 1, 1) in SL_4(Z),
     psi_J^*((h'_{v'})^*) = (2 + theta_2)_{v'}^{-1} h'_{v'}), rank-3 parity exclusion,
     and Hodge-Plucker isomorphism Phi_{1->3} : L_{m,1}(X) -> L_{m,3}(X) eliminating
     100% of g = 3 Stage 1 calls in Construction 23.4.
  4. Rank-4 Asai sublattice W_Asai(Pi) subset Lambda^2_{O'} X (p_{14} + p_{23} = 0,
     p_{13} + (2 + theta_2) p_{24} = 0), Segre quadric N_1 N_2 = T_+^2 - (2 + theta_2) T_-^2,
     saturated Weyl rank (m + 1)^2, two-regime Line-only reduction (mu = 6 -> 2),
     and the (3 (x) 3) (+) (1 (x) 1) vs. (3 (x) 1) (+) (1 (x) 3) linear-equivariant Form
     obstruction (exact SL_2 x SL_2 intertwiner dimension 0).

Execution:
  python3 -I -B -O -W error modules/09_gl4_specht_murphy_ranktwo/verify_gl4_specht_murphy_ranktwo.py
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np




def _fmt_est_float(val_f: float, decimals: int = 6) -> float:
    with localcontext() as ctx:
        ctx.prec = 50
        quant = Decimal(1).scaleb(-decimals)
        return float(str(Decimal(str(float(val_f))).quantize(quant, rounding=ROUND_HALF_EVEN)))


def _req(cond: bool, msg: str) -> None:
    """Soundness check safe under `python3 -O` (`0` bare asserts)."""
    if not cond:
        raise RuntimeError(f"[verify_gl4_specht_murphy_ranktwo FAIL] {msg}")


def _same_json_strict(a: Any, b: Any, *, rtol: float = 1e-12, atol: float = 1e-12) -> bool:
    """Strict type-aware JSON comparator rejecting bool/int coercions and NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_same_json_strict(a[k], b[k], rtol=rtol, atol=atol) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_same_json_strict(x, y, rtol=rtol, atol=atol) for x, y in zip(a, b))
    if isinstance(a, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        if a == 0.0 or b == 0.0:
            return a == b
        return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    return bool(a == b)


# =============================================================================
# 1. Exact Integer Linear Algebra (SNF, Rank mod p, Exact Unimodular Solve)
# =============================================================================


def _igcd_ext(a: int, b: int) -> Tuple[int, int, int]:
    """Bounded-iteration extended GCD returning `(g, x, y)` with `a*x + b*y = g >= 0`."""
    if a == 0 and b == 0:
        return 0, 0, 0
    old_r, r = abs(a), abs(b)
    old_s, s = (1 if a >= 0 else -1), 0
    old_t, t = 0, (1 if b >= 0 else -1)
    max_steps = max(8, 4 * (old_r.bit_length() + r.bit_length() + 2))
    for _ in range(max_steps):
        if r == 0:
            break
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    _req(r == 0, "Extended GCD exceeded step budget")
    return old_r, old_s, old_t


def _snf_diagonal(mat_rows: List[List[int]]) -> Tuple[int, List[int]]:
    """Compute exact integer Smith Normal Form diagonal via unimodular Bezout operations."""
    r_cnt = len(mat_rows)
    if r_cnt == 0:
        return 0, []
    c_cnt = len(mat_rows[0])
    A = [[int(v) for v in row] for row in mat_rows]
    diag: List[int] = []

    for k in range(min(r_cnt, c_cnt)):
        for _ in range(12):
            piv_rc: Tuple[int, int] | None = None
            best_abs: int | None = None
            for i in range(k, r_cnt):
                for j in range(k, c_cnt):
                    val = abs(A[i][j])
                    if val != 0 and (best_abs is None or val < best_abs):
                        best_abs = val
                        piv_rc = (i, j)
            if piv_rc is None:
                return len(diag), sorted(diag)
            pi, pj = piv_rc
            if pi != k:
                A[k], A[pi] = A[pi], A[k]
            if pj != k:
                for i in range(r_cnt):
                    A[i][k], A[i][pj] = A[i][pj], A[i][k]
            if A[k][k] < 0:
                for j in range(k, c_cnt):
                    A[k][j] = -A[k][j]

            changed = False
            for j in range(k + 1, c_cnt):
                if A[k][j] != 0:
                    if A[k][j] % A[k][k] == 0:
                        q = A[k][j] // A[k][k]
                        for i in range(k, r_cnt):
                            A[i][j] -= q * A[i][k]
                    else:
                        g, x, y = _igcd_ext(A[k][k], A[k][j])
                        u = -A[k][j] // g
                        v = A[k][k] // g
                        for i in range(k, r_cnt):
                            ak, aj = A[i][k], A[i][j]
                            A[i][k] = x * ak + y * aj
                            A[i][j] = u * ak + v * aj
                        changed = True

            for i in range(k + 1, r_cnt):
                if A[i][k] != 0:
                    if A[i][k] % A[k][k] == 0:
                        q = A[i][k] // A[k][k]
                        for j in range(k, c_cnt):
                            A[i][j] -= q * A[k][j]
                    else:
                        g, x, y = _igcd_ext(A[k][k], A[i][k])
                        u = -A[i][k] // g
                        v = A[k][k] // g
                        for j in range(k, c_cnt):
                            ak, ai = A[k][j], A[i][j]
                            A[k][j] = x * ak + y * ai
                            A[i][j] = u * ak + v * ai
                        changed = True

            bad_i: int | None = None
            for i in range(k + 1, r_cnt):
                for j in range(k + 1, c_cnt):
                    if A[i][j] % A[k][k] != 0:
                        bad_i = i
                        break
                if bad_i is not None:
                    break
            if bad_i is not None:
                for j in range(k, c_cnt):
                    A[k][j] += A[bad_i][j]
                changed = True
            if not changed:
                break

        _req(A[k][k] > 0, f"Invalid non-positive SNF pivot at step {k}")
        diag.append(int(A[k][k]))

    m_d = len(diag)
    for idx in range(m_d):
        for jdx in range(idx + 1, m_d):
            if diag[jdx] % diag[idx] != 0:
                g = math.gcd(diag[idx], diag[jdx])
                l_val = (diag[idx] * diag[jdx]) // g
                diag[idx], diag[jdx] = g, l_val
    return m_d, diag


def _rank_mod_p(mat_rows: Sequence[Sequence[int]], p: int) -> int:
    """Exact rank over `F_p` (`p` prime)."""
    if not mat_rows or not mat_rows[0]:
        return 0
    r_cnt = len(mat_rows)
    c_cnt = len(mat_rows[0])
    M = [[int(v) % p for v in row] for row in mat_rows]
    rk = 0
    for col in range(c_cnt):
        piv = next((r for r in range(rk, r_cnt) if M[r][col] != 0), None)
        if piv is None:
            continue
        if piv != rk:
            M[rk], M[piv] = M[piv], M[rk]
        inv_p = pow(M[rk][col], p - 2, p)
        for j in range(col, c_cnt):
            M[rk][j] = (M[rk][j] * inv_p) % p
        for r in range(r_cnt):
            if r != rk and M[r][col] != 0:
                fac = M[r][col]
                for j in range(col, c_cnt):
                    M[r][j] = (M[r][j] - fac * M[rk][j]) % p
        rk += 1
        if rk == r_cnt:
            break
    return rk


def _nullspace_mod_p(mat_rows: Sequence[Sequence[int]], p: int) -> List[List[int]]:
    """Basis of right kernel `{v in F_p^c : M v = 0 mod p}`."""
    if not mat_rows:
        return []
    r_cnt = len(mat_rows)
    c_cnt = len(mat_rows[0])
    M = [[int(v) % p for v in row] for row in mat_rows]
    piv_cols: List[int] = []
    rk = 0
    for col in range(c_cnt):
        piv = next((r for r in range(rk, r_cnt) if M[r][col] != 0), None)
        if piv is None:
            continue
        if piv != rk:
            M[rk], M[piv] = M[piv], M[rk]
        inv_p = pow(M[rk][col], p - 2, p)
        for j in range(col, c_cnt):
            M[rk][j] = (M[rk][j] * inv_p) % p
        for r in range(r_cnt):
            if r != rk and M[r][col] != 0:
                fac = M[r][col]
                for j in range(col, c_cnt):
                    M[r][j] = (M[r][j] - fac * M[rk][j]) % p
        piv_cols.append(col)
        rk += 1
        if rk == r_cnt:
            break
    piv_set = set(piv_cols)
    basis: List[List[int]] = []
    for free_c in range(c_cnt):
        if free_c in piv_set:
            continue
        vec = [0] * c_cnt
        vec[free_c] = 1
        for r_idx, p_col in enumerate(piv_cols):
            vec[p_col] = (-M[r_idx][free_c]) % p
        basis.append(vec)
    return basis


def _exact_det_int(mat: Sequence[Sequence[int]]) -> int:
    """Exact determinant of a square integer matrix via `Fraction` elimination."""
    n = len(mat)
    work = [[Fraction(mat[i][j]) for j in range(n)] for i in range(n)]
    det_val = Fraction(1, 1)
    for col in range(n):
        piv = next((r for r in range(col, n) if work[r][col] != 0), None)
        if piv is None:
            return 0
        if piv != col:
            work[col], work[piv] = work[piv], work[col]
            det_val = -det_val
        pv = work[col][col]
        det_val *= pv
        for j in range(col, n):
            work[col][j] /= pv
        for r in range(col + 1, n):
            fac = work[r][col]
            if fac != 0:
                for j in range(col, n):
                    work[r][j] -= fac * work[col][j]
    _req(det_val.denominator == 1, f"Non-integer determinant {det_val}")
    return int(det_val.numerator)


def _solve_exact_int_system(a_int: Sequence[Sequence[int]], b_int: Sequence[Sequence[int]]) -> np.ndarray:
    """Solve `A * X = B` over `Q` and certify that `X` has strictly integer entries."""
    rows = len(a_int)
    cols = len(a_int[0])
    rhs_cols = len(b_int[0])
    aug = [
        [Fraction(int(a_int[r][c])) for c in range(cols)]
        + [Fraction(int(b_int[r][c])) for c in range(rhs_cols)]
        for r in range(rows)
    ]
    piv_row_for_col: List[int] = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if aug[i][c] != 0), None)
        _req(piv is not None, "Rank-deficient integer system matrix A")
        if piv != r:
            aug[r], aug[piv] = aug[piv], aug[r]
        inv = Fraction(1, 1) / aug[r][c]
        for j in range(c, cols + rhs_cols):
            aug[r][j] *= inv
        for i in range(rows):
            if i != r and aug[i][c] != 0:
                fac = aug[i][c]
                for j in range(c, cols + rhs_cols):
                    aug[i][j] -= fac * aug[r][j]
        piv_row_for_col.append(r)
        r += 1
    for i in range(r, rows):
        for j in range(cols, cols + rhs_cols):
            _req(aug[i][j] == 0, "Inconsistent integer system A * X = B")
    out = np.zeros((cols, rhs_cols), dtype=np.int64)
    for c in range(cols):
        rr = piv_row_for_col[c]
        for j in range(rhs_cols):
            val = aug[rr][cols + j]
            _req(val.denominator == 1, f"Non-integer solution entry {val}")
            out[c, j] = int(val.numerator)
    return out


# =============================================================================
# 2. Section 1: GL_4 Weyl Module Delta_Z(m,m,0,0) SNF & Specht-Murphy Unimodularity
# =============================================================================

_PLUCKER_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)
_PAIR_TO_IDX: Dict[Tuple[int, int], int] = {pr: idx for idx, pr in enumerate(_PLUCKER_PAIRS)}


def _ssyt_mm_gl4(m: int) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """Semistandard Young tableaux of rectangular shape `(m, m)` in `{0, 1, 2, 3}`."""
    rows_weak = list(combinations_with_replacement((0, 1, 2, 3), m))
    out: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for r0 in rows_weak:
        for r1 in rows_weak:
            if all(r0[c] < r1[c] for c in range(m)):
                out.append((r0, r1))
    return out


def _plucker_relation_matrix_sm(m: int) -> Tuple[List[Tuple[int, ...]], List[List[int]]]:
    """
    Construct the standard bitableau monomials of shape `(m, m)` alongside the quadratic
    Plucker ideal generators `(p_{01} p_{23} - p_{02} p_{13} + p_{03} p_{12}) * S^{m-2}(Lambda^2 Z^4)`
    inside `S^m(Lambda^2 Z^4)`. Unimodularity (`|det| = 1`) proves that the Plucker ideal
    is saturated and the dual Schur quotient `nabla_Z(m, m, 0, 0) = S^m(Lambda^2 Z^4) / I_{2,m}`
    is free of rank `d_m` with a non-equivariant standard-bitableau Z-basis section (`Z-SNF (1^{d_m})`).
    """
    mons_m = list(combinations_with_replacement(range(6), m))
    mon_to_idx = {mn: idx for idx, mn in enumerate(mons_m)}
    rel_rows: List[List[int]] = []
    if m >= 2:
        for base in combinations_with_replacement(range(6), m - 2):
            row = [0] * len(mons_m)
            for sgn, p_a, p_b in ((1, 0, 5), (-1, 1, 4), (1, 2, 3)):
                comb_mn = tuple(sorted((*base, p_a, p_b)))
                row[mon_to_idx[comb_mn]] += sgn
            rel_rows.append(row)

    ssyts = _ssyt_mm_gl4(m)
    ssyt_rows: List[List[int]] = []
    for r0, r1 in ssyts:
        mn = tuple(sorted(_PAIR_TO_IDX[(r0[c], r1[c])] for c in range(m)))
        row = [0] * len(mons_m)
        row[mon_to_idx[mn]] = 1
        ssyt_rows.append(row)

    return mons_m, ssyt_rows + rel_rows


def _syt_two_row(r1: int, r2: int) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """Standard Young tableaux of two-row shape `(r1, r2)` (`r1 >= r2 >= 0`) on `{1, ..., r1 + r2}`."""
    n = r1 + r2
    out: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for row2 in combinations(range(1, n + 1), r2):
        s2 = set(row2)
        row1 = tuple(x for x in range(1, n + 1) if x not in s2)
        if all(row1[k] < row2[k] for k in range(r2)):
            out.append((row1, row2))
    return out


def _build_standard_murphy_and_specht_z(
    m: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]], List[int]]:
    """
    Construct Murphy's integral cellular basis `M_std^{(m)}` (`binom(2m, m) x binom(2m, m)`,
    with `det(M_std^{(m)}) = +1`), the standard Specht polytabloid matrix `E_specht^{(m)}`,
    and layer index slices `(j, start, end)` for `nu_j = (m + j, m - j)` (`0 <= j <= m`).
    """
    n = 2 * m
    subsets = list(combinations(range(1, n + 1), m))
    pos = {s: idx for idx, s in enumerate(subsets)}
    big_n = len(subsets)
    m_std = np.zeros((big_n, big_n), dtype=np.int64)
    blocks: List[Tuple[int, int, int]] = []
    col_ptr = 0
    syts_0 = _syt_two_row(m, m)
    syt_row_indices = [pos[r1] for (r1, _r2) in syts_0]

    for j in range(m + 1):
        start = col_ptr
        for j1_row, _j2_row in _syt_two_row(m + j, m - j):
            for i1 in combinations(j1_row, m):
                m_std[pos[i1], col_ptr] = 1
            col_ptr += 1
        blocks.append((j, start, col_ptr))
    _req(col_ptr == big_n, "Murphy basis column count mismatch")

    f_lam = len(syts_0)
    e_sp = np.zeros((big_n, f_lam), dtype=np.int64)
    for idx_t, (r1, r2) in enumerate(syts_0):
        for bits in product((0, 1), repeat=m):
            sgn = -1 if (sum(bits) % 2 == 1) else 1
            chosen = tuple(sorted(r2[k] if bits[k] else r1[k] for k in range(m)))
            e_sp[pos[chosen], idx_t] += sgn
    return m_std, e_sp, blocks, syt_row_indices


def verify_section_1_integral_snf_and_murphy() -> Dict[str, Any]:
    """
    Verify unitriangular straightening (`nabla_Z(m, m, 0, 0) = S^m(Lambda^2 Z^4) / I_{2,m}` free
    with Z-SNF `(1^{d_m})`), `det(M_std^{(m)}) = +1` for `m = 1..4`, and the `(g, m) = (2, 2)`
    index-3 invariant contraction `c(q) = 3` (`no GL_4(Z)-equivariant integral direct-summand
    splitting of S^2(Lambda^2 Z^4) or D^2(Lambda^2 Z^4)`).
    """
    snf_rows: List[Dict[str, Any]] = []
    for m in (1, 2, 3, 4):
        d_m_formula = ((m + 1) * ((m + 2) ** 2) * (m + 3)) // 12
        ssyts = _ssyt_mm_gl4(m)
        _req(len(ssyts) == d_m_formula, f"SSYT count {len(ssyts)} != {d_m_formula} at m={m}")

        mons_m, combined_rows = _plucker_relation_matrix_sm(m)
        dim_sm = len(mons_m)
        _req(len(combined_rows) == dim_sm, f"Combined SSYT + Plucker row count {len(combined_rows)} != {dim_sm}")
        det_comb = abs(_exact_det_int(combined_rows))
        _req(det_comb == 1, f"SSYT (+) Plucker relation basis det = {det_comb} != 1 at m={m}")

        rel_cnt = dim_sm - d_m_formula
        if rel_cnt > 0:
            rk_rel, diag_rel = _snf_diagonal(combined_rows[d_m_formula:])
            _req(rk_rel == rel_cnt and all(d == 1 for d in diag_rel), f"Non-unit SNF in Plucker ideal at m={m}")

        m_std, e_sp, blocks, syt_rows = _build_standard_murphy_and_specht_z(m)
        det_murphy = _exact_det_int(m_std.tolist())
        _req(det_murphy == 1, f"Murphy transition matrix det = {det_murphy} != +1 at m={m}")

        c_std_z = _solve_exact_int_system(m_std.tolist(), e_sp.tolist())
        _req(np.array_equal(np.matmul(m_std, c_std_z), e_sp), f"M_std * C_std != E_specht at m={m}")

        p0 = e_sp[syt_rows, :].T
        det_p0 = abs(_exact_det_int(p0.tolist()))
        _req(det_p0 == 1, f"Expected |det(P_0)| = 1 at m={m}, got {det_p0}")
        g_lam = np.matmul(e_sp.T, e_sp)
        c0 = c_std_z[blocks[0][1] : blocks[0][2], :]
        _req(np.array_equal(g_lam, np.matmul(p0, c0)), f"G_lambda != P_0 * C_{m},0 at m={m}")

        c_m_catalan = math.comb(2 * m, m) // (m + 1)
        _req(len(syt_rows) == c_m_catalan, f"Catalan Specht dim mismatch at m={m}")

        snf_rows.append(
            {
                "m": m,
                "dim_S_m_Lambda2_Z4": dim_sm,
                "dim_Delta_Z_mm00": d_m_formula,
                "plucker_relations_rank": rel_cnt,
                "ssyt_plus_plucker_abs_det": det_comb,
                "snf_all_ones": True,
                "catalan_specht_dim": c_m_catalan,
                "murphy_transition_det": det_murphy,
                "leading_pivot_abs_det_P0": det_p0,
            }
        )

    # Constructive `(g, m) = (2, 2)` verification of the index-3 obstruction to GL_4(Z)-equivariant
    # integral direct-summand splitting and of the actual Definition 15.10 Weyl lattice `L_{2,2}(Z^4)`:
    mons_2, combined_2 = _plucker_relation_matrix_sm(2)
    idx_2 = {mn: i for i, mn in enumerate(mons_2)}
    q_vec = np.array(combined_2[-1], dtype=np.int64)
    c_vec = np.zeros(len(mons_2), dtype=np.int64)
    i05, i14, i23 = idx_2[(0, 5)], idx_2[(1, 4)], idx_2[(2, 3)]
    c_vec[i05] = 1
    c_vec[i14] = -1
    c_vec[i23] = 1
    c_on_q = int(np.dot(c_vec, q_vec))
    _req(c_on_q == 3, f"Expected c(q) = 3 on Plucker quadric q, got {c_on_q}")
    gcd_c = 0
    for cv in c_vec.tolist():
        gcd_c = math.gcd(gcd_c, abs(int(cv)))
    _req(gcd_c == 1, f"Expected primitive contraction gcd(c) = 1, got {gcd_c}")

    def _sym2_action_on_s2(w6: np.ndarray) -> np.ndarray:
        act = np.zeros((21, 21), dtype=np.int64)
        for col, (a, b) in enumerate(mons_2):
            for i in range(6):
                for j in range(6):
                    mn = (i, j) if i <= j else (j, i)
                    if a != b:
                        act[idx_2[mn], col] += int(w6[i, a] * w6[j, b])
                    elif i == j:
                        act[idx_2[mn], col] += int(w6[i, a] * w6[j, a])
            if a == b:
                for i in range(6):
                    for j in range(i + 1, 6):
                        act[idx_2[(i, j)], col] += 2 * int(w6[i, a] * w6[j, a])
        return act

    gl4_gens = [
        np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int64),
        np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.int64),
        np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int64),
        np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int64),
    ]
    for g_mat in gl4_gens:
        det_g = _exact_det_int(g_mat.tolist())
        w2_g = np.zeros((6, 6), dtype=np.int64)
        for c_i, (j0, j1) in enumerate(_PLUCKER_PAIRS):
            for r_i, (i0, i1) in enumerate(_PLUCKER_PAIRS):
                w2_g[r_i, c_i] = int(g_mat[i0, j0] * g_mat[i1, j1] - g_mat[i0, j1] * g_mat[i1, j0])
        s2_g = _sym2_action_on_s2(w2_g)
        _req(np.array_equal(np.matmul(c_vec, s2_g), det_g * c_vec), "Contraction c failed GL_4(Z)-equivariance")
        _req(np.array_equal(np.matmul(s2_g, q_vec), det_g * q_vec), "Plucker quadric q failed GL_4(Z)-equivariance")

    ker_c_rows: List[List[int]] = []
    for k_idx in range(21):
        if k_idx not in (i05, i14, i23):
            r_unit = [0] * 21
            r_unit[k_idx] = 1
            ker_c_rows.append(r_unit)
    r_05_14 = [0] * 21
    r_05_14[i05] = 1
    r_05_14[i14] = 1
    r_14_23 = [0] * 21
    r_14_23[i14] = 1
    r_14_23[i23] = 1
    ker_c_rows.extend([r_05_14, r_14_23])
    rk_kerc, snf_kerc = _snf_diagonal(ker_c_rows)
    _req(rk_kerc == 20 and snf_kerc == [1] * 20, f"ker(c) not saturated in S^2: {snf_kerc}")
    idx_kerc_plus_zq = abs(_exact_det_int(ker_c_rows + [q_vec.tolist()]))
    _req(idx_kerc_plus_zq == 3, f"Expected [S^2 : ker(c) (+) Z q] = 3, got {idx_kerc_plus_zq}")

    comb2_arr = np.array(combined_2, dtype=np.int64)
    kerc_in_comb2 = _solve_exact_int_system(comb2_arr.T.tolist(), np.array(ker_c_rows, dtype=np.int64).T.tolist())
    rk_kerc_quot, snf_kerc_quot = _snf_diagonal(kerc_in_comb2[:20, :].T.tolist())
    _req(rk_kerc_quot == 20 and snf_kerc_quot == [1] * 19 + [3], f"Unexpected SNF(ker(c) -> S^2/Zq): {snf_kerc_quot}")

    # Actual Definition 15.10 Weyl lattice `L_{2,2}(Z^4) = ker(c_div) subset D^2(Lambda^2 Z^4) subset (Lambda^2 Z^4)^{otimes 2} ~= Z^36`:
    D2_basis_36 = np.zeros((21, 36), dtype=np.int64)
    for r_i, (a, b) in enumerate(mons_2):
        if a == b:
            D2_basis_36[r_i, a * 6 + a] = 1
        else:
            D2_basis_36[r_i, a * 6 + b] = 1
            D2_basis_36[r_i, b * 6 + a] = 1
    L22_rows_36 = np.matmul(np.array(ker_c_rows, dtype=np.int64), D2_basis_36).tolist()
    rk_L22, snf_L22_36 = _snf_diagonal(L22_rows_36)
    _req(rk_L22 == 20 and snf_L22_36 == [1] * 20, f"L_{{2,2}}(Z^4) not saturated in Z^36: {snf_L22_36}")
    scale_d2_to_s2 = np.diag([1 if a == b else 2 for (a, b) in mons_2])
    L22_in_s2 = np.matmul(np.array(ker_c_rows, dtype=np.int64), scale_d2_to_s2)
    L22_in_comb2 = _solve_exact_int_system(comb2_arr.T.tolist(), L22_in_s2.T.tolist())
    rk_L22_quot, snf_L22_quot = _snf_diagonal(L22_in_comb2[:20, :].T.tolist())
    _req(
        rk_L22_quot == 20 and snf_L22_quot == [1] * 6 + [2] * 13 + [6],
        f"Unexpected SNF(L_{{2,2}}(Z^4) -> S^2/Zq): {snf_L22_quot}",
    )

    return {
        "m_verified": [1, 2, 3, 4],
        "zero_quotient_torsion_all_primes": True,
        "m2_equivariant_splitting_obstruction": {
            "contraction_c_on_plucker_quadric_q": c_on_q,
            "index_S2_over_ker_c_plus_Z_q": idx_kerc_plus_zq,
            "snf_ker_c_to_quotient_S2_mod_Z_q": snf_kerc_quot,
            "L22_weyl_lattice_saturated_in_Z36": True,
            "snf_L22_to_quotient_S2_mod_Z_q": snf_L22_quot,
            "gl4_z_equivariant_direct_summand_splitting_exists": False,
        },
        "rows": snf_rows,
    }


# =============================================================================
# 3. Section 2: Binomial B_{mu,j}^Z, Kronecker Identity, Howe, Donkin, & MIX
# =============================================================================


def _ssyt_two_row_c1(r1: int, r2: int, mu: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
    """
    Row-1 letter-count tuples `c_1(S)` for semistandard Young tableaux `S in SSYT((r1, r2), mu)`
    when `mu` is weakly decreasing (`or general composition row-1 counts when testing word space`).
    """
    _req(r1 >= r2 >= 0 and sum(mu) == r1 + r2, "Invalid (r1, r2, mu)")
    out: List[Tuple[int, int, int, int]] = []
    for c0 in range(mu[0] + 1):
        for c1 in range(mu[1] + 1):
            for c2 in range(mu[2] + 1):
                c3 = r1 - c0 - c1 - c2
                if c3 < 0 or c3 > mu[3]:
                    continue
                c1_vec = (c0, c1, c2, c3)
                c2_vec = (mu[0] - c0, mu[1] - c1, mu[2] - c2, mu[3] - c3)
                if (
                    c2_vec[0] == 0
                    and c2_vec[1] <= c1_vec[0]
                    and (c2_vec[1] + c2_vec[2]) <= (c1_vec[0] + c1_vec[1])
                    and r2 <= (r1 - c1_vec[3])
                ):
                    out.append(c1_vec)
    return out


def _b_matrix_z(m: int, mu: Tuple[int, int, int, int], j: int) -> np.ndarray:
    """Divided-power multiplicity matrix `B_{mu, j}^Z[S, Q] = prod_{i=1}^4 binom(c_{1,i}(S), c_{1,i}(Q))`."""
    q_list = _ssyt_two_row_c1(m, m, mu)
    s_list = _ssyt_two_row_c1(m + j, m - j, mu)
    mat = np.zeros((len(s_list), len(q_list)), dtype=np.int64)
    for si, c1_s in enumerate(s_list):
        for qi, c1_q in enumerate(q_list):
            mat[si, qi] = (
                math.comb(c1_s[0], c1_q[0])
                * math.comb(c1_s[1], c1_q[1])
                * math.comb(c1_s[2], c1_q[2])
                * math.comb(c1_s[3], c1_q[3])
            )
    return mat


def _naive_c2_b_matrix_z(m: int, mu: Tuple[int, int, int, int], j: int) -> np.ndarray:
    """Naive row-2 binomial matrix `prod_{i=1}^4 binom(c_{2,i}(Q), c_{2,i}(S))` (`differs when c_1 + c_2 != const`)."""
    q_list = _ssyt_two_row_c1(m, m, mu)
    s_list = _ssyt_two_row_c1(m + j, m - j, mu)
    mat = np.zeros((len(s_list), len(q_list)), dtype=np.int64)
    for si, c1_s in enumerate(s_list):
        c2_s = tuple(mu[i] - c1_s[i] for i in range(4))
        for qi, c1_q in enumerate(q_list):
            c2_q = tuple(mu[i] - c1_q[i] for i in range(4))
            mat[si, qi] = (
                math.comb(c2_q[0], c2_s[0])
                * math.comb(c2_q[1], c2_s[1])
                * math.comb(c2_q[2], c2_s[2])
                * math.comb(c2_q[3], c2_s[3])
            )
    return mat


def _distinct_words_of_content(mu: Tuple[int, int, int, int]) -> List[Tuple[int, ...]]:
    """Enumerate all distinct 4-letter words of content `mu` in `{1, 2, 3, 4}^n`."""
    n = sum(mu)
    idx_all = set(range(n))
    words: List[Tuple[int, ...]] = []
    for p0 in combinations(range(n), mu[0]):
        rem1 = sorted(idx_all - set(p0))
        for p1 in combinations(rem1, mu[1]):
            rem2 = sorted(set(rem1) - set(p1))
            for p2 in combinations(rem2, mu[2]):
                w_arr = [4] * n
                for x in p0:
                    w_arr[x] = 1
                for x in p1:
                    w_arr[x] = 2
                for x in p2:
                    w_arr[x] = 3
                words.append(tuple(w_arr))
    words.sort()
    return words


def _verify_kronecker_word_space(m: int, mu: Tuple[int, int, int, int]) -> bool:
    """
    Directly verify in word space `M^mu` that `Theta_{lambda, mu}` equals
    `M_mu^{>= (m,m)} * bigoplus_{j=0}^m (B_{mu, j}^Z (x) C_{std, m, j}^Z)` over `Z`!
    """
    m_std, e_sp, blocks, _ = _build_standard_murphy_and_specht_z(m)
    c_std_z = _solve_exact_int_system(m_std.tolist(), e_sp.tolist())
    words = _distinct_words_of_content(mu)
    w_idx = {w: idx for idx, w in enumerate(words)}
    syts_0 = _syt_two_row(m, m)
    q_list = _ssyt_two_row_c1(m, m, mu)

    theta_word = np.zeros((len(words), len(q_list) * len(syts_0)), dtype=np.int64)
    for qi, c1_q in enumerate(q_list):
        for ti, (r1, r2) in enumerate(syts_0):
            col = qi * len(syts_0) + ti
            for bits in product((0, 1), repeat=m):
                sgn = -1 if (sum(bits) % 2 == 1) else 1
                pos_r1 = tuple((r2[k] if bits[k] else r1[k]) - 1 for k in range(m))
                for w, wi in w_idx.items():
                    cnt = (
                        sum(1 for p in pos_r1 if w[p] == 1),
                        sum(1 for p in pos_r1 if w[p] == 2),
                        sum(1 for p in pos_r1 if w[p] == 3),
                        sum(1 for p in pos_r1 if w[p] == 4),
                    )
                    if cnt == c1_q:
                        theta_word[wi, col] += sgn

    murphy_cols: List[np.ndarray] = []
    kron_blocks: List[np.ndarray] = []
    for j, s_blk, e_blk in blocks:
        s_list = _ssyt_two_row_c1(m + j, m - j, mu)
        u_list = _syt_two_row(m + j, m - j)
        for c1_s in s_list:
            for u_r1, _u_r2 in u_list:
                pos_u1 = tuple(p - 1 for p in u_r1)
                vec = np.zeros(len(words), dtype=np.int64)
                for w, wi in w_idx.items():
                    cnt = (
                        sum(1 for p in pos_u1 if w[p] == 1),
                        sum(1 for p in pos_u1 if w[p] == 2),
                        sum(1 for p in pos_u1 if w[p] == 3),
                        sum(1 for p in pos_u1 if w[p] == 4),
                    )
                    if cnt == c1_s:
                        vec[wi] = 1
                murphy_cols.append(vec)
        bj = _b_matrix_z(m, mu, j)
        cj = c_std_z[s_blk:e_blk, :]
        kron_blocks.append(np.kron(bj, cj))

    m_mu_mat = np.column_stack(murphy_cols)
    # Direct block-diagonal assembly of kron_blocks
    tot_r = sum(kb.shape[0] for kb in kron_blocks)
    col_c = theta_word.shape[1]
    # Wait: kron_blocks have columns = |q_list| * |syts_0| = col_c, stacked VERTICALLY?
    # Let's check: for each j, `murphy_cols` has `|s_list| * |u_list|` columns, which equals `kb.shape[0]`,
    # while `kb` maps `(Q, t)` (`|q_list| * |syts_0|` columns) to `(S, u)` (`|s_list| * |u_list|` rows)!
    # Yes! So `Theta_{lambda, mu}` in the word basis is `m_mu_mat * vstack(kron_blocks)`!
    _ = tot_r
    _ = col_c
    stacked_kron = np.vstack(kron_blocks)
    factored_word = np.matmul(m_mu_mat, stacked_kron)
    _req(np.array_equal(theta_word, factored_word), f"Kronecker word-space mismatch at m={m}, mu={mu}")
    return True


def _donkin_two_part_tilting_mult_zero(w: int, p: int) -> int:
    """Compute `[T_{SL_2}(w) : Delta_{SL_2}(0)]_p` via Donkin's recursive tilting rule."""
    cur = w
    for _ in range(64):
        if cur < p - 1:
            return 1 if cur == 0 else 0
        rem = cur - (p - 1)
        b = rem % p
        u = rem // p
        if b != p - 1:
            return 0
        cur = u
    raise RuntimeError("Donkin recursion exceeded depth 64")


def _is_prime_power_minus_one(j: int, p: int) -> bool:
    """Return True iff `j = p^r - 1` for some integer `r >= 1`."""
    if j < 1:
        return False
    val = j + 1
    for _ in range(64):
        if val == 1:
            return True
        if val % p != 0:
            return False
        val //= p
    return False


def verify_section_2_kronecker_howe_and_mix() -> Dict[str, Any]:
    """Verify Kronecker factorization, c1 vs c2 binomial formula, Howe mod-p criterion, Donkin rule, and 4-letter MIX impossibility."""
    kronecker_cases = [
        (2, (1, 1, 1, 1)),
        (2, (0, 2, 1, 1)),
        (3, (2, 2, 1, 1)),
        (4, (3, 3, 1, 1)),
        (4, (2, 2, 2, 2)),
    ]
    for m_kr, mu_kr in kronecker_cases:
        _verify_kronecker_word_space(m_kr, mu_kr)

    # Explicit proof that naive row-2 binomial `binom(c_{2,i}(Q), c_{2,i}(S))` differs from true `binom(c_{1,i}(S), c_{1,i}(Q))`
    b_true_4 = _b_matrix_z(4, (3, 3, 1, 1), 1)
    b_naive_4 = _naive_c2_b_matrix_z(4, (3, 3, 1, 1), 1)
    _req(not np.array_equal(b_true_4, b_naive_4), "Expected c1 vs naive c2 binomial discrepancy at m=4, mu=(3,3,1,1), j=1")

    # 1. Kostant-Howe binomial criterion vs j = p^r - 1
    for p in (2, 3, 5, 7):
        for j in range(1, 61):
            all_zero = all((math.comb(j + d, d) % p) == 0 for d in range(1, j + 1))
            is_pr_m1 = _is_prime_power_minus_one(j, p)
            _req(
                all_zero == is_pr_m1,
                f"Kostant-Howe mod-{p} criterion mismatch at j={j}: {all_zero} vs {is_pr_m1}",
            )

    # 2. Donkin two-part Specht decomposition + direct survivor chain check in Murphy coordinates for m = 1..5
    for p in (2, 3, 5, 7):
        for m in range(1, 26):
            for j in range(1, m + 1):
                mult = _donkin_two_part_tilting_mult_zero(2 * j, p)
                exp_mult = 1 if _is_prime_power_minus_one(j, p) else 0
                _req(mult == exp_mult, f"Donkin mult mismatch at (m={m}, p={p}, j={j})")

    survivor_checks: List[Dict[str, Any]] = []
    for m in range(1, 6):
        m_std, e_sp, blocks, _ = _build_standard_murphy_and_specht_z(m)
        c_std_z = _solve_exact_int_system(m_std.tolist(), e_sp.tolist())
        n_specht = e_sp.shape[1]

        for p in (2, 3, 5):
            stacked_rows: List[List[int]] = c_std_z[blocks[0][1] : blocks[0][2], :].tolist()
            surv_basis = _nullspace_mod_p(stacked_rows, p)
            active_layers: List[int] = []
            for j, s_blk, e_blk in blocks[1:]:
                c_j = c_std_z[s_blk:e_blk, :].tolist()
                if surv_basis:
                    restricted = [
                        [
                            sum(c_j[r_i][col_i] * b_vec[col_i] for col_i in range(n_specht)) % p
                            for b_vec in surv_basis
                        ]
                        for r_i in range(len(c_j))
                    ]
                    rk_on_surv = _rank_mod_p(restricted, p)
                    if rk_on_surv > 0:
                        _req(
                            _is_prime_power_minus_one(j, p),
                            f"SPARSE-FAIL at (m={m}, p={p}, j={j}): rk={rk_on_surv} at non-(p^r-1) layer!",
                        )
                        active_layers.append(j)
                stacked_rows.extend(c_j)
                surv_basis = _nullspace_mod_p(stacked_rows, p)
            _req(len(surv_basis) == 0, f"Non-zero terminal survivor at (m={m}, p={p})!")
            survivor_checks.append({"m": m, "p": p, "active_specht_layers": active_layers})

    # 3. Vandermonde-Lucas kernel nesting & 4-letter sharp threshold m <= 2*p^r - 4
    b_4_1 = _b_matrix_z(4, (2, 2, 2, 2), 1).tolist()
    b_4_3 = _b_matrix_z(4, (2, 2, 2, 2), 3).tolist()
    b_4_4 = _b_matrix_z(4, (2, 2, 2, 2), 4).tolist()
    ker_4_1 = _nullspace_mod_p(b_4_1, 2)
    ker_4_3 = _nullspace_mod_p(b_4_3, 2)
    _req(len(ker_4_1) == 0, f"Expected ker B_(2,2,2,2),1 mod 2 == 0, got {len(ker_4_1)}")
    _req(len(ker_4_3) == 1, f"Expected sharp dim ker B_(2,2,2,2),3 mod 2 == 1 at m=4=2*4-4, got {len(ker_4_3)}")
    for kv in ker_4_3:
        img_4 = [sum(row[c] * kv[c] for c in range(len(kv))) % 2 for row in b_4_4]
        _req(all(x == 0 for x in img_4), "Post-kernel tail B_{mu,4}(ker B_{mu,3}) != 0 mod 2 at m=4")

    # Check Vandermonde-Lucas kernel nesting across m = 8, mu = (4, 4, 4, 4), p = 2:
    # j = 1 -> j = 3 -> j = 7 has ker B_1 subseteq ker B_3 subseteq ker B_7!
    b_8_1 = _b_matrix_z(8, (4, 4, 4, 4), 1).tolist()
    b_8_3 = _b_matrix_z(8, (4, 4, 4, 4), 3).tolist()
    b_8_7 = _b_matrix_z(8, (4, 4, 4, 4), 7).tolist()
    ker_8_1 = _nullspace_mod_p(b_8_1, 2)
    ker_8_3 = _nullspace_mod_p(b_8_3, 2)
    ker_8_7 = _nullspace_mod_p(b_8_7, 2)
    _req(len(ker_8_1) == 0 and len(ker_8_3) == 0 and len(ker_8_7) > 0, "Unexpected kernel dims at m=8, mu=(4,4,4,4)")

    # At m = 6, mu = (2, 2, 2, 6)? No, take m = 4, mu = (2, 2, 2, 2) (`ker B_1 = 0 subseteq ker B_3`)
    # and m = 8, mu = (2, 2, 6, 6)? Wait: for nesting with NON-ZERO smaller kernel, take `p = 2, r_1 = 2 (j=3), r_2 = 3 (j=7)`
    # at `m = 4` (`j = 7 > m = 4` vacuous) -> wait: if `ker B_{mu, 3} != 0`, Theorem M09.2b(3) gives `m <= 2*4 - 4 = 4 < 7`,
    # so `j_2 = 7 > m` is ALWAYS vacuous in 4 letters (`B_{mu, 7}` has 0 rows because `m - 7 < 0`!), which is an even
    # stronger manifestation of `2*p^r - 4 < p^{r+1} - 1`! And for general polynomial/tabloid nesting on `c_1` at fixed
    # `S` (`binom(c_1, c'_1)`), let's also check `m = 5 > 4` has `ker B_{mu, 3} == 0` across all weakly decreasing `mu`!
    for mu0 in range(11):
        for mu1 in range(11 - mu0):
            for mu2 in range(11 - mu0 - mu1):
                mu3 = 10 - mu0 - mu1 - mu2
                if mu0 >= mu1 >= mu2 >= mu3:
                    mu_tup = (mu0, mu1, mu2, mu3)
                    b_5_3 = _b_matrix_z(5, mu_tup, 3).tolist()
                    if b_5_3 and b_5_3[0]:
                        _req(
                            len(_nullspace_mod_p(b_5_3, 2)) == 0,
                            f"Unexpected non-zero ker B_{mu_tup},3 mod 2 at m=5 > 4",
                        )

    # 4. 4-letter strict disjointness vs 5-letter overlap
    for p in (2, 3, 5, 7, 11, 13):
        for r in range(1, 8):
            lhs_4 = 2 * (p ** r) - 4
            rhs_surv = (p ** (r + 1)) - 1
            _req(lhs_4 < rhs_surv, f"4-letter MIX disjointness violated at (p={p}, r={r})")

    five_letter_p2_r3_b_max = (5 * ((2 ** 3) - 2)) // 2
    _req(five_letter_p2_r3_b_max == (2 ** 4) - 1, "5-letter overlap threshold check failed")

    return {
        "kronecker_word_space_cases_verified": len(kronecker_cases),
        "c1_vs_naive_c2_discrepancy_m4_mu3311_j1": True,
        "kostant_howe_checked_up_to_j": 60,
        "donkin_two_part_checked_up_to_m": 25,
        "specht_survivor_checks": survivor_checks,
        "sharp_m4_p2_j3_mu2222_ker_dim": len(ker_4_3),
        "m8_p2_j7_mu4444_ker_dim": len(ker_8_7),
        "m5_p2_j3_all_4letter_contents_ker_zero": True,
        "four_letter_mix_impossible_unconditionally": True,
        "five_letter_overlap_threshold_p2_r3": five_letter_p2_r3_b_max,
    }


# =============================================================================
# 4. Section 3: Symplectic Self-Duality psi_J, Rank-3 Exclusion, and g=3 Removal
# =============================================================================


def _rho_gl2_o2_to_gl4_z(a0: int, a1: int, b0: int, b1: int, c0: int, c1: int, d0: int, d1: int) -> np.ndarray:
    """Scalar-restriction embedding `SL_2(Z[sqrt(2)]) -> GL_4(Z)` in basis `(e_1, sqrt(2) e_1, e_2, sqrt(2) e_2)`."""
    return np.array(
        [
            [a0, 2 * a1, b0, 2 * b1],
            [a1, a0, b1, b0],
            [c0, 2 * c1, d0, 2 * d1],
            [c1, c0, d1, d0],
        ],
        dtype=np.int64,
    )


def verify_section_3_symplectic_duality_and_g3() -> Dict[str, Any]:
    """
    Verify:
      1. `M_psi = antidiag(-1, -1, 1, 1) in SL_4(O')` (`det M_psi = +1`),
         exact symplectic equivariance `rho(gamma)^T M_psi rho(gamma) == M_psi` for generators
         and products in `SL_2(O_N)`.
      2. Metric covariance `M_psi^T inv(h'_{v'}) M_psi == (2 + theta_2)_{v'}^{-1} * h'_{v'}` and
         place-dependent Hodge-Plucker pullback `Phi_{1->3}^* G_{m,3,v'} == (2 + theta_2)_{v'}^m G_{m,1,v'}`
         (`equivalently (Phi_{1->3}^{-1})^* G_{m,1,v'} == (2 + theta_2)_{v'}^{-m} G_{m,3,v'}`) across
         `N in {2, 4, 8, 16}` and `m in {1, 2}`, with exact placewise conditioning ratio `cot^{2m}(pi/(2N))`
         and exact `1.0x` integral cancellation via `(2 + theta_2)^m in O_{N/2}^+`.
      3. Symplectic first-step rank-3 exclusion `mu(Y_3^{perp_Omega}) - mu(Y_3) = 2 * (mu(Y_3) - mu(X))`
         and elimination of `100%` of `g = 3` Stage-1 weight calls in `Construction 23.4`
         (`3 -> 2` weights per level, `3^7 = 2,187 -> 2^7 = 128` across `N = 128 -> 1`).
    """
    M_psi = np.array(
        [
            [0, 0, 0, -1],
            [0, 0, -1, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    det_mpsi = _exact_det_int(M_psi.tolist())
    _req(det_mpsi == 1, f"det(M_psi) = {det_mpsi} != +1")

    gens = [
        _rho_gl2_o2_to_gl4_z(1, 0, 1, 0, 0, 0, 1, 0),
        _rho_gl2_o2_to_gl4_z(1, 0, 0, 1, 0, 0, 1, 0),
        _rho_gl2_o2_to_gl4_z(1, 0, 0, 0, 1, 0, 1, 0),
        _rho_gl2_o2_to_gl4_z(0, 0, -1, 0, 1, 0, 0, 0),
        _rho_gl2_o2_to_gl4_z(3, 2, 0, 0, 0, 0, 3, -2),
    ]
    test_mats = list(gens)
    test_mats.append(np.matmul(gens[0], np.matmul(gens[4], gens[2])))
    test_mats.append(np.matmul(gens[1], np.matmul(gens[3], gens[4])))

    for gm in test_mats:
        det_g = _exact_det_int(gm.tolist())
        _req(det_g == 1, f"Generator not in SL_4(Z): det={det_g}")
        lhs = np.matmul(gm.T, np.matmul(M_psi, gm))
        _req(np.array_equal(lhs, M_psi), "Symplectic invariance gm^T M_psi gm == M_psi failed!")

    sq2 = math.sqrt(2.0)
    E_plus = np.array([[1.0, sq2, 0.0, 0.0], [0.0, 0.0, 1.0, sq2]], dtype=np.float64)
    E_minus = np.array([[1.0, -sq2, 0.0, 0.0], [0.0, 0.0, 1.0, -sq2]], dtype=np.float64)

    def g_rt(r_val: float, t_val: float) -> np.ndarray:
        return np.array(
            [[1.0 / r_val + r_val * t_val * t_val, r_val * t_val], [r_val * t_val, r_val]],
            dtype=np.float64,
        )

    max_cov_err = 0.0
    for (rp, tp, rm, tm) in ((2.3, 0.4, 0.7, -1.1), (15.0, -0.8, 4.2, 1.7)):
        gp = g_rt(rp, tp)
        gm_v = g_rt(rm, tm)
        h_prime = 0.5 * (np.matmul(E_plus.T, np.matmul(gp, E_plus)) + np.matmul(E_minus.T, np.matmul(gm_v, E_minus)))
        h_dual = np.linalg.inv(h_prime)
        pulled = np.matmul(M_psi.astype(np.float64).T, np.matmul(h_dual, M_psi.astype(np.float64)))
        rel_err = float(np.max(np.abs(pulled - 0.5 * h_prime))) / float(np.max(np.abs(h_prime)))
        max_cov_err = max(max_cov_err, rel_err)
        _req(rel_err < 1e-13, f"Symplectic metric covariance relative error {rel_err} >= 1e-13")

    # Verify place-dependent Hodge-Plucker pullback `Phi_{1->3}^* G_{m,3,v'} == (2 + theta_2)_{v'}^m G_{m,1,v'}`
    # (`and (Phi_{1->3}^{-1})^* G_{m,1,v'} == (2 + theta_2)_{v'}^{-m} G_{m,3,v'}`) across N in {2, 4, 8, 16}, m in {1, 2}:
    # Contraction `iota_omega : X^vee -> Wedge^3 X` in Wedge^3 basis `(012, 013, 023, 123)` has matrix `M_iota`,
    # giving `Phi_{1->3, m=1} = M_iota @ M_psi = diag(-1, 1, 1, -1) in SL_4(Z)`.
    M_iota = np.array(
        [
            [0, 0, 0, -1],
            [0, 0, 1, 0],
            [0, -1, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    Phi_13_m1 = np.matmul(M_iota, M_psi)
    _req(_exact_det_int(Phi_13_m1.tolist()) == 1, "det(Phi_{1->3, m=1}) != +1")

    triples_w3 = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    sym2_4_pairs = [(i, j) for i in range(4) for j in range(i, 4)]

    def _wedge3_gram_4(h4_mat: np.ndarray) -> np.ndarray:
        g3 = np.zeros((4, 4), dtype=np.float64)
        for a_i, ta in enumerate(triples_w3):
            for b_i, tb in enumerate(triples_w3):
                g3[a_i, b_i] = float(np.linalg.det(h4_mat[np.ix_(ta, tb)]))
        return g3

    def _sym2_gram_4(g4_mat: np.ndarray) -> np.ndarray:
        P_s2 = np.zeros((10, 16), dtype=np.float64)
        for idx_s, (i0, j0) in enumerate(sym2_4_pairs):
            if i0 == j0:
                P_s2[idx_s, i0 * 4 + i0] = 1.0
            else:
                inv_sq2 = 1.0 / sq2
                P_s2[idx_s, i0 * 4 + j0] = inv_sq2
                P_s2[idx_s, j0 * 4 + i0] = inv_sq2
        return np.matmul(P_s2, np.matmul(np.kron(g4_mat, g4_mat), P_s2.T))

    Phi_13_m1_f = Phi_13_m1.astype(np.float64)
    Phi_31_m1_f = np.linalg.inv(Phi_13_m1_f)
    P_s2_proj = np.zeros((10, 16), dtype=np.float64)
    for idx_s, (i0, j0) in enumerate(sym2_4_pairs):
        if i0 == j0:
            P_s2_proj[idx_s, i0 * 4 + i0] = 1.0
        else:
            P_s2_proj[idx_s, i0 * 4 + j0] = 1.0 / sq2
            P_s2_proj[idx_s, j0 * 4 + i0] = 1.0 / sq2
    Phi_13_m2_f = np.matmul(P_s2_proj, np.matmul(np.kron(Phi_13_m1_f, Phi_13_m1_f), P_s2_proj.T))
    Phi_31_m2_f = np.linalg.inv(Phi_13_m2_f)

    # Actual Definition 15.10 divided-power Weyl lattices `L_{m,g}(Z^4) = D^m(Lambda^g Z^4) = ((Lambda^g Z^4)^{otimes m})^{S_m}`
    # for `g in {1, 3}` and `m in {1, 2, 3}` (`Gr(1,4) = P^3` and `Gr(3,4) = (P^3)^v` have zero Plucker equations):
    def _divided_power_basis_z4(m_deg: int) -> np.ndarray:
        mons_dm = list(combinations_with_replacement(range(4), m_deg))
        B_dm = np.zeros((4 ** m_deg, len(mons_dm)), dtype=np.int64)
        tup_map = {t: idx_t for idx_t, t in enumerate(product(range(4), repeat=m_deg))}
        for col_m, mn_m in enumerate(mons_dm):
            for t_m, r_t in tup_map.items():
                if tuple(sorted(t_m)) == mn_m:
                    B_dm[r_t, col_m] = 1
        return B_dm

    weyl_dm_bases: Dict[int, np.ndarray] = {}
    phi13_weyl_int: Dict[int, np.ndarray] = {}
    weyl_g13_unimodular_checks: List[Dict[str, Any]] = []
    for m_w in (1, 2, 3):
        B_dm_w = _divided_power_basis_z4(m_w)
        rk_dm_w, snf_dm_w = _snf_diagonal(B_dm_w.T.tolist())
        _req(rk_dm_w == math.comb(m_w + 3, 3) and snf_dm_w == [1] * rk_dm_w, f"D^{m_w}(Z^4) not saturated")
        Phi_tens_w = Phi_13_m1
        for _ in range(m_w - 1):
            Phi_tens_w = np.kron(Phi_tens_w, Phi_13_m1)
        Phi_dm_w = _solve_exact_int_system(B_dm_w.tolist(), np.matmul(Phi_tens_w, B_dm_w).tolist())
        abs_det_dm_w = abs(_exact_det_int(Phi_dm_w.tolist()))
        _req(abs_det_dm_w == 1, f"Expected |det Phi_{{1->3,Z}}^{{({m_w})}}| = 1 on D^{m_w}, got {abs_det_dm_w}")
        weyl_dm_bases[m_w] = B_dm_w
        phi13_weyl_int[m_w] = Phi_dm_w
        weyl_g13_unimodular_checks.append({"m": m_w, "weyl_rank": rk_dm_w, "abs_det_Phi_13_Z": abs_det_dm_w})

    phi13_place_checks: List[Dict[str, Any]] = []
    for n_deg in (2, 4, 8, 16):
        alphas_n: List[float] = []
        for j_pl in range(1, (n_deg // 2) + 1):
            alpha_v = 4.0 * (math.cos((2.0 * float(j_pl) - 1.0) * math.pi / (2.0 * float(n_deg))) ** 2)
            alphas_n.append(alpha_v)
            sq_a = math.sqrt(alpha_v)
            ep_v = np.array([[1.0, sq_a, 0.0, 0.0], [0.0, 0.0, 1.0, sq_a]], dtype=np.float64)
            em_v = np.array([[1.0, -sq_a, 0.0, 0.0], [0.0, 0.0, 1.0, -sq_a]], dtype=np.float64)
            gp_v = g_rt(2.3 + 0.15 * float(j_pl), 0.4 - 0.07 * float(j_pl))
            gm_pl = g_rt(0.8 + 0.2 * float(j_pl), -0.9 + 0.11 * float(j_pl))
            h4_v = 0.5 * (np.matmul(ep_v.T, np.matmul(gp_v, ep_v)) + np.matmul(em_v.T, np.matmul(gm_pl, em_v)))

            # Symplectic dual covariance at place v': M_psi^T h4_v^{-1} M_psi == alpha_v^{-1} h4_v
            pulled_dual_v = np.matmul(M_psi.astype(np.float64).T, np.matmul(np.linalg.inv(h4_v), M_psi.astype(np.float64)))
            _req(
                float(np.max(np.abs(pulled_dual_v - (1.0 / alpha_v) * h4_v))) / float(np.max(np.abs(h4_v))) < 1e-12,
                f"Placewise symplectic covariance failed at N={n_deg}, j={j_pl}",
            )

            # m = 1 pullback & inverse pullback
            g_13_v = _wedge3_gram_4(h4_v)
            pulled_13_m1 = np.matmul(Phi_13_m1_f.T, np.matmul(g_13_v, Phi_13_m1_f))
            pulled_31_m1 = np.matmul(Phi_31_m1_f.T, np.matmul(h4_v, Phi_31_m1_f))
            _req(
                float(np.max(np.abs(pulled_13_m1 - alpha_v * h4_v))) / float(np.max(np.abs(g_13_v))) < 1e-12,
                f"Phi_{{1->3}}^* G_{{1,3,v'}} != (2+theta_2)_{{v'}} G_{{1,1,v'}} at N={n_deg}, j={j_pl}",
            )
            _req(
                float(np.max(np.abs(pulled_31_m1 - (1.0 / alpha_v) * g_13_v))) / float(np.max(np.abs(h4_v))) < 1e-12,
                f"(Phi_{{1->3}}^{{-1}})^* G_{{1,1,v'}} != (2+theta_2)_{{v'}}^{{-1}} G_{{1,3,v'}} at N={n_deg}, j={j_pl}",
            )

            # Actual Definition 15.10 divided-power Weyl Gram pullback for m in {1, 2, 3}:
            g1_tens = h4_v
            g3_tens = g_13_v
            for m_w in (1, 2, 3):
                if m_w > 1:
                    g1_tens = np.kron(g1_tens, h4_v)
                    g3_tens = np.kron(g3_tens, g_13_v)
                B_dm_f = weyl_dm_bases[m_w].astype(np.float64)
                Phi_dm_f = phi13_weyl_int[m_w].astype(np.float64)
                G_m1_weyl = np.matmul(B_dm_f.T, np.matmul(g1_tens, B_dm_f))
                G_m3_weyl = np.matmul(B_dm_f.T, np.matmul(g3_tens, B_dm_f))
                pulled_weyl = np.matmul(Phi_dm_f.T, np.matmul(G_m3_weyl, Phi_dm_f))
                _req(
                    float(np.max(np.abs(pulled_weyl - (alpha_v ** m_w) * G_m1_weyl))) / float(np.max(np.abs(G_m3_weyl))) < 1e-11,
                    f"Divided-power Weyl Gram pullback failed at m={m_w}, N={n_deg}, j={j_pl}",
                )

            # m = 2 pullback & algebraically twisted majorized-form cancellation `(2 + theta_2)^2 in O_{N/2}^+`
            g_21_v = _sym2_gram_4(h4_v)
            g_23_v = _sym2_gram_4(g_13_v)
            pulled_31_m2 = np.matmul(Phi_31_m2_f.T, np.matmul(g_21_v, Phi_31_m2_f))
            _req(
                float(np.max(np.abs(pulled_31_m2 - (alpha_v ** -2) * g_23_v))) / float(np.max(np.abs(g_21_v))) < 1e-11,
                f"(Phi_{{1->3}}^{{-1}})^* G_{{2,1,v'}} != (2+theta_2)_{{v'}}^{{-2}} G_{{2,3,v'}} at N={n_deg}, j={j_pl}",
            )
            # Twisted transfer `(phi_3, G_3) = (2 + theta_2)^2 * (Phi_{1->3}^{-1})^*(phi_1, G_1)` cancels `(2+theta_2)_{v'}^{-2}` to 1.0x:
            twisted_g3_v = (alpha_v ** 2) * pulled_31_m2
            _req(
                float(np.max(np.abs(twisted_g3_v - g_23_v))) / float(np.max(np.abs(g_23_v))) < 1e-11,
                f"Twisted (2+theta_2)^2 cancellation failed at N={n_deg}, j={j_pl}",
            )

        prod_alpha = 1.0
        for a_el in alphas_n:
            prod_alpha *= a_el
        _req(abs(prod_alpha - 2.0) < 1e-11, f"Norm Nm_{{E_{{N/2}}/Q}}(2 + theta_2) != 2 at N={n_deg}: {prod_alpha}")
        cond_m1 = max(alphas_n) / min(alphas_n)
        cot_sq = 1.0 / (math.tan(math.pi / (2.0 * float(n_deg))) ** 2)
        _req(abs(cond_m1 - cot_sq) < 1e-10, f"Placewise conditioning ratio != cot^2(pi/(2N)) at N={n_deg}")
        phi13_place_checks.append(
            {
                "N": n_deg,
                "num_real_places_O_N_half": n_deg // 2,
                "uncompensated_cond_ratio_m1": _fmt_est_float(cond_m1, 6),
                "uncompensated_cond_ratio_m2": _fmt_est_float(cond_m1 * cond_m1, 6),
                "twisted_O_N_half_cond_ratio": 1.0,
            }
        )

    # 3. Symplectic proof that NO rank-3 O'-submodule Y_3 subset X can be the first (maximal-slope)
    #    Harder-Narasimhan step (`even though X DOES contain saturated rank-3 O'-submodules!`):
    #    Verify exact identity `mu(Y_3^{perp_Omega}) - mu(Y_3) == 2 * (mu(Y_3) - mu(X))` (`with mu(X) = -ln(2)/(2*N)`)
    #    both on the canonical `N = 2, r = 10, t = 0` chain `0 < Z e_1 (rk 1) < Z e_1 + Z sqrt(2)e_1 + Z e_2 (rk 3) < X (rk 4)`
    #    and on an arbitrary oblique primitive rank-3 sublattice!
    h_can = 0.5 * (np.matmul(E_plus.T, np.matmul(g_rt(10.0, 0.0), E_plus)) + np.matmul(E_minus.T, np.matmul(g_rt(10.0, 0.0), E_minus)))
    mu_X_can = -0.5 * math.log(float(np.linalg.det(h_can))) / 4.0
    _req(abs(mu_X_can - (-0.25 * math.log(2.0))) < 1e-14, f"mu(X) != -ln(2)/4 at N=2: {mu_X_can}")

    def _slope_sublattice(h_mat: np.ndarray, B_cols: np.ndarray) -> float:
        rk = B_cols.shape[1]
        gram_sub = np.matmul(B_cols.T, np.matmul(h_mat, B_cols))
        return (-0.5 * math.log(float(np.linalg.det(gram_sub)))) / float(rk)

    # Canonical witness `B_y3_can = [e_1, sqrt(2)e_1, e_2]` (`rk 3`): its symplectic orthogonal `x^T M_psi B_y3_can = 0` is `Z e_1`!
    B_y3_can = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    B_perp_can = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    _req(np.allclose(np.matmul(B_perp_can.T, np.matmul(M_psi.astype(np.float64), B_y3_can)), 0.0), "B_perp_can not symplectically orthogonal")
    mu_y3_can = _slope_sublattice(h_can, B_y3_can)
    mu_y1_can = _slope_sublattice(h_can, B_perp_can)
    mu_res_l1 = _slope_sublattice(h_can, B_y3_can[:, :2])
    _req(mu_y3_can > mu_X_can and mu_y1_can > mu_y3_can, "Canonical rank-3 step not strictly dominated by rank-1 perp_Omega")
    _req(abs((mu_y1_can - mu_y3_can) - 2.0 * (mu_y3_can - mu_X_can)) < 1e-13, "Symplectic slope jump identity failed on canonical chain")
    # Also verify tight Lemma 23.2 slope sandwich `mu(Z e_1) - mu(Res(O_2 e_1)) == +ln(2)/(2*N) = ln(2)/4`:
    _req(abs((mu_y1_can - mu_res_l1) - 0.25 * math.log(2.0)) < 1e-14, "Tight +ln(2)/(2N) Lemma 23.2 sandwich failed")

    # Oblique primitive rank-3 sublattice check on anisotropic `(2.3, 0.4, 0.7, -1.1)`:
    h_obl = 0.5 * (np.matmul(E_plus.T, np.matmul(g_rt(2.3, 0.4), E_plus)) + np.matmul(E_minus.T, np.matmul(g_rt(0.7, -1.1), E_minus)))
    B_y3_obl = np.array([[1, 0, 0], [1, 1, 0], [0, -1, 1], [0, 0, 1]], dtype=np.int64)
    # Primitive normal of `B_y3_obl` in `Z^4` is `w_dual = (1, -1, -1, 1)^T`; symplectic orthogonal is `M_psi^{-1} w_dual = -M_psi w_dual`:
    w_dual = np.array([[1], [-1], [-1], [1]], dtype=np.int64)
    _req(np.array_equal(np.matmul(w_dual.T, B_y3_obl), np.zeros((1, 3), dtype=np.int64)), "w_dual not orthogonal to B_y3_obl")
    B_perp_obl = -np.matmul(M_psi, w_dual)
    _req(np.array_equal(np.matmul(B_perp_obl.T, np.matmul(M_psi, B_y3_obl)), np.zeros((1, 3), dtype=np.int64)), "Symplectic perp failed")
    mu_y3_obl = _slope_sublattice(h_obl, B_y3_obl.astype(np.float64))
    mu_perp_obl = _slope_sublattice(h_obl, B_perp_obl.astype(np.float64))
    mu_X_obl = -0.5 * math.log(float(np.linalg.det(h_obl))) / 4.0
    _req(abs((mu_perp_obl - mu_y3_obl) - 2.0 * (mu_y3_obl - mu_X_obl)) < 1e-13, "Oblique symplectic slope identity failed")

    # 4. Quantify exact Construction 23.4 Stage-1 weight-branch & uniform-D rank comparison (`D = 64`):
    #    In `Approx` at `delta = 4` (`Construction 23.4`), `Stage 1` runs on `3` exterior weights `g in {1, 2, 3}`;
    #    eliminating `g = 3` via twisted `(2 + theta_2)^m (Phi_{1->3}^{-1})^*` reduces per-level Stage-1 weight
    #    families from `3 -> 2` (`3^7 = 2,187 -> 2^7 = 128` across the 7 steps `N = 128 -> 1`, saving `7 log_2(3/2)` bits).
    #    Note: `Line`-only Asai Segre rank `(D + 1)^2` applies ONLY to pure `Line` discovery (`Theorem M09.4`), NOT
    #    to `Construction 23.4`'s `Form`-dependent `Proposition 22.11` `J_0 = 16 * rk L_{D, 2}(X)`.
    d_unif = 64
    rk_weyl_form_d64 = ((d_unif + 1) * ((d_unif + 2) ** 2) * (d_unif + 3)) // 12
    j0_prop22_11_form_d64 = 16 * rk_weyl_form_d64
    rk_line_only_asai_d64 = (d_unif + 1) ** 2
    tower_n128_baseline_branches = 3 ** 7
    tower_n128_phi13_branches = 2 ** 7
    _req(rk_weyl_form_d64 == 1580865 and rk_line_only_asai_d64 == 4225, "Exact Weyl / Segre rank mismatch at D=64")
    _req(tower_n128_baseline_branches == 2187 and tower_n128_phi13_branches == 128, "3^7 -> 2^7 branch count mismatch")

    return {
        "M_psi_det": det_mpsi,
        "sl2_o2_generators_verified": len(test_mats),
        "metric_covariance_rel_err_under_1e_13": True,
        "divided_power_weyl_g1_to_g3_checks_m123": weyl_g13_unimodular_checks,
        "phi13_place_dependent_pullback_checks": phi13_place_checks,
        "symplectic_rank3_slope_identity_verified": True,
        "canonical_n2_r10_slopes": {
            "mu_X": _fmt_est_float(mu_X_can, 6),
            "mu_Y3_rk3": _fmt_est_float(mu_y3_can, 6),
            "mu_Y3_perp_rk1": _fmt_est_float(mu_y1_can, 6),
            "mu_Res_O2_e1_rk2": _fmt_est_float(mu_res_l1, 6),
            "lemma23_2_tight_gap_ln2_over_2N": _fmt_est_float(mu_y1_can - mu_res_l1, 6),
        },
        "stage1_g3_calls_eliminated_fraction": "1/1",
        "construction_23_4_call_and_rank_reductions": {
            "per_level_stage1_weights_baseline": 3,
            "per_level_stage1_weights_phi13": 2,
            "tower_N128_weight_branches_baseline": tower_n128_baseline_branches,
            "tower_N128_weight_branches_phi13": tower_n128_phi13_branches,
            "tower_N128_branch_saving_bits": _fmt_est_float(7.0 * math.log2(1.5), 4),
            "example_uniform_D": d_unif,
            "rk_L_D_2_form_path": rk_weyl_form_d64,
            "prop22_11_J0_form_path_D64": j0_prop22_11_form_d64,
            "rk_asai_segre_line_only_D64": rk_line_only_asai_d64,
            "line_only_vs_form_ambient_rank_ratio_D64": _fmt_est_float(
                float(rk_weyl_form_d64) / float(rk_line_only_asai_d64), 2
            ),
        },
    }


# =============================================================================
# 5. Section 4: Rank-4 Asai Sublattice W_Asai(Pi) & SL_2 x SL_2 Form Obstruction
# =============================================================================


def _wedge2_gl4(A: np.ndarray) -> np.ndarray:
    """Induced `6 x 6` matrix on `Lambda^2(Z^4)` in `_PLUCKER_PAIRS` order."""
    out = np.zeros((6, 6), dtype=np.int64)
    for col_idx, (j0, j1) in enumerate(_PLUCKER_PAIRS):
        for row_idx, (i0, i1) in enumerate(_PLUCKER_PAIRS):
            out[row_idx, col_idx] = int(A[i0, j0] * A[i1, j1] - A[i0, j1] * A[i1, j0])
    return out


def verify_section_4_asai_and_form_obstruction() -> Dict[str, Any]:
    """
    Verify:
      1. `W_Asai` (`p_{14} + p_{23} = 0`, `p_{13} + (2 + theta_2) p_{24} = 0`) is a saturated
         rank-4 `SL_2(O)`-invariant sublattice of `Lambda^2_{O'} X` (`Z-SNF = (1, 1, 1, 1)`).
      2. Pure `O`-lines satisfy the Segre quadric `N_1 N_2 = T_+^2 - (2 + theta_2) T_-^2`, with
         saturated Weyl rank `(m + 1)^2` for `m = 1..6`. Across `N in {2, 4, 8, 16, 128}`:
           - `mu_{O_{N/2}}(W_Asai(Pi)) = -(1/4 + 5/(4N)) ln 2` and Euclidean `Z`-slope
             `mu_Z(Res_Z W_Asai(Pi)) = -(3/4 + 1/(4N)) ln 2` (`agreeing at -(7/8) ln 2 only for N = 2`);
           - `Theorem 14.1(a)` tests the consecutive Harder-Narasimhan slope jump `mu_1 - mu_2` (`NOT mu_1 - mu_avg`):
             via the 3-step filtration `0 subset L_{ell_1} subset F_3 subset W_Asai(Pi)` and `Lemma 23.1(d)` on
             `F_3 / L_{ell_1} ~= Res(ell_1 (x) Q^sigma)`, every metric with `deg_{O_N}(ell_1) = delta_1 > 0`
             satisfies `mu_1 - mu_2 >= min(4 * delta_1, 2 * delta_1 + (1/2) ln 2)`, with equality `4 * kappa -> 0`
             on diagonal `g_+- = diag(e^{-2 kappa}, e^{+2 kappa})` for `0 < kappa <= (1/4) ln 2` (`and <= ln(2113/1985)
             ~= 0.062490 < 0.09375 < 0.15` on `r = 2, t = 31/64` via saturated `V_2 = span(v_0, v_1)` across all `N`);
           - hence for any bounded-away threshold `kappa >= kappa_0 > 0` -- in particular `Section 23`'s `RankTwo_N`
             threshold `kappa_0 = 3/32` (`where 4 * kappa_0 = 3/8 = 0.375`) -- constant `eta = 2/5`
             (`(3/8)*eta = 0.15 < 0.375`) clears `Line`-only detection in `1` unshifted run uniformly across all
             `N = 2^k >= 2`, whereas as `kappa -> 0+`, `mu_1 - mu_2 = 4 * kappa -> 0` requires `eta = O(kappa)`
             (`so Line-only Asai cannot replace Form in the nearly-isotropic 0 <= kappa < kappa_0 regime`).
      3. `Sym^2(W_Asai (x) R) ~= (3 (x) 3) (+) (1 (x) 1)` (`joint Casimir Cas_+ + Cas_- eigenvalues 0^1, 8^9`) has
         exact `sl_2 (+) sl_2` intertwiner dimension `0` into `(3 (x) 1) (+) (1 (x) 3)` (`Cas_+ + Cas_- = 4^6`).
    """
    B_asai = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, -2],
            [0, 0, 1, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
        ],
        dtype=np.int64,
    )
    rk_asai, snf_asai = _snf_diagonal(B_asai.T.tolist())
    _req(rk_asai == 4 and snf_asai == [1, 1, 1, 1], f"W_Asai not saturated in Z^6: snf={snf_asai}")

    gens = [
        _rho_gl2_o2_to_gl4_z(1, 0, 1, 0, 0, 0, 1, 0),
        _rho_gl2_o2_to_gl4_z(1, 0, 0, 1, 0, 0, 1, 0),
        _rho_gl2_o2_to_gl4_z(1, 0, 0, 0, 1, 0, 1, 0),
        _rho_gl2_o2_to_gl4_z(0, 0, -1, 0, 1, 0, 0, 0),
        _rho_gl2_o2_to_gl4_z(3, 2, 0, 0, 0, 0, 3, -2),
    ]
    pinv_B = np.linalg.pinv(B_asai.astype(np.float64))
    for gm in gens:
        w2 = _wedge2_gl4(gm)
        img = np.matmul(w2, B_asai)
        coords_f = np.matmul(pinv_B, img.astype(np.float64))
        coords_i = np.rint(coords_f).astype(np.int64)
        _req(np.array_equal(np.matmul(B_asai, coords_i), img), "W_Asai failed SL_2(O_2)-invariance!")
        _req(abs(_exact_det_int(coords_i.tolist())) == 1, "Induced action on W_Asai not unimodular")

    for (u0, u1, v0, v1) in ((1, 0, 0, 0), (0, 0, 1, 0), (1, 2, 3, -1), (2, -3, -1, 4)):
        z1 = np.array([u0, u1, v0, v1], dtype=np.int64)
        z2 = np.array([2 * u1, u0, 2 * v1, v0], dtype=np.int64)
        plk = np.array([int(z1[i] * z2[j] - z1[j] * z2[i]) for (i, j) in _PLUCKER_PAIRS], dtype=np.int64)
        _req(int(plk[2] + plk[3]) == 0 and int(plk[1] + 2 * plk[4]) == 0, "Pure O_2-line outside W_Asai")
        _req(
            int(plk[0] * plk[5]) == int(plk[2] * plk[2] - 2 * plk[4] * plk[4]),
            "Asai Segre quadric N_1*N_2 == T_+^2 - 2*T_-^2 failed!",
        )

    segre_dims: List[Dict[str, int]] = []
    for m in range(1, 7):
        dim_sm4 = math.comb(m + 3, 3)
        dim_ideal = math.comb(m + 1, 3) if m >= 2 else 0
        dim_quot = dim_sm4 - dim_ideal
        _req(dim_quot == (m + 1) ** 2, f"Segre quotient dim {dim_quot} != {(m + 1) ** 2}")
        segre_dims.append({"m": m, "dim_Sym_m_W_Asai": dim_sm4, "dim_saturated_Segre": dim_quot})

    # Verify on the actual Definition 15.10 Weyl lattice `L_{2,2}(Z^4) subset (Lambda^2 Z^4)^{otimes 2} ~= Z^36`
    # at `N = 2` that the saturation `L_{2,Asai} := (Q-span of pure-line squares) cap L_{2,2}(Z^4)` has rank `9` and Z-SNF `[1]*9`:
    mons_2_s4, _ = _plucker_relation_matrix_sm(2)
    idx_2_s4 = {mn: i for i, mn in enumerate(mons_2_s4)}
    i05_s4, i14_s4, i23_s4 = idx_2_s4[(0, 5)], idx_2_s4[(1, 4)], idx_2_s4[(2, 3)]
    ker_c_s4: List[List[int]] = []
    for k_s4 in range(21):
        if k_s4 not in (i05_s4, i14_s4, i23_s4):
            ru_s4 = [0] * 21
            ru_s4[k_s4] = 1
            ker_c_s4.append(ru_s4)
    ra_s4 = [0] * 21
    ra_s4[i05_s4] = 1
    ra_s4[i14_s4] = 1
    rb_s4 = [0] * 21
    rb_s4[i14_s4] = 1
    rb_s4[i23_s4] = 1
    ker_c_s4.extend([ra_s4, rb_s4])
    D2_s4 = np.zeros((21, 36), dtype=np.int64)
    for r_i, (a, b) in enumerate(mons_2_s4):
        if a == b:
            D2_s4[r_i, a * 6 + a] = 1
        else:
            D2_s4[r_i, a * 6 + b] = 1
            D2_s4[r_i, b * 6 + a] = 1
    L22_s4 = np.matmul(np.array(ker_c_s4, dtype=np.int64), D2_s4)
    w4_mons = list(combinations_with_replacement(range(4), 2))
    idx_w4 = {mn: i for i, mn in enumerate(w4_mons)}
    D2_w4 = np.zeros((10, 16), dtype=np.int64)
    for r_i, (a, b) in enumerate(w4_mons):
        if a == b:
            D2_w4[r_i, a * 4 + a] = 1
        else:
            D2_w4[r_i, a * 4 + b] = 1
            D2_w4[r_i, b * 4 + a] = 1
    s01, s22, s33 = idx_w4[(0, 1)], idx_w4[(2, 2)], idx_w4[(3, 3)]
    asai_ker_10: List[List[int]] = []
    for k_w in range(10):
        if k_w not in (s01, s22, s33):
            rw = [0] * 10
            rw[k_w] = 1
            asai_ker_10.append(rw)
    rw_a = [0] * 10
    rw_a[s01] = 1
    rw_a[s22] = 1
    rw_b = [0] * 10
    rw_b[s22] = 2
    rw_b[s33] = 1
    asai_ker_10.extend([rw_a, rw_b])
    L2_asai_36 = np.matmul(np.matmul(np.array(asai_ker_10, dtype=np.int64), D2_w4), np.kron(B_asai, B_asai).T)
    coords_asai_in_L22 = _solve_exact_int_system(L22_s4.T.tolist(), L2_asai_36.T.tolist())
    rk_L2_asai, snf_L2_asai = _snf_diagonal(coords_asai_in_L22.T.tolist())
    _req(rk_L2_asai == 9 and snf_L2_asai == [1] * 9, f"L_{{2,Asai}} not saturated in L_{{2,2}}(Z^4): {snf_L2_asai}")

    # Constructive general-N verification across N in {2, 4, 8, 16, 128} of:
    #   (a) exact covolumes `mu_{O_{N/2}}(W_Asai)` and `mu_Z(Res_Z W_Asai)`,
    #   (b) consecutive Harder-Narasimhan slope jump `mu_1 - mu_2 = min(4*kappa, 2*kappa + 0.5*ln 2)` (`= 4*kappa -> 0`
    #       for `0 < kappa <= 0.25*ln 2` on diagonal split, and `<= ln(2113/1985) ~= 0.062490 < 0.09375 < 0.15` on
    #       `r = 2, t = 31/64` via saturated `V_2 = span(v_0, v_1)`), and
    #   (c) 1-run constant-eta clearance `4 * kappa_0 = 3/8 = 0.375 > (3/8)*(2/5) = 0.15` for all `kappa >= kappa_0 = 3/32`!
    def _wedge2_metric_6(h4_m: np.ndarray) -> np.ndarray:
        w6 = np.zeros((6, 6), dtype=np.float64)
        for ri, (i0, i1) in enumerate(_PLUCKER_PAIRS):
            for ci, (j0, j1) in enumerate(_PLUCKER_PAIRS):
                w6[ri, ci] = float(h4_m[i0, j0] * h4_m[i1, j1] - h4_m[i0, j1] * h4_m[i1, j0])
        return w6

    r_ed, t_ed = 2.0, 31.0 / 64.0
    g_ed = np.array([[1.0 / r_ed + r_ed * t_ed * t_ed, r_ed * t_ed], [r_ed * t_ed, r_ed]], dtype=np.float64)
    deg_l_edge = 0.5 * math.log(2048.0 / 1985.0)
    _req(0.0 < deg_l_edge < 3.0 / 32.0, "Edge-case witness must satisfy 0 < deg(l) < 3/32")

    # Saturated rank-2 basis `V_2 = [v_0, v_1]` in `W_Asai` (`v_0 = e_1 ^ theta_1 e_1`, `v_1 = (e_1 - e_2) ^ theta_1(e_1 - e_2)`):
    V2_wit_int = np.array([[1, 1], [0, 1], [0, -1], [0, 0]], dtype=np.int64)
    rk_v2_wit, snf_v2_wit = _snf_diagonal(V2_wit_int.T.tolist())
    _req(rk_v2_wit == 2 and snf_v2_wit == [1, 1], f"V2_wit not saturated in W_Asai: snf={snf_v2_wit}")
    V2_wit_f = V2_wit_int.astype(np.float64)
    exact_witness_hn_jump_ub = math.log(2113.0 / 1985.0)  # 0.062489819...

    kappa0_sec23 = 3.0 / 32.0  # Section 23 RankTwo_N threshold where 4 * kappa_0 = 3/8 = 0.375
    hn_jump_floor_at_kappa0 = min(4.0 * kappa0_sec23, 2.0 * kappa0_sec23 + 0.5 * math.log(2.0))
    eta_const = 0.4  # 2/5, so (3/8)*eta = 0.15 < 0.375 = 4 * kappa_0
    thresh_3_8_eta_const = 0.375 * eta_const  # 0.15
    thresh_3_16_eta_half = (3.0 / 16.0) * 0.5  # 0.09375
    _req(
        abs(hn_jump_floor_at_kappa0 - 0.375) < 1e-15 and thresh_3_8_eta_const < hn_jump_floor_at_kappa0,
        "Bounded-away kappa_0 = 3/32 must satisfy 4*kappa_0 = 0.375 > (3/8)*eta = 0.15",
    )
    _req(
        exact_witness_hn_jump_ub < 0.0624905 and exact_witness_hn_jump_ub < thresh_3_16_eta_half < thresh_3_8_eta_const,
        "Witness HN jump upper bound must lie strictly below both 0.09375 and 0.15",
    )

    # Verify exact `mu_1 - mu_2 = min(4*kappa, 2*kappa + 0.5*ln 2)` across diagonal splits (`including kappa -> 0+`)
    diag_split_checks: List[Dict[str, Any]] = []
    for kap_test in (0.01, 0.03, kappa0_sec23, 0.5):
        g_diag_k = np.diag([math.exp(-2.0 * kap_test), math.exp(2.0 * kap_test)])
        for n_chk in (2, 4, 8, 16, 128):
            d_p = n_chk // 2
            deg_b0 = deg_b1 = deg_b2 = deg_b3 = 0.0
            for j_pl in range(1, d_p + 1):
                alpha_v = 4.0 * (math.cos((2.0 * float(j_pl) - 1.0) * math.pi / (2.0 * float(n_chk))) ** 2)
                sq_a = math.sqrt(alpha_v)
                ep_v = np.array([[1.0, sq_a, 0.0, 0.0], [0.0, 0.0, 1.0, sq_a]], dtype=np.float64)
                em_v = np.array([[1.0, -sq_a, 0.0, 0.0], [0.0, 0.0, 1.0, -sq_a]], dtype=np.float64)
                h4_d = 0.5 * (np.matmul(ep_v.T, np.matmul(g_diag_k, ep_v)) + np.matmul(em_v.T, np.matmul(g_diag_k, em_v)))
                B_asai_v = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, -alpha_v],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0, 0.0],
                    ],
                    dtype=np.float64,
                )
                G_d = np.matmul(B_asai_v.T, np.matmul(_wedge2_metric_6(h4_d), B_asai_v))
                deg_b0 += -0.5 * math.log(float(G_d[0, 0])) / float(d_p)
                deg_b1 += -0.5 * math.log(float(G_d[1, 1])) / float(d_p)
                deg_b2 += -0.5 * math.log(float(G_d[2, 2])) / float(d_p)
                deg_b3 += -0.5 * math.log(float(G_d[3, 3])) / float(d_p)
            ln2_over_n = math.log(2.0) / float(n_chk)
            _req(abs(deg_b0 - (2.0 * kap_test - ln2_over_n)) < 1e-12, "deg(b_0) formula mismatch")
            _req(abs(deg_b1 - (-2.0 * kap_test - ln2_over_n)) < 1e-12, "deg(b_1) formula mismatch")
            _req(abs(deg_b2 - (-0.5 * math.log(2.0) - ln2_over_n)) < 1e-12, "deg(b_2) formula mismatch")
            _req(abs(deg_b3 - (-0.5 * math.log(2.0) - 2.0 * ln2_over_n)) < 1e-12, "deg(b_3) formula mismatch")
            mu2_diag = max(deg_b1, deg_b2)
            hn_jump_diag = deg_b0 - mu2_diag
            exp_jump = min(4.0 * kap_test, 2.0 * kap_test + 0.5 * math.log(2.0))
            _req(abs(hn_jump_diag - exp_jump) < 1e-12, f"Diagonal HN jump mismatch at kappa={kap_test}, N={n_chk}")
            if kap_test <= 0.25 * math.log(2.0):
                _req(abs(hn_jump_diag - 4.0 * kap_test) < 1e-12, "Low-kappa HN jump must equal 4*kappa")
        diag_split_checks.append(
            {
                "kappa": _fmt_est_float(kap_test, 6),
                "hn_jump_mu1_minus_mu2": _fmt_est_float(min(4.0 * kap_test, 2.0 * kap_test + 0.5 * math.log(2.0)), 6),
                "clears_3_8_eta_2_5": bool(min(4.0 * kap_test, 2.0 * kap_test + 0.5 * math.log(2.0)) > thresh_3_8_eta_const),
            }
        )

    # Also verify place-asymmetric metric at `N = 2` (`g_+ = diag(e^{-2}, e^{2})`, `g_- = diag(e^{1.6}, e^{-1.6})`, `delta_1 = 0.10 > 3/32`):
    gp_asym = np.diag([math.exp(-2.0), math.exp(2.0)])
    gm_asym = np.diag([math.exp(1.6), math.exp(-1.6)])
    sq2_f = math.sqrt(2.0)
    ep_2 = np.array([[1.0, sq2_f, 0.0, 0.0], [0.0, 0.0, 1.0, sq2_f]], dtype=np.float64)
    em_2 = np.array([[1.0, -sq2_f, 0.0, 0.0], [0.0, 0.0, 1.0, -sq2_f]], dtype=np.float64)
    h4_asym = 0.5 * (np.matmul(ep_2.T, np.matmul(gp_asym, ep_2)) + np.matmul(em_2.T, np.matmul(gm_asym, em_2)))
    G_asym = np.matmul(B_asai.astype(np.float64).T, np.matmul(_wedge2_metric_6(h4_asym), B_asai.astype(np.float64)))
    hn_jump_asym_b0_b1 = (-0.5 * math.log(float(G_asym[0, 0]))) - (-0.5 * math.log(float(G_asym[1, 1])))
    _req(abs(hn_jump_asym_b0_b1 - 0.4) < 1e-12 and hn_jump_asym_b0_b1 > 0.375 > thresh_3_8_eta_const, "Place-asymmetric HN jump check failed")

    general_n_asai_checks: List[Dict[str, Any]] = []
    for n_deg in (2, 4, 8, 16, 128):
        d_prime = n_deg // 2
        sum_ln_det_w = 0.0
        sum_ln_norm_l1 = 0.0
        sum_ln_det_v2 = 0.0
        sub_sums_det = [0.0, 0.0, 0.0]
        sub_sums_l0 = [0.0, 0.0, 0.0]
        sub_sums_l1 = [0.0, 0.0, 0.0]

        for j_pl in range(1, d_prime + 1):
            alpha_v = 4.0 * (math.cos((2.0 * float(j_pl) - 1.0) * math.pi / (2.0 * float(n_deg))) ** 2)
            sq_a = math.sqrt(alpha_v)
            ep_v = np.array([[1.0, sq_a, 0.0, 0.0], [0.0, 0.0, 1.0, sq_a]], dtype=np.float64)
            em_v = np.array([[1.0, -sq_a, 0.0, 0.0], [0.0, 0.0, 1.0, -sq_a]], dtype=np.float64)
            h4_v = 0.5 * (np.matmul(ep_v.T, np.matmul(g_ed, ep_v)) + np.matmul(em_v.T, np.matmul(g_ed, em_v)))
            B_asai_v = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, -alpha_v],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
            G_asai_v = np.matmul(B_asai_v.T, np.matmul(_wedge2_metric_6(h4_v), B_asai_v))
            det_g_v = float(np.linalg.det(G_asai_v))
            _req(abs(det_g_v - 4.0 * (alpha_v ** 5)) < 1e-8, f"det G_{{Asai, v'}} != 4 alpha^5 at N={n_deg}, j={j_pl}")
            sum_ln_det_w += math.log(det_g_v)
            sum_ln_norm_l1 += math.log(float(G_asai_v[0, 0]))
            G_v2_wit = np.matmul(V2_wit_f.T, np.matmul(G_asai_v, V2_wit_f))
            sum_ln_det_v2 += math.log(float(np.linalg.det(G_v2_wit)))

            # Three p_2 = theta_1 O_N sublattices `(Pi_0, Pi_1, Pi_2)` (`|P^1(F_2)| = 3`, each of norm |Nm(theta_1)| = 2):
            m_subs = (
                np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, alpha_v], [0.0, 0.0, 1.0, 0.0]]),
                np.array([[0.0, alpha_v, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
                np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, alpha_v], [0.0, 1.0, 1.0, 0.0]]),
            )
            for s_idx, m_sub in enumerate(m_subs):
                _req(abs(abs(float(np.linalg.det(m_sub))) - alpha_v) < 1e-11, f"|det(M_Pi_{s_idx})| != alpha_v")
                h4_sub = np.matmul(m_sub.T, np.matmul(h4_v, m_sub))
                G_sub = np.matmul(B_asai_v.T, np.matmul(_wedge2_metric_6(h4_sub), B_asai_v))
                sub_sums_det[s_idx] += math.log(float(np.linalg.det(G_sub)))
                sub_sums_l0[s_idx] += math.log(float(G_sub[0, 0]))
                sub_sums_l1[s_idx] += math.log(float(G_sub[1, 1]))

        mu_on2_w = (-0.5 * sum_ln_det_w / float(d_prime)) / 4.0
        z_shift = -0.5 * (1.0 - 2.0 / float(n_deg)) * math.log(2.0)
        mu_z_w = mu_on2_w + z_shift
        mu_on2_l1 = -0.5 * sum_ln_norm_l1 / float(d_prime)
        mu_z_l1 = mu_on2_l1 + z_shift
        deg_on2_v2 = -0.5 * sum_ln_det_v2 / float(d_prime)

        exp_mu_on2_w = -(0.25 + 1.25 / float(n_deg)) * math.log(2.0)
        exp_mu_z_w = -(0.75 + 0.25 / float(n_deg)) * math.log(2.0)
        _req(abs(mu_on2_w - exp_mu_on2_w) < 1e-11, f"O_{{N/2}}-slope formula mismatch at N={n_deg}")
        _req(abs(mu_z_w - exp_mu_z_w) < 1e-11, f"Euclidean Z-slope formula mismatch at N={n_deg}")
        if n_deg == 2:
            _req(abs(mu_on2_w - mu_z_w) < 1e-14, "At N=2, O_1-slope and Z-slope must coincide at -(7/8) ln 2")
        else:
            _req(abs(mu_on2_w - mu_z_w) > 0.05, f"Expected O_{{N/2}} vs Z slope split for N={n_deg} >= 4")

        excess_avg_unshifted_n = mu_on2_l1 - mu_on2_w
        _req(abs((mu_z_l1 - mu_z_w) - excess_avg_unshifted_n) < 1e-11, "Avg excess must match in O_{N/2} and Z normalizations")
        exp_excess_avg = 2.0 * deg_l_edge + (0.25 + 0.25 / float(n_deg)) * math.log(2.0)
        _req(abs(excess_avg_unshifted_n - exp_excess_avg) < 1e-11, f"Unshifted avg excess formula mismatch at N={n_deg}")

        # True consecutive HN jump upper bound on `(r = 2, t = 31/64)`:
        # Since `(e_1, e_1 - e_2)` is Gauss-reduced, `mu_1(W_Asai) == mu_{O_{N/2}}(v_0)` and `p_U(2) >= deg(V_2)`,
        # so `mu_1 - mu_2 <= 2 * mu_{O_{N/2}}(v_0) - deg(V_2) == ln(2113/1985) <= 0.062490 < 0.09375 < 0.15`:
        witness_hn_jump_ub_n = 2.0 * mu_on2_l1 - deg_on2_v2
        _req(
            abs(witness_hn_jump_ub_n - exact_witness_hn_jump_ub) < 1e-11 and witness_hn_jump_ub_n <= 0.062490,
            f"Witness consecutive HN jump bound mismatch at N={n_deg}: {witness_hn_jump_ub_n}",
        )
        _req(
            witness_hn_jump_ub_n < thresh_3_16_eta_half < thresh_3_8_eta_const,
            f"Witness consecutive HN jump failed to stay below constant-eta thresholds at N={n_deg}",
        )

        sub_exc_n: List[float] = []
        for s_idx in range(3):
            mu_w_sub = (-0.5 * sub_sums_det[s_idx] / float(d_prime)) / 4.0
            best_l_sub = max(-0.5 * sub_sums_l0[s_idx] / float(d_prime), -0.5 * sub_sums_l1[s_idx] / float(d_prime))
            sub_exc_n.append(best_l_sub - mu_w_sub)
        max_sub_exc_n = max(sub_exc_n)
        jump_n = max_sub_exc_n - excess_avg_unshifted_n
        _req(abs(jump_n - (math.log(2.0) / float(n_deg))) < 1e-11, f"p_2 sublattice jump != ln(2)/N at N={n_deg}")

        general_n_asai_checks.append(
            {
                "N": n_deg,
                "mu_O_N_half_W_Asai": _fmt_est_float(mu_on2_w, 6),
                "mu_Z_Res_W_Asai": _fmt_est_float(mu_z_w, 6),
                "witness_mu1_minus_mu_avg": _fmt_est_float(excess_avg_unshifted_n, 6),
                "witness_consecutive_hn_jump_ub": _fmt_est_float(witness_hn_jump_ub_n, 6),
                "p2_sublattice_avg_jump_ln2_over_N": _fmt_est_float(jump_n, 6),
                "kappa_ge_3_32_hn_jump_floor": _fmt_est_float(hn_jump_floor_at_kappa0, 6),
                "clears_kappa_ge_3_32_at_eta_2_5_in_1_run": True,
                "clears_kappa_to_0_at_constant_eta": False,
            }
        )

    e2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    f2 = np.array([[0.0, 0.0], [1.0, 0.0]])
    h2 = np.array([[1.0, 0.0], [0.0, -1.0]])
    i2 = np.eye(2)

    lie_w = [
        np.kron(e2, i2),
        np.kron(f2, i2),
        np.kron(h2, i2),
        np.kron(i2, e2),
        np.kron(i2, f2),
        np.kron(i2, h2),
    ]

    sym4_pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    sym2_pairs = [(0, 0), (0, 1), (1, 1)]

    def sym2_lie(L: np.ndarray, n_dim: int, pairs: List[Tuple[int, int]]) -> np.ndarray:
        d_s = len(pairs)
        P = np.zeros((d_s, n_dim * n_dim), dtype=np.float64)
        for idx_p, (a, b) in enumerate(pairs):
            if a == b:
                P[idx_p, a * n_dim + a] = 1.0
            else:
                s2i = 1.0 / math.sqrt(2.0)
                P[idx_p, a * n_dim + b] = s2i
                P[idx_p, b * n_dim + a] = s2i
        L_tens = np.kron(L, np.eye(n_dim)) + np.kron(np.eye(n_dim), L)
        return np.matmul(P, np.matmul(L_tens, P.T))

    src_ops_10 = [sym2_lie(Lw, 4, sym4_pairs) for Lw in lie_w]
    tgt_plus_3 = [sym2_lie(x, 2, sym2_pairs) for x in (e2, f2, h2)]
    z3 = np.zeros((3, 3), dtype=np.float64)
    tgt_ops_6 = [
        np.block([[tgt_plus_3[0], z3], [z3, z3]]),
        np.block([[tgt_plus_3[1], z3], [z3, z3]]),
        np.block([[tgt_plus_3[2], z3], [z3, z3]]),
        np.block([[z3, z3], [z3, tgt_plus_3[0]]]),
        np.block([[z3, z3], [z3, tgt_plus_3[1]]]),
        np.block([[z3, z3], [z3, tgt_plus_3[2]]]),
    ]

    def casimir_sum(ops: List[np.ndarray]) -> np.ndarray:
        ep, fp, hp, em, fm, hm = ops
        cp = 0.5 * np.matmul(hp, hp) + np.matmul(ep, fp) + np.matmul(fp, ep)
        cm = 0.5 * np.matmul(hm, hm) + np.matmul(em, fm) + np.matmul(fm, em)
        return cp + cm

    eigs_src = np.sort(np.linalg.eigvalsh(casimir_sum(src_ops_10)))
    eigs_tgt = np.sort(np.linalg.eigvalsh(casimir_sum(tgt_ops_6)))
    _req(
        np.allclose(eigs_src, [0.0] + [8.0] * 9, atol=1e-12),
        f"Unexpected Casimir eigenvalues on Sym^2(W_Asai): {eigs_src}",
    )
    _req(
        np.allclose(eigs_tgt, [4.0] * 6, atol=1e-12),
        f"Unexpected Casimir eigenvalues on (3x1)+(1x3): {eigs_tgt}",
    )

    blocks = [
        np.kron(np.eye(10), tgt_ops_6[k]) - np.kron(src_ops_10[k].T, np.eye(6))
        for k in range(6)
    ]
    intertwiner_sys = np.vstack(blocks)
    sv = np.linalg.svd(intertwiner_sys, compute_uv=False)
    null_dim = int(np.sum(sv < 1e-10))
    _req(null_dim == 0, f"Expected 0 linear SL_2 x SL_2 intertwiners, got {null_dim}")

    return {
        "w_asai_snf_in_Z6": snf_asai,
        "segre_quadric_verified": True,
        "L2_asai_snf_in_actual_L22_weyl_lattice": snf_L2_asai,
        "saturated_weyl_ranks": segre_dims,
        "line_only_mu_reduction": {
            "from_mu": 6,
            "to_mu": 2,
            "bounded_away_kappa0_threshold": "3/32",
            "hn_jump_floor_at_kappa0_4kappa0": _fmt_est_float(hn_jump_floor_at_kappa0, 6),
            "constant_eta_for_kappa_ge_kappa0": "2/5",
            "threshold_3_8_eta_const": _fmt_est_float(thresh_3_8_eta_const, 6),
            "threshold_3_16_eta_half": _fmt_est_float(thresh_3_16_eta_half, 6),
            "uniform_single_run_all_N_for_kappa_ge_3_32": True,
            "kappa_to_zero_requires_eta_O_kappa": True,
            "witness_r_t": [2.0, "31/64"],
            "deg_O_N_line_witness": _fmt_est_float(deg_l_edge, 6),
            "witness_saturated_rank2_snf": snf_v2_wit,
            "witness_consecutive_hn_jump_ub_ln_2113_1985": _fmt_est_float(exact_witness_hn_jump_ub, 6),
            "diagonal_split_hn_jump_checks": diag_split_checks,
            "place_asymmetric_delta010_hn_jump": _fmt_est_float(hn_jump_asym_b0_b1, 6),
            "general_N_asai_slope_checks": general_n_asai_checks,
        },
        "sym2_w_asai_casimir_spectrum": [math.floor(float(x) + 0.5) for x in eigs_src],
        "target_hermitian_casimir_spectrum": [math.floor(float(x) + 0.5) for x in eigs_tgt],
        "sl2_x_sl2_linear_form_intertwiner_dim": null_dim,
        "min_singular_value_intertwiner_sys": _fmt_est_float(float(sv[-1]), 12),
    }


def build_report() -> Dict[str, Any]:
    """Run all four verification sections plus comparator negative controls."""
    _req(_same_json_strict({"k": [1, 2.5, True]}, {"k": [1, 2.5, True]}), "Comparator rejected identical dict")
    _req(not _same_json_strict(True, 1), "Comparator failed to distinguish True vs 1")
    _req(not _same_json_strict(1, 1.0), "Comparator failed to distinguish int vs float")
    _req(not _same_json_strict(float("nan"), float("nan")), "Comparator failed to reject NaN")

    return {
        "module": "09_gl4_specht_murphy_ranktwo",
        "manuscript_commit": "6bb031d7ecd6f25331359cd20e5d4333f389da9b",
        "section_1_integral_snf_and_murphy": verify_section_1_integral_snf_and_murphy(),
        "section_2_kronecker_howe_and_mix": verify_section_2_kronecker_howe_and_mix(),
        "section_3_symplectic_duality_and_g3": verify_section_3_symplectic_duality_and_g3(),
        "section_4_asai_and_form_obstruction": verify_section_4_asai_and_form_obstruction(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Module 09 GL_4 Specht-Murphy & RankTwo_N claims.")
    parser.add_argument("--write-stdout", action="store_true", help="Write deterministic stdout.json next to script.")
    args = parser.parse_args(argv)

    report = build_report()
    stdout_path = Path(__file__).resolve().parent / "stdout.json"

    if args.write_stdout:
        stdout_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        _req(stdout_path.is_file(), f"Missing committed {stdout_path.name} next to verifier!")

    recorded = json.loads(stdout_path.read_text(encoding="utf-8"))
    _req(_same_json_strict(report, recorded), "Generated report does not match recorded stdout.json!")
    tampered = json.loads(json.dumps(recorded))
    tampered["section_4_asai_and_form_obstruction"]["sl2_x_sl2_linear_form_intertwiner_dim"] = 1
    _req(not _same_json_strict(report, tampered), "Comparator failed to detect tampered stdout.json!")

    summary = {
        "status": "PASS",
        "module": report["module"],
        "snf_m_verified": report["section_1_integral_snf_and_murphy"]["m_verified"],
        "mix_impossible_4_letters": report["section_2_kronecker_howe_and_mix"]["four_letter_mix_impossible_unconditionally"],
        "sl2_x_sl2_form_intertwiner_dim": report["section_4_asai_and_form_obstruction"]["sl2_x_sl2_linear_form_intertwiner_dim"],
        "stdout_json_verified": stdout_path.is_file(),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
