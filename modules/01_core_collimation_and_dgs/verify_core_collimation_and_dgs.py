#!/usr/bin/env python3
"""
Standalone Clean-Room Verifier for Module 01:
Core Collimation, Short-Dual Preprocessing, Dual Discrete Gaussian Sampling,
Unit-SVP, Z-LIP, and Tensor-Free Ideal-SVP.

Reference manuscript:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and
  module lattices", November 2026
  (https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf,
  commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b), Parts 1, 4, and 5.

Execution & soundness invariants:
  - Runs standalone from the repository root under `python3 -I -B -O -W error`
    (both default `gmpy2` and `MPMATH_NOGMPY=1`).
  - Zero `ast.Assert`, zero `ast.While`, zero `round(...)` calls, zero imports outside stdlib + `mpmath`.
  - Caller `mp.dps` and `iv.dps` are saved and restored around every entry point (`never mutated globally`).
  - All `[Proved]` `<=` upper bounds use outward-rounded 60-digit `mpmath.iv` interval
    upper endpoints (`.b`) formatted via `Decimal` `ROUND_CEILING` + IEEE-754 verification.
  - Verifies deterministic agreement with committed `stdout.json` (or regenerates it
    when invoked with `--write-stdout`).
"""

from __future__ import annotations

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mpmath import iv, mp


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# =============================================================================
# 1. Outward-Rounded 60-Digit `mpmath.iv` Interval Primitives (`[Proved]` `<=`)
# =============================================================================


# Keep dyadic scalar sums, differences and products exact between interval
# evaluations. Scalar quotients used as upper bounds round toward +infinity.
def _add(x, y):
    return mp.fadd(x, y, exact=True)


def _sub(x, y):
    return mp.fsub(x, y, exact=True)


def _mul(x, y):
    return mp.fmul(x, y, exact=True)


def _iv_lo(x_iv: object) -> mp.mpf:
    return mp.make_mpf(x_iv._mpi_[0])  # type: ignore[attr-defined]


def _iv_hi(x_iv: object) -> mp.mpf:
    return mp.make_mpf(x_iv._mpi_[1])  # type: ignore[attr-defined]


def _iv_log2_ub(x_iv: object) -> mp.mpf:
    return _iv_hi(iv.log(x_iv) / iv.log(iv.mpf(2)))


def _iv_log2_int_ub(n_int: int) -> mp.mpf:
    _require(n_int >= 1, f"Expected n_int >= 1, got {n_int}")
    if n_int == 1:
        return mp.mpf(0)
    eb = n_int.bit_length() - 1
    if n_int == (1 << eb):
        return mp.mpf(eb)
    return _iv_log2_ub(iv.mpf(n_int))


def _iv_log2_sum_ub(log2_vals: Sequence[mp.mpf | float | Decimal | str]) -> mp.mpf:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        finite: List[object] = []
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
    _require((not mp.isnan(x_hi)) and (not mp.isinf(x_hi)), f"Expected finite mpf in _ceil_mpf_int, got {x_hi!r}")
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
    _require(math.isfinite(val_f), f"Non-finite heuristic estimate: {val_f!r}")
    with localcontext() as ctx:
        ctx.prec = 50
        quant = Decimal(1).scaleb(-decimals)
        return float(str(Decimal(str(float(val_f))).quantize(quant, rounding=ROUND_HALF_EVEN)))


def _to_ub_float_6(x_hi: mp.mpf) -> float:
    return _iv_ceil_float(x_hi, 4)


def _log2_int_float(n_val: int) -> float:
    _require(n_val >= 1, f"Expected positive integer in _log2_int_float, got {n_val}")
    bl = n_val.bit_length()
    if bl <= 900:
        return math.log2(float(n_val))
    shift = bl - 53
    return float(shift) + math.log2(float(n_val >> shift))


# =============================================================================
# 2. Constructive 62-Bit RNS Primes & Multi-Prime `[DKT87, MW01]` HNF Verifier
# =============================================================================

_DET_MR64_BASES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_RNS_PRIMES_CACHE: List[int] = []


def _is_prime_64_det(n: int) -> bool:
    """Deterministic primality test exact for all `2 <= n < 2^64` (`0` `while` loops)."""
    if n < 2:
        return False
    if n in _DET_MR64_BASES:
        return True
    if (n & 1) == 0:
        return False
    for p_small in _DET_MR64_BASES:
        if n % p_small == 0:
            return False
    nm1 = n - 1
    lowbit = nm1 & -nm1
    s_two = lowbit.bit_length() - 1
    d_odd = nm1 >> s_two
    for a_base in _DET_MR64_BASES:
        if a_base >= n:
            continue
        x = pow(a_base, d_odd, n)
        if x == 1 or x == nm1:
            continue
        composite = True
        for _ in range(max(0, s_two - 1)):
            x = (x * x) % n
            if x == nm1:
                composite = False
                break
        if composite:
            return False
    return True


RNS_62BIT_CERTIFIED_MAX = 512
RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB = 52_000_000_000_000_000


def get_rns_primes_62bit(count: int) -> Tuple[int, ...]:
    """Generate `1 <= count <= RNS_62BIT_CERTIFIED_MAX` distinct 62-bit RNS primes in `(2^61, 2^62)` (`0` `while` loops)."""
    _require(
        1 <= count <= RNS_62BIT_CERTIFIED_MAX,
        f"62-bit fixed RNS runtime pool capped at {RNS_62BIT_CERTIFIED_MAX}, got {count}; "
        "use dynamic-word (2^(w-1), 2^(w+2)) band above cap",
    )
    if len(_RNS_PRIMES_CACHE) < count:
        need = count - len(_RNS_PRIMES_CACHE)
        start_cand = (_RNS_PRIMES_CACHE[-1] - 2) if _RNS_PRIMES_CACHE else ((1 << 62) - 57)
        if (start_cand & 1) == 0:
            start_cand -= 1
        max_steps = need * 128 + 512
        for idx in range(max_steps):
            cand = start_cand - 2 * idx
            _require(cand > (1 << 61), "62-bit prime pool underflow below 2^61")
            if _is_prime_64_det(cand):
                _RNS_PRIMES_CACHE.append(cand)
                if len(_RNS_PRIMES_CACHE) >= count:
                    break
        _require(len(_RNS_PRIMES_CACHE) >= count, f"Failed to generate {count} 62-bit primes")
    return tuple(_RNS_PRIMES_CACHE[:count])


_RNS_PRIMES: Tuple[int, ...] = get_rns_primes_62bit(64)


def _ext_gcd_bounded(a: int, b: int) -> Tuple[int, int, int]:
    """Bounded-iteration extended GCD (`0` `while` loops): `u * a + v * b == g >= 0`."""
    if a == 0 and b == 0:
        return 0, 0, 0
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    limit = 2 * max(1, abs(a).bit_length() + abs(b).bit_length()) + 8
    for _ in range(limit):
        if r1 == 0:
            break
        q, r2 = divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
    _require(r1 == 0, "Bounded extended GCD did not terminate")
    if r0 < 0:
        r0, s0, t0 = -r0, -s0, -t0
    _require(s0 * a + t0 * b == r0, "Extended GCD identity failed")
    return r0, s0, t0


def _unit_stabilizer_mod(a: int, m_mod: int) -> int:
    """
    Compute a unit `c in (Z / m_mod Z)^x` such that `c * a == gcd(a, m_mod) (mod m_mod)`
    for arbitrary-bit-length modulus `m_mod >= 1` (`including m_mod = 2^kappa` for `kappa >= 70`,
    `0` `while` loops).
    """
    if m_mod <= 1:
        return 1
    g, u, _ = _ext_gcd_bounded(a % m_mod, m_mod)
    k_cop = m_mod // g
    u_mod = u % k_cop if k_cop > 1 else 0
    m_rem = m_mod
    m_1 = 1
    for _ in range(m_mod.bit_length() + 4):
        g_step = math.gcd(m_rem, k_cop)
        if g_step == 1:
            break
        m_1 *= g_step
        m_rem //= g_step
    m_2 = m_rem
    _require(math.gcd(m_1, m_2) == 1, "Coprime split failed in _unit_stabilizer_mod")
    _, e1, e2 = _ext_gcd_bounded(m_1, m_2)
    c_unit = (u_mod * m_2 * e2 + m_1 * e1) % m_mod
    if c_unit == 0:
        c_unit = 1
    _require(math.gcd(c_unit, m_mod) == 1, "Unit stabilizer not coprime to modulus")
    _require((c_unit * a - g) % m_mod == 0, "Unit stabilizer congruence mismatch")
    return c_unit


def _crt_reconstruct_signed(residues: Sequence[int], primes: Sequence[int]) -> int:
    _require(len(residues) == len(primes) and len(primes) >= 1, "Empty CRT input")
    m_acc = primes[0]
    x_acc = residues[0] % m_acc
    for idx in range(1, len(primes)):
        p_i = primes[idx]
        r_i = residues[idx] % p_i
        _, inv_m, _ = _ext_gcd_bounded(m_acc % p_i, p_i)
        k_step = ((r_i - (x_acc % p_i)) * inv_m) % p_i
        x_acc += m_acc * k_step
        m_acc *= p_i
    if x_acc > m_acc // 2:
        x_acc -= m_acc
    return x_acc


def _schoolbook_row_hnf_ref(M: Sequence[Sequence[int]]) -> Tuple[List[int], List[List[int]]]:
    """Exact big-integer schoolbook row-HNF reference (`supports rank-deficient M`)."""
    r = len(M)
    nu = len(M[0]) if r > 0 else 0
    A_ref = [[int(v) for v in row] for row in M]
    pivots_ref: List[int] = []
    r_idx = 0
    for col in range(nu):
        if r_idx >= r:
            break
        piv = -1
        for cr in range(r_idx, r):
            if A_ref[cr][col] != 0:
                piv = cr
                break
        if piv < 0:
            continue
        pivots_ref.append(col)
        if piv != r_idx:
            A_ref[r_idx], A_ref[piv] = A_ref[piv], A_ref[r_idx]
        if A_ref[r_idx][col] < 0:
            A_ref[r_idx] = [-v for v in A_ref[r_idx]]
        for br in range(r_idx + 1, r):
            if A_ref[br][col] == 0:
                continue
            g, u, v = _ext_gcd_bounded(A_ref[r_idx][col], A_ref[br][col])
            c1 = -A_ref[br][col] // g
            c2 = A_ref[r_idx][col] // g
            top = [u * A_ref[r_idx][j] + v * A_ref[br][j] for j in range(nu)]
            bot = [c1 * A_ref[r_idx][j] + c2 * A_ref[br][j] for j in range(nu)]
            A_ref[r_idx] = top
            A_ref[br] = bot
        pv = A_ref[r_idx][col]
        for ar in range(r_idx):
            q = A_ref[ar][col] // pv
            if q != 0:
                A_ref[ar] = [A_ref[ar][j] - q * A_ref[r_idx][j] for j in range(nu)]
        r_idx += 1
    return pivots_ref, A_ref


def rns_mw01_row_hnf(
    M: Sequence[Sequence[int]],
    *,
    primes_override: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    Classical `<= 512`-prime fixed-pool (`RNS_62BIT_CERTIFIED_MAX = 512`) RNS + `[DKT87, MW01]`
    shrinking-modulus row-HNF fixture helper supporting arbitrary rank within the `<= 512`-prime
    62-bit pool (`raising RuntimeError when > 512 primes are requested`), multi-prime CRT pivot
    selection (`immune to p_0 | c_j`), and rank-deficient matrices (`rank < r`).
    """
    r = len(M)
    nu = len(M[0]) if r > 0 else 0
    if r == 0 or nu == 0:
        return {"rank": 0, "pivots": [], "abs_det_minor": 1, "H_minor": [], "T_hnf": [[0] * nu for _ in range(r)]}

    max_abs = 1
    for row in M:
        for val in row:
            av = abs(int(val))
            if av > max_abs:
                max_abs = av
    b_minor = r * (max_abs.bit_length() + 2) + r * max(1, r.bit_length()) + 16
    if primes_override is not None:
        prod_ov = 1
        for p_v in primes_override:
            prod_ov *= int(p_v)
        if prod_ov.bit_length() >= 3 * b_minor + 32:
            primes: Tuple[int, ...] = tuple(int(p_v) for p_v in primes_override)
        else:
            extra_n = max(4, (3 * b_minor + 120) // 60)
            extra = [p for p in get_rns_primes_62bit(extra_n + len(primes_override)) if p not in primes_override]
            primes = tuple(int(p_v) for p_v in primes_override) + tuple(extra[:extra_n])
    else:
        n_pr = max(4, (3 * b_minor + 120) // 60)
        primes = get_rns_primes_62bit(n_pr)

    col_states: List[Tuple[int, List[Tuple[int, List[int]]]]] = [(p, []) for p in primes]
    pivots: List[int] = []
    for col in range(nu):
        if len(pivots) >= r:
            break
        k_cur = len(pivots)
        indep = False
        cand_updates: List[Optional[Tuple[int, List[int]]]] = []
        for p_mod, basis_p in col_states:
            if len(basis_p) < k_cur:
                cand_updates.append(None)
                continue
            v = [int(M[i][col]) % p_mod for i in range(r)]
            for piv_r, b_vec in basis_p:
                if v[piv_r] != 0:
                    fac = v[piv_r]
                    v = [(v[i] - fac * b_vec[i]) % p_mod for i in range(r)]
            piv_new = -1
            used_rows = {pr for pr, _ in basis_p}
            for i in range(r):
                if i not in used_rows and v[i] != 0:
                    piv_new = i
                    break
            if piv_new >= 0:
                indep = True
                inv_v = pow(v[piv_new], p_mod - 2, p_mod)
                v_norm = [(x * inv_v) % p_mod for x in v]
                cand_updates.append((piv_new, v_norm))
            else:
                cand_updates.append(None)
        if indep:
            pivots.append(col)
            for idx_p, upd in enumerate(cand_updates):
                if upd is not None:
                    p_mod, basis_p = col_states[idx_p]
                    new_b: List[Tuple[int, List[int]]] = []
                    piv_new, v_norm = upd
                    for pr_old, b_old in basis_p:
                        if b_old[piv_new] != 0:
                            f_o = b_old[piv_new]
                            b_old = [(b_old[i] - f_o * v_norm[i]) % p_mod for i in range(r)]
                        new_b.append((pr_old, b_old))
                    new_b.append((piv_new, v_norm))
                    col_states[idx_p] = (p_mod, new_b)

    rk = len(pivots)
    if rk == 0:
        return {"rank": 0, "pivots": [], "abs_det_minor": 1, "H_minor": [], "T_hnf": [[0] * nu for _ in range(r)]}

    row_states: List[Tuple[int, List[Tuple[int, List[int]]]]] = [(p, []) for p in primes]
    row_pivs: List[int] = []
    for rw in range(r):
        if len(row_pivs) >= rk:
            break
        k_cur = len(row_pivs)
        indep_r = False
        r_updates: List[Optional[Tuple[int, List[int]]]] = []
        for p_mod, basis_p in row_states:
            if len(basis_p) < k_cur:
                r_updates.append(None)
                continue
            v = [int(M[rw][pivots[j]]) % p_mod for j in range(rk)]
            for piv_c, b_vec in basis_p:
                if v[piv_c] != 0:
                    fac = v[piv_c]
                    v = [(v[j] - fac * b_vec[j]) % p_mod for j in range(rk)]
            piv_new = -1
            used_cols = {pc for pc, _ in basis_p}
            for j in range(rk):
                if j not in used_cols and v[j] != 0:
                    piv_new = j
                    break
            if piv_new >= 0:
                indep_r = True
                inv_v = pow(v[piv_new], p_mod - 2, p_mod)
                v_norm = [(x * inv_v) % p_mod for x in v]
                r_updates.append((piv_new, v_norm))
            else:
                r_updates.append(None)
        if indep_r:
            row_pivs.append(rw)
            for idx_p, upd in enumerate(r_updates):
                if upd is not None:
                    p_mod, basis_p = row_states[idx_p]
                    new_b = []
                    piv_new, v_norm = upd
                    for pc_old, b_old in basis_p:
                        if b_old[piv_new] != 0:
                            f_o = b_old[piv_new]
                            b_old = [(b_old[j] - f_o * v_norm[j]) % p_mod for j in range(rk)]
                        new_b.append((pc_old, b_old))
                    new_b.append((piv_new, v_norm))
                    row_states[idx_p] = (p_mod, new_b)

    _require(len(row_pivs) == rk, "Row rank did not match column rank")

    det_res: List[int] = []
    for p_mod in primes:
        sub = [[int(M[row_pivs[i]][pivots[j]]) % p_mod for j in range(rk)] for i in range(rk)]
        sign = 1
        det_p = 1
        for col in range(rk):
            fnd = -1
            for rr in range(col, rk):
                if sub[rr][col] != 0:
                    fnd = rr
                    break
            if fnd < 0:
                det_p = 0
                break
            if fnd != col:
                sub[col], sub[fnd] = sub[fnd], sub[col]
                sign = -sign
            pv = sub[col][col]
            det_p = (det_p * pv) % p_mod
            inv_pv = pow(pv, p_mod - 2, p_mod)
            for rr in range(col + 1, rk):
                if sub[rr][col] != 0:
                    fac = (sub[rr][col] * inv_pv) % p_mod
                    for j in range(col, rk):
                        sub[rr][j] = (sub[rr][j] - fac * sub[col][j]) % p_mod
        det_res.append((sign * det_p) % p_mod if det_p != 0 else 0)

    d_0 = abs(_crt_reconstruct_signed(det_res, primes))
    _require(d_0 > 0, "Zero minor determinant in rns_mw01_row_hnf")

    W_mw = [[int(M[i][p]) % d_0 for p in pivots] for i in range(r)]
    H_mw = [[0] * rk for _ in range(rk)]
    d_cur = d_0
    for k in range(rk):
        for i in range(k + 1, r):
            if W_mw[i][k] % d_cur == 0:
                continue
            a_v = W_mw[k][k] % d_cur
            b_v = W_mw[i][k] % d_cur
            g_v, u_v, v_v = _ext_gcd_bounded(a_v, b_v)
            c1 = (-b_v // g_v) % d_cur
            c2 = (a_v // g_v) % d_cur
            rk_row = [(u_v * W_mw[k][j] + v_v * W_mw[i][j]) % d_cur for j in range(rk)]
            ri_row = [(c1 * W_mw[k][j] + c2 * W_mw[i][j]) % d_cur for j in range(rk)]
            W_mw[k], W_mw[i] = rk_row, ri_row
        c_stab = _unit_stabilizer_mod(W_mw[k][k], d_cur)
        W_mw[k] = [(c_stab * W_mw[k][j]) % d_cur for j in range(rk)]
        h_kk = math.gcd(W_mw[k][k], d_cur)
        if h_kk == 0:
            h_kk = d_cur
        H_mw[k][k] = h_kk
        for j in range(k + 1, rk):
            H_mw[k][j] = W_mw[k][j] % d_cur
        d_cur //= math.gcd(d_cur, h_kk)

    for k in range(1, rk):
        pk = H_mw[k][k]
        for i in range(k):
            q_ab = H_mw[i][k] // pk
            if q_ab != 0:
                for j in range(k, rk):
                    H_mw[i][j] -= q_ab * H_mw[k][j]

    good_primes: List[int] = []
    T_mods: List[List[List[int]]] = []
    for p_mod in primes:
        if d_0 % p_mod == 0:
            continue
        aug = [
            [int(M[row_pivs[i]][pivots[j]]) % p_mod for j in range(rk)] + [1 if i == j else 0 for j in range(rk)]
            for i in range(rk)
        ]
        ok_p = True
        for col in range(rk):
            piv = -1
            for rr in range(col, rk):
                if aug[rr][col] != 0:
                    piv = rr
                    break
            if piv < 0:
                ok_p = False
                break
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            inv_p = pow(aug[col][col], p_mod - 2, p_mod)
            aug[col] = [(x * inv_p) % p_mod for x in aug[col]]
            for rr in range(rk):
                if rr != col and aug[rr][col] != 0:
                    fac = aug[rr][col]
                    aug[rr] = [(aug[rr][j] - fac * aug[col][j]) % p_mod for j in range(2 * rk)]
        if not ok_p:
            continue
        sub_inv = [row[rk:] for row in aug]
        u_mat = [
            [sum((H_mw[i][t] % p_mod) * sub_inv[t][j] for t in range(rk)) % p_mod for j in range(rk)]
            for i in range(rk)
        ]
        ty_p = [
            [sum(u_mat[i][t] * (int(M[row_pivs[t]][j]) % p_mod) for t in range(rk)) % p_mod for j in range(nu)]
            for i in range(rk)
        ]
        good_primes.append(p_mod)
        T_mods.append(ty_p)

    _require(len(good_primes) >= 2, "Insufficient invertible RNS primes in rns_mw01_row_hnf")
    T_full = [[0] * nu for _ in range(r)]
    for i in range(rk):
        for j in range(nu):
            T_full[i][j] = _crt_reconstruct_signed([T_mods[idx_p][i][j] for idx_p in range(len(good_primes))], good_primes)

    return {
        "rank": rk,
        "pivots": pivots,
        "abs_det_minor": d_0,
        "H_minor": H_mw,
        "T_hnf": T_full,
    }


def verify_prep_rns_mw01_exact_hnf() -> Dict[str, object]:
    """
    Constructively verify `Prep-RNS-MW01` across:
      1. Full-rank `4 x 9` sample matrix `M` skipping linearly dependent column `2`,
      2. Multi-prime CRT pivot selection when `p_0` divides the leading pivot column (`p_0 | c_j`),
      3. Rank-deficient `4 x 7` matrix of rank `2` (`zero IndexError`, exact match with schoolbook HNF),
      4. High-2-adic `_unit_stabilizer_mod(1 << 69, 1 << 70)` (`kappa = 70`), and
      5. Dynamic 62-bit RNS prime generation (`256` distinct primes `< 2^62` for `m >= 180+`).
    """
    M = [
        [6, 15, -21, 14, -35, 49, 11, -19, 27],
        [4, 10, -14, 9, -22, 33, -7, 13, -18],
        [-2, -5, 7, -3, 11, -17, 23, -29, 31],
        [8, 20, -28, 19, -43, 64, 5, -8, 12],
    ]
    pivots_ref, A_ref = _schoolbook_row_hnf_ref(M)
    H_ref = [[A_ref[i][p] for p in pivots_ref] for i in range(4)]

    out_mw = rns_mw01_row_hnf(M, primes_override=(1000003, 1000033, 1000037, 1000039))
    _require(out_mw["pivots"] == pivots_ref, f"Pivot mismatch: {out_mw['pivots']} vs {pivots_ref}")
    _require(out_mw["H_minor"] == H_ref, f"Shrinking-modulus HNF mismatch: {out_mw['H_minor']} vs {H_ref}")
    _require(out_mw["T_hnf"] == A_ref, "RNS T_Y reconstruction mismatch")

    # Test (2): `p_0` divides leading column `M[:, 0]`:
    p0_test = 1000003
    M_p0 = [[2 * p0_test, 3, 5], [4 * p0_test, 7, 11]]
    piv_p0_ref, A_p0_ref = _schoolbook_row_hnf_ref(M_p0)
    out_p0 = rns_mw01_row_hnf(M_p0, primes_override=(p0_test, 1000033, 1000037, 1000039))
    _require(out_p0["pivots"] == piv_p0_ref and out_p0["T_hnf"] == A_p0_ref, "p0-divisible column RNS HNF mismatch")

    # Test (3): Rank-deficient `4 x 7` matrix (`rank = 2 < 4`):
    M_def = [
        [2, 4, -6, 8, -10, 12, 14],
        [1, 2, -3, 4, -5, 6, 7],
        [3, 6, -9, 15, -18, 21, 27],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    piv_def_ref, A_def_ref = _schoolbook_row_hnf_ref(M_def)
    out_def = rns_mw01_row_hnf(M_def)
    _require(
        out_def["rank"] == 2 and out_def["pivots"] == piv_def_ref and out_def["T_hnf"] == A_def_ref,
        "Rank-deficient RNS HNF mismatch",
    )

    # Test (4) & (5): High-2-adic unit stabilization (`kappa = 70`) & constructively certified 512-prime 62-bit RNS cap:
    c_70 = _unit_stabilizer_mod(1 << 69, 1 << 70)
    _require(math.gcd(c_70, 1 << 70) == 1 and ((c_70 * (1 << 69) - (1 << 69)) % (1 << 70)) == 0, "kappa=70 unit stabilizer failed")
    primes_512 = get_rns_primes_62bit(RNS_62BIT_CERTIFIED_MAX)
    _require(
        len(set(primes_512)) == RNS_62BIT_CERTIFIED_MAX and min(primes_512) > (1 << 61) and max(primes_512) < (1 << 62),
        "Certified 512-prime 62-bit pool check failed",
    )
    cap_rejected = False
    try:
        _ = get_rns_primes_62bit(RNS_62BIT_CERTIFIED_MAX + 1)
    except (RuntimeError, ValueError):
        cap_rejected = True
    _require(cap_rejected, "Expected get_rns_primes_62bit(513) to enforce RNS_62BIT_CERTIFIED_MAX cap")
    hnf_cap_rejected = False
    try:
        _ = rns_mw01_row_hnf([[1 << 11000]])
    except (RuntimeError, ValueError):
        hnf_cap_rejected = True
    _require(hnf_cap_rejected, "Expected rns_mw01_row_hnf([[1 << 11000]]) (553 primes) to enforce <= 512-prime cap")

    d_0 = int(out_mw["abs_det_minor"])  # type: ignore[arg-type]
    H_mw = out_mw["H_minor"]  # type: ignore[assignment]
    return {
        "pivots_skipping_dependent_col_2": list(out_mw["pivots"]),  # type: ignore[arg-type]
        "abs_det_M_J": d_0,
        "hnf_diagonal": [H_mw[i][i] for i in range(4)],  # type: ignore[index]
        "exact_match_with_big_int_hnf": True,
        "p0_divisible_pivot_match": True,
        "rank_deficient_hnf_match": True,
        "unit_stabilizer_kappa70_verified": True,
        "certified_62bit_rns_primes_verified": RNS_62BIT_CERTIFIED_MAX,
        "certified_62bit_rns_cap_enforced": True,
    }


def _iv_log2_mul_rev_ub(b: int, *, allow_heuristic_fast_mul: bool = False) -> mp.mpf:
    b_eff = max(2, int(b))
    log2_sb = _iv_log2_ub(iv.mpf(10) * (iv.mpf(b_eff) ** 2))
    if not allow_heuristic_fast_mul:
        return log2_sb
    log2_b = max(1, _ceil_mpf_int(_iv_log2_int_ub(b_eff)))
    log2_log2_b = max(1, _ceil_mpf_int(_iv_log2_int_ub(max(2, log2_b))))
    log2_kar = _add(_iv_log2_ub(iv.mpf(18)), _mul(_iv_log2_ub(iv.mpf(3)), _iv_log2_int_ub(b_eff)))
    log2_fft = _iv_log2_ub(iv.mpf(64) * iv.mpf(b_eff) * iv.mpf(log2_b) * iv.mpf(log2_log2_b))
    return min(log2_sb, log2_kar, log2_fft)


def eval_prep_gates_schoolbook_and_rns_iv(
    log2_N_copy: mp.mpf,
    r: int,
    kappa: int,
    log2_R_val: mp.mpf,
    log2_R1_sq: mp.mpf,
    log2_nu: mp.mpf,
    a2: float,
    d_prep: float,
    beta_in_bits: int,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> Dict[str, mp.mpf]:
    """Outward-rounded 60-digit `mpmath.iv` `Definition A.8` per-leaf `Prep` gate upper bounds."""
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_r = _iv_log2_int_ub(max(2, r))
        log2_R_pos = max(mp.mpf(0), log2_R_val)
        log2_R1_eff = max(mp.mpf(0), log2_R_pos, log2_R1_sq)
        log2_R_eff = max(mp.mpf(1), log2_R1_eff)

        if log2_inv_covol_override is None:
            log2_inv_covol = max(mp.mpf(r), _mul(mp.mpf("0.5"), mp.mpf(beta_in_bits)))
        else:
            log2_inv_covol = max(mp.mpf(r), _iv_hi(iv.mpf(log2_inv_covol_override)))
        log2_q_denom = max(mp.mpf(2 * r), mp.mpf(beta_in_bits))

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
        log2_p4_sb = _iv_log2_int_ub(g_mul_sb)
        log2_prep_sb = _iv_log2_sum_ub([log2_p1_sb, log2_p2_sb, log2_p3_sb, log2_p4_sb])

        log2_w_mw = _add(_iv_log2_int_ub(2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls)), _iv_log2_mul_rev_ub(b_mant))
        B_c = b_Y + b_mant + _ceil_mpf_int(log2_r) + 8
        n_p_c = (B_c + 2 + 59) // 60 + 1
        n_primes = (2 * b_T + 59) // 60 + 2
        B_2T = 3 * b_T + b_Y + _ceil_mpf_int(log2_r) + 12
        n_p_T = _ceil_mpf_int(mp.fdiv(_add(_add(mp.mpf(3 * b_T + b_Y), log2_r), mp.mpf(12)), mp.mpf(60), rounding="c")) + 3
        B_3Z = b_Z + b_sin + _ceil_mpf_int(log2_r) + 8
        n_p_Z = _ceil_mpf_int(mp.fdiv(_add(_add(mp.mpf(b_Z + b_sin), log2_r), mp.mpf(8)), mp.mpf(60), rounding="c")) + 2
        log2_hnf_mw = _iv_log2_sum_ub([
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_mul_rev_ub(b_T)),
            _add(_add(_add(mp.mpf(4), _mul(mp.mpf(2), log2_r)), _iv_log2_mul_rev_ub(b_T)), _iv_log2_int_ub(max(2, _ceil_mpf_int(_iv_log2_int_ub(b_T))))),
        ])
        km2 = max(2, kappa - 1)
        log2_p4_mw = _iv_log2_sum_ub([
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_sum_ub([_iv_log2_mul_rev_ub(km2), _iv_log2_int_ub(8 * km2)])),
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_mul_rev_ub(max(2, kappa))),
        ])

        n_p_max = max(n_p_c, n_primes, n_p_T, n_p_Z)
        if n_p_max <= RNS_62BIT_CERTIFIED_MAX:
            log2_c_fma = _iv_log2_int_ub(r * max(1, r - 1) * n_p_c * 24000)
            log2_c_crt = (
                _add(_add(_iv_log2_int_ub(4 * r), _iv_log2_mul_rev_ub(B_c)), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_c))) + 1)))
            )
            log2_p1_mw = _add(_add(log2_nu, _iv_log2_int_ub(n_aa)), _iv_log2_sum_ub([
                log2_w_mw,
                _iv_log2_sum_ub([log2_c_fma, log2_c_crt]),
                _iv_log2_int_ub(g_rot_sb),
            ]))
            log2_rank_mw = _add(_add(_iv_log2_int_ub(n_primes * 24000), _mul(mp.mpf(2), log2_r)), log2_nu)
            log2_ty_mw = _iv_log2_sum_ub([
                _add(_add(_add(mp.mpf(1), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_p_T * 24000)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(max(2 * b_T, b_Y))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_T))) + 1))),
            ])
            log2_p2_mw = _iv_log2_sum_ub([log2_rank_mw, log2_hnf_mw, log2_ty_mw])
            log2_p3_mw = _iv_log2_sum_ub([
                _add(_add(_add(mp.mpf(2), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_p_Z * 24000)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(b_Z + b_sin)), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_Z))) + 1))),
                _add(_add(_add(log2_r, log2_nu), _iv_log2_int_ub(80)), _iv_log2_mul_rev_ub(b_sin)),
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
                _add(_add(_iv_log2_int_ub(4 * r), _iv_log2_mul_rev_ub(max(B_c, L_1))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p1))) + 1)))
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
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(max(2 * b_T, b_Y, L_2T))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_pT_dyn))) + 1))),
            ])
            log2_p2_mw = _iv_log2_sum_ub([log2_rank_mw, log2_hnf_mw, log2_ty_mw])

            log2_p3_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_3Z ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_3Z * (b_Z + b_sin + W_dyn))),
                _add(_add(_add(mp.mpf(2), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_pZ_dyn * g_fma_W)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(max(b_Z + b_sin, L_3Z))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_pZ_dyn))) + 1))),
                _add(_add(_add(log2_r, log2_nu), _iv_log2_int_ub(80)), _iv_log2_mul_rev_ub(b_sin)),
            ])
            log2_prep_mw = _iv_log2_sum_ub([log2_prime_scan, log2_p1_mw, log2_p2_mw, log2_p3_mw, log2_p4_mw])

        return {
            "log2_prep_schoolbook_ub": log2_prep_sb,
            "log2_prep_rns_mw01_ub": log2_prep_mw,
            "per_leaf_bits_saved": _sub(log2_prep_sb, log2_prep_mw),
            "g_mul_sb": mp.mpf(g_mul_sb),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _log2_mul_rev_float(b: int) -> float:
    b_eff = max(2, int(b))
    log2_b = max(1, math.ceil(_log2_int_float(b_eff)))
    log2_log2_b = max(1, math.ceil(_log2_int_float(max(2, log2_b))))
    lb_f = _log2_int_float(b_eff)
    return min(
        math.log2(10.0) + 2.0 * lb_f,
        math.log2(18.0) + math.log2(3.0) * lb_f,
        math.log2(64.0) + lb_f + _log2_int_float(log2_b) + _log2_int_float(log2_log2_b),
    )


def _log2_sum_float(vals: Sequence[float]) -> float:
    fin = [v for v in vals if v > -1e30]
    if not fin:
        return -math.inf
    mx = max(fin)
    return mx + math.log2(sum(2.0 ** (v - mx) for v in fin if (v - mx) > -105.0))


def _eval_prep_gates_rns_fast_float(
    log2_N_copy: float,
    r: int,
    kappa: int,
    log2_R_val: float | mp.mpf,
    log2_R1_sq: float | mp.mpf,
    log2_nu: float,
    a2: float,
    d_prep: float,
    beta_in_bits: int,
    *,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> float:
    log2_r = _log2_int_float(max(2, r))
    log2_R_pos = max(0.0, log2_R_val)
    log2_R1_eff = max(0.0, log2_R_pos, log2_R1_sq)
    log2_R_eff = max(1.0, log2_R1_eff)
    log2_inv_covol = max(float(r), log2_inv_covol_override) if log2_inv_covol_override is not None else max(float(r), 0.5 * float(beta_in_bits))
    log2_q_denom = max(2.0 * float(r), float(beta_in_bits))

    log2_inv_eps1 = 8.0 + max(0.0, log2_N_copy) + log2_nu
    b_trunc_sq = math.ceil(2.0 * log2_inv_eps1 + 6.0 + log2_r)
    n0_klein = 2 + math.ceil(2.0 * math.sqrt(max(1.0, a2) * float(b_trunc_sq)))
    target_aa = 4.0 + 2.0 * log2_inv_eps1
    t_aa = max(1, math.ceil(math.log(max(2.0, target_aa)) / math.log(3.0)))
    n_aa_log2 = float(t_aa) * math.log2(3.0)
    b_mant = b_trunc_sq + 16
    b_Y = math.ceil(0.5 * float(r) * log2_R_eff + log2_inv_covol + _log2_int_float(n0_klein + 1) + 6.0)

    n_exp_muls = 14 + math.ceil(math.log2(max(2.0, float((n0_klein + 1) ** 2) / max(1.0, a2)))) + math.ceil(float(b_mant) / 10.0)
    ell_gr = math.ceil(_log2_int_float(2 * n0_klein))
    n_gr_muls = 4 * (ell_gr + 1) * math.ceil(_log2_int_float(max(2, b_mant)))
    log2_n1_rot = _log2_int_float(2 * r * (ell_gr + 1) + 2) + n_aa_log2
    gates_per_rot = 8 * math.ceil(log2_inv_eps1 + 3.0 + log2_n1_rot + _log2_int_float(b_mant)) + 32
    g_rot = (2 * r * (ell_gr + 1) * b_mant + 2) * gates_per_rot

    log2_w_mw = _log2_int_float(2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls)) + _log2_mul_rev_float(b_mant)
    B_c = b_Y + b_mant + math.ceil(log2_r) + 8
    n_p_c = (B_c + 61) // 60 + 1
    log2_s_star = 0.5 * (math.log2(max(1.0, a2) * (float(r) + 2.0 * d_prep) / 3.0) + log2_R1_eff)
    b_T = max(8, math.ceil(float(r) * max(0.5, log2_s_star) + log2_inv_covol + log2_r + 4.0))
    n_primes = (2 * b_T + 59) // 60 + 2
    n_p_T = math.ceil((float(3 * b_T + b_Y) + log2_r + 12.0) / 60.0) + 3
    log2_varpi_min = math.log2(max(1e-9, a2)) + log2_R1_eff - ((4.0 / 49.0) * math.pi * a2) / math.log(2.0)
    b_sin = max(16, math.ceil(4.0 + 2.0 * max(0.5, log2_s_star) - log2_varpi_min) + 2)
    b_Z = math.ceil(log2_nu + log2_q_denom + 2.0 * max(0.5, log2_s_star)) + b_sin + 4
    n_p_Z = math.ceil((float(b_Z + b_sin) + log2_r + 8.0) / 60.0) + 2

    g_fma_f = 24000
    if max(n_p_c, n_primes, n_p_T, n_p_Z) > RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB:
        B_max_f = max(B_c + 2, 2 * b_T + 2, 3 * b_T + b_Y + math.ceil(log2_r) + 12, b_Z + b_sin + math.ceil(log2_r) + 8)
        w_f = max(62, math.ceil(_log2_int_float(B_max_f)) + 2)
        W_f = w_f + 2
        g_fma_f = max(24000, 120 * W_f * W_f)
        n_p_c = (B_c + 2 + w_f - 2) // (w_f - 1) + 1
        n_primes = (2 * b_T + 2 + w_f - 2) // (w_f - 1) + 2
        n_p_T = (3 * b_T + b_Y + math.ceil(log2_r) + 12 + w_f - 2) // (w_f - 1) + 3
        n_p_Z = (b_Z + b_sin + math.ceil(log2_r) + 8 + w_f - 2) // (w_f - 1) + 2

    log2_c_fma = _log2_int_float(r * max(1, r - 1) * n_p_c * g_fma_f)
    log2_c_crt = _log2_int_float(4 * r) + _log2_mul_rev_float(B_c) + 2.0 * _log2_int_float(math.ceil(_log2_int_float(max(2, n_p_c))) + 1)
    log2_p1 = log2_nu + n_aa_log2 + _log2_sum_float([log2_w_mw, log2_c_fma, log2_c_crt, _log2_int_float(g_rot)])

    log2_rank = _log2_int_float(n_primes * g_fma_f) + 2.0 * log2_r + log2_nu
    log2_hnf = _log2_sum_float([
        2.0 + 3.0 * log2_r + _log2_mul_rev_float(b_T),
        4.0 + 2.0 * log2_r + _log2_mul_rev_float(b_T) + _log2_int_float(max(2, math.ceil(_log2_int_float(b_T)))),
    ])
    log2_ty = _log2_sum_float([
        1.0 + 2.0 * log2_r + log2_nu + _log2_int_float(n_p_T * g_fma_f),
        2.0 + log2_r + log2_nu + _log2_mul_rev_float(max(2 * b_T, b_Y)) + 2.0 * _log2_int_float(math.ceil(_log2_int_float(max(2, n_p_T))) + 1),
    ])
    log2_p2 = _log2_sum_float([log2_rank, log2_hnf, log2_ty])

    log2_p3 = _log2_sum_float([
        2.0 + 2.0 * log2_r + log2_nu + _log2_int_float(n_p_Z * g_fma_f),
        2.0 + log2_r + log2_nu + _log2_mul_rev_float(b_Z + b_sin) + 2.0 * _log2_int_float(math.ceil(_log2_int_float(max(2, n_p_Z))) + 1),
        log2_r + log2_nu + math.log2(80.0) + _log2_mul_rev_float(b_sin),
    ])
    km2 = max(2, kappa - 1)
    log2_p4 = _log2_sum_float([
        2.0 + 3.0 * log2_r + _log2_sum_float([_log2_mul_rev_float(km2), _log2_int_float(8 * km2)]),
        2.0 + 3.0 * log2_r + _log2_mul_rev_float(max(2, kappa)),
    ])
    return _log2_sum_float([log2_p1, log2_p2, log2_p3, log2_p4])


# =============================================================================
# 3. Certified `c_0(m)` Dual Norms, Section 37 Collimation, `[YLC14]` AA, & `A_0`
# =============================================================================

_SHELL_POLY_POS_COEFFS: Dict[int, List[Tuple[int, int]]] = {}


def _positive_shell_poly_coeffs(k: int) -> List[Tuple[int, int]]:
    got = _SHELL_POLY_POS_COEFFS.get(k)
    if got is not None:
        return got
    coeffs: Dict[int, int] = {1: 1}
    for a in range(1, k):
        a2 = a * a
        nxt: Dict[int, int] = {}
        for deg, c_val in coeffs.items():
            nxt[deg + 2] = nxt.get(deg + 2, 0) + c_val
            nxt[deg] = nxt.get(deg, 0) - a2 * c_val
        coeffs = nxt
    pos = sorted((deg, c_val) for deg, c_val in coeffs.items() if c_val > 0)
    _SHELL_POLY_POS_COEFFS[k] = pos
    return pos


def _exact_isotropic_shell_bound_iv(m: int, k: int) -> object:
    pos = _positive_shell_poly_coeffs(k)
    k_pos = len(pos)
    km = k * m
    tr_s = sum(c_val * (km ** deg) for deg, c_val in pos)
    return (iv.mpf(2 * k_pos) / iv.mpf(math.factorial(2 * k - 1))) * iv.mpf(tr_s)


_C0_CACHE: Dict[Tuple[int, float, int], Dict[str, float]] = {}


def certified_dual_norm_c0_iv(
    m: int,
    *,
    tau_a: float = 1.0 / 64.0,
    max_shells: int = 8,
) -> Dict[str, float]:
    """Outward-rounded 60-digit `mpmath.iv` certification of `R_{1,2b}(m)` and `R_{1,b}(m)` for all `m >= 1`."""
    _require(m >= 1, f"Expected rank m >= 1 in certified_dual_norm_c0_iv, got {m}")
    key = (m, _fmt_est_float(tau_a, 8), max_shells)
    got = _C0_CACHE.get(key)
    if got is not None:
        return dict(got)

    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        rho = iv.mpf(1) - iv.mpf(str(tau_a))
        shells = [_exact_isotropic_shell_bound_iv(m, k) for k in range(1, max_shells + 1)]
        sqrt_m = iv.sqrt(iv.mpf(m))
        sqrt_8pi = iv.sqrt(iv.mpf(8) * iv.pi)
        sqrt_2pi = iv.sqrt(iv.mpf(2) * iv.pi)

        alpha_strs = ("1.06", "1.10", "1.14", "1.19", "1.25", "1.32", "1.40")
        xnorm_strs = ("2.35", "2.60", "2.90", "3.30", "3.80")

        def _certify_s(s_f: float) -> Optional[Tuple[mp.mpf, mp.mpf]]:
            s_iv = iv.mpf(str(s_f))
            s2 = s_iv * s_iv
            rem_dec = rho * sqrt_8pi * s_iv - sqrt_m
            if _iv_lo(rem_dec) <= mp.mpf("0.25"):
                return None
            exp_xdec = iv.exp(-iv.mpf("0.5") * rem_dec * rem_dec)

            rem_tail = iv.sqrt(iv.mpf(4 * (max_shells + 1)) * iv.pi) * s_iv - sqrt_m
            if _iv_lo(rem_tail) <= mp.mpf("0.25"):
                return None
            exp_xtail = iv.exp(-iv.mpf("0.5") * rem_tail * rem_tail)
            sh_sum = sum(shells[k - 1] * iv.exp(-iv.mpf(2 * k) * iv.pi * s2) for k in range(1, max_shells + 1))
            if _iv_hi(sh_sum + exp_xtail) >= mp.mpf("0.20"):
                return None
            delta_lam = (sh_sum + exp_xtail) / (iv.mpf(1) - exp_xtail)

            delta_c = iv.mpf("1e-4") + exp_xdec + delta_lam
            tv_samp = iv.sqrt(iv.mpf(2) * delta_c + iv.mpf(3) * delta_lam) + iv.mpf("0.005")
            if _iv_hi(tv_samp) >= mp.mpf("0.45"):
                return None

            best_r2b: Optional[mp.mpf] = None
            for a_str in alpha_strs:
                alp = iv.mpf(a_str)
                s_eff_sq = (iv.mpf(2) * s2) / (alp * alp)
                s_eff = iv.sqrt(s_eff_sq)
                rem_t2 = iv.sqrt(iv.mpf(2 * (max_shells + 1)) * iv.pi) * s_eff - sqrt_m
                if _iv_lo(rem_t2) <= mp.mpf("0.25"):
                    continue
                et2 = iv.exp(-iv.mpf("0.5") * rem_t2 * rem_t2)
                sh2 = sum(shells[k - 1] * iv.exp(-iv.mpf(k) * iv.pi * s_eff_sq) for k in range(1, max_shells + 1))
                if _iv_hi(sh2 + et2) >= mp.mpf("0.80"):
                    continue
                rho_sub = (sh2 + et2) / (iv.mpf(1) - et2)
                p_sub = (iv.mpf(1) + rho_sub) / alp
                for xn_str in xnorm_strs:
                    xn = iv.mpf(xn_str)
                    fail_sum = p_sub + iv.exp(-xn) + tv_samp
                    if _iv_hi(fail_sum) <= _iv_lo(iv.mpf(29) / iv.mpf(30)):
                        cand_r2b = _iv_hi((s_iv / sqrt_2pi) * (sqrt_m + iv.sqrt(iv.mpf(2) * xn)))
                        if best_r2b is None or cand_r2b < best_r2b:
                            best_r2b = cand_r2b

            if best_r2b is None:
                return None
            best_rb = _iv_hi(iv.sqrt(iv.mpf(2)) * iv.mpf(best_r2b))
            return best_r2b, best_rb

        s_lo = 0.14 * math.sqrt(float(m))
        s_hi = (0.90 if m >= 16 else 2.40) * math.sqrt(float(m))
        best_pair: Optional[Tuple[mp.mpf, mp.mpf]] = None
        lo_b = s_lo
        hi_b = s_hi
        for idx in range(1, 25):
            s_try = s_lo + (s_hi - s_lo) * (float(idx) / 24.0)
            cand = _certify_s(s_try)
            if cand is not None:
                best_pair = cand
                hi_b = s_try
                lo_b = s_lo + (s_hi - s_lo) * (float(idx - 1) / 24.0)
                break
        for _ in range(14):
            mid_b = 0.5 * (lo_b + hi_b)
            cand = _certify_s(mid_b)
            if cand is not None:
                best_pair = cand
                hi_b = mid_b
            else:
                lo_b = mid_b

        _require(best_pair is not None, f"Failed to certify dual norm c_0(m) at m={m}, tau_a={tau_a}")
        r2b_hi, rb_hi = best_pair  # type: ignore[misc]
        _require(rb_hi >= mp.mpf(1), f"Minkowski lower bound violated at m={m}: R1_on_b={rb_hi}")
        c0_ub = _iv_hi(iv.mpf(r2b_hi) / iv.mpf(m))
        res = {
            "R1_on_2b": _iv_ceil_float(r2b_hi, 6),
            "R1_on_b": _iv_ceil_float(rb_hi, 6),
            "c0_on_2b": _iv_ceil_float(c0_ub, 6),
        }
        _C0_CACHE[key] = res
        return dict(res)
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _g_rref_reversible(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0:
        return 0
    r_eff = min(rows, cols)
    return int(3 * (r_eff ** 2) * cols - (r_eff ** 3) + 6 * r_eff * cols)


def _g_lemma_37_10(n: int, n_prime: int, n_dprime: int, d: int) -> int:
    r1 = n_prime + n_dprime
    g1 = _g_rref_reversible(r1, n)
    dim_D = (n_dprime + 1) * (n_dprime + d)
    r_iso = n_dprime * (n_dprime + d)
    g_form = 4 * r_iso * n * dim_D
    g_iso = _g_rref_reversible(r_iso, dim_D)
    g3 = _g_rref_reversible(n_dprime, n_dprime + d)
    return int(g1 + g_form + g_iso + g3)


def _solve_d_prep_fixed_point_iv(log2_N_copy: mp.mpf, r: int) -> Tuple[float, float, mp.mpf]:
    ln2 = iv.log(iv.mpf(2))
    a2_floor = max(4, _ceil_mpf_int(_iv_hi(iv.log(iv.mpf(24 * r)) / iv.pi)))
    d_prep = max(
        9,
        _ceil_mpf_int(
            _iv_hi(iv.mpf(2) * (iv.mpf(log2_N_copy) + iv.mpf(6)) * ln2 + iv.log(iv.mpf(8 * r)) + iv.mpf(35) * ln2)
        ),
    )
    a2_prep = 14
    log2_nu = mp.mpf(32)
    for _ in range(12):
        prev_d = d_prep
        a2_prep = max(
            a2_floor,
            _ceil_mpf_int(
                _iv_hi((iv.mpf(49) / (iv.mpf(16) * iv.pi)) * iv.log(iv.mpf(20 * r) * iv.sqrt(iv.mpf(r + 2 * d_prep))))
            ),
        )
        log2_nu = _iv_hi(
            iv.log(iv.mpf(8 * d_prep * (r + 2 * d_prep))) / ln2
            + (iv.mpf(8) / iv.mpf(49)) * iv.pi * iv.mpf(a2_prep) / ln2
        )
        d_prep = max(
            9,
            _ceil_mpf_int(
                _iv_hi(iv.mpf(2) * (iv.mpf(log2_N_copy) + iv.mpf(5)) * ln2 + iv.log(iv.mpf(8 * r)) + iv.mpf(log2_nu) * ln2)
            ),
        )
        if d_prep == prev_d:
            break
    a2_prep = max(
        a2_floor,
        _ceil_mpf_int(
            _iv_hi((iv.mpf(49) / (iv.mpf(16) * iv.pi)) * iv.log(iv.mpf(20 * r) * iv.sqrt(iv.mpf(r + 2 * d_prep))))
        ),
    )
    log2_nu = _iv_hi(
        iv.log(iv.mpf(8 * d_prep * (r + 2 * d_prep))) / ln2
        + (iv.mpf(8) / iv.mpf(49)) * iv.pi * iv.mpf(a2_prep) / ln2
    )
    return float(d_prep), float(a2_prep), log2_nu


_COLLIM_TPL_CACHE: Dict[Tuple[str, int, int, int, bool, bool], Dict[str, str | float]] = {}


def eval_collimation_core_iv(
    mode: str,
    r: int,
    k_mod2: int,
    *,
    log2_R_val: float | mp.mpf,
    log2_R1_sq: float | mp.mpf,
    allow_4b_imin2: bool,
    beta_in_bits: int,
    use_rns_mw01: bool = True,
    use_pool_1bit: bool = True,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> Dict[str, object]:
    """
    Evaluate 1 execution of the Section 37 collimation core (`mode in {"proved", "conditioned_babai"}`):
      - Saves/sets/restores `mp.dps` & `iv.dps` (`>= 60`) on every call, and runs in overflow-safe log2-domain.
      - Enforces baseline `Section 34` schoolbook `Prep` (`use_rns_mw01_eff = False`) and disables unproved
        `0.5 D + 1` 1-bit pool reuse whenever `mode == "proved"`.
    """
    use_rns_mw01_eff = bool(use_rns_mw01) and (mode != "proved")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_R_eff = max(0.0, log2_R_val)
        log2_R1_eff = max(0.0, log2_R1_sq)
        if mode == "proved":
            kap = max(2, _ceil_mpf_int(_add(_iv_log2_ub(iv.mpf("3.5")), _iv_hi(iv.mpf(log2_R_eff)))))
            pool_eff = False
        elif mode == "conditioned_babai":
            log2_R_eff, log2_R1_eff = float(log2_R_eff), float(log2_R1_eff)
            kap = max(2, math.ceil(max(2.0, math.log2(2.25) + log2_R_eff) - 1e-12))
            pool_eff = bool(use_pool_1bit)
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        k_cap = min(r, max(1, k_mod2))
        min_i = 2 if (allow_4b_imin2 and k_cap == 1) else 3
        tpl_key = (mode, r, k_cap, kap, min_i == 2, pool_eff)
        tpl = _COLLIM_TPL_CACHE.get(tpl_key)
        if tpl is None:
            ell = max(1, kap - 1)
            D_mid = (r * (r - 1)) // 2
            D_top = D_mid + (1 if k_mod2 >= 1 else 0)
            mu_b = min(D_mid, k_cap * r - (k_cap * (k_cap + 1)) // 2)
            mu_c = D_mid - mu_b
            km1 = max(1, kap - 1)
            g_mul = int(28 * (r ** 3) * (km1 ** 3) + 40 * (r ** 3) * (km1 ** 2))

            if mode == "proved":
                num_sub_1 = 1 + k_cap * (ell - 1)
                log2_pad_1 = math.ceil(_log2_int_float(max(1, 16 * num_sub_1)))
                log2_dmid1 = _iv_log2_int_ub(max(1, D_mid + 1))
                log2_cur_1 = _iv_log2_int_ub(max(1, D_top + log2_pad_1))
                if ell > 1:
                    log2_dem_mid_1 = _iv_log2_int_ub(max(1, k_cap * (D_mid + log2_pad_1)))
                    for _ in range(ell - 1):
                        log2_cur_1 = _iv_log2_sum_ub([_add(log2_cur_1, log2_dmid1), log2_dem_mid_1])
                log2_copies_1 = log2_cur_1

                uses_2bit = False
                log2_copies_best = log2_copies_1
                log2_collim_only = mp.mpf("-inf")
                if 1 <= mu_b < D_mid and kap >= min_i + 4:
                    wi_levels = list(range(min_i, kap - 3))
                    wtop_levels = list(range(min_i, kap - 2))
                    d_map: Dict[int, int] = {i: 420 for i in wi_levels}
                    d_top_map: Dict[int, int] = {j: 120 for j in wtop_levels}
                    d_base = 420
                    log2_wi_u: Dict[int, mp.mpf] = {}
                    log2_wt_u: Dict[int, mp.mpf] = {}
                    log2_u2_base: Optional[mp.mpf] = None
                    single_terms: List[mp.mpf] = []
                    log2_c2 = log2_copies_1

                    log2_dem_top = _iv_log2_int_ub(D_top + log2_pad_1)
                    log2_dem_mid = _iv_log2_int_ub(k_cap * (D_mid + log2_pad_1))

                    for _ in range(16):
                        prev_st = (dict(d_map), dict(d_top_map), d_base)
                        u2_log2: Dict[int, Optional[mp.mpf]] = {i: None for i in range(min_i, kap - 1)}
                        log2_wt_u = {}
                        single_terms = []
                        leaf_terms: List[mp.mpf] = []

                        if min_i == 2:
                            w_t2 = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (d_top_map[2] + 2) * mu_b + 3 * d_top_map[2])
                            log2_wt_u[2] = log2_dem_top
                            u2_log2[2] = _add(log2_dem_top, w_t2)
                            start_j = 3
                        else:
                            single_terms.append(log2_dem_top)
                            log2_n_u3 = _iv_log2_sum_ub([_add(log2_dem_top, log2_dmid1), log2_dem_mid])
                            w_t3 = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (d_top_map[3] + 2) * mu_b + 3 * d_top_map[3])
                            log2_wt_u[3] = log2_n_u3
                            u2_log2[3] = _add(log2_n_u3, w_t3)
                            start_j = 4

                        for j in range(start_j, kap + 1):
                            if j >= kap - 2:
                                leaf_terms.append(_add(log2_dem_mid, _mul(mp.mpf(kap - j), log2_dmid1)))
                                for pwr in range(kap - j):
                                    single_terms.append(_add(log2_dem_mid, _mul(mp.mpf(pwr), log2_dmid1)))
                            else:
                                dj = d_top_map[j]
                                w_tj = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (dj + 2) * mu_b + 3 * dj)
                                log2_wt_u[j] = log2_dem_mid if j not in log2_wt_u else _iv_log2_sum_ub([log2_wt_u[j], log2_dem_mid])
                                term_j = _add(log2_dem_mid, w_tj)
                                u2_log2[j] = term_j if u2_log2[j] is None else _iv_log2_sum_ub([u2_log2[j], term_j])  # type: ignore[list-item]

                        log2_wi_u = {}
                        for i in wi_levels:
                            cu = u2_log2[i]
                            if cu is not None:
                                log2_wi_u[i] = cu
                                di = d_map[i]
                                w_wi = _iv_log2_int_ub(5 * mu_c + 2 * (mu_b ** 2) + (2 * di + 4) * mu_b + 5 * di)
                                nxt_v = _add(cu, w_wi)
                                u2_log2[i + 2] = nxt_v if u2_log2[i + 2] is None else _iv_log2_sum_ub([u2_log2[i + 2], nxt_v])  # type: ignore[list-item]

                        log2_wb = _iv_log2_int_ub(2 * (mu_c + d_base) + 2)
                        base_uses_t: List[mp.mpf] = []
                        if u2_log2.get(kap - 2) is not None:
                            ue = u2_log2[kap - 2]  # type: ignore[assignment]
                            leaf_terms.append(_add(ue, log2_wb))
                            base_uses_t.append(ue)
                        if u2_log2.get(kap - 3) is not None:
                            uo = u2_log2[kap - 3]  # type: ignore[assignment]
                            single_terms.append(_add(uo, log2_wb))
                            leaf_terms.append(_add(_add(uo, log2_wb), log2_dmid1))
                            base_uses_t.append(uo)
                        log2_c2 = _iv_log2_sum_ub(leaf_terms)
                        log2_u2_base = _iv_log2_sum_ub(base_uses_t) if base_uses_t else None

                        l_src = max(1, len(log2_wi_u) + len(log2_wt_u) + (1 if base_uses_t else 0))
                        log2_lsrc = _iv_log2_int_ub(l_src)
                        for i, u_v in log2_wi_u.items():
                            d_map[i] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(u_v, mp.mpf(7)), log2_lsrc))))
                        for j, u_v in log2_wt_u.items():
                            d_top_map[j] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(u_v, mp.mpf("6.5")), log2_lsrc))))
                        if log2_u2_base is not None:
                            d_base = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(log2_u2_base, mp.mpf(6)), log2_lsrc))))
                        if (d_map, d_top_map, d_base) == prev_st:
                            break

                    if log2_c2 < log2_copies_1:
                        uses_2bit = True
                        log2_copies_best = log2_c2
                        col_terms_iv: List[mp.mpf] = []
                        for i, u_v in log2_wi_u.items():
                            dv = d_map[i]
                            n0 = mu_c + mu_b + (mu_b + 1) * (mu_b + dv)
                            w_w = 2 * n0 + 3 * (mu_c + dv)
                            g_wi = 6 * w_w * g_mul + 4 * w_w * (16 * mu_c + 6 * mu_b) + 4 * _g_rref_reversible(mu_c, mu_c + dv) + 2 * _g_lemma_37_10(n0, mu_c, mu_b, dv)
                            col_terms_iv.append(_add(u_v, _iv_log2_int_ub(g_wi)))
                        for j, u_v in log2_wt_u.items():
                            dv = d_top_map[j]
                            n_top = mu_b + (mu_b + 1) * (mu_b + dv)
                            w_t = n_top + 2 * (mu_c + dv)
                            g_wt = 6 * w_t * g_mul + 4 * w_t * (6 * mu_c + 6 * mu_b) + 2 * _g_rref_reversible(mu_c, mu_c + dv) + _g_lemma_37_10(n_top, 0, mu_b, dv)
                            col_terms_iv.append(_add(u_v, _iv_log2_int_ub(g_wt)))
                        if log2_u2_base is not None:
                            w_b = 2 * (mu_c + d_base) + 2
                            g_wb = 4 * w_b * g_mul + 24 * w_b * mu_c + 2 * _g_rref_reversible(mu_c, mu_c + d_base)
                            col_terms_iv.append(_add(log2_u2_base, _iv_log2_int_ub(g_wb)))
                        if single_terms:
                            g_s1 = (D_mid + 1) * (4 * g_mul + 2 * D_mid) + _g_rref_reversible(D_mid, D_mid + 1)
                            col_terms_iv.append(_add(_iv_log2_sum_ub(single_terms), _iv_log2_int_ub(g_s1)))
                        if col_terms_iv:
                            log2_collim_only = _iv_log2_sum_ub(col_terms_iv)

                if not uses_2bit and ell > 1:
                    g_step = 4 * g_mul + 4 * D_mid + _g_rref_reversible(D_mid, D_mid + 1)
                    log2_collim_only = _add(log2_copies_best, _iv_log2_int_ub(g_step))

                d_prep, a2_prep, log2_nu = _solve_d_prep_fixed_point_iv(log2_copies_best, r)
                tpl = {
                    "log2_N_copy_str": str(_dyadic_decimal(log2_copies_best)),
                    "log2_collim_only_str": "-inf" if (mp.isinf(log2_collim_only) and log2_collim_only < 0) else str(_dyadic_decimal(log2_collim_only)),
                    "d_prep": d_prep,
                    "a2_prep": a2_prep,
                    "log2_nu_str": str(_dyadic_decimal(log2_nu)),
                }
            else:
                d_heur = 2
                simon_slack = 2
                log2_mult_1 = (_log2_int_float(D_mid + 2) - 1.0) if pool_eff else _log2_int_float(max(1, D_mid + 1))
                log2_cur_1_h = _log2_int_float(max(1, D_top + simon_slack))
                log2_dem_mid_1_h = _log2_int_float(max(1, k_cap * (D_mid + simon_slack)))
                for _ in range(ell - 1):
                    log2_cur_1_h = _log2_sum_float([log2_cur_1_h + log2_mult_1, log2_dem_mid_1_h])
                log2_copies_1_h = log2_cur_1_h

                log2_copies_2_h = math.inf
                log2_col_2_h = -math.inf
                if 1 <= mu_b < D_mid and kap >= min_i + 4:
                    w_wi_int = 5 * mu_c + 2 * (mu_b ** 2) + (2 * d_heur + 4) * mu_b + 5 * d_heur
                    w_top_int = 2 * mu_c + (mu_b ** 2) + (d_heur + 2) * mu_b + 3 * d_heur
                    w_base_int = 2 * (mu_c + d_heur) + 2
                    log2_w_top = _log2_int_float(w_top_int)
                    log2_w_wi = _log2_int_float(w_wi_int)
                    log2_w_base = _log2_int_float(w_base_int)
                    log2_dem_top_h = _log2_int_float(D_top + simon_slack)
                    log2_dem_mid_h = _log2_int_float(k_cap * (D_mid + simon_slack))
                    log2_u2: Dict[int, float] = {i: -math.inf for i in range(min_i, kap - 1)}
                    log2_wt_u_h: Dict[int, float] = {j: -math.inf for j in range(min_i, kap - 2)}
                    if min_i == 2:
                        log2_wt_u_h[2] = log2_dem_top_h
                        log2_u2[2] = log2_dem_top_h + log2_w_top
                        start_j = 3
                    else:
                        log2_n_u3_h = _log2_sum_float([log2_dem_top_h + log2_mult_1, log2_dem_mid_h])
                        log2_wt_u_h[3] = log2_n_u3_h
                        log2_u2[3] = log2_n_u3_h + log2_w_top
                        start_j = 4
                    sub_t: List[float] = []
                    for j in range(start_j, kap + 1):
                        if j >= kap - 2:
                            sub_t.append(log2_dem_mid_h + float(kap - j) * log2_mult_1)
                        else:
                            log2_wt_u_h[j] = _log2_sum_float([log2_wt_u_h[j], log2_dem_mid_h])
                            log2_u2[j] = _log2_sum_float([log2_u2[j], log2_dem_mid_h + log2_w_top])
                    log2_wi_u_h: Dict[int, float] = {}
                    for i in range(min_i, kap - 3):
                        log2_wi_u_h[i] = log2_u2[i]
                        if log2_u2[i] > -1e30:
                            log2_u2[i + 2] = _log2_sum_float([log2_u2[i + 2], log2_u2[i] + log2_w_wi])
                    tot_t = list(sub_t)
                    if log2_u2.get(kap - 2, -math.inf) > -1e30:
                        tot_t.append(log2_u2[kap - 2] + log2_w_base)
                    if log2_u2.get(kap - 3, -math.inf) > -1e30:
                        tot_t.append(log2_u2[kap - 3] + log2_w_base + log2_mult_1)
                    log2_copies_2_h = _log2_sum_float(tot_t)

                    n0_h = mu_c + mu_b + (mu_b + 1) * (mu_b + d_heur)
                    g_wi = 6 * w_wi_int * g_mul + 4 * w_wi_int * (16 * mu_c + 6 * mu_b) + 4 * _g_rref_reversible(mu_c, mu_c + d_heur) + 2 * _g_lemma_37_10(n0_h, mu_c, mu_b, d_heur)
                    nt_h = mu_b + (mu_b + 1) * (mu_b + d_heur)
                    g_wt = 6 * w_top_int * g_mul + 4 * w_top_int * (6 * mu_c + 6 * mu_b) + 2 * _g_rref_reversible(mu_c, mu_c + d_heur) + _g_lemma_37_10(nt_h, 0, mu_b, d_heur)
                    g_wb = 4 * w_base_int * g_mul + 24 * w_base_int * mu_c + 2 * _g_rref_reversible(mu_c, mu_c + d_heur)
                    col_t: List[float] = []
                    for _, log2_u in log2_wi_u_h.items():
                        if log2_u > -1e30:
                            col_t.append(log2_u + _log2_int_float(g_wi))
                    for _, log2_u in log2_wt_u_h.items():
                        if log2_u > -1e30:
                            col_t.append(log2_u + _log2_int_float(g_wt))
                    b_t = [v for v in (log2_u2.get(kap - 2, -math.inf), log2_u2.get(kap - 3, -math.inf)) if v > -1e30]
                    if b_t:
                        col_t.append(_log2_sum_float(b_t) + _log2_int_float(g_wb))
                    if col_t:
                        log2_col_2_h = _log2_sum_float(col_t)

                uses_2_h = log2_copies_2_h < log2_copies_1_h
                log2_c_best_h = log2_copies_2_h if uses_2_h else log2_copies_1_h
                if uses_2_h and log2_col_2_h > -1e30:
                    col_str_h = repr(log2_col_2_h)
                elif ell > 1:
                    g_step = 4 * g_mul + 4 * D_mid + _g_rref_reversible(D_mid, D_mid + 1)
                    col_str_h = repr(log2_c_best_h + _log2_int_float(g_step))
                else:
                    col_str_h = "-inf"

                a2_h = max(1.5, math.log(4.0 * float(r)) / math.pi)
                nu_h = 4 * r * math.ceil(math.log(float(max(3, r))))
                tpl = {
                    "log2_N_copy_str": repr(log2_c_best_h),
                    "log2_collim_only_str": col_str_h,
                    "d_prep": 6.0,
                    "a2_prep": a2_h,
                    "log2_nu_str": repr(_log2_int_float(nu_h)),
                }
            _COLLIM_TPL_CACHE[tpl_key] = tpl

        log2_copies_best = _read_upper(str(tpl["log2_N_copy_str"]))
        col_s = str(tpl["log2_collim_only_str"])
        log2_collim_only = mp.mpf("-inf") if col_s == "-inf" else _read_upper(col_s)
        d_prep = float(tpl["d_prep"])
        a2_prep = float(tpl["a2_prep"])
        log2_nu = _read_upper(str(tpl["log2_nu_str"]))

        if mode == "conditioned_babai" and use_rns_mw01_eff:
            log2_c_f = float(log2_copies_best)
            log2_col_f = -math.inf if col_s == "-inf" else float(log2_collim_only)
            log2_prep_f = _eval_prep_gates_rns_fast_float(
                log2_c_f, r, kap, log2_R_eff, log2_R1_eff, float(log2_nu), a2_prep, d_prep, beta_in_bits,
                log2_inv_covol_override=log2_inv_covol_override,
            )
            log2_tot_f = _log2_sum_float([log2_c_f + log2_prep_f, log2_col_f])
            return {
                "kappa": float(kap),
                "log2_N_copy": _fmt_est_float(log2_c_f, 4),
                "log2_G_total": _fmt_est_float(log2_tot_f, 4),
                "log2_G_total_schoolbook": _fmt_est_float(log2_tot_f, 4),
                "log2_G_Prep_sb": _fmt_est_float(log2_prep_f, 4),
                "log2_G_Prep_rns_mw01": _fmt_est_float(log2_prep_f, 4),
                "prep_rns_bits_saved_per_leaf": 0.0,
            }

        pr = eval_prep_gates_schoolbook_and_rns_iv(
            log2_copies_best,
            r,
            kap,
            _iv_hi(iv.mpf(log2_R_eff)),
            _iv_hi(iv.mpf(log2_R1_eff)),
            log2_nu,
            a2_prep,
            d_prep,
            beta_in_bits,
            log2_inv_covol_override=log2_inv_covol_override,
        )
        log2_prep_use = pr["log2_prep_rns_mw01_ub"] if use_rns_mw01_eff else pr["log2_prep_schoolbook_ub"]
        log2_gates_tot = _iv_log2_sum_ub([_add(log2_copies_best, log2_prep_use), log2_collim_only])
        log2_gates_sb_tot = _iv_log2_sum_ub([_add(log2_copies_best, pr["log2_prep_schoolbook_ub"]), log2_collim_only])

        c_dec, c_f = _iv_ceil_dec_and_float(log2_copies_best, 4)
        g_dec, g_f = _iv_ceil_dec_and_float(log2_gates_tot, 4)
        sb_dec, sb_f = _iv_ceil_dec_and_float(log2_gates_sb_tot, 4)
        return {
            "kappa": float(kap),
            "log2_N_copy": c_f,
            "log2_N_copy_dec": c_dec,
            "log2_G_total": g_f,
            "log2_G_total_dec": g_dec,
            "log2_G_total_schoolbook": sb_f,
            "log2_G_total_schoolbook_dec": sb_dec,
            "log2_G_Prep_sb": _to_ub_float_6(pr["log2_prep_schoolbook_ub"]),
            "log2_G_Prep_rns_mw01": _to_ub_float_6(pr["log2_prep_rns_mw01_ub"]),
            "prep_rns_bits_saved_per_leaf": _fmt_est_float(float(pr["per_leaf_bits_saved"]), 2),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _gsa_rhf(beta: int) -> float:
    if beta < 36:
        return 1.0219 if beta <= 2 else (1.0128 + (1.0219 - 1.0128) * float(20 - min(20, beta)) / 18.0)
    b = float(beta)
    return ((b / (2.0 * math.pi * math.e)) * ((math.pi * b) ** (1.0 / b))) ** (1.0 / (2.0 * (b - 1.0)))


def _ylc_degree_certified(q_cosets: int, delta_amp: float) -> int:
    q_eff = max(16, int(q_cosets))
    ell = max(1, math.ceil(0.5 * math.sqrt(float(q_eff) / 0.75) * math.log(2.0 / delta_amp)))
    # The float estimate only seeds the search. Certify the degree by
    # enclosing cosh(acosh(1/delta)/L) * sqrt(1 - 3/(4q)).
    u = 1 / iv.mpf(str(delta_amp))
    angle = iv.log(u + iv.sqrt(u*u - 1))
    scale = iv.sqrt(1 - iv.mpf(3) / (4 * q_eff))
    for inc in range(64):
        l_cand = 2 * (ell + inc) + 1
        z = angle / l_cand
        lhs = (iv.exp(z) + iv.exp(-z)) * scale / 2
        if _iv_hi(lhs) <= 1:
            return l_cand
    raise RuntimeError("YLC Chebyshev degree search exceeded bound")


def eval_a0_short_dual(
    n: int,
    *,
    beta_in_bits: int,
    mode: str,
    use_rns_mw01: bool = True,
    log2_ell0_override: Optional[int | float | mp.mpf] = None,
    phase1_only: bool = False,
    single_vector_final_round: bool = False,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> Dict[str, object]:
    """
    Evaluate two-phase Form-`4b` + `[YLC14]` AA short-dual preprocessing `A_0`:
      - Baseline `Section 34` schoolbook `Prep` (`use_rns_mw01_eff = False`) and full `(4 a_1)^n`
        determinant scaling `0.5 * (log2_det_G + n * log2(4 * a_1) + n)` in `mode == "proved"`.
      - Pure elementary quantum gates (`classical_ops_log2_ub` reported separately).
    """
    use_rns_mw01_eff = bool(use_rns_mw01) and (mode != "proved")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_ell0 = _mul(0.5, beta_in_bits) if log2_ell0_override is None else max(1.0, log2_ell0_override)
        if mode != "proved":
            log2_ell0 = float(log2_ell0)
            if log2_inv_covol_override is not None:
                log2_inv_covol_override = float(log2_inv_covol_override)
        r_glued = n + 1
        tau_I = 0.30
        c0_I = certified_dual_norm_c0_iv(n, tau_a=tau_I)
        r1_out_2b_I = c0_I["R1_on_2b"]
        r1_out_b_I = c0_I["R1_on_b"]
        c0_II = certified_dual_norm_c0_iv(n, tau_a=1.0 / 64.0)
        r1_target_2b = c0_II["R1_on_2b"]

        if phase1_only:
            polishing_II = 0
        elif iv.mpf(r1_out_2b_I).b <= (iv.sqrt(iv.mpf("2.01")) * iv.mpf(r1_target_2b)).a:
            polishing_II = 1
        else:
            polishing_II = 3

        log2_v_a0_iv = _iv_log2_ub(iv.mpf(40) * (iv.mpf(n) ** 5) * (iv.mpf(beta_in_bits + 32) ** 2))
        cl_dec, cl_f = _iv_ceil_dec_and_float(log2_v_a0_iv, 2)

        if mode == "proved":
            log2_det_G = _mul(2, log2_inv_covol_override) if log2_inv_covol_override is not None else beta_in_bits
            best_I: Optional[Tuple[mp.mpf, mp.mpf, mp.mpf, int]] = None
            for ratio_I in (2.08, 2.16, 2.28, 2.40):
                r1_sq_I = iv.mpf(str(ratio_I)) * iv.mpf(r1_out_2b_I)**2
                work_sq_I = r1_sq_I / 2
                step_bits_iv = iv.mpf("0.5") * (iv.log(iv.mpf(str(ratio_I)) / iv.mpf(2)) / iv.log(iv.mpf(2)))
                gap_bits_iv = max(mp.mpf(0), _iv_hi(iv.mpf(log2_ell0) - iv.log(iv.mpf(max(1.0, r1_out_b_I))) / iv.log(iv.mpf(2))))
                rounds_I = max(1, _ceil_mpf_int(_iv_hi(iv.mpf(gap_bits_iv) / step_bits_iv))) + 1
                tot_rnds = rounds_I + polishing_II

                gap = 2 * iv.mpf(log2_ell0) - iv.log(r1_sq_I) / iv.log(iv.mpf(2))
                log2_4a1_I = _add(3, max(0, _iv_hi(gap)))
                beta_in_I = int(beta_in_bits) + n * _ceil_mpf_int(log2_4a1_I) + 16
                log2_inv_covol_I = _mul(0.5, _add(log2_det_G, _mul(n, _add(log2_4a1_I, 1))))

                delta_4b = iv.sqrt(iv.mpf("0.998")) - iv.sqrt(iv.mpf(2)) * (1 - iv.mpf(str(tau_I)))
                q_I = max(16, 4 * _ceil_mpf_int(_iv_hi(iv.sqrt(n * work_sq_I) / (2 * delta_4b))))
                l_ylc = _ylc_degree_certified(q_I, 1e-3)
                core_I = eval_collimation_core_iv(
                    "proved", r_glued, 1,
                    log2_R_val=_iv_log2_ub(iv.mpf(max(500, _iv_hi(work_sq_I)))),
                    log2_R1_sq=_iv_log2_ub(iv.mpf(max(1, _iv_hi(work_sq_I)))),
                    allow_4b_imin2=True, beta_in_bits=beta_in_I,
                    use_rns_mw01=use_rns_mw01_eff, log2_inv_covol_override=log2_inv_covol_I,
                )
                ln_tot_n = iv.log(iv.mpf(8 * n * tot_rnds))
                ln_tot_1 = iv.log(iv.mpf(8 * tot_rnds))
                samp_full = n * _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_n))
                samp_1 = _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_1))
                tot_s_I = (rounds_I - 1) * samp_full + (samp_1 if (phase1_only and single_vector_final_round) else samp_full)
                log2_m_I = _iv_log2_ub((iv.mpf(4) / iv.mpf(3)) * iv.mpf(max(1, tot_s_I)) * iv.mpf(2 * l_ylc))
                cand_g = _add(log2_m_I, _read_upper(str(core_I["log2_G_total_dec"])))
                cand_sb = _add(log2_m_I, _read_upper(str(core_I["log2_G_total_schoolbook_dec"])))
                cand_c = _add(log2_m_I, _read_upper(str(core_I["log2_N_copy_dec"])))
                if best_I is None or cand_g < best_I[0]:
                    best_I = (cand_g, cand_sb, cand_c, tot_rnds)

            _require(best_I is not None, "Phase-I optimization failed")
            g_I, sb_I, c_I, tot_rnds_f = best_I  # type: ignore[misc]
            if phase1_only:
                c_dec, c_f = _iv_ceil_dec_and_float(c_I, 2)
                g_dec, g_f = _iv_ceil_dec_and_float(g_I, 2)
                sb_dec, sb_f = _iv_ceil_dec_and_float(sb_I, 2)
                return {
                    "log2_N_copy": c_f,
                    "log2_N_copy_dec": c_dec,
                    "log2_G_total": g_f,
                    "log2_G_total_dec": g_dec,
                    "log2_G_total_schoolbook": sb_f,
                    "log2_G_total_schoolbook_dec": sb_dec,
                    "classical_ops_log2_ub": cl_f,
                    "classical_ops_log2_ub_dec": cl_dec,
                }

            target = iv.mpf(r1_target_2b)
            if polishing_II == 1:
                r1_in_II = iv.mpf(max(r1_out_2b_I, _iv_hi(target * iv.mpf("1.001"))))
            else:
                r1_in_II = iv.sqrt(iv.mpf("2.01")) * target
            q_II = max(16, 2 * _ceil_mpf_int(_iv_hi(iv.sqrt(iv.mpf(n)) * r1_in_II * 64)))
            reps_II = _ceil_mpf_int(_mul(0.5, _iv_log2_int_ub(q_II * 10**6)))
            beta_in_II = int(beta_in_bits) + n + 16
            log2_inv_covol_II = _mul(0.5, _add(log2_det_G, 2 * n))
            core_II = eval_collimation_core_iv(
                "proved", r_glued, 1,
                log2_R_val=_iv_log2_ub(iv.mpf(max(64, _iv_hi(r1_in_II**2)))),
                log2_R1_sq=_iv_log2_ub(iv.mpf(max(1, _iv_hi(r1_in_II**2)))),
                allow_4b_imin2=False, beta_in_bits=beta_in_II,
                use_rns_mw01=use_rns_mw01_eff, log2_inv_covol_override=log2_inv_covol_II,
            )
            ln_tot_n_II = iv.log(iv.mpf(8 * n * tot_rnds_f))
            ln_tot_1_II = iv.log(iv.mpf(8 * tot_rnds_f))
            samp_full_II = n * _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_n_II))
            samp_1_II = _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_1_II))
            s_II = (polishing_II - 1) * samp_full_II + (samp_1_II if single_vector_final_round else samp_full_II)
            log2_m_II = _iv_log2_ub((iv.mpf(4) / iv.mpf(3)) * iv.mpf(s_II * 2 * reps_II * q_II))
            tot_c_iv = _iv_log2_sum_ub([c_I, _add(log2_m_II, _read_upper(str(core_II["log2_N_copy_dec"])))])
            tot_g_iv = _iv_log2_sum_ub([g_I, _add(log2_m_II, _read_upper(str(core_II["log2_G_total_dec"])))])
            tot_sb_iv = _iv_log2_sum_ub([sb_I, _add(log2_m_II, _read_upper(str(core_II["log2_G_total_schoolbook_dec"])))])
            c_dec, c_f = _iv_ceil_dec_and_float(tot_c_iv, 2)
            g_dec, g_f = _iv_ceil_dec_and_float(tot_g_iv, 2)
            sb_dec, sb_f = _iv_ceil_dec_and_float(tot_sb_iv, 2)
            return {
                "log2_N_copy": c_f,
                "log2_N_copy_dec": c_dec,
                "log2_G_total": g_f,
                "log2_G_total_dec": g_dec,
                "log2_G_total_schoolbook": sb_f,
                "log2_G_total_schoolbook_dec": sb_dec,
                "classical_ops_log2_ub": cl_f,
                "classical_ops_log2_ub_dec": cl_dec,
            }

        ratio_h = 2.20
        r1_work_h = math.sqrt(ratio_h / 2.0) * r1_out_2b_I
        rounds_h = max(1, math.ceil(max(0.0, log2_ell0 - math.log2(max(1.0, r1_out_b_I))) / (0.5 * math.log2(ratio_h / 2.0)))) + 1
        tot_rnds_h = rounds_h + polishing_II
        q_bern_I = max(16.0, 4.0 * math.ceil(1.6 * r1_work_h * math.sqrt(math.log(float(n) + 16.0))))
        l_ylc_h = float(2 * math.ceil(0.5 * math.sqrt(q_bern_I / 0.75) * math.log(2.0 / 1e-3)) + 1)
        core_I_h = eval_collimation_core_iv(
            "conditioned_babai", r_glued, 1,
            log2_R_val=math.log2(max(1.0, r1_work_h * r1_work_h)),
            log2_R1_sq=math.log2(max(1.0, r1_work_h * r1_work_h)),
            allow_4b_imin2=True, beta_in_bits=beta_in_bits,
            use_rns_mw01=use_rns_mw01_eff, log2_inv_covol_override=log2_inv_covol_override,
        )
        ln_h_n = math.log(8.0) + _log2_int_float(n * tot_rnds_h) * math.log(2.0)
        ln_h_1 = math.log(8.0) + _log2_int_float(tot_rnds_h) * math.log(2.0)
        samp_h = n * math.ceil(3.0 * ln_h_n)
        samp_h1 = math.ceil(3.0 * ln_h_1)
        tot_s_h = (rounds_h - 1) * samp_h + (samp_h1 if (phase1_only and single_vector_final_round) else samp_h)
        log2_m_h = math.log2(8.0 / 3.0) + _log2_int_float(max(1, tot_s_h)) + math.log2(l_ylc_h)
        if phase1_only:
            g_val_h = _fmt_est_float(log2_m_h + float(core_I_h["log2_G_total"]), 2)
            return {
                "log2_N_copy": _fmt_est_float(log2_m_h + float(core_I_h["log2_N_copy"]), 2),
                "log2_G_total": g_val_h,
                "log2_G_total_schoolbook": g_val_h,
                "classical_ops_log2_ub": cl_f,
                "classical_ops_log2_ub_dec": cl_dec,
            }
        r1_in_II_h = max(r1_out_2b_I, r1_target_2b * 1.001)
        q_bern_II = max(16.0, 2.0 * math.ceil(64.0 * r1_in_II_h * math.sqrt(math.log(float(n) + 16.0))))
        reps_h_II = math.ceil(0.5 * math.log2(q_bern_II / 1e-6))
        core_II_h = eval_collimation_core_iv(
            "conditioned_babai", r_glued, 1,
            log2_R_val=math.log2(max(64.0, r1_in_II_h * r1_in_II_h)),
            log2_R1_sq=math.log2(max(1.0, r1_in_II_h * r1_in_II_h)),
            allow_4b_imin2=False, beta_in_bits=beta_in_bits,
            use_rns_mw01=use_rns_mw01_eff, log2_inv_covol_override=log2_inv_covol_override,
        )
        s_II_h = (polishing_II - 1) * samp_h + (samp_h1 if single_vector_final_round else samp_h)
        log2_mII_h = math.log2(8.0 / 3.0) + _log2_int_float(max(1, s_II_h)) + math.log2(q_bern_II * float(reps_h_II))
        g_tot_h = _fmt_est_float(_log2_sum_float([log2_m_h + float(core_I_h["log2_G_total"]), log2_mII_h + float(core_II_h["log2_G_total"])]), 2)
        return {
            "log2_N_copy": _fmt_est_float(_log2_sum_float([log2_m_h + float(core_I_h["log2_N_copy"]), log2_mII_h + float(core_II_h["log2_N_copy"])]), 2),
            "log2_G_total": g_tot_h,
            "log2_G_total_schoolbook": g_tot_h,
            "classical_ops_log2_ub": cl_f,
            "classical_ops_log2_ub_dec": cl_dec,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def verify_mod2_sublattice_obstruction_f2() -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for k in (2, 3, 4):
        max_dim_rk1 = 0
        total_checked = 0
        vecs = [v for v in range(1, 1 << k)]
        seen_subspaces = {frozenset([0])}
        for d in range(1, k + 1):
            next_subs = set()
            for sub in seen_subspaces:
                if len(sub) != (1 << (d - 1)):
                    continue
                for v in vecs:
                    if v not in sub:
                        spanned = frozenset(sub | {s ^ v for s in sub})
                        next_subs.add(spanned)
            seen_subspaces |= next_subs

        for sub in seen_subspaces:
            dim_w = len(sub).bit_length() - 1
            basis: List[int] = []
            sp = {0}
            for x in sorted(sub):
                if x not in sp:
                    basis.append(x)
                    sp |= {s ^ x for s in sp}
            rows_g = [
                sum((((bi & bj).bit_count() & 1) << j) for j, bj in enumerate(basis))
                for bi in basis
            ]
            rk = 0
            rg = list(rows_g)
            for bit in range(dim_w):
                piv = -1
                for i in range(rk, dim_w):
                    if (rg[i] >> bit) & 1:
                        piv = i
                        break
                if piv < 0:
                    continue
                rg[rk], rg[piv] = rg[piv], rg[rk]
                for i in range(dim_w):
                    if i != rk and ((rg[i] >> bit) & 1):
                        rg[i] ^= rg[rk]
                rk += 1
            total_checked += 1
            if rk <= 1 and dim_w > max_dim_rk1:
                max_dim_rk1 = dim_w

        theo_cap = (k + 1) // 2
        _require(max_dim_rk1 == theo_cap, f"F_2^k rank<=1 max dim {max_dim_rk1} != {theo_cap} at k={k}")
        out.append({
            "k": k,
            "subspaces_checked": total_checked,
            "max_dim_with_gram_rank_le_1": max_dim_rk1,
            "min_sublattice_index": 1 << (k - max_dim_rk1),
        })
    return out


# =============================================================================
# 4. Achievable-Runtime Benchmarks: `Unit-SVP`, `Dual DGS`, `Z-LIP`, `Ideal-SVP`
# =============================================================================


def benchmark_unit_svp_and_zlip() -> Dict[str, object]:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        unit_rows: List[Dict[str, object]] = []
        for n in (256, 512, 1024, 2048, 4096, 8192, 16384):
            beta_in = 2 * n * n
            c0 = certified_dual_norm_c0_iv(n, tau_a=1.0 / 64.0)
            r1_b = c0["R1_on_b"]
            log2_R = _iv_log2_ub(iv.mpf(max(1.0, r1_b))**2)

            a0_prv = eval_a0_short_dual(n, beta_in_bits=beta_in, mode="proved", use_rns_mw01=True)
            a0_prv_sb = eval_a0_short_dual(n, beta_in_bits=beta_in, mode="proved", use_rns_mw01=False)
            a0_ht = eval_a0_short_dual(n, beta_in_bits=beta_in, mode="conditioned_babai", use_rns_mw01=True)

            on_prv_k1 = eval_collimation_core_iv(
                "proved", n, 1, log2_R_val=log2_R, log2_R1_sq=log2_R, allow_4b_imin2=False, beta_in_bits=beta_in, use_rns_mw01=True
            )
            on_prv_sb_k1 = eval_collimation_core_iv(
                "proved", n, 1, log2_R_val=log2_R, log2_R1_sq=log2_R, allow_4b_imin2=False, beta_in_bits=beta_in, use_rns_mw01=False
            )
            on_ht_k1 = eval_collimation_core_iv(
                "conditioned_babai", n, 1, log2_R_val=log2_R, log2_R1_sq=log2_R, allow_4b_imin2=False, beta_in_bits=beta_in, use_rns_mw01=True
            )
            e2e_prv_g = _iv_ceil_float(_iv_log2_sum_ub([str(on_prv_k1["log2_G_total_dec"]), str(a0_prv["log2_G_total_dec"])]), 2)
            e2e_prv_sb_g = _iv_ceil_float(
                _iv_log2_sum_ub([str(on_prv_sb_k1["log2_G_total_dec"]), str(a0_prv_sb["log2_G_total_dec"])]), 2
            )
            e2e_prv_c = _iv_ceil_float(_iv_log2_sum_ub([str(on_prv_k1["log2_N_copy_dec"]), str(a0_prv["log2_N_copy_dec"])]), 2)
            e2e_ht_g = _fmt_est_float(_log2_sum_float([float(on_ht_k1["log2_G_total"]), float(a0_ht["log2_G_total"])]), 2)

            best_bn_hyb_g = e2e_ht_g
            best_bn_beta = 0
            log2_8n = math.log2(8.0 * float(n))
            b_hi = min((n // 2) - 1, int(math.ceil(e2e_ht_g / 0.257)) + 16)
            b_lo = 45 if n <= 8192 else max(45, int(float(n) * 1.4 / 80.0))
            if b_hi >= b_lo:
                stride = max(1, (b_hi - b_lo) // 160)
                coarse_pts = list(range(b_lo, b_hi + 1, stride)) + [b_hi]
                best_c_b = b_lo
                best_c_val = math.inf
                for bv in coarse_pts:
                    log2_r1_bn = (float(n) / (2.0 * float(bv))) * math.log2(float(bv) / (2.0 * math.pi * math.e))
                    if 2.0 * log2_r1_bn > 96.0:
                        continue
                    c_ht = eval_collimation_core_iv(
                        "conditioned_babai", n, 1, log2_R_val=max(0.0, 2.0 * log2_r1_bn), log2_R1_sq=max(0.0, 2.0 * log2_r1_bn),
                        allow_4b_imin2=False, beta_in_bits=beta_in,
                    )
                    tot_g = _log2_sum_float([0.257 * float(bv) + log2_8n, float(c_ht["log2_G_total"])])
                    if tot_g < best_c_val:
                        best_c_val = tot_g
                        best_c_b = bv
                for bv in range(max(b_lo, best_c_b - stride), min(b_hi, best_c_b + stride) + 1):
                    log2_r1_bn = (float(n) / (2.0 * float(bv))) * math.log2(float(bv) / (2.0 * math.pi * math.e))
                    if 2.0 * log2_r1_bn > 96.0:
                        continue
                    c_ht = eval_collimation_core_iv(
                        "conditioned_babai", n, 1, log2_R_val=max(0.0, 2.0 * log2_r1_bn), log2_R1_sq=max(0.0, 2.0 * log2_r1_bn),
                        allow_4b_imin2=False, beta_in_bits=beta_in,
                    )
                    tot_g = _log2_sum_float([0.257 * float(bv) + log2_8n, float(c_ht["log2_G_total"])])
                    if tot_g < best_bn_hyb_g:
                        best_bn_hyb_g = _fmt_est_float(tot_g, 2)
                        best_bn_beta = bv

            unit_rows.append({
                "n": n,
                "c0_on_2b_le": c0["c0_on_2b"],
                "kappa_online_proved": on_prv_k1["kappa"],
                "complete_proved_e2e_gates_le": e2e_prv_g,
                "complete_proved_e2e_schoolbook_gates_le": e2e_prv_sb_g,
                "complete_proved_e2e_copies_le": e2e_prv_c,
                "complete_proved_online_copies_le": _iv_ceil_float(_read_upper(str(on_prv_k1["log2_N_copy_dec"])), 2),
                "classical_ops_log2_ub": a0_prv["classical_ops_log2_ub"],
                "complete_heuristic_pure_q_gates": e2e_ht_g,
                "complete_heuristic_bn24_hybrid_gates": _fmt_est_float(best_bn_hyb_g, 2),
                "bn24_hybrid_beta_star": best_bn_beta,
                "prep_rns_mw01_leaf_bits_saved": on_prv_k1["prep_rns_bits_saved_per_leaf"],
                "bkz_proxy_rank_n_cl21_0257n": _fmt_est_float(0.257 * float(n), 2),
                "bkz_proxy_rank_n_cls_0292n": _fmt_est_float(0.292 * float(n), 2),
                "bn24_half_rank_proxy_cl21_01285n": _fmt_est_float(0.1285 * float(n), 2),
                "bn24_half_rank_tour_proxy_cl21": _fmt_est_float(0.1285 * float(n) + log2_8n, 2),
            })

        # Search `Z-LIP` (`k = n`, odd unimodular `Z^n`, `w = D_mid + 1` in Proved, `8n` tours in Hybrid) at `n = 3000`:
        n_z = 3000
        b_z = 2 * n_z * n_z
        c0_z = certified_dual_norm_c0_iv(n_z, tau_a=1.0 / 64.0)
        log2_Rz = 2.0 * math.log2(c0_z["R1_on_b"])
        a0_z = eval_a0_short_dual(n_z, beta_in_bits=b_z, mode="proved", use_rns_mw01=True)
        a0_z_sb = eval_a0_short_dual(n_z, beta_in_bits=b_z, mode="proved", use_rns_mw01=False)
        on_z_prv = eval_collimation_core_iv(
            "proved", n_z, n_z, log2_R_val=log2_Rz, log2_R1_sq=log2_Rz, allow_4b_imin2=False, beta_in_bits=b_z, use_rns_mw01=True
        )
        on_z_prv_sb = eval_collimation_core_iv(
            "proved", n_z, n_z, log2_R_val=log2_Rz, log2_R1_sq=log2_Rz, allow_4b_imin2=False, beta_in_bits=b_z, use_rns_mw01=False
        )
        e2e_z_prv_g = _iv_ceil_float(_iv_log2_sum_ub([str(on_z_prv["log2_G_total_dec"]), str(a0_z["log2_G_total_dec"])]), 2)
        e2e_z_prv_sb_g = _iv_ceil_float(
            _iv_log2_sum_ub([str(on_z_prv_sb["log2_G_total_dec"]), str(a0_z_sb["log2_G_total_dec"])]), 2
        )
        e2e_z_prv_c = _iv_ceil_float(_iv_log2_sum_ub([str(on_z_prv["log2_N_copy_dec"]), str(a0_z["log2_N_copy_dec"])]), 2)

        log2_8nz = math.log2(8.0 * float(n_z))
        best_z_c = math.inf
        best_z_g = math.inf
        best_z_bc = 0
        best_z_bg = 0
        for bv in range(1150, 1496, 8):
            log2_r1 = (float(n_z) / (2.0 * float(bv))) * math.log2(float(bv) / (2.0 * math.pi * math.e))
            c_ht = eval_collimation_core_iv(
                "conditioned_babai", n_z, n_z, log2_R_val=2.0 * log2_r1, log2_R1_sq=2.0 * log2_r1, allow_4b_imin2=False, beta_in_bits=b_z
            )
            sieve_tour = 0.257 * float(bv) + log2_8nz
            tc = _log2_sum_float([sieve_tour, float(c_ht["log2_N_copy"])])
            tg = _log2_sum_float([sieve_tour, float(c_ht["log2_G_total"])])
            if tc < best_z_c:
                best_z_c, best_z_bc = tc, bv
            if tg < best_z_g:
                best_z_g, best_z_bg = tg, bv
        fine_z = sorted(set(range(max(1150, best_z_bc - 8), min(1499, best_z_bc + 8) + 1)) | set(range(max(1150, best_z_bg - 8), min(1499, best_z_bg + 8) + 1)))
        for bv in fine_z:
            log2_r1 = (float(n_z) / (2.0 * float(bv))) * math.log2(float(bv) / (2.0 * math.pi * math.e))
            c_ht = eval_collimation_core_iv(
                "conditioned_babai", n_z, n_z, log2_R_val=2.0 * log2_r1, log2_R1_sq=2.0 * log2_r1, allow_4b_imin2=False, beta_in_bits=b_z
            )
            sieve_tour = 0.257 * float(bv) + log2_8nz
            tc = _log2_sum_float([sieve_tour, float(c_ht["log2_N_copy"])])
            tg = _log2_sum_float([sieve_tour, float(c_ht["log2_G_total"])])
            if tc < best_z_c:
                best_z_c, best_z_bc = tc, bv
            if tg < best_z_g:
                best_z_g, best_z_bg = tg, bv

        return {
            "unit_svp_almost_even_k1": unit_rows,
            "zlip_n3000": {
                "n": n_z,
                "kappa_online_proved": on_z_prv["kappa"],
                "complete_proved_copies_le": e2e_z_prv_c,
                "complete_proved_gates_le": e2e_z_prv_g,
                "complete_proved_schoolbook_gates_le": e2e_z_prv_sb_g,
                "classical_ops_log2_ub": a0_z["classical_ops_log2_ub"],
                "complete_heuristic_hybrid_copies": _fmt_est_float(best_z_c, 2),
                "complete_heuristic_hybrid_gates": _fmt_est_float(best_z_g, 2),
                "hybrid_beta_star_copies": best_z_bc,
                "hybrid_beta_star_gates": best_z_bg,
                "zlip_sieve_proxy_cl21_01285n": _fmt_est_float(0.1285 * float(n_z), 2),
                "zlip_sieve_tour_proxy_cl21": _fmt_est_float(0.1285 * float(n_z) + log2_8nz, 2),
                "zlip_sieve_proxy_cls_0146n": _fmt_est_float(0.146 * float(n_z), 2),
            },
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def benchmark_dual_dgs() -> List[Dict[str, object]]:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        rows: List[Dict[str, object]] = []
        eps = 0.25
        for n in (256, 512, 1024, 2048, 4096, 8192):
            beta_in = 2 * n * n
            c0 = certified_dual_norm_c0_iv(n, tau_a=1.0 / 64.0)
            r1_2b = c0["R1_on_2b"]
            r1_4b = r1_2b / math.sqrt(2.0)
            q_c = max(16, 4 * _ceil_mpf_int(_iv_hi(iv.sqrt(iv.mpf(n) / 2) * iv.mpf(r1_2b) / (2 * (iv.sqrt(iv.mpf("0.998")) - iv.sqrt(iv.mpf("0.5")))))))
            l_ylc = _ylc_degree_certified(q_c, eps / 16.0)
            core_prv = eval_collimation_core_iv(
                "proved", n + 1, 1,
                log2_R_val=_iv_log2_ub(iv.mpf(max(4.0, _iv_hi(iv.mpf(r1_2b)**2 / 2)))),
                log2_R1_sq=_iv_log2_ub(iv.mpf(max(1.0, _iv_hi(iv.mpf(r1_2b)**2 / 2)))),
                allow_4b_imin2=True, beta_in_bits=beta_in, use_rns_mw01=True,
            )
            core_prv_sb = eval_collimation_core_iv(
                "proved", n + 1, 1,
                log2_R_val=_iv_log2_ub(iv.mpf(max(4.0, _iv_hi(iv.mpf(r1_2b)**2 / 2)))),
                log2_R1_sq=_iv_log2_ub(iv.mpf(max(1.0, _iv_hi(iv.mpf(r1_2b)**2 / 2)))),
                allow_4b_imin2=True, beta_in_bits=beta_in, use_rns_mw01=False,
            )
            a0_prv = eval_a0_short_dual(n, beta_in_bits=beta_in, mode="proved", use_rns_mw01=True)
            a0_prv_sb = eval_a0_short_dual(n, beta_in_bits=beta_in, mode="proved", use_rns_mw01=False)
            log2_call_prv = _iv_log2_ub(iv.mpf(2 * l_ylc))
            on_prv_g_iv = _add(log2_call_prv, _read_upper(str(core_prv["log2_G_total_dec"])))
            on_prv_c_iv = _add(log2_call_prv, _read_upper(str(core_prv["log2_N_copy_dec"])))
            on_prv_g = _iv_ceil_float(on_prv_g_iv, 2)
            on_prv_c = _iv_ceil_float(on_prv_c_iv, 2)
            e2e_prv_g = _iv_ceil_float(_iv_log2_sum_ub([on_prv_g_iv, str(a0_prv["log2_G_total_dec"])]), 2)
            e2e_prv_sb_g = _iv_ceil_float(
                _iv_log2_sum_ub([_add(log2_call_prv, _read_upper(str(core_prv_sb["log2_G_total_dec"]))), str(a0_prv_sb["log2_G_total_dec"])]), 2
            )

            q_tau0 = (2 * n + 1) * max(16, 2 * _ceil_mpf_int(_iv_hi(10 * n * iv.sqrt(iv.mpf(n)) * iv.mpf(r1_2b))))
            t_rep0 = _ceil_mpf_int(_mul(0.5, _iv_log2_ub(iv.mpf(256 * q_tau0) / iv.mpf(eps)**2)))
            core_tau0 = eval_collimation_core_iv(
                "proved", n + 1, 1,
                log2_R_val=_iv_log2_ub(iv.mpf(max(10.0 * float(n), _iv_hi(iv.mpf(r1_2b)**2)))),
                log2_R1_sq=_iv_log2_ub(iv.mpf(max(1.0, _iv_hi(iv.mpf(r1_2b)**2)))),
                allow_4b_imin2=False, beta_in_bits=beta_in,
            )
            on_tau0_g = _iv_ceil_float(
                _add(_iv_log2_ub(iv.mpf(2 * t_rep0 * q_tau0)), _read_upper(str(core_tau0["log2_G_total_dec"]))), 2
            )

            a0_ht = eval_a0_short_dual(n, beta_in_bits=beta_in, mode="conditioned_babai")
            q_hb_pure = max(16.0, 4.0 * math.ceil(1.6 * r1_4b * math.sqrt(math.log(float(n) + 16.0))))
            l_hb_pure = 2 * math.ceil(0.5 * math.sqrt(q_hb_pure / 0.75) * math.log(2.0 / (eps / 16.0))) + 1
            core_ht = eval_collimation_core_iv(
                "conditioned_babai", n + 1, 1,
                log2_R_val=math.log2(max(4.0, r1_4b * r1_4b)),
                log2_R1_sq=math.log2(max(1.0, r1_4b * r1_4b)),
                allow_4b_imin2=True, beta_in_bits=beta_in,
            )
            on_ht_g = _fmt_est_float(math.log2(2.0 * float(l_hb_pure)) + float(core_ht["log2_G_total"]), 2)
            on_ht_c = _fmt_est_float(math.log2(2.0 * float(l_hb_pure)) + float(core_ht["log2_N_copy"]), 2)
            e2e_ht_g = _fmt_est_float(_log2_sum_float([on_ht_g, float(a0_ht["log2_G_total"])]), 2)

            best_hyb_g = e2e_ht_g
            best_b = 0
            log2_8n = math.log2(8.0 * float(n))
            b_hi = min(n - 1, int(math.ceil(e2e_ht_g / 0.257)) + 16)
            stride = max(1, (b_hi - 45) // 160)
            pts = list(range(45, b_hi + 1, stride)) + [b_hi]
            best_cb = 45
            best_cg = math.inf
            for bv in pts:
                log2_r4b_b = float(n - 1) * math.log2(_gsa_rhf(bv)) - 1.0
                if 2.0 * log2_r4b_b > 96.0:
                    continue
                r4b_b = 2.0 ** max(-20.0, log2_r4b_b)
                q_hb = max(16.0, 4.0 * math.ceil(1.6 * r4b_b * math.sqrt(math.log(float(n) + 16.0))))
                l_hb = 2 * math.ceil(0.5 * math.sqrt(q_hb / 0.75) * math.log(2.0 / (eps / 16.0))) + 1
                c_ht = eval_collimation_core_iv(
                    "conditioned_babai", n + 1, 1,
                    log2_R_val=max(2.0, 2.0 * log2_r4b_b),
                    log2_R1_sq=max(0.0, 2.0 * log2_r4b_b),
                    allow_4b_imin2=True, beta_in_bits=beta_in,
                )
                a1_g = math.log2(2.0 * float(l_hb)) + float(c_ht["log2_G_total"])
                tg = _log2_sum_float([0.257 * float(bv) + log2_8n, a1_g])
                if tg < best_cg:
                    best_cg, best_cb = tg, bv
            for bv in range(max(45, best_cb - stride), min(b_hi, best_cb + stride) + 1):
                log2_r4b_b = float(n - 1) * math.log2(_gsa_rhf(bv)) - 1.0
                if 2.0 * log2_r4b_b > 96.0:
                    continue
                r4b_b = 2.0 ** max(-20.0, log2_r4b_b)
                q_hb = max(16.0, 4.0 * math.ceil(1.6 * r4b_b * math.sqrt(math.log(float(n) + 16.0))))
                l_hb = 2 * math.ceil(0.5 * math.sqrt(q_hb / 0.75) * math.log(2.0 / (eps / 16.0))) + 1
                c_ht = eval_collimation_core_iv(
                    "conditioned_babai", n + 1, 1,
                    log2_R_val=max(2.0, 2.0 * log2_r4b_b),
                    log2_R1_sq=max(0.0, 2.0 * log2_r4b_b),
                    allow_4b_imin2=True, beta_in_bits=beta_in,
                )
                a1_g = math.log2(2.0 * float(l_hb)) + float(c_ht["log2_G_total"])
                tot_g = _log2_sum_float([0.257 * float(bv) + log2_8n, a1_g])
                if tot_g < best_hyb_g:
                    best_hyb_g, best_b = _fmt_est_float(tot_g, 2), bv

            rows.append({
                "n": n,
                "tau_half_proved_online_copies_le": on_prv_c,
                "tau_half_proved_online_gates_le": on_prv_g,
                "tau_half_proved_e2e_gates_le": e2e_prv_g,
                "tau_half_proved_e2e_schoolbook_gates_le": e2e_prv_sb_g,
                "cor38_4_tau0_proved_online_gates_le": on_tau0_g,
                "classical_ops_log2_ub": a0_prv["classical_ops_log2_ub"],
                "tau_half_heuristic_online_copies": on_ht_c,
                "tau_half_heuristic_online_gates": on_ht_g,
                "tau_half_heuristic_pure_q_e2e_gates": e2e_ht_g,
                "tau_half_heuristic_hybrid_e2e_gates": best_hyb_g,
                "hybrid_beta_star": best_b,
                "bkz_proxy_rank_n_cl21_0257n": _fmt_est_float(0.257 * float(n), 2),
            })
        return rows
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


# =============================================================================
# 5. Tensor-Free `Ideal-SVP` (`Theorem 26.3 / 38.5`) & Exact `Fraction` Verifier
# =============================================================================

VecQ = Tuple[Fraction, ...]
MatQ = Tuple[Tuple[Fraction, ...], ...]


def _mat_mul_q(A: MatQ, B: MatQ) -> MatQ:
    return tuple(
        tuple(sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0])))
        for i in range(len(A))
    )


def _mat_transpose_q(A: MatQ) -> MatQ:
    return tuple(tuple(A[i][j] for i in range(len(A))) for j in range(len(A[0])))


def _mat_inv_det_q(A: MatQ) -> Tuple[MatQ, Fraction]:
    n = len(A)
    aug = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv < 0:
            return tuple(), Fraction(0)
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
            det = -det
        pv = aug[col][col]
        det *= pv
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    return tuple(tuple(aug[i][n + j] for j in range(n)) for i in range(n)), det


def _hnf_cols_q(gens: Sequence[VecQ]) -> Tuple[VecQ, ...]:
    den_lcm = 1
    for g in gens:
        for v in g:
            den_lcm = math.lcm(den_lcm, v.denominator)
    mat = [[int(v * den_lcm) for v in g] for g in gens]
    n_rows = len(mat[0])
    p_col = 0
    for row in range(n_rows):
        # The least nonzero absolute entry at least halves every two
        # nonterminal passes. If the next minimum t exceeds p/2, reducing
        # the old pivot p modulo t leaves p-t < p/2 on the following pass.
        # Recompute after earlier eliminations, which can enlarge entries.
        bits = max((abs(col[row]).bit_length() for col in mat[p_col:]), default=0)
        for _ in range(2 * bits + 2):
            nz = [c for c in range(p_col, len(mat)) if mat[c][row] != 0]
            if len(nz) <= 1:
                break
            bc = min(nz, key=lambda c: abs(mat[c][row]))
            if bc != p_col:
                mat[p_col], mat[bc] = mat[bc], mat[p_col]
            if mat[p_col][row] < 0:
                mat[p_col] = [-x for x in mat[p_col]]
            pv = mat[p_col][row]
            changed = False
            for c in range(p_col + 1, len(mat)):
                if mat[c][row] != 0:
                    q = mat[c][row] // pv
                    mat[c] = [mat[c][r2] - q * mat[p_col][r2] for r2 in range(n_rows)]
                    changed = True
            if not changed:
                break
        nz_f = [c for c in range(p_col, len(mat)) if mat[c][row] != 0]
        _require(bool(nz_f), f"Rank-deficient ideal generator matrix at row {row}")
        _require(len(nz_f) == 1, f"Unfinished integer reduction at row {row}")
        if nz_f[0] != p_col:
            mat[p_col], mat[nz_f[0]] = mat[nz_f[0]], mat[p_col]
        if mat[p_col][row] < 0:
            mat[p_col] = [-x for x in mat[p_col]]
        pv = mat[p_col][row]
        for c in range(p_col):
            q = mat[c][row] // pv
            mat[c] = [mat[c][r2] - q * mat[p_col][r2] for r2 in range(n_rows)]
        p_col += 1
    return tuple(tuple(Fraction(x, den_lcm) for x in col) for col in mat[:n_rows])


def verify_ideal_svp_riesz_bijection_exact_fraction() -> List[Dict[str, object]]:
    # Consecutive Fibonacci generators need more than 256 reduction steps.
    x, y = 1, 1
    for _ in range(260):
        x, y = y, x + y
    _require(_hnf_cols_q([(x,), (y,)]) == ((1,),), "Incomplete Fibonacci reduction")
    late = [(1, 0), (0, Fraction(-x, 7)), (0, Fraction(y, 7))]
    _require(_hnf_cols_q(late) == ((1, 0), (0, Fraction(1, 7))), "Late rational pivot")
    try:
        _hnf_cols_q([(1, 1), (2, 2)])
    except RuntimeError as exc:
        _require("Rank-deficient" in str(exc), "Unexpected rank check failure")
    else:
        raise RuntimeError("Missing HNF pivot accepted")

    specs: List[Tuple[str, int, int, object, object, Tuple[VecQ, ...], Tuple[MatQ, ...], Tuple[VecQ, ...], Tuple[VecQ, ...]]] = []

    for n_cyc, g2_vec in (
        (4, (Fraction(-4), Fraction(0), Fraction(1), Fraction(0))),
        (8, (Fraction(-3), Fraction(1)) + (Fraction(0),) * 6),
    ):
        def _make_cyc(nc: int):
            def _mul(u: VecQ, v: VecQ) -> VecQ:
                res = [Fraction(0)] * nc
                for i in range(nc):
                    if u[i] != 0:
                        for j in range(nc):
                            if v[j] != 0:
                                if i + j < nc:
                                    res[i + j] += u[i] * v[j]
                                else:
                                    res[i + j - nc] -= u[i] * v[j]
                return tuple(res)
            def _tr(u: VecQ) -> Fraction:
                return Fraction(nc) * u[0]
            return _mul, _tr

        mul_c, tr_c = _make_cyc(n_cyc)
        ok_b = tuple(tuple(Fraction(1 if i == j else 0) for j in range(n_cyc)) for i in range(n_cyc))
        c_rows = [[Fraction(0)] * n_cyc for _ in range(n_cyc)]
        c_rows[0][0] = Fraction(1)
        for j in range(1, n_cyc):
            c_rows[n_cyc - j][j] = Fraction(-1)
        c_mat = tuple(tuple(r) for r in c_rows)
        om = (ok_b[0],)
        g1 = (Fraction(17),) + (Fraction(0),) * (n_cyc - 1)
        specs.append((f"Q(zeta_{2 * n_cyc})", n_cyc, 2, mul_c, tr_c, ok_b, (c_mat,), om, (g1, g2_vec)))

    def _mul_s3(u: VecQ, v: VecQ) -> VecQ:
        res = [Fraction(0)] * 6
        for i1 in range(2):
            for j1 in range(3):
                c1 = u[3 * i1 + j1]
                if c1 == 0:
                    continue
                for i2 in range(2):
                    for j2 in range(3):
                        c2 = v[3 * i2 + j2]
                        if c2 == 0:
                            continue
                        ae = j1 + j2
                        am = Fraction(1)
                        if ae >= 3:
                            ae -= 3
                            am = Fraction(2)
                        we = i1 + i2
                        pr = c1 * c2 * am
                        if we == 0:
                            res[ae] += pr
                        elif we == 1:
                            res[3 + ae] += pr
                        else:
                            res[ae] -= pr
                            res[3 + ae] -= pr
        return tuple(res)

    def _tr_s3(u: VecQ) -> Fraction:
        return Fraction(6) * u[0] - Fraction(3) * u[3]

    std6 = [tuple(Fraction(1 if i == j else 0) for j in range(6)) for i in range(6)]
    eta3 = tuple(Fraction(c, 3) for c in (1, 2, 1, -1, -2, -1))
    ok_s3 = (std6[0], std6[1], std6[2], std6[3], std6[4], eta3)
    w_im = (Fraction(-1), Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0))
    a_ims = (
        std6[1],
        std6[4],
        (Fraction(0), Fraction(-1), Fraction(0), Fraction(0), Fraction(-1), Fraction(0)),
    )
    c_mats_s3: List[MatQ] = []
    for a_im in a_ims:
        a2_im = _mul_s3(a_im, a_im)
        cols = (std6[0], a_im, a2_im, w_im, _mul_s3(w_im, a_im), _mul_s3(w_im, a2_im))
        c_mats_s3.append(_mat_transpose_q(cols))
    betas = (a_ims[0], a_ims[2], a_ims[1])
    om_s3 = tuple(
        tuple(
            Fraction(1, 3) * std6[0][i] + Fraction(53, 200) * bg[i] + Fraction(21, 100) * _mul_s3(bg, bg)[i]
            for i in range(6)
        )
        for bg in betas
    )
    gs3 = (
        (Fraction(5), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(-3), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    )
    specs.append(("Q(zeta_3, 2^{1/3})", 6, 2, _mul_s3, _tr_s3, ok_s3, tuple(c_mats_s3), om_s3, gs3))

    results: List[Dict[str, object]] = []
    for name, n, d_c, mul_f, tr_f, ok_b, c_mats, om_q, gens_I in specs:
        k = len(c_mats)
        m = n // d_c
        ok_cols = _mat_transpose_q(ok_b)
        ok_inv, _ = _mat_inv_det_q(ok_cols)
        g_tr = tuple(tuple(tr_f(mul_f(ok_b[i], ok_b[j])) for j in range(n)) for i in range(n))
        _, disc_ok = _mat_inv_det_q(g_tr)

        def _conj(ci: int, u: VecQ) -> VecQ:
            M = c_mats[ci]
            return tuple(sum(M[i][j] * u[j] for j in range(n)) for i in range(n))

        I_b = _hnf_cols_q([mul_f(g, ob) for g in gens_I for ob in ok_b])
        _, nm_I_signed = _mat_inv_det_q(_mat_mul_q(ok_inv, _mat_transpose_q(I_b)))
        nm_I = abs(nm_I_signed)

        std_n = [tuple(Fraction(1 if i == j else 0) for j in range(n)) for i in range(n)]
        M_pair = tuple(tuple(tr_f(mul_f(I_b[s], std_n[t])) for t in range(n)) for s in range(n))
        M_pair_inv, _ = _mat_inv_det_q(M_pair)
        m_b = _hnf_cols_q([tuple(M_pair_inv[t][s] for t in range(n)) for s in range(n)])
        _, nm_m_s = _mat_inv_det_q(_mat_mul_q(ok_inv, _mat_transpose_q(m_b)))
        _require(abs(nm_m_s) == Fraction(1, abs(disc_ok)) / nm_I, f"{name}: Lemma 29.2 norm check failed")

        lam_c_list: List[Tuple[VecQ, ...]] = []
        lam_dual_list: List[Tuple[VecQ, ...]] = []
        for ci in range(k):
            vc = _hnf_cols_q([mul_f(u, _conj(ci, v)) for u in m_b for v in m_b])
            vc_cols = _mat_transpose_q(vc)
            C_m = c_mats[ci]
            diff_q = tuple(
                tuple(
                    sum((C_m[i][t] - (Fraction(1) if i == t else Fraction(0))) * vc_cols[t][j] for t in range(n))
                    for j in range(n)
                )
                for i in range(n)
            )
            dl = 1
            for r in diff_q:
                for v in r:
                    dl = math.lcm(dl, v.denominator)
            aug_c = [[int(diff_q[i][j] * dl) for i in range(n)] + [1 if i == j else 0 for i in range(n)] for j in range(n)]
            pc = 0
            for row in range(n):
                for _ in range(256):
                    nz = [c for c in range(pc, n) if aug_c[c][row] != 0]
                    if len(nz) <= 1:
                        break
                    bc = min(nz, key=lambda c: abs(aug_c[c][row]))
                    if bc != pc:
                        aug_c[pc], aug_c[bc] = aug_c[bc], aug_c[pc]
                    if aug_c[pc][row] < 0:
                        aug_c[pc] = [-x for x in aug_c[pc]]
                    pv = aug_c[pc][row]
                    ch = False
                    for c in range(pc + 1, n):
                        if aug_c[c][row] != 0:
                            q = aug_c[c][row] // pv
                            aug_c[c] = [aug_c[c][r2] - q * aug_c[pc][r2] for r2 in range(2 * n)]
                            ch = True
                    if not ch:
                        break
                nz_f = [c for c in range(pc, n) if aug_c[c][row] != 0]
                if nz_f:
                    if nz_f[0] != pc:
                        aug_c[pc], aug_c[nz_f[0]] = aug_c[nz_f[0]], aug_c[pc]
                    pc += 1
            ker_z = [aug_c[c][n:] for c in range(pc, n)]
            _require(len(ker_z) == m, f"{name}: kernel rank {len(ker_z)} != {m}")
            lam_c = tuple(
                tuple(sum(vc_cols[i][j] * Fraction(zv[j]) for j in range(n)) for i in range(n))
                for zv in ker_z
            )
            G_trc = tuple(
                tuple(Fraction(1, d_c) * tr_f(mul_f(lam_c[i], lam_c[j])) for j in range(m))
                for i in range(m)
            )
            G_trc_inv, _ = _mat_inv_det_q(G_trc)
            d_b = tuple(
                tuple(sum(G_trc_inv[i][j] * lam_c[i][t] for i in range(m)) for t in range(n))
                for j in range(m)
            )
            lam_c_list.append(lam_c)
            lam_dual_list.append(d_b)

        def _b_form(th_seq: Sequence[VecQ], x: VecQ, y: VecQ) -> Fraction:
            return sum((tr_f(mul_f(th_seq[ci], mul_f(x, _conj(ci, y)))) for ci in range(k)), Fraction(0))

        G_om = tuple(tuple(_b_form(om_q, m_b[i], m_b[j]) for j in range(n)) for i in range(n))
        chosen_T = Fraction(0)
        theta_use: List[VecQ] = []
        for exp_t in range(4, 24):
            Tc = Fraction(1 << exp_t, 1)
            ths: List[VecQ] = []
            for ci in range(k):
                acc_th = [Fraction(0)] * n
                for j in range(m):
                    aj = Fraction(1, d_c) * tr_f(mul_f(tuple(Tc * v for v in om_q[ci]), lam_c_list[ci][j]))
                    qi = (2 * aj.numerator + aj.denominator) // (2 * aj.denominator)
                    for t in range(n):
                        acc_th[t] += Fraction(qi) * lam_dual_list[ci][j][t]
                ths.append(tuple(acc_th))
            G_bt = tuple(tuple(_b_form(ths, m_b[i], m_b[j]) for j in range(n)) for i in range(n))
            ok_psd = True
            for km in range(1, n + 1):
                lo_m = tuple(tuple(G_bt[i][j] - Fraction(2, 3) * Tc * G_om[i][j] for j in range(km)) for i in range(km))
                hi_m = tuple(tuple(Fraction(4, 3) * Tc * G_om[i][j] - G_bt[i][j] for j in range(km)) for i in range(km))
                _, dlo = _mat_inv_det_q(lo_m)
                _, dhi = _mat_inv_det_q(hi_m)
                if dlo <= 0 or dhi <= 0:
                    ok_psd = False
                    break
            if ok_psd:
                chosen_T = Tc
                theta_use = ths
                break
        _require(chosen_T > 0, f"{name}: failed to find valid dyadic T")

        G_bt = tuple(tuple(_b_form(theta_use, m_b[i], m_b[j]) for j in range(n)) for i in range(n))
        for i in range(n):
            for j in range(n):
                _require(G_bt[i][j].denominator == 1, f"{name}: G_btheta[{i},{j}] not integral")
        G_bt_inv, det_gbt = _mat_inv_det_q(G_bt)
        y_list: List[VecQ] = []
        for j in range(n):
            chi_j = tuple(sum(G_bt_inv[i][j] * m_b[i][t] for i in range(n)) for t in range(n))
            yj = [Fraction(0)] * n
            for ci in range(k):
                term = mul_f(theta_use[ci], _conj(ci, chi_j))
                for t in range(n):
                    yj[t] += term[t]
            y_list.append(tuple(yj))
        I_inv, _ = _mat_inv_det_q(_mat_transpose_q(I_b))
        coords_I = _mat_mul_q(I_inv, _mat_transpose_q(tuple(y_list)))
        for i in range(n):
            for j in range(n):
                _require(coords_I[i][j].denominator == 1, f"{name}: Psi_theta(chi) not in I")
        _, det_psi = _mat_inv_det_q(coords_I)
        _require(abs(det_psi) == 1, f"{name}: |det(Psi_theta)| != 1")

        results.append({
            "field": name,
            "n": n,
            "k": k,
            "d_c": d_c,
            "disc_O_K": int(disc_ok),
            "Nm_I": int(nm_I),
            "T_dyadic": int(chosen_T),
            "det_G_btheta": int(det_gbt),
            "abs_det_Psi_theta_in_I": int(abs(det_psi)),
        })
    return results


def benchmark_ideal_svp_tensor_free() -> Dict[str, object]:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        rows: List[Dict[str, float]] = []
        log2_d60 = math.log2(_gsa_rhf(60))
        row_cache: Dict[Tuple[str, int], Dict[str, float]] = {}
        ln2 = iv.log(iv.mpf(2))
        slope_lll_dual_iv = iv.log(iv.mpf(3)) / ln2 - iv.mpf("0.5")

        def _eval_row(field_type: str, n: int) -> Dict[str, float]:
            key = (field_type, n)
            if key in row_cache:
                return row_cache[key]
            m = n // 2
            rd_eff = float(n) if field_type == "cyclotomic_power_of_two" else 2.0
            rd_iv = iv.mpf(rd_eff)
            z_iv = iv.mpf(1) + iv.log(iv.mpf(2 * n)) / ln2
            rat_l302 = iv.mpf(8193) / iv.mpf(8191)
            c_raw = (iv.mpf(1) + iv.sqrt(iv.mpf(2) * iv.log(iv.mpf(16 * m) * rat_l302))) / iv.sqrt(iv.mpf(2) * iv.pi)
            c2_iv = c_raw / iv.sqrt(z_iv)
            sigma_n = ((iv.sqrt(iv.mpf(2 * n)) + iv.sqrt(iv.mpf(16) * iv.log(iv.mpf(128)))) ** 2) / (iv.mpf(2) * iv.pi)
            b_tight = iv.mpf(48) * (c_raw ** 2) * sigma_n

            j1_prv = max(2, _ceil_mpf_int(_iv_log2_ub(iv.mpf(m) + iv.mpf(2) * (iv.log(iv.mpf(m)) / ln2))))
            j1_b60 = max(1, math.ceil(math.log2(max(2.0, 2.0 * float(m - 1) * log2_d60 + 2.0 * math.log2(float(m))))))
            g_exp = iv.mpf(2) ** (-j1_prv)
            log2_ratio = iv.mpf(m - 1) + iv.mpf(2) * (iv.log(iv.mpf(m)) / ln2) - (iv.log(b_tight) / ln2)
            t_mult = b_tight * (iv.mpf(2) ** (g_exp * log2_ratio))

            log2_12_n_ak_rd2 = max(2, _ceil_mpf_int(_iv_log2_ub(iv.mpf(12 * n) * b_tight * (rd_iv ** 2))))
            beta_lll_outer = n * (n - 1) + n * log2_12_n_ak_rd2
            log2_inv_covol_outer = _iv_hi(iv.mpf("0.5") * iv.mpf(n) * (iv.log(iv.mpf(12) * b_tight * rd_iv) / ln2))
            beta_lll_inner = m * (m - 1) + m * log2_12_n_ak_rd2

            log2_lll_m = _iv_hi(iv.mpf(m - 1) * slope_lll_dual_iv + iv.log(iv.mpf(m)) / ln2)
            log2_lll_n = _iv_hi(iv.mpf(n - 1) * slope_lll_dual_iv + iv.log(iv.mpf(n)) / ln2)
            log2_b60_m = max(1.0, float(m - 1) * log2_d60)
            log2_b60_n = max(1.0, float(n - 1) * log2_d60)

            in_a0_p = eval_a0_short_dual(m, beta_in_bits=beta_lll_inner, mode="proved", log2_ell0_override=log2_lll_m)
            c0_m = certified_dual_norm_c0_iv(m, tau_a=1.0 / 64.0)
            r4b_m = c0_m["R1_on_2b"] / math.sqrt(2.0)
            q_m = max(16, 4 * math.ceil((math.sqrt(float(m)) * r4b_m) / (2.0 * (math.sqrt(0.998) - math.sqrt(0.5)))))
            l_ylc_m = _ylc_degree_certified(q_m, 0.0625 / 16.0)
            core_dgs_p = eval_collimation_core_iv(
                "proved", m + 1, 1, log2_R_val=math.log2(max(4.0, r4b_m * r4b_m)), log2_R1_sq=math.log2(max(1.0, r4b_m * r4b_m)),
                allow_4b_imin2=True, beta_in_bits=beta_lll_inner,
            )
            log2_call_m_p = _iv_log2_ub(iv.mpf(2 * l_ylc_m))
            on_dgs_p_g_iv = _add(log2_call_m_p, _read_upper(str(core_dgs_p["log2_G_total_dec"])))
            on_dgs_p_c_iv = _add(log2_call_m_p, _read_upper(str(core_dgs_p["log2_N_copy_dec"])))
            log2_node_mult_p = _iv_log2_ub(iv.mpf(2 * j1_prv))
            log2_inner_g_p = _add(_iv_log2_sum_ub([str(in_a0_p["log2_G_total_dec"]), on_dgs_p_g_iv]), log2_node_mult_p)
            log2_inner_c_p = _add(_iv_log2_sum_ub([str(in_a0_p["log2_N_copy_dec"]), on_dgs_p_c_iv]), log2_node_mult_p)

            in_a0_h = eval_a0_short_dual(m, beta_in_bits=beta_lll_inner, mode="conditioned_babai", log2_ell0_override=log2_b60_m)
            q_hb_m = max(16.0, 4.0 * math.ceil(1.6 * r4b_m * math.sqrt(math.log(float(m) + 16.0))))
            l_hb_m = 2 * math.ceil(0.5 * math.sqrt(q_hb_m / 0.75) * math.log(2.0 / (0.0625 / 16.0))) + 1
            core_dgs_h = eval_collimation_core_iv(
                "conditioned_babai", m + 1, 1, log2_R_val=math.log2(max(4.0, r4b_m * r4b_m)), log2_R1_sq=math.log2(max(1.0, r4b_m * r4b_m)),
                allow_4b_imin2=True, beta_in_bits=beta_lll_inner,
            )
            on_dgs_h_g = _fmt_est_float(math.log2(2.0 * float(l_hb_m)) + float(core_dgs_h["log2_G_total"]), 2)
            on_dgs_h_c = _fmt_est_float(math.log2(2.0 * float(l_hb_m)) + float(core_dgs_h["log2_N_copy"]), 2)
            log2_inner_g_h = _log2_sum_float([float(in_a0_h["log2_G_total"]), on_dgs_h_g]) + math.log2(float(j1_b60))
            log2_inner_c_h = _log2_sum_float([float(in_a0_h["log2_N_copy"]), on_dgs_h_c]) + math.log2(float(j1_b60))

            out_a0_p = eval_a0_short_dual(
                n, beta_in_bits=beta_lll_outer, mode="proved", log2_ell0_override=log2_lll_n,
                phase1_only=True, single_vector_final_round=True, log2_inv_covol_override=log2_inv_covol_outer,
            )
            out_a0_p_raw = eval_a0_short_dual(
                n, beta_in_bits=8 * (n ** 3), mode="proved", use_rns_mw01=False, log2_ell0_override=4 * n**3,
                phase1_only=True, single_vector_final_round=True,
            )
            out_a0_h = eval_a0_short_dual(
                n, beta_in_bits=beta_lll_outer, mode="conditioned_babai", log2_ell0_override=log2_b60_n,
                phase1_only=True, single_vector_final_round=True, log2_inv_covol_override=log2_inv_covol_outer,
            )
            tot_g_p = _iv_ceil_float(_iv_log2_sum_ub([log2_inner_g_p, str(out_a0_p["log2_G_total_dec"])]), 2)
            tot_c_p = _iv_ceil_float(_iv_log2_sum_ub([log2_inner_c_p, str(out_a0_p["log2_N_copy_dec"])]), 2)
            tot_g_p_raw = _iv_ceil_float(_iv_log2_sum_ub([log2_inner_g_p, str(out_a0_p_raw["log2_G_total_schoolbook_dec"])]), 2)
            tot_g_h = _fmt_est_float(_log2_sum_float([log2_inner_g_h, float(out_a0_h["log2_G_total"])]), 2)
            tot_c_h = _fmt_est_float(_log2_sum_float([log2_inner_c_h, float(out_a0_h["log2_N_copy"])]), 2)

            cl_tot_f = _iv_ceil_float(
                _iv_log2_sum_ub([
                    _add(_read_upper(str(in_a0_p["classical_ops_log2_ub_dec"])), log2_node_mult_p),
                    _read_upper(str(out_a0_p["classical_ops_log2_ub_dec"])),
                ]),
                2,
            )

            c0_I = certified_dual_norm_c0_iv(n, tau_a=0.30)
            pref_prv = _iv_hi(iv.sqrt((iv.mpf(4) / iv.mpf(3)) * t_mult) * iv.mpf(str(c0_I["R1_on_b"])) * iv.sqrt(rd_iv))
            log2_herm_prv = _iv_ceil_float(_iv_log2_ub(iv.mpf(pref_prv)), 2)

            c_dev_h = (1.0 + 2.0 * math.log(2.0 * float(m))) / (2.0 * math.pi)
            b_heur = 12.0 * c_dev_h * (float(n) / math.pi)
            r1_h = math.sqrt(2.0) * float(n) / (2.0 * math.pi)
            log2_herm_h = _fmt_est_float(math.log2(math.sqrt(b_heur) * r1_h * math.sqrt(rd_eff)), 2)
            log2_herm_rd2_h = _fmt_est_float(math.log2(math.sqrt(b_heur) * r1_h * math.sqrt(2.0)), 2)

            def _beq(log2_hm: float) -> Tuple[int, float]:
                tgt = log2_hm / float(n - 1)
                beq = 2 if tgt >= math.log2(1.0219) else (n - 1)
                if beq > 2:
                    for bc in range(20, n):
                        if math.log2(_gsa_rhf(bc)) <= tgt:
                            beq = bc
                            break
                ns_ops = math.log2((float(n) ** 3) * (float(n) + 64.0))
                if beq < 36:
                    return beq, _fmt_est_float(ns_ops, 2)
                return beq, _fmt_est_float(_log2_sum_float([0.257 * float(beq) + math.log2(8.0 * float(n)), ns_ops]), 2)

            beq_p, bkz_g_p = _beq(log2_herm_prv)
            beq_h, bkz_g_h = _beq(log2_herm_h)
            beq_rd2, bkz_g_rd2 = _beq(log2_herm_rd2_h)

            res = {
                "n": float(n),
                "m_inner": float(m),
                "C2_k1_ub": _iv_ceil_float(_iv_hi(c2_iv), 4),
                "j1_proved": float(j1_prv),
                "j1_bkz60": float(j1_b60),
                "beta_lll_outer_bits": float(beta_lll_outer),
                "complete_proved_copies_le": tot_c_p,
                "complete_proved_gates_le": tot_g_p,
                "complete_proved_raw8n3_schoolbook_gates_le": tot_g_p_raw,
                "classical_ops_log2_ub": cl_tot_f,
                "complete_heuristic_pure_q_copies": tot_c_h,
                "complete_heuristic_pure_q_gates": tot_g_h,
                "log2_gamma_herm_cyc_proved_le": log2_herm_prv,
                "log2_gamma_herm_cyc_heur": log2_herm_h,
                "beta_eq_cyc_proved": float(beq_p),
                "bkz_eq_cyc_proved_cl21_gates": bkz_g_p,
                "beta_eq_cyc_heur": float(beq_h),
                "bkz_eq_cyc_heur_cl21_gates": bkz_g_h,
                "beta_eq_rd2_heur": float(beq_rd2),
                "bkz_eq_rd2_heur_cl21_gates": bkz_g_rd2,
            }
            row_cache[key] = res
            return res

        for n in (256, 512, 1024, 2048, 4096, 8192, 16384):
            rows.append(_eval_row("cyclotomic_power_of_two", n))

        grid = [1024 * t for t in range(8, 26)]

        def _find_crossover(field_type: str, use_proved: bool) -> Dict[str, float]:
            def _diff_at(ng: int) -> Tuple[float, Dict[str, float]]:
                rw = _eval_row(field_type, ng)
                if use_proved:
                    return rw["bkz_eq_cyc_proved_cl21_gates"] - rw["complete_proved_gates_le"], rw
                b_g = rw["bkz_eq_cyc_heur_cl21_gates"] if field_type == "cyclotomic_power_of_two" else rw["bkz_eq_rd2_heur_cl21_gates"]
                return b_g - rw["complete_heuristic_pure_q_gates"], rw

            lo_i = 0
            hi_i = len(grid) - 1
            d_lo, _ = _diff_at(grid[lo_i])
            d_hi, _ = _diff_at(grid[hi_i])
            _require(d_lo < 0.0 <= d_hi, f"Crossover ({field_type}, proved={use_proved}) not bracketed on {grid[0]}..{grid[-1]}")
            for _ in range(8):
                if hi_i - lo_i <= 1:
                    break
                mid_i = (lo_i + hi_i) // 2
                d_mid, _ = _diff_at(grid[mid_i])
                if d_mid >= 0.0:
                    hi_i, d_hi = mid_i, d_mid
                else:
                    lo_i, d_lo = mid_i, d_mid
            _, rw_hi = _diff_at(grid[hi_i])
            if use_proved:
                q_g, b_g, beq = rw_hi["complete_proved_gates_le"], rw_hi["bkz_eq_cyc_proved_cl21_gates"], rw_hi["beta_eq_cyc_proved"]
            elif field_type == "cyclotomic_power_of_two":
                q_g, b_g, beq = rw_hi["complete_heuristic_pure_q_gates"], rw_hi["bkz_eq_cyc_heur_cl21_gates"], rw_hi["beta_eq_cyc_heur"]
            else:
                q_g, b_g, beq = rw_hi["complete_heuristic_pure_q_gates"], rw_hi["bkz_eq_rd2_heur_cl21_gates"], rw_hi["beta_eq_rd2_heur"]
            frac = (-d_lo) / (d_hi - d_lo)
            return {
                "n_star_interpolated": _fmt_est_float(float(grid[lo_i]) + frac * float(grid[hi_i] - grid[lo_i]), 1),
                "grid_n_winning": float(grid[hi_i]),
                "routine_c_gates": q_g,
                "bkz_eq_cl21_gates": b_g,
                "beta_eq": beq,
            }

        return {
            "cyclotomic_cm_rows": rows,
            "crossovers_vs_same_hermite_cl21_bkz": {
                "bounded_rd2_cm_heuristic": _find_crossover("cm_bounded_rd", False),
                "cyclotomic_2pow_heuristic": _find_crossover("cyclotomic_power_of_two", False),
                "cyclotomic_2pow_proved": _find_crossover("cyclotomic_power_of_two", True),
            },
            "small_field_exact_riesz_bijections": verify_ideal_svp_riesz_bijection_exact_fraction(),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def build_module_01_payload() -> Dict[str, object]:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        rns_check = verify_prep_rns_mw01_exact_hnf()
        f2_obs = verify_mod2_sublattice_obstruction_f2()
        unit_zlip = benchmark_unit_svp_and_zlip()
        dgs_rows = benchmark_dual_dgs()
        ideal_svp = benchmark_ideal_svp_tensor_free()

        u_rows = unit_zlip["unit_svp_almost_even_k1"]  # type: ignore[index]
        for r_u in u_rows:
            _require(
                float(r_u["complete_heuristic_pure_q_gates"]) <= float(r_u["complete_proved_e2e_gates_le"]),
                f"Heuristic pure-Q gates exceeded proved <= bound at n={r_u['n']}",
            )
        u1024 = [r for r in u_rows if r["n"] == 1024][0]
        _require(
            float(u1024["complete_heuristic_bn24_hybrid_gates"]) < float(u1024["bkz_proxy_rank_n_cl21_0257n"]),
            "Expected hybrid Unit-SVP at n=1024 to fall below rank-n 0.257n proxy",
        )
        u4096 = [r for r in u_rows if r["n"] == 4096][0]
        _require(
            float(u4096["complete_proved_e2e_gates_le"]) < float(u4096["bn24_half_rank_proxy_cl21_01285n"]),
            "Expected pure-quantum proved Unit-SVP at n=4096 to fall below 0.1285n proxy",
        )
        zlip = unit_zlip["zlip_n3000"]  # type: ignore[index]
        _require(
            float(zlip["complete_heuristic_hybrid_gates"]) < float(zlip["zlip_sieve_proxy_cl21_01285n"]),
            "Expected hybrid Z-LIP at n=3000 to fall below [CL21] 0.1285n proxy",
        )
        id_rows = ideal_svp["cyclotomic_cm_rows"]  # type: ignore[index]
        id16k = [r for r in id_rows if r["n"] == 16384.0][0]
        _require(
            float(id16k["complete_heuristic_pure_q_gates"]) < float(id16k["bkz_eq_cyc_heur_cl21_gates"]),
            "Expected cyclotomic Ideal-SVP heuristic at n=16384 to fall below same-Hermite [CL21] BKZ",
        )

        return {
            "module": "01_core_collimation_and_dgs",
            "manuscript_reference": (
                "Anthropic, 'Galactic quasi-polynomial quantum algorithms for integral and module lattices', "
                "November 2026 (commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b), Parts 1, 4, and 5"
            ),
            "prep_rns_mw01_constructive_hnf_verification": rns_check,
            "mod2_sublattice_f2_obstruction_verification": f2_obs,
            "unit_svp_and_zlip_benchmarks": unit_zlip,
            "dual_dgs_benchmarks": dgs_rows,
            "ideal_svp_tensor_free_benchmarks": ideal_svp,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Module 01: Core Collimation, DGS, Unit-SVP, Z-LIP, Ideal-SVP")
    parser.add_argument("--write-stdout", action="store_true", help="Write deterministic stdout.json next to this script")
    args = parser.parse_args()

    payload = build_module_01_payload()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    stdout_path = Path(__file__).resolve().parent / "stdout.json"

    if args.write_stdout:
        stdout_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote {stdout_path.name} ({len(rendered)} bytes)")
        return

    _require(stdout_path.is_file(), f"Missing {stdout_path}; run with --write-stdout first")
    expected = json.loads(stdout_path.read_text(encoding="utf-8"))
    actual = json.loads(rendered)
    _require(actual == expected, "Module 01 deterministic output drifted from committed stdout.json")
    print("Module 01 verification: OK (deterministic stdout.json matched)")


if __name__ == "__main__":
    main()
