#!/usr/bin/env python3
"""
Standalone Clean-Room Verification Script for Module 08:
General Number-Field Towers (`Part 3` & `Part 4`) and Code-Based Cryptography Barriers.

Canonical Manuscript Reference:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module
  lattices", November 2026
  (https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf,
  commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b).

Invariants enforced:
  - Pure Python stdlib + `numpy` + `mpmath` + in-tree `evaluator.part3_bootstrap_iv` (`0` external local imports).
  - Strictly `python3 -I -B -O -W error` clean (`0` `assert` statements; explicit exceptions).
  - Outward-rounded 60-digit `mpmath.iv` interval certification on `[Proved]` and `[Conditional]` bounds.
"""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal, ROUND_CEILING as ROUND_CEIL, ROUND_FLOOR, localcontext
from fractions import Fraction
from itertools import combinations, permutations
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

sys.dont_write_bytecode = True
_STAGING_ROOT = Path(__file__).resolve().parents[2]
if str(_STAGING_ROOT) not in sys.path:
    sys.path.insert(0, str(_STAGING_ROOT))

import mpmath  # noqa: E402
from mpmath import iv  # noqa: E402
import numpy as np  # noqa: E402
from evaluator import part3_bootstrap_iv  # noqa: E402


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _ceil_dec(val: float, decimals: int = 2) -> float:
    _require(not isinstance(val, bool) and isinstance(val, (int, float)), f"Invalid numeric type: {val!r}")
    _require(math.isfinite(float(val)), f"Non-finite upper float: {val!r}")
    with localcontext() as ctx:
        ctx.prec = max(100, decimals + 60)
        d_exact = Decimal.from_float(float(val))
        quant = Decimal(1).scaleb(-decimals)
        d_ce = d_exact.quantize(quant, rounding=ROUND_CEIL)
        for _ in range(6):
            f_out = float(d_ce)
            if math.isfinite(f_out) and Decimal.from_float(f_out) >= d_exact and Decimal(str(f_out)) >= d_exact:
                return f_out
            d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
        f_out = math.nextafter(float(d_ce), math.inf)
        _require(math.isfinite(f_out) and Decimal.from_float(f_out) >= d_exact and Decimal(str(f_out)) >= d_exact, f"_ceil_dec failed: {f_out} < {val}")
        return f_out


def _floor_dec(val: float, decimals: int = 2) -> float:
    _require(not isinstance(val, bool) and isinstance(val, (int, float)), f"Invalid numeric type: {val!r}")
    _require(math.isfinite(float(val)), f"Non-finite lower float: {val!r}")
    with localcontext() as ctx:
        ctx.prec = max(100, decimals + 60)
        d_exact = Decimal.from_float(float(val))
        quant = Decimal(1).scaleb(-decimals)
        d_fl = d_exact.quantize(quant, rounding=ROUND_FLOOR)
        for _ in range(6):
            f_out = float(d_fl)
            if math.isfinite(f_out) and Decimal.from_float(f_out) <= d_exact and Decimal(str(f_out)) <= d_exact:
                return f_out
            d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
        f_out = math.nextafter(float(d_fl), -math.inf)
        _require(math.isfinite(f_out) and Decimal.from_float(f_out) <= d_exact and Decimal(str(f_out)) <= d_exact, f"_floor_dec failed: {f_out} > {val}")
        return f_out


def _iv_upper_float(x_val: object) -> float:
    """Return a Python `float` certified `>= x_val.b` (`strictly outward upward`, rejecting `NaN`/`Inf`/`bool`)."""
    _require(not isinstance(x_val, bool), "Boolean rejected in _iv_upper_float")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        hi_raw = iv.mpf(x_val).b
        _require(mpmath.isfinite(mpmath.mpf(hi_raw)), f"Non-finite interval upper endpoint: {hi_raw!r}")
        f = float(hi_raw)
        if bool(iv.mpf(f).a < hi_raw):
            f = math.nextafter(f, math.inf)
        _require(math.isfinite(f) and (not bool(iv.mpf(f).a < hi_raw)), f"_iv_upper_float failed for {hi_raw}")
        return f
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_lower_float(x_val: object) -> float:
    """Return a Python `float` certified `<= x_val.a` (`strictly downward`, rejecting `NaN`/`Inf`/`bool`)."""
    _require(not isinstance(x_val, bool), "Boolean rejected in _iv_lower_float")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        lo_raw = iv.mpf(x_val).a
        _require(mpmath.isfinite(mpmath.mpf(lo_raw)), f"Non-finite interval lower endpoint: {lo_raw!r}")
        f = float(lo_raw)
        if bool(iv.mpf(f).b > lo_raw):
            f = math.nextafter(f, -math.inf)
        _require(math.isfinite(f) and (not bool(iv.mpf(f).b > lo_raw)), f"_iv_lower_float failed for {lo_raw}")
        return f
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_ceil_dec_str(x_val: object, decimals: int = 2) -> str:
    """Outward-ceil `x_val.b` directly from 60-digit `mpmath.iv` to an exact fixed-point `Decimal` string."""
    _require(not isinstance(x_val, bool), "Boolean rejected in _iv_ceil_dec_str")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        hi_raw = iv.mpf(x_val).b
        hi_mpf = mpmath.mpf(hi_raw)
        _require(mpmath.isfinite(hi_mpf), f"Non-finite interval upper endpoint: {hi_mpf!r}")
        with localcontext() as ctx:
            ctx.prec = max(110, decimals + 80)
            ctx.rounding = ROUND_CEIL
            quant = Decimal(1).scaleb(-decimals)
            d_ce = ctx.create_decimal(mpmath.nstr(hi_mpf, 68)).quantize(quant, rounding=ROUND_CEIL)
            for _ in range(6):
                s_cand = format(d_ce, "f")
                if not bool(iv.mpf(s_cand).a < hi_raw):
                    return s_cand
                d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
            s_fin = format(d_ce, "f")
            _require(not bool(iv.mpf(s_fin).a < hi_raw), f"_iv_ceil_dec_str failed for {hi_raw}")
            return s_fin
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_floor_dec_str(x_val: object, decimals: int = 2) -> str:
    """Downward-floor `x_val.a` directly from 60-digit `mpmath.iv` to an exact fixed-point `Decimal` string."""
    _require(not isinstance(x_val, bool), "Boolean rejected in _iv_floor_dec_str")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        lo_raw = iv.mpf(x_val).a
        lo_mpf = mpmath.mpf(lo_raw)
        _require(mpmath.isfinite(lo_mpf), f"Non-finite interval lower endpoint: {lo_mpf!r}")
        with localcontext() as ctx:
            ctx.prec = max(110, decimals + 80)
            ctx.rounding = ROUND_FLOOR
            quant = Decimal(1).scaleb(-decimals)
            d_fl = ctx.create_decimal(mpmath.nstr(lo_mpf, 68)).quantize(quant, rounding=ROUND_FLOOR)
            for _ in range(6):
                s_cand = format(d_fl, "f")
                if not bool(iv.mpf(s_cand).b > lo_raw):
                    return s_cand
                d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
            s_fin = format(d_fl, "f")
            _require(not bool(iv.mpf(s_fin).b > lo_raw), f"_iv_floor_dec_str failed for {lo_raw}")
            return s_fin
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_ceil_dec(x_val: object, decimals: int = 2) -> float:
    """Outward-ceil `x_val.b` directly from 60-digit `mpmath.iv` without binary64 pre-cast."""
    _require(not isinstance(x_val, bool), "Boolean rejected in _iv_ceil_dec")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        hi_raw = iv.mpf(x_val).b
        hi_mpf = mpmath.mpf(hi_raw)
        _require(mpmath.isfinite(hi_mpf), f"Non-finite interval upper endpoint: {hi_mpf!r}")
        with localcontext() as ctx:
            ctx.prec = max(110, decimals + 80)
            ctx.rounding = ROUND_CEIL
            quant = Decimal(1).scaleb(-decimals)
            d_ce = ctx.create_decimal(mpmath.nstr(hi_mpf, 68)).quantize(quant, rounding=ROUND_CEIL)
            for _ in range(6):
                f_out = float(d_ce)
                if (
                    math.isfinite(f_out)
                    and (not bool(iv.mpf(format(d_ce, "f")).a < hi_raw))
                    and (not bool(iv.mpf(f_out).a < hi_raw))
                    and (not bool(iv.mpf(str(f_out)).a < hi_raw))
                ):
                    return f_out
                d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
            f_out = math.nextafter(float(d_ce), math.inf)
            _require(
                math.isfinite(f_out) and (not bool(iv.mpf(f_out).a < hi_raw)) and (not bool(iv.mpf(str(f_out)).a < hi_raw)),
                f"_iv_ceil_dec failed for {hi_raw}",
            )
            return f_out
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_floor_dec(x_val: object, decimals: int = 2) -> float:
    """Downward-floor `x_val.a` directly from 60-digit `mpmath.iv` without binary64 pre-cast."""
    _require(not isinstance(x_val, bool), "Boolean rejected in _iv_floor_dec")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        lo_raw = iv.mpf(x_val).a
        lo_mpf = mpmath.mpf(lo_raw)
        _require(mpmath.isfinite(lo_mpf), f"Non-finite interval lower endpoint: {lo_mpf!r}")
        with localcontext() as ctx:
            ctx.prec = max(110, decimals + 80)
            ctx.rounding = ROUND_FLOOR
            quant = Decimal(1).scaleb(-decimals)
            d_fl = ctx.create_decimal(mpmath.nstr(lo_mpf, 68)).quantize(quant, rounding=ROUND_FLOOR)
            for _ in range(6):
                f_out = float(d_fl)
                if (
                    math.isfinite(f_out)
                    and (not bool(iv.mpf(format(d_fl, "f")).b > lo_raw))
                    and (not bool(iv.mpf(f_out).b > lo_raw))
                    and (not bool(iv.mpf(str(f_out)).b > lo_raw))
                ):
                    return f_out
                d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
            f_out = math.nextafter(float(d_fl), -math.inf)
            _require(
                math.isfinite(f_out) and (not bool(iv.mpf(f_out).b > lo_raw)) and (not bool(iv.mpf(str(f_out)).b > lo_raw)),
                f"_iv_floor_dec failed for {lo_raw}",
            )
            return f_out
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _est_dec(val: float, decimals: int = 2) -> float:
    _require(not isinstance(val, bool) and isinstance(val, (int, float)), f"Invalid estimate type: {val!r}")
    _require(math.isfinite(float(val)), f"Non-finite estimate float: {val!r}")
    from decimal import ROUND_HALF_EVEN
    with localcontext() as ctx:
        ctx.prec = max(80, decimals + 40)
        quant = Decimal(1).scaleb(-decimals)
        return float(Decimal(f"{float(val):.15g}").quantize(quant, rounding=ROUND_HALF_EVEN))


# =============================================================================
# 1. Basic Number-Theoretic, Polynomial & Exact Linear-Algebra Utilities
# =============================================================================


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    lim = math.isqrt(n)
    for d in range(3, lim + 1, 2):
        if n % d == 0:
            return False
    return True


def prime_factorization(n: int) -> Dict[int, int]:
    _require(n >= 1, f"Expected positive integer, got {n}")
    rem = n
    factors: Dict[int, int] = {}
    for p in range(2, math.isqrt(n) + 2):
        if rem == 1:
            break
        if p * p > rem:
            factors[rem] = factors.get(rem, 0) + 1
            rem = 1
            break
        if rem % p == 0:
            cnt = 0
            for _ in range(64):
                if rem % p != 0:
                    break
                rem //= p
                cnt += 1
            factors[p] = cnt
    if rem > 1:
        factors[rem] = factors.get(rem, 0) + 1
    return factors


def multiplicative_order_mod(a: int, n: int) -> int:
    _require(math.gcd(a, n) == 1, f"gcd({a}, {n}) != 1")
    phi_fac = prime_factorization(n - 1) if is_prime(n) else prime_factorization(
        sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)
    )
    order = 1
    for p, e in phi_fac.items():
        order *= p ** e
    for p, e in phi_fac.items():
        for _ in range(e):
            if pow(a, order // p, n) == 1:
                order //= p
            else:
                break
    _require(pow(a, order, n) == 1, f"Order check failed for a={a}, n={n}")
    return order


def h2_binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def h2_inverse(target: float) -> float:
    _require(0.0 <= target <= 1.0, f"Entropy target {target} out of [0, 1]")
    if target == 0.0:
        return 0.0
    if target == 1.0:
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if h2_binary_entropy(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def log2_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def _ext_gcd(a: int, b: int) -> Tuple[int, int, int]:
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    for _ in range(512):
        if r == 0:
            break
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    _require(r == 0, "Extended GCD exceeded 512 steps")
    return (-old_r, -old_s, -old_t) if old_r < 0 else (old_r, old_s, old_t)


def hnf_row_basis_z(rows: List[List[int]], ncols: int) -> List[List[int]]:
    mat = [list(map(int, r)) for r in rows if any(x != 0 for x in r)]
    piv_row = 0
    for col in range(ncols):
        found = -1
        for r in range(piv_row, len(mat)):
            if mat[r][col] != 0:
                found = r
                break
        if found == -1:
            continue
        if found != piv_row:
            mat[piv_row], mat[found] = mat[found], mat[piv_row]
        if mat[piv_row][col] < 0:
            mat[piv_row] = [-x for x in mat[piv_row]]
        for r in range(piv_row + 1, len(mat)):
            if mat[r][col] == 0:
                continue
            a, b = mat[piv_row][col], mat[r][col]
            g, u, v = _ext_gcd(a, b)
            ag, bg = a // g, b // g
            rp, rr = mat[piv_row], mat[r]
            mat[piv_row] = [u * rp[j] + v * rr[j] for j in range(ncols)]
            mat[r] = [-bg * rp[j] + ag * rr[j] for j in range(ncols)]
        pv = mat[piv_row][col]
        for r in range(piv_row):
            q = mat[r][col] // pv
            if q != 0:
                mat[r] = [mat[r][j] - q * mat[piv_row][j] for j in range(ncols)]
        piv_row += 1
    return mat[:piv_row]


def cyclotomic_poly_int(m: int) -> List[int]:
    divs = [d for d in range(1, m + 1) if m % d == 0]

    def mobius(k: int) -> int:
        val = k
        n_primes = 0
        p = 2
        for _ in range(m + 2):
            if p * p > val:
                break
            if val % p == 0:
                val //= p
                if val % p == 0:
                    return 0
                n_primes += 1
            p += 1
        if val > 1:
            n_primes += 1
        return -1 if (n_primes % 2 == 1) else 1

    num: List[int] = [1]
    den: List[int] = [1]
    for d in divs:
        mu_v = mobius(m // d)
        if mu_v == 0:
            continue
        target = num if mu_v == 1 else den
        nxt = [0] * (len(target) + d)
        for idx, c in enumerate(target):
            nxt[idx] -= c
            nxt[idx + d] += c
        if mu_v == 1:
            num = nxt
        else:
            den = nxt
    deg_q = len(num) - len(den)
    rem = list(num)
    quot = [0] * (deg_q + 1)
    d_den = len(den) - 1
    for k in range(deg_q, -1, -1):
        lead = rem[k + d_den]
        quot[k] = lead
        if lead != 0:
            for j in range(d_den + 1):
                rem[k + j] -= lead * den[j]
    _require(all(r == 0 for r in rem), f"Non-exact cyclotomic division at m={m}")
    return quot


def euler_phi(n: int) -> int:
    _require(n >= 1, f"Expected n >= 1, got {n}")
    ans = 1
    for p, e in prime_factorization(n).items():
        ans *= (p ** (e - 1)) * (p - 1)
    return ans


def canonicalize_cyclotomic_conductor(m: int) -> int:
    """Canonicalize `m -> m // 2` when `2 || m` (`Q(zeta_{2 m_odd}) == Q(zeta_{m_odd})`)."""
    _require(m >= 1, f"Expected m >= 1, got {m}")
    return (m // 2) if (m % 4 == 2) else m


def exact_codifferent_m_tr_real_cyclotomic(m: int) -> int:
    """
    Exact closed-form minimal positive integer `m_tr(E)` with `m_tr * O_E^sharp <= O_E`
    for `E = Q(zeta_m)^+` (`O_E^sharp = N * D_{E/Q}^{-1}`, `N = phi(m)/2`):
      - `phi(m_can) <= 2`: `m_tr = 1`.
      - Single prime power `m_can = p^r` (`phi(p^r) >= 4`): `m_tr = p` (`K/E` ramified above `p`).
      - Composite `m_can` (`omega(m_can) >= 2`): `K/E` is unramified at all finite primes,
        so `2 nmid m_tr` always, and odd `p^r || m_can` divides `m_tr` iff `p nmid phi(m_can / p^r)`.
    """
    m_can = canonicalize_cyclotomic_conductor(m)
    if euler_phi(m_can) <= 2:
        return 1
    fac = prime_factorization(m_can)
    if len(fac) == 1:
        return next(iter(fac.keys()))
    ans = 1
    for p, r in fac.items():
        if p == 2:
            continue
        if euler_phi(m_can // (p ** r)) % p != 0:
            ans *= p
    return ans


def minimal_degree1_prime_norm_cyclotomic_real(m: int) -> int:
    """
    Minimal norm `q_p = |O_E / p|` of a degree-1 prime ideal `p` in `E = Q(zeta_m)^+`
    (`Remark 23.10` Property 4 for `Section 24 Construction 24.6`):
    ramified `p` if `m_can = p^r`, else least split prime `ell == +-1 (mod m_can)`.
    """
    m_can = canonicalize_cyclotomic_conductor(m)
    if euler_phi(m_can) <= 2:
        return 2
    fac = prime_factorization(m_can)
    if len(fac) == 1:
        return next(iter(fac.keys()))
    for k_mult in range(1, 10000):
        for sign in (-1, 1):
            cand = k_mult * m_can + sign
            if cand >= 2 and m_can % cand != 0 and is_prime(cand):
                return cand
    raise RuntimeError(f"Failed to locate split prime for m={m_can}")


def real_cyclotomic_minpoly_int(m: int) -> List[int]:
    m_can = canonicalize_cyclotomic_conductor(m)
    phi = cyclotomic_poly_int(m_can)
    deg = len(phi) - 1
    _require(deg >= 2 and deg % 2 == 0, f"Expected even phi(m)>=2 at m={m} (canonical {m_can})")
    n_deg = deg // 2
    t_polys: List[List[int]] = [[2], [0, 1]]
    for _ in range(2, n_deg + 1):
        p1, p2 = t_polys[-1], t_polys[-2]
        cur = [0] * (len(p1) + 1)
        for ic, val in enumerate(p1):
            cur[ic + 1] += val
        for ic, val in enumerate(p2):
            cur[ic] -= val
        t_polys.append(cur)
    out = [0] * (n_deg + 1)
    out[0] += phi[n_deg]
    for k in range(1, n_deg + 1):
        coeff = phi[n_deg + k]
        for ic, val in enumerate(t_polys[k]):
            out[ic] += coeff * val
    _require(out[n_deg] == 1, "Non-monic real cyclotomic minpoly")
    return out


# =============================================================================
# 2. General Number-Field Towers, Radical Fields & NTRU Prime S_p Galois Audit
# =============================================================================


def _poly_mod_p_trim(poly: List[int], p: int) -> List[int]:
    out = [c % p for c in poly]
    for _ in range(len(out)):
        if len(out) > 1 and out[-1] == 0:
            out.pop()
        else:
            break
    return out


def _poly_mul_mod_f_p(a: List[int], b: List[int], f_mod: List[int], p: int) -> List[int]:
    prod = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                prod[i + j] = (prod[i + j] + ai * bj) % p
    deg_f = len(f_mod) - 1
    inv_lead = pow(f_mod[-1], p - 2, p)
    for k in range(len(prod) - 1, deg_f - 1, -1):
        c = prod[k]
        if c:
            fac = (c * inv_lead) % p
            shift = k - deg_f
            for j in range(deg_f + 1):
                prod[shift + j] = (prod[shift + j] - fac * f_mod[j]) % p
    return _poly_mod_p_trim(prod[:deg_f], p)


def _poly_pow_x_mod_f_p(exp_val: int, f_mod: List[int], p: int) -> List[int]:
    res = [1]
    base = [0, 1]
    e_rem = exp_val
    for _ in range(exp_val.bit_length() + 1):
        if e_rem == 0:
            break
        if e_rem & 1:
            res = _poly_mul_mod_f_p(res, base, f_mod, p)
        base = _poly_mul_mod_f_p(base, base, f_mod, p)
        e_rem >>= 1
    return res


def _poly_gcd_mod_p(a: List[int], b: List[int], p: int) -> List[int]:
    u = _poly_mod_p_trim(a, p)
    v = _poly_mod_p_trim(b, p)
    for _ in range(max(len(u), len(v)) + 4):
        if len(v) == 1 and v[0] == 0:
            break
        # u mod v:
        rem = list(u)
        deg_v = len(v) - 1
        inv_l = pow(v[-1], p - 2, p)
        for k in range(len(rem) - 1, deg_v - 1, -1):
            c = rem[k]
            if c:
                fac = (c * inv_l) % p
                sh = k - deg_v
                for j in range(deg_v + 1):
                    rem[sh + j] = (rem[sh + j] - fac * v[j]) % p
        u, v = v, _poly_mod_p_trim(rem, p)
    if u[-1] != 0:
        inv_u = pow(u[-1], p - 2, p)
        u = [(c * inv_u) % p for c in u]
    return u


def _poly_gcd_mod_p_np(u_in: np.ndarray, v_in: np.ndarray, p: int) -> np.ndarray:
    """Fast vectorized polynomial GCD over F_p (low-to-high coefficient arrays)."""
    u = u_in.copy() % p
    v = v_in.copy() % p
    for _ in range(int(u.size + v.size) + 4):
        nz_u = np.flatnonzero(u)
        u = u[: int(nz_u[-1]) + 1] if nz_u.size > 0 else np.zeros(1, dtype=np.int64)
        nz_v = np.flatnonzero(v)
        if nz_v.size == 0:
            break
        v = v[: int(nz_v[-1]) + 1]
        deg_u, deg_v = int(u.size) - 1, int(v.size) - 1
        if deg_u >= deg_v:
            inv_l = pow(int(v[-1]), p - 2, p)
            for k in range(deg_u, deg_v - 1, -1):
                c = int(u[k])
                if c:
                    fac = (c * inv_l) % p
                    sh = k - deg_v
                    u[sh : k + 1] = (u[sh : k + 1] - fac * v) % p
        u, v = v, u
    nz_u = np.flatnonzero(u)
    u = u[: int(nz_u[-1]) + 1] if nz_u.size > 0 else np.zeros(1, dtype=np.int64)
    if int(u[-1]) != 0:
        inv_u = pow(int(u[-1]), p - 2, p)
        u = (u * inv_u) % p
    return u


def _distinct_degree_factor_degrees_mod_p(f_poly: List[int], ell: int) -> Optional[List[int]]:
    """
    Fast vectorized distinct-degree factorization over F_ell for `f_poly = x^p - x - 1` (`or general monic f_poly`),
    using a precomputed `deg x deg` Frobenius matrix `F` and vectorized `numpy` polynomial GCD/division.
    """
    f_cur_np = np.array(_poly_mod_p_trim(f_poly, ell), dtype=np.int64)
    n_orig = len(f_poly) - 1
    if int(f_cur_np.size) - 1 != n_orig:
        return None
    f_deriv_np = (np.arange(1, n_orig + 1, dtype=np.int64) * f_cur_np[1:]) % ell
    if int(_poly_gcd_mod_p_np(f_cur_np, f_deriv_np, ell).size) > 1:
        return None

    f_low = f_cur_np[:n_orig].copy()
    f_mat = np.zeros((n_orig, n_orig), dtype=np.int64)
    cur_vec = np.zeros(n_orig, dtype=np.int64)
    cur_vec[0] = 1
    f_mat[:, 0] = cur_vec
    for k in range(1, n_orig):
        for _ in range(ell):
            top_c = int(cur_vec[n_orig - 1])
            cur_vec[1:] = cur_vec[:-1]
            cur_vec[0] = 0
            if top_c:
                cur_vec = (cur_vec - top_c * f_low) % ell
        f_mat[:, k] = cur_vec

    is_ntru_trinom = (
        n_orig >= 5
        and int(f_cur_np[0]) == ell - 1
        and int(f_cur_np[1]) == ell - 1
        and int(f_cur_np[n_orig]) == 1
        and not np.any(f_cur_np[2:n_orig])
    )

    def _mul_mod_fcur(a_np: np.ndarray, b_np: np.ndarray, fc_np: np.ndarray) -> np.ndarray:
        deg_fc = int(fc_np.size) - 1
        conv = np.convolve(a_np, b_np) % ell
        if int(conv.size) <= deg_fc:
            return conv
        if is_ntru_trinom and deg_fc == n_orig:
            hi = conv[n_orig:]
            m_hi = int(hi.size)
            conv[:m_hi] = (conv[:m_hi] + hi) % ell
            conv[1 : m_hi + 1] = (conv[1 : m_hi + 1] + hi) % ell
            return conv[:n_orig]
        inv_l = pow(int(fc_np[-1]), ell - 2, ell)
        for k in range(int(conv.size) - 1, deg_fc - 1, -1):
            c = int(conv[k])
            if c:
                fac = (c * inv_l) % ell
                conv[k - deg_fc : k + 1] = (conv[k - deg_fc : k + 1] - fac * fc_np) % ell
        return conv[:deg_fc]

    degs: List[int] = []
    h_vec = np.zeros(n_orig, dtype=np.int64)
    h_vec[1] = 1
    deg_rem = int(f_cur_np.size) - 1
    d = 1
    batch_sz = 32
    for _ in range(n_orig // 2 + 2):
        if d > deg_rem // 2:
            break
        b_end = min(deg_rem // 2, d + batch_sz - 1)
        diffs_batch: List[Tuple[int, np.ndarray]] = []
        prod_acc = np.array([1], dtype=np.int64)
        for d_sub in range(d, b_end + 1):
            h_vec = (f_mat @ h_vec) % ell
            df = h_vec.copy()
            df[1] = (df[1] - 1) % ell
            df_red = _mul_mod_fcur(df, np.array([1], dtype=np.int64), f_cur_np)
            diffs_batch.append((d_sub, df_red))
            prod_acc = _mul_mod_fcur(prod_acc, df_red, f_cur_np)
        if int(_poly_gcd_mod_p_np(f_cur_np, prod_acc, ell).size) > 1:
            for d_sub, df_red in diffs_batch:
                if d_sub > deg_rem // 2:
                    break
                g_d = _poly_gcd_mod_p_np(f_cur_np, df_red, ell)
                if int(g_d.size) > 1:
                    deg_g = int(g_d.size) - 1
                    for _ in range(deg_g // d_sub):
                        degs.append(d_sub)
                    rem = f_cur_np.copy()
                    deg_q = deg_rem - deg_g
                    quot = np.zeros(deg_q + 1, dtype=np.int64)
                    for k in range(deg_q, -1, -1):
                        lead = int(rem[k + deg_g])
                        quot[k] = lead
                        if lead:
                            rem[k : k + deg_g + 1] = (rem[k : k + deg_g + 1] - lead * g_d) % ell
                    f_cur_np = quot
                    deg_rem = deg_q
        d = b_end + 1
    if deg_rem > 0:
        degs.append(deg_rem)
    return sorted(degs)


def _exact_sylvester_disc_trinomial(p_deg: int) -> int:
    """Exact polynomial discriminant `(-1)^{p(p-1)/2} Res(x^p - x - 1, p x^{p-1} - 1)` via `Fraction` Sylvester det."""
    m_sz = 2 * p_deg - 1
    s_mat = [[Fraction(0, 1) for _ in range(m_sz)] for _ in range(m_sz)]
    f_hi = [1] + [0] * (p_deg - 2) + [-1, -1]
    fp_hi = [p_deg] + [0] * (p_deg - 2) + [-1]
    for r_i in range(p_deg - 1):
        for j_i, c_v in enumerate(f_hi):
            s_mat[r_i][r_i + j_i] = Fraction(c_v, 1)
    for r_i in range(p_deg):
        for j_i, c_v in enumerate(fp_hi):
            s_mat[p_deg - 1 + r_i][r_i + j_i] = Fraction(c_v, 1)
    det = Fraction(1, 1)
    for col in range(m_sz):
        piv = next(r_i for r_i in range(col, m_sz) if s_mat[r_i][col] != 0)
        if piv != col:
            s_mat[col], s_mat[piv] = s_mat[piv], s_mat[col]
            det = -det
        pv = s_mat[col][col]
        det *= pv
        for r_i in range(col + 1, m_sz):
            if s_mat[r_i][col] != 0:
                fac = s_mat[r_i][col] / pv
                for c_i in range(col, m_sz):
                    s_mat[r_i][c_i] -= fac * s_mat[col][c_i]
    sgn = -1 if ((p_deg * (p_deg - 1) // 2) % 2 == 1) else 1
    _require(det.denominator == 1, "Sylvester resultant must be an integer")
    return int(sgn * det.numerator)


def _certify_ntru_prime_galois_sp(p_deg: int) -> Dict[str, object]:
    """
    Certify `Gal(tilde(F)/Q) == S_p` for `F = Q[x]/(x^p - x - 1)` (`prime p`) via Selmer + Dedekind + Jordan:
      1. By Selmer's theorem (`[Sel56, Math. Scand. 4 (1956), Theorem 1]`), `x^p - x - 1` is irreducible
         over `Q`; since `p` is prime, `G = Gal(tilde(F)/Q) <= S_p` is primitive!
      2. By Dedekind + Jordan's theorem (`[Isa08, Theorem 8.17]`), finding a small unramified prime `ell`
         where `x^p - x - 1 mod ell` is squarefree and has a cycle of prime length `q <= p - 3` coprime to
         all other cycle lengths (`so raising Frobenius to the product of the other lengths isolates a single
         q-cycle in G`) proves `G >= A_p`!
      3. Exact integer check (`Swan's trinomial formula, cross-verified against exact Sylvester resultant`) that
         `disc(x^p - x - 1) = (-1)^{p(p-1)/2} (p^p - (p-1)^{p-1}) = (-1)^{(p-1)/2} (p^p - (p-1)^{p-1})`
         is NOT a rational square (`strictly negative when p == 3 mod 4, and verified non-square via exact
         math.isqrt(disc) when p == 1 mod 4`) proves `G \not<= A_p`, hence `G == S_p`!
    """
    _require(is_prime(p_deg) and p_deg >= 5, f"Expected prime p_deg >= 5, got {p_deg}")
    f_poly = [0] * (p_deg + 1)
    f_poly[0] = -1
    f_poly[1] = -1
    f_poly[p_deg] = 1

    # Exact integer non-squareness of disc(x^p - x - 1) (`Swan [Swa62, Thm 2]` for `a = -1, b = -1`, odd `p`):
    # `disc(x^p - x - 1) = (-1)^{p(p-1)/2} * (p^p * (-1)^{p-1} + (-1)^{p-1} * (p-1)^{p-1} * (-1)^p)`
    #                    `= (-1)^{(p-1)/2} * (p^p - (p-1)^{p-1})`:
    abs_disc = (p_deg ** p_deg) - ((p_deg - 1) ** (p_deg - 1))
    _require(abs_disc > 0, f"Expected positive |disc| at p={p_deg}")
    disc_sign = -1 if (((p_deg - 1) // 2) % 2 == 1) else 1
    if disc_sign < 0:
        disc_non_square = True
        isqrt_checked = False
    else:
        rt = math.isqrt(abs_disc)
        disc_non_square = (rt * rt != abs_disc)
        isqrt_checked = True
    _require(disc_non_square, f"Unexpected square discriminant at p={p_deg}")

    jordan_ell = -1
    jordan_prime_q = -1
    jordan_cycle_type: List[int] = []
    for ell in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        if abs_disc % ell == 0:
            continue
        degs = _distinct_degree_factor_degrees_mod_p(f_poly, ell)
        if degs is None:
            continue
        for q_cand in degs:
            if degs.count(q_cand) == 1 and is_prime(q_cand) and q_cand <= p_deg - 3:
                other_ok = all((d == q_cand or d % q_cand != 0) for d in degs)
                if other_ok:
                    jordan_ell = ell
                    jordan_prime_q = q_cand
                    jordan_cycle_type = degs
                    break
        if jordan_ell != -1:
            break
    _require(jordan_ell != -1, f"Failed Jordan q-cycle witness search for p={p_deg}")
    r1 = 1
    r2 = (p_deg - 1) // 2
    log2_p_fact = math.lgamma(float(p_deg + 1)) / math.log(2.0)
    return {
        "p": p_deg,
        "polynomial": f"x^{p_deg} - x - 1",
        "signature_r1_r2": [r1, r2],
        "primitivity_source": "Selmer [Sel56, Thm 1] irreducibility + prime degree p",
        "jordan_witness_prime_ell": jordan_ell,
        "jordan_isolated_prime_cycle_q": jordan_prime_q,
        "jordan_witness_cycle_type": jordan_cycle_type,
        "discriminant_sign": disc_sign,
        "discriminant_exact_isqrt_checked": isqrt_checked,
        "discriminant_non_square_certified": disc_non_square,
        "galois_group_certified": f"S_{p_deg}",
        "intermediate_subfields_count": 0,
        "part4_minimal_overfield_log2_degree": _est_dec(log2_p_fact, 2),
        "blocks_part3_and_part4": True,
    }


def _solve_prop30_5_subgroup_exact(
    elements: Sequence[Tuple[int, ...]],
    h_elems: Set[Tuple[int, ...]],
    c_elem: Tuple[int, ...],
) -> Dict[str, int]:
    m = len(c_elem)
    id_p = tuple(range(m))

    def mul_p(p1: Tuple[int, ...], p2: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(p1[p2[i]] for i in range(m))

    def inv_p(p1: Tuple[int, ...]) -> Tuple[int, ...]:
        out = [0] * m
        for i, v in enumerate(p1):
            out[v] = i
        return tuple(out)

    conj_c: Set[Tuple[int, ...]] = {mul_p(mul_p(inv_p(g), c_elem), g) for g in elements}
    n_c: Set[Tuple[int, ...]] = {id_p}
    frontier = list(conj_c)
    for _ in range(len(elements) * len(conj_c) + 4):
        if not frontier:
            break
        cur = frontier.pop()
        if cur in n_c:
            continue
        n_c.add(cur)
        for gen in conj_c:
            for nxt in (mul_p(cur, gen), mul_p(gen, cur)):
                if nxt not in n_c:
                    frontier.append(nxt)

    u_star = set(h_elems)
    for n_el in n_c:
        n_inv = inv_p(n_el)
        u_star &= {mul_p(mul_p(n_el, h), n_inv) for h in h_elems}
    cosets_c = {frozenset(mul_p(cc, u) for u in u_star) for cc in conj_c}
    return {
        "order_G": len(elements),
        "n_F": len(elements) // len(h_elems),
        "order_U_star": len(u_star),
        "n_K_star": len(elements) // len(u_star),
        "k_K_star_conj_classes": len(cosets_c),
    }


def verify_number_field_towers_and_ntru_prime() -> Dict[str, object]:
    """
    Verify:
      1. Exact codifferent cancellation `m_tr(Q(zeta_{p^r})^+) == p` (`p in {2, 3, 5, 7}`) via exact `Fraction` inverse;
      2. Exact polynomial Chebyshev lift `(4 - X^2) T_p'(X)^2 == p^2 (4 - T_p(X)^2)` for `p in {3, 5, 7}` (`cond 1.0`);
      3. Splitting/tower bottleneck thresholds `q_max`, `delta_step = 2 * q_max`, `f_step = binom(2*q_max, 2)` across
         cyclotomic, abelian real subfield, non-abelian radical, and safe-prime families;
      4. Sylvester-signature negative-eigenvalue obstruction (`>= r_2` negative eigenvalues) & `Proposition 30.5`
         group-theoretic `U_*` characterization on radical extensions `Q(p^{1/d})` vs `S_5`;
      5. Exact Dedekind-Frobenius certification that `Gal(Q[x]/(x^p - x - 1)) == S_p` across all six
         `NTRU Prime` parameter primes `p in {653, 761, 857, 953, 1019, 1277}`.
    """
    # 1. Exact codifferent multiplier m_tr on Q(zeta_m)^+ via power basis of theta_1 = zeta_m + zeta_m^{-1}
    #    across prime powers, `2 || m` canonicalized conductors, `4 | m` even composites, and `p | phi(m')` cancellations:
    mtr_checks: Dict[str, int] = {}
    for m_cond in (5, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 25, 27, 28, 30, 36, 45, 63, 84):
        expected_mtr = exact_codifferent_m_tr_real_cyclotomic(m_cond)
        f_min = real_cyclotomic_minpoly_int(m_cond)
        n_deg = len(f_min) - 1
        # Companion matrix for theta_1 in Z[theta_1] (= O_{Q(zeta_m)^+} for all cyclotomics!):
        comp = [[0] * n_deg for _ in range(n_deg)]
        for i in range(n_deg - 1):
            comp[i][i + 1] = 1
        for j in range(n_deg):
            comp[n_deg - 1][j] = -f_min[j]

        # Compute powers comp^k and Tr(theta_1^k) for 0 <= k <= 2*n_deg - 2:
        pows: List[List[List[int]]] = [[[1 if r == c else 0 for c in range(n_deg)] for r in range(n_deg)]]
        for _ in range(2 * n_deg - 2):
            prev = pows[-1]
            pows.append([[sum(prev[r][k] * comp[k][c] for k in range(n_deg)) for c in range(n_deg)] for r in range(n_deg)])
        traces = [sum(mat[i][i] for i in range(n_deg)) for mat in pows]
        # Normalized trace matrix T_{ij} = (1/n_deg) Tr(theta_1^{i+j}); O_E^sharp = n_deg * D_{E/Q}^{-1} has basis T^{-1}:
        t_mat = [[Fraction(traces[i + j], n_deg) for j in range(n_deg)] for i in range(n_deg)]
        # Gauss-Jordan invert t_mat:
        aug = [t_mat[r][:] + [Fraction(1 if r == c else 0) for c in range(n_deg)] for r in range(n_deg)]
        for col in range(n_deg):
            piv = next(r for r in range(col, n_deg) if aug[r][col] != 0)
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            aug[col] = [x / pv for x in aug[col]]
            for r in range(n_deg):
                if r != col and aug[r][col] != 0:
                    fac = aug[r][col]
                    aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n_deg)]
        t_inv = [row[n_deg:] for row in aug]
        lcm_den = 1
        for r in range(n_deg):
            for c in range(n_deg):
                lcm_den = math.lcm(lcm_den, t_inv[r][c].denominator)
        _require(lcm_den == expected_mtr, f"m_tr mismatch at m={m_cond}: got {lcm_den} vs {expected_mtr}")
        mtr_checks[f"Q(zeta_{m_cond})+"] = lcm_den
    _require(exact_codifferent_m_tr_real_cyclotomic(864) == 3, "Expected m_tr(Q(zeta_864)+) == 3 (2 cancels)")
    mtr_checks["Q(zeta_864)+_closed_form"] = exact_codifferent_m_tr_real_cyclotomic(864)

    # 2. Exact Chebyshev identity (r >= 2) AND exact r = 1 base-step identity `(2 - X)^2 (2 + X) f_p'(X)^2 == p^2 mod f_p(X)`:
    t_cheb: List[List[int]] = [[2], [0, 1]]
    for _ in range(2, 8):
        p1, p2 = t_cheb[-1], t_cheb[-2]
        cur = [0] * (len(p1) + 1)
        for ic, val in enumerate(p1):
            cur[ic + 1] += val
        for ic, val in enumerate(p2):
            cur[ic] -= val
        t_cheb.append(cur)

    def _pmul(u: List[int], v: List[int]) -> List[int]:
        out = [0] * (len(u) + len(v) - 1)
        for i, ui in enumerate(u):
            for j, vj in enumerate(v):
                out[i + j] += ui * vj
        return out

    def _pmod_monic(u: List[int], f_monic: List[int]) -> List[int]:
        rem = list(u)
        df = len(f_monic) - 1
        for k in range(len(rem) - 1, df - 1, -1):
            c = rem[k]
            if c != 0:
                sh = k - df
                for j in range(df + 1):
                    rem[sh + j] -= c * f_monic[j]
        return rem[:df]

    for p_odd in (3, 5, 7):
        tp = t_cheb[p_odd]
        tpp = [i * tp[i] for i in range(1, len(tp))]
        lhs = _pmul([4, 0, -1], _pmul(tpp, tpp))
        tp_sq = _pmul(tp, tp)
        four_minus_tpsq = [-c for c in tp_sq]
        four_minus_tpsq[0] += 4
        rhs = [p_odd * p_odd * c for c in four_minus_tpsq]
        _require(lhs == rhs, f"Chebyshev derivative identity failed at p={p_odd}")

    base_step_r1_verified_p: List[int] = []
    for p_r1 in (5, 7, 11, 13):
        fp = real_cyclotomic_minpoly_int(p_r1)
        fpp = [i * fp[i] for i in range(1, len(fp))]
        # q_{lift,1}(X) = (2 - X)^2 (2 + X) = (4 - 4X + X^2)(2 + X) = 8 - 4X - 2X^2 + X^3:
        q_lift1 = _pmul(_pmul([2, -1], [2, -1]), [2, 1])
        prod_mod = _pmod_monic(_pmul(q_lift1, _pmul(fpp, fpp)), fp)
        expected_mod = [p_r1 * p_r1] + [0] * (len(fp) - 2)
        _require(prod_mod == expected_mod, f"Base-step r=1 lift identity failed at p={p_r1}: got {prod_mod}")
        # Also verify Vandermonde-Hadamard bound `L_theta = ln |Nm(f'(theta))|^{2/d_1} <= 2 ln d_1 + 2(d_1 - 1) c_theta`:
        d1 = (p_r1 - 1) // 2
        conjs = [2.0 * math.cos(2.0 * math.pi * float(j) / float(p_r1)) for j in range(1, d1 + 1)]
        c_theta = math.log(max(abs(v) for v in conjs))
        l_theta = (2.0 / float(d1)) * sum(math.log(abs(sum(float(i * fp[i]) * (v ** (i - 1)) for i in range(1, len(fp))))) for v in conjs)
        vh_ub = 2.0 * math.log(float(d1)) + 2.0 * float(d1 - 1) * c_theta
        _require(l_theta <= vh_ub + 1e-12, f"Vandermonde-Hadamard bound failed at p={p_r1}")
        base_step_r1_verified_p.append(p_r1)

    # 3. Complete 4-property Remark 23.10 audit (`Construction 24.6` degree-1 prime ideal norm `q_p`),
    #    Sylow bottom-heavy vs top-heavy 60-digit outward `mpmath.iv` `RankTwo` comparison, and CM crossover:
    old_dps = iv.dps
    try:
        iv.dps = 60
        ln2_iv = iv.log(iv.mpf(2))

        def _ranktwo_step_2log2m_sq_iv(
            n_base: int,
            q_step: int,
            n_child: int,
            *,
            log_a0_in_iv: object,
            m_tr_base: int = 1,
        ) -> Tuple[float, object]:
            """
            Self-contained 60-digit outward `mpmath.iv` `2 * log2^2 M_peak` bound on a real `RankTwo`
            tower step (`delta = 2 * q_step`), incorporating the full 45-term `c_series`, exact/Cauchy
            `log_c_star`, all `2 <= e <= E_0` polynomial-chaos levels, the manuscript's `Definition 17.7` /
            `Proposition 23.5(a)` `RankTwo_N` `a_0 = C_a Theta_0(N)^4` framework (`instantiated via this
            repository's local Phase-B dyadic Chebyshev derivation max(6, exp(3/16 + c_1)): floor a_0 >= 6
            at N = 1; exp(3/16 + c_1) for N >= 2 from Construction 17.15 Step 3 A_* f(omega_1) = (1/16) * 3 = 3/16
            on Construction 23.4 delta = 4, eta = 1 plus place-uniform Lemma 23.1(a),(e) h <= 2 a g`)
            and subfield `m_tr` propagation, `dyadic Richardson` trace rounding, KKT multi-scale Weyl
            `f`-budget, and explicit post-solve inequality certification (`zero ln M clamps`).
            """
            delta = 2 * q_step
            g_half = delta // 2
            f_r = delta * (delta - 1) // 2
            tau_s = g_half * (delta - g_half)
            nb = max(1, n_base)
            nb_iv = iv.mpf(nb)
            mtr_b = max(1, int(m_tr_base))
            mtr_log_iv = iv.log(iv.mpf(mtr_b)) if mtr_b > 1 else iv.mpf(0)
            eta_iv = iv.mpf(1) / iv.mpf(2 * max(1, n_child))
            e_extra = 4
            E0 = max(20, 2 * math.ceil(Fraction(8, 3) * (tau_s + Fraction(9, 2)) / 2))
            e_list = list(range(2, E0 + 1, 2))

            sf_iv = sum((iv.log(iv.mpf(math.factorial(r))) for r in range(1, delta)), iv.mpf(0))
            lob_iv = iv.mpf("0.5") * sum(
                (
                    iv.mpf(j - 2) * iv.log(iv.mpf(j - 2))
                    + iv.mpf(j) * iv.log(iv.mpf(j))
                    - iv.mpf(2 * (j - 1)) * ln2_iv
                    - iv.mpf(2 * j - 3) * iv.log(iv.mpf(2 * j - 3))
                    for j in range(3, delta + 1)
                ),
                iv.mpf(0),
            )
            # Exact max column product Pi_S(mu) (`Lemma 20.12`):
            best_num, best_den = 1, 1
            for mask in range(1, (1 << delta) - 1):
                ones_v: List[int] = []
                mu_c = 0
                prev_b = 0
                nm, dn = 1, 1
                for i in range(delta - 1, -1, -1):
                    bt = (mask >> i) & 1
                    if bt:
                        ones_v.append(i - mu_c)
                    else:
                        if prev_b:
                            mu_c += 1
                        for vb in ones_v:
                            dab = (mu_c - i) + vb
                            nm *= dab
                            dn *= dab - 1
                    prev_b = bt
                if nm * best_den > best_num * dn:
                    best_num, best_den = nm, dn
            pi_d_iv = iv.log(iv.mpf(best_num)) - iv.log(iv.mpf(best_den))

            def _iv_lse_loc(vs: Sequence[object]) -> object:
                mx_v = iv.mpf(vs[0])
                for x in vs[1:]:
                    xv = iv.mpf(x)
                    if bool(xv.b > mx_v.b):
                        mx_v = xv
                return mx_v + iv.log(sum((iv.exp(iv.mpf(x) - mx_v) for x in vs), iv.mpf(0)))

            def _theta_sq_loc(lmz: object, comp: bool) -> object:
                mult = iv.mpf("2.02") if comp else iv.mpf("1.01")
                xr = iv.log(mult * iv.mpf(4 * nb)) + iv.mpf(lmz)
                xv = xr if bool(xr.a > iv.mpf(1).b) else iv.mpf(1)
                return (iv.mpf(17) / (iv.mpf(2) * iv.pi)) * (nb_iv ** 2) * ((iv.mpf(1) + iv.sqrt(iv.mpf(2) * xv)) ** 2)

            vth_n = iv.mpf("0.5") * iv.log(_theta_sq_loc(iv.log(nb_iv), True)) + mtr_log_iv
            vth_sq = iv.mpf("0.5") * iv.log(_theta_sq_loc(iv.mpf(0), False))
            c_phi = iv.log(iv.mpf(4))
            snap_w = iv.log(iv.mpf(1) + iv.mpf(2) ** -10)

            def _lmw_q(L_val: Fraction | int) -> object:
                Lq = Fraction(L_val) + (delta - 1)
                return lob_iv + iv.mpf(f_r) * (iv.log(iv.mpf(Lq.numerator)) - iv.log(iv.mpf(Lq.denominator))) - sf_iv

            def _z_s2(L_val: Fraction | int) -> object:
                Lf = Fraction(L_val)
                ld_nu = _lmw_q(Lf)
                ld_dnu = ld_nu + sf_iv
                if Lf.numerator.bit_length() - Lf.denominator.bit_length() < 80:
                    cand_pi = (iv.mpf(Lf.numerator) / iv.mpf(Lf.denominator)) * pi_d_iv
                    l_pi = iv.mpf("0.5") * (ld_dnu if bool(ld_dnu.b <= cand_pi.a) else cand_pi)
                else:
                    l_pi = iv.mpf("0.5") * ld_dnu
                return iv.log(iv.mpf("12.04")) + (vth_sq - vth_n) + iv.mpf(2) * ld_nu + l_pi

            cs_cache: Dict[Fraction, object] = {}

            def _c_ser(L_val: Fraction | int) -> object:
                Lf = Fraction(L_val)
                if Lf in cs_cache:
                    return cs_cache[Lf]
                tot = sum(((iv.mpf(2) ** (-j)) * _z_s2(Lf * (2 ** j)) for j in range(45)), iv.mpf(0))
                z45 = _z_s2(Lf * (2 ** 45))
                tail = (iv.mpf(2) ** (-44)) * (z45 + iv.mpf("2.5") * iv.mpf(f_r) * ln2_iv)
                cs_cache[Lf] = iv.mpf(2) * vth_n + c_phi + tot + tail + iv.mpf("1e-9")
                return cs_cache[Lf]

            # KKT tangent-plane concavity certificate for `ln(dim V_lam)` under `f(lam) <= F_iv`:
            t_vec = [float(g * (delta - g)) for g in range(1, delta)]
            b_u = [float(f_r) / sum(t_vec) for _ in range(delta - 1)]
            for _ in range(300):
                ys = [0.0] * delta
                for idx in range(delta - 2, -1, -1):
                    ys[idx] = ys[idx + 1] + b_u[idx]
                gm = [0.0] * (delta - 1)
                for i in range(delta):
                    for j in range(i + 1, delta):
                        inv_d = 1.0 / (ys[i] - ys[j])
                        for g in range(i, j):
                            gm[g] += inv_d
                bn = [b_u[g] * math.sqrt(gm[g] / t_vec[g]) for g in range(delta - 1)]
                tf = sum(t_vec[g] * bn[g] for g in range(delta - 1))
                b_u = [x * (float(f_r) / tf) for x in bn]

            def _weyl_f_cert_iv(F_iv: object) -> object:
                sc_iv = iv.mpf(F_iv) / iv.mpf(f_r)
                w_iv = [iv.mpf(0)] * delta
                for idx in range(delta - 2, -1, -1):
                    w_iv[idx] = w_iv[idx + 1] + iv.mpf((iv.mpf(f"{b_u[idx]:.17g}") * sc_iv).mid)
                g_iv = [iv.mpf(0)] * (delta - 1)
                sln = iv.mpf(0)
                sji = iv.mpf(0)
                for i in range(delta):
                    for j in range(i + 1, delta):
                        wij = w_iv[i] - w_iv[j]
                        sln += iv.log(wij)
                        sji += iv.mpf(j - i) / wij
                        iw = iv.mpf(1) / wij
                        for g in range(i, j):
                            g_iv[g] += iw
                cands = [g_iv[g] / iv.mpf((g + 1) * (delta - (g + 1))) for g in range(delta - 1)]
                mu_mx = cands[0]
                for c_v in cands[1:]:
                    if bool(c_v.b > mu_mx.b):
                        mu_mx = c_v
                return sln - iv.mpf(f_r) + sji + mu_mx * iv.mpf(F_iv) - sf_iv

            half_cmu = {ev: iv.mpf("0.5") * _c_ser(2 * ev) for ev in e_list}
            lw_iv: Dict[Tuple[int, int], object] = {}
            cs_lse = []
            max_eg = 2 * tau_s + e_extra
            dp = [[0] * (max_eg + 1) for _ in range(delta + 1)]
            dp[0][0] = 1
            for r0 in range(1, delta + 1):
                rw = dp[r0 - 1][:]
                for si in range(r0, max_eg + 1):
                    rw[si] += rw[si - r0]
                dp[r0] = rw
            max_np = 1
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_extra
                max_np = max(max_np, sum(dp[g][ev] for ev in range(0, eg, 2)))
                dv = g * g
                cst = [iv.mpf(tg) * ln2_iv]
                for ev in e_list:
                    mv = ev // 2
                    rk_q = Fraction(math.comb(dv + mv, mv) * (dv + 2 * mv), dv + mv)
                    lrk_q = iv.log(iv.mpf(rk_q.numerator)) - iv.log(iv.mpf(rk_q.denominator))
                    lrk = (iv.mpf(ev) * ln2_iv) if bool((iv.mpf(ev) * ln2_iv).b < lrk_q.a) else lrk_q
                    lbin = iv.log(iv.mpf(math.comb(tg + ev - 1, ev)))
                    lw_iv[(g, ev)] = snap_w + iv.mpf(tg) * ln2_iv + lbin + lrk + iv.mpf("0.5") * iv.mpf(ev) * iv.log(iv.mpf(ev)) + half_cmu[ev]
                    if ev < eg:
                        cst.append(iv.mpf(tg) * ln2_iv + lbin + iv.mpf("0.5") * lrk)
                cs_lse.append(_iv_lse_loc(cst))
            log_c_star = cs_lse[0]
            for cv in cs_lse[1:]:
                if bool(cv.b > log_c_star.b):
                    log_c_star = cv

            ln6_iv = iv.log(iv.mpf(6))
            a0_in = iv.mpf(log_a0_in_iv)
            log_a0 = ln6_iv if (nb == 1 and bool(a0_in.b <= ln6_iv.b)) else ((a0_in if bool(a0_in.b > ln6_iv.b) else ln6_iv) + snap_w)
            c1_iv = _c_ser(1)
            sub_iv = iv.mpf(delta - 1) * iv.log(iv.mpf(16))
            a_ups = iv.mpf("1.5") * (iv.mpf(256) / iv.mpf(127)) * (iv.mpf(1) + iv.mpf(225) / iv.mpf(256))
            norm_c = (iv.mpf(4) / iv.mpf(3)) * iv.mpf("1.016") * iv.mpf("32.04")
            b_num = iv.mpf(256) / (iv.pi * ((iv.mpf(9) / iv.mpf(16)) / (iv.mpf(1) + iv.mpf(225) / iv.mpf(256)) * (iv.mpf(2) / iv.mpf(3))))
            t_kap = ((iv.mpf(1) / iv.mpf(12)) ** (iv.mpf(1) / nb_iv)) / (iv.mpf(12) * iv.sqrt(iv.mpf(2)))
            lgd_map = {
                g: sum((iv.log(iv.mpf(math.factorial(i + delta - g - 1))) - iv.log(iv.mpf(math.factorial(i - 1))) for i in range(1, g + 1)), iv.mpf(0))
                for g in range(1, g_half + 1)
            }

            def _snap_even_dyadic_int(lm_iv: object) -> int:
                log2_b = float((iv.mpf(lm_iv) / ln2_iv).b)
                if log2_b < 11.0:
                    cand = 2 * max(1, int(math.ceil(0.5 * (2.0 ** max(0.0, log2_b)))))
                    if bool(iv.log(iv.mpf(cand)).a < iv.mpf(lm_iv).b):
                        cand += 2
                    return cand
                e_sh = int(math.floor(log2_b)) - 10
                m_mt = int(math.ceil(2.0 ** (log2_b - float(e_sh))))
                if m_mt >= 2048:
                    m_mt, e_sh = 1024, e_sh + 1
                if m_mt < 1024:
                    m_mt = 1024
                cand = m_mt << e_sh
                if bool(iv.log(iv.mpf(cand)).a < iv.mpf(lm_iv).b):
                    cand = (m_mt + 1) << e_sh
                return cand

            def _bump_even_dyadic_int(m_int: int) -> int:
                if m_int < 2048:
                    return m_int + 2
                eb = m_int.bit_length() - 11
                return m_int + (1 << eb)

            M_cur = max(256, 32 * tau_s)
            cq = iv.mpf(0)
            lm_lin = iv.mpf(0)
            d_adm = 1
            for _ in range(24):
                prev_M = M_cur
                cM = _c_ser(M_cur)
                a_star = eta_iv / iv.mpf(4 * tau_s)
                d_adm = int(math.ceil(float((iv.mpf("0.5") + (iv.mpf(2) * cM + c1_iv + iv.log(iv.mpf(16)) + iv.mpf(3)) / a_star).b))) + 1
                M_eff = M_cur + 2 * d_adm
                D_s2_int = max(4 * tau_s * M_eff, 2 * ((4 * tau_s * M_eff + 2 * (delta - 1) - 1) // (2 * (delta - 1))))
                F_xi = D_s2_int * tau_s
                ld_d_f = _weyl_f_cert_iv(iv.mpf(F_xi))
                ld_d_w = _lmw_q(D_s2_int)
                ld_d = ld_d_w if bool(ld_d_w.b <= ld_d_f.a) else ld_d_f
                ld_2d_f = _weyl_f_cert_iv(iv.mpf(2 * F_xi))
                ld_2d_w = _lmw_q(2 * D_s2_int)
                ld_2d = ld_2d_w if bool(ld_2d_w.b <= ld_2d_f.a) else ld_2d_f
                lnz_p = iv.log(iv.mpf(4)) + iv.mpf(2) * ld_2d + iv.log(iv.mpf(max_np))
                lnz_x = iv.log(iv.mpf(4)) + iv.mpf(2) * ld_d
                l_th = mtr_log_iv + iv.mpf("0.5") * iv.log(_theta_sq_loc(lnz_p, True)) + snap_w
                l_ns = iv.log(iv.mpf(8693)) + iv.mpf(2) * log_c_star + iv.log(iv.log(iv.mpf(16 * nb)) + lnz_p) + snap_w
                m0 = iv.log(iv.mpf(8 * nb)) + lnz_p + l_ns
                req_ns = iv.mpf(2 * tau_s + 6) * ln2_iv + iv.log(m0)
                if bool(req_ns.b > l_ns.a):
                    l_ns = req_ns + snap_w
                    m0 = iv.log(iv.mpf(8 * nb)) + lnz_p + l_ns
                l_gk_r = _iv_lse_loc([iv.log(iv.mpf("36.1")) + l_ns, iv.mpf(0)])
                l_gk = _iv_lse_loc([iv.log(iv.mpf("140.5") * m0) + iv.mpf(2 * tau_s) * ln2_iv + l_ns, iv.mpf(0)]) + snap_w
                x_xi = iv.log(iv.mpf("32.32") * nb_iv) + lnz_x
                b1_tx = iv.log(iv.mpf(2048 * nb * nb) / (iv.mpf(81) / iv.mpf(16))) + l_gk_r
                b2_tx = iv.log((iv.mpf(128) / (iv.mpf(2) * iv.pi)) * (nb_iv ** 2) * ((iv.mpf(1) + iv.sqrt(iv.mpf(2) * x_xi)) ** 2)) + iv.mpf(2 * tau_s) * ln2_iv + l_gk
                l_txi = iv.mpf("0.5") * (b1_tx if bool(b1_tx.b > b2_tx.b) else b2_tx) + snap_w
                vth_chi = iv.mpf("0.5") * iv.log(_theta_sq_loc(lnz_x, True)) + mtr_log_iv
                log2_e2k = max(15, 2 * tau_s)
                for _ in range(18):
                    prev_k = log2_e2k
                    l_e2k = iv.mpf(log2_e2k) * ln2_iv
                    l_r = iv.mpf(int(math.ceil(float(((iv.log(iv.mpf("1.016") * (iv.mpf(4) / iv.mpf(3)) * a_ups) + iv.mpf(2 * tau_s) * ln2_iv + iv.mpf(2) * l_th + log_a0 + l_e2k) / ln2_iv).b)))) * ln2_iv
                    for _ in range(6):
                        cq = iv.log(norm_c) + l_th + _iv_lse_loc([iv.log(iv.mpf(128)) + l_gk, iv.log(a_ups) + log_a0 + l_e2k + l_r + iv.mpf(2) * l_txi]) + snap_w
                        req_r = iv.mpf(tau_s) * ln2_iv + vth_chi + iv.mpf("0.5") * cq - iv.log(iv.mpf("0.1875")) - l_txi - iv.mpf("0.5") * (iv.log(iv.mpf(32)) + l_th)
                        req_kp = iv.log((iv.mpf(2) / iv.mpf(3)) / (iv.mpf(1) + iv.mpf(225) / iv.mpf(256))) + l_e2k - iv.mpf(2) * l_txi
                        mx_r = req_r if bool(req_r.b >= req_kp.b) else req_kp
                        if bool(mx_r.b > l_r.a):
                            l_r = iv.mpf(int(math.ceil(float((mx_r / ln2_iv).b)))) * ln2_iv
                    cq = iv.log(norm_c) + l_th + _iv_lse_loc([iv.log(iv.mpf(128)) + l_gk, iv.log(a_ups) + log_a0 + l_e2k + l_r + iv.mpf(2) * l_txi]) + snap_w
                    e2k_r = (iv.log((b_num + iv.mpf("0.5")) * (nb_iv ** 2)) + l_r - iv.mpf(2) * iv.log(t_kap) + iv.mpf(2) * iv.log(iv.mpf(24)) / nb_iv) / iv.mpf(3)
                    e2k_f2 = -iv.log(t_kap) + iv.log(iv.mpf(24)) / nb_iv + iv.mpf("0.01")
                    e2k_mx = e2k_r if bool(e2k_r.b >= e2k_f2.b) else e2k_f2
                    log2_e2k = max(15, int(math.ceil(float((e2k_mx / ln2_iv).b))))
                    if log2_e2k == prev_k:
                        break
                D_s2_int = max(4 * tau_s * M_eff, 2 * ((4 * tau_s * M_eff + 2 * (delta - 1) - 1) // (2 * (delta - 1))))
                cDs2 = _c_ser(D_s2_int)
                lm_lin = iv.log(iv.mpf(16 * tau_s) / eta_iv) + iv.log(cDs2 + c1_iv + cq + iv.mpf(4) + sub_iv)
                lm_need = lm_lin
                for g in range(1, g_half + 1):
                    tg = g * (delta - g)
                    eg = 2 * tg + e_extra
                    lgd = lgd_map[g]
                    for ev in e_list:
                        pinv = Fraction(ev, 2) - (tg if ev >= eg else 0)
                        if pinv > 0:
                            ext = (iv.log(iv.mpf("2.01")) - lgd) if ev >= eg else iv.mpf(0)
                            cand_m = (lw_iv[(g, ev)] + ext + iv.mpf("0.5") * c_phi + cq + iv.mpf("0.02") + iv.log(iv.mpf(4))) / (iv.mpf(pinv.numerator) / iv.mpf(pinv.denominator))
                            if bool(cand_m.b > lm_need.b):
                                lm_need = cand_m
                M_next = _snap_even_dyadic_int(lm_need)
                tgt_rhs = -cq - iv.mpf("0.02") - iv.log(iv.mpf(4))
                for _ in range(8):
                    lm_try = iv.log(iv.mpf(M_next))
                    all_ok = bool(lm_try.a >= lm_lin.b)
                    if all_ok:
                        for g in range(1, g_half + 1):
                            tg = g * (delta - g)
                            eg = 2 * tg + e_extra
                            lgd = lgd_map[g]
                            ts_g = [
                                lw_iv[(g, ev)] + ((iv.log(iv.mpf("2.01")) - lgd) if ev >= eg else iv.mpf(0))
                                + iv.mpf("0.5") * c_phi - (iv.mpf(ev) / iv.mpf(2) - iv.mpf(tg if ev >= eg else 0)) * lm_try
                                for ev in e_list
                            ]
                            if not bool(_iv_lse_loc(ts_g).b <= tgt_rhs.a):
                                all_ok = False
                                break
                    if all_ok:
                        break
                    M_next = _bump_even_dyadic_int(M_next)
                M_cur = M_next
                if M_cur == prev_M:
                    break

            # Explicit post-solve 60-digit `mpmath.iv` certification (`zero uncertified outputs`):
            log_M_fin = iv.log(iv.mpf(M_cur))
            cM_f = _c_ser(M_cur)
            d_adm_f = int(math.ceil(float((iv.mpf("0.5") + (iv.mpf(2) * cM_f + c1_iv + iv.log(iv.mpf(16)) + iv.mpf(3)) / (eta_iv / iv.mpf(4 * tau_s))).b))) + 1
            M_eff_f = M_cur + 2 * d_adm_f
            D_s2_fin = max(4 * tau_s * M_eff_f, 2 * ((4 * tau_s * M_eff_f + 2 * (delta - 1) - 1) // (2 * (delta - 1))))
            cDs2_fin = _c_ser(D_s2_fin)
            lm_lin_fin = iv.log(iv.mpf(16 * tau_s) / eta_iv) + iv.log(cDs2_fin + c1_iv + cq + iv.mpf(4) + sub_iv)
            _require(bool(log_M_fin.a >= lm_lin_fin.b), f"RankTwo linear M check failed at n_base={nb}, q={q_step}")
            tgt_fin = -cq - iv.mpf("0.02") - iv.log(iv.mpf(4))
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_extra
                lgd = lgd_map[g]
                ts_fin = [
                    lw_iv[(g, ev)] + ((iv.log(iv.mpf("2.01")) - lgd) if ev >= eg else iv.mpf(0))
                    + iv.mpf("0.5") * c_phi - (iv.mpf(ev) / iv.mpf(2) - iv.mpf(tg if ev >= eg else 0)) * log_M_fin
                    for ev in e_list
                ]
                _require(bool(_iv_lse_loc(ts_fin).b <= tgt_fin.a), f"RankTwo Regime-I check failed at g={g}, n_base={nb}, q={q_step}")

            F_c3b = 2 * D_s2_fin * tau_s
            F_c4 = 4 * tau_s * (delta - 1) * M_eff_f
            w_c3b_f = _weyl_f_cert_iv(iv.mpf(F_c3b))
            w_c3b_w = _lmw_q(2 * D_s2_fin)
            w_c3b = w_c3b_w if bool(w_c3b_w.b <= w_c3b_f.a) else w_c3b_f
            w_c4 = _weyl_f_cert_iv(iv.mpf(F_c4))
            w_mx = w_c3b if bool(w_c3b.b >= w_c4.b) else w_c4
            log2_m_s = iv.log(nb_iv) / ln2_iv + w_mx / ln2_iv
            return _iv_ceil_dec(iv.mpf(2) * (log2_m_s ** 2), 2), c1_iv

        def _eval_tower_two_log2m_sq_iv(steps_list: Sequence[int], m_tr_sub: int) -> Tuple[float, float]:
            cur_nb = 1
            cur_la0 = iv.log(iv.mpf(6))
            vals: List[float] = []
            for d_st in steps_list:
                nc = cur_nb * d_st
                mtr_here = 1 if cur_nb == 1 else m_tr_sub
                val_st, c1_st = _ranktwo_step_2log2m_sq_iv(
                    cur_nb, d_st, nc, log_a0_in_iv=cur_la0, m_tr_base=mtr_here
                )
                vals.append(val_st)
                poly_a0 = iv.log(iv.mpf(64) * (iv.mpf(nc) ** 3) * iv.mpf(d_st * d_st))
                prop23_a0 = iv.mpf("0.1875") + c1_st
                cur_la0 = prop23_a0 if bool(prop23_a0.b >= poly_a0.b) else poly_a0
                cur_nb = nc
            return vals[0], max(vals)

        sylow_ordering_comparisons: List[Dict[str, object]] = []
        for m_ord, n_real_tot, q_p, bot_steps, top_steps in (
            (625, 250, 5, (5, 5, 5, 2), (2, 5, 5, 5)),
            (769, 384, 3, (3, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2, 3)),
            (864, 144, 3, (3, 3, 2, 2, 2, 2), (2, 2, 2, 2, 3, 3)),
        ):
            mtr_f = exact_codifferent_m_tr_real_cyclotomic(m_ord)
            bot_n0_ub, bot_max_ub = _eval_tower_two_log2m_sq_iv(bot_steps, mtr_f)
            _, top_max_ub = _eval_tower_two_log2m_sq_iv(top_steps, mtr_f)
            _require(bot_n0_ub <= bot_max_ub < top_max_ub, f"Expected Sylow bottom-heavy < top-heavy at m={m_ord}")
            sylow_ordering_comparisons.append({
                "conductor_m": m_ord,
                "real_degree_N": n_real_tot,
                "q_max": q_p,
                "m_tr_real": mtr_f,
                "construction_24_6_min_prime_norm_q_p": minimal_degree1_prime_norm_cyclotomic_real(m_ord),
                "sylow_step_ordering_algebraic_status": "[Proved]",
                "tower_gate_bound_evidence_status": (
                    "[Conditional: Remark 23.10 non-dyadic cyclotomic Lemma 23.1(c),(e) unit-regulator clearing "
                    "and Construction 24.6 degree-1 prime-ideal norm q_p]"
                ),
                "bottom_heavy_N0_1_two_log2_M_sq_ub": bot_n0_ub,
                "bottom_heavy_full_tower_max_two_log2_M_sq_ub": bot_max_ub,
                "top_heavy_two_log2_M_sq_ub": top_max_ub,
                "top_over_bottom_ratio": _est_dec(top_max_ub / bot_n0_ub, 2),
                "top_over_bottom_full_tower_ratio": _est_dec(top_max_ub / bot_max_ub, 2),
            })
    finally:
        iv.dps = old_dps

    tower_summary_rows = [
        {"family": "Q(zeta_512) (2^9)", "degree_n": 256, "q_max": 2, "delta_step": 4, "f_step": 6, "min_prime_norm_q_p": 2, "part3_regime": "[Proved] Quasi-polynomial real O_E subroutine (RankTwo f_step=6 > conditional CM f_top=2 at k=2; top-level dominates for k>=3)"},
        {"family": "Q(zeta_729) (3^6)", "degree_n": 486, "q_max": 3, "delta_step": 6, "f_step": 15, "min_prime_norm_q_p": 3, "part3_regime": "[Conditional: Remark 23.10] Quasi-polynomial (RankTwo > conditional CM f_top for k<=4; top-level dominates for k>=5)"},
        {"family": "Q(zeta_625) (5^4)", "degree_n": 500, "q_max": 5, "delta_step": 10, "f_step": 45, "min_prime_norm_q_p": 5, "part3_regime": "[Conditional: Remark 23.10] Quasi-polynomial (RankTwo > conditional CM f_top for k<=7; top-level dominates for k>=8)"},
        {"family": "Q(zeta_343) (7^3)", "degree_n": 294, "q_max": 7, "delta_step": 14, "f_step": 91, "min_prime_norm_q_p": 7, "part3_regime": "[Conditional: Remark 23.10] Quasi-polynomial (RankTwo > conditional CM f_top for k<=9)"},
        {"family": "Q(zeta_257) (Fermat prime)", "degree_n": 256, "q_max": 2, "delta_step": 4, "f_step": 6, "min_prime_norm_q_p": 257, "part3_regime": "[Conditional: Remark 23.10] Quasi-polynomial (smooth p-1)"},
        {"family": "Q(zeta_769) (Pierpont 3*2^8+1)", "degree_n": 768, "q_max": 3, "delta_step": 6, "f_step": 15, "min_prime_norm_q_p": 769, "part3_regime": "[Conditional: Remark 23.10] Quasi-polynomial (Sylow bottom-heavy 2.69x full-tower gain)"},
        {"family": "Q(zeta_864) (composite 2^5*3^3)", "degree_n": 288, "q_max": 3, "delta_step": 6, "f_step": 15, "min_prime_norm_q_p": minimal_degree1_prime_norm_cyclotomic_real(864), "part3_regime": "[Conditional: Remark 23.10] Quasi-polynomial (m_tr=3; Sylow 1.21x full-tower / 2.76x base-step gain)"},
        {"family": "Q(zeta_503) (safe prime 2*251+1)", "degree_n": 502, "q_max": 251, "delta_step": 502, "f_step": 125751, "min_prime_norm_q_p": 503, "part3_regime": "Super-exponential Part 3 ([Conditional: Remark 23.10]); [Proved] QP Part 4 Ideal-SVP"},
        {"family": "Q(sqrt p_1,...,sqrt p_8) (abelian real)", "degree_n": 256, "q_max": 2, "delta_step": 4, "f_step": 6, "min_prime_norm_q_p": "field_dependent (e.g. 2 inert when p_i === 5 mod 8)", "part3_regime": "Unknown (unestablished Lemma 23.1(c),(e) unit-regulator growth Omega(ln p_i) and split-prime norms q_p); [Proved] 2^{O(log_2^2 n)} Part 4 Ideal-SVP"},
    ]

    # 4. Sylvester signature & Proposition 30.5 U_* characterization on radical extensions & S_5:
    rng = np.random.default_rng(20261127)
    sylvester_checks: List[Dict[str, object]] = []
    for label, poly_l2h, r1_e, r2_e in (
        ("Q(2^(1/3))", [-2, 0, 0, 1], 1, 1),
        ("Q(2^(1/4))", [-2, 0, 0, 0, 1], 2, 1),
        ("NTRU_Prime_p7", [-1, -1, 0, 0, 0, 0, 0, 1], 1, 3),
    ):
        n_d = len(poly_l2h) - 1
        rts = np.roots(list(reversed(poly_l2h)))
        min_neg = n_d
        for _ in range(16):
            cf = rng.integers(-5, 6, size=n_d).astype(np.float64)
            if np.all(cf == 0):
                cf[0] = 1.0
            th_v = sum(cf[k] * (rts ** k) for k in range(n_d))
            b_m = np.array([[float(np.sum(th_v * (rts ** (i + j))).real) for j in range(n_d)] for i in range(n_d)])
            ev = np.linalg.eigvalsh(b_m)
            min_neg = min(min_neg, int(np.sum(ev < -1e-7)))
        _require(min_neg >= r2_e, f"Sylvester negative eigenvalue bound failed on {label}")
        sylvester_checks.append({"field": label, "signature": [r1_e, r2_e], "min_negative_eigenvalues_observed": min_neg})

    prop30_5_rows: List[Dict[str, object]] = []
    for d in (3, 4, 5, 7, 8):
        p_rad = 3 if (d % 2 == 0) else 2
        units = [u for u in range(1, d) if math.gcd(u, d) == 1]
        g_rad = [tuple((u * x + b) % d for x in range(d)) for b in range(d) for u in units]
        h_rad = {tuple((u * x) % d for x in range(d)) for u in units}
        c_rad = tuple((-x) % d for x in range(d))
        res_r = _solve_prop30_5_subgroup_exact(g_rad, h_rad, c_rad)
        res_r["family"] = f"Radical Q({p_rad}^(1/{d}))"
        prop30_5_rows.append(res_r)
    _require(prop30_5_rows[-1]["n_K_star"] == 16, "Expected n_{K_*} = 16 < 32 on Q(3^(1/8))")

    g_s5 = list(permutations(range(5)))
    h_s5 = {p for p in g_s5 if p[0] == 0}
    c_s5 = (1, 0, 3, 2, 4)  # r_2 = 2 double transposition in A_5
    res_s5 = _solve_prop30_5_subgroup_exact(g_s5, h_s5, c_s5)
    _require(res_s5["n_K_star"] == 120, "Expected factorial n_{K_*} = 120 on S_5")
    res_s5["family"] = "Generic S_5 (r_2 = 2)"
    prop30_5_rows.append(res_s5)

    # 5. Cross-verify trinomial discriminant against exact Fraction Sylvester resultant on p in (3, 5, 7, 11),
    #    then certify all six standardized NTRU Prime parameter primes:
    for p_small in (3, 5, 7, 11):
        d_sylv = _exact_sylvester_disc_trinomial(p_small)
        d_swan = ((-1) ** ((p_small - 1) // 2)) * ((p_small ** p_small) - ((p_small - 1) ** (p_small - 1)))
        _require(d_sylv == d_swan, f"Sylvester disc {d_sylv} != Swan trinomial disc {d_swan} at p={p_small}")
    ntru_prime_rows = [_certify_ntru_prime_galois_sp(p_ntru) for p_ntru in (653, 761, 857, 953, 1019, 1277)]

    return {
        "codifferent_m_tr_exact": mtr_checks,
        "chebyshev_cond1_identities_verified_p": [3, 5, 7],
        "base_step_r1_cond1_verified_p": base_step_r1_verified_p,
        "sylow_bottom_heavy_ordering_iv60": sylow_ordering_comparisons,
        "tower_splitting_thresholds": tower_summary_rows,
        "sylvester_trace_signature_obstruction": sylvester_checks,
        "prop30_5_minimal_overfield_group_checks": prop30_5_rows,
        "ntru_prime_galois_sp_certificates": ntru_prime_rows,
    }


# =============================================================================
# 3. HQC-128/192/256 & Finite-Field Code-Based Cryptography Barriers
# =============================================================================


HQC_PARAMS: Tuple[Dict[str, int], ...] = (
    {"sec_level": 128, "n": 17669, "w": 66, "w_r": 75, "w_e": 75},
    {"sec_level": 192, "n": 35851, "w": 100, "w_r": 114, "w_e": 114},
    {"sec_level": 256, "n": 57637, "w": 131, "w_r": 149, "w_e": 149},
)


def _gf2_rank(rows_np: np.ndarray) -> int:
    mat = (rows_np.copy() & 1).astype(np.uint8)
    nrows, ncols = mat.shape
    piv = 0
    for c in range(ncols):
        if piv >= nrows:
            break
        nz = np.flatnonzero(mat[piv:, c])
        if nz.size == 0:
            continue
        r_hit = piv + int(nz[0])
        if r_hit != piv:
            mat[[piv, r_hit]] = mat[[r_hit, piv]]
        below = np.flatnonzero(mat[piv + 1 :, c]) + (piv + 1)
        if below.size > 0:
            mat[below] ^= mat[piv]
        piv += 1
    return piv


def _mod_inv_mat(mat: np.ndarray, p: int) -> Optional[np.ndarray]:
    n = int(mat.shape[0])
    aug = np.zeros((n, 2 * n), dtype=np.int64)
    aug[:, :n] = mat % p
    for i in range(n):
        aug[i, n + i] = 1
    for col in range(n):
        found = -1
        for r in range(col, n):
            if aug[r, col] % p != 0:
                found = r
                break
        if found == -1:
            return None
        if found != col:
            aug[[col, found]] = aug[[found, col]]
        inv_p = pow(int(aug[col, col]), p - 2, p)
        aug[col] = (aug[col] * inv_p) % p
        for r in range(n):
            if r != col and aug[r, col] != 0:
                f_v = int(aug[r, col])
                aug[r] = (aug[r] - f_v * aug[col]) % p
    return aug[:, n:]


def certify_radial_banaszczyk_t0_iv_interval(n_dim: int, rhs: Fraction = Fraction(3, 2)) -> object:
    """
    60-digit outward `mpmath.iv` interval enclosure of the radial Banaszczyk transference constant `t_0(n)`
    for power-of-two cyclotomic ideals (`Lemma A.2(b)` with `A = I_n`, `c = t_0 sqrt(2 pi / n) > 1`):
      `beta = (c^2 exp(1 - c^2))^{n/2} <= (rhs - 1) / rhs` (`= 1/3` for `rhs = 3/2`),
    guaranteeing `rho_{lambda_1 / t_0}(Lambda) <= rhs` (`(12.2)`).
    """
    _require(n_dim >= 2 and (n_dim & (n_dim - 1)) == 0, f"Expected power-of-two n_dim >= 2, got {n_dim}")
    rhs_q = Fraction(rhs)
    _require(rhs_q > 1, f"Expected rhs > 1, got {rhs_q}")
    old_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    try:
        iv.dps = 60
        mpmath.mp.dps = 60
        rhs_iv = iv.mpf(rhs_q.numerator) / iv.mpf(rhs_q.denominator)
        beta_target = (rhs_iv - iv.mpf(1)) / rhs_iv
        half_n = n_dim // 2
        lo_c2 = iv.mpf("1.000001")
        hi_c2 = iv.mpf("20.0")
        for _ in range(100):
            mid_mpf = (mpmath.mpf(lo_c2.a) + mpmath.mpf(hi_c2.b)) / 2
            c2_iv = iv.mpf(mid_mpf)
            beta_iv = (c2_iv * iv.exp(iv.mpf(1) - c2_iv)) ** half_n
            if bool(beta_iv.b <= beta_target.a):
                hi_c2 = c2_iv
            else:
                lo_c2 = c2_iv
        beta_cert = (hi_c2 * iv.exp(iv.mpf(1) - hi_c2)) ** half_n
        _require(bool(hi_c2.a > iv.mpf(1).b), "Expected certified c^2 > 1 in Lemma A.2(b)")
        _require(bool(beta_cert.b <= beta_target.a), "Outward interval certification of beta <= (rhs-1)/rhs failed")
        return iv.sqrt(hi_c2 * iv.mpf(n_dim) / (iv.mpf(2) * iv.pi))
    finally:
        iv.dps, mpmath.mp.dps = old_dps, old_mp_dps


def certify_radial_banaszczyk_t0_iv(n_dim: int, rhs: Fraction = Fraction(3, 2)) -> float:
    """Return an outward-certified Python `float` upper bound on `t_0(n_dim)`."""
    return _iv_upper_float(certify_radial_banaszczyk_t0_iv_interval(n_dim, rhs=Fraction(rhs)))


def certify_discrete_lee_gv_density_iv(p_mod: int, rate: float = 0.5) -> float:
    """
    60-digit `mpmath.iv` computation of the exact discrete Lee-metric Gilbert-Varshamov
    per-coordinate distance density `d_bar_GV(p, R)` over `Z/pZ` (odd `p >= 3`), solving
      `inf_{lam > 0} [ln Z_p(lam) + lam * d_bar] = (1 - R) * ln p`,
    where `Z_p(lam) = 1 + 2 sum_{j=1}^{(p-1)/2} exp(-lam * j) = (1 + e^{-lam} - 2 e^{-lam (p+1)/2}) / (1 - e^{-lam})`.
    At `d_bar = -Z_p'(lam) / Z_p(lam)`, the Legendre entropy `H_Lee(d_bar) = ln Z_p(lam) + lam * d_bar`
    is strictly increasing in `d_bar` (`strictly decreasing in lam > 0`).
    """
    _require(p_mod >= 3 and p_mod % 2 == 1, f"Expected odd modulus p >= 3, got {p_mod}")
    _require(0.0 < rate < 1.0, f"Expected 0 < rate < 1, got {rate}")
    old_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    try:
        iv.dps = 60
        mpmath.mp.dps = 60
        target_ent = (iv.mpf(1) - iv.mpf(str(rate))) * iv.log(iv.mpf(p_mod))
        m_half = (p_mod - 1) // 2

        def _ent_and_mean(lam_iv: object) -> Tuple[object, object]:
            el = iv.exp(-lam_iv)
            om = iv.mpf(1) - el
            em1 = iv.exp(-lam_iv * iv.mpf(m_half + 1))
            z_iv = (iv.mpf(1) + el - iv.mpf(2) * em1) / om
            # Exact derivative sum_{j=1}^m j e^{-lam j} = (e^{-lam} - (m+1) e^{-lam(m+1)} + m e^{-lam(m+2)}) / (1 - e^{-lam})^2
            num_d = el - iv.mpf(m_half + 1) * em1 + iv.mpf(m_half) * em1 * el
            mean_iv = (iv.mpf(2) * num_d / (om * om)) / z_iv
            ent_iv = iv.log(z_iv) + lam_iv * mean_iv
            return ent_iv, mean_iv

        lo_l = iv.mpf("1e-7")
        hi_l = iv.mpf("2.0")
        for _ in range(90):
            mid_mpf = (mpmath.mpf(lo_l.a) + mpmath.mpf(hi_l.b)) / 2
            mid_iv = iv.mpf(mid_mpf)
            ent_m, _ = _ent_and_mean(mid_iv)
            # As lam increases, mean_iv and ent_iv strictly decrease:
            if bool(ent_m.a > target_ent.b):
                lo_l = mid_iv
            else:
                hi_l = mid_iv
        _, mean_lo = _ent_and_mean(hi_l)
        return _iv_lower_float(mean_lo)
    finally:
        iv.dps, mpmath.mp.dps = old_dps, old_mp_dps


def verify_hqc_and_code_based_barriers() -> Dict[str, object]:
    """
    Verify all quantitative HQC-128/192/256 & code-based barriers:
      - Ring primitivity (`ord_n(2) == n - 1`), `q_max in {631, 239, 1601}`, Construction-A `q = 2` slope inversion
        (`sqrt(2w + 1) in {11.53, 14.18, 16.22}` vs `sqrt(2)`, canonical GM `~ 1.2354 * sqrt(w)`);
      - Characteristic-2 CM-norm folding `N^+(y) = y(X) y(X^{-1})` (`19.24% / 21.22% / 22.31% > 11.00%` GV bound,
        exact crossover `c_* = 0.352514`, `2^{+3632..+15303}` spurious solutions, exact `w = 3` identity);
      - `2^r`-tower hypergeometric Krawtchouk decay `K_w(n/d; n) / binom(n, w)` (`9.09e-21` at `n=16384, d=4, w=66`)
        & Boolean degree-`<= m` Prange explosion (`132.4 -> 3643.3 -> 73867.5 -> 1160804.0` bits);
      - Walsh-Hadamard uncomputation statevector check & Krawtchouk/DQI semicircle barrier `0.4390 N / 0.4350 N`;
      - Signed-hypercube coset erasure `L_s == D_{(s,0)} L_0` & `Theorem 40.3(b)` odd-prime separability `u = n - 1 = 17,668`;
      - Survey of `BIKE`, `Classic McEliece`, `Wave`, `LESS` (`Corollary 42.6` vs `F_127^x` monomial LCD-to-self-dual
        counterexample), `MEDS`, `RYDE/RQC`, `CROSS`, and `FuLeeca`.
    """
    euler_gamma = 0.5772156649015329
    c_nd_asymp = math.exp(0.5 * (1.0 - euler_gamma))
    gv_half = h2_inverse(0.5)
    c_star_exact = math.sqrt(-0.5 * math.log(1.0 - 2.0 * gv_half))
    _require(abs(c_star_exact - 0.352514) < 2e-6, f"Unexpected c_star_exact: {c_star_exact}")

    # Exact w = 3 without-replacement formula check on n_toy = 31:
    n_toy = 31
    odd_hits = 0
    tot_tr = 0
    for a_i in range(n_toy):
        for b_i in range(a_i + 1, n_toy):
            for c_i in range(b_i + 1, n_toy):
                tot_tr += 1
                cnt1 = 0
                for u_i, v_i in ((a_i, b_i), (a_i, c_i), (b_i, c_i)):
                    d = (u_i - v_i) % n_toy
                    if min(d, n_toy - d) == 1:
                        cnt1 ^= 1
                odd_hits += cnt1
    _require(abs(odd_hits / tot_tr - 6.0 * (n_toy - 4) / ((n_toy - 1) * (n_toy - 2))) < 1e-15, "w=3 formula mismatch")

    rng_py = random.Random(20261128)
    hqc_rows: List[Dict[str, object]] = []
    for p in HQC_PARAMS:
        n = p["n"]
        w = p["w"]
        _require(is_prime(n) and multiplicative_order_mod(2, n) == n - 1, f"HQC n={n} primitivity failed")
        q_max = max(prime_factorization((n - 1) // 2).keys())
        m_orb = (n - 1) // 2
        p_odd_iid = 0.5 * (1.0 - (1.0 - 2.0 / m_orb) ** math.comb(w, 2))
        w_round = int(math.floor(m_orb * p_odd_iid + 0.5))
        spurious_log2 = 2.0 * log2_binom(m_orb, w_round) - m_orb

        gm_ratios = []
        for _ in range(10):
            x = np.zeros(n, dtype=np.float64)
            y = np.zeros(n, dtype=np.float64)
            x[rng_py.sample(range(n), w)] = 1.0
            y[rng_py.sample(range(n), w)] = 1.0
            sq = np.abs(np.fft.fft(x)[1:]) ** 2 + np.abs(np.fft.fft(y)[1:]) ** 2
            gm_ratios.append(math.exp(0.5 * float(np.mean(np.log(sq)))) / math.sqrt(float(w)))

        hqc_rows.append({
            "name": f"HQC-{p['sec_level']}",
            "n": n,
            "w": w,
            "ord_n_2": n - 1,
            "q_max_subfield_step": q_max,
            "delta_step": 2 * q_max,
            "lifted_secret_l2_sqrt_2wp1": _est_dec(math.sqrt(2.0 * w + 1.0), 2),
            "ambient_k2_det_sqrt2": _est_dec(math.sqrt(2.0), 4),
            "canonical_gm_over_sqrt_w_emp": _est_dec(float(np.mean(gm_ratios)), 4),
            "cm_norm_orbit_density_pct": _est_dec(100.0 * p_odd_iid, 2),
            "gv_rate_half_pct": _est_dec(100.0 * gv_half, 2),
            "cm_norm_log2_spurious_solutions": _est_dec(spurious_log2, 1),
        })

    # 2^r-tower exact hypergeometric Krawtchouk bias at n = 16384, w = 66:
    n_pow2, w_pow2 = 16384, 66
    denom_k = math.comb(n_pow2, w_pow2)
    kraw_biases: Dict[str, Dict[str, float]] = {}
    for d_b in (4, 8, 16, 32):
        bsz = n_pow2 // d_b
        num_k = sum(
            ((-1) ** (j & 1)) * math.comb(bsz, j) * math.comb(n_pow2 - bsz, w_pow2 - j)
            for j in range(w_pow2 + 1)
        )
        bias_h = float(num_k) / float(denom_k)
        kraw_biases[f"d={d_b}"] = {
            "hypergeom_krawtchouk_bias": bias_h,
            "iid_piling_up_bias": (1.0 - 2.0 / float(d_b)) ** w_pow2,
            "samples_needed_log2": _est_dec(-2.0 * math.log2(abs(bias_h)), 2),
        }
    _require(abs(kraw_biases["d=4"]["hypergeom_krawtchouk_bias"] - 9.09e-21) < 2e-22, "Unexpected d=4 Krawtchouk bias")

    # Boolean degree <= m Prange explosion on HQC-128 (N = 2*17669, K = 17669, W = 132):
    n1, w1 = 17669, 66
    n_blk, k_blk, w_blk = 2 * n1, n1, 2 * w1
    boolean_prange_bits: Dict[str, float] = {}
    for m_deg in (1, 2, 3, 4):
        dn = sum(math.comb(n_blk, j) for j in range(1, m_deg + 1))
        dk = sum(math.comb(k_blk, j) for j in range(1, m_deg + 1))
        wt = sum(math.comb(w_blk, j) for j in range(1, m_deg + 1))
        boolean_prange_bits[f"m={m_deg}"] = _est_dec(log2_binom(dn, dk) - log2_binom(dn - wt, dk), 1)

    # Quantum Walsh-Hadamard uncomputation check on [8, 4, 4] extended Hamming + DQI semicircle radii:
    g_ham = np.array([[1, 0, 0, 0, 0, 1, 1, 1], [0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 0]], dtype=np.uint8)
    cw_ints = sorted({
        int(sum(int(b_v) << j for j, b_v in enumerate(
            np.bitwise_xor.reduce([g_ham[bit] for bit in range(4) if (mask >> bit) & 1], axis=0)
            if mask else np.zeros(8, dtype=np.uint8)
        )))
        for mask in range(16)
    })
    psi_2reg = np.zeros((256, 16), dtype=np.float64)
    psi_1reg = np.zeros(256, dtype=np.float64)
    for c_i, c_v in enumerate(cw_ints):
        for j in range(8):
            psi_2reg[c_v ^ (1 << j), c_i] += 1.0
            psi_1reg[c_v ^ (1 << j)] += 1.0
    psi_2reg /= np.linalg.norm(psi_2reg)
    psi_1reg /= np.linalg.norm(psi_1reg)
    h2 = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    h8 = h2
    for _ in range(7):
        h8 = np.kron(h8, h2)
    marg_no = np.sum((h8 @ psi_2reg) ** 2, axis=1)
    marg_yes = (h8 @ psi_1reg) ** 2
    max_spread = max(
        max(marg_no[y] for y in range(256) if y.bit_count() == wy) - min(marg_no[y] for y in range(256) if y.bit_count() == wy)
        for wy in range(9)
    )
    _require(max_spread < 1e-15 and abs(sum(marg_yes[y] for y in cw_ints) - 1.0) < 1e-14, "Hadamard uncomputation check failed")

    dqi_keygen_ell = math.ceil(0.5 * (2 * n1) - math.sqrt((2 * w1) * (2 * n1 - 2 * w1)))
    dqi_cpa_ell = math.ceil(0.5 * (3 * n1) - math.sqrt((3 * 75) * (3 * n1 - 3 * 75)))
    dgv_keygen = int(math.floor(2 * n1 * h2_inverse(0.5)))
    dgv_cpa = int(math.floor(3 * n1 * h2_inverse(1.0 / 3.0)))

    # Signed-hypercube coset erasure L_s == D_{(s, 0)} L_0 at n = 5 & Theorem 40.3(b) odd-prime separability:
    h_5 = [1, 1, 0, 1, 0]
    h_mat5 = np.zeros((5, 10), dtype=np.uint8)
    for r in range(5):
        h_mat5[r, r] = 1
        for j, hv in enumerate(h_5):
            if hv:
                h_mat5[r, 5 + j] = h_5[(r - j) % 5]
    v_sec5 = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=np.uint8)
    s_syn5 = (h_mat5 @ v_sec5) & 1
    v_pub5 = np.concatenate([s_syn5, np.zeros(5, dtype=np.uint8)])
    c0_vecs = [np.array([(m >> j) & 1 for j in range(10)], dtype=np.uint8) for m in range(1024) if np.all(((h_mat5 @ [(m >> j) & 1 for j in range(10)]) & 1) == 0)]
    cs_vecs = [np.array([(m >> j) & 1 for j in range(10)], dtype=np.uint8) for m in range(1024) if np.array_equal(((h_mat5 @ [(m >> j) & 1 for j in range(10)]) & 1), s_syn5)]
    hnf_l0 = hnf_row_basis_z([[1 - 2 * int(b) for b in v] for v in c0_vecs], 10)
    hnf_ls = hnf_row_basis_z([[1 - 2 * int(b) for b in v] for v in cs_vecs], 10)
    d_pub = [1 - 2 * int(b) for b in v_pub5]
    hnf_dpub_l0 = hnf_row_basis_z([[d_pub[j] * row[j] for j in range(10)] for row in hnf_l0], 10)
    _require(hnf_ls == hnf_dpub_l0, "Signed-hypercube coset erasure L_s == D_{(s,0)} L_0 failed")

    for n_odd in (5, 17, 257):
        m_1mx = np.zeros((n_odd, n_odd), dtype=np.uint8)
        for j in range(n_odd):
            m_1mx[j, j] ^= 1
            m_1mx[(j + 1) % n_odd, j] ^= 1
        m_pow = m_1mx.copy()
        for _ in range(10):
            m_pow = (m_pow @ m_pow) & 1
        _require(_gf2_rank(m_pow) == n_odd - 1, f"Expected semisimple rank {n_odd - 1} mod 2")

    # LESS F_127 Corollary 42.6 audit: explicit [4, 2] LCD code mapped to a self-dual code by diag(64, 64, 1, 1)!
    p_less = 127
    sq_map = {(x * x) % p_less: x for x in range(1, p_less)}
    sol_neg1 = next((x, sq_map[(-1 - x * x) % p_less]) for x in range(p_less) if ((-1 - x * x) % p_less) in sq_map)
    u_sd, v_sd = sol_neg1
    g_sd = np.array([[1, 0, u_sd, v_sd], [0, 1, (-v_sd) % p_less, u_sd]], dtype=np.int64)
    g_lcd = (g_sd @ np.diag([2, 2, 1, 1])) % p_less
    _require(_mod_inv_mat((g_lcd @ g_lcd.T) % p_less, p_less) is not None, "Expected trivial hull on C_lcd")
    inv2 = pow(2, p_less - 2, p_less)
    g_mon_sd = (g_lcd @ np.diag([inv2, inv2, 1, 1])) % p_less
    _require(bool(np.all((g_mon_sd @ g_mon_sd.T) % p_less == 0)), "Expected monomial image to be self-dual")

    # Survey summary across BIKE, Classic McEliece, Wave, LESS, MEDS, RYDE/RQC, CROSS, FuLeeca:
    scheme_survey = {
        "BIKE-L1": {
            "r": 12323,
            "w_row": 142,
            "cm_norm_density_pct": _est_dec(100.0 * 0.5 * (1.0 - (1.0 - 2.0 / 6161.0) ** math.comb(71, 2)), 2),
            "status": "Unaffected (q=2 Euclidean slope inversion + CM norm above 11.00% GV)",
        },
        "mceliece348864": {
            "n": 3488,
            "k": 2720,
            "t": 64,
            "dqi_ell_over_n": _est_dec(math.ceil(0.5 * 3488 - math.sqrt(64 * (3488 - 64))) / 3488.0, 4),
            "d_gv_dual_over_n": _est_dec(math.floor(3488 * h2_inverse(2720.0 / 3488.0)) / 3488.0, 4),
            "status": "Unaffected (binary Goppa syndrome decoding; DQI radius > d_GV(C^perp))",
        },
        "Wave-128": {
            "q": 3,
            "n": 8492,
            "w": 7980,
            "lifted_l2_norm": _est_dec(math.sqrt(7980.0), 2),
            "ambient_mod3_root_det": _est_dec(3.0 ** ((8492.0 - 5605.0) / 8492.0), 4),
            "status": "Unaffected (high-weight ternary vectors sit far above mod-3 Minkowski bound)",
        },
        "LESS-F127": {
            "signed_permutation_pce": "Corollary 42.6 applies on trivial-hull LCD codes under {+-1} monomials",
            "general_f127_monomial": "diag(64,64,1,1) maps LCD [4,2] code to self-dual code, breaking Corollary 42.6 Step 2 and [BOST19] projector equivariance",
        },
        "MEDS-F127": {
            "status": "Unaffected (GL_n x GL_n matrix equivalence scrambles Euclidean norms and is non-isometric)",
        },
        "RYDE_and_RQC": {
            "status": "Unaffected by quantum lattice algorithms (non-archimedean F_q-rank metric; RQC broken classically by algebraic MinRank)",
        },
        "CROSS-RSDP-127": {
            "p": 127,
            "subgroup_order_z": 7,
            "expected_error_l2": _est_dec(math.sqrt(sum((x if x <= 63 else x - 127) ** 2 for x in [pow(2, j, 127) for j in range(7)]) / 7.0) * math.sqrt(127.0), 2),
            "ambient_root_det": _est_dec(127.0 ** ((127.0 - 76.0) / 127.0), 2),
            "status": "Unaffected (restricted subgroup elements remain dense in centered Z, ~38.4x above Minkowski)",
        },
        "FuLeeca-I": {
            "p": 65521,
            "n": 1318,
            "w_lee": 31102,
            "exact_lee_gv_per_coord_rate_half": _est_dec(certify_discrete_lee_gv_density_iv(65521, 0.5), 4),
            "half_lee_gv_unique_decoding_radius": _est_dec(0.5 * 1318.0 * certify_discrete_lee_gv_density_iv(65521, 0.5), 1),
            "cauchy_schwarz_l2_lb": _est_dec(31102.0 / math.sqrt(1318.0), 2),
            "sqrt_p": _est_dec(math.sqrt(65521.0), 2),
            "status": "Unaffected by lattice destabilization (Lee-GV weight sits ~3.35x above sqrt(p); broken classically by FuLeeca algebraic/sign attacks)",
        },
    }

    return {
        "asymptotic_canonical_line_const": _est_dec(c_nd_asymp, 6),
        "cm_norm_gv_crossover_c_star": _est_dec(c_star_exact, 6),
        "hqc_concrete_audit": hqc_rows,
        "pow2_tower_krawtchouk_biases_n16384_w66": kraw_biases,
        "hqc128_boolean_lift_prange_bits": boolean_prange_bits,
        "walsh_hadamard_and_dqi": {
            "hadamard_without_uncomp_within_shell_spread": max_spread,
            "hadamard_with_uncomp_dual_subspace_mass": 1.0,
            "hqc128_keygen_ell_over_N": _est_dec(dqi_keygen_ell / float(2 * n1), 4),
            "hqc128_keygen_dgv_over_N": _est_dec(dgv_keygen / float(2 * n1), 4),
            "hqc128_cpa_ell_over_N": _est_dec(dqi_cpa_ell / float(3 * n1), 4),
            "hqc128_cpa_dgv_over_N": _est_dec(dgv_cpa / float(3 * n1), 4),
        },
        "hypercube_and_pi_lattice": {
            "Ls_equals_D_pub_L0_verified": True,
            "hqc128_theorem_40_3b_min_flag_u": n1 - 1,
            "hqc128_theorem_40_3b_flag_log2_factor": (n1 - 1) * n1 // 2,
        },
        "code_based_scheme_survey": scheme_survey,
    }


# =============================================================================
# 4. Large-q Sub-Minkowski Smooth-Cyclotomic QC Lee-Metric Collapse Boundary
# =============================================================================


def verify_sub_minkowski_lee_qc_collapse() -> Dict[str, object]:
    """
    Verify the large-`q` sub-Minkowski quasi-cyclic Lee-metric collapse boundary over
    `(Z/65521 Z)[X]/(X^512 + 1)` (`R = Z[zeta_1024]`, `m = 512`, `q = 65521`), certified in
    60-digit outward `mpmath.iv`:
      - Radial Banaszczyk transference `t_0(512) <= 9.4484` (`Lemma A.2(b)` with `c > 1`), yielding
        `w_Lee <= 705` at `k = 2` and `w_Lee <= 159` at `k = 3` (`varrho`-scaled Kannan) vs
        half-Lee-GV unique-decoding radius `24,105.7` (`34.2x` and `151.6x` sub-GV);
      - Conditional conjugate-invariant CM bi-shape reference (`[Conditional: off-diagonal CM Hermitian
        lift outside the proved scope of Module 03]`) with dyadic Richardson inverse-trace weights, alongside
        `Without-BKZ` pure-quantum `H1-H4` and parameterized `[CN11]` `BKZ-beta` (`50 <= beta <= N*ell`).
    """
    m_ring = 512
    q_lee = 65521
    old_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = 60
    mpmath.mp.dps = 60
    try:
        t0_512_iv = certify_radial_banaszczyk_t0_iv_interval(m_ring)
        _require(
            bool(t0_512_iv.a > iv.mpf("9.448").b) and bool(t0_512_iv.b < iv.mpf("9.449").a),
            f"Expected t_0(512) in (9.448, 9.449), got {t0_512_iv}",
        )
        t0_512_ub = _iv_ceil_dec(t0_512_iv, 4)
        c_102_iv = iv.mpf(102) / iv.mpf(100)
        c_210_iv = iv.mpf(21) / iv.mpf(10)
        max_l2_k2_iv = iv.sqrt(iv.mpf(q_lee)) / (c_102_iv * t0_512_iv)
        max_l2_k3_scaled_iv = iv.sqrt(iv.mpf(q_lee)) / (c_210_iv * c_102_iv * t0_512_iv)
        max_ternary_lee_k2 = int(mpmath.floor((max_l2_k2_iv ** 2).a))
        max_ternary_lee_k3 = int(mpmath.floor((max_l2_k3_scaled_iv ** 2).a))
        _require(
            int(mpmath.floor((max_l2_k2_iv ** 2).b)) == max_ternary_lee_k2 == 705,
            f"Expected k=2 max ternary Lee weight 705, got {max_ternary_lee_k2}",
        )
        _require(
            int(mpmath.floor((max_l2_k3_scaled_iv ** 2).b)) == max_ternary_lee_k3 == 159,
            f"Expected k=3 max ternary Lee weight 159, got {max_ternary_lee_k3}",
        )
        max_l2_k2_lb = _iv_floor_dec(max_l2_k2_iv, 2)
        max_l2_k3_scaled_lb = _iv_floor_dec(max_l2_k3_scaled_iv, 2)
    finally:
        iv.dps, mpmath.mp.dps = old_dps, old_mp_dps
    half_lee_gv_m512 = 0.5 * float(2 * m_ring) * certify_discrete_lee_gv_density_iv(q_lee, 0.5)

    # Delegate directly to `evaluator.part3_bootstrap_iv` (`60`-digit `mpmath.iv` Phase-B certification,
    # instantiating the manuscript's `Definition 17.7` / `Proposition 23.5(a)` `RankTwo_N` guarantee
    # `a_0 = C_a Theta_0(N)^4` via this repository's local Phase-B dyadic Chebyshev constant derivation
    # `a_0 >= max(6, exp(3/16 + c_1))` — from `N = 1` Gauss floor `6` and `Construction 17.15` Step 3
    # `A_* f(omega_1) = 3/16` on `delta = 4, eta = 1` —
    # subadditivity, uniform `D_g = D_stage2`, Stage-2 LSE, and Regimes II/III):
    tampered_rejected = False
    try:
        part3_bootstrap_iv.solve_and_certify_real_on_iv(
            m_ring, 6, dyadic_richardson=True, multiscale_adaptive=True, _tamper_snaps_override=(("a0", 1024, -10),)
        )
    except ValueError:
        tampered_rejected = True
    _require(tampered_rejected, "Tampered a_0 = 1.0 must be rejected by part3_bootstrap_iv")

    tiers_k2 = part3_bootstrap_iv.evaluate_part3_complete_tiers(m_ring, 2)
    tiers_k3 = part3_bootstrap_iv.evaluate_part3_complete_tiers(m_ring, 3)
    k2_pr_base = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
        m_ring, 2, dyadic_richardson=False, multiscale_adaptive=True
    )
    k3_pr_base = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
        m_ring, 3, dyadic_richardson=False, multiscale_adaptive=True
    )

    k2_real_sub = tiers_k2["real_subroutine_proved_detail"]
    k3_real_sub = tiers_k3["real_subroutine_proved_detail"]
    k2_pr_rich = tiers_k2["conditional_cm_bishape_detail"]
    k3_pr_rich = tiers_k3["conditional_cm_bishape_detail"]
    k2_real_wbkz = tiers_k2["real_without_bkz_ell2_detail"]
    k3_real_wbkz = tiers_k3["real_without_bkz_ell2_detail"]
    k2_wbkz = tiers_k2["without_bkz_ell2_detail"]
    k3_wbkz = tiers_k3["without_bkz_ell2_detail"]
    k2_hkz = tiers_k2["bkz_beta_form_detail"]
    k3_hkz = tiers_k3["bkz_beta_form_detail"]

    k2_outer_rich_ub = float(Decimal(k2_pr_rich["log2_outer_only_e2e_gates_ub_dec2"]))
    k2_outer_base_ub = float(Decimal(k2_pr_base["log2_outer_only_e2e_gates_ub_dec2"]))
    k2_comp_rich_ub = float(Decimal(k2_pr_rich["log2_e2e_gates_ub_dec2"]))
    k3_outer_rich_ub = float(Decimal(k3_pr_rich["log2_outer_only_e2e_gates_ub_dec2"]))
    k3_outer_base_ub = float(Decimal(k3_pr_base["log2_outer_only_e2e_gates_ub_dec2"]))
    k3_comp_rich_ub = float(Decimal(k3_pr_rich["log2_e2e_gates_ub_dec2"]))

    _require(int(k2_pr_rich["num_certified_inequalities"]) >= 25 and int(k3_pr_rich["num_certified_inequalities"]) >= 25, "Expected full iv60 certification")
    _require(k2_outer_rich_ub < k2_outer_base_ub <= 2.10e6, "Unexpected k=2 conditional CM outer bounds")
    _require(k3_outer_rich_ub < k3_outer_base_ub <= 2.50e7, "Unexpected k=3 conditional CM bounds")

    return {
        "ring": "(Z/65521 Z)[X]/(X^512 + 1)",
        "cyclotomic_conductor": 1024,
        "ring_degree_m": m_ring,
        "modulus_q": q_lee,
        "t0_512_certified_ub": t0_512_ub,
        "t0_512_certified_ub_dec": _iv_ceil_dec_str(t0_512_iv, 4),
        "half_lee_gv_radius_length_2m": _est_dec(half_lee_gv_m512, 1),
        "k2_max_admissible_l2_lb": max_l2_k2_lb,
        "k2_max_ternary_lee_weight": max_ternary_lee_k2,
        "k3_scaled_kannan_max_admissible_l2_lb": max_l2_k3_scaled_lb,
        "k3_scaled_kannan_max_ternary_lee_weight": max_ternary_lee_k3,
        "tamper_a0_negative_control_rejected": tampered_rejected,
        "k2_proved_real_subfield_subroutine_log2_gates_ub": float(Decimal(k2_real_sub["log2_e2e_gates_ub_dec2"])),
        "k2_proved_real_subfield_subroutine_log2_gates_ub_dec": str(k2_real_sub["log2_e2e_gates_ub_dec2"]),
        "k3_proved_real_subfield_subroutine_log2_gates_ub": float(Decimal(k3_real_sub["log2_e2e_gates_ub_dec2"])),
        "k3_proved_real_subfield_subroutine_log2_gates_ub_dec": str(k3_real_sub["log2_e2e_gates_ub_dec2"]),
        "cm_bishape_evidence_status": "[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]",
        "k2_conditional_cm_bishape_complete_log2_gates_ub": k2_comp_rich_ub,
        "k2_conditional_cm_bishape_complete_log2_gates_ub_dec": str(k2_pr_rich["log2_e2e_gates_ub_dec2"]),
        "k2_outer_only_conditional_cm_bishape_dyadic_richardson_log2_gates_ub": k2_outer_rich_ub,
        "k2_outer_only_conditional_cm_bishape_dyadic_richardson_log2_gates_ub_dec": str(k2_pr_rich["log2_outer_only_e2e_gates_ub_dec2"]),
        "k2_outer_only_conditional_cm_bishape_dyadic_richardson_two_log2_M_sq_ub": _ceil_dec(float(k2_pr_rich["two_log2_M_sq_ub"]), 2),
        "k2_outer_only_conditional_cm_bishape_pre_richardson_log2_gates_ub": k2_outer_base_ub,
        "k2_real_on_without_bkz_h1_h4_complete_log2_gates": _est_dec(float(k2_real_wbkz["log2_e2e_gates"]), 2),
        "k2_without_bkz_h1_h4_complete_log2_gates": _est_dec(float(k2_wbkz["log2_e2e_gates"]), 2),
        "k2_outer_only_without_bkz_h1_h4_dyadic_richardson_log2_gates": _est_dec(float(k2_wbkz["outer_only_log2_e2e_gates"]), 2),
        "k2_hkz_endpoint_log2_gates": _est_dec(float(k2_hkz["log2_e2e_gates"]), 2),
        "k3_conditional_cm_bishape_complete_log2_gates_ub": k3_comp_rich_ub,
        "k3_conditional_cm_bishape_complete_log2_gates_ub_dec": str(k3_pr_rich["log2_e2e_gates_ub_dec2"]),
        "k3_outer_conditional_cm_bishape_dyadic_richardson_log2_gates_ub": k3_outer_rich_ub,
        "k3_outer_conditional_cm_bishape_dyadic_richardson_log2_gates_ub_dec": str(k3_pr_rich["log2_outer_only_e2e_gates_ub_dec2"]),
        "k3_outer_conditional_cm_bishape_dyadic_richardson_two_log2_M_sq_ub": _ceil_dec(float(k3_pr_rich["two_log2_M_sq_ub"]), 2),
        "k3_outer_conditional_cm_bishape_pre_richardson_log2_gates_ub": k3_outer_base_ub,
        "k3_real_on_without_bkz_h1_h4_complete_log2_gates": _est_dec(float(k3_real_wbkz["log2_e2e_gates"]), 2),
        "k3_without_bkz_h1_h4_complete_log2_gates": _est_dec(float(k3_wbkz["log2_e2e_gates"]), 2),
        "k3_outer_without_bkz_h1_h4_dyadic_richardson_log2_gates": _est_dec(float(k3_wbkz["outer_only_log2_e2e_gates"]), 2),
        "k3_hkz_endpoint_log2_gates": _est_dec(float(k3_hkz["log2_e2e_gates"]), 2),
    }


def _verify_self_ast_hygiene() -> Dict[str, bool]:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=Path(__file__).name)
    for node in ast.walk(tree):
        _require(not isinstance(node, ast.Assert), f"Forbidden ast.Assert at line {getattr(node, 'lineno', '?')}")
        _require(not isinstance(node, ast.While), f"Forbidden ast.While at line {getattr(node, 'lineno', '?')}")
    return {"zero_ast_assert": True, "zero_ast_while": True}


def build_module_08_payload() -> Dict[str, object]:
    return {
        "module": "08_number_fields_and_codes",
        "manuscript_reference": (
            "Anthropic, 'Galactic quasi-polynomial quantum algorithms for integral and module lattices', "
            "November 2026 (commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b)"
        ),
        "static_ast_hygiene": _verify_self_ast_hygiene(),
        "number_field_towers_and_ntru_prime": verify_number_field_towers_and_ntru_prime(),
        "hqc_and_code_based_barriers": verify_hqc_and_code_based_barriers(),
        "sub_minkowski_lee_qc_collapse": verify_sub_minkowski_lee_qc_collapse(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Module 08: Number-Field Towers & Code-Based Barriers")
    parser.add_argument("--write-stdout", action="store_true", help="Write deterministic stdout.json next to this script")
    args = parser.parse_args(argv)

    payload = build_module_08_payload()
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    stdout_path = Path(__file__).resolve().parent / "stdout.json"

    if args.write_stdout:
        stdout_path.write_text(serialized, encoding="utf-8")
    else:
        _require(stdout_path.is_file(), f"Missing committed {stdout_path.name} next to verifier")
        expected = stdout_path.read_text(encoding="utf-8")
        _require(
            expected == serialized,
            f"Deterministic output mismatch against {stdout_path.name}; re-run with --write-stdout if intentional",
        )

    sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
