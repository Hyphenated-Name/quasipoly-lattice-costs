#!/usr/bin/env python3
"""
From-Scratch 60-Digit Outward-Rounded `mpmath.iv` Part-3 Bootstrap & Heuristic Engine.

Logarithm Convention:
  Throughout this repository, `log2_*` denotes the base-2 logarithm and `ln_*` denotes
  the natural logarithm; by contrast, the November 2026 manuscript (`commit 6bb031d`)
  writes unsubscripted `log` for `log_2` and `ln` for the natural logarithm.

Self-contained clean-room engine (`stdlib + mpmath` only; `0` `ast.Assert`, `0` `ast.While`,
`0` external repository imports; `python3 -I -B -O -W error` clean) implementing from scratch
against Sections 16-24 of the canonical manuscript (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`):

  1. `[Proved] (Part-3/Part-5 subroutine collimation bound)` 60-digit `mpmath.iv` Real `O_N`
     Solver & Post-Solve Certifier (`solve_and_certify_real_on_iv`):
       - Covers arbitrary power-of-two `n_ring = 2^r >= 4` (or explicit `n_places_override >= 1`)
         and arbitrary integer `delta >= 3` (`both embed-first even delta = 2 * k_* and
         restrict-first odd delta = 2 * k_0 + 1`), with both rational-determinant (`c_phi = ln 4`)
         and general place-varying determinant (`c_phi = 2 * vartheta_0 + 12`), dyadic Richardson
         inverse-trace weights, multi-scale `D_g`, adaptive `Phi(nu)` KKT duality certification
         (`certify_weyl_f_budget_iv`), and recursive `Lemma 23.3` `RankTwo_N` accounting.

  2. `[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]` 60-digit
     `mpmath.iv` Conjugate-Invariant CM Bi-Shape Reference Solver & Certifier (`solve_and_certify_cm_bishape_iv`):
       - Evaluates conjugate-invariant CM bi-shapes on free (`h = 0`) `R = Z[zeta_{2n}]`-modules
         with place-independent rational determinant `|det_R B| in Q_{>0}`. `Module 03` proves the
         one-step diagonal bi-shape shortfall at ranks `k_* >= 5` and certifies the division-free
         off-diagonal CM Hermitian lift on free rational-determinant power-of-two cyclotomic
         `R`-modules; outside that proved `Module 03` scope (or without `Module 04`'s propagated
         `RankTwo_N` certificate), standalone CM bi-shape reference bounds are labeled conditional.

  3. Without-BKZ Baselines & Deterministic `[CN11]` `BKZ-beta` Tradeoff Curve
     (`solve_cm_bishape_rankl_clean`, `evaluate_bkz_beta_tradeoff_curve`, `evaluate_part3_complete_tiers`):
       - Exposes two pure-quantum `Without-BKZ` baselines (`ell = 2` `RankTwo_N` descent and, for
         `k_* >= 5`, `ell = 4` recursive `Approx(delta = 4)` over `O_N`, zero classical `BKZ`
         beyond polynomial `LLL`, `scaling_in_n = "quasi_polynomial"`).
       - Exposes the parameterized Chen-Nguyen `[CN11]` `BKZ-beta` tradeoff curve across
         `50 <= beta <= N * ell` (`where beta = N * ell is full-rank HKZ`) with unconditional
         Davidson-Szarek `N`-place Wishart operator-norm bounds, reporting quantum gates strictly
         in `value` (`never max()-merged with classical operations`) and classical `[CN11]`/`[BDGL16]`
         sieve operations strictly in `inner_classical_ops_log2` and `inner_subroutine_cost`.
"""

from __future__ import annotations

import argparse
import ast
from decimal import Context, Decimal, ROUND_CEILING as ROUND_CEIL, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_name, "1")

import mpmath  # noqa: E402
from mpmath import iv  # noqa: E402


REAL_SUBROUTINE_EVIDENCE_STATUS = "[Proved] (Part-3/Part-5 subroutine collimation bound)"
CM_CONDITIONAL_EVIDENCE_STATUS = "[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]"

PART2_TO_PART3_TRANSFER_OBLIGATIONS: Tuple[str, ...] = (
    "Non-vacuous Part-2 Theorem C list-size J >= 1 and Harder-Narasimhan slope-gap calibration for the concrete consumer parameters (e.g., Theorem C(a) Hoeffding bound requires J >= 6 on ML-KEM-512, J >= 5 on ML-KEM-768, and J >= 15 on ML-KEM-1024).",
    "Concrete consumer Definition C.2 input bit-length beta (modeled at the root under integral ideals d_i = 1, or explicit fractional-ideal denominator bits denom_d_bits when d_i > 1, common-cleared rational Gram coordinate height <= coord_bits, and exact reduced rational <eta>_{C.2}) and Appendix D Lemma D.3 classical filtration rounding polynomial exponent x^C.",
    "Full coverage of all outer subspace-search calls, canonical-filtration steps, and Remark 23.9 recursive / ring-halving subroutine invocations.",
    "End-to-end verification of Part-2 Theorem C distributional (s, e) secret recovery from approximate canonical-filtration output.",
)

CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE: str = (
    "Module 03 proves that one-step diagonal conjugate-invariant CM bi-shapes fall short of full Hermitian dimension at ranks k_* >= 5 "
    "(shortfall 1,395,100 / 374,210,256 / 22,730,721,552 at k_* = 5, 7, 9) and certifies the division-free off-diagonal CM Hermitian lift "
    "on free rational-determinant power-of-two cyclotomic R-modules; outside the proved scope of Module 03 (or when standalone unpropagated "
    "references are reported without Module 04), CM bi-shape bounds are labeled conditional, while unconditional proved Part-3 subroutine "
    "bounds route through totally real subfield-tower Schur functors over O_N (Section 23)."
)


# =============================================================================
# 0. Soundness Primitives & Outward-Rounded `mpmath.iv` Helpers (`0` `assert`s)
# =============================================================================


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_finite_float(val: object, name: str = "value") -> float:
    _require(
        not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)),
        f"{name} must be a finite real number, got {val!r}",
    )
    return float(val)


def _check_finite_iv(x_val: object, name: str = "interval") -> object:
    x_iv = iv.mpf(x_val)
    lo_mpf = mpmath.mpf(x_iv.a)
    hi_mpf = mpmath.mpf(x_iv.b)
    _require(
        mpmath.isfinite(lo_mpf) and mpmath.isfinite(hi_mpf),
        f"{name} has non-finite endpoint(s): {x_val!r}",
    )
    return x_iv


def _exact_scalar_to_iv(val: object, name: str = "value") -> object:
    """
    Convert a finite `float | int | Fraction | Decimal | str | iv.mpf` into an outward `mpmath.iv`
    interval, converting IEEE-754 `binary64` `float` inputs via exact `val.as_integer_ratio()`
    (`iv.mpf(num) / iv.mpf(den)`, never decimal `str(float)` rounding).
    """
    _require(not isinstance(val, bool), f"{name} must not be bool, got {val!r}")
    if isinstance(val, float):
        _require(math.isfinite(val), f"{name} must be finite float, got {val!r}")
        num, den = val.as_integer_ratio()
        return iv.mpf(num) / iv.mpf(den)
    if isinstance(val, int):
        return iv.mpf(val)
    if isinstance(val, Fraction):
        return iv.mpf(val.numerator) / iv.mpf(val.denominator)
    if isinstance(val, Decimal):
        _require(val.is_finite(), f"{name} must be finite Decimal, got {val!r}")
        return iv.mpf(str(val))
    return _check_finite_iv(val, name)


def _check_power_of_two_n(n_ring: int, min_n: int = 4) -> None:
    _require(
        isinstance(n_ring, int) and not isinstance(n_ring, bool) and n_ring >= min_n and (n_ring & (n_ring - 1)) == 0,
        f"n_ring must be a power of two >= {min_n}, got {n_ring!r}",
    )


def _logsumexp_float(vals: Sequence[float]) -> float:
    _require(len(vals) > 0, "Empty _logsumexp_float input")
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _log2_sum_float(vals: Sequence[float]) -> float:
    _require(len(vals) > 0, "Empty _log2_sum_float input")
    m = max(vals)
    acc = 0.0
    for v in vals:
        diff = v - m
        if diff > -900.0:
            acc += 2.0 ** diff
    return m + math.log2(acc)


def _ivmax(*xs: object) -> object:
    ivs = [iv.mpf(x) for x in xs]
    return iv.mpf([max(x.a for x in ivs), max(x.b for x in ivs)])


def _ivmin(*xs: object) -> object:
    ivs = [iv.mpf(x) for x in xs]
    return iv.mpf([min(x.a for x in ivs), min(x.b for x in ivs)])


def _iv_lse(vals: Sequence[object]) -> object:
    _require(len(vals) > 0, "Empty _iv_lse input")
    ivs = [iv.mpf(v) for v in vals]
    m = _ivmax(*ivs)
    return m + iv.log(sum((iv.exp(v - m) for v in ivs), iv.mpf(0)))


def _iv_log2(x: object) -> object:
    return iv.log(iv.mpf(x)) / iv.log(2)


def _iv_log2_sum(vals: Sequence[object]) -> object:
    _require(len(vals) > 0, "Empty _iv_log2_sum input")
    ln2 = iv.log(2)
    return _iv_lse([iv.mpf(v) * ln2 for v in vals]) / ln2


def _iv_q(q: Fraction | int) -> object:
    qf = Fraction(q)
    return iv.mpf(qf.numerator) / qf.denominator


def _iv_log_q(q: Fraction | int) -> object:
    qf = Fraction(q)
    if qf <= 0:
        raise ValueError("Expected positive rational in _iv_log_q")
    return iv.log(iv.mpf(qf.numerator)) - iv.log(iv.mpf(qf.denominator))


def _iv_upper_float(x_val: object) -> float:
    """Return a finite Python `float` certified `>= x_val.b` (`strictly outward upward`, rejecting `NaN`/`Inf`)."""
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "_iv_upper_float")
        hi_raw = x_iv.b
        f = float(hi_raw)
        _require(math.isfinite(f), f"Outward float overflow for {hi_raw}")
        if bool(iv.mpf(f).a < hi_raw):
            f = math.nextafter(f, math.inf)
        _require(math.isfinite(f) and not bool(iv.mpf(f).a < hi_raw), f"Outward float upper bound failed for {hi_raw}")
        return f
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_lower_float(x_val: object) -> float:
    """Return a finite Python `float` certified `<= x_val.a` (`strictly downward`, rejecting `NaN`/`Inf`)."""
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "_iv_lower_float")
        lo_raw = x_iv.a
        f = float(lo_raw)
        _require(math.isfinite(f), f"Downward float overflow for {lo_raw}")
        if bool(iv.mpf(f).b > lo_raw):
            f = math.nextafter(f, -math.inf)
        _require(math.isfinite(f) and not bool(iv.mpf(f).b > lo_raw), f"Downward float lower bound failed for {lo_raw}")
        return f
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_ceil_dec_str(x_val: object, decimals: int = 2) -> str:
    """Exact `Decimal` `ROUND_CEILING` fixed-point string (`decimals` places) certified `>= x_val.b` in 60-digit `mpmath.iv`."""
    _require(not isinstance(decimals, bool) and isinstance(decimals, int) and decimals >= 0, f"decimals must be int >= 0, got {decimals!r}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "_iv_ceil_dec_str")
        hi_raw = x_iv.b
        hi = mpmath.mpf(hi_raw)
        with localcontext() as ctx:
            ctx.prec = max(96, decimals + 68)
            quant = Decimal(1).scaleb(-decimals)
            d_ce = Decimal(mpmath.nstr(hi, 60)).quantize(quant, rounding=ROUND_CEIL)
            for _ in range(4):
                s_str = format(d_ce, "f")
                if not bool(iv.mpf(s_str).a < hi_raw):
                    break
                d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
            s_out = format(d_ce, "f")
        _require(not bool(iv.mpf(s_out).a < hi_raw), f"Outward decimal string ceil failed for {hi_raw}")
        return s_out
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_floor_dec_str(x_val: object, decimals: int = 2) -> str:
    """Exact `Decimal` `ROUND_FLOOR` fixed-point string (`decimals` places) certified `<= x_val.a` in 60-digit `mpmath.iv`."""
    _require(not isinstance(decimals, bool) and isinstance(decimals, int) and decimals >= 0, f"decimals must be int >= 0, got {decimals!r}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "_iv_floor_dec_str")
        lo_raw = x_iv.a
        lo = mpmath.mpf(lo_raw)
        with localcontext() as ctx:
            ctx.prec = max(96, decimals + 68)
            quant = Decimal(1).scaleb(-decimals)
            d_fl = Decimal(mpmath.nstr(lo, 60)).quantize(quant, rounding=ROUND_FLOOR)
            for _ in range(4):
                s_str = format(d_fl, "f")
                if not bool(iv.mpf(s_str).b > lo_raw):
                    break
                d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
            s_out = format(d_fl, "f")
        _require(not bool(iv.mpf(s_out).b > lo_raw), f"Downward decimal string floor failed for {lo_raw}")
        return s_out
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_ceil_decimals(x_val: object, decimals: int = 2) -> float:
    """Outward-ceil `x_val.b` to `decimals` places, certifying BOTH `iv.mpf(f).a >= hi_raw` and `iv.mpf(str(f)).a >= hi_raw`."""
    _require(not isinstance(decimals, bool) and isinstance(decimals, int) and decimals >= 0, f"decimals must be int >= 0, got {decimals!r}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "_iv_ceil_decimals")
        hi_raw = x_iv.b
        with localcontext() as ctx:
            ctx.prec = max(96, decimals + 68)
            quant = Decimal(1).scaleb(-decimals)
            d_ce = Decimal(_iv_ceil_dec_str(x_iv, decimals))
            f = float(format(d_ce, "f"))
            for _ in range(4):
                if math.isfinite(f) and not bool(iv.mpf(f).a < hi_raw) and not bool(iv.mpf(str(f)).a < hi_raw):
                    break
                d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
                f = float(format(d_ce, "f"))
        for _ in range(4):
            if math.isfinite(f) and not bool(iv.mpf(f).a < hi_raw) and not bool(iv.mpf(str(f)).a < hi_raw):
                break
            f = math.nextafter(f, math.inf)
        _require(
            math.isfinite(f) and not bool(iv.mpf(f).a < hi_raw) and not bool(iv.mpf(str(f)).a < hi_raw),
            f"Outward decimal ceil failed for {hi_raw}",
        )
        return f
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_floor_decimals(x_val: object, decimals: int = 2) -> float:
    """Downward-floor `x_val.a` to `decimals` places, certifying BOTH `iv.mpf(f).b <= lo_raw` and `iv.mpf(str(f)).b <= lo_raw`."""
    _require(not isinstance(decimals, bool) and isinstance(decimals, int) and decimals >= 0, f"decimals must be int >= 0, got {decimals!r}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "_iv_floor_decimals")
        lo_raw = x_iv.a
        with localcontext() as ctx:
            ctx.prec = max(96, decimals + 68)
            quant = Decimal(1).scaleb(-decimals)
            d_fl = Decimal(_iv_floor_dec_str(x_iv, decimals))
            f = float(format(d_fl, "f"))
            for _ in range(4):
                if math.isfinite(f) and not bool(iv.mpf(f).b > lo_raw) and not bool(iv.mpf(str(f)).b > lo_raw):
                    break
                d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
                f = float(format(d_fl, "f"))
        for _ in range(4):
            if math.isfinite(f) and not bool(iv.mpf(f).b > lo_raw) and not bool(iv.mpf(str(f)).b > lo_raw):
                break
            f = math.nextafter(f, -math.inf)
        _require(
            math.isfinite(f) and not bool(iv.mpf(f).b > lo_raw) and not bool(iv.mpf(str(f)).b > lo_raw),
            f"Downward decimal floor failed for {lo_raw}",
        )
        return f
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _ceil_float_decimals(val: float, decimals: int = 2) -> float:
    """Outward-ceil an already-certified upper `float` to `decimals` places, certifying both binary64 and `str(f)` (`zero round(...)`)."""
    val_f = _check_finite_float(val, "_ceil_float_decimals")
    with localcontext() as ctx:
        ctx.prec = max(96, decimals + 68)
        quant = Decimal(1).scaleb(-decimals)
        d_exact = Decimal.from_float(val_f)
        d_ce = d_exact.quantize(quant, rounding=ROUND_CEIL)
        f = float(format(d_ce, "f"))
        for _ in range(4):
            if math.isfinite(f) and Decimal.from_float(f) >= d_exact and Decimal(str(f)) >= d_exact:
                break
            d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
            f = float(format(d_ce, "f"))
        for _ in range(4):
            if math.isfinite(f) and Decimal.from_float(f) >= d_exact and Decimal(str(f)) >= d_exact:
                break
            f = math.nextafter(f, math.inf)
        _require(math.isfinite(f) and Decimal.from_float(f) >= d_exact and Decimal(str(f)) >= d_exact, f"_ceil_float_decimals failed: {f} < {val_f}")
        return f


def _floor_float_decimals(val: float, decimals: int = 2) -> float:
    """Downward-floor a certified lower `float` to `decimals` places, certifying both binary64 and `str(f)` (`zero round(...)`)."""
    val_f = _check_finite_float(val, "_floor_float_decimals")
    with localcontext() as ctx:
        ctx.prec = max(96, decimals + 68)
        quant = Decimal(1).scaleb(-decimals)
        d_exact = Decimal.from_float(val_f)
        d_fl = d_exact.quantize(quant, rounding=ROUND_FLOOR)
        f = float(format(d_fl, "f"))
        for _ in range(4):
            if math.isfinite(f) and Decimal.from_float(f) <= d_exact and Decimal(str(f)) <= d_exact:
                break
            d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
            f = float(format(d_fl, "f"))
        for _ in range(4):
            if math.isfinite(f) and Decimal.from_float(f) <= d_exact and Decimal(str(f)) <= d_exact:
                break
            f = math.nextafter(f, -math.inf)
        _require(math.isfinite(f) and Decimal.from_float(f) <= d_exact and Decimal(str(f)) <= d_exact, f"_floor_float_decimals failed: {f} > {val_f}")
        return f


def _est_decimals(val: float, decimals: int = 2) -> float:
    """Format a heuristic point estimate (`direction='estimate'`) via `Decimal` `ROUND_HALF_EVEN`."""
    val_f = _check_finite_float(val, "_est_decimals")
    with localcontext() as ctx:
        ctx.prec = max(64, decimals + 32)
        quant = Decimal(1).scaleb(-decimals)
        return float(Decimal(f"{val_f:.15g}").quantize(quant, rounding=ROUND_HALF_EVEN))


def format_iv_lb_decimal(x_val: object, sig_digits: int = 12) -> str:
    _require(not isinstance(sig_digits, bool) and isinstance(sig_digits, int) and sig_digits >= 4, f"sig_digits must be >= 4, got {sig_digits}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, sig_digits + 16, old_iv_dps)
    mpmath.mp.dps = max(60, sig_digits + 16, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "format_iv_lb_decimal")
        lo_raw = x_iv.a
        lo_mpf = mpmath.mpf(lo_raw)
        if lo_mpf == 0:
            return "0"
        with localcontext() as ctx:
            ctx.prec = max(96, sig_digits + 36)
            d_hi = Decimal(mpmath.nstr(lo_mpf, max(58, sig_digits + 8)))
            quant = Decimal(1).scaleb(d_hi.adjusted() - sig_digits + 1)
            d_fl = d_hi.quantize(quant, rounding=ROUND_FLOOR)
            s = format(d_fl, "f")
            for _ in range(4):
                if not bool(iv.mpf(s).b > lo_raw):
                    break
                d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
                s = format(d_fl, "f")
        _require(not bool(iv.mpf(s).b > lo_raw), f"ROUND_FLOOR formatting failed: {s} > {lo_raw}")
        return s
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def format_iv_ub_decimal(x_val: object, sig_digits: int = 12) -> str:
    _require(not isinstance(sig_digits, bool) and isinstance(sig_digits, int) and sig_digits >= 4, f"sig_digits must be >= 4, got {sig_digits}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, sig_digits + 16, old_iv_dps)
    mpmath.mp.dps = max(60, sig_digits + 16, old_mp_dps)
    try:
        x_iv = _check_finite_iv(x_val, "format_iv_ub_decimal")
        hi_raw = x_iv.b
        hi_mpf = mpmath.mpf(hi_raw)
        if hi_mpf == 0:
            return "0"
        with localcontext() as ctx:
            ctx.prec = max(96, sig_digits + 36)
            d_hi = Decimal(mpmath.nstr(hi_mpf, max(58, sig_digits + 8)))
            quant = Decimal(1).scaleb(d_hi.adjusted() - sig_digits + 1)
            d_ce = d_hi.quantize(quant, rounding=ROUND_CEIL)
            s = format(d_ce, "f")
            for _ in range(4):
                if not bool(iv.mpf(s).a < hi_raw):
                    break
                d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
                s = format(d_ce, "f")
        _require(not bool(iv.mpf(s).a < hi_raw), f"ROUND_CEIL formatting failed: {s} < {hi_raw}")
        return s
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_log_comb_ub(n: int, m: int) -> object:
    """Outward-rounded 60-digit `mpmath.iv` upper bound on `ln(binom(n, m))` (`exact for n <= 4096, Robbins-Stirling for n > 4096`)."""
    _require(0 <= m <= n, f"Invalid binomial arguments ({n}, {m})")
    if m == 0 or m == n:
        return iv.mpf(0)
    if n <= 4096:
        return iv.log(iv.mpf(math.comb(n, m)))
    k = n - m
    return (
        iv.mpf(2 * n + 1) * iv.log(iv.mpf(n)) / iv.mpf(2)
        - iv.mpf(2 * m + 1) * iv.log(iv.mpf(m)) / iv.mpf(2)
        - iv.mpf(2 * k + 1) * iv.log(iv.mpf(k)) / iv.mpf(2)
        - iv.log(iv.mpf(2) * iv.pi) / iv.mpf(2)
        + iv.mpf(1) / iv.mpf(12 * n)
    )


def _dyadic_even_buckets(lo_ev: int, hi_ev: int) -> List[Tuple[int, int]]:
    """Partition `[lo_ev, hi_ev]` (`even endpoints`) into `O(log(hi_ev - lo_ev + 2))` disjoint even buckets `(a, b)`."""
    if lo_ev > hi_ev:
        return []
    _require(lo_ev % 2 == 0 and hi_ev % 2 == 0, f"Expected even endpoints, got ({lo_ev}, {hi_ev})")
    out: List[Tuple[int, int]] = []
    cur = lo_ev
    for idx in range(64):
        if cur > hi_ev:
            break
        span = 0 if idx < 2 else ((1 << (idx - 1)) - 2)
        b = min(hi_ev, cur + span)
        if b % 2 != 0:
            b -= 1
        out.append((cur, b))
        cur = b + 2
    _require(cur > hi_ev, f"Bucket partition incomplete for ({lo_ev}, {hi_ev})")
    return out


def _snap_4bit_int(x_pos: int) -> int:
    """Smallest 4-bit dyadic integer `m * 2^e >= x_pos` (`8 <= m <= 16`), bounding `c_ser(x_pos) <= c_ser(snap)`."""
    if x_pos <= 16:
        return max(1, x_pos)
    eb = max(0, x_pos.bit_length() - 4)
    step = 1 << eb
    return ((x_pos + step - 1) // step) * step


# =============================================================================
# 1. Combinatorial, Representation-Theoretic & Canonical 10-Bit Snap Primitives
# =============================================================================


def _snap_10bit_float(
    log_B: float,
    *,
    require_int: bool = False,
    require_even_int: bool = False,
) -> Tuple[int, int, float]:
    log2_b = log_B / math.log(2.0)
    k_exp = int(math.floor(log2_b))
    e_shift = k_exp - 10
    m_mant = int(math.ceil(2.0 ** (log2_b - float(e_shift))))
    if m_mant >= 2048:
        m_mant = 1024
        e_shift += 1
    if m_mant < 1024:
        m_mant = 1024
    if require_even_int and e_shift < 1:
        v_ev = 2 * max(1, int(math.ceil(0.5 * math.exp(log_B))))
        return v_ev, 0, math.log(float(v_ev))
    if require_int and e_shift < 0:
        v_in = max(1, int(math.ceil(math.exp(log_B))))
        return v_in, 0, math.log(float(v_in))
    return m_mant, e_shift, (math.log2(float(m_mant)) + float(e_shift)) * math.log(2.0)


def _dyadic_fraction(m: int, e: int) -> Fraction:
    _require(m > 0, f"Invalid dyadic mantissa m={m}")
    return Fraction(m) * (Fraction(2) ** e)


def _bump_snap_10bit(m_m: int, m_e: int, *, require_even_int: bool = False) -> Tuple[int, int, float]:
    if require_even_int and m_e == 0:
        m_next = m_m + 2
        if m_next >= 2048 and m_m >= 1024:
            return 1024, 1, (math.log2(1024.0) + 1.0) * math.log(2.0)
        return m_next, 0, math.log(float(m_next))
    m_next = m_m + 1
    if m_next >= 2048:
        return 1024, m_e + 1, (math.log2(1024.0) + float(m_e + 1)) * math.log(2.0)
    return m_next, m_e, (math.log2(float(m_next)) + float(m_e)) * math.log(2.0)


def _dyadic_ge_six(m: int, e: int) -> bool:
    """Exact rational comparison `m * 2^e >= 6` in O(1) time without materializing `2^e` for large `e`."""
    if e >= 0:
        return m >= 6
    if e < -20:
        return False
    return m >= 6 * (1 << (-e))


def _snap_a0_override_certified(ln_a0_override_val: object) -> Tuple[int, int, float]:
    """
    Snap `a_0` to a canonical 10-bit dyadic `(a0_m, a0_e)` certified in 60-digit outward `mpmath.iv`
    to satisfy BOTH `a_0 >= 6` (exact dyadic) AND `iv.log(a_0).a >= ov_iv.b` (`ov_iv = _exact_scalar_to_iv`),
    bumping `(a0_m, a0_e)` upward whenever `ln_a0_override_val` exceeds `ln(6)` even by 1 binary64 ULP.
    """
    _require(
        isinstance(ln_a0_override_val, (int, float, Fraction, Decimal)) and not isinstance(ln_a0_override_val, bool),
        f"ln_a0_override_f must be a finite real scalar, got {ln_a0_override_val!r}",
    )
    old_iv, old_mp = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv)
    mpmath.mp.dps = max(60, old_mp)
    try:
        ov_iv = _exact_scalar_to_iv(ln_a0_override_val, "ln_a0_override_f")
        tgt_f = _iv_upper_float(_ivmax(iv.log(iv.mpf(6)), ov_iv))
        a0_m, a0_e, log_a0_f = _snap_10bit_float(tgt_f)
        for _ in range(8):
            log_a0_iv = _check_snap_dyadic_log_iv(a0_m, a0_e, "a0", "dyadic")
            if _dyadic_ge_six(a0_m, a0_e) and bool(log_a0_iv.a >= ov_iv.b):
                log_a0_f = _iv_upper_float(log_a0_iv)
                break
            a0_m, a0_e, log_a0_f = _bump_snap_10bit(a0_m, a0_e)
        log_a0_fin = _check_snap_dyadic_log_iv(a0_m, a0_e, "a0", "dyadic")
        _require(
            _dyadic_ge_six(a0_m, a0_e) and bool(log_a0_fin.a >= ov_iv.b),
            f"Failed to certify dyadic a_0 >= max(6, exp(override)) for a0=({a0_m}, {a0_e})",
        )
        return a0_m, a0_e, _iv_upper_float(log_a0_fin)
    finally:
        iv.dps, mpmath.mp.dps = old_iv, old_mp


def eta_c2_bits(eta_q: Fraction | int) -> int:
    """
    Exact `Definition C.2` reduced rational bit-length `<eta>_{C.2}` for `eta = p / q > 0` in lowest terms:
      `max(1, abs(p).bit_length()) + max(1, q.bit_length()) >= 2`.
    """
    _require(
        isinstance(eta_q, Fraction) or (isinstance(eta_q, int) and not isinstance(eta_q, bool)),
        f"eta_q must be Fraction or int in eta_c2_bits, got {eta_q!r}",
    )
    q_val = Fraction(eta_q)
    _require(q_val > 0, f"eta_q must be strictly positive in eta_c2_bits, got {q_val}")
    return max(1, abs(q_val.numerator).bit_length()) + max(1, q_val.denominator.bit_length())


def min_real_on_c2_beta(
    N: int,
    delta: int,
    *,
    eta_q: Optional[Fraction] = None,
    eta_bits: Optional[int] = None,
    denom_d_bits: int = 1,
) -> int:
    """
    Universal `Definition C.2` total bit-length lower bound
    `delta * (denom_d_bits + N^2) + 2 * delta^2 * N + <eta>_{C.2}` on `O_N^delta`
    (`d_i = 1` -> `denom_d_bits = 1`, `<eta>_{C.2} >= 2`).
    """
    _require(
        isinstance(N, int) and not isinstance(N, bool) and N >= 1
        and isinstance(delta, int) and not isinstance(delta, bool) and delta >= 1,
        f"Invalid (N={N!r}, delta={delta!r}) in min_real_on_c2_beta",
    )
    e_min = eta_c2_bits(eta_q) if eta_q is not None else (max(2, int(eta_bits)) if eta_bits is not None else 2)
    if eta_bits is not None:
        e_min = max(e_min, int(eta_bits))
    d_bits = max(1, int(denom_d_bits))
    return delta * (d_bits + N * N) + 2 * (delta * delta) * N + e_min


def min_cm_c2_beta(
    n_ring: int,
    k: int,
    *,
    eta_q: Optional[Fraction] = None,
    eta_bits: Optional[int] = None,
    denom_d_bits: int = 1,
) -> int:
    """
    Universal `Definition C.2` total bit-length lower bound
    `k * (denom_d_bits + n_ring^2) + 2 * k^2 * N + <eta>_{C.2}` on rank-`k` `R`-modules
    (`d_i = 1` -> `denom_d_bits = 1`, `<eta>_{C.2} >= 2`).
    """
    _require(
        isinstance(n_ring, int) and not isinstance(n_ring, bool) and n_ring >= 2
        and isinstance(k, int) and not isinstance(k, bool) and k >= 1,
        f"Invalid (n_ring={n_ring!r}, k={k!r}) in min_cm_c2_beta",
    )
    N = max(1, n_ring // 2)
    e_min = eta_c2_bits(eta_q) if eta_q is not None else (max(2, int(eta_bits)) if eta_bits is not None else 2)
    if eta_bits is not None:
        e_min = max(e_min, int(eta_bits))
    d_bits = max(1, int(denom_d_bits))
    return k * (d_bits + n_ring * n_ring) + 2 * (k * k) * N + e_min


def default_real_on_c2_beta_ub(
    N: int,
    delta: int,
    *,
    coord_bits: int = 64,
    ideal_index_bits: int = 1,
    denom_d_bits: int = 1,
    eta_q: Optional[Fraction] = None,
    eta_bits: Optional[int] = None,
) -> int:
    """
    Proved `Definition C.2` total bit-length upper bound `<((U, h), eta)>_{C.2}` for a rank-`delta`
    module over `O_N` under integral ideals `d_i = 1` (`or explicit fractional-ideal denominator bits
    denom_d_bits >= 1 when d_i > 1`), `delta` HNF ideals of entry bit-length `<= ideal_index_bits`,
    `delta^2 * N` reduced rational Gram coordinates of cleared bit-length `<= c_eff`, plus exact `<eta>_{C.2}`.
    """
    _require(
        isinstance(N, int) and not isinstance(N, bool) and N >= 1
        and isinstance(delta, int) and not isinstance(delta, bool) and delta >= 1,
        f"Invalid (N={N!r}, delta={delta!r}) in default_real_on_c2_beta_ub",
    )
    e_base = N.bit_length() + 4
    if eta_q is not None:
        e_bits = max(e_base, eta_c2_bits(eta_q))
    else:
        e_bits = e_base
    if eta_bits is not None:
        e_bits = max(2, int(eta_bits), eta_c2_bits(eta_q) if eta_q is not None else 2)
    c_eff = max(64, int(coord_bits), 2 * (max(1, N * delta)).bit_length() + 48)
    idx_eff = max(1, int(ideal_index_bits))
    d_bits = max(1, int(denom_d_bits))
    return delta * (d_bits + (N * N) * idx_eff) + (delta * delta) * N * c_eff + e_bits


def default_cm_c2_beta_ub(
    n_ring: int,
    k: int,
    *,
    coord_bits: int = 64,
    ideal_index_bits: int = 1,
    denom_d_bits: int = 1,
    eta_q: Optional[Fraction] = None,
    eta_bits: Optional[int] = None,
) -> int:
    """
    Proved `Definition C.2` total bit-length upper envelope dominating both direct rank-`k` `R`-module
    encoding (`k * (denom_d_bits + n_ring^2 * ideal_index_bits)` HNF bits + `2 * k^2 * N` Hermitian coordinates)
    and scalar-restricted rank-`2k` `O_N`-module encoding (`2k * (denom_d_bits + N^2 * ideal_index_bits)` HNF bits
    + `4 * k^2 * N` cleared rational symmetric coordinates under the unimodular Chebyshev shift, plus exact `<eta>_{C.2}`).
    """
    _require(
        isinstance(n_ring, int) and not isinstance(n_ring, bool) and n_ring >= 2
        and isinstance(k, int) and not isinstance(k, bool) and k >= 1,
        f"Invalid (n_ring={n_ring!r}, k={k!r}) in default_cm_c2_beta_ub",
    )
    N = max(1, n_ring // 2)
    e_base = n_ring.bit_length() + 4
    if eta_q is not None:
        e_bits = max(e_base, eta_c2_bits(eta_q))
    else:
        e_bits = e_base
    if eta_bits is not None:
        e_bits = max(2, int(eta_bits), eta_c2_bits(eta_q) if eta_q is not None else 2)
    c_eff = max(64, int(coord_bits), 2 * (max(1, n_ring * k)).bit_length() + 56)
    idx_eff = max(1, int(ideal_index_bits))
    d_bits = max(1, int(denom_d_bits))
    ideal_env = max(k * (d_bits + (n_ring * n_ring) * idx_eff), (2 * k) * (d_bits + (N * N) * idx_eff))
    return ideal_env + (4 * k * k) * N * c_eff + e_bits


def bound_ranktwo_dyadic_approx_c2(
    N: int,
    log2_r_parent_int: int,
    eta_q: Fraction = Fraction(1, 1),
) -> int:
    """
    Proved `Definition C.2` child input bit-length `<((Res_{O_{N/2}}^{O_N} Pi, Res h_shared), eta)>_{C.2}`
    passed by `Construction 23.4` `RankTwo_N` into `Approx(delta=4, eta)` over `O_{N/2}`,
    propagated from the parent's certified shear exponent `rho = ceil(log_2 r_imp) = log2_r_parent_int`
    (`shared-grid Form-rounding denominator D_grid = 512 * N^2 * r_imp` and Chebyshev restriction):
      `beta_{rk2,lat}(N, r) = 2 * N^2 + 2 + N * (5 * rho + 9 * ceil(log_2(2N)) + 33) + rho`,
      `beta_{approx,in}^{dya}(N, r, eta) = 2 * beta_{rk2,lat}(N, r) + rho + 24 * N + <eta>_{C.2}`.
    """
    _require(
        isinstance(N, int) and not isinstance(N, bool) and N >= 2
        and isinstance(log2_r_parent_int, int) and not isinstance(log2_r_parent_int, bool) and log2_r_parent_int >= 1,
        f"Invalid (N={N!r}, log2_r_parent_int={log2_r_parent_int!r}) in bound_ranktwo_dyadic_approx_c2",
    )
    e_bits = eta_c2_bits(eta_q)
    log2_2N_int = (2 * N - 1).bit_length()
    beta_rk2_lat = 2 * (N * N) + 2 + N * (5 * log2_r_parent_int + 9 * log2_2N_int + 33) + log2_r_parent_int
    return 2 * beta_rk2_lat + log2_r_parent_int + 24 * N + e_bits


def bound_ranktwo_general_top_approx_c2(beta_top_lat: int) -> int:
    """
    Proved `Definition C.2` top-level `Approx(delta=4, eta=1)` input bit-length `8 * beta_top_lat + 2`
    for a standalone general rank-2 `O_N`-module lattice input `(Pi, g, e^{2*kappa})` of total
    `Definition C.2` bit-length `beta_top_lat` (`dyadic steps below top then use bound_ranktwo_dyadic_approx_c2`).
    """
    _require(
        isinstance(beta_top_lat, int) and not isinstance(beta_top_lat, bool) and beta_top_lat >= 16,
        f"Invalid beta_top_lat={beta_top_lat!r}",
    )
    return 8 * int(beta_top_lat) + 2


def _check_snap_canonical(B: Fraction, name: str, kind: str = "dyadic") -> Fraction:
    Bf = Fraction(B)
    if Bf <= 0:
        raise ValueError(f"{name}: snapped value must be positive")
    e = Bf.numerator.bit_length() - Bf.denominator.bit_length()
    if (Fraction(2) ** e) > Bf:
        e -= 1
    e -= 10
    m_ = Bf / (Fraction(2) ** e)
    canonical = m_.denominator == 1 and 1024 <= m_.numerator < 2048
    if kind == "int" and e < 0:
        ok = Bf.denominator == 1
    elif kind == "even" and e < 1:
        ok = Bf.denominator == 1 and (Bf.numerator % 2 == 0)
    else:
        ok = canonical
    if kind == "even":
        ok = ok and Bf.denominator == 1 and (Bf.numerator % 2 == 0)
    if kind == "int":
        ok = ok and (Bf.denominator == 1 or e >= 0)
    if not ok:
        raise ValueError(
            f"{name} (bit_lengths=({Bf.numerator.bit_length()}, {Bf.denominator.bit_length()})) "
            f"is not canonical snap_10bit ({kind!r})"
        )
    return Bf


def _check_snap_dyadic_log_iv(m: int, e: int, name: str, kind: str = "dyadic") -> object:
    """Verify `(m, e)` is canonical `snap_10bit` (`kind in {'dyadic','int','even'}`) and return `ln(m * 2^e)` in `iv`."""
    if not (isinstance(m, int) and isinstance(e, int) and m > 0):
        raise ValueError(f"{name}: invalid dyadic pair (m={m!r}, e={e!r})")
    if kind == "int" and e == 0 and m < 1024:
        ok = True
    elif kind == "even" and e == 0 and m < 1024:
        ok = (m % 2 == 0)
    else:
        ok = (1024 <= m < 2048)
        if kind == "int":
            ok = ok and (e >= 0)
        elif kind == "even":
            ok = ok and (e >= 1 or (e == 0 and m % 2 == 0))
    if not ok:
        raise ValueError(f"{name}: (m={m}, e={e}) is not canonical snap_10bit ({kind!r})")
    return iv.log(iv.mpf(m)) + iv.mpf(e) * iv.log(2)


@lru_cache(maxsize=256)
def _log_superfactorial_float(d: int) -> float:
    return sum(math.lgamma(float(r + 1)) for r in range(1, d))


@lru_cache(maxsize=256)
def _lobatto_max_log_float(d: int) -> float:
    if d <= 2:
        return 0.0
    acc = 0.0
    for j in range(3, d + 1):
        acc += (
            float(j - 2) * math.log(float(j - 2))
            + float(j) * math.log(float(j))
            - 2.0 * float(j - 1) * math.log(2.0)
            - float(2 * j - 3) * math.log(float(2 * j - 3))
        )
    return 0.5 * acc


@lru_cache(maxsize=128)
def _exact_log_max_weyl_small_float(d: int, l_int: int) -> float:
    best = 1

    def rec(rem: int, mv: int, pref: Tuple[int, ...]) -> None:
        nonlocal best
        if rem == 0:
            pts = pref + (0,)
            prod = 1
            for a in range(d):
                for b in range(a + 1, d):
                    prod *= pts[a] - pts[b] + (b - a)
            if prod > best:
                best = prod
            return
        for v in range(mv, -1, -1):
            rec(rem - 1, v, pref + (v,))

    rec(d - 1, l_int, ())
    return math.log(float(best)) - _log_superfactorial_float(d)


def _log_max_weyl_dim_float(d: int, log_l: float) -> float:
    if log_l <= math.log(6.0) + 1e-12 and d <= 10:
        lc = max(1, int(math.ceil(math.exp(log_l) - 1e-12)))
        if lc <= 6:
            return _exact_log_max_weyl_small_float(d, lc)
    fd = d * (d - 1) // 2
    lp = (log_l + 1e-15) if log_l >= 50.0 else (log_l + math.log1p(float(d - 1) / math.exp(log_l)))
    return _lobatto_max_log_float(d) + float(fd) * lp - _log_superfactorial_float(d)


@lru_cache(maxsize=64)
def _exact_pi_col_frac_small(d: int) -> Fraction:
    """Exact rational `max_{emptyset != S subsetneq [d], mu} Pi_S(mu)` (`Lemma 20.12`) for `d <= 16`."""
    _require(2 <= d <= 16, f"Expected 2 <= d <= 16, got {d}")
    best_num = 1
    best_den = 1
    for mask in range(1, (1 << d) - 1):
        ones_vals: List[int] = []
        mu_cur = 0
        prev_bit = 0
        num = 1
        den = 1
        for i in range(d - 1, -1, -1):
            bit = (mask >> i) & 1
            if bit:
                ones_vals.append(i - mu_cur)
            else:
                if prev_bit:
                    mu_cur += 1
                if ones_vals:
                    base_a = mu_cur - i
                    for vb in ones_vals:
                        dab = base_a + vb
                        num *= dab
                        den *= dab - 1
            prev_bit = bit
        if num * best_den > best_num * den:
            best_num = num
            best_den = den
    return Fraction(best_num, best_den)


@lru_cache(maxsize=64)
def _log_max_pi_col_float(d: int) -> float:
    if d <= 16:
        q = _exact_pi_col_frac_small(d)
        return math.log(q.numerator) - math.log(q.denominator)
    # Unconditional Lemma 20.13 bound for large delta > 16: ln Pi_S(mu) <= floor(d/2) * (1 + ln d)
    return float(d // 2) * (1.0 + math.log(float(d)))


def _log_max_pi_col_iv(d: int) -> object:
    if d <= 16:
        return _iv_log_q(_exact_pi_col_frac_small(d))
    return iv.mpf(d // 2) * (iv.mpf(1) + iv.log(iv.mpf(d)))


def _theta_sq_c6_float(N: int, log_mZ: float, *, p_fail: float = 0.25, is_complex: bool = True) -> float:
    mult = 2.02 if is_complex else 1.01
    x = max(1.0, math.log(mult * float(N) / p_fail) + log_mZ)
    return (17.0 / (2.0 * math.pi)) * float(N * N) * ((1.0 + math.sqrt(2.0 * x)) ** 2)


@lru_cache(maxsize=256)
def _partitions_bounded(n_boxes: int, max_parts: int) -> Tuple[Tuple[int, ...], ...]:
    if n_boxes == 0:
        return ((),)
    out: List[Tuple[int, ...]] = []

    def rec(rem: int, mv: int, pl: int, pref: Tuple[int, ...]) -> None:
        if rem == 0:
            out.append(pref)
            return
        if pl == 0 or mv == 0 or mv * pl < rem:
            return
        for v in range(min(rem, mv), 0, -1):
            rec(rem - v, v, pl - 1, pref + (v,))

    rec(n_boxes, n_boxes, max_parts, ())
    return tuple(out)


@lru_cache(maxsize=4096)
def _weyl_dim_int(d: int, shape: Tuple[int, ...]) -> int:
    nu = list(shape) + [0] * max(0, d - len(shape))
    if len(nu) > d:
        if any(x > 0 for x in nu[d:]):
            return 0
        nu = nu[:d]
    num = 1
    den = 1
    for a in range(d):
        for b in range(a + 1, d):
            num *= nu[a] - nu[b] + (b - a)
            den *= b - a
    return num // den


@lru_cache(maxsize=2048)
def _rk_sigma_alpha(alpha: Tuple[int, ...]) -> int:
    e = sum(alpha)
    if e == 0:
        return 1
    a = alpha[0]
    c_max = len(alpha)
    prod_cols = 1
    for k_col in range(1, a + 1):
        ck = sum(1 for p in alpha if p >= k_col)
        prod_cols *= math.comb(2 * ck, ck)
    d_vars = c_max * c_max
    tot_poly = sum(math.comb(d_vars + min(i, e - i) - 1, min(i, e - i)) for i in range(e + 1))
    return min(prod_cols, tot_poly)


# =============================================================================
# 2. 60-Digit `mpmath.iv` Tangent-Plane Concavity Duality Certificate for `dim V_lam`
# =============================================================================


@lru_cache(maxsize=64)
def _unit_kkt_b_weights(d: int, t_scale: int) -> Tuple[float, ...]:
    """
    Solve the strictly concave unit-normalized KKT system on `R_{>0}^{d-1}`:
        maximize  sum_{1 <= i < j <= d} ln(y_i - y_j)   (y_g - y_{g+1} = b_g > 0, y_d = 0)
        subject to  sum_{g=1}^{d-1} t_g * b_g = binom(d, 2),   t_g = t_scale * g * (d - g),
    via 400 deterministic multiplicative Sinkhorn updates `b_g <- b_g * sqrt(gamma_g(b) / t_g)`.
    """
    _require(d >= 2 and t_scale in (1, 2), f"Invalid (d={d}, t_scale={t_scale})")
    if d == 2:
        return (1.0 / float(t_scale),)
    n_pairs = d * (d - 1) // 2
    t_vec = [float(t_scale * g * (d - g)) for g in range(1, d)]
    s0 = sum(t_vec)
    b = [float(n_pairs) / s0 for _ in range(d - 1)]
    for _ in range(400):
        ys = [0.0] * d
        for idx in range(d - 2, -1, -1):
            ys[idx] = ys[idx + 1] + b[idx]
        diff = [0.0] * d
        for i in range(d):
            yi = ys[i]
            for j in range(i + 1, d):
                inv_d = 1.0 / (yi - ys[j])
                diff[i] += inv_d
                diff[j] -= inv_d
        gam = [0.0] * (d - 1)
        run_g = 0.0
        for g in range(d - 1):
            run_g += diff[g]
            gam[g] = run_g
        b_new = [b[g] * math.sqrt(gam[g] / t_vec[g]) for g in range(d - 1)]
        tot_f = sum(t_vec[g] * b_new[g] for g in range(d - 1))
        b = [x * (float(n_pairs) / tot_f) for x in b_new]
    return tuple(b)


@lru_cache(maxsize=64)
def _unit_kkt_iv_stats(d: int, t_scale: int, work_dps: int) -> Tuple[Any, Any, Any, Any]:
    """
    Certified outward-rounded `mpmath.iv` unit-reference KKT statistics `(sum_ln_y, sum_ji_over_y, mu_max_y, log_sf)`
    at exact positive dyadic points `y_1 > y_2 > ... > y_d = 0` (`y_idx = mid(y_{idx+1} + b_unit[idx])`).
    """
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = work_dps
    mpmath.mp.dps = work_dps
    try:
        b_unit = _unit_kkt_b_weights(d, t_scale)
        y_iv = [iv.mpf(0)] * d
        for idx in range(d - 2, -1, -1):
            step_y = iv.mpf(_exact_scalar_to_iv(b_unit[idx], f"b_unit[{idx}]").mid)
            _require(bool(step_y.a > 0), f"Non-positive unit KKT step at idx={idx}")
            y_next = iv.mpf((y_iv[idx + 1] + step_y).mid)
            _require(bool(y_next.a > y_iv[idx + 1].b), f"Non-strict unit KKT reference y at idx={idx}")
            y_iv[idx] = y_next

        gam_y = [iv.mpf(0)] * (d - 1)
        sum_ln_y = iv.mpf(0)
        sum_ji_over_y = iv.mpf(0)
        one_iv = iv.mpf(1)
        for i in range(d - 1):
            yi = y_iv[i]
            row_tail = iv.mpf(0)
            row_prod = one_iv
            for j in range(d - 1, i, -1):
                yij = yi - y_iv[j]
                _require(bool(yij.a > 0), f"Non-positive yij at ({i}, {j})")
                row_prod *= yij
                inv_yij = one_iv / yij
                sum_ji_over_y += iv.mpf(j - i) * inv_yij
                row_tail += inv_yij
                gam_y[j - 1] += row_tail
            sum_ln_y += iv.log(row_prod)

        mu_cands = [gam_y[g] / iv.mpf(t_scale * (g + 1) * (d - (g + 1))) for g in range(d - 1)]
        mu_max_y = _ivmax(*mu_cands)
        log_sf = sum((iv.log(iv.mpf(math.factorial(r))) for r in range(1, d)), iv.mpf(0))
        return sum_ln_y, sum_ji_over_y, mu_max_y, log_sf
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def certify_weyl_f_budget_iv(d: int, t_scale: int, F_budget_iv: object) -> object:
    """
    `[Proved]` 60-digit outward-rounded `mpmath.iv` upper bound on `ln(dim_C V_lambda)` over ALL
    partitions `lambda_1 >= ... >= lambda_d >= 0` satisfying `f(lambda) <= F_budget_iv`, where
    `f(lambda) = sum_{g=1}^{d-1} t_scale * g * (d - g) * (lambda_g - lambda_{g+1})`.

    Soundness proof (`zero root-finding assumption`):
      For ANY strictly decreasing reference point `w_1 > w_2 > ... > w_d = 0` (`w_{ij} = w_i - w_j > 0`),
      concavity of `ln` gives `ln(u_{ij}) <= ln(w_{ij}) - 1 + u_{ij} / w_{ij}` for every factor
      `u_{ij} = (lambda_i - lambda_j) + (j - i) > 0` (`1 <= i < j <= d`). Writing `b_g = lambda_g - lambda_{g+1} >= 0`
      gives `sum_{i<j} (lambda_i - lambda_j) / w_{ij} = sum_{g=1}^{d-1} b_g * gamma_g(w) <= mu_max(w) * f(lambda)`
      where `gamma_g(w) = sum_{i=1}^g sum_{j=g+1}^d 1 / w_{ij}` and `mu_max(w) = max_g (gamma_g(w) / t_g)`.
      Choosing `w_i = S * y_i` with exact positive dyadic scalar `S = mid(F_budget_iv / binom(d, 2)) > 0`
      and exact dyadic unit reference `y_1 > ... > y_d = 0` yields `sum_{i<j} ln(w_{ij}) = binom(d, 2) * ln(S)
      + sum_i ln(prod_{j>i} y_{ij})`, `sum_{i<j} (j - i)/w_{ij} = (1/S) * sum_{i<j} (j - i)/y_{ij}`, and
      `mu_max(w) = mu_max(y) / S`, all evaluated in 60-digit outward `mpmath.iv`.
    """
    _require(d >= 2 and t_scale in (1, 2), f"Invalid (d={d}, t_scale={t_scale})")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    work_dps = max(60, old_iv_dps, old_mp_dps)
    iv.dps = work_dps
    mpmath.mp.dps = work_dps
    try:
        F_iv = iv.mpf(F_budget_iv)
        _require(bool(F_iv.a > 0), f"F_budget_iv must be strictly positive, got {F_iv}")
        if d == 2:
            t1_iv = iv.mpf(t_scale)
            return iv.log(F_iv / t1_iv + iv.mpf(1))

        n_pairs = d * (d - 1) // 2
        sum_ln_y, sum_ji_over_y, mu_max_y, log_sf = _unit_kkt_iv_stats(d, t_scale, work_dps)
        S_pt = iv.mpf((F_iv / iv.mpf(n_pairs)).mid)
        _require(bool(S_pt.a > 0), f"Non-positive KKT scale S_pt={S_pt}")
        return (
            sum_ln_y
            + iv.mpf(n_pairs) * iv.log(S_pt)
            - iv.mpf(n_pairs)
            + (sum_ji_over_y + mu_max_y * F_iv) / S_pt
            - log_sf
        )
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


@lru_cache(maxsize=64)
def _unit_kkt_float_stats(d: int, t_scale: int) -> Tuple[float, float, float]:
    b_unit = _unit_kkt_b_weights(d, t_scale)
    ys = [0.0] * d
    for idx in range(d - 2, -1, -1):
        ys[idx] = ys[idx + 1] + b_unit[idx]
    sum_ln_y = 0.0
    sum_ji_over_y = 0.0
    for i in range(d):
        yi = ys[i]
        for j in range(i + 1, d):
            dy = yi - ys[j]
            sum_ln_y += math.log(dy)
            sum_ji_over_y += float(j - i) / dy
    return sum_ln_y, sum_ji_over_y, _log_superfactorial_float(d)


def _weyl_f_budget_float(d: int, t_scale: int, log_F_budget: float) -> float:
    """Fast float counterpart of `certify_weyl_f_budget_iv` (`returns natural log of dim_C V_lambda`)."""
    if d == 2:
        t1 = float(t_scale)
        if log_F_budget > 50.0:
            return log_F_budget - math.log(t1)
        return math.log(math.exp(log_F_budget) / t1 + 1.0)
    n_pairs = d * (d - 1) // 2
    sum_ln_y, sum_ji_over_y, log_sf = _unit_kkt_float_stats(d, t_scale)
    log_scale = log_F_budget - math.log(float(n_pairs))
    corr = (sum_ji_over_y / math.exp(log_scale)) if log_scale < 55.0 else 0.0
    return sum_ln_y + float(n_pairs) * log_scale + corr - log_sf


# =============================================================================
# 3. Outward-Rounded 60-Digit `mpmath.iv` Part-5 E2E Bridge (`A_0 + A_1 + Visits`)
# =============================================================================


def _positive_isotropic_shell_coeffs(k: int) -> List[Tuple[int, int]]:
    """Exact positive coefficients `(deg, p_deg)` of `p(xi) = xi * prod_{1 <= a < k} (xi^2 - a^2)` (`Lemma 28.1`)."""
    coeffs: Dict[int, int] = {1: 1}
    for a in range(1, k):
        a2 = a * a
        nxt: Dict[int, int] = {}
        for deg, c_val in coeffs.items():
            nxt[deg + 2] = nxt.get(deg + 2, 0) + c_val
            nxt[deg] = nxt.get(deg, 0) - a2 * c_val
        coeffs = nxt
    return sorted((deg, c_val) for deg, c_val in coeffs.items() if c_val > 0)


_ISOTROPIC_SHELL_POS_COEFFS: Dict[int, List[Tuple[int, int]]] = {
    k: _positive_isotropic_shell_coeffs(k) for k in range(1, 9)
}


def _certified_c0_iv(log2_M_iv: object, *, tau_a: Fraction = Fraction(1, 64)) -> object:
    """
    Outward-rounded 60-digit `mpmath.iv` certification of the short-dual output norm ratio
    `c_0(M) = R_{1,2b}(M) / M` (`sharpening Proposition 38.2(b) / Theorem 38.3(a)'s R_1 = 12 M
    via Lemma 28.1 isotropic polynomial short-shell bounds, Lemma A.2(b) Gaussian tails,
    Lemma A.6(b) even-form proper-subspace avoidance, and Proposition B.2 TV certification`),
    with zero `float64` intermediates and zero ad-hoc `* 1.0001` multipliers.
    Monotonically valid for all `M >= 2^{max(8, log2_M_iv.a)}`.
    """
    tau_q = Fraction(tau_a)
    _require(Fraction(0, 1) < tau_q < Fraction(1, 1), f"Expected tau_a in (0, 1), got {tau_a!r}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        m_in = _check_finite_iv(log2_M_iv, "log2_M_iv")
        lo_m = max(iv.mpf(8).a, m_in.a)
        cap_e = min(lo_m, iv.mpf(80).a)
        exp_cap = iv.mpf([cap_e, cap_e])
        m_cap = iv.mpf(2) ** exp_cap
        ln_m_cap = iv.log(m_cap)
        sqrt_m_cap = iv.sqrt(m_cap)
        inv_sqrt_m = iv.mpf(1) / sqrt_m_cap
        tau_iv = _iv_q(tau_q)
        rho = iv.mpf(1) - tau_iv
        sqrt_half_9 = iv.sqrt(_iv_q(Fraction(9, 2)))

        best_c0: Optional[object] = None
        for u_q in (Fraction(7, 2), Fraction(9, 2), Fraction(11, 2), Fraction(13, 2), Fraction(8, 1)):
            u_iv = _iv_q(u_q)
            gamma = (iv.mpf(1) + u_iv * inv_sqrt_m) / rho
            if not bool(u_iv.a > _iv_q(Fraction(1, 4)).b):
                continue
            exp_xdec = iv.exp(-_iv_q(Fraction(1, 2)) * u_iv * u_iv)
            rem_tail = (sqrt_half_9 * gamma - iv.mpf(1)) * sqrt_m_cap
            if not bool(rem_tail.a > _iv_q(Fraction(1, 4)).b):
                continue
            exp_xtail = iv.exp(-_iv_q(Fraction(1, 2)) * rem_tail * rem_tail)
            sh_sum = iv.mpf(0)
            for k_sh in range(1, 9):
                pos = _ISOTROPIC_SHELL_POS_COEFFS[k_sh]
                fac_q = Fraction(2 * len(pos), math.factorial(2 * k_sh - 1))
                for deg, c_val in pos:
                    c_term = fac_q * Fraction(c_val * (k_sh ** deg), 1)
                    ln_term = (
                        iv.log(_iv_q(c_term))
                        + iv.mpf(deg) * ln_m_cap
                        - _iv_q(Fraction(k_sh, 4)) * (gamma * gamma) * m_cap
                    )
                    sh_sum += iv.exp(ln_term)
            if not bool((sh_sum + exp_xtail).b < _iv_q(Fraction(1, 5)).a):
                continue
            delta_lam = (sh_sum + exp_xtail) / (iv.mpf(1) - exp_xtail)
            delta_c = _iv_q(Fraction(1, 10000)) + exp_xdec + delta_lam
            tv_samp = iv.sqrt(iv.mpf(2) * delta_c + iv.mpf(3) * delta_lam) + _iv_q(Fraction(5, 1000))
            if not bool(tv_samp.b < _iv_q(Fraction(9, 20)).a):
                continue
            for alp_q in (
                Fraction(53, 50),
                Fraction(11, 10),
                Fraction(57, 50),
                Fraction(119, 100),
                Fraction(5, 4),
                Fraction(33, 25),
                Fraction(7, 5),
            ):
                alp = _iv_q(alp_q)
                alp2 = alp * alp
                rem_t2 = ((sqrt_half_9 / alp) * gamma - iv.mpf(1)) * sqrt_m_cap
                if not bool(rem_t2.a > _iv_q(Fraction(1, 4)).b):
                    continue
                et2 = iv.exp(-_iv_q(Fraction(1, 2)) * rem_t2 * rem_t2)
                sh2 = iv.mpf(0)
                for k_sh in range(1, 9):
                    pos = _ISOTROPIC_SHELL_POS_COEFFS[k_sh]
                    fac_q = Fraction(2 * len(pos), math.factorial(2 * k_sh - 1))
                    for deg, c_val in pos:
                        c_term = fac_q * Fraction(c_val * (k_sh ** deg), 1)
                        ln_term = (
                            iv.log(_iv_q(c_term))
                            + iv.mpf(deg) * ln_m_cap
                            - (_iv_q(Fraction(k_sh, 4)) * (gamma * gamma) * m_cap) / alp2
                        )
                        sh2 += iv.exp(ln_term)
                if not bool((sh2 + et2).b < _iv_q(Fraction(4, 5)).a):
                    continue
                rho_sub = (sh2 + et2) / (iv.mpf(1) - et2)
                p_sub = (iv.mpf(1) + rho_sub) / alp
                avail = _iv_q(Fraction(29, 30)) - p_sub - tv_samp
                if not bool(avail.a > _iv_q(Fraction(1, 100)).b):
                    continue
                x_norm = -iv.log(avail)
                cand_c0 = (gamma / (iv.mpf(4) * iv.pi)) * (iv.mpf(1) + iv.sqrt(iv.mpf(2) * x_norm) * inv_sqrt_m)
                if best_c0 is None or bool(cand_c0.b < best_c0.b):  # type: ignore[union-attr]
                    best_c0 = cand_c0
        _require(best_c0 is not None, f"Failed outward c_0 certification at log2_M={log2_M_iv!r}, tau_a={tau_q}")
        return best_c0
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def evaluate_part5_e2e_proved_iv(
    log2_M_peak_iv: object,
    log2_D_stage1_iv: object,
    *,
    d_weights: int,
    tau: int,
    N_places: int,
    beta_input: int,
    J_planted: int = 1,
    k_R: int = 2,
    eta: Optional[Fraction] = None,
) -> Dict[str, Any]:
    """
    Outward-rounded 60-digit `mpmath.iv` Part-5 (`A_0` dual-halving + `A_1` online DGS + outer `Approx`
    visits) subroutine quantum gate & copy upper bound for arbitrary large `log2_M_peak >= 64`.
    Enforces the `Definition C.2` total input bit-length contract `<((U, h), eta)>_{C.2} <= beta_input`
    (`beta_input >= d_weights * (1 + N_places^2) + 2 * d_weights^2 * N_places + <eta>_{C.2}`).
    Quantum gates (`log2_e2e_gates_ub`) and classical outer operations (`log2_classical_ops_ub`)
    are accounted strictly in their respective units (`never max()-merged`).
    """
    default_eta = Fraction(1, 2 * max(1, N_places))
    if eta is None:
        eta_q = default_eta
    else:
        _require(
            isinstance(eta, Fraction) or (isinstance(eta, int) and not isinstance(eta, bool)),
            f"eta must be Fraction or int in evaluate_part5_e2e_proved_iv, got {eta!r}",
        )
        eta_q = Fraction(eta)
        _require(eta_q > 0, f"eta must be strictly positive in evaluate_part5_e2e_proved_iv, got {eta_q}")
    min_c2 = min_real_on_c2_beta(N_places, d_weights, eta_q=eta_q if eta is not None else None)
    _require(
        isinstance(beta_input, int) and not isinstance(beta_input, bool) and beta_input >= min_c2,
        f"Definition C.2 total input bit-length beta_input={beta_input!r} is below minimum {min_c2} "
        f"for (N_places={N_places}, rank={d_weights})",
    )
    beta_in_int = int(beta_input)
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = 60
    mpmath.mp.dps = 60
    try:
        LOG2 = iv.log(2)
        log2_M = _ivmax(iv.mpf(64), iv.mpf(log2_M_peak_iv))
        log2_D = iv.mpf(log2_D_stage1_iv)
        log2_B = iv.mpf(12) * (log2_M + _iv_log2(iv.mpf(max(16, beta_in_int))))

        c0_I_iv = _certified_c0_iv(log2_M, tau_a=Fraction(31, 100))
        c0_II_iv = _certified_c0_iv(log2_M, tau_a=Fraction(1, 64))
        log2_r1_I = log2_M + _iv_log2(c0_I_iv)
        log2_r1_II = log2_M + _iv_log2(c0_II_iv)

        def _collim_and_prep_iv(log2_R_work: object, min_i: int) -> Tuple[object, object]:
            kap_int = max(7, int(mpmath.ceil((_iv_log2(iv.mpf("3.5")) + log2_R_work).b)))
            if min_i == 2:
                if kap_int % 2 == 0:
                    s_ev = (kap_int - 4) // 2
                    log2_i2 = iv.mpf(kap_int + 2) * log2_M + iv.mpf(s_ev) * _iv_log2(iv.mpf("4.5"))
                    log2_j3 = iv.mpf(kap_int + 2) * log2_M + iv.mpf(s_ev - 1) * _iv_log2(iv.mpf("4.5")) - iv.mpf(1)
                    log2_ncopy = _iv_log2_sum([log2_i2, log2_j3]) + iv.mpf("1e-9")
                else:
                    s_od = (kap_int - 5) // 2
                    log2_ncopy = iv.mpf(kap_int + 3) * log2_M + iv.mpf(s_od) * _iv_log2(iv.mpf("4.5")) - iv.mpf(1) + iv.mpf("1e-9")
            else:
                if kap_int % 2 == 1:
                    s_o = (kap_int - 5) // 2
                    log2_ncopy = iv.mpf(kap_int + 3) * log2_M + iv.mpf(s_o) * _iv_log2(iv.mpf("4.5")) - iv.mpf(1) + iv.mpf("1e-9")
                else:
                    s_o = (kap_int - 6) // 2
                    log2_ncopy = iv.mpf(kap_int + 4) * log2_M + iv.mpf(s_o) * _iv_log2(iv.mpf("4.5")) - iv.mpf(2) + iv.mpf("1e-9")

            km1 = max(1, kap_int - 1)
            log2_g_mul = iv.mpf(3) * log2_M + iv.mpf(3) * _iv_log2(iv.mpf(km1)) + _iv_log2(iv.mpf("28.1"))
            log2_col_leaf = _iv_log2_sum([_iv_log2(iv.mpf(12)) + log2_g_mul, iv.mpf(4) * log2_M + iv.mpf(3)])

            d_prep = iv.mpf("2.0001") * log2_ncopy * LOG2
            for _ in range(4):
                log2_r_2d = _iv_log2_sum([log2_M, _iv_log2(iv.mpf(2) * d_prep)])
                a2_p = (iv.mpf(49) / (iv.mpf(16) * iv.pi)) * (iv.log(iv.mpf(20)) + log2_M * LOG2 + iv.mpf("0.5") * log2_r_2d * LOG2) + iv.mpf(2)
                log2_nu = _iv_log2(iv.mpf(8) * d_prep) + log2_r_2d + (iv.mpf(8) / iv.mpf(49)) * iv.pi * a2_p / LOG2
                d_prep = (iv.mpf(2) * log2_ncopy * LOG2 + iv.mpf(12) * LOG2 + (log2_M + log2_nu) * LOG2) * iv.mpf("1.0001")
            log2_inv_eps1 = iv.mpf(8) + log2_ncopy + log2_nu
            b_mant = iv.mpf(2) * log2_inv_eps1 + log2_M + iv.mpf(24)
            log2_n_aa = _iv_log2(iv.mpf(9) * (iv.mpf(4) + iv.mpf(2) * log2_inv_eps1))
            log2_s_star = iv.mpf("0.5") * (_iv_log2(a2_p / iv.mpf(3)) + log2_R_work + log2_r_2d)
            log2_R1_eff = _ivmax(log2_R_work, iv.mpf(2) * log2_r1_II)
            log2_b_Y = _iv_log2_sum([log2_M + _iv_log2(iv.mpf("0.5") * log2_R1_eff), log2_B + iv.mpf(2)])
            log2_b_T = _iv_log2_sum([log2_M + _iv_log2(log2_s_star), log2_B + iv.mpf(2)])
            log2_b_Z = _iv_log2_sum([log2_B + iv.mpf(2), _iv_log2(log2_nu + iv.mpf(4) * log2_s_star + iv.mpf(32))])
            n0_kl = iv.mpf(3) + iv.mpf(2) * iv.sqrt(a2_p * b_mant)
            n_exp_m = iv.mpf(16) + iv.mpf(2) * _iv_log2(n0_kl) + b_mant / iv.mpf(10)
            log2_g_A_wt = log2_M + iv.mpf(2) + _iv_log2(n0_kl * n_exp_m) + _iv_log2(iv.mpf(10)) + iv.mpf(2) * _iv_log2(b_mant)
            log2_g_A_ct = iv.mpf(2) * log2_M + _iv_log2(iv.mpf(10)) + iv.mpf(2) * _ivmax(log2_b_Y, _iv_log2(b_mant)) + iv.mpf(1)
            log2_g_A_rt = log2_M + iv.mpf(3) + _iv_log2(_iv_log2(iv.mpf(4) * n0_kl)) + _iv_log2(b_mant) + _iv_log2(iv.mpf(16) * log2_inv_eps1)
            log2_P1 = log2_nu + log2_n_aa + _iv_log2_sum([log2_g_A_wt, log2_g_A_ct, log2_g_A_rt])
            w_rns_i = max(8, int(mpmath.ceil(mpmath.mpf((log2_b_T + iv.mpf(2)).b))))
            W_rns_i = w_rns_i + 2
            l_W_rns = _iv_log2(iv.mpf(W_rns_i))
            l_npW = _iv_log2_sum([iv.mpf(1) + log2_b_T, _iv_log2(iv.mpf(3 * w_rns_i + 8))])
            log2_P2_rank = _iv_log2_sum([
                _iv_log2(iv.mpf(320)) + iv.mpf(2) * l_W_rns + (iv.mpf(3) * iv.mpf(w_rns_i)) / iv.mpf(2),
                _iv_log2(iv.mpf(40)) + iv.mpf(2) * l_npW,
                _iv_log2(iv.mpf(640)) + log2_M + log2_nu + l_npW + _iv_log2_sum([log2_b_Y, l_W_rns]),
                l_npW + l_W_rns + _iv_log2_sum([
                    _iv_log2(iv.mpf(120)) + iv.mpf(2) * log2_M + log2_nu,
                    _iv_log2(iv.mpf(80)) + log2_M + l_W_rns,
                ]),
            ])
            log2_P2 = _iv_log2_sum([
                log2_P2_rank,
                _iv_log2(iv.mpf(28)) + iv.mpf(3) * log2_M + iv.mpf(2) * log2_b_T,
                iv.mpf(2) * log2_M + log2_nu + iv.mpf(5) + log2_b_T + log2_b_Y,
            ])
            log2_P3 = iv.mpf(2) * log2_M + log2_nu + iv.mpf(6) + iv.mpf(2) * _ivmax(log2_b_Z, log2_b_Y)
            log2_P4 = iv.mpf(3) * log2_M + iv.mpf(3) * _iv_log2(iv.mpf(km1 + 1)) + _iv_log2(iv.mpf(30))
            log2_prep = _iv_log2_sum([log2_P1, log2_P2, log2_P3, log2_P4])
            log2_core = _iv_log2_sum([log2_ncopy + log2_prep, log2_ncopy + log2_col_leaf])
            return log2_ncopy, log2_core

        # Online A_1 (`tau = 1/2`, `min_i = 2`):
        log2_R_on = iv.mpf(2) * log2_r1_II - iv.mpf(1)
        log2_nc_on, log2_core_on = _collim_and_prep_iv(log2_R_on, 2)
        log2_Qc_on = iv.mpf("0.5") * log2_M + iv.mpf("0.5") * log2_R_on + iv.mpf(6)
        log2_trep_on = _iv_log2(iv.mpf(8) + iv.mpf("0.5") * log2_Qc_on)
        log2_A1_1call = iv.mpf(1) + log2_trep_on + log2_Qc_on + log2_core_on

        # Verified A_0 (`Phase I min_i = 2` + `Phase II min_i = 3`):
        log2_R_I = _iv_log2(iv.mpf("2.40")) + iv.mpf(2) * log2_r1_I - iv.mpf(1)
        log2_nc_I, log2_core_I = _collim_and_prep_iv(log2_R_I, 2)
        log2_Qc_I = iv.mpf("0.5") * log2_M + iv.mpf("0.5") * log2_R_I + iv.mpf(5)
        log2_rnds_I = log2_B + iv.mpf(5)
        log2_samp_I = log2_M + _iv_log2(iv.mpf(30) * (log2_M + log2_rnds_I + iv.mpf(6)))
        log2_A0_I = log2_rnds_I + log2_samp_I + iv.mpf(2) + iv.mpf("1.5") * log2_Qc_I + log2_core_I

        log2_R_II = _iv_log2(iv.mpf("2.01")) + iv.mpf(2) * log2_r1_II
        log2_nc_II, log2_core_II = _collim_and_prep_iv(log2_R_II, 3)
        log2_Qc_II = iv.mpf("0.5") * log2_M + iv.mpf("0.5") * log2_R_II + iv.mpf(8)
        log2_A0_II = _iv_log2(iv.mpf(3)) + log2_samp_I + iv.mpf(2) + iv.mpf("1.5") * log2_Qc_II + log2_core_II
        log2_V_A0 = _iv_log2(iv.mpf(40)) + iv.mpf(5) * log2_M + iv.mpf(2) * log2_B + iv.mpf(2)
        log2_A0_ver = _iv_log2(iv.mpf(4) / iv.mpf(3)) + _iv_log2_sum([log2_A0_I, log2_A0_II, log2_V_A0])

        A0_init = iv.mpf(24 * max(16, beta_in_int)) + iv.mpf(16) * iv.log(iv.mpf(2 * max(2, d_weights) * N_places)) + iv.mpf(1)
        eta_eff = min(eta_q, default_eta)
        A_star = _iv_q(eta_eff / (4 * tau))
        N_outer = iv.mpf(2) + iv.mpf(4 * tau) * _ivmax(iv.mpf(0), iv.log(A0_init / A_star))
        log2_visits_s2 = _iv_log2(N_outer) + iv.mpf(max(1, d_weights - 1)) * log2_D + iv.mpf(2) * log2_M
        if J_planted <= 1:
            log2_outer_calls = iv.mpf(0)
        else:
            log2_outer_calls = _iv_log2(iv.mpf(144 * max(2, k_R))) + iv.mpf(k_R * k_R) / iv.mpf(4) + iv.mpf(k_R)
        log2_total_visits = log2_outer_calls + log2_visits_s2
        log2_cls_ops = log2_outer_calls + iv.mpf(3) * log2_M + iv.mpf(2) * log2_B + iv.mpf(20)

        log2_per_visit_gates = _ivmax(log2_A1_1call, log2_A0_ver)
        log2_e2e_gates = log2_total_visits + log2_per_visit_gates
        log2_e2e_copies = log2_total_visits + _ivmax(log2_nc_on + log2_Qc_on + log2_trep_on, log2_nc_II + log2_Qc_II + log2_samp_I + iv.mpf(3))

        two_m_sq_iv = iv.mpf(2) * log2_M * log2_M
        return {
            "beta_input_c2_bits": beta_in_int,
            "log2_B_gram_bits_ub": _iv_upper_float(log2_B),
            "log2_total_visits_ub": _iv_upper_float(log2_total_visits),
            "log2_total_visits_ub_dec": format_iv_ub_decimal(log2_total_visits, sig_digits=50),
            "log2_total_visits_ub_dec2": _iv_ceil_dec_str(log2_total_visits, 2),
            "log2_1call_A1_gates_ub": _iv_upper_float(log2_A1_1call),
            "log2_A0_verified_gates_ub": _iv_upper_float(log2_A0_ver),
            "log2_classical_ops_ub": _iv_upper_float(log2_cls_ops),
            "log2_classical_ops_ub_dec": format_iv_ub_decimal(log2_cls_ops, sig_digits=50),
            "log2_classical_ops_ub_dec2": _iv_ceil_dec_str(log2_cls_ops, 2),
            "log2_e2e_copies_ub": _iv_upper_float(log2_e2e_copies),
            "log2_e2e_copies_ub_dec": format_iv_ub_decimal(log2_e2e_copies, sig_digits=50),
            "log2_e2e_copies_ub_dec2": _iv_ceil_dec_str(log2_e2e_copies, 2),
            "log2_e2e_gates_ub": _iv_upper_float(log2_e2e_gates),
            "log2_e2e_gates_ub_dec": format_iv_ub_decimal(log2_e2e_gates, sig_digits=50),
            "log2_e2e_gates_ub_dec2": _iv_ceil_dec_str(log2_e2e_gates, 2),
            "two_log2_M_sq_ub": _iv_upper_float(two_m_sq_iv),
            "two_log2_M_sq_ub_dec": format_iv_ub_decimal(two_m_sq_iv, sig_digits=50),
            "two_log2_M_sq_ub_dec2": _iv_ceil_dec_str(two_m_sq_iv, 2),
        }
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def evaluate_part5_e2e_conditioned_babai_float(
    log2_M_peak: float,
    log2_D_stage1: float,
    *,
    d_weights: int,
    tau: int,
    N_places: int,
    beta_input: int,
    J_planted: int = 1,
    k_R: int = 2,
    eta: Optional[float] = None,
) -> Dict[str, float]:
    """
    Buildable conditioned Babai / Gaussian-heuristic collimation (`[YLC14]` coset amplitude
    amplification + `[MW01]` RNS preparation + online `A_1`) log-domain Part-5 accounting (`[Heuristic]`).
    Quantum gates and classical operations are tracked strictly in separate fields.
    """
    log2_M_eff = max(8.0, float(log2_M_peak))
    log2_B_eff = max(10.0, 12.0 * (log2_M_eff + math.log2(float(max(16, int(beta_input))))))
    log2_r1_2b = log2_M_eff + math.log2(0.0808)
    log2_R_work = max(1.0, 2.0 * log2_r1_2b - 1.0)
    kappa_cb = max(7, int(math.ceil(math.log2(2.25) + log2_R_work)))
    l_rem = kappa_cb - 2
    n_2bit = l_rem // 2
    n_1bit = l_rem % 2
    log2_N_copy = float(n_2bit) * (2.0 * log2_M_eff + 1.0) + float(n_1bit) * (2.0 * log2_M_eff - 1.0)
    log2_G_prep_leaf = max(4.0 * log2_M_eff + 14.0, 3.0 * log2_M_eff + log2_B_eff + 10.0)
    log2_G_collim_leaf = 2.0 * log2_M_eff + math.log2(float(kappa_cb)) + 5.0
    log2_core = log2_N_copy + max(log2_G_prep_leaf, log2_G_collim_leaf) + 0.1
    log2_Q_c = max(1.0, 0.5 * log2_M_eff + 0.5 * log2_R_work + 1.5)
    log2_A1_single = log2_core + 0.5 * log2_Q_c + 2.0
    log2_rounds_a0 = max(1.0, log2_B_eff - log2_M_eff + 4.0)
    log2_samples_a0 = log2_M_eff + math.log2(30.0 * (log2_M_eff + log2_rounds_a0))
    log2_A0_total = math.log2(log2_rounds_a0) + log2_samples_a0 + log2_A1_single

    A0_init = 24.0 * float(max(16, int(beta_input))) + 16.0 * math.log(2.0 * float(max(2, d_weights) * N_places)) + 1.0
    eta_cb_def = 1.0 / float(2 * max(1, N_places))
    eta_cb_eff = min(float(eta), eta_cb_def) if (eta is not None and float(eta) > 0.0) else eta_cb_def
    A_star = eta_cb_eff / float(4 * tau)
    N_outer = 1 + max(0, int(math.ceil(4.0 * float(tau) * math.log(max(1.0, A0_init / A_star)))))
    log2_visits = math.log2(float(N_outer)) + float(max(1, d_weights - 1)) * float(log2_D_stage1) + 2.0 * log2_M_eff
    if J_planted > 1:
        log2_visits += math.log2(144.0 * float(max(2, k_R))) + 0.25 * float(k_R * k_R) + float(k_R)
    log2_cls_ops = log2_visits + 3.0 * log2_M_eff + 2.0 * log2_B_eff + 20.0
    log2_e2e_gates = log2_visits + max(log2_A1_single, log2_A0_total)
    log2_e2e_copies = log2_visits + log2_N_copy + 0.5 * log2_Q_c + log2_samples_a0 + math.log2(log2_rounds_a0)
    return {
        "kappa_conditioned_babai": float(kappa_cb),
        "log2_N_copy_1call": log2_N_copy,
        "log2_A1_1call_gates": log2_A1_single,
        "log2_A0_exec_gates": log2_A0_total,
        "log2_total_visits": log2_visits,
        "log2_classical_ops": log2_cls_ops,
        "log2_e2e_copies": log2_e2e_copies,
        "log2_e2e_gates": log2_e2e_gates,
        "two_log2_M_sq": 2.0 * log2_M_eff * log2_M_eff,
    }


# =============================================================================
# 4. Conditional Conjugate-Invariant CM Bi-Shape Reference Solver & Certifier
# =============================================================================


@lru_cache(maxsize=512)
def _solve_and_certify_cm_bishape_stage12_core(
    n_ring: int,
    k_star: int,
    *,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    n_places_override: Optional[int] = None,
    eta_override: Optional[Fraction] = None,
    ln_a0_override_f: Optional[float | int | Fraction | Decimal] = None,
    m_tr_mult: int = 1,
) -> Dict[str, Any]:
    """
    `beta_input`-independent Stage-1/Stage-2 60-digit `mpmath.iv` bootstrap core for
    `solve_and_certify_cm_bishape_iv` (`by Remark 23.7, Stage-1/2 dyadics, c_1, log2_M,
    and log2_r_int do not depend on Definition C.2 beta_input, J_planted, or inner RankTwo`).
    """
    if n_places_override is None:
        _check_power_of_two_n(n_ring, min_n=4)
        N = n_ring // 2
    else:
        _require(
            isinstance(n_places_override, int) and not isinstance(n_places_override, bool) and n_places_override >= 1,
            f"Invalid n_places_override={n_places_override!r}",
        )
        N = n_places_override
    _require(isinstance(k_star, int) and not isinstance(k_star, bool) and k_star >= 2, f"k_star must be int >= 2, got {k_star!r}")
    _require(isinstance(m_tr_mult, int) and not isinstance(m_tr_mult, bool) and m_tr_mult >= 1, f"m_tr_mult must be int >= 1, got {m_tr_mult!r}")
    if ln_a0_override_f is not None:
        _exact_scalar_to_iv(ln_a0_override_f, "ln_a0_override_f")
    if eta_override is not None and isinstance(eta_override, float):
        _check_finite_float(eta_override, "eta_override")
    k = k_star
    fdim = k * (k - 1)
    tau = 2 * ((k * k) // 4)
    g_max = k // 2
    E0 = max(20, 2 * math.ceil(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2))
    used_cauchy = k >= 6
    eta_frac = Fraction(eta_override) if eta_override is not None else Fraction(1, 2 * max(1, N))
    _require(eta_frac > 0, f"eta_override must be positive, got {eta_frac}")
    eta_f = float(eta_frac)
    mtr_log_f = math.log(float(m_tr_mult)) if m_tr_mult > 1 else 0.0
    gamma_I_f = 0.75
    delta_y_f = 0.02
    c_phi_f = math.log(4.0)
    snap_w_f = math.log(1.0 + 2.0 ** -10)
    e_star_extra = 4
    e_list = list(range(2, E0 + 1, 2))

    # --- Phase A: Fast pure-stdlib float fixed-point with exact 10-bit dyadic snaps ---
    vth_N_f = 0.5 * math.log(_theta_sq_c6_float(N, math.log(float(max(1, N))), p_fail=0.25, is_complex=True)) + mtr_log_f
    vth_sq_f = 0.5 * math.log(_theta_sq_c6_float(N, 0.0, p_fail=0.25, is_complex=False))
    log_fact_bi_f = 2.0 * _log_superfactorial_float(k)
    pi_k_f = _log_max_pi_col_float(k)

    def z_sesq_f(lw: float) -> float:
        return 2.0 * _log_max_weyl_dim_float(k, lw) + vth_sq_f + 0.5 * math.log(201.0)

    def z_s2_f(ll: float) -> float:
        ld_nu = 2.0 * _log_max_weyl_dim_float(k, ll)
        ld_dnu = ld_nu + log_fact_bi_f
        l_pi = 0.5 * (min(ld_dnu, 2.0 * math.exp(ll) * pi_k_f) if ll < 50.0 else ld_dnu)
        return math.log(12.04) + (vth_sq_f - vth_N_f) + 2.0 * ld_nu + l_pi + z_sesq_f(ll + math.log(2.0))

    def c_ser_f(ll: float) -> float:
        tot = sum((0.5 ** j) * z_s2_f(ll + float(j) * math.log(2.0)) for j in range(45))
        z45 = z_s2_f(ll + 45.0 * math.log(2.0))
        tail = (0.5 ** 44) * (z45 + 3.5 * float(fdim) * math.log(2.0))
        return 2.0 * vth_N_f + c_phi_f + tot + tail + 1e-9

    Nh = max(1, N // 2)
    if N == 1:
        base_cm_log_a0_f = math.log(6.0)
    else:
        vth_Nh_f = 0.5 * math.log(_theta_sq_c6_float(Nh, math.log(float(Nh)), p_fail=0.25, is_complex=True))
        v_sq_nh_f = 0.5 * math.log(_theta_sq_c6_float(Nh, 0.0, p_fail=0.25, is_complex=False))
        pi4_f = _log_max_pi_col_float(4)
        sf4_f = _log_superfactorial_float(4)
        tot_nh_f = 0.0
        for j in range(45):
            ll4 = float(j) * math.log(2.0)
            ld4 = _log_max_weyl_dim_float(4, ll4)
            lpi4 = 0.5 * min(ld4 + sf4_f, (2.0 ** j) * pi4_f)
            tot_nh_f += (0.5 ** j) * (math.log(12.04) + (v_sq_nh_f - vth_Nh_f) + 2.0 * ld4 + lpi4)
        ld4_45 = _log_max_weyl_dim_float(4, 45.0 * math.log(2.0))
        z45_4_f = math.log(12.04) + (v_sq_nh_f - vth_Nh_f) + 2.0 * ld4_45 + 0.5 * (ld4_45 + sf4_f)
        c1_rk2_f = 2.0 * vth_Nh_f + math.log(4.0) + tot_nh_f + (0.5 ** 44) * (z45_4_f + 15.0 * math.log(2.0)) + 1e-9
        base_cm_log_a0_f = max(math.log(6.0), 0.1875 + c1_rk2_f)
    if ln_a0_override_f is not None:
        a0_m, a0_e, log_a0_f = _snap_a0_override_certified(ln_a0_override_f)
    else:
        a0_m, a0_e, log_a0_f = _snap_10bit_float(base_cm_log_a0_f)

    lw_exact_f: Dict[Tuple[int, int], float] = {}
    lw_cauchy_f: Dict[Tuple[int, int], float] = {}
    max_np = 0
    if not used_cauchy:
        c_mu_f = {cv: c_ser_f(math.log(float((2 * cv) if (cv % 2 == 0) else (2 * cv + 2)))) for cv in range(1, E0 + 1)}
        sesq_f = {cv: z_sesq_f(math.log(float((2 * cv) if (cv % 2 == 0) else (2 * cv + 2)))) + math.log(2.0) for cv in range(1, E0 + 1)}
        parts_all = {sv: _partitions_bounded(sv, g_max) for sv in range(0, E0 + 1)}
        best_cs_f = 0.0
        for g in range(1, g_max + 1):
            t_bi = 2 * g * (k - g)
            eg = 2 * t_bi + e_star_extra
            cs_acc = 0.0
            np_cnt = 0
            valid_g: Dict[int, List[Tuple[Tuple[int, ...], int, int]]] = {}
            for sv in range(0, E0 + 1):
                lst: List[Tuple[Tuple[int, ...], int, int]] = []
                for al in parts_all[sv]:
                    if len(al) <= min(g, k - g):
                        dx = _weyl_dim_int(g, al) * _weyl_dim_int(k - g, al)
                        if dx > 0:
                            lst.append((al, dx, _rk_sigma_alpha(al)))
                valid_g[sv] = lst
            for ev in range(0, E0 + 1, 2):
                bl: List[float] = []
                for s1 in range(0, ev + 1):
                    s2 = ev - s1
                    if (s1 - s2) % 2 != 0 or s1 > s2:
                        continue
                    for i1, (a1, d1, r1) in enumerate(valid_g[s1]):
                        for i2 in range(i1 if s1 == s2 else 0, len(valid_g[s2])):
                            a2, d2, r2 = valid_g[s2][i2]
                            off = (s1 != s2) or (i1 != i2)
                            dxp = (2 if off else 1) * d1 * d2
                            rkp = r1 * r2
                            if ev < eg:
                                np_cnt += 1
                                cs_acc += float(1 << t_bi) * float(dxp) * math.sqrt(float(rkp))
                            if ev >= 2:
                                cmx = max(a1[0] if a1 else 0, a2[0] if a2 else 0)
                                q1 = (a1[0] + len(a1) - 1) if a1 else 1
                                q2 = (a2[0] + len(a2) - 1) if a2 else 1
                                pq = 0.5 * float(s1) * math.log(float(q1)) + 0.5 * float(s2) * math.log(float(q2))
                                bl.append(
                                    snap_w_f + float(t_bi) * math.log(2.0) + math.log(float(dxp))
                                    + math.log(float(rkp)) + pq + 0.5 * c_mu_f[cmx] + (sesq_f[cmx] if off else 0.0)
                                )
                if ev >= 2 and bl:
                    lw_exact_f[(g, ev)] = _logsumexp_float(bl)
            best_cs_f = max(best_cs_f, cs_acc)
            max_np = max(max_np, np_cnt)
        log_c_star_f = math.log(best_cs_f)
    else:
        max_eg = 2 * tau + e_star_extra
        dp = [[0] * (max_eg + 1) for _ in range(k + 1)]
        dp[0][0] = 1
        for r0 in range(1, k + 1):
            row = dp[r0 - 1][:]
            for si in range(r0, max_eg + 1):
                row[si] += row[si - r0]
            dp[r0] = row
        half_cmu_f = {ev: 0.5 * c_ser_f(math.log(float(2 * ev))) for ev in e_list}
        sesq_2e_f = {ev: z_sesq_f(math.log(float(2 * ev))) + math.log(2.0) for ev in e_list}
        cs_lse_f: List[float] = []
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            np_cnt = sum(
                dp[g][s1] * dp[g][ev - s1]
                for ev in range(0, eg, 2)
                for s1 in range(0, ev + 1)
                if (2 * s1 - ev) % 2 == 0
            )
            max_np = max(max_np, np_cnt)
            d_vars = 2 * g * g
            cs_terms = [float(tg) * math.log(2.0)]
            for ev in e_list:
                mv = ev // 2
                rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                lrk = min(float(ev) * math.log(4.0), math.log(rk_rat.numerator) - math.log(rk_rat.denominator))
                lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                plk = 0.5 * float(ev) * math.log(float(ev))
                lw_cauchy_f[(g, ev)] = snap_w_f + float(tg) * math.log(2.0) + lbin + lrk + plk + half_cmu_f[ev] + sesq_2e_f[ev]
                if ev < eg:
                    cs_terms.append(float(tg) * math.log(2.0) + lbin + 0.5 * lrk)
            cs_lse_f.append(_logsumexp_float(cs_terms))
        log_c_star_f = max(cs_lse_f)

    log_max_np_f = math.log(float(max_np))
    c1_val_f = c_ser_f(0.0)
    w_dom_f = 256.0 / 127.0
    ups_f = 1.0 + (25.0 / 16.0) * (gamma_I_f ** 2)
    a_ups_f = 1.5 * w_dom_f * ups_f
    norm_c_f = (4.0 / 3.0) * 1.016 * 32.04
    kp_f = ((gamma_I_f ** 2) / ups_f) * (2.0 / 3.0)
    b_num_f = 256.0 / (math.pi * kp_f)

    # Uniform Stage-1 cutoff `D_g = D_stage2` across all `1 <= g <= g_max` (preserving Section-21.1
    # descending-`l` SquareRoot induction unconditionally across all weights `g'`):
    # Under adaptive `Phi(nu)` KKT (`multiscale_adaptive=True`), `(k - 1) * D >= 2 * tau * (k - 1) * M_eff`
    # cancels `(k - 1)` identically, giving uniform `D_g = D_stage2 = 2 * tau * M_eff` (`= 4 * M_eff` at `k = 2`).
    d1_mult_over_M = float(2 * tau) if multiscale_adaptive else float(4 * tau)
    d_stage2_mult_over_M = d1_mult_over_M

    log2_M_f = float(max(80, 14 * tau))
    th_m, th_e = 1024, 0
    ns_m, ns_e = 1024, 0
    gk_m, gk_e = 1024, 0
    tx_m, tx_e = 1024, 0
    sq_m, sq_e = 1024, 0
    m_m, m_e = 1024, 0
    log2_e2k_int = max(15, 2 * tau)
    log2_r_int = max(40, 6 * tau)
    i_0_int = 30

    for _outer in range(26):
        log_M_cur = log2_M_f * math.log(2.0)
        log_D1_cur = log_M_cur + math.log(d1_mult_over_M) + 1e-12
        log_Ds2_cur = log_M_cur + math.log(d_stage2_mult_over_M) + 1e-12
        if multiscale_adaptive:
            ld_D_s1 = 2.0 * min(
                _log_max_weyl_dim_float(k, log_D1_cur),
                _weyl_f_budget_float(k, 2, log_D1_cur + math.log(float(tau))),
            )
            ld_2D_s1 = 2.0 * min(
                _log_max_weyl_dim_float(k, log_D1_cur + math.log(2.0)),
                _weyl_f_budget_float(k, 2, log_D1_cur + math.log(float(2 * tau))),
            )
        else:
            ld_D_s1 = 2.0 * _log_max_weyl_dim_float(k, log_D1_cur)
            ld_2D_s1 = 2.0 * _log_max_weyl_dim_float(k, log_D1_cur + math.log(2.0))

        log_nZ_pair_f = math.log(4.0) + 2.0 * ld_2D_s1 + log_max_np_f
        log_nZ_xi_f = math.log(4.0) + 2.0 * ld_D_s1
        Theta_Z_f = float(m_tr_mult) * math.sqrt(_theta_sq_c6_float(N, log_nZ_pair_f, p_fail=0.25, is_complex=True))
        th_m, th_e, log_Th_f = _snap_10bit_float(math.log(Theta_Z_f))

        log_ns_lb = math.log(8693.0) + 2.0 * log_c_star_f + math.log(math.log(16.0 * float(N)) + log_nZ_pair_f)
        ns_m, ns_e, log_ns_f = _snap_10bit_float(log_ns_lb, require_int=True)
        for _ in range(3):
            M0_f = math.log(8.0 * float(N)) + log_nZ_pair_f + log_ns_f
            req_ns = float(2 * tau + 6) * math.log(2.0) + math.log(M0_f)
            if log_ns_f < req_ns:
                ns_m, ns_e, log_ns_f = _snap_10bit_float(req_ns, require_int=True)
        M0_f = math.log(8.0 * float(N)) + log_nZ_pair_f + log_ns_f

        log_2cs_f = _logsumexp_float([math.log(2.0) + log_c_star_f, math.log(3.0 / 32.0)])
        i_0_int = int(math.ceil((math.log(16.0) + log_2cs_f + ld_D_s1) / math.log(2.0)))

        if dyadic_richardson:
            log_GK_real_f = _logsumexp_float([math.log(36.1) + log_ns_f, 0.0])
            log_GK_lb_f = _logsumexp_float([math.log(140.5 * M0_f) + float(2 * tau) * math.log(2.0) + log_ns_f, 0.0])
        else:
            log_GK_real_f = _logsumexp_float([math.log(6.2 * float(i_0_int)) + log_ns_f, 0.0])
            log_GK_lb_f = _logsumexp_float([math.log(24.2 * float(i_0_int) * M0_f) + float(2 * tau) * math.log(2.0) + log_ns_f, 0.0])
        gk_m, gk_e, log_GK_f = _snap_10bit_float(log_GK_lb_f)

        x_xi_f = math.log(2.02 * 16.0 * float(N)) + log_nZ_xi_f
        b1_txi_f = math.log(2048.0 * float(N * N) / (9.0 * (gamma_I_f ** 2))) + log_GK_real_f
        b2_txi_f = math.log((128.0 / (2.0 * math.pi)) * float(N * N) * ((1.0 + math.sqrt(2.0 * x_xi_f)) ** 2)) + float(2 * tau) * math.log(2.0) + log_GK_f
        tx_m, tx_e, log_Txi_f = _snap_10bit_float(0.5 * max(b1_txi_f, b2_txi_f))

        vth_chi_f = 0.5 * math.log(_theta_sq_c6_float(N, log_nZ_xi_f, p_fail=0.25, is_complex=True)) + mtr_log_f
        log2_e2k_int = max(15, 2 * tau)
        for _in_it in range(22):
            log_e2k_f = float(log2_e2k_int) * math.log(2.0)
            log_r_start = math.log(1.016 * (4.0 / 3.0) * a_ups_f) + float(2 * tau) * math.log(2.0) + 2.0 * math.log(Theta_Z_f) + log_a0_f + log_e2k_f
            log2_r_int = int(math.ceil(log_r_start / math.log(2.0)))
            log_r_f = float(log2_r_int) * math.log(2.0)
            for _ in range(8):
                log_SQ_lb = math.log(norm_c_f) + log_Th_f + _logsumexp_float([
                    math.log(128.0) + log_GK_f,
                    math.log(a_ups_f) + log_a0_f + log_e2k_f + log_r_f + 2.0 * log_Txi_f,
                ])
                sq_m, sq_e, log_SQ_f = _snap_10bit_float(log_SQ_lb)
                req_r_32 = (
                    float(tau) * math.log(2.0) + vth_chi_f + 0.5 * log_SQ_f
                    - math.log(0.25 * gamma_I_f) - log_Txi_f - 0.5 * (math.log(32.0) + log_Th_f)
                )
                req_r_kp = math.log((2.0 / 3.0) / ups_f) + log_e2k_f - 2.0 * log_Txi_f
                log2_r_int = int(math.ceil(max(log_r_start, req_r_32 + 1e-9, req_r_kp + 1e-9, log_e2k_f - math.log(1.5)) / math.log(2.0)))
                log_r_f = float(log2_r_int) * math.log(2.0)
            log_SQ_lb = math.log(norm_c_f) + log_Th_f + _logsumexp_float([
                math.log(128.0) + log_GK_f,
                math.log(a_ups_f) + log_a0_f + log_e2k_f + log_r_f + 2.0 * log_Txi_f,
            ])
            sq_m, sq_e, log_SQ_f = _snap_10bit_float(log_SQ_lb)
            t_kap_f = ((1.0 / 12.0) ** (1.0 / float(N))) / (12.0 * math.sqrt(2.0))
            l24_f = math.log(24.0) / float(N)
            log_e2k_req = max(
                math.log(1.51),
                -math.log(t_kap_f) + l24_f + 0.005,
                (math.log((b_num_f + 0.5) * float(N * N)) + log_r_f - 2.0 * math.log(t_kap_f) + 2.0 * l24_f) / 3.0,
            )
            log2_e2k_int = int(math.ceil(log_e2k_req / math.log(2.0)))

        cQ_f = log_SQ_f
        req_log_M = 0.0
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            lgd = 2.0 * sum(math.lgamma(float(i + k - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            for ev in e_list:
                pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                if pinv > 0.0:
                    ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                    bval = lw_exact_f[(g, ev)] if not used_cauchy else lw_cauchy_f[(g, ev)]
                    req_log_M = max(req_log_M, (bval + ext + 0.5 * c_phi_f + cQ_f + delta_y_f + math.log(4.0)) / pinv)

        cDs2_f = c_ser_f(log_Ds2_cur)
        subadd_f = float(2 * k - 3) * math.log(16.0)
        log_M_lin = math.log(16.0 * float(tau) / eta_f) + math.log(cDs2_f + c1_val_f + cQ_f + 4.0 + subadd_f)
        m_m, m_e, log_M_snap = _snap_10bit_float(max(req_log_M, log_M_lin), require_even_int=True)
        for _ in range(4):
            worst_lse = -1e300
            for g in range(1, g_max + 1):
                tg = 2 * g * (k - g)
                eg = 2 * tg + e_star_extra
                lgd = 2.0 * sum(math.lgamma(float(i + k - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
                terms_g = []
                for ev in e_list:
                    pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                    ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                    bval = lw_exact_f[(g, ev)] if not used_cauchy else lw_cauchy_f[(g, ev)]
                    terms_g.append(bval + ext + 0.5 * c_phi_f - pinv * log_M_snap)
                worst_lse = max(worst_lse, _logsumexp_float(terms_g))
            if worst_lse <= -cQ_f - delta_y_f - math.log(4.0) - 1e-11:
                break
            m_m, m_e, log_M_snap = _bump_snap_10bit(m_m, m_e, require_even_int=True)
        log2_M_f = log_M_snap / math.log(2.0)

    # --- Phase B: Full 60-Digit Outward-Rounded `mpmath.iv` Post-Solve Certification ---
    old_iv_dps = iv.dps
    old_mp_dps = mpmath.mp.dps
    iv.dps = 60
    mpmath.mp.dps = 60
    try:
        checks_log: List[Tuple[str, str]] = []

        def req_ge(have: object, need: object, label: str) -> None:
            h_iv = iv.mpf(have)
            n_iv = iv.mpf(need)
            if not (h_iv.a >= n_iv.b):
                raise ValueError(f"CM CERTIFICATION FAILED [{label}]: have.a={h_iv.a} < need.b={n_iv.b}")
            sl = (h_iv.a - n_iv.b).a
            checks_log.append((label, "0" if mpmath.mpf(sl) == 0 else format_iv_lb_decimal(sl, sig_digits=8)))

        LOG2 = iv.log(2)
        ilog = lambda x: iv.log(iv.mpf(x))

        eta = eta_frac
        mtr_log_iv = ilog(m_tr_mult) if m_tr_mult > 1 else iv.mpf(0)
        gamma_I = Fraction(3, 4)
        delta_y = iv.mpf("0.02")
        c_phi = iv.log(4)
        snap_w = iv.log(1 + iv.mpf(2) ** -10)

        log_sf_k = sum((ilog(math.factorial(r)) for r in range(1, k)), iv.mpf(0))
        lob_k = (
            iv.mpf(0)
            if k <= 2
            else sum(
                (
                    (j - 2) * ilog(j - 2) + j * ilog(j) - 2 * (j - 1) * LOG2 - (2 * j - 3) * ilog(2 * j - 3)
                    for j in range(3, k + 1)
                ),
                iv.mpf(0),
            )
            / 2
        )

        ws_iv_cache: Dict[int, object] = {}

        def logmaxweyl_k_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf <= 6 and k <= 10:
                lc = max(1, math.ceil(Lf))
                if lc <= 6:
                    if lc not in ws_iv_cache:
                        best_p = 1

                        def _rec(rem: int, mv: int, pref: Tuple[int, ...]) -> None:
                            nonlocal best_p
                            if rem == 0:
                                pts = pref + (0,)
                                p = 1
                                for a in range(k):
                                    for b in range(a + 1, k):
                                        p *= pts[a] - pts[b] + (b - a)
                                if p > best_p:
                                    best_p = p
                                return
                            for v in range(mv, -1, -1):
                                _rec(rem - 1, v, pref + (v,))

                        _rec(k - 1, lc, ())
                        ws_iv_cache[lc] = ilog(best_p) - log_sf_k
                    return ws_iv_cache[lc]
            fd = k * (k - 1) // 2
            lp = _iv_log_q(Lf + (k - 1))
            return lob_k + fd * lp - log_sf_k

        def theta_sq_iv(N_pl: int, log_mZ: object, is_complex: bool = True) -> object:
            mult = iv.mpf("2.02") if is_complex else iv.mpf("1.01")
            x = _ivmax(iv.mpf(1), iv.log(mult * 4 * N_pl) + iv.mpf(log_mZ))
            return (iv.mpf(17) / (2 * iv.pi)) * (N_pl * N_pl) * (1 + iv.sqrt(2 * x)) ** 2

        vth_N_wc = iv.log(theta_sq_iv(N, ilog(max(1, N)), is_complex=True)) / 2 + mtr_log_iv
        vth_sq_wc = iv.log(theta_sq_iv(N, iv.mpf(0), is_complex=False)) / 2
        log_fact_bi = 2 * log_sf_k
        pi_k = _log_max_pi_col_iv(k)

        def z_sesq_iv(W_val: Fraction | int) -> object:
            return 2 * logmaxweyl_k_iv(W_val) + vth_sq_wc + iv.log(201) / 2

        zs_cache: Dict[Fraction, object] = {}

        def z_s2_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf in zs_cache:
                return zs_cache[Lf]
            ld_nu = 2 * logmaxweyl_k_iv(Lf)
            ld_dnu = ld_nu + log_fact_bi
            if Lf.numerator.bit_length() - Lf.denominator.bit_length() < 80:
                l_pi = _ivmin(ld_dnu, 2 * _iv_q(Lf) * pi_k) / 2
            else:
                l_pi = ld_dnu / 2
            zs_cache[Lf] = iv.log(iv.mpf("12.04")) + (vth_sq_wc - vth_N_wc) + 2 * ld_nu + l_pi + z_sesq_iv(2 * Lf)
            return zs_cache[Lf]

        cs_cache: Dict[Fraction, object] = {}

        def c_ser_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf in cs_cache:
                return cs_cache[Lf]
            tot = sum((iv.mpf(2) ** (-j) * z_s2_iv(Lf * (2 ** j)) for j in range(45)), iv.mpf(0))
            z45 = z_s2_iv(Lf * (2 ** 45))
            tail = (iv.mpf(2) ** (-44)) * (z45 + iv.mpf("3.5") * fdim * LOG2)
            cs_cache[Lf] = 2 * vth_N_wc + c_phi + tot + tail + iv.mpf("1e-9")
            return cs_cache[Lf]

        # Base RankTwo seed `a_0` certification (`C6R0`):
        vth_Nh = iv.log(theta_sq_iv(Nh, ilog(Nh), is_complex=True)) / 2
        v_sq_nh = iv.log(theta_sq_iv(Nh, iv.mpf(0), is_complex=False)) / 2
        pi4_iv = _log_max_pi_col_iv(4)
        sf4_iv = sum((ilog(math.factorial(r)) for r in range(1, 4)), iv.mpf(0))
        lob4_iv = sum(
            ((j - 2) * ilog(j - 2) + j * ilog(j) - 2 * (j - 1) * LOG2 - (2 * j - 3) * ilog(2 * j - 3) for j in range(3, 5)),
            iv.mpf(0),
        ) / 2

        def logmaxweyl4_iv(L_int: int) -> object:
            if L_int <= 6:
                bp = 1
                for p1 in range(L_int + 1):
                    for p2 in range(p1 + 1):
                        for p3 in range(p2 + 1):
                            pts = (p1, p2, p3, 0)
                            pr = 1
                            for a in range(4):
                                for b in range(a + 1, 4):
                                    pr *= pts[a] - pts[b] + (b - a)
                            if pr > bp:
                                bp = pr
                return ilog(bp) - sf4_iv
            return lob4_iv + 6 * ilog(L_int + 3) - sf4_iv

        tot_nh = iv.mpf(0)
        for j in range(45):
            Lr = 2 ** j
            ld4 = logmaxweyl4_iv(Lr)
            lpi4 = _ivmin(ld4 + sf4_iv, _iv_q(Lr) * pi4_iv) / 2
            tot_nh += (iv.mpf(2) ** (-j)) * (iv.log(iv.mpf("12.04")) + (v_sq_nh - vth_Nh) + 2 * ld4 + lpi4)
        ld4_45_iv = logmaxweyl4_iv(2 ** 45)
        z45_4 = iv.log(iv.mpf("12.04")) + (v_sq_nh - vth_Nh) + 2 * ld4_45_iv + (ld4_45_iv + sf4_iv) / 2
        c1_rk2 = 2 * vth_Nh + iv.log(4) + tot_nh + (iv.mpf(2) ** (-44)) * (z45_4 + iv.mpf("2.5") * 6 * LOG2) + iv.mpf("1e-9")

        log_a0 = _check_snap_dyadic_log_iv(a0_m, a0_e, "a0", "dyadic")
        if ln_a0_override_f is not None:
            ov_iv = _exact_scalar_to_iv(ln_a0_override_f, "ln_a0_override_f")
            _require(_dyadic_ge_six(a0_m, a0_e), f"a0=({a0_m}, {a0_e}) < 6")
            checks_log.append(("C6R0 override exact: a0 >= 6", f"({a0_m}, {a0_e})"))
            req_ge(log_a0, ov_iv, "C6R0 override lower: ln(a0) >= ln_a0_override")
        else:
            a0_req = _ivmax(iv.log(6), iv.mpf(3) / 16 + c1_rk2)
            req_ge(log_a0, a0_req, "C6R0 lower: a0 >= max(6, e^{3/16 + c1(RankTwo)})")
            req_ge(a0_req + _iv_log_q(Fraction(1025, 1024)), log_a0, "C6R0 upper: a0 <= (1025/1024) max(6, e^{3/16 + c1})")

        # Stage-1 bi-partition (`k <= 5`) / bi-Cauchy (`k >= 6`) sums + two-copy Cartan split
        # `A(W) + j_im B(W) = 2 W` (`Tr_C((8 G^Herm)^{-1}(4 phi^C)) = (1/2) Tr_R(G^{-1} phi) <= 1/2`,
        # cubed snapped off-diagonal stage-margin factor `3200 * (1025/1024)^3 < 3216`):
        lw_solv: Dict[Tuple[int, int], object] = {}
        lw_twoc: Dict[Tuple[int, int], object] = {}
        c_3206_half = iv.log(_iv_q(Fraction(3200) * (Fraction(1025, 1024) ** 2))) / 2
        diag_half = iv.log(256) / 2

        if not used_cauchy:
            c_mu_iv = {cv: c_ser_iv((2 * cv) if (cv % 2 == 0) else (2 * cv + 2)) for cv in range(1, E0 + 1)}
            sesq_iv = {cv: z_sesq_iv((2 * cv) if (cv % 2 == 0) else (2 * cv + 2)) + LOG2 for cv in range(1, E0 + 1)}
            parts_all = {sv: _partitions_bounded(sv, g_max) for sv in range(0, E0 + 1)}
            best_cs = iv.mpf(0)
            for g in range(1, g_max + 1):
                t_bi = 2 * g * (k - g)
                eg = 2 * t_bi + e_star_extra
                cs = iv.mpf(0)
                valid_g_iv: Dict[int, List[Tuple[Tuple[int, ...], int, int]]] = {}
                for sv in range(0, E0 + 1):
                    lst_iv: List[Tuple[Tuple[int, ...], int, int]] = []
                    for al in parts_all[sv]:
                        if len(al) <= min(g, k - g):
                            dx = _weyl_dim_int(g, al) * _weyl_dim_int(k - g, al)
                            if dx > 0:
                                lst_iv.append((al, dx, _rk_sigma_alpha(al)))
                    valid_g_iv[sv] = lst_iv
                for ev in range(0, E0 + 1, 2):
                    bl_s: List[object] = []
                    bl_t: List[object] = []
                    for s1 in range(0, ev + 1):
                        s2 = ev - s1
                        if (s1 - s2) % 2 != 0 or s1 > s2:
                            continue
                        for i1, (a1, d1, r1) in enumerate(valid_g_iv[s1]):
                            for i2 in range(i1 if s1 == s2 else 0, len(valid_g_iv[s2])):
                                a2, d2, r2 = valid_g_iv[s2][i2]
                                off = (s1 != s2) or (i1 != i2)
                                dxp = (2 if off else 1) * d1 * d2
                                rkp = r1 * r2
                                if ev < eg:
                                    cs += iv.mpf(1 << t_bi) * dxp * iv.sqrt(iv.mpf(rkp))
                                if ev >= 2:
                                    cmx = max(a1[0] if a1 else 0, a2[0] if a2 else 0)
                                    Wc = (2 * cmx) if (cmx % 2 == 0) else (2 * cmx + 2)
                                    q1 = (a1[0] + len(a1) - 1) if a1 else 1
                                    q2 = (a2[0] + len(a2) - 1) if a2 else 1
                                    pq = s1 * ilog(q1) / 2 + s2 * ilog(q2) / 2
                                    common = snap_w + t_bi * LOG2 + ilog(dxp) + ilog(rkp) + pq + c_mu_iv[cmx] / 2
                                    bl_s.append(common + (sesq_iv[cmx] if off else iv.mpf(0)))
                                    bl_t.append(common + (2 * logmaxweyl_k_iv(Wc) + vth_sq_wc + c_3206_half if off else diag_half))
                    if ev >= 2 and bl_s:
                        lw_solv[(g, ev)] = _iv_lse(bl_s)
                        lw_twoc[(g, ev)] = _iv_lse(bl_t)
                best_cs = _ivmax(best_cs, cs)
            log_c_star = iv.log(best_cs)
        else:
            half_cmu_iv = {ev: c_ser_iv(2 * ev) / 2 for ev in e_list}
            sesq_2e_iv = {ev: z_sesq_iv(2 * ev) + LOG2 for ev in e_list}
            sesq_2e_twoc = {ev: 2 * logmaxweyl_k_iv(2 * ev) + vth_sq_wc + c_3206_half for ev in e_list}
            cs_lse_list: List[object] = []
            for g in range(1, g_max + 1):
                tg = 2 * g * (k - g)
                eg = 2 * tg + e_star_extra
                d_vars = 2 * g * g
                cs_terms_iv: List[object] = [tg * LOG2]
                for ev in e_list:
                    mv = ev // 2
                    rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                    lrk = _ivmin(ev * iv.log(4), _iv_log_q(rk_rat))
                    lbin = ilog(math.comb(tg + ev - 1, ev))
                    plk = ev * ilog(ev) / 2
                    common_c = snap_w + tg * LOG2 + lbin + lrk + plk + half_cmu_iv[ev]
                    lw_solv[(g, ev)] = common_c + sesq_2e_iv[ev]
                    lw_twoc[(g, ev)] = common_c + sesq_2e_twoc[ev]
                    if ev < eg:
                        cs_terms_iv.append(tg * LOG2 + lbin + lrk / 2)
                cs_lse_list.append(_iv_lse(cs_terms_iv))
            log_c_star = _ivmax(*cs_lse_list)

        # Canonical `M` and exact finite-`M` `M_eff` + multi-scale Stage-1 cutoffs `D_g`:
        M_frac = _check_snap_canonical(_dyadic_fraction(m_m, m_e), "M", "even")
        _require(M_frac.denominator == 1 and M_frac.numerator % 2 == 0, "M must be an exact even integer")
        M_int = M_frac.numerator
        log_M = _iv_log_q(M_int)

        cM = c_ser_iv(M_int)
        c1 = c_ser_iv(1)
        A_star = _iv_q(eta / (4 * tau))
        subadd_budget = (2 * k - 3) * iv.log(16)
        # Exact integer `Delta_adm = ceil((1/2) + (2*c(M) + c(1) + ln 16 + 3) / A_*)` so that
        # `(1/2) A M + R_1 + c_sub + 3 <= (1/2) A M_eff` holds unconditionally for ALL `A >= A_*`:
        delta_adm_iv = iv.mpf("0.5") + (2 * cM + c1 + iv.log(16) + iv.mpf(3)) / A_star
        delta_adm_int = int(mpmath.ceil(delta_adm_iv.b)) + 1
        req_ge(iv.mpf(delta_adm_int), delta_adm_iv, "Finite-M excess integer Delta_adm >= delta_adm_iv")
        M_eff_int = (M_int + 2 * delta_adm_int) if multiscale_adaptive else M_int

        # Uniform even Stage-1 & Stage-2 cutoff `D_g = D_stage2_int` across all `1 <= g <= g_max`:
        # Every `Call 3b` recursive `SquareRoot` call from `(g, m <= D_stage2_int)` lands on shapes with
        # `<= m / 2 <= D_stage2_int / 2` columns, which lies inside `[1, D_stage2_int / 2]` for ALL `g' >= 1`.
        D_stage2_int = (2 * tau * M_eff_int) if multiscale_adaptive else (4 * tau * M_int)
        _require(D_stage2_int % 2 == 0 and D_stage2_int >= 4, "D_stage2_int must be an even integer >= 4")
        D_g_map: Dict[int, int] = {g: D_stage2_int for g in range(1, g_max + 1)}
        D_s1_max = D_stage2_int
        _require(
            all(D_g_map[g] == D_stage2_int for g in range(1, g_max + 1)),
            "Uniform Stage-1 cutoff D_g == D_stage2_int violated",
        )
        checks_log.append(("Uniform Stage-1 cutoff D_g == D_stage2 across all g", "0"))
        # Verify Stage-2 induction closure (`(k - 1) * D_stage2_int >= 2 * tau * (k - 1) * (M_int + 2 * Delta_adm)`) in exact Python ints:
        _require(
            (k - 1) * D_stage2_int >= 2 * tau * (k - 1) * (M_int + 2 * delta_adm_int),
            "Stage-2 descending induction closure failed in exact integer arithmetic",
        )
        sl_s2 = D_stage2_int - 2 * tau * (M_int + 2 * delta_adm_int)
        checks_log.append(("Exact int D_stage2 >= 2*tau*(M + 2*Delta_adm)", str(sl_s2) if sl_s2.bit_length() <= 10000 else f"<int:{sl_s2.bit_length()}b>"))

        # Certified Stage-1 Weyl dimension envelopes (`ld_D_s1` for `L_{m,g}`, `ld_2D_s1` for `Sigma_{alpha,beta}`):
        if multiscale_adaptive:
            F_xi_max = max(D_g_map[g] * (2 * g * (k - g)) for g in range(1, g_max + 1))
            F_pair_max = 2 * F_xi_max
            ld_D_s1_iv = 2 * _ivmin(logmaxweyl_k_iv(D_s1_max), certify_weyl_f_budget_iv(k, 2, iv.mpf(F_xi_max)))
            ld_2D_s1_iv = 2 * _ivmin(logmaxweyl_k_iv(2 * D_s1_max), certify_weyl_f_budget_iv(k, 2, iv.mpf(F_pair_max)))
        else:
            ld_D_s1_iv = 2 * logmaxweyl_k_iv(D_s1_max)
            ld_2D_s1_iv = 2 * logmaxweyl_k_iv(2 * D_s1_max)

        log_nZ_pair = iv.log(4) + 2 * ld_2D_s1_iv + ilog(max_np)
        log_nZ_xi = iv.log(4) + 2 * ld_D_s1_iv

        Theta_Z = iv.mpf(m_tr_mult) * iv.sqrt(theta_sq_iv(N, log_nZ_pair, is_complex=True))
        log_Th = _check_snap_dyadic_log_iv(th_m, th_e, "Theta_rnd", "dyadic")
        req_ge(log_Th, iv.log(Theta_Z), "C6R1 lower: Theta_rnd >= Theta_Z")
        req_ge(iv.log(Theta_Z) + _iv_log_q(Fraction(1025, 1024)), log_Th, "C6R1 upper: Theta_rnd <= (1025/1024) Theta_Z")

        req_ge(
            log_c_star,
            _iv_log_q(Fraction(99, 100) / (Fraction(32) * Fraction(104, 100) * Fraction(1, 100))),
            "C6R2 Bonami chaos validity",
        )

        log_ns = _check_snap_dyadic_log_iv(ns_m, ns_e, "n_s", "int")
        req_ge(log_ns, iv.log(8693) + 2 * log_c_star + iv.log(iv.log(16 * N) + log_nZ_pair), "n_s >= 8693 c*^2 ln(16N nZ)")
        M_0 = iv.log(8 * N) + log_nZ_pair + log_ns
        req_ge(log_ns, (2 * tau + 6) * LOG2 + iv.log(M_0), "n_s >= 2^{2tau+6} M_0")

        log_2cs = _iv_lse([LOG2 + log_c_star, _iv_log_q(Fraction(3, 32))])
        i0_iv = (iv.log(16) + log_2cs + ld_D_s1_iv) / LOG2
        i0_hi = int(mpmath.ceil(i0_iv.b))
        _require(int(mpmath.ceil(i0_iv.a)) == i0_hi, "i_0 interval straddles integer boundary")

        log_GK = _check_snap_dyadic_log_iv(gk_m, gk_e, "G_K", "dyadic")
        if dyadic_richardson:
            inv_tr_dyadic = Fraction(1, 1) / Fraction(1749, 512) + Fraction(1, 2) / Fraction(1237, 512)
            req_ge(_iv_q(Fraction(1, 2)), _iv_q(inv_tr_dyadic), "dyadic-Richardson trace < 1/2 (1081088/2163513)")
            req_ge(iv.mpf("36.1"), _iv_q(Fraction(1493, 128) * Fraction(99, 32)), "dyadic-Richardson real constant <= 36.1")
            req_ge(iv.mpf("140.5"), _iv_q(Fraction(1493, 128) * Fraction(1025, 1024) * Fraction(401, 100) * 3), "dyadic-Richardson complex constant <= 140.5")
            log_GK_real = _iv_lse([iv.log(iv.mpf("36.1")) + log_ns, iv.mpf(0)])
            req_ge(log_GK, _iv_lse([iv.log(iv.mpf("140.5") * M_0) + 2 * tau * LOG2 + log_ns, iv.mpf(0)]), "G_K dyadic-Richardson lower bound")
        else:
            log_GK_real = _iv_lse([iv.log(iv.mpf("6.2") * i0_hi) + log_ns, iv.mpf(0)])
            req_ge(log_GK, _iv_lse([iv.log(iv.mpf("24.2") * i0_hi * M_0) + 2 * tau * LOG2 + log_ns, iv.mpf(0)]), "G_K baseline lower bound")

        x_xi = iv.log(iv.mpf("2.02") * 16 * N) + log_nZ_xi
        g2 = _iv_q(gamma_I) ** 2
        b1_iv = iv.log(iv.mpf(2048) * N * N / (9 * g2)) + log_GK_real
        b2_iv = iv.log((iv.mpf(128) / (2 * iv.pi)) * N * N * (1 + iv.sqrt(2 * x_xi)) ** 2) + 2 * tau * LOG2 + log_GK
        log_Txi = _check_snap_dyadic_log_iv(tx_m, tx_e, "T_xi", "dyadic")
        req_ge(log_Txi, _ivmax(b1_iv, b2_iv) / 2, "C6R3: T_xi >= sqrt(max(b1, b2))")

        vth_chi = iv.log(theta_sq_iv(N, log_nZ_xi, is_complex=True)) / 2 + mtr_log_iv
        w_dom = _iv_q(Fraction(256, 127))
        ups = 1 + _iv_q(Fraction(25, 16)) * g2
        a_ups = _iv_q(Fraction(3, 2)) * w_dom * ups
        norm_c = _iv_q(Fraction(4, 3) * Fraction(1016, 1000) * Fraction(3204, 100))
        kp = (g2 / ups) * _iv_q(Fraction(2, 3))
        b_num = iv.mpf(256) / (iv.pi * kp)

        _require(isinstance(log2_e2k_int, int) and log2_e2k_int >= 1, "log2_e2k_int must be int >= 1")
        _require(isinstance(log2_r_int, int) and log2_r_int >= 1, "log2_r_int must be int >= 1")
        log_e2k = iv.mpf(log2_e2k_int) * LOG2
        log_r = iv.mpf(log2_r_int) * LOG2
        log_SQ = _check_snap_dyadic_log_iv(sq_m, sq_e, "S_Q", "dyadic")

        req_ge(
            log_SQ,
            iv.log(norm_c) + log_Th + _iv_lse([iv.log(128) + log_GK, iv.log(a_ups) + log_a0 + log_e2k + log_r + 2 * log_Txi]),
            "C6R5: S_Q lower bound",
        )
        req_ge(
            log_r,
            iv.log(_iv_q(Fraction(1016, 1000) * Fraction(4, 3)) * a_ups) + 2 * tau * LOG2 + 2 * iv.log(Theta_Z) + log_a0 + log_e2k,
            "r starting formula",
        )
        req_ge(
            log_r,
            tau * LOG2 + vth_chi + log_SQ / 2 - _iv_log_q(gamma_I / 4) - log_Txi - (iv.log(iv.mpf(32)) + log_Th) / 2,
            "C6R4 conservative SR5 (32)",
        )
        req_ge(log_r, iv.log(_iv_q(Fraction(2, 3)) / ups) + log_e2k - 2 * log_Txi, "C6R6a: kappa' requirement")
        req_ge(log_r, log_e2k - _iv_log_q(Fraction(3, 2)), "C6R6b: r >= e2k / 1.5")
        req_ge(iv.log(2 * g2) + log_r + 2 * log_Txi, iv.log(9), "C6R6c: Lemma 22.13(b)")
        req_ge(iv.log(_iv_q(Fraction(3, 2)) * ups) + log_r + 2 * log_Txi + iv.log(32) + log_Th - log_e2k, iv.mpf(0), "C6R7: Lemma 22.15(1)")

        t_kap = (iv.mpf(1) / 12) ** (iv.mpf(1) / N) / (12 * iv.sqrt(2))
        l24 = iv.log(24) / N
        req_ge((log_e2k - _iv_log_q(Fraction(3, 2))) / 2, -iv.log(t_kap) + l24, "C6R8a: Lemma 22.9 kappa threshold")
        log_B_c6r8 = _iv_lse([iv.mpf(0), iv.log(b_num * N * N) + log_r - log_e2k]) / 2
        req_ge(_iv_log_q(Fraction(1, 8)), iv.log(3) + N * (iv.log(12 * iv.sqrt(2)) + log_B_c6r8 - log_e2k), "C6R8b: Lemma 22.9 fail <= 1/8")

        cQ = log_SQ

        # Stage-2 Regime I, II, III (`at D_s1_max`), Linear & `C6R10`, and `(16.2)` telescoping:
        reg1_terms: List[object] = []
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            lgd = 2 * sum((ilog(math.factorial(i + k - g - 1)) - ilog(math.factorial(i - 1)) for i in range(1, g + 1)), iv.mpf(0))
            t_s = [lw_solv[(g, ev)] + ((iv.log(iv.mpf("2.01")) - lgd) if ev >= eg else iv.mpf(0)) + c_phi / 2 - _iv_q(Fraction(ev, 2) - (tg if ev >= eg else 0)) * log_M for ev in e_list]
            t_t = [lw_twoc[(g, ev)] + ((iv.log(iv.mpf("2.01")) - lgd) if ev >= eg else iv.mpf(0)) - _iv_q(Fraction(ev, 2) - (tg if ev >= eg else 0)) * log_M for ev in e_list]
            lse_s = _iv_lse(t_s)
            reg1_terms.append(lse_s)
            req_ge(-cQ - delta_y - iv.log(4), lse_s, f"Regime I at g={g}")
            req_ge(-cQ - delta_y - iv.log(4), _iv_lse(t_t), f"Regime I two-copy Cartan split margin at g={g}")

        cD_s2 = c_ser_iv(D_stage2_int)
        req_ge(log_M, _iv_log_q(16 * tau / eta) + iv.log(cD_s2 + c1 + cQ + 4 + subadd_budget), "Linear M bound with subadditivity")
        req_ge(iv.log(A_star / 2) + log_M, iv.log(cD_s2 + cQ + delta_y + subadd_budget), "C6R10 linear dominance")
        req_ge(iv.log(A_star / 4) + log_M, iv.log(A_star / 2 + cM + c1 + _iv_q(Fraction(3, k - 1)) + subadd_budget), "C6R10 Lemma 16.9 Step 1")

        e1 = E0 + 2
        c_2e1 = c_ser_iv(2 * e1)
        sesq_2e1 = z_sesq_iv(2 * e1) + LOG2
        reg2_terms: List[object] = []
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            lgd = 2 * sum((ilog(math.factorial(i + k - g - 1)) - ilog(math.factorial(i - 1)) for i in range(1, g + 1)), iv.mpf(0))
            step_b = _iv_log_q(Fraction((tg + e1 + 1) * (tg + e1), (e1 + 2) * (e1 + 1)))
            req_ge(-LOG2, step_b + iv.log(16) + iv.mpf("4.5") * fdim * _iv_log_q(Fraction(e1 + 2, e1)) - _iv_q(Fraction(3, 4)) * log_M, f"Regime II ratio <= 1/2 at g={g}")
            lr2 = LOG2 + snap_w + iv.log(iv.mpf("2.01")) - lgd + tg * LOG2 + ilog(math.comb(tg + e1 - 1, e1)) + e1 * iv.log(4) + c_2e1 / 2 + sesq_2e1 + c_phi / 2 - _iv_q(Fraction(3 * e1, 8) - tg) * log_M
            reg2_terms.append(lr2)
            req_ge(-cQ - delta_y - iv.log(8 * g_max), lr2, f"Regime II tail at g={g}")

        c_2Ds1 = c_ser_iv(2 * D_s1_max)
        z_sesq_2Ds1 = z_sesq_iv(2 * D_s1_max)
        log_reg3_pos = (
            ilog(g_max)
            + iv.log(2 * iv.mpf("2.01") * _iv_q(Fraction(1025, 1024)))
            + tau * LOG2
            + k * _iv_log_q(D_s1_max + 1)
            + 2 * ld_D_s1_iv
            + ld_2D_s1_iv
            + c_2Ds1 / 2
            + 2 * z_sesq_2Ds1
            + _iv_q(Fraction(5, 2)) * iv.log(16)
            + iv.log(4)
        )
        req_ge(_iv_log_q(eta / (16 * tau * k)) + log_M / 4, iv.log(log_reg3_pos + cQ + delta_y + iv.log(8)), "Regime III large-e bound")
        req_ge(-cQ - delta_y, _iv_lse([LOG2 + _iv_lse(reg1_terms), LOG2 + _iv_lse(reg2_terms), -cQ - delta_y - iv.log(8)]), "Combined 3-regime Lemma 16.7 sum")

        for L_pt in [1, 2, 4, 8, M_int, D_stage2_int]:
            req_ge(c_ser_iv(L_pt), c_ser_iv(2 * L_pt) / 2 + c_phi / 2 + vth_N_wc + z_s2_iv(L_pt), f"Eq (16.2) at L={L_pt if L_pt <= 8 else 'M/D'}")

        # Certified Peak Sampling Lattice Dimension `log2_M_peak_iv`:
        if multiscale_adaptive:
            # 1) Stage-1 `Call 3b` at uniform `D_g = D_stage2_int` (`nu(alpha) in C(2 * D_stage2_int)`):
            log2_peak_c3b_iv = iv.mpf(1) + _iv_log2(iv.mpf(N)) + ld_2D_s1_iv / LOG2
            # 2) Stage-2 `SquareRoot` (`Call 4`) across ALL `Phi(nu) > 0` AND ALL LR summands `lambda <= 2*nu`
            #    (`Lemma 16.2(b)`: `f_bi(lambda) <= 2 * f_bi(nu) < 4 * tau * (k - 1) * M_eff`):
            F_c4_iv = iv.mpf(4 * tau * (k - 1) * M_eff_int)
            log2_peak_c4_iv = iv.mpf(1) + _iv_log2(iv.mpf(N)) + 2 * certify_weyl_f_budget_iv(k, 2, F_c4_iv) / LOG2
            log2_M_peak_iv = _ivmax(log2_peak_c3b_iv, log2_peak_c4_iv)
        else:
            log2_M_peak_iv = iv.mpf(1) + _iv_log2(iv.mpf(N)) + (2 * logmaxweyl_k_iv(2 * D_stage2_int)) / LOG2
            log2_peak_c3b_iv = log2_M_peak_iv
            log2_peak_c4_iv = iv.mpf(1) + _iv_log2(iv.mpf(N)) + (2 * logmaxweyl_k_iv(D_stage2_int)) / LOG2

        log2_D_s1_max_iv = _iv_log2(iv.mpf(D_s1_max))
        log2_D_s2_iv = _iv_log2(iv.mpf(D_stage2_int))
        log2_D_gmax_iv = _iv_log2(iv.mpf(D_g_map[g_max]))
        return {
            "N": N,
            "k": k,
            "fdim": fdim,
            "tau": tau,
            "g_max": g_max,
            "num_certified_inequalities": len(checks_log),
            "log2_r_int": log2_r_int,
            "log2_e2k_int": log2_e2k_int,
            "log2_M_peak_iv": log2_M_peak_iv,
            "log2_D_s1_max_iv": log2_D_s1_max_iv,
            "c1_ub": _iv_upper_float(c1),
            "c1_ub_dec": format_iv_ub_decimal(c1, sig_digits=50),
            "log2_SQ_ub": _iv_upper_float(cQ / LOG2),
            "log2_SQ_ub_dec": format_iv_ub_decimal(cQ / LOG2, sig_digits=50),
            "log2_M_ub": _iv_upper_float(log_M / LOG2),
            "log2_M_ub_dec": format_iv_ub_decimal(log_M / LOG2, sig_digits=50),
            "log2_D_stage2_ub": _iv_upper_float(log2_D_s2_iv),
            "log2_D_stage1_max_ub": _iv_upper_float(log2_D_s1_max_iv),
            "log2_D_gmax_ub": _iv_upper_float(log2_D_gmax_iv),
            "log2_M_call3b_ub": _iv_upper_float(log2_peak_c3b_iv),
            "log2_M_call4_ub": _iv_upper_float(log2_peak_c4_iv),
            "log2_M_peak_ub": _iv_upper_float(log2_M_peak_iv),
            "log2_M_peak_ub_dec": format_iv_ub_decimal(log2_M_peak_iv, sig_digits=50),
            "log2_M_peak_ub_dec2": _iv_ceil_dec_str(log2_M_peak_iv, 2),
            "snapped_dyadics": {
                "a0": (a0_m, a0_e),
                "Theta_rnd": (th_m, th_e),
                "ns": (ns_m, ns_e),
                "GK": (gk_m, gk_e),
                "Txi": (tx_m, tx_e),
                "SQ": (sq_m, sq_e),
                "M": (m_m, m_e),
            },
        }
    finally:
        iv.dps = old_iv_dps
        mpmath.mp.dps = old_mp_dps


@lru_cache(maxsize=512)
def solve_and_certify_cm_bishape_iv(
    n_ring: int,
    k_star: int,
    *,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    eta_override: Optional[Fraction] = None,
    ln_a0_override_f: Optional[float | int | Fraction | Decimal] = None,
    m_tr_mult: int = 1,
    skip_inner_ranktwo: bool = False,
) -> Dict[str, Any]:
    """
    Solve and 60-digit `mpmath.iv` certify the `[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]`
    conjugate-invariant CM bi-shape Stage-2 bootstrap (`free h = 0 R-module X = B R^{k_*} with
    place-independent rational determinant |det_R B| in Q_{>0}`) at `(n_ring, k_star)`.
    """
    s12 = _solve_and_certify_cm_bishape_stage12_core(
        n_ring,
        k_star,
        dyadic_richardson=dyadic_richardson,
        multiscale_adaptive=multiscale_adaptive,
        n_places_override=n_places_override,
        eta_override=eta_override,
        ln_a0_override_f=ln_a0_override_f,
        m_tr_mult=m_tr_mult,
    )
    N = int(s12["N"])
    k = int(s12["k"])
    tau = int(s12["tau"])
    log2_r_int = int(s12["log2_r_int"])
    log2_e2k_int = int(s12["log2_e2k_int"])
    old_iv_dps = iv.dps
    old_mp_dps = mpmath.mp.dps
    try:
        iv.dps = 60
        mpmath.mp.dps = 60
        eta_frac = Fraction(eta_override) if eta_override is not None else Fraction(1, 2 * max(1, N))
        _require(eta_frac > 0, f"eta_override must be positive, got {eta_frac}")
        n_ring_c2 = max(2, 2 * N)
        min_cm_c2 = min_cm_c2_beta(n_ring_c2, k, eta_q=eta_frac)
        if beta_input is None:
            b_in = default_cm_c2_beta_ub(n_ring_c2, k, eta_q=eta_frac)
        else:
            _require(
                isinstance(beta_input, int) and not isinstance(beta_input, bool) and beta_input >= min_cm_c2,
                f"Definition C.2 CM input bit-length beta_input={beta_input!r} is below minimum {min_cm_c2} at (n_ring={n_ring_c2}, k_*={k})",
            )
            b_in = int(beta_input)
        e2e_iv = evaluate_part5_e2e_proved_iv(
            s12["log2_M_peak_iv"],
            s12["log2_D_s1_max_iv"],
            d_weights=k,
            tau=tau,
            N_places=N,
            beta_input=b_in,
            J_planted=J_planted,
            k_R=k,
            eta=eta_frac,
        )

        # Lemma 23.3 (`T_0 + I_1 * T_1`): certify inner `Construction 23.4` `RankTwo_N` subroutine
        # (`Approx(delta=4, eta=1)` over `O_{N/2}`, propagating parent shear `rho = log2_r_int` into shared-grid `Definition C.2` `beta_input`).
        if N >= 2 and not skip_inner_ranktwo:
            rk2_inner = solve_and_certify_real_on_iv(
                max(4, N),
                4,
                dyadic_richardson=dyadic_richardson,
                multiscale_adaptive=multiscale_adaptive,
                rational_det_basis=True,
                eta_override=Fraction(1, 1),
                beta_input=bound_ranktwo_dyadic_approx_c2(N, log2_r_int, eta_q=Fraction(1, 1)),
                J_planted=1,
                n_places_override=N // 2,
                skip_inner_ranktwo=False,
            )
            log2_rk2_inner_gates_ub = float(rk2_inner["log2_e2e_gates_ub"])
            log2_full_e2e_gates_iv = _iv_log2_sum([
                iv.mpf(e2e_iv["log2_e2e_gates_ub_dec"]),
                iv.mpf(e2e_iv["log2_total_visits_ub_dec"]) + iv.mpf(rk2_inner["log2_e2e_gates_ub_dec"]) + _iv_log2(iv.mpf(max(2, N.bit_length()))),
            ])
            log2_full_e2e_copies_iv = _iv_log2_sum([
                iv.mpf(e2e_iv["log2_e2e_copies_ub_dec"]),
                iv.mpf(e2e_iv["log2_total_visits_ub_dec"]) + iv.mpf(rk2_inner["log2_e2e_copies_ub_dec"]) + _iv_log2(iv.mpf(max(2, N.bit_length()))),
            ])
            log2_e2e_gates_complete_ub = _iv_upper_float(log2_full_e2e_gates_iv)
            log2_e2e_copies_complete_ub = _iv_upper_float(log2_full_e2e_copies_iv)
            log2_e2e_gates_complete_dec = format_iv_ub_decimal(log2_full_e2e_gates_iv, sig_digits=50)
            log2_e2e_copies_complete_dec = format_iv_ub_decimal(log2_full_e2e_copies_iv, sig_digits=50)
            log2_e2e_gates_complete_dec2 = _iv_ceil_dec_str(log2_full_e2e_gates_iv, 2)
            log2_e2e_copies_complete_dec2 = _iv_ceil_dec_str(log2_full_e2e_copies_iv, 2)
        else:
            log2_rk2_inner_gates_ub = 0.0
            log2_e2e_gates_complete_ub = e2e_iv["log2_e2e_gates_ub"]
            log2_e2e_copies_complete_ub = e2e_iv["log2_e2e_copies_ub"]
            log2_e2e_gates_complete_dec = e2e_iv["log2_e2e_gates_ub_dec"]
            log2_e2e_copies_complete_dec = e2e_iv["log2_e2e_copies_ub_dec"]
            log2_e2e_gates_complete_dec2 = e2e_iv["log2_e2e_gates_ub_dec2"]
            log2_e2e_copies_complete_dec2 = e2e_iv["log2_e2e_copies_ub_dec2"]

        return {
            "mode": (
                f"CM bi-shape Stage-2 bootstrap{' + dyadic Richardson' if dyadic_richardson else ''}"
                f"{' + uniform-D adaptive KKT' if multiscale_adaptive else ''}"
            ),
            "evidence_tag": CM_CONDITIONAL_EVIDENCE_STATUS,
            "evidence_status": CM_CONDITIONAL_EVIDENCE_STATUS,
            "scope_note": CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE,
            "n_ring": n_ring,
            "N": N,
            "k_star": k,
            "fdim": int(s12["fdim"]),
            "tau": tau,
            "g_max": int(s12["g_max"]),
            "dyadic_richardson": bool(dyadic_richardson),
            "multiscale_adaptive": bool(multiscale_adaptive),
            "uniform_stage1_cutoff": True,
            "num_certified_inequalities": int(s12["num_certified_inequalities"]),
            "beta_input_c2_bits": b_in,
            "log2_r_int": log2_r_int,
            "log2_e2k_int": log2_e2k_int,
            "c1_ub": s12["c1_ub"],
            "c1_ub_dec": s12["c1_ub_dec"],
            "log2_SQ_ub": s12["log2_SQ_ub"],
            "log2_SQ_ub_dec": s12["log2_SQ_ub_dec"],
            "log2_M_ub": s12["log2_M_ub"],
            "log2_M_ub_dec": s12["log2_M_ub_dec"],
            "log2_D_stage2_ub": s12["log2_D_stage2_ub"],
            "log2_D_stage1_max_ub": s12["log2_D_stage1_max_ub"],
            "log2_D_gmax_ub": s12["log2_D_gmax_ub"],
            "log2_M_call3b_ub": s12["log2_M_call3b_ub"],
            "log2_M_call4_ub": s12["log2_M_call4_ub"],
            "log2_M_peak_ub": s12["log2_M_peak_ub"],
            "log2_M_peak_ub_dec": s12["log2_M_peak_ub_dec"],
            "log2_M_peak_ub_dec2": s12["log2_M_peak_ub_dec2"],
            "two_log2_M_sq_ub": e2e_iv["two_log2_M_sq_ub"],
            "two_log2_M_sq_ub_dec": e2e_iv["two_log2_M_sq_ub_dec"],
            "log2_total_visits_ub": e2e_iv["log2_total_visits_ub"],
            "log2_total_visits_ub_dec": e2e_iv["log2_total_visits_ub_dec"],
            "log2_outer_only_e2e_copies_ub": e2e_iv["log2_e2e_copies_ub"],
            "log2_outer_only_e2e_copies_ub_dec": e2e_iv["log2_e2e_copies_ub_dec"],
            "log2_outer_only_e2e_copies_ub_dec2": e2e_iv["log2_e2e_copies_ub_dec2"],
            "log2_outer_only_e2e_gates_ub": e2e_iv["log2_e2e_gates_ub"],
            "log2_outer_only_e2e_gates_ub_dec": e2e_iv["log2_e2e_gates_ub_dec"],
            "log2_outer_only_e2e_gates_ub_dec2": e2e_iv["log2_e2e_gates_ub_dec2"],
            "log2_ranktwo_inner_e2e_gates_ub": log2_rk2_inner_gates_ub,
            "ranktwo_dominates_outer": bool(log2_rk2_inner_gates_ub > e2e_iv["log2_e2e_gates_ub"]),
            "log2_e2e_copies_ub": log2_e2e_copies_complete_ub,
            "log2_e2e_copies_ub_dec": log2_e2e_copies_complete_dec,
            "log2_e2e_copies_ub_dec2": log2_e2e_copies_complete_dec2,
            "log2_e2e_gates_ub": log2_e2e_gates_complete_ub,
            "log2_e2e_gates_ub_dec": log2_e2e_gates_complete_dec,
            "log2_e2e_gates_ub_dec2": log2_e2e_gates_complete_dec2,
            "e2e_detail": e2e_iv,
            "snapped_dyadics": dict(s12["snapped_dyadics"]),
        }
    finally:
        iv.dps = old_iv_dps
        mpmath.mp.dps = old_mp_dps


# =============================================================================
# 5. `[Proved]` 60-Digit `mpmath.iv` Real `O_N` Subroutine Solver & Certifier (`delta >= 3`)
# =============================================================================


@lru_cache(maxsize=512)
def _solve_and_certify_real_on_stage12_core(
    n_ring: int,
    delta: int,
    *,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    rational_det_basis: bool = True,
    eta_override: Optional[Fraction] = None,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float | int | Fraction | Decimal] = None,
    m_tr_mult: int = 1,
    _tamper_snaps_override: Optional[Tuple[Tuple[str, int, int], ...]] = None,
) -> Dict[str, Any]:
    """
    `beta_input`-independent Stage-1/Stage-2 60-digit `mpmath.iv` bootstrap core for
    `solve_and_certify_real_on_iv` (`by Remark 23.7, Stage-1/2 dyadics, c_1, log2_M,
    and log2_r_int do not depend on Definition C.2 beta_input, J_planted, or inner RankTwo`).
    """
    if n_places_override is None:
        _check_power_of_two_n(n_ring, min_n=4)
        N = n_ring // 2
    else:
        _require(
            isinstance(n_places_override, int) and not isinstance(n_places_override, bool) and n_places_override >= 1,
            f"Invalid n_places_override={n_places_override!r}",
        )
        N = n_places_override
    _require(isinstance(delta, int) and not isinstance(delta, bool) and delta >= 3, f"delta must be int >= 3, got {delta!r}")
    _require(isinstance(m_tr_mult, int) and not isinstance(m_tr_mult, bool) and m_tr_mult >= 1, f"m_tr_mult must be int >= 1, got {m_tr_mult!r}")
    if ln_a0_override_f is not None:
        _exact_scalar_to_iv(ln_a0_override_f, "ln_a0_override_f")
    if eta_override is not None and isinstance(eta_override, float):
        _check_finite_float(eta_override, "eta_override")
    g_half = delta // 2
    tau = g_half * (delta - g_half)
    fdim = delta * (delta - 1) // 2
    E0 = max(20, 2 * math.ceil(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2))
    used_cauchy = delta >= 8
    used_fast_envelope = delta > 32
    eta_frac = Fraction(eta_override) if eta_override is not None else Fraction(1, 2 * max(1, N))
    _require(eta_frac > 0, f"eta_override must be positive, got {eta_frac}")
    eta_f = float(eta_frac)
    mtr_log_f = math.log(float(m_tr_mult)) if m_tr_mult > 1 else 0.0
    gamma_I_f = 0.75
    delta_y_f = 0.02
    snap_w_f = math.log(1.0 + 2.0 ** -10)
    e_star_extra = 4
    e_list = [] if used_fast_envelope else list(range(2, E0 + 1, 2))

    vth_N_f = 0.5 * math.log(_theta_sq_c6_float(N, math.log(float(max(1, N))), p_fail=0.25, is_complex=True)) + mtr_log_f
    vth_sq_f = 0.5 * math.log(_theta_sq_c6_float(N, 0.0, p_fail=0.25, is_complex=False))
    c_phi_f = math.log(4.0) if rational_det_basis else (2.0 * vth_N_f + 12.0)
    log_fact_d_f = _log_superfactorial_float(delta)
    pi_d_f = _log_max_pi_col_float(delta)

    def z_s2_on_f(ll: float) -> float:
        ld_nu = _log_max_weyl_dim_float(delta, ll)
        ld_dnu = ld_nu + log_fact_d_f
        l_pi = 0.5 * (min(ld_dnu, math.exp(ll) * pi_d_f) if ll < 50.0 else ld_dnu)
        return math.log(12.04) + (vth_sq_f - vth_N_f) + 2.0 * ld_nu + l_pi

    def c_ser_on_f(ll: float) -> float:
        tot = sum((0.5 ** j) * z_s2_on_f(ll + float(j) * math.log(2.0)) for j in range(45))
        z45 = z_s2_on_f(ll + 45.0 * math.log(2.0))
        tail = (0.5 ** 44) * (z45 + 2.5 * float(fdim) * math.log(2.0))
        return 2.0 * vth_N_f + c_phi_f + tot + tail + 1e-9

    Nh = max(1, N // 2)
    if N == 1:
        base_log_a0_f = math.log(6.0)
    else:
        vth_Nh_f = 0.5 * math.log(_theta_sq_c6_float(Nh, math.log(float(Nh)), p_fail=0.25, is_complex=True))
        v_sq_nh_f = 0.5 * math.log(_theta_sq_c6_float(Nh, 0.0, p_fail=0.25, is_complex=False))
        pi4_f = _log_max_pi_col_float(4)
        sf4_f = _log_superfactorial_float(4)
        tot_nh_f = 0.0
        for j in range(45):
            ll4 = float(j) * math.log(2.0)
            ld4 = _log_max_weyl_dim_float(4, ll4)
            lpi4 = 0.5 * min(ld4 + sf4_f, (2.0 ** j) * pi4_f)
            tot_nh_f += (0.5 ** j) * (math.log(12.04) + (v_sq_nh_f - vth_Nh_f) + 2.0 * ld4 + lpi4)
        ld4_45 = _log_max_weyl_dim_float(4, 45.0 * math.log(2.0))
        z45_4_f = math.log(12.04) + (v_sq_nh_f - vth_Nh_f) + 2.0 * ld4_45 + 0.5 * (ld4_45 + sf4_f)
        c1_rk2_f = 2.0 * vth_Nh_f + math.log(4.0) + tot_nh_f + (0.5 ** 44) * (z45_4_f + 15.0 * math.log(2.0)) + 1e-9
        base_log_a0_f = max(math.log(6.0), 0.1875 + c1_rk2_f)
    if ln_a0_override_f is not None:
        a0_m, a0_e, log_a0_f = _snap_a0_override_certified(ln_a0_override_f)
    else:
        a0_m, a0_e, log_a0_f = _snap_10bit_float(base_log_a0_f)

    def _robbins_comb_ub_float(n_c: int, m_c: int) -> float:
        if m_c == 0 or m_c == n_c:
            return 0.0
        if n_c <= 4096:
            return math.log(math.comb(n_c, m_c))
        k_c = n_c - m_c
        return (
            0.5 * float(2 * n_c + 1) * math.log(float(n_c))
            - 0.5 * float(2 * m_c + 1) * math.log(float(m_c))
            - 0.5 * float(2 * k_c + 1) * math.log(float(k_c))
            - 0.5 * math.log(2.0 * math.pi)
            + 1.0 / (12.0 * float(n_c))
        )

    c_star_floor_f = math.log(99.0 / (32.0 * 1.04 * 0.01)) + 1e-12
    lw_on_f: Dict[Tuple[int, int], float] = {}
    fast_buckets_f: Dict[int, List[Tuple[int, int, float, float, bool]]] = {}
    lgd_by_g_f: Dict[int, float] = {}
    max_np = 0
    if not used_cauchy:
        c_mu_f = {av: c_ser_on_f(math.log(float((2 * av) if (av % 2 == 0) else (2 * av + 2)))) for av in range(1, E0 + 1)}
        parts_all = {sv: _partitions_bounded(sv, g_half) for sv in range(0, E0 + 1)}
        best_cs_f = 0.0
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            eg = 2 * tg + e_star_extra
            cs_acc = 0.0
            np_cnt = 0
            for ev in range(0, E0 + 1, 2):
                bl: List[float] = []
                for al in parts_all[ev]:
                    if len(al) > min(g, delta - g):
                        continue
                    dx = _weyl_dim_int(g, al) * _weyl_dim_int(delta - g, al)
                    if dx <= 0:
                        continue
                    rk_s = _rk_sigma_alpha(al)
                    if ev < eg:
                        np_cnt += 1
                        cs_acc += float(1 << tg) * float(dx) * math.sqrt(float(rk_s))
                    if ev >= 2:
                        a1 = al[0]
                        q_al = a1 + len(al) - 1
                        pq = 0.5 * float(ev) * math.log(float(q_al))
                        bl.append(snap_w_f + float(tg) * math.log(2.0) + math.log(float(dx)) + math.log(float(rk_s)) + pq + 0.5 * c_mu_f[a1])
                if ev >= 2 and bl:
                    lw_on_f[(g, ev)] = _logsumexp_float(bl)
            best_cs_f = max(best_cs_f, cs_acc)
            max_np = max(max_np, np_cnt)
        log_c_star_f = max(c_star_floor_f, math.log(best_cs_f))
        log_max_np_f = math.log(float(max_np))
    elif not used_fast_envelope:
        max_eg = 2 * tau + e_star_extra
        dp = [[0] * (max_eg + 1) for _ in range(delta + 1)]
        dp[0][0] = 1
        for r0 in range(1, delta + 1):
            row = dp[r0 - 1][:]
            for si in range(r0, max_eg + 1):
                row[si] += row[si - r0]
            dp[r0] = row
        half_cmu_f = {ev: 0.5 * c_ser_on_f(math.log(float(2 * ev))) for ev in e_list}
        cs_lse_f = []
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            eg = 2 * tg + e_star_extra
            np_cnt = sum(dp[g][ev] for ev in range(0, eg, 2))
            max_np = max(max_np, np_cnt)
            d_vars = g * g
            cs_terms = [float(tg) * math.log(2.0)]
            for ev in e_list:
                mv = ev // 2
                rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                lrk = min(float(ev) * math.log(2.0), math.log(rk_rat.numerator) - math.log(rk_rat.denominator))
                lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                plk = 0.5 * float(ev) * math.log(float(ev))
                lw_on_f[(g, ev)] = snap_w_f + float(tg) * math.log(2.0) + lbin + lrk + plk + half_cmu_f[ev]
                if ev < eg:
                    cs_terms.append(float(tg) * math.log(2.0) + lbin + 0.5 * lrk)
            cs_lse_f.append(_logsumexp_float(cs_terms))
        log_c_star_f = max(c_star_floor_f, max(cs_lse_f))
        log_max_np_f = math.log(float(max_np))
    else:
        max_eg = 2 * tau + e_star_extra
        log_max_np_f = _robbins_comb_ub_float(g_half + max_eg - 1, max_eg - 1)
        log_c_star_f = max(
            c_star_floor_f,
            math.log(float(tau + 2))
            + float(2 * tau + 1) * math.log(2.0)
            + _robbins_comb_ub_float(3 * tau + 1, 2 * tau + 2),
        )
        snap_cmu_f: Dict[int, float] = {}
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            eg = 2 * tg + e_star_extra
            lgd_by_g_f[g] = sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            b_all = [(a, b, False) for a, b in _dyadic_even_buckets(2, eg - 2)] + [(a, b, True) for a, b in _dyadic_even_buckets(eg, E0)]
            g_lst: List[Tuple[int, int, float, float, bool]] = []
            for a, b, is_tail in b_all:
                ls = _snap_4bit_int(2 * b)
                if ls not in snap_cmu_f:
                    snap_cmu_f[ls] = 0.5 * c_ser_on_f(math.log(float(ls)))
                cnt_l = math.log(float((b - a) // 2 + 1))
                lbin_b = _robbins_comb_ub_float(tg + b - 1, b)
                g_lst.append((a, b, cnt_l, lbin_b + snap_cmu_f[ls], is_tail))
            fast_buckets_f[g] = g_lst
    fast_eval_rows_f: List[Tuple[float, float, List[Tuple[float, float, float, float, float, bool]]]] = []
    if used_fast_envelope:
        ln2_fast_f = math.log(2.0)
        ln201_fast_f = math.log(2.01)
        for g in range(1, g_half + 1):
            tg_f = float(g * (delta - g))
            ext_base_f = ln201_fast_f - lgd_by_g_f[g]
            row_pre: List[Tuple[float, float, float, float, float, bool]] = []
            for a, b, cnt_l, inc_b, is_tail in fast_buckets_f[g]:
                fa = float(a)
                fb = float(b)
                ca0 = fa * ln2_fast_f + 0.5 * fa * math.log(fa)
                cb0 = fb * ln2_fast_f + 0.5 * fb * math.log(fb)
                pref_c = cnt_l + snap_w_f + tg_f * ln2_fast_f + inc_b
                row_pre.append((pref_c, ca0, 0.5 * fa, cb0, 0.5 * fb, is_tail))
            fast_eval_rows_f.append((tg_f, ext_base_f, row_pre))
    c1_val_f = c_ser_on_f(0.0)
    w_dom_f = 256.0 / 127.0
    ups_f = 1.0 + (25.0 / 16.0) * (gamma_I_f ** 2)
    a_ups_f = 1.5 * w_dom_f * ups_f
    norm_c_f = (4.0 / 3.0) * 1.016 * 32.04
    kp_f = ((gamma_I_f ** 2) / ups_f) * (2.0 / 3.0)
    b_num_f = 256.0 / (math.pi * kp_f)

    # Uniform Stage-1 & Stage-2 cutoff `D_g = D_stage2` across all `1 <= g <= delta - 1`:
    d1_mult_on = float(4 * tau) if multiscale_adaptive else float(16 * tau)
    d_s2_mult_on = d1_mult_on
    e1_on = E0 + 2
    c_2e1_f = c_ser_on_f(math.log(float(2 * e1_on)))

    log2_M_f = float(max(120, 18 * tau))
    th_m, th_e = 1024, 0
    ns_m, ns_e = 1024, 0
    gk_m, gk_e = 1024, 0
    tx_m, tx_e = 1024, 0
    sq_m, sq_e = 1024, 0
    m_m, m_e = 1024, 0
    log2_e2k_int = max(15, 2 * tau)
    log2_r_int = max(40, 6 * tau)
    i_0_int = 30

    for _outer in range(26):
        log_M_cur = log2_M_f * math.log(2.0)
        log_D1_cur = log_M_cur + math.log(d1_mult_on) + 1e-12
        log_Ds2_cur = log_M_cur + math.log(d_s2_mult_on) + 1e-12
        if multiscale_adaptive:
            ld_D_s1 = min(
                _log_max_weyl_dim_float(delta, log_D1_cur),
                _weyl_f_budget_float(delta, 1, log_D1_cur + math.log(float(tau))),
            )
            ld_2D_s1 = min(
                _log_max_weyl_dim_float(delta, log_D1_cur + math.log(2.0)),
                _weyl_f_budget_float(delta, 1, log_D1_cur + math.log(float(2 * tau))),
            )
        else:
            ld_D_s1 = _log_max_weyl_dim_float(delta, log_D1_cur)
            ld_2D_s1 = _log_max_weyl_dim_float(delta, log_D1_cur + math.log(2.0))

        log_nZ_pair_f = math.log(4.0) + 2.0 * ld_2D_s1 + log_max_np_f
        log_nZ_xi_f = math.log(4.0) + 2.0 * ld_D_s1
        Theta_Z_f = float(m_tr_mult) * math.sqrt(_theta_sq_c6_float(N, log_nZ_pair_f, p_fail=0.25, is_complex=True))
        th_m, th_e, log_Th_f = _snap_10bit_float(math.log(Theta_Z_f))

        log_ns_lb = math.log(8693.0) + 2.0 * log_c_star_f + math.log(math.log(16.0 * float(N)) + log_nZ_pair_f)
        ns_m, ns_e, log_ns_f = _snap_10bit_float(log_ns_lb, require_int=True)
        for _ in range(3):
            M0_f = math.log(8.0 * float(N)) + log_nZ_pair_f + log_ns_f
            req_ns = float(2 * tau + 6) * math.log(2.0) + math.log(M0_f)
            if log_ns_f < req_ns:
                ns_m, ns_e, log_ns_f = _snap_10bit_float(req_ns, require_int=True)
        M0_f = math.log(8.0 * float(N)) + log_nZ_pair_f + log_ns_f

        log_2cs_f = _logsumexp_float([math.log(2.0) + log_c_star_f, math.log(3.0 / 32.0)])
        i_0_int = int(math.ceil((math.log(16.0) + log_2cs_f + ld_D_s1) / math.log(2.0)))

        if dyadic_richardson:
            log_GK_real_f = _logsumexp_float([math.log(36.1) + log_ns_f, 0.0])
            log_GK_lb_f = _logsumexp_float([math.log(140.5 * M0_f) + float(2 * tau) * math.log(2.0) + log_ns_f, 0.0])
        else:
            log_GK_real_f = _logsumexp_float([math.log(6.2 * float(i_0_int)) + log_ns_f, 0.0])
            log_GK_lb_f = _logsumexp_float([math.log(24.2 * float(i_0_int) * M0_f) + float(2 * tau) * math.log(2.0) + log_ns_f, 0.0])
        gk_m, gk_e, log_GK_f = _snap_10bit_float(log_GK_lb_f)

        x_xi_f = math.log(2.02 * 16.0 * float(N)) + log_nZ_xi_f
        b1_txi_f = math.log(2048.0 * float(N * N) / (9.0 * (gamma_I_f ** 2))) + log_GK_real_f
        b2_txi_f = math.log((128.0 / (2.0 * math.pi)) * float(N * N) * ((1.0 + math.sqrt(2.0 * x_xi_f)) ** 2)) + float(2 * tau) * math.log(2.0) + log_GK_f
        tx_m, tx_e, log_Txi_f = _snap_10bit_float(0.5 * max(b1_txi_f, b2_txi_f))

        vth_chi_f = 0.5 * math.log(_theta_sq_c6_float(N, log_nZ_xi_f, p_fail=0.25, is_complex=True)) + mtr_log_f
        log2_e2k_int = max(15, 2 * tau)
        for _in_it in range(22):
            log_e2k_f = float(log2_e2k_int) * math.log(2.0)
            log_r_start = math.log(1.016 * (4.0 / 3.0) * a_ups_f) + float(2 * tau) * math.log(2.0) + 2.0 * math.log(Theta_Z_f) + log_a0_f + log_e2k_f
            log2_r_int = int(math.ceil(log_r_start / math.log(2.0)))
            log_r_f = float(log2_r_int) * math.log(2.0)
            for _ in range(8):
                log_SQ_lb = math.log(norm_c_f) + log_Th_f + _logsumexp_float([
                    math.log(128.0) + log_GK_f,
                    math.log(a_ups_f) + log_a0_f + log_e2k_f + log_r_f + 2.0 * log_Txi_f,
                ])
                sq_m, sq_e, log_SQ_f = _snap_10bit_float(log_SQ_lb)
                req_r_32 = (
                    float(tau) * math.log(2.0) + vth_chi_f + 0.5 * log_SQ_f
                    - math.log(0.25 * gamma_I_f) - log_Txi_f - 0.5 * (math.log(32.0) + log_Th_f)
                )
                req_r_kp = math.log((2.0 / 3.0) / ups_f) + log_e2k_f - 2.0 * log_Txi_f
                log2_r_int = int(math.ceil(max(log_r_start, req_r_32 + 1e-9, req_r_kp + 1e-9, log_e2k_f - math.log(1.5)) / math.log(2.0)))
                log_r_f = float(log2_r_int) * math.log(2.0)
            log_SQ_lb = math.log(norm_c_f) + log_Th_f + _logsumexp_float([
                math.log(128.0) + log_GK_f,
                math.log(a_ups_f) + log_a0_f + log_e2k_f + log_r_f + 2.0 * log_Txi_f,
            ])
            sq_m, sq_e, log_SQ_f = _snap_10bit_float(log_SQ_lb)
            t_kap_f = ((1.0 / 12.0) ** (1.0 / float(N))) / (12.0 * math.sqrt(2.0))
            l24_f = math.log(24.0) / float(N)
            log_e2k_req = max(
                math.log(1.51),
                2.0 * (-math.log(t_kap_f) + l24_f) + math.log(1.5) + 0.005,
                (math.log((b_num_f + 0.5) * float(N * N)) + log_r_f - 2.0 * math.log(t_kap_f) + 2.0 * l24_f) / 3.0,
            )
            log2_e2k_int = int(math.ceil(log_e2k_req / math.log(2.0)))

        cQ_f = log_SQ_f
        cDs2_f = c_ser_on_f(log_Ds2_cur)
        subadd_f = float(delta - 1) * math.log(16.0)
        log_M_lin = math.log(16.0 * float(tau) / eta_f) + math.log(cDs2_f + c1_val_f + cQ_f + 4.0 + subadd_f)

        # Phase-A lower bounds for Regimes II & III (`ensuring Phase-B 3-regime Lemma 16.7 closure`):
        req_M_reg2 = 0.0
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            lgd_r2 = lgd_by_g_f[g] if used_fast_envelope else sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            step_b_f = math.log(float((tg + e1_on + 1) * (tg + e1_on)) / float((e1_on + 2) * (e1_on + 1)))
            req_ratio_m = (math.log(2.0) + step_b_f + math.log(4.0) + 2.5 * float(fdim) * math.log(float(e1_on + 2) / float(e1_on)) + 1e-6) / 0.75
            num_tail_f = (
                math.log(2.0)
                + snap_w_f
                + math.log(2.01)
                - lgd_r2
                + float(tg) * math.log(2.0)
                + _robbins_comb_ub_float(tg + e1_on - 1, e1_on)
                + float(e1_on) * math.log(2.0)
                + 0.5 * c_2e1_f
                + 0.5 * c_phi_f
                + cQ_f
                + delta_y_f
                + math.log(8.0 * float(g_half))
                + 1e-6
            )
            req_M_reg2 = max(req_M_reg2, req_ratio_m, num_tail_f / (0.375 * float(e1_on) - float(tg)))

        c_2Ds1_f = c_ser_on_f(log_D1_cur + math.log(2.0))
        log_reg3_pos_f = (
            math.log(float(g_half))
            + math.log(2.0 * 2.01 * (1025.0 / 1024.0))
            + float(tau) * math.log(2.0)
            + float(delta) * (log_D1_cur + 0.01)
            + 2.0 * ld_D_s1
            + ld_2D_s1
            + 0.5 * c_2Ds1_f
            + 0.5 * c_phi_f
            + 2.5 * math.log(16.0)
            + math.log(4.0)
        )
        req_M_reg3 = 4.0 * (-math.log(eta_f / float(16 * tau * delta)) + math.log(log_reg3_pos_f + cQ_f + delta_y_f + math.log(8.0)) + 1e-5)
        log_M_floor_all = max(log_M_lin, req_M_reg2, req_M_reg3)
        tgt_reg1_each = -cQ_f - delta_y_f - math.log(4.0 * float(g_half)) - 1e-8

        if not used_fast_envelope:
            req_log_M = 0.0
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
                for ev in e_list:
                    pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                    if pinv > 0.0:
                        ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                        req_log_M = max(req_log_M, (lw_on_f[(g, ev)] + ext + 0.5 * c_phi_f + cQ_f + delta_y_f + math.log(4.0 * float(g_half))) / pinv)

            m_m, m_e, log_M_snap = _snap_10bit_float(max(req_log_M, log_M_floor_all), require_even_int=True)
            for _ in range(6):
                worst_lse = -1e300
                for g in range(1, g_half + 1):
                    tg = g * (delta - g)
                    eg = 2 * tg + e_star_extra
                    lgd = sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
                    terms_g = [
                        lw_on_f[(g, ev)] + ((math.log(2.01) - lgd) if ev >= eg else 0.0) + 0.5 * c_phi_f
                        - (0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)) * log_M_snap
                        for ev in e_list
                    ]
                    worst_lse = max(worst_lse, _logsumexp_float(terms_g))
                if worst_lse <= tgt_reg1_each:
                    break
                m_m, m_e, log_M_snap = _bump_snap_10bit(m_m, m_e, require_even_int=True)
        else:
            half_c_phi_fast_f = 0.5 * c_phi_f

            def _worst_fast_lse_f(lm_try: float) -> float:
                w_val = -1e300
                for tg_f, ext_base_f, row_pre in fast_eval_rows_f:
                    ext_tail_f = ext_base_f + tg_f * lm_try
                    t_g_list = []
                    for pref_c, ca0, ha, cb0, hb, is_tail in row_pre:
                        ext = ext_tail_f if is_tail else 0.0
                        ca = ca0 - ha * lm_try
                        cb = cb0 - hb * lm_try
                        t_g_list.append(pref_c + ext + half_c_phi_fast_f + (ca if ca >= cb else cb))
                    lse_row = _logsumexp_float(t_g_list)
                    if lse_row > w_val:
                        w_val = lse_row
                return w_val

            tgt_lse = tgt_reg1_each
            lo_m = max(log_M_floor_all, cQ_f)
            hi_m = max(lo_m + 10.0, 4.0 * cQ_f + 1e4)
            for _ in range(40):
                if _worst_fast_lse_f(hi_m) <= tgt_lse:
                    break
                lo_m = hi_m
                hi_m *= 2.0
            _require(_worst_fast_lse_f(hi_m) <= tgt_lse, "Fast LSE bracket search exceeded 2^40")
            for _ in range(36):
                mid_m = 0.5 * (lo_m + hi_m)
                if _worst_fast_lse_f(mid_m) <= tgt_lse:
                    hi_m = mid_m
                else:
                    lo_m = mid_m
            m_m, m_e, log_M_snap = _snap_10bit_float(max(hi_m, log_M_floor_all), require_even_int=True)
            for _ in range(6):
                if _worst_fast_lse_f(log_M_snap) <= tgt_lse:
                    break
                m_m, m_e, log_M_snap = _bump_snap_10bit(m_m, m_e, require_even_int=True)
        log2_M_f = log_M_snap / math.log(2.0)

    if _tamper_snaps_override is not None:
        for k_ov, m_ov, e_ov in _tamper_snaps_override:
            if k_ov == "a0":
                a0_m, a0_e = int(m_ov), int(e_ov)
            elif k_ov == "Theta_rnd":
                th_m, th_e = int(m_ov), int(e_ov)
            elif k_ov == "ns":
                ns_m, ns_e = int(m_ov), int(e_ov)
            elif k_ov == "GK":
                gk_m, gk_e = int(m_ov), int(e_ov)
            elif k_ov == "Txi":
                tx_m, tx_e = int(m_ov), int(e_ov)
            elif k_ov == "SQ":
                sq_m, sq_e = int(m_ov), int(e_ov)
            elif k_ov == "M":
                m_m, m_e = int(m_ov), int(e_ov)
            else:
                raise ValueError(f"Unknown _tamper_snaps_override key {k_ov!r}")

    # --- Phase B: Full 60-Digit Outward-Rounded `mpmath.iv` Certification over `O_N` ---
    old_iv_dps = iv.dps
    old_mp_dps = mpmath.mp.dps
    iv.dps = 60
    mpmath.mp.dps = 60
    try:
        checks_on = 0

        def req_ge_on(have: object, need: object, label: str) -> None:
            nonlocal checks_on
            h_iv = iv.mpf(have)
            n_iv = iv.mpf(need)
            if not (h_iv.a >= n_iv.b):
                raise ValueError(f"REAL O_N CERTIFICATION FAILED [{label}]: have.a={h_iv.a} < need.b={n_iv.b}")
            checks_on += 1

        LOG2 = iv.log(2)
        ilog = lambda x: iv.log(iv.mpf(x))
        eta = eta_frac
        mtr_log_iv = ilog(m_tr_mult) if m_tr_mult > 1 else iv.mpf(0)
        gamma_I = Fraction(3, 4)
        delta_y = iv.mpf("0.02")
        snap_w = iv.log(1 + iv.mpf(2) ** -10)

        def theta_sq_iv(N_pl: int, log_mZ: object, is_complex: bool = True) -> object:
            mult = iv.mpf("2.02") if is_complex else iv.mpf("1.01")
            x = _ivmax(iv.mpf(1), iv.log(mult * 4 * N_pl) + iv.mpf(log_mZ))
            return (iv.mpf(17) / (2 * iv.pi)) * (N_pl * N_pl) * (1 + iv.sqrt(2 * x)) ** 2

        vth_N_wc = iv.log(theta_sq_iv(N, ilog(max(1, N)), is_complex=True)) / 2 + mtr_log_iv
        vth_sq_wc = iv.log(theta_sq_iv(N, iv.mpf(0), is_complex=False)) / 2
        c_phi = iv.log(4) if rational_det_basis else (2 * vth_N_wc + iv.mpf(12))
        fact_d_iv = [ilog(math.factorial(r)) for r in range(delta + 1)]
        log_sf_d = sum(fact_d_iv[1:delta], iv.mpf(0))
        lob_d = sum(
            ((j - 2) * ilog(j - 2) + j * ilog(j) - 2 * (j - 1) * LOG2 - (2 * j - 3) * ilog(2 * j - 3) for j in range(3, delta + 1)),
            iv.mpf(0),
        ) / 2
        pi_d = _log_max_pi_col_iv(delta)
        ws_d_iv_cache: Dict[int, object] = {}

        def logmaxweyl_d_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf <= 6 and delta <= 10:
                lc = max(1, math.ceil(Lf))
                if lc <= 6:
                    if lc not in ws_d_iv_cache:
                        best_p = 1

                        def _rec_d(rem: int, mv: int, pref: Tuple[int, ...]) -> None:
                            nonlocal best_p
                            if rem == 0:
                                pts = pref + (0,)
                                pr = 1
                                for a_i in range(delta):
                                    for b_i in range(a_i + 1, delta):
                                        pr *= pts[a_i] - pts[b_i] + (b_i - a_i)
                                if pr > best_p:
                                    best_p = pr
                                return
                            for v_i in range(mv, -1, -1):
                                _rec_d(rem - 1, v_i, pref + (v_i,))

                        _rec_d(delta - 1, lc, ())
                        ws_d_iv_cache[lc] = ilog(best_p) - log_sf_d
                    return ws_d_iv_cache[lc]
            return lob_d + fdim * _iv_log_q(Lf + (delta - 1)) - log_sf_d

        def z_s2_on_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            ld_nu = logmaxweyl_d_iv(Lf)
            ld_dnu = ld_nu + log_sf_d
            if Lf.numerator.bit_length() - Lf.denominator.bit_length() < 80:
                l_pi = _ivmin(ld_dnu, _iv_q(Lf) * pi_d) / 2
            else:
                l_pi = ld_dnu / 2
            return iv.log(iv.mpf("12.04")) + (vth_sq_wc - vth_N_wc) + 2 * ld_nu + l_pi

        cs_on_cache: Dict[Fraction, object] = {}

        def c_ser_on_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf in cs_on_cache:
                return cs_on_cache[Lf]
            tot = sum((iv.mpf(2) ** (-j) * z_s2_on_iv(Lf * (2 ** j)) for j in range(45)), iv.mpf(0))
            z45 = z_s2_on_iv(Lf * (2 ** 45))
            tail = (iv.mpf(2) ** (-44)) * (z45 + iv.mpf("2.5") * fdim * LOG2)
            cs_on_cache[Lf] = 2 * vth_N_wc + c_phi + tot + tail + iv.mpf("1e-9")
            return cs_on_cache[Lf]

        # Base `RankTwo` seed `a_0` certification (`C6R0` — enforced unconditionally whether or not `ln_a0_override_f` is set):
        if N == 1:
            a0_base_req = iv.log(6)
        else:
            vth_Nh = iv.log(theta_sq_iv(Nh, ilog(Nh), is_complex=True)) / 2
            v_sq_nh = iv.log(theta_sq_iv(Nh, iv.mpf(0), is_complex=False)) / 2
            pi4_iv = _log_max_pi_col_iv(4)
            sf4_iv = sum((ilog(math.factorial(r)) for r in range(1, 4)), iv.mpf(0))
            lob4_iv = sum(
                ((j - 2) * ilog(j - 2) + j * ilog(j) - 2 * (j - 1) * LOG2 - (2 * j - 3) * ilog(2 * j - 3) for j in range(3, 5)),
                iv.mpf(0),
            ) / 2

            def logmaxweyl4_on_iv(L_int: int) -> object:
                if L_int <= 6:
                    bp = 1
                    for p1 in range(L_int + 1):
                        for p2 in range(p1 + 1):
                            for p3 in range(p2 + 1):
                                pts = (p1, p2, p3, 0)
                                pr = 1
                                for a_i in range(4):
                                    for b_i in range(a_i + 1, 4):
                                        pr *= pts[a_i] - pts[b_i] + (b_i - a_i)
                                if pr > bp:
                                    bp = pr
                    return ilog(bp) - sf4_iv
                return lob4_iv + 6 * ilog(L_int + 3) - sf4_iv

            tot_nh = iv.mpf(0)
            for j in range(45):
                Lr = 2 ** j
                ld4 = logmaxweyl4_on_iv(Lr)
                lpi4 = _ivmin(ld4 + sf4_iv, _iv_q(Lr) * pi4_iv) / 2
                tot_nh += (iv.mpf(2) ** (-j)) * (iv.log(iv.mpf("12.04")) + (v_sq_nh - vth_Nh) + 2 * ld4 + lpi4)
            ld4_45_iv = logmaxweyl4_on_iv(2 ** 45)
            z45_4 = iv.log(iv.mpf("12.04")) + (v_sq_nh - vth_Nh) + 2 * ld4_45_iv + (ld4_45_iv + sf4_iv) / 2
            c1_rk2 = 2 * vth_Nh + iv.log(4) + tot_nh + (iv.mpf(2) ** (-44)) * (z45_4 + iv.mpf("2.5") * 6 * LOG2) + iv.mpf("1e-9")
            a0_base_req = _ivmax(iv.log(6), _iv_q(Fraction(3, 16)) + c1_rk2)

        log_a0 = _check_snap_dyadic_log_iv(a0_m, a0_e, "a0", "dyadic")
        if ln_a0_override_f is not None:
            ov_iv = _exact_scalar_to_iv(ln_a0_override_f, "ln_a0_override_f")
            _require(_dyadic_ge_six(a0_m, a0_e), f"O_N a0=({a0_m}, {a0_e}) < 6")
            checks_on += 1
            req_ge_on(log_a0, ov_iv, "O_N C6R0 override lower: ln(a0) >= ln_a0_override")
        elif N == 1:
            a0_frac = _check_snap_canonical(_dyadic_fraction(a0_m, a0_e), "a0", "dyadic")
            _require(
                Fraction(6, 1) <= a0_frac <= Fraction(6, 1) * Fraction(1025, 1024),
                f"O_N C6R0 exact rational check at N=1 failed: a0_frac={a0_frac}",
            )
            checks_on += 2
        else:
            req_ge_on(log_a0, a0_base_req, "O_N C6R0 lower: a0 >= max(6, e^{3/16 + c1(RankTwo)})")
            req_ge_on(a0_base_req + _iv_log_q(Fraction(1025, 1024)), log_a0, "O_N C6R0 upper")

        c_star_floor_iv = _iv_log_q(Fraction(99, 100) / (Fraction(32) * Fraction(104, 100) * Fraction(1, 100)))
        lw_on_iv: Dict[Tuple[int, int], object] = {}
        if not used_cauchy:
            c_mu_iv = {av: c_ser_on_iv((2 * av) if (av % 2 == 0) else (2 * av + 2)) for av in range(1, E0 + 1)}
            parts_all = {sv: _partitions_bounded(sv, g_half) for sv in range(0, E0 + 1)}
            best_cs = iv.mpf(0)
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                cs = iv.mpf(0)
                for ev in range(0, E0 + 1, 2):
                    bl_iv: List[object] = []
                    for al in parts_all[ev]:
                        if len(al) > min(g, delta - g):
                            continue
                        dx = _weyl_dim_int(g, al) * _weyl_dim_int(delta - g, al)
                        if dx <= 0:
                            continue
                        rk_s = _rk_sigma_alpha(al)
                        if ev < eg:
                            cs += iv.mpf(1 << tg) * dx * iv.sqrt(iv.mpf(rk_s))
                        if ev >= 2:
                            a1 = al[0]
                            q_al = a1 + len(al) - 1
                            bl_iv.append(snap_w + tg * LOG2 + ilog(dx) + ilog(rk_s) + ev * ilog(q_al) / 2 + c_mu_iv[a1] / 2)
                    if ev >= 2 and bl_iv:
                        lw_on_iv[(g, ev)] = _iv_lse(bl_iv)
                best_cs = _ivmax(best_cs, cs)
            log_c_star = _ivmax(c_star_floor_iv, iv.log(best_cs))
            log_max_np_iv = ilog(max_np)
        elif not used_fast_envelope:
            half_cmu_iv = {ev: c_ser_on_iv(2 * ev) / 2 for ev in e_list}
            cs_lse_list = []
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                d_vars = g * g
                cs_terms_iv = [tg * LOG2]
                for ev in e_list:
                    mv = ev // 2
                    rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                    lrk = _ivmin(ev * LOG2, _iv_log_q(rk_rat))
                    lbin = ilog(math.comb(tg + ev - 1, ev))
                    plk = ev * ilog(ev) / 2
                    lw_on_iv[(g, ev)] = snap_w + tg * LOG2 + lbin + lrk + plk + half_cmu_iv[ev]
                    if ev < eg:
                        cs_terms_iv.append(tg * LOG2 + lbin + lrk / 2)
                cs_lse_list.append(_iv_lse(cs_terms_iv))
            log_c_star = _ivmax(c_star_floor_iv, *cs_lse_list)
            log_max_np_iv = ilog(max_np)
        else:
            max_eg = 2 * tau + e_star_extra
            log_max_np_iv = _iv_log_comb_ub(g_half + max_eg - 1, max_eg - 1)
            log_c_star = _ivmax(
                c_star_floor_iv,
                ilog(tau + 2) + (2 * tau + 1) * LOG2 + _iv_log_comb_ub(3 * tau + 1, 2 * tau + 2),
            )

        def c_ser_on_iv_mpf(L_iv_in: object) -> object:
            L_iv = iv.mpf(L_iv_in)
            _require(bool(L_iv.a > 0), "L_iv must be positive in c_ser_on_iv_mpf")
            tot_iv = iv.mpf(0)
            for j in range(45):
                Lj = L_iv * (iv.mpf(2) ** j)
                ld_nu = lob_d + fdim * iv.log(Lj + iv.mpf(delta - 1)) - log_sf_d
                ld_dnu = ld_nu + log_sf_d
                z_j = iv.log(iv.mpf("12.04")) + (vth_sq_wc - vth_N_wc) + 2 * ld_nu + ld_dnu / 2
                tot_iv += (iv.mpf(2) ** (-j)) * z_j
            L45 = L_iv * (iv.mpf(2) ** 45)
            ld45 = lob_d + fdim * iv.log(L45 + iv.mpf(delta - 1)) - log_sf_d
            z45 = iv.log(iv.mpf("12.04")) + (vth_sq_wc - vth_N_wc) + 2 * ld45 + (ld45 + log_sf_d) / 2
            tail = (iv.mpf(2) ** (-44)) * (z45 + iv.mpf("2.5") * fdim * LOG2)
            return 2 * vth_N_wc + c_phi + tot_iv + tail + iv.mpf("1e-9")

        log_M = _check_snap_dyadic_log_iv(m_m, m_e, "M", "even")
        c1 = c_ser_on_iv(1)
        A_star = _iv_q(eta / (4 * tau))
        subadd_on = (delta - 1) * iv.log(16)
        if m_e <= 2048:
            M_frac = _check_snap_canonical(_dyadic_fraction(m_m, m_e), "M", "even")
            M_int = M_frac.numerator
            cM = c_ser_on_iv(M_int)
            delta_adm_iv = iv.mpf("0.5") + (2 * cM + c1 + iv.log(16) + iv.mpf(3)) / A_star
            delta_adm_int = int(mpmath.ceil(delta_adm_iv.b)) + 1
            req_ge_on(iv.mpf(delta_adm_int), delta_adm_iv, "O_N Delta_adm >= delta_adm_iv")
            M_eff_int = (M_int + 2 * delta_adm_int) if multiscale_adaptive else M_int

            # Uniform Stage-1 & Stage-2 cutoff `D_g = D_stage2_int` across all `1 <= g <= g_half`:
            D_stage2_int = (4 * tau * M_eff_int) if multiscale_adaptive else (16 * tau * M_int)
            _require(D_stage2_int % 2 == 0 and D_stage2_int >= 4, "O_N D_stage2_int must be even int >= 4")
            D_g_map: Dict[int, int] = {g: D_stage2_int for g in range(1, g_half + 1)}
            D_s1_max = D_stage2_int
            _require(
                all(D_g_map[g] == D_stage2_int for g in range(1, g_half + 1)),
                "O_N uniform Stage-1 cutoff D_g == D_stage2_int violated",
            )
            checks_on += 1
            _require(
                (delta - 1) * D_stage2_int >= 4 * tau * (delta - 1) * (M_int + 2 * delta_adm_int),
                "O_N exact int Stage-2 closure failed",
            )
            checks_on += 1

            if multiscale_adaptive:
                F_xi_max_iv = iv.mpf(max(D_g_map[g] * (g * (delta - g)) for g in range(1, g_half + 1)))
                ld_D_s1_iv = _ivmin(logmaxweyl_d_iv(D_s1_max), certify_weyl_f_budget_iv(delta, 1, F_xi_max_iv))
                ld_2D_s1_iv = _ivmin(logmaxweyl_d_iv(2 * D_s1_max), certify_weyl_f_budget_iv(delta, 1, 2 * F_xi_max_iv))
            else:
                F_xi_max_iv = iv.mpf(0)
                ld_D_s1_iv = logmaxweyl_d_iv(D_s1_max)
                ld_2D_s1_iv = logmaxweyl_d_iv(2 * D_s1_max)
            D_s1_max_iv = iv.mpf(D_s1_max)
            D_stage2_iv = iv.mpf(D_stage2_int)
            F_c4_iv = iv.mpf(4 * tau * (delta - 1) * M_eff_int) if multiscale_adaptive else iv.mpf(0)
        else:
            M_iv = iv.mpf(m_m) * (iv.mpf(2) ** m_e)
            cM = c_ser_on_iv_mpf(M_iv)
            delta_adm_iv = iv.mpf("0.5") + (2 * cM + c1 + iv.log(16) + iv.mpf(3)) / A_star
            delta_adm_int = int(mpmath.ceil(delta_adm_iv.b)) + 1
            req_ge_on(iv.mpf(delta_adm_int), delta_adm_iv, "O_N Delta_adm >= delta_adm_iv")
            M_eff_iv = (M_iv * (iv.mpf(1) + iv.mpf(2) ** -50) + iv.mpf(2 * delta_adm_int)) if multiscale_adaptive else M_iv
            if multiscale_adaptive:
                D_stage2_iv = iv.mpf(4 * tau) * M_eff_iv
                D_s1_max_iv = D_stage2_iv
                F_xi_max_iv = D_stage2_iv * iv.mpf(tau)
                lob_D1 = lob_d + fdim * iv.log(D_s1_max_iv + iv.mpf(delta - 1)) - log_sf_d
                lob_2D1 = lob_d + fdim * iv.log(2 * D_s1_max_iv + iv.mpf(delta - 1)) - log_sf_d
                ld_D_s1_iv = _ivmin(lob_D1, certify_weyl_f_budget_iv(delta, 1, F_xi_max_iv))
                ld_2D_s1_iv = _ivmin(lob_2D1, certify_weyl_f_budget_iv(delta, 1, 2 * F_xi_max_iv))
                F_c4_iv = iv.mpf(4 * tau * (delta - 1)) * M_eff_iv
            else:
                D_s1_max_iv = iv.mpf(16 * tau) * M_iv
                D_stage2_iv = D_s1_max_iv
                ld_D_s1_iv = lob_d + fdim * iv.log(D_s1_max_iv + iv.mpf(delta - 1)) - log_sf_d
                ld_2D_s1_iv = lob_d + fdim * iv.log(2 * D_s1_max_iv + iv.mpf(delta - 1)) - log_sf_d
                F_c4_iv = iv.mpf(0)
            req_ge_on(D_stage2_iv, iv.mpf(4 * tau) * (M_iv + iv.mpf(2 * delta_adm_int)), "O_N Stage-2 closure m_e>2048")

        log_nZ_pair = iv.log(4) + 2 * ld_2D_s1_iv + log_max_np_iv
        log_nZ_xi = iv.log(4) + 2 * ld_D_s1_iv
        Theta_Z = iv.mpf(m_tr_mult) * iv.sqrt(theta_sq_iv(N, log_nZ_pair, is_complex=True))
        log_Th = _check_snap_dyadic_log_iv(th_m, th_e, "Theta_rnd", "dyadic")
        req_ge_on(log_Th, iv.log(Theta_Z), "O_N C6R1 lower")
        req_ge_on(iv.log(Theta_Z) + _iv_log_q(Fraction(1025, 1024)), log_Th, "O_N C6R1 upper")
        req_ge_on(log_c_star, c_star_floor_iv, "O_N C6R2 Bonami chaos validity")

        log_ns = _check_snap_dyadic_log_iv(ns_m, ns_e, "n_s", "int")
        req_ge_on(log_ns, iv.log(8693) + 2 * log_c_star + iv.log(iv.log(16 * N) + log_nZ_pair), "O_N n_s chaos")
        M_0 = iv.log(8 * N) + log_nZ_pair + log_ns
        req_ge_on(log_ns, (2 * tau + 6) * LOG2 + iv.log(M_0), "O_N n_s M_0")

        log_2cs = _iv_lse([LOG2 + log_c_star, _iv_log_q(Fraction(3, 32))])
        i0_iv = (iv.log(16) + log_2cs + ld_D_s1_iv) / LOG2
        i0_hi = int(mpmath.ceil(i0_iv.b))
        _require(int(mpmath.ceil(i0_iv.a)) == i0_hi, "O_N i_0 interval straddles integer boundary")
        log_GK = _check_snap_dyadic_log_iv(gk_m, gk_e, "G_K", "dyadic")
        if dyadic_richardson:
            inv_tr_dyadic = Fraction(1, 1) / Fraction(1749, 512) + Fraction(1, 2) / Fraction(1237, 512)
            req_ge_on(_iv_q(Fraction(1, 2)), _iv_q(inv_tr_dyadic), "O_N dyadic-Richardson trace < 1/2")
            req_ge_on(iv.mpf("36.1"), _iv_q(Fraction(1493, 128) * Fraction(99, 32)), "O_N dyadic-Richardson real constant <= 36.1")
            req_ge_on(iv.mpf("140.5"), _iv_q(Fraction(1493, 128) * Fraction(1025, 1024) * Fraction(401, 100) * 3), "O_N dyadic-Richardson complex constant <= 140.5")
            log_GK_real = _iv_lse([iv.log(iv.mpf("36.1")) + log_ns, iv.mpf(0)])
            req_ge_on(log_GK, _iv_lse([iv.log(iv.mpf("140.5") * M_0) + 2 * tau * LOG2 + log_ns, iv.mpf(0)]), "O_N G_K dyadic-Richardson")
        else:
            log_GK_real = _iv_lse([iv.log(iv.mpf("6.2") * i0_hi) + log_ns, iv.mpf(0)])
            req_ge_on(log_GK, _iv_lse([iv.log(iv.mpf("24.2") * i0_hi * M_0) + 2 * tau * LOG2 + log_ns, iv.mpf(0)]), "O_N G_K base")

        x_xi = iv.log(iv.mpf("2.02") * 16 * N) + log_nZ_xi
        g2 = _iv_q(gamma_I) ** 2
        b1_iv = iv.log(iv.mpf(2048) * N * N / (9 * g2)) + log_GK_real
        b2_iv = iv.log((iv.mpf(128) / (2 * iv.pi)) * N * N * (1 + iv.sqrt(2 * x_xi)) ** 2) + 2 * tau * LOG2 + log_GK
        log_Txi = _check_snap_dyadic_log_iv(tx_m, tx_e, "T_xi", "dyadic")
        req_ge_on(log_Txi, _ivmax(b1_iv, b2_iv) / 2, "O_N C6R3 T_xi")

        vth_chi = iv.log(theta_sq_iv(N, log_nZ_xi, is_complex=True)) / 2 + mtr_log_iv
        w_dom = _iv_q(Fraction(256, 127))
        ups = 1 + _iv_q(Fraction(25, 16)) * g2
        a_ups = _iv_q(Fraction(3, 2)) * w_dom * ups
        norm_c = _iv_q(Fraction(4, 3) * Fraction(1016, 1000) * Fraction(3204, 100))
        kp = (g2 / ups) * _iv_q(Fraction(2, 3))
        b_num = iv.mpf(256) / (iv.pi * kp)

        _require(isinstance(log2_e2k_int, int) and log2_e2k_int >= 1, "log2_e2k_int must be int >= 1")
        _require(isinstance(log2_r_int, int) and log2_r_int >= 1, "log2_r_int must be int >= 1")
        log_e2k = iv.mpf(log2_e2k_int) * LOG2
        log_r = iv.mpf(log2_r_int) * LOG2
        log_SQ = _check_snap_dyadic_log_iv(sq_m, sq_e, "S_Q", "dyadic")
        req_ge_on(
            log_SQ,
            iv.log(norm_c) + log_Th + _iv_lse([iv.log(128) + log_GK, iv.log(a_ups) + log_a0 + log_e2k + log_r + 2 * log_Txi]),
            "O_N C6R5 S_Q",
        )
        req_ge_on(
            log_r,
            iv.log(_iv_q(Fraction(1016, 1000) * Fraction(4, 3)) * a_ups) + 2 * tau * LOG2 + 2 * iv.log(Theta_Z) + log_a0 + log_e2k,
            "O_N r starting formula",
        )
        req_ge_on(log_r, tau * LOG2 + vth_chi + log_SQ / 2 - _iv_log_q(gamma_I / 4) - log_Txi - (iv.log(iv.mpf(32)) + log_Th) / 2, "O_N C6R4 SR5")
        req_ge_on(log_r, iv.log(_iv_q(Fraction(2, 3)) / ups) + log_e2k - 2 * log_Txi, "O_N C6R6a kappa'")
        req_ge_on(log_r, log_e2k - _iv_log_q(Fraction(3, 2)), "O_N C6R6b r >= e2k / 1.5")
        req_ge_on(iv.log(2 * g2) + log_r + 2 * log_Txi, iv.log(9), "O_N C6R6c Lemma 22.13(b)")
        req_ge_on(iv.log(_iv_q(Fraction(3, 2)) * ups) + log_r + 2 * log_Txi + iv.log(32) + log_Th - log_e2k, iv.mpf(0), "O_N C6R7 Lemma 22.15(1)")

        t_kap = (iv.mpf(1) / 12) ** (iv.mpf(1) / N) / (12 * iv.sqrt(2))
        l24 = iv.log(24) / N
        req_ge_on((log_e2k - _iv_log_q(Fraction(3, 2))) / 2, -iv.log(t_kap) + l24, "O_N C6R8a Lemma 22.9 kappa threshold")
        log_B_c6r8 = _iv_lse([iv.mpf(0), iv.log(b_num * N * N) + log_r - log_e2k]) / 2
        req_ge_on(_iv_log_q(Fraction(1, 8)), iv.log(3) + N * (iv.log(12 * iv.sqrt(2)) + log_B_c6r8 - log_e2k), "O_N C6R8b Lemma 22.9 fail <= 1/8")

        cQ = log_SQ
        reg1_on_terms: List[object] = []
        if not used_fast_envelope:
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum((fact_d_iv[i + delta - g - 1] - fact_d_iv[i - 1] for i in range(1, g + 1)), iv.mpf(0))
                t_s = [lw_on_iv[(g, ev)] + ((iv.log(iv.mpf("2.01")) - lgd) if ev >= eg else iv.mpf(0)) + c_phi / 2 - _iv_q(Fraction(ev, 2) - (tg if ev >= eg else 0)) * log_M for ev in e_list]
                lse_g = _iv_lse(t_s)
                reg1_on_terms.append(lse_g)
                req_ge_on(-cQ - delta_y - iv.log(4 * g_half), lse_g, f"O_N Regime I g={g}")
        else:
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum((fact_d_iv[i + delta - g - 1] - fact_d_iv[i - 1] for i in range(1, g + 1)), iv.mpf(0))
                b_all_iv = [(a, b, False) for a, b in _dyadic_even_buckets(2, eg - 2)] + [(a, b, True) for a, b in _dyadic_even_buckets(eg, E0)]
                t_s_env: List[object] = []
                for a, b, is_tail in b_all_iv:
                    cnt_iv = ilog((b - a) // 2 + 1)
                    lbin_b = _iv_log_comb_ub(tg + b - 1, b)
                    cmu_b = c_ser_on_iv(_snap_4bit_int(2 * b)) / 2
                    ext_iv = (iv.log(iv.mpf("2.01")) - lgd + tg * log_M) if is_tail else iv.mpf(0)
                    ca_iv = a * LOG2 + a * ilog(a) / 2 - _iv_q(Fraction(a, 2)) * log_M
                    cb_iv = b * LOG2 + b * ilog(b) / 2 - _iv_q(Fraction(b, 2)) * log_M
                    t_s_env.append(cnt_iv + snap_w + tg * LOG2 + lbin_b + cmu_b + ext_iv + c_phi / 2 + _ivmax(ca_iv, cb_iv))
                lse_g = _iv_lse(t_s_env)
                reg1_on_terms.append(lse_g)
                req_ge_on(-cQ - delta_y - iv.log(4 * g_half), lse_g, f"O_N Regime I envelope g={g}")

        cD_s2 = c_ser_on_iv(D_stage2_int) if m_e <= 2048 else c_ser_on_iv_mpf(D_stage2_iv)
        req_ge_on(log_M, _iv_log_q(16 * tau / eta) + iv.log(cD_s2 + c1 + cQ + 4 + subadd_on), "O_N Linear M")
        req_ge_on(iv.log(A_star / 2) + log_M, iv.log(cD_s2 + cQ + delta_y + subadd_on), "O_N C6R10 linear dominance")
        req_ge_on(
            iv.log(A_star / 4) + log_M,
            iv.log(A_star / 2 + cM + c1 + _iv_q(Fraction(3, max(1, delta - 1))) + subadd_on),
            "O_N C6R10 Lemma 16.9 Step 1",
        )

        # Regime II (`e >= e_1 = E0 + 2`) & Regime III (`large-e`) & Combined 3-regime Lemma 16.7 sum:
        e1 = E0 + 2
        c_2e1 = c_ser_on_iv(2 * e1)
        reg2_on_terms: List[object] = []
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            lgd = sum((fact_d_iv[i + delta - g - 1] - fact_d_iv[i - 1] for i in range(1, g + 1)), iv.mpf(0))
            step_b = _iv_log_q(Fraction((tg + e1 + 1) * (tg + e1), (e1 + 2) * (e1 + 1)))
            req_ge_on(
                -LOG2,
                step_b + iv.log(4) + iv.mpf("2.5") * fdim * _iv_log_q(Fraction(e1 + 2, e1)) - _iv_q(Fraction(3, 4)) * log_M,
                f"O_N Regime II ratio <= 1/2 at g={g}",
            )
            lr2 = (
                LOG2
                + snap_w
                + iv.log(iv.mpf("2.01"))
                - lgd
                + tg * LOG2
                + _iv_log_comb_ub(tg + e1 - 1, e1)
                + e1 * LOG2
                + c_2e1 / 2
                + c_phi / 2
                - _iv_q(Fraction(3 * e1, 8) - tg) * log_M
            )
            reg2_on_terms.append(lr2)
            req_ge_on(-cQ - delta_y - iv.log(8 * g_half), lr2, f"O_N Regime II tail at g={g}")

        c_2Ds1 = c_ser_on_iv(2 * D_s1_max) if m_e <= 2048 else c_ser_on_iv_mpf(2 * D_s1_max_iv)
        log_reg3_on_pos = (
            ilog(g_half)
            + iv.log(2 * iv.mpf("2.01") * _iv_q(Fraction(1025, 1024)))
            + tau * LOG2
            + delta * iv.log(D_s1_max_iv + iv.mpf(1))
            + 2 * ld_D_s1_iv
            + ld_2D_s1_iv
            + c_2Ds1 / 2
            + c_phi / 2
            + _iv_q(Fraction(5, 2)) * iv.log(16)
            + iv.log(4)
        )
        req_ge_on(
            _iv_log_q(eta / (16 * tau * delta)) + log_M / 4,
            iv.log(log_reg3_on_pos + cQ + delta_y + iv.log(8)),
            "O_N Regime III large-e bound",
        )
        req_ge_on(
            -cQ - delta_y,
            _iv_lse([LOG2 + _iv_lse(reg1_on_terms), LOG2 + _iv_lse(reg2_on_terms), -cQ - delta_y - iv.log(8)]),
            "O_N Combined 3-regime Lemma 16.7 sum",
        )

        for L_pt in [1, 2, 4, 8]:
            req_ge_on(c_ser_on_iv(L_pt), c_ser_on_iv(2 * L_pt) / 2 + c_phi / 2 + vth_N_wc + z_s2_on_iv(L_pt), f"O_N Eq (16.2) at L={L_pt}")
        if m_e <= 2048:
            for L_big, lbl_b in ((M_int, "M"), (D_stage2_int, "D_stage2")):
                req_ge_on(c_ser_on_iv(L_big), c_ser_on_iv(2 * L_big) / 2 + c_phi / 2 + vth_N_wc + z_s2_on_iv(L_big), f"O_N Eq (16.2) at {lbl_b}")
        else:
            for L_iv_big, lbl_b in ((M_iv, "M"), (D_stage2_iv, "D_stage2")):
                z_big = iv.log(iv.mpf("12.04")) + (vth_sq_wc - vth_N_wc) + 2 * (lob_d + fdim * iv.log(L_iv_big + iv.mpf(delta - 1)) - log_sf_d) + (lob_d + fdim * iv.log(L_iv_big + iv.mpf(delta - 1))) / 2
                req_ge_on(c_ser_on_iv_mpf(L_iv_big), c_ser_on_iv_mpf(2 * L_iv_big) / 2 + c_phi / 2 + vth_N_wc + z_big, f"O_N Eq (16.2) at {lbl_b}")

        if multiscale_adaptive:
            log2_M_peak_iv = _iv_log2(iv.mpf(N)) + _ivmax(
                ld_2D_s1_iv,
                certify_weyl_f_budget_iv(delta, 1, F_c4_iv),
            ) / LOG2
        elif m_e <= 2048:
            log2_M_peak_iv = _iv_log2(iv.mpf(N)) + logmaxweyl_d_iv(2 * D_stage2_int) / LOG2
        else:
            log2_M_peak_iv = _iv_log2(iv.mpf(N)) + (lob_d + fdim * iv.log(2 * D_stage2_iv + iv.mpf(delta - 1)) - log_sf_d) / LOG2

        log2_D_s1_max_iv = _iv_log2(D_s1_max_iv)
        return {
            "N": N,
            "fdim": fdim,
            "tau": tau,
            "num_certified_inequalities": checks_on,
            "log2_r_int": log2_r_int,
            "log2_e2k_int": log2_e2k_int,
            "log2_M_peak_iv": log2_M_peak_iv,
            "log2_D_s1_max_iv": log2_D_s1_max_iv,
            "c1_ub": _iv_upper_float(c1),
            "c1_ub_dec": format_iv_ub_decimal(c1, sig_digits=50),
            "log2_SQ_ub": _iv_upper_float(cQ / LOG2),
            "log2_SQ_ub_dec": format_iv_ub_decimal(cQ / LOG2, sig_digits=50),
            "log2_M_ub": _iv_upper_float(log_M / LOG2),
            "log2_M_ub_dec": format_iv_ub_decimal(log_M / LOG2, sig_digits=50),
            "log2_D_stage1_max_ub": _iv_upper_float(log2_D_s1_max_iv),
            "log2_M_peak_ub": _iv_upper_float(log2_M_peak_iv),
            "log2_M_peak_ub_dec": format_iv_ub_decimal(log2_M_peak_iv, sig_digits=50),
            "log2_M_peak_ub_dec2": _iv_ceil_dec_str(log2_M_peak_iv, 2),
            "snapped_dyadics": {
                "a0": (a0_m, a0_e),
                "Theta_rnd": (th_m, th_e),
                "ns": (ns_m, ns_e),
                "GK": (gk_m, gk_e),
                "Txi": (tx_m, tx_e),
                "SQ": (sq_m, sq_e),
                "M": (m_m, m_e),
            },
        }
    finally:
        iv.dps = old_iv_dps
        mpmath.mp.dps = old_mp_dps


@lru_cache(maxsize=512)
def solve_and_certify_real_on_iv(
    n_ring: int,
    delta: int,
    *,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    rational_det_basis: bool = True,
    eta_override: Optional[Fraction] = None,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float | int | Fraction | Decimal] = None,
    m_tr_mult: int = 1,
    skip_inner_ranktwo: bool = False,
    _tamper_snaps_override: Optional[Tuple[Tuple[str, int, int], ...]] = None,
) -> Dict[str, Any]:
    """
    Solve and 60-digit `mpmath.iv` certify the `[Proved] (Part-3/Part-5 subroutine collimation bound)`
    Real `O_N` (`Theorem 14.1` / `Theorem A`) bootstrap for arbitrary power-of-two `n_ring >= 4`
    (or explicit `n_places_override >= 1`) and integer `delta >= 3`:
      - Supports both even `delta = 2 * k_*` (`embed-first`) and odd `delta = 2 * k_0 + 1` (`restrict-first`);
      - Supports both `rational_det_basis=True` (`c_phi = ln 4`) and general place-varying determinants
        `rational_det_basis=False` (`c_phi = 2 * vartheta_0 + 12`, `Proposition 19.7`);
      - Enforces uniform Stage-1 cutoff `D_g = D_stage2` across all `1 <= g <= delta - 1` and
        full 60-digit `mpmath.iv` certification of all `C6R0..C6R10`, `Regimes I..III`, and `Eq. (16.2)`.
    """
    s12 = _solve_and_certify_real_on_stage12_core(
        n_ring,
        delta,
        dyadic_richardson=dyadic_richardson,
        multiscale_adaptive=multiscale_adaptive,
        rational_det_basis=rational_det_basis,
        eta_override=eta_override,
        n_places_override=n_places_override,
        ln_a0_override_f=ln_a0_override_f,
        m_tr_mult=m_tr_mult,
        _tamper_snaps_override=_tamper_snaps_override,
    )
    N = int(s12["N"])
    tau = int(s12["tau"])
    log2_r_int = int(s12["log2_r_int"])
    log2_e2k_int = int(s12["log2_e2k_int"])
    old_iv_dps = iv.dps
    old_mp_dps = mpmath.mp.dps
    try:
        iv.dps = 60
        mpmath.mp.dps = 60
        eta_frac = Fraction(eta_override) if eta_override is not None else Fraction(1, 2 * max(1, N))
        _require(eta_frac > 0, f"eta_override must be positive, got {eta_frac}")
        min_on_c2 = min_real_on_c2_beta(N, delta, eta_q=eta_frac)
        if beta_input is None:
            b_in = default_real_on_c2_beta_ub(N, delta, eta_q=eta_frac)
        else:
            _require(
                isinstance(beta_input, int) and not isinstance(beta_input, bool) and beta_input >= min_on_c2,
                f"Definition C.2 Real O_N input bit-length beta_input={beta_input!r} is below minimum {min_on_c2} at (N={N}, delta={delta})",
            )
            b_in = int(beta_input)
        e2e_iv = evaluate_part5_e2e_proved_iv(
            s12["log2_M_peak_iv"],
            s12["log2_D_s1_max_iv"],
            d_weights=delta,
            tau=tau,
            N_places=N,
            beta_input=b_in,
            J_planted=J_planted,
            k_R=max(2, delta // 2),
            eta=eta_frac,
        )
        if N >= 2 and not skip_inner_ranktwo:
            rk2_on_inner = solve_and_certify_real_on_iv(
                max(4, N),
                4,
                dyadic_richardson=dyadic_richardson,
                multiscale_adaptive=multiscale_adaptive,
                rational_det_basis=True,
                eta_override=Fraction(1, 1),
                beta_input=bound_ranktwo_dyadic_approx_c2(N, log2_r_int, eta_q=Fraction(1, 1)),
                J_planted=1,
                n_places_override=N // 2,
                skip_inner_ranktwo=False,
            )
            log2_rk2_on_gates_ub = float(rk2_on_inner["log2_e2e_gates_ub"])
            log2_full_on_gates_iv = _iv_log2_sum([
                iv.mpf(e2e_iv["log2_e2e_gates_ub_dec"]),
                iv.mpf(e2e_iv["log2_total_visits_ub_dec"]) + iv.mpf(rk2_on_inner["log2_e2e_gates_ub_dec"]) + _iv_log2(iv.mpf(max(2, N.bit_length()))),
            ])
            log2_full_on_copies_iv = _iv_log2_sum([
                iv.mpf(e2e_iv["log2_e2e_copies_ub_dec"]),
                iv.mpf(e2e_iv["log2_total_visits_ub_dec"]) + iv.mpf(rk2_on_inner["log2_e2e_copies_ub_dec"]) + _iv_log2(iv.mpf(max(2, N.bit_length()))),
            ])
            log2_on_gates_complete_ub = _iv_upper_float(log2_full_on_gates_iv)
            log2_on_copies_complete_ub = _iv_upper_float(log2_full_on_copies_iv)
            log2_on_gates_complete_dec = format_iv_ub_decimal(log2_full_on_gates_iv, sig_digits=50)
            log2_on_copies_complete_dec = format_iv_ub_decimal(log2_full_on_copies_iv, sig_digits=50)
            log2_on_gates_complete_dec2 = _iv_ceil_dec_str(log2_full_on_gates_iv, 2)
            log2_on_copies_complete_dec2 = _iv_ceil_dec_str(log2_full_on_copies_iv, 2)
        else:
            log2_rk2_on_gates_ub = 0.0
            log2_on_gates_complete_ub = e2e_iv["log2_e2e_gates_ub"]
            log2_on_copies_complete_ub = e2e_iv["log2_e2e_copies_ub"]
            log2_on_gates_complete_dec = e2e_iv["log2_e2e_gates_ub_dec"]
            log2_on_copies_complete_dec = e2e_iv["log2_e2e_copies_ub_dec"]
            log2_on_gates_complete_dec2 = e2e_iv["log2_e2e_gates_ub_dec2"]
            log2_on_copies_complete_dec2 = e2e_iv["log2_e2e_copies_ub_dec2"]

        return {
            "mode": (
                f"Real O_N Stage-2 bootstrap (delta={delta}){' + dyadic Richardson' if dyadic_richardson else ''}"
                f"{' + uniform-D adaptive KKT' if multiscale_adaptive else ''}"
                f"{'' if rational_det_basis else ' [general-det c_phi]'}"
            ),
            "evidence_tag": REAL_SUBROUTINE_EVIDENCE_STATUS,
            "evidence_status": REAL_SUBROUTINE_EVIDENCE_STATUS,
            "n_ring": n_ring,
            "N": N,
            "delta": delta,
            "fdim": int(s12["fdim"]),
            "tau": tau,
            "rational_det_basis": bool(rational_det_basis),
            "dyadic_richardson": bool(dyadic_richardson),
            "multiscale_adaptive": bool(multiscale_adaptive),
            "uniform_stage1_cutoff": True,
            "num_certified_inequalities": int(s12["num_certified_inequalities"]),
            "beta_input_c2_bits": b_in,
            "log2_r_int": log2_r_int,
            "log2_e2k_int": log2_e2k_int,
            "c1_ub": s12["c1_ub"],
            "c1_ub_dec": s12["c1_ub_dec"],
            "log2_SQ_ub": s12["log2_SQ_ub"],
            "log2_SQ_ub_dec": s12["log2_SQ_ub_dec"],
            "log2_M_ub": s12["log2_M_ub"],
            "log2_M_ub_dec": s12["log2_M_ub_dec"],
            "log2_D_stage1_max_ub": s12["log2_D_stage1_max_ub"],
            "log2_M_peak_ub": s12["log2_M_peak_ub"],
            "log2_M_peak_ub_dec": s12["log2_M_peak_ub_dec"],
            "log2_M_peak_ub_dec2": s12["log2_M_peak_ub_dec2"],
            "two_log2_M_sq_ub": e2e_iv["two_log2_M_sq_ub"],
            "two_log2_M_sq_ub_dec": e2e_iv["two_log2_M_sq_ub_dec"],
            "log2_total_visits_ub": e2e_iv["log2_total_visits_ub"],
            "log2_total_visits_ub_dec": e2e_iv["log2_total_visits_ub_dec"],
            "log2_outer_only_e2e_copies_ub": e2e_iv["log2_e2e_copies_ub"],
            "log2_outer_only_e2e_copies_ub_dec": e2e_iv["log2_e2e_copies_ub_dec"],
            "log2_outer_only_e2e_copies_ub_dec2": e2e_iv["log2_e2e_copies_ub_dec2"],
            "log2_outer_only_e2e_gates_ub": e2e_iv["log2_e2e_gates_ub"],
            "log2_outer_only_e2e_gates_ub_dec": e2e_iv["log2_e2e_gates_ub_dec"],
            "log2_outer_only_e2e_gates_ub_dec2": e2e_iv["log2_e2e_gates_ub_dec2"],
            "log2_ranktwo_inner_e2e_gates_ub": log2_rk2_on_gates_ub,
            "ranktwo_dominates_outer": bool(log2_rk2_on_gates_ub > e2e_iv["log2_e2e_gates_ub"]),
            "log2_e2e_copies_ub": log2_on_copies_complete_ub,
            "log2_e2e_copies_ub_dec": log2_on_copies_complete_dec,
            "log2_e2e_copies_ub_dec2": log2_on_copies_complete_dec2,
            "log2_e2e_gates_ub": log2_on_gates_complete_ub,
            "log2_e2e_gates_ub_dec": log2_on_gates_complete_dec,
            "log2_e2e_gates_ub_dec2": log2_on_gates_complete_dec2,
            "e2e_detail": e2e_iv,
            "snapped_dyadics": dict(s12["snapped_dyadics"]),
        }
    finally:
        iv.dps = old_iv_dps
        mpmath.mp.dps = old_mp_dps


# =============================================================================
# 6. `Without-BKZ` Baselines & Parameterized `[CN11]` `BKZ-beta` Tradeoff Engine
# =============================================================================


def _ds_wishart_lmax(K_wish: int, ell: int, N: int) -> float:
    """Unconditional Davidson-Szarek (`[DS01]`) + `N`-place union bound `lambda_max^{DS}`."""
    num = (
        math.sqrt(float(K_wish))
        + math.sqrt(float(ell))
        + math.sqrt(2.0 * math.log(32.0 * float(max(1, ell - 1) * max(1, N))))
    )
    return (num * num) / float(K_wish)


def bkz_cn11_ln_delta0(beta: int) -> float:
    """
    Exact Chen-Nguyen (`[CN11]`) asymptotic root-Hermite log-factor `ln(delta_0(beta))` for `beta >= 50`:
      `delta_0(beta) = ((beta / (2 * pi * e)) * (pi * beta)^{1 / beta})^{1 / (2 * (beta - 1))}`.
    At full-rank `HKZ` (`beta = D_in`), `delta_0(D_in)^{2*(D_in - 1)} == (D_in / (2*pi*e)) * (pi*D_in)^{1/D_in}`
    matches the exact Gaussian-heuristic shortest-vector squared norm continuously.
    """
    _require(isinstance(beta, int) and not isinstance(beta, bool) and beta >= 50, f"BKZ blocksize beta must be int >= 50, got {beta!r}")
    b = float(beta)
    return (math.log(b / (2.0 * math.pi * math.e)) + math.log(math.pi * b) / b) / (2.0 * (b - 1.0))


def bkz_cn11_root_hermite_delta0(beta: int) -> float:
    return math.exp(bkz_cn11_ln_delta0(beta))


def bkz_classical_ops_per_visit_log2(beta: int, ambient_z_dim: int, ell: int) -> float:
    """
    Classical `[CN11]` + `[BDGL16]` (`2^{0.292 * beta + 16}`) lattice-sieve operations per inner
    rank-`ell` dual-form call on `Z^{ambient_z_dim}` (`50 <= beta <= ambient_z_dim`).
    Reported strictly in classical operation units (`never max()-merged into quantum gate counts`).
    """
    _require(50 <= beta <= ambient_z_dim, f"Expected 50 <= beta <= {ambient_z_dim}, got beta={beta}")
    tours_svp = max(ell, 8 * (ambient_z_dim - beta + 1))
    log2_sieve = 0.292 * float(beta) + 16.0 + math.log2(float(tours_svp))
    log2_poly_lll = math.log2(64.0) + 4.0 * math.log2(float(max(4, ambient_z_dim)))
    return _log2_sum_float([log2_sieve, log2_poly_lll])


def _c_series_on_h3(delta: int, N: int, log_l: float) -> float:
    vth_typ = 0.5 * math.log((float(max(1, N)) / (2.0 * math.pi)) * (2.0 * math.log(4.0 * float(max(1, N)))))
    log_fact_d = _log_superfactorial_float(delta)
    pi_d = _log_max_pi_col_float(delta)
    c_phi = math.log(4.0)
    tot = 0.0
    for j in range(45):
        ll = log_l + float(j) * math.log(2.0)
        ld_nu = _log_max_weyl_dim_float(delta, ll)
        ld_dnu = ld_nu + log_fact_d
        l_pi = 0.5 * (min(ld_dnu, math.exp(ll) * pi_d) if ll < 50.0 else ld_dnu)
        tot += (0.5 ** j) * (math.log(4.0) + 2.0 * ld_nu + l_pi)
    return 2.0 * vth_typ + c_phi + tot


@lru_cache(maxsize=512)
def solve_on_h1_h4_inner(
    n_ring: int,
    delta: int,
    *,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    eta_override: Optional[float] = None,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
) -> Dict[str, float]:
    """First-principles `H1-H4` Real `O_N` solver (`used for inner Approx(delta=ell) and tower accounting`)."""
    N = max(1, n_places_override if n_places_override is not None else (n_ring // 2))
    g_half = delta // 2
    tau = max(1, g_half * (delta - g_half))
    eta = float(eta_override) if eta_override is not None else (1.0 / (2.0 * float(N)))
    mtr_log = math.log(float(max(1, m_tr_mult))) if m_tr_mult > 1 else 0.0
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = math.log(4.0)
    c_chain = math.sqrt(2.0)
    e_star_extra = 2 * tau + 8
    E0 = max(20, 2 * math.ceil(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2))
    fast_env = delta > 32
    e_list = [] if fast_env else list(range(2, E0 + 1, 2))
    c1_val = _c_series_on_h3(delta, N, 0.0) + 2.0 * mtr_log
    ln_a0 = (
        max(math.log(6.0), float(ln_a0_override_f))
        if ln_a0_override_f is not None
        else math.log(max(6.0, float(N * N) * math.log(2.0 * float(max(2, N)))))
    )

    base_ge: Dict[Tuple[int, int], float] = {}
    fast_pts_h: List[int] = []
    if not fast_env:
        half_cmu = {ev: 0.5 * (_c_series_on_h3(delta, N, math.log(float(2 * ev))) + 2.0 * mtr_log) for ev in e_list}
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            d_vars = g * g
            for ev in e_list:
                mv = ev // 2
                rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                lrk = min(float(ev) * math.log(2.0), math.log(rk_rat.numerator) - math.log(rk_rat.denominator))
                lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                base_ge[(g, ev)] = float(tg) * math.log(2.0) + lbin + lrk + 0.5 * float(ev) * math.log(float(ev)) + half_cmu[ev]
    else:
        fast_pts_h = sorted({b for _, b in _dyadic_even_buckets(2, E0)} | {2, E0})
        half_cmu = {ev: 0.5 * (_c_series_on_h3(delta, N, math.log(float(2 * ev))) + 2.0 * mtr_log) for ev in fast_pts_h}

    norm_c = (4.0 / 3.0) * 8.0
    ups = 1.0 + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = 1.5 * (256.0 / 127.0) * ups
    log2_M = float(max(60, 12 * tau))
    cQ = 0.0
    for _ in range(14):
        ln_M = log2_M * math.log(2.0)
        ln_D = (log2_M + math.log2(float(4 * tau if multiscale_adaptive else 16 * tau))) * math.log(2.0)
        ld_D = _log_max_weyl_dim_float(delta, ln_D)
        ent = 2.0 * float(tau) * max(1.0, ln_D + math.log(6.0)) + math.log(4.0 * float(N))
        ln_Th = 0.5 * math.log((float(N) / (2.0 * math.pi)) * (2.0 * ent)) + mtr_log
        ln_L_fl = math.log(c_chain) + 0.5 * math.log(ent)
        ln_ns = math.log(8192.0) + math.log(2.0 * ent)
        i_0 = int(math.ceil((math.log(16.0) + ld_D) / math.log(2.0)))
        gk_lead = (1493.0 / 64.0) if dyadic_richardson else (4.0 * float(i_0))
        ln_GK = math.log(gk_lead) + ln_ns
        b1_t = math.log(64.0 * float(N) / (9.0 * (gamma_I ** 2))) + math.log(1.55 * gk_lead) + ln_ns
        b2_t = math.log((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent)) + 2.0 * ln_L_fl + ln_GK
        ln_Txi = 0.5 * max(b1_t, b2_t)
        n_ln = float(N) * math.log(2.0 * float(max(2, N)))
        floor_e2k = math.log(16.0 * n_ln)
        cst_kap = math.log(8.0 * n_ln)
        ln_e2k = floor_e2k
        ln_r = 0.0
        for _o in range(20):
            for _i in range(20):
                cQ = math.log(norm_c) + ln_Th + _logsumexp_float([
                    math.log(128.0) + ln_GK,
                    math.log(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi,
                ])
                req_r = ln_L_fl + ln_Th + 0.5 * cQ - math.log(0.25 * gamma_I) - ln_Txi - 0.5 * (math.log(8.0) + ln_Th)
                ln_r = max(ln_r, req_r)
            ln_e2k = max(floor_e2k, (cst_kap + ln_r) / 3.0)
        req_M = 0.0
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            eg = 2 * tg + e_star_extra
            lgd = sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            w_sh = math.log(c_chain) + 0.5 * math.log(2.0 * float(tg) * max(1.0, ln_D + math.log(6.0)) + math.log(4.0 * float(N))) - float(tg) * math.log(2.0)
            if not fast_env:
                for ev in e_list:
                    pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                    if pinv > 0.0:
                        ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                        req_M = max(req_M, (base_ge[(g, ev)] + w_sh + ext + 0.5 * c_phi + cQ + delta_y + math.log(4.0)) / pinv)
            else:
                for ev in fast_pts_h:
                    pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                    if pinv > 0.0:
                        ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                        lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                        bv = float(tg) * math.log(2.0) + lbin + float(ev) * math.log(2.0) + 0.5 * float(ev) * math.log(float(ev)) + half_cmu[ev]
                        req_M = max(req_M, (bv + w_sh + ext + 0.5 * c_phi + cQ + delta_y + math.log(4.0)) / pinv)
        cD = _c_series_on_h3(delta, N, ln_D) + 2.0 * mtr_log
        ln_M_lin = math.log(16.0 * float(tau) / eta) + math.log(cD + c1_val + cQ + 4.0)
        log2_M = max(req_M, ln_M_lin) / math.log(2.0)

    ln_M_fin = log2_M * math.log(2.0)
    log2_D_fin = log2_M + math.log2(float(4 * tau if multiscale_adaptive else 16 * tau))
    ln_D_fin = log2_D_fin * math.log(2.0)
    if multiscale_adaptive:
        log2_w_c3b = min(
            _log_max_weyl_dim_float(delta, ln_D_fin + math.log(2.0)),
            _weyl_f_budget_float(delta, 1, ln_D_fin + math.log(float(2 * tau))),
        ) / math.log(2.0)
        log2_w_c4 = _weyl_f_budget_float(delta, 1, ln_M_fin + math.log(float(4 * tau * max(1, delta - 1)))) / math.log(2.0)
        log2_M_peak = math.log2(float(N)) + max(log2_w_c3b, log2_w_c4)
    else:
        log2_M_peak = math.log2(float(N)) + _log_max_weyl_dim_float(delta, ln_M_fin + math.log(float(32 * tau))) / math.log(2.0)
    e2e_cb = evaluate_part5_e2e_conditioned_babai_float(
        log2_M_peak,
        log2_D_fin,
        d_weights=delta,
        tau=tau,
        N_places=N,
        beta_input=default_real_on_c2_beta_ub(N, delta),
        J_planted=1,
        k_R=max(2, delta // 2),
    )
    return {
        "log2_SQ": cQ / math.log(2.0),
        "log2_M": log2_M,
        "log2_D": log2_D_fin,
        "log2_M_peak": log2_M_peak,
        "two_log2_M_sq": 2.0 * log2_M_peak * log2_M_peak,
        "log2_total_visits": float(e2e_cb["log2_total_visits"]),
        "log2_e2e_copies": float(e2e_cb["log2_e2e_copies"]),
        "log2_e2e_gates": float(e2e_cb["log2_e2e_gates"]),
    }


@lru_cache(maxsize=128)
def _dyadic_ranktwo_tower_h1_h4_gates(
    N: int,
    *,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
) -> float:
    """Bottom-up `Lemma 23.3` `H1-H4` gate count for the dyadic `Section 23` `RankTwo_N` tower (`O_N -> ... -> Z`)."""
    if N <= 1:
        return 0.0
    levels: List[int] = []
    cur = N // 2
    for _ in range(64):
        if cur < 1:
            break
        levels.append(cur)
        if cur == 1:
            break
        cur = max(1, cur // 2)
    levels.reverse()
    tot_gates = 0.0
    for idx, n_pl in enumerate(levels):
        st = solve_on_h1_h4_inner(
            max(4, 2 * n_pl),
            4,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            eta_override=1.0,
            n_places_override=n_pl,
        )
        if idx == 0:
            tot_gates = st["log2_e2e_gates"]
        else:
            # Construction 23.4 makes 2 recursive Form calls per level (`+1.0` bit) at each outer visit:
            tot_gates = _log2_sum_float([st["log2_e2e_gates"], st["log2_total_visits"] + 1.0 + tot_gates])
    return tot_gates


@lru_cache(maxsize=512)
def solve_real_on_rankl_clean(
    n_ring: int,
    delta: int,
    *,
    ell: int = 2,
    a0_model: str = "without_bkz_ell2",
    bkz_beta: Optional[int] = None,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    eta_override: Optional[float] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
    ln_covol_per_place: Optional[float] = None,
    inner_tower_q_gates_override: Optional[float] = None,
    skip_inner_ranktwo: bool = False,
) -> Dict[str, Any]:
    """
    First-principles `H1-H4` + `Section 22` rank-`ell` (`ell >= 2`) estimator over totally real `O_N`
    (`delta >= 3`, **zero CM Hermitian lift**):
      - `"without_bkz_ell2"` (`ell = 2`): pure-quantum `Section 23` `RankTwo` tower (`zero classical BKZ`).
      - `"without_bkz_recursive_approx_ell4"` (`ell >= 3`): pure-quantum recursive `Approx(delta = ell)` over
        `O_N` + full `Section 23` `RankTwo` subfield tower (`zero classical BKZ`).
      - `"bkz_beta_form_seeding"` / `"hybrid_bkz_form_quantum_submodule"`: at `50 <= beta < N * ell`, classical
        `[CN11]` `BKZ-beta` seeds `(Form)` (`capped at the quantum Approx Form bound`) while `(Submodule)` MUST
        invoke quantum `Approx` + `RankTwo` tower; at `beta == N * ell` (`HKZ`), `"bkz_beta_form_seeding"`
        solves exact `(Form)` + `(Submodule)` via classical `[BDGL16]` HKZ (`inner_q_gates = 0.0`).
    """
    if n_places_override is None:
        _check_power_of_two_n(n_ring, min_n=4)
        N = n_ring // 2
    else:
        _require(
            isinstance(n_places_override, int) and not isinstance(n_places_override, bool) and n_places_override >= 1,
            f"Invalid n_places_override={n_places_override!r}",
        )
        N = n_places_override
    _require(isinstance(delta, int) and not isinstance(delta, bool) and delta >= 3, f"delta must be int >= 3, got {delta!r}")
    _require(isinstance(ell, int) and not isinstance(ell, bool) and ell >= 2, f"ell must be int >= 2, got {ell!r}")
    mtr_log = math.log(float(max(1, m_tr_mult))) if m_tr_mult > 1 else 0.0
    g_half = delta // 2
    tau = max(1, g_half * (delta - g_half))
    eta = _check_finite_float(eta_override, "eta_override") if eta_override is not None else (1.0 / (2.0 * float(N)))
    _require(eta > 0.0, f"eta must be > 0, got {eta}")
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = math.log(4.0)
    c_chain = math.sqrt(2.0)
    e_star_extra = 2 * tau + 8
    E0 = max(20, 2 * math.ceil(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2))
    fast_env = delta > 32
    e_list = [] if fast_env else list(range(2, E0 + 1, 2))

    D_in = N * ell
    ln_a0_rk2 = (
        max(math.log(6.0), _check_finite_float(ln_a0_override_f, "ln_a0_override_f"))
        if ln_a0_override_f is not None
        else math.log(max(6.0, float(N * N) * math.log(2.0 * float(max(2, N)))))
    )
    tower_q_gates = (
        _check_finite_float(inner_tower_q_gates_override, "inner_tower_q_gates_override")
        if inner_tower_q_gates_override is not None
        else (_dyadic_ranktwo_tower_h1_h4_gates(N, dyadic_richardson=dyadic_richardson, multiscale_adaptive=multiscale_adaptive) if (not skip_inner_ranktwo and N >= 2) else 0.0)
    )
    poly_lll_ops_log2 = math.log2(64.0) + 4.0 * math.log2(float(max(4, D_in)))
    inner_q_gates = 0.0
    inner_cls_ops_per_visit = poly_lll_ops_log2
    beta_eff: Optional[int] = None
    is_hkz = False
    delta0_val: Optional[float] = None
    ds_lmax_val: Optional[float] = None
    covol_term = (
        _check_finite_float(ln_covol_per_place, "ln_covol_per_place")
        if ln_covol_per_place is not None
        else (math.log(2.0) * (2.0 - 1.0 / float(max(1, N))) + 2.0 * mtr_log)
    )

    def _quantum_sub_ell_cost_and_a0(eta_sub: float) -> Tuple[float, float]:
        if ell == 2:
            return tower_q_gates, ln_a0_rk2
        tau_in = max(1, (ell // 2) * (ell - ell // 2))
        c1_h3 = _c_series_on_h3(ell, N, 0.0) + 2.0 * mtr_log
        ln_a0_q = math.log((10.0 / 3.0) * float(ell)) + float(ell - 1) / float(4 * tau_in) + c1_h3
        in_sub = solve_on_h1_h4_inner(
            max(4, 2 * N),
            ell,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            eta_override=eta_sub,
            n_places_override=N,
            ln_a0_override_f=ln_a0_rk2,
            m_tr_mult=m_tr_mult,
        )
        q_gates = (
            _log2_sum_float([in_sub["log2_e2e_gates"], in_sub["log2_total_visits"] + tower_q_gates])
            if tower_q_gates > 0.0
            else in_sub["log2_e2e_gates"]
        )
        return q_gates, ln_a0_q

    if a0_model == "without_bkz_ell2":
        _require(ell == 2, f"without_bkz_ell2 requires ell == 2, got ell={ell}")
        _require(bkz_beta is None, "without_bkz_ell2 does not accept bkz_beta (zero classical BKZ)")
        inner_q_gates, ln_a0 = _quantum_sub_ell_cost_and_a0(1.0)
        scaling_in_n = "quasi_polynomial"
        scaling_param = f"fixed real Weyl rank delta={delta}, n = 2^r -> infinity (pure-quantum RankTwo tower over O_N, zero BKZ)"
        inner_desc = (
            f"Pure-quantum Section-23 RankTwo tower over O_N (~2^{{{inner_q_gates:.2e}}} quantum gates/visit; "
            f"zero classical BKZ beyond polynomial LLL ~2^{{{poly_lll_ops_log2:.1f}}} classical ops/visit)"
        )
        assumptions = [
            "H1-H4 statistical bootstrap concentration over totally real O_N (typical Gaussian theta norm, Bonami-Beckner chaos root-norm, typical geometric series, conditioned Babai Part-5 collimation; zero CM lift)."
        ]
    elif a0_model == "without_bkz_recursive_approx_ell4":
        _require(ell >= 3, f"without_bkz_recursive_approx_ell4 requires ell >= 3, got ell={ell}")
        _require(bkz_beta is None, "without_bkz_recursive_approx_ell4 does not accept bkz_beta (zero classical BKZ)")
        inner_q_gates, ln_a0 = _quantum_sub_ell_cost_and_a0(1.0)
        scaling_in_n = "quasi_polynomial"
        scaling_param = f"fixed real Weyl rank delta={delta} and inner quantum rank ell={ell}, n = 2^r -> infinity (zero classical BKZ)"
        inner_desc = (
            f"Pure-quantum recursive Approx(delta={ell}, eta_in=1) over O_N + full Section-23 RankTwo subfield tower "
            f"(~2^{{{inner_q_gates:.2e}}} quantum gates/visit; zero classical BKZ beyond polynomial LLL ~2^{{{poly_lll_ops_log2:.1f}}} classical ops/visit)"
        )
        assumptions = [
            f"H1-H4 statistical bootstrap concentration over totally real O_N + pure-quantum Section-22 rank-{ell} recursive Approx(delta={ell}) + RankTwo tower (zero classical BKZ, zero CM lift)."
        ]
    elif a0_model in ("bkz_beta_form_seeding", "hybrid_bkz_form_quantum_submodule"):
        _require(D_in >= 50, f"Ambient inner Z-dimension N * ell = {D_in} must be >= 50 for [CN11] BKZ-beta")
        beta_eff = D_in if bkz_beta is None else int(bkz_beta)
        _require(
            isinstance(beta_eff, int) and not isinstance(beta_eff, bool) and 50 <= beta_eff <= D_in,
            f"bkz_beta must satisfy 50 <= bkz_beta <= N * ell ({D_in}), got {bkz_beta!r}",
        )
        is_hkz = (beta_eff == D_in)
        ln_d0 = bkz_cn11_ln_delta0(beta_eff)
        delta0_val = math.exp(ln_d0)
        ln_gs_sq = covol_term + 2.0 * float(D_in - 1) * ln_d0
        ln_s_gpv_sq = math.log(math.log(800.0 * float(D_in)) / math.pi) + ln_gs_sq
        K_wish = 8 * (ell + int(math.ceil(math.log(8.0 * float(max(2, N))))))
        ds_lmax_val = _ds_wishart_lmax(K_wish, ell, N=max(2, N))
        ln_a0_bkz = math.log(1.5 * ds_lmax_val * float(K_wish) * (float(N) / (2.0 * math.pi))) + ln_s_gpv_sq
        inner_cls_ops_per_visit = bkz_classical_ops_per_visit_log2(beta_eff, D_in, ell)
        bkz_tag = f"full-rank HKZ (beta = N*ell = {D_in})" if is_hkz else f"[CN11] BKZ-{beta_eff} on Z^{{{D_in}}}"
        scaling_in_n = "exponential"
        if is_hkz and a0_model == "bkz_beta_form_seeding":
            ln_a0 = ln_a0_bkz
            inner_q_gates = 0.0
            scaling_param = f"ambient inner Z-dimension N * ell = {D_in} in full-rank classical [BDGL16] HKZ sieve"
            inner_desc = (
                f"Classical {bkz_tag} (~2^{{{inner_cls_ops_per_visit:.2f}}} classical [BDGL16] ops/visit; not merged into quantum gates) + "
                f"unconditional Davidson-Szarek N-place Wishart form (lambda_max^DS = {ds_lmax_val:.4f}) & exact HKZ submodule enumeration"
            )
            assumptions = [
                f"H1-H4 statistical bootstrap concentration over totally real O_N + Section-22 rank-{ell} full-rank classical {bkz_tag} form & exact submodule oracle (zero CM lift)."
            ]
        else:
            q_sub_gates, ln_a0_q = _quantum_sub_ell_cost_and_a0(1.0 / (2.0 * float(N)))
            inner_q_gates = q_sub_gates
            ln_a0 = min(ln_a0_bkz, ln_a0_q)
            scaling_param = f"ring degree n (blocksize beta = {beta_eff} classical Wishart Form + quantum Approx/RankTwo Submodule)"
            sub_lbl = "RankTwo tower" if ell == 2 else f"Approx(delta={ell}) + RankTwo tower"
            inner_desc = (
                f"Classical {bkz_tag} Wishart Form (~2^{{{inner_cls_ops_per_visit:.2f}}} classical [BDGL16] ops/visit; not merged into quantum gates) "
                f"paired with quantum {sub_lbl} Submodule (~2^{{{inner_q_gates:.2e}}} quantum gates/visit)"
            )
            assumptions = [
                f"H1-H4 statistical bootstrap concentration over totally real O_N + classical {bkz_tag} Wishart Form seeding + quantum {sub_lbl} Submodule oracle (zero CM lift)."
            ]
    else:
        raise ValueError(f"Unknown a0_model={a0_model!r}")

    c1_val = _c_series_on_h3(delta, N, 0.0) + 2.0 * mtr_log
    base_ge_on: Dict[Tuple[int, int], float] = {}
    fast_pts_on: List[int] = []
    if not fast_env:
        half_cmu_on = {ev: 0.5 * (_c_series_on_h3(delta, N, math.log(float(2 * ev))) + 2.0 * mtr_log) for ev in e_list}
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            d_vars = g * g
            for ev in e_list:
                mv = ev // 2
                rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                lrk = min(float(ev) * math.log(2.0), math.log(rk_rat.numerator) - math.log(rk_rat.denominator))
                lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                base_ge_on[(g, ev)] = float(tg) * math.log(2.0) + lbin + lrk + 0.5 * float(ev) * math.log(float(ev)) + half_cmu_on[ev]
    else:
        fast_pts_on = sorted({b for _, b in _dyadic_even_buckets(2, E0)} | {2, E0})
        half_cmu_on = {ev: 0.5 * (_c_series_on_h3(delta, N, math.log(float(2 * ev))) + 2.0 * mtr_log) for ev in fast_pts_on}

    el = float(ell)
    fr = 2.0 / el
    norm_c = (4.0 / 3.0) * 8.0
    w1_trace = 128.0
    w_mult = 128.0 / 127.0
    d1_mult = float(4 * tau if multiscale_adaptive else 16 * tau)
    log2_M = float(max(60, 12 * tau))
    cQ = 0.0
    for _it in range(14):
        ln_M = log2_M * math.log(2.0)
        ln_D = ln_M + math.log(d1_mult)
        ld_D = (
            min(_log_max_weyl_dim_float(delta, ln_D), _weyl_f_budget_float(delta, 1, ln_D + math.log(float(tau))))
            if multiscale_adaptive
            else _log_max_weyl_dim_float(delta, ln_D)
        )
        ent_pair = 2.0 * float(tau) * max(1.0, ln_D + math.log(6.0)) + math.log(4.0 * float(N))
        ent_xi = 2.0 * float(tau) * max(1.0, ln_D + math.log(6.0)) + math.log(4.0 * max(1.0, el - 1.0) * float(N))
        ln_L_fl = math.log(c_chain) + 0.5 * math.log(ent_pair)
        ln_Th = 0.5 * math.log((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair)) + mtr_log
        ln_ns = math.log(8192.0) + math.log(2.0 * ent_pair)
        i_0 = int(math.ceil((math.log(16.0) + ld_D) / math.log(2.0)))
        gk_lead = (1493.0 / 64.0) if dyadic_richardson else (4.0 * float(i_0))
        ln_GK = math.log(gk_lead) + ln_ns
        b1_t = math.log(64.0 * max(1.0, el - 1.0) * float(N) / (9.0 * (gamma_I ** 2))) + math.log(1.55 * gk_lead) + ln_ns
        b2_t = math.log((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_xi)) + 2.0 * ln_L_fl + ln_GK
        ln_Txi = 0.5 * max(b1_t, b2_t)
        ups_lin = (el - 1.0) + (25.0 / 16.0) * (gamma_I ** 2)
        a_ups = (1.5 * (256.0 / 127.0) * ups_lin) if ell == 2 else (1.5 * w_mult * (((el - 1.0) + 1.25 * gamma_I) ** 2))
        n_ln = float(N) * math.log(2.0 * float(max(2, N)))
        cst_kap = math.log(8.0 * n_ln) + math.log(el / 2.0)
        floor_e2k = math.log(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o = 36 if _it == 13 else 8
        n_i = 48 if _it == 13 else 16
        for _o in range(n_o):
            ln_r = 0.0
            for _i in range(n_i):
                cQ = math.log(norm_c) + ln_Th + _logsumexp_float([
                    math.log(w1_trace) + ln_GK,
                    math.log(a_ups) + ln_a0 + ln_e2k + fr * ln_r + 2.0 * ln_Txi,
                ])
                req_r = ln_L_fl + ln_Th + 0.5 * cQ - math.log(0.25 * gamma_I) - ln_Txi - 0.5 * (math.log(8.0) + ln_Th)
                req_rk = (math.log((2.0 / 3.0) / ups_lin) + (ln_e2k / (el - 1.0)) - 2.0 * ln_Txi) / fr
                req_e = ((ln_e2k / (el - 1.0)) - math.log(1.5)) / (fr * (el - 1.0))
                ln_r = max(ln_r, req_r, req_rk, req_e)
            ln_e2k = max(floor_e2k, ((el - 1.0) * cst_kap + (2.0 * (el - 1.0) / el) * ln_r) / (el + 1.0))
        req_M = 0.0
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            eg = 2 * tg + e_star_extra
            lgd = sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            w_sh = math.log(c_chain) + 0.5 * math.log(2.0 * float(tg) * max(1.0, ln_D + math.log(6.0)) + math.log(4.0 * float(N))) - float(tg) * math.log(2.0)
            if not fast_env:
                for ev in e_list:
                    pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                    if pinv > 0.0:
                        ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                        req_M = max(req_M, (base_ge_on[(g, ev)] + w_sh + ext + 0.5 * c_phi + cQ + delta_y + math.log(4.0)) / pinv)
            else:
                for ev in fast_pts_on:
                    pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                    if pinv > 0.0:
                        ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                        lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                        bv = float(tg) * math.log(2.0) + lbin + float(ev) * math.log(2.0) + 0.5 * float(ev) * math.log(float(ev)) + half_cmu_on[ev]
                        req_M = max(req_M, (bv + w_sh + ext + 0.5 * c_phi + cQ + delta_y + math.log(4.0)) / pinv)
        cD = _c_series_on_h3(delta, N, ln_D) + 2.0 * mtr_log
        ln_M_lin = math.log(16.0 * float(tau) / eta) + math.log(cD + c1_val + cQ + 4.0)
        log2_M = max(req_M, ln_M_lin) / math.log(2.0)

    ln_M_fin = log2_M * math.log(2.0)
    log2_D1_fin = log2_M + math.log2(d1_mult)
    ln_D1_fin = log2_D1_fin * math.log(2.0)
    if multiscale_adaptive:
        log2_c3b = math.log2(float(N)) + min(
            _log_max_weyl_dim_float(delta, ln_D1_fin + math.log(2.0)),
            _weyl_f_budget_float(delta, 1, ln_D1_fin + math.log(float(2 * tau))),
        ) / math.log(2.0)
        log2_c4 = math.log2(float(N)) + _weyl_f_budget_float(delta, 1, ln_M_fin + math.log(float(4 * tau * max(1, delta - 1)))) / math.log(2.0)
        log2_M_peak = max(log2_c3b, log2_c4)
    else:
        log2_M_peak = math.log2(float(N)) + _log_max_weyl_dim_float(delta, ln_D1_fin + math.log(2.0)) / math.log(2.0)

    # `[Heuristic]` point-estimate path (`does not assert Definition C.2 certificates, defaults to C.2 envelope`):
    b_in = int(beta_input) if beta_input is not None else default_real_on_c2_beta_ub(N, delta)
    e2e_cb = evaluate_part5_e2e_conditioned_babai_float(
        log2_M_peak,
        log2_D1_fin,
        d_weights=delta,
        tau=tau,
        N_places=N,
        beta_input=b_in,
        J_planted=J_planted,
        k_R=max(2, delta // 2),
    )
    outer_gates = e2e_cb["log2_e2e_gates"]
    total_quantum_gates = _log2_sum_float([outer_gates, e2e_cb["log2_total_visits"] + inner_q_gates]) if inner_q_gates > 0.0 else outer_gates
    total_inner_cls_ops = e2e_cb["log2_total_visits"] + inner_cls_ops_per_visit

    return {
        "mode": (
            f"Real O_N (delta={delta}) H1-H4 + {a0_model} (ell={ell}"
            f"{f', beta={beta_eff}' if beta_eff is not None else ''})"
            f"{' + dyadic Richardson' if dyadic_richardson else ''}"
            f"{' + uniform-D adaptive KKT' if multiscale_adaptive else ''}"
        ),
        "evidence_tag": "[Heuristic]",
        "evidence_status": "[Heuristic] (totally real subfield O_N, zero CM lift)",
        "conditional_cm_lift": False,
        "n_ring": n_ring,
        "N": N,
        "delta": delta,
        "ell": ell,
        "a0_model": a0_model,
        "bkz_beta": beta_eff,
        "is_hkz_endpoint": bool(is_hkz),
        "root_hermite_delta0": delta0_val,
        "davidson_szarek_lmax": ds_lmax_val,
        "ln_a0": ln_a0,
        "log2_SQ": cQ / math.log(2.0),
        "log2_M": log2_M,
        "log2_D_stage1_max": log2_D1_fin,
        "log2_M_peak": log2_M_peak,
        "outer_two_log2_M_sq": e2e_cb["two_log2_M_sq"],
        "outer_only_log2_e2e_gates": outer_gates,
        "inner_quantum_gates_log2": inner_q_gates,
        "inner_classical_ops_per_visit_log2": inner_cls_ops_per_visit,
        "inner_classical_ops_log2": total_inner_cls_ops,
        "inner_quantum_below_outer": bool(inner_q_gates < outer_gates),
        "log2_total_visits": e2e_cb["log2_total_visits"],
        "log2_e2e_copies": e2e_cb["log2_e2e_copies"],
        "log2_e2e_gates": total_quantum_gates,
        "inner_subroutine_cost": inner_desc,
        "scaling_in_n": scaling_in_n,
        "scaling_parameter": scaling_param,
        "assumptions": assumptions,
        "scope_note": "Evaluated directly over the totally real subfield ring O_N (Section 23) with zero CM Hermitian lift assumption.",
    }


@lru_cache(maxsize=512)
def solve_cm_bishape_rankl_clean(
    n_ring: int,
    k_star: int,
    *,
    ell: int = 2,
    a0_model: str = "without_bkz_ell2",
    bkz_beta: Optional[int] = None,
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    eta_override: Optional[float] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
    ln_covol_per_place: Optional[float] = None,
    inner_tower_q_gates_override: Optional[float] = None,
    skip_inner_ranktwo: bool = False,
) -> Dict[str, Any]:
    """
    First-principles `H1-H4` + `Section 22` rank-`ell` (`ell >= 2`) conjugate-invariant CM bi-shape estimator
    (`[Conditional CM lift]`; includes full `RankTwo` subfield tower and quantum `Submodule` whenever
    `beta < N * ell`, plus general-field covolume `ln_covol_per_place`).
    """
    if n_places_override is None:
        _check_power_of_two_n(n_ring, min_n=4)
        N = n_ring // 2
    else:
        _require(
            isinstance(n_places_override, int) and not isinstance(n_places_override, bool) and n_places_override >= 1,
            f"Invalid n_places_override={n_places_override!r}",
        )
        N = n_places_override
    _require(isinstance(k_star, int) and not isinstance(k_star, bool) and k_star >= 2, f"Invalid k_star={k_star!r}")
    _require(isinstance(ell, int) and not isinstance(ell, bool) and ell >= 2, f"Invalid ell={ell!r}")
    mtr_log = math.log(float(max(1, m_tr_mult))) if m_tr_mult > 1 else 0.0
    k = k_star
    fdim = k * (k - 1)
    tau = 2 * ((k * k) // 4)
    g_max = k // 2
    eta = _check_finite_float(eta_override, "eta_override") if eta_override is not None else (1.0 / (2.0 * float(N)))
    _require(eta > 0.0, f"eta must be > 0, got {eta}")
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = math.log(4.0)
    c_chain = math.sqrt(2.0)
    e_star_extra = 2 * tau + 8
    E0 = max(20, 2 * math.ceil(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2))
    e_list = list(range(2, E0 + 1, 2))
    vth_typ = 0.5 * math.log((float(N) / (2.0 * math.pi)) * (2.0 * math.log(4.0 * float(max(1, N))))) + mtr_log
    log_fact_bi = 2.0 * _log_superfactorial_float(k)
    pi_k = _log_max_pi_col_float(k)

    def z_sesq_h(lw: float) -> float:
        return 2.0 * _log_max_weyl_dim_float(k, lw) + (vth_typ - mtr_log) + 0.5 * math.log(32.0)

    def z_s2_h(ll: float) -> float:
        ld_nu = 2.0 * _log_max_weyl_dim_float(k, ll)
        ld_dnu = ld_nu + log_fact_bi
        l_pi = 0.5 * (min(ld_dnu, 2.0 * math.exp(ll) * pi_k) if ll < 50.0 else ld_dnu)
        return math.log(4.0) + 2.0 * ld_nu + l_pi + z_sesq_h(ll + math.log(2.0))

    def c_ser_h(ll: float) -> float:
        return 2.0 * vth_typ + c_phi + sum((0.5 ** j) * z_s2_h(ll + float(j) * math.log(2.0)) for j in range(45))

    D_in = N * ell
    ln_a0_rk2 = (
        max(math.log(6.0), _check_finite_float(ln_a0_override_f, "ln_a0_override_f"))
        if ln_a0_override_f is not None
        else math.log(max(6.0, float(N * N) * math.log(2.0 * float(max(2, N)))))
    )
    tower_q_gates = (
        _check_finite_float(inner_tower_q_gates_override, "inner_tower_q_gates_override")
        if inner_tower_q_gates_override is not None
        else (_dyadic_ranktwo_tower_h1_h4_gates(N, dyadic_richardson=dyadic_richardson, multiscale_adaptive=multiscale_adaptive) if (not skip_inner_ranktwo and N >= 2) else 0.0)
    )
    poly_lll_ops_log2 = math.log2(64.0) + 4.0 * math.log2(float(max(4, D_in)))
    inner_q_gates = 0.0
    inner_cls_ops_per_visit = poly_lll_ops_log2
    beta_eff: Optional[int] = None
    is_hkz = False
    delta0_val: Optional[float] = None
    ds_lmax_val: Optional[float] = None
    covol_term = (
        _check_finite_float(ln_covol_per_place, "ln_covol_per_place")
        if ln_covol_per_place is not None
        else (math.log(2.0) * (2.0 - 1.0 / float(max(1, N))) + 2.0 * mtr_log)
    )

    def _cm_quantum_sub_ell_cost_and_a0(eta_sub: float) -> Tuple[float, float]:
        if ell == 2:
            return tower_q_gates, ln_a0_rk2
        tau_in = max(1, (ell // 2) * (ell - ell // 2))
        c1_h3 = _c_series_on_h3(ell, N, 0.0) + 2.0 * mtr_log
        ln_a0_q = math.log((10.0 / 3.0) * float(ell)) + float(ell - 1) / float(4 * tau_in) + c1_h3
        in_sub = solve_on_h1_h4_inner(
            max(4, 2 * N),
            ell,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            eta_override=eta_sub,
            n_places_override=N,
            ln_a0_override_f=ln_a0_rk2,
            m_tr_mult=m_tr_mult,
        )
        q_gates = (
            _log2_sum_float([in_sub["log2_e2e_gates"], in_sub["log2_total_visits"] + tower_q_gates])
            if tower_q_gates > 0.0
            else in_sub["log2_e2e_gates"]
        )
        return q_gates, ln_a0_q

    if a0_model == "without_bkz_ell2":
        _require(ell == 2, f"without_bkz_ell2 requires ell == 2, got ell={ell}")
        _require(bkz_beta is None, "without_bkz_ell2 does not accept bkz_beta (zero classical BKZ)")
        inner_q_gates, ln_a0 = _cm_quantum_sub_ell_cost_and_a0(1.0)
        scaling_in_n = "quasi_polynomial"
        scaling_param = "fixed module rank k_*, n = 2^r -> infinity (pure-quantum RankTwo tower, zero BKZ)"
        inner_desc = (
            f"Pure-quantum Section-23 RankTwo tower (~2^{{{inner_q_gates:.2e}}} quantum gates/visit; "
            f"zero classical BKZ beyond polynomial LLL ~2^{{{poly_lll_ops_log2:.1f}}} classical ops/visit)"
        )
        assumptions = [
            "H1-H4 statistical bootstrap concentration (typical Gaussian theta norm, Bonami-Beckner chaos root-norm, typical geometric series, conditioned Babai Part-5 collimation).",
            "Conditional off-diagonal CM Hermitian lift on free rational-determinant R-modules (outside the proved scope of Module 03).",
        ]
    elif a0_model == "without_bkz_recursive_approx_ell4":
        _require(ell >= 3, f"without_bkz_recursive_approx_ell4 requires ell >= 3, got ell={ell}")
        _require(bkz_beta is None, "without_bkz_recursive_approx_ell4 does not accept bkz_beta (zero classical BKZ)")
        inner_q_gates, ln_a0 = _cm_quantum_sub_ell_cost_and_a0(1.0)
        scaling_in_n = "quasi_polynomial"
        scaling_param = f"fixed module rank k_* and inner quantum rank ell={ell}, n = 2^r -> infinity (zero classical BKZ)"
        inner_desc = (
            f"Pure-quantum recursive Approx(delta={ell}, eta_in=1, f_real({ell})={ell*(ell-1)//2}) over O_N + Section-23 RankTwo subfield tower "
            f"(~2^{{{inner_q_gates:.2e}}} quantum gates/visit; zero classical BKZ beyond polynomial LLL ~2^{{{poly_lll_ops_log2:.1f}}} classical ops/visit)"
        )
        assumptions = [
            f"H1-H4 statistical bootstrap concentration + pure-quantum Section-22 rank-{ell} recursive Approx(delta={ell}) + RankTwo subfield tower (zero classical BKZ).",
            "Conditional off-diagonal CM Hermitian lift on free rational-determinant R-modules (outside the proved scope of Module 03).",
        ]
    elif a0_model in ("bkz_beta_form_seeding", "hybrid_bkz_form_quantum_submodule"):
        _require(D_in >= 50, f"Ambient inner Z-dimension N * ell = {D_in} must be >= 50 for [CN11] BKZ-beta")
        beta_eff = D_in if bkz_beta is None else int(bkz_beta)
        _require(
            isinstance(beta_eff, int) and not isinstance(beta_eff, bool) and 50 <= beta_eff <= D_in,
            f"bkz_beta must satisfy 50 <= bkz_beta <= N * ell ({D_in}), got {bkz_beta!r}",
        )
        is_hkz = (beta_eff == D_in)
        ln_d0 = bkz_cn11_ln_delta0(beta_eff)
        delta0_val = math.exp(ln_d0)
        ln_gs_sq = covol_term + 2.0 * float(D_in - 1) * ln_d0
        ln_s_gpv_sq = math.log(math.log(800.0 * float(D_in)) / math.pi) + ln_gs_sq
        K_wish = 8 * (ell + int(math.ceil(math.log(8.0 * float(max(2, N))))))
        ds_lmax_val = _ds_wishart_lmax(K_wish, ell, N=max(2, N))
        ln_a0_bkz = math.log(1.5 * ds_lmax_val * float(K_wish) * (float(N) / (2.0 * math.pi))) + ln_s_gpv_sq
        inner_cls_ops_per_visit = bkz_classical_ops_per_visit_log2(beta_eff, D_in, ell)
        bkz_tag = f"full-rank HKZ (beta = N*ell = {D_in})" if is_hkz else f"[CN11] BKZ-{beta_eff} on Z^{{{D_in}}}"
        scaling_in_n = "exponential"

        if is_hkz and a0_model == "bkz_beta_form_seeding":
            ln_a0 = ln_a0_bkz
            inner_q_gates = 0.0
            scaling_param = f"ambient inner Z-dimension N * ell = {D_in} in full-rank classical [BDGL16] HKZ sieve"
            inner_desc = (
                f"Classical {bkz_tag} (~2^{{{inner_cls_ops_per_visit:.2f}}} classical [BDGL16] ops/visit; not merged into quantum gates) + "
                f"unconditional Davidson-Szarek N-place Wishart form (lambda_max^DS = {ds_lmax_val:.4f}) & exact HKZ submodule enumeration"
            )
            assumptions = [
                f"H1-H4 statistical bootstrap concentration + Section-22 rank-{ell} full-rank classical {bkz_tag} form & exact submodule oracle.",
                "Conditional off-diagonal CM Hermitian lift on free rational-determinant R-modules (outside the proved scope of Module 03).",
            ]
        else:
            # Whenever `50 <= beta < N * ell` (or explicitly in `hybrid_bkz_form_quantum_submodule`),
            # classical `BKZ-beta` only seeds `(Form)`, while `Stage 1` `(Submodule)` MUST invoke
            # quantum `Approx` + full `RankTwo` subfield tower.
            q_sub_gates, ln_a0_q = _cm_quantum_sub_ell_cost_and_a0(1.0 / (2.0 * float(N)))
            inner_q_gates = q_sub_gates
            ln_a0 = min(ln_a0_bkz, ln_a0_q)
            scaling_param = f"ring degree n (blocksize beta = {beta_eff} classical Wishart Form + quantum Approx/RankTwo Submodule)"
            sub_lbl = "RankTwo subfield tower" if ell == 2 else f"Approx(delta={ell}) + RankTwo subfield tower"
            inner_desc = (
                f"Classical {bkz_tag} Wishart Form (~2^{{{inner_cls_ops_per_visit:.2f}}} classical [BDGL16] ops/visit; not merged into quantum gates) + "
                f"unconditional Davidson-Szarek N-place Wishart form (lambda_max^DS = {ds_lmax_val:.4f}), paired with quantum "
                f"{sub_lbl} Submodule (~2^{{{inner_q_gates:.2e}}} quantum gates/visit)"
            )
            assumptions = [
                f"H1-H4 statistical bootstrap concentration + classical {bkz_tag} Klein/GPV dual Wishart form seeding + quantum {sub_lbl} Submodule oracle.",
                "Conditional off-diagonal CM Hermitian lift on free rational-determinant R-modules (outside the proved scope of Module 03).",
            ]
    else:
        raise ValueError(f"Unknown a0_model={a0_model!r}")

    used_cauchy = k >= 6
    snap_w = math.log(1.0 + 2.0 ** -10)
    lw_ge: Dict[Tuple[int, int], float] = {}
    if not used_cauchy:
        c_mu = {cv: c_ser_h(math.log(float((2 * cv) if (cv % 2 == 0) else (2 * cv + 2)))) for cv in range(1, E0 + 1)}
        sesq_m = {cv: z_sesq_h(math.log(float((2 * cv) if (cv % 2 == 0) else (2 * cv + 2)))) + math.log(2.0) for cv in range(1, E0 + 1)}
        parts_all = {sv: _partitions_bounded(sv, g_max) for sv in range(0, E0 + 1)}
        for g in range(1, g_max + 1):
            t_bi = 2 * g * (k - g)
            valid_g: List[List[Tuple[Tuple[int, ...], int, int]]] = [[] for _ in range(E0 + 1)]
            for sv in range(0, E0 + 1):
                for al in parts_all[sv]:
                    if len(al) <= min(g, k - g):
                        dx = _weyl_dim_int(g, al) * _weyl_dim_int(k - g, al)
                        if dx > 0:
                            valid_g[sv].append((al, dx, _rk_sigma_alpha(al)))
            for ev in e_list:
                bl = []
                for s1 in range(0, ev + 1):
                    s2 = ev - s1
                    if (s1 - s2) % 2 != 0 or s1 > s2:
                        continue
                    for i1, (a1, d1, r1) in enumerate(valid_g[s1]):
                        for i2 in range(i1 if s1 == s2 else 0, len(valid_g[s2])):
                            a2, d2, r2 = valid_g[s2][i2]
                            off = (s1 != s2) or (i1 != i2)
                            dxp = (2 if off else 1) * d1 * d2
                            rkp = r1 * r2
                            cmx = max(a1[0] if a1 else 0, a2[0] if a2 else 0)
                            q1 = (a1[0] + len(a1) - 1) if a1 else 1
                            q2 = (a2[0] + len(a2) - 1) if a2 else 1
                            pq = 0.5 * float(s1) * math.log(float(q1)) + 0.5 * float(s2) * math.log(float(q2))
                            bl.append(snap_w + float(t_bi) * math.log(2.0) + math.log(float(dxp)) + math.log(float(rkp)) + pq + 0.5 * c_mu[cmx] + (sesq_m[cmx] if off else 0.0))
                lw_ge[(g, ev)] = _logsumexp_float(bl)
    else:
        half_cmu = {ev: 0.5 * c_ser_h(math.log(float(2 * ev))) for ev in e_list}
        sesq_2e = {ev: z_sesq_h(math.log(float(2 * ev))) + math.log(2.0) for ev in e_list}
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            d_vars = 2 * g * g
            for ev in e_list:
                mv = ev // 2
                rk_rat = Fraction(math.comb(d_vars + mv, mv) * (d_vars + 2 * mv), d_vars + mv)
                lrk = min(float(ev) * math.log(4.0), math.log(rk_rat.numerator) - math.log(rk_rat.denominator))
                lbin = math.lgamma(float(tg + ev)) - math.lgamma(float(tg)) - math.lgamma(float(ev + 1))
                lw_ge[(g, ev)] = snap_w + float(tg) * math.log(2.0) + lbin + lrk + 0.5 * float(ev) * math.log(float(ev)) + half_cmu[ev] + sesq_2e[ev]

    c1_val = c_ser_h(0.0)
    el = float(ell)
    fr = 2.0 / el
    norm_c = (4.0 / 3.0) * 8.0
    w1_trace = 128.0
    w_mult = 128.0 / 127.0
    # Uniform Stage-1 & Stage-2 cutoff `D_g = D_stage2`:
    d1_mult = float(2 * tau) if multiscale_adaptive else float(4 * tau)
    ds2_mult = d1_mult

    log2_M = float(max(60, 10 * tau))
    cQ = 0.0
    ln_Th = 0.0
    ln_GK = 0.0
    ln_Txi = 0.0
    ln_L_flag = 0.0
    a_ups = 0.0
    ups_lin = 0.0

    for _it in range(14):
        ln_M = log2_M * math.log(2.0)
        ln_D1 = ln_M + math.log(d1_mult)
        ln_Ds2 = ln_M + math.log(ds2_mult)
        if multiscale_adaptive:
            ld_D = 2.0 * min(
                _log_max_weyl_dim_float(k, ln_D1),
                _weyl_f_budget_float(k, 2, ln_D1 + math.log(float(tau))),
            )
        else:
            ld_D = 2.0 * _log_max_weyl_dim_float(k, ln_D1)

        ent_pair = 2.0 * float(tau) * max(1.0, ln_D1 + math.log(6.0)) + math.log(4.0 * float(N))
        ent_xi = 2.0 * float(tau) * max(1.0, ln_D1 + math.log(6.0)) + math.log(4.0 * max(1.0, el - 1.0) * float(N))
        ln_L_flag = math.log(c_chain) + 0.5 * math.log(ent_pair)
        ln_Th = 0.5 * math.log((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair)) + mtr_log

        eps_jl = 2.0 ** -5
        ent_jl = 4.0 * float(tau) * max(1.0, ln_D1 + math.log(6.0)) + math.log(4.0 * float(N))
        ln_ns = math.log(8.0 / (eps_jl ** 2)) + math.log(ent_jl)

        i_0 = int(math.ceil((math.log(16.0) + ld_D) / math.log(2.0)))
        gk_lead = (1493.0 / 64.0) if dyadic_richardson else (4.0 * float(i_0))

        ln_GK = math.log(gk_lead) + ln_ns
        ln_GK_real = math.log(1.55 * gk_lead) + ln_ns
        b1_txi = math.log(64.0 * max(1.0, el - 1.0) * float(N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = math.log((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_xi)) + 2.0 * ln_L_flag + ln_GK
        ln_Txi = 0.5 * max(b1_txi, b2_txi)

        ups_lin = (el - 1.0) + (25.0 / 16.0) * (gamma_I ** 2)
        a_ups = (1.5 * (256.0 / 127.0) * ups_lin) if ell == 2 else (1.5 * w_mult * (((el - 1.0) + 1.25 * gamma_I) ** 2))

        n_ln = float(N) * math.log(2.0 * float(max(2, N)))
        cst_kap = math.log(8.0 * n_ln) + math.log(el / 2.0)
        floor_e2k = math.log(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o = 36 if _it == 13 else 8
        n_i = 48 if _it == 13 else 16
        for _o in range(n_o):
            ln_r = 0.0
            for _i in range(n_i):
                cQ = math.log(norm_c) + ln_Th + _logsumexp_float([
                    math.log(w1_trace) + ln_GK,
                    math.log(a_ups) + ln_a0 + ln_e2k + fr * ln_r + 2.0 * ln_Txi,
                ])
                req_r = ln_L_flag + ln_Th + 0.5 * cQ - math.log(0.25 * gamma_I) - ln_Txi - 0.5 * (math.log(8.0) + ln_Th)
                req_rk = (math.log((2.0 / 3.0) / ups_lin) + (ln_e2k / (el - 1.0)) - 2.0 * ln_Txi) / fr
                req_e = ((ln_e2k / (el - 1.0)) - math.log(1.5)) / (fr * (el - 1.0))
                ln_r = max(ln_r, req_r, req_rk, req_e)
            ln_e2k = max(floor_e2k, ((el - 1.0) * cst_kap + (2.0 * (el - 1.0) / el) * ln_r) / (el + 1.0))

        req_ln_M = 0.0
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            lgd = 2.0 * sum(math.lgamma(float(i + k - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            w_sh = math.log(c_chain) + 0.5 * math.log(2.0 * float(tg) * max(1.0, ln_D1 + math.log(6.0)) + math.log(4.0 * float(N))) - float(tg) * math.log(2.0)
            for ev in e_list:
                pinv = 0.5 * float(ev) - (float(tg) if ev >= eg else 0.0)
                if pinv > 0.0:
                    ext = (math.log(2.01) - lgd) if ev >= eg else 0.0
                    req_ln_M = max(req_ln_M, (lw_ge[(g, ev)] + w_sh + ext + 0.5 * c_phi + cQ + delta_y + math.log(4.0)) / pinv)

        cDs2 = c_ser_h(ln_Ds2)
        ln_M_lin = math.log(16.0 * float(tau) / eta) + math.log(cDs2 + c1_val + cQ + 4.0)
        log2_M = max(req_ln_M, ln_M_lin) / math.log(2.0)

    # Exact closed-form Stage-1 `c_Q` cross-check (`< 1e-11` bits):
    ln_C0 = ln_L_flag + ln_Th - math.log(0.25 * gamma_I) - ln_Txi - 0.5 * (math.log(8.0) + ln_Th)
    x1_gk = math.log(norm_c) + ln_Th + math.log(w1_trace) + ln_GK
    b_dom = math.log(norm_c) + ln_Th + math.log(a_ups) + ln_a0 + 2.0 * ln_Txi
    n_ln = float(N) * math.log(2.0 * float(max(2, N)))
    floor_e2k = math.log(16.0 * n_ln)
    alpha_0 = (el - 1.0) * (math.log(8.0 * n_ln) + math.log(el / 2.0)) / (el + 1.0)
    beta_r = (2.0 * (el - 1.0) / el) / (el + 1.0)
    cq_fl = (b_dom + floor_e2k + fr * ln_C0) / (1.0 - 1.0 / el)
    for _ in range(4):
        x2_fl = b_dom + floor_e2k + fr * (ln_C0 + 0.5 * cq_fl)
        p2_fl = 1.0 / (1.0 + math.exp(min(700.0, max(-700.0, x1_gk - x2_fl))))
        cq_fl -= (cq_fl - _logsumexp_float([x1_gk, x2_fl])) / (1.0 - (1.0 / el) * p2_fl)
    if alpha_0 + beta_r * (ln_C0 + 0.5 * cq_fl) <= floor_e2k:
        cq_cf = cq_fl
    else:
        cr = beta_r + fr
        cq_cf = (b_dom + alpha_0 + cr * ln_C0) / (1.0 - 0.5 * cr)
        for _ in range(4):
            lr_cf = ln_C0 + 0.5 * cq_cf
            x2_cf = b_dom + alpha_0 + cr * lr_cf
            p2_cf = 1.0 / (1.0 + math.exp(min(700.0, max(-700.0, x1_gk - x2_cf))))
            cq_cf -= (cq_cf - _logsumexp_float([x1_gk, x2_cf])) / (1.0 - 0.5 * cr * p2_cf)
    _require(abs(cQ - cq_cf) / math.log(2.0) <= max(1e-9, 1e-12 * abs(cq_cf)), f"Closed-form cQ mismatch: {cQ} vs {cq_cf}")

    ln_M_fin = log2_M * math.log(2.0)
    log2_D1_fin = log2_M + math.log2(d1_mult)
    ln_D1_fin = log2_D1_fin * math.log(2.0)
    if multiscale_adaptive:
        log2_c3b = 1.0 + math.log2(float(N)) + 2.0 * min(
            _log_max_weyl_dim_float(k, ln_D1_fin + math.log(2.0)),
            _weyl_f_budget_float(k, 2, ln_D1_fin + math.log(float(2 * tau))),
        ) / math.log(2.0)
        log2_c4 = 1.0 + math.log2(float(N)) + 2.0 * _weyl_f_budget_float(k, 2, ln_M_fin + math.log(float(4 * tau * (k - 1)))) / math.log(2.0)
        log2_M_peak = max(log2_c3b, log2_c4)
    else:
        log2_M_peak = 1.0 + math.log2(float(N)) + 2.0 * _log_max_weyl_dim_float(k, (log2_M + math.log2(float(8 * tau))) * math.log(2.0)) / math.log(2.0)

    # `[Heuristic]` point-estimate path (`does not assert Definition C.2 certificates, defaults to C.2 envelope`):
    b_in = int(beta_input) if beta_input is not None else default_cm_c2_beta_ub(max(2, 2 * N), k)
    e2e_cb = evaluate_part5_e2e_conditioned_babai_float(
        log2_M_peak,
        log2_D1_fin,
        d_weights=k,
        tau=tau,
        N_places=N,
        beta_input=b_in,
        J_planted=J_planted,
        k_R=k,
    )
    outer_gates = e2e_cb["log2_e2e_gates"]
    # NEVER max()-merge classical operations with quantum gates!
    total_quantum_gates = _log2_sum_float([outer_gates, e2e_cb["log2_total_visits"] + inner_q_gates]) if inner_q_gates > 0.0 else outer_gates
    total_inner_cls_ops = e2e_cb["log2_total_visits"] + inner_cls_ops_per_visit

    return {
        "mode": (
            f"CM bi-shape H1-H4 + {a0_model} (ell={ell}"
            f"{f', beta={beta_eff}' if beta_eff is not None else ''})"
            f"{' + dyadic Richardson' if dyadic_richardson else ''}"
            f"{' + uniform-D adaptive KKT' if multiscale_adaptive else ''} [Conditional CM lift]"
        ),
        "evidence_tag": "[Heuristic + Conditional CM lift]",
        "evidence_status": "[Heuristic + Conditional CM lift]",
        "conditional_cm_lift": True,
        "n_ring": n_ring,
        "N": N,
        "k_star": k,
        "ell": ell,
        "a0_model": a0_model,
        "bkz_beta": beta_eff,
        "is_hkz_endpoint": bool(is_hkz),
        "root_hermite_delta0": delta0_val,
        "davidson_szarek_lmax": ds_lmax_val,
        "ln_a0": ln_a0,
        "log2_SQ": cQ / math.log(2.0),
        "log2_M": log2_M,
        "log2_D_stage1_max": log2_D1_fin,
        "log2_M_peak": log2_M_peak,
        "outer_two_log2_M_sq": e2e_cb["two_log2_M_sq"],
        "outer_only_log2_e2e_gates": outer_gates,
        "inner_quantum_gates_log2": inner_q_gates,
        "inner_classical_ops_per_visit_log2": inner_cls_ops_per_visit,
        "inner_classical_ops_log2": total_inner_cls_ops,
        "inner_quantum_below_outer": bool(inner_q_gates < outer_gates),
        "log2_total_visits": e2e_cb["log2_total_visits"],
        "log2_e2e_copies": e2e_cb["log2_e2e_copies"],
        "log2_e2e_gates": total_quantum_gates,
        "inner_subroutine_cost": inner_desc,
        "scaling_in_n": scaling_in_n,
        "scaling_parameter": scaling_param,
        "assumptions": assumptions,
        "scope_note": CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE,
    }


def default_bkz_beta_grid(ambient_z_dim: int) -> List[int]:
    """Deterministic `[CN11]` `BKZ-beta` grid spanning `50 <= beta <= ambient_z_dim` (`ending at full-rank HKZ`)."""
    _require(ambient_z_dim >= 50, f"ambient_z_dim must be >= 50, got {ambient_z_dim}")
    base_pts = [50, 80, 120, 200, 300, 500, 800, 1200, 1800, 2500]
    pts = sorted({b for b in base_pts if 50 <= b < ambient_z_dim} | {50, ambient_z_dim})
    return pts


def _default_cm_ell_max(k_star: int) -> int:
    if k_star == 2:
        return 2
    if k_star == 3:
        return 5
    if k_star <= 5:
        return 8
    if k_star <= 7:
        return 11
    if k_star <= 9:
        return 13
    return 14


def _default_real_ell_max(delta: int) -> int:
    if delta <= 4:
        return 2
    if delta <= 6:
        return 5
    if delta <= 10:
        return 8
    if delta <= 14:
        return 11
    return 13


def _select_best_cm_bkz_sol(
    n_ring: int,
    k_star: int,
    *,
    ell_candidates: Sequence[int],
    a0_model: str,
    b_req: Optional[int],
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
    ln_covol_per_place: Optional[float] = None,
    inner_tower_q_gates_override: Optional[float] = None,
) -> Dict[str, Any]:
    N = (n_ring // 2) if n_places_override is None else int(n_places_override)
    best_sol: Optional[Dict[str, Any]] = None
    for ell_c in ell_candidates:
        D_c = N * int(ell_c)
        if D_c < 50:
            continue
        b_c = D_c if b_req is None else min(int(b_req), D_c)
        if b_c < 50:
            continue
        cand = solve_cm_bishape_rankl_clean(
            n_ring,
            k_star,
            ell=int(ell_c),
            a0_model=a0_model,
            bkz_beta=b_c,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            beta_input=beta_input,
            J_planted=J_planted,
            n_places_override=n_places_override,
            ln_a0_override_f=ln_a0_override_f,
            m_tr_mult=m_tr_mult,
            ln_covol_per_place=ln_covol_per_place,
            inner_tower_q_gates_override=inner_tower_q_gates_override,
        )
        if best_sol is None or cand["log2_e2e_gates"] < best_sol["log2_e2e_gates"]:
            best_sol = cand
    _require(best_sol is not None, f"No valid BKZ-beta candidate found for N={N}, ell_candidates={list(ell_candidates)}")
    return best_sol


def _select_best_real_bkz_sol(
    n_ring: int,
    delta: int,
    *,
    ell_candidates: Sequence[int],
    a0_model: str,
    b_req: Optional[int],
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
    ln_covol_per_place: Optional[float] = None,
    inner_tower_q_gates_override: Optional[float] = None,
) -> Dict[str, Any]:
    N = (n_ring // 2) if n_places_override is None else int(n_places_override)
    best_sol: Optional[Dict[str, Any]] = None
    for ell_c in ell_candidates:
        D_c = N * int(ell_c)
        if D_c < 50:
            continue
        b_c = D_c if b_req is None else min(int(b_req), D_c)
        if b_c < 50:
            continue
        cand = solve_real_on_rankl_clean(
            n_ring,
            delta,
            ell=int(ell_c),
            a0_model=a0_model,
            bkz_beta=b_c,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            beta_input=beta_input,
            J_planted=J_planted,
            n_places_override=n_places_override,
            ln_a0_override_f=ln_a0_override_f,
            m_tr_mult=m_tr_mult,
            ln_covol_per_place=ln_covol_per_place,
            inner_tower_q_gates_override=inner_tower_q_gates_override,
        )
        if best_sol is None or cand["log2_e2e_gates"] < best_sol["log2_e2e_gates"]:
            best_sol = cand
    _require(best_sol is not None, f"No valid Real O_N BKZ-beta candidate found for N={N}, ell_candidates={list(ell_candidates)}")
    return best_sol


def evaluate_bkz_beta_tradeoff_curve(
    n_ring: int,
    k_star: int,
    *,
    ell: Optional[int] = None,
    beta_values: Optional[Sequence[int]] = None,
    a0_model: str = "bkz_beta_form_seeding",
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
    ln_covol_per_place: Optional[float] = None,
    inner_tower_q_gates_override: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate the deterministic `[CN11]` `BKZ-beta` quantum-vs-classical tradeoff curve across
    `50 <= beta <= N * ell_max` (`where beta = N * ell_max is full-rank HKZ`), optimizing
    `ell in {2, ..., ell_max}` when `ell is None`, reporting ONLY quantum gates
    in `value` / `log2_quantum_gates` and reporting classical `[BDGL16]` sieve operations in `inner_classical_ops_log2`.
    """
    _require(a0_model in ("bkz_beta_form_seeding", "hybrid_bkz_form_quantum_submodule"), f"Invalid BKZ curve a0_model={a0_model!r}")
    N = (n_ring // 2) if n_places_override is None else int(n_places_override)
    ell_max = _default_cm_ell_max(k_star) if ell is None else int(ell)
    D_max = N * ell_max
    _require(D_max >= 50, f"Ambient inner Z-dimension N * ell = {D_max} < 50")
    grid = default_bkz_beta_grid(D_max) if beta_values is None else [int(b) for b in beta_values]
    ell_cands = [ell_max] if ell is not None else sorted({2, 3, 4, 5, 6, 8, 11, 13, ell_max} & set(range(2, ell_max + 1)))
    out: List[Dict[str, Any]] = []
    for b_val in grid:
        _require(50 <= b_val <= D_max, f"BKZ blocksize beta={b_val} outside [50, {D_max}]")
        sol = _select_best_cm_bkz_sol(
            n_ring,
            k_star,
            ell_candidates=ell_cands,
            a0_model=a0_model,
            b_req=b_val,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            beta_input=beta_input,
            J_planted=J_planted,
            n_places_override=n_places_override,
            ln_a0_override_f=ln_a0_override_f,
            m_tr_mult=m_tr_mult,
            ln_covol_per_place=ln_covol_per_place,
            inner_tower_q_gates_override=inner_tower_q_gates_override,
        )
        ell_chosen = int(sol["ell"])
        D_chosen = N * ell_chosen
        b_chosen = int(sol["bkz_beta"])
        tag_b = f"HKZ (beta={b_chosen}=N*ell)" if sol["is_hkz_endpoint"] else f"BKZ-{b_chosen}"
        out.append({
            "id": f"cm_sec22_{a0_model}_ell{ell_chosen}_beta{b_chosen}_gates",
            "algorithm_id": f"cm_sec22_{a0_model}_ell{ell_chosen}_beta{b_chosen}_gates",
            "label": (
                f"[Conditional CM lift] CM bi-shape Section-22 {tag_b} form seeding (ell={ell_chosen}, Z-dim={D_chosen}) + "
                "dyadic Richardson + conditioned Babai collimation"
            ),
            "bkz_beta": b_val,
            "effective_bkz_beta": b_chosen,
            "is_hkz_endpoint": sol["is_hkz_endpoint"],
            "ell": ell_chosen,
            "ambient_z_dim": D_chosen,
            "conditional_cm_lift": True,
            "root_hermite_delta0": _est_decimals(float(sol["root_hermite_delta0"]), 6),
            "davidson_szarek_lmax": _est_decimals(float(sol["davidson_szarek_lmax"]), 4),
            "ln_a0": _est_decimals(float(sol["ln_a0"]), 4),
            "value": _est_decimals(float(sol["log2_e2e_gates"]), 2),
            "log2_quantum_gates": _est_decimals(float(sol["log2_e2e_gates"]), 2),
            "log2_quantum_copies": _est_decimals(float(sol["log2_e2e_copies"]), 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "inner_classical_ops_per_visit_log2": _est_decimals(float(sol["inner_classical_ops_per_visit_log2"]), 2),
            "inner_classical_ops_log2": _est_decimals(float(sol["inner_classical_ops_log2"]), 2),
            "inner_subroutine_cost": sol["inner_subroutine_cost"],
            "scaling_in_n": sol["scaling_in_n"],
            "scaling_parameter": sol["scaling_parameter"],
            "assumptions": sol["assumptions"],
            "scope_note": sol["scope_note"],
        })
    return out


def evaluate_real_on_bkz_beta_tradeoff_curve(
    n_ring: int,
    delta: int,
    *,
    ell: Optional[int] = None,
    beta_values: Optional[Sequence[int]] = None,
    a0_model: str = "bkz_beta_form_seeding",
    dyadic_richardson: bool = True,
    multiscale_adaptive: bool = True,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    n_places_override: Optional[int] = None,
    ln_a0_override_f: Optional[float] = None,
    m_tr_mult: int = 1,
    ln_covol_per_place: Optional[float] = None,
    inner_tower_q_gates_override: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Real-subfield `O_N` (`zero CM lift`) `[CN11]` `BKZ-beta` quantum-vs-classical tradeoff curve."""
    N = (n_ring // 2) if n_places_override is None else int(n_places_override)
    ell_max = _default_real_ell_max(delta) if ell is None else int(ell)
    D_max = N * ell_max
    _require(D_max >= 50, f"Ambient inner Z-dimension N * ell = {D_max} < 50")
    grid = default_bkz_beta_grid(D_max) if beta_values is None else [int(b) for b in beta_values]
    ell_cands = [ell_max] if ell is not None else sorted({2, 3, 4, 5, 6, 8, 11, ell_max} & set(range(2, ell_max + 1)))
    out: List[Dict[str, Any]] = []
    for b_val in grid:
        _require(50 <= b_val <= D_max, f"BKZ blocksize beta={b_val} outside [50, {D_max}]")
        sol = _select_best_real_bkz_sol(
            n_ring,
            delta,
            ell_candidates=ell_cands,
            a0_model=a0_model,
            b_req=b_val,
            dyadic_richardson=dyadic_richardson,
            multiscale_adaptive=multiscale_adaptive,
            beta_input=beta_input,
            J_planted=J_planted,
            n_places_override=n_places_override,
            ln_a0_override_f=ln_a0_override_f,
            m_tr_mult=m_tr_mult,
            ln_covol_per_place=ln_covol_per_place,
            inner_tower_q_gates_override=inner_tower_q_gates_override,
        )
        ell_chosen = int(sol["ell"])
        D_chosen = N * ell_chosen
        b_chosen = int(sol["bkz_beta"])
        tag_b = f"HKZ (beta={b_chosen}=N*ell)" if sol["is_hkz_endpoint"] else f"BKZ-{b_chosen}"
        out.append({
            "id": f"real_on_sec22_{a0_model}_delta{delta}_ell{ell_chosen}_beta{b_chosen}_gates",
            "algorithm_id": f"real_on_sec22_{a0_model}_delta{delta}_ell{ell_chosen}_beta{b_chosen}_gates",
            "label": (
                f"Real-subfield O_N (delta={delta}, zero CM lift) Section-22 {tag_b} "
                f"(ell={ell_chosen}, Z-dim={D_chosen}) + dyadic Richardson + conditioned Babai collimation"
            ),
            "bkz_beta": b_val,
            "effective_bkz_beta": b_chosen,
            "is_hkz_endpoint": sol["is_hkz_endpoint"],
            "ell": ell_chosen,
            "ambient_z_dim": D_chosen,
            "conditional_cm_lift": False,
            "root_hermite_delta0": _est_decimals(float(sol["root_hermite_delta0"]), 6),
            "davidson_szarek_lmax": _est_decimals(float(sol["davidson_szarek_lmax"]), 4),
            "ln_a0": _est_decimals(float(sol["ln_a0"]), 4),
            "value": _est_decimals(float(sol["log2_e2e_gates"]), 2),
            "log2_quantum_gates": _est_decimals(float(sol["log2_e2e_gates"]), 2),
            "log2_quantum_copies": _est_decimals(float(sol["log2_e2e_copies"]), 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "evidence_status": "[Heuristic] (totally real subfield O_N, zero CM lift)",
            "inner_classical_ops_per_visit_log2": _est_decimals(float(sol["inner_classical_ops_per_visit_log2"]), 2),
            "inner_classical_ops_log2": _est_decimals(float(sol["inner_classical_ops_log2"]), 2),
            "inner_subroutine_cost": sol["inner_subroutine_cost"],
            "scaling_in_n": sol["scaling_in_n"],
            "scaling_parameter": sol["scaling_parameter"],
            "assumptions": sol["assumptions"],
            "scope_note": sol["scope_note"],
        })
    return out


@lru_cache(maxsize=128)
def evaluate_part3_complete_tiers(
    n_ring: int,
    k_star: int,
    *,
    beta_input: Optional[int] = None,
    J_planted: int = 1,
    ell_hybrid: Optional[int] = None,
    ell_bkz: Optional[int] = None,
    bkz_beta: Optional[int] = None,
    show_beta_sweep: bool = False,
    real_delta_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Schema-v1.0-ready from-scratch evaluator returning:
      - `complete_proved`: `[]` (`withheld pending the 4 Part-2 -> Part-3 consumer transfer obligations`);
      - `withheld_pending_transfer`: certified 60-digit `mpmath.iv` totally real subfield `O_N`
        subroutine collimation bound (`[Proved]`, with exact outward `value_dec` strings) +
        conditional CM bi-shape reference (`[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]`);
      - `complete_heuristic`: genuine **Real-subfield `O_N` (`zero CM lift`)** `Without-BKZ` and
        `[CN11]` `BKZ-beta` rows alongside clearly-tagged `[Conditional CM lift]` heuristic rows.
    """
    delta_real = int(real_delta_override) if real_delta_override is not None else (2 * k_star)
    real_sub_proved = solve_and_certify_real_on_iv(
        n_ring,
        delta_real,
        dyadic_richardson=True,
        multiscale_adaptive=True,
        rational_det_basis=True,
        beta_input=beta_input,
        J_planted=J_planted,
    )
    cond_cm = solve_and_certify_cm_bishape_iv(
        n_ring,
        k_star,
        dyadic_richardson=True,
        multiscale_adaptive=True,
        beta_input=beta_input,
        J_planted=J_planted,
    )

    N = n_ring // 2
    # --- Genuine Real-subfield `O_N` (`zero CM lift`) heuristic rows ---
    real_wbkz_ell2 = solve_real_on_rankl_clean(
        n_ring,
        delta_real,
        ell=2,
        a0_model="without_bkz_ell2",
        dyadic_richardson=True,
        multiscale_adaptive=True,
        beta_input=beta_input,
        J_planted=J_planted,
    )
    real_wbkz_ell4: Optional[Dict[str, Any]] = None
    if delta_real >= 6:
        real_wbkz_ell4 = solve_real_on_rankl_clean(
            n_ring,
            delta_real,
            ell=4,
            a0_model="without_bkz_recursive_approx_ell4",
            dyadic_richardson=True,
            multiscale_adaptive=True,
            beta_input=beta_input,
            J_planted=J_planted,
        )

    ell_real_max = _default_real_ell_max(delta_real)
    D_real_max = N * ell_real_max
    if bkz_beta is not None:
        _require(
            not isinstance(bkz_beta, bool) and isinstance(bkz_beta, int) and bkz_beta >= 50,
            f"bkz_beta must be int >= 50, got {bkz_beta!r}",
        )
    real_ell_cands = sorted({2, 3, 4, 5, 6, 8, 11, ell_real_max} & set(range(2, ell_real_max + 1)))
    real_bkz = _select_best_real_bkz_sol(
        n_ring,
        delta_real,
        ell_candidates=real_ell_cands,
        a0_model="bkz_beta_form_seeding",
        b_req=int(bkz_beta) if bkz_beta is not None else None,
        dyadic_richardson=True,
        multiscale_adaptive=True,
        beta_input=beta_input,
        J_planted=J_planted,
    )

    # --- Conditional CM bi-shape heuristic rows (`[Heuristic + Conditional CM lift]`) ---
    heur_wbkz_ell2 = solve_cm_bishape_rankl_clean(
        n_ring,
        k_star,
        ell=2,
        a0_model="without_bkz_ell2",
        dyadic_richardson=True,
        multiscale_adaptive=True,
        beta_input=beta_input,
        J_planted=J_planted,
    )
    heur_wbkz_ell4: Optional[Dict[str, Any]] = None
    if k_star >= 5:
        heur_wbkz_ell4 = solve_cm_bishape_rankl_clean(
            n_ring,
            k_star,
            ell=4,
            a0_model="without_bkz_recursive_approx_ell4",
            dyadic_richardson=True,
            multiscale_adaptive=True,
            beta_input=beta_input,
            J_planted=J_planted,
        )

    if ell_hybrid is None:
        if k_star <= 3:
            ell_hyb_max = 3
        elif k_star <= 5:
            ell_hyb_max = 6
        elif k_star <= 7:
            ell_hyb_max = 9
        elif k_star <= 9:
            ell_hyb_max = 11
        else:
            ell_hyb_max = 13
    else:
        ell_hyb_max = int(ell_hybrid)

    if ell_bkz is None:
        ell_form_max = 2 if k_star == 2 else min(14, ell_hyb_max + 2)
    else:
        ell_form_max = int(ell_bkz)

    D_in_form_max = N * ell_form_max
    D_in_hyb_max = N * ell_hyb_max
    if bkz_beta is not None:
        b_req = int(bkz_beta)
        _require(
            50 <= b_req <= max(D_in_form_max, D_in_hyb_max, D_real_max),
            f"bkz_beta={bkz_beta!r} outside valid range [50, {max(D_in_form_max, D_in_hyb_max, D_real_max)}]",
        )
        hyb_cands = [ell_hyb_max] if ell_hybrid is not None else sorted({2, 3, 4, 6, 9, 11, ell_hyb_max} & set(range(2, ell_hyb_max + 1)))
        form_cands = [ell_form_max] if ell_bkz is not None else sorted({2, 3, 4, 5, 6, 8, 11, 13, ell_form_max} & set(range(2, ell_form_max + 1)))
        heur_hyb = _select_best_cm_bkz_sol(
            n_ring,
            k_star,
            ell_candidates=hyb_cands,
            a0_model="hybrid_bkz_form_quantum_submodule",
            b_req=b_req,
            dyadic_richardson=True,
            multiscale_adaptive=True,
            beta_input=beta_input,
            J_planted=J_planted,
        )
        heur_bkz = _select_best_cm_bkz_sol(
            n_ring,
            k_star,
            ell_candidates=form_cands,
            a0_model="bkz_beta_form_seeding",
            b_req=b_req,
            dyadic_richardson=True,
            multiscale_adaptive=True,
            beta_input=beta_input,
            J_planted=J_planted,
        )
    else:
        heur_hyb = solve_cm_bishape_rankl_clean(
            n_ring,
            k_star,
            ell=ell_hyb_max,
            a0_model="hybrid_bkz_form_quantum_submodule",
            bkz_beta=D_in_hyb_max,
            dyadic_richardson=True,
            multiscale_adaptive=True,
            beta_input=beta_input,
            J_planted=J_planted,
        )
        heur_bkz = solve_cm_bishape_rankl_clean(
            n_ring,
            k_star,
            ell=ell_form_max,
            a0_model="bkz_beta_form_seeding",
            bkz_beta=D_in_form_max,
            dyadic_richardson=True,
            multiscale_adaptive=True,
            beta_input=beta_input,
            J_planted=J_planted,
        )

    ell_hyb = int(heur_hyb["ell"])
    beta_hyb = int(heur_hyb["bkz_beta"])
    ell_form = int(heur_bkz["ell"])
    beta_form = int(heur_bkz["bkz_beta"])
    ell_real_chosen = int(real_bkz["ell"])
    beta_real_chosen = int(real_bkz["bkz_beta"])

    sweep_rows: List[Dict[str, Any]] = []
    real_sweep_rows: List[Dict[str, Any]] = []
    if show_beta_sweep:
        sweep_rows = evaluate_bkz_beta_tradeoff_curve(
            n_ring,
            k_star,
            ell=ell_bkz,
            a0_model="bkz_beta_form_seeding",
            beta_input=beta_input,
            J_planted=J_planted,
        )
        real_sweep_rows = evaluate_real_on_bkz_beta_tradeoff_curve(
            n_ring,
            delta_real,
            a0_model="bkz_beta_form_seeding",
            beta_input=beta_input,
            J_planted=J_planted,
        )

    real_c2_root_note = (
        f"Modeled root Definition C.2 encoding beta_input={real_sub_proved['beta_input_c2_bits']} bits "
        "(integral ideals d_i = 1, HNF entry bits <= ideal_index_bits, common-cleared rational Gram coordinates <= coord_bits, and exact reduced <eta>_{C.2})."
    )
    cm_c2_root_note = (
        f"Modeled root Definition C.2 encoding beta_input={cond_cm['beta_input_c2_bits']} bits "
        "(integral ideals d_i = 1, HNF entry bits <= ideal_index_bits, common-cleared rational Gram coordinates <= coord_bits, and exact reduced <eta>_{C.2})."
    )
    withheld_pending_transfer = [
        {
            "id": f"real_subfield_subroutine_delta{delta_real}_gates",
            "algorithm_id": f"real_subfield_subroutine_delta{delta_real}_gates",
            "label": f"Real-subfield O_N Schur bootstrap (delta={delta_real}) + dyadic Richardson + uniform-D adaptive KKT + Part-5 collimation",
            "value": float(Decimal(real_sub_proved["log2_e2e_gates_ub_dec2"])),
            "value_dec": real_sub_proved["log2_e2e_gates_ub_dec"],
            "value_dec2": real_sub_proved["log2_e2e_gates_ub_dec2"],
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Proved]",
            "evidence_status": REAL_SUBROUTINE_EVIDENCE_STATUS,
            "inner_subroutine_cost": "Included in value: recursive Section-23 RankTwo_N dyadic tower + Part-5 verified A_0/A_1 DGS",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": f"fixed real Weyl rank delta={delta_real}, n = 2^r -> infinity",
            "scope_note": f"{REAL_SUBROUTINE_EVIDENCE_STATUS}; {real_c2_root_note} Withheld from end-to-end complete_proved pending Part-2 -> Part-3 consumer transfer.",
            "transfer_obligations": list(PART2_TO_PART3_TRANSFER_OBLIGATIONS),
        },
        {
            "id": f"real_subfield_subroutine_delta{delta_real}_copies",
            "algorithm_id": f"real_subfield_subroutine_delta{delta_real}_copies",
            "label": f"Real-subfield O_N Schur bootstrap (delta={delta_real}) + dyadic Richardson + uniform-D adaptive KKT (copies)",
            "value": float(Decimal(real_sub_proved["log2_e2e_copies_ub_dec2"])),
            "value_dec": real_sub_proved["log2_e2e_copies_ub_dec"],
            "value_dec2": real_sub_proved["log2_e2e_copies_ub_dec2"],
            "unit": "log2_copies",
            "direction": "<=",
            "evidence_tag": "[Proved]",
            "evidence_status": REAL_SUBROUTINE_EVIDENCE_STATUS,
            "inner_subroutine_cost": "Included in value: total outer + inner RankTwo_N + Stage-1/Stage-2 Gaussian state copies",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": f"fixed real Weyl rank delta={delta_real}, n = 2^r -> infinity",
            "scope_note": f"{REAL_SUBROUTINE_EVIDENCE_STATUS}; {real_c2_root_note} Withheld from end-to-end complete_proved pending Part-2 -> Part-3 consumer transfer.",
            "transfer_obligations": list(PART2_TO_PART3_TRANSFER_OBLIGATIONS),
        },
        {
            "id": "conditional_cm_bishape_subroutine_gates",
            "algorithm_id": "conditional_cm_bishape_subroutine_gates",
            "label": f"Conditional conjugate-invariant CM bi-shape reference (k_*={k_star}) + dyadic Richardson + uniform-D adaptive KKT",
            "value": float(Decimal(cond_cm["log2_e2e_gates_ub_dec2"])),
            "value_dec": cond_cm["log2_e2e_gates_ub_dec"],
            "value_dec2": cond_cm["log2_e2e_gates_ub_dec2"],
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": CM_CONDITIONAL_EVIDENCE_STATUS,
            "evidence_status": CM_CONDITIONAL_EVIDENCE_STATUS,
            "inner_subroutine_cost": (
                "Included in value: Construction 23.4 RankTwo_N (delta=4) dominates outer k_*=2 step"
                if bool(cond_cm.get("ranktwo_dominates_outer"))
                else "Included in value: recursive Section-23 RankTwo_N tower + Part-5 verified A_0/A_1 DGS"
            ),
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "fixed module rank k_*, n = 2^r -> infinity",
            "scope_note": f"{CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE} {cm_c2_root_note}",
            "transfer_obligations": list(PART2_TO_PART3_TRANSFER_OBLIGATIONS),
        },
        {
            "id": "conditional_cm_bishape_subroutine_copies",
            "algorithm_id": "conditional_cm_bishape_subroutine_copies",
            "label": f"Conditional conjugate-invariant CM bi-shape reference (k_*={k_star}) + dyadic Richardson + uniform-D adaptive KKT (copies)",
            "value": float(Decimal(cond_cm["log2_e2e_copies_ub_dec2"])),
            "value_dec": cond_cm["log2_e2e_copies_ub_dec"],
            "value_dec2": cond_cm["log2_e2e_copies_ub_dec2"],
            "unit": "log2_copies",
            "direction": "<=",
            "evidence_tag": CM_CONDITIONAL_EVIDENCE_STATUS,
            "evidence_status": CM_CONDITIONAL_EVIDENCE_STATUS,
            "inner_subroutine_cost": "Included in value: total outer + Stage-1/Stage-2 DGS Gaussian state copies",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "fixed module rank k_*, n = 2^r -> infinity",
            "scope_note": f"{CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE} {cm_c2_root_note}",
            "transfer_obligations": list(PART2_TO_PART3_TRANSFER_OBLIGATIONS),
        },
    ]

    tag_real_b = f"HKZ (beta={beta_real_chosen})" if real_bkz["is_hkz_endpoint"] else f"[CN11] BKZ-{beta_real_chosen}"
    real_on_complete_heuristic: List[Dict[str, Any]] = [
        {
            "id": f"real_on_without_bkz_ell2_delta{delta_real}_gates",
            "algorithm_id": f"real_on_without_bkz_ell2_delta{delta_real}_gates",
            "label": f"Real-subfield O_N (delta={delta_real}, zero CM lift) Without-BKZ pure-quantum ell=2 RankTwo_N descent + H1-H4 + conditioned Babai",
            "value": _est_decimals(real_wbkz_ell2["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "evidence_status": real_wbkz_ell2["evidence_status"],
            "conditional_cm_lift": False,
            "inner_classical_ops_per_visit_log2": _est_decimals(real_wbkz_ell2["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _est_decimals(real_wbkz_ell2["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": real_wbkz_ell2["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": real_wbkz_ell2["scaling_parameter"],
            "assumptions": real_wbkz_ell2["assumptions"],
            "scope_note": real_wbkz_ell2["scope_note"],
        }
    ]
    if real_wbkz_ell4 is not None:
        real_on_complete_heuristic.append({
            "id": f"real_on_without_bkz_recursive_approx_ell4_delta{delta_real}_gates",
            "algorithm_id": f"real_on_without_bkz_recursive_approx_ell4_delta{delta_real}_gates",
            "label": f"Real-subfield O_N (delta={delta_real}, zero CM lift) Without-BKZ pure-quantum ell=4 recursive Approx(delta=4) + RankTwo_N + H1-H4",
            "value": _est_decimals(real_wbkz_ell4["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "evidence_status": real_wbkz_ell4["evidence_status"],
            "conditional_cm_lift": False,
            "inner_classical_ops_per_visit_log2": _est_decimals(real_wbkz_ell4["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _est_decimals(real_wbkz_ell4["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": real_wbkz_ell4["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": real_wbkz_ell4["scaling_parameter"],
            "assumptions": real_wbkz_ell4["assumptions"],
            "scope_note": real_wbkz_ell4["scope_note"],
        })
    real_on_complete_heuristic.append({
        "id": f"real_on_bkz_beta_ell{ell_real_chosen}_beta{beta_real_chosen}_delta{delta_real}_gates",
        "algorithm_id": f"real_on_bkz_beta_ell{ell_real_chosen}_beta{beta_real_chosen}_delta{delta_real}_gates",
        "label": f"Real-subfield O_N (delta={delta_real}, zero CM lift) Section-22 {tag_real_b} (ell={ell_real_chosen}) + dyadic Richardson + conditioned Babai",
        "bkz_beta": beta_real_chosen,
        "is_hkz_endpoint": real_bkz["is_hkz_endpoint"],
        "ell": ell_real_chosen,
        "value": _est_decimals(real_bkz["log2_e2e_gates"], 2),
        "unit": "log2_elementary_quantum_gates",
        "direction": "estimate",
        "evidence_tag": "[Heuristic]",
        "evidence_status": real_bkz["evidence_status"],
        "conditional_cm_lift": False,
        "inner_classical_ops_per_visit_log2": _est_decimals(real_bkz["inner_classical_ops_per_visit_log2"], 2),
        "inner_classical_ops_log2": _est_decimals(real_bkz["inner_classical_ops_log2"], 2),
        "inner_subroutine_cost": real_bkz["inner_subroutine_cost"],
        "scaling_in_n": real_bkz["scaling_in_n"],
        "scaling_parameter": real_bkz["scaling_parameter"],
        "assumptions": real_bkz["assumptions"],
        "scope_note": real_bkz["scope_note"],
    })

    conditional_cm_complete_heuristic: List[Dict[str, Any]] = [
        {
            "id": "without_bkz_ell2_gates",
            "algorithm_id": "without_bkz_ell2_gates",
            "label": "[Conditional CM lift] Without-BKZ pure-quantum ell=2 RankTwo_N descent + H1-H4 + dyadic Richardson + conditioned Babai collimation",
            "value": _est_decimals(heur_wbkz_ell2["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "inner_classical_ops_per_visit_log2": _est_decimals(heur_wbkz_ell2["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _est_decimals(heur_wbkz_ell2["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": heur_wbkz_ell2["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": heur_wbkz_ell2["scaling_parameter"],
            "assumptions": heur_wbkz_ell2["assumptions"],
            "scope_note": heur_wbkz_ell2["scope_note"],
        }
    ]

    if heur_wbkz_ell4 is not None:
        conditional_cm_complete_heuristic.append({
            "id": "without_bkz_recursive_approx_ell4_gates",
            "algorithm_id": "without_bkz_recursive_approx_ell4_gates",
            "label": "[Conditional CM lift] Without-BKZ pure-quantum ell=4 recursive Approx(delta=4) + RankTwo_N + H1-H4 + dyadic Richardson + conditioned Babai",
            "value": _est_decimals(heur_wbkz_ell4["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "inner_classical_ops_per_visit_log2": _est_decimals(heur_wbkz_ell4["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _est_decimals(heur_wbkz_ell4["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": heur_wbkz_ell4["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": heur_wbkz_ell4["scaling_parameter"],
            "assumptions": heur_wbkz_ell4["assumptions"],
            "scope_note": heur_wbkz_ell4["scope_note"],
        })

    tag_hyb_b = f"HKZ (beta={beta_hyb})" if heur_hyb["is_hkz_endpoint"] else f"[CN11] BKZ-{beta_hyb}"
    conditional_cm_complete_heuristic.append({
        "id": f"hybrid_bkz_form_quantum_submodule_ell{ell_hyb}_beta{beta_hyb}_gates",
        "algorithm_id": f"hybrid_bkz_form_quantum_submodule_ell{ell_hyb}_beta{beta_hyb}_gates",
        "label": f"[Conditional CM lift] Section-22 hybrid {tag_hyb_b} Wishart Form + quantum Approx(delta={ell_hyb}) Submodule + dyadic Richardson",
        "bkz_beta": beta_hyb,
        "is_hkz_endpoint": heur_hyb["is_hkz_endpoint"],
        "ell": ell_hyb,
        "value": _est_decimals(heur_hyb["log2_e2e_gates"], 2),
        "unit": "log2_elementary_quantum_gates",
        "direction": "estimate",
        "evidence_tag": "[Heuristic + Conditional CM lift]",
        "evidence_status": "[Heuristic + Conditional CM lift]",
        "conditional_cm_lift": True,
        "inner_classical_ops_per_visit_log2": _est_decimals(heur_hyb["inner_classical_ops_per_visit_log2"], 2),
        "inner_classical_ops_log2": _est_decimals(heur_hyb["inner_classical_ops_log2"], 2),
        "inner_subroutine_cost": heur_hyb["inner_subroutine_cost"],
        "scaling_in_n": heur_hyb["scaling_in_n"],
        "scaling_parameter": heur_hyb["scaling_parameter"],
        "assumptions": heur_hyb["assumptions"],
        "scope_note": heur_hyb["scope_note"],
    })

    tag_form_b = f"HKZ (beta={beta_form})" if heur_bkz["is_hkz_endpoint"] else f"[CN11] BKZ-{beta_form}"
    conditional_cm_complete_heuristic.append({
        "id": f"bkz_beta_form_seeding_ell{ell_form}_beta{beta_form}_gates",
        "algorithm_id": f"bkz_beta_form_seeding_ell{ell_form}_beta{beta_form}_gates",
        "label": f"[Conditional CM lift] Section-22 {tag_form_b} Wishart form seeding (ell={ell_form}) + dyadic Richardson + conditioned Babai collimation",
        "bkz_beta": beta_form,
        "is_hkz_endpoint": heur_bkz["is_hkz_endpoint"],
        "ell": ell_form,
        "value": _est_decimals(heur_bkz["log2_e2e_gates"], 2),
        "unit": "log2_elementary_quantum_gates",
        "direction": "estimate",
        "evidence_tag": "[Heuristic + Conditional CM lift]",
        "evidence_status": "[Heuristic + Conditional CM lift]",
        "conditional_cm_lift": True,
        "inner_classical_ops_per_visit_log2": _est_decimals(heur_bkz["inner_classical_ops_per_visit_log2"], 2),
        "inner_classical_ops_log2": _est_decimals(heur_bkz["inner_classical_ops_log2"], 2),
        "inner_subroutine_cost": heur_bkz["inner_subroutine_cost"],
        "scaling_in_n": heur_bkz["scaling_in_n"],
        "scaling_parameter": heur_bkz["scaling_parameter"],
        "assumptions": heur_bkz["assumptions"],
        "scope_note": heur_bkz["scope_note"],
    })

    complete_heuristic = list(real_on_complete_heuristic) + list(conditional_cm_complete_heuristic)

    return {
        "n_ring": n_ring,
        "k_star": k_star,
        "delta_real": delta_real,
        "bkz_beta": bkz_beta,
        "show_beta_sweep": bool(show_beta_sweep),
        "real_subroutine_proved_detail": real_sub_proved,
        "conditional_cm_bishape_detail": cond_cm,
        "real_without_bkz_ell2_detail": real_wbkz_ell2,
        "real_without_bkz_recursive_approx_ell4_detail": real_wbkz_ell4,
        "real_bkz_beta_detail": real_bkz,
        "real_bkz_beta_sweep": real_sweep_rows,
        "without_bkz_ell2_detail": heur_wbkz_ell2,
        "without_bkz_recursive_approx_ell4_detail": heur_wbkz_ell4,
        "hybrid_bkz_detail": heur_hyb,
        "bkz_beta_form_detail": heur_bkz,
        "bkz_beta_sweep": sweep_rows,
        "complete_proved": [],
        "withheld_pending_transfer": withheld_pending_transfer,
        "real_on_complete_heuristic": real_on_complete_heuristic,
        "conditional_cm_complete_heuristic": conditional_cm_complete_heuristic,
        "complete_heuristic": complete_heuristic,
    }


# =============================================================================
# 7. Self-Tests (`Tamper Rejection` + `Static AST Check`) & Benchmark Suite
# =============================================================================


def run_self_tests() -> Dict[str, Any]:
    """Verify static AST hygiene (`0` `ast.Assert`, `0` `ast.While`), outward rounding, Phase-B tamper checks, and uniform Stage-1 cutoffs."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__).name))
    for node in ast.walk(tree):
        _require(not isinstance(node, ast.Assert), f"Forbidden ast.Assert at line {getattr(node, 'lineno', '?')}")
        _require(not isinstance(node, ast.While), f"Forbidden ast.While at line {getattr(node, 'lineno', '?')}")

    # Exact outward `Decimal` string checks on IEEE-754 half-ULP boundary witnesses:
    _require(_iv_ceil_dec_str(iv.mpf("0.100000000000000002"), 2) == "0.11", "_iv_ceil_dec_str(0.100000000000000002) failed")
    _require(_iv_floor_dec_str(iv.mpf("0.299999999999999995"), 2) == "0.29", "_iv_floor_dec_str(0.299999999999999995) failed")
    _require(_ceil_float_decimals(0.1, 2) == 0.11, "_ceil_float_decimals(0.1, 2) failed")
    _require(_floor_float_decimals(0.3, 2) == 0.29, "_floor_float_decimals(0.3, 2) failed")

    benchmarks: List[Dict[str, Any]] = []
    specs = [
        ("Falcon-512 weak keys (k_*=2, n=512)", 512, 2, default_cm_c2_beta_ub(512, 2)),
        ("Falcon-1024 weak keys (k_*=2, n=1024)", 1024, 2, default_cm_c2_beta_ub(1024, 2)),
        ("FHE Ring-LWE (k_*=3, n=1024)", 1024, 3, default_cm_c2_beta_ub(1024, 3, coord_bits=160)),
        ("FHE Ring-LWE (k_*=3, n=32768)", 32768, 3, default_cm_c2_beta_ub(32768, 3, coord_bits=3600)),
        ("FHE Ring-LWE (k_*=3, n=65536)", 65536, 3, default_cm_c2_beta_ub(65536, 3, coord_bits=7200)),
        ("ML-KEM-512 (k_*=5, n=256)", 256, 5, default_cm_c2_beta_ub(256, 5)),
        ("ML-KEM-768 / ML-DSA-44 uncompressed t supplied m_sub=2 (k_*=7, n=256)", 256, 7, default_cm_c2_beta_ub(256, 7)),
        ("ML-KEM-1024 / ML-DSA-65 uncompressed t supplied m_sub=2 (k_*=9, n=256)", 256, 9, default_cm_c2_beta_ub(256, 9)),
        ("ML-DSA-87 uncompressed t supplied m_sub=4 (k_*=12, n=256)", 256, 12, default_cm_c2_beta_ub(256, 12)),
    ]
    for label, n_v, k_v, b_in in specs:
        base_cm = solve_and_certify_cm_bishape_iv(n_v, k_v, dyadic_richardson=False, multiscale_adaptive=False, beta_input=b_in)
        rich_only = solve_and_certify_cm_bishape_iv(n_v, k_v, dyadic_richardson=True, multiscale_adaptive=False, beta_input=b_in)
        opt_cm = solve_and_certify_cm_bishape_iv(n_v, k_v, dyadic_richardson=True, multiscale_adaptive=True, beta_input=b_in)
        tiers = evaluate_part3_complete_tiers(n_v, k_v, beta_input=b_in)
        h_base = solve_cm_bishape_rankl_clean(n_v, k_v, ell=2, a0_model="without_bkz_ell2", dyadic_richardson=False, multiscale_adaptive=False, beta_input=b_in)

        _require(len(tiers["complete_proved"]) == 0, "Consumer complete_proved must be empty pending transfer")
        _require(opt_cm["evidence_tag"] == CM_CONDITIONAL_EVIDENCE_STATUS, "CM bi-shape must carry conditional label")
        _require(tiers["real_subroutine_proved_detail"]["evidence_tag"] == REAL_SUBROUTINE_EVIDENCE_STATUS, "Real O_N must carry subroutine proved label")
        _require(opt_cm["uniform_stage1_cutoff"] and tiers["real_subroutine_proved_detail"]["uniform_stage1_cutoff"], "Expected uniform Stage-1 D_g == D_stage2")
        _require(abs(opt_cm["log2_D_gmax_ub"] - opt_cm["log2_D_stage2_ub"]) < 1e-12, "Expected uniform Stage-1 D_gmax == D_stage2")
        _require(opt_cm["log2_M_peak_ub"] < rich_only["log2_M_peak_ub"] < base_cm["log2_M_peak_ub"], f"Monotonicity failed on {label}")
        _require(opt_cm["log2_outer_only_e2e_gates_ub"] < base_cm["log2_outer_only_e2e_gates_ub"], f"Outer gate drop failed on {label}")
        _require(opt_cm["log2_e2e_gates_ub"] < base_cm["log2_e2e_gates_ub"], f"Complete gate drop failed on {label}")
        _require(tiers["without_bkz_ell2_detail"]["log2_e2e_gates"] < h_base["log2_e2e_gates"], f"Heuristic without-BKZ gate drop failed on {label}")
        _require(len(tiers["real_on_complete_heuristic"]) >= 2, "Expected zero-CM-lift Real O_N heuristic rows")
        if k_v >= 5:
            _require(tiers["without_bkz_recursive_approx_ell4_detail"] is not None, "Expected ell=4 Without-BKZ row for k_* >= 5")
            _require(
                tiers["without_bkz_recursive_approx_ell4_detail"]["log2_e2e_gates"] < tiers["without_bkz_ell2_detail"]["log2_e2e_gates"],
                f"Expected ell=4 recursive Approx to beat ell=2 Without-BKZ on {label}",
            )
            _require(
                tiers["real_without_bkz_recursive_approx_ell4_detail"]["log2_e2e_gates"] < tiers["real_without_bkz_ell2_detail"]["log2_e2e_gates"],
                f"Expected Real O_N ell=4 recursive Approx to beat ell=2 Without-BKZ on {label}",
            )

        benchmarks.append({
            "instance": label,
            "n_ring": n_v,
            "k_star": k_v,
            "real_subroutine_proved_e2e_gates_ub": float(Decimal(tiers["real_subroutine_proved_detail"]["log2_e2e_gates_ub_dec2"])),
            "real_heur_without_bkz_ell2_gates": _est_decimals(tiers["real_without_bkz_ell2_detail"]["log2_e2e_gates"], 2),
            "real_heur_without_bkz_ell4_gates": (
                _est_decimals(tiers["real_without_bkz_recursive_approx_ell4_detail"]["log2_e2e_gates"], 2)
                if tiers["real_without_bkz_recursive_approx_ell4_detail"] is not None
                else None
            ),
            "real_heur_bkz_hkz_gates": _est_decimals(tiers["real_bkz_beta_detail"]["log2_e2e_gates"], 2),
            "cond_cm_baseline_log2_M_peak_ub": float(Decimal(_iv_ceil_dec_str(iv.mpf(base_cm["log2_M_peak_ub_dec"]), 4))),
            "cond_cm_opt_log2_M_peak_ub": float(Decimal(_iv_ceil_dec_str(iv.mpf(opt_cm["log2_M_peak_ub_dec"]), 4))),
            "cond_cm_outer_only_opt_e2e_gates_ub": float(Decimal(opt_cm["log2_outer_only_e2e_gates_ub_dec2"])),
            "cond_cm_complete_opt_e2e_gates_ub": float(Decimal(opt_cm["log2_e2e_gates_ub_dec2"])),
            "ranktwo_dominates_outer_at_k": bool(opt_cm["ranktwo_dominates_outer"]),
            "heur_without_bkz_ell2_gates": _est_decimals(tiers["without_bkz_ell2_detail"]["log2_e2e_gates"], 2),
            "heur_without_bkz_ell4_gates": (
                _est_decimals(tiers["without_bkz_recursive_approx_ell4_detail"]["log2_e2e_gates"], 2)
                if tiers["without_bkz_recursive_approx_ell4_detail"] is not None
                else None
            ),
            "heur_hybrid_hkz_gates": _est_decimals(tiers["hybrid_bkz_detail"]["log2_e2e_gates"], 2),
            "heur_bkz_hkz_endpoint_gates": _est_decimals(tiers["bkz_beta_form_detail"]["log2_e2e_gates"], 2),
        })

    # Verify on `N = 131072, k_* = 3, --beta 50` that `BKZ-50` never blows up above `without_bkz_ell2`:
    fhe_131072_b50 = evaluate_part3_complete_tiers(
        131072, 3, beta_input=default_cm_c2_beta_ub(131072, 3, coord_bits=7200), bkz_beta=50
    )
    _require(
        fhe_131072_b50["bkz_beta_form_detail"]["log2_e2e_gates"] <= fhe_131072_b50["without_bkz_ell2_detail"]["log2_e2e_gates"] + 1e-6,
        f"FHE N=131072 beta=50 blew up: {fhe_131072_b50['bkz_beta_form_detail']['log2_e2e_gates']} > {fhe_131072_b50['without_bkz_ell2_detail']['log2_e2e_gates']}",
    )

    # Verify strict monotonicity of `[CN11]` `BKZ-beta` tradeoff curve on `ML-KEM-512` (`ell = 8` fixed and optimized):
    sweep_kem512 = evaluate_bkz_beta_tradeoff_curve(256, 5, ell=8)
    _require(len(sweep_kem512) >= 4 and sweep_kem512[0]["bkz_beta"] == 50 and sweep_kem512[-1]["is_hkz_endpoint"], "Invalid BKZ sweep endpoints")
    for sw_r in sweep_kem512:
        _require(sw_r["evidence_tag"] == "[Heuristic + Conditional CM lift]", f"Expected conditional CM tag on sweep row: {sw_r}")
    for idx in range(len(sweep_kem512) - 1):
        _require(
            sweep_kem512[idx]["log2_quantum_gates"] > sweep_kem512[idx + 1]["log2_quantum_gates"],
            f"Expected quantum gates strictly decreasing in beta: {sweep_kem512[idx]} vs {sweep_kem512[idx + 1]}",
        )
        _require(
            sweep_kem512[idx]["inner_classical_ops_per_visit_log2"] < sweep_kem512[idx + 1]["inner_classical_ops_per_visit_log2"],
            f"Expected classical ops strictly increasing in beta: {sweep_kem512[idx]} vs {sweep_kem512[idx + 1]}",
        )

    on_falcon_gen = solve_and_certify_real_on_iv(
        512,
        4,
        dyadic_richardson=True,
        multiscale_adaptive=True,
        rational_det_basis=False,
        beta_input=default_real_on_c2_beta_ub(256, 4, coord_bits=64, ideal_index_bits=17),
    )
    on_dsa_even14 = solve_and_certify_real_on_iv(256, 14, dyadic_richardson=True, multiscale_adaptive=True, rational_det_basis=True)
    on_dsa_odd13 = solve_and_certify_real_on_iv(256, 13, dyadic_richardson=True, multiscale_adaptive=True, rational_det_basis=True)
    _require(on_dsa_odd13["log2_e2e_gates_ub"] < on_dsa_even14["log2_e2e_gates_ub"], "Odd delta=13 must beat even delta=14 over O_N")

    # Exact half-ULP `ln_a0_override_f = math.nextafter(math.log(6.0), math.inf)` check (`must bump a_0 > 6`):
    ov_next_real = solve_and_certify_real_on_iv(
        16, 4, ln_a0_override_f=math.nextafter(math.log(6.0), math.inf), skip_inner_ranktwo=True
    )
    _require(
        _dyadic_fraction(*ov_next_real["snapped_dyadics"]["a0"]) > Fraction(6, 1),
        f"Expected a_0 > 6 for nextafter(log(6), inf), got {ov_next_real['snapped_dyadics']['a0']}",
    )

    tamper_rejected = 0
    for fn_bad in (
        lambda: _check_snap_canonical(Fraction(4095, 1) * (Fraction(2) ** 10), "bad_12bit", "dyadic"),
        lambda: _check_snap_canonical(Fraction(1025, 1), "odd_M", "even"),
        lambda: solve_and_certify_cm_bishape_iv(500, 2),
        lambda: solve_and_certify_cm_bishape_iv(256, 5, beta_input=18496),
        lambda: solve_and_certify_real_on_iv(256, 10, beta_input=1000),
        lambda: certify_weyl_f_budget_iv(3, 2, iv.mpf(0)),
        lambda: solve_cm_bishape_rankl_clean(256, 5, ell=8, a0_model="bkz_beta_form_seeding", bkz_beta=40),
        lambda: solve_cm_bishape_rankl_clean(256, 5, ell=8, a0_model="bkz_beta_form_seeding", bkz_beta=9999),
        # Phase-B tamper witness: mutating `a_0` to `1.0` (`1024 * 2^-10`) in `solve_and_certify_real_on_iv(256, 10)` MUST fail Phase B:
        lambda: solve_and_certify_real_on_iv(256, 10, _tamper_snaps_override=(("a0", 1024, -10),)),
        # Phase-B tamper witness: mutating `a_0` back to `6.0` (`1536 * 2^-8`) under `nextafter(log(6), inf)` MUST fail Phase B:
        lambda: solve_and_certify_real_on_iv(
            16, 4, ln_a0_override_f=math.nextafter(math.log(6.0), math.inf), skip_inner_ranktwo=True, _tamper_snaps_override=(("a0", 1536, -8),)
        ),
        # NaN / Inf interval rejection witnesses:
        lambda: _iv_upper_float(iv.mpf("nan")),
        lambda: _iv_lower_float(iv.mpf("nan")),
        lambda: _iv_ceil_decimals(iv.mpf("nan")),
        lambda: format_iv_ub_decimal(iv.mpf("nan")),
    ):
        caught = False
        try:
            fn_bad()
        except ValueError:
            caught = True
        _require(caught, "Expected tamper test to raise ValueError")
        tamper_rejected += 1

    return {
        "ast_zero_assert_zero_while": True,
        "tamper_tests_rejected": tamper_rejected,
        "benchmarks": benchmarks,
        "mlkem512_bkz_beta_sweep": sweep_kem512,
        "real_on_checks": {
            "falcon512_delta4_general_det_e2e_gates_ub": float(Decimal(on_falcon_gen["log2_e2e_gates_ub_dec2"])),
            "mldsa44_uncompressed_t_supplied_delta14_even_e2e_gates_ub": float(Decimal(on_dsa_even14["log2_e2e_gates_ub_dec2"])),
            "mldsa44_uncompressed_t_supplied_delta13_odd_e2e_gates_ub": float(Decimal(on_dsa_odd13["log2_e2e_gates_ub_dec2"])),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="From-scratch 60-digit mpmath.iv Part-3 bootstrap & heuristic engine")
    parser.add_argument("--json", action="store_true", help="Emit full JSON benchmark & self-test report")
    parser.add_argument("--n-ring", type=int, default=None, help="Evaluate single power-of-two ring degree n_ring")
    parser.add_argument("--k-star", type=int, default=None, help="Evaluate single ambient R-module rank k_star >= 2")
    parser.add_argument("--beta", type=int, default=None, help="Optional [CN11] BKZ blocksize 50 <= beta <= N * ell")
    parser.add_argument("--show-beta-sweep", action="store_true", help="Include full [CN11] BKZ-beta tradeoff curve")
    args = parser.parse_args(argv)

    if args.n_ring is not None and args.k_star is not None:
        out = evaluate_part3_complete_tiers(
            args.n_ring,
            args.k_star,
            bkz_beta=args.beta,
            show_beta_sweep=args.show_beta_sweep,
        )
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
        return 0

    t0 = time.perf_counter()
    report = run_self_tests()
    elapsed = time.perf_counter() - t0
    report["elapsed_seconds"] = _est_decimals(elapsed, 3)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(f"part3_bootstrap_iv self-tests PASSED in {elapsed:.2f}s (0 ast.Assert, 0 ast.While, {report['tamper_tests_rejected']} tamper tests rejected):")
        for row in report["benchmarks"]:
            print(
                f"  {row['instance']}: RealSub<={row['real_subroutine_proved_e2e_gates_ub']:.2e} | "
                f"CondCM<={row['cond_cm_complete_opt_e2e_gates_ub']:.2e} (outer {row['cond_cm_outer_only_opt_e2e_gates_ub']:.2e}) | "
                f"NoBKZ-ell2={row['heur_without_bkz_ell2_gates']:.2e}"
                + (f", NoBKZ-ell4={row['heur_without_bkz_ell4_gates']:.2e}" if row["heur_without_bkz_ell4_gates"] is not None else "")
                + f", HKZ={row['heur_bkz_hkz_endpoint_gates']:.2e}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
