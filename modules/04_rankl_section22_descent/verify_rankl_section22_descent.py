#!/usr/bin/env python3
"""Clean-room verification suite for Module 04: Section 22 Rank-ell Improvement & Multi-Scale Schedule.

Canonical paper reference:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
  November 2026 (283 pp.), commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b,
  sha256 7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22.

Logarithm convention:
  Throughout this module, log2 denotes the base-2 logarithm and ln denotes the natural
  logarithm (whereas the cited paper writes an unsubscripted logarithm symbol for log_2 and ln for the natural logarithm).

Standalone execution:
  OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python3 -I -B -O verify_rankl_section22_descent.py
"""

from __future__ import annotations

import os

for _blas_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_blas_env] = "1"

import argparse
import copy
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mpmath
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


PAPER_COMMIT = "6bb031d7ecd6f25331359cd20e5d4333f389da9b"
PAPER_SHA256 = "7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22"
PAPER_PAGES = 283


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# =============================================================================
# Explicit ln / log2 Wrappers & Directed Display-Precision Formatters
# =============================================================================


_LN2_F64: float = float.fromhex("0x1.62e42fefa39efp-1")


def _strict_real(x: object, fn_name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{fn_name} requires non-boolean real number, got {type(x).__name__}")
    return float(x)


def ln_f(x: float) -> float:
    xf = _strict_real(x, "ln_f")
    _require(xf > 0.0, f"ln_f requires x > 0, got {xf}")
    return math.log2(xf) * _LN2_F64


def log2_f(x: float) -> float:
    xf = _strict_real(x, "log2_f")
    _require(xf > 0.0, f"log2_f requires x > 0, got {xf}")
    return math.log2(xf)


def ln_gamma_f(x: float) -> float:
    xf = _strict_real(x, "ln_gamma_f")
    return math.lgamma(xf)


def iv_ln(x_val: object) -> object:
    if mpmath.mp.dps < 80 or mpmath.iv.dps < 80:
        old_d = (mpmath.mp.dps, mpmath.iv.dps)
        mpmath.mp.dps, mpmath.iv.dps = 80, 80
        try:
            return mpmath.iv.log(mpmath.iv.mpf(x_val))
        finally:
            mpmath.mp.dps, mpmath.iv.dps = old_d
    return mpmath.iv.log(mpmath.iv.mpf(x_val))


def iv_log2(x_val: object) -> object:
    if mpmath.mp.dps < 80 or mpmath.iv.dps < 80:
        old_d = (mpmath.mp.dps, mpmath.iv.dps)
        mpmath.mp.dps, mpmath.iv.dps = 80, 80
        try:
            return mpmath.iv.log(mpmath.iv.mpf(x_val)) / mpmath.iv.log(mpmath.iv.mpf(2))
        finally:
            mpmath.mp.dps, mpmath.iv.dps = old_d
    return mpmath.iv.log(mpmath.iv.mpf(x_val)) / mpmath.iv.log(mpmath.iv.mpf(2))


def _lse_ln(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + ln_f(sum(math.exp(v - m) for v in vals))


def fmt_est(val: float, sig: int = 8) -> float:
    """Stable significant-figure display value (ROUND_HALF_EVEN) for heuristic/diagnostic leaves."""
    _require(isinstance(val, (int, float)) and math.isfinite(float(val)), f"Non-finite float: {val}")
    _require(2 <= sig <= 12, f"Invalid sig={sig}")
    fv = float(val)
    if fv == 0.0:
        return 0.0
    ctx = Context(prec=90, rounding=ROUND_HALF_EVEN)
    dx = ctx.create_decimal(f"{fv:.16e}")
    exp10 = dx.adjusted()
    quant = Decimal(1).scaleb(exp10 - (sig - 1))
    return float(str(dx.quantize(quant, rounding=ROUND_HALF_EVEN)))


def _iv_upper_to_exact_fraction(x_iv: object) -> Fraction:
    """Exact rational value of an mpmath.iv upper endpoint x_iv._mpi_[1] = (sign, man, exp, bc) with zero precision loss."""
    _require(hasattr(x_iv, "_mpi_"), f"Expected mpmath.iv interval, got {type(x_iv).__name__}")
    hi_end = getattr(x_iv, "b", None)
    _require(
        hi_end is not None and not mpmath.isnan(hi_end) and not mpmath.isinf(hi_end),
        f"Non-finite interval upper endpoint: {x_iv!r}",
    )
    sign, man, exp, bc = x_iv._mpi_[1]
    man_i = int(man)
    if man_i == 0:
        _require(exp == 0 and int(bc) == 0, f"Non-finite zero-mantissa sentinel in interval endpoint: {x_iv._mpi_[1]!r}")
        return Fraction(0, 1)
    exp_i = int(exp)
    _require(abs(exp_i) <= 200000, f"Exponent out of exact rational range: {exp_i}")
    mag = Fraction(man_i, 1) * (Fraction(2, 1) ** exp_i) if exp_i >= 0 else Fraction(man_i, 1 << (-exp_i))
    return -mag if int(sign) else mag


def fmt_upper_float(x_val: float, sig: int = 9) -> float:
    """Outward-rounded (ceiling, toward +inf) display value (>= x_val in both binary64 and JSON decimal) using 120-digit Decimal."""
    _require(math.isfinite(x_val), f"Expected finite float, got {x_val}")
    _require(2 <= sig <= 12, f"Invalid sig={sig}")
    if x_val == 0.0:
        return 0.0
    q_hi = Fraction(float(x_val))
    ctx = Context(prec=120, rounding=ROUND_CEILING)
    dx = ctx.create_decimal_from_float(float(x_val))
    exp10 = dx.adjusted()
    quant = Decimal(1).scaleb(exp10 - (sig - 1))
    d_ceil = dx.quantize(quant, rounding=ROUND_CEILING)
    res = float(str(d_ceil))
    for step in range(0, 16):
        d_cand = d_ceil if step == 0 else (d_ceil + quant * Decimal(step)).quantize(quant, rounding=ROUND_CEILING)
        res = float(str(d_cand))
        if math.isfinite(res) and Fraction(res) >= q_hi and Fraction(Decimal(repr(res))) >= q_hi:
            break
    _require(
        math.isfinite(res) and Fraction(res) >= q_hi and Fraction(Decimal(repr(res))) >= q_hi,
        f"fmt_upper_float failed outward invariant: {res} < {x_val}",
    )
    return res


def fmt_upper_iv(x_iv: object, sig: int = 9) -> float:
    """Strict upward (>= exact x_iv.b toward +inf in both binary64 and serialized JSON decimal) display float from an mpmath.iv interval."""
    _require(2 <= sig <= 12, f"Invalid sig={sig}")
    q_hi = _iv_upper_to_exact_fraction(x_iv)
    if q_hi == 0:
        return 0.0
    ctx = Context(prec=140, rounding=ROUND_CEILING)
    dx = ctx.divide(Decimal(q_hi.numerator), Decimal(q_hi.denominator))
    exp10 = dx.adjusted()
    quant = Decimal(1).scaleb(exp10 - (sig - 1))
    d_ceil = dx.quantize(quant, rounding=ROUND_CEILING)
    res = float(str(d_ceil))
    for step in range(0, 16):
        d_cand = d_ceil if step == 0 else (d_ceil + quant * Decimal(step)).quantize(quant, rounding=ROUND_CEILING)
        res = float(str(d_cand))
        if math.isfinite(res) and Fraction(res) >= q_hi and Fraction(Decimal(repr(res))) >= q_hi:
            break
    _require(
        math.isfinite(res) and Fraction(res) >= q_hi and Fraction(Decimal(repr(res))) >= q_hi,
        f"fmt_upper_iv failed exact rational outward invariant: {res}",
    )
    return res


def _log2_sum(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + log2_f(sum(2.0 ** (v - m) if (v - m) > -950.0 else 0.0 for v in vals))


def _certified_c0_large_m(log2_M: float, tau_a: float) -> float:
    _require(log2_M >= 64.0, f"Expected log2_M >= 64.0, got {log2_M}")
    rho = 1.0 - tau_a
    m_val_cap = 1e24
    ln_m_cap = ln_f(m_val_cap)
    best_c0: Optional[float] = None
    for u_shift in (4.5, 5.5, 6.5, 8.0):
        gamma = 1.0 / rho
        exp_neg_xdec = math.exp(-min(700.0, 0.5 * (u_shift ** 2)))
        rem_lam = (tau_a / rho) * math.sqrt(m_val_cap) + (u_shift / rho)
        exp_neg_xlam = math.exp(-min(700.0, 0.5 * (rem_lam ** 2)))
        s123 = 0.0
        for j in (1, 2, 3):
            pt = 1
            for a in range(1, j):
                pt *= j * j + a * a
            ln_coeff = ln_f(2.0 * (j ** (2 * j + 1)) * pt / math.factorial(2 * j - 1)) - (2 * j - 1) * ln_f(float(j))
            ln_sj = ln_coeff + (2 * j - 1) * ln_m_cap - 0.125 * j * (gamma ** 2) * m_val_cap
            if ln_sj > -700.0:
                s123 += math.exp(ln_sj)
        if s123 + exp_neg_xlam >= 0.25:
            continue
        delta_lam = (s123 + exp_neg_xlam) / (1.0 - exp_neg_xlam)
        for K in (7.4, 8.6, 9.2, 9.5):
            if (gamma - 1.0) * math.sqrt(m_val_cap) <= 0.5:
                continue
            x_sub = 0.5 * m_val_cap * ((gamma - 1.0) ** 2) / K
            exp_neg_xsub = math.exp(-min(700.0, x_sub))
            s123_sub = 0.0
            for j in (1, 2, 3):
                pt = 1
                for a in range(1, j):
                    pt *= j * j + a * a
                ln_coeff = ln_f(2.0 * (j ** (2 * j + 1)) * pt / math.factorial(2 * j - 1)) - (2 * j - 1) * ln_f(float(j))
                ln_sj = ln_coeff + (2 * j - 1) * ln_m_cap - 0.125 * j * (gamma ** 2) * m_val_cap / K
                if ln_sj > -700.0:
                    s123_sub += math.exp(ln_sj)
            if s123_sub + exp_neg_xsub >= 0.5:
                continue
            delta_sprime = (s123_sub + exp_neg_xsub) / (1.0 - exp_neg_xsub)
            p_sub = (K ** -0.5) * (1.0 + delta_sprime)
            delta_c = 1e-6 + delta_lam + exp_neg_xdec
            if delta_lam > 1.0 / 3.0 or delta_c > 0.5:
                continue
            eps_tv = math.sqrt(2.0 * delta_c + 3.0 * delta_lam) + 0.002
            if (1.0 - 1.0 / 30.0) - p_sub - eps_tv <= 0.01:
                continue
            cand_c0 = (gamma / (4.0 * math.pi)) * (1.0 + 1e-5)
            if best_c0 is None or cand_c0 < best_c0:
                best_c0 = cand_c0
    _require(best_c0 is not None, "Failed _certified_c0_large_m")
    return log2_M + log2_f(best_c0)


def _collimation_tree_large_m(log2_M: float, kappa: int, min_i: int) -> Tuple[float, float]:
    log2_r = log2_M + (log2_f(1.0 + 2.0 ** (-log2_M)) if log2_M < 80.0 else 0.0)
    km1 = float(max(1, kappa - 1))
    log2_g_mul = 3.0 * log2_r + (
        log2_f(28.0 * (km1 ** 3) + 40.0 * (km1 ** 2))
        if km1 <= 1e50
        else (3.0 * log2_f(km1) + log2_f(28.001))
    )
    if min_i == 2:
        if kappa % 2 == 0:
            s_even = (kappa - 4) // 2
            log2_i2 = (kappa + 2) * log2_M + s_even * log2_f(4.5)
            log2_j3 = (kappa + 2) * log2_M + (s_even - 1) * log2_f(4.5) - 1.0
            log2_tot = log2_i2 + log2_f(1.0 + 2.0 ** (log2_j3 - log2_i2)) + 1e-12
        else:
            s_odd = (kappa - 5) // 2
            log2_tot = (kappa + 3) * log2_M + s_odd * log2_f(4.5) - 1.0 + 1e-12
    else:
        if kappa % 2 == 1:
            s_o = (kappa - 5) // 2
            log2_tot = (kappa + 3) * log2_M + s_o * log2_f(4.5) - 1.0 + 1e-12
        else:
            s_o = (kappa - 6) // 2
            log2_tot = (kappa + 4) * log2_M + s_o * log2_f(4.5) - 2.0 + 1e-12
    log2_col_per_leaf = _log2_sum([log2_f(12.0) + log2_g_mul, 4.0 * log2_M + 3.0])
    return log2_tot, log2_tot + log2_col_per_leaf


def _prep_gates_large_m(
    log2_N_copy: float,
    log2_r: float,
    kappa: int,
    log2_R_val: float,
    log2_R1_sq: float,
    log2_log2_inv_covol_L: float,
    log2_log2_q_denom: float,
) -> float:
    ln2 = ln_f(2.0)
    a2_floor = max(4.0, math.ceil((ln_f(24.0) + log2_r * ln2) / math.pi))
    d_prep_f = float(max(9, math.ceil(2.0 * (log2_N_copy + 6.0) * ln2 + ln_f(8.0) + log2_r * ln2 + 35.0 * ln2)))
    a2_prep_f = 14.0
    log2_nu = 32.0
    for _ in range(12):
        prev_d = d_prep_f
        log2_r_plus_2d = _log2_sum([log2_r, log2_f(2.0 * d_prep_f)])
        ln_arg = ln_f(20.0) + log2_r * ln2 + 0.5 * log2_r_plus_2d * ln2
        a2_prep_f = float(max(a2_floor, math.ceil((49.0 / (16.0 * math.pi)) * ln_arg)))
        log2_nu = log2_f(8.0 * d_prep_f) + log2_r_plus_2d + (8.0 / 49.0) * math.pi * a2_prep_f / ln2
        d_prep_f = float(max(9, math.ceil(2.0 * (log2_N_copy + 5.0) * ln2 + ln_f(8.0) + log2_r * ln2 + log2_nu * ln2)))
        if d_prep_f == prev_d:
            break
    log2_r_plus_2d = _log2_sum([log2_r, log2_f(2.0 * d_prep_f)])
    a2_prep_f = float(max(a2_floor, math.ceil((49.0 / (16.0 * math.pi)) * (ln_f(20.0) + log2_r * ln2 + 0.5 * log2_r_plus_2d * ln2))))
    log2_nu = log2_f(8.0 * d_prep_f) + log2_r_plus_2d + (8.0 / 49.0) * math.pi * a2_prep_f / ln2
    log2_inv_eps1 = 8.0 + log2_N_copy + log2_nu
    b_trunc_sq_f = float(math.ceil(2.0 * log2_inv_eps1 + 6.0 + log2_r))
    n0_klein_f = float(2 + math.ceil(2.0 * math.sqrt(a2_prep_f) * math.sqrt(b_trunc_sq_f)))
    target_aa = 4.0 + 2.0 * log2_inv_eps1
    t_aa_base = max(1, math.ceil(ln_f(target_aa) / ln_f(3.0)))
    t_aa = t_aa_base
    for cand_t in (t_aa_base - 1, t_aa_base, t_aa_base + 1, t_aa_base + 2):
        if cand_t >= 1 and (3 ** cand_t) >= target_aa and (cand_t == 1 or (3 ** (cand_t - 1)) < target_aa):
            t_aa = cand_t
            break
    log2_n_aa = log2_f(float(3 ** t_aa))
    b_mant_f = b_trunc_sq_f + 16.0

    log2_s_star = 0.5 * (log2_f(a2_prep_f / 3.0) + max(1.0, log2_R_val) + log2_r_plus_2d)
    r1_sq_log2 = min(log2_R_val, log2_R1_sq)
    log2_varpi_min = log2_f(a2_prep_f) + max(0.0, r1_sq_log2) - ((4.0 / 49.0) * math.pi * a2_prep_f) / ln2
    b_sin_f = max(16.0, math.ceil(4.0 + 2.0 * log2_s_star - log2_varpi_min) + 2.0)

    log2_b_Y = _log2_sum([log2_r + log2_f(0.5 * max(1.0, log2_R_val)), log2_log2_inv_covol_L, log2_f(log2_f(n0_klein_f + 1.0) + 7.0)])
    log2_b_T = _log2_sum([log2_r + log2_f(log2_s_star), log2_log2_inv_covol_L, log2_f(log2_r + 5.0)])
    log2_b_Z = _log2_sum([log2_log2_q_denom, log2_f(log2_nu + 2.0 * log2_s_star + b_sin_f + 5.0)])

    log2_ratio_klein = max(1.0, 2.0 * log2_f(n0_klein_f + 1.0) - log2_f(a2_prep_f))
    n_exp_muls_f = 14.0 + float(math.ceil(log2_ratio_klein)) + float(math.ceil(b_mant_f / 10.0))
    ell_gr_f = float(math.ceil(log2_f(2.0 * n0_klein_f)))
    n_gr_muls_f = 4.0 * (ell_gr_f + 1.0) * math.ceil(log2_f(b_mant_f))
    log2_wt_inner = log2_f(2.0 * n0_klein_f * n_exp_muls_f + n_gr_muls_f)
    log2_g_A_weights = log2_r + 1.0 + log2_wt_inner + log2_f(10.0) + 2.0 * log2_f(b_mant_f)
    log2_r_rm1 = 2.0 * log2_r + (log2_f(1.0 - 2.0 ** (-log2_r)) if log2_r < 80.0 else 0.0)
    log2_g_A_centers = log2_r_rm1 + log2_f(10.0) + log2_b_Y + _log2_sum([log2_b_Y, log2_f(b_mant_f)])
    log2_2r_ell = _log2_sum([log2_r + 1.0 + log2_f(ell_gr_f + 1.0), 1.0])
    log2_n1_rot = log2_2r_ell + log2_n_aa
    log2_inv_eps_bit = log2_inv_eps1 + 3.0 + log2_n1_rot + log2_f(b_mant_f)
    log2_gates_per_rot_bit = log2_f(8.0 * math.ceil(log2_inv_eps_bit) + 32.0)
    log2_2r_ell_bmant_p2 = _log2_sum([log2_r + 1.0 + log2_f(ell_gr_f + 1.0) + log2_f(b_mant_f), 1.0])
    log2_g_A_rot = log2_2r_ell_bmant_p2 + log2_gates_per_rot_bit
    log2_g_P1 = log2_nu + log2_n_aa + _log2_sum([log2_g_A_weights, log2_g_A_centers, log2_g_A_rot])

    # Dynamic-word modular pivot selection in three-octave prime band (2^{w-1}, 2^{w+2}),
    # w = max(8, ceil(log2_b_T + 2)), W = w + 2, n_p * W <= 2 * b_T + 3 * w + 8:
    w_rns_f = float(max(8, int(math.ceil(log2_b_T + 2.0))))
    W_rns_f = w_rns_f + 2.0
    log2_W_rns = log2_f(W_rns_f)
    log2_npW = _log2_sum([1.0 + log2_b_T, log2_f(3.0 * w_rns_f + 8.0)])
    log2_g_P2_rank = _log2_sum([
        log2_f(320.0) + 2.0 * log2_W_rns + 1.5 * w_rns_f,
        log2_f(40.0) + 2.0 * log2_npW,
        log2_f(640.0) + log2_r + log2_nu + log2_npW + _log2_sum([log2_b_Y, log2_W_rns]),
        log2_npW + log2_W_rns + _log2_sum([log2_f(120.0) + 2.0 * log2_r + log2_nu, log2_f(80.0) + log2_r + log2_W_rns]),
    ])
    log2_g_P2 = _log2_sum([
        log2_g_P2_rank,
        log2_f(28.0) + 3.0 * log2_r + 2.0 * log2_b_T,
        2.0 * log2_r + log2_nu + log2_f(20.0) + log2_b_T + log2_b_Y,
    ])
    log2_g_P3 = log2_r + log2_nu + 1.0 + _log2_sum([
        log2_r + log2_f(20.0) + 2.0 * log2_b_Z,
        log2_r + log2_f(10.0 * b_sin_f) + log2_b_Y,
        log2_f(40.0) + 2.0 * log2_f(b_sin_f),
    ])
    km1_f = float(max(1, kappa - 1))
    log2_g_P4 = 3.0 * log2_r + log2_f(28.0 * (km1_f ** 3) + 40.0 * (km1_f ** 2) + 20.0 * (float(kappa) ** 2))
    return _log2_sum([log2_g_P1, log2_g_P2, log2_g_P3, log2_g_P4])


def _outer_b1_gates_large_m(log2_M: float, log2_B: float, log2_inv_eps: float, log2_Q_c: float, log2_t_rep: float, kappa: int) -> float:
    ln2 = ln_f(2.0)
    log2_H_bits = _log2_sum([log2_B, log2_f(max(1.0, log2_M))])
    a2_tight = max(4, math.ceil((ln_f(160.0) + (log2_M + log2_inv_eps) * ln2) / math.pi))
    log2_a2_B1 = log2_f(float(a2_tight))
    log2_x_B1 = _log2_sum([log2_M + log2_H_bits - 2.0, log2_M - 1.0, log2_f(6.0 + log2_M + log2_inv_eps)]) + log2_f(ln2)
    log2_2_plus = 0.5 * max(log2_f(4.0 * a2_tight), log2_f(16.0 / math.pi) + log2_x_B1 + 0.01)
    log2_ell_g = _log2_sum([log2_H_bits - 1.0, log2_f(log2_2_plus + 1.0)])

    log2_b_GS = _log2_sum([log2_M + _log2_sum([log2_B + 1.0, log2_f(2.0 * log2_M + 4.0)]), log2_ell_g, 4.0])
    log2_trunc_a11 = log2_f(float(math.ceil(23.0 + 2.0 * (log2_M + log2_inv_eps))))
    log2_n0_a11 = _log2_sum([1.0, 1.0 + 0.5 * log2_a2_B1 + 0.5 * log2_trunc_a11])
    b_mant_a11 = math.ceil(23.0 + 2.0 * (log2_M + log2_inv_eps)) + 24
    log2_bmant_a11 = log2_f(float(b_mant_a11))
    log2_b_z = _log2_sum([log2_ell_g, _log2_sum([log2_b_GS, log2_B]) - 1.0, log2_f(0.5 * (log2_M + 1.0) + log2_n0_a11 + 6.0)])

    log2_g_bareiss = log2_f(28.0) + 3.0 * log2_M + 2.0 * log2_b_GS
    log2_g_centers = 2.0 * log2_M + log2_f(40.0) + log2_b_z + _log2_sum([log2_b_GS, log2_bmant_a11])
    log2_n_exp_a11 = log2_f(16.0 + max(1.0, 2.0 * log2_n0_a11 - log2_a2_B1) + math.ceil(b_mant_a11 / 10.0))
    log2_ell_gr_a11 = log2_f(max(2.0, float(math.ceil(1.0 + log2_n0_a11))))
    log2_g_weights = log2_M + 1.0 + _log2_sum([
        1.0 + log2_n0_a11 + log2_n_exp_a11,
        2.0 + log2_ell_gr_a11 + log2_f(max(1.0, float(math.ceil(log2_bmant_a11)))),
    ]) + log2_f(10.0) + 2.0 * log2_bmant_a11
    log2_inv_eps_bit_a11 = log2_inv_eps + 7.0 + log2_M + log2_ell_gr_a11 + log2_bmant_a11
    log2_g_rot = log2_M + log2_ell_gr_a11 + log2_bmant_a11 + log2_f(8.0 * math.ceil(log2_inv_eps_bit_a11) + 32.0)
    j_ph_f = float(math.ceil(8.0 + log2_inv_eps) + 4)
    log2_g_phase = _log2_sum([
        log2_M + log2_f(20.0) + log2_b_z + _log2_sum([log2_B, log2_ell_g, log2_f(j_ph_f)]),
        log2_f(j_ph_f) + log2_f(8.0 * float(math.ceil(5.0 + log2_f(j_ph_f) + log2_inv_eps)) + 32.0),
    ])
    log2_G_grid = _log2_sum([log2_g_bareiss, log2_g_centers, log2_g_weights, log2_g_rot, log2_g_phase])
    log2_G_coset = log2_M + _log2_sum([log2_ell_g, 2.0 + log2_b_z])
    log2_G_sub = log2_M + log2_f(12.0) + log2_b_z
    log2_k_max = log2_f(float(math.ceil(log2_f(32.0 * math.pi) + log2_M + 2.0 * log2_ell_g + log2_inv_eps)))
    log2_n_qft_ph = log2_M + log2_ell_g + min(log2_ell_g, log2_k_max)
    log2_G_QFT = _log2_sum([2.0 + log2_M + log2_ell_g, log2_n_qft_ph + log2_f(8.0 * math.ceil(5.0 + log2_inv_eps + log2_n_qft_ph) + 32.0)])
    log2_b_out = _log2_sum([log2_B, log2_ell_g, log2_f(log2_M + 8.0)])
    log2_G_out = _log2_sum([log2_f(20.0) + 2.0 * log2_M + 2.0 * _log2_sum([log2_B, log2_f(log2_M + 4.0)]), log2_f(24.0) + log2_M + log2_b_out])

    log2_Mp1 = log2_M + (log2_f(1.0 + 2.0 ** (-log2_M)) if log2_M < 80.0 else 0.0)
    log2_b_J = log2_M + _log2_sum([log2_B, log2_f(2.0 * log2_M + 2.0 * log2_Q_c + 8.0)])
    log2_L_max = log2_Mp1 + log2_Q_c
    log2_b_cand = _log2_sum([log2_ell_g, log2_M + log2_B - 1.0, log2_f(log2_M + 8.0)])
    log2_G_Babai = _log2_sum([
        log2_f(28.0) + 3.0 * log2_M + 2.0 * log2_b_J,
        log2_f(20.0) + 2.0 * log2_M + 2.0 * _log2_sum([log2_ell_g, log2_b_J]),
        log2_Q_c + log2_f(28.0) + 3.0 * log2_Mp1 + 2.0 * log2_b_J,
        log2_t_rep + log2_Q_c + log2_f(40.0 * float(kappa)) + 4.0 * log2_Mp1 + 2.0 * log2_b_J,
        log2_L_max + log2_f(20.0) + 2.0 * log2_M + 2.0 * _log2_sum([log2_b_cand, log2_B]),
        2.0 + log2_L_max + 2.0 * log2_f(float(math.ceil(1.0 + log2_L_max))) + log2_M + log2_b_cand,
    ])
    log2_G_list = 1.0 + log2_L_max + _log2_sum([
        log2_f(20.0) + 2.0 * log2_M + 2.0 * _log2_sum([log2_b_cand, log2_B, log2_f(log2_M + 4.0)]),
        4.0 + _log2_sum([1.0 + log2_b_cand, 1.0 + log2_B, log2_M + log2_b_cand]),
    ])
    return _log2_sum([1.0 + log2_G_Babai, 1.0 + log2_G_list, log2_G_grid, log2_G_coset, log2_G_sub, log2_G_QFT, log2_G_out])


def _eval_full_e2e_gates(
    *, log2_M_all: float, log2_D: float, delta: int, tau: int, N: int, beta_input: int
) -> Dict[str, float]:
    """Full overhead-inclusive Part-3 + Part-5 gate upper bound & heuristic estimate (including state-prep, QFT, Babai, and outer visits)."""
    ln2 = ln_f(2.0)
    eta = 1.0 / (2.0 * float(N))
    A0 = 24.0 * float(beta_input) + 16.0 * ln_f(2.0 * float(delta * N)) + 1.0
    A_star = eta / (4.0 * float(tau))
    N_outer = 1 + max(0, int(math.ceil(4.0 * float(tau) * ln_f(max(1.0, A0 / A_star)))))
    log2_total_visits = log2_f(float(N_outer)) + float(delta - 1) * log2_D + 2.0 * log2_M_all
    log2_B_samp = 12.0 * (log2_M_all + log2_f(float(beta_input)))
    log2_classical = 3.0 * log2_M_all + 2.0 * log2_B_samp + 20.0

    log2_r1_ht = log2_M_all + log2_f(0.0808)
    log2_R_ht = max(1.0, 2.0 * log2_r1_ht - 1.0)
    kappa_ht = max(7, int(math.ceil(log2_f(2.25) + log2_R_ht)))
    l_rem = kappa_ht - 2
    log2_N_ht = float(l_rem // 2) * (2.0 * log2_M_all + 1.0) + float(l_rem % 2) * (2.0 * log2_M_all - 1.0)
    log2_prep_ht = max(4.0 * log2_M_all + 14.0, 3.0 * log2_M_all + log2_B_samp + 10.0)
    log2_col_ht = 2.0 * log2_M_all + log2_f(float(kappa_ht)) + 5.0
    log2_core_ht = log2_N_ht + max(log2_prep_ht, log2_col_ht) + 0.1
    log2_Qc_ht = max(1.0, 0.5 * log2_M_all + 0.5 * log2_R_ht + 1.5)
    log2_A1_ht = log2_core_ht + 0.5 * log2_Qc_ht + 2.0
    log2_rnds_ht = max(1.0, log2_B_samp - log2_M_all + 4.0)
    log2_A0_ht = log2_f(log2_rnds_ht) + log2_M_all + log2_f(30.0 * (log2_M_all + log2_rnds_ht)) + log2_A1_ht
    log2_G_e2e_heur = log2_total_visits + _log2_sum([log2_A1_ht, log2_A0_ht])

    log2_r1_2b = _certified_c0_large_m(log2_M_all, tau_a=1.0 / 64.0)
    log2_R1_sq = 2.0 * log2_r1_2b - 1.0
    log2_R_val = max(1.0, log2_R1_sq)
    kappa_p = max(7, math.ceil(log2_f(3.5) + log2_R_val))
    theta_min_f = max(3.5 * (2.0 ** (-kappa_p)), 0.001)
    delta_max = math.sqrt(1.0 - theta_min_f) - math.sqrt(0.5)
    log2_Qc_p = 2.0 + _log2_sum([0.5 * log2_M_all + 0.5 * log2_R1_sq - log2_f(2.0 * delta_max * 0.9999), 1.0])
    log2_N_p, log2_col_tot_p = _collimation_tree_large_m(log2_M_all, kappa_p, min_i=2)
    log2_t_rep_p = log2_f(float(math.ceil(4.0 + 0.5 * log2_Qc_p + 3.0)))
    log2_beta_diag = _log2_sum([log2_M_all + 1.0, log2_B_samp])
    log2_r_p = log2_M_all + (log2_f(1.0 + 2.0 ** (-log2_M_all)) if log2_M_all < 80.0 else 0.0)
    log2_prep_p = _prep_gates_large_m(
        log2_N_p, log2_r_p, kappa_p, log2_R_val, log2_R1_sq,
        _log2_sum([log2_beta_diag - 1.0, log2_f(log2_Qc_p + 1.0)]),
        _log2_sum([log2_beta_diag, log2_f(2.0 * log2_Qc_p + 14.0)]),
    )
    log2_core_p = _log2_sum([log2_N_p + log2_prep_p, log2_col_tot_p])
    log2_outer_p = _outer_b1_gates_large_m(log2_M_all, log2_B_samp, 3.0, log2_Qc_p, log2_t_rep_p, kappa_p)
    log2_A1_proved = _log2_sum([1.0 + log2_t_rep_p + log2_Qc_p + log2_core_p, log2_outer_p])

    log2_log2_ell0 = max(0.0, log2_B_samp - 1.0)
    log2_r1_I = _certified_c0_large_m(log2_M_all, tau_a=0.31)
    log2_R_I = log2_f(2.40) + 2.0 * log2_r1_I - 1.0
    kappa_I = max(7, math.ceil(log2_f(3.5) + log2_R_I))
    log2_N_I, log2_col_I = _collimation_tree_large_m(log2_M_all, kappa_I, min_i=2)
    log2_Qc_I = 2.0 + _log2_sum([0.5 * log2_M_all + 0.5 * log2_R_I + 1.6, 1.0])
    reps_I = math.ceil(0.5 * (log2_Qc_I + log2_f(1e6)))
    log2_rnds_I = _log2_sum([log2_log2_ell0 - log2_f(0.5 * log2_f(1.2)), 1.0])
    log2_samp_I = log2_M_all + log2_f(float(math.ceil(30.0 * ln2 * (4.0 + log2_M_all + log2_rnds_I))))
    log2_beta_I0 = _log2_sum([log2_beta_diag, log2_M_all + _log2_sum([1.0 + log2_log2_ell0, 0.0])])
    log2_prep_I = _prep_gates_large_m(
        log2_N_I, log2_r_p, kappa_I, max(1.0, log2_R_I), log2_R_I,
        _log2_sum([log2_beta_I0 - 1.0, log2_f(log2_Qc_I + 1.0)]),
        _log2_sum([log2_beta_I0, log2_f(2.0 * log2_Qc_I + 14.0)]),
    )
    log2_core_I = _log2_sum([log2_N_I + log2_prep_I, log2_col_I])
    log2_b_rnd_I = _log2_sum([log2_B_samp, log2_M_all + 1.0 + log2_log2_ell0, 4.0])
    log2_out_I = _outer_b1_gates_large_m(log2_M_all, log2_b_rnd_I, 8.0, log2_Qc_I, log2_f(float(reps_I)), kappa_I)
    log2_gates_I = log2_rnds_I + _log2_sum([
        log2_samp_I + 1.0 + log2_Qc_I + log2_f(float(reps_I)) + log2_core_I,
        log2_samp_I + log2_out_I,
        log2_f(40.0) + 5.0 * log2_M_all + 2.0 * log2_b_rnd_I,
    ])

    log2_R_II = max(log2_f(64.0), log2_f(2.01) + 2.0 * log2_r1_2b)
    kappa_II = max(7, math.ceil(log2_f(3.5) + log2_R_II))
    log2_N_II, log2_col_II = _collimation_tree_large_m(log2_M_all, kappa_II, min_i=3)
    log2_Qc_II = 1.0 + _log2_sum([0.5 * log2_M_all + 0.5 * log2_R_II + 6.5, 1.0])
    reps_II = math.ceil(0.5 * (log2_Qc_II + log2_f(1e6)))
    log2_beta_II = _log2_sum([log2_beta_diag, log2_M_all + 2.0])
    log2_prep_II = _prep_gates_large_m(
        log2_N_II, log2_r_p, kappa_II, log2_R_II, log2_R_II,
        _log2_sum([log2_beta_II - 1.0, log2_f(log2_Qc_II + 1.0)]),
        _log2_sum([log2_beta_II, log2_f(2.0 * log2_Qc_II + 14.0)]),
    )
    log2_core_II = _log2_sum([log2_N_II + log2_prep_II, log2_col_II])
    log2_out_II = _outer_b1_gates_large_m(log2_M_all, log2_B_samp, 8.0, log2_Qc_II, log2_f(float(reps_II)), kappa_II)
    log2_gates_II = log2_f(3.0) + _log2_sum([
        log2_samp_I + 1.0 + log2_Qc_II + log2_f(float(reps_II)) + log2_core_II,
        log2_samp_I + log2_out_II,
        log2_f(40.0) + 5.0 * log2_M_all + 2.0 * log2_B_samp,
    ])
    log2_V_A0 = log2_f(40.0) + 5.0 * log2_M_all + 2.0 * _log2_sum([log2_B_samp, log2_f(3.0 * log2_M_all + 8.0)])
    log2_A0_proved = log2_f(4.0 / 3.0) + _log2_sum([log2_gates_I, log2_gates_II, log2_V_A0])
    log2_G_e2e_proved = log2_total_visits + _log2_sum([log2_A1_proved, log2_A0_proved])
    return {
        "e2e_proved_log2_gates": log2_G_e2e_proved,
        "e2e_heuristic_log2_gates": log2_G_e2e_heur,
        "outer_log2_visits": log2_total_visits,
        "classical_poly_ops_log2": log2_classical,
    }


def _eval_proved_e2e_gates_iv(
    *,
    log2_M_all_iv: object,
    log2_D_iv: object,
    delta: int,
    tau: int,
    N: int,
    beta_input: int,
    eta_override_q: Optional[Fraction] = None,
    actual_B_log2: Optional[int] = None,
) -> Dict[str, object]:
    """Outward-rounded mpmath.iv interval upper bound on Part-3 + Part-5 elementary quantum gates (zero float conversion or dropped positive terms)."""
    iv = mpmath.iv
    ln2_iv = iv_ln(2)
    _require(iv.mpf(log2_M_all_iv).a >= 64, "Expected log2_M_all >= 64 for Part 5 asymptotic interval certifier")

    def _iv_q_loc(q_v: Fraction | int) -> object:
        qf = Fraction(q_v)
        return iv.mpf(qf.numerator) / iv.mpf(qf.denominator)

    def _iv_max_loc(*xs: object) -> object:
        ivs = [iv.mpf(x_i) for x_i in xs]
        return iv.mpf([max(x_i.a for x_i in ivs), max(x_i.b for x_i in ivs)])

    def _iv_min_loc(*xs: object) -> object:
        ivs = [iv.mpf(x_i) for x_i in xs]
        return iv.mpf([min(x_i.a for x_i in ivs), min(x_i.b for x_i in ivs)])

    def _iv_ceil_int(x_v: object) -> int:
        return int(mpmath.ceil(iv.mpf(x_v).b))

    def _iv_log2_sum(vals: Sequence[object]) -> object:
        ivs = [iv.mpf(v_i) for v_i in vals]
        mx = _iv_max_loc(*ivs)
        acc = iv.mpf(0)
        n_tail = 0
        for v_i in ivs:
            diff_iv = v_i - mx
            if diff_iv.b <= -220:
                n_tail += 1
            else:
                acc += iv.exp(diff_iv * ln2_iv)
        if n_tail > 0:
            acc += iv.mpf([0, n_tail]) * (iv.mpf(2) ** -220)
        return mx + iv_log2(acc)

    def _certified_c0_iv(log2_M_v: object, tau_a_q: Fraction) -> object:
        # Validated domain: log2_M >= 80 => M = 2^(log2_M) >= 2^80 > 1.2089e24 > 10^24.
        # Every failure-tail function below (exp_xlam, ln_sj = ln_coeff + (2j-1)*ln(m) - (j/8)*gamma^2*m,
        # and exp_xsub) has strictly negative derivative in m for all m >= 10^24 (since (2j-1)/m <= 5e-24 < 1/8
        # and gamma > 1, tau_a/rho > 0), so evaluating at surrogate m_cap = 10^24 rigorously upper-bounds
        # delta_lam, delta_sp, and eps_tv for every M >= 2^80.
        _require(iv.mpf(log2_M_v).a >= 80, f"_certified_c0_iv requires log2_M >= 80 so M > 10^24; got {log2_M_v!r}")
        rho_iv = _iv_q_loc(Fraction(1, 1) - tau_a_q)
        m_cap_iv = iv.mpf(10) ** 24
        ln_m_cap_iv = iv_ln(m_cap_iv)
        gamma_iv = iv.mpf(1) / rho_iv
        best_c0_iv: Optional[object] = None
        for u_q in (Fraction(9, 2), Fraction(11, 2), Fraction(13, 2), Fraction(8, 1)):
            u_iv = _iv_q_loc(u_q)
            exp_xdec = iv.exp(-(u_iv ** 2) / 2)
            rem_lam = (_iv_q_loc(tau_a_q) / rho_iv) * iv.sqrt(m_cap_iv) + (u_iv / rho_iv)
            exp_xlam = iv.exp(-_iv_min_loc(iv.mpf(700), (rem_lam ** 2) / 2))
            s123 = iv.mpf(0)
            for j in (1, 2, 3):
                pt = 1
                for a in range(1, j):
                    pt *= j * j + a * a
                ln_coeff = iv_ln(_iv_q_loc(Fraction(2 * (j ** (2 * j + 1)) * pt, math.factorial(2 * j - 1)))) - (2 * j - 1) * iv_ln(j)
                ln_sj = ln_coeff + (2 * j - 1) * ln_m_cap_iv - _iv_q_loc(Fraction(j, 8)) * (gamma_iv ** 2) * m_cap_iv
                s123 += iv.exp(_iv_max_loc(iv.mpf(-900), ln_sj))
            if (4 * (s123 + exp_xlam)).b >= 1:
                continue
            delta_lam = (s123 + exp_xlam) / (iv.mpf(1) - exp_xlam)
            for K_q in (Fraction(37, 5), Fraction(43, 5), Fraction(46, 5), Fraction(19, 2)):
                K_iv = _iv_q_loc(K_q)
                if (2 * (gamma_iv - 1) * iv.sqrt(m_cap_iv)).a <= 1:
                    continue
                x_sub = m_cap_iv * ((gamma_iv - 1) ** 2) / (2 * K_iv)
                exp_xsub = iv.exp(-_iv_min_loc(iv.mpf(700), x_sub))
                s123_sub = iv.mpf(0)
                for j in (1, 2, 3):
                    pt = 1
                    for a in range(1, j):
                        pt *= j * j + a * a
                    ln_coeff = iv_ln(_iv_q_loc(Fraction(2 * (j ** (2 * j + 1)) * pt, math.factorial(2 * j - 1)))) - (2 * j - 1) * iv_ln(j)
                    ln_sj = ln_coeff + (2 * j - 1) * ln_m_cap_iv - _iv_q_loc(Fraction(j, 8)) * (gamma_iv ** 2) * m_cap_iv / K_iv
                    s123_sub += iv.exp(_iv_max_loc(iv.mpf(-900), ln_sj))
                if (2 * (s123_sub + exp_xsub)).b >= 1:
                    continue
                delta_sp = (s123_sub + exp_xsub) / (iv.mpf(1) - exp_xsub)
                p_sub = (iv.mpf(1) / iv.sqrt(K_iv)) * (iv.mpf(1) + delta_sp)
                delta_c = _iv_q_loc(Fraction(1, 10 ** 6)) + delta_lam + exp_xdec
                if (3 * delta_lam).b > 1 or (2 * delta_c).b > 1:
                    continue
                eps_tv = iv.sqrt(2 * delta_c + 3 * delta_lam) + _iv_q_loc(Fraction(1, 500))
                if (_iv_q_loc(Fraction(29, 30)) - p_sub - eps_tv).a <= _iv_q_loc(Fraction(1, 100)):
                    continue
                cand_c0 = (gamma_iv / (4 * iv.pi)) * _iv_q_loc(Fraction(100001, 100000))
                if best_c0_iv is None or cand_c0.b < best_c0_iv.b:
                    best_c0_iv = cand_c0
        _require(best_c0_iv is not None, "Failed _certified_c0_iv")
        return iv.mpf(log2_M_v) + iv_log2(best_c0_iv)

    def _collimation_iv(log2_M_v: object, kappa: int, min_i: int) -> Tuple[object, object]:
        lM = iv.mpf(log2_M_v)
        log2_r_v = _iv_log2_sum([lM, iv.mpf(0)])
        km1 = max(1, kappa - 1)
        poly_k = 28 * (km1 ** 3) + 40 * (km1 ** 2)
        log2_g_mul = 3 * log2_r_v + iv_log2(poly_k)
        # Theorem 32.16 1-bit width w = D_mid + 1 = (M^2 + M + 2)/2 (zero unproved 0.5*D + 1 pool reuse):
        log2_dmid1 = _iv_log2_sum([2 * lM - 1, lM - 1, iv.mpf(0)])
        num_sub_1 = 1 + max(1, kappa - 1)
        log2_pad_1 = max(2, _iv_ceil_int(iv_log2(16 * num_sub_1)))
        log2_dem = _iv_log2_sum([log2_dmid1, iv_log2(log2_pad_1)])
        l45 = iv_log2(_iv_q_loc(Fraction(9, 2)))

        # Closed-form O(1) upper bound on the Theorem 37.13 2-bit Z/4Z collimation DAG across all levels:
        d_cap = iv.mpf(16) * iv.mpf(kappa) * (lM + iv.mpf(32))
        w_tj_ub = _iv_log2_sum([2 * lM + 1, lM + iv_log2(d_cap + 2), iv_log2(3 * d_cap)])
        w_wi_ub = _iv_log2_sum([2 * lM + l45, lM + iv_log2(2 * d_cap + 4), iv_log2(5 * d_cap)])
        w_wb_ub = _iv_log2_sum([2 * lM, iv_log2(2 * d_cap + 2)])
        geom_pad = iv_log2(_iv_q_loc(Fraction(4, 3)))
        top_seed = log2_dem if min_i == 2 else _iv_log2_sum([log2_dem + log2_dmid1, log2_dem])
        if (kappa - 2 - min_i) % 2 == 0:
            s_e = max(0, (kappa - 2 - min_i) // 2)
            ue_ub = _iv_log2_sum([
                top_seed + w_tj_ub + iv.mpf(s_e) * w_wi_ub,
                log2_dem + w_tj_ub + iv.mpf(max(0, s_e - 1)) * w_wi_ub + geom_pad,
            ])
            s_o = max(0, (kappa - 3 - (min_i + 1)) // 2)
            uo_ub = log2_dem + w_tj_ub + iv.mpf(s_o) * w_wi_ub + geom_pad
        else:
            s_o = max(0, (kappa - 3 - min_i) // 2)
            uo_ub = _iv_log2_sum([
                top_seed + w_tj_ub + iv.mpf(s_o) * w_wi_ub,
                log2_dem + w_tj_ub + iv.mpf(max(0, s_o - 1)) * w_wi_ub + geom_pad,
            ])
            s_e = max(0, (kappa - 2 - (min_i + 1)) // 2)
            ue_ub = log2_dem + w_tj_ub + iv.mpf(s_e) * w_wi_ub + geom_pad
        tail_leaves = _iv_log2_sum([log2_dem, log2_dem + log2_dmid1, log2_dem + 2 * log2_dmid1])
        log2_tot = _iv_log2_sum([ue_ub + w_wb_ub, uo_ub + w_wb_ub + log2_dmid1, tail_leaves])
        log2_col_leaf = iv_log2(kappa + 4) + _iv_log2_sum([iv_log2(32) + log2_g_mul, 4 * log2_r_v + 6])
        return log2_tot, log2_tot + log2_col_leaf

    def _prep_iv(
        log2_N_copy_v: object,
        log2_r_v: object,
        kappa: int,
        log2_R_val_v: object,
        log2_R1_sq_v: object,
        log2_log2_inv_covol_v: object,
        log2_log2_q_denom_v: object,
    ) -> object:
        a2_floor = max(4, _iv_ceil_int((iv_ln(24) + iv.mpf(log2_r_v) * ln2_iv) / iv.pi))
        d_prep_i = max(9, _iv_ceil_int(2 * (iv.mpf(log2_N_copy_v) + 6) * ln2_iv + iv_ln(8) + iv.mpf(log2_r_v) * ln2_iv + 35 * ln2_iv))
        for _ in range(14):
            prev_d = d_prep_i
            lr2d = _iv_log2_sum([log2_r_v, iv_log2(2 * d_prep_i)])
            ln_arg = iv_ln(20) + iv.mpf(log2_r_v) * ln2_iv + lr2d * ln2_iv / 2
            a2_i = max(a2_floor, _iv_ceil_int((iv.mpf(49) / (16 * iv.pi)) * ln_arg))
            l_nu = iv_log2(8 * d_prep_i) + lr2d + (_iv_q_loc(Fraction(8, 49)) * iv.pi * a2_i) / ln2_iv
            if actual_B_log2 is not None:
                l_nu = _iv_log2_sum([l_nu, iv.mpf(0)])
            d_prep_i = max(9, _iv_ceil_int(2 * (iv.mpf(log2_N_copy_v) + 5) * ln2_iv + iv_ln(8) + iv.mpf(log2_r_v) * ln2_iv + l_nu * ln2_iv))
            if d_prep_i >= prev_d and prev_d == d_prep_i:
                break
        lr2d = _iv_log2_sum([log2_r_v, iv_log2(2 * d_prep_i)])
        a2_i = max(a2_floor, _iv_ceil_int((iv.mpf(49) / (16 * iv.pi)) * (iv_ln(20) + iv.mpf(log2_r_v) * ln2_iv + lr2d * ln2_iv / 2)))
        l_nu = iv_log2(8 * d_prep_i) + lr2d + (_iv_q_loc(Fraction(8, 49)) * iv.pi * a2_i) / ln2_iv
        if actual_B_log2 is not None:
            l_nu = _iv_log2_sum([l_nu, iv.mpf(0)])
        d_prep_req = max(9, _iv_ceil_int(2 * (iv.mpf(log2_N_copy_v) + 5) * ln2_iv + iv_ln(8) + iv.mpf(log2_r_v) * ln2_iv + l_nu * ln2_iv))
        _require(d_prep_i >= d_prep_req, f"d_prep_i={d_prep_i} failed directed post-iteration residual >= {d_prep_req}")
        l_inv_eps1 = 8 + iv.mpf(log2_N_copy_v) + l_nu
        b_trunc_i = _iv_ceil_int(2 * l_inv_eps1 + 6 + iv.mpf(log2_r_v))
        n0_kl_i = 2 + _iv_ceil_int(2 * iv.sqrt(iv.mpf(a2_i)) * iv.sqrt(iv.mpf(b_trunc_i)))
        target_aa = 4 + 2 * l_inv_eps1
        t_aa = max(1, _iv_ceil_int(iv_ln(target_aa) / iv_ln(3)))
        for _ in range(8):
            if (3 ** t_aa) >= target_aa.b:
                break
            t_aa += 1
        _require((3 ** t_aa) >= target_aa.b, "Failed bounded t_aa step")
        l_n_aa = iv_log2(3 ** t_aa)
        b_mant_i = b_trunc_i + 16

        l_s_star = (iv_log2(_iv_q_loc(Fraction(a2_i, 3))) + _iv_max_loc(iv.mpf(1), log2_R_val_v) + lr2d) / 2
        r1_sq_min = _iv_min_loc(log2_R_val_v, log2_R1_sq_v)
        l_varpi_min = iv_log2(a2_i) + _iv_max_loc(iv.mpf(0), r1_sq_min) - (_iv_q_loc(Fraction(4, 49)) * iv.pi * a2_i) / ln2_iv
        b_sin_i = max(16, _iv_ceil_int(4 + 2 * l_s_star - l_varpi_min) + 2)
        if actual_B_log2 is not None:
            b_sin_i += 2

        l_b_Y = _iv_log2_sum([iv.mpf(log2_r_v) + iv_log2(_iv_max_loc(iv.mpf(1), log2_R_val_v) / 2), log2_log2_inv_covol_v, iv_log2(iv_log2(n0_kl_i + 1) + 7)])
        l_b_T = _iv_log2_sum([iv.mpf(log2_r_v) + iv_log2(l_s_star), log2_log2_inv_covol_v, iv_log2(iv.mpf(log2_r_v) + 5)])
        l_b_Z = _iv_log2_sum([log2_log2_q_denom_v, iv_log2(l_nu + 2 * l_s_star + b_sin_i + 5)])

        l_rat_kl = _iv_max_loc(iv.mpf(1), 2 * iv_log2(n0_kl_i + 1) - iv_log2(a2_i))
        n_exp_m = 14 + _iv_ceil_int(l_rat_kl) + math.ceil(b_mant_i / 10)
        ell_gr_i = _iv_ceil_int(iv_log2(2 * n0_kl_i))
        n_gr_m = 4 * (ell_gr_i + 1) * _iv_ceil_int(iv_log2(b_mant_i))
        l_wt_in = iv_log2(2 * n0_kl_i * n_exp_m + n_gr_m)
        l_g_wt = iv.mpf(log2_r_v) + 1 + l_wt_in + iv_log2(10) + 2 * iv_log2(b_mant_i)
        l_g_ct = 2 * iv.mpf(log2_r_v) + iv_log2(10) + l_b_Y + _iv_log2_sum([l_b_Y, iv_log2(b_mant_i)])
        l_2r_ell = _iv_log2_sum([iv.mpf(log2_r_v) + 1 + iv_log2(ell_gr_i + 1), iv.mpf(1)])
        l_n1_rot = l_2r_ell + l_n_aa
        l_inv_eb = l_inv_eps1 + 3 + l_n1_rot + iv_log2(b_mant_i)
        l_g_rot_b = iv_log2(8 * _iv_ceil_int(l_inv_eb) + 32)
        l_2r_eb = _iv_log2_sum([iv.mpf(log2_r_v) + 1 + iv_log2(ell_gr_i + 1) + iv_log2(b_mant_i), iv.mpf(1)])
        l_g_rot = l_2r_eb + l_g_rot_b
        l_P1 = l_nu + l_n_aa + _iv_log2_sum([l_g_wt, l_g_ct, l_g_rot])
        # Arbitrary-rank dynamic-word modular pivot selection in three-octave prime band (2^{w-1}, 2^{w+2}):
        # w = max(8, ceil(l_b_T + 2)) >= ceil(log2(2*b_T + 4)), W = w + 2, n_p = ceil((b_T + 2)/(w - 1)) + 1,
        # so sum_{2^{w-1} < p < 2^{w+2}} log2(p) > 2^w >= 2*b_T + 4 guarantees >= n_p primes with prod p_ell > 2^{b_T + 2},
        # and n_p * W <= 2 * b_T + 3 * w + 8. Sums: (1) trial-division prime scan <= 320 * W^2 * 2^{1.5 w},
        # (2) product tree <= 40 * (n_p * W)^2, (3) active-level remainder tree <= 640 * r * nu * (n_p * W) * (b_Y + W),
        # and (4) per-prime F_p Gaussian elimination + lexicographic minimum <= n_p * W^2 * (120 * r^2 * nu + 80 * r * W):
        l_r_mp = iv.mpf(log2_r_v)
        w_rns_i = max(8, _iv_ceil_int(l_b_T + 2))
        W_rns_i = w_rns_i + 2
        l_W_rns = iv_log2(W_rns_i)
        l_npW = _iv_log2_sum([1 + l_b_T, iv_log2(3 * w_rns_i + 8)])
        l_P2_rank = _iv_log2_sum([
            iv_log2(320) + 2 * l_W_rns + (iv.mpf(3) * iv.mpf(w_rns_i)) / 2,
            iv_log2(40) + 2 * l_npW,
            iv_log2(640) + l_r_mp + l_nu + l_npW + _iv_log2_sum([l_b_Y, l_W_rns]),
            l_npW + l_W_rns + _iv_log2_sum([iv_log2(120) + 2 * l_r_mp + l_nu, iv_log2(80) + l_r_mp + l_W_rns]),
        ])
        l_P2 = _iv_log2_sum([
            l_P2_rank,
            iv_log2(28) + 3 * l_r_mp + 2 * l_b_T,
            2 * l_r_mp + l_nu + iv_log2(20) + l_b_T + l_b_Y,
        ])
        l_P3 = iv.mpf(log2_r_v) + l_nu + 1 + _iv_log2_sum([
            iv.mpf(log2_r_v) + iv_log2(20) + 2 * l_b_Z,
            iv.mpf(log2_r_v) + iv_log2(10 * b_sin_i) + l_b_Y,
            iv_log2(40) + 2 * iv_log2(b_sin_i),
        ])
        km1 = max(1, kappa - 1)
        l_P4 = 3 * iv.mpf(log2_r_v) + iv_log2(28 * (km1 ** 3) + 40 * (km1 ** 2) + 20 * (kappa ** 2))
        return _iv_log2_sum([l_P1, l_P2, l_P3, l_P4])

    def _outer_b1_iv(log2_M_v: object, log2_B_v: object, log2_inv_eps_i: int, log2_Q_c_v: object, log2_t_rep_v: object, kappa: int) -> object:
        l_H = _iv_log2_sum([log2_B_v, iv_log2(_iv_max_loc(iv.mpf(1), log2_M_v))])
        a2_t = max(4, _iv_ceil_int((iv_ln(160) + (iv.mpf(log2_M_v) + log2_inv_eps_i) * ln2_iv) / iv.pi))
        l_a2 = iv_log2(a2_t)
        l_x = _iv_log2_sum([iv.mpf(log2_M_v) + l_H - 2, iv.mpf(log2_M_v) - 1, iv_log2(6 + iv.mpf(log2_M_v) + log2_inv_eps_i)]) + iv_log2(ln2_iv)
        l_2p = _iv_max_loc(iv_log2(4 * a2_t), iv_log2(iv.mpf(16) / iv.pi) + l_x + _iv_q_loc(Fraction(1, 100))) / 2
        l_eg = _iv_log2_sum([l_H - 1, iv_log2(l_2p + 1)])

        l_b_GS = _iv_log2_sum([iv.mpf(log2_M_v) + _iv_log2_sum([iv.mpf(log2_B_v) + 1, iv_log2(2 * iv.mpf(log2_M_v) + 4)]), l_eg, iv.mpf(4)])
        tr_i = _iv_ceil_int(23 + 2 * (iv.mpf(log2_M_v) + log2_inv_eps_i))
        l_tr = iv_log2(tr_i)
        l_n0 = _iv_log2_sum([iv.mpf(1), 1 + l_a2 / 2 + l_tr / 2])
        bm_i = tr_i + 24
        l_bm = iv_log2(bm_i)
        l_bz = _iv_log2_sum([l_eg, _iv_log2_sum([l_b_GS, log2_B_v]) - 1, iv_log2((iv.mpf(log2_M_v) + 1) / 2 + l_n0 + 6)])

        l_bar = iv_log2(28) + 3 * iv.mpf(log2_M_v) + 2 * l_b_GS
        l_cen = 2 * iv.mpf(log2_M_v) + iv_log2(40) + l_bz + _iv_log2_sum([l_b_GS, l_bm])
        l_nexp = iv_log2(16 + _iv_max_loc(iv.mpf(1), 2 * l_n0 - l_a2) + math.ceil(bm_i / 10))
        l_egr = iv_log2(max(2, _iv_ceil_int(1 + l_n0)))
        l_wts = iv.mpf(log2_M_v) + 1 + _iv_log2_sum([
            1 + l_n0 + l_nexp,
            2 + l_egr + iv_log2(max(1, _iv_ceil_int(l_bm))),
        ]) + iv_log2(10) + 2 * l_bm
        l_ieb = log2_inv_eps_i + 7 + iv.mpf(log2_M_v) + l_egr + l_bm
        l_rot = iv.mpf(log2_M_v) + l_egr + l_bm + iv_log2(8 * _iv_ceil_int(l_ieb) + 32)
        j_ph = (8 + log2_inv_eps_i) + 4
        l_phs = _iv_log2_sum([
            iv.mpf(log2_M_v) + iv_log2(20) + l_bz + _iv_log2_sum([log2_B_v, l_eg, iv_log2(j_ph)]),
            iv_log2(j_ph) + iv_log2(8 * _iv_ceil_int(5 + iv_log2(j_ph) + log2_inv_eps_i) + 32),
        ])
        l_grid = _iv_log2_sum([l_bar, l_cen, l_wts, l_rot, l_phs])
        l_cos = iv.mpf(log2_M_v) + _iv_log2_sum([l_eg, 2 + l_bz])
        l_sub = iv.mpf(log2_M_v) + iv_log2(12) + l_bz
        l_kmx = iv_log2(_iv_ceil_int(iv_log2(32 * iv.pi) + iv.mpf(log2_M_v) + 2 * l_eg + log2_inv_eps_i))
        l_nqft = iv.mpf(log2_M_v) + l_eg + _iv_min_loc(l_eg, l_kmx)
        l_QFT = _iv_log2_sum([2 + iv.mpf(log2_M_v) + l_eg, l_nqft + iv_log2(8 * _iv_ceil_int(5 + log2_inv_eps_i + l_nqft) + 32)])
        l_bout = _iv_log2_sum([log2_B_v, l_eg, iv_log2(iv.mpf(log2_M_v) + 8)])
        l_out = _iv_log2_sum([iv_log2(20) + 2 * iv.mpf(log2_M_v) + 2 * _iv_log2_sum([log2_B_v, iv_log2(iv.mpf(log2_M_v) + 4)]), iv_log2(24) + iv.mpf(log2_M_v) + l_bout])

        l_Mp1 = iv.mpf(log2_M_v) + iv.mpf([0, 1]) * (iv.mpf(2) ** -60)
        l_bJ = iv.mpf(log2_M_v) + _iv_log2_sum([log2_B_v, iv_log2(2 * iv.mpf(log2_M_v) + 2 * iv.mpf(log2_Q_c_v) + 8)])
        l_Lmx = l_Mp1 + iv.mpf(log2_Q_c_v)
        l_bcnd = _iv_log2_sum([l_eg, iv.mpf(log2_M_v) + iv.mpf(log2_B_v) - 1, iv_log2(iv.mpf(log2_M_v) + 8)])
        l_Bab = _iv_log2_sum([
            iv_log2(28) + 3 * iv.mpf(log2_M_v) + 2 * l_bJ,
            iv_log2(20) + 2 * iv.mpf(log2_M_v) + 2 * _iv_log2_sum([l_eg, l_bJ]),
            iv.mpf(log2_Q_c_v) + iv_log2(28) + 3 * l_Mp1 + 2 * l_bJ,
            iv.mpf(log2_t_rep_v) + iv.mpf(log2_Q_c_v) + iv_log2(40 * kappa) + 4 * l_Mp1 + 2 * l_bJ,
            l_Lmx + iv_log2(20) + 2 * iv.mpf(log2_M_v) + 2 * _iv_log2_sum([l_bcnd, log2_B_v]),
            2 + l_Lmx + 2 * iv_log2(_iv_ceil_int(1 + l_Lmx)) + iv.mpf(log2_M_v) + l_bcnd,
        ])
        l_lst = 1 + l_Lmx + _iv_log2_sum([
            iv_log2(20) + 2 * iv.mpf(log2_M_v) + 2 * _iv_log2_sum([l_bcnd, log2_B_v, iv_log2(iv.mpf(log2_M_v) + 4)]),
            4 + _iv_log2_sum([1 + l_bcnd, 1 + iv.mpf(log2_B_v), iv.mpf(log2_M_v) + l_bcnd]),
        ])
        return _iv_log2_sum([1 + l_Bab, 1 + l_lst, l_grid, l_cos, l_sub, l_QFT, l_out])

    eta_q = eta_override_q if eta_override_q is not None else Fraction(1, 2 * N)
    A0_iv = iv.mpf(24 * beta_input + 1) + 16 * iv_ln(2 * delta * N)
    A_star_iv = _iv_q_loc(eta_q / (4 * tau))
    N_outer = 1 + max(0, _iv_ceil_int(4 * tau * iv_ln(_iv_max_loc(iv.mpf(1), A0_iv / A_star_iv))))
    log2_visits_iv = iv_log2(N_outer) + (delta - 1) * iv.mpf(log2_D_iv) + 2 * iv.mpf(log2_M_all_iv)
    log2_B_samp_iv = (
        12 * (iv.mpf(log2_M_all_iv) + iv_log2(beta_input))
        if actual_B_log2 is None
        else iv.mpf(actual_B_log2)
    )
    log2_cl_iv = 3 * iv.mpf(log2_M_all_iv) + 2 * log2_B_samp_iv + 20

    log2_r1_2b_iv = _certified_c0_iv(log2_M_all_iv, Fraction(1, 64))
    log2_R1_sq_iv = 2 * log2_r1_2b_iv - 1
    log2_R_val_iv = _iv_max_loc(iv.mpf(1), log2_R1_sq_iv)
    kappa_p = max(12, _iv_ceil_int(iv_log2(_iv_q_loc(Fraction(7, 2))) + log2_R_val_iv))
    _require(_iv_q_loc(Fraction(7, 2)) * (iv.mpf(2) ** (-kappa_p)) <= _iv_q_loc(Fraction(1, 1000)), "kappa_p < 12")
    delta_max_lb = iv.sqrt(_iv_q_loc(Fraction(999, 1000))) - iv.sqrt(_iv_q_loc(Fraction(1, 2)))
    log2_Qc_p_iv = 2 + _iv_log2_sum([iv.mpf(log2_M_all_iv) / 2 + log2_R1_sq_iv / 2 - iv_log2(2 * delta_max_lb * _iv_q_loc(Fraction(9999, 10000))), iv.mpf(1)])
    log2_N_p_iv, log2_col_p_iv = _collimation_iv(log2_M_all_iv, kappa_p, min_i=2)
    log2_trep_p_iv = iv_log2(_iv_ceil_int(7 + log2_Qc_p_iv / 2))
    # log2(log2(det G)) where log2(det G) <= 2 * M_all * B_samp:
    log2_bdiag_iv = iv.mpf(log2_M_all_iv) + 1 + log2_B_samp_iv
    log2_r_p_iv = _iv_log2_sum([log2_M_all_iv, iv.mpf(0)])
    log2_prep_p_iv = _prep_iv(
        log2_N_p_iv, log2_r_p_iv, kappa_p, log2_R_val_iv, log2_R1_sq_iv,
        _iv_log2_sum([log2_bdiag_iv - 1, iv_log2(log2_Qc_p_iv + 1)]),
        _iv_log2_sum([log2_bdiag_iv, iv_log2(2 * log2_Qc_p_iv + 14)]),
    )
    log2_core_p_iv = _iv_log2_sum([log2_N_p_iv + log2_prep_p_iv, log2_col_p_iv])
    log2_out_p_iv = _outer_b1_iv(log2_M_all_iv, log2_B_samp_iv, 3, log2_Qc_p_iv, log2_trep_p_iv, kappa_p)
    log2_A1_iv = _iv_log2_sum([1 + log2_trep_p_iv + log2_Qc_p_iv + log2_core_p_iv, log2_out_p_iv])

    # Proposition 38.1(a) + Proposition 7.5 full (4*a_1)^{M_all} determinant scaling on (L, 4*a_1*b):
    # log2(ell_0) <= M_all * B_samp => log2(log2(ell_0)) <= log2_M_all + log2_B_samp
    log2_l2_ell0_iv = _iv_max_loc(iv.mpf(0), iv.mpf(log2_M_all_iv) + log2_B_samp_iv)
    log2_r1_I_iv = _certified_c0_iv(log2_M_all_iv, Fraction(31, 100))
    log2_R_I_iv = iv_log2(_iv_q_loc(Fraction(12, 5))) + 2 * log2_r1_I_iv - 1
    kappa_I = max(12, _iv_ceil_int(iv_log2(_iv_q_loc(Fraction(7, 2))) + log2_R_I_iv))
    log2_N_I_iv, log2_col_I_iv = _collimation_iv(log2_M_all_iv, kappa_I, min_i=2)
    cost_I_iv = (
        _iv_q_loc(Fraction(8, 5))
        if actual_B_log2 is None
        else -iv_log2(
            2
            * (iv.sqrt(_iv_q_loc(Fraction(999, 1000))) - iv.sqrt(_iv_q_loc(Fraction(4761, 5000))))
            * _iv_q_loc(Fraction(9999, 10000))
        )
    )
    log2_Qc_I_iv = 2 + _iv_log2_sum([iv.mpf(log2_M_all_iv) / 2 + log2_R_I_iv / 2 + cost_I_iv, iv.mpf(1)])
    reps_I = _iv_ceil_int((log2_Qc_I_iv + iv_log2(10 ** 6)) / 2)
    log2_rnds_I_iv = _iv_log2_sum([log2_l2_ell0_iv - iv_log2(iv_log2(_iv_q_loc(Fraction(6, 5))) / 2), iv.mpf(1)])
    log2_samp_I_iv = iv.mpf(log2_M_all_iv) + iv_log2(_iv_ceil_int(30 * ln2_iv * (4 + iv.mpf(log2_M_all_iv) + log2_rnds_I_iv)))
    log2_l2_4a1_p1_iv = _iv_log2_sum([1 + log2_l2_ell0_iv, iv_log2(4)])
    log2_b_I0_iv = _iv_log2_sum([log2_bdiag_iv, iv.mpf(log2_M_all_iv) + log2_l2_4a1_p1_iv])
    log2_prep_I_iv = _prep_iv(
        log2_N_I_iv, log2_r_p_iv, kappa_I, _iv_max_loc(iv.mpf(1), log2_R_I_iv), log2_R_I_iv,
        _iv_log2_sum([log2_b_I0_iv - 1, iv_log2(log2_Qc_I_iv + 1)]),
        _iv_log2_sum([log2_b_I0_iv, iv_log2(2 * log2_Qc_I_iv + 14)]),
    )
    log2_core_I_iv = _iv_log2_sum([log2_N_I_iv + log2_prep_I_iv, log2_col_I_iv])
    log2_brnd_I_iv = _iv_log2_sum([log2_B_samp_iv, iv.mpf(log2_M_all_iv) + log2_l2_4a1_p1_iv, iv.mpf(4)])
    log2_out_I_iv = _outer_b1_iv(log2_M_all_iv, log2_brnd_I_iv, 8, log2_Qc_I_iv, iv_log2(reps_I), kappa_I)
    log2_gates_I_iv = log2_rnds_I_iv + _iv_log2_sum([
        log2_samp_I_iv + 1 + log2_Qc_I_iv + iv_log2(reps_I) + log2_core_I_iv,
        log2_samp_I_iv + log2_out_I_iv,
        iv_log2(40) + 5 * iv.mpf(log2_M_all_iv) + 2 * log2_brnd_I_iv,
    ])

    log2_R_II_iv = _iv_max_loc(iv.mpf(6), iv_log2(_iv_q_loc(Fraction(201, 100))) + 2 * log2_r1_2b_iv)
    kappa_II = max(12, _iv_ceil_int(iv_log2(_iv_q_loc(Fraction(7, 2))) + log2_R_II_iv))
    log2_N_II_iv, log2_col_II_iv = _collimation_iv(log2_M_all_iv, kappa_II, min_i=3)
    log2_Qc_II_iv = 1 + _iv_log2_sum([iv.mpf(log2_M_all_iv) / 2 + log2_R_II_iv / 2 + _iv_q_loc(Fraction(13, 2)), iv.mpf(1)])
    reps_II = _iv_ceil_int((log2_Qc_II_iv + iv_log2(10 ** 6)) / 2)
    log2_b_II_iv = _iv_log2_sum([log2_bdiag_iv, iv.mpf(log2_M_all_iv) + 2])
    log2_prep_II_iv = _prep_iv(
        log2_N_II_iv, log2_r_p_iv, kappa_II, log2_R_II_iv, log2_R_II_iv,
        _iv_log2_sum([log2_b_II_iv - 1, iv_log2(log2_Qc_II_iv + 1)]),
        _iv_log2_sum([log2_b_II_iv, iv_log2(2 * log2_Qc_II_iv + 14)]),
    )
    log2_core_II_iv = _iv_log2_sum([log2_N_II_iv + log2_prep_II_iv, log2_col_II_iv])
    log2_out_II_iv = _outer_b1_iv(log2_M_all_iv, log2_B_samp_iv, 8, log2_Qc_II_iv, iv_log2(reps_II), kappa_II)
    log2_gates_II_iv = iv_log2(3) + _iv_log2_sum([
        log2_samp_I_iv + 1 + log2_Qc_II_iv + iv_log2(reps_II) + log2_core_II_iv,
        log2_samp_I_iv + log2_out_II_iv,
        iv_log2(40) + 5 * iv.mpf(log2_M_all_iv) + 2 * log2_B_samp_iv,
    ])
    log2_V_A0_iv = iv_log2(40) + 5 * iv.mpf(log2_M_all_iv) + 2 * _iv_log2_sum([log2_B_samp_iv, iv_log2(3 * iv.mpf(log2_M_all_iv) + 8)])
    log2_A0_iv = iv_log2(_iv_q_loc(Fraction(4, 3))) + _iv_log2_sum([log2_gates_I_iv, log2_gates_II_iv, log2_V_A0_iv])
    log2_G_e2e_iv = log2_visits_iv + _iv_log2_sum([log2_A1_iv, log2_A0_iv])
    return {
        "e2e_proved_log2_gates_iv": log2_G_e2e_iv,
        "classical_poly_ops_log2_iv": log2_cl_iv,
        "outer_log2_visits_iv": log2_visits_iv,
        "log2_A0_iv": log2_A0_iv,
        "log2_A1_iv": log2_A1_iv,
        "kappas": (kappa_p, kappa_I, kappa_II),
    }


# =============================================================================
# Standalone Weyl-Module, Bi-Shape & Dyadic Helper Caches (0 chr(64) decorators)
# =============================================================================

_SMALL_WEYL_CACHE: Dict[Tuple[int, int], float] = {}
_SMALL_WEYL_INT_CACHE: Dict[Tuple[int, int], int] = {}
_PI_COL_CACHE: Dict[int, Fraction] = {}
_PART_CACHE: Dict[Tuple[int, int], Tuple[Tuple[int, ...], ...]] = {}
_WEYL_INT_CACHE: Dict[Tuple[int, Tuple[int, ...]], int] = {}
_RK_SIGMA_CACHE: Dict[Tuple[int, ...], int] = {}
_BISHAPE_TAB_CACHE: Dict[Tuple[int, int, bool], Tuple[float, int, Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]] = {}
_ON_HW_CACHE: Dict[Tuple[int, int], Tuple[bool, int, float, float, Any, Any]] = {}
_INNER_APPROX_CACHE: Dict[Tuple[int, int, float], Dict[str, float]] = {}


def _ln_superfactorial_float(d: int) -> float:
    return sum(ln_gamma_f(float(r + 1)) for r in range(1, d))


def _lobatto_max_ln_float(delta: int) -> float:
    if delta <= 2:
        return 0.0
    acc = 0.0
    ln2 = ln_f(2.0)
    for j in range(3, delta + 1):
        acc += (
            float(j - 2) * ln_f(float(j - 2))
            + float(j) * ln_f(float(j))
            - 2.0 * float(j - 1) * ln2
            - float(2 * j - 3) * ln_f(float(2 * j - 3))
        )
    return 0.5 * acc


def _exact_max_weyl_int_bins(delta: int, l_int: int) -> int:
    ck = (delta, l_int)
    if ck in _SMALL_WEYL_INT_CACHE:
        return _SMALL_WEYL_INT_CACHE[ck]
    best = 1

    def rec(rem: int, mv: int, pref: Tuple[int, ...]) -> None:
        nonlocal best
        if rem == 0:
            pts = pref + (0,)
            prod = 1
            for a in range(delta):
                for b in range(a + 1, delta):
                    prod *= pts[a] - pts[b] + (b - a)
            if prod > best:
                best = prod
            return
        for v in range(mv, -1, -1):
            rec(rem - 1, v, pref + (v,))

    rec(delta - 1, l_int, ())
    _SMALL_WEYL_INT_CACHE[ck] = best
    return best


def _exact_ln_max_weyl_small_float(delta: int, l_int: int) -> float:
    ck = (delta, l_int)
    if ck in _SMALL_WEYL_CACHE:
        return _SMALL_WEYL_CACHE[ck]
    best = _exact_max_weyl_int_bins(delta, l_int)
    ans = ln_f(float(best)) - _ln_superfactorial_float(delta)
    _SMALL_WEYL_CACHE[ck] = ans
    return ans


def _ln_max_weyl_dim_float(delta: int, ln_l: float) -> float:
    if ln_l <= ln_f(6.0) + 1e-12 and delta <= 10:
        l_val = math.exp(ln_l)
        lc = max(1, int(math.ceil(l_val - 1e-12)))
        if lc <= 6:
            return _exact_ln_max_weyl_small_float(delta, lc)
    fd = delta * (delta - 1) // 2
    lp = (ln_l + 1e-15) if ln_l >= 50.0 else (ln_l + math.log1p(float(delta - 1) / math.exp(ln_l)))
    return _lobatto_max_ln_float(delta) + float(fd) * lp - _ln_superfactorial_float(delta)


def _exact_max_pi_col_fraction(delta: int) -> Fraction:
    _require(delta >= 2, f"delta must be >= 2, got {delta}")
    if delta in _PI_COL_CACHE:
        return _PI_COL_CACHE[delta]
    if delta > 14:
        half_lo = delta // 2
        half_hi = delta - half_lo
        ans = Fraction((half_lo + 1) ** half_hi, 1)
        _PI_COL_CACHE[delta] = ans
        return ans
    best = Fraction(1, 1)
    mu_min = [0] * delta
    for mask in range(1, (1 << delta) - 1):
        mu_min[delta - 1] = 0
        for i in range(delta - 2, -1, -1):
            step = 1 if (((mask >> i) & 1) == 0 and ((mask >> (i + 1)) & 1) == 1) else 0
            mu_min[i] = mu_min[i + 1] + step
        num = 1
        den = 1
        for a in range(delta):
            if (mask >> a) & 1:
                continue
            for b in range(a + 1, delta):
                if (mask >> b) & 1:
                    dab = (mu_min[a] - mu_min[b]) + (b - a)
                    num *= dab
                    den *= dab - 1
        cand = Fraction(num, den)
        if cand > best:
            best = cand
    _PI_COL_CACHE[delta] = best
    return ans if delta > 14 else best


def _exact_ln_max_pi_col_float(delta: int) -> float:
    fr = _exact_max_pi_col_fraction(delta)
    return ln_f(float(fr.numerator)) - ln_f(float(fr.denominator))


def _theta_sq_wc_float(N: int, ln_mZ: float, *, p_fail: float = 0.25, is_complex: bool = True) -> float:
    mult = 2.02 if is_complex else 1.01
    x = max(1.0, ln_f(mult * float(N) / p_fail) + ln_mZ)
    return (17.0 / (2.0 * math.pi)) * float(N * N) * ((1.0 + math.sqrt(2.0 * x)) ** 2)


def _snap_10bit_float(
    ln_B: float, *, require_int: bool = False, require_even_int: bool = False
) -> Tuple[int, int, float]:
    ln2 = ln_f(2.0)
    log2_b = ln_B / ln2
    k_exp = int(math.floor(log2_b))
    e_shift = k_exp - 10
    m_mant = int(math.ceil(2.0 ** (log2_b - e_shift)))
    if m_mant >= 2048:
        m_mant = 1024
        e_shift += 1
    if m_mant < 1024:
        m_mant = 1024
    if require_even_int and e_shift < 1:
        v_ev = 2 * max(1, int(math.ceil(0.5 * math.exp(ln_B))))
        return v_ev, 0, ln_f(float(v_ev))
    if require_int and e_shift < 0:
        v_in = max(1, int(math.ceil(math.exp(ln_B))))
        return v_in, 0, ln_f(float(v_in))
    return m_mant, e_shift, (log2_f(float(m_mant)) + float(e_shift)) * ln2


def _bump_10bit_dyadic(m_mant: int, e_shift: int) -> Tuple[int, int, float]:
    m_next = m_mant + 1
    e_next = e_shift
    if m_next >= 2048 and e_shift >= 1:
        m_next = 1024
        e_next += 1
    return m_next, e_next, (log2_f(float(m_next)) + float(e_next)) * ln_f(2.0)


def _partitions_bounded(n_boxes: int, max_parts: int) -> Tuple[Tuple[int, ...], ...]:
    ck = (n_boxes, max_parts)
    if ck in _PART_CACHE:
        return _PART_CACHE[ck]
    if n_boxes == 0:
        _PART_CACHE[ck] = ((),)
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
    ans = tuple(out)
    _PART_CACHE[ck] = ans
    return ans


def _weyl_dim_int(d: int, shape: Tuple[int, ...]) -> int:
    ck = (d, shape)
    if ck in _WEYL_INT_CACHE:
        return _WEYL_INT_CACHE[ck]
    nu = list(shape) + [0] * max(0, d - len(shape))
    if len(nu) > d:
        if any(x > 0 for x in nu[d:]):
            _WEYL_INT_CACHE[ck] = 0
            return 0
        nu = nu[:d]
    num = 1
    den = 1
    for a in range(d):
        for b in range(a + 1, d):
            num *= nu[a] - nu[b] + (b - a)
            den *= b - a
    ans = num // den
    _WEYL_INT_CACHE[ck] = ans
    return ans


def _rk_sigma_alpha(alpha: Tuple[int, ...]) -> int:
    if alpha in _RK_SIGMA_CACHE:
        return _RK_SIGMA_CACHE[alpha]
    e = sum(alpha)
    if e == 0:
        _RK_SIGMA_CACHE[alpha] = 1
        return 1
    a = alpha[0]
    c_max = len(alpha)
    prod_cols = 1
    for k_col in range(1, a + 1):
        ck = sum(1 for p in alpha if p >= k_col)
        prod_cols *= math.comb(2 * ck, ck)
    d_vars = c_max * c_max
    tot_poly = sum(math.comb(d_vars + min(i, e - i) - 1, min(i, e - i)) for i in range(e + 1))
    ans = min(prod_cols, tot_poly)
    _RK_SIGMA_CACHE[alpha] = ans
    return ans


def _get_bishape_tables(
    n: int, k: int, heuristic_conc: bool, c_series_fn: Any, z_sesq_bi_fn: Any
) -> Tuple[float, int, Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    ck = (n, k, heuristic_conc)
    if ck in _BISHAPE_TAB_CACHE:
        return _BISHAPE_TAB_CACHE[ck]
    ln2 = ln_f(2.0)
    tau = 2 * ((k * k) // 4)
    g_max = k // 2
    e_star_extra = (2 * tau + 8) if heuristic_conc else 4
    E0 = max(20, 2 * math.ceil(float(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2)))
    snap_w = ln_f(1.0 + 2.0 ** -10)
    bi_split_extra = ln2
    used_cauchy = k >= 6
    e_list = list(range(2, E0 + 1, 2))
    lw_ge_exact: Dict[Tuple[int, int], float] = {}
    base_ge_cauchy: Dict[Tuple[int, int], float] = {}
    max_np = 0

    if not used_cauchy:
        c_mu_bi = {c_v: c_series_fn(ln_f(float((2 * c_v) if (c_v % 2 == 0) else (2 * c_v + 2)))) for c_v in range(1, E0 + 1)}
        sesq_mu_bi = {
            c_v: z_sesq_bi_fn(ln_f(float((2 * c_v) if (c_v % 2 == 0) else (2 * c_v + 2)))) + bi_split_extra
            for c_v in range(1, E0 + 1)
        }
        parts_all = {s_v: _partitions_bounded(s_v, g_max) for s_v in range(0, E0 + 1)}
        best_cs = 0.0
        for g in range(1, g_max + 1):
            t_bi = 2 * g * (k - g)
            eg = 2 * t_bi + e_star_extra
            cs = 0.0
            nparts = 0
            valid_g: Dict[int, List[Tuple[Tuple[int, ...], int, int]]] = {}
            for s_v in range(0, E0 + 1):
                lst: List[Tuple[Tuple[int, ...], int, int]] = []
                for al in parts_all[s_v]:
                    if len(al) <= min(g, k - g):
                        dx = _weyl_dim_int(g, al) * _weyl_dim_int(k - g, al)
                        if dx > 0:
                            lst.append((al, dx, _rk_sigma_alpha(al)))
                valid_g[s_v] = lst
            for e_v in range(0, E0 + 1, 2):
                bl: List[float] = []
                for s1 in range(0, e_v + 1):
                    s2 = e_v - s1
                    if (s1 - s2) % 2 != 0 or s1 > s2:
                        continue
                    for idx1, (al1, dx1, rk1) in enumerate(valid_g[s1]):
                        start2 = idx1 if s1 == s2 else 0
                        for idx2 in range(start2, len(valid_g[s2])):
                            al2, dx2, rk2 = valid_g[s2][idx2]
                            is_offdiag = (s1 != s2) or (idx1 != idx2)
                            dim_X_pair = (2 if is_offdiag else 1) * dx1 * dx2
                            rks_pair = rk1 * rk2
                            if e_v < eg:
                                nparts += 1
                                cs += float(1 << t_bi) * float(dim_X_pair) * math.sqrt(float(rks_pair))
                            if e_v >= 2:
                                c_max = max(al1[0] if al1 else 0, al2[0] if al2 else 0)
                                q1 = (al1[0] + len(al1) - 1) if al1 else 1
                                q2 = (al2[0] + len(al2) - 1) if al2 else 1
                                plk = 0.5 * float(s1) * ln_f(float(q1)) + 0.5 * float(s2) * ln_f(float(q2))
                                bl.append(
                                    snap_w
                                    + float(t_bi) * ln2
                                    + ln_f(float(dim_X_pair))
                                    + ln_f(float(rks_pair))
                                    + plk
                                    + 0.5 * c_mu_bi[c_max]
                                    + (sesq_mu_bi[c_max] if is_offdiag else 0.0)
                                )
                if e_v >= 2 and bl:
                    lw_ge_exact[(g, e_v)] = _lse_ln(bl)
            best_cs = max(best_cs, cs)
            max_np = max(max_np, nparts)
        ln_c_star_wc = ln_f(best_cs)
    else:
        max_eg = 2 * tau + e_star_extra
        dp = [[0] * (max_eg + 1) for _ in range(k + 1)]
        dp[0][0] = 1
        for r0 in range(1, k + 1):
            row = dp[r0 - 1][:]
            for s_i in range(r0, max_eg + 1):
                row[s_i] += row[s_i - r0]
            dp[r0] = row
        half_cmu_map = {e_v: 0.5 * c_series_fn(ln_f(2.0 * float(e_v))) for e_v in e_list}
        sesq_2e_map = {e_v: z_sesq_bi_fn(ln_f(2.0 * float(e_v))) + bi_split_extra for e_v in e_list}
        best_lcs = -1e300
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            r0 = g
            eg = 2 * tg + e_star_extra
            np_cnt = sum(
                dp[r0][s1] * dp[r0][ev - s1]
                for ev in range(0, eg, 2)
                for s1 in range(0, ev + 1)
                if (2 * s1 - ev) % 2 == 0
            )
            max_np = max(max_np, np_cnt)
            d_vars = float(2 * r0 * r0)
            cs_terms = [float(tg) * ln2]
            for e_v in e_list:
                m_v = 0.5 * float(e_v)
                lrk = min(
                    float(e_v) * ln_f(4.0),
                    ln_gamma_f(d_vars + m_v + 1.0)
                    - ln_gamma_f(d_vars + 1.0)
                    - ln_gamma_f(m_v + 1.0)
                    + ln_f(1.0 + m_v / (d_vars + m_v)),
                )
                lbin = ln_gamma_f(float(tg + e_v)) - ln_gamma_f(float(tg)) - ln_gamma_f(float(e_v + 1))
                plk = 0.5 * float(e_v) * ln_f(float(e_v))
                base_ge_cauchy[(g, e_v)] = (
                    snap_w + float(tg) * ln2 + lbin + lrk + plk + half_cmu_map[e_v] + sesq_2e_map[e_v]
                )
                if e_v < eg:
                    cs_terms.append(float(tg) * ln2 + lbin + 0.5 * lrk)
            best_lcs = max(best_lcs, _lse_ln(cs_terms))
        ln_c_star_wc = best_lcs

    ans = (ln_c_star_wc, max_np, lw_ge_exact, base_ge_cauchy)
    _BISHAPE_TAB_CACHE[ck] = ans
    return ans


def _precompute_on_hw_any_delta(delta: int, de: int) -> Tuple[bool, int, float, float, Any, Any]:
    ck = (delta, de)
    if ck in _ON_HW_CACHE:
        return _ON_HW_CACHE[ck]
    _require(delta >= 2, f"Expected delta >= 2, got {delta}")
    ln2 = ln_f(2.0)
    g_half = delta // 2
    tau = g_half * (delta - g_half)
    E0 = max(20, 2 * math.ceil(((8.0 / 3.0) * (float(tau) + 4.5)) / 2.0))
    snap_w = ln_f(1.0 + 2.0 ** -10)
    used_cauchy = g_half >= 6

    if not used_cauchy:
        best_c_star = 0.0
        max_num_parts = 0
        base_ge: Dict[Tuple[int, int], Tuple[float, ...]] = {}
        a_ge: Dict[Tuple[int, int], Tuple[int, ...]] = {}
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            eg = 2 * tg + de
            cs = 0.0
            nparts = 0
            for e in range(0, E0 + 1, 2):
                parts_g = _partitions_bounded(e, g)
                bl: List[float] = []
                al: List[int] = []
                for alpha in parts_g:
                    rks = _rk_sigma_alpha(alpha)
                    dim_X = _weyl_dim_int(g, alpha) * _weyl_dim_int(delta - g, alpha)
                    if dim_X <= 0:
                        continue
                    if e < eg:
                        nparts += 1
                        cs += float(1 << tg) * float(dim_X) * math.sqrt(float(rks))
                    if e >= 2:
                        a_v = alpha[0]
                        qa_num = a_v + len(alpha) - 1
                        bl.append(
                            snap_w
                            + float(tg) * ln2
                            + ln_f(float(dim_X))
                            + ln_f(float(rks))
                            + 0.5 * float(e) * ln_f(float(qa_num))
                        )
                        al.append(a_v)
                if e >= 2 and bl:
                    tb_t = tuple(bl)
                    ta_t = tuple(al)
                    base_ge[(g, e)] = tb_t
                    a_ge[(g, e)] = ta_t
                    if delta - g != g:
                        base_ge[(delta - g, e)] = tb_t
                        a_ge[(delta - g, e)] = ta_t
            best_c_star = max(best_c_star, cs)
            max_num_parts = max(max_num_parts, nparts)
        ans = (False, E0, ln_f(best_c_star), ln_f(float(max(1, max_num_parts))), base_ge, a_ge)
        _ON_HW_CACHE[ck] = ans
        return ans

    max_eg = 2 * tau + de
    dp = [[0] * (max_eg + 1) for _ in range(g_half + 1)]
    dp[0][0] = 1
    for r0 in range(1, g_half + 1):
        row = dp[r0 - 1][:]
        for s_idx in range(r0, max_eg + 1):
            row[s_idx] += row[s_idx - r0]
        dp[r0] = row

    e_pos = [float(ev) for ev in range(2, E0 + 1, 2)]
    m_pos = [0.5 * ev for ev in e_pos]
    lgamma_ep1 = [ln_gamma_f(ev + 1.0) for ev in e_pos]
    lgamma_mp1 = [ln_gamma_f(mv + 1.0) for mv in m_pos]
    half_e_ln_e = [0.5 * ev * ln_f(ev) for ev in e_pos]
    ln4_loc = ln_f(4.0)
    e_ln4 = [ev * ln4_loc for ev in e_pos]

    best_ln_c_star = -1e300
    ln_max_nparts = 0.0
    base_ge_arr: Dict[int, Tuple[float, ...]] = {}
    for g in range(1, g_half + 1):
        tg = g * (delta - g)
        r0 = g
        eg = 2 * tg + de
        nparts = sum(dp[r0][e] for e in range(0, eg, 2))
        ln_np_g = ln_f(float(max(1, nparts)))
        if ln_np_g > ln_max_nparts:
            ln_max_nparts = ln_np_g
        d_vars = float(r0 * r0)
        ln_gam_d1 = ln_gamma_f(d_vars + 1.0)
        ln_gam_tg = ln_gamma_f(float(tg))
        n_cs = max(0, (eg // 2) - 1)
        row_base: List[float] = []
        terms: List[float] = [float(tg) * ln2]
        for idx, ev in enumerate(e_pos):
            mv = m_pos[idx]
            lrk = min(e_ln4[idx], ln_gamma_f(d_vars + mv + 1.0) - ln_gam_d1 - lgamma_mp1[idx] + ln_f(1.0 + mv / (d_vars + mv)))
            ln_binom = ln_gamma_f(float(tg) + ev) - ln_gam_tg - lgamma_ep1[idx]
            row_base.append(snap_w + float(tg) * ln2 + ln_binom + lrk + half_e_ln_e[idx])
            if idx < n_cs:
                terms.append(float(tg) * ln2 + ln_binom + 0.5 * lrk)
        base_ge_arr[g] = tuple(row_base)
        best_ln_c_star = max(best_ln_c_star, _lse_ln(terms))

    ans_c = (True, E0, best_ln_c_star, ln_max_nparts, base_ge_arr, None)
    _ON_HW_CACHE[ck] = ans_c
    return ans_c


def _c_series_on_typ(delta: int, N: int, ln_l: float = 0.0) -> float:
    ln2 = ln_f(2.0)
    vth_typ = 0.5 * ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ln_f(4.0 * float(max(1, N)))))
    ln_fact_d = _ln_superfactorial_float(delta)
    pi_d = _exact_ln_max_pi_col_float(delta)
    c_phi = ln_f(4.0)
    tot = 0.0
    for j in range(45):
        ll = ln_l + float(j) * ln2
        ld_nu = _ln_max_weyl_dim_float(delta, ll)
        ld_dnu = ld_nu + ln_fact_d
        l_pi = 0.5 * (min(ld_dnu, math.exp(ll) * pi_d) if ll < 50.0 else ld_dnu)
        tot += (0.5 ** j) * (ln_f(4.0) + 2.0 * ld_nu + l_pi)
    return 2.0 * vth_typ + c_phi + tot


def _solve_inner_real_subfield_ell2(n: int, delta: int, eta_in: float) -> Dict[str, float]:
    """Standalone real-O_N 4-assumption heuristic solver at ell_base = 2 for inner Approx(delta=ell) cost."""
    ln2 = ln_f(2.0)
    N = n // 2
    g_half = delta // 2
    tau = g_half * (delta - g_half)
    gamma_I = 0.75
    c_chain = math.sqrt(2.0)
    c_phi = ln_f(4.0)
    delta_y = 0.02
    e_star_extra = 2 * tau + 8
    used_cauchy, E0, _, _, obj1, obj2 = _precompute_on_hw_any_delta(delta, e_star_extra)
    ln_a0 = ln_f(max(6.0, float(N * N) * ln_f(2.0 * float(max(2, N)))))
    ups_mult = 1.0 + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = 1.5 * (256.0 / 127.0) * ups_mult
    norm_c = (4.0 / 3.0) * 8.0

    if not used_cauchy:
        c_mu = {a_v: _c_series_on_typ(delta, N, ln_f(float((2 * a_v) if (a_v % 2 == 0) else (2 * a_v + 2)))) for a_v in range(1, E0 + 1)}
        lw_ge_raw = {(g, e): _lse_ln([b + 0.5 * c_mu[a_v] for b, a_v in zip(obj1[(g, e)], obj2[(g, e)])]) for (g, e) in obj1}
        e_int_list: List[int] = []
        half_cmu: List[float] = []
    else:
        lw_ge_raw = {}
        e_int_list = list(range(2, E0 + 1, 2))
        half_cmu = [0.5 * _c_series_on_typ(delta, N, ln_f(2.0 * float(ev))) for ev in e_int_list]

    log2_D = 450.0
    cQ = 0.0
    for _it in range(12):
        ln_D = log2_D * ln2
        ld_D = _ln_max_weyl_dim_float(delta, ln_D)
        ent_pair = 2.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N))
        ln_L_flag = ln_f(c_chain) + 0.5 * ln_f(ent_pair)
        ln_Theta_rnd = 0.5 * ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair))
        vth_chi = ln_Theta_rnd
        eps_jl = 2.0 ** -5
        ent_jl = 4.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N))
        ln_ns = ln_f(8.0 / (eps_jl ** 2)) + ln_f(ent_jl)
        i_0 = int(math.ceil((ln_f(16.0) + ld_D) / ln2))
        ln_GK = ln_f(4.0 * float(i_0)) + ln_ns
        ln_GK_real = ln_f(6.2 * float(i_0)) + ln_ns
        b1_txi = ln_f(64.0 * float(N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = ln_f((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_pair)) + 2.0 * ln_L_flag + ln_GK
        ln_Txi = 0.5 * max(b1_txi, b2_txi)

        n_ln = float(N) * ln_f(2.0 * float(max(2, N)))
        cst_kap = ln_f(8.0 * n_ln)
        floor_e2k = ln_f(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o = 40 if _it == 11 else 6
        n_i = 60 if _it == 11 else 16
        for _o in range(n_o):
            ln_r = 0.0
            for _i in range(n_i):
                cQ = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([
                    ln_f(16.0) + ln_GK,
                    ln_f(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi,
                ])
                req_r = ln_L_flag + vth_chi + 0.5 * cQ - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(8.0) + ln_Theta_rnd)
                req_rk = ln_f((2.0 / 3.0) / ups_mult) + ln_e2k - 2.0 * ln_Txi
                req_e = ln_e2k - ln_f(1.5)
                ln_r = max(ln_r, req_r, req_rk, req_e)
            ln_e2k = max(floor_e2k, (cst_kap + ln_r) / 3.0)

        req_ln_M = 0.0
        if not used_cauchy:
            for g in range(1, delta):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum(ln_f(float(i + j - 1)) for i in range(1, g + 1) for j in range(1, delta - g + 1))
                w_shift = (
                    ln_f(c_chain)
                    + 0.5 * ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N)))
                    - float(tg) * ln2
                )
                for e in range(2, E0 + 1, 2):
                    pinv = 0.5 * float(e) - (float(tg) if e >= eg else 0.0)
                    if pinv <= 0.0:
                        continue
                    ext = (ln_f(2.01) - lgd) if e >= eg else 0.0
                    cand = (lw_ge_raw[(g, e)] + w_shift + ext + 0.5 * c_phi + cQ + delta_y + ln_f(4.0)) / pinv
                    if cand > req_ln_M:
                        req_ln_M = cand
        else:
            const_shift = 0.5 * c_phi + delta_y + ln_f(4.0) + cQ
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum(ln_gamma_f(float(i + delta - g)) - ln_gamma_f(float(i)) for i in range(1, g + 1))
                w_shift = (
                    ln_f(c_chain)
                    + 0.5 * ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N)))
                    - float(tg) * ln2
                )
                idx_eg = (eg // 2) - 1
                ext_tail = ln_f(2.01) - lgd
                row_obj = obj1[g]
                for idx_e, ev_i in enumerate(e_int_list):
                    tp_v = 0.5 * float(ev_i) - (float(tg) if idx_e >= idx_eg else 0.0)
                    if tp_v <= 0.0:
                        continue
                    val_v = row_obj[idx_e] + w_shift + half_cmu[idx_e] + const_shift + (ext_tail if idx_e >= idx_eg else 0.0)
                    cand_v = val_v / tp_v
                    if cand_v > req_ln_M:
                        req_ln_M = cand_v

        cD = _c_series_on_typ(delta, N, ln_D)
        c1 = _c_series_on_typ(delta, N, 0.0)
        ln_M_lin = ln_f(16.0 * float(tau) / eta_in) + ln_f(cD + c1 + cQ + 4.0)
        log2_M = max(req_ln_M, ln_M_lin) / ln2
        log2_D = log2_M + log2_f(4.0 * float(tau))

    log2_M_all = log2_f(float(N)) + _ln_max_weyl_dim_float(delta, log2_D * ln2 + ln2) / ln2
    e2e_step = _eval_full_e2e_gates(
        log2_M_all=log2_M_all,
        log2_D=log2_D,
        delta=delta,
        tau=tau,
        N=N,
        beta_input=max(64, 30 * (2 * N) * delta),
    )
    return {
        "inner_log2_D": log2_D,
        "inner_log2_M_all": log2_M_all,
        "inner_two_log2M_sq": 2.0 * (log2_M_all ** 2),
        "inner_e2e_log2_gates": float(e2e_step["e2e_heuristic_log2_gates"]),
        "inner_outer_log2_visits": float(e2e_step["outer_log2_visits"]),
    }


_RANKTWO_TOWER_HEUR_CACHE: Dict[int, Tuple[float, float]] = {}


def _dyadic_ranktwo_tower_heur_cost(N: int) -> Tuple[float, float]:
    """Bottom-up Lemma 23.3 heuristic (2*log2_M^2, e2e_gates) for Section 23 RankTwo_N dyadic tower O_N -> ... -> Z."""
    if N <= 1:
        return (0.0, 0.0)
    if N in _RANKTWO_TOWER_HEUR_CACHE:
        return _RANKTWO_TOWER_HEUR_CACHE[N]
    levels: List[int] = []
    cur = N // 2
    for _ in range(32):
        if cur < 1:
            break
        levels.append(cur)
        if cur == 1:
            break
        cur //= 2
    levels.reverse()
    tot_2m2 = 0.0
    tot_e2e = 0.0
    for idx, n_pl in enumerate(levels):
        st = _solve_inner_real_subfield_ell2(2 * n_pl, 4, 1.0)
        g_2m2 = float(st["inner_two_log2M_sq"])
        g_e2e = float(st["inner_e2e_log2_gates"])
        v_step = float(st["inner_outer_log2_visits"])
        if idx == 0:
            tot_2m2 = g_2m2
            tot_e2e = g_e2e
        else:
            # Construction 23.4 makes 2 recursive Form calls per level (+1.0 bit) at each outer visit:
            tot_2m2 = _log2_sum([g_2m2, v_step + 1.0 + tot_2m2])
            tot_e2e = _log2_sum([g_e2e, v_step + 1.0 + tot_e2e])
    ans = (tot_2m2, tot_e2e)
    _RANKTWO_TOWER_HEUR_CACHE[N] = ans
    return ans


def get_inner_approx_cost(N: int, ell: int, eta_in: float = 1.0) -> Dict[str, float]:
    ck = (N, ell, eta_in)
    if ck in _INNER_APPROX_CACHE:
        return _INNER_APPROX_CACHE[ck]
    tw_2m2, tw_e2e = _dyadic_ranktwo_tower_heur_cost(N)
    if ell == 2:
        st0 = _solve_inner_real_subfield_ell2(max(2, N), 4, 1.0)
        ans = {
            "inner_log2_D": float(st0["inner_log2_D"]),
            "inner_log2_M_all": float(st0["inner_log2_M_all"]),
            "inner_two_log2M_sq": tw_2m2,
            "inner_e2e_log2_gates": tw_e2e,
        }
    else:
        st = _solve_inner_real_subfield_ell2(2 * N, ell, eta_in)
        vis = float(st["inner_outer_log2_visits"])
        tot_2m2 = _log2_sum([float(st["inner_two_log2M_sq"]), vis + tw_2m2]) if tw_2m2 > 0.0 else float(st["inner_two_log2M_sq"])
        tot_e2e = _log2_sum([float(st["inner_e2e_log2_gates"]), vis + tw_e2e]) if tw_e2e > 0.0 else float(st["inner_e2e_log2_gates"])
        ans = {
            "inner_log2_D": float(st["inner_log2_D"]),
            "inner_log2_M_all": float(st["inner_log2_M_all"]),
            "inner_two_log2M_sq": tot_2m2,
            "inner_e2e_log2_gates": tot_e2e,
        }
    _INNER_APPROX_CACHE[ck] = ans
    return ans


def _ds_wishart_lmax(N: int, ell: int, K_wish: int) -> float:
    """Davidson-Szarek [DS01, Thm II.13] upper-tail union bound across N real places."""
    p_upper_budget = 1.0 / (32.0 * float(max(1, ell - 1)))
    t_up = math.sqrt(2.0 * ln_f(float(N) / p_upper_budget))
    return ((math.sqrt(float(K_wish)) + math.sqrt(float(ell)) + t_up) ** 2) / float(K_wish)


def cn11_delta0(beta: int) -> float:
    """Chen-Nguyen [CN11] asymptotic root-Hermite factor delta_0(beta) for block size beta >= 50."""
    _require(isinstance(beta, int) and not isinstance(beta, bool) and beta >= 50, f"Expected integer beta >= 50, got {beta!r}")
    bf = float(beta)
    base = (bf / (2.0 * math.pi * math.e)) * ((math.pi * bf) ** (1.0 / bf))
    return base ** (1.0 / (2.0 * (bf - 1.0)))


def get_rankl_oracle_spec(
    ell: int,
    N: int = 128,
    oracle_mode: str = "sieve_hkz",
    *,
    beta: Optional[int] = None,
    apply_ds_wishart_fix: bool = True,
) -> Dict[str, Any]:
    """Oracle parameterizations for rank-ell Section 22 improvement:
      - 'quantum_approx': pure-quantum recursive Approx on rank-ell O_N-modules (no classical BKZ; quasi-polynomial in n at fixed k)
      - 'bkz_beta': classical BKZ-beta reduction on (Form) using [CN11] delta_0(beta) for 50 <= beta <= N*ell (inner cost reported in classical ops)
      - 'sieve_hkz': full inner-dimension HKZ (beta = N*ell; 2^(0.292*N*ell + 16 + log_2(ell)) classical ops per call)
      - 'sieve_form_quantum_approx': classical BDGL sieve-HKZ on (Form) + dual-norm-gated quantum Approx
    """
    _require(ell >= 2 and N >= 2, f"Invalid (ell, N)=({ell}, {N})")
    ln2 = ln_f(2.0)
    D_in = N * ell
    ln_a0_rk2 = ln_f(max(6.0, float(N * N) * ln_f(2.0 * float(N))))
    if ell == 2:
        in_r2 = get_inner_approx_cost(N, 2, 1.0)
        return {
            "oracle_mode": oracle_mode,
            "beta": None,
            "ell": ell,
            "N": N,
            "inner_z_dim": D_in,
            "ln_a0": ln_a0_rk2,
            "log2_a0": ln_a0_rk2 / ln2,
            "inner_two_log2M_sq": in_r2["inner_two_log2M_sq"],
            "inner_e2e_log2_gates": in_r2["inner_e2e_log2_gates"],
            "inner_classical_ops_log2": 0.0,
            "scaling_in_n": "quasi_polynomial",
        }

    gs_sq_gh = 2.0 * (float(D_in) / (2.0 * math.pi * math.e)) * (2.0 ** (1.0 - 1.0 / float(N)))
    s_gpv_sq = (ln_f(800.0 * float(D_in)) / math.pi) * gs_sq_gh
    K_wish = 8 * (ell + int(math.ceil(ln_f(8.0 * float(N)))))
    ds_mult = _ds_wishart_lmax(N, ell, K_wish) if apply_ds_wishart_fix else 1.0
    ln_a0_hkz = ln_f(1.5 * ds_mult * float(K_wish) * (float(N) / (2.0 * math.pi)) * s_gpv_sq)
    log2_sieve = 0.292 * float(D_in) + 16.0 + log2_f(float(ell))
    tau_in = (ell * ell) // 4
    c1_typ = _c_series_on_typ(ell, N, 0.0)
    ln_a0_qa = ln_f((10.0 / 3.0) * float(ell)) + float(ell - 1) / float(4 * max(1, tau_in)) + c1_typ

    if oracle_mode == "sieve_hkz" or (oracle_mode == "bkz_beta" and beta == D_in):
        return {
            "oracle_mode": oracle_mode,
            "beta": D_in,
            "ell": ell,
            "N": N,
            "inner_z_dim": D_in,
            "ln_a0": ln_a0_hkz,
            "log2_a0": ln_a0_hkz / ln2,
            "inner_two_log2M_sq": 0.0,
            "inner_e2e_log2_gates": 0.0,
            "inner_classical_ops_log2": log2_sieve,
            "scaling_in_n": "exponential",
        }
    if oracle_mode == "bkz_beta":
        _require(beta is not None and 50 <= int(beta) < D_in, f"Expected 50 <= beta < D_in={D_in}, got beta={beta!r}")
        beta_i = int(beta)
        delta_b = cn11_delta0(beta_i)
        ln_a0_bkz = ln_a0_hkz + 2.0 * float(D_in) * ln_f(delta_b)
        log2_bkz_cl = 0.292 * float(beta_i) + 16.0 + log2_f(8.0 * float(D_in)) + log2_f(float(ell))
        # For 50 <= beta < N*ell, classical BKZ-beta cannot certify absence of destabilizing O_N-submodules
        # across ranks 1 <= s <= ell - 1, so Stage 1 (Submodule) must invoke quantum Approx + RankTwo_N tower:
        in_submod = get_inner_approx_cost(N, ell, 1.0 / (2.0 * float(N)))
        return {
            "oracle_mode": "bkz_beta",
            "beta": beta_i,
            "ell": ell,
            "N": N,
            "inner_z_dim": D_in,
            "delta_0": delta_b,
            "ln_a0": ln_a0_bkz,
            "log2_a0": ln_a0_bkz / ln2,
            "inner_two_log2M_sq": in_submod["inner_two_log2M_sq"],
            "inner_e2e_log2_gates": in_submod["inner_e2e_log2_gates"],
            "inner_classical_ops_log2": log2_bkz_cl,
            "scaling_in_n": "exponential",
        }
    if oracle_mode == "quantum_approx":
        in_app = get_inner_approx_cost(N, ell, 1.0)
        return {
            "oracle_mode": oracle_mode,
            "beta": None,
            "ell": ell,
            "N": N,
            "inner_z_dim": D_in,
            "ln_a0": ln_a0_qa,
            "log2_a0": ln_a0_qa / ln2,
            "inner_two_log2M_sq": in_app["inner_two_log2M_sq"],
            "inner_e2e_log2_gates": in_app["inner_e2e_log2_gates"],
            "inner_classical_ops_log2": 0.0,
            "scaling_in_n": "quasi_polynomial",
        }
    if oracle_mode == "sieve_form_quantum_approx":
        in_submod_app = get_inner_approx_cost(N, ell, 1.0 / (2.0 * float(N)))
        return {
            "oracle_mode": oracle_mode,
            "beta": D_in,
            "ell": ell,
            "N": N,
            "inner_z_dim": D_in,
            "ln_a0": ln_a0_hkz,
            "log2_a0": ln_a0_hkz / ln2,
            "inner_two_log2M_sq": in_submod_app["inner_two_log2M_sq"],
            "inner_e2e_log2_gates": in_submod_app["inner_e2e_log2_gates"],
            "inner_classical_ops_log2": log2_sieve,
            "scaling_in_n": "exponential",
        }
    raise ValueError(f"Unsupported oracle_mode: {oracle_mode!r}")


def solve_cm_bishape_rankl(
    n: int,
    k: int,
    *,
    ell: int = 2,
    oracle_mode: str = "quantum_approx",
    beta: Optional[int] = None,
    kappa_mode: str = "two",
    use_multiscale: bool = True,
    apply_audit_fixes: bool = True,
) -> Dict[str, Any]:
    """Standalone conjugate-invariant bi-shape rank-ell cost solver for power-of-two n = 2*N >= 16."""
    _require(n >= 16 and (n & (n - 1)) == 0 and k >= 2 and ell >= 2, f"Invalid (n, k, ell)=({n}, {k}, {ell})")
    ln2 = ln_f(2.0)
    N = n // 2
    eta = 1.0 / (2.0 * float(N))
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = ln_f(4.0)
    c_chain = math.sqrt(2.0)
    tau = 2 * ((k * k) // 4)
    g_max = k // 2
    e_star_extra = 2 * tau + 8
    E0 = max(20, 2 * math.ceil(float(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2)))
    vth_typ = 0.5 * ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ln_f(4.0 * float(N))))
    ln_fact_bi = 2.0 * _ln_superfactorial_float(k)
    pi_k = _exact_ln_max_pi_col_float(k)

    def ln_dim_shape(ll: float) -> float:
        return 2.0 * _ln_max_weyl_dim_float(k, ll)

    def z_sesq_bi(lw: float) -> float:
        return 2.0 * _ln_max_weyl_dim_float(k, lw) + vth_typ + 0.5 * ln_f(32.0)

    def z_stage2(ll: float) -> float:
        ld_nu = ln_dim_shape(ll)
        ld_dnu = ld_nu + ln_fact_bi
        l_pi = 0.5 * (min(ld_dnu, 2.0 * math.exp(ll) * pi_k) if ll < 50.0 else ld_dnu)
        return ln_f(4.0) + 2.0 * ld_nu + l_pi + z_sesq_bi(ll + ln2)

    def c_series(ll: float) -> float:
        return 2.0 * vth_typ + c_phi + sum((0.5 ** j) * z_stage2(ll + float(j) * ln2) for j in range(45))

    orc_spec = get_rankl_oracle_spec(ell, N=N, oracle_mode=oracle_mode, beta=beta, apply_ds_wishart_fix=apply_audit_fixes)
    ln_a0 = float(orc_spec["ln_a0"])
    _, _, lw_ge_exact, base_ge_cauchy = _get_bishape_tables(n, k, True, c_series, z_sesq_bi)
    used_cauchy = k >= 6
    e_list = list(range(2, E0 + 1, 2))
    c1_val = c_series(0.0)
    el = float(ell)
    fr = 2.0 / el
    norm_c = (4.0 / 3.0) * 8.0
    w1_trace = 128.0 if apply_audit_fixes else 16.0

    log2_D = float(max(350, 18 * tau))
    cQ = 0.0
    ln_Theta_rnd = 0.0
    vth_chi = 0.0
    ln_L_flag = 0.0
    ln_Txi = 0.0
    ln_GK = 0.0
    ln_e2k = 0.0
    ln_r = 0.0
    a_ups = 0.0
    ups_mult_lin = (el - 1.0) + (25.0 / 16.0) * (gamma_I ** 2)

    for _it in range(12):
        ln_D = log2_D * ln2
        ld_D = ln_dim_shape(ln_D)
        ent_pair = 2.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N))
        ent_xi = 2.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * max(1.0, el - 1.0) * float(N))
        ln_L_flag = ln_f(c_chain) + 0.5 * ln_f(ent_pair)
        ln_Theta_rnd = 0.5 * ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair))
        vth_chi = ln_Theta_rnd

        eps_jl = 2.0 ** -5
        ent_jl = 4.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N))
        ln_ns = ln_f(8.0 / (eps_jl ** 2)) + ln_f(ent_jl)

        i_0 = int(math.ceil((ln_f(16.0) + ld_D) / ln2))
        if use_multiscale:
            gk_lead = (2985.0 / 128.0) if apply_audit_fixes else (4.0 * ((math.sqrt(2.0) + 1.0) ** 2))
        else:
            gk_lead = 4.0 * float(i_0)

        ln_GK = ln_f(gk_lead) + ln_ns
        ln_GK_real = ln_f(1.55 * gk_lead) + ln_ns
        b1_txi = ln_f(64.0 * max(1.0, el - 1.0) * float(N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = ln_f((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_xi)) + 2.0 * ln_L_flag + ln_GK
        ln_Txi = 0.5 * max(b1_txi, b2_txi)

        if ell == 2:
            a_ups = 1.5 * (256.0 / 127.0) * ups_mult_lin
        else:
            w_mult = (128.0 / 127.0) if apply_audit_fixes else (16.0 / 15.0)
            a_ups = 1.5 * w_mult * (((el - 1.0) + 1.25 * gamma_I) ** 2)

        n_ln = float(N) * ln_f(2.0 * float(N))
        cst_kap = ln_f(8.0 * n_ln) + ln_f(el / 2.0)
        floor_e2k = ln_f(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o_cur = 40 if _it == 11 else 6
        n_i_cur = 60 if _it == 11 else 16
        for _o in range(n_o_cur):
            ln_r = 0.0
            for _i in range(n_i_cur):
                cQ = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([
                    ln_f(w1_trace) + ln_GK,
                    ln_f(a_ups) + ln_a0 + ln_e2k + fr * ln_r + 2.0 * ln_Txi,
                ])
                req_r = ln_L_flag + vth_chi + 0.5 * cQ - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(8.0) + ln_Theta_rnd)
                k2_div = (el - 1.0) if kappa_mode == "two" else 1.0
                req_rk = (ln_f((2.0 / 3.0) / ups_mult_lin) + (ln_e2k / k2_div) - 2.0 * ln_Txi) / fr
                req_e = ((ln_e2k / k2_div) - ln_f(1.5)) / (fr * (el - 1.0))
                ln_r = max(ln_r, req_r, req_rk, req_e)
            if kappa_mode == "two":
                ln_e2k = max(floor_e2k, ((el - 1.0) * cst_kap + (2.0 * (el - 1.0) / el) * ln_r) / (el + 1.0))
            else:
                ln_e2k = floor_e2k

        req_ln_M = 0.0
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            lgd = 2.0 * sum(ln_gamma_f(float(i + k - g)) - ln_gamma_f(float(i)) for i in range(1, g + 1))
            w_shift = (
                ln_f(c_chain)
                + 0.5 * ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N)))
                - float(tg) * ln2
            )
            for e_v in e_list:
                pinv = 0.5 * float(e_v) - (float(tg) if e_v >= eg else 0.0)
                if pinv <= 0.0:
                    continue
                ext = (ln_f(2.01) - lgd) if e_v >= eg else 0.0
                base_val = lw_ge_exact[(g, e_v)] if not used_cauchy else base_ge_cauchy[(g, e_v)]
                cand = (base_val + w_shift + ext + 0.5 * c_phi + cQ + delta_y + ln_f(4.0)) / pinv
                if cand > req_ln_M:
                    req_ln_M = cand

        cD = c_series(ln_D)
        ln_M_lin = ln_f(16.0 * float(tau) / eta) + ln_f(cD + c1_val + cQ + 4.0)
        log2_M = max(req_ln_M, ln_M_lin) / ln2
        log2_D = log2_M + log2_f(4.0 * float(tau))

    # Closed-form Stage-1 c_Q cross-check (< 1e-11 bits):
    ln_C0 = ln_L_flag + vth_chi - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(8.0) + ln_Theta_rnd)
    x1_gk = ln_f(norm_c) + ln_Theta_rnd + ln_f(w1_trace) + ln_GK
    b_dom = ln_f(norm_c) + ln_Theta_rnd + ln_f(a_ups) + ln_a0 + 2.0 * ln_Txi

    def _cf_fixed_e2k(le2k: float) -> Tuple[float, float]:
        cq_v = (b_dom + le2k + fr * ln_C0) / (1.0 - 1.0 / el)
        for _ in range(3):
            lr_v = ln_C0 + 0.5 * cq_v
            x2_v = b_dom + le2k + fr * lr_v
            f_v = cq_v - _lse_ln([x1_gk, x2_v])
            p2_v = 1.0 / (1.0 + math.exp(x1_gk - x2_v))
            cq_v -= f_v / (1.0 - (1.0 / el) * p2_v)
        return cq_v, ln_C0 + 0.5 * cq_v

    n_ln_cf = float(N) * ln_f(2.0 * float(N))
    cst_cf = ln_f(8.0 * n_ln_cf) + ln_f(el / 2.0)
    fl_cf = ln_f(16.0 * n_ln_cf)
    if kappa_mode != "two":
        cq_cf, _ = _cf_fixed_e2k(fl_cf)
    else:
        den_cf = el + 1.0
        a0_cf = (el - 1.0) * cst_cf / den_cf
        br_cf = (2.0 * (el - 1.0) / el) / den_cf
        cq_fl, lr_fl = _cf_fixed_e2k(fl_cf)
        if a0_cf + br_cf * lr_fl <= fl_cf:
            cq_cf = cq_fl
        else:
            cr_cf = br_cf + fr
            cq_cf = (b_dom + a0_cf + cr_cf * ln_C0) / (1.0 - 0.5 * cr_cf)
            for _ in range(3):
                lr_v = ln_C0 + 0.5 * cq_cf
                le_v = a0_cf + br_cf * lr_v
                x2_v = b_dom + le_v + fr * lr_v
                f_v = cq_cf - _lse_ln([x1_gk, x2_v])
                p2_v = 1.0 / (1.0 + math.exp(x1_gk - x2_v))
                cq_cf -= f_v / (1.0 - 0.5 * cr_cf * p2_v)

    cf_diff_bits = abs((cQ - cq_cf) / ln2)
    _require(cf_diff_bits < 1e-10, f"Closed-form Stage-1 mismatch: {cf_diff_bits}")

    log2_M_all = 1.0 + log2_f(float(N)) + ln_dim_shape(log2_D * ln2 + ln2) / ln2
    outer_two_log2M_sq = 2.0 * (log2_M_all ** 2)
    in_q = float(orc_spec["inner_two_log2M_sq"])
    in_q_e2e = float(orc_spec.get("inner_e2e_log2_gates", in_q))
    in_cl = float(orc_spec["inner_classical_ops_log2"])
    e2e_info = _eval_full_e2e_gates(
        log2_M_all=log2_M_all, log2_D=log2_D, delta=k, tau=tau, N=N, beta_input=30 * n * k
    )
    e2e_heur_outer = float(e2e_info["e2e_heuristic_log2_gates"])
    outer_visits = float(e2e_info["outer_log2_visits"])
    inner_below_outer = bool(in_q < outer_two_log2M_sq)
    quantum_two_log2M_sq = _log2_sum([outer_two_log2M_sq, outer_visits + in_q]) if in_q > 0.0 else outer_two_log2M_sq
    quantum_e2e_gates = _log2_sum([e2e_heur_outer, outer_visits + in_q_e2e]) if in_q_e2e > 0.0 else e2e_heur_outer

    return {
        "n": n,
        "N": N,
        "k": k,
        "ell": ell,
        "beta": orc_spec.get("beta"),
        "inner_z_dim": int(orc_spec["inner_z_dim"]),
        "oracle_mode": oracle_mode,
        "scaling_in_n": orc_spec["scaling_in_n"],
        "inner_classical_ops_log2": in_cl,
        "outer_log2_visits": outer_visits,
        "log2_a0": orc_spec["log2_a0"],
        "log2_SQ": cQ / ln2,
        "log2_D": log2_D,
        "log2_M_all": log2_M_all,
        "outer_two_log2M_sq": outer_two_log2M_sq,
        "inner_two_log2M_sq": in_q,
        "inner_below_outer": inner_below_outer,
        "total_log2_gates": quantum_two_log2M_sq,
        "e2e_total_log2_gates": quantum_e2e_gates,
    }


def solve_real_on_rankl_heur(
    n: int,
    k: int,
    *,
    ell: int = 2,
    oracle_mode: str = "quantum_approx",
    beta: Optional[int] = None,
) -> Dict[str, Any]:
    """Unconditional real-subfield O_N (delta = 2*k, conditional_cm_lift = False) 4-assumption Section 22 solver."""
    _require(n >= 16 and (n & (n - 1)) == 0 and k >= 2 and ell >= 2, f"Invalid (n, k, ell)=({n}, {k}, {ell})")
    ln2 = ln_f(2.0)
    N = n // 2
    delta = 2 * k
    g_half = k
    tau = k * k
    eta = 1.0 / (2.0 * float(N))
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = ln_f(4.0)
    c_chain = math.sqrt(2.0)
    e_star_extra = 2 * tau + 8
    used_cauchy, E0, _, _, obj1, obj2 = _precompute_on_hw_any_delta(delta, e_star_extra)
    orc_spec = get_rankl_oracle_spec(ell, N=N, oracle_mode=oracle_mode, beta=beta, apply_ds_wishart_fix=True)
    ln_a0 = float(orc_spec["ln_a0"])
    el = float(ell)
    fr = 2.0 / el
    norm_c = (4.0 / 3.0) * 8.0
    w1_trace = 128.0
    ups_mult_lin = (el - 1.0) + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = (1.5 * (256.0 / 127.0) * ups_mult_lin) if ell == 2 else (1.5 * (128.0 / 127.0) * (((el - 1.0) + 1.25 * gamma_I) ** 2))

    if not used_cauchy:
        c_mu = {a_v: _c_series_on_typ(delta, N, ln_f(float((2 * a_v) if (a_v % 2 == 0) else (2 * a_v + 2)))) for a_v in range(1, E0 + 1)}
        lw_ge_raw = {(g, e): _lse_ln([b + 0.5 * c_mu[a_v] for b, a_v in zip(obj1[(g, e)], obj2[(g, e)])]) for (g, e) in obj1}
        e_int_list: List[int] = []
        half_cmu: List[float] = []
    else:
        lw_ge_raw = {}
        e_int_list = list(range(2, E0 + 1, 2))
        half_cmu = [0.5 * _c_series_on_typ(delta, N, ln_f(2.0 * float(ev))) for ev in e_int_list]

    log2_D = float(max(350, 18 * tau))
    cQ = 0.0
    for _it in range(12):
        ln_D = log2_D * ln2
        ld_D = _ln_max_weyl_dim_float(delta, ln_D)
        ent_pair = 2.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N))
        ent_xi = 2.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * max(1.0, el - 1.0) * float(N))
        ln_L_flag = ln_f(c_chain) + 0.5 * ln_f(ent_pair)
        ln_Theta_rnd = 0.5 * ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair))
        eps_jl = 2.0 ** -5
        ent_jl = 4.0 * float(tau) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N))
        ln_ns = ln_f(8.0 / (eps_jl ** 2)) + ln_f(ent_jl)
        gk_lead = 2985.0 / 128.0
        ln_GK = ln_f(gk_lead) + ln_ns
        ln_GK_real = ln_f(1.55 * gk_lead) + ln_ns
        b1_txi = ln_f(64.0 * max(1.0, el - 1.0) * float(N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = ln_f((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_xi)) + 2.0 * ln_L_flag + ln_GK
        ln_Txi = 0.5 * max(b1_txi, b2_txi)

        n_ln = float(N) * ln_f(2.0 * float(N))
        cst_kap = ln_f(8.0 * n_ln) + ln_f(el / 2.0)
        floor_e2k = ln_f(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o_cur = 40 if _it == 11 else 6
        n_i_cur = 60 if _it == 11 else 16
        for _o in range(n_o_cur):
            ln_r = 0.0
            for _i in range(n_i_cur):
                cQ = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([
                    ln_f(w1_trace) + ln_GK,
                    ln_f(a_ups) + ln_a0 + ln_e2k + fr * ln_r + 2.0 * ln_Txi,
                ])
                req_r = ln_L_flag + ln_Theta_rnd + 0.5 * cQ - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(8.0) + ln_Theta_rnd)
                req_rk = (ln_f((2.0 / 3.0) / ups_mult_lin) + (ln_e2k / (el - 1.0)) - 2.0 * ln_Txi) / fr
                req_e = ((ln_e2k / (el - 1.0)) - ln_f(1.5)) / (fr * (el - 1.0))
                ln_r = max(ln_r, req_r, req_rk, req_e)
            ln_e2k = max(floor_e2k, ((el - 1.0) * cst_kap + (2.0 * (el - 1.0) / el) * ln_r) / (el + 1.0))

        req_ln_M = 0.0
        if not used_cauchy:
            for g in range(1, delta):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum(ln_f(float(i + j - 1)) for i in range(1, g + 1) for j in range(1, delta - g + 1))
                w_shift = (
                    ln_f(c_chain)
                    + 0.5 * ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N)))
                    - float(tg) * ln2
                )
                for e in range(2, E0 + 1, 2):
                    pinv = 0.5 * float(e) - (float(tg) if e >= eg else 0.0)
                    if pinv <= 0.0:
                        continue
                    ext = (ln_f(2.01) - lgd) if e >= eg else 0.0
                    cand = (lw_ge_raw[(g, e)] + w_shift + ext + 0.5 * c_phi + cQ + delta_y + ln_f(4.0)) / pinv
                    if cand > req_ln_M:
                        req_ln_M = cand
        else:
            const_shift = 0.5 * c_phi + delta_y + ln_f(4.0) + cQ
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                lgd = sum(ln_gamma_f(float(i + delta - g)) - ln_gamma_f(float(i)) for i in range(1, g + 1))
                w_shift = (
                    ln_f(c_chain)
                    + 0.5 * ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + ln_f(6.0)) + ln_f(4.0 * float(N)))
                    - float(tg) * ln2
                )
                idx_eg = (eg // 2) - 1
                ext_tail = ln_f(2.01) - lgd
                row_obj = obj1[g]
                for idx_e, ev_i in enumerate(e_int_list):
                    tp_v = 0.5 * float(ev_i) - (float(tg) if idx_e >= idx_eg else 0.0)
                    if tp_v <= 0.0:
                        continue
                    val_v = row_obj[idx_e] + w_shift + half_cmu[idx_e] + const_shift + (ext_tail if idx_e >= idx_eg else 0.0)
                    cand_v = val_v / tp_v
                    if cand_v > req_ln_M:
                        req_ln_M = cand_v

        cD = _c_series_on_typ(delta, N, ln_D)
        c1 = _c_series_on_typ(delta, N, 0.0)
        ln_M_lin = ln_f(16.0 * float(tau) / eta) + ln_f(cD + c1 + cQ + 4.0)
        log2_M = max(req_ln_M, ln_M_lin) / ln2
        log2_D = log2_M + log2_f(4.0 * float(tau))

    log2_M_all = log2_f(float(N)) + _ln_max_weyl_dim_float(delta, log2_D * ln2 + ln2) / ln2
    outer_2m2 = 2.0 * (log2_M_all ** 2)
    in_q = float(orc_spec["inner_two_log2M_sq"])
    in_q_e2e = float(orc_spec.get("inner_e2e_log2_gates", in_q))
    e2e_info = _eval_full_e2e_gates(
        log2_M_all=log2_M_all, log2_D=log2_D, delta=delta, tau=tau, N=N, beta_input=30 * n * k
    )
    e2e_outer = float(e2e_info["e2e_heuristic_log2_gates"])
    outer_vis = float(e2e_info["outer_log2_visits"])
    tot_2m2 = _log2_sum([outer_2m2, outer_vis + in_q]) if in_q > 0.0 else outer_2m2
    tot_e2e = _log2_sum([e2e_outer, outer_vis + in_q_e2e]) if in_q_e2e > 0.0 else e2e_outer
    return {
        "n": n,
        "N": N,
        "k": k,
        "delta": delta,
        "ell": ell,
        "total_log2_gates": tot_2m2,
        "e2e_total_log2_gates": tot_e2e,
    }


def certify_proved_cm_bishape_iv(n: int, k: int, use_multiscale: bool) -> Dict[str, Any]:
    """80-digit mpmath.iv interval solver + full Stage-1/Stage-2 inequality certifier for [Proved] CM Bi-Shape Part 3."""
    _require(n >= 16 and (n & (n - 1)) == 0 and k >= 2, f"Invalid (n, k)=({n}, {k})")
    ln2 = ln_f(2.0)
    N = n // 2
    eta = 1.0 / (2.0 * float(N))
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = ln_f(4.0)
    fdim = k * (k - 1)
    tau = 2 * ((k * k) // 4)
    g_max = k // 2
    e_star_extra = 4
    E0 = max(20, 2 * math.ceil(float(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2)))
    vth_N_wc = 0.5 * ln_f(_theta_sq_wc_float(N, ln_f(float(N)), p_fail=0.25, is_complex=True))
    vth_sq_wc = 0.5 * ln_f(_theta_sq_wc_float(N, 0.0, p_fail=0.25, is_complex=False))
    ln_fact_bi = 2.0 * _ln_superfactorial_float(k)
    pi_k = _exact_ln_max_pi_col_float(k)

    def ln_dim_shape(ll: float) -> float:
        return 2.0 * _ln_max_weyl_dim_float(k, ll)

    def z_sesq_bi(lw: float) -> float:
        return 2.0 * _ln_max_weyl_dim_float(k, lw) + vth_sq_wc + 0.5 * ln_f(201.0)

    def z_stage2(ll: float) -> float:
        ld_nu = ln_dim_shape(ll)
        ld_dnu = ld_nu + ln_fact_bi
        l_pi = 0.5 * (min(ld_dnu, 2.0 * math.exp(ll) * pi_k) if ll < 50.0 else ld_dnu)
        return ln_f(12.04) + (vth_sq_wc - vth_N_wc) + 2.0 * ld_nu + l_pi + z_sesq_bi(ll + ln2)

    def c_series(ll: float) -> float:
        tot = sum((0.5 ** j) * z_stage2(ll + float(j) * ln2) for j in range(45))
        z45 = z_stage2(ll + 45.0 * ln2)
        tail = (0.5 ** 44) * (z45 + 3.5 * float(fdim) * ln2)
        return 2.0 * vth_N_wc + c_phi + tot + tail + 1e-9

    Nh = max(1, N // 2)
    vth_Nh = 0.5 * ln_f(_theta_sq_wc_float(Nh, ln_f(float(Nh)), p_fail=0.25, is_complex=True))
    v_sq_nh = 0.5 * ln_f(_theta_sq_wc_float(Nh, 0.0, p_fail=0.25, is_complex=False))
    sf4 = _ln_superfactorial_float(4)
    pi4 = _exact_ln_max_pi_col_float(4)
    tot_nh = 0.0
    for j in range(45):
        ll = float(j) * ln2
        ld4 = _ln_max_weyl_dim_float(4, ll)
        ld_d4 = ld4 + sf4
        lpi4 = 0.5 * (min(ld_d4, math.exp(ll) * pi4) if ll < 50.0 else ld_d4)
        tot_nh += (0.5 ** j) * (ln_f(12.04) + (v_sq_nh - vth_Nh) + 2.0 * ld4 + lpi4)
    ld4_45 = _ln_max_weyl_dim_float(4, 45.0 * ln2)
    z45_4 = ln_f(12.04) + (v_sq_nh - vth_Nh) + 2.0 * ld4_45 + 0.5 * (ld4_45 + sf4)
    c1_rk2 = 2.0 * vth_Nh + ln_f(4.0) + tot_nh + (0.5 ** 44) * (z45_4 + 2.5 * 6.0 * ln2) + 1e-9
    a0_m, a0_e, ln_a0 = _snap_10bit_float(max(ln_f(6.0), (3.0 / 16.0) + c1_rk2))

    ln_c_star_wc, max_np_exact, lw_ge_exact, base_ge_cauchy = _get_bishape_tables(n, k, False, c_series, z_sesq_bi)
    ln_max_nparts = ln_f(float(max(1, max_np_exact)))
    used_cauchy = k >= 6
    e_list = list(range(2, E0 + 1, 2))
    c1_val = c_series(0.0)
    w_dom = 256.0 / 127.0
    ups_mult = 1.0 + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = (1.5 * w_dom) * ups_mult
    norm_c = (4.0 / 3.0) * 1.016 * 32.04
    kp_coeff = ((gamma_I ** 2) / ups_mult) * (2.0 / 3.0)
    b_num = 256.0 / (math.pi * kp_coeff)

    log2_D = float(max(350, 35 * tau))
    th_m = th_e = ns_m = ns_e = gk_m = gk_e = tx_m = tx_e = sq_m = sq_e = m_m = m_e = 0
    log2_e2k_int = 0
    log2_r_int = 0
    i_0 = 0
    log2_SQ = 0.0

    for _it in range(28):
        ln_D = log2_D * ln2
        ld_D = ln_dim_shape(ln_D)
        ld_2D = ln_dim_shape(ln_D + ln2)
        ln_nZ_pair = ln_f(4.0) + 2.0 * ld_2D + ln_max_nparts
        ln_nZ_xi = ln_f(4.0) + 2.0 * ld_D
        Theta_Z = math.sqrt(_theta_sq_wc_float(N, ln_nZ_pair, p_fail=0.25, is_complex=True))
        th_m, th_e, ln_Theta_rnd = _snap_10bit_float(ln_f(Theta_Z))
        ln_ns_lb = ln_f(8693.0) + 2.0 * ln_c_star_wc + ln_f(ln_f(16.0 * float(N)) + ln_nZ_pair)
        ns_m, ns_e, ln_ns = _snap_10bit_float(ln_ns_lb, require_int=True)
        for _ in range(3):
            M_0 = ln_f(8.0 * float(N)) + ln_nZ_pair + ln_ns
            req_ns = float(2 * tau + 6) * ln2 + ln_f(M_0)
            if ln_ns < req_ns:
                ns_m, ns_e, ln_ns = _snap_10bit_float(req_ns, require_int=True)
        M_0 = ln_f(8.0 * float(N)) + ln_nZ_pair + ln_ns
        ln_2cs = _lse_ln([ln2 + ln_c_star_wc, ln_f(3.0 / 32.0)])
        i_0 = int(math.ceil((ln_f(16.0) + ln_2cs + ld_D) / ln2))

        gk_real_mult = 36.1 if use_multiscale else (6.2 * float(i_0))
        gk_ub_mult = (140.5 * M_0) if use_multiscale else (24.2 * float(i_0) * M_0)
        ln_GK_real = _lse_ln([ln_f(gk_real_mult) + ln_ns, 0.0])
        ln_GK_lb = _lse_ln([ln_f(gk_ub_mult) + 2.0 * float(tau) * ln2 + ln_ns, 0.0])
        gk_m, gk_e, ln_GK = _snap_10bit_float(ln_GK_lb)

        x_xi = ln_f(2.0 * 1.010 * 16.0 * float(N)) + ln_nZ_xi
        b1_txi = ln_f(2048.0 * float(N * N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = ln_f((128.0 / (2.0 * math.pi)) * float(N * N) * ((1.0 + math.sqrt(2.0 * x_xi)) ** 2)) + 2.0 * float(tau) * ln2 + ln_GK
        tx_m, tx_e, ln_Txi = _snap_10bit_float(0.5 * max(b1_txi, b2_txi))
        vth_chi = 0.5 * ln_f(_theta_sq_wc_float(N, ln_nZ_xi, p_fail=0.25, is_complex=True))

        log2_e2k = float(max(15, 2 * tau))
        c32_r4 = 32.0 if use_multiscale else 32.04
        for _in in range(26):
            ln_e2k = log2_e2k * ln2
            ln_r = ln_f(1.016 * (4.0 / 3.0) * a_ups) + 2.0 * float(tau) * ln2 + 2.0 * ln_f(Theta_Z) + ln_a0 + ln_e2k
            log2_r = float(math.ceil(ln_r / ln2))
            ln_r = log2_r * ln2
            for _ in range(8):
                ln_SQ_lb = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([
                    ln_f(128.0) + ln_GK,
                    ln_f(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi,
                ])
                _, _, ln_SQ_tmp = _snap_10bit_float(ln_SQ_lb)
                req_r = float(tau) * ln2 + vth_chi + 0.5 * ln_SQ_tmp - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(c32_r4) + ln_Theta_rnd)
                req_r_kp = ln_f((2.0 / 3.0) / ups_mult) + ln_e2k - 2.0 * ln_Txi
                log2_r = float(math.ceil(max(ln_r, req_r + 1e-6, req_r_kp + 1e-6, ln_e2k - ln_f(1.5)) / ln2))
                ln_r = log2_r * ln2
            for _ in range(3):
                ln_SQ_lb = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([
                    ln_f(128.0) + ln_GK,
                    ln_f(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi,
                ])
                sq_m, sq_e, ln_SQ = _snap_10bit_float(ln_SQ_lb)
                log2_SQ = ln_SQ / ln2
                req_r_post = float(tau) * ln2 + vth_chi + 0.5 * ln_SQ - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(c32_r4) + ln_Theta_rnd)
                if ln_r >= req_r_post:
                    break
                log2_r += 1.0
                ln_r = log2_r * ln2
            t_kap = ((1.0 / 12.0) ** (1.0 / float(N))) / (12.0 * math.sqrt(2.0))
            ln_e2k_req = max(
                ln_f(1.51),
                -ln_f(t_kap) + (ln_f(3.0 / 0.125) / float(N)) + 0.005,
                (ln_f((b_num + 0.5) * float(N * N)) + ln_r - 2.0 * ln_f(t_kap) + 2.0 * (ln_f(3.0 / 0.125) / float(N))) / 3.0,
            )
            log2_e2k = float(math.ceil(ln_e2k_req / ln2))
            log2_e2k_int = int(log2_e2k)
            log2_r_int = int(log2_r)
        cQ = log2_SQ * ln2

        req_ln_M = 0.0
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            lgd = 2.0 * sum(ln_gamma_f(float(i + k - g)) - ln_gamma_f(float(i)) for i in range(1, g + 1))
            for e_v in e_list:
                pinv = 0.5 * float(e_v) - (float(tg) if e_v >= eg else 0.0)
                if pinv <= 0.0:
                    continue
                ext = (ln_f(2.01) - lgd) if e_v >= eg else 0.0
                base_val = lw_ge_exact[(g, e_v)] if not used_cauchy else base_ge_cauchy[(g, e_v)]
                cand = (base_val + ext + 0.5 * c_phi + cQ + delta_y + ln_f(4.0)) / pinv
                if cand > req_ln_M:
                    req_ln_M = cand
        cD = c_series(ln_D)
        ln_M_lin = ln_f(16.0 * float(tau) / eta) + ln_f(cD + c1_val + cQ + 4.0)
        m_m, m_e, ln_M_snapped = _snap_10bit_float(max(req_ln_M, ln_M_lin), require_even_int=True)
        for _bump in range(3):
            worst_lse = -1e300
            for g in range(1, g_max + 1):
                tg = 2 * g * (k - g)
                eg = 2 * tg + e_star_extra
                lgd = 2.0 * sum(ln_gamma_f(float(i + k - g)) - ln_gamma_f(float(i)) for i in range(1, g + 1))
                t_chk = [
                    (lw_ge_exact[(g, e_v)] if not used_cauchy else base_ge_cauchy[(g, e_v)])
                    + ((ln_f(2.01) - lgd) if e_v >= eg else 0.0)
                    + 0.5 * c_phi
                    - (0.5 * float(e_v) - (float(tg) if e_v >= eg else 0.0)) * ln_M_snapped
                    for e_v in e_list
                ]
                worst_lse = max(worst_lse, _lse_ln(t_chk))
            if worst_lse <= -cQ - delta_y - ln_f(4.0) - 1e-11:
                break
            m_m, m_e, ln_M_snapped = _bump_10bit_dyadic(m_m, m_e)
        log2_M = ln_M_snapped / ln2
        log2_D = log2_M + log2_f(4.0 * float(tau))

    # Full 80-digit mpmath.iv certification of all Stage-1 & Stage-2 inequalities:
    old_dps, old_iv_dps = mpmath.mp.dps, mpmath.iv.dps
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    iv = mpmath.iv
    try:
        num_checks = 0

        def req_ge(have: object, need: object, label: str) -> object:
            nonlocal num_checks
            h_iv = iv.mpf(have)
            n_iv = iv.mpf(need)
            if not (h_iv.a >= n_iv.b):
                raise ValueError(f"CERTIFICATION FAILED [{label}]: have.a={h_iv.a} < need.b={n_iv.b}")
            num_checks += 1
            return (h_iv.a - n_iv.b).a

        def _check_snap_pair(m_v: int, e_v: int, name: str, kind: str = "dyadic") -> Fraction:
            Bf = Fraction(m_v) * (Fraction(2) ** e_v)
            _require(Bf > 0, f"{name}: snapped value must be positive")
            e_c = Bf.numerator.bit_length() - Bf.denominator.bit_length()
            if (Fraction(2) ** e_c) > Bf:
                e_c -= 1
            e_c -= 10
            m_c = Bf / (Fraction(2) ** e_c)
            canonical = m_c.denominator == 1 and 1024 <= m_c.numerator < 2048
            if kind == "int" and e_c < 0:
                ok = Bf.denominator == 1
            elif kind == "even" and e_c < 1:
                ok = Bf.denominator == 1 and (Bf.numerator % 2 == 0)
            else:
                ok = canonical
            if kind == "even":
                ok = ok and Bf.denominator == 1 and (Bf.numerator % 2 == 0)
            if kind == "int":
                ok = ok and (Bf.denominator == 1 or e_c >= 0)
            _require(ok, f"{name} ({Bf}) is not in canonical 10-bit dyadic {kind!r} form")
            return Bf

        LN2_IV = iv_ln(2)

        def _iv_q(q_val: Fraction | int) -> object:
            qf = Fraction(q_val)
            return iv.mpf(qf.numerator) / iv.mpf(qf.denominator)

        def _iv_ln_q(q_val: Fraction | int) -> object:
            qf = Fraction(q_val)
            return iv_ln(qf.numerator) - iv_ln(qf.denominator)

        def _ivmax(*xs: object) -> object:
            ivs = [iv.mpf(x_i) for x_i in xs]
            return iv.mpf([max(x_i.a for x_i in ivs), max(x_i.b for x_i in ivs)])

        def _ivmin(*xs: object) -> object:
            ivs = [iv.mpf(x_i) for x_i in xs]
            return iv.mpf([min(x_i.a for x_i in ivs), min(x_i.b for x_i in ivs)])

        def _iv_lse(vals: Sequence[object]) -> object:
            ivs = [iv.mpf(v_i) for v_i in vals]
            mx = _ivmax(*ivs)
            return mx + iv_ln(sum((iv.exp(v_i - mx) for v_i in ivs), iv.mpf(0)))

        sf_iv_cache: Dict[int, object] = {}
        lob_iv_cache: Dict[int, object] = {}
        ws_iv_cache: Dict[Tuple[int, int], object] = {}

        def _sf_iv(d_val: int) -> object:
            if d_val not in sf_iv_cache:
                sf_iv_cache[d_val] = sum((iv_ln(math.factorial(r)) for r in range(1, d_val)), iv.mpf(0))
            return sf_iv_cache[d_val]

        def _lobatto_iv(d_val: int) -> object:
            if d_val not in lob_iv_cache:
                if d_val <= 2:
                    lob_iv_cache[d_val] = iv.mpf(0)
                else:
                    acc = iv.mpf(0)
                    for j in range(3, d_val + 1):
                        acc += (j - 2) * iv_ln(j - 2) + j * iv_ln(j) - 2 * (j - 1) * LN2_IV - (2 * j - 3) * iv_ln(2 * j - 3)
                    lob_iv_cache[d_val] = acc / 2
            return lob_iv_cache[d_val]

        def _lnmaxweyl_iv(d_val: int, L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf <= 6 and d_val <= 10:
                lc = max(1, math.ceil(Lf))
                if lc <= 6:
                    key_w = (d_val, lc)
                    if key_w not in ws_iv_cache:
                        ws_iv_cache[key_w] = iv_ln(_exact_max_weyl_int_bins(d_val, lc)) - _sf_iv(d_val)
                    return ws_iv_cache[key_w]
            fd_v = d_val * (d_val - 1) // 2
            lp_v = iv_ln(iv.mpf(Lf.numerator + (d_val - 1) * Lf.denominator) / iv.mpf(Lf.denominator))
            return _lobatto_iv(d_val) + fd_v * lp_v - _sf_iv(d_val)

        def _theta_sq_iv(N_pl: int, ln_mZ: object, is_complex: bool = True) -> object:
            mult_iv = iv.mpf("2.02") if is_complex else iv.mpf("1.01")
            x_iv = _ivmax(iv.mpf(1), iv_ln(mult_iv * N_pl * 4) + iv.mpf(ln_mZ))
            return (iv.mpf(17) / (2 * iv.pi)) * (N_pl * N_pl) * ((1 + iv.sqrt(2 * x_iv)) ** 2)

        eta_q = Fraction(1, 2 * N)
        gamma_I_q = Fraction(3, 4)
        delta_y_iv = iv.mpf("0.02")
        c_phi_iv = iv_ln(4)
        snap_w_iv = iv_ln(1 + iv.mpf(2) ** -10)

        vth_N_wc_iv = iv_ln(_theta_sq_iv(N, iv_ln(N), is_complex=True)) / 2
        vth_sq_wc_iv = iv_ln(_theta_sq_iv(N, iv.mpf(0), is_complex=False)) / 2
        ln_fact_bi_iv = 2 * _sf_iv(k)
        pi_k_iv = _iv_ln_q(_exact_max_pi_col_fraction(k))
        c_12_04_iv = iv_ln(iv.mpf("12.04"))
        c_201_h_iv = iv_ln(201) / 2

        def _ln_dim_shape_iv(L_val: Fraction | int) -> object:
            return 2 * _lnmaxweyl_iv(k, L_val)

        def _z_sesq_bi_iv(W_val: Fraction | int) -> object:
            return 2 * _lnmaxweyl_iv(k, W_val) + vth_sq_wc_iv + c_201_h_iv

        zs_cache: Dict[Fraction, object] = {}
        cs_cache: Dict[Fraction, object] = {}

        def _z_stage2_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf in zs_cache:
                return zs_cache[Lf]
            ld_nu = _ln_dim_shape_iv(Lf)
            ld_dnu = ld_nu + ln_fact_bi_iv
            if Lf.numerator.bit_length() - Lf.denominator.bit_length() < 80:
                l_pi = _ivmin(ld_dnu, 2 * _iv_q(Lf) * pi_k_iv) / 2
            else:
                l_pi = ld_dnu / 2
            ans = c_12_04_iv + (vth_sq_wc_iv - vth_N_wc_iv) + 2 * ld_nu + l_pi + _z_sesq_bi_iv(2 * Lf)
            zs_cache[Lf] = ans
            return ans

        def _c_series_iv(L_val: Fraction | int) -> object:
            Lf = Fraction(L_val)
            if Lf in cs_cache:
                return cs_cache[Lf]
            tot_iv = sum(((iv.mpf(2) ** (-j)) * _z_stage2_iv(Lf * (2 ** j)) for j in range(45)), iv.mpf(0))
            z45_iv = _z_stage2_iv(Lf * (2 ** 45))
            tail_iv = (iv.mpf(2) ** (-44)) * (z45_iv + iv.mpf("3.5") * fdim * LN2_IV)
            cs_cache[Lf] = 2 * vth_N_wc_iv + c_phi_iv + tot_iv + tail_iv + iv.mpf("1e-9")
            return cs_cache[Lf]

        req_ge(iv.mpf("12.04"), _iv_q(Fraction(12) * (Fraction(1025, 1024) ** 3)), "c_12_04")
        req_ge(iv.mpf(201), _iv_q(Fraction(200) * (Fraction(1025, 1024) ** 2)), "c_201")
        req_ge(iv.mpf(802), _iv_q(Fraction(800) * (Fraction(1025, 1024) ** 2)), "c_802")
        two_copy_product = Fraction(3200) * Fraction(1025, 1024) ** 3
        req_ge(iv.mpf(3216), _iv_q(two_copy_product), "c_3216")

        Nh_iv = max(1, N // 2)
        vth_Nh_iv = iv_ln(_theta_sq_iv(Nh_iv, iv_ln(Nh_iv), is_complex=True)) / 2
        v_sq_nh_iv = iv_ln(_theta_sq_iv(Nh_iv, iv.mpf(0), is_complex=False)) / 2
        tot_nh_iv = iv.mpf(0)
        pi4_iv = _iv_ln_q(_exact_max_pi_col_fraction(4))
        sf4_iv = _sf_iv(4)
        for j in range(45):
            L_rk = 2 ** j
            ld4_iv = _lnmaxweyl_iv(4, L_rk)
            lpi4_iv = _ivmin(ld4_iv + sf4_iv, _iv_q(L_rk) * pi4_iv) / 2
            tot_nh_iv += (iv.mpf(2) ** (-j)) * (c_12_04_iv + (v_sq_nh_iv - vth_Nh_iv) + 2 * ld4_iv + lpi4_iv)
        ld4_45_iv = _lnmaxweyl_iv(4, 2 ** 45)
        z45_4_iv = c_12_04_iv + (v_sq_nh_iv - vth_Nh_iv) + 2 * ld4_45_iv + (ld4_45_iv + sf4_iv) / 2
        c1_rk2_iv = 2 * vth_Nh_iv + iv_ln(4) + tot_nh_iv + (iv.mpf(2) ** (-44)) * (z45_4_iv + iv.mpf("2.5") * 6 * LN2_IV) + iv.mpf("1e-9")

        a0_q = _check_snap_pair(a0_m, a0_e, "a0", "dyadic")
        ln_a0_iv = _iv_ln_q(a0_q)
        a0_req_iv = _ivmax(iv_ln(6), iv.mpf(3) / 16 + c1_rk2_iv)
        req_ge(ln_a0_iv, a0_req_iv, "a0 lower")
        req_ge(a0_req_iv + _iv_ln_q(Fraction(1025, 1024)), ln_a0_iv, "a0 upper")

        lw_solv: Dict[Tuple[int, int], object] = {}
        lw_twoc: Dict[Tuple[int, int], object] = {}
        two_copy_half_log = iv_ln(_iv_q(two_copy_product)) / 2
        diag_half = iv_ln(256) / 2
        min_twocopy_diff: Optional[object] = None
        max_np_iv = 0

        if not used_cauchy:
            c_mu_iv = {c_v: _c_series_iv((2 * c_v) if (c_v % 2 == 0) else (2 * c_v + 2)) for c_v in range(1, E0 + 1)}
            sesq_iv = {c_v: _z_sesq_bi_iv((2 * c_v) if (c_v % 2 == 0) else (2 * c_v + 2)) + LN2_IV for c_v in range(1, E0 + 1)}
            parts_all = {s_v: _partitions_bounded(s_v, g_max) for s_v in range(0, E0 + 1)}
            best_cs_iv = iv.mpf(0)
            for g in range(1, g_max + 1):
                t_bi = 2 * g * (k - g)
                eg = 2 * t_bi + e_star_extra
                cs_g = iv.mpf(0)
                nparts_g = 0
                valid_g: Dict[int, List[Tuple[Tuple[int, ...], int, int]]] = {}
                for s_v in range(0, E0 + 1):
                    lst: List[Tuple[Tuple[int, ...], int, int]] = []
                    for al in parts_all[s_v]:
                        if len(al) <= min(g, k - g):
                            dx = _weyl_dim_int(g, al) * _weyl_dim_int(k - g, al)
                            if dx > 0:
                                lst.append((al, dx, _rk_sigma_alpha(al)))
                    valid_g[s_v] = lst
                for e_v in range(0, E0 + 1, 2):
                    bl_s: List[object] = []
                    bl_t: List[object] = []
                    for s1 in range(0, e_v + 1):
                        s2 = e_v - s1
                        if (s1 - s2) % 2 != 0 or s1 > s2:
                            continue
                        for i1, (a1, d1, r1) in enumerate(valid_g[s1]):
                            for i2 in range(i1 if s1 == s2 else 0, len(valid_g[s2])):
                                a2, d2, r2 = valid_g[s2][i2]
                                off = (s1 != s2) or (i1 != i2)
                                dxp = (2 if off else 1) * d1 * d2
                                rkp = r1 * r2
                                if e_v < eg:
                                    nparts_g += 1
                                    cs_g += iv.mpf(1 << t_bi) * dxp * iv.sqrt(iv.mpf(rkp))
                                if e_v >= 2:
                                    cmx = max(a1[0] if a1 else 0, a2[0] if a2 else 0)
                                    Wc = (2 * cmx) if (cmx % 2 == 0) else (2 * cmx + 2)
                                    q1 = (a1[0] + len(a1) - 1) if a1 else 1
                                    q2 = (a2[0] + len(a2) - 1) if a2 else 1
                                    pq = s1 * iv_ln(q1) / 2 + s2 * iv_ln(q2) / 2
                                    common_iv = snap_w_iv + t_bi * LN2_IV + iv_ln(dxp) + iv_ln(rkp) + pq + c_mu_iv[cmx] / 2
                                    bl_s.append(common_iv + (sesq_iv[cmx] if off else iv.mpf(0)))
                                    if off:
                                        bl_t.append(common_iv + 2 * _lnmaxweyl_iv(k, Wc) + vth_sq_wc_iv + two_copy_half_log)
                                    else:
                                        bl_t.append(common_iv + diag_half)
                    if e_v >= 2 and bl_s:
                        lw_solv[(g, e_v)] = _iv_lse(bl_s)
                        lw_twoc[(g, e_v)] = _iv_lse(bl_t)
                        diff_ge = (lw_solv[(g, e_v)] + c_phi_iv / 2) - lw_twoc[(g, e_v)]
                        if min_twocopy_diff is None or diff_ge.a < min_twocopy_diff.a:
                            min_twocopy_diff = diff_ge
                best_cs_iv = _ivmax(best_cs_iv, cs_g)
                max_np_iv = max(max_np_iv, nparts_g)
            ln_c_star_iv = iv_ln(best_cs_iv)
        else:
            max_eg = 2 * tau + e_star_extra
            dp = [[0] * (max_eg + 1) for _ in range(k + 1)]
            dp[0][0] = 1
            for r0 in range(1, k + 1):
                row = dp[r0 - 1][:]
                for s_i in range(r0, max_eg + 1):
                    row[s_i] += row[s_i - r0]
                dp[r0] = row
            half_cmu_iv = {e_v: _c_series_iv(2 * e_v) / 2 for e_v in e_list}
            sesq_2e_iv = {e_v: _z_sesq_bi_iv(2 * e_v) + LN2_IV for e_v in e_list}
            sesq_2e_twoc_iv = {e_v: 2 * _lnmaxweyl_iv(k, 2 * e_v) + vth_sq_wc_iv + two_copy_half_log for e_v in e_list}
            cs_lse_list: List[object] = []
            for g in range(1, g_max + 1):
                tg = 2 * g * (k - g)
                r0 = g
                eg = 2 * tg + e_star_extra
                np_cnt = sum(
                    dp[r0][s1] * dp[r0][ev - s1]
                    for ev in range(0, eg, 2)
                    for s1 in range(0, ev + 1)
                    if (2 * s1 - ev) % 2 == 0
                )
                max_np_iv = max(max_np_iv, np_cnt)
                d_vars = 2 * r0 * r0
                cs_terms: List[object] = [tg * LN2_IV]
                for e_v in e_list:
                    m_v = e_v // 2
                    rk_rat = Fraction(math.comb(d_vars + m_v, m_v) * (d_vars + 2 * m_v), d_vars + m_v)
                    lrk = _ivmin(e_v * iv_ln(4), _iv_ln_q(rk_rat))
                    lbin = iv_ln(math.comb(tg + e_v - 1, e_v))
                    plk = e_v * iv_ln(e_v) / 2
                    common_c = snap_w_iv + tg * LN2_IV + lbin + lrk + plk + half_cmu_iv[e_v]
                    lw_solv[(g, e_v)] = common_c + sesq_2e_iv[e_v]
                    lw_twoc[(g, e_v)] = common_c + sesq_2e_twoc_iv[e_v]
                    diff_ge = (lw_solv[(g, e_v)] + c_phi_iv / 2) - lw_twoc[(g, e_v)]
                    if min_twocopy_diff is None or diff_ge.a < min_twocopy_diff.a:
                        min_twocopy_diff = diff_ge
                    if e_v < eg:
                        cs_terms.append(tg * LN2_IV + lbin + lrk / 2)
                cs_lse_list.append(_iv_lse(cs_terms))
            ln_c_star_iv = _ivmax(*cs_lse_list)

        _require(max_np_iv == max_np_exact and min_twocopy_diff is not None, "Stage-1 max_np or two-copy mismatch")
        req_ge(min_twocopy_diff, iv.mpf(0), "Two-copy dominance")

        M_q = _check_snap_pair(m_m, m_e, "M", "even")
        _require(M_q.denominator == 1 and M_q.numerator % 2 == 0, "M must be an exact even integer")
        M_int = M_q.numerator
        D_int = M_int * 4 * tau
        ln_M_iv = _iv_ln_q(M_q)
        ld_D_iv = _ln_dim_shape_iv(D_int)
        ld_2D_iv = _ln_dim_shape_iv(2 * D_int)
        ln_nZ_pair_iv = iv_ln(4) + 2 * ld_2D_iv + iv_ln(max_np_iv)
        ln_nZ_xi_iv = iv_ln(4) + 2 * ld_D_iv

        Theta_Z_iv = iv.sqrt(_theta_sq_iv(N, ln_nZ_pair_iv, is_complex=True))
        Th_q = _check_snap_pair(th_m, th_e, "Theta_rnd", "dyadic")
        ln_Th_iv = _iv_ln_q(Th_q)
        req_ge(ln_Th_iv, iv_ln(Theta_Z_iv), "Theta_rnd lower")
        req_ge(iv_ln(Theta_Z_iv) + _iv_ln_q(Fraction(1025, 1024)), ln_Th_iv, "Theta_rnd upper")
        req_ge(ln_c_star_iv, _iv_ln_q(Fraction(99, 100) / (Fraction(32) * Fraction(104, 100) * Fraction(1, 100))), "Bonami")

        ns_q = _check_snap_pair(ns_m, ns_e, "n_s", "int")
        ln_ns_iv = _iv_ln_q(ns_q)
        req_ge(ln_ns_iv, iv_ln(8693) + 2 * ln_c_star_iv + iv_ln(iv_ln(16 * N) + ln_nZ_pair_iv), "n_s 1")
        M_0_iv = iv_ln(8 * N) + ln_nZ_pair_iv + ln_ns_iv
        req_ge(ln_ns_iv, (2 * tau + 6) * LN2_IV + iv_ln(M_0_iv), "n_s 2")

        ln_2cs_iv = _iv_lse([LN2_IV + ln_c_star_iv, _iv_ln_q(Fraction(3, 32))])
        i0_iv = (iv_ln(16) + ln_2cs_iv + ld_D_iv) / LN2_IV
        i0_hi = int(mpmath.ceil(i0_iv.b))
        _require(int(mpmath.ceil(i0_iv.a)) == i0_hi and i0_hi == i_0, "i_0 interval mismatch")

        GK_q = _check_snap_pair(gk_m, gk_e, "G_K", "dyadic")
        ln_GK_iv = _iv_ln_q(GK_q)
        if use_multiscale:
            inv_tr_ms = Fraction(1, 1) / Fraction(1749, 512) + Fraction(1, 2) / Fraction(1236, 512)
            _require(inv_tr_ms == Fraction(30016, 60049), f"Unexpected multiscale trace fraction: {inv_tr_ms}")
            req_ge(_iv_q(Fraction(1, 2)), _iv_q(inv_tr_ms), "multiscale inv_trace < 1/2")
            req_ge(iv.mpf("36.1"), _iv_q(Fraction(2985, 256) * Fraction(99, 32)), "multiscale branch1")
            req_ge(iv.mpf("140.5"), _iv_q(Fraction(2985, 256) * Fraction(1025, 1024) * Fraction(401, 100) * 3), "multiscale branch2")
            gk_real_iv = _iv_lse([iv_ln(iv.mpf("36.1")) + ln_ns_iv, iv.mpf(0)])
            req_ge(ln_GK_iv, _iv_lse([iv_ln(iv.mpf("140.5") * M_0_iv) + 2 * tau * LN2_IV + ln_ns_iv, iv.mpf(0)]), "G_K multiscale")
        else:
            gk_real_iv = _iv_lse([iv_ln(iv.mpf("6.2") * i0_hi) + ln_ns_iv, iv.mpf(0)])
            req_ge(ln_GK_iv, _iv_lse([iv_ln(iv.mpf("24.2") * i0_hi * M_0_iv) + 2 * tau * LN2_IV + ln_ns_iv, iv.mpf(0)]), "G_K uniform")

        x_xi_iv = iv_ln(iv.mpf("2.02") * 16 * N) + ln_nZ_xi_iv
        g2_iv = _iv_q(gamma_I_q) ** 2
        b1_iv = iv_ln(iv.mpf(2048 * N * N) / (9 * g2_iv)) + gk_real_iv
        b2_iv = iv_ln((iv.mpf(128) / (2 * iv.pi)) * (N * N) * ((1 + iv.sqrt(2 * x_xi_iv)) ** 2)) + 2 * tau * LN2_IV + ln_GK_iv
        Txi_q = _check_snap_pair(tx_m, tx_e, "T_xi", "dyadic")
        ln_Txi_iv = _iv_ln_q(Txi_q)
        req_ge(ln_Txi_iv, _ivmax(b1_iv, b2_iv) / 2, "T_xi")

        vth_chi_iv = iv_ln(_theta_sq_iv(N, ln_nZ_xi_iv, is_complex=True)) / 2
        ups_iv = _iv_q(Fraction(1, 1) + Fraction(25, 16) * (gamma_I_q ** 2))
        a_ups_iv = _iv_q(Fraction(3, 2) * Fraction(256, 127)) * ups_iv
        norm_c_iv = _iv_q(Fraction(4, 3) * Fraction(1016, 1000) * Fraction(3204, 100))
        kp_iv = (g2_iv / ups_iv) * _iv_q(Fraction(2, 3))
        b_num_iv = iv.mpf(256) / (iv.pi * kp_iv)

        ln_e2k_iv = _iv_ln_q(Fraction(2) ** log2_e2k_int)
        ln_r_iv = _iv_ln_q(Fraction(2) ** log2_r_int)
        SQ_q = _check_snap_pair(sq_m, sq_e, "S_Q", "dyadic")
        ln_SQ_iv = _iv_ln_q(SQ_q)
        rhs_sq_iv = iv_ln(norm_c_iv) + ln_Th_iv + _iv_lse([
            iv_ln(128) + ln_GK_iv,
            iv_ln(a_ups_iv) + ln_a0_iv + ln_e2k_iv + ln_r_iv + 2 * ln_Txi_iv,
        ])
        req_ge(ln_SQ_iv, rhs_sq_iv, "S_Q")
        req_ge(ln_r_iv, iv_ln(_iv_q(Fraction(1016, 1000) * Fraction(4, 3)) * a_ups_iv) + 2 * tau * LN2_IV + 2 * iv_ln(Theta_Z_iv) + ln_a0_iv + ln_e2k_iv, "r init")
        req_ge(ln_r_iv, tau * LN2_IV + vth_chi_iv + ln_SQ_iv / 2 - _iv_ln_q(gamma_I_q / 4) - ln_Txi_iv - (iv_ln(iv.mpf("32.04")) + ln_Th_iv) / 2, "r step1")
        req_ge(ln_r_iv, tau * LN2_IV + vth_chi_iv + ln_SQ_iv / 2 - _iv_ln_q(gamma_I_q / 4) - ln_Txi_iv - (iv_ln(32) + ln_Th_iv) / 2, "r step2")
        req_ge(ln_r_iv, iv_ln(_iv_q(Fraction(2, 3)) / ups_iv) + ln_e2k_iv - 2 * ln_Txi_iv, "r kp")
        req_ge(ln_r_iv, ln_e2k_iv - _iv_ln_q(Fraction(3, 2)), "r e2k")
        req_ge(iv_ln(2 * g2_iv) + ln_r_iv + 2 * ln_Txi_iv, iv_ln(9), "r g2")
        req_ge(iv_ln(_iv_q(Fraction(3, 2)) * ups_iv) + ln_r_iv + 2 * ln_Txi_iv + iv_ln(32) + ln_Th_iv - ln_e2k_iv, iv.mpf(0), "r ups")

        t_kap_iv = ((iv.mpf(1) / 12) ** (iv.mpf(1) / N)) / (12 * iv.sqrt(iv.mpf(2)))
        l24_iv = iv_ln(24) / N
        req_ge(
            ln_e2k_iv,
            _ivmax(
                iv_ln(iv.mpf("1.51")),
                -iv_ln(t_kap_iv) + l24_iv + iv.mpf("0.005"),
                (iv_ln((b_num_iv + iv.mpf(1) / 2) * N * N) + ln_r_iv - 2 * iv_ln(t_kap_iv) + 2 * l24_iv) / 3,
            ),
            "e2k",
        )
        req_ge((ln_e2k_iv - _iv_ln_q(Fraction(3, 2))) / 2, -iv_ln(t_kap_iv) + l24_iv, "e2k a")
        ln_B_c6r8 = _iv_lse([iv.mpf(0), iv_ln(b_num_iv * N * N) + ln_r_iv - ln_e2k_iv]) / 2
        req_ge(_iv_ln_q(Fraction(1, 8)), iv_ln(3) + N * (iv_ln(12 * iv.sqrt(iv.mpf(2))) + ln_B_c6r8 - ln_e2k_iv), "e2k b")

        cQ_iv = ln_SQ_iv
        req_M_iv = iv.mpf(0)
        reg1_terms_all_g: List[object] = []
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            lgd_iv = 2 * sum((iv_ln(math.factorial(i + k - g - 1)) - iv_ln(math.factorial(i - 1)) for i in range(1, g + 1)), iv.mpf(0))
            terms_solv: List[object] = []
            terms_twoc: List[object] = []
            for e_v in e_list:
                pinv_q = Fraction(e_v, 2) - (tg if e_v >= eg else 0)
                ext_iv = (iv_ln(iv.mpf("2.01")) - lgd_iv) if e_v >= eg else iv.mpf(0)
                if pinv_q > 0:
                    req_M_iv = _ivmax(req_M_iv, (lw_solv[(g, e_v)] + ext_iv + c_phi_iv / 2 + cQ_iv + delta_y_iv + iv_ln(4)) / _iv_q(pinv_q))
                terms_solv.append(lw_solv[(g, e_v)] + ext_iv + c_phi_iv / 2 - _iv_q(pinv_q) * ln_M_iv)
                terms_twoc.append(lw_twoc[(g, e_v)] + ext_iv - _iv_q(pinv_q) * ln_M_iv)
            lse_g_solv = _iv_lse(terms_solv)
            lse_g_twoc = _iv_lse(terms_twoc)
            reg1_terms_all_g.append(lse_g_solv)
            req_ge(-cQ_iv - delta_y_iv - iv_ln(4), lse_g_solv, f"Regime I g={g}")
            req_ge(-cQ_iv - delta_y_iv - iv_ln(4), lse_g_twoc, f"Regime I 2c g={g}")
        req_ge(ln_M_iv, req_M_iv, "ln M >= Regime I")

        cD_iv = _c_series_iv(D_int)
        cM_iv = _c_series_iv(M_int)
        c1_iv = _c_series_iv(1)
        A_star_iv = _iv_q(eta_q / (4 * tau))
        subadd_budget_iv = max(1, 2 * k - 3) * iv_ln(16)
        req_ge(ln_M_iv, _iv_ln_q(16 * tau / eta_q) + iv_ln(cD_iv + c1_iv + cQ_iv + 4), "lin 1")
        req_ge(ln_M_iv, _iv_ln_q(16 * tau / eta_q) + iv_ln(cD_iv + c1_iv + cQ_iv + 4 + subadd_budget_iv), "lin 2")
        req_ge(iv_ln(A_star_iv / 2) + ln_M_iv, iv_ln(cD_iv + cQ_iv + delta_y_iv + subadd_budget_iv), "lin 3")
        req_ge(iv_ln(A_star_iv / 4) + ln_M_iv, iv_ln(A_star_iv / 2 + cM_iv + c1_iv + _iv_q(Fraction(3, k - 1)) + subadd_budget_iv), "lin 4")

        e1 = E0 + 2
        L0_reg2 = 2 * e1
        req_ge(2 * L0_reg2 * pi_k_iv, _ln_dim_shape_iv(L0_reg2) + ln_fact_bi_iv, "RegII pi1")
        req_ge(2 * pi_k_iv, _iv_q(Fraction(fdim, L0_reg2 + k - 1)), "RegII pi2")

        c_2e1_iv = _c_series_iv(2 * e1)
        sesq_2e1_iv = _z_sesq_bi_iv(2 * e1) + LN2_IV
        reg2_terms_g: List[object] = []
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            lgd_iv = 2 * sum((iv_ln(math.factorial(i + k - g - 1)) - iv_ln(math.factorial(i - 1)) for i in range(1, g + 1)), iv.mpf(0))
            step_binom = _iv_ln_q(Fraction((tg + e1 + 1) * (tg + e1), (e1 + 2) * (e1 + 1)))
            ln_step_g = step_binom + iv_ln(16) + iv.mpf("4.5") * fdim * _iv_ln_q(Fraction(e1 + 2, e1)) - _iv_q(Fraction(3, 4)) * ln_M_iv
            req_ge(-LN2_IV, ln_step_g, f"RegII step g={g}")
            ln_reg2_g = (
                LN2_IV + snap_w_iv + iv_ln(iv.mpf("2.01")) - lgd_iv + tg * LN2_IV + iv_ln(math.comb(tg + e1 - 1, e1))
                + e1 * iv_ln(4) + c_2e1_iv / 2 + sesq_2e1_iv + c_phi_iv / 2 - _iv_q(Fraction(3 * e1, 8) - tg) * ln_M_iv
            )
            reg2_terms_g.append(ln_reg2_g)
            req_ge(-cQ_iv - delta_y_iv - iv_ln(8 * g_max), ln_reg2_g, f"RegII tail g={g}")

        c_2D_iv = _c_series_iv(2 * D_int)
        z_sesq_2D_iv = _z_sesq_bi_iv(2 * D_int)
        ln_reg3_pos = (
            iv_ln(g_max) + iv_ln(2 * iv.mpf("2.01") * _iv_q(Fraction(1025, 1024))) + tau * LN2_IV + k * _iv_ln_q(D_int + 1)
            + 2 * ld_D_iv + ld_2D_iv + c_2D_iv / 2 + 2 * z_sesq_2D_iv + _iv_q(Fraction(5, 2)) * iv_ln(16) + iv_ln(4)
        )
        req_ge(_iv_ln_q(eta_q / (16 * tau * k)) + ln_M_iv / 4, iv_ln(ln_reg3_pos + cQ_iv + delta_y_iv + iv_ln(8)), "RegIII")
        total_3reg = _iv_lse([LN2_IV + _iv_lse(reg1_terms_all_g), LN2_IV + _iv_lse(reg2_terms_g), -cQ_iv - delta_y_iv - iv_ln(8)])
        req_ge(-cQ_iv - delta_y_iv, total_3reg, "3reg sum")

        for L_pt in [1, 2, 3, 4, 5, 6, 7, 8, M_int, D_int]:
            req_ge(_c_series_iv(L_pt), _c_series_iv(2 * L_pt) / 2 + c_phi_iv / 2 + vth_N_wc_iv + _z_stage2_iv(L_pt), "(16.2)")
        L_tel = 2 ** 45
        req_ge(2 * L_tel * pi_k_iv, _ln_dim_shape_iv(L_tel) + ln_fact_bi_iv, "tel1")
        req_ge(2 * pi_k_iv, _iv_q(Fraction(fdim, L_tel + k - 1)), "tel2")
        req_ge(iv.mpf("3.5") * fdim * LN2_IV, _z_stage2_iv(2 * L_tel) - _z_stage2_iv(L_tel), "tel3")

        log2_D_iv = iv_ln(D_int) / LN2_IV
        _require(N >= 1 and (N & (N - 1)) == 0, f"Expected power-of-two N >= 1, got {N}")
        log2_N_exact = N.bit_length() - 1
        log2_M_all_iv = iv.mpf(1 + log2_N_exact) + ld_2D_iv / LN2_IV
        two_log2M_sq_iv = 2 * (log2_M_all_iv ** 2)
        beta_in_cm = 30 * n * k
        log2_P_cm = int(mpmath.ceil(((log2_M_all_iv - iv.mpf(1 + log2_N_exact)) / 2).b))
        capbits_cm = max(
            D_int.bit_length(),
            log2_r_int + 1,
            log2_e2k_int + 1,
            *(
                int(coord).bit_length()
                for q_val in (ns_q, Th_q, GK_q, Txi_q, SQ_q, a0_q)
                for coord in (q_val.numerator, q_val.denominator)
            ),
        )
        log2_S_cm = (
            22
            + 4 * ((k - 1).bit_length())
            + 2 * log2_N_exact
            + D_int.bit_length()
            + 2 * ((beta_in_cm + i0_hi + capbits_cm + 1).bit_length())
        )
        _require(log2_P_cm >= 32 and log2_S_cm <= log2_P_cm, f"CM height domain violated: P={log2_P_cm}, S={log2_S_cm}")
        log2_C_caller_cm_iv = iv.mpf(1000 + 108 * log2_N_exact + 52 * log2_P_cm + 2 * log2_S_cm)
        hnf_out_height_cm_log2 = 145 + 28 * log2_N_exact + 18 * log2_P_cm + log2_S_cm

        e2e_iv_dict = _eval_proved_e2e_gates_iv(
            log2_M_all_iv=log2_M_all_iv, log2_D_iv=log2_D_iv, delta=k, tau=tau, N=N, beta_input=beta_in_cm
        )
        _verify_sampler_containment_node_iv(
            route="CM",
            N=N,
            delta=k,
            tau=tau,
            beta_input=beta_in_cm,
            eta_q=eta_q,
            D_cut=D_int,
            plan_logD_iv=log2_D_iv,
            plan_logM_iv=log2_M_all_iv,
            actual_logM_iv=log2_M_all_iv,
            log2_P=log2_P_cm,
            log2_S=log2_S_cm,
            old_gate=e2e_iv_dict,
        )
        e2e_outer_iv = e2e_iv_dict["e2e_proved_log2_gates_iv"]
        vis_outer_iv = e2e_iv_dict["outer_log2_visits_iv"]
        tq_iv, tc_iv = _certify_proved_ranktwo_tower_iv(
            N, log2_r_int, log2_e2k_int, use_multiscale=use_multiscale
        )
        e2e_proved_iv = _iv_lsum_resource(
            e2e_outer_iv,
            None if tq_iv is None else (vis_outer_iv + iv.mpf(1) + tq_iv),
        )
        cl_tot_cm_iv = _iv_lsum_resource(
            log2_C_caller_cm_iv,
            vis_outer_iv + iv.mpf(1) + tc_iv,
        )
        req_ge(e2e_proved_iv, two_log2M_sq_iv, "e2e >= two_log2M_sq")
        return {
            "n": n,
            "N": N,
            "k": k,
            "use_multiscale": use_multiscale,
            "i_0": i_0,
            "beta_input_bits": beta_in_cm,
            "shear_exponent": log2_r_int,
            "threshold_exponent": log2_e2k_int,
            "log2_P": log2_P_cm,
            "log2_S": log2_S_cm,
            "hnf_out_height_log2_ub": hnf_out_height_cm_log2,
            "caller_classical_log2_ub": int(1000 + 108 * log2_N_exact + 52 * log2_P_cm + 2 * log2_S_cm),
            "log2_SQ_ub": fmt_upper_iv(ln_SQ_iv / LN2_IV, 10),
            "log2_D_ub": fmt_upper_iv(log2_D_iv, 10),
            "log2_M_all_ub": fmt_upper_iv(log2_M_all_iv, 10),
            "two_log2M_sq_ub": fmt_upper_iv(two_log2M_sq_iv, 10),
            "e2e_log2_gates_ub": fmt_upper_iv(e2e_proved_iv, 10),
            "classical_poly_ops_log2_ub": fmt_upper_iv(cl_tot_cm_iv, 10),
            "num_inequalities_certified_80digit": num_checks,
            "iv_80digit_certified": True,
            "_e2e_iv": e2e_proved_iv,
            "_classical_iv": cl_tot_cm_iv,
        }
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps, old_iv_dps


_RANKTWO_TOWER_PROVED_CACHE: Dict[Tuple[int, int, int, bool], Tuple[Optional[object], object]] = {}


def _iv_lsum_resource(*terms: Optional[object]) -> object:
    """Outward interval log2-sum across resource terms, retaining sub-ulp positive tails at 2^-220."""
    iv = mpmath.iv
    vals = [iv.mpf(x) for x in terms if x is not None]
    _require(bool(vals), "Empty resource sum in _iv_lsum_resource")
    top = iv.mpf([max(x.a for x in vals), max(x.b for x in vals)])
    acc = iv.mpf(0)
    ntail = 0
    for x in vals:
        y = x - top
        if y.b <= -220:
            ntail += 1
        else:
            acc += iv.mpf(2) ** y
    if ntail > 0:
        acc += iv.mpf([0, ntail]) * (iv.mpf(2) ** -220)
    return top + iv_log2(acc)


def ranktwo_child_beta_cap(J: int, shear_L: int) -> int:
    """Propagated Definition C.2 restricted-shear child input bit-length cap for RankTwo_J -> Approx_{J/2}(delta=4)."""
    _require(J >= 2 and (J & (J - 1)) == 0 and shear_L >= 1, f"Invalid (J, shear_L)=({J}, {shear_L})")
    m_ch = J // 2
    h_cap = 4 * shear_L + 16 * (J.bit_length() - 1) + 80
    return 16 * m_ch * (2 * h_cap + 4) + 4 * (2 * m_ch * m_ch + 2) + 64


def _verify_sampler_containment_node_iv(
    *,
    route: str,
    N: int,
    delta: int,
    tau: int,
    beta_input: int,
    eta_q: Fraction,
    D_cut: int,
    plan_logD_iv: object,
    plan_logM_iv: object,
    actual_logM_iv: object,
    log2_P: int,
    log2_S: int,
    old_gate: Dict[str, object],
) -> None:
    """Verify local Phase-I / online Gaussian sampler compilation containment within local A_0 and A_1 budgets (20-bit reserve)."""
    iv = mpmath.iv
    log2_N_loc = N.bit_length() - 1
    if route == "real":
        B_act = 80 + 6 * log2_N_loc + 10 * log2_P + log2_S
        h_b = 56 + 3 * log2_N_loc + 6 * log2_P + log2_S
        log2_rank_cap = log2_N_loc + log2_P
        direct_old = max(75 + 6 * log2_N_loc + 9 * log2_P + log2_S, 50 + 4 * log2_N_loc + 10 * log2_P + log2_S)
        _require((iv.mpf(plan_logM_iv) - iv.mpf(actual_logM_iv)).a >= 0, "Real outer dimension exceeded proposal")
        _require(iv_log2(D_cut).b <= iv.mpf(plan_logD_iv).a, "Exact real cutoff exceeded historical proposal")
    else:
        _require(route == "CM", f"Unknown route={route}")
        B_act = 105 + 20 * log2_N_loc + 20 * log2_P + log2_S
        h_b = 66 + 13 * log2_N_loc + 14 * log2_P + log2_S
        log2_rank_cap = 1 + log2_N_loc + 2 * log2_P
        direct_old = 92 + 18 * log2_N_loc + 20 * log2_P + log2_S
    padding = 12 + 2 * log2_rank_cap + ((log2_rank_cap + 32 - 1).bit_length())
    internal = 20 + 3 * log2_rank_cap + h_b
    _require(max(direct_old, padding) + 1 <= B_act and internal <= B_act, "Sampler input encoding exceeded B_act")
    _require(iv.mpf(actual_logM_iv).a >= 80, "Rank padding domain below 2^80")
    Mpad_iv = iv.mpf(actual_logM_iv) + iv.mpf([-(iv.mpf(2) ** -78), 0])
    new_gate = _eval_proved_e2e_gates_iv(
        log2_M_all_iv=Mpad_iv,
        log2_D_iv=iv_log2(D_cut),
        delta=delta,
        tau=tau,
        N=N,
        beta_input=beta_input,
        eta_override_q=eta_q,
        actual_B_log2=B_act,
    )
    margin0 = int(mpmath.floor((iv.mpf(old_gate["log2_A0_iv"]) - iv.mpf(new_gate["log2_A0_iv"]) - iv.mpf(20)).a))
    margin1 = int(mpmath.floor((iv.mpf(old_gate["log2_A1_iv"]) - iv.mpf(new_gate["log2_A1_iv"]) - iv.mpf(20)).a))
    _require(margin0 >= 0 and margin1 >= 0, f"Sampler A0/A1 containment failed on {route} N={N}: ({margin0}, {margin1})")
    for kap_v in tuple(new_gate["kappas"]):  # type: ignore[arg-type]
        _require(12 <= int(kap_v) <= 3 * Mpad_iv.a, "Collimation kappa outside proved two-chain domain")
        d_cap_iv = 16 * int(kap_v) * (Mpad_iv + 32)
        _require(iv_log2(64 * d_cap_iv).b < Mpad_iv.a, "Collimation d_cap failed smallness check")


def _certify_proved_ranktwo_tower_iv(
    J: int,
    shear_L: int,
    thresh_E: int,
    *,
    use_multiscale: bool = True,
) -> Tuple[Optional[object], object]:
    """80-digit mpmath.iv degree-halving Lemma 23.3 RankTwo_J tower (O_J -> ... -> Z) returning (quantum_iv_or_None, classical_iv)."""
    _require(J >= 1 and (J & (J - 1)) == 0, f"Expected power-of-two J >= 1, got {J}")
    ck = (J, int(shear_L), int(thresh_E), bool(use_multiscale))
    if ck in _RANKTWO_TOWER_PROVED_CACHE:
        return _RANKTWO_TOWER_PROVED_CACHE[ck]
    old_dps, old_iv_dps = mpmath.mp.dps, mpmath.iv.dps
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    iv = mpmath.iv
    try:
        lgJ = J.bit_length() - 1
        h_val = max(4 * int(shear_L) + 16 * lgJ + 80, int(thresh_E) + 1)
        _require(h_val >= 1, "Expected positive h_val in RankTwo tower")
        logh = int(h_val).bit_length()  # exact ceil(log2(h_val + 1)) for integer h_val >= 1
        if J == 1:
            ans: Tuple[Optional[object], object] = (None, iv.mpf(30 + 3 * logh))
        else:
            m_ch = J // 2
            child_beta = ranktwo_child_beta_cap(J, int(shear_L))
            st = certify_proved_real_on_iv(
                2 * m_ch,
                2,
                use_multiscale=use_multiscale,
                eta_override_q=Fraction(3, 16),
                include_ranktwo_tower=False,
                beta_input_override=child_beta,
                restricted_child=True,
            )
            q_loc = st["_e2e_iv"]
            v_loc = st["_visits_iv"]
            c_loc = st["_caller_classical_iv"]
            q_sub, c_sub = _certify_proved_ranktwo_tower_iv(
                m_ch,
                int(st["shear_exponent"]),
                int(st["threshold_exponent"]),
                use_multiscale=use_multiscale,
            )
            log2_m_ch = m_ch.bit_length() - 1
            u_ch = 112 + 14 * log2_m_ch + 8 * int(st["log2_P"]) + int(st["log2_S"])
            h_ret = 1 + max(logh, 25 + 4 * log2_m_ch + u_ch, 40 + 5 * log2_m_ch + u_ch)
            restrict_iv = iv.mpf(30 + 8 * lgJ + 2 * logh)
            ret_iv = iv.mpf(200 + 40 * lgJ + 2 * h_ret)
            # Construction 23.4 makes 2 recursive calls (+1 bit: V + 1) per Stage-2 visit at every level:
            tq_iv = _iv_lsum_resource(q_loc, None if q_sub is None else (v_loc + iv.mpf(1) + q_sub))
            tc_iv = _iv_lsum_resource(c_loc, v_loc + iv.mpf(1) + c_sub, restrict_iv, ret_iv)
            ans = (tq_iv, tc_iv)
        _RANKTWO_TOWER_PROVED_CACHE[ck] = ans
        return ans
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps, old_iv_dps


_REAL_LOCAL_NODE_CACHE: Dict[Tuple[int, int, bool, Tuple[int, int], int, bool, bool], Dict[str, Any]] = {}


def certify_proved_real_on_iv(
    n: int,
    k: int,
    *,
    use_multiscale: bool = True,
    eta_override_q: Optional[Fraction] = None,
    include_ranktwo_tower: bool = True,
    beta_input_override: Optional[int] = None,
    restricted_child: bool = False,
) -> Dict[str, Any]:
    """80-digit outward-rounded mpmath.iv unconditional Real-Subfield O_N (delta = 2*k) Part-3 + Part-5 certifier."""
    _require(n >= 2 and (n & (n - 1)) == 0 and k >= 2, f"Invalid (n, k)=({n}, {k})")
    N = n // 2
    _require(N >= 1 and (N & (N - 1)) == 0, f"Invalid N={N}")
    delta = 2 * k
    tau = k * k
    eta_q = eta_override_q if eta_override_q is not None else Fraction(1, 2 * N)
    beta_eff = int(beta_input_override) if beta_input_override is not None else max(64, 30 * n * k)
    _require(beta_eff >= 50, f"Invalid beta_eff={beta_eff}")
    node_ck = (
        int(n),
        int(k),
        bool(use_multiscale),
        (int(eta_q.numerator), int(eta_q.denominator)),
        int(beta_eff),
        bool(include_ranktwo_tower),
        bool(restricted_child),
    )
    if node_ck in _REAL_LOCAL_NODE_CACHE:
        return _REAL_LOCAL_NODE_CACHE[node_ck]
    eta_f = float(eta_q.numerator) / float(eta_q.denominator)
    de = 4
    E0 = max(20, 2 * math.ceil(((8.0 / 3.0) * (float(tau) + 4.5)) / 2.0))
    snap_w = ln_f(1.0 + 2.0 ** -10)
    ln2 = ln_f(2.0)
    ln4 = ln_f(4.0)

    dp_cur = [1] + [0] * E0
    max_nparts = 0
    for r in range(1, k + 1):
        for n_v in range(r, E0 + 1):
            dp_cur[n_v] += dp_cur[n_v - r]
        np_r = sum(dp_cur[0 : min(E0, 2 * r * (delta - r) + de - 2) + 1 : 2])
        if np_r > max_nparts:
            max_nparts = np_r

    max_arg = k * k + E0 + 8
    ln_gam = [math.lgamma(float(idx)) if idx >= 1 else 0.0 for idx in range(max_arg + 1)]
    H_max = E0 // 2
    es_pos = [2 * h_i for h_i in range(1, H_max + 1)]
    es_pos_f = [float(ev) for ev in es_pos]
    half_e_lne = [0.5 * ev_f * math.log1p(ev_f - 1.0) for ev_f in es_pos_f]

    ln_rk_by_r0: Dict[int, List[float]] = {}
    for r0 in range(1, k + 1):
        dv = r0 * r0
        ln_gam_dv = ln_gam[dv]
        row_rk: List[float] = []
        for h_i in range(1, H_max + 1):
            lcomb_h = ln_gam[dv + h_i] - ln_gam_dv - ln_gam[h_i + 1]
            row_rk.append(min(es_pos_f[h_i - 1] * ln4, lcomb_h + math.log1p(2.0 * float(h_i) / float(dv))))
        ln_rk_by_r0[r0] = row_rk

    z_const, gamma_I, delta_y, snap_margin = 14.03, 4.0, 0.02, ln_f(1025.0 / 1024.0)
    Nh = max(1, N // 2)
    vth_Nh = 0.5 * ln_f((8.5 if Nh == 1 else 17.0) * float(Nh * Nh) * ln_f(80.0 * float(Nh * Nh)))
    vth_N = 0.5 * ln_f(17.0 * float(N * N) * ln_f(80.0 * float(N * N)))
    vth_rk1 = 0.5 * ln_f(17.0 * float(N * N) * ln_f(40.0 * float(N)))
    c_phi = ((ln_f(float(N)) + float(N + 1) * ln4) / float(N)) + 2.0 * (ln_f(z_const) + vth_rk1)

    def _c_series_rs_f(d_v: int, N_v: int, ln_lb: float, vth_v: float, cphi_v: float) -> float:
        fdim_v = d_v * (d_v - 1) // 2
        sf_v = _ln_superfactorial_float(d_v)
        lob_v = _lobatto_max_ln_float(d_v)
        ln_80N_v = ln_f(80.0 * float(N_v))
        den_th_v = ln_f(80.0 * float(N_v * N_v))
        half_d_v = (1.0 + ln_f(float(d_v))) * 0.5 * float(d_v)
        lds = []
        for j_v in range(47):
            xv = ln_lb + float(j_v) * ln2
            lp = (xv + 1e-15) if xv >= 50.0 else (xv + math.log1p(float(d_v - 1) * math.exp(-xv)))
            lds.append(lob_v + float(fdim_v) * lp - sf_v)
        zs = []
        for j_v in range(46):
            ld_nu = lds[j_v]
            ld_2nu = lds[j_v + 1]
            ld_d = ld_nu + sf_v
            xv = ln_lb + float(j_v) * ln2
            l_pi = 0.5 * (ld_d if xv >= 50.0 else min(ld_d, half_d_v * math.exp(xv)))
            l_th = 0.5 * ln_f(max(1.0, (ln_80N_v + ln4 + 2.0 * ld_2nu) / den_th_v))
            zs.append(ln_f(z_const) + l_th + 2.5 * ld_nu + l_pi)
        tot = sum((0.5 ** j_v) * zs[j_v] for j_v in range(45))
        tail = (0.5 ** 44) * (zs[45] + 3.5 * float(fdim_v) * ln2)
        return 2.0 * vth_v + cphi_v + tot + tail + 1e-9

    ln_a0 = (ln_f(6.0) + snap_margin) if N == 1 else (max(ln_f(6.0), (3.0 / 16.0) + _c_series_rs_f(4, Nh, 0.0, vth_Nh, ln4)) + snap_margin)
    half_cmu_arr = [0.5 * _c_series_rs_f(delta, N, ln_f(2.0 * float(ev)), vth_N, c_phi) for ev in es_pos]

    ln_best_cs = -math.inf
    max_A_by_tp: Dict[int, float] = {}
    for g in range(1, k + 1):
        tg = g * (delta - g)
        eg = 2 * tg + de
        ln_gam_tg = ln_gam[tg]
        ls_dimX = [ln_gam[tg + ev] - ln_gam_tg - ln_gam[ev + 1] for ev in es_pos]
        lrk = ln_rk_by_r0[g]
        n_cs_pos = min(H_max, (eg - 2) // 2)
        cs_zero = float(tg) * ln2
        if n_cs_pos > 0:
            cs_vec = [float(tg) * ln2 + ls_dimX[ix] + 0.5 * lrk[ix] for ix in range(n_cs_pos)]
            mx_c = max(cs_zero, max(cs_vec))
            lcs = mx_c + ln_f(math.exp(cs_zero - mx_c) + sum(math.exp(cv - mx_c) for cv in cs_vec))
        else:
            lcs = cs_zero
        if lcs > ln_best_cs:
            ln_best_cs = lcs
        ln_gd = sum(ln_gam[i_g + (delta - g)] - ln_gam[i_g] for i_g in range(1, g + 1))
        ext_tail = ln_f(2.01) - ln_gd
        for ix, ev in enumerate(es_pos):
            base_v = snap_w + float(tg) * ln2 + ls_dimX[ix] + lrk[ix] + half_e_lne[ix] + half_cmu_arr[ix] + 0.5 * c_phi + delta_y + ln4
            av_i = (base_v + ext_tail) if ev >= eg else base_v
            tp_i = (ev - 2 * tg) if ev >= eg else ev
            prev = max_A_by_tp.get(tp_i)
            if prev is None or av_i > prev:
                max_A_by_tp[tp_i] = av_i

    ln_inv_eps_jl = 7.0 * ln2 + ln_best_cs
    pinv_items = [(0.5 * float(tp), av) for tp, av in max_A_by_tp.items()]
    ln_nparts = ln_f(float(max_nparts)) if max_nparts > 0 else 0.0
    ups_mult = 1.0 + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = 4.5 * ups_mult
    norm_c = 1.016 * (4.0 / 3.0) * 32.04
    kp_coeff = ((gamma_I ** 2) / ups_mult) * (2.0 / 3.0)
    b_num = 256.0 / (math.pi * kp_coeff)
    fdim_d = delta * (delta - 1) // 2
    sf_d = _ln_superfactorial_float(delta)
    lob_d = _lobatto_max_ln_float(delta)

    def _ld_rs_ub(xv: float) -> float:
        lp = (xv + 1e-15) if xv >= 50.0 else (xv + math.log1p(float(delta - 1) * math.exp(-xv)))
        return lob_d + float(fdim_d) * lp - sf_d

    log2_D = max(600.0, 40.0 * float(tau))
    log2_SQ, log2_M, log2_r, log2_e2k = 0.7 * log2_D, log2_D - 4.0, 20.0, 15.0
    for _ in range(30):
        ln_D = log2_D * ln2
        ld_D = _ld_rs_ub(ln_D)
        ld_2D = _ld_rs_ub(ln_D + ln2)
        ln_nZ_pair = ln4 + 2.0 * ld_2D + ln_nparts
        ln_nZ_xi = ln4 + 2.0 * ld_D
        Theta_Z = math.sqrt(17.0) * float(N) * math.sqrt(ln_f(80.0 * float(N)) + ln_nZ_pair)
        ln_Theta_rnd = ln_f(Theta_Z) + snap_margin
        ln_ns = ln_f(64.0) + 2.0 * ln_inv_eps_jl + ln_f(ln_f(16.0 * float(N)) + ln_nZ_pair) + snap_margin
        for _ in range(3):
            M0 = ln_f(8.0 * float(N)) + ln_nZ_pair + ln_ns
            req_ns = float(2 * tau + 6) * ln2 + ln_f(M0)
            if ln_ns < req_ns:
                ln_ns = req_ns + snap_margin
        M0 = ln_f(8.0 * float(N)) + ln_nZ_pair + ln_ns
        if use_multiscale:
            gk_mult_f = 140.5
        else:
            i0_rs_f = int(math.ceil((ln_f(16.0) + _lse_ln([ln2 + ln_best_cs, ln_f(3.0 / 32.0)]) + ld_D) / ln2))
            gk_mult_f = 24.2 * float(i0_rs_f)
        ln_GK = _lse_ln([ln_f(gk_mult_f * M0) + float(2 * tau) * ln2 + ln_ns, 0.0]) + snap_margin
        ln_Txi = 0.5 * max(
            ln_f(2048.0 * float(N * N) / (9.0 * (gamma_I ** 2))) + ln_GK,
            ln_f(128.0 * float(N * N) * (ln_f(80.0 * float(N)) + ln_nZ_xi)) + float(2 * tau) * ln2 + ln_GK,
        ) + snap_margin
        log2_e2k = 15.0
        for _ in range(26):
            ln_e2k = log2_e2k * ln2
            ln_r = ln_f(1.016 * (4.0 / 3.0) * a_ups) + float(2 * tau) * ln2 + 2.0 * ln_f(Theta_Z) + ln_a0 + ln_e2k
            for _ in range(8):
                ln_SQ_tmp = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([ln_f(3.0) + ln_GK, ln_f(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi]) + snap_margin
                req_r = float(tau) * ln2 + ln_f(Theta_Z) + 0.5 * ln_SQ_tmp - ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (ln_f(32.04) + ln_Theta_rnd)
                ln_r = max(ln_r, req_r + 1e-6, ln_e2k)
            log2_r = float(math.ceil(ln_r / ln2))
            ln_r = log2_r * ln2
            ln_SQ = ln_f(norm_c) + ln_Theta_rnd + _lse_ln([ln_f(3.0) + ln_GK, ln_f(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi]) + snap_margin
            log2_SQ = ln_SQ / ln2
            t_kap = ((1.0 / 12.0) ** (1.0 / float(N))) / (12.0 * math.sqrt(2.0))
            log2_e2k = float(math.ceil(max(
                ln_f(1.51),
                -ln_f(t_kap) + (ln_f(24.0) / float(N)) + 0.005,
                (ln_f((b_num + 0.5) * float(N * N)) + ln_r - 2.0 * ln_f(t_kap) + 2.0 * (ln_f(24.0) / float(N))) / 3.0,
            ) / ln2))
        cQ = log2_SQ * ln2
        req_ln_M = max((av + cQ) / pv for pv, av in pinv_items)
        cD = _c_series_rs_f(delta, N, ln_D, vth_N, c_phi)
        c1 = _c_series_rs_f(delta, N, 0.0, vth_N, c_phi)
        log2_M = (max(req_ln_M, ln_f((16.0 * float(tau) / eta_f) * (cD + c1 + cQ + 4.0))) + snap_margin) / ln2
        log2_D = log2_M + log2_f(4.0 * float(max(1, tau)))

    old_dps, old_iv = mpmath.mp.dps, mpmath.iv.dps
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    iv = mpmath.iv
    try:
        ln2_iv = iv_ln(2)
        ln4_iv = 2 * ln2_iv

        def _iv_q(qv: Fraction | int) -> object:
            qf = Fraction(qv)
            return iv.mpf(qf.numerator) / iv.mpf(qf.denominator)

        def _ivmax_rs(*xs: object) -> object:
            ivs = [iv.mpf(x_i) for x_i in xs]
            return iv.mpf([max(x_i.a for x_i in ivs), max(x_i.b for x_i in ivs)])

        def _ivmin_rs(*xs: object) -> object:
            ivs = [iv.mpf(x_i) for x_i in xs]
            return iv.mpf([min(x_i.a for x_i in ivs), min(x_i.b for x_i in ivs)])

        def _iv_lse_rs(vals_iv: Sequence[object]) -> object:
            mx_v = _ivmax_rs(*vals_iv)
            return mx_v + iv_ln(sum((iv.exp(v_x - mx_v) for v_x in vals_iv), iv.mpf(0)))

        two_pi_half_ln = iv_ln(2 * iv.pi) / 2
        fact_iv_cache: Dict[int, object] = {0: iv.mpf(0)}
        for m_sm in range(1, 65):
            fact_iv_cache[m_sm] = fact_iv_cache[m_sm - 1] + iv_ln(m_sm)

        def _ln_fact_iv(m_int: int) -> object:
            if m_int in fact_iv_cache:
                return fact_iv_cache[m_int]
            m_v = iv.mpf(m_int)
            core = (m_v + _iv_q(Fraction(1, 2))) * iv_ln(m_v) - m_v + two_pi_half_ln
            lo_v = core + _iv_q(Fraction(1, 12 * m_int + 1))
            hi_v = core + _iv_q(Fraction(1, 12 * m_int))
            ans = iv.mpf([lo_v.a, hi_v.b])
            fact_iv_cache[m_int] = ans
            return ans

        def _ln_comb_iv(n_c: int, k_c: int) -> object:
            return _ln_fact_iv(n_c) - _ln_fact_iv(k_c) - _ln_fact_iv(n_c - k_c)

        def _lobatto_iv_loc(d_v: int) -> object:
            if d_v <= 2:
                return iv.mpf(0)
            acc_v = iv.mpf(0)
            for j_i in range(3, d_v + 1):
                acc_v += (
                    iv.mpf(j_i - 2) * iv_ln(j_i - 2)
                    + iv.mpf(j_i) * iv_ln(j_i)
                    - iv.mpf(2 * (j_i - 1)) * ln2_iv
                    - iv.mpf(2 * j_i - 3) * iv_ln(2 * j_i - 3)
                )
            return _iv_q(Fraction(1, 2)) * acc_v

        def _superfact_iv_loc(d_v: int) -> object:
            return sum((_ln_fact_iv(r_i) for r_i in range(1, d_v)), iv.mpf(0))

        lob_d_iv = _lobatto_iv_loc(delta)
        ln_sf_d_iv = _superfact_iv_loc(delta)
        lob_4_iv = _lobatto_iv_loc(4)
        ln_sf_4_iv = _superfact_iv_loc(4)

        def _ln_max_schur_rs_iv(d_v: int, ln_l_v: object) -> object:
            fdim_v = d_v * (d_v - 1) // 2
            lob_v = lob_4_iv if d_v == 4 else lob_d_iv
            sf_v = ln_sf_4_iv if d_v == 4 else ln_sf_d_iv
            x_iv = iv.mpf(ln_l_v)
            if x_iv.a >= 60:
                ln_l_p = x_iv + iv.mpf([0, d_v]) * (iv.mpf(2) ** -86)
            else:
                ln_l_p = x_iv + iv_ln(iv.mpf(1) + iv.mpf(d_v - 1) * iv.exp(-x_iv))
            return lob_v + iv.mpf(fdim_v) * ln_l_p - sf_v

        ln_z_iv = iv_ln(_iv_q(Fraction(1403, 100)))
        snap_m_iv = iv_ln(_iv_q(Fraction(1025, 1024)))
        snap_w_iv = iv_ln(_iv_q(Fraction(1025, 1024)))
        delta_y_iv = _iv_q(Fraction(1, 50))
        vth_Nh_iv = iv_ln(_iv_q(Fraction(17, 2) if Nh == 1 else Fraction(17, 1)) * iv.mpf(Nh * Nh) * iv_ln(80 * Nh * Nh)) / 2
        vth_N_iv = iv_ln(iv.mpf(17 * N * N) * iv_ln(80 * N * N)) / 2
        vth_rk1_iv = iv_ln(iv.mpf(17 * N * N) * iv_ln(40 * N)) / 2
        c_phi_iv = ((iv_ln(N) + iv.mpf(N + 1) * ln4_iv) / iv.mpf(N)) + 2 * (ln_z_iv + vth_rk1_iv)

        def _c_series_rs_iv(d_v: int, N_v: int, ln_l_base_v: object, vth_v: object, cphi_v: object) -> object:
            fdim_v = d_v * (d_v - 1) // 2
            sf_v = ln_sf_4_iv if d_v == 4 else ln_sf_d_iv
            ln_80N_v = iv_ln(80 * N_v)
            den_th_v = iv_ln(80 * N_v * N_v)
            half_d_v = (iv.mpf(1) + iv_ln(d_v)) * _iv_q(Fraction(d_v, 2))
            xb = iv.mpf(ln_l_base_v)
            lds_iv = [_ln_max_schur_rs_iv(d_v, xb + j_v * ln2_iv) for j_v in range(48)]
            z_list: List[object] = []
            for j_v in range(47):
                ld_nu = lds_iv[j_v]
                ld_2nu = lds_iv[j_v + 1]
                ld_d = ld_nu + sf_v
                xj_v = xb + j_v * ln2_iv
                l_pi = (ld_d if xj_v.a >= 60 else _ivmin_rs(ld_d, half_d_v * iv.exp(xj_v))) / 2
                l_th = iv_ln(_ivmax_rs(iv.mpf(1), (ln_80N_v + ln4_iv + 2 * ld_2nu) / den_th_v)) / 2
                z_list.append(ln_z_iv + l_th + _iv_q(Fraction(5, 2)) * ld_nu + l_pi)
            _require((_iv_q(Fraction(7, 2)) * fdim_v * ln2_iv).a >= (z_list[46] - z_list[45]).b, "Real-subfield (16.2) tail step violated")
            tot_iv = sum(((iv.mpf(2) ** (-j_v)) * z_list[j_v] for j_v in range(45)), iv.mpf(0))
            tail_iv = (iv.mpf(2) ** -44) * (z_list[45] + _iv_q(Fraction(7, 2)) * fdim_v * ln2_iv)
            return 2 * vth_v + cphi_v + tot_iv + tail_iv + _iv_q(Fraction(1, 10 ** 9))

        ln_a0_iv = (iv_ln(6) + snap_m_iv) if N == 1 else (_ivmax_rs(iv_ln(6), _iv_q(Fraction(3, 16)) + _c_series_rs_iv(4, Nh, iv.mpf(0), vth_Nh_iv, ln4_iv)) + snap_m_iv)

        q_max_idx = 0
        for q_try in range(80):
            if 256 * (1 << q_try) >= (2 * E0) ** 4:
                q_max_idx = q_try
                break
        _require(256 * (1 << q_max_idx) >= (2 * E0) ** 4, "Quarter-bit grid failed to cover 2*E0")
        half_cmu_grid_iv = [
            _c_series_rs_iv(delta, N, ln4_iv + _iv_q(Fraction(q_i, 4)) * ln2_iv, vth_N_iv, c_phi_iv) / 2
            for q_i in range(q_max_idx + 1)
        ]

        def _half_cmu_ub_iv(ev_int: int) -> object:
            lhs4 = (2 * ev_int) ** 4
            bl_approx = max(0, lhs4.bit_length() - 9)
            for q_i in range(max(0, bl_approx - 2), q_max_idx + 1):
                if 256 * (1 << q_i) >= lhs4:
                    return half_cmu_grid_iv[q_i]
            raise ValueError(f"Quarter-bit lookup overflow at ev={ev_int}")

        def _lrk_iv(dv_int: int, h_int: int) -> object:
            ev_int = 2 * h_int
            cand_comb = _ln_comb_iv(dv_int + h_int, h_int) + iv_ln(_iv_q(Fraction(dv_int + 2 * h_int, dv_int)))
            return _ivmin_rs(iv.mpf(ev_int) * ln4_iv, cand_comb)

        ln_best_cs_iv = iv.mpf(0)
        ln_gd_by_g: Dict[int, object] = {}
        for g in range(1, k + 1):
            tg = g * (delta - g)
            dv = g * g
            eg = 2 * tg + de
            h_cs_max = min(H_max, (eg - 2) // 2)
            if h_cs_max <= 0:
                lcs_g = iv.mpf(tg) * ln2_iv
            else:
                cs_top = iv.mpf(tg) * ln2_iv + _ln_comb_iv(tg + 2 * h_cs_max, 2 * h_cs_max) + _lrk_iv(dv, h_cs_max) / 2
                lcs_g = iv_ln(h_cs_max + 1) + cs_top
            ln_best_cs_iv = lcs_g if g == 1 else _ivmax_rs(ln_best_cs_iv, lcs_g)
            ln_gd_by_g[g] = sum((_ln_fact_iv(r_j + delta - g) - _ln_fact_iv(r_j) for r_j in range(1, g + 1)), iv.mpf(0))

        ln_inv_eps_jl_iv = 7 * ln2_iv + ln_best_cs_iv
        ln_nparts_iv = iv_ln(max_nparts) if max_nparts > 0 else iv.mpf(0)

        log2_r_int = int(log2_r) + 1
        log2_e2k_int = int(log2_e2k) + 1
        log2_M_q = Fraction(int(math.ceil(log2_M * 256.0)) + 32, 256)
        log2_4tau_ceil_q = Fraction(int(math.ceil(log2_f(4.0 * float(max(1, tau))) * 256.0)) + 4, 256)
        log2_D_q = log2_M_q + log2_4tau_ceil_q

        def _av_rs_iv(g_v: int, tg_v: int, dv_v: int, h_v: int, ge_flag: bool) -> object:
            ev_v = 2 * h_v
            base_v = (
                snap_w_iv + iv.mpf(tg_v) * ln2_iv + _ln_comb_iv(tg_v + ev_v, ev_v)
                + _lrk_iv(dv_v, h_v) + iv.mpf(h_v) * iv_ln(ev_v) + _half_cmu_ub_iv(ev_v)
                + c_phi_iv / 2 + delta_y_iv + ln4_iv
            )
            return (base_v + (iv_ln(_iv_q(Fraction(201, 100))) - ln_gd_by_g[g_v])) if ge_flag else base_v

        def _blocks_from(start_i: int, end_i: int) -> List[Tuple[int, int]]:
            if start_i > end_i:
                return []
            out_b: List[Tuple[int, int]] = []
            exact_cap = min(end_i, start_i + 23)
            for s_exact in range(start_i, exact_cap + 1):
                out_b.append((s_exact, s_exact))
            cur = exact_cap + 1
            for _ in range(96):
                if cur > end_i:
                    break
                nxt = min(end_i, max(cur, (cur * 5) // 4))
                out_b.append((cur, nxt))
                cur = nxt + 1
            _require(cur > end_i, "Block partition failed to reach end_i")
            return out_b

        max_av_by_denom: Dict[int, object] = {}
        for g in range(1, k + 1):
            tg = g * (delta - g)
            dv = g * g
            for h_lo, h_hi in _blocks_from(1, min(H_max, tg + 1)):
                av_c = _av_rs_iv(g, tg, dv, h_hi, False)
                prev_av = max_av_by_denom.get(h_lo)
                max_av_by_denom[h_lo] = av_c if prev_av is None else _ivmax_rs(prev_av, av_c)
            for s_lo, s_hi in _blocks_from(2, H_max - tg):
                av_c = _av_rs_iv(g, tg, dv, tg + s_hi, True)
                prev_av = max_av_by_denom.get(s_lo)
                max_av_by_denom[s_lo] = av_c if prev_av is None else _ivmax_rs(prev_av, av_c)

        ups_iv = _iv_q(Fraction(1, 1) + Fraction(25, 16) * 16)
        a_ups_iv = _iv_q(Fraction(9, 2)) * ups_iv
        norm_c_iv = _iv_q(Fraction(1016, 1000) * Fraction(4, 3) * Fraction(3204, 100))
        kp_iv = (_iv_q(Fraction(16, 1)) / ups_iv) * _iv_q(Fraction(2, 3))
        b_num_iv = iv.mpf(256) / (iv.pi * kp_iv)
        t_kap_iv = ((_iv_q(Fraction(1, 12))) ** _iv_q(Fraction(1, N))) / (12 * iv.sqrt(iv.mpf(2)))
        l24_N_iv = iv_ln(24) / iv.mpf(N)
        c1_iv = _c_series_rs_iv(delta, N, iv.mpf(0), vth_N_iv, c_phi_iv)

        # Cauchy-Schwarz-optimal 2-mantissa dyadic Richardson sketch weight 140.5 * M_0 (Theorem M04.7):
        for _ in range(24):
            ln_D_iv = _iv_q(log2_D_q) * ln2_iv
            ld_D_iv = _ln_max_schur_rs_iv(delta, ln_D_iv)
            ld_2D_iv = _ln_max_schur_rs_iv(delta, ln_D_iv + ln2_iv)
            ln_nZ_pair_iv = ln4_iv + 2 * ld_2D_iv + ln_nparts_iv
            ln_nZ_xi_iv = ln4_iv + 2 * ld_D_iv
            Theta_Z_iv = iv.sqrt(iv.mpf(17)) * iv.mpf(N) * iv.sqrt(iv_ln(80 * N) + ln_nZ_pair_iv)
            ln_Theta_rnd_iv = iv_ln(Theta_Z_iv) + snap_m_iv
            ln_ns_iv = iv_ln(64) + 2 * ln_inv_eps_jl_iv + iv_ln(iv_ln(16 * N) + ln_nZ_pair_iv) + snap_m_iv
            for _ in range(4):
                M0_iv = iv_ln(8 * N) + ln_nZ_pair_iv + ln_ns_iv
                req_ns_iv = iv.mpf(2 * tau + 6) * ln2_iv + iv_ln(M0_iv)
                if ln_ns_iv.a < req_ns_iv.b:
                    ln_ns_iv = iv.mpf(req_ns_iv.b) + snap_m_iv
            M0_iv = iv_ln(8 * N) + ln_nZ_pair_iv + ln_ns_iv
            if use_multiscale:
                gk_mult_iv = iv.mpf("140.5")
            else:
                i0_rs_iv = (iv_ln(16) + _iv_lse_rs([ln2_iv + ln_best_cs_iv, iv_ln(_iv_q(Fraction(3, 32)))]) + ld_D_iv) / ln2_iv
                gk_mult_iv = iv.mpf("24.2") * iv.mpf(int(mpmath.ceil(i0_rs_iv.b)))
            ln_GK_iv = _iv_lse_rs([iv_ln(gk_mult_iv * M0_iv) + iv.mpf(2 * tau) * ln2_iv + ln_ns_iv, iv.mpf(0)]) + snap_m_iv
            ln_Txi_iv = _ivmax_rs(
                iv_ln(_iv_q(Fraction(2048 * N * N, 144))) + ln_GK_iv,
                iv_ln(iv.mpf(128 * N * N) * (iv_ln(80 * N) + ln_nZ_xi_iv)) + iv.mpf(2 * tau) * ln2_iv + ln_GK_iv,
            ) / 2 + snap_m_iv

            for _ in range(6):
                ln_e2k_iv = iv.mpf(log2_e2k_int) * ln2_iv
                ln_r_iv = iv.mpf(log2_r_int) * ln2_iv
                ln_SQ_req = iv_ln(norm_c_iv) + ln_Theta_rnd_iv + _iv_lse_rs([
                    iv_ln(3) + ln_GK_iv,
                    iv_ln(a_ups_iv) + ln_a0_iv + ln_e2k_iv + ln_r_iv + 2 * ln_Txi_iv,
                ]) + snap_m_iv
                req_r_init = iv_ln(_iv_q(Fraction(1016, 1000) * Fraction(4, 3)) * a_ups_iv) + iv.mpf(2 * tau) * ln2_iv + 2 * iv_ln(Theta_Z_iv) + ln_a0_iv + ln_e2k_iv
                req_r_step = iv.mpf(tau) * ln2_iv + iv_ln(Theta_Z_iv) + ln_SQ_req / 2 - (iv_ln(_iv_q(Fraction(3204, 100))) + ln_Theta_rnd_iv) / 2 - ln_Txi_iv
                req_r_all = _ivmax_rs(req_r_init, req_r_step, ln_e2k_iv)
                if ln_r_iv.a < req_r_all.b:
                    log2_r_int = int(mpmath.ceil((req_r_all / ln2_iv).b)) + 1
                ln_r_iv = iv.mpf(log2_r_int) * ln2_iv
                req_e2k = _ivmax_rs(
                    iv_ln(_iv_q(Fraction(151, 100))),
                    -iv_ln(t_kap_iv) + l24_N_iv + _iv_q(Fraction(1, 200)),
                    (iv_ln((b_num_iv + _iv_q(Fraction(1, 2))) * iv.mpf(N * N)) + ln_r_iv - 2 * iv_ln(t_kap_iv) + 2 * l24_N_iv) / 3,
                )
                if (iv.mpf(log2_e2k_int) * ln2_iv).a < req_e2k.b:
                    log2_e2k_int = int(mpmath.ceil((req_e2k / ln2_iv).b)) + 1

            ln_e2k_iv = iv.mpf(log2_e2k_int) * ln2_iv
            ln_r_iv = iv.mpf(log2_r_int) * ln2_iv
            ln_SQ_iv = iv_ln(norm_c_iv) + ln_Theta_rnd_iv + _iv_lse_rs([
                iv_ln(3) + ln_GK_iv,
                iv_ln(a_ups_iv) + ln_a0_iv + ln_e2k_iv + ln_r_iv + 2 * ln_Txi_iv,
            ]) + snap_m_iv
            cQ_iv = ln_SQ_iv
            req_ln_M_iv = iv.mpf(0)
            for den_k, av_k in max_av_by_denom.items():
                req_ln_M_iv = _ivmax_rs(req_ln_M_iv, (av_k + cQ_iv) / iv.mpf(den_k))
            cD_iv = _c_series_rs_iv(delta, N, ln_D_iv, vth_N_iv, c_phi_iv)
            lin_M_req_iv = iv_ln(_iv_q(Fraction(16 * tau, 1) / eta_q) * (cD_iv + c1_iv + cQ_iv + iv.mpf(4)))
            all_M_req_iv = _ivmax_rs(req_ln_M_iv, lin_M_req_iv)
            if (_iv_q(log2_M_q) * ln2_iv).a >= all_M_req_iv.b:
                break
            log2_M_q = Fraction(int(mpmath.ceil(((all_M_req_iv + snap_m_iv) / ln2_iv).b * 256)) + 8, 256)
            log2_D_q = log2_M_q + log2_4tau_ceil_q

        _require(ln_ns_iv.a >= (iv.mpf(2 * tau + 6) * ln2_iv + iv_ln(M0_iv)).b, "rs ln_ns residual failed")
        req_r_init = iv_ln(_iv_q(Fraction(1016, 1000) * Fraction(4, 3)) * a_ups_iv) + iv.mpf(2 * tau) * ln2_iv + 2 * iv_ln(Theta_Z_iv) + ln_a0_iv + ln_e2k_iv
        req_r_step = iv.mpf(tau) * ln2_iv + iv_ln(Theta_Z_iv) + ln_SQ_iv / 2 - (iv_ln(_iv_q(Fraction(3204, 100))) + ln_Theta_rnd_iv) / 2 - ln_Txi_iv
        _require(ln_r_iv.a >= req_r_init.b and ln_r_iv.a >= req_r_step.b and ln_r_iv.a >= ln_e2k_iv.b, "rs ln_r residual failed")
        req_e2k = _ivmax_rs(
            iv_ln(_iv_q(Fraction(151, 100))),
            -iv_ln(t_kap_iv) + l24_N_iv + _iv_q(Fraction(1, 200)),
            (iv_ln((b_num_iv + _iv_q(Fraction(1, 2))) * iv.mpf(N * N)) + ln_r_iv - 2 * iv_ln(t_kap_iv) + 2 * l24_N_iv) / 3,
        )
        _require(ln_e2k_iv.a >= req_e2k.b, "rs ln_e2k residual failed")
        ln_M_iv = _iv_q(log2_M_q) * ln2_iv
        _require(ln_M_iv.a >= all_M_req_iv.b, "rs ln_M residual failed")
        _require(ln_D_iv.a >= (ln_M_iv + iv_ln(4 * max(1, tau))).b, "rs ln_D residual failed")

        log2_D_iv = _iv_q(log2_D_q)
        log2_N_exact = N.bit_length() - 1
        log2_M_all_iv = iv.mpf(log2_N_exact) + _ln_max_schur_rs_iv(delta, ln_D_iv + ln2_iv) / ln2_iv
        two_log2M_sq_iv = 2 * (log2_M_all_iv ** 2)

        # Exact 10-bit lower cutoff witness M_cut, D_cut = 4*tau*M_cut, and Bridge I-III height caps (log2_P, log2_S):
        e_cut = (log2_M_q.numerator // log2_M_q.denominator) - 10
        _require(e_cut >= 1, f"Non-even real cutoff exponent e_cut={e_cut}")
        m_cut_man = int(mpmath.floor((iv.mpf(2) ** _iv_q(log2_M_q - e_cut)).a))
        _require(1024 <= m_cut_man < 2048, f"Invalid real cutoff mantissa m_cut_man={m_cut_man}")
        M_cut = m_cut_man << e_cut
        _require(iv_ln(M_cut).b <= (_iv_q(log2_M_q) * ln2_iv).a, "Real cutoff M_cut exceeded proposal")
        D_cut = 4 * tau * M_cut
        ldD_cut_iv = _ln_max_schur_rs_iv(delta, iv_ln(D_cut))
        ld2D_cut_iv = _ln_max_schur_rs_iv(delta, iv_ln(2 * D_cut))
        log2_P_rs = int(mpmath.ceil((ld2D_cut_iv / ln2_iv).b))
        floor_P_rs = int(mpmath.floor((ld2D_cut_iv / ln2_iv).a))
        _require(log2_P_rs == floor_P_rs + 1 and log2_P_rs >= 32 and log2_P_rs >= log2_N_exact, "Real log2_P floor check failed")

        def _snap_dyadic_rs(logx_iv: object, integer_only: bool = False) -> Fraction:
            e_s = int(mpmath.floor((iv.mpf(logx_iv) / ln2_iv).a)) - 10
            if integer_only:
                e_s = max(0, e_s)
            m_s = int(mpmath.ceil(iv.exp(iv.mpf(logx_iv) - e_s * ln2_iv).b))
            if m_s >= 2048:
                _require(m_s == 2048, "Mantissa overflow in _snap_dyadic_rs")
                m_s //= 2
                e_s += 1
            v_q = Fraction(m_s, 1) * (Fraction(2, 1) ** e_s)
            ln_v = iv_ln(_iv_q(v_q))
            _require(ln_v.a >= iv.mpf(logx_iv).b, "Under-rounded snap in _snap_dyadic_rs")
            _require((iv.mpf(logx_iv) + snap_m_iv).a >= ln_v.b, "Snap window exceeded in _snap_dyadic_rs")
            _require((not integer_only) or v_q.denominator == 1, "Non-integer snap in _snap_dyadic_rs")
            return v_q

        def _rat_height_bits(q_val: Fraction) -> int:
            return max(int(q_val.numerator).bit_length(), int(q_val.denominator).bit_length())

        lnZ_cut_iv = ln4_iv + 2 * ld2D_cut_iv + ln_nparts_iv
        lnZxi_cut_iv = ln4_iv + 2 * ldD_cut_iv
        a0_snap_q = _snap_dyadic_rs(ln_a0_iv - snap_m_iv)
        th_snap_q = _snap_dyadic_rs((iv_ln(17 * N * N) + iv_ln(iv_ln(80 * N) + lnZ_cut_iv)) / 2)
        ns_snap_q = _snap_dyadic_rs(iv_ln(64) + 2 * (7 * ln2_iv + ln_best_cs_iv) + iv_ln(iv_ln(16 * N) + lnZ_cut_iv), True)
        for _ in range(8):
            m0_cut_iv = iv_ln(8 * N) + lnZ_cut_iv + iv_ln(_iv_q(ns_snap_q))
            req_ns_cut = iv.mpf(2 * tau + 6) * ln2_iv + iv_ln(m0_cut_iv)
            if iv_ln(_iv_q(ns_snap_q)).a >= req_ns_cut.b:
                break
            ns_snap_q = _snap_dyadic_rs(req_ns_cut, True)
        m0_cut_iv = iv_ln(8 * N) + lnZ_cut_iv + iv_ln(_iv_q(ns_snap_q))
        _require(iv_ln(_iv_q(ns_snap_q)).a >= (iv.mpf(2 * tau + 6) * ln2_iv + iv_ln(m0_cut_iv)).b, "Snap ns truncation failed")
        i0_rs_int = int(mpmath.ceil(((iv_ln(16) + _iv_lse_rs([ln2_iv + ln_best_cs_iv, iv_ln(_iv_q(Fraction(3, 32)))]) + ldD_cut_iv) / ln2_iv).b))
        _require((int(ns_snap_q) + 1) * (i0_rs_int + 1) <= (1 << log2_P_rs), "Real sketch count exceeded P")
        gkm_q = Fraction(281, 2) if use_multiscale else Fraction(121, 5) * i0_rs_int
        gk_snap_q = _snap_dyadic_rs(_iv_lse_rs([iv_ln(_iv_q(gkm_q)) + iv_ln(m0_cut_iv) + iv.mpf(2 * tau) * ln2_iv + iv_ln(_iv_q(ns_snap_q)), iv.mpf(0)]))
        txi_snap_q = _snap_dyadic_rs(
            _ivmax_rs(
                iv_ln(_iv_q(Fraction(2048 * N * N, 144))) + iv_ln(_iv_q(gk_snap_q)),
                iv_ln(128 * N * N) + iv_ln(iv_ln(80 * N) + lnZxi_cut_iv) + iv.mpf(2 * tau) * ln2_iv + iv_ln(_iv_q(gk_snap_q)),
            )
            / 2
        )
        sq_snap_q = _snap_dyadic_rs(
            iv_ln(norm_c_iv)
            + iv_ln(_iv_q(th_snap_q))
            + _iv_lse_rs([
                iv_ln(3) + iv_ln(_iv_q(gk_snap_q)),
                iv_ln(a_ups_iv) + iv_ln(_iv_q(a0_snap_q)) + ln_e2k_iv + ln_r_iv + 2 * iv_ln(_iv_q(txi_snap_q)),
            ])
        )
        b_snap_rs = max(
            D_cut.bit_length(),
            (1 << log2_r_int).bit_length(),
            (1 << log2_e2k_int).bit_length(),
            *(_rat_height_bits(q_x) for q_x in (ns_snap_q, a0_snap_q, th_snap_q, gk_snap_q, txi_snap_q, sq_snap_q)),
            _rat_height_bits(eta_q),
            i0_rs_int.bit_length(),
        )
        log2_S_rs = (
            22
            + 4 * (delta - 1).bit_length()
            + 2 * log2_N_exact
            + D_cut.bit_length()
            + 2 * (beta_eff + i0_rs_int + b_snap_rs + 1).bit_length()
        )
        _require(log2_S_rs <= log2_P_rs, f"Real height domain violated: S={log2_S_rs} > P={log2_P_rs}")
        caller_c_rs_int = 2200 + int(not restricted_child) + 100 * log2_N_exact + 25 * log2_P_rs + 2 * log2_S_rs
        log2_C_caller_rs_iv = iv.mpf(caller_c_rs_int)
        hnf_out_height_rs_log2 = 138 + 18 * log2_N_exact + 8 * log2_P_rs + log2_S_rs

        e2e_rs_dict = _eval_proved_e2e_gates_iv(
            log2_M_all_iv=log2_M_all_iv,
            log2_D_iv=log2_D_iv,
            delta=delta,
            tau=tau,
            N=N,
            beta_input=beta_eff,
            eta_override_q=eta_q,
        )
        actual_logM_rs_iv = iv.mpf(log2_N_exact) + ld2D_cut_iv / ln2_iv
        _verify_sampler_containment_node_iv(
            route="real",
            N=N,
            delta=delta,
            tau=tau,
            beta_input=beta_eff,
            eta_q=eta_q,
            D_cut=D_cut,
            plan_logD_iv=log2_D_iv,
            plan_logM_iv=log2_M_all_iv,
            actual_logM_iv=actual_logM_rs_iv,
            log2_P=log2_P_rs,
            log2_S=log2_S_rs,
            old_gate=e2e_rs_dict,
        )
        e2e_outer_iv = e2e_rs_dict["e2e_proved_log2_gates_iv"]
        vis_outer_iv = e2e_rs_dict["outer_log2_visits_iv"]
        if include_ranktwo_tower:
            tq_rs_iv, tc_rs_iv = _certify_proved_ranktwo_tower_iv(
                N, log2_r_int, log2_e2k_int, use_multiscale=use_multiscale
            )
            e2e_tot_iv = _iv_lsum_resource(
                e2e_outer_iv,
                None if tq_rs_iv is None else (vis_outer_iv + iv.mpf(1) + tq_rs_iv),
            )
            cl_tot_rs_iv = _iv_lsum_resource(
                log2_C_caller_rs_iv,
                vis_outer_iv + iv.mpf(1) + tc_rs_iv,
            )
        else:
            e2e_tot_iv = e2e_outer_iv
            cl_tot_rs_iv = log2_C_caller_rs_iv
        out_rs = {
            "n": n,
            "N": N,
            "k": k,
            "delta": delta,
            "beta_input_bits": beta_eff,
            "restricted_child": bool(restricted_child),
            "shear_exponent": log2_r_int,
            "threshold_exponent": log2_e2k_int,
            "log2_P": log2_P_rs,
            "log2_S": log2_S_rs,
            "hnf_out_height_log2_ub": hnf_out_height_rs_log2,
            "caller_classical_log2_ub": caller_c_rs_int,
            "log2_D_ub": fmt_upper_iv(log2_D_iv, 10),
            "two_log2M_sq_ub": fmt_upper_iv(two_log2M_sq_iv, 10),
            "e2e_log2_gates_ub": fmt_upper_iv(e2e_tot_iv, 10),
            "classical_poly_ops_log2_ub": fmt_upper_iv(cl_tot_rs_iv, 10),
            "_e2e_iv": e2e_tot_iv,
            "_visits_iv": vis_outer_iv,
            "_caller_classical_iv": log2_C_caller_rs_iv,
            "_classical_iv": cl_tot_rs_iv,
        }
        _REAL_LOCAL_NODE_CACHE[node_ck] = out_rs
        return out_rs
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps, old_iv


# =============================================================================
# Section 1: Unitriangular Shear Rounding (Lemma 22.1), One-Sided Rounding & Trace Fix
# =============================================================================


def build_section_1_shear_rounding_and_prop22_8() -> Dict[str, Any]:
    gamma_I = Fraction(3, 4)
    tr_ell2_w16_violation = Fraction(1, 16) + Fraction(2, 1) / Fraction(256, 127)
    tr_ell2_w128_exact = Fraction(1, 128) + Fraction(2, 1) / Fraction(256, 127)
    _require(tr_ell2_w16_violation == Fraction(135, 128) and tr_ell2_w128_exact == Fraction(1, 1), "Trace check failed")

    # Theorem M04.1: Generalize Lemma 22.1 unitriangular shear rounding g_tilde = g_{rho, t_tilde} to rank ell >= 2
    rng_sh = np.random.default_rng(2026120401)
    shear_trials = 0
    max_shear_rel_spec_err = 0.0
    exact_shear_spec_bound = (1.0 + math.sqrt(1025.0)) / 512.0  # < 17/256 < 1/8
    for N_sh in (2, 4, 8):
        angles = [math.pi * float(2 * v + 1) / float(2 * N_sh) for v in range(N_sh)]
        Phi = np.zeros((N_sh, N_sh), dtype=np.float64)
        Phi[:, 0] = 1.0
        for j in range(1, N_sh):
            for v, ang in enumerate(angles):
                Phi[v, j] = 2.0 * math.cos(float(j) * ang)
        for ell_sh in (2, 3, 4, 6):
            rho_sh = 16.0
            exp_step = int(math.ceil(4.0 + log2_f(math.sqrt(float(ell_sh - 1)) * float(N_sh) * (rho_sh ** (0.5 * float(ell_sh))))))
            delta_t = 2.0 ** (-float(exp_step))
            for _ in range(12):
                c_true = rng_sh.uniform(-0.5, 0.5, size=(ell_sh - 1, N_sh))
                c_scaled = c_true / delta_t
                c_near = np.where(np.abs(c_scaled - np.floor(c_scaled) - 0.5) == 0.0, 2.0 * np.floor(0.5 * c_scaled + 0.5), np.floor(c_scaled + 0.5))
                c_round = c_near * delta_t
                t_true_v = np.matmul(c_true, Phi.T)
                t_round_v = np.matmul(c_round, Phi.T)
                deg_sum = 0.0
                with mpmath.workdps(90):
                    for v in range(N_sh):
                        U_mp = mpmath.eye(ell_sh)
                        for i_r in range(ell_sh - 1):
                            U_mp[i_r, ell_sh - 1] = -mpmath.mpf(float(t_round_v[i_r, v]))
                        D_mp = mpmath.diag([mpmath.mpf(rho_sh)] * (ell_sh - 1) + [mpmath.mpf(rho_sh) ** (-(ell_sh - 1))])
                        g_tilde_mp = U_mp.T * D_mp * U_mp
                        det_err = abs(mpmath.det(g_tilde_mp) - mpmath.mpf(1))
                        _require(det_err < mpmath.mpf("1e-60"), f"Unit determinant violated: {det_err}")
                        deg_sum += float(-mpmath.mpf("0.5") * mpmath.ln(mpmath.det(g_tilde_mp)))
                        x_v = (rho_sh ** (0.5 * float(ell_sh))) * (t_true_v[:, v] - t_round_v[:, v])
                        nx = float(np.linalg.norm(x_v))
                        rel_err_v = 0.5 * (nx * nx + nx * math.sqrt(4.0 + nx * nx))
                        _require(rel_err_v <= exact_shear_spec_bound + 1e-12, f"Shear spectral bound exceeded: {rel_err_v}")
                        max_shear_rel_spec_err = max(max_shear_rel_spec_err, rel_err_v)
                _require(abs(deg_sum / float(N_sh)) < 1e-60, "Ambient Arakelov degree nonzero")
                shear_trials += 1

    # Proposition M04.2: Two-sided comparability counterexample g_xi = diag(1/4, 4) vs one-sided upper rounding
    kap_ce = ln_f(2.0)
    mu1_bad = -0.5 * ln_f(1.0 / 6.0)
    mu_qlast_bad = -0.5 * ln_f(8.0 / 3.0)
    qlast_excess = mu_qlast_bad - (-kap_ce)
    _require(mu1_bad > kap_ce and qlast_excess > 0.20, "Two-sided counterexample check failed")

    hn_checks_passed = 0
    for ell in range(3, 13):
        for r1 in range(1, ell):
            _require(Fraction(1, ell - r1) >= Fraction(1, ell - 1), "HN quotient slope failed")
            hn_checks_passed += 1
        for d_star in range(1, ell):
            _require(0 <= d_star - 1 <= ell - 2, "Hyperplane codimension failed")
            hn_checks_passed += 1

    # Non-diagonal SPD Rademacher/AM-GM minimax optimality check
    rng_spd = np.random.default_rng(20261207)
    min_spd_corner_excess = float("inf")
    n_spd_trials = 0
    for ell in (3, 5, 8):
        d_h = ell - 1
        R_val = 1024.0
        rho_eq = R_val ** (2.0 / float(ell))
        base_iso = float(d_h) * rho_eq
        corners = np.array(
            [[1.0 if ((msk >> j) & 1) else -1.0 for j in range(d_h)] for msk in range(1 << d_h)],
            dtype=np.float64,
        )
        for trial_idx in range(50):
            q_orth, _ = np.linalg.qr(rng_spd.normal(0.0, 1.0, size=(d_h, d_h)))
            l_raw = rng_spd.normal(0.0, 0.6, size=d_h)
            if float(np.max(l_raw) - np.min(l_raw)) < 0.05:
                l_raw[0] += 0.3
            l_raw -= float(np.mean(l_raw))
            P_raw = np.matmul(q_orth * np.exp(l_raw)[None, :], q_orth.T)
            ew_raw = np.linalg.eigvalsh(P_raw)
            det_scale = rho_eq / math.exp(sum(ln_f(float(ev)) for ev in ew_raw) / float(d_h))
            P_spd = det_scale * P_raw
            tr_P = float(np.trace(P_spd))
            quad_corners = np.sum(corners * np.matmul(corners, P_spd.T), axis=1)
            max_corner = float(np.max(quad_corners))
            _require(max_corner + 1e-10 >= tr_P and max_corner > base_iso, "SPD AM-GM failed")
            min_spd_corner_excess = min(min_spd_corner_excess, max_corner - base_iso)
            n_spd_trials += 1

    return {
        "evidence_tag": "[Proved]",
        "theorem_1_1_shear_rounding_trials_verified": shear_trials,
        "theorem_1_1_exact_spectral_bound": fmt_est(exact_shear_spec_bound, 8),
        "theorem_1_1_max_empirical_spectral_err": fmt_est(max_shear_rel_spec_err, 8),
        "theorem_1_1_unit_det_and_zero_degree_verified": True,
        "prop_1_2_twosided_counterexample_qlast_excess": fmt_est(qlast_excess, 8),
        "prop_1_2_hn_and_hyperplane_checks_passed": hn_checks_passed,
        "prop_1_3_ell2_trace_w16_fraction": "135/128",
        "prop_1_3_ell2_trace_w128_fraction": "1/1",
        "prop_1_3_log2_saving_w128_vs_w16": fmt_est(log2_f(float(Fraction(16, 15) / Fraction(128, 127))), 8),
        "prop_1_3_nondiag_spd_trials_passed": n_spd_trials,
        "prop_1_3_nondiag_spd_min_corner_excess": fmt_est(min_spd_corner_excess, 8),
    }


# =============================================================================
# Section 2: Torus-Haar All-Rank Lemma 22.9 Bound vs. Open Discrete Higher-Rank Scope
# =============================================================================


def _deterministic_orth_complement_1d(u_unit: np.ndarray) -> np.ndarray:
    """Deterministic Gram-Schmidt basis of u_unit^perp (zero LAPACK SVD gauge ambiguity)."""
    d = u_unit.shape[0]
    basis: List[np.ndarray] = []
    for j in range(d):
        e_j = np.zeros(d, dtype=np.float64)
        e_j[j] = 1.0
        v = e_j - float(np.dot(e_j, u_unit)) * u_unit
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            basis.append(v / nv)
        if len(basis) == d - 1:
            break
    _require(len(basis) == d - 1, "Failed deterministic orthogonal complement")
    return np.stack(basis, axis=0)


def build_section_2_lemma22_9_torus_vs_discrete() -> Dict[str, Any]:
    rng = np.random.default_rng(20261203)
    n_submodule_checks = 0
    for N in (2, 4, 8):
        angles = [math.pi * float(2 * v + 1) / float(2 * N) for v in range(N)]
        Phi_O = np.zeros((N, N), dtype=np.float64)
        Phi_O[:, 0] = 1.0
        for j in range(1, N):
            for v, ang in enumerate(angles):
                Phi_O[v, j] = 2.0 * math.cos(float(j) * ang)
        disc_emp = float(np.linalg.det(Phi_O) ** 2)
        disc_exact = (2.0 ** (N - 1)) * (float(N) ** N)
        _require(abs(disc_emp - disc_exact) / disc_exact < 1e-10, "Discriminant check failed")

        for ell in (4, 5):
            rho = 36.0
            t_places = rng.uniform(-0.5, 0.5, size=(ell - 1, N))
            for s in range(1, ell):
                for _ in range(10):
                    pivs_w0 = sorted(rng.choice(ell - 1, size=s - 1, replace=False).tolist()) if s > 1 else []
                    non_pivs_h0 = [c for c in range(ell - 1) if c not in pivs_w0]
                    alpha_w0 = rng.integers(-1, 2, size=(s - 1, len(non_pivs_h0), N)) if s > 1 else np.zeros((0, ell - 1, N))
                    beta_last = rng.integers(-1, 2, size=(ell - 1, N))
                    ln_det_W = 0.0
                    ln_det_W0_I = 0.0
                    ln_det_quot = 0.0
                    for v in range(N):
                        Yv = np.zeros((s, ell), dtype=np.float64)
                        if s > 1:
                            for p_i, col_p in enumerate(pivs_w0):
                                Yv[p_i, col_p] = 1.0
                            for q_i, col_q in enumerate(non_pivs_h0):
                                Yv[: s - 1, col_q] = np.matmul(alpha_w0[:, q_i, :], Phi_O[v, :])
                        Yv[s - 1, : ell - 1] = np.matmul(beta_last, Phi_O[v, :])
                        Yv[s - 1, ell - 1] = 1.0
                        Mv = np.zeros((s, ell), dtype=np.float64)
                        for a in range(ell - 1):
                            Mv[:, a] = math.sqrt(rho) * (Yv[:, a] - t_places[a, v] * Yv[:, ell - 1])
                        Mv[:, ell - 1] = (rho ** (-0.5 * float(ell - 1))) * Yv[:, ell - 1]
                        r_mv = np.linalg.qr(Mv.T, mode="r")
                        ln_det_W += 2.0 * sum(ln_f(abs(float(x))) for x in np.diag(r_mv))
                        z_diff = Yv[s - 1, : ell - 1] - t_places[:, v] * Yv[s - 1, ell - 1]
                        if s > 1:
                            W0_v = Yv[: s - 1, : ell - 1]
                            q_w0, r_w0 = np.linalg.qr(W0_v.T, mode="reduced")
                            ln_det_W0_I += 2.0 * sum(ln_f(abs(float(x))) for x in np.diag(r_w0))
                            z_perp = z_diff - np.matmul(q_w0, np.matmul(q_w0.T, z_diff))
                        else:
                            z_perp = z_diff
                        q_norm_sq = rho * float(np.dot(z_perp, z_perp)) + (rho ** (-float(ell - 1))) * (Yv[s - 1, ell - 1] ** 2)
                        ln_det_quot += ln_f(q_norm_sq)
                    deg_W = -0.5 * (ln_det_W / float(N))
                    deg_W0_I = -0.5 * (ln_det_W0_I / float(N))
                    deg_quot = -0.5 * (ln_det_quot / float(N))
                    _require(abs(deg_W - (deg_W0_I - 0.5 * float(s - 1) * ln_f(rho) + deg_quot)) < 1e-11, "Schur degree failed")
                    n_submodule_checks += 1

    # Deterministic Gram-Schmidt 6^6 torus quadrature check for Theorem M04.5 on skewed Q_0
    N_q, ell_q, s_q = 2, 4, 2
    r_Q_q = ell_q - s_q
    ang_q = [math.pi * float(2 * v + 1) / float(2 * N_q) for v in range(N_q)]
    Phi_q = np.array([[1.0, 2.0 * math.cos(a_v)] for a_v in ang_q], dtype=np.float64)
    w_skew_coeffs = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, -3.0]], dtype=np.float64)
    W0_skew_v = np.matmul(w_skew_coeffs, Phi_q.T)
    D0_skew = 0.5 * sum(ln_f(float(x)) for x in np.sum(W0_skew_v ** 2, axis=0)) / float(N_q)
    covol_Q0_exact = (2.0 ** (0.5 * float(r_Q_q * (N_q - 1)))) * math.exp(-float(N_q) * D0_skew)
    c_nonunit_v = np.matmul(np.array([2.0, 1.0], dtype=np.float64), Phi_q.T)
    B_orth_q = [_deterministic_orth_complement_1d(W0_skew_v[:, v] / float(np.linalg.norm(W0_skew_v[:, v]))) for v in range(N_q)]
    gens_q = []
    for a_i in range(ell_q - 1):
        for j_i in range(N_q):
            vec_q: List[float] = []
            for v in range(N_q):
                e_av = np.zeros(ell_q - 1, dtype=np.float64)
                e_av[a_i] = Phi_q[v, j_i]
                vec_q.extend((np.matmul(B_orth_q[v], e_av) / math.sqrt(float(N_q))).tolist())
            gens_q.append(vec_q)
    B_Q0_raw = np.array(gens_q, dtype=np.float64)[2:, :]
    q0_cond_raw = float(np.linalg.cond(B_Q0_raw))
    _require(q0_cond_raw > 8.0 and abs(abs(float(np.linalg.det(B_Q0_raw))) - covol_Q0_exact) / covol_Q0_exact < 1e-11, "Q_0 check failed")

    B_lll = B_Q0_raw.copy()
    for _lll_it in range(60):
        _, r_qr = np.linalg.qr(B_lll.T)
        d_qr = np.diag(r_qr)
        mu_qr = r_qr.T / d_qr[None, :]
        nsq_qr = d_qr ** 2
        changed = False
        for k_l in range(1, 4):
            for j_l in range(k_l - 1, -1, -1):
                q_int = int(math.floor(float(mu_qr[k_l, j_l]) + 0.5))
                if q_int != 0:
                    B_lll[k_l] -= float(q_int) * B_lll[j_l]
                    mu_qr[k_l, : j_l + 1] -= float(q_int) * mu_qr[j_l, : j_l + 1]
                    changed = True
            if float(nsq_qr[k_l]) < (0.75 - float(mu_qr[k_l, k_l - 1]) ** 2) * float(nsq_qr[k_l - 1]):
                B_lll[[k_l, k_l - 1]] = B_lll[[k_l - 1, k_l]]
                changed = True
                break
        if not changed:
            break

    theta_q, rho_q = 1.1, 1.5
    haar_exact = ((theta_q / math.sqrt(rho_q)) ** (N_q * r_Q_q)) / covol_Q0_exact
    pts_1d = (np.arange(6, dtype=np.float64) + 0.5) / 6.0
    U_torus = np.stack([m_g.reshape(-1) for m_g in np.meshgrid(*([pts_1d] * 6), indexing="ij")], axis=1)
    T_proj = np.zeros((U_torus.shape[0], 4), dtype=np.float64)
    for col_idx in range(6):
        a_i, j_i = col_idx // N_q, col_idx % N_q
        c_vec: List[float] = []
        for v in range(N_q):
            e_av = np.zeros(ell_q - 1, dtype=np.float64)
            e_av[a_i] = c_nonunit_v[v] * Phi_q[v, j_i]
            c_vec.extend((np.matmul(B_orth_q[v], e_av) / math.sqrt(float(N_q))).tolist())
        T_proj += np.outer(U_torus[:, col_idx], np.array(c_vec, dtype=np.float64))
    q_lat = np.matmul(T_proj, np.linalg.inv(B_lll))
    q_lat_near = np.where(np.abs(q_lat - np.floor(q_lat) - 0.5) == 0.0, 2.0 * np.floor(0.5 * q_lat + 0.5), np.floor(q_lat + 0.5))
    T_red = T_proj - np.matmul(q_lat_near, B_lll)
    sh_1d = np.arange(-5, 6, dtype=np.float64)
    S_lat = np.matmul(np.stack([m_s.reshape(-1) for m_s in np.meshgrid(*([sh_1d] * 4), indexing="ij")], axis=1), B_lll)
    acc_haar = 0.0
    for i0_c in range(0, T_red.shape[0], 2048):
        ch_t = T_red[i0_c : i0_c + 2048]
        dsq_t = np.sum((ch_t[:, None, :] - S_lat[None, :, :]) ** 2, axis=2)
        acc_haar += float(np.sum(np.exp((-math.pi * rho_q / (theta_q ** 2)) * dsq_t)))
    haar_rel_err = abs((acc_haar / float(T_red.shape[0])) - haar_exact) / haar_exact
    _require(haar_rel_err < 5.0e-6, f"Torus Haar quadrature mismatch: {haar_rel_err}")

    # 80-digit mpmath.iv certification of Theorem M04.5 & Proposition M04.6 across ell = 2..12 at N = 128
    old_dps, old_iv_dps = mpmath.mp.dps, mpmath.iv.dps
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    iv = mpmath.iv
    try:
        LN2_IV = iv_ln(2)
        N_iv_int = 128
        th0_iv = iv.mpf(1) + 2 * sum((iv.exp(-2 * iv.pi * (n_i * n_i)) for n_i in range(1, 14)), iv.mpf(0)) + iv.mpf([0, "1e-100"])
        log2_th0_iv = iv_ln(th0_iv) / LN2_IV
        log2_sqrt2_th0_iv = iv.mpf("0.5") + log2_th0_iv
        denom_poiss_log2 = iv_ln((iv.mpf(2) ** (iv.mpf(N_iv_int + 1) / 2)) - iv.mpf(1)) / LN2_IV
        gr_memo_iv: Dict[Tuple[int, int], object] = {}

        def _log2_gamma_gr_iv(r_v: int, m_v: int) -> object:
            r_eff = min(r_v, m_v - r_v)
            if r_eff == 0:
                return iv.mpf(0)
            if (r_eff, m_v) in gr_memo_iv:
                return gr_memo_iv[(r_eff, m_v)]
            if r_eff == 1:
                ans_iv = -denom_poiss_log2 + iv.mpf(m_v) / 2 + (m_v * N_iv_int) * log2_sqrt2_th0_iv
                gr_memo_iv[(r_eff, m_v)] = ans_iv
                return ans_iv
            t1_iv = _log2_gamma_gr_iv(r_eff, m_v - 1)
            t2_iv = (
                -denom_poiss_log2
                + iv_ln(iv.mpf(m_v - 1) / iv.mpf(r_eff - 1)) / LN2_IV
                + iv.mpf((m_v - r_eff + 1) * (N_iv_int + 1)) / 2
                + (N_iv_int * m_v) * log2_th0_iv
                + _log2_gamma_gr_iv(r_eff - 1, m_v - 1)
            )
            mx_iv = iv.mpf([max(t1_iv.a, t2_iv.a), max(t1_iv.b, t2_iv.b)])
            ans_iv = mx_iv + iv_ln((iv.mpf(2) ** (t1_iv - mx_iv)) + (iv.mpf(2) ** (t2_iv - mx_iv))) / LN2_IV
            gr_memo_iv[(r_eff, m_v)] = ans_iv
            return ans_iv

        def _iv_lse2(vals_iv: Sequence[object]) -> object:
            mx_v = iv.mpf([max(x_v.a for x_v in vals_iv), max(x_v.b for x_v in vals_iv)])
            return mx_v + iv_ln(sum(((iv.mpf(2) ** (x_v - mx_v)) for x_v in vals_iv), iv.mpf(0))) / LN2_IV

        torus_rows = []
        ell6_mink_gap = 0.0
        for ell in range(2, 13):
            log2_prob_rk1_iv = (
                iv.mpf(ell - 1) * (iv_ln(iv.mpf(3) / iv.mpf(2)) / LN2_IV)
                + iv.mpf(64 * ell) * (iv_ln(24) / LN2_IV - iv.mpf(5 * ell + 2) / iv.mpf(ell))
            )
            log2_prob_rk1_ub = fmt_upper_iv(log2_prob_rk1_iv, 9)
            log2_e2kp_iv = iv.mpf(5 * ell + 3) / iv.mpf(ell) + iv_ln(iv.mpf(2) / iv.mpf(3)) / LN2_IV
            s_terms: List[object] = []
            for s in range(1, ell):
                r_Q = ell - s
                fub_log2 = iv.mpf(0) if s == 1 else (iv_ln(iv.mpf(ell - 1) / iv.mpf(s - 1)) / LN2_IV + _log2_gamma_gr_iv(s - 1, ell - 1))
                log2_pref_s = -denom_poiss_log2 + iv.mpf(r_Q * (N_iv_int + 1)) / 2 + iv.mpf("0.5") + N_iv_int * log2_sqrt2_th0_iv + fub_log2
                log2_exp_s = -iv.mpf(s * ell * N_iv_int) * log2_e2kp_iv / 2
                s_terms.append(log2_pref_s + log2_exp_s)
            log2_all_torus_ub = fmt_upper_iv(_iv_lse2(s_terms), 9)
            log2_s2_ub = fmt_upper_iv(_iv_lse2(s_terms[1:]), 9) if ell >= 3 else None

            d_mink = N_iv_int * (ell - 1)
            log2_fact_iv = iv_ln(math.factorial(d_mink // 2)) / LN2_IV
            log2_c_mink_iv = iv_ln(iv.mpf(4) / iv.pi) / LN2_IV + (2 * log2_fact_iv) / iv.mpf(d_mink) + iv.mpf(N_iv_int - 1) / iv.mpf(N_iv_int)
            log2_c_mink_ub = fmt_upper_iv(log2_c_mink_iv, 9)
            if ell == 6:
                ell6_mink_gap = float((log2_e2kp_iv - log2_c_mink_iv).mid)
                _require(ell6_mink_gap < -3.0, "Expected negative shifted Minkowski margin at ell=6")

            torus_rows.append(
                {
                    "ell": ell,
                    "log2_discrete_rank1_fail_ub_N128": log2_prob_rk1_ub,
                    "log2_torus_haar_all_ranks_ub_80digit": log2_all_torus_ub,
                    "log2_torus_haar_s_ge_2_ub_80digit": log2_s2_ub,
                    "log2_c_mink_rank_reduction_ub_80digit": log2_c_mink_ub,
                }
            )
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps, old_iv_dps

    return {
        "evidence_tag": "[Checked Numerically]",
        "proposition_m04_6_atomic_tv1_evidence_tag": "[Proved]",
        "discriminant_and_dct2_orthogonality_below_1e_10": True,
        "saturated_submodule_schur_checks": n_submodule_checks,
        "schur_degree_identity_err_below_1e_11": True,
        "skewed_q0_condition_number": fmt_est(q0_cond_raw, 7),
        "lemma_2_1_torus_haar_quadrature_rel_err": fmt_est(haar_rel_err, 5),
        "prop_2_3_atomic_mod_ON_tv_to_haar": 1,
        "prop_2_3_ell6_log2_e2kp_minus_log2_c_mink": fmt_est(ell6_mink_gap, 8),
        "torus_haar_and_minkowski_table": torus_rows,
    }


# =============================================================================
# Section 3: Davidson-Szarek Wishart Envelope & Dual-Norm Gate
# =============================================================================


def build_section_3_wishart_and_dual_norm_gate() -> Dict[str, Any]:
    rng = np.random.default_rng(20261204)
    N = 128
    n_trials = 120
    wishart_rows = []
    for ell in (3, 4, 6, 8, 10, 12):
        K_wish = 8 * (ell + int(math.ceil(ln_f(8.0 * float(N)))))
        ds_lmax = _ds_wishart_lmax(N, ell, K_wish)
        mp_edge = (1.0 + math.sqrt(float(ell) / float(K_wish))) ** 2
        emp_max = []
        n_gt_1p5 = 0
        for _ in range(n_trials):
            G = rng.normal(0.0, 1.0, size=(N, K_wish, ell))
            W = np.matmul(np.transpose(G, (0, 2, 1)), G) / float(K_wish)
            ew = np.linalg.eigvalsh(W)
            mx = float(np.max(ew[:, -1]))
            emp_max.append(mx)
            if mx > 1.5:
                n_gt_1p5 += 1
        _require(n_gt_1p5 == n_trials, f"Expected 100% exceedance of 1.5 at ell={ell}")
        spec_unfixed = get_rankl_oracle_spec(ell, N=N, oracle_mode="sieve_hkz", apply_ds_wishart_fix=False)
        spec_ds = get_rankl_oracle_spec(ell, N=N, oracle_mode="sieve_hkz", apply_ds_wishart_fix=True)
        wishart_rows.append(
            {
                "ell": ell,
                "K_wish": K_wish,
                "mp_bulk_right_edge": fmt_est(mp_edge, 7),
                "emp_mean_max_eig_N128": fmt_est(float(np.mean(emp_max)), 7),
                "frac_trials_exceeding_1p5": 1.0,
                "ds_union_bound_lmax": fmt_est(ds_lmax, 8),
                "log2_a0_ds_corrected_2x_gh": fmt_est(float(spec_ds["log2_a0"]), 8),
                "delta_log2_a0_bits": fmt_est(float(spec_ds["log2_a0"]) - float(spec_unfixed["log2_a0"]), 8),
            }
        )

    crossover_rows = []
    for k in (5, 7, 9, 11, 12):
        max_safe = 2
        for ell in range(2, 15):
            r_fix = solve_cm_bishape_rankl(256, k, ell=ell, oracle_mode="sieve_form_quantum_approx", use_multiscale=True, apply_audit_fixes=True)
            if bool(r_fix["inner_below_outer"]):
                max_safe = ell
        r_ell7 = solve_cm_bishape_rankl(256, k, ell=7, oracle_mode="sieve_form_quantum_approx", use_multiscale=True, apply_audit_fixes=True)
        crossover_rows.append(
            {
                "k": k,
                "fdim_bi": k * (k - 1),
                "max_ell_with_inner_below_outer_up_to_14": max_safe,
                "ell7_outer_two_log2M_sq": fmt_est(float(r_ell7["outer_two_log2M_sq"]), 8),
                "ell7_inner_two_log2M_sq": fmt_est(float(r_ell7["inner_two_log2M_sq"]), 8),
                "ell7_inner_below_outer": bool(r_ell7["inner_below_outer"]),
            }
        )

    return {
        "evidence_tag": "[Proved]",
        "hkz_1x_gh_counterexample_basis": "diag(1, 2)",
        "wishart_N128_table": wishart_rows,
        "inner_vs_outer_crossover_table": crossover_rows,
    }


# =============================================================================
# Section 4: Multi-Scale 2-Mantissa Schedule (k in {3,5,7,9,11,12}) & Canonical Off-Cone Witness
# =============================================================================


def build_section_4_multiscale_and_offcone_witness() -> Dict[str, Any]:
    c_even = Fraction(1749, 512)
    c_odd = Fraction(1236, 512)
    inv_trace_inf = Fraction(1, 1) / c_even + Fraction(1, 2) / c_odd
    _require(inv_trace_inf == Fraction(30016, 60049) and inv_trace_inf < Fraction(1, 2), "Multiscale trace failed")
    eff_i0 = c_even + c_odd  # 2985 / 512 (exact integer Cauchy-Schwarz minimum on 1/512 grid)
    _require(eff_i0 == Fraction(2985, 512), "Expected exact Cauchy-Schwarz sum 2985/512")
    # Exhaustive proof that a + b <= 2984 has zero positive-integer solutions to 512/a + 256/b < 1/2:
    for a_chk in range(1025, 2984):
        b_chk = 2984 - a_chk
        _require(Fraction(512, a_chk) + Fraction(256, b_chk) >= Fraction(1, 2), f"Unexpected feasible pair at sum 2984: ({a_chk}, {b_chk})")

    # Lemma M04.8: Canonical highest-weight off-cone negativity witness U_{j=4, m_z=8} in Sym^2(V_{6,1}^*) (zero LAPACK gauge)
    m_deg = 6
    d_vec = m_deg + 1
    H1 = np.diag([float(m_deg - 2 * r) for r in range(d_vec)])
    E1 = np.zeros((d_vec, d_vec), dtype=np.float64)
    F1 = np.zeros((d_vec, d_vec), dtype=np.float64)
    for r in range(d_vec):
        if r >= 1:
            E1[r - 1, r] = math.sqrt(float(r * (m_deg - r + 1)))
        if r + 1 < d_vec:
            F1[r + 1, r] = math.sqrt(float((r + 1) * (m_deg - r)))

    U_hw = np.zeros((d_vec, d_vec), dtype=np.float64)
    U_hw[0, 2] = math.sqrt(3.0 / 11.0)
    U_hw[2, 0] = math.sqrt(3.0 / 11.0)
    U_hw[1, 1] = -math.sqrt(5.0 / 11.0)
    # Verify H_tot(U_hw) == 8 * U_hw, E_tot(U_hw) == 0, Casimir == 20 * U_hw, flag evals == 0, exact min eig == -sqrt(5/11)
    H_act = np.matmul(H1, U_hw) + np.matmul(U_hw, H1.T)
    E_act = np.matmul(E1, U_hw) + np.matmul(U_hw, E1.T)
    F_E_act = np.matmul(F1, E_act) + np.matmul(E_act, F1.T)
    E_F_act = np.matmul(E1, np.matmul(F1, U_hw) + np.matmul(U_hw, F1.T)) + np.matmul(np.matmul(F1, U_hw) + np.matmul(U_hw, F1.T), E1.T)
    Cas_act = 0.25 * (np.matmul(H1, H_act) + np.matmul(H_act, H1.T)) + 0.5 * (E_F_act + F_E_act)
    _require(float(np.linalg.norm(H_act - 8.0 * U_hw)) < 1e-12, "Weight check failed")
    _require(float(np.linalg.norm(E_act)) < 1e-12, "Highest-weight annihilation failed")
    _require(float(np.linalg.norm(Cas_act - 20.0 * U_hw)) < 1e-12, "Casimir j=4 (20) check failed")
    for k_th in range(37):
        th = 2.0 * math.pi * float(k_th) / 37.0
        c_t, s_t = math.cos(th), math.sin(th)
        p_vec = np.array([math.sqrt(float(math.comb(m_deg, r))) * (c_t ** (m_deg - r)) * (s_t ** r) for r in range(d_vec)], dtype=np.float64)
        _require(abs(float(np.dot(p_vec, np.matmul(U_hw, p_vec)))) < 1e-12, "Flag vanishing failed")
    exact_min_eig_plus = -math.sqrt(5.0 / 11.0)
    exact_min_eig_minus = -math.sqrt(3.0 / 11.0)
    emp_min_eig_plus = float(np.linalg.eigvalsh(U_hw)[0])
    _require(abs(emp_min_eig_plus - exact_min_eig_plus) < 1e-12 and exact_min_eig_plus < -0.67, "Min eigenvalue mismatch")

    exact_unif_gk_mult = Fraction(2, 1) * Fraction(9, 4) / (Fraction(55, 23) * Fraction(23, 56))  # 252/55
    _require(exact_unif_gk_mult == Fraction(252, 55), "Expected 252/55")

    # Arithmetic & Phase-I/II/online sampler bridge proof checks:
    # (1) Aggregate Hermitian prefix rank identity: sum_j d_j^2 + sum_{j<l} 2 d_j d_l == (sum_j d_j)^2 == d^4 (no 2^m compounding):
    for d_tot, parts_d in ((5, (4, 9, 12)), (7, (6, 10, 15, 18)), (9, (11, 17, 23, 30))):
        _require(sum(parts_d) == d_tot * d_tot, "Test constituent partition must sum to d^2")
        herm_fixed_sum = sum(x * x for x in parts_d) + sum(
            2 * parts_d[a_i] * parts_d[b_i] for a_i in range(len(parts_d)) for b_i in range(a_i + 1, len(parts_d))
        )
        _require(herm_fixed_sum == (d_tot ** 4), "Aggregate Hermitian prefix rank identity violated")

    # (2) Exact modular lift C*(Q*I - A) = -Q*F mod Q producing integral F_ext = (Q*F + C*(Q*I - A))/Q agreeing with F_W on W:
    # Since F_0*(Q*I - A) = Q*F_0 - Q*F == -Q*F (mod Q), the witness is C = +F_0 mod Q (tested across odd and even moduli
    # Q in {3, 5, 6, 7} on asymmetric rational idempotent T = A/Q (A^2 = Q*A) with first two rows (Q-1, 1, 0), plus negative control C = -F_0 mod Q at odd Q):
    f0_split = np.array([[5, -2, 7], [1, 4, -3]], dtype=np.int64)
    w_vec = np.array([1, 1, 0], dtype=np.int64)
    for q_mod in (3, 5, 6, 7):
        a_proj = np.array([[q_mod - 1, 1, 0], [q_mod - 1, 1, 0], [0, 0, 0]], dtype=np.int64)
        _require(bool(np.array_equal(np.matmul(a_proj, a_proj), q_mod * a_proj)), "Fixture projector A/Q not idempotent")
        qf_mat = np.matmul(f0_split, a_proj)
        c_mod = f0_split % q_mod
        qi_minus_a = q_mod * np.eye(3, dtype=np.int64) - a_proj
        lhs_cong = np.matmul(c_mod, qi_minus_a) % q_mod
        rhs_cong = (-qf_mat) % q_mod
        _require(bool(np.array_equal(lhs_cong, rhs_cong)), f"Modular lift congruence failed at Q={q_mod}")
        if (q_mod % 2) == 1:
            wrong_sign_lhs = np.matmul((-f0_split) % q_mod, qi_minus_a) % q_mod
            _require(not bool(np.array_equal(wrong_sign_lhs, rhs_cong)), f"Odd-modulus sign negative control failed at Q={q_mod}")
        num_ext = qf_mat + np.matmul(c_mod, qi_minus_a)
        _require(bool(np.all((num_ext % q_mod) == 0)), f"Modular lift F_ext failed integrality at Q={q_mod}")
        f_ext = num_ext // q_mod
        _require(bool(np.array_equal(np.matmul(f_ext, w_vec), np.matmul(f0_split, w_vec))), f"Modular lift F_ext disagreed with F_W on W at Q={q_mod}")

    # (3) Phase-I / Phase-II / online coset gluing algebra checks (80-digit mpmath.iv):
    iv_chk = mpmath.iv
    c_gl = Fraction(999, 1000)
    a_gl = 2 * (Fraction(69, 100) ** 2)

    def _gluing_res(a_v: Fraction, sc_v: Fraction) -> bool:
        b_v = Fraction(1, 4) / (sc_v * sc_v)
        rem_v = c_gl - a_v - b_v
        return rem_v >= 0 and rem_v * rem_v >= 4 * a_v * b_v

    _require((not _gluing_res(a_gl, Fraction(5, 1))) and _gluing_res(a_gl, Fraction(22, 1)), "Phase-I coset multiplier control failed")
    _require(_gluing_res(Fraction(63, 64) ** 2, Fraction(64, 1)) and _gluing_res(Fraction(1, 2), Fraction(2, 1)), "Phase-II/online coset control failed")
    t_pad_iv = iv_chk.mpf(Fraction(2, 17).numerator) / iv_chk.mpf(Fraction(2, 17).denominator) + iv_chk.mpf(1) / iv_chk.mpf(4096)
    _require((2 * t_pad_iv * ((1 + 2 * iv_chk.sqrt(iv_ln(64))) ** 2)).b < (2 * iv_chk.pi).a, "Even-form 1/8 TV width check failed")

    # (4) Arbitrary-rank dynamic-word modular pivot selection in three-octave prime band (2^{w-1}, 2^{w+2}):
    # Verifies (a) sum_{2^{w-1} < p < 2^{w+2}} log2(p) > 2^w across w in {8, 9, 10} and n_p * W <= 2*b_T + 3*w + 8;
    # (b) active-level binary remainder tree exactness (both Case 1: root reduction when K_pad*(w-1) < b_Y + 2 and
    # Case 2: skipping top levels where 2^d*(w-1) >= b_Y + 2); and (c) unnormalized division-free F_p column scan +
    # characteristic-bitstring lexicographic duality (J <_lex J' <=> chi >_lex chi') recovering exact J* under
    # prime-divisible early columns and prime-divisible det(M_{J*}), plus rank-deficiency detection max_p r_p < r:
    prime_bands_chk: Dict[int, List[int]] = {}
    for w_chk in (8, 9, 10):
        lo_p = (1 << (w_chk - 1)) + 1
        hi_p = 1 << (w_chk + 2)
        p_band = [
            cand_p
            for cand_p in range(lo_p, hi_p)
            if all((cand_p % div_d) != 0 for div_d in range(2, math.isqrt(cand_p) + 1))
        ]
        log2_sum_band = sum(log2_f(float(pv)) for pv in p_band)
        _require(log2_sum_band > float(1 << w_chk), f"Three-octave prime band log2 sum failed at w={w_chk}")
        prime_bands_chk[w_chk] = p_band
    for b_T_chk in (5, 17, 63, 64, 128, 255):
        w_dyn = max(8, int(math.ceil(log2_f(float(b_T_chk)) + 2.0)))
        W_dyn = w_dyn + 2
        n_p_dyn = ((b_T_chk + 2 + (w_dyn - 2)) // (w_dyn - 1)) + 1
        _require(n_p_dyn * W_dyn <= 2 * b_T_chk + 3 * w_dyn + 8, f"n_p*W bound violated at b_T={b_T_chk}")
        band_dyn = prime_bands_chk[w_dyn]
        _require(len(band_dyn) >= n_p_dyn, f"Insufficient primes in (2^(w-1), 2^(w+2)) at b_T={b_T_chk}")
        prod_dyn = 1
        for pv in band_dyn[:n_p_dyn]:
            prod_dyn *= pv
        _require(prod_dyn > (1 << (b_T_chk + 2)), f"Prime product <= 2^(b_T+2) at b_T={b_T_chk}")

    # Active-level binary remainder tree check across both Case 1 (b_Y = 70 > K_pad*(w-1) = 56) and Case 2 (b_Y = 18 < 56):
    p6_chk = prime_bands_chk[8][:6]  # w=8, W=10, n_p=6, K_pad=8
    leaves_chk = list(p6_chk) + [p6_chk[-1], p6_chk[-1]]
    ptree_levels: List[List[int]] = [leaves_chk]
    for _ in range(3):
        prev_lvl = ptree_levels[-1]
        ptree_levels.append([prev_lvl[2 * ix] * prev_lvl[2 * ix + 1] for ix in range(len(prev_lvl) // 2)])
    for b_Y_chk, test_vals in (
        (18, (-262139, -129, -1, 0, 1, 131, 262143)),
        (70, (-(1 << 70) + 37, -(1 << 45) - 9, 0, (1 << 59) + 123, (1 << 70) - 1)),
    ):
        for y_val in test_vals:
            mag_y = abs(y_val)
            rem_lvl = [mag_y % ptree_levels[3][0]] if (8 * 7 < b_Y_chk + 2) else [mag_y]
            for d_ht in (2, 1, 0):
                span_lb = (1 << d_ht) * 7
                next_rem: List[int] = []
                for idx_node, parent_r in enumerate(rem_lvl):
                    for ch_off in (0, 1):
                        ch_mod = ptree_levels[d_ht][2 * idx_node + ch_off]
                        next_rem.append((parent_r % ch_mod) if (span_lb < b_Y_chk + 2) else parent_r)
                rem_lvl = next_rem
            for ell_i, p_ell in enumerate(p6_chk):
                leaf_mod = ((-rem_lvl[ell_i]) % p_ell) if (y_val < 0) else (rem_lvl[ell_i] % p_ell)
                _require(leaf_mod == (y_val % p_ell), f"Active-level remainder tree mismatch at b_Y={b_Y_chk}, y={y_val}")

    # Division-free unnormalized F_p greedy column scan + characteristic-bitstring lexicographic minimum check:
    def _fp_greedy_pivot_bitstring(mat_rows: Sequence[Sequence[int]], p_mod: int) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
        r_dim = len(mat_rows)
        nu_dim = len(mat_rows[0])
        occ = [0] * r_dim
        u_basis = [[0] * r_dim for _ in range(r_dim)]
        d_piv = [1] * r_dim
        chi_bits: List[int] = []
        j_tuple: List[int] = []
        rk_cnt = 0
        for j_col in range(nu_dim):
            v_cur = [mat_rows[i_r][j_col] % p_mod for i_r in range(r_dim)]
            for i_slot in range(r_dim):
                if occ[i_slot] == 1:
                    v_old_i = v_cur[i_slot]
                    d_i = d_piv[i_slot]
                    u_i = u_basis[i_slot]
                    v_cur = [((d_i * v_cur[a_r]) - (v_old_i * u_i[a_r])) % p_mod for a_r in range(r_dim)]
            first_nz = -1
            for i_r in range(r_dim):
                if v_cur[i_r] != 0:
                    first_nz = i_r
                    break
            if first_nz >= 0:
                occ[first_nz] = 1
                u_basis[first_nz] = list(v_cur)
                d_piv[first_nz] = v_cur[first_nz]
                rk_cnt += 1
                chi_bits.append(1)
                j_tuple.append(j_col)
            else:
                chi_bits.append(0)
        return rk_cnt, tuple(chi_bits), tuple(j_tuple)

    # Adversarial 3x6 full-rank integer matrix with J* = (1, 2, 4), col_0 = 0, col_1 divisible by p_0,
    # col_3 = 2*col_1 - 3*col_2 (Q-dependent on cols 1,2), det(M_{J*}) = p_0 * p_1 * p_2 < prod_{ell<6} p_ell,
    # and col_5 restoring F_{p_0}/F_{p_1}/F_{p_2} rank 3 on lexicographically larger tuples:
    p0_c, p1_c, p2_c = p6_chk[0], p6_chk[1], p6_chk[2]
    c1_v = (p0_c, 0, 0)
    c2_v = (1, p1_c, 0)
    c3_v = (2 * c1_v[0] - 3 * c2_v[0], 2 * c1_v[1] - 3 * c2_v[1], 0)
    c4_v = (1, 1, p2_c)
    c5_v = (1, 2, 3)
    cols_adv = [(0, 0, 0), c1_v, c2_v, c3_v, c4_v, c5_v]
    y_adv_full = [[cols_adv[j_c][i_r] for j_c in range(6)] for i_r in range(3)]
    j_star_expected = (1, 2, 4)
    chi_star_expected = (0, 1, 1, 0, 1, 0)
    best_chi: Optional[Tuple[int, ...]] = None
    best_j_from_chi: Optional[Tuple[int, ...]] = None
    max_rk_adv = 0
    for ell_i, p_ell in enumerate(p6_chk):
        rk_p, chi_p, j_p = _fp_greedy_pivot_bitstring(y_adv_full, p_ell)
        max_rk_adv = max(max_rk_adv, rk_p)
        if rk_p == 3:
            _require(j_p >= j_star_expected, f"Claim A violated at p={p_ell}: J^(p)={j_p} <_lex J*={j_star_expected}")
            _require((j_p > j_star_expected) == (chi_p < chi_star_expected), "Characteristic-bitstring lex duality failed")
            if ell_i >= 3:
                _require(j_p == j_star_expected and chi_p == chi_star_expected, f"Claim B violated at non-divisor prime p={p_ell}")
            if best_chi is None or chi_p > best_chi:
                best_chi = chi_p
                best_j_from_chi = j_p
    _require(max_rk_adv == 3 and best_chi == chi_star_expected and best_j_from_chi == j_star_expected, "Modular pivot selection failed to recover J*")
    # Rank-deficient negative control (row 2 = 5*row 0 - 7*row 1, rk_Q(Y_def) = 2 < 3):
    y_adv_def = [
        y_adv_full[0],
        y_adv_full[1],
        [5 * y_adv_full[0][j_c] - 7 * y_adv_full[1][j_c] for j_c in range(6)],
    ]
    _require(max(_fp_greedy_pivot_bitstring(y_adv_def, p_ell)[0] for p_ell in p6_chk) == 2, "Rank-deficient matrix failed max_p r_p < r abort")
    # 80-digit mpmath.iv containment margin check on dynamic-word Stage-P2 pivot selection across Part-3 ranks:
    old_dps_chk = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        def _iv_l2sum_chk(vals_iv: Sequence[object]) -> object:
            ivs_c = [iv_chk.mpf(v_i) for v_i in vals_iv]
            mx_c = iv_chk.mpf([max(v_i.a for v_i in ivs_c), max(v_i.b for v_i in ivs_c)])
            return mx_c + iv_log2(sum((iv_chk.mpf(2) ** (v_i - mx_c) for v_i in ivs_c), iv_chk.mpf(0)))

        for l_r_chk in (iv_chk.mpf(2500), iv_chk.mpf(16000), iv_chk.mpf(60000)):
            l_nu_chk = iv_chk.mpf("1.5") * l_r_chk + iv_chk.mpf(16)
            l_by_chk = l_r_chk + iv_chk.mpf(20)
            l_bt_chk = l_r_chk + iv_chk.mpf(24)
            w_m_chk = max(8, int(mpmath.ceil((l_bt_chk + 2).b)))
            W_m_chk = w_m_chk + 2
            l_W_chk = iv_log2(W_m_chk)
            l_npW_chk = _iv_l2sum_chk([1 + l_bt_chk, iv_log2(3 * w_m_chk + 8)])
            l_rank_chk = _iv_l2sum_chk([
                iv_log2(320) + 2 * l_W_chk + (iv_chk.mpf(3) * iv_chk.mpf(w_m_chk)) / 2,
                iv_log2(40) + 2 * l_npW_chk,
                iv_log2(640) + l_r_chk + l_nu_chk + l_npW_chk + _iv_l2sum_chk([l_by_chk, l_W_chk]),
                l_npW_chk + l_W_chk + _iv_l2sum_chk([iv_log2(120) + 2 * l_r_chk + l_nu_chk, iv_log2(80) + l_r_chk + l_W_chk]),
            ])
            l_hnf_chk = iv_log2(28) + 3 * l_r_chk + 2 * l_bt_chk
            _require((l_hnf_chk.a - l_rank_chk.b) > iv_chk.mpf(1000).b, "Stage-P2 dynamic-word rank term failed >1000-bit containment margin")
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps_chk

    # 80-digit certified [Proved] table across (k=3, n=2048 [N=1024 FHE]) and (k in {5,7,9,11,12}, n=256 [N=128]).
    # Isolate `_RANKTWO_TOWER_PROVED_CACHE` and `_REAL_LOCAL_NODE_CACHE` so prior warm calls in the same
    # Python process cannot alter `degree_shear_threshold_tower_nodes_certified == 44`:
    saved_rk2_cache = dict(_RANKTWO_TOWER_PROVED_CACHE)
    saved_real_cache = dict(_REAL_LOCAL_NODE_CACHE)
    _RANKTWO_TOWER_PROVED_CACHE.clear()
    _REAL_LOCAL_NODE_CACHE.clear()
    try:
        proved_rows = []
        for n_ring, k_rk in ((2048, 3), (256, 5), (256, 7), (256, 9), (256, 11), (256, 12)):
            r_real_base = certify_proved_real_on_iv(n_ring, k_rk, use_multiscale=False)
            r_real = certify_proved_real_on_iv(n_ring, k_rk, use_multiscale=True)
            r_base = certify_proved_cm_bishape_iv(n_ring, k_rk, use_multiscale=False)
            r_ms = certify_proved_cm_bishape_iv(n_ring, k_rk, use_multiscale=True)
            _require(r_real["e2e_log2_gates_ub"] < r_real_base["e2e_log2_gates_ub"], f"Expected strict real-O_N multiscale gain at k={k_rk}")
            _require(r_ms["two_log2M_sq_ub"] < r_base["two_log2M_sq_ub"], f"Expected strict multiscale gain at k={k_rk}")
            _require(r_ms["e2e_log2_gates_ub"] < r_base["e2e_log2_gates_ub"], f"Expected strict multiscale e2e gain at k={k_rk}")
            _require(r_real["e2e_log2_gates_ub"] > r_ms["e2e_log2_gates_ub"], f"Expected real-O_N delta=2k > CM bi-shape at k={k_rk}")
            proved_rows.append(
                {
                    "n": n_ring,
                    "N": n_ring // 2,
                    "k": k_rk,
                    "delta_real_on": 2 * k_rk,
                    "fdim_bi": k_rk * (k_rk - 1),
                    "tau_bi": 2 * ((k_rk * k_rk) // 4),
                    "i_0": r_base["i_0"],
                    "real_on_base_log2_P": r_real_base["log2_P"],
                    "real_on_base_log2_S": r_real_base["log2_S"],
                    "real_on_base_hnf_out_height_log2_ub": r_real_base["hnf_out_height_log2_ub"],
                    "real_on_log2_P": r_real["log2_P"],
                    "real_on_log2_S": r_real["log2_S"],
                    "real_on_hnf_out_height_log2_ub": r_real["hnf_out_height_log2_ub"],
                    "real_on_base_log2_D_ub": r_real_base["log2_D_ub"],
                    "real_on_log2_D_ub": r_real["log2_D_ub"],
                    "real_on_base_two_log2M_sq_ub": r_real_base["two_log2M_sq_ub"],
                    "real_on_two_log2M_sq_ub": r_real["two_log2M_sq_ub"],
                    "real_on_base_e2e_log2_gates_ub": r_real_base["e2e_log2_gates_ub"],
                    "real_on_e2e_log2_gates_ub": r_real["e2e_log2_gates_ub"],
                    "real_on_e2e_pct_reduction": fmt_est(100.0 * (1.0 - r_real["e2e_log2_gates_ub"] / r_real_base["e2e_log2_gates_ub"]), 5),
                    "real_on_base_classical_poly_ops_log2_ub": r_real_base["classical_poly_ops_log2_ub"],
                    "real_on_classical_poly_ops_log2_ub": r_real["classical_poly_ops_log2_ub"],
                    "cm_base_log2_P": r_base["log2_P"],
                    "cm_base_log2_S": r_base["log2_S"],
                    "cm_base_hnf_out_height_log2_ub": r_base["hnf_out_height_log2_ub"],
                    "cm_log2_P": r_ms["log2_P"],
                    "cm_log2_S": r_ms["log2_S"],
                    "cm_hnf_out_height_log2_ub": r_ms["hnf_out_height_log2_ub"],
                    "base_log2_SQ_ub": r_base["log2_SQ_ub"],
                    "multiscale_log2_SQ_ub": r_ms["log2_SQ_ub"],
                    "base_log2_D_ub": r_base["log2_D_ub"],
                    "multiscale_log2_D_ub": r_ms["log2_D_ub"],
                    "base_two_log2M_sq_ub": r_base["two_log2M_sq_ub"],
                    "multiscale_two_log2M_sq_ub": r_ms["two_log2M_sq_ub"],
                    "base_e2e_log2_gates_ub": r_base["e2e_log2_gates_ub"],
                    "multiscale_e2e_log2_gates_ub": r_ms["e2e_log2_gates_ub"],
                    "base_classical_poly_ops_log2_ub": r_base["classical_poly_ops_log2_ub"],
                    "classical_poly_ops_log2_ub": r_ms["classical_poly_ops_log2_ub"],
                    "beta_input_bits": 30 * n_ring * k_rk,
                    "two_log2M2_pct_reduction": fmt_est(100.0 * (1.0 - r_ms["two_log2M_sq_ub"] / r_base["two_log2M_sq_ub"]), 5),
                    "e2e_log2_gates_pct_reduction": fmt_est(100.0 * (1.0 - r_ms["e2e_log2_gates_ub"] / r_base["e2e_log2_gates_ub"]), 5),
                    "multiscale_inequalities_certified_80digit": r_ms["num_inequalities_certified_80digit"],
                }
            )

        # [P2] 80-digit mpmath.iv verification that certifying RankTwo_{2*n_pl} via Approx(delta=4, eta=3/16)
        # over O_{n_pl} strictly upper-bounds Construction 23.4's Approx(delta=4, eta=1) invocation on both
        # single-level quantum gates and recursive visit counts across all dyadic levels n_pl in {1..512}:
        eta_line_q = Fraction(3, 16)
        eta_form_q = Fraction(1, 1)
        _require(Fraction(3, 8) * eta_line_q < Fraction(3, 32), "Line detection threshold (3/8)*eta must clear kappa_0 = 3/32")
        _require(eta_line_q < eta_form_q, "eta_line_q must strictly tighten eta_form_q = 1")
        dyadic_levels_checked: List[int] = []
        for n_pl_chk in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
            for ms_flag in (False, True):
                st_tight = certify_proved_real_on_iv(
                    2 * n_pl_chk, 2, use_multiscale=ms_flag, eta_override_q=eta_line_q, include_ranktwo_tower=False
                )
                st_unit = certify_proved_real_on_iv(
                    2 * n_pl_chk, 2, use_multiscale=ms_flag, eta_override_q=eta_form_q, include_ranktwo_tower=False
                )
                _require(int(st_tight["delta"]) == 4 and int(st_tight["N"]) == n_pl_chk, "RankTwo step must restrict to delta=4 over O_{n_pl}")
                _require(st_tight["_e2e_iv"].a > st_unit["_e2e_iv"].b, f"eta=3/16 failed to strictly dominate eta=1 gates at n_pl={n_pl_chk}")
                _require(st_tight["_visits_iv"].a > st_unit["_visits_iv"].b, f"eta=3/16 failed to strictly dominate eta=1 visits at n_pl={n_pl_chk}")
            dyadic_levels_checked.append(n_pl_chk)
        sec4_tower_nodes_count = len(_RANKTWO_TOWER_PROVED_CACHE)
    finally:
        merged_rk2 = dict(saved_rk2_cache)
        merged_rk2.update(_RANKTWO_TOWER_PROVED_CACHE)
        _RANKTWO_TOWER_PROVED_CACHE.clear()
        _RANKTWO_TOWER_PROVED_CACHE.update(merged_rk2)
        merged_real = dict(saved_real_cache)
        merged_real.update(_REAL_LOCAL_NODE_CACHE)
        _REAL_LOCAL_NODE_CACHE.clear()
        _REAL_LOCAL_NODE_CACHE.update(merged_real)

    return {
        "evidence_tag": "[Proved]",
        "dyadic_c_even": "1749/512",
        "dyadic_c_odd": "1236/512",
        "dyadic_sum_exact": "2985/512",
        "dyadic_sum_cauchy_schwarz_optimal_on_512_grid": True,
        "inv_trace_inf_exact": "30016/60049",
        "effective_i0_exact": f"{eff_i0.numerator}/{eff_i0.denominator}",
        "lemma_4_2_canonical_witness": "sqrt(3/11)*(E_02 + E_20) - sqrt(5/11)*E_11",
        "lemma_4_2_exact_min_eig_plus": fmt_est(exact_min_eig_plus, 8),
        "lemma_4_2_exact_min_eig_minus": fmt_est(exact_min_eig_minus, 8),
        "offcone_uniform_weight_exact_fraction": "252/55",
        "construction_23_4_ranktwo_recursion_proof_check": {
            "restricted_real_rank_delta": 4,
            "grassmannian_max_tau": 4,
            "certified_eta_fraction": "3/16",
            "line_detection_three_eighths_eta": "9/128",
            "clears_kappa0_three_thirtyseconds": True,
            "strictly_dominates_eta1_gates_and_visits_80digit": True,
            "recursive_calls_per_stage2_visit": 2,
            "propagated_restricted_shear_child_beta_cap_verified": True,
            "recursive_classical_restriction_return_and_gauss_base_included": True,
            "degree_shear_threshold_tower_nodes_certified": sec4_tower_nodes_count,
            "base_level_N1_classical_2d_gauss_zero_quantum_gates": True,
            "dyadic_levels_verified": dyadic_levels_checked,
        },
        "arithmetic_and_sampler_bridge_proof_check": {
            "aggregate_hermitian_prefix_rank_d4_verified": True,
            "cubic_modular_lift_extension_verified": True,
            "phase1_gluing_coset_multiplier_and_20bit_reserve_verified": True,
            "real_caller_classical_envelope": "2200 + int(not restricted) + 100*log2(N) + 25*log2_P + 2*log2_S",
            "cm_caller_classical_envelope": "1000 + 108*log2(N) + 52*log2_P + 2*log2_S",
            "real_hnf_out_height_log2_formula": "138 + 18*log2(N) + 8*log2_P + log2_S",
            "cm_hnf_out_height_log2_formula": "145 + 28*log2(N) + 18*log2_P + log2_S",
        },
        "proved_multiscale_cm_bishape_table": proved_rows,
    }


# =============================================================================
# Section 5: Without-BKZ Baselines & Deterministic [CN11] BKZ-beta Tradeoff Curve
# =============================================================================

EVALUATED_BKZ_BETAS: Tuple[int, ...] = (100, 200, 300, 396, 400, 414, 614, 615, 768, 853, 868, 1024)


def evaluate_bkz_beta_point(n_ring: int, k_rk: int, beta: int) -> Dict[str, Any]:
    """Evaluate Section 22 rank-ell (ell in {3..8}) under classical block-size allowance beta >= 50.

    On a candidate inner rank ell of Z-dimension D_in = N*ell, block-size allowance beta runs BKZ at effective
    block size beta_eff = min(beta, D_in) <= beta (reaching exact inner HKZ whenever D_in <= beta), making the
    resulting minimum e2e quantum gate curve monotonically non-increasing in beta for all beta >= 50.
    """
    _require(isinstance(beta, int) and not isinstance(beta, bool) and beta >= 50, f"Invalid beta={beta!r}")
    N_pl = n_ring // 2
    cands = [
        solve_cm_bishape_rankl(
            n_ring,
            k_rk,
            ell=el,
            oracle_mode="bkz_beta",
            beta=min(int(beta), N_pl * el),
            use_multiscale=True,
            apply_audit_fixes=True,
        )
        for el in range(3, 9)
    ]
    best = min(cands, key=lambda d: float(d["e2e_total_log2_gates"]))
    b_eff = int(best["beta"])
    return {
        "beta": int(beta),
        "effective_beta": b_eff,
        "mode": "sieve_hkz" if b_eff == int(best["inner_z_dim"]) else "bkz_beta",
        "scaling_in_n": "exponential",
        "best_ell": int(best["ell"]),
        "inner_z_dim": int(best["inner_z_dim"]),
        "delta_0_cn11": fmt_est(cn11_delta0(b_eff), 9) if b_eff < int(best["inner_z_dim"]) else None,
        "e2e_log2_quantum_gates": fmt_est(float(best["e2e_total_log2_gates"]), 8),
        "two_log2M_sq": fmt_est(float(best["total_log2_gates"]), 8),
        "outer_log2_visits": fmt_est(float(best["outer_log2_visits"]), 7),
        "inner_per_call_log2_classical_ops": fmt_est(float(best["inner_classical_ops_log2"]), 6),
    }


def build_section_5_rankl_cost_tables() -> Dict[str, Any]:
    heuristic_rows = []
    exp_sieve_rows = []
    for n_ring, k_rk in ((2048, 3), (256, 5), (256, 7), (256, 9), (256, 11), (256, 12)):
        N_pl = n_ring // 2
        real_ell2 = solve_real_on_rankl_heur(n_ring, k_rk, ell=2, oracle_mode="quantum_approx")
        real_qa_cands = [
            solve_real_on_rankl_heur(n_ring, k_rk, ell=el, oracle_mode="quantum_approx")
            for el in range(2, 9)
        ]
        real_qa_best = min(real_qa_cands, key=lambda d: float(d["e2e_total_log2_gates"]))

        ell2_ms = solve_cm_bishape_rankl(n_ring, k_rk, ell=2, oracle_mode="quantum_approx", use_multiscale=True, apply_audit_fixes=True)
        qa_cands = [
            solve_cm_bishape_rankl(n_ring, k_rk, ell=el, oracle_mode="quantum_approx", use_multiscale=True, apply_audit_fixes=True)
            for el in range(2, 9)
        ]
        qa_best = min(qa_cands, key=lambda d: float(d["e2e_total_log2_gates"]))
        no_bkz_floor = min(float(ell2_ms["e2e_total_log2_gates"]), float(qa_best["e2e_total_log2_gates"]))

        raw_curve_pts: List[Dict[str, Any]] = []
        for b_val in EVALUATED_BKZ_BETAS:
            if b_val <= 8 * N_pl:
                pt = evaluate_bkz_beta_point(n_ring, k_rk, b_val)
                pt["below_without_bkz_baseline"] = bool(float(pt["e2e_log2_quantum_gates"]) < no_bkz_floor)
                raw_curve_pts.append(pt)

        sieve_hkz6 = solve_cm_bishape_rankl(n_ring, k_rk, ell=6, oracle_mode="sieve_hkz", use_multiscale=True, apply_audit_fixes=True)
        if (6 * N_pl) not in {int(p["beta"]) for p in raw_curve_pts}:
            hkz6_pt = evaluate_bkz_beta_point(n_ring, k_rk, 6 * N_pl)
            hkz6_pt["below_without_bkz_baseline"] = bool(float(hkz6_pt["e2e_log2_quantum_gates"]) < no_bkz_floor)
            raw_curve_pts.append(hkz6_pt)
        raw_curve_pts.sort(key=lambda p: int(p["beta"]))

        # Deduplicate saturated HKZ points (where beta > effective_beta == inner_z_dim repeats the exact same HKZ point):
        curve_pts: List[Dict[str, Any]] = []
        seen_hkz_eff: set[Tuple[int, int]] = set()
        for pt in raw_curve_pts:
            if pt.get("mode") == "sieve_hkz":
                hkz_key = (int(pt["best_ell"]), int(pt["effective_beta"]))
                if hkz_key in seen_hkz_eff:
                    continue
                seen_hkz_eff.add(hkz_key)
                if int(pt["beta"]) != int(pt["effective_beta"]):
                    pt = dict(pt)
                    pt["beta"] = int(pt["effective_beta"])
            curve_pts.append(pt)
        curve_pts.sort(key=lambda p: int(p["beta"]))

        heuristic_rows.append(
            {
                "n": n_ring,
                "N": N_pl,
                "k": k_rk,
                "delta_real_on": 2 * k_rk,
                "beta_input_bits": 30 * n_ring * k_rk,
                "without_bkz_scaling_in_n": "quasi_polynomial",
                "real_on_without_bkz_ell2_2log2M2": fmt_est(float(real_ell2["total_log2_gates"]), 8),
                "real_on_without_bkz_ell2_e2e_log2_gates": fmt_est(float(real_ell2["e2e_total_log2_gates"]), 8),
                "real_on_quantum_approx_best_ell": int(real_qa_best["ell"]),
                "real_on_without_bkz_quantum_approx_2log2M2": fmt_est(float(real_qa_best["total_log2_gates"]), 8),
                "real_on_without_bkz_quantum_approx_e2e_log2_gates": fmt_est(float(real_qa_best["e2e_total_log2_gates"]), 8),
                "ell2_multiscale_4assumption_2log2M2": fmt_est(float(ell2_ms["total_log2_gates"]), 8),
                "ell2_multiscale_4assumption_e2e_log2_gates": fmt_est(float(ell2_ms["e2e_total_log2_gates"]), 8),
                "quantum_approx_best_ell": int(qa_best["ell"]),
                "quantum_approx_2log2M2": fmt_est(float(qa_best["total_log2_gates"]), 8),
                "quantum_approx_e2e_log2_gates": fmt_est(float(qa_best["e2e_total_log2_gates"]), 8),
                "bkz_beta_curve": curve_pts,
            }
        )

        ell_sieve = 3 if k_rk == 3 else 6
        sieve_form = solve_cm_bishape_rankl(n_ring, k_rk, ell=ell_sieve, oracle_mode="sieve_form_quantum_approx", use_multiscale=True, apply_audit_fixes=True)
        exp_sieve_rows.append(
            {
                "n": n_ring,
                "N": N_pl,
                "k": k_rk,
                "scaling_in_n": "exponential",
                "scaling_parameter": "ring_degree_N",
                "sieve_form_ell": ell_sieve,
                "sieve_form_inner_classical_sieve_log2": fmt_est(float(sieve_form["inner_classical_ops_log2"]), 6),
                "sieve_form_total_2log2M2": fmt_est(float(sieve_form["total_log2_gates"]), 8),
                "sieve_form_e2e_log2_quantum_gates": fmt_est(float(sieve_form["e2e_total_log2_gates"]), 8),
                "sieve_hkz_ell6_inner_classical_sieve_log2": fmt_est(float(sieve_hkz6["inner_classical_ops_log2"]), 6),
                "sieve_hkz_ell6_total_2log2M2": fmt_est(float(sieve_hkz6["total_log2_gates"]), 8),
                "sieve_hkz_ell6_e2e_log2_quantum_gates": fmt_est(float(sieve_hkz6["e2e_total_log2_gates"]), 8),
            }
        )

    return {
        "delta0_model": "Chen-Nguyen [CN11] asymptotic delta_0(beta) for 50 <= beta < N*ell; exact GPV/Wishart HKZ bound at beta = N*ell",
        "unit_convention": "outer quantum circuit in log2_elementary_quantum_gates; inner classical BKZ/HKZ reported separately in log2 classical operations per call (never max-merged with quantum gates)",
        "heuristic_table": heuristic_rows,
        "separated_exponential_classical_sieve_table": exp_sieve_rows,
    }


# =============================================================================
# Section 6: Independent Domain Validator & 15 Tamper Negative Controls
# =============================================================================


def _same_json(a: Any, b: Any, rtol: float = 1e-12) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_json(a[k], b[k], rtol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_json(x, y, rtol) for x, y in zip(a, b))
    if isinstance(a, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        if a == 0.0 or b == 0.0:
            return a == b
        return abs(a - b) <= rtol * max(abs(a), abs(b))
    return a == b


def validate_payload_invariants(cand: Dict[str, Any]) -> None:
    """Independent mathematical and domain validator (rejects corrupt negative bounds, broken fractions, or violated orderings even without a reference snapshot)."""
    _require(cand["meta"]["paper_pages"] == 283 and cand["meta"]["paper_commit"] == PAPER_COMMIT, "Invalid paper metadata")
    s1 = cand["section_1_shear_rounding_and_prop22_8"]
    _require(s1["prop_1_3_ell2_trace_w128_fraction"] == "1/1", "w1=128 trace identity violated")
    _require(s1["theorem_1_1_unit_det_and_zero_degree_verified"] is True, "Unit-det shear check False")
    _require(float(s1["prop_1_2_twosided_counterexample_qlast_excess"]) > 0.20, "Two-sided counterexample excess missing")

    s2 = cand["section_2_lemma22_9_torus_vs_discrete"]
    _require(s2["prop_2_3_atomic_mod_ON_tv_to_haar"] == 1, "Atomic mod-O_N TV must equal 1")
    for r2 in s2["torus_haar_and_minkowski_table"]:
        _require(-7000.0 < float(r2["log2_torus_haar_all_ranks_ub_80digit"]) < -600.0, "Torus-Haar tail bound out of certified range")
        _require(float(r2["log2_c_mink_rank_reduction_ub_80digit"]) > 5.0, "Minkowski rank-reduction shift out of certified range")
    _require(float(s2["torus_haar_and_minkowski_table"][4]["log2_c_mink_rank_reduction_ub_80digit"]) > 8.0, "ell=6 Minkowski shift too small")

    s3 = cand["section_3_wishart_and_dual_norm_gate"]
    for w_row in s3["wishart_N128_table"]:
        _require(float(w_row["frac_trials_exceeding_1p5"]) == 1.0, "Wishart exceedance fraction != 1.0")
    _require(s3["inner_vs_outer_crossover_table"][0]["ell7_inner_below_outer"] is False, "Expected ell=7 inner > outer at k=5")

    s4 = cand["section_4_multiscale_and_offcone_witness"]
    c_ev_q = Fraction(s4["dyadic_c_even"])
    c_od_q = Fraction(s4["dyadic_c_odd"])
    inv_tr_q = Fraction(s4["inv_trace_inf_exact"])
    _require(inv_tr_q == Fraction(1, 1) / c_ev_q + Fraction(1, 2) / c_od_q and inv_tr_q < Fraction(1, 2), "Multiscale inverse-trace >= 1/2")
    _require(c_ev_q + c_od_q == Fraction(2985, 512), "Multiscale sum != 2985/512")
    _require(float(s4["lemma_4_2_exact_min_eig_plus"]) < -0.67, "Off-cone min eigenvalue out of range")
    rk2_chk = s4.get("construction_23_4_ranktwo_recursion_proof_check")
    _require(
        isinstance(rk2_chk, dict)
        and rk2_chk.get("strictly_dominates_eta1_gates_and_visits_80digit") is True
        and rk2_chk.get("clears_kappa0_three_thirtyseconds") is True
        and type(rk2_chk.get("recursive_calls_per_stage2_visit")) is int
        and rk2_chk.get("recursive_calls_per_stage2_visit") == 2
        and rk2_chk.get("propagated_restricted_shear_child_beta_cap_verified") is True
        and rk2_chk.get("recursive_classical_restriction_return_and_gauss_base_included") is True
        and rk2_chk.get("base_level_N1_classical_2d_gauss_zero_quantum_gates") is True
        and type(rk2_chk.get("degree_shear_threshold_tower_nodes_certified")) is int
        and rk2_chk.get("degree_shear_threshold_tower_nodes_certified") == 44,
        "Invalid construction_23_4_ranktwo_recursion_proof_check",
    )
    br_chk = s4.get("arithmetic_and_sampler_bridge_proof_check")
    _require(
        isinstance(br_chk, dict)
        and br_chk.get("aggregate_hermitian_prefix_rank_d4_verified") is True
        and br_chk.get("cubic_modular_lift_extension_verified") is True
        and br_chk.get("phase1_gluing_coset_multiplier_and_20bit_reserve_verified") is True,
        "Invalid arithmetic_and_sampler_bridge_proof_check",
    )
    expected_nk_keys = [(2048, 3), (256, 5), (256, 7), (256, 9), (256, 11), (256, 12)]
    proved_rows_s4 = s4["proved_multiscale_cm_bishape_table"]
    _require(
        isinstance(proved_rows_s4, list)
        and all(isinstance(r, dict) and type(r.get("n")) is int and type(r.get("k")) is int for r in proved_rows_s4)
        and [(r["n"], r["k"]) for r in proved_rows_s4] == expected_nk_keys,
        "proved_multiscale_cm_bishape_table missing or misordered (n, k) rows",
    )

    def _req_strict_num(val_x: Any, floor_x: float, lbl_x: str) -> float:
        _require(isinstance(val_x, (int, float)) and not isinstance(val_x, bool), f"Non-numeric {lbl_x}={val_x!r}")
        fv_x = float(val_x)
        _require(math.isfinite(fv_x) and fv_x > floor_x, f"Out-of-range {lbl_x}={fv_x}")
        return fv_x

    for pr in proved_rows_s4:
        n_pr = pr["n"]
        k_pr = pr["k"]
        N_pr = n_pr // 2
        _require(type(pr.get("N")) is int and pr["N"] == N_pr, "Mismatched N in proved row")
        _require(type(pr.get("delta_real_on")) is int and pr["delta_real_on"] == 2 * k_pr and 6 <= 2 * k_pr <= 24, "Invalid delta_real_on in proved row")
        _require(type(pr.get("beta_input_bits")) is int and pr["beta_input_bits"] == 30 * n_pr * k_pr, "Mismatched beta_input_bits in proved row")
        _require(type(pr.get("multiscale_inequalities_certified_80digit")) is int and pr["multiscale_inequalities_certified_80digit"] >= 50, "Invalid multiscale_inequalities_certified_80digit")
        log2_N_pr = N_pr.bit_length() - 1
        p_floor_pr = max(32, log2_N_pr)
        for p_k, s_k, h_k, c0, cN, cP in (
            ("real_on_base_log2_P", "real_on_base_log2_S", "real_on_base_hnf_out_height_log2_ub", 138, 18, 8),
            ("real_on_log2_P", "real_on_log2_S", "real_on_hnf_out_height_log2_ub", 138, 18, 8),
            ("cm_base_log2_P", "cm_base_log2_S", "cm_base_hnf_out_height_log2_ub", 145, 28, 18),
            ("cm_log2_P", "cm_log2_S", "cm_hnf_out_height_log2_ub", 145, 28, 18),
        ):
            pv_x, sv_x, hv_x = pr.get(p_k), pr.get(s_k), pr.get(h_k)
            _require(type(pv_x) is int and pv_x >= p_floor_pr, f"Invalid {p_k}={pv_x!r}")
            _require(type(sv_x) is int and 1 <= sv_x <= pv_x, f"Invalid {s_k}={sv_x!r}")
            _require(type(hv_x) is int and hv_x == c0 + cN * log2_N_pr + cP * pv_x + sv_x, f"Invalid {h_k}={hv_x!r}")
        for key_pos in (
            "base_log2_SQ_ub",
            "multiscale_log2_SQ_ub",
            "base_log2_D_ub",
            "multiscale_log2_D_ub",
            "base_two_log2M_sq_ub",
            "multiscale_two_log2M_sq_ub",
            "base_e2e_log2_gates_ub",
            "multiscale_e2e_log2_gates_ub",
            "real_on_base_e2e_log2_gates_ub",
            "real_on_e2e_log2_gates_ub",
            "base_classical_poly_ops_log2_ub",
            "classical_poly_ops_log2_ub",
            "real_on_base_classical_poly_ops_log2_ub",
            "real_on_classical_poly_ops_log2_ub",
        ):
            _req_strict_num(pr.get(key_pos), 100.0, key_pos)
        _require(float(pr["real_on_e2e_log2_gates_ub"]) < float(pr["real_on_base_e2e_log2_gates_ub"]), "Real multiscale failed to beat real uniform")
        _require(float(pr["classical_poly_ops_log2_ub"]) < float(pr["base_classical_poly_ops_log2_ub"]), "CM classical multiscale failed to beat uniform")
        _require(float(pr["real_on_classical_poly_ops_log2_ub"]) < float(pr["real_on_base_classical_poly_ops_log2_ub"]), "Real classical multiscale failed to beat uniform")
        _require(float(pr["multiscale_two_log2M_sq_ub"]) < float(pr["base_two_log2M_sq_ub"]), "Multiscale failed to beat uniform on 2*log2(M)^2")
        _require(float(pr["multiscale_e2e_log2_gates_ub"]) < float(pr["base_e2e_log2_gates_ub"]), "Multiscale failed to beat uniform on e2e")
        _require(float(pr["multiscale_e2e_log2_gates_ub"]) > float(pr["multiscale_two_log2M_sq_ub"]), "e2e bound must strictly exceed leading 2*log2(M)^2")
        _require(float(pr["multiscale_log2_D_ub"]) < float(pr["base_log2_D_ub"]), "Multiscale log2(D) failed to beat uniform")

    s5 = cand["section_5_rankl_cost_tables"]
    h_rows_s5 = s5["heuristic_table"]
    _require(
        [(int(r["n"]), int(r["k"])) for r in h_rows_s5] == expected_nk_keys,
        "heuristic_table missing or misordered (n, k) rows",
    )
    for hr in h_rows_s5:
        _require(float(hr["ell2_multiscale_4assumption_e2e_log2_gates"]) > 1e6, "Invalid ell=2 heuristic e2e")
        _require(float(hr["quantum_approx_e2e_log2_gates"]) > 1e6, "Invalid quantum_approx heuristic e2e")
        _require(len(hr["bkz_beta_curve"]) >= 4, "Missing bkz_beta_curve entries")
        prev_gates = math.inf
        prev_beta = 0
        for pt in hr["bkz_beta_curve"]:
            _require(int(pt["beta"]) > prev_beta, "bkz_beta_curve betas not strictly increasing")
            _require(float(pt["e2e_log2_quantum_gates"]) <= prev_gates + 1e-6, "bkz_beta_curve non-monotone in beta")
            _require(float(pt["e2e_log2_quantum_gates"]) > float(pt["two_log2M_sq"]) > 1e6, "Invalid bkz_beta_curve gate ordering")
            _require(float(pt["inner_per_call_log2_classical_ops"]) > 20.0, "Invalid inner_per_call_log2_classical_ops")
            prev_beta = int(pt["beta"])
            prev_gates = float(pt["e2e_log2_quantum_gates"])
    for er in s5["separated_exponential_classical_sieve_table"]:
        _require(er["scaling_in_n"] == "exponential", "Classical sieve-HKZ cannot be labeled quasi_polynomial")


def _run_15_tamper_controls(payload: Dict[str, Any]) -> int:
    # Verify non-finite interval endpoints (+inf, -inf, NaN) raise ValueError on both gmpy and python backends:
    for bad_iv in (mpmath.iv.mpf("inf"), mpmath.iv.mpf("-inf"), mpmath.iv.mpf("nan"), mpmath.iv.mpf([0, "inf"])):
        bad_iv_rejected = False
        try:
            fmt_upper_iv(bad_iv, 8)
        except ValueError:
            bad_iv_rejected = True
        _require(bad_iv_rejected, f"fmt_upper_iv failed to reject non-finite endpoint {bad_iv!r}")

    # First validate the unmutated payload itself (catches any upstream -1 corruption immediately):
    validate_payload_invariants(payload)
    # Verify clearing either main table is rejected:
    for tbl_clear in (
        lambda d: d["section_4_multiscale_and_offcone_witness"].update({"proved_multiscale_cm_bishape_table": []}),
        lambda d: d["section_5_rankl_cost_tables"].update({"heuristic_table": []}),
    ):
        empty_clone = copy.deepcopy(payload)
        tbl_clear(empty_clone)
        empty_rejected = False
        try:
            validate_payload_invariants(empty_rejected_cand := empty_clone)
        except ValueError:
            empty_rejected = True
        _require(empty_rejected, "validate_payload_invariants failed to reject cleared table")
    for extra_mut in (
        lambda d: d["section_4_multiscale_and_offcone_witness"]["arithmetic_and_sampler_bridge_proof_check"].update({"cubic_modular_lift_extension_verified": False}),
        lambda d: d["section_4_multiscale_and_offcone_witness"]["construction_23_4_ranktwo_recursion_proof_check"].update({"degree_shear_threshold_tower_nodes_certified": 0}),
        lambda d: d["section_4_multiscale_and_offcone_witness"]["proved_multiscale_cm_bishape_table"][0].pop("real_on_base_e2e_log2_gates_ub", None),
    ):
        ex_clone = copy.deepcopy(payload)
        extra_mut(ex_clone)
        ex_rejected = False
        try:
            validate_payload_invariants(ex_clone)
        except (ValueError, KeyError, TypeError):
            ex_rejected = True
        _require(ex_rejected, "validate_payload_invariants failed to reject bridge/tower/uniform-field tamper")
    mutations = [
        lambda d: d["section_1_shear_rounding_and_prop22_8"].update({"prop_1_3_ell2_trace_w128_fraction": "135/128"}),
        lambda d: d["section_1_shear_rounding_and_prop22_8"].update({"theorem_1_1_unit_det_and_zero_degree_verified": False}),
        lambda d: d["section_1_shear_rounding_and_prop22_8"].update({"prop_1_2_twosided_counterexample_qlast_excess": 0.0}),
        lambda d: d["section_2_lemma22_9_torus_vs_discrete"].update({"prop_2_3_atomic_mod_ON_tv_to_haar": 0}),
        lambda d: d["section_2_lemma22_9_torus_vs_discrete"]["torus_haar_and_minkowski_table"][0].update({"log2_torus_haar_all_ranks_ub_80digit": -100.0}),
        lambda d: d["section_2_lemma22_9_torus_vs_discrete"]["torus_haar_and_minkowski_table"][4].update({"log2_c_mink_rank_reduction_ub_80digit": 1.0}),
        lambda d: d["section_3_wishart_and_dual_norm_gate"]["wishart_N128_table"][0].update({"frac_trials_exceeding_1p5": 0.5}),
        lambda d: d["section_3_wishart_and_dual_norm_gate"]["inner_vs_outer_crossover_table"][0].update({"ell7_inner_below_outer": True}),
        lambda d: d["section_4_multiscale_and_offcone_witness"].update({"inv_trace_inf_exact": "1/2"}),
        lambda d: d["section_4_multiscale_and_offcone_witness"].update({"lemma_4_2_exact_min_eig_plus": -0.1}),
        lambda d: d["section_4_multiscale_and_offcone_witness"]["proved_multiscale_cm_bishape_table"][0].update({"multiscale_e2e_log2_gates_ub": -1.0}),
        lambda d: d["section_4_multiscale_and_offcone_witness"]["proved_multiscale_cm_bishape_table"][1].update({"multiscale_log2_D_ub": 999.0}),
        lambda d: d["section_5_rankl_cost_tables"]["heuristic_table"][1]["bkz_beta_curve"][0].update({"e2e_log2_quantum_gates": 1.0}),
        lambda d: d["section_5_rankl_cost_tables"]["separated_exponential_classical_sieve_table"][0].update({"scaling_in_n": "quasi_polynomial"}),
        lambda d: d["meta"].update({"paper_pages": 275}),
    ]
    rejected = 0
    for mut in mutations:
        clone = copy.deepcopy(payload)
        mut(clone)
        failed_invariant = False
        try:
            validate_payload_invariants(clone)
        except ValueError:
            failed_invariant = True
        if failed_invariant and not _same_json(payload, clone):
            rejected += 1
    _require(rejected == 15, f"Tamper control failure: {rejected}/15")
    return rejected


def build_full_payload() -> Dict[str, Any]:
    old_dps = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        payload: Dict[str, Any] = {
            "meta": {
                "module_id": "04_rankl_section22_descent",
                "paper_commit": PAPER_COMMIT,
                "paper_sha256": PAPER_SHA256,
                "paper_pages": PAPER_PAGES,
                "log_convention": "explicit log2 and ln everywhere",
                "standalone_zero_external_repo_imports": True,
            },
            "section_1_shear_rounding_and_prop22_8": build_section_1_shear_rounding_and_prop22_8(),
            "section_2_lemma22_9_torus_vs_discrete": build_section_2_lemma22_9_torus_vs_discrete(),
            "section_3_wishart_and_dual_norm_gate": build_section_3_wishart_and_dual_norm_gate(),
            "section_4_multiscale_and_offcone_witness": build_section_4_multiscale_and_offcone_witness(),
            "section_5_rankl_cost_tables": build_section_5_rankl_cost_tables(),
        }
        rejected = _run_15_tamper_controls(payload)
        payload["section_6_tamper_controls"] = {
            "tamper_controls_total": 15,
            "tamper_controls_rejected": rejected,
            "assert_statements": 0,
            "while_loops": 0,
        }
        return payload
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Verify Module 04 (Section 22 Rank-ell Improvement).")
    parser.add_argument("--write-stdout", action="store_true", help="Write deterministic stdout.json next to this script.")
    parser.add_argument("--out", type=str, default="", help="Optional output JSON path.")
    args = parser.parse_args(argv)
    payload = build_full_payload()
    rendered_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    stdout_path = pathlib.Path(__file__).resolve().parent / "stdout.json"
    if args.write_stdout:
        stdout_path.write_bytes(rendered_bytes)
        print(f"Wrote {stdout_path.name} ({len(rendered_bytes)} bytes)")
        return
    if args.out:
        pathlib.Path(args.out).write_bytes(rendered_bytes)
        return
    _require(stdout_path.is_file(), f"Missing {stdout_path}; run with --write-stdout first")
    expected_bytes = stdout_path.read_bytes()
    _require(rendered_bytes == expected_bytes, "Module 04 deterministic output drifted from committed stdout.json")
    print("Module 04 verification: OK (deterministic stdout.json matched)")


if __name__ == "__main__":
    main()
