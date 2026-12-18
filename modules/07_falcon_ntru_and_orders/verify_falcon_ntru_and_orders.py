#!/usr/bin/env python3
"""
Standalone Clean-Room Verification Script for Module 07:
`Falcon-512/1024`, `NTRU-HPS/HRSS`, and Singular Lattices over Non-Maximal Orders.

Canonical Manuscript Reference:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module
  lattices", November 2026
  (https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf,
  commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b).

Invariants enforced:
  - Pure Python stdlib + `numpy` + `mpmath` + in-tree `evaluator.part3_bootstrap_iv` (`0` external imports outside this repository).
  - Strictly `python3 -I -B -O -W error` clean (`0` `assert` statements; `0` `while` loops; explicit exceptions).
  - Outward-rounded 60-digit `mpmath.iv` interval certification on all `[Proved]` and `[Conditional]` `<=` upper bounds (`0` plain-float E2E bounds).
"""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal, ROUND_CEILING as ROUND_CEIL, ROUND_FLOOR, localcontext
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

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


FALCON_Q: int = 12289
FALCON_GAMMA_GS_STR: str = "1.17"
FALCON_GAMMA_GS: float = 1.17
FALCON_BETA_SIG_SQ: Dict[int, int] = {
    512: 34034726,
    1024: 70265242,
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _ceil_dec(val: float, decimals: int = 2) -> float:
    """Outward-ceil an already-certified upper `float` (`both float64 and printed decimal >= val`)."""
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
    """Downward-floor an already-certified lower `float` (`both float64 and printed decimal <= val`)."""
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


def _iv_ceil_dec_str(x_val: object, decimals: int = 2) -> str:
    """Outward-ceil a 60-digit `mpmath.iv` interval directly to an exact fixed-point `Decimal` string."""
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
    """Downward-floor a 60-digit `mpmath.iv` interval directly to an exact fixed-point `Decimal` string."""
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
    """Outward-ceil a 60-digit `mpmath.iv` interval directly without binary64 pre-cast."""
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
    """Downward-floor a 60-digit `mpmath.iv` interval directly without binary64 pre-cast."""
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
# 1. Outward-Rounded Interval Formatting & Log-Domain Helpers
# =============================================================================


def format_iv_lb_decimal(x_val: object, sig_digits: int = 12) -> str:
    """Round lower endpoint strictly downward (`ROUND_FLOOR`) to `sig_digits` significant digits."""
    _require(not isinstance(x_val, bool), "Boolean rejected in format_iv_lb_decimal")
    _require(sig_digits >= 4, f"sig_digits must be >= 4, got {sig_digits}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = iv.mpf(x_val)
        lo_mpf = mpmath.mpf(x_iv.a)
        _require(mpmath.isfinite(lo_mpf), f"Non-finite lower endpoint: {lo_mpf!r}")
        if lo_mpf == 0:
            return "0"
        with localcontext() as ctx:
            ctx.prec = max(110, sig_digits + 80)
            ctx.rounding = ROUND_FLOOR
            d_hi = ctx.create_decimal(mpmath.nstr(lo_mpf, 68))
            quant = Decimal(1).scaleb(d_hi.adjusted() - sig_digits + 1, ctx)
            d_fl = d_hi.quantize(quant, rounding=ROUND_FLOOR)
            s = format(d_fl, "f")
            if iv.mpf(s).b > lo_mpf:
                d_fl = (d_fl - quant).quantize(quant, rounding=ROUND_FLOOR)
                s = format(d_fl, "f")
            _require(iv.mpf(s).b <= lo_mpf, f"Outward ROUND_FLOOR failed: {s} > {lo_mpf}")
            return s
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def format_iv_ub_decimal(x_val: object, sig_digits: int = 12) -> str:
    """Round upper endpoint strictly upward (`ROUND_CEIL`) to `sig_digits` significant digits."""
    _require(not isinstance(x_val, bool), "Boolean rejected in format_iv_ub_decimal")
    _require(sig_digits >= 4, f"sig_digits must be >= 4, got {sig_digits}")
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        x_iv = iv.mpf(x_val)
        hi_mpf = mpmath.mpf(x_iv.b)
        _require(mpmath.isfinite(hi_mpf), f"Non-finite upper endpoint: {hi_mpf!r}")
        if hi_mpf == 0:
            return "0"
        with localcontext() as ctx:
            ctx.prec = max(110, sig_digits + 80)
            ctx.rounding = ROUND_CEIL
            d_hi = ctx.create_decimal(mpmath.nstr(hi_mpf, 68))
            quant = Decimal(1).scaleb(d_hi.adjusted() - sig_digits + 1, ctx)
            d_ce = d_hi.quantize(quant, rounding=ROUND_CEIL)
            s = format(d_ce, "f")
            if iv.mpf(s).a < hi_mpf:
                d_ce = (d_ce + quant).quantize(quant, rounding=ROUND_CEIL)
                s = format(d_ce, "f")
            _require(iv.mpf(s).a >= hi_mpf, f"Outward ROUND_CEIL failed: {s} < {hi_mpf}")
            return s
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _log2_sum(vals: Sequence[float]) -> float:
    m = max(vals)
    if m <= -1e250:
        return m
    return m + math.log2(sum(2.0 ** (v - m) for v in vals if (v - m) > -1020.0))


def _logsumexp_float(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


# =============================================================================
# 2. Falcon Key Distribution, Section 13 Forgery Obstruction & Substitute Rigidity
# =============================================================================


def _negacyclic_ntt_eval_mod_12289(polys: np.ndarray) -> np.ndarray:
    """Exact vectorized negacyclic Stockham radix-2 NTT over F_12289 for power-of-two n | 2048."""
    q_p = FALCON_Q
    n = int(polys.shape[-1])
    psi = pow(11, (q_p - 1) // (2 * n), q_p)
    omega = (psi * psi) % q_p
    psi_pows = np.array([pow(psi, i, q_p) for i in range(n)], dtype=np.int64)
    x = ((polys % q_p) * psi_pows[None, :]) % q_p
    bsz = int(x.shape[0])
    half_n = n // 2
    n_stages = n.bit_length() - 1
    m_len = 1
    for _ in range(n_stages):
        stride = n // (2 * m_len)
        tw = np.array([pow(omega, j * stride, q_p) for j in range(m_len)], dtype=np.int64)
        x_v = x.reshape(bsz, 2, half_n // m_len, m_len)
        u = x_v[:, 0, :, :]
        v = (x_v[:, 1, :, :] * tw[None, None, :]) % q_p
        x = np.stack([(u + v) % q_p, (u - v) % q_p], axis=2).reshape(bsz, n)
        m_len *= 2
    return x


def _make_walker_vose_discrete_gaussian_u32(
    sigma: float, half_support: int = 36
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walker-Vose alias table for D_{Z, sigma} on [-half_support, +half_support]."""
    xs = np.arange(-half_support, half_support + 1, dtype=np.int16)
    k_len = int(len(xs))
    ws = np.exp(-(xs.astype(np.float64) ** 2) / (2.0 * sigma * sigma))
    ps = ws / float(np.sum(ws))
    prob = (ps * float(k_len)).tolist()
    alias = list(range(k_len))
    small = [idx for idx, val in enumerate(prob) if val < 1.0]
    large = [idx for idx, val in enumerate(prob) if val >= 1.0]
    for _ in range(k_len + 2):
        if not (small and large):
            break
        s_i = small.pop()
        l_i = large.pop()
        alias[s_i] = l_i
        prob[l_i] = (prob[l_i] + prob[s_i]) - 1.0
        if prob[l_i] < 1.0:
            small.append(l_i)
        else:
            large.append(l_i)
    thr_u32 = np.minimum((1 << 24), np.rint(np.array(prob, dtype=np.float64) * float(1 << 24)).astype(np.uint32))
    return xs, thr_u32, np.array(alias, dtype=np.intp)


def _wilson_95_ci(k_succ: int, n_tot: int) -> Tuple[float, float]:
    _require(n_tot > 0, "n_tot must be positive")
    z = 1.959963984540054
    z2 = z * z
    p_hat = float(k_succ) / float(n_tot)
    denom = 1.0 + z2 / float(n_tot)
    center = (p_hat + z2 / (2.0 * float(n_tot))) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / float(n_tot)) + (z2 / (4.0 * float(n_tot * n_tot))))
    return (max(0.0, center - half), min(1.0, center + half))


def _exact_tower_norm_int(coeffs: Sequence[int]) -> int:
    """
    Exact integer algebraic norm `Nm_{Q(zeta_{2n})/Q}(f) = Res_Z(f(x), x^n + 1)`
    for power-of-two `n`, computed via Kronecker-packed tower norm `f(x)f(-x) = E(x^2)^2 - x^2 O(x^2)^2`
    down to `Z` (`0` floating-point operations).
    """
    cur = [int(c) for c in coeffs]
    d = len(cur)
    _require(d >= 2 and (d & (d - 1)) == 0, f"Expected power-of-two length, got {d}")
    for _ in range(d.bit_length() - 1):
        even = cur[0::2]
        odd = cur[1::2]
        half = d // 2
        mx = max(max(abs(x) for x in even), max(abs(x) for x in odd), 1)
        w = (2 * mx * mx * half).bit_length() + 4
        mask = (1 << w) - 1
        half_bias = 1 << (w - 1)
        pe_s = 0
        po_s = 0
        for idx in range(half - 1, -1, -1):
            pe_s = (pe_s << w) + even[idx]
            po_s = (po_s << w) + odd[idx]
        sq_e = pe_s * pe_s
        sq_o = po_s * po_s

        def _unpack_signed(val_in: int, length: int) -> List[int]:
            out = [0] * length
            v_cur = val_in
            for k_idx in range(length):
                u = v_cur & mask
                if u >= half_bias:
                    u -= 1 << w
                out[k_idx] = u
                v_cur = (v_cur - u) >> w
            return out

        ce = _unpack_signed(sq_e, 2 * half - 1)
        co = _unpack_signed(sq_o, 2 * half - 1)
        nxt = [0] * half
        for k_idx in range(2 * half - 1):
            if k_idx < half:
                nxt[k_idx] += ce[k_idx]
            else:
                nxt[k_idx - half] -= ce[k_idx]
            kp1 = k_idx + 1
            if kp1 < half:
                nxt[kp1] -= co[k_idx]
            elif kp1 < 2 * half:
                nxt[kp1 - half] += co[k_idx]
        cur = nxt
        d = half
    return cur[0]


def verify_falcon_key_distribution_and_obstructions() -> Dict[str, object]:
    """
    Certify:
      1. 60-digit `mpmath.iv` `Gamma(2,1)` placewise slope excess `mu_uncond > +0.0218 > 0`
         and GS existence floor `gamma_min = sqrt(2 * exp(gamma_Euler - 1)) < 1.17`;
      2. Deterministic `NTRUgen` weak-key fraction (`nd_R(L) < sqrt(q)`) on `Falcon-512` (`5,000`
         accepted keys) and `Falcon-1024` (`8,000` accepted keys), including exact `Z`-resultant
         coprimality `gcd_Z(Res(f, x^n + 1), Res(g, x^n + 1)) == 1` (`proving f R + g R = R` and
         strict rank-1 freeness `L = R(f, g)`) + cyclotomic prime-ideal norm floor `Nm(p) >= 12289`;
      3. `Section 13` discrete-Gaussian coset direct-forgery failure (`<= 2^{-1008.29}` / `<= 2^{-2919.14}`
         at universal `Corollary 11.15(b)` ceiling, and `<= 2^{-1093}` / `<= 2^{-3052}` at `Theorem B(d)`
         and `Corollary 13.2(b)` widths, with explicit `[GPV08, Lemma 3.1]` smoothing verification);
      4. Module substitute-key rigidity (`||(f', g')||_2 <= 481.68 / 481.78 < GH_2 = 861.75 / 1216.51`,
         downward-certified Arakelov floor `q / nd_R(L) >= 94.7485` outside `L`), and generic-key
         `p_2^s`-sparsification place-varying determinant boundary for `1 <= s < n`.
    """
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = 60
    mpmath.mp.dps = 60
    try:
        gam_iv = iv.euler
        gamma_gs_iv = iv.mpf(117) / iv.mpf(100)
        mu_uncond_iv = iv.log(gamma_gs_iv / iv.sqrt(2)) + (1 - gam_iv) / 2
        gamma_min_iv = iv.sqrt(2 * iv.exp(gam_iv - 1))
        _require(mu_uncond_iv.a > iv.mpf("0.02182").b, "Gamma(2,1) mean slope excess must exceed +0.02182 nats")
        _require(gamma_min_iv.b < gamma_gs_iv.a, "gamma_min must sit strictly below 1.17")

        mu_uncond_lb = format_iv_lb_decimal(mu_uncond_iv, 10)
        mu_uncond_ub = format_iv_ub_decimal(mu_uncond_iv, 10)
        gamma_min_lb = format_iv_lb_decimal(gamma_min_iv, 10)
        gamma_min_ub = format_iv_ub_decimal(gamma_min_iv, 10)

        # Rank-3 Kannan critical ratio c_rk3 = (4/27)^{1/4}:
        c_rk3_iv = (iv.mpf(4) / iv.mpf(27)) ** (iv.mpf(1) / iv.mpf(4))
        c_rk3_ub = format_iv_ub_decimal(c_rk3_iv, 10)
        q_iv = iv.mpf(FALCON_Q)
        sqrt_q_iv = iv.sqrt(q_iv)
        arakelov_floor_iv = sqrt_q_iv / gamma_gs_iv
        _require(arakelov_floor_iv.a >= iv.mpf("94.74").b, "Arakelov floor outside L must be >= 94.74")
        arakelov_floor_lb = format_iv_lb_decimal(arakelov_floor_iv, 8)

        # Verify place-varying determinant ratio on p_2^s sparsification for 1 <= s < n (e.g. n = 16, s = 1):
        # |1 - zeta_{32}^{2j+1}| = 2 sin((2j+1)*pi/32), which varies across places (violating the rational-determinant CM bi-shape hypothesis)!
        p2_mod_min_n16 = 2 * iv.sin(iv.pi / 32)
        p2_mod_max_n16 = 2 * iv.sin(15 * iv.pi / 32)
        p2_place_ratio_n16 = p2_mod_max_n16 / p2_mod_min_n16
        _require(p2_place_ratio_n16.a > iv.mpf("10.1").b, "Expected |1 - zeta_v| place ratio > 10.1 at n=16")

        forgery_and_rigidity: Dict[str, Dict[str, object]] = {}
        for n in (512, 1024):
            r = 2 * n
            bsig_sq_iv = iv.mpf(FALCON_BETA_SIG_SQ[n])
            bsig_iv = iv.sqrt(bsig_sq_iv)
            rms_min_iv = (iv.mpf(r) / (2 * iv.pi)) * sqrt_q_iv
            _require(rms_min_iv.a > bsig_iv.b, f"Expected Section 13 RMS norm > beta_sig at n={n}")

            # 1) Universal Corollary 11.15(b) unique-decoding width ceiling (`s_0 = sqrt(2n)*sqrt(q)`):
            c_std_iv = bsig_iv / rms_min_iv
            s_theta_iv = iv.sqrt(2 * iv.pi / r) * bsig_iv
            # Explicit [GPV08, Lemma 3.1] smoothing bound at eps_target = 2^{-40}:
            eps_gpv_target = iv.mpf(2) ** (-40)
            eta_gpv_ub_iv = gamma_gs_iv * sqrt_q_iv * iv.sqrt(iv.log(2 * r * (1 + 1 / eps_gpv_target)) / iv.pi)
            _require(s_theta_iv.a > eta_gpv_ub_iv.b, f"Tilted width s_theta must exceed GPV smoothing bound at n={n}")

            eps_ntru_iv = (2 * r) / (iv.exp(iv.pi * (s_theta_iv / (gamma_gs_iv * sqrt_q_iv)) ** 2) - 1)
            eps_sm_hi = max(eps_ntru_iv.b, (iv.mpf(2) ** (-40)).b)
            eps_sm_iv = iv.mpf(eps_sm_hi)
            _require(eps_sm_iv.b < iv.mpf("1e-10").a, "Smoothing parameter epsilon must be < 1e-10")
            corr_log2_iv = iv.log((1 + eps_sm_iv) / (1 - eps_sm_iv)) / iv.log(2)
            log2_p_disc_iv = corr_log2_iv + n * (iv.log(c_std_iv ** 2) + 1 - c_std_iv ** 2) / iv.log(2)
            grover_lb_iv = -log2_p_disc_iv / 2

            # 2) Actual Theorem B(d) (`Definition 11.7`, `eps = 1/2`: `sqrt(2*pi)*varsigma >= (sqrt(2n) + sqrt(14*ln 4))*sqrt(q)`,
            #    so coordinate std. dev. `sigma >= (sqrt(2n) + sqrt(14*ln 4)) / (2*pi) * sqrt(q)`),
            #    Theorem B(d) at `eps = 2^{-4}` (`(sqrt(2n) + sqrt(14*ln 32)) / (2*pi) * sqrt(q)`),
            #    Corollary 13.2(b) deterministic close-vector bound `Phi_{2n} * sqrt(q) / kappa_{2n}` (`Phi_r = (sqrt(r) + 7)^2 / (2*pi)`),
            #    and Section 38 smoothing width `sigma_sec38 = sqrt(n * ln 20) / (pi * sqrt(2)) * sqrt(q)`:
            sigma_thm_b_iv = ((iv.sqrt(iv.mpf(r)) + iv.sqrt(14 * iv.log(4))) / (2 * iv.pi)) * sqrt_q_iv
            rms_thm_b_iv = iv.sqrt(iv.mpf(r)) * sigma_thm_b_iv
            c_thm_b_iv = bsig_iv / rms_thm_b_iv
            log2_p_thm_b_iv = corr_log2_iv + n * (iv.log(c_thm_b_iv ** 2) + 1 - c_thm_b_iv ** 2) / iv.log(2)

            rms_cor132_iv = (iv.sqrt(iv.mpf(r)) * (iv.sqrt(iv.mpf(r)) + iv.sqrt(14 * iv.log(32))) / (2 * iv.pi)) * sqrt_q_iv
            c_cor132_iv = bsig_iv / rms_cor132_iv
            log2_p_cor132_iv = corr_log2_iv + n * (iv.log(c_cor132_iv ** 2) + 1 - c_cor132_iv ** 2) / iv.log(2)

            phi_2n_iv = ((iv.sqrt(iv.mpf(r)) + iv.mpf(7)) ** 2) / (2 * iv.pi)
            kappa_2n_iv = iv.mpf(1) + iv.mpf(1) / iv.mpf(30 * r)
            cor132b_cv_dist_iv = phi_2n_iv * sqrt_q_iv / kappa_2n_iv
            _require(cor132b_cv_dist_iv.a > 4 * bsig_iv.b, f"Expected Corollary 13.2(b) distance > 4 * beta_sig at n={n}")

            sigma_sec38_iv = (iv.sqrt(iv.mpf(n) * iv.log(20)) / (iv.pi * iv.sqrt(2))) * sqrt_q_iv
            rms_sec38_iv = iv.sqrt(iv.mpf(r)) * sigma_sec38_iv
            c_sec38_iv = bsig_iv / rms_sec38_iv
            log2_p_sec38_iv = corr_log2_iv + n * (iv.log(c_sec38_iv ** 2) + 1 - c_sec38_iv ** 2) / iv.log(2)

            if n == 512:
                _require(log2_p_disc_iv.b <= iv.mpf("-1008.29").a, "Falcon-512 coset forgery log2 P must be <= -1008.29")
                _require(log2_p_thm_b_iv.b <= iv.mpf("-1093.80").a, "Falcon-512 Theorem B(d) log2 P must be <= -1093.80")
            else:
                _require(log2_p_disc_iv.b <= iv.mpf("-2919.14").a, "Falcon-1024 coset forgery log2 P must be <= -2919.14")
                _require(log2_p_thm_b_iv.b <= iv.mpf("-3052.18").a, "Falcon-1024 Theorem B(d) log2 P must be <= -3052.18")

            # Exact Poisson-Gamma lower tail P(chi^2_{2n} <= q_p) = exp(-x) sum_{j=n}^infty x^j / j! (x = q_p / 2 < n)
            ln_fact_n_iv = sum((iv.log(k_i) for k_i in range(1, n + 1)), iv.mpf(0))

            def _chi2_tail_iv(x_half: object) -> object:
                xv = iv.mpf(x_half)
                lead = -xv + n * iv.log(xv) - ln_fact_n_iv
                acc = iv.mpf(1)
                term = iv.mpf(1)
                for j_i in range(1, 350):
                    term = term * xv / (n + j_i)
                    acc = acc + term
                rem_ub = term.b * (xv.b / (n + 350)) / max(mpmath.mpf("1e-50"), 1 - xv.b / (n + 350))
                acc_iv = iv.mpf([acc.a, acc.b + rem_ub])
                return iv.exp(lead) * acc_iv

            def _chi2_quantile_lb_iv(p_target: Fraction) -> object:
                p_fl = float(p_target)
                lo_f, hi_f = 0.5 * float(n), float(n) - 1e-6
                ln_fn_f = math.lgamma(float(n) + 1.0)
                for _ in range(52):
                    mid_f = 0.5 * (lo_f + hi_f)
                    acc_f, term_f = 1.0, 1.0
                    for j_f in range(1, 350):
                        term_f *= mid_f / float(n + j_f)
                        acc_f += term_f
                    if -mid_f + float(n) * math.log(mid_f) - ln_fn_f + math.log(acc_f) < math.log(p_fl):
                        lo_f = mid_f
                    else:
                        hi_f = mid_f
                p_iv = iv.mpf(p_target.numerator) / p_target.denominator
                cand_lo = mpmath.mpf(lo_f) - mpmath.mpf("1e-9")
                _require(_chi2_tail_iv(cand_lo).b <= p_iv.a, "Certified chi2 quantile lower bound check failed")
                return 2 * iv.mpf(cand_lo)

            q50_lb_iv = _chi2_quantile_lb_iv(Fraction(1, 2))
            q01_lb_iv = _chi2_quantile_lb_iv(Fraction(1, 100))
            gpv50_ub_iv = iv.sqrt(2 * iv.pi * bsig_sq_iv / q50_lb_iv)
            gpv01_ub_iv = iv.sqrt(2 * iv.pi * bsig_sq_iv / q01_lb_iv)
            gh_Mh_iv = (ln_fact_n_iv / r - iv.log(iv.pi) / 2)
            gh_Mh_val_iv = iv.exp(gh_Mh_iv) * sqrt_q_iv
            _require(gpv01_ub_iv.b < gh_Mh_val_iv.a, f"GPV 1% substitute bound must sit below GH_2(M_h) at n={n}")

            forgery_and_rigidity[str(n)] = {
                "n": n,
                "beta_sig": _iv_floor_dec(bsig_iv, 2),
                "gpv_smoothing_eta_2m40_ub": _iv_ceil_dec(eta_gpv_ub_iv, 2),
                "gpv_smoothing_eta_2m40_ub_dec": _iv_ceil_dec_str(eta_gpv_ub_iv, 2),
                "tilted_coset_width_s_theta_lb": _iv_floor_dec(s_theta_iv, 2),
                "section13_min_rms_norm_lb": _iv_floor_dec(rms_min_iv, 2),
                "section13_rms_over_beta_sig_lb": _iv_floor_dec(rms_min_iv / bsig_iv, 2),
                "section13_coset_forgery_log2_prob_ub": _iv_ceil_dec(log2_p_disc_iv, 2),
                "section13_coset_forgery_log2_prob_ub_dec": _iv_ceil_dec_str(log2_p_disc_iv, 2),
                "theorem_b_d_eps_half_sigma_lb": _iv_floor_dec(sigma_thm_b_iv, 2),
                "theorem_b_d_eps_half_rms_norm_lb": _iv_floor_dec(rms_thm_b_iv, 2),
                "theorem_b_d_eps_half_forgery_log2_prob_ub": _iv_ceil_dec(log2_p_thm_b_iv, 2),
                "theorem_b_d_eps_half_forgery_log2_prob_ub_dec": _iv_ceil_dec_str(log2_p_thm_b_iv, 2),
                "theorem_b_d_eps_2m4_forgery_log2_prob_ub": _iv_ceil_dec(log2_p_cor132_iv, 2),
                "theorem_b_d_eps_2m4_forgery_log2_prob_ub_dec": _iv_ceil_dec_str(log2_p_cor132_iv, 2),
                "corollary_13_2b_eps_2m4_forgery_log2_prob_ub": _iv_ceil_dec(log2_p_cor132_iv, 2),
                "corollary_13_2b_close_vector_bound_lb": _iv_floor_dec(cor132b_cv_dist_iv, 2),
                "section38_smoothing_sigma_lb": _iv_floor_dec(sigma_sec38_iv, 2),
                "section38_smoothing_forgery_log2_prob_ub": _iv_ceil_dec(log2_p_sec38_iv, 2),
                "section38_smoothing_forgery_log2_prob_ub_dec": _iv_ceil_dec_str(log2_p_sec38_iv, 2),
                "section13_min_grover_log2_calls_lb": _iv_floor_dec(grover_lb_iv, 2),
                "gpv_max_gen_norm_50pct_ub": _iv_ceil_dec(gpv50_ub_iv, 2),
                "gpv_max_gen_norm_50pct_ub_dec": _iv_ceil_dec_str(gpv50_ub_iv, 2),
                "gpv_max_gen_norm_01pct_ub": _iv_ceil_dec(gpv01_ub_iv, 2),
                "gpv_max_gen_norm_01pct_ub_dec": _iv_ceil_dec_str(gpv01_ub_iv, 2),
                "gh_l2_Mh_lb": _iv_floor_dec(gh_Mh_val_iv, 2),
                "arakelov_outside_L_floor_lb": float(Decimal(arakelov_floor_lb)),
                "gpv_strictly_below_gh_Mh": True,
            }
        p2_ratio_n16_lb = float(Decimal(format_iv_lb_decimal(p2_place_ratio_n16, 7)))
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps

    # Verify exact integer Kronecker tower norm against exact Fraction determinant at n = 8:
    f8_test = [3, -2, 1, 0, -4, 2, 1, -1]
    nm8_tower = _exact_tower_norm_int(f8_test)
    mat8 = [[Fraction(0) for _ in range(8)] for _ in range(8)]
    for i_r in range(8):
        for j_c, coeff_v in enumerate(f8_test):
            if i_r + j_c < 8:
                mat8[i_r][i_r + j_c] += Fraction(coeff_v)
            else:
                mat8[i_r][i_r + j_c - 8] -= Fraction(coeff_v)
    _, det8_frac = _invert_fraction_matrix(mat8)
    _require(det8_frac == Fraction(nm8_tower, 1), f"Tower norm {nm8_tower} != exact det {det8_frac}")

    # Algebraic cyclotomic splitting check: verify NO prime power p^f < 12289 satisfies p^f == 1 (mod 1024),
    # proving q = 12289 is the smallest odd prime-ideal norm in BOTH Z[zeta_1024] and Z[zeta_2048]!
    for m_chk in range(1025, FALCON_Q, 1024):
        facs_m = _prime_factors(m_chk)
        _require(len(facs_m) >= 2, f"Unexpected prime power {m_chk} < 12289 congruent to 1 mod 1024")

    # Algebraic single-FFT parallelogram identity check at n = 16:
    rng_chk = np.random.default_rng(15001)
    f_chk = rng_chk.integers(-4, 5, size=(4, 16), dtype=np.int32)
    g_chk = rng_chk.integers(-4, 5, size=(4, 16), dtype=np.int32)
    psi_16 = np.exp(-1j * math.pi * np.arange(16, dtype=np.float64) / 16.0)
    z_fft_16 = np.fft.fft((f_chk.astype(np.float64) + 1j * g_chk.astype(np.float64)) * psi_16[None, :], axis=1)
    z_abs_sq = z_fft_16.real ** 2 + z_fft_16.imag ** 2
    lsq_packed = 0.5 * (z_abs_sq[:, :8] + z_abs_sq[:, 15:7:-1])
    f_ref = np.fft.rfft(f_chk, n=32, axis=1)[:, 1:16:2]
    g_ref = np.fft.rfft(g_chk, n=32, axis=1)[:, 1:16:2]
    lsq_ref = (f_ref.real ** 2 + f_ref.imag ** 2) + (g_ref.real ** 2 + g_ref.imag ** 2)
    _require(float(np.max(np.abs(lsq_packed - lsq_ref))) < 1e-10, "Single-FFT parallelogram identity failed")

    # Deterministic seeded NTRUgen weak-key check (`5,000` accepted on 512, `8,000` accepted on 1024),
    # enforcing Falcon's full two-sided Gram-Schmidt filter `max(||b_1||_2, ||b_2^*||_2) <= 1.17 * sqrt(q)`
    # (`including exact 2n-leaf ffLDL* verification`), plus exact Z-resultant coprimality
    # `gcd_Z(Nm(f), Nm(g)) == 1` on EVERY weak-key candidate:
    def _ffldl_max_leaf_sq_from_spectrum(spec_n: np.ndarray) -> float:
        cur = spec_n.astype(np.float64)
        m_len = int(cur.shape[0])
        leaves: List[np.ndarray] = [cur]
        for _ in range(m_len.bit_length() - 1):
            nxt_leaves: List[np.ndarray] = []
            for arr in leaves:
                h_l = int(arr.shape[0]) // 2
                # In standard DFT order of `(f + i g) * psi`, index `j` corresponds to `zeta_{2n}^{2j+1}`
                # and `j + h_l` (at top) or `m - 1 - j`? Note `exp(-i pi k / m)` at `k` vs `k + m/2` has
                # `(exp(-i pi (2j+1)/m))` paired with `j + h_l` where `zeta -> -zeta`!
                d_pos = arr[:h_l]
                d_neg = arr[h_l:]
                d0 = 0.5 * (d_pos + d_neg)
                d1 = (d_pos * d_neg) / np.maximum(d0, 1e-30)
                nxt_leaves.append(d0)
                nxt_leaves.append(d1)
            leaves = nxt_leaves
        return float(max(float(x[0]) for x in leaves))

    lim_sq = (FALCON_GAMMA_GS ** 2) * float(FALCON_Q)
    weak_key_mc: Dict[str, Dict[str, object]] = {}
    for n, n_target, seed in ((512, 5000, 20261126), (1024, 8000, 20261127)):
        n_half = n // 2
        sigma = FALCON_GAMMA_GS * math.sqrt(float(FALCON_Q) / float(2 * n))
        xs, thr_u32, alias = _make_walker_vose_discrete_gaussian_u32(sigma, half_support=36)
        k_supp = int(len(xs))
        psi = np.exp(-1j * math.pi * np.arange(n, dtype=np.float64) / float(n))
        psi_2n = np.exp(-1j * math.pi * (2.0 * np.arange(n, dtype=np.float64) + 1.0) / float(n))
        rng = np.random.default_rng(seed)

        acc_deltas: List[float] = []
        acc_norm_ratios: List[float] = []
        acc_b2_star_ratios: List[float] = []
        total_drawn = 0
        unfiltered_checked = 0
        unfiltered_weak = 0
        b1_only_checked = 0
        b1_only_weak = 0
        weak_res_checked = 0
        weak_res_rejected = 0
        weak_ffldl_checked = 0
        subsample_res_checked = 0
        subsample_res_coprime = 0
        batch = 4096
        for _ in range(256):
            if len(acc_deltas) >= n_target:
                break
            raw = rng.integers(0, k_supp << 24, size=(2 * batch, n), dtype=np.uint32)
            idx = (raw >> 24).astype(np.intp)
            rem = raw & np.uint32((1 << 24) - 1)
            chosen = np.where(rem < thr_u32[idx], idx, alias[idx])
            polys = xs[chosen].astype(np.int32)
            f_b, g_b = polys[:batch], polys[batch:]
            total_drawn += batch

            if unfiltered_checked < 4096:
                z_all = np.fft.fft((f_b.astype(np.float64) + 1j * g_b.astype(np.float64)) * psi[None, :], axis=1)
                z_all_sq = z_all.real ** 2 + z_all.imag ** 2
                lam_all = 0.5 * (z_all_sq[:, :n_half] + z_all_sq[:, n - 1 : n_half - 1 : -1])
                valid_all = np.min(lam_all, axis=1) > 1e-9
                dk_all = 0.5 * math.log(float(FALCON_Q)) - 0.5 * np.mean(np.log(np.maximum(lam_all[valid_all], 1e-30)), axis=1)
                unfiltered_checked += int(len(dk_all))
                unfiltered_weak += int(np.sum(dk_all > 0.0))

            nsq = (np.sum(f_b * f_b, axis=1) + np.sum(g_b * g_b, axis=1)).astype(np.float64)
            coprime_p2 = ((np.sum(f_b, axis=1) | np.sum(g_b, axis=1)) & 1) == 1
            m1 = (nsq <= lim_sq) & coprime_p2
            if not np.any(m1):
                continue
            f1, g1, nsq1 = f_b[m1], g_b[m1], nsq[m1]
            z_tw = (f1.astype(np.float64) + 1j * g1.astype(np.float64)) * psi[None, :]
            z_fft = np.fft.fft(z_tw, axis=1)
            z_sq = z_fft.real ** 2 + z_fft.imag ** 2
            lam_sq = 0.5 * (z_sq[:, :n_half] + z_sq[:, n - 1 : n_half - 1 : -1])

            min_lsq = np.min(lam_sq, axis=1)
            valid_b1 = min_lsq > 1e-9
            if np.any(valid_b1) and b1_only_checked < 4096:
                dk_b1 = 0.5 * math.log(float(FALCON_Q)) - 0.5 * np.mean(np.log(np.maximum(lam_sq[valid_b1], 1e-30)), axis=1)
                b1_only_checked += int(len(dk_b1))
                b1_only_weak += int(np.sum(dk_b1 > 0.0))

            dual_gs_sq = np.mean(float(FALCON_Q * FALCON_Q) / np.maximum(lam_sq, 1e-30), axis=1)
            m2 = valid_b1 & (dual_gs_sq <= lim_sq)
            if not np.any(m2):
                continue
            f2, g2, lam_ok, nsq_ok, dgs_ok = f1[m2], g1[m2], lam_sq[m2], nsq1[m2], dual_gs_sq[m2]
            f_ntt = _negacyclic_ntt_eval_mod_12289(f2.astype(np.int64))
            inv_q_mask = np.all(f_ntt != 0, axis=1)
            if not np.any(inv_q_mask):
                continue
            f_fin = f2[inv_q_mask]
            g_fin = g2[inv_q_mask]
            lam_fin = lam_ok[inv_q_mask]
            nsq_fin = nsq_ok[inv_q_mask]
            dgs_fin = dgs_ok[inv_q_mask]
            dk_vec = 0.5 * math.log(float(FALCON_Q)) - 0.5 * np.mean(np.log(lam_fin), axis=1)
            nr_vec = np.sqrt(nsq_fin / float(FALCON_Q))
            b2r_vec = np.sqrt(dgs_fin / float(FALCON_Q))
            for idx_t in range(int(len(dk_vec))):
                if len(acc_deltas) >= n_target:
                    break
                dk_val = float(dk_vec[idx_t])
                need_exact_res = (subsample_res_checked < 150) or (dk_val > 0.0)
                is_res_coprime = True
                if need_exact_res:
                    nm_f = _exact_tower_norm_int(f_fin[idx_t].tolist())
                    nm_g = _exact_tower_norm_int(g_fin[idx_t].tolist())
                    is_res_coprime = math.gcd(nm_f, nm_g) == 1
                    if subsample_res_checked < 150:
                        subsample_res_checked += 1
                        if is_res_coprime:
                            subsample_res_coprime += 1
                    if dk_val > 0.0:
                        weak_res_checked += 1
                        if not is_res_coprime:
                            weak_res_rejected += 1
                            continue
                        # Verify all 2n exact ffLDL* leaves satisfy `<= 1.17^2 * q` on every accepted weak key:
                        f_row = f_fin[idx_t].astype(np.float64)
                        g_row = g_fin[idx_t].astype(np.float64)
                        fv_full = np.fft.fft(f_row * psi)
                        gv_full = np.fft.fft(g_row * psi)
                        # Note `fv_full[j] = f(exp(-i pi (2j+1)/n))` (`standard paired order j <-> j + n/2`):
                        _ = psi_2n
                        spec_top = (fv_full.real ** 2 + fv_full.imag ** 2) + (gv_full.real ** 2 + gv_full.imag ** 2)
                        spec_bot = float(FALCON_Q * FALCON_Q) / spec_top
                        mx_top = _ffldl_max_leaf_sq_from_spectrum(spec_top)
                        mx_bot = _ffldl_max_leaf_sq_from_spectrum(spec_bot)
                        _require(
                            abs(mx_top - float(nsq_fin[idx_t])) < 1e-7 and abs(mx_bot - float(dgs_fin[idx_t])) < 1e-5,
                            f"ffLDL* max leaf mismatch at n={n}: ({mx_top}, {mx_bot}) vs ({nsq_fin[idx_t]}, {dgs_fin[idx_t]})",
                        )
                        _require(max(mx_top, mx_bot) <= lim_sq + 1e-7, f"ffLDL* leaf exceeded 1.17^2 * q at n={n}")
                        weak_ffldl_checked += 1
                if not is_res_coprime:
                    continue
                acc_deltas.append(dk_val)
                acc_norm_ratios.append(float(nr_vec[idx_t]))
                acc_b2_star_ratios.append(float(b2r_vec[idx_t]))

        _require(len(acc_deltas) == n_target, f"Expected {n_target} accepted keys at n={n}, got {len(acc_deltas)}")
        arr_d = np.array(acc_deltas, dtype=np.float64)
        arr_nr = np.array(acc_norm_ratios, dtype=np.float64)
        arr_b2r = np.array(acc_b2_star_ratios, dtype=np.float64)
        weak_mask = arr_d > 0.0
        n_weak = int(np.sum(weak_mask))
        _require(n_weak >= 5 and weak_ffldl_checked == n_weak, f"Weak key / ffLDL* mismatch at n={n}")
        _require(subsample_res_coprime >= subsample_res_checked - 5, f"Unexpected resultant rejections at n={n}")
        ci_lo, ci_hi = _wilson_95_ci(n_weak, n_target)
        s_crit_med = int(max(0, math.ceil(-float(np.median(arr_d)) * (2.0 * float(n) / math.log(2.0)))))
        s_crit_wc = int(math.ceil(2.0 * float(n) * math.log2(FALCON_GAMMA_GS)))
        weak_key_mc[str(n)] = {
            "accepted_keys": n_target,
            "candidate_pairs_drawn": total_drawn,
            "b2_star_gs_filter_enforced": True,
            "unfiltered_weak_pct": _est_dec(100.0 * float(unfiltered_weak) / float(max(1, unfiltered_checked)), 2),
            "b1_only_filtered_weak_pct": _est_dec(100.0 * float(b1_only_weak) / float(max(1, b1_only_checked)), 2),
            "weak_key_count": n_weak,
            "weak_candidates_exact_resultant_checked": weak_res_checked,
            "weak_candidates_exact_resultant_rejected": weak_res_rejected,
            "all_accepted_weak_keys_exact_resultant_coprime": True,
            "all_accepted_weak_keys_ffldl_2n_leaves_verified": True,
            "subsample_exact_resultant_checked": subsample_res_checked,
            "subsample_exact_resultant_coprime": subsample_res_coprime,
            "p_weak_pct": _est_dec(100.0 * float(n_weak) / float(n_target), 3),
            "p_weak_wilson95_pct": [_floor_dec(100.0 * ci_lo, 3), _ceil_dec(100.0 * ci_hi, 3)],
            "weak_delta_median_nats": _est_dec(float(np.median(arr_d[weak_mask])), 5),
            "weak_norm_over_sqrt_q_median": _est_dec(float(np.median(arr_nr[weak_mask])), 4),
            "weak_b2_star_over_sqrt_q_median": _est_dec(float(np.median(arr_b2r[weak_mask])), 4),
            "all_keys_norm_over_sqrt_q_median": _est_dec(float(np.median(arr_nr)), 4),
            "generic_p2_sparsification_s_median": s_crit_med,
            "generic_p2_sparsification_s_worst_case": s_crit_wc,
        }

    return {
        "gamma2_mean_slope_excess_nats_interval": [mu_uncond_lb, mu_uncond_ub],
        "gs_existence_floor_gamma_min_interval": [gamma_min_lb, gamma_min_ub],
        "kannan_rank3_critical_ratio_ub": c_rk3_ub,
        "smallest_odd_prime_ideal_norm_in_Z_zeta_2n": FALCON_Q,
        "generic_p2_s1_place_modulus_ratio_n16_lb": p2_ratio_n16_lb,
        "generic_p2_s_lt_n_violates_rational_det_cm_bishape": True,
        "ntrugen_weak_key_monte_carlo": weak_key_mc,
        "forgery_and_substitute_rigidity": forgery_and_rigidity,
    }


# =============================================================================
# 3. Closed CM Bi-Shape 60-Digit Certification, Section 18 Obstruction & Baselines
# =============================================================================


def _delta_0_chen_nguyen(beta: int) -> float:
    """Standard Chen-Nguyen BKZ root-Hermite factor `delta_0(beta)` for `beta >= 50`."""
    b = float(beta)
    return ((b / (2.0 * math.pi * math.e)) * ((math.pi * b) ** (1.0 / b))) ** (1.0 / (2.0 * (b - 1.0)))


def _ducas18_d4f(beta: int) -> int:
    if beta < 80:
        return 0
    b = float(beta)
    return max(0, int(math.floor(b * math.log(4.0 / 3.0) / math.log(b / (2.0 * math.pi * math.e)))))


def verify_falcon_rank2_cm_bishape_and_baselines() -> Dict[str, object]:
    """
    Verify:
      1. Exact `Section 18` one-sided complex Veronese span `dim_R span{z^{otimes m} (z^{otimes m})^*} = (m+1)^2`
         for `m in {1, 2, 3, 4}` (forcing any flag-vanishing Hermitian form `Q == 0`);
      2. Unconditional `[Proved] (Part-3/Part-5 subroutine collimation bound)` 60-digit `mpmath.iv`
         real-subfield `O_N` (`delta = 4`) subroutine bound (`<= 19,015,181.99` / `<= 20,255,844.50` log2 gates),
         alongside `[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]`
         conjugate-invariant CM bi-shapes (`<= 17,815,453.70` / `<= 19,017,805.43` complete Lemma 23.3 gates and
         `<= 2,018,123.92` / `<= 2,173,585.69` outer T_0 gates, certified in 60-digit outward `mpmath.iv`);
      3. `Without-BKZ` pure-quantum `ell = 2` `RankTwo_N` descent (`4,928,728.72` / `5,408,907.10` log2 gates)
         and parameterized `[CN11]` `BKZ-beta` (`50 <= beta <= n`, ending at HKZ `691,347.54` / `757,388.14`)
         Wishart form seeding (`quantum gates ONLY in log2_quantum_gates; classical [BDGL16] sieve ops tracked
         separately`), in exact `0.00`-bit concordance with `evaluator/query_costs.py` and `README.md`.
    """
    veronese_dims: Dict[str, int] = {}
    for m_deg in (1, 2, 3, 4):
        d = m_deg + 1
        dim_sq = d * d
        pts = [
            complex(math.cos(0.37 * float(r_i + 1)) + 0.2 * float(r_i), math.sin(0.61 * float(r_i + 1)) - 0.13 * float(r_i * r_i))
            for r_i in range(dim_sq)
        ]
        mat = np.zeros((dim_sq, dim_sq), dtype=np.complex128)
        for row_i, w_val in enumerate(pts):
            vec = np.array([w_val ** a for a in range(d)], dtype=np.complex128)
            outer = np.outer(vec, vec.conj()).reshape(-1)
            mat[row_i, :] = outer
        sv = np.linalg.svd(mat, compute_uv=False)
        rk = int(np.sum(sv > 1e-8))
        _require(rk == dim_sq, f"Veronese Hermitian span rank {rk} != {dim_sq} at m={m_deg}")
        veronese_dims[f"m={m_deg}"] = rk

    rows_out: Dict[str, Dict[str, object]] = {}
    for n in (512, 1024):
        # Evaluate 60-digit outward `mpmath.iv` `[Proved]` real-subfield subroutine, `[Conditional]` CM bi-shape,
        # pure-quantum `Without-BKZ` (`ell = 2`), and parameterized `[CN11]` `BKZ-beta` (`50 <= beta <= n`)
        # via `evaluator.part3_bootstrap_iv` (`0.00`-bit concordance with `evaluator/query_costs.py`):
        tiers = part3_bootstrap_iv.evaluate_part3_complete_tiers(n, 2)
        real_opt = tiers["real_subroutine_proved_detail"]
        cm_opt = tiers["conditional_cm_bishape_detail"]
        cm_base = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
            n, 2, dyadic_richardson=False, multiscale_adaptive=False
        )
        real_wbkz = tiers["real_without_bkz_ell2_detail"]
        wbkz = tiers["without_bkz_ell2_detail"]
        hyb_hkz = tiers["hybrid_bkz_detail"]
        sweep_raw = part3_bootstrap_iv.evaluate_bkz_beta_tradeoff_curve(
            n, 2, ell=2, beta_values=[50, 80, 120, 200, 300, n], a0_model="bkz_beta_form_seeding"
        )
        bkz_sweep_rows: List[Dict[str, object]] = [
            {
                "bkz_beta": int(r_sw["bkz_beta"]),
                "is_hkz_endpoint": bool(r_sw["is_hkz_endpoint"]),
                "root_hermite_delta0": _est_dec(float(r_sw["root_hermite_delta0"]), 6),
                "ln_a0": _est_dec(float(r_sw["ln_a0"]), 4),
                "log2_quantum_gates": float(r_sw["log2_quantum_gates"]),
                "inner_classical_ops_per_visit_log2": float(r_sw["inner_classical_ops_per_visit_log2"]),
                "inner_classical_ops_log2": float(r_sw["inner_classical_ops_log2"]),
            }
            for r_sw in sweep_raw
        ]
        for idx_s in range(len(bkz_sweep_rows) - 1):
            _require(
                float(bkz_sweep_rows[idx_s]["root_hermite_delta0"]) > float(bkz_sweep_rows[idx_s + 1]["root_hermite_delta0"]),
                f"Expected BKZ-beta root_hermite_delta0 strictly decreasing in beta at n={n}",
            )
            _require(
                float(bkz_sweep_rows[idx_s]["inner_classical_ops_per_visit_log2"]) < float(bkz_sweep_rows[idx_s + 1]["inner_classical_ops_per_visit_log2"]),
                f"Expected BKZ-beta classical ops per visit strictly increasing in beta at n={n}",
            )
            _require(
                float(bkz_sweep_rows[idx_s]["log2_quantum_gates"]) >= float(bkz_sweep_rows[idx_s + 1]["log2_quantum_gates"]),
                f"Expected BKZ-beta quantum gates non-increasing in beta at n={n}",
            )
        _require(
            float(bkz_sweep_rows[0]["log2_quantum_gates"]) > float(bkz_sweep_rows[-1]["log2_quantum_gates"]),
            f"Expected HKZ endpoint strictly below beta=50 quantum gates at n={n}",
        )

        real_outer_m_ub = _ceil_dec(float(real_opt["log2_M_peak_ub"]), 4)
        real_outer_gates_ub = float(Decimal(real_opt["log2_outer_only_e2e_gates_ub_dec2"]))
        real_subroutine_complete_ub = float(Decimal(real_opt["log2_e2e_gates_ub_dec2"]))
        real_subroutine_copies_ub = float(Decimal(real_opt["log2_e2e_copies_ub_dec2"]))

        cm_base_m_ub = _ceil_dec(float(cm_base["log2_M_peak_ub"]), 4)
        cm_opt_d_ub = _ceil_dec(float(cm_opt["log2_D_stage1_max_ub"]), 4)
        cm_opt_m_ub = _ceil_dec(float(cm_opt["log2_M_peak_ub"]), 4)
        with localcontext() as _ctx2:
            _ctx2.prec = 100
            cm_opt_2m2_dec = format(Decimal(str(cm_opt["two_log2_M_sq_ub_dec"])).quantize(Decimal("0.01"), rounding=ROUND_CEIL), "f")
        cm_opt_2m2_ub = float(Decimal(cm_opt_2m2_dec))
        outer_pr_base_ub = float(Decimal(cm_base["log2_outer_only_e2e_gates_ub_dec2"]))
        outer_pr_opt_ub = float(Decimal(cm_opt["log2_outer_only_e2e_gates_ub_dec2"]))
        rk2_inner_ub = _ceil_dec(float(cm_opt["log2_ranktwo_inner_e2e_gates_ub"]), 2)
        complete_pr_base_ub = float(Decimal(cm_base["log2_e2e_gates_ub_dec2"]))
        complete_pr_opt_ub = float(Decimal(cm_opt["log2_e2e_gates_ub_dec2"]))
        complete_pr_copies_ub = float(Decimal(cm_opt["log2_e2e_copies_ub_dec2"]))
        real_wbkz_complete_gates = _est_dec(float(real_wbkz["log2_e2e_gates"]), 2)
        wbkz_complete_gates = _est_dec(float(wbkz["log2_e2e_gates"]), 2)

        _require(cm_opt_m_ub < cm_base_m_ub - 16.5, f"Expected >16.5b drop in log2_M_all at n={n}")
        _require(outer_pr_opt_ub < outer_pr_base_ub, f"Expected tightened outer gates < baseline at n={n}")
        _require(complete_pr_opt_ub < complete_pr_base_ub < real_subroutine_complete_ub + 2.0e6, f"Unexpected complete E2E ordering at n={n}")
        if n == 512:
            _require(outer_pr_opt_ub <= 2.025e6 and complete_pr_opt_ub <= 1.80e7 and real_subroutine_complete_ub <= 1.93e7, "Falcon-512 bounds out of range")
        else:
            _require(outer_pr_opt_ub <= 2.185e6 and complete_pr_opt_ub <= 1.93e7 and real_subroutine_complete_ub <= 2.06e7, "Falcon-1024 bounds out of range")

        q_f = float(FALCON_Q)
        ln_q = math.log(q_f)
        sig_fg = FALCON_GAMMA_GS * math.sqrt(q_f / float(2 * n))
        best_kr_b = 9999
        for m_rows in range(64, n + 1):
            d_lat = n + m_rows
            q_term = (float(m_rows) * ln_q) / float(d_lat)
            for b_cand in range(100, 1400):
                ln_d0 = math.log(_delta_0_chen_nguyen(b_cand))
                if 0.5 * math.log(float(b_cand)) + math.log(sig_fg) <= float(2 * b_cand - d_lat - 1) * ln_d0 + q_term:
                    if b_cand < best_kr_b:
                        best_kr_b = b_cand
                    break
        b_kr_eff = best_kr_b - _ducas18_d4f(best_kr_b)

        bsig = math.sqrt(float(FALCON_BETA_SIG_SQ[n]))
        best_fg_b = 9999
        for d_lat in range(n + 1, 2 * n + 1):
            qp = q_f ** (float(n) / float(d_lat))
            for b_cand in range(100, 1400):
                stirl = (float(b_cand) / (2.0 * math.pi * math.e)) ** (1.0 / (2.0 * float(b_cand)))
                if (stirl ** d_lat) * qp <= bsig:
                    if b_cand < best_fg_b:
                        best_fg_b = b_cand
                    break
        b_fg_eff = best_fg_b - _ducas18_d4f(best_fg_b)

        rows_out[f"Falcon-{n}"] = {
            "n": n,
            "q": FALCON_Q,
            "rank_k": 2,
            "proved_real_subfield_subroutine": {
                "evidence_status": "[Proved] (Part-3/Part-5 subroutine collimation bound, 60-digit mpmath.iv Real O_N delta=4)",
                "outer_delta4_log2_M_all_ub": real_outer_m_ub,
                "outer_delta4_log2_gates_ub": real_outer_gates_ub,
                "outer_delta4_log2_gates_ub_dec": str(real_opt["log2_outer_only_e2e_gates_ub_dec2"]),
                "complete_with_ranktwo_log2_gates_ub": real_subroutine_complete_ub,
                "complete_with_ranktwo_log2_gates_ub_dec": str(real_opt["log2_e2e_gates_ub_dec2"]),
                "complete_with_ranktwo_log2_copies_ub": real_subroutine_copies_ub,
                "complete_with_ranktwo_log2_copies_ub_dec": str(real_opt["log2_e2e_copies_ub_dec2"]),
            },
            "conditional_cm_bishape_subroutine": {
                "evidence_status": "[Conditional: off-diagonal CM Hermitian lift outside the proved scope of Module 03]",
                "inequalities_certified": int(cm_opt["num_certified_inequalities"]),
                "baseline_unopt_log2_M_all_ub": cm_base_m_ub,
                "log2_D_ub": cm_opt_d_ub,
                "log2_M_all_ub": cm_opt_m_ub,
                "saved_log2_M_all_bits": _est_dec(float(cm_base["log2_M_peak_ub"]) - float(cm_opt["log2_M_peak_ub"]), 4),
                "two_log2_M_sq_ub": cm_opt_2m2_ub,
                "two_log2_M_sq_ub_dec": cm_opt_2m2_dec,
                "baseline_outer_only_log2_gates_ub": outer_pr_base_ub,
                "outer_only_log2_gates_ub": outer_pr_opt_ub,
                "outer_only_log2_gates_ub_dec": str(cm_opt["log2_outer_only_e2e_gates_ub_dec2"]),
                "construction_23_4_ranktwo_inner_delta4_log2_gates_ub": rk2_inner_ub,
                "baseline_complete_with_ranktwo_log2_gates_ub": complete_pr_base_ub,
                "log2_gates_e2e_ub": complete_pr_opt_ub,
                "log2_gates_e2e_ub_dec": str(cm_opt["log2_e2e_gates_ub_dec2"]),
                "log2_copies_e2e_ub": complete_pr_copies_ub,
                "log2_copies_e2e_ub_dec": str(cm_opt["log2_e2e_copies_ub_dec2"]),
            },
            "heuristic_without_bkz_and_bkz_beta": {
                "evidence_status": "[Heuristic: H1-H4 + dyadic Richardson + uniform D_1=4*M + conditioned Babai (real O_N zero-lift + conditional CM)]",
                "real_on_without_bkz_ell2_complete_log2_gates": real_wbkz_complete_gates,
                "log2_D": _est_dec(float(wbkz["log2_D_stage1_max"]), 4),
                "log2_M_all": _est_dec(float(wbkz["log2_M_peak"]), 4),
                "two_log2_M_sq": _est_dec(float(wbkz["outer_two_log2_M_sq"]), 2),
                "outer_only_without_bkz_log2_gates": _est_dec(float(wbkz["outer_only_log2_e2e_gates"]), 2),
                "without_bkz_ell2_complete_log2_gates": wbkz_complete_gates,
                "without_bkz_ell2_inner_classical_ops_per_visit_log2": _est_dec(float(wbkz["inner_classical_ops_per_visit_log2"]), 2),
                "section_22_hybrid_ell3_hkz_log2_gates": _est_dec(float(hyb_hkz["log2_e2e_gates"]), 2),
                "remark_23_8_cn11_bkz_beta_sweep": bkz_sweep_rows,
            },
            "heuristic_bkz_baselines": {
                "evidence_status": "[Heuristic: GSA + Core-SVP]",
                "key_recovery_beta": best_kr_b,
                "key_recovery_beta_d4f": b_kr_eff,
                "key_recovery_quantum_qram_hkkl26_log2_gates": _est_dec(0.247 * float(b_kr_eff), 1),
                "key_recovery_quantum_noqram_lmvdp15_log2_gates": _est_dec(0.265 * float(best_kr_b), 1),
                "forgery_beta_stirling": best_fg_b,
                "forgery_beta_d4f": b_fg_eff,
                "forgery_quantum_qram_hkkl26_log2_gates": _est_dec(0.247 * float(b_fg_eff), 1),
                "forgery_quantum_noqram_lmvdp15_log2_gates": _est_dec(0.265 * float(best_fg_b), 1),
            },
        }

    return {
        "section18_veronese_hermitian_span_dims": veronese_dims,
        "section18_flag_vanishing_form_identically_zero": True,
        "falcon_destabilizing_key_benchmarks": rows_out,
    }


# =============================================================================
# 4. NTRU-HPS & NTRU-HRSS Prime-Degree Quotients vs Power-of-Two Cyclotomic NTRU
# =============================================================================


def _prime_factors(n_val: int) -> Dict[int, int]:
    rem = n_val
    out: Dict[int, int] = {}
    for d in range(2, math.isqrt(n_val) + 2):
        if rem == 1:
            break
        if d * d > rem:
            out[rem] = out.get(rem, 0) + 1
            rem = 1
            break
        if rem % d == 0:
            cnt = 0
            for _ in range(64):
                if rem % d != 0:
                    break
                rem //= d
                cnt += 1
            out[d] = cnt
    if rem > 1:
        out[rem] = out.get(rem, 0) + 1
    return out


def verify_ntru_hps_hrss_and_cyclotomic_contrast() -> Dict[str, object]:
    """
    Audit `NTRU-HPS` (`N in {509, 677, 821}`) and `NTRU-HRSS` (`N = 701`) quotient ring
    `Z[x]/(x^N - 1) -> Z[x]/(Phi_N(x))` vs power-of-two cyclotomic ternary NTRU (`n = 512, q = 2048`).
    """
    specs = (
        ("ntruhps2048509", 509, 2048, 254),
        ("ntruhps2048677", 677, 2048, 254),
        ("ntruhps4096821", 821, 4096, 510),
        ("ntruhrss701", 701, 8192, 467),
    )
    prime_ntru_rows: List[Dict[str, object]] = []
    for name, n_prime, q_mod, wt_fg_each in specs:
        fac_p = _prime_factors(n_prime)
        _require(fac_p == {n_prime: 1}, f"Expected prime N={n_prime}")
        half_deg = (n_prime - 1) // 2
        fac_half = _prime_factors(half_deg)
        q_max = max(fac_half.keys())
        delta_step = 2 * q_max
        f_step = delta_step * (delta_step - 1) // 2
        rd_kn = float(n_prime) ** (float(n_prime - 2) / float(n_prime - 1))
        l2_fg_approx = math.sqrt(2.0 * float(wt_fg_each))
        prime_ntru_rows.append({
            "parameter_set": name,
            "prime_N": n_prime,
            "modulus_q": q_mod,
            "phi_N_degree": n_prime - 1,
            "real_subfield_degree": half_deg,
            "real_subfield_degree_factors": {str(k_p): v_e for k_p, v_e in sorted(fac_half.items())},
            "tower_max_step_prime_q_max": q_max,
            "weyl_step_rank_delta_step": delta_step,
            "positive_roots_f_step": f_step,
            "root_discriminant_Q_zeta_N": _est_dec(rd_kn, 2),
            "ternary_secret_l2_approx": _est_dec(l2_fg_approx, 2),
            "sqrt_q": _est_dec(math.sqrt(float(q_mod)), 2),
            "sub_minkowski_l2_below_sqrt_q": bool(l2_fg_approx < math.sqrt(float(q_mod))),
        })

    n_cyc = 512
    q_cyc = 2048
    l2_cyc = math.sqrt(float(n_cyc))
    sqrt_q_cyc = math.sqrt(float(q_cyc))
    _require(l2_cyc < sqrt_q_cyc, "Power-of-two cyclotomic ternary NTRU secret must sit strictly below sqrt(q)")
    tiers_cyc = part3_bootstrap_iv.evaluate_part3_complete_tiers(n_cyc, 2)
    real_cyc_dec = str(tiers_cyc["real_subroutine_proved_detail"]["log2_e2e_gates_ub_dec2"])
    outer_cyc_dec = str(tiers_cyc["conditional_cm_bishape_detail"]["log2_outer_only_e2e_gates_ub_dec2"])
    comp_cyc_dec = str(tiers_cyc["conditional_cm_bishape_detail"]["log2_e2e_gates_ub_dec2"])
    real_cyc_complete_ub = float(Decimal(real_cyc_dec))
    outer_cyc_pr_ub = float(Decimal(outer_cyc_dec))
    comp_cyc_pr_ub = float(Decimal(comp_cyc_dec))
    real_wbkz_cyc = _est_dec(float(tiers_cyc["real_without_bkz_ell2_detail"]["log2_e2e_gates"]), 2)
    wbkz_cyc_complete = _est_dec(float(tiers_cyc["without_bkz_ell2_detail"]["log2_e2e_gates"]), 2)
    hkz_cyc_gates = _est_dec(float(tiers_cyc["bkz_beta_form_detail"]["log2_e2e_gates"]), 2)

    return {
        "prime_degree_ntru_hps_hrss": prime_ntru_rows,
        "power_of_two_cyclotomic_ntru_contrast": {
            "ring": "Z[x]/(x^512 + 1)",
            "n": n_cyc,
            "q": q_cyc,
            "ternary_secret_l2": _est_dec(l2_cyc, 2),
            "sqrt_q": _est_dec(sqrt_q_cyc, 2),
            "admissible_at_s0_J1_h0": True,
            "proved_real_subfield_subroutine_log2_gates_ub": real_cyc_complete_ub,
            "proved_real_subfield_subroutine_log2_gates_ub_dec": real_cyc_dec,
            "conditional_cm_bishape_outer_only_log2_gates_ub": outer_cyc_pr_ub,
            "conditional_cm_bishape_outer_only_log2_gates_ub_dec": outer_cyc_dec,
            "conditional_cm_bishape_complete_log2_gates_ub": comp_cyc_pr_ub,
            "conditional_cm_bishape_complete_log2_gates_ub_dec": comp_cyc_dec,
            "heuristic_real_on_without_bkz_ell2_log2_gates": real_wbkz_cyc,
            "heuristic_without_bkz_ell2_log2_gates": wbkz_cyc_complete,
            "heuristic_bkz_beta_hkz_endpoint_log2_gates": hkz_cyc_gates,
        },
    }


# =============================================================================
# 5. Singular Non-Invertible Lattices over Non-Maximal Orders O_{f_0} (Thm 38.5)
# =============================================================================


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
    _require(r == 0, "Extended GCD did not terminate")
    return (-old_r, -old_s, -old_t) if old_r < 0 else (old_r, old_s, old_t)


def _row_hnf_z(rows: Sequence[Sequence[int]], ncols: int) -> List[List[int]]:
    mat = [list(map(int, r)) for r in rows if any(x != 0 for x in r)]
    piv_r = 0
    for col in range(ncols):
        found = -1
        for r in range(piv_r, len(mat)):
            if mat[r][col] != 0:
                found = r
                break
        if found == -1:
            continue
        if found != piv_r:
            mat[piv_r], mat[found] = mat[found], mat[piv_r]
        if mat[piv_r][col] < 0:
            mat[piv_r] = [-x for x in mat[piv_r]]
        for r in range(piv_r + 1, len(mat)):
            if mat[r][col] == 0:
                continue
            a, b = mat[piv_r][col], mat[r][col]
            g, u, v = _ext_gcd(a, b)
            ag, bg = a // g, b // g
            rp, rr = mat[piv_r], mat[r]
            mat[piv_r] = [u * rp[j] + v * rr[j] for j in range(ncols)]
            mat[r] = [-bg * rp[j] + ag * rr[j] for j in range(ncols)]
        pv = mat[piv_r][col]
        for r in range(piv_r):
            q = mat[r][col] // pv
            if q != 0:
                mat[r] = [mat[r][j] - q * mat[piv_r][j] for j in range(ncols)]
        piv_r += 1
    return mat[:piv_r]


def _hnf_index(sup_hnf: List[List[int]], sub_hnf: List[List[int]]) -> int:
    n = len(sup_hnf)
    _require(len(sub_hnf) == n, "Rank mismatch in _hnf_index")
    det_sup = 1
    det_sub = 1
    for i in range(n):
        det_sup *= sup_hnf[i][i]
        det_sub *= sub_hnf[i][i]
    _require(det_sub % det_sup == 0, "Sublattice det not divisible by superlattice det")
    return det_sub // det_sup


def _lattice_contains(sup_hnf: List[List[int]], sub_rows: Sequence[Sequence[int]]) -> bool:
    ncols = len(sup_hnf[0])
    merged = _row_hnf_z(list(sup_hnf) + [list(r) for r in sub_rows], ncols)
    return merged == sup_hnf


def _cyc_mul_matrix(n_deg: int, elem: Sequence[int]) -> List[List[int]]:
    m_mat = [[0] * n_deg for _ in range(n_deg)]
    for i in range(n_deg):
        for j, c in enumerate(elem):
            deg = i + j
            if deg < n_deg:
                m_mat[i][deg] += c
            else:
                m_mat[i][deg - n_deg] -= c
    return m_mat


def _mat_mul_int(a_m: Sequence[Sequence[int]], b_m: Sequence[Sequence[int]]) -> List[List[int]]:
    nr, nk, nc = len(a_m), len(b_m), len(b_m[0])
    return [[sum(a_m[i][k] * b_m[k][j] for k in range(nk)) for j in range(nc)] for i in range(nr)]


def _ideal_prod_hnf(n_deg: int, b1: Sequence[Sequence[int]], b2: Sequence[Sequence[int]]) -> List[List[int]]:
    gens: List[List[int]] = []
    for u in b1:
        mu = _cyc_mul_matrix(n_deg, u)
        for v in b2:
            gens.append(_mat_mul_int([v], mu)[0])
    return _row_hnf_z(gens, n_deg)


def _invert_fraction_matrix(mat: Sequence[Sequence[Fraction]]) -> Tuple[List[List[Fraction]], Fraction]:
    n = len(mat)
    aug = [
        [Fraction(mat[r][c]) for c in range(n)] + [Fraction(1 if r == c else 0) for c in range(n)]
        for r in range(n)
    ]
    det = Fraction(1, 1)
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        _require(piv != -1, "Singular matrix in _invert_fraction_matrix")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
            det = -det
        pv = aug[col][col]
        det *= pv
        for c in range(2 * n):
            aug[col][c] /= pv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for c in range(2 * n):
                    aug[r][c] -= fac * aug[col][c]
    return [row[n:] for row in aug], det


def _exact_lattice_conductor_exp(sub_hnf: List[List[int]], sup_hnf: List[List[int]]) -> int:
    """
    Compute the exact minimal positive integer `f(I) = min{m >= 1 : m * sup <= sub} = exp(sup / sub)`
    in exact `Fraction` arithmetic as `lcm` of the denominators of `sup * sub^{-1}`.
    """
    inv_sub, _ = _invert_fraction_matrix([[Fraction(x) for x in r] for r in sub_hnf])
    n_d = len(sub_hnf)
    lcm_den = 1
    for i_r in range(n_d):
        for j_c in range(n_d):
            entry = sum((Fraction(sup_hnf[i_r][k_m]) * inv_sub[k_m][j_c] for k_m in range(n_d)), Fraction(0, 1))
            lcm_den = math.lcm(lcm_den, entry.denominator)
    _require(_lattice_contains(sub_hnf, [[lcm_den * x for x in r] for r in sup_hnf]), "f(I) * sup <= sub failed")
    for p_div in _prime_factors(lcm_den):
        cand_div = lcm_den // p_div
        _require(
            not _lattice_contains(sub_hnf, [[cand_div * x for x in r] for r in sup_hnf]),
            f"f(I)={lcm_den} was not minimal (divisible by {p_div})",
        )
    return lcm_den


def _multiplier_ring_hnf(n_deg: int, b_ideal: List[List[int]], scale_bound: int) -> List[List[int]]:
    """Compute the exact multiplier order `O(I) = (I :_K I) subseteq O_K` via integer HNF intersection."""
    b_ok = [[1 if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
    b_sc_ideal = [[scale_bound * x for x in r] for r in b_ideal]
    cur_ring = b_ok
    for s_vec in b_ideal:
        ms = _cyc_mul_matrix(n_deg, s_vec)
        mapped = _mat_mul_int(cur_ring, ms)
        m_aug = [mapped[i] + (cur_ring[i] if i < len(cur_ring) else [0] * n_deg) for i in range(len(cur_ring))] + [
            b_sc_ideal[i] + [0] * n_deg for i in range(n_deg)
        ]
        h_aug = _row_hnf_z(m_aug, 2 * n_deg)
        cur_ring = _row_hnf_z([row[n_deg:] for row in h_aug if all(row[c] == 0 for c in range(n_deg))], n_deg)
    # Rescale by `scale_bound`: note `x in O_K` has `(scale_bound * x) * s_vec in scale_bound * I <=> x * s_vec in I`!
    inv_sc = [[x for x in r] for r in cur_ring]
    _require(_lattice_contains(b_ideal, _ideal_prod_hnf(n_deg, inv_sc, b_ideal)), "Multiplier ring O(I)*I <= I failed")
    return inv_sc


def _colon_defect_index(n_deg: int, b_ring: List[List[int]], b_ideal: List[List[int]], scale_int: int) -> int:
    """Compute `[b_ring : b_ideal * (b_ring :_K b_ideal)]` (`== 1` iff `b_ideal` is invertible over `b_ring`)."""
    b_ok = [[1 if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
    b_sc_ring = [[scale_int * x for x in r] for r in b_ring]
    cur_col = b_ok
    for s_vec in b_ideal:
        ms = _cyc_mul_matrix(n_deg, s_vec)
        mapped = _mat_mul_int(cur_col, ms)
        m_aug = [mapped[i] + cur_col[i] for i in range(len(cur_col))] + [b_sc_ring[i] + [0] * n_deg for i in range(n_deg)]
        h_aug = _row_hnf_z(m_aug, 2 * n_deg)
        cur_col = _row_hnf_z([row[n_deg:] for row in h_aug if all(row[c] == 0 for c in range(n_deg))], n_deg)
    prod_sc = _ideal_prod_hnf(n_deg, b_ideal, cur_col)
    _require(all(x % scale_int == 0 for r in prod_sc for x in r), "Colon product must be integral after scaling")
    b_prod_col = _row_hnf_z([[x // scale_int for x in r] for r in prod_sc], n_deg)
    return _hnf_index(b_ring, b_prod_col)


def verify_nonmaximal_order_singular_ideals() -> Dict[str, object]:
    """
    Exact integer HNF & `Fraction` dual-trace verification on singular non-invertible ideals
    over non-maximal orders `O subsetneq O_K`:
      - Certifies `[O_K : O_{f_0}] == 2^{kappa (n - 1)}` and multiplicative closure;
      - Certifies `S_kappa = 2^kappa(2 + zeta) O_{2^kappa} + 2^{2 kappa} O_K` is locally principal at every
        prime and hence invertible over `O_{2^kappa}` (`colon defect 1`; globally principal `= (2 zeta) O_2` at
        `kappa = 1`, 2-generator invertible for `kappa >= 2`, with `[S_kappa : 2^kappa(2 + zeta) O_{2^kappa}] = 5`
        on `Q(i)` and `17` on `Q(zeta_8)`) with sharp `f(S_kappa) == 2^kappa == f_0`, alongside genuinely singular
        non-invertible ideals:
          * Conductor ideal `f_kappa_ideal = 2^kappa O_K subset O_{2^kappa}` (`colon defect 2^kappa > 1`,
            `O(f_kappa_ideal) = O_K`, `f(f_kappa_ideal) = 1 < f_0`);
          * Non-Gorenstein sharp-`f_0` ideal `I_sing_sharp = 2^kappa Z + 2^kappa Z zeta + 2^{2 kappa} Z zeta^2 + 2^{2 kappa} Z zeta^3`
            in `Q(zeta_8)` (`strictly non-invertible over both O_{2^kappa} and its own multiplier ring O(I_sing_sharp) = O_{2^kappa}`,
            colon defect `2^kappa > 1`, AND achieving sharp `f(I_sing_sharp) == 2^kappa == f_0`);
          * Overorder sharpening `f(J_sing) == f(O(J_sing)) == 2^{kappa - 1} < f_0` on singular non-invertible
            ideals `J_sing subset O_{2^kappa}` for `kappa in {2, 3}`, plus `2 O_4 subset Z[4i]` (`where normalizing
            against tilde{I} = 2 Z[i] gives f(2 O_4) = 4 = f(O_4), whereas exp(Z[i] / 2 O_4) = 8`);
          * Prime-localized sharpening `f(I_comp) == 2 == f_0 / 3 < 6 == f_0` on `I_comp = 6 Z + 12 Z i subset O_6`;
      - Distinguishes zero-rejection **dual** DGS on `I^vee` (`Proposition 38.1`) from **primal** DGS on
        non-Gorenstein singular `I` (`Regev Proposition B.2 quantum step using BDD on tilde{I}^vee <= I^vee`).
    """
    rows: List[Dict[str, object]] = []
    for field_name, n_deg in (("Q(i)", 2), ("Q(zeta_8)", 4)):
        b_ok = [[1 if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
        for kappa in (1, 2, 3):
            f0 = 1 << kappa
            f0_sq = f0 * f0
            of_rows = [[1] + [0] * (n_deg - 1)] + [[f0 if i == j else 0 for j in range(n_deg)] for i in range(1, n_deg)]
            b_of = _row_hnf_z(of_rows, n_deg)
            idx_ok_of = _hnf_index(b_ok, b_of)
            _require(idx_ok_of == (1 << (kappa * (n_deg - 1))), "Order index mismatch")
            _require(_lattice_contains(b_of, _ideal_prod_hnf(n_deg, b_of, b_of)), "O_{f_0} must be closed under multiplication")

            gen_2pz = [2 * f0, f0] + [0] * (n_deg - 2)
            sk_rows = [gen_2pz] + [[f0_sq if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
            b_sk = _row_hnf_z(sk_rows, n_deg)
            _require(_lattice_contains(b_of, b_sk) and _ideal_prod_hnf(n_deg, b_of, b_sk) == b_sk, "S_kappa must be an O_{f_0}-ideal")
            b_prin_2pz = _ideal_prod_hnf(n_deg, [gen_2pz], b_of)
            idx_sk_over_prin = _hnf_index(b_sk, b_prin_2pz)
            expected_odd_nm = 5 if n_deg == 2 else 17
            _require(idx_sk_over_prin == expected_odd_nm, f"Expected [S_kappa : 2^kappa(2+zeta) O_{{2^kappa}}] == {expected_odd_nm}, got {idx_sk_over_prin}")
            sk_defect = _colon_defect_index(n_deg, b_of, b_sk, f0_sq * f0)
            _require(sk_defect == 1, f"Expected locally principal / invertible S_kappa colon defect 1 over O_{{f_0}}, got {sk_defect}")

            b_m = _ideal_prod_hnf(n_deg, b_sk, b_ok)
            b_f0_ok = [[f0 if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
            _require(b_m == b_f0_ok, "S_kappa O_K must equal 2^kappa O_K")
            f_sk = _exact_lattice_conductor_exp(b_sk, b_m)
            _require(f_sk == f0, f"Expected sharp f(S_kappa) == {f0}, got {f_sk}")
            sharp_sat = f_sk == f0

            # Conductor ideal `f_kappa_ideal = 2^kappa O_K subset O_{2^kappa}` (`genuinely non-invertible over O_{2^kappa}`):
            fk_defect = _colon_defect_index(n_deg, b_of, b_f0_ok, f0_sq)
            _require(fk_defect == f0 and fk_defect > 1, f"Expected f_kappa_ideal colon defect {f0} > 1, got {fk_defect}")
            f_fk_lat = _exact_lattice_conductor_exp(b_f0_ok, _ideal_prod_hnf(n_deg, b_f0_ok, b_ok))
            _require(f_fk_lat == 1, "Expected f(2^kappa O_K) == 1")

            # On Q(zeta_8) (`n = 4`), certify non-Gorenstein ideal `I_sing_sharp` with BOTH `defect_over_O(I) > 1` AND sharp `f(I) == f_0`:
            non_gor_sharp_verified = False
            non_gor_defect_oi = 1
            if n_deg == 4:
                ish_rows = [[f0, 0, 0, 0], [0, f0, 0, 0], [0, 0, f0_sq, 0], [0, 0, 0, f0_sq]]
                b_ish = _row_hnf_z(ish_rows, 4)
                _require(_lattice_contains(b_of, b_ish) and _ideal_prod_hnf(4, b_of, b_ish) == b_ish, "I_sing_sharp must be an O_{f_0}-ideal")
                b_ish_ok = _ideal_prod_hnf(4, b_ish, b_ok)
                f_ish = _exact_lattice_conductor_exp(b_ish, b_ish_ok)
                mult_ish = _multiplier_ring_hnf(4, b_ish, 1)
                f_mult_ish = _exact_lattice_conductor_exp(mult_ish, b_ok)
                non_gor_defect_oi = _colon_defect_index(4, mult_ish, b_ish, f0_sq * f0)
                _require(f_ish == f0 and f_mult_ish == f0 and non_gor_defect_oi == f0 and non_gor_defect_oi > 1, "Non-Gorenstein sharp-f_0 check failed")
                non_gor_sharp_verified = True

            inv_m, _ = _invert_fraction_matrix([[Fraction(x) for x in r] for r in b_m])
            inv_sk, _ = _invert_fraction_matrix([[Fraction(x) for x in r] for r in b_sk])
            scale_d = f0_sq * f0
            dual_m_scaled = _row_hnf_z([[int(inv_m[c][r] * scale_d) for c in range(n_deg)] for r in range(n_deg)], n_deg)
            dual_sk_scaled = _row_hnf_z([[int(inv_sk[c][r] * scale_d) for c in range(n_deg)] for r in range(n_deg)], n_deg)
            dual_m_div_f0_scaled = _row_hnf_z([[int(inv_m[c][r] * (scale_d // f_sk)) for c in range(n_deg)] for r in range(n_deg)], n_deg)
            dual_inc_ok = _lattice_contains(dual_sk_scaled, dual_m_scaled) and _lattice_contains(dual_m_div_f0_scaled, dual_sk_scaled)
            _require(dual_inc_ok, "Dual trace inclusion (I O_K)^vee <= I^vee <= f(I)^{-1} (I O_K)^vee failed")

            # Singular non-invertible O_{f_0}-ideal J_sing check (`with f(J_sing) == f(O(J_sing)) == 2^{kappa-1} < f_0 for kappa >= 2`):
            if n_deg == 4:
                d_sub = (f0_sq // 2) if kappa >= 2 else f0_sq
                j_rows = [[f0, 0, 0, 0], [0, f0, 0, 0]] + [[d_sub if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
            elif kappa >= 2:
                j_rows = [gen_2pz] + [[(f0_sq // 2) if i == j else 0 for j in range(n_deg)] for i in range(n_deg)]
            else:
                j_rows = b_f0_ok
            b_j = _row_hnf_z(j_rows, n_deg)
            _require(_lattice_contains(b_of, b_j) and _ideal_prod_hnf(n_deg, b_of, b_j) == b_j, "J_sing must be an O_{f_0}-ideal")
            b_j_ok = _ideal_prod_hnf(n_deg, b_j, b_ok)
            f_j_sing = _exact_lattice_conductor_exp(b_j, b_j_ok)
            mult_j = _multiplier_ring_hnf(n_deg, b_j, 1)
            f_mult_j = _exact_lattice_conductor_exp(mult_j, b_ok)
            _require(f_j_sing == f_mult_j and f0 % f_mult_j == 0, "Expected f(J_sing) == f(O(J_sing)) | f_0")
            if kappa >= 2:
                _require(f_j_sing == (f0 // 2) and f_j_sing < f0, f"Expected strict sharpening f(J_sing)={f0 // 2} < {f0}")

            inv_defect = _colon_defect_index(n_deg, b_of, b_j, f0_sq)
            _require(inv_defect > 1, "Expected singular non-invertible ideal with defect > 1")

            gram_sk = _mat_mul_int(b_sk, [[b_sk[r][c] for r in range(n_deg)] for c in range(n_deg)])
            _require(all(gram_sk[i][j] % f0_sq == 0 for i in range(n_deg) for j in range(n_deg)), "Trace form must be integral")
            _, det_g = _invert_fraction_matrix([[Fraction(gram_sk[i][j] // f0_sq) for j in range(n_deg)] for i in range(n_deg)])
            idx_m_sk = _hnf_index(b_m, b_sk)
            _require(int(det_g.numerator) == idx_m_sk * idx_m_sk and int(det_g.denominator) == 1, "Gram determinant mismatch")

            rows.append({
                "field": field_name,
                "degree_n": n_deg,
                "kappa": kappa,
                "conductor_f0": f0,
                "index_OK_over_Of0": idx_ok_of,
                "S_kappa_invertible_colon_defect": sk_defect,
                "S_kappa_over_single_gen_index": idx_sk_over_prin,
                "f_kappa_conductor_ideal_colon_defect": fk_defect,
                "non_gorenstein_sharp_f0_verified": non_gor_sharp_verified,
                "non_gorenstein_defect_over_OI": non_gor_defect_oi,
                "index_IOK_over_I": idx_m_sk,
                "conductor_sandwich_sharp": sharp_sat,
                "f_J_sing_lattice_conductor": f_j_sing,
                "f_multiplier_ring_O_J_sing": f_mult_j,
                "strict_sharpening_f_J_lt_f0": bool(f_j_sing < f0),
                "dual_trace_inclusion_verified": dual_inc_ok,
                "colon_invertibility_defect_index": inv_defect,
                "singular_non_invertible_verified": inv_defect > 1,
                "trace_form_gram_det": int(det_g.numerator),
            })

    # Verify why normalizing against `tilde{I} = I O_K` (`rather than O_K`) is essential on `2 O_4 subset Z[4i]`:
    b_ok_qi = [[1, 0], [0, 1]]
    b_2o4 = _row_hnf_z([[2, 0], [0, 8]], 2)
    b_2o4_ok = _ideal_prod_hnf(2, b_2o4, b_ok_qi)
    f_2o4_norm = _exact_lattice_conductor_exp(b_2o4, b_2o4_ok)
    f_2o4_unnorm = _exact_lattice_conductor_exp(b_2o4, b_ok_qi)
    f_mult_2o4 = _exact_lattice_conductor_exp(_multiplier_ring_hnf(2, b_2o4, 1), b_ok_qi)
    _require(f_2o4_norm == 4 == f_mult_2o4 and f_2o4_unnorm == 8, "2*O_4 normalization check failed")

    # Prime-localized composite-conductor verification in `O_6 = Z + 6 Z[i]` (`f_0 = 6 = 2 * 3`):
    b_o6 = _row_hnf_z([[1, 0], [0, 6]], 2)
    b_icomp = _row_hnf_z([[6, 0], [0, 12]], 2)
    _require(_lattice_contains(b_o6, b_icomp) and _ideal_prod_hnf(2, b_o6, b_icomp) == b_icomp, "I_comp must be an integral O_6-ideal")
    b_icomp_ok = _ideal_prod_hnf(2, b_icomp, b_ok_qi)
    _require(b_icomp_ok == [[6, 0], [0, 6]], "Expected I_comp * Z[i] == 6 Z[i]")
    f_icomp = _exact_lattice_conductor_exp(b_icomp, b_icomp_ok)
    mult_icomp = _multiplier_ring_hnf(2, b_icomp, 1)
    f_mult_icomp = _exact_lattice_conductor_exp(mult_icomp, b_ok_qi)
    _require(f_icomp == 2 and f_mult_icomp == 2, f"Expected f(I_comp) == f(O(I_comp)) == 2 < 6, got ({f_icomp}, {f_mult_icomp})")
    defect_o6 = _colon_defect_index(2, b_o6, b_icomp, 36)
    _require(defect_o6 == 3, f"Expected O_6 colon defect index 3 on I_comp, got {defect_o6}")

    return {
        "theorem_id": "Theorem M07.1",
        "evidence_status": "[Proved] (Theorem M07.1 exact integer HNF + Fraction arithmetic)",
        "sharp_lattice_conductor_overhead": (
            "O(f(I)) with f(I) = exp(I O_K / I) = f(O(I)) | f_0; zero-rejection dual DGS on I^vee "
            "(Proposition 38.1), and Regev Proposition B.2 quantum step via BDD on (I O_K)^vee <= I^vee "
            "for primal DGS on non-Gorenstein singular I"
        ),
        "scaled_order_normalization_check_2O4": {
            "ideal": "2 O_4 = 2 Z + 8 Z i subset Z[4i]",
            "f_I_against_IOK": f_2o4_norm,
            "f_OI": f_mult_2o4,
            "unnormalized_exp_OK_over_I": f_2o4_unnorm,
        },
        "dyadic_order_checks": rows,
        "composite_conductor_prime_localization_check": {
            "order": "Z + 6 Z[i]",
            "global_conductor_f0": 6,
            "ideal": "6 Z + 12 Z i",
            "singular_non_invertible_over_O6": True,
            "colon_invertibility_defect_index": defect_o6,
            "multiplier_ring_conductor_f_OI": f_mult_icomp,
            "exact_lattice_conductor_f_I": f_icomp,
            "eliminated_coprime_conductor_factor": 6 // f_icomp,
        },
    }


def _verify_self_ast_hygiene() -> Dict[str, bool]:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=Path(__file__).name)
    for node in ast.walk(tree):
        _require(not isinstance(node, ast.Assert), f"Forbidden ast.Assert at line {getattr(node, 'lineno', '?')}")
        _require(not isinstance(node, ast.While), f"Forbidden ast.While at line {getattr(node, 'lineno', '?')}")
    return {"zero_ast_assert": True, "zero_ast_while": True}


def build_module_07_payload() -> Dict[str, object]:
    return {
        "module": "07_falcon_ntru_and_orders",
        "manuscript_reference": (
            "Anthropic, 'Galactic quasi-polynomial quantum algorithms for integral and module lattices', "
            "November 2026 (commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b)"
        ),
        "static_ast_hygiene": _verify_self_ast_hygiene(),
        "falcon_key_and_forgery_audit": verify_falcon_key_distribution_and_obstructions(),
        "falcon_rank2_cm_bishape_and_baselines": verify_falcon_rank2_cm_bishape_and_baselines(),
        "ntru_hps_hrss_and_cyclotomic_contrast": verify_ntru_hps_hrss_and_cyclotomic_contrast(),
        "nonmaximal_order_singular_lattices": verify_nonmaximal_order_singular_ideals(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Module 07: Falcon, NTRU, and Non-Maximal Orders")
    parser.add_argument("--write-stdout", action="store_true", help="Write deterministic stdout.json next to this script")
    args = parser.parse_args(argv)

    payload = build_module_07_payload()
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
