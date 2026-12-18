#!/usr/bin/env python3
"""
First-Principles 60-Digit Outward `mpmath.iv` Evaluator for Barnes-Wall LIP (`barnes_wall_iv.py`).

Implements `Theorem 31.7`, `Proposition 32.9(b)` (`j_0 = 2`), `Theorem 41.3`, `Lemma 41.5(c)`,
`Corollary 41.6`, and `Remark 41.7` of:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
  November 2026 (https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf,
  commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b),
paired with `[Proved]` `Section 34` schoolbook `Prep` leaf arithmetic (`and [Heuristic] Prep-RNS-MW01`
`[DKT87, MW01]`), full `(4 a_1)^m`
`Proposition 38.1(a)` determinant scaling in two-phase `A_0`, and `[Proved]` `O(m^3 log_2 m)`
Clifford-Witt-Skolem-Noether classical Burnside recovery (`[NRS01, Thm. 5.5]`, reported strictly
in classical units rather than mixed into quantum gates).

Invariants:
  - Pure Python `stdlib` + `mpmath` (`0` external imports, `0` `ast.Assert`, `0` `ast.While`, `0` `round(...)`).
  - Caller `mp.dps` / `iv.dps` preserved on every call; `python3 -I -B -O -W error` + `MPMATH_NOGMPY=1` clean.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN, localcontext
from functools import lru_cache
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

from mpmath import iv, mp  # noqa: E402


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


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
    _require(n_int >= 1, "n_int must be >= 1")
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
    _require(math.isfinite(val_f), f"Non-finite heuristic estimate: {val_f!r}")
    with localcontext() as ctx:
        ctx.prec = 50
        quant = Decimal(1).scaleb(-decimals)
        return float(str(Decimal(str(float(val_f))).quantize(quant, rounding=ROUND_HALF_EVEN)))


RNS_62BIT_CERTIFIED_MAX = 512
RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB = 52_000_000_000_000_000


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
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_r = _iv_log2_int_ub(max(2, r))
        log2_R_pos = max(mp.mpf(0), log2_R_val)
        # `log2_R1_eff = max(log2_R_pos, log2_R1_sq)` (`R_1^2`, never `tau * R_1^2`):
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


@lru_cache(maxsize=64)
def evaluate_barnes_wall_lip_general_m_iv(
    m: int,
    *,
    has_complex_structure_J: bool = False,
    beta_in_bits: Optional[int] = None,
) -> Dict[str, object]:
    """
    Outward-rounded 60-digit `mpmath.iv` general-`m` (`m = 2^l >= 16`) `Barnes-Wall LIP` evaluator:
      - Even `l = 2j`: unconditionally applicable from Gram matrices alone (`Theorem 31.7(c)`, `L = X^# = L'_l`).
      - Odd `l = 2j + 1`: `X = L_l` is unimodular (`Lemma 41.5(c)` => `E cap O^#(X) = {+-I_m}`), so applicable
        iff `has_complex_structure_J=True` (`Remark 41.7`, `L = (1/2)(I + J) X = L'_l`).
      - Includes full `(4 a_1)^m` determinant scaling `0.5 * (log2_det_G + m * log2(4 * a_1) + m)` in Phase I `A_0`.
      - Elementary quantum gates (`e2e_gates_ub`, `conditioned_babai_gates_est`) NEVER mix classical
        LLL or Clifford-Witt Burnside operations; classical ops are reported in `classical_ops_log2_ub` /
        `classical_burnside_clifford_poly_ops_log2_ub`.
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
                    f"For odd l = log_2(m) = {l_exp} (m = {m}), Lemma 41.5(c) implies BW_{m} = L_{l_exp} is unimodular "
                    "(X^# = X) so E cap O^#(X) = {+-I_m} collapses; Remark 41.7 requires supplying the complex "
                    "structure J (set has_complex_structure_J = true)."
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

        # Full `(4 a_1)^m` determinant scaling on `(X, 4 a_1 b)` (`log2 det G_{BW_m} = m/2` for even `l`, `0` for odd `l`):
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
        # Pure quantum gates only (`no log2_lll_classical` inside quantum gate sum):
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
        # Pure quantum gates only (`no log2_burnside_poly_ops` inside quantum gate sum):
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
        # Pure quantum gates only (`no log2_burnside_poly_ops` inside heuristic quantum gate sum):
        mx_g = max(log2_st2_g_h_2x, log2_a0_g_h_2x)
        heur_g = _fmt_est_float(
            mx_g + math.log2((2.0 ** (log2_st2_g_h_2x - mx_g)) + (2.0 ** (log2_a0_g_h_2x - mx_g))),
            2,
        )

        r1_b_dec, r1_b_f = _iv_ceil_dec_and_float(r1_b_hi, 2)
        a0_c_dec, a0_c_f = _iv_ceil_dec_and_float(log2_a0_c_2x, 2)
        a0_g_dec, a0_g_f = _iv_ceil_dec_and_float(log2_a0_g_2x, 2)
        st2_c_dec, st2_c_f = _iv_ceil_dec_and_float(log2_st2_c_2x, 2)
        st2_lll_dec, st2_lll_f = _iv_ceil_dec_and_float(log2_st2_g_2x, 2)
        st2_sb_dec, st2_sb_f = _iv_ceil_dec_and_float(log2_st2_g_sb_raw_2x, 2)
        e2e_c_dec, e2e_c_f = _iv_ceil_dec_and_float(log2_e2e_c, 2)
        e2e_g_dec, e2e_g_f = _iv_ceil_dec_and_float(log2_e2e_g, 2)
        cit_c_dec, cit_c_f = _iv_ceil_dec_and_float(log2_cited_copies_2x, 2)
        burn_dec, burn_f = _iv_ceil_dec_and_float(log2_burnside_poly_ops, 2)
        cl_tot_dec, cl_tot_f = _iv_ceil_dec_and_float(log2_classical_tot, 2)

        return {
            "m": m,
            "l_exp": l_exp,
            "applicable": True,
            "parity_mode": "even_l_gram_only_thm31_7c" if even_l else "odd_l_with_J_remark41_7",
            "r1_b_ub": r1_b_f,
            "r1_b_ub_dec": r1_b_dec,
            "kappa_proved": kappa,
            "kappa_conditioned_babai": kap_heur,
            "a0_stage1_copies_2x_ub": a0_c_f,
            "a0_stage1_copies_2x_ub_dec": a0_c_dec,
            "a0_stage1_gates_2x_ub": a0_g_f,
            "a0_stage1_gates_2x_ub_dec": a0_g_dec,
            "stage2_j0_2_copies_2x_ub": st2_c_f,
            "stage2_j0_2_copies_2x_ub_dec": st2_c_dec,
            "stage2_j0_2_gates_sb_lll_2x_ub": st2_lll_f,
            "stage2_j0_2_gates_sb_lll_2x_ub_dec": st2_lll_dec,
            "stage2_j0_2_gates_raw_sb_2x_ub": st2_sb_f,
            "stage2_j0_2_gates_raw_sb_2x_ub_dec": st2_sb_dec,
            "e2e_copies_ub": e2e_c_f,
            "e2e_copies_ub_dec": e2e_c_dec,
            "e2e_gates_ub": e2e_g_f,
            "e2e_gates_ub_dec": e2e_g_dec,
            "manuscript_thm41_3_raw_copies_2x_ub": cit_c_f,
            "manuscript_thm41_3_raw_copies_2x_ub_dec": cit_c_dec,
            "conditioned_babai_copies_est": heur_c,
            "conditioned_babai_gates_est": heur_g,
            "classical_burnside_manuscript_tuples_log2": log2_burnside_manuscript_tuples,
            "classical_burnside_clifford_poly_ops_log2_ub": burn_f,
            "classical_burnside_clifford_poly_ops_log2_ub_dec": burn_dec,
            "classical_ops_log2_ub": cl_tot_f,
            "classical_ops_log2_ub_dec": cl_tot_dec,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps
