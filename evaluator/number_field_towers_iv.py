#!/usr/bin/env python3
"""
General Number-Field & Cyclotomic Tower Evaluator in 60-Digit Outward `mpmath.iv`
(`number_field_towers_iv.py`).

Logarithm Convention:
  Throughout this repository, `log2_*` denotes the base-2 logarithm and `ln_*` denotes
  the natural logarithm; by contrast, the November 2026 manuscript (`commit 6bb031d`)
  writes unsubscripted `log` for `log_2` and `ln` for the natural logarithm.

Generalizes `evaluator/query_costs.py` beyond power-of-two cyclotomic rings to:
  1. Arbitrary cyclotomic conductors `Q(zeta_m)` (`m >= 3`: prime-power `p^r`, smooth
     composite `2^a 3^b 5^c` with exact `2 || m -> m/2` canonicalization, Fermat/Pierpont
     primes, and safe primes `p = 2 q + 1`),
  2. Abelian totally real multiquadratic / subfield-tower extensions `E / Q`,
  3. Non-abelian radical extensions `Q(a^{1/d})` (`d >= 3`: `Part 2/3` inapplicable by
     Sylvester trace signature; `Part 4` `Ideal-SVP` applicable in `2^{O(log_2^2 d)}` via
     `Proposition 30.5` minimal conjugation-closed overfield `K_*`),
  4. `NTRU Prime` rings `Z[x]/(x^p - x - 1)` (`prime p >= 5`: `Gal = S_p`, zero subfields,
     `n_{K_*} = p!`),
  5. Short-error unique-decoding vs. Gilbert-Varshamov Lee-metric quasi-cyclic codes over `(Z/qZ)[x]/(Phi_m(x))`.

Canonical Manuscript Reference:
  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
  November 2026, https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf
  (commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b).

Invariants:
  - Pure Python stdlib + `mpmath` (`iv` 60-digit outward interval arithmetic; zero `numpy`).
  - Zero `ast.Assert`, zero `ast.While`, `allow_nan=False`, `python3 -I -B -O -W error` clean.
  - Emits validated `schema_version = "1.0"` records compatible with `evaluator/query_costs.py`.
"""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
for _thr_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_k, "1")

from mpmath import iv, mp  # noqa: E402

_EVAL_DIR = str(Path(__file__).resolve().parent)
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

import core_part5_iv  # noqa: E402
import part3_bootstrap_iv  # noqa: E402

SCHEMA_VERSION = "1.0"
MONOTONE_LOWER_BOUNDS_POINTER = "frontier/OBSTRUCTIONS.md"
OPEN_PROBLEMS_POINTER = "frontier/POTENTIAL_IMPROVEMENTS.md"
SOURCE_MODULE_08 = "modules/08_number_fields_and_codes"

_ivmax = part3_bootstrap_iv._ivmax
_exact_scalar_to_iv = part3_bootstrap_iv._exact_scalar_to_iv
_iv_upper_float = part3_bootstrap_iv._iv_upper_float
_iv_lower_float = part3_bootstrap_iv._iv_lower_float
_iv_ceil_decimals = part3_bootstrap_iv._iv_ceil_decimals
_iv_floor_decimals = part3_bootstrap_iv._iv_floor_decimals
_iv_ceil_dec_str = part3_bootstrap_iv._iv_ceil_dec_str
_iv_floor_dec_str = part3_bootstrap_iv._iv_floor_dec_str
format_iv_ub_decimal = part3_bootstrap_iv.format_iv_ub_decimal
_ceil_float_decimals = part3_bootstrap_iv._ceil_float_decimals
_floor_float_decimals = part3_bootstrap_iv._floor_float_decimals
_est_decimals = part3_bootstrap_iv._est_decimals


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


class _ParamTypeError(ValueError):
    """Raised when a query parameter has invalid type, NaN/Inf, or out-of-range binary64 magnitude."""


_MAX_BINARY64_FRACTION: Fraction = Fraction(*sys.float_info.max.as_integer_ratio())
_MAX_BINARY64_INT: int = int(sys.float_info.max)


def _brief_repr(val: Any, max_len: int = 120) -> str:
    try:
        s = repr(val)
    except Exception:
        if isinstance(val, int) and not isinstance(val, bool):
            s = f"<int bit_length={abs(val).bit_length()}>"
        else:
            s = f"<{type(val).__name__}>"
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def _safe_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise _ParamTypeError(f"Parameter {name!r} must be an integer, got bool {val!r}")
    out_i: Optional[int] = None
    if isinstance(val, int):
        out_i = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise _ParamTypeError(f"Parameter {name!r} must be an exact finite integer, got {_brief_repr(val)}")
        out_i = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            try:
                out_i = int(s)
            except (ValueError, OverflowError) as exc:
                raise _ParamTypeError(
                    f"Parameter {name!r} exceeds finite integer parsing limits, got {_brief_repr(val)}"
                ) from exc
    if out_i is None:
        raise _ParamTypeError(f"Parameter {name!r} must be an integer, got {_brief_repr(val)}")
    if abs(out_i) > _MAX_BINARY64_INT:
        raise _ParamTypeError(
            f"Parameter {name!r} exceeds finite IEEE-754 binary64 integer range, got {_brief_repr(val)}"
        )
    return out_i


def _safe_fraction(val: Any, name: str) -> Fraction:
    """
    Parse a finite numeric input (`int | float | Fraction | Decimal | str`, rejecting `bool`, `NaN`/`Inf`,
    and magnitudes exceeding finite IEEE-754 `binary64` `sys.float_info.max`) into an exact `Fraction`
    BEFORE any binary64 `float` conversion (`Decimal(s)` -> `Fraction` for `str`/`Decimal`;
    `Fraction(*f.as_integer_ratio())` for `float`).
    """
    if isinstance(val, bool):
        raise _ParamTypeError(f"Parameter {name!r} must be numeric, got bool {val!r}")
    q_out: Fraction
    if isinstance(val, Fraction):
        q_out = val
    elif isinstance(val, int):
        q_out = Fraction(val, 1)
    elif isinstance(val, Decimal):
        if not val.is_finite():
            raise _ParamTypeError(f"Parameter {name!r} must be finite (not NaN/Inf), got {_brief_repr(val)}")
        try:
            q_out = Fraction(val)
        except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
            raise _ParamTypeError(f"Parameter {name!r} must be a finite rational, got {_brief_repr(val)}") from exc
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise _ParamTypeError(f"Parameter {name!r} must be finite (not NaN/Inf), got {_brief_repr(val)}")
        q_out = Fraction(*val.as_integer_ratio())
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise _ParamTypeError(f"Parameter {name!r} must be numeric, got empty string")
        try:
            if "/" in s:
                q_out = Fraction(s)
            else:
                d_val = Decimal(s)
                if not d_val.is_finite():
                    raise _ParamTypeError(f"Parameter {name!r} must be finite (not NaN/Inf), got {_brief_repr(val)}")
                q_out = Fraction(d_val)
        except _ParamTypeError:
            raise
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError) as exc:
            raise _ParamTypeError(f"Parameter {name!r} must be numeric, got {_brief_repr(val)}") from exc
    else:
        raise _ParamTypeError(f"Parameter {name!r} must be numeric, got {_brief_repr(val)}")
    if abs(q_out) > _MAX_BINARY64_FRACTION:
        raise _ParamTypeError(
            f"Parameter {name!r} exceeds finite IEEE-754 binary64 range (|value| > sys.float_info.max), got {_brief_repr(val)}"
        )
    return q_out


def _ceil_exact_rational(q_val: Fraction) -> int:
    """Exact integer ceiling `ceil(p / q)` without binary64 conversion."""
    return -((-q_val.numerator) // q_val.denominator)


def _safe_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise _ParamTypeError(f"Parameter {name!r} must be numeric, got bool {val!r}")
    try:
        if isinstance(val, (int, float, Decimal, Fraction)):
            f = float(val)
        elif isinstance(val, str):
            s = val.strip()
            f = float(Fraction(s)) if "/" in s else float(s)
        else:
            raise _ParamTypeError(f"Parameter {name!r} must be numeric, got {_brief_repr(val)}")
    except _ParamTypeError:
        raise
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError) as exc:
        raise _ParamTypeError(
            f"Parameter {name!r} must be a finite IEEE-754 binary64 number, got {_brief_repr(val)}"
        ) from exc
    if not math.isfinite(f):
        raise _ParamTypeError(f"Parameter {name!r} must be finite (not NaN/Inf), got {_brief_repr(val)}")
    return f


def _safe_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        if val not in (0, 1):
            raise _ParamTypeError(f"Boolean parameter {name!r} integer must be 0 or 1, got {_brief_repr(val)}")
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise _ParamTypeError(f"Parameter {name!r} must be boolean ('true'/'false'), got {_brief_repr(val)}")


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, int) and not isinstance(obj, bool):
        if abs(obj) > _MAX_BINARY64_INT:
            sgn = "-" if obj < 0 else ""
            return f"{sgn}<int bit_length={abs(obj).bit_length()}>"
        return obj
    if isinstance(obj, Fraction):
        try:
            return str(obj)
        except ValueError:
            return f"<Fraction num_bits={abs(obj.numerator).bit_length()}, den_bits={obj.denominator.bit_length()}>"
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(x) for x in obj]
    return obj


def _fmt_sci_ub(val: Any, frac_digits: int = 2) -> str:
    """Format an upper bound (`<=`) strictly upward in scientific notation."""
    _require(not isinstance(val, bool) and frac_digits >= 1, f"Invalid _fmt_sci_ub args: {val!r}, {frac_digits!r}")
    with localcontext() as ctx:
        ctx.prec = 110
        d_val = Decimal(val) if isinstance(val, str) else (val if isinstance(val, Decimal) else Decimal.from_float(float(val)))
        _require(d_val.is_finite() and d_val > 0, f"Scientific upper bound must be finite and > 0, got {val!r}")
        exp10 = d_val.adjusted()
        quant_m = Decimal(1).scaleb(-frac_digits)
        mant = d_val.scaleb(-exp10).quantize(quant_m, rounding=ROUND_CEILING)
        if mant >= Decimal(10):
            mant = (mant / Decimal(10)).quantize(quant_m, rounding=ROUND_CEILING)
            exp10 += 1
        return f"{format(mant, 'f')}e{exp10:+03d}"


# =============================================================================
# 1. Exact Number-Theoretic & Outward 60-Digit `mpmath.iv` Primitives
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
    _require(isinstance(n, int) and not isinstance(n, bool) and n >= 1, f"Expected positive int, got {n!r}")
    rem = n
    out: Dict[int, int] = {}
    for p in range(2, math.isqrt(n) + 2):
        if rem == 1:
            break
        if p * p > rem:
            out[rem] = out.get(rem, 0) + 1
            rem = 1
            break
        if rem % p == 0:
            cnt = 0
            for _ in range(64):
                if rem % p != 0:
                    break
                rem //= p
                cnt += 1
            out[p] = cnt
    if rem > 1:
        out[rem] = out.get(rem, 0) + 1
    return out


def euler_phi(n: int) -> int:
    _require(n >= 1, f"n must be >= 1, got {n}")
    ans = 1
    for p, e in prime_factorization(n).items():
        ans *= (p ** (e - 1)) * (p - 1)
    return ans


def canonicalize_cyclotomic_conductor(m: int) -> int:
    """
    Canonicalize cyclotomic conductor `m >= 1`: since `Q(zeta_{2 * m_odd}) == Q(zeta_{m_odd})`
    (`zeta_{2 * m_odd} = -zeta_{m_odd}^{(m_odd + 1)/2}`), replace `m` by `m // 2` iff `m == 2 (mod 4)`.
    """
    _require(isinstance(m, int) and not isinstance(m, bool) and m >= 1, f"Conductor m must be int >= 1, got {m!r}")
    return (m // 2) if (m % 4 == 2) else m


def exact_codifferent_m_tr_real_cyclotomic(m: int) -> int:
    """
    Exact closed-form minimal positive integer `m_tr(E)` satisfying `m_tr * O_E^sharp <= O_E`
    for `E = Q(zeta_m)^+` (`O_E^sharp = N * D_{E/Q}^{-1}`, `N = phi(m)/2`).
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
        phi_other = euler_phi(m_can // (p ** r))
        if phi_other % p != 0:
            ans *= p
    return ans


def exact_codifferent_m_tr_cm_cyclotomic(m: int) -> int:
    """
    Exact closed-form minimal positive integer `m_tr(O_K)` satisfying `m_tr * O_K^sharp <= O_K`
    for `K = Q(zeta_m)` under normalized Hermitian trace `(1/n) Tr_{K/Q}(x bar(y))`.
    """
    m_can = canonicalize_cyclotomic_conductor(m)
    if m_can <= 2:
        return 1
    fac = prime_factorization(m_can)
    ans = 1
    for p, r in fac.items():
        if p == 2:
            continue
        phi_other = euler_phi(m_can // (p ** r)) if (m_can // (p ** r)) > 1 else 1
        if phi_other % p != 0:
            ans *= p
    return ans


def minimal_degree1_prime_norm_cyclotomic_real(m: int) -> int:
    """
    Return the minimal absolute norm `q_p = |O_E / p|` of a degree-1 prime ideal `p` in
    `E = Q(zeta_m)^+` (`Remark 23.10` Property 4 for `Section 24 Construction 24.6`).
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
    raise RuntimeError(f"Failed to find split prime for m={m_can}")


def _iv_log2(x_iv: Any) -> Any:
    return iv.log(x_iv) / iv.log(iv.mpf(2))


def _iv_lse(vals: Sequence[Any]) -> Any:
    _require(len(vals) > 0, "_iv_lse requires non-empty sequence")
    mx = vals[0]
    for v in vals[1:]:
        if bool(v.b > mx.b):
            mx = v
    acc = iv.mpf(0)
    for v in vals:
        acc = acc + iv.exp(v - mx)
    return mx + iv.log(acc)


def _iv_log2_sum(vals: Sequence[Any]) -> Any:
    _require(len(vals) > 0, "_iv_log2_sum requires non-empty sequence")
    ln2 = iv.log(iv.mpf(2))
    return _iv_lse([v * ln2 for v in vals]) / ln2


@lru_cache(maxsize=64)
def certify_radial_banaszczyk_t0_iv(n_dim: int) -> Dict[str, float]:
    """
    60-digit outward `mpmath.iv` certification of Banaszczyk `Lemma A.2(b)` ideal constant
    `t_0^{can}(n_dim) = min(c_*(n_dim) * sqrt(n_dim / (2*pi)), 10 * (ln(n_dim) + 2))`
    where `c_* > 1` satisfies `(c_*^2 * exp(1 - c_*^2))^{n_dim / 2} <= 1/3` (`even n_dim >= 4`).
    """
    _require(n_dim >= 4 and n_dim % 2 == 0, f"n_dim must be an even integer >= 4, got {n_dim}")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    try:
        iv.dps = 60
        mp.dps = 60
        n_iv = iv.mpf(n_dim)
        scale_iv = iv.sqrt(n_iv / (iv.mpf(2) * iv.pi))
        one_third = iv.mpf(1) / iv.mpf(3)
        lo_num, hi_num, den = 1000001, 12000000, 1000000
        for _ in range(34):
            mid = (lo_num + hi_num) // 2
            c_iv = iv.mpf(mid) / iv.mpf(den)
            c2 = c_iv * c_iv
            beta = (c2 * iv.exp(iv.mpf(1) - c2)) ** (n_dim // 2)
            if bool(beta.b <= one_third.a):
                hi_num = mid
            else:
                lo_num = mid + 1
        c_cert = iv.mpf(hi_num) / iv.mpf(den)
        c2_cert = c_cert * c_cert
        beta_cert = (c2_cert * iv.exp(iv.mpf(1) - c2_cert)) ** (n_dim // 2)
        _require(bool(beta_cert.b <= one_third.a), f"Radial Banaszczyk certification failed at n_dim={n_dim}")
        t0_rad = c_cert * scale_iv
        t0_pap = iv.mpf(10) * (iv.log(n_iv) + iv.mpf(2))
        best = t0_pap if bool(t0_pap.b < t0_rad.a) else t0_rad
        return {
            "c_star_ub": _iv_upper_float(c_cert),
            "t0_can_ub": _iv_upper_float(best),
            "log2_t0_can_ub": _iv_upper_float(_iv_log2(best)),
            "t0_fact12_3_ub": _iv_upper_float(t0_pap),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


# =============================================================================
# 2. General Number-Field / Ring Structural Analyzer
# =============================================================================


NIST_NTRU_SCHEMES: Dict[str, Dict[str, Any]] = {
    "ntruhps2048509": {"p": 509, "q": 2048, "secret_l2_norm": math.sqrt(508.0), "display": "NTRU-HPS-2048-509"},
    "ntruhps2048677": {"p": 677, "q": 2048, "secret_l2_norm": math.sqrt(508.0), "display": "NTRU-HPS-2048-677"},
    "ntruhps4096821": {"p": 821, "q": 4096, "secret_l2_norm": math.sqrt(1020.0), "display": "NTRU-HPS-4096-821"},
    "ntruhrss701": {"p": 701, "q": 8192, "secret_l2_norm": math.sqrt(934.0), "display": "NTRU-HRSS-701"},
}


def _signed_squarefree_part(a: int) -> int:
    _require(a != 0, "Expected non-zero integer in _signed_squarefree_part")
    sgn = -1 if a < 0 else 1
    rem = abs(a)
    out = 1
    for p, exp_v in prime_factorization(rem).items():
        if exp_v % 2 == 1:
            out *= p
    return sgn * out


def _kronecker_symbol(a: int, n: int) -> int:
    """Exact Kronecker symbol `(a / n)` for `n >= 1` (`0` `while` loops)."""
    _require(n >= 1, f"n must be >= 1, got {n}")
    if n == 1:
        return 1
    ans = 1
    for _ in range(64):
        if n % 2 != 0:
            break
        n //= 2
        if a % 2 == 0:
            return 0
        if (a % 8) in (3, 5):
            ans = -ans
    if n == 1:
        return ans
    if a < 0:
        a = -a
        if n % 4 == 3:
            ans = -ans
    a %= n
    for _ in range(128):
        if a == 0:
            return 0
        for _ in range(64):
            if a % 2 != 0:
                break
            a //= 2
            if (n % 8) in (3, 5):
                ans = -ans
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            ans = -ans
        a %= n
        if n == 1:
            return ans
    raise RuntimeError("Kronecker symbol iteration bound exceeded")


def _exact_int_kth_root(m_val: int, k_exp: int) -> Optional[int]:
    """Exact non-negative integer `k_exp`-th root of `m_val >= 0`, or `None` (`0` `while` loops)."""
    _require(m_val >= 0 and k_exp >= 1, f"Invalid root arguments ({m_val}, {k_exp})")
    if m_val <= 1:
        return m_val
    hi_bits = (m_val.bit_length() + k_exp - 1) // k_exp
    lo = 1
    hi = 1 << hi_bits
    for _ in range(hi_bits + 4):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        pw = mid ** k_exp
        if pw == m_val:
            return mid
        if pw < m_val:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


def _capelli_irreducible_and_prop_30_5(d_deg: int, rad_a: int) -> Dict[str, Any]:
    """
    Validate Capelli irreducibility of `X^d - rad_a` over `Q` (`d >= 3`) and compute the exact
    Kummer / Schinzel Galois group `G = Gal(Q(zeta_d, a^{1/d}) / Q)` and `Proposition 30.5`
    minimal conjugation-closed overfield invariants `(n_{K_*}, k_{K_*})`:
      - Handles all dyadic Schinzel/Kummer cyclotomic-radical entanglements over `Q(zeta_d)` and
        `Q(zeta_{2d})` (`0 <= s <= v_2(d)`), including cyclotomic-isomorphic cases such as
        `(d=8, a=-16) -> Q(zeta_16)`, `(d=16, a=-256) -> Q(zeta_32)`, `(d=8, a=-1) -> Q(zeta_16)`,
        and mixed cases such as `(d=12, a=3) -> n_{K_*}=24` and `(d=24, a=-1296) -> n_{K_*}=48`.
    """
    if rad_a in (0, 1):
        return {
            "irreducible": False,
            "reason": f"Polynomial X^{d_deg} - ({rad_a}) has a linear factor over Q (radicand_a in {{0, 1}}).",
        }
    fac_d = prime_factorization(d_deg)
    m_abs = abs(rad_a)
    for p_div in fac_d.keys():
        if p_div == 2 and rad_a > 0:
            r2 = _exact_int_kth_root(rad_a, 2)
            if r2 is not None:
                return {
                    "irreducible": False,
                    "reason": f"Polynomial X^{d_deg} - {rad_a} is reducible over Q by Capelli's theorem ({rad_a} = {r2}^2 with 2 | {d_deg}).",
                }
        elif p_div % 2 == 1:
            rp = _exact_int_kth_root(m_abs, p_div)
            if rp is not None:
                sgn_c = -rp if rad_a < 0 else rp
                return {
                    "irreducible": False,
                    "reason": f"Polynomial X^{d_deg} - ({rad_a}) is reducible over Q by Capelli's theorem ({rad_a} = ({sgn_c})^{p_div} with {p_div} | {d_deg}).",
                }
    if d_deg % 4 == 0 and rad_a < 0 and (-rad_a) % 4 == 0:
        r4 = _exact_int_kth_root((-rad_a) // 4, 4)
        if r4 is not None:
            return {
                "irreducible": False,
                "reason": f"Polynomial X^{d_deg} + {-rad_a} is reducible over Q by Capelli's theorem (-radicand_a = 4 * {r4}^4 with 4 | {d_deg}).",
            }

    # Decompose `|a| = b_0^{2^t}` with `2^t | d` maximal (`r_0 = |a|^{1/d} = b_0^{1/d'} > 0`, `d' = d / 2^t`):
    t_exp = 0
    for cand_t in range(1, d_deg.bit_length() + 1):
        if d_deg % (1 << cand_t) != 0:
            break
        if _exact_int_kth_root(m_abs, 1 << cand_t) is None:
            break
        t_exp = cand_t
    b0_opt = _exact_int_kth_root(m_abs, 1 << t_exp)
    _require(b0_opt is not None, "Failed exact power decomposition in _capelli_irreducible_and_prop_30_5")
    b0 = int(b0_opt)
    dp = d_deg // (1 << t_exp)

    # Real radical intersection `Q(b_0^{1/d'}) cap Q(zeta_{2d})`:
    d_plus: Optional[int] = None
    if b0 > 1 and dp % 2 == 0:
        s_plus = _signed_squarefree_part(b0)
        cand_d_plus = s_plus if (s_plus % 4 == 1) else (4 * s_plus)
        if (2 * d_deg) % cand_d_plus == 0:
            d_plus = cand_d_plus

    # Also record quadratic intersection inside `Q(zeta_d)` when `2 | d`:
    quad_disc: Optional[int] = None
    if d_deg % 2 == 0:
        s_sqf = _signed_squarefree_part(rad_a)
        d0_fund = s_sqf if (s_sqf % 4 == 1) else (4 * s_sqf)
        if d_deg % abs(d0_fund) == 0:
            quad_disc = d0_fund

    # Exact Galois group `G_E = Gal(Q(zeta_{2d}, b_0^{1/d'}) / Q) <= (Z/2dZ)^x ltimes (Z/d'Z)`
    # and stabilizer `H_F = Gal(E_tilde / F)` of `alpha = r_0` (`a > 0`) or `r_0 * zeta_{2d}` (`a < 0`):
    mod_2d = 2 * d_deg
    units_2d = [u for u in range(1, mod_2d) if math.gcd(u, mod_2d) == 1]
    g_e_order = len(units_2d) * ((dp // 2) if d_plus is not None else dp)
    step_2t1 = 1 << (t_exp + 1)

    h_f: List[Tuple[int, int]] = []
    for u in units_2d:
        if rad_a > 0:
            x_val = 0
        else:
            if (1 - u) % step_2t1 != 0:
                continue
            x_val = ((1 - u) // step_2t1) % dp
        if d_plus is not None:
            req_par = 0 if _kronecker_symbol(d_plus, u) == 1 else 1
            if (x_val % 2) != req_par:
                continue
        h_f.append((u, x_val))

    _require(
        g_e_order == d_deg * len(h_f),
        f"Exact Kummer index check failed at (d={d_deg}, a={rad_a}): |G_E|={g_e_order} != d*|H_F|={d_deg * len(h_f)}",
    )

    # Normal core `Core_{G_E}(H_F) = Gal(E_tilde / F_tilde)` -> exact `|Gal(Q(zeta_d, a^{1/d}) / Q)|`:
    g_w_shift = 0
    for w_u in units_2d:
        g_w_shift = math.gcd(g_w_shift, w_u - 1)
    core_f = [
        (u, x_v) for (u, x_v) in h_f
        if (1 - u) % dp == 0 and (g_w_shift * x_v) % dp == 0
    ]
    _require(len(core_f) >= 1, "Empty Core_{G_E}(H_F) in _capelli_irreducible_and_prop_30_5")
    g_ftilde_order = g_e_order // len(core_f)
    phi_d = euler_phi(d_deg)
    _require((phi_d * d_deg) % g_ftilde_order == 0, "Expected |G_Ftilde| to divide phi(d)*d")
    two_pow_s = (phi_d * d_deg) // g_ftilde_order
    _require(two_pow_s >= 1 and (two_pow_s & (two_pow_s - 1)) == 0, f"Expected 2-power Kummer index, got {two_pow_s}")
    s_kummer = two_pow_s.bit_length() - 1

    # Exact `Proposition 30.5` `U_* = cap_{n in N_c} n H_F n^{-1}` under `N_c = <(2d - 1, 2y mod d')>`:
    u_star = [
        (u, x_v) for (u, x_v) in h_f
        if (2 * (u - 1)) % dp == 0 and (2 * x_v) % dp == 0
    ]
    _require(len(u_star) >= 1, "Empty U_* in _capelli_irreducible_and_prop_30_5")
    n_k_star = g_e_order // len(u_star)
    k_conj_star = max(1, dp // math.gcd(2, dp))

    # Exact maximal totally real subfield `F_0 = E_tilde^{H_F N_c}` degree `[F_0 : Q] = d * |H_F cap N_c| / |N_c|`:
    nc_step = math.gcd(2, dp)
    nc_order = 2 * (dp // nc_step)
    hf_cap_nc = [
        (u, x_v) for (u, x_v) in h_f
        if u in (1, mod_2d - 1) and (x_v % nc_step) == 0
    ]
    _require(len(hf_cap_nc) >= 1, "Empty H_F cap N_c in _capelli_irreducible_and_prop_30_5")
    _require((d_deg * len(hf_cap_nc)) % nc_order == 0, "Expected |N_c| to divide d * |H_F cap N_c|")
    f0_deg = (d_deg * len(hf_cap_nc)) // nc_order

    # Exact classification of all Capelli-irreducible radical fields isomorphic to `Q(zeta_m)` (`phi(m) = d`):
    # Either `F <= Q(zeta_{2d})` (`m = 2d` for `d = 2^k >= 4`), or uniquely at `(d = 4, m = 12)` when `a = -36 c^4`
    # (`alpha = c * sqrt(3) * (1 + i)`, generating `Q(i, sqrt(3)) = Q(zeta_12)`):
    in_cyc_2d = (dp == 1) or (dp == 2 and d_plus is not None)
    is_cyc_12 = (d_deg == 4 and rad_a < 0 and dp == 2 and _signed_squarefree_part(2 * b0) == 3)
    cyc_conductor: Optional[int] = None
    if in_cyc_2d:
        _require(
            rad_a < 0 and (d_deg & (d_deg - 1)) == 0 and euler_phi(mod_2d) == d_deg,
            f"Unexpected cyclotomic embedding invariants at (d={d_deg}, a={rad_a})",
        )
        cyc_conductor = mod_2d
    elif is_cyc_12:
        cyc_conductor = 12

    return {
        "irreducible": True,
        "n_K_star": n_k_star,
        "k_K_star": k_conj_star,
        "galois_closure_degree": g_ftilde_order,
        "kummer_2adic_exponent_s": s_kummer,
        "quad_disc": quad_disc,
        "b0_radical_base": b0,
        "dp_reduced_degree": dp,
        "maximal_totally_real_subfield_degree": f0_deg,
        "is_cyclotomic_isomorphic": bool(cyc_conductor is not None),
        "cyclotomic_conductor": cyc_conductor,
        "reason": "",
    }


def analyze_number_field_spec(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classify and compute exact structural invariants for a number field / ring specification:
      - `cyclotomic` (`conductor_m >= 3`): arbitrary prime-power or composite `Q(zeta_m)`
      - `abelian_real` (`degree_n`, `tower_steps`, `rd_E`): totally real Galois tower
      - `radical` (`d >= 3`, `radicand_a`): non-abelian `Q(a^{1/d})` (`Proposition 30.5`)
      - `ntru_prime` (`p` prime `>= 5`): `Z[x]/(x^p - x - 1)` (`G = S_p`)
    """
    scheme_raw = str(params.get("scheme", params.get("ntru_scheme", ""))).strip().lower().replace("-", "").replace("_", "")
    if scheme_raw in NIST_NTRU_SCHEMES:
        sch = NIST_NTRU_SCHEMES[scheme_raw]
        merged = dict(params)
        merged.setdefault("ring_family", "prime_cyclotomic_quotient")
        merged.setdefault("p", sch["p"])
        params = merged

    fam = str(params.get("ring_family", params.get("field_type", "cyclotomic"))).strip().lower()

    if fam in ("ntru_prime", "sntrup", "ntrulpr"):
        p_deg = _safe_int(params.get("p", params.get("n", 761)), "p")
        _require(is_prime(p_deg) and p_deg >= 5, f"NTRU Prime degree p must be prime >= 5, got {p_deg}")
        try:
            log2_pfact = math.lgamma(float(p_deg + 1)) / math.log(2.0)
        except OverflowError as exc:
            raise _ParamTypeError(f"NTRU Prime degree p={p_deg} exceeds finite binary64 lgamma range") from exc
        if not math.isfinite(log2_pfact):
            raise _ParamTypeError(f"NTRU Prime degree p={p_deg} exceeds finite binary64 lgamma range")
        return {
            "family_kind": "ntru_prime",
            "degree_n": p_deg,
            "signature_r1_r2": [1, (p_deg - 1) // 2],
            "part23_applicable": False,
            "part4_qp_applicable": False,
            "part4_overfield_log2_degree": _est_decimals(log2_pfact, 2),
            "reason": (
                f"Z[x]/(x^{p_deg} - x - 1) has Galois group S_{p_deg} (Selmer + Dedekind-Jordan + non-square discriminant), "
                f"signature (1, {(p_deg - 1) // 2}), zero intermediate subfields (F_0 = Q), and minimal Proposition 30.5 "
                f"conjugation-closed overfield degree {p_deg}! ~= 2^{{{log2_pfact:.1f}}}."
            ),
        }

    if fam in ("radical", "pure_radical"):
        d_deg = _safe_int(params.get("d", params.get("n", 8)), "d")
        _require(d_deg >= 3, f"Radical degree d must be >= 3, got {d_deg}")
        rad_a = _safe_int(params.get("radicand_a", 3 if d_deg % 2 == 0 else 2), "radicand_a")
        cap_info = _capelli_irreducible_and_prop_30_5(d_deg, rad_a)
        if not bool(cap_info["irreducible"]):
            return {
                "family_kind": "radical",
                "degree_n": d_deg,
                "radicand_a": rad_a,
                "reducible_polynomial": True,
                "part23_applicable": False,
                "part4_qp_applicable": False,
                "reason": str(cap_info["reason"]),
            }
        if bool(cap_info["is_cyclotomic_isomorphic"]):
            m_iso = int(cap_info["cyclotomic_conductor"])
            f0_deg_iso = int(cap_info["maximal_totally_real_subfield_degree"])
            cyc_res = dict(analyze_number_field_spec({"ring_family": "cyclotomic", "conductor_m": m_iso}))
            cyc_res.update({
                "input_family_kind": "radical",
                "radicand_a": rad_a,
                "is_cyclotomic_isomorphic": True,
                "is_abelian_cm": True,
                "isomorphic_cyclotomic_conductor": m_iso,
                "maximal_totally_real_subfield_degree": f0_deg_iso,
                "n_K_star": d_deg,
                "k_K_star": 1,
                "galois_closure_degree": int(cap_info["galois_closure_degree"]),
                "kummer_2adic_exponent_s": int(cap_info["kummer_2adic_exponent_s"]),
                "reason": (
                    f"By Schinzel/Kummer cyclotomic-radical entanglement, F = Q(({rad_a})^(1/{d_deg})) "
                    f"is isomorphic to the CM cyclotomic field Q(zeta_{m_iso}) "
                    f"(degree {d_deg}, maximal totally real subfield degree {f0_deg_iso}, part23_applicable = True, n_{{K_*}} = {d_deg}, k_{{K_*}} = 1)."
                ),
            })
            return cyc_res
        n_k_star = int(cap_info["n_K_star"])
        k_conj_star = int(cap_info["k_K_star"])
        quad_disc = cap_info["quad_disc"]
        g_ftilde = int(cap_info["galois_closure_degree"])
        s_kum = int(cap_info["kummer_2adic_exponent_s"])
        f0_deg = int(cap_info["maximal_totally_real_subfield_degree"])
        r1 = 2 if (d_deg % 2 == 0 and rad_a > 0) else (1 if d_deg % 2 == 1 else 0)
        r2 = (d_deg - r1) // 2

        is_abelian_cm = bool(
            d_deg >= 4
            and rad_a < 0
            and r1 == 0
            and g_ftilde == d_deg
            and n_k_star == d_deg
            and k_conj_star == 1
            and f0_deg * 2 == d_deg
        )
        if is_abelian_cm:
            b0_val = int(cap_info["b0_radical_base"])
            s_pos = abs(_signed_squarefree_part(b0_val))
            s_odd = (s_pos // 2) if (s_pos % 2 == 0) else s_pos
            two_factor = 2 if (d_deg == 4 and s_pos % 2 == 0) else d_deg
            mtr_cm = max(1, s_odd)
            mtr_real = s_odd if (d_deg == 4 and s_pos % 2 == 0) else (2 * s_odd)
            fac_n_real = prime_factorization(f0_deg)
            steps_bot_cm: List[int] = []
            for p_s in sorted(fac_n_real.keys(), reverse=True):
                steps_bot_cm.extend([p_s] * fac_n_real[p_s])
            q_max_cm = steps_bot_cm[0] if steps_bot_cm else 1
            old_iv_dps, old_mp_dps = iv.dps, mp.dps
            try:
                iv.dps = 60
                mp.dps = 60
                rd_cm_iv = iv.mpf(two_factor) * iv.sqrt(iv.mpf(s_odd))
                rd_cm_ub = _iv_ceil_decimals(rd_cm_iv, 6)
                kron_cm_ub = _iv_ceil_decimals(iv.sqrt(iv.mpf(mtr_real)), 6)
            finally:
                iv.dps, mp.dps = old_iv_dps, old_mp_dps
            t0_cert_cm = certify_radial_banaszczyk_t0_iv(d_deg)
            return {
                "family_kind": "radical",
                "degree_n": d_deg,
                "real_degree_N": f0_deg,
                "maximal_totally_real_subfield_degree": f0_deg,
                "radicand_a": rad_a,
                "cyclotomic_quadratic_intersection_disc": quad_disc,
                "galois_closure_degree": g_ftilde,
                "kummer_2adic_exponent_s": s_kum,
                "is_cyclotomic_isomorphic": False,
                "is_abelian_cm": True,
                "signature_r1_r2": [0, r2],
                "m_tr_real_O_E": mtr_real,
                "m_tr_cm_O_K": mtr_cm,
                "kronecker_basis_cond_ub": kron_cm_ub,
                "ntru_parseval_cond_ub": kron_cm_ub,
                "rd_F_ub": rd_cm_ub,
                "rd_K_ub": rd_cm_ub,
                "tower_steps_bottom_up": steps_bot_cm,
                "q_max": q_max_cm,
                "delta_step": 2 * q_max_cm,
                "f_step": q_max_cm * (2 * q_max_cm - 1),
                "t0_can_ub": _ceil_float_decimals(t0_cert_cm["t0_can_ub"], 6),
                "log2_t0_can_ub": _ceil_float_decimals(t0_cert_cm["log2_t0_can_ub"], 6),
                "part23_applicable": False,
                "part23_applicability_status": "unknown",
                "part4_qp_applicable": True,
                "n_K_star": d_deg,
                "k_K_star": 1,
                "reason": (
                    f"F = Q(({rad_a})^(1/{d_deg})) = Q(sqrt({s_pos}) * zeta_{2 * d_deg}) is a non-cyclotomic abelian CM field "
                    f"of degree {d_deg} over its maximal totally real Galois subfield F_0 of degree {f0_deg} "
                    f"(Part 4 Ideal-SVP applicable [Proved], rd_F <= {rd_cm_ub}, n_{{K_*}} = {d_deg}, k_{{K_*}} = 1; "
                    f"Part 2/3 module-decoding status is unknown pending non-cyclotomic Remark 23.10 Lemma 23.1(c),(e) "
                    f"unit-regulator clearing and Construction 24.6 split-prime bounds)."
                ),
            }

        old_iv_dps, old_mp_dps = iv.dps, mp.dps
        try:
            iv.dps = 60
            mp.dps = 60
            rd_f_iv = iv.mpf(d_deg) * (iv.mpf(max(2, abs(rad_a))) ** (iv.mpf(d_deg - 1) / iv.mpf(d_deg)))
            if bool(rd_f_iv.b > iv.mpf(sys.float_info.max).a):
                raise _ParamTypeError(
                    f"Radical root-discriminant bound exceeds finite IEEE-754 binary64 range for (d={d_deg}, radicand_a={_brief_repr(rad_a)})"
                )
            rd_f_ub = _iv_ceil_decimals(rd_f_iv, 4)
        finally:
            iv.dps, mp.dps = old_iv_dps, old_mp_dps
        if f0_deg == 1:
            f0_desc = "Q (degree 1)"
        elif f0_deg == 2 and rad_a > 0 and (d_deg % 2 == 0):
            f0_desc = f"Q(sqrt({_signed_squarefree_part(rad_a)})) (degree 2)"
        else:
            f0_desc = f"F_0 of degree {f0_deg}"
        cyc_note = (
            f" (Kummer 2-adic exponent s = {s_kum}, |Gal(F_tilde/Q)| = {g_ftilde})"
            if s_kum >= 1
            else f" (|Gal(F_tilde/Q)| = {g_ftilde})"
        )
        return {
            "family_kind": "radical",
            "degree_n": d_deg,
            "maximal_totally_real_subfield_degree": f0_deg,
            "radicand_a": rad_a,
            "cyclotomic_quadratic_intersection_disc": quad_disc,
            "galois_closure_degree": g_ftilde,
            "kummer_2adic_exponent_s": s_kum,
            "is_cyclotomic_isomorphic": False,
            "is_abelian_cm": False,
            "signature_r1_r2": [r1, r2],
            "part23_applicable": False,
            "part4_qp_applicable": True,
            "n_K_star": n_k_star,
            "k_K_star": k_conj_star,
            "rd_F_ub": rd_f_ub,
            "reason": (
                f"F = Q(({rad_a})^(1/{d_deg})) has signature ({r1}, {r2}) and maximal totally real subfield {f0_desc} "
                f"(neither totally real nor a CM field over F_0 for d = {d_deg}, blocking Part 2/3), while Proposition 30.5 embeds F{cyc_note} into a minimal "
                f"conjugation-closed overfield K_* of polynomial degree n_{{K_*}} = {n_k_star} <= {d_deg * euler_phi(d_deg)} with k_{{K_*}} = {k_conj_star}."
            ),
        }

    if fam in ("abelian_real", "abelian_real_multiquadratic", "totally_real_galois"):
        n_deg = _safe_int(params.get("n", params.get("degree_n", 256)), "n")
        _require(n_deg >= 4, f"Totally real degree n must be >= 4, got {n_deg}")
        fac_n = prime_factorization(n_deg)
        steps_bot: List[int] = []
        for p_s in sorted(fac_n.keys(), reverse=True):
            steps_bot.extend([p_s] * fac_n[p_s])
        q_max = steps_bot[0] if steps_bot else 1
        rd_e_raw = params.get("rd_E", params.get("rd_K", n_deg))
        rd_e_frac = _safe_fraction(rd_e_raw, "rd_E")
        _require(rd_e_frac >= Fraction(1, 1), f"Root discriminant rd_E must be >= 1.0, got {rd_e_raw!r}")
        rd_e_ceil = _ceil_exact_rational(rd_e_frac)
        t0_base = certify_radial_banaszczyk_t0_iv(max(4, 2 * ((n_deg + 1) // 2)))
        old_iv_dps, old_mp_dps = iv.dps, mp.dps
        try:
            iv.dps = 60
            mp.dps = 60
            # Banaszczyk dual smoothing / Minkowski determinant defect over O_E scales with rd_E = |Delta_E|^{1/n}:
            rd_e_iv = _exact_scalar_to_iv(rd_e_frac, "rd_E")
            max_bin64_iv = iv.mpf(sys.float_info.max)
            if bool(rd_e_iv.b > max_bin64_iv.a):
                raise _ParamTypeError(
                    f"Parameter 'rd_E' exceeds finite IEEE-754 binary64 range, got {_brief_repr(rd_e_raw)}"
                )
            rd_e = _iv_upper_float(rd_e_iv)
            t0_e_iv = _exact_scalar_to_iv(t0_base["t0_can_ub"], "t0_can_ub") * rd_e_iv
            if bool(t0_e_iv.b > max_bin64_iv.a):
                raise _ParamTypeError(
                    f"Scaled Banaszczyk product t0_can(n={n_deg}) * rd_E exceeds finite IEEE-754 binary64 range, got rd_E={_brief_repr(rd_e_raw)}"
                )
            t0_e_ub = _iv_upper_float(t0_e_iv)
            log2_t0_e_ub = _iv_upper_float(_iv_log2(t0_e_iv))
        finally:
            iv.dps, mp.dps = old_iv_dps, old_mp_dps
        mtr_e = _safe_int(params["m_tr_real_O_E"], "m_tr_real_O_E") if "m_tr_real_O_E" in params else max(2, min(1 << 30, rd_e_ceil))
        return {
            "family_kind": "abelian_real",
            "degree_n": n_deg,
            "real_degree_N": n_deg,
            "m_tr_real_O_E": mtr_e,
            "tower_steps_bottom_up": steps_bot,
            "q_max": q_max,
            "delta_step": 2 * q_max,
            "f_step": q_max * (2 * q_max - 1),
            "rd_E": rd_e,
            "t0_can_ub": t0_e_ub,
            "log2_t0_can_ub": log2_t0_e_ub,
            "part23_applicable": False,
            "part23_applicability_status": "unknown",
            "part4_qp_applicable": True,
        }

    if fam in (
        "cyclotomic",
        "general_cyclotomic",
        "prime_power_cyclotomic",
        "composite_cyclotomic",
        "power_of_two_cyclotomic",
        "cyclotomic_2n",
        "prime_cyclotomic_quotient",
    ):
        is_prime_quotient = (fam == "prime_cyclotomic_quotient")
        if "conductor_m" in params or "m_conductor" in params or "cyclotomic_conductor" in params:
            m_raw = _safe_int(params.get("conductor_m", params.get("m_conductor", params.get("cyclotomic_conductor"))), "conductor_m")
        elif fam in ("power_of_two_cyclotomic", "cyclotomic_2n"):
            n_in = _safe_int(params.get("n", params.get("N", 256)), "n")
            _require(n_in >= 4 and (n_in & (n_in - 1)) == 0, f"Power-of-two cyclotomic degree n must be 2^r >= 4, got {n_in}")
            m_raw = 2 * n_in
        elif is_prime_quotient:
            p_in = _safe_int(params.get("p", params.get("n", 509)), "p")
            _require(is_prime(p_in) and p_in >= 5, f"Prime cyclotomic p must be prime >= 5, got {p_in}")
            m_raw = p_in
        else:
            raise ValueError("Cyclotomic specification requires 'conductor_m' (or 'n' for power_of_two_cyclotomic)")

        m_can = canonicalize_cyclotomic_conductor(m_raw)
        n_deg = euler_phi(m_can)
        _require(n_deg >= 4 and n_deg % 2 == 0, f"Cyclotomic conductor m={m_raw} (canonical {m_can}) has phi(m)={n_deg} < 4")
        n_real = n_deg // 2

        fac_m = prime_factorization(m_can)
        fac_n_real = prime_factorization(n_real)
        steps_bot = []
        for p_s in sorted(fac_n_real.keys(), reverse=True):
            steps_bot.extend([p_s] * fac_n_real[p_s])
        q_max = steps_bot[0] if steps_bot else 1

        old_iv_dps, old_mp_dps = iv.dps, mp.dps
        try:
            iv.dps = 60
            mp.dps = 60
            rd_iv = iv.mpf(m_can)
            rad_odd = 1
            for p_f in fac_m.keys():
                rd_iv = rd_iv * (iv.mpf(p_f) ** (-iv.mpf(1) / iv.mpf(p_f - 1)))
                if p_f % 2 == 1:
                    rad_odd *= p_f
            rd_k_ub = _iv_ceil_decimals(rd_iv, 6)
            # For prime conductor `p`, exact Parseval on Z/pZ gives `(1/(p-1)) sum_{j=1}^{p-1} |f(zeta_p^j)|^2 <= (p/(p-1)) ||f||_2^2`:
            if len(fac_m) == 1 and m_can in fac_m and fac_m[m_can] == 1 and m_can % 2 == 1:
                ntru_parseval_cond_ub = _iv_ceil_decimals(iv.sqrt(iv.mpf(m_can) / iv.mpf(m_can - 1)), 6)
            else:
                ntru_parseval_cond_ub = _iv_ceil_decimals(iv.sqrt(iv.mpf(rad_odd)), 6)
            kron_cond_ub = _iv_ceil_decimals(iv.sqrt(iv.mpf(rad_odd)), 6)
        finally:
            iv.dps, mp.dps = old_iv_dps, old_mp_dps

        t0_cert = certify_radial_banaszczyk_t0_iv(n_deg)
        is_pow2_cyc = bool(m_can >= 8 and (m_can & (m_can - 1)) == 0)
        return {
            "family_kind": "cyclotomic",
            "conductor_m_input": m_raw,
            "conductor_m_canonical": m_can,
            "is_power_of_two_cyclotomic": is_pow2_cyc,
            "was_2_parallel_m_canonicalized": (m_raw != m_can),
            "is_prime_cyclotomic_quotient": bool(is_prime_quotient or (len(fac_m) == 1 and m_can in fac_m and fac_m[m_can] == 1 and m_can % 2 == 1)),
            "degree_n": n_deg,
            "real_degree_N": n_real,
            "m_tr_real_O_E": exact_codifferent_m_tr_real_cyclotomic(m_can),
            "m_tr_cm_O_K": exact_codifferent_m_tr_cm_cyclotomic(m_can),
            "kronecker_basis_cond_ub": kron_cond_ub,
            "ntru_parseval_cond_ub": ntru_parseval_cond_ub,
            "rd_K_ub": rd_k_ub,
            "tower_steps_bottom_up": steps_bot,
            "q_max": q_max,
            "delta_step": 2 * q_max,
            "f_step": q_max * (2 * q_max - 1),
            "construction_24_6_min_prime_norm_q_p": minimal_degree1_prime_norm_cyclotomic_real(m_can),
            "t0_can_ub": _ceil_float_decimals(t0_cert["t0_can_ub"], 6),
            "log2_t0_can_ub": _ceil_float_decimals(t0_cert["log2_t0_can_ub"], 6),
            "part23_applicable": True,
            "part23_applicability_status": "applicable",
            "part4_qp_applicable": True,
        }

    return {
        "family_kind": "unknown",
        "part23_applicable": False,
        "part4_qp_applicable": False,
        "reason": f"Unrecognized number-field or ring family {fam!r}.",
    }


# =============================================================================
# 3. 60-Digit Outward `mpmath.iv` General-Tower Part 3 & Part 4 Cost Engines
# =============================================================================


def _solve_real_or_cm_bootstrap_iv(
    n_places: int,
    rank_param: int,
    *,
    is_cm_bishape: bool,
    eta_denom: int,
    ln_a0_iv: Any,
    m_tr_mult: int = 1,
    dyadic_richardson: bool = True,
    beta_input: Optional[int] = None,
    beta_coord_bits: int = 64,
) -> Dict[str, Any]:
    """
    60-digit outward `mpmath.iv` Stage-1 + Stage-2 Part-3 `SquareRoot` bootstrap upper bound
    delegating directly to the full 45-term `c_series` + uniform-`D` adaptive KKT certifiers in
    `part3_bootstrap_iv`:
      - `is_cm_bishape=False`: `[Proved]` real Schur shapes of `E`-rank `delta = max(3, rank_param)`,
      - `is_cm_bishape=True`: `[Conditional]` conjugate-invariant CM bi-shapes of `K`-rank `k = rank_param`.
    """
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = 60
    mp.dps = 60
    try:
        n_pl = max(1, int(n_places))
        eta_q = Fraction(1, max(2, int(eta_denom)))
        ln_a0_iv_mpf = _exact_scalar_to_iv(ln_a0_iv, "ln_a0_iv")
        ln_a0_exact_ub = Decimal(format_iv_ub_decimal(ln_a0_iv_mpf, sig_digits=65))
        ln_a0_hi = _iv_upper_float(ln_a0_iv_mpf)
        mtr_eff = max(1, int(m_tr_mult))

        if is_cm_bishape:
            k_eff = max(2, int(rank_param))
            b_eff = (
                int(beta_input)
                if beta_input is not None
                else part3_bootstrap_iv.default_cm_c2_beta_ub(
                    max(4, 2 * n_pl), k_eff, coord_bits=beta_coord_bits, eta_q=eta_q
                )
            )
            prv = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                max(4, 2 * n_pl),
                k_eff,
                dyadic_richardson=dyadic_richardson,
                multiscale_adaptive=True,
                beta_input=b_eff,
                J_planted=1,
                n_places_override=n_pl,
                eta_override=eta_q,
                ln_a0_override_f=ln_a0_exact_ub,
                m_tr_mult=mtr_eff,
                skip_inner_ranktwo=True,
            )
            heur = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
                max(4, 2 * n_pl),
                k_eff,
                ell=2,
                a0_model="without_bkz_ell2",
                dyadic_richardson=dyadic_richardson,
                multiscale_adaptive=True,
                beta_input=b_eff,
                J_planted=1,
                n_places_override=n_pl,
                eta_override=float(eta_q),
                ln_a0_override_f=ln_a0_hi,
                m_tr_mult=mtr_eff,
                skip_inner_ranktwo=True,
            )
        else:
            d_eff = max(3, int(rank_param))
            b_eff = (
                int(beta_input)
                if beta_input is not None
                else part3_bootstrap_iv.default_real_on_c2_beta_ub(
                    n_pl, d_eff, coord_bits=beta_coord_bits, eta_q=eta_q
                )
            )
            prv = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                max(4, 2 * n_pl),
                d_eff,
                dyadic_richardson=dyadic_richardson,
                multiscale_adaptive=True,
                rational_det_basis=True,
                eta_override=eta_q,
                beta_input=b_eff,
                J_planted=1,
                n_places_override=n_pl,
                ln_a0_override_f=ln_a0_exact_ub,
                m_tr_mult=mtr_eff,
                skip_inner_ranktwo=True,
            )
            heur = part3_bootstrap_iv.solve_on_h1_h4_inner(
                max(4, 2 * n_pl),
                d_eff,
                dyadic_richardson=dyadic_richardson,
                multiscale_adaptive=True,
                eta_override=float(eta_q),
                n_places_override=n_pl,
                ln_a0_override_f=ln_a0_hi,
                m_tr_mult=mtr_eff,
            )

        log2_e2e_ub = float(prv["log2_outer_only_e2e_gates_ub"])
        log2_e2e_iv = iv.mpf(prv["log2_outer_only_e2e_gates_ub_dec"])
        log2_copies_iv = iv.mpf(prv["log2_outer_only_e2e_copies_ub_dec"])
        log2_visits_iv = iv.mpf(prv["log2_total_visits_ub_dec"])
        c1_iv = iv.mpf(prv["c1_ub_dec"])
        return {
            "f_roots": int(prv["fdim"]),
            "tau": int(prv["tau"]),
            "beta_input_c2_ub": int(prv["beta_input_c2_bits"]),
            "log2_r_int": int(prv["log2_r_int"]),
            "log2_e2k_int": int(prv["log2_e2k_int"]),
            "c1_ub": float(prv["c1_ub"]),
            "c1_iv": c1_iv,
            "log2_D_ub": float(prv["log2_D_stage1_max_ub"]),
            "log2_M_all_ub": float(prv["log2_M_peak_ub"]),
            "two_log2_M_sq_ub": float(prv["two_log2_M_sq_ub"]),
            "log2_total_visits_ub": float(prv["log2_total_visits_ub"]),
            "log2_visits_iv": log2_visits_iv,
            "log2_copies_iv": log2_copies_iv,
            "log2_e2e_gates_ub": log2_e2e_ub,
            "log2_e2e_iv": log2_e2e_iv,
            "log2_e2e_conditioned_babai_gates": float(heur["log2_e2e_gates"]),
            "log2_conditioned_babai_visits": float(heur["log2_total_visits"]),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def evaluate_tower_part3_iv(
    nf_info: Dict[str, Any],
    rank_top: int,
    *,
    is_cm_top: bool = False,
    top_coord_bits: int = 64,
    top_beta_input: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate the complete `Part 3 + Part 5` 60-digit outward `mpmath.iv` subroutine gate upper bound
    across BOTH the top-level `Approx` call (`real Schur over O_E when is_cm_top=False` or conditional
    `CM bi-shape over O_K when is_cm_top=True`) AND every step `E_{r} subset E_{r+1}` of the optimal
    Sylow bottom-heavy `RankTwo` tower (`propagating cur_ln_a0 bottom-up via componentwise _ivmax and
    propagating Definition C.2 beta_input top-down from each parent level's certified shear log2_r_int`),
    weighted by exact `Lemma 23.3` cumulative outer visit counts `I_top * prod_{j > r} I_j`.
    """
    n_deg_chk = int(nf_info.get("degree_n", 0))
    m_can_chk = int(nf_info.get("conductor_m_canonical", 0))
    is_pow2_cyc = (m_can_chk >= 8 and (m_can_chk & (m_can_chk - 1)) == 0)
    if is_cm_top and is_pow2_cyc and int(nf_info.get("q_max", 0)) == 2 and n_deg_chk >= 4 and (n_deg_chk & (n_deg_chk - 1)) == 0:
        b_top_pow2 = (
            int(top_beta_input)
            if top_beta_input is not None
            else part3_bootstrap_iv.default_cm_c2_beta_ub(n_deg_chk, rank_top, coord_bits=top_coord_bits)
        )
        cd = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(n_deg_chk, rank_top, beta_input=b_top_pow2)
        hd = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
            n_deg_chk, rank_top, ell=2, a0_model="without_bkz_ell2", beta_input=b_top_pow2
        )
        old_iv_dya, old_mp_dya = iv.dps, mp.dps
        try:
            iv.dps = 60
            mp.dps = 60
            # Reconstruct genuine per-step dyadic `Construction 23.4` `RankTwo` tower records
            # (`ordered bottom-up 1..L, never a synthetic collapsed record with log2_M_all_ub == 0`):
            top_down_dya: List[Dict[str, Any]] = []
            cur_N_dya = n_deg_chk // 2
            rho_cur_dya = int(cd["log2_r_int"])
            cum_mult_dya_iv = iv.mpf(cd["log2_total_visits_ub_dec"]) + _iv_log2(iv.mpf(max(2, max(1, cur_N_dya).bit_length())))
            for _lvl_dya in range(64):
                if cur_N_dya < 2:
                    break
                base_N_dya = cur_N_dya // 2
                beta_dya_step = part3_bootstrap_iv.bound_ranktwo_dyadic_approx_c2(
                    cur_N_dya, rho_cur_dya, eta_q=Fraction(1, 1)
                )
                rk_dya_st = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                    max(4, cur_N_dya),
                    4,
                    dyadic_richardson=True,
                    multiscale_adaptive=True,
                    rational_det_basis=True,
                    eta_override=Fraction(1, 1),
                    beta_input=beta_dya_step,
                    J_planted=1,
                    n_places_override=base_N_dya,
                    skip_inner_ranktwo=True,
                )
                st_single_iv = iv.mpf(rk_dya_st["log2_outer_only_e2e_gates_ub_dec"])
                st_single_ub = float(Decimal(rk_dya_st["log2_outer_only_e2e_gates_ub_dec2"]))
                top_down_dya.append({
                    "base_degree_N": base_N_dya,
                    "child_degree_N": cur_N_dya,
                    "step_degree_d": 2,
                    "weyl_rank_delta": 4,
                    "positive_roots_f_step": int(rk_dya_st["fdim"]),
                    "beta_input_c2_ub": int(rk_dya_st["beta_input_c2_bits"]),
                    "log2_D_ub": _ceil_float_decimals(float(rk_dya_st["log2_D_stage1_max_ub"]), 2),
                    "log2_M_all_ub": _ceil_float_decimals(float(rk_dya_st["log2_M_peak_ub"]), 2),
                    "log2_total_visits_ub": _ceil_float_decimals(float(rk_dya_st["log2_total_visits_ub"]), 2),
                    "log2_single_call_gates_ub": st_single_ub,
                    "log2_e2e_gates_ub": st_single_ub,
                    "log2_cumulative_calls_ub": _iv_ceil_decimals(cum_mult_dya_iv, 2),
                    "log2_weighted_e2e_gates_ub": _iv_ceil_decimals(st_single_iv + cum_mult_dya_iv, 2),
                })
                rho_cur_dya = int(rk_dya_st["log2_r_int"])
                cum_mult_dya_iv = (
                    cum_mult_dya_iv
                    + iv.mpf(rk_dya_st["log2_total_visits_ub_dec"])
                    + _iv_log2(iv.mpf(max(2, max(1, base_N_dya).bit_length())))
                )
                cur_N_dya = base_N_dya
            top_down_dya.reverse()
            dya_step_records: List[Dict[str, Any]] = []
            for idx_bu, rec_bu in enumerate(top_down_dya, start=1):
                dya_step_records.append({"step_index_bottom_up": idx_bu, **rec_bu})
        finally:
            iv.dps, mp.dps = old_iv_dya, old_mp_dya

        max_dya_weighted = max(
            (float(r["log2_weighted_e2e_gates_ub"]) for r in dya_step_records),
            default=0.0,
        )
        agg_inner_ub = _ceil_float_decimals(float(cd["log2_ranktwo_inner_e2e_gates_ub"]), 2)
        return {
            "top_level": {
                "is_cm_bishape": True,
                "rank_top": rank_top,
                "positive_roots_f_top": rank_top * (rank_top - 1),
                "beta_input_c2_ub": int(cd["beta_input_c2_bits"]),
                "log2_D_ub": _ceil_float_decimals(float(cd["log2_D_stage1_max_ub"]), 2),
                "log2_M_all_ub": _ceil_float_decimals(float(cd["log2_M_peak_ub"]), 2),
                "log2_total_visits_ub": _ceil_float_decimals(float(cd["log2_total_visits_ub"]), 2),
                "log2_e2e_gates_ub": float(Decimal(cd["log2_outer_only_e2e_gates_ub_dec2"])),
            },
            "ranktwo_tower_steps": dya_step_records,
            "ranktwo_subtree_aggregate": {
                "num_dyadic_steps": len(dya_step_records),
                "top_inner_subtree_single_visit_log2_e2e_gates_ub": agg_inner_ub,
                "max_weighted_step_log2_e2e_gates_ub": max_dya_weighted,
            },
            "max_ranktwo_step_log2_gates_ub": max(agg_inner_ub, max_dya_weighted),
            "ranktwo_dominates_top_level": bool(cd["ranktwo_dominates_outer"]),
            "total_subroutine_log2_gates_ub": float(Decimal(cd["log2_e2e_gates_ub_dec2"])),
            "total_subroutine_log2_gates_ub_dec": cd["log2_e2e_gates_ub_dec"],
            "total_subroutine_log2_gates_ub_dec2": cd["log2_e2e_gates_ub_dec2"],
            "total_subroutine_log2_copies_ub": float(Decimal(cd["log2_e2e_copies_ub_dec2"])),
            "total_subroutine_log2_copies_ub_dec": cd["log2_e2e_copies_ub_dec"],
            "tower_inner_cb_gates_per_top_visit": float(hd["inner_quantum_gates_log2"]),
            "heuristic_without_bkz_log2_gates": _est_decimals(float(hd["log2_e2e_gates"]), 2),
        }

    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    try:
        iv.dps = 60
        mp.dps = 60
        steps: List[int] = list(nf_info.get("tower_steps_bottom_up", []))
        n_real = int(nf_info.get("real_degree_N", 1))
        m_tr_e = int(nf_info.get("m_tr_real_O_E", 2))
        m_tr_k = int(nf_info.get("m_tr_cm_O_K", 1))
        min_qp = max(2, int(nf_info.get("construction_24_6_min_prime_norm_q_p", 2)))
        qp_ln_extra = iv.log(iv.mpf(min_qp)) if (not is_pow2_cyc and min_qp > 2) else iv.mpf(0)

        # Pass 1 (bottom-up): certify `cur_ln_a0` across all tower steps (`c_1`, `log2_M`, and `log2_r_int`
        # are independent of `beta_input` by Remark 23.7), combining `prop23_ln_a0` and `poly_ln_a0`
        # via outward componentwise `_ivmax`.
        cur_n_base = 1
        cur_ln_a0 = iv.log(iv.mpf(6)) + qp_ln_extra
        pass1_inputs: List[Tuple[int, int, int, Any]] = []

        for d_step in steps:
            n_child = cur_n_base * d_step
            delta_step = 2 * d_step
            pass1_inputs.append((cur_n_base, n_child, d_step, cur_ln_a0))
            st_p1 = _solve_real_or_cm_bootstrap_iv(
                cur_n_base,
                delta_step,
                is_cm_bishape=False,
                eta_denom=2 * n_child,
                ln_a0_iv=cur_ln_a0,
                m_tr_mult=(1 if cur_n_base == 1 else m_tr_e),
                dyadic_richardson=True,
            )
            poly_ln_a0 = iv.log(iv.mpf(64) * (iv.mpf(n_child) ** 3) * iv.mpf(d_step ** 2)) + qp_ln_extra
            prop23_ln_a0 = iv.mpf("0.1875") + st_p1["c1_iv"] + qp_ln_extra
            cur_ln_a0 = _ivmax(prop23_ln_a0, poly_ln_a0)
            cur_n_base = n_child

        top_eta_q = Fraction(1, 2 * max(1, n_real))
        if top_beta_input is not None:
            b_top_eff = int(top_beta_input)
        elif is_cm_top:
            b_top_eff = part3_bootstrap_iv.default_cm_c2_beta_ub(
                max(4, 2 * n_real), max(2, int(rank_top)), coord_bits=top_coord_bits, eta_q=top_eta_q
            )
        else:
            b_top_eff = part3_bootstrap_iv.default_real_on_c2_beta_ub(
                n_real, max(3, int(rank_top)), coord_bits=top_coord_bits, eta_q=top_eta_q
            )

        top_res = _solve_real_or_cm_bootstrap_iv(
            n_real,
            rank_top,
            is_cm_bishape=is_cm_top,
            eta_denom=2 * n_real,
            ln_a0_iv=cur_ln_a0,
            m_tr_mult=(m_tr_k if is_cm_top else max(1, m_tr_e)),
            dyadic_richardson=True,
            beta_input=b_top_eff,
        )

        # Pass 2 (top-down): propagate each parent level's certified shear `rho_parent = log2_r_int`
        # into the child step's `Definition C.2` total bit-length `beta_step` (charging exact reduced
        # `<eta_step>_{C.2}` bits for `eta_step = 1 / (2 * child_n) = 1 / (2 * m * d)`) before summing Lemma 23.3 visits.
        num_steps = len(steps)
        pass2_results: List[Optional[Dict[str, Any]]] = [None] * num_steps
        rho_parent = int(top_res["log2_r_int"])
        for step_idx in range(num_steps - 1, -1, -1):
            base_n, child_n, d_st, ln_a0_in = pass1_inputs[step_idx]
            eta_step_q = Fraction(1, 2 * max(1, child_n))
            if is_pow2_cyc and d_st == 2 and child_n == 2 * base_n and child_n >= 2:
                beta_step = part3_bootstrap_iv.bound_ranktwo_dyadic_approx_c2(
                    child_n, rho_parent, eta_q=eta_step_q
                )
            else:
                # Conditional Remark 23.10 general tower step Definition C.2 encoding envelope under
                # integral ideals `d_i = 1` (`HNF entry bit-length <= child_n * ceil(log_2(2*m)) + 2`),
                # common-cleared rational Gram coordinates (`<= 3*rho_parent + (2*child_n + 6)*ceil(log_2(2*m))
                # + 10*ceil(log_2(2*child_n)) + 36`), and exact reduced `<eta_step>_{C.2}`:
                log2_2m = (2 * max(3, m_can_chk)).bit_length()
                log2_2N1 = (2 * child_n).bit_length()
                ideal_c2_ub = (2 * d_st) * (1 + (base_n * base_n) * (child_n * log2_2m + 2))
                gram_c2_ub = (4 * d_st * child_n) * (
                    3 * rho_parent + (2 * child_n + 6) * log2_2m + 10 * log2_2N1 + 36
                )
                beta_step = ideal_c2_ub + gram_c2_ub + log2_2N1 + 3 + part3_bootstrap_iv.eta_c2_bits(eta_step_q)
            st_p2 = _solve_real_or_cm_bootstrap_iv(
                base_n,
                2 * d_st,
                is_cm_bishape=False,
                eta_denom=2 * child_n,
                ln_a0_iv=ln_a0_in,
                m_tr_mult=(1 if base_n == 1 else m_tr_e),
                dyadic_richardson=True,
                beta_input=beta_step,
            )
            pass2_results[step_idx] = st_p2
            rho_parent = int(st_p2["log2_r_int"])

        step_records: List[Dict[str, Any]] = []
        log2_step_gates_ivs: List[Any] = []
        log2_step_copies_ivs: List[Any] = []
        log2_step_visits_ivs: List[Any] = []
        log2_step_cb_gates: List[float] = []
        log2_step_cb_visits: List[float] = []

        for step_idx, (base_n, child_n, d_st, _) in enumerate(pass1_inputs):
            st_res = pass2_results[step_idx]
            _require(st_res is not None, f"Missing top-down propagation result at step {step_idx}")
            assert_st = st_res  # local typed alias (`0` ast.Assert)
            step_records.append({
                "step_index_bottom_up": step_idx + 1,
                "base_degree_N": base_n,
                "child_degree_N": child_n,
                "step_degree_d": d_st,
                "weyl_rank_delta": 2 * d_st,
                "positive_roots_f_step": assert_st["f_roots"],
                "beta_input_c2_ub": assert_st["beta_input_c2_ub"],
                "log2_D_ub": _ceil_float_decimals(assert_st["log2_D_ub"], 2),
                "log2_M_all_ub": _ceil_float_decimals(assert_st["log2_M_all_ub"], 2),
                "log2_total_visits_ub": _ceil_float_decimals(assert_st["log2_total_visits_ub"], 2),
                "log2_single_call_gates_ub": _iv_ceil_decimals(assert_st["log2_e2e_iv"], 2),
                "log2_e2e_gates_ub": _iv_ceil_decimals(assert_st["log2_e2e_iv"], 2),
            })
            log2_step_gates_ivs.append(assert_st["log2_e2e_iv"])
            log2_step_copies_ivs.append(assert_st["log2_copies_iv"])
            log2_step_visits_ivs.append(assert_st["log2_visits_iv"])
            log2_step_cb_gates.append(float(assert_st["log2_e2e_conditioned_babai_gates"]))
            log2_step_cb_visits.append(float(assert_st["log2_conditioned_babai_visits"]))

        # Lemma 23.3 outer visit multiplicities:
        # Step `r` (`0 <= r < L`, bottom-up) is invoked `I_top * prod_{j = r + 1}^{L - 1} I_j` times
        # (with `>= 2` recursive `Form` calls per level in `Construction 23.4`).
        num_steps = len(steps)
        weighted_gate_ivs: List[Any] = [top_res["log2_e2e_iv"]]
        weighted_copy_ivs: List[Any] = [top_res["log2_copies_iv"]]
        inner_per_top_visit_cb_terms: List[float] = []

        for r_idx in range(num_steps):
            # Cumulative visits BELOW top_res (`for one top-level RankTwo call`):
            sub_visits_iv = iv.mpf(0)
            sub_visits_cb = 0.0
            for j_above in range(r_idx + 1, num_steps):
                # Each higher RankTwo step `j_above` makes `>= 2` recursive Form calls per outer visit:
                sub_visits_iv = sub_visits_iv + log2_step_visits_ivs[j_above] + iv.mpf(1)
                sub_visits_cb += log2_step_cb_visits[j_above] + 1.0
            # Top-level RankTwo oracle call makes `>= 2` Form calls per top visit:
            cum_mult_iv = top_res["log2_visits_iv"] + iv.mpf(1) + sub_visits_iv
            step_records[r_idx]["log2_cumulative_calls_ub"] = _iv_ceil_decimals(cum_mult_iv, 2)
            step_records[r_idx]["log2_weighted_e2e_gates_ub"] = _iv_ceil_decimals(log2_step_gates_ivs[r_idx] + cum_mult_iv, 2)
            weighted_gate_ivs.append(log2_step_gates_ivs[r_idx] + cum_mult_iv)
            weighted_copy_ivs.append(log2_step_copies_ivs[r_idx] + cum_mult_iv)
            inner_per_top_visit_cb_terms.append(log2_step_cb_gates[r_idx] + 1.0 + sub_visits_cb)

        total_gates_iv = _iv_log2_sum(weighted_gate_ivs)
        total_copies_iv = _iv_log2_sum(weighted_copy_ivs)
        total_gates_ub = _iv_ceil_decimals(total_gates_iv, 2)
        total_copies_ub = _iv_ceil_decimals(total_copies_iv, 2)
        total_gates_dec = format_iv_ub_decimal(total_gates_iv, sig_digits=50)
        total_gates_dec2 = _iv_ceil_dec_str(total_gates_iv, 2)
        total_copies_dec = format_iv_ub_decimal(total_copies_iv, sig_digits=50)

        tower_inner_cb = part3_bootstrap_iv._log2_sum_float(inner_per_top_visit_cb_terms) if inner_per_top_visit_cb_terms else 0.0
        all_cb = [float(top_res["log2_e2e_conditioned_babai_gates"])]
        if inner_per_top_visit_cb_terms:
            all_cb.append(float(top_res["log2_conditioned_babai_visits"]) + tower_inner_cb)
        tot_cb_gates = _est_decimals(part3_bootstrap_iv._log2_sum_float(all_cb), 2)

        top_gates = _iv_ceil_decimals(top_res["log2_e2e_iv"], 2)
        max_ranktwo_gates = max((r["log2_weighted_e2e_gates_ub"] for r in step_records), default=0.0)
        ranktwo_dominates = max_ranktwo_gates > top_gates

        return {
            "top_level": {
                "is_cm_bishape": is_cm_top,
                "rank_top": rank_top,
                "positive_roots_f_top": top_res["f_roots"],
                "beta_input_c2_ub": int(top_res["beta_input_c2_ub"]),
                "log2_D_ub": _ceil_float_decimals(top_res["log2_D_ub"], 2),
                "log2_M_all_ub": _ceil_float_decimals(top_res["log2_M_all_ub"], 2),
                "log2_total_visits_ub": _ceil_float_decimals(top_res["log2_total_visits_ub"], 2),
                "log2_e2e_gates_ub": top_gates,
            },
            "ranktwo_tower_steps": step_records,
            "max_ranktwo_step_log2_gates_ub": max_ranktwo_gates,
            "ranktwo_dominates_top_level": ranktwo_dominates,
            "total_subroutine_log2_gates_ub": total_gates_ub,
            "total_subroutine_log2_gates_ub_dec": total_gates_dec,
            "total_subroutine_log2_gates_ub_dec2": total_gates_dec2,
            "total_subroutine_log2_copies_ub": total_copies_ub,
            "total_subroutine_log2_copies_ub_dec": total_copies_dec,
            "tower_inner_cb_gates_per_top_visit": tower_inner_cb,
            "heuristic_without_bkz_log2_gates": tot_cb_gates,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _estimate_bkz_primal_usvp(d_sec: int, log2_q: float, sigma_s: float, sigma_e: float) -> Tuple[int, float, float]:
    best_beta = max(40, d_sec)
    log2_ratio = math.log2(max(1e-9, sigma_e / max(1e-9, sigma_s)))
    for mult_pct in range(60, 280, 10):
        m_rows = max(32, (d_sec * mult_pct) // 100)
        d_tot = d_sec + m_rows + 1
        rhs = (float(m_rows) * log2_q + float(d_sec) * log2_ratio) / float(d_tot) - math.log2(max(1e-9, sigma_e))
        found = d_tot
        for beta in range(40, min(8192, d_tot) + 1):
            log2_d = math.log2(float(beta) / (2.0 * math.pi * math.e)) * float(beta) / float(2 * (beta - 1) ** 2)
            if 0.5 * math.log2(float(beta)) - float(2 * beta - d_tot - 1) * log2_d <= rhs:
                found = beta
                break
        if found < best_beta:
            best_beta = found
    return best_beta, _est_decimals(0.257 * float(best_beta), 2), _est_decimals(0.292 * float(best_beta), 2)


# =============================================================================
# 4. Schema v1.0 General-Field Query Evaluators (`module_lwe`, `ring_lwe_fhe`, `ideal_svp`, `ntru`, `code_based`, `falcon`)
# =============================================================================


def _make_unknown_or_inapplicable_v1(
    raw_spec: Dict[str, Any],
    *,
    fam: str,
    preset_id: str,
    params: Dict[str, Any],
    status: str,
    scope: str,
    reason: str,
    dom_sub: str,
    bkz_baselines: Optional[List[Dict[str, Any]]] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    clean_params = _sanitize_json_value(params)
    b_rows = list(bkz_baselines) if bkz_baselines else []
    comp_str = (
        f"Applicability status is '{status}' ({reason})"
        + (f"; BKZ baseline is {b_rows[0]['value']}." if b_rows else ".")
    )
    return _finalize_v1({
        "preset_id": preset_id,
        "problem_family": fam,
        "label": raw_spec.get("label") or f"Custom Query ({fam})",
        "input_model": raw_spec.get("input_model") or f"Custom {fam} number-field specification",
        "parameters": clean_params,
        "applicability_status": status,
        "applicability_scope": scope,
        "applicability_reason": reason,
        "dominant_subroutine": dom_sub,
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": b_rows,
        },
        "comparison_summary": comp_str,
        "notes": list(notes) if notes is not None else [f"See {SOURCE_MODULE_08}/NOTE.md for general number-field tower boundaries."],
    })


def evaluate_general_number_field_query(raw_spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate a general number-field / cyclotomic / radical / NTRU-Prime query across
    `module_lwe`, `ring_lwe_fhe`, `ideal_svp`, `ntru`, `code_based` (`Lee-KEM`), and `falcon`,
    returning a validated `schema_version = "1.0"` dictionary.
    """
    _require(isinstance(raw_spec, dict), "spec must be a dict")
    fam = str(raw_spec.get("problem_family", "unknown")).strip().lower()
    raw_params = raw_spec.get("parameters", {})
    if not isinstance(raw_params, dict):
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam or "unknown",
            preset_id=str(raw_spec.get("preset_id", "custom")),
            params={"raw_parameters": str(raw_params)},
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-4 general number-field extensions",
            reason="Field 'parameters' must be a JSON object/dict.",
            dom_sub="N/A (unknown: invalid parameters container)",
        )
    params = dict(raw_params)
    preset_id = str(raw_spec.get("preset_id", "custom"))

    try:
        ambig_log_q_re = re.compile(r"^(?:l[gn]|log(?:10)?)_q$")
        for src_map in (raw_spec, params):
            for k_chk, v_chk in src_map.items():
                if v_chk is not None and isinstance(k_chk, str) and ambig_log_q_re.match(k_chk):
                    raise _ParamTypeError(
                        f"Unsupported modulus bit-length parameter {k_chk!r}; use canonical 'log2_q' or 'q'"
                    )
        lq_candidates: List[Tuple[str, float]] = []
        for src_lbl, src_map in (("top-level", raw_spec), ("parameters", params)):
            if "log2_q" in src_map and src_map["log2_q"] is not None:
                lq_candidates.append((f"{src_lbl}.log2_q", _safe_float(src_map["log2_q"], "log2_q")))
        if lq_candidates:
            first_lbl, first_val = lq_candidates[0]
            first_q = Fraction(first_val)
            for other_lbl, other_val in lq_candidates[1:]:
                if Fraction(other_val) != first_q:
                    raise _ParamTypeError(
                        f"Conflicting 'log2_q' values ({first_lbl}={first_val!r} vs {other_lbl}={other_val!r})"
                    )
            params["log2_q"] = first_val
    except _ParamTypeError as exc:
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam or "unknown",
            preset_id=preset_id,
            params=params,
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-4 general number-field parameter validation",
            reason=f"Invalid or conflicting modulus bit-length parameter: {exc}",
            dom_sub="N/A (unknown: conflicting or invalid log2_q parameter)",
        )

    preset_norm = preset_id.strip().lower().replace("-", "").replace("_", "")
    scheme_norm = str(params.get("scheme", params.get("ntru_scheme", ""))).strip().lower().replace("-", "").replace("_", "")
    matched_ntru_key = scheme_norm if scheme_norm in NIST_NTRU_SCHEMES else (preset_norm if preset_norm in NIST_NTRU_SCHEMES else "")
    if matched_ntru_key:
        sch = NIST_NTRU_SCHEMES[matched_ntru_key]
        if fam in ("", "unknown"):
            fam = "ntru"
        params.setdefault("scheme", matched_ntru_key)
        params.setdefault("ring_family", "prime_cyclotomic_quotient")
        params.setdefault("p", sch["p"])
        if fam == "ntru":
            params.setdefault("q", sch["q"])
            if "secret_l2_norm" not in params and "sub_minkowski" not in params:
                params["secret_l2_norm"] = sch["secret_l2_norm"]

    supported_fams = {"ideal_svp", "module_lwe", "ring_lwe_fhe", "ntru", "code_based", "falcon"}
    if fam not in supported_fams:
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam or "unknown",
            preset_id=preset_id,
            params=params,
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-4 general number-field extensions",
            reason=f"Unsupported problem_family={fam!r}; expected one of {sorted(supported_fams)}.",
            dom_sub="N/A (unknown problem_family)",
        )

    try:
        nf = analyze_number_field_spec(params)
    except (_ParamTypeError, OverflowError) as exc:
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params=params,
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-4 general number-field extensions",
            reason=f"Invalid parameter type or non-finite value: {exc}",
            dom_sub="N/A (unknown: invalid parameter type/NaN/Inf)",
        )
    except ValueError as exc:
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params=params,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Parts 2-4 general number-field extensions",
            reason=str(exc),
            dom_sub="N/A (inapplicable: ring/field outside valid domain)",
        )

    kind = nf["family_kind"]

    if kind == "unknown":
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params=params,
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-4 general number-field extensions",
            reason=str(nf.get("reason", "Unrecognized ring/field family.")),
            dom_sub="N/A (unknown)",
        )

    # --- Family A: `ideal_svp` (`Part 4 Theorem 26.3 / 38.5` + `Proposition 30.5`) ---
    if fam == "ideal_svp":
        try:
            sw_isvp = _safe_bool(params.get("show_beta_sweep", False), "show_beta_sweep")
            if ("beta" in params and params["beta"] is not None) or ("bkz_beta" in params and params["bkz_beta"] is not None) or sw_isvp:
                return _make_unknown_or_inapplicable_v1(
                    raw_spec,
                    fam="ideal_svp",
                    preset_id=preset_id,
                    params=params,
                    status="unknown",
                    scope="Input parameter schema and finite-domain validation",
                    reason="Section 22 BKZ-beta Wishart form seeding ('beta' / 'bkz_beta' / 'show_beta_sweep') does not apply to Part 4/5 family 'ideal_svp'.",
                    dom_sub="N/A (unknown: unsupported Part-3 beta parameter on ideal_svp)",
                )
        except _ParamTypeError as exc:
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam="ideal_svp",
                preset_id=preset_id,
                params=params,
                status="unknown",
                scope="Input parameter schema and finite-domain validation",
                reason=f"Invalid parameter type or non-finite value: {exc}",
                dom_sub="N/A (unknown: invalid parameter type/NaN/Inf)",
            )
        if not bool(nf.get("part4_qp_applicable", False)):
            n_d = int(nf.get("degree_n", 761))
            is_red = bool(nf.get("reducible_polynomial", False))
            bkz_rows: List[Dict[str, Any]] = []
            if not is_red and n_d >= 4:
                beta_bkz = max(40, n_d // 4)
                cl21 = _est_decimals(0.257 * float(beta_bkz), 2)
                bkz_rows.append({
                    "algorithm_id": "bkz_ideal_svp_cl21",
                    "label": f"Direct lattice BKZ-{beta_bkz} ([CL21] 0.257 * beta)",
                    "evidence_tag": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21,
                    "blocksize_beta": beta_bkz,
                    "inner_subroutine_cost": "single_bkz_svp_sieve",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": f"field degree n = {n_d}",
                })
            dom_inapp = (
                "N/A (inapplicable: reducible defining polynomial over Q)"
                if is_red
                else "N/A (inapplicable: factorial overfield blowup n_{K_*} = p!)"
            )
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam="ideal_svp",
                preset_id=preset_id,
                params={**params, "field_analysis": nf},
                status="inapplicable",
                scope="Anthropic (Nov 2026) Part 4 Theorem 26.3 / Proposition 30.5 (irreducible number field with sub-factorial overfield degree)",
                reason=str(nf["reason"]),
                dom_sub=dom_inapp,
                bkz_baselines=bkz_rows,
                notes=[f"Verified in {SOURCE_MODULE_08}/NOTE.md."],
            )

        n_f = int(nf["degree_n"])
        if kind == "radical":
            n_work = int(nf["n_K_star"])
            k_conj = int(nf["k_K_star"])
            d_c = 2
            rd_val = float(nf["rd_F_ub"])
        elif kind == "abelian_real":
            n_work = n_f
            k_conj = 1
            d_c = 1
            rd_val = float(nf["rd_E"])
        else:
            n_work = n_f
            k_conj = 1
            d_c = 2
            rd_val = float(nf["rd_K_ub"])

        m_inner = max(16, n_work // d_c)
        ft_isvp = (
            "cyclotomic_power_of_two"
            if (kind == "cyclotomic" and int(nf.get("q_max", 0)) == 2 and (n_work & (n_work - 1)) == 0)
            else "cm_bounded_rd"
        )
        isvp_res = core_part5_iv.evaluate_ideal_svp_from_scratch(
            max(16, n_work),
            field_type=ft_isvp,
            k_conj=k_conj,
            d_c=d_c,
            rd_K=rd_val,
        )
        prv_dec_str = str(isvp_res["proved_gates_le_dec"])
        prv_g = _ceil_float_decimals(float(Decimal(prv_dec_str)), 2)
        heur_g = _est_decimals(float(isvp_res["heur_pure_q_gates"]), 2)
        gam_dec_str = str(isvp_res["log2_gamma_herm_proved_le_dec"])
        log2_gam_ub = _ceil_float_decimals(float(Decimal(gam_dec_str)), 2)
        log2_gam_h = float(isvp_res["log2_gamma_herm_heur"])
        if n_f == max(16, n_work):
            beta_eq = int(isvp_res["beta_eq_heur"])
            bkz_q = _est_decimals(float(isvp_res["bkz_eq_heur_cl21_gates"]), 2)
        else:
            beta_eq = 2
            if log2_gam_h < math.log2(1.0219) * float(max(1, n_f - 1)):
                beta_eq = max(2, n_f - 1)
                for b_c in range(20, max(20, n_f)):
                    log2_d = math.log2(core_part5_iv._gsa_rhf(b_c))
                    if float(n_f - 1) * log2_d <= log2_gam_h:
                        beta_eq = b_c
                        break
            ns_ops_f = _est_decimals(math.log2((float(max(4, n_f)) ** 3) * (float(max(4, n_f)) + 64.0)), 2)
            bkz_q = ns_ops_f if beta_eq < 36 else _est_decimals(0.257 * float(beta_eq) + math.log2(8.0 * float(max(4, n_f))), 2)
        scale_kind = "quasi_polynomial"

        return _finalize_v1({
            "preset_id": preset_id,
            "problem_family": "ideal_svp",
            "label": raw_spec.get("label") or f"Tensor-Free Ideal-SVP ({kind}, degree n = {n_f})",
            "input_model": raw_spec.get("input_model") or f"Fractional ideal I in degree-{n_f} {kind} number field",
            "parameters": {**params, "field_analysis": nf, "log2_gamma_herm_ub": log2_gam_ub, "log2_gamma_herm_ub_dec": gam_dec_str},
            "applicability_status": "applicable",
            "applicability_scope": (
                "Anthropic (Nov 2026) Part 4 Proposition 30.5 & Part 5 Theorem 38.5"
                if kind == "radical"
                else "Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5"
            ),
            "applicability_reason": str(nf.get("reason", f"{kind} field is Galois over a totally real subfield (working degree {n_work}, k = {k_conj}).")),
            "dominant_subroutine": f"Algorithm 30.3 squaring tree (rank {m_inner}, branching k = {k_conj}) + outer rank-{n_work} Step (b)",
            "estimates": {
                "complete_proved": [{
                    "algorithm_id": "proved_general_ideal_svp_iv",
                    "label": f"Outward-rounded mpmath.iv Theorem 38.5{' + Proposition 30.5' if kind == 'radical' else ''} (working degree {n_work})",
                    "evidence_tag": "[Proved]",
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": prv_g,
                    "value_dec": prv_dec_str,
                    "inner_subroutine_cost": f"Part 5 dual sampler on rank <= {n_work}",
                    "scaling_in_n": scale_kind,
                    "scaling_parameter": "field degree n (with polynomial root discriminant rd_F)",
                }],
                "withheld_pending_transfer": [],
                "complete_heuristic": [{
                    "algorithm_id": "heur_general_ideal_svp_conditioned_babai",
                    "label": "Conditioned Babai / Gaussian-heuristic Part-5 core on Algorithm 30.3 squaring tree",
                    "evidence_tag": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": heur_g,
                    "inner_subroutine_cost": f"Conditioned Babai Part-5 core on rank <= {n_work}",
                    "scaling_in_n": scale_kind,
                    "scaling_parameter": "field degree n (with polynomial root discriminant rd_F)",
                    "assumptions": ["Conditioned Babai / Gaussian-heuristic Part-5 collimation on Algorithm 30.3 squaring tree."],
                }],
                "bkz_baselines": [{
                    "algorithm_id": "bkz_same_hermite_cl21",
                    "label": f"Same-Hermite-factor {'LLL / ' if beta_eq <= 40 else ''}BKZ-{beta_eq} ([CL21])",
                    "evidence_tag": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": bkz_q,
                    "blocksize_beta": max(2, beta_eq),
                    "inner_subroutine_cost": "classical LLL or [CL21] quantum sieve",
                    "scaling_in_n": "polynomial" if beta_eq <= 40 else "exponential",
                    "scaling_parameter": "field degree n at matched polynomial Hermite factor",
                }],
            },
            "comparison_summary": (
                f"At degree n = {n_f} ({kind}), tensor-free bounds (<={prv_dec_str} proved, "
                f"{heur_g} heuristic) {'fall below' if heur_g < bkz_q else 'lie above'} same-Hermite-factor BKZ-{beta_eq} ({bkz_q})."
            ),
            "notes": [f"Achieves polynomial Hermite factor log_2(gamma_Herm) <= {gam_dec_str}; see {SOURCE_MODULE_08}/NOTE.md."],
        })

    # --- Families B/C/D/E: `module_lwe`, `ring_lwe_fhe`, `ntru`, `code_based`, `falcon` (`Part 2 + Part 3`) ---
    try:
        if "log2_q" in params and params["log2_q"] is not None:
            log2_q_in_raw = _safe_float(params["log2_q"], "log2_q")
        elif "q" in params and params["q"] is not None:
            q_tmp = _safe_int(params["q"], "q")
            if q_tmp < 2:
                raise _ParamTypeError(f"Modulus q must be >= 2, got {q_tmp}")
            log2_q_in_raw = math.log2(float(q_tmp))
        else:
            log2_q_in_raw = 13.6
        b_main = _safe_int(params["beta"], "beta") if ("beta" in params and params["beta"] is not None) else None
        b_alt = _safe_int(params["bkz_beta"], "bkz_beta") if ("bkz_beta" in params and params["bkz_beta"] is not None) else None
        if b_main is not None and b_alt is not None and b_main != b_alt:
            raise _ParamTypeError(f"Conflicting 'beta' ({b_main}) and 'bkz_beta' ({b_alt}) parameters")
        bkz_beta_req: Optional[int] = b_main if b_main is not None else b_alt
        if bkz_beta_req is not None and bkz_beta_req < 50:
            raise _ParamTypeError(f"Section 22 BKZ blocksize beta must be >= 50, got {bkz_beta_req}")
        show_sweep_req = _safe_bool(params.get("show_beta_sweep", False), "show_beta_sweep")
    except _ParamTypeError as exc:
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params=params,
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-3 module decoding",
            reason=f"Invalid parameter type or non-finite value: {exc}",
            dom_sub="N/A (unknown: invalid parameter type/NaN/Inf)",
        )

    p23_status = str(
        nf.get(
            "part23_applicability_status",
            "applicable" if bool(nf.get("part23_applicable", False)) else "inapplicable",
        )
    )
    if p23_status == "inapplicable":
        n_d = int(nf.get("degree_n", 512))
        is_red = bool(nf.get("reducible_polynomial", False))
        bkz_rows_b: List[Dict[str, Any]] = []
        if not is_red and n_d >= 4 and log2_q_in_raw > 1.0:
            beta_b, cl21_b, _ = _estimate_bkz_primal_usvp(n_d, float(log2_q_in_raw), 1.0, 1.0)
            bkz_rows_b.append({
                "algorithm_id": "bkz_primal_cl21",
                "label": f"Standard BKZ-{beta_b} ([CL21] 0.257 * beta)",
                "evidence_tag": "[Heuristic]",
                "direction": "estimate",
                "unit": "bkz_core_svp_proxy_log2",
                "value": cl21_b,
                "blocksize_beta": beta_b,
                "inner_subroutine_cost": "single_bkz_svp_sieve",
                "scaling_in_n": "exponential",
                "scaling_parameter": "ring degree n",
            })
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params={**params, "field_analysis": nf},
            status="inapplicable",
            scope="Anthropic (Nov 2026) Parts 2-3 totally real / CM subfield-tower module decoding",
            reason=str(nf["reason"]),
            dom_sub="N/A (inapplicable: no totally real / CM subfield tower)",
            bkz_baselines=bkz_rows_b,
            notes=[f"See {SOURCE_MODULE_08}/NOTE.md for Sylvester trace-signature and S_p Galois proofs."],
        )

    n_deg = int(nf["degree_n"])
    q_max = int(nf["q_max"])
    is_cm_field = (kind == "cyclotomic") or bool(nf.get("is_abelian_cm", False))
    mlwe_extra_params: Dict[str, Any] = {}
    kron_cond = float(nf.get("kronecker_basis_cond_ub", 1.0))
    ntru_cond = float(nf.get("ntru_parseval_cond_ub", kron_cond))
    t0_can = float(nf.get("t0_can_ub", certify_radial_banaszczyk_t0_iv(max(4, 2 * ((n_deg + 1) // 2)))["t0_can_ub"]))

    if fam == "falcon":
        try:
            q_mod = _safe_int(params.get("q", 12289), "q")
            if q_mod < 2:
                raise _ParamTypeError(f"Falcon modulus q must be >= 2, got {q_mod}")
            regime = str(params.get("key_regime", "standard_ntrugen")).strip().lower()
            if regime not in ("standard_ntrugen", "sub_minkowski_weak_key", "weak_key"):
                raise _ParamTypeError(
                    f"Unrecognized Falcon key_regime={regime!r}; expected 'standard_ntrugen' or 'weak_key' ('sub_minkowski_weak_key')."
                )
            old_iv_dps, old_mp_dps = iv.dps, mp.dps
            try:
                iv.dps = 60
                mp.dps = 60
                max_l2_iv = iv.sqrt(iv.mpf(q_mod)) / _exact_scalar_to_iv(ntru_cond, "ntru_cond")
                max_l2_admissible = _iv_floor_decimals(max_l2_iv, 4)
            finally:
                iv.dps, mp.dps = old_iv_dps, old_mp_dps
            if "secret_l2_norm" in params and params["secret_l2_norm"] is not None:
                secret_l2 = _safe_float(params["secret_l2_norm"], "secret_l2_norm")
            elif "norm_over_sqrt_q" in params and params["norm_over_sqrt_q"] is not None:
                norm_ratio = _safe_float(params["norm_over_sqrt_q"], "norm_over_sqrt_q")
                if norm_ratio <= 0.0:
                    raise _ParamTypeError(f"norm_over_sqrt_q must be > 0, got {norm_ratio}")
                secret_l2 = norm_ratio * math.sqrt(float(q_mod))
            elif regime in ("sub_minkowski_weak_key", "weak_key"):
                secret_l2 = 0.85 * max_l2_admissible
            else:
                secret_l2 = 1.17 * math.sqrt(float(q_mod))
            if secret_l2 <= 0.0:
                raise _ParamTypeError(f"secret_l2_norm must be > 0, got {secret_l2}")
        except _ParamTypeError as exc:
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam="falcon",
                preset_id=preset_id,
                params={**params, "field_analysis": nf},
                status="unknown",
                scope="Anthropic (Nov 2026) Part 2 Section 11 rank-2 Falcon module decoding",
                reason=str(exc),
                dom_sub="N/A (unknown: invalid Falcon parameter)",
            )

        k_star = 2
        beta_b = max(40, int(0.81 * float(n_deg)))
        cl21_b = _est_decimals(0.257 * float(beta_b), 2)
        if secret_l2 >= max_l2_admissible:
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam="falcon",
                preset_id=preset_id,
                params={**params, "field_analysis": nf, "max_admissible_l2_lb": max_l2_admissible},
                status="unknown",
                scope="Anthropic (Nov 2026) Part 2 Section 11 rank-2 Falcon module decoding",
                reason=(
                    f"Because Parseval and AM-GM give nd_R(R(f, g)) <= ||(f, g)||_2, the secret Euclidean norm "
                    f"||(f, g)||_2 = {secret_l2:.2f} >= sqrt(q) / kappa_Parseval = {max_l2_admissible:.2f} at q = {q_mod} "
                    "alone neither certifies nor refutes nd_R(R(f, g)) < sqrt(q) for Part 2's J = 1 planted-line "
                    "condition, while higher-J list decoding and alternative reductions remain unanalyzed."
                ),
                dom_sub="N/A (unknown: Euclidean norm alone neither certifies nor refutes nd_R(R(f, g)) < sqrt(q) at J = 1; higher-J / alternative reductions unanalyzed)",
                bkz_baselines=[{
                    "algorithm_id": "bkz_falcon_key_recovery_cl21",
                    "label": f"NTRU key-recovery BKZ-{beta_b} ([CL21] 0.257 * beta)",
                    "evidence_tag": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21_b,
                    "blocksize_beta": beta_b,
                    "inner_subroutine_cost": "single_bkz_svp_sieve",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "ring degree n",
                }],
                notes=["Pass key_regime = 'weak_key' (or 'sub_minkowski_weak_key', or norm_over_sqrt_q < 1 / kappa_Parseval) for the weak-key regime."],
            )
        log2_q_eff = math.log2(float(q_mod))

    elif fam in ("ntru", "code_based"):
        try:
            q_mod = _safe_int(params.get("q", 65521 if fam == "code_based" else 2048), "q")
            k_star = _safe_int(params.get("k_rank", 2), "k_rank")
            if q_mod < 2 or k_star < 2:
                raise _ParamTypeError(f"Expected q >= 2 and k_rank >= 2, got q={q_mod}, k_rank={k_star}")
            has_wk = ("weak_key" in params and params["weak_key"] is not None)
            has_sm = ("sub_minkowski" in params and params["sub_minkowski"] is not None)
            if has_wk and has_sm:
                wk_b = _safe_bool(params["weak_key"], "weak_key")
                sm_b = _safe_bool(params["sub_minkowski"], "sub_minkowski")
                if wk_b != sm_b:
                    raise _ParamTypeError(
                        f"Conflicting 'weak_key' ({wk_b}) and 'sub_minkowski' ({sm_b}) parameters"
                    )
            wk_explicit: Optional[bool] = (
                _safe_bool(params["weak_key"], "weak_key")
                if has_wk
                else (_safe_bool(params["sub_minkowski"], "sub_minkowski") if has_sm else None)
            )
            sub_mink = bool(wk_explicit) if wk_explicit is not None else (fam == "code_based")
            old_iv_dps, old_mp_dps = iv.dps, mp.dps
            try:
                iv.dps = 60
                mp.dps = 60
                if fam == "ntru":
                    max_l2_iv = (iv.mpf(q_mod) ** (iv.mpf(1) / iv.mpf(k_star))) / _exact_scalar_to_iv(ntru_cond, "ntru_cond")
                    thresh_formula = f"q^(1/{k_star}) / kappa_Parseval"
                else:
                    kron_iv = _exact_scalar_to_iv(kron_cond, "kron_cond")
                    t0_can_iv = _exact_scalar_to_iv(t0_can, "t0_can")
                    if k_star == 2:
                        max_l2_iv = iv.sqrt(iv.mpf(q_mod)) / (iv.mpf("1.02") * kron_iv * t0_can_iv)
                        thresh_formula = "sqrt(q) / (1.02 * kappa_Kron * t_0(n))"
                    else:
                        max_l2_iv = (iv.mpf(q_mod) ** (iv.mpf(1) / iv.mpf(k_star - 1))) / (
                            iv.mpf("2.1") * iv.mpf("1.02") * kron_iv * t0_can_iv
                        )
                        thresh_formula = f"q^(1/{k_star - 1}) / (2.1 * 1.02 * kappa_Kron * t_0(n))"
                max_l2_admissible = _iv_floor_decimals(max_l2_iv, 4)
            finally:
                iv.dps, mp.dps = old_iv_dps, old_mp_dps

            has_explicit_norm = False
            if "secret_l2_norm" in params and params["secret_l2_norm"] is not None:
                secret_l2 = _safe_float(params["secret_l2_norm"], "secret_l2_norm")
                has_explicit_norm = True
            elif "lee_weight" in params and params["lee_weight"] is not None:
                lw_val = _safe_float(params["lee_weight"], "lee_weight")
                if lw_val <= 0.0:
                    raise _ParamTypeError(f"lee_weight must be > 0, got {lw_val}")
                secret_l2 = math.sqrt(lw_val)
                has_explicit_norm = True
            else:
                secret_l2 = (0.8 * max_l2_admissible) if sub_mink else (1.5 * math.sqrt(float(q_mod)))
            if secret_l2 <= 0.0:
                raise _ParamTypeError(f"secret_l2_norm must be > 0, got {secret_l2}")
        except _ParamTypeError as exc:
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam=fam,
                preset_id=preset_id,
                params={**params, "field_analysis": nf},
                status="unknown",
                scope=f"Anthropic (Nov 2026) Part 2 Section 11 {fam} admissibility",
                reason=str(exc),
                dom_sub=f"N/A (unknown: invalid {fam} parameter)",
            )

        if fam == "ntru" and matched_ntru_key:
            sch_info = NIST_NTRU_SCHEMES[matched_ntru_key]
            p_prime = int(sch_info["p"])
            beta_std = {508: 374, 676: 515, 700: 468, 820: 632}.get(n_deg, max(40, int(0.65 * float(n_deg))))
            cl21_std = _est_decimals(0.257 * float(beta_std), 2)
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam="ntru",
                preset_id=preset_id,
                params={**params, "field_analysis": nf, "max_admissible_l2_lb": max_l2_admissible},
                status="unknown",
                scope="Anthropic (Nov 2026) Part 2 Section 11 + Remark 23.10 non-dyadic subfield-tower descent on prime-conductor NTRU",
                reason=(
                    f"Standardized prime-degree NTRU scheme {sch_info['display']} works over Z[x]/(x^{p_prime} - 1) -> Z[x]/(Phi_{p_prime}(x)) "
                    f"(real cyclotomic degree (p - 1)/2 = {(p_prime - 1) // 2}, largest prime step q_max = {q_max}); "
                    "Remark 23.10 non-dyadic subfield-tower descent and prime-degree quotient-order transfer are not closed in this repository."
                ),
                dom_sub="N/A (unknown: Remark 23.10 non-dyadic subfield-tower descent and prime-conductor quotient transfer unclosed)",
                bkz_baselines=[{
                    "algorithm_id": "bkz_prime_ntru_cl21",
                    "label": f"{sch_info['display']} primal uSVP BKZ-{beta_std} ([CL21] 0.257 * beta)",
                    "evidence_tag": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21_std,
                    "blocksize_beta": beta_std,
                    "inner_subroutine_cost": "single_bkz_svp_sieve",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "prime degree p",
                }],
                notes=["See modules/07_falcon_ntru_and_orders/NOTE.md for prime-conductor NTRU quotient-order and Remark 23.10 step-rank analysis."],
            )

        if (fam == "ntru" and (wk_explicit is False or (not sub_mink and not has_explicit_norm) or secret_l2 >= max_l2_admissible)):
            beta_b = max(40, int(0.75 * float(n_deg)))
            cl21_b = _est_decimals(0.257 * float(beta_b), 2)
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam="ntru",
                preset_id=preset_id,
                params={**params, "field_analysis": nf, "max_admissible_l2_lb": max_l2_admissible},
                status="unknown",
                scope="Anthropic (Nov 2026) Part 2 Section 11 direct s = 0 unique/list module decoding",
                reason=(
                    f"Because Parseval and AM-GM give nd_R(R(f, g)) <= ||(f, g)||_2, "
                    + (
                        f"having ||(f, g)||_2 = {secret_l2:.2f} >= {thresh_formula} = {max_l2_admissible:.2f} at q = {q_mod} without a determinant certificate "
                        if has_explicit_norm
                        else "omitting a weak-key norm or determinant certificate (or setting weak_key / sub_minkowski = false) "
                    )
                    + "neither certifies nor refutes nd_R(R(f, g)) < q^(1/k) for Part 2's J = 1 planted-line condition, "
                    "while higher-J list decoding and alternative reductions remain unanalyzed."
                ),
                dom_sub="N/A (unknown: weak-key determinant condition nd_R(R(f, g)) < q^(1/k) neither certified nor refuted at J = 1)",
                bkz_baselines=[{
                    "algorithm_id": "bkz_super_minkowski_cl21",
                    "label": f"Standard BKZ-{beta_b} ([CL21])",
                    "evidence_tag": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21_b,
                    "blocksize_beta": beta_b,
                    "inner_subroutine_cost": "single_bkz_svp_sieve",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "ring degree n",
                }],
                notes=["Pass weak_key = true (or secret_l2_norm below q^(1/k) / kappa_Parseval) to evaluate the certified s = 0 weak-key regime."],
            )

        if secret_l2 >= max_l2_admissible:
            beta_b = max(40, int(0.75 * float(n_deg)))
            cl21_b = _est_decimals(0.257 * float(beta_b), 2)
            return _finalize_v1({
                "preset_id": preset_id,
                "problem_family": fam,
                "label": raw_spec.get("label") or f"{fam.upper()} over Q(zeta_{nf.get('conductor_m_canonical', n_deg)}) (outside unique-decoding threshold)",
                "input_model": raw_spec.get("input_model") or f"{fam} over degree-{n_deg} ring at q = {q_mod}, ||s||_2 = {secret_l2:.2f}",
                "parameters": {**params, "field_analysis": nf, "max_admissible_l2_lb": max_l2_admissible},
                "applicability_status": "inapplicable",
                "applicability_scope": "Anthropic (Nov 2026) Part 2 Section 11 unique decoding",
                "applicability_reason": (
                    f"Secret Euclidean norm ||s||_2 = {secret_l2:.2f} exceeds the certified unique-decoding threshold "
                    f"{thresh_formula} = {max_l2_admissible:.2f} at q = {q_mod}."
                ),
                "dominant_subroutine": "N/A (inapplicable: secret norm above certified unique-decoding threshold)",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": [],
                    "complete_heuristic": [],
                    "bkz_baselines": [{
                        "algorithm_id": "bkz_super_minkowski_cl21",
                        "label": f"Standard BKZ-{beta_b} ([CL21])",
                        "evidence_tag": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": cl21_b,
                        "blocksize_beta": beta_b,
                        "inner_subroutine_cost": "single_bkz_svp_sieve",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": "ring degree n",
                    }],
                },
                "comparison_summary": f"Inapplicable to s = 0 unique decoding (||s||_2 = {secret_l2:.2f} >= {max_l2_admissible:.2f}); BKZ baseline is {cl21_b}.",
                "notes": [f"See {SOURCE_MODULE_08}/NOTE.md for the Lee-GV vs. short-error Euclidean unique-decoding boundary."],
            })
        log2_q_eff = math.log2(float(q_mod))
        beta_b = {508: 374, 676: 515, 700: 468, 820: 632}.get(n_deg, max(40, int(0.65 * float(n_deg)))) if fam == "ntru" else max(40, int(0.65 * float(n_deg)))
        cl21_b = _est_decimals(0.257 * float(beta_b), 2)
    else:
        try:
            k_lwe = 1 if fam == "ring_lwe_fhe" else _safe_int(params.get("k_lwe", 2), "k_lwe")
            m_samp = _safe_int(params.get("m_samples", 1 if fam == "ring_lwe_fhe" else k_lwe), "m_samples")
            log2_q_eff = log2_q_in_raw if ("log2_q" in params or "q" in params) else 30.0
            dist_low = str(params.get("secret_dist", "")).strip().lower()
            sig_s_def = math.sqrt(2.0 / 3.0) if dist_low == "ternary" else 1.225
            sigma_s = _safe_float(params.get("sigma_s", sig_s_def), "sigma_s")
            sigma_e = _safe_float(params.get("sigma_e", 3.19 if fam == "ring_lwe_fhe" else 1.225), "sigma_e")
        except _ParamTypeError as exc:
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam=fam,
                preset_id=preset_id,
                params={**params, "field_analysis": nf},
                status="unknown",
                scope="Anthropic (Nov 2026) Part 2 Section 12 Theorem C Module-LWE admissibility",
                reason=str(exc),
                dom_sub=f"N/A (unknown: invalid {fam} parameter)",
            )

        if k_lwe < 1 or m_samp < 1 or log2_q_eff <= 1.0 or sigma_s <= 0.0 or sigma_e <= 0.0:
            return _make_unknown_or_inapplicable_v1(
                raw_spec,
                fam=fam,
                preset_id=preset_id,
                params={**params, "field_analysis": nf},
                status="unknown",
                scope="Anthropic (Nov 2026) Part 2 Section 12 Theorem C Module-LWE admissibility",
                reason=(
                    f"Invalid {fam} parameters (k_lwe={k_lwe}, m_samples={m_samp}, log2_q={log2_q_eff}, "
                    f"sigma_s={sigma_s}, sigma_e={sigma_e}): Theorem C requires k_lwe >= 1, m_samples >= 1, log2_q > 1, and sigma_s, sigma_e > 0."
                ),
                dom_sub="N/A (unknown: out-of-domain LWE parameters)",
            )

        k_tot = k_lwe + m_samp
        if fam == "module_lwe":
            mlwe_extra_params = {
                "n": n_deg,
                "k_lwe": k_lwe,
                "m_samples": m_samp,
                "kannan_rank_k_star": k_tot + 1,
            }
        old_iv_dps, old_mp_dps = iv.dps, mp.dps
        try:
            iv.dps = 60
            mp.dps = 60
            sig_s_iv = _exact_scalar_to_iv(sigma_s, "sigma_s")
            sig_e_in_iv = _exact_scalar_to_iv(sigma_e, "sigma_e")
            sig_e_iv = _ivmax(sig_s_iv, sig_e_in_iv)
            omega_iv = sig_e_iv / sig_s_iv
            l_limbs = max(1, int(math.ceil(log2_q_eff / 55.0)))
            kron_iv = _exact_scalar_to_iv(kron_cond, "kron_cond")
            t0_eff_iv = kron_iv * _exact_scalar_to_iv(t0_can, "t0_can")
            lq_iv = _exact_scalar_to_iv(log2_q_eff, "log2_q")
            lhs_lm_iv = (iv.mpf(k_lwe * m_samp) / iv.mpf(k_tot)) * (lq_iv - _iv_log2(omega_iv))
            rhs_lm_iv = iv.mpf(2 * l_limbs) + iv.mpf(k_tot) * _iv_log2(t0_eff_iv)
            lm_margin = _iv_lower_float(lhs_lm_iv - rhs_lm_iv)
            eff_noise_log2 = (
                (iv.mpf(k_lwe) / iv.mpf(k_tot)) * _iv_log2(sig_s_iv)
                + (iv.mpf(m_samp) / iv.mpf(k_tot)) * _iv_log2(sig_e_iv)
                + _iv_log2(iv.mpf(4) * kron_iv * iv.sqrt(iv.mpf(2 * n_deg * k_tot)))
            )
            cap_ser = lq_iv * iv.mpf(m_samp) / iv.mpf(k_tot)
            ser_margin = _iv_lower_float(cap_ser - eff_noise_log2)
        finally:
            iv.dps, mp.dps = old_iv_dps, old_mp_dps

        if lm_margin < 0.0 or ser_margin < 0.0:
            beta_b, cl21_b, _ = _estimate_bkz_primal_usvp(k_lwe * n_deg, log2_q_eff, sigma_s, sigma_e)
            return _finalize_v1({
                "preset_id": preset_id,
                "problem_family": fam,
                "label": raw_spec.get("label") or f"{fam.upper()} over {kind} (n = {n_deg}, log2 q = {log2_q_eff})",
                "input_model": raw_spec.get("input_model") or f"{fam} over degree-{n_deg} {kind} ring, log2 q = {log2_q_eff}",
                "parameters": {
                    **params,
                    **mlwe_extra_params,
                    "field_analysis": nf,
                    "lm_margin_bits_lb": _floor_float_decimals(lm_margin, 2),
                    "ser_margin_bits_lb": _floor_float_decimals(ser_margin, 2),
                },
                "applicability_status": "inapplicable",
                "applicability_scope": "Anthropic (Nov 2026) Part 2 Section 12 unique-decoding admissibility",
                "applicability_reason": (
                    f"Fails Section 12 J = 1 admissibility over {kind} (n = {n_deg}): "
                    f"(Large modulus) margin = {lm_margin:.2f}b, (Small ratio) margin = {ser_margin:.2f}b."
                ),
                "dominant_subroutine": "N/A (inapplicable: fails Section 12 modulus/noise thresholds)",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": [],
                    "complete_heuristic": [],
                    "bkz_baselines": [{
                        "algorithm_id": "bkz_primal_usvp_cl21",
                        "label": f"Primal-uSVP BKZ-{beta_b} ([CL21])",
                        "evidence_tag": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": cl21_b,
                        "blocksize_beta": beta_b,
                        "inner_subroutine_cost": "single_bkz_svp_sieve",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": "module Z-dimension k * n",
                    }],
                },
                "comparison_summary": f"Fails Section 12 admissibility; BKZ-{beta_b} baseline is {cl21_b}.",
                "notes": [f"Kronecker/discriminant distortion included in Section 12 admissibility check (kappa_Kron = {kron_cond:.4f}, t_0 <= {t0_can:.4f})."],
            })

        k_star = k_lwe + m_samp + 1
        beta_b, cl21_b, _ = _estimate_bkz_primal_usvp(k_lwe * n_deg, log2_q_eff, sigma_s, sigma_e)

    n_real_pl = int(nf.get("real_degree_N", max(1, n_deg // 2)))
    delta_real_top = (2 * k_star) if is_cm_field else k_star
    ell_max_cm = 2 if k_star == 2 else (6 if k_star <= 4 else 8)
    ell_max_real = 2 if delta_real_top <= 3 else (4 if delta_real_top <= 4 else 8)
    d_in_max = n_real_pl * (ell_max_cm if is_cm_field else ell_max_real)
    if bkz_beta_req is not None and (n_real_pl < 25 or bkz_beta_req < 50 or bkz_beta_req > d_in_max):
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params={**params, **mlwe_extra_params, "field_analysis": nf},
            status="unknown",
            scope="Section 22 [CN11] BKZ-beta Wishart form seeding blocksize domain",
            reason=f"Requested beta={bkz_beta_req} outside valid range [50, {d_in_max}] for real degree N = {n_real_pl}.",
            dom_sub="N/A (unknown: beta out of domain)",
        )

    is_non_cyc_part23 = (kind == "abelian_real") or (kind == "radical" and not bool(nf.get("is_cyclotomic_isomorphic", False)))
    if is_non_cyc_part23 or p23_status == "unknown":
        return _make_unknown_or_inapplicable_v1(
            raw_spec,
            fam=fam,
            preset_id=preset_id,
            params={**params, **mlwe_extra_params, "field_analysis": nf},
            status="unknown",
            scope="Anthropic (Nov 2026) Parts 2-3 Remark 23.10 non-cyclotomic subfield-tower extension",
            reason=(
                f"Part 2/3 module-decoding applicability over non-cyclotomic field ({kind}, degree n = {n_deg}, "
                f"real subfield F_0 of degree {n_real_pl}) is unknown: Remark 23.10 requires unestablished "
                "field-specific Lemma 23.1(c),(e) fundamental-unit regulator clearing bounds (clearing the relative "
                "different distorts Archimedean places with the unit regulator, rather than satisfying the manuscript's "
                "Definition 17.7 / Proposition 23.5(a) dyadic RankTwo_N guarantee a_0 = C_a Theta_0(N)^4, instantiated "
                "locally in this repository's Phase-B dyadic Chebyshev derivation as max(6, exp(3/16 + c_1)) via "
                "Construction 17.15 Step 3 A_* f(omega_1) = 3/16 at delta = 4, eta = 1 and place-uniform Lemma 23.1(a),(e) "
                "4 / theta_1^2 cancellation) and verified Construction 24.6 degree-1 split-prime ideal norms (e.g. rational prime 2 can be inert in F_0)."
            ),
            dom_sub="N/A (unknown: unestablished non-cyclotomic Lemma 23.1(c),(e) unit-regulator clearing and Construction 24.6 split-prime norms)",
            bkz_baselines=[{
                "algorithm_id": "bkz_baseline_cl21",
                "label": f"Standard BKZ-{beta_b} ([CL21] 0.257 * beta)",
                "evidence_tag": "[Heuristic]",
                "direction": "estimate",
                "unit": "bkz_core_svp_proxy_log2",
                "value": cl21_b,
                "blocksize_beta": beta_b,
                "inner_subroutine_cost": "single_bkz_svp_sieve",
                "scaling_in_n": "exponential",
                "scaling_parameter": "ambient lattice Z-dimension",
            }],
            notes=[f"Part 4 Ideal-SVP remains [Proved] applicable over this field; see {SOURCE_MODULE_08}/NOTE.md."],
        )

    m_can_nf = int(nf.get("conductor_m_canonical", 0))
    is_pow2_cyc_iso = bool(kind == "cyclotomic" and m_can_nf >= 8 and (m_can_nf & (m_can_nf - 1)) == 0)
    min_qp_cyc = max(2, int(nf.get("construction_24_6_min_prime_norm_q_p", 2)))
    non_dyadic_rem2310_oblig = (
        f"Remark 23.10 non-dyadic cyclotomic transfer (m = {m_can_nf}, least degree-1 prime norm q_p = {min_qp_cyc}): "
        "replace the manuscript's dyadic Definition 17.7 / Proposition 23.5(a) RankTwo_N guarantee a_0 = C_a Theta_0(N)^4 "
        "(instantiated in this repository's local Phase-B dyadic Chebyshev derivation as max(6, exp(3/16 + c_1)), using "
        "Construction 17.15 Step 3 A_* f(omega_1) = 3/16 at delta = 4, eta = 1 and place-uniform Lemma 23.1(a),(e) "
        "4 / theta_1^2 cancellation) by an explicit non-dyadic cyclotomic-unit Lemma 23.1(c),(e) regulator clearing "
        "bound across Q(zeta_m)^+ subfields, verify the Construction 24.6 q_p lift, and certify non-dyadic step "
        "Definition C.2 fractional-ideal / cleared-coordinate height bounds."
    )

    top_c2_coord_bits = max(64, 4 * int(math.ceil(float(log2_q_eff))) + 32)
    real_tower = evaluate_tower_part3_iv(nf, delta_real_top, is_cm_top=False, top_coord_bits=top_c2_coord_bits)
    cm_tower = (
        evaluate_tower_part3_iv(nf, k_star, is_cm_top=True, top_coord_bits=top_c2_coord_bits)
        if is_cm_field
        else None
    )

    real_prv_g = real_tower["total_subroutine_log2_gates_ub"]
    real_prv_dec = str(real_tower["total_subroutine_log2_gates_ub_dec"])
    real_prv_sci = _fmt_sci_ub(real_prv_dec, 2)
    real_max_step_sci = _fmt_sci_ub(str(real_tower["max_ranktwo_step_log2_gates_ub"]), 2) if real_tower["max_ranktwo_step_log2_gates_ub"] > 0.0 else "0.00e+00"

    is_smooth_tower = q_max <= 13 or (q_max * 8 < n_deg)
    scale_str = "quasi_polynomial" if is_smooth_tower else "exponential"
    scale_param = (
        f"ring degree n = {n_deg} along smooth subfield tower (fixed max step prime q_max = {q_max}, rank k_* = {k_star})"
        if is_smooth_tower
        else f"ring degree n = {n_deg} with unsplit subfield step q_max = {q_max} (delta_step = {2 * q_max})"
    )

    real_top_c2_note = (
        f"Modeled root Definition C.2 encoding beta_input={real_tower['top_level']['beta_input_c2_ub']} bits "
        f"(unit ideals U_i = O_E, d_i = 1, HNF entry bits <= 1, cleared rational Gram coordinate height <= {top_c2_coord_bits} bits, and exact reduced <eta>_{{C.2}})."
    )
    cm_top_c2_note = (
        f"Modeled root Definition C.2 encoding beta_input={cm_tower['top_level']['beta_input_c2_ub']} bits "
        f"(unit ideals U_i = O_K, d_i = 1, HNF entry bits <= 1, cleared rational Gram coordinate height <= {top_c2_coord_bits} bits, and exact reduced <eta>_{{C.2}})."
        if cm_tower is not None
        else ""
    )

    if is_pow2_cyc_iso:
        real_ev_tag = "[Proved]"
        real_ev_status = part3_bootstrap_iv.REAL_SUBROUTINE_EVIDENCE_STATUS
        real_scope_note = (
            f"{part3_bootstrap_iv.REAL_SUBROUTINE_EVIDENCE_STATUS}; {real_top_c2_note} "
            "Withheld from end-to-end complete_proved pending Part-2 -> Part-3 consumer transfer."
        )
        real_transfer_obligs = list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS)
        cm_ev_tag = part3_bootstrap_iv.CM_CONDITIONAL_EVIDENCE_STATUS
        cm_ev_status = part3_bootstrap_iv.CM_CONDITIONAL_EVIDENCE_STATUS
        cm_scope_note = f"{part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE} {cm_top_c2_note}".strip()
        cm_transfer_obligs = list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS)
    else:
        real_ev_tag = "[Conditional: Remark 23.10 non-dyadic cyclotomic Lemma 23.1(c),(e) clearing & Construction 24.6 lift]"
        real_ev_status = real_ev_tag
        real_scope_note = (
            f"{real_ev_tag}; {real_top_c2_note} {non_dyadic_rem2310_oblig} "
            "Withheld from end-to-end complete_proved pending Remark 23.10 non-dyadic clearing and Part-2 -> Part-3 consumer transfer."
        )
        real_transfer_obligs = [non_dyadic_rem2310_oblig] + list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS)
        cm_ev_tag = "[Conditional: Remark 23.10 non-dyadic cyclotomic tower + off-diagonal CM Hermitian lift]"
        cm_ev_status = cm_ev_tag
        cm_scope_note = f"{part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE} {cm_top_c2_note} {non_dyadic_rem2310_oblig}".strip()
        cm_transfer_obligs = [non_dyadic_rem2310_oblig] + list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS)

    withheld_rows: List[Dict[str, Any]] = [
        {
            "algorithm_id": "real_subfield_tower_subroutine_iv",
            "label": (
                f"{'Outward-rounded' if is_pow2_cyc_iso else 'Conditional Remark 23.10 outward-rounded'} 60-digit mpmath.iv real-subfield Schur bootstrap (delta_top = {delta_real_top}) "
                f"+ Sylow bottom-heavy RankTwo tower (q_max = {q_max})"
            ),
            "evidence_tag": real_ev_tag,
            "evidence_status": real_ev_status,
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": real_prv_g,
            "value_dec": real_prv_dec,
            "inner_subroutine_cost": f"Bottom-up RankTwo tower steps {nf['tower_steps_bottom_up']} (max weighted step <= {real_max_step_sci} log2 gates)",
            "scaling_in_n": scale_str,
            "scaling_parameter": scale_param,
            "scope_note": real_scope_note,
            "transfer_obligations": real_transfer_obligs,
        }
    ]
    if cm_tower is not None:
        cm_max_step_sci = _fmt_sci_ub(str(cm_tower["max_ranktwo_step_log2_gates_ub"]), 2) if cm_tower["max_ranktwo_step_log2_gates_ub"] > 0.0 else "0.00e+00"
        withheld_rows.append({
            "algorithm_id": "conditional_cm_bishape_tower_subroutine_iv",
            "label": (
                f"Conditional conjugate-invariant CM bi-shape reference (k_* = {k_star}) "
                f"+ Sylow bottom-heavy RankTwo tower (q_max = {q_max})"
            ),
            "evidence_tag": cm_ev_tag,
            "evidence_status": cm_ev_status,
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": cm_tower["total_subroutine_log2_gates_ub"],
            "value_dec": str(cm_tower["total_subroutine_log2_gates_ub_dec"]),
            "inner_subroutine_cost": f"Bottom-up RankTwo tower steps {nf['tower_steps_bottom_up']} (max weighted step <= {cm_max_step_sci} log2 gates)",
            "scaling_in_n": scale_str,
            "scaling_parameter": scale_param,
            "scope_note": cm_scope_note,
            "transfer_obligations": cm_transfer_obligs,
        })

    mtr_e_int = max(1, int(nf.get("m_tr_real_O_E", 2)))
    rd_e_approx = float(nf.get("rd_E", nf.get("rd_K_ub", 2.0)))
    ln_covol_O_E = 2.0 * math.log(float(mtr_e_int)) + math.log(max(1.0, rd_e_approx / float(max(1, n_real_pl))))
    tower_inner_q_real = float(real_tower["tower_inner_cb_gates_per_top_visit"])
    tower_inner_q_cm = float(cm_tower["tower_inner_cb_gates_per_top_visit"]) if cm_tower is not None else tower_inner_q_real

    real_heur_g = float(real_tower["heuristic_without_bkz_log2_gates"])
    heur_rows: List[Dict[str, Any]] = [
        {
            "algorithm_id": "real_on_without_bkz_tower_h1_h4",
            "label": (
                f"Real-O_E Without-BKZ pure-quantum H1-H4 bottom-heavy RankTwo tower + conditioned Babai collimation "
                f"(delta_top = {delta_real_top}, q_max = {q_max}, zero CM lift)"
            ),
            "evidence_tag": "[Heuristic]",
            "evidence_status": "[Heuristic] (totally real subfield O_E, zero CM lift)",
            "conditional_cm_lift": False,
            "direction": "estimate",
            "unit": "log2_elementary_quantum_gates",
            "value": real_heur_g,
            "inner_subroutine_cost": f"Pure-quantum H1-H4 RankTwo tower steps {nf['tower_steps_bottom_up']} over O_E (zero classical BKZ beyond polynomial LLL)",
            "scaling_in_n": scale_str,
            "scaling_parameter": scale_param,
            "assumptions": [
                "H1-H4 statistical bootstrap concentration over totally real O_E + conditioned Babai Part-5 collimation (zero CM Hermitian lift)."
            ],
        }
    ]

    if n_real_pl >= 25 and delta_real_top >= 3:
        d_in_real_max = n_real_pl * ell_max_real
        if d_in_real_max >= 50:
            if delta_real_top >= 6:
                w4_real = part3_bootstrap_iv.solve_real_on_rankl_clean(
                    max(4, 2 * n_real_pl),
                    delta_real_top,
                    ell=4,
                    a0_model="without_bkz_recursive_approx_ell4",
                    n_places_override=n_real_pl,
                    m_tr_mult=mtr_e_int,
                    inner_tower_q_gates_override=tower_inner_q_real,
                    ln_covol_per_place=ln_covol_O_E,
                )
                heur_rows.append({
                    "algorithm_id": "real_on_without_bkz_recursive_approx_ell4_tower",
                    "label": (
                        f"Real-O_E Without-BKZ pure-quantum ell=4 recursive Approx(delta=4) + RankTwo tower "
                        f"(delta_top = {delta_real_top}, q_max = {q_max}, zero classical BKZ, zero CM lift)"
                    ),
                    "evidence_tag": "[Heuristic]",
                    "evidence_status": w4_real["evidence_status"],
                    "conditional_cm_lift": False,
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": _est_decimals(float(w4_real["log2_e2e_gates"]), 2),
                    "inner_quantum_gates_log2": _est_decimals(float(w4_real["inner_quantum_gates_log2"]), 2),
                    "inner_classical_ops_log2": _est_decimals(float(w4_real["inner_classical_ops_log2"]), 2),
                    "inner_subroutine_cost": w4_real["inner_subroutine_cost"],
                    "scaling_in_n": scale_str,
                    "scaling_parameter": scale_param,
                    "assumptions": w4_real["assumptions"],
                    "scope_note": w4_real["scope_note"],
                })
            b_real_eff = d_in_real_max if bkz_beta_req is None else min(d_in_real_max, bkz_beta_req)
            if b_real_eff >= 50:
                bkz_real = part3_bootstrap_iv._select_best_real_bkz_sol(
                    max(4, 2 * n_real_pl),
                    delta_real_top,
                    ell_candidates=tuple(range(2, ell_max_real + 1)),
                    a0_model="bkz_beta_form_seeding",
                    b_req=b_real_eff,
                    n_places_override=n_real_pl,
                    m_tr_mult=mtr_e_int,
                    inner_tower_q_gates_override=tower_inner_q_real,
                    ln_covol_per_place=ln_covol_O_E,
                )
                ell_r_ch = int(bkz_real["ell"])
                b_real_act = int(bkz_real["bkz_beta"])
                tag_br = f"HKZ (beta={b_real_act})" if bkz_real["is_hkz_endpoint"] else f"[CN11] BKZ-{b_real_act}"
                heur_rows.append({
                    "algorithm_id": f"real_on_bkz_beta_form_seeding_ell{ell_r_ch}_beta{b_real_act}",
                    "label": (
                        f"Real-O_E Section-22 {tag_br} Wishart form seeding (delta_top = {delta_real_top}, ell={ell_r_ch}, "
                        f"Z-dim={n_real_pl * ell_r_ch}, zero CM lift)"
                    ),
                    "bkz_beta": b_real_act,
                    "is_hkz_endpoint": bkz_real["is_hkz_endpoint"],
                    "evidence_tag": "[Heuristic]",
                    "evidence_status": bkz_real["evidence_status"],
                    "conditional_cm_lift": False,
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": _est_decimals(float(bkz_real["log2_e2e_gates"]), 2),
                    "inner_classical_ops_per_visit_log2": _est_decimals(float(bkz_real["inner_classical_ops_per_visit_log2"]), 2),
                    "inner_classical_ops_log2": _est_decimals(float(bkz_real["inner_classical_ops_log2"]), 2),
                    "inner_subroutine_cost": bkz_real["inner_subroutine_cost"],
                    "scaling_in_n": "exponential",
                    "scaling_parameter": bkz_real["scaling_parameter"],
                    "assumptions": bkz_real["assumptions"],
                    "scope_note": bkz_real["scope_note"],
                })

    sweep_out: List[Dict[str, Any]] = []
    if is_cm_field and cm_tower is not None:
        cm_heur_g = float(cm_tower["heuristic_without_bkz_log2_gates"])
        heur_rows.append({
            "algorithm_id": "without_bkz_tower_h1_h4",
            "label": (
                f"[Conditional CM lift] Without-BKZ pure-quantum H1-H4 bottom-heavy RankTwo tower + conditioned Babai collimation "
                f"(q_max = {q_max}, k_* = {k_star})"
            ),
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "direction": "estimate",
            "unit": "log2_elementary_quantum_gates",
            "value": cm_heur_g,
            "inner_subroutine_cost": f"Pure-quantum H1-H4 RankTwo tower steps {nf['tower_steps_bottom_up']} (zero classical BKZ beyond polynomial LLL)",
            "scaling_in_n": scale_str,
            "scaling_parameter": scale_param,
            "assumptions": [
                "H1-H4 statistical bootstrap concentration + conditioned Babai Part-5 collimation.",
                part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE,
            ],
            "scope_note": part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE,
        })
        if n_real_pl >= 25:
            d_in_z = n_real_pl * ell_max_cm
            if d_in_z >= 50:
                if k_star >= 5:
                    w4 = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
                        max(4, 2 * n_real_pl),
                        k_star,
                        ell=4,
                        a0_model="without_bkz_recursive_approx_ell4",
                        n_places_override=n_real_pl,
                        m_tr_mult=int(nf.get("m_tr_cm_O_K", 1)),
                        inner_tower_q_gates_override=tower_inner_q_cm,
                        ln_covol_per_place=ln_covol_O_E,
                    )
                    heur_rows.append({
                        "algorithm_id": "without_bkz_recursive_approx_ell4_tower",
                        "label": (
                            f"[Conditional CM lift] Without-BKZ pure-quantum ell=4 recursive Approx(delta=4) over O_E "
                            f"+ RankTwo tower (q_max = {q_max}, k_* = {k_star}, zero classical BKZ)"
                        ),
                        "evidence_tag": "[Heuristic + Conditional CM lift]",
                        "evidence_status": w4["evidence_status"],
                        "conditional_cm_lift": True,
                        "direction": "estimate",
                        "unit": "log2_elementary_quantum_gates",
                        "value": _est_decimals(float(w4["log2_e2e_gates"]), 2),
                        "inner_quantum_gates_log2": _est_decimals(float(w4["inner_quantum_gates_log2"]), 2),
                        "inner_classical_ops_log2": _est_decimals(float(w4["inner_classical_ops_log2"]), 2),
                        "inner_subroutine_cost": w4["inner_subroutine_cost"],
                        "scaling_in_n": scale_str,
                        "scaling_parameter": scale_param,
                        "assumptions": w4["assumptions"],
                        "scope_note": w4["scope_note"],
                    })
                b_eff = d_in_z if bkz_beta_req is None else int(bkz_beta_req)
                bkz_sol = part3_bootstrap_iv._select_best_cm_bkz_sol(
                    max(4, 2 * n_real_pl),
                    k_star,
                    ell_candidates=tuple(range(2, ell_max_cm + 1)),
                    a0_model="bkz_beta_form_seeding",
                    b_req=b_eff,
                    n_places_override=n_real_pl,
                    m_tr_mult=int(nf.get("m_tr_cm_O_K", 1)),
                    inner_tower_q_gates_override=tower_inner_q_cm,
                    ln_covol_per_place=ln_covol_O_E,
                )
                ell_ch = int(bkz_sol["ell"])
                b_cm_act = int(bkz_sol["bkz_beta"])
                tag_b = f"HKZ (beta={b_cm_act})" if bkz_sol["is_hkz_endpoint"] else f"[CN11] BKZ-{b_cm_act}"
                heur_rows.append({
                    "algorithm_id": f"bkz_beta_form_seeding_ell{ell_ch}_beta{b_cm_act}",
                    "label": (
                        f"[Conditional CM lift] Section-22 {tag_b} Wishart form seeding "
                        f"(ell={ell_ch}, Z-dim={n_real_pl * ell_ch}) + conditioned Babai collimation"
                    ),
                    "bkz_beta": b_cm_act,
                    "is_hkz_endpoint": bkz_sol["is_hkz_endpoint"],
                    "evidence_tag": "[Heuristic + Conditional CM lift]",
                    "evidence_status": bkz_sol["evidence_status"],
                    "conditional_cm_lift": True,
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": _est_decimals(float(bkz_sol["log2_e2e_gates"]), 2),
                    "inner_classical_ops_per_visit_log2": _est_decimals(float(bkz_sol["inner_classical_ops_per_visit_log2"]), 2),
                    "inner_classical_ops_log2": _est_decimals(float(bkz_sol["inner_classical_ops_log2"]), 2),
                    "inner_subroutine_cost": bkz_sol["inner_subroutine_cost"],
                    "scaling_in_n": "exponential",
                    "scaling_parameter": bkz_sol["scaling_parameter"],
                    "assumptions": bkz_sol["assumptions"],
                    "scope_note": bkz_sol["scope_note"],
                })
                if show_sweep_req:
                    sweep_out = part3_bootstrap_iv.evaluate_bkz_beta_tradeoff_curve(
                        max(4, 2 * n_real_pl),
                        k_star,
                        ell=ell_max_cm,
                        n_places_override=n_real_pl,
                        m_tr_mult=int(nf.get("m_tr_cm_O_K", 1)),
                        inner_tower_q_gates_override=tower_inner_q_cm,
                        ln_covol_per_place=ln_covol_O_E,
                    )
    elif show_sweep_req and n_real_pl >= 25 and delta_real_top >= 3 and (n_real_pl * ell_max_real) >= 50:
        sweep_out = part3_bootstrap_iv.evaluate_real_on_bkz_beta_tradeoff_curve(
            max(4, 2 * n_real_pl),
            delta_real_top,
            ell=ell_max_real,
            n_places_override=n_real_pl,
            m_tr_mult=mtr_e_int,
            inner_tower_q_gates_override=tower_inner_q_real,
            ln_covol_per_place=ln_covol_O_E,
        )

    if not is_pow2_cyc_iso:
        for h_item in heur_rows:
            cur_assump = h_item.get("assumptions")
            if isinstance(cur_assump, list):
                h_item["assumptions"] = list(cur_assump) + [non_dyadic_rem2310_oblig]
            elif isinstance(cur_assump, str) and cur_assump.strip():
                h_item["assumptions"] = [cur_assump.strip(), non_dyadic_rem2310_oblig]
            else:
                h_item["assumptions"] = [non_dyadic_rem2310_oblig]
            cur_sc = str(h_item.get("scope_note", "")).strip()
            h_item["scope_note"] = f"{cur_sc} {non_dyadic_rem2310_oblig}".strip()
        for sw_item in sweep_out:
            cur_sw_a = sw_item.get("assumptions")
            if isinstance(cur_sw_a, list):
                sw_item["assumptions"] = list(cur_sw_a) + [non_dyadic_rem2310_oblig]
            elif isinstance(cur_sw_a, str) and cur_sw_a.strip():
                sw_item["assumptions"] = [cur_sw_a.strip(), non_dyadic_rem2310_oblig]
            else:
                sw_item["assumptions"] = [non_dyadic_rem2310_oblig]
            cur_sw_sc = str(sw_item.get("scope_note", "")).strip()
            sw_item["scope_note"] = f"{cur_sw_sc} {non_dyadic_rem2310_oblig}".strip()

    heur_g_min = min(float(r["value"]) for r in heur_rows)
    ref_tower = cm_tower if cm_tower is not None else real_tower
    dom_part = (
        f"Subfield-tower RankTwo step (q_max = {q_max}, delta_step = {2 * q_max}, f_step = {nf['f_step']})"
        if ref_tower["ranktwo_dominates_top_level"]
        else f"Top-level {'CM bi-shape' if is_cm_field else 'real Schur'} Approx (rank = {k_star}, f_top = {ref_tower['top_level']['positive_roots_f_top']})"
    )

    out_params: Dict[str, Any] = {
        **params,
        **mlwe_extra_params,
        "field_analysis": nf,
        "real_tower_subroutine_breakdown": real_tower,
    }
    if cm_tower is not None:
        out_params["conditional_cm_tower_breakdown"] = cm_tower
    if sweep_out:
        out_params["bkz_beta_sweep"] = sweep_out

    return _finalize_v1({
        "preset_id": preset_id,
        "problem_family": fam,
        "label": raw_spec.get("label") or f"{fam.upper()} over {kind} (n = {n_deg}, q_max = {q_max}, k_* = {k_star})",
        "input_model": raw_spec.get("input_model") or f"{fam} over degree-{n_deg} {kind} ring (log2 q ~= {log2_q_eff:.1f})",
        "parameters": out_params,
        "applicability_status": "applicable",
        "applicability_scope": (
            "Anthropic (Nov 2026) Parts 2-3 generalized to Sylow bottom-heavy totally real / CM subfield towers "
            f"(q_max = {q_max}, delta_step = {2 * q_max}, m_tr(O_E) = {nf.get('m_tr_real_O_E', 1)})"
        ),
        "applicability_reason": (
            f"Admissible over {kind} of degree n = {n_deg}; bottom-heavy subfield tower places q_max = {q_max} at base "
            f"degree N_0 = 1 ({'RankTwo dominates top-level' if ref_tower['ranktwo_dominates_top_level'] else 'top-level dominates RankTwo'}). "
            "Subroutine collimation bounds are reported in withheld_pending_transfer pending Part-2 -> Part-3 consumer transfer."
        ),
        "dominant_subroutine": dom_part + " + Part 5 Section 37 2-bit collimation",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": withheld_rows,
            "complete_heuristic": heur_rows,
            "bkz_baselines": [{
                "algorithm_id": "bkz_baseline_cl21",
                "label": f"Standard BKZ-{beta_b} ([CL21] 0.257 * beta)",
                "evidence_tag": "[Heuristic]",
                "direction": "estimate",
                "unit": "bkz_core_svp_proxy_log2",
                "value": cl21_b,
                "blocksize_beta": beta_b,
                "inner_subroutine_cost": "single_bkz_svp_sieve",
                "scaling_in_n": "exponential",
                "scaling_parameter": "ambient lattice Z-dimension",
            }],
        },
        "comparison_summary": (
            f"At n = {n_deg} (q_max = {q_max}), real-subfield subroutine (<={real_prv_sci}) "
            f"and heuristic ({heur_g_min:.2e}..{real_heur_g:.2e}) log2 gate bounds lie above [CL21] BKZ-{beta_b} ({cl21_b})."
        ),
        "notes": [
            f"Crossover rule under conditional CM bi-shapes: subfield-tower RankTwo (f_step = {nf['f_step']}) overtakes top-level Approx (f_top = {ref_tower['top_level']['positive_roots_f_top']}) iff q_max*(2*q_max - 1) > k_*(k_* - 1).",
        ],
    })


def _finalize_v1(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    out["parameters"] = _sanitize_json_value(out.get("parameters", {}))
    out["schema_version"] = SCHEMA_VERSION
    out["monotone_lower_bounds_pointer"] = MONOTONE_LOWER_BOUNDS_POINTER
    out["open_problems_pointer"] = OPEN_PROBLEMS_POINTER
    out["estimates"].setdefault("withheld_pending_transfer", [])
    for grp in ("complete_proved", "withheld_pending_transfer", "complete_heuristic", "bkz_baselines"):
        for r in out["estimates"][grp]:
            r["evidence"] = r["evidence_tag"]
            r["description"] = r["label"]
            r.setdefault("source_module", SOURCE_MODULE_08)
            _require(
                isinstance(r.get("value"), (int, float))
                and not isinstance(r.get("value"), bool)
                and math.isfinite(float(r["value"]))
                and float(r["value"]) > 0.0,
                f"Invalid estimate value: {r}",
            )
            r["value"] = float(r["value"])
    _ = json.dumps(out, allow_nan=False)
    return out


# =============================================================================
# 5. Built-In Self-Test Suite (`--self-test`)
# =============================================================================


def run_self_tests() -> Dict[str, Any]:
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        _require(not isinstance(node, ast.Assert), "Forbidden ast.Assert in number_field_towers_iv.py")
        _require(not isinstance(node, ast.While), "Forbidden ast.While in number_field_towers_iv.py")

    expected_mtr_real = {
        8: 2, 16: 2, 9: 3, 18: 3, 27: 3, 5: 5, 10: 5, 25: 5, 7: 7, 14: 7,
        12: 3, 24: 3, 36: 3, 864: 3, 15: 15, 45: 15, 21: 7, 63: 7, 84: 7,
    }
    for m_c, exp_v in expected_mtr_real.items():
        got_v = exact_codifferent_m_tr_real_cyclotomic(m_c)
        _require(got_v == exp_v, f"m_tr(Q(zeta_{m_c})+) mismatch: {got_v} != {exp_v}")

    # 2. Module-LWE on `Q(zeta_729)` (`3^6, n = 486, q_max = 3`, non-dyadic conditional Remark 23.10 tower):
    r_729 = evaluate_general_number_field_query({
        "problem_family": "module_lwe",
        "parameters": {
            "ring_family": "cyclotomic",
            "conductor_m": 729,
            "k_lwe": 2,
            "m_samples": 2,
            "log2_q": 24,
            "sigma_s": 1.2,
            "sigma_e": 1.2,
            "beta": 80,
            "show_beta_sweep": True,
        },
    })
    _require(r_729["applicability_status"] == "applicable", f"Expected 729 applicable, got {r_729}")
    _require(len(r_729["estimates"]["complete_proved"]) == 0, "Expected Module-LWE complete_proved empty pending transfer")
    _require(len(r_729["estimates"]["withheld_pending_transfer"]) == 2, "Expected real + conditional CM in withheld_pending_transfer")
    for w_row_729 in r_729["estimates"]["withheld_pending_transfer"]:
        _require(
            w_row_729["evidence_tag"] != "[Proved]" and "Remark 23.10" in w_row_729["evidence_tag"],
            f"Expected non-dyadic m=729 withheld row to be conditional on Remark 23.10, got {w_row_729}",
        )
    _require("value_dec" in r_729["estimates"]["withheld_pending_transfer"][0], "Missing value_dec on withheld row")
    _require(not r_729["parameters"]["conditional_cm_tower_breakdown"]["ranktwo_dominates_top_level"], "Expected top-level > RankTwo at m=729, k_*=5")
    _require(len(r_729["parameters"].get("bkz_beta_sweep", [])) >= 4, "Expected bkz_beta_sweep on m=729")
    heur_rows_729 = {row["algorithm_id"]: row for row in r_729["estimates"]["complete_heuristic"]}
    _require("real_on_without_bkz_tower_h1_h4" in heur_rows_729, "Missing real_on_without_bkz_tower_h1_h4 on m=729")
    _require(
        heur_rows_729["without_bkz_recursive_approx_ell4_tower"]["inner_quantum_gates_log2"] > 5.0e7,
        f"m=729 ell=4 omitted q_max=3 RankTwo tower in inner_quantum_gates_log2: {heur_rows_729['without_bkz_recursive_approx_ell4_tower']}",
    )

    # Witness 2: `m = 625` (`q_max = 5, f_step = 45, k_lwe = 4, m_samples = 3 -> k_* = 8`, and `k_* = 5`):
    r_625 = evaluate_general_number_field_query({
        "problem_family": "module_lwe",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 625, "k_lwe": 4, "m_samples": 3, "log2_q": 40, "sigma_s": 1.2, "sigma_e": 1.2},
    })
    _require(r_625["applicability_status"] == "applicable", f"Expected m=625 applicable, got {r_625}")
    heur_rows_625 = {row["algorithm_id"]: row for row in r_625["estimates"]["complete_heuristic"]}
    _require(
        heur_rows_625["without_bkz_recursive_approx_ell4_tower"]["inner_quantum_gates_log2"] > 4.0e8,
        f"m=625 ell=4 failed to include q_max=5 RankTwo step in inner_quantum_gates_log2: {heur_rows_625['without_bkz_recursive_approx_ell4_tower']}",
    )
    r_625_k5 = evaluate_general_number_field_query({
        "problem_family": "module_lwe",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 625, "k_lwe": 2, "m_samples": 2, "log2_q": 24, "sigma_s": 1.2, "sigma_e": 1.2},
    })
    heur_rows_625_k5 = {row["algorithm_id"]: row for row in r_625_k5["estimates"]["complete_heuristic"]}
    _require(
        heur_rows_625_k5["without_bkz_recursive_approx_ell4_tower"]["value"] > 4.0e8,
        f"m=625 k_*=5 ell=4 total value failed to reflect q_max=5 RankTwo step: {heur_rows_625_k5['without_bkz_recursive_approx_ell4_tower']}",
    )

    # 3. Ring-LWE on `Q(zeta_729)` (`k_* = 3, f_top = 6 < f_step(3) = 15`) + Lemma 23.3 outer visit multiplicity check:
    r_729_rlwe = evaluate_general_number_field_query({
        "problem_family": "ring_lwe_fhe",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "log2_q": 40, "sigma_e": 3.19},
    })
    _require(r_729_rlwe["applicability_status"] == "applicable", "Expected 729 RLWE applicable")
    cm_729_rlwe = r_729_rlwe["parameters"]["conditional_cm_tower_breakdown"]
    _require(cm_729_rlwe["ranktwo_dominates_top_level"], "Expected RankTwo > top-level at m=729, k_*=3")
    unweighted_max_729 = max(s["log2_single_call_gates_ub"] for s in cm_729_rlwe["ranktwo_tower_steps"])
    _require(
        cm_729_rlwe["total_subroutine_log2_gates_ub"] > unweighted_max_729 + 5000.0,
        f"Missing Lemma 23.3 outer visit multiplicities on m=729: {cm_729_rlwe['total_subroutine_log2_gates_ub']} vs {unweighted_max_729}",
    )

    # 4. Composite `m = 864 = 2^5 * 3^3` and `2 || m` canonicalization `m = 54 -> 27`:
    r_54 = analyze_number_field_spec({"ring_family": "cyclotomic", "conductor_m": 54})
    _require(r_54["conductor_m_canonical"] == 27 and r_54["was_2_parallel_m_canonicalized"], "Expected 54 -> 27 canonicalization")
    r_864 = evaluate_general_number_field_query({
        "problem_family": "ring_lwe_fhe",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 864, "log2_q": 40, "sigma_e": 3.19},
    })
    _require(r_864["applicability_status"] == "applicable" and r_864["parameters"]["field_analysis"]["m_tr_real_O_E"] == 3, "m=864 check failed")

    # 5. Safe-prime `m = 503` (`p = 2*251 + 1`, `beta = 50`): exponential Part 3 + BKZ-50 Submodule tower vs QP Ideal-SVP!
    r_503_mlwe = evaluate_general_number_field_query({
        "problem_family": "ring_lwe_fhe",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 503, "log2_q": 60, "sigma_e": 3.19, "beta": 50},
    })
    _require(r_503_mlwe["estimates"]["withheld_pending_transfer"][0]["scaling_in_n"] == "exponential", "Expected safe-prime Part 3 exponential")
    for h_row in r_503_mlwe["estimates"]["complete_heuristic"]:
        if h_row.get("bkz_beta") == 50:
            _require(
                h_row["value"] > 1e19,
                f"Safe-prime m=503 beta=50 bypassed q_max=251 Submodule barrier: {h_row}",
            )
    r_503_isvp = evaluate_general_number_field_query({
        "problem_family": "ideal_svp",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 503},
    })
    _require(r_503_isvp["applicability_status"] == "applicable" and r_503_isvp["estimates"]["complete_proved"][0]["scaling_in_n"] == "quasi_polynomial", "Expected safe-prime Ideal-SVP QP")

    # 6. Radical & `abelian_real` witnesses:
    r_rad_zero = evaluate_general_number_field_query({"problem_family": "ideal_svp", "parameters": {"field_type": "radical", "d": 3, "radicand_a": 0}})
    _require(r_rad_zero["applicability_status"] == "inapplicable", f"Expected X^3 - 0 reducible/inapplicable, got {r_rad_zero['applicability_status']}")
    r_rad_sq = evaluate_general_number_field_query({"problem_family": "ideal_svp", "parameters": {"field_type": "radical", "d": 4, "radicand_a": 9}})
    _require(r_rad_sq["applicability_status"] == "inapplicable", "Expected X^4 - 9 reducible/inapplicable")
    r_rad_12 = evaluate_general_number_field_query({"problem_family": "ideal_svp", "parameters": {"field_type": "radical", "d": 12, "radicand_a": 3}})
    _require(
        r_rad_12["applicability_status"] == "applicable"
        and r_rad_12["parameters"]["field_analysis"]["n_K_star"] == 24
        and r_rad_12["parameters"]["field_analysis"]["k_K_star"] == 6,
        f"Expected (n_K_star=24, k_K_star=6) on Q(3^(1/12)), got {r_rad_12['parameters']['field_analysis']}",
    )
    for d_cyc_r, a_cyc_r, m_exp_r in ((4, -36, 12), (4, -576, 12), (8, -16, 16), (16, -256, 32), (8, -1, 16)):
        nf_cr = analyze_number_field_spec({"field_type": "radical", "d": d_cyc_r, "radicand_a": a_cyc_r})
        _require(
            nf_cr["part23_applicable"] is True
            and nf_cr["is_cyclotomic_isomorphic"] is True
            and nf_cr["isomorphic_cyclotomic_conductor"] == m_exp_r
            and nf_cr["maximal_totally_real_subfield_degree"] == d_cyc_r // 2
            and nf_cr["n_K_star"] == d_cyc_r
            and nf_cr["k_K_star"] == 1,
            f"Expected ({d_cyc_r}, {a_cyc_r}) -> Q(zeta_{m_exp_r}) CM cyclotomic, got {nf_cr}",
        )
        r_cr_lwe = evaluate_general_number_field_query({
            "problem_family": "module_lwe",
            "parameters": {"field_type": "radical", "d": d_cyc_r, "radicand_a": a_cyc_r, "k_lwe": 2, "m_samples": 2, "log2_q": 28, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        _require(r_cr_lwe["applicability_status"] == "applicable", f"Expected Module-LWE applicable on ({d_cyc_r}, {a_cyc_r})")
        exp_pow2 = (m_exp_r & (m_exp_r - 1)) == 0
        if exp_pow2:
            _require(r_cr_lwe["estimates"]["withheld_pending_transfer"][0]["evidence_tag"] == "[Proved]", "Expected [Proved] on 2^r cyclotomic")
        else:
            _require(r_cr_lwe["estimates"]["withheld_pending_transfer"][0]["evidence_tag"] != "[Proved]", "Expected non-2^r cyclotomic conditional")
        if m_exp_r == 12 and a_cyc_r == -36:
            r_m12_lwe = evaluate_general_number_field_query({
                "problem_family": "module_lwe",
                "parameters": {"ring_family": "cyclotomic", "conductor_m": 12, "k_lwe": 2, "m_samples": 2, "log2_q": 28, "sigma_s": 1.2, "sigma_e": 1.2},
            })
            _require(
                r_cr_lwe["estimates"]["withheld_pending_transfer"] == r_m12_lwe["estimates"]["withheld_pending_transfer"],
                "Expected (d=4, a=-36) withheld bounds to match conductor_m=12 exactly",
            )
    for d_ab_r, a_ab_r, f0_exp_r in ((4, -9, 2), (4, -100, 2), (8, -1296, 4)):
        nf_ab = analyze_number_field_spec({"field_type": "radical", "d": d_ab_r, "radicand_a": a_ab_r})
        _require(
            nf_ab["part23_applicable"] is False
            and nf_ab["part23_applicability_status"] == "unknown"
            and nf_ab["is_cyclotomic_isomorphic"] is False
            and nf_ab["is_abelian_cm"] is True
            and nf_ab["maximal_totally_real_subfield_degree"] == f0_exp_r,
            f"Expected abelian CM radical ({d_ab_r}, {a_ab_r}) with deg(F_0)={f0_exp_r} and unknown Part-2/3 status, got {nf_ab}",
        )
        r_ab_lwe = evaluate_general_number_field_query({
            "problem_family": "module_lwe",
            "parameters": {"ring_family": "radical", "d": d_ab_r, "radicand_a": a_ab_r, "k_lwe": 2, "m_samples": 2, "log2_q": 32, "sigma_s": 1.0, "sigma_e": 1.0},
        })
        _require(
            r_ab_lwe["applicability_status"] == "unknown"
            and r_ab_lwe["estimates"]["complete_proved"] == []
            and r_ab_lwe["estimates"]["withheld_pending_transfer"] == []
            and r_ab_lwe["estimates"]["complete_heuristic"] == [],
            f"Expected non-cyclotomic abelian CM Module-LWE unknown on ({d_ab_r}, {a_ab_r}), got {r_ab_lwe}",
        )
    for d_nc_r, a_nc_r, f0_nc_r in ((12, -36, 2), (12, -9, 2), (24, -1296, 4)):
        nf_nc = analyze_number_field_spec({"field_type": "radical", "d": d_nc_r, "radicand_a": a_nc_r})
        _require(
            nf_nc["part23_applicable"] is False
            and nf_nc["maximal_totally_real_subfield_degree"] == f0_nc_r
            and f"F_0 of degree {f0_nc_r}" in nf_nc["reason"],
            f"Expected non-CM radical ({d_nc_r}, {a_nc_r}) with deg(F_0)={f0_nc_r}, got {nf_nc}",
        )
    nf_24_m1296 = analyze_number_field_spec({"field_type": "radical", "d": 24, "radicand_a": -1296})
    _require(
        nf_24_m1296["part23_applicable"] is False
        and nf_24_m1296["galois_closure_degree"] == 48
        and nf_24_m1296["n_K_star"] == 48
        and nf_24_m1296["k_K_star"] == 3,
        f"Expected (24, -1296) -> |G|=48, n_K_star=48, k_K_star=3, got {nf_24_m1296}",
    )
    for cm_r_729 in r_729["estimates"]["complete_heuristic"]:
        if bool(cm_r_729.get("conditional_cm_lift", False)):
            _require(
                cm_r_729["evidence_tag"] == "[Heuristic + Conditional CM lift]"
                and cm_r_729["evidence"] == "[Heuristic + Conditional CM lift]",
                f"Missing [Heuristic + Conditional CM lift] on m=729 row: {cm_r_729}",
            )
    for sw_729 in r_729["parameters"]["bkz_beta_sweep"]:
        _require(sw_729["evidence_tag"] == "[Heuristic + Conditional CM lift]", f"Sweep row missing CM tag: {sw_729}")
    r_rad_lwe = evaluate_general_number_field_query({"problem_family": "module_lwe", "parameters": {"field_type": "radical", "d": 8, "radicand_a": 3}})
    _require(r_rad_lwe["applicability_status"] == "inapplicable", "Expected radical LWE inapplicable")
    r_rad_svp = evaluate_general_number_field_query({"problem_family": "ideal_svp", "parameters": {"field_type": "radical", "d": 8, "radicand_a": 3}})
    _require(r_rad_svp["applicability_status"] == "applicable" and r_rad_svp["parameters"]["field_analysis"]["n_K_star"] == 16, "Expected n_K_star=16 on Q(3^{1/8})")

    r_ab_huge_rd = evaluate_general_number_field_query({
        "problem_family": "module_lwe",
        "parameters": {"ring_family": "abelian_real", "n": 256, "rd_E": 1e20, "k_lwe": 2, "m_samples": 2, "log2_q": 30},
    })
    _require(r_ab_huge_rd["applicability_status"] == "inapplicable", f"Expected abelian_real rd_E=1e20 inapplicable, got {r_ab_huge_rd}")
    r_ab_ok = evaluate_general_number_field_query({
        "problem_family": "module_lwe",
        "parameters": {"ring_family": "abelian_real", "n": 256, "rd_E": 2.0, "k_lwe": 2, "m_samples": 2, "log2_q": 48},
    })
    _require(
        r_ab_ok["applicability_status"] == "unknown"
        and r_ab_ok["parameters"]["kannan_rank_k_star"] == 5
        and r_ab_ok["estimates"]["withheld_pending_transfer"] == [],
        f"Expected non-cyclotomic abelian_real Part 2/3 unknown with kannan_rank_k_star == 5, got {r_ab_ok}",
    )

    # 7. Boundary & negative-control witnesses (`sigma_s >> sigma_e`, `NaN`, string `"false"`, `NTRU Prime`):
    r_ch3 = evaluate_general_number_field_query({
        "problem_family": "module_lwe",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 512, "k_lwe": 1, "m_samples": 4, "log2_q": 22, "sigma_s": 25000.0, "sigma_e": 0.5},
    })
    _require(r_ch3["applicability_status"] == "inapplicable", f"Expected sigma_s=25000 inapplicable, got {r_ch3}")
    r_nan = evaluate_general_number_field_query({
        "problem_family": "falcon",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "norm_over_sqrt_q": "nan"},
    })
    _require(r_nan["applicability_status"] == "unknown", f"Expected NaN falcon unknown, got {r_nan}")
    r_sntrup_ntru = evaluate_general_number_field_query({"problem_family": "ntru", "parameters": {"ring_family": "ntru_prime", "p": 761}})
    r_sntrup_svp = evaluate_general_number_field_query({"problem_family": "ideal_svp", "parameters": {"ring_family": "ntru_prime", "p": 761}})
    _require(r_sntrup_ntru["applicability_status"] == "inapplicable" and r_sntrup_svp["applicability_status"] == "inapplicable", "Expected NTRU Prime inapplicable")

    # 8. `QC Lee-KEM`, `NTRU`, `NIST_NTRU_SCHEMES`, and `Falcon`:
    r_lee_ok = evaluate_general_number_field_query({
        "problem_family": "code_based",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 65521, "lee_weight": 705},
    })
    _require(r_lee_ok["estimates"]["withheld_pending_transfer"][0]["evidence_tag"] == "[Proved]", "Expected m=1024 [Proved] real subroutine")
    r_lee_hi = evaluate_general_number_field_query({
        "problem_family": "code_based",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 65521, "lee_weight": 800},
    })
    r_lee_k3_bad = evaluate_general_number_field_query({
        "problem_family": "code_based",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 65521, "k_rank": 3, "lee_weight": 500},
    })
    r_ntru_cyc_ok = evaluate_general_number_field_query({
        "problem_family": "ntru",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 2048, "secret_l2_norm": 22.63},
    })
    _require(
        r_lee_ok["applicability_status"] == "applicable"
        and r_lee_hi["applicability_status"] == "inapplicable"
        and r_lee_k3_bad["applicability_status"] == "inapplicable"
        and r_ntru_cyc_ok["applicability_status"] == "applicable",
        "Lee-KEM / NTRU admissibility boundary check failed",
    )
    for ntru_sch in ("ntruhps2048677", "ntruhps4096821", "ntruhrss701"):
        r_nsch = evaluate_general_number_field_query({"problem_family": "ntru", "parameters": {"scheme": ntru_sch}})
        _require(
            r_nsch["applicability_status"] == "unknown"
            and r_nsch["estimates"]["withheld_pending_transfer"] == [],
            f"Expected named prime-degree {ntru_sch} unknown, got {r_nsch}",
        )
    r_ntru_701_generic = evaluate_general_number_field_query({
        "problem_family": "ntru",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 701, "q": 8192, "weak_key": True},
    })
    _require(
        r_ntru_701_generic["applicability_status"] == "applicable"
        and r_ntru_701_generic["estimates"]["withheld_pending_transfer"][0]["evidence_tag"] != "[Proved]",
        f"Expected generic smooth-real-degree conductor_m=701 conditional Remark 23.10 applicable, got {r_ntru_701_generic}",
    )
    r_falc_std = evaluate_general_number_field_query({
        "problem_family": "falcon",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "key_regime": "standard_ntrugen"},
    })
    r_falc_wk = evaluate_general_number_field_query({
        "problem_family": "falcon",
        "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "key_regime": "sub_minkowski_weak_key"},
    })
    _require(
        r_falc_std["applicability_status"] == "unknown" and r_falc_wk["applicability_status"] == "applicable",
        "General-field Falcon dispatch check failed",
    )

    # 9. Cross-check `_solve_real_or_cm_bootstrap_iv >= part3_bootstrap_iv` across CM `k in {3, 5, 7}` & Real `delta in {4, 6, 10, 14, 26}`:
    for k_chk in (3, 5, 7):
        ref_cm = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(256, k_chk)
        a0_m_c, a0_e_c = ref_cm["snapped_dyadics"]["a0"]
        ln_a0_ref = iv.log(iv.mpf(a0_m_c) * (iv.mpf(2) ** a0_e_c))
        got_cm = _solve_real_or_cm_bootstrap_iv(128, k_chk, is_cm_bishape=True, eta_denom=256, ln_a0_iv=ln_a0_ref)
        _require(
            got_cm["log2_e2e_gates_ub"] >= ref_cm["log2_outer_only_e2e_gates_ub"] - 1e-9,
            f"CM bootstrap underestimated part3_bootstrap_iv at k={k_chk}: {got_cm['log2_e2e_gates_ub']} < {ref_cm['log2_outer_only_e2e_gates_ub']}",
        )
    _require(
        r_729["estimates"]["withheld_pending_transfer"][1]["value"] >= part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(256, 5)["log2_e2e_gates_ub"],
        "Expected m=729 (n=486, k_*=5) conditional CM gates >= ml-kem-512 (n=256, k_*=5)",
    )
    for d_chk in (4, 6, 10, 14, 26):
        ref_on = part3_bootstrap_iv.solve_and_certify_real_on_iv(4, d_chk, skip_inner_ranktwo=True)
        a0_m_r, a0_e_r = ref_on["snapped_dyadics"]["a0"]
        ln_a0_on_ref = iv.log(iv.mpf(a0_m_r) * (iv.mpf(2) ** a0_e_r))
        got_on = _solve_real_or_cm_bootstrap_iv(2, d_chk, is_cm_bishape=False, eta_denom=4, ln_a0_iv=ln_a0_on_ref, m_tr_mult=2)
        _require(
            got_on["log2_e2e_gates_ub"] >= ref_on["log2_outer_only_e2e_gates_ub"] - 1e-9,
            f"Real O_N bootstrap underestimated part3_bootstrap_iv at delta={d_chk}: {got_on['log2_e2e_gates_ub']} < {ref_on['log2_outer_only_e2e_gates_ub']}",
        )

    return {
        "all_self_tests_passed": True,
        "m729_mlwe_real_subroutine_gates_ub": r_729["estimates"]["withheld_pending_transfer"][0]["value"],
        "m729_mlwe_cond_cm_gates_ub": r_729["estimates"]["withheld_pending_transfer"][1]["value"],
        "m729_rlwe_real_subroutine_gates_ub": r_729_rlwe["estimates"]["withheld_pending_transfer"][0]["value"],
        "m729_rlwe_cond_cm_gates_ub": r_729_rlwe["estimates"]["withheld_pending_transfer"][1]["value"],
        "m864_rlwe_real_subroutine_gates_ub": r_864["estimates"]["withheld_pending_transfer"][0]["value"],
        "m503_mlwe_real_subroutine_gates_ub": r_503_mlwe["estimates"]["withheld_pending_transfer"][0]["value"],
        "m503_ideal_svp_proved_gates_ub": r_503_isvp["estimates"]["complete_proved"][0]["value"],
        "q_3_1_12_n_K_star": r_rad_12["parameters"]["field_analysis"]["n_K_star"],
        "qc_lee_512_w705_applicable": True,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="General number-field & cyclotomic tower 60-digit mpmath.iv evaluator")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    parser.add_argument("--custom", "--spec", dest="custom", type=str, help="Evaluate custom JSON specification")
    args = parser.parse_args(argv)

    if args.custom is not None:
        try:
            spec = json.loads(args.custom)
        except ValueError as exc:
            rec = _make_unknown_or_inapplicable_v1(
                {"preset_id": "custom", "problem_family": "unknown"},
                fam="unknown",
                preset_id="custom",
                params={},
                status="unknown",
                scope="CLI JSON query specification parsing and finite-domain validation",
                reason=f"Invalid or out-of-range JSON query specification: {exc}",
                dom_sub="N/A (unknown: invalid or out-of-range JSON specification)",
            )
        else:
            if not isinstance(spec, dict):
                rec = _make_unknown_or_inapplicable_v1(
                    {"preset_id": "custom", "problem_family": "unknown"},
                    fam="unknown",
                    preset_id="custom",
                    params={},
                    status="unknown",
                    scope="CLI JSON query specification parsing and finite-domain validation",
                    reason="--custom/--spec argument must decode to a JSON object.",
                    dom_sub="N/A (unknown: non-object JSON specification)",
                )
            else:
                rec = evaluate_general_number_field_query(spec)
        print(json.dumps(rec, indent=2, allow_nan=False))
        return 0
    res = run_self_tests()
    print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
