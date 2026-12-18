#!/usr/bin/env python3
"""
Standalone First-Principles Applicability & Runtime Evaluator (`evaluator/query_costs.py`).

Evaluates concrete and asymptotic applicability, end-to-end proved upper bounds (`[Proved]` /
`[Cited]`, `direction="<="`), upstream `Part 3` + `Part 5` subroutine bounds withheld pending
`Part 2 -> Part 3` consumer transfer or off-diagonal CM Hermitian lift (`estimates.withheld_pending_transfer`),
complete buildable heuristic estimates (`[Heuristic]`, `direction="estimate"`, zero unbuilt
oracles, including Without-`BKZ` baselines and parameterized `[CN11]` `BKZ-beta` curves), and
standard heuristic `BKZ` core-SVP baselines (`unit="bkz_core_svp_proxy_log2"`) from first
principles in 60-digit outward `mpmath.iv` interval arithmetic for:

  Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
  November 2026, https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf
  (commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b; see `paper_anchor.json`).

Logarithm convention:
  Throughout this repository, `log_2` (`log2_*` in code/JSON) denotes the base-2 logarithm
  and `ln` (`ln_*` in code/JSON) denotes the natural logarithm; by contrast, the November 2026
  manuscript writes unsubscripted `log` for `log_2` and `ln` for the natural logarithm.

Design invariants:
  - Runs standalone under `python3 -I -B -O -W error` (both default `mpmath` and `MPMATH_NOGMPY=1`)
    with zero external package imports beyond the Python standard library and `mpmath`.
  - Zero hardcoded quantum gate/copy lookup tables and zero `round(...)` calls on `<=` bounds:
    all `<=` upper bounds use exact `Decimal` `ROUND_CEILING` + IEEE-754 upward float verification.
  - Zero bare `assert` statements and zero `while` loops; explicit exceptions for all checks.
  - Auto-discovers optional module providers `modules/<03..06_dir>/provider.py` exposing
    `evaluate_for_query_costs(spec)` (and optional `list_module_presets()`) via `importlib.util`.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
for _thr_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

_EVALUATOR_DIR = Path(__file__).resolve().parent
_STAGING_ROOT = _EVALUATOR_DIR.parent
_PRESETS_PATH = _EVALUATOR_DIR / "presets.json"
_PAPER_ANCHOR_PATH = _STAGING_ROOT / "paper_anchor.json"

if str(_EVALUATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_EVALUATOR_DIR))

import mpmath  # noqa: E402
from mpmath import iv  # noqa: E402
import barnes_wall_iv  # noqa: E402
import core_part5_iv  # noqa: E402
import number_field_towers_iv  # noqa: E402
import part3_bootstrap_iv  # noqa: E402


SCHEMA_VERSION = "1.0"
MONOTONE_LOWER_BOUNDS_POINTER = "frontier/OBSTRUCTIONS.md"
OPEN_PROBLEMS_POINTER = "frontier/POTENTIAL_IMPROVEMENTS.md"
PAPER_ANCHOR_POINTER = "paper_anchor.json"

_DEFAULT_PAPER_ANCHOR: Dict[str, Any] = {
    "schema_version": "1.0",
    "authors": "Anthropic",
    "title": "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
    "date": "November 2026",
    "url": "https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf",
    "commit": "6bb031d7ecd6f25331359cd20e5d4333f389da9b",
    "pdf_sha256": "7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22",
    "pages": 283,
    "log_convention": {
        "repository_base2": {"prose_latex": "\\log_2", "identifier_prefix": "log2_"},
        "repository_natural": {"prose_latex": "\\ln", "identifier_prefix": "ln_"},
        "manuscript_base2_latex": "\\log",
        "manuscript_natural_latex": "\\ln",
    },
}

_PROVIDER_MODULE_DIRS: Tuple[str, ...] = (
    "modules/03_cm_bishape_part3",
    "modules/04_rankl_section22_descent",
    "modules/05_mlkem_rlwe_and_fhe",
    "modules/06_mldsa_and_msis",
)

_FORBIDDEN_ORACLE_RE = re.compile(
    r"\b(?:SP-8|SP-9|Falcon\s+O[12]|Cond[-_ ]?Rk1|Model\s+A2)\b"
    r"|shifted[-_ ]jl[-_ ]off[-_ ]cone[-_ ]postulate"
    r"|unspecified\s+(?:non-recursive\s+)?form-construction\s+oracle",
    re.IGNORECASE,
)


class _ParamValidationError(ValueError):
    """Raised when a caller-supplied query parameter has invalid type, NaN/Inf, or malformed boolean."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# =============================================================================
# 1. Exact Outward Decimal/IEEE-754 Rounding, Strict Parsers & `mpmath.iv` Primitives
# =============================================================================


def _iv_upper_float(val_iv: Any) -> float:
    """Convert the upper endpoint of an `mpmath.iv` interval strictly upward to finite IEEE-754 float."""
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    try:
        iv.dps = max(60, old_iv_dps)
        mpmath.mp.dps = max(60, old_mp_dps)
        hi = iv.mpf(val_iv).b
        _require(mpmath.isfinite(mpmath.mpf(hi)), f"Non-finite interval endpoint in _iv_upper_float: {val_iv!r}")
        f_val = float(hi)
        if bool(iv.mpf(f_val).a < hi):
            f_val = math.nextafter(f_val, math.inf)
        _require(math.isfinite(f_val) and not bool(iv.mpf(f_val).a < hi), f"Outward float overflow/failure for {val_iv!r}")
        return f_val
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _iv_lower_float(val_iv: Any) -> float:
    """Convert the lower endpoint of an `mpmath.iv` interval strictly downward to finite IEEE-754 float."""
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    try:
        iv.dps = max(60, old_iv_dps)
        mpmath.mp.dps = max(60, old_mp_dps)
        lo = iv.mpf(val_iv).a
        _require(mpmath.isfinite(mpmath.mpf(lo)), f"Non-finite interval endpoint in _iv_lower_float: {val_iv!r}")
        f_val = float(lo)
        if bool(iv.mpf(f_val).b > lo):
            f_val = math.nextafter(f_val, -math.inf)
        _require(math.isfinite(f_val) and not bool(iv.mpf(f_val).b > lo), f"Downward float failure for {val_iv!r}")
        return f_val
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _is_mp_or_iv_numeric(val: Any) -> bool:
    return hasattr(val, "b") or hasattr(val, "_mpf_")


def _is_accepted_bound_numeric(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float, Decimal, Fraction)):
        return True
    return _is_mp_or_iv_numeric(val)


def _fmt_upper_dec_str(val: Any, decimals: int = 2) -> str:
    """
    Format `val` strictly upward to a `decimals`-place `Decimal` string (`ROUND_CEILING`),
    with zero binary64 pre-casting.
    """
    _require(not isinstance(val, bool), f"Upper bound cannot be bool, got {val!r}")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals!r}")
    if _is_mp_or_iv_numeric(val):
        val = core_part5_iv._dyadic_decimal(val, upper=True)
    dec_extra = (len(val.as_tuple().digits) + 24) if isinstance(val, Decimal) and val.is_finite() else 0
    with localcontext() as ctx:
        ctx.prec = max(100, abs(decimals) + 65, dec_extra)
        quant = Decimal(1).scaleb(-decimals)
        if isinstance(val, Decimal):
            _require(val.is_finite() and val > 0, f"Upper bound must be finite and positive, got {val!r}")
            d_exact = val
        elif isinstance(val, float):
            _require(math.isfinite(val) and val > 0.0, f"Upper bound must be finite and positive, got {val!r}")
            d_exact = Decimal.from_float(val)
        elif isinstance(val, int):
            _require(val > 0, f"Upper bound must be positive, got {val!r}")
            d_exact = Decimal(val)
        elif isinstance(val, Fraction):
            _require(val > 0, f"Upper bound must be positive, got {val!r}")
            ctx.rounding = ROUND_CEILING
            d_exact = Decimal(val.numerator) / Decimal(val.denominator)
        else:
            raise TypeError(f"Unsupported upper-bound numeric type {type(val).__name__}: {val!r}")
        d_ceil = d_exact.quantize(quant, rounding=ROUND_CEILING)
        return format(d_ceil, "f")


def _fmt_sci_ub(val: Any, frac_digits: int = 2) -> str:
    """
    Format an upper bound (`direction = '<='`) in outward-ceiled scientific notation
    (e.g. `4190218665.36 -> '4.20e+09'`), strictly satisfying `Decimal(out) >= exact_bound`
    (never nearest-even `.2e`!).
    """
    _require(not isinstance(val, bool) and frac_digits >= 1, f"Invalid _fmt_sci_ub args: {val!r}, {frac_digits!r}")
    with localcontext() as ctx:
        ctx.prec = 110
        ctx.rounding = ROUND_CEILING
        if isinstance(val, str):
            d_val = Decimal(val)
        elif isinstance(val, Decimal):
            d_val = val
        elif _is_mp_or_iv_numeric(val):
            d_val = Decimal(_fmt_upper_dec_str(val, 16))
        elif isinstance(val, Fraction):
            ctx.rounding = ROUND_CEILING
            d_val = Decimal(val.numerator) / Decimal(val.denominator)
        elif isinstance(val, int):
            d_val = Decimal(val)
        else:
            f_v = float(val)
            _require(math.isfinite(f_v) and f_v > 0.0, f"Scientific upper bound must be finite and > 0, got {val!r}")
            d_val = Decimal.from_float(f_v)
        _require(d_val.is_finite() and d_val > 0, f"Scientific upper bound must be finite and > 0, got {val!r}")
        exp10 = d_val.adjusted()
        quant_m = Decimal(1).scaleb(-frac_digits)
        mant = d_val.scaleb(-exp10).quantize(quant_m, rounding=ROUND_CEILING)
        if mant >= Decimal(10):
            mant = (mant / Decimal(10)).quantize(quant_m, rounding=ROUND_CEILING)
            exp10 += 1
        out_str = f"{format(mant, 'f')}e{exp10:+03d}"
        _require(Decimal(out_str) >= d_val, f"_fmt_sci_ub failed outward check: {out_str} < {d_val}")
        return out_str


def _fmt_upper_float(val: Any, decimals: int = 2) -> float:
    """
    Outward-round an upper bound (`mpmath.iv` interval, `mpmath.mpf`, `Decimal`, `Fraction`, `int`,
    or `float`) strictly upward to `decimals` fractional digits via exact `Decimal` `ROUND_CEILING`,
    ensuring BOTH `Decimal.from_float(f_out) >= exact_bound` AND `Decimal(str(f_out)) >= exact_bound`
    with ZERO inward float fast-path (`_fmt_upper_float(0.1, 2) == 0.11`).
    """
    _require(not isinstance(val, bool), f"Upper bound cannot be bool, got {val!r}")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals!r}")
    if _is_mp_or_iv_numeric(val):
        val = core_part5_iv._dyadic_decimal(val, upper=True)
    dec_extra = (len(val.as_tuple().digits) + 24) if isinstance(val, Decimal) and val.is_finite() else 0
    with localcontext() as ctx:
        ctx.prec = max(100, abs(decimals) + 65, dec_extra)
        quant = Decimal(1).scaleb(-decimals)


        if isinstance(val, float):
            _require(math.isfinite(val) and val > 0.0, f"Upper bound must be finite and positive, got {val!r}")
            d_exact = Decimal.from_float(val)
        elif isinstance(val, Decimal):
            _require(val.is_finite() and val > 0, f"Upper bound must be finite and positive, got {val!r}")
            d_exact = val
        elif isinstance(val, int):
            _require(val > 0, f"Upper bound must be positive, got {val!r}")
            d_exact = Decimal(val)
        elif isinstance(val, Fraction):
            _require(val > 0, f"Upper bound must be positive, got {val!r}")
            ctx.rounding = ROUND_CEILING
            d_exact = Decimal(val.numerator) / Decimal(val.denominator)
        else:
            raise TypeError(f"Unsupported upper-bound numeric type {type(val).__name__}: {val!r}")

        d_ceil = d_exact.quantize(quant, rounding=ROUND_CEILING)
        f_out = float(str(d_ceil))
        for _ in range(4):
            if Decimal.from_float(f_out) >= d_exact and Decimal(str(f_out)) >= d_exact:
                break
            d_ceil = (d_ceil + quant).quantize(quant, rounding=ROUND_CEILING)
            f_out = float(str(d_ceil))
        for _ in range(4):
            if Decimal.from_float(f_out) >= d_exact and Decimal(str(f_out)) >= d_exact:
                break
            f_out = math.nextafter(f_out, math.inf)
        _require(
            math.isfinite(f_out)
            and f_out > 0.0
            and Decimal.from_float(f_out) >= d_exact
            and Decimal(str(f_out)) >= d_exact,
            f"Outward ceiling failed: {f_out} < {d_exact}",
        )
        return f_out


def _fmt_lower_float(val: Any, decimals: int = 2) -> float:
    """
    Downward-round a lower bound (`mpmath.iv` interval, `mpmath.mpf`, `Decimal`, `Fraction`, `int`,
    or `float`) strictly downward to `decimals` fractional digits via exact `Decimal` `ROUND_FLOOR`,
    ensuring BOTH `Decimal.from_float(f_out) <= exact_bound` AND `Decimal(str(f_out)) <= exact_bound`
    with ZERO inward float fast-path (`_fmt_lower_float(0.3, 2) == 0.29`).
    """
    _require(not isinstance(val, bool), f"Lower bound cannot be bool, got {val!r}")
    _require(decimals >= 0, f"decimals must be >= 0, got {decimals!r}")
    if _is_mp_or_iv_numeric(val):
        val = core_part5_iv._dyadic_decimal(val, upper=False)
    dec_extra = (len(val.as_tuple().digits) + 24) if isinstance(val, Decimal) and val.is_finite() else 0
    with localcontext() as ctx:
        ctx.prec = max(100, abs(decimals) + 65, dec_extra)
        quant = Decimal(1).scaleb(-decimals)


        if isinstance(val, float):
            _require(math.isfinite(val), f"Lower bound must be finite, got {val!r}")
            d_exact = Decimal.from_float(val)
        elif isinstance(val, Decimal):
            _require(val.is_finite(), f"Lower bound must be finite, got {val!r}")
            d_exact = val
        elif isinstance(val, int):
            d_exact = Decimal(val)
        elif isinstance(val, Fraction):
            ctx.rounding = ROUND_FLOOR
            d_exact = Decimal(val.numerator) / Decimal(val.denominator)
        else:
            raise TypeError(f"Unsupported lower-bound numeric type {type(val).__name__}: {val!r}")

        d_floor = d_exact.quantize(quant, rounding=ROUND_FLOOR)
        f_out = float(str(d_floor))
        for _ in range(4):
            if Decimal.from_float(f_out) <= d_exact and Decimal(str(f_out)) <= d_exact:
                break
            d_floor = (d_floor - quant).quantize(quant, rounding=ROUND_FLOOR)
            f_out = float(str(d_floor))
        for _ in range(4):
            if Decimal.from_float(f_out) <= d_exact and Decimal(str(f_out)) <= d_exact:
                break
            f_out = math.nextafter(f_out, -math.inf)
        _require(
            math.isfinite(f_out)
            and Decimal.from_float(f_out) <= d_exact
            and Decimal(str(f_out)) <= d_exact,
            f"Downward floor failed: {f_out} > {d_exact}",
        )
        return f_out


def _fmt_est_float(val: Any, decimals: int = 2) -> float:
    """Format a heuristic point estimate (`direction = 'estimate'`) to `decimals` digits via `Decimal`."""
    _require(not isinstance(val, bool), f"Estimate cannot be bool, got {val!r}")
    if _is_mp_or_iv_numeric(val):
        est_f = float(mpmath.mpf(iv.mpf(val).mid))
    elif isinstance(val, Decimal):
        _require(val.is_finite(), f"Estimate must be finite, got {val!r}")
        with localcontext() as ctx:
            ctx.prec = max(90, abs(decimals) + 50, len(val.as_tuple().digits) + 20)
            quant = Decimal(1).scaleb(-decimals)
            return float(str(val.quantize(quant, rounding=ROUND_HALF_EVEN)))
    elif isinstance(val, Fraction):
        with localcontext() as ctx:
            ctx.prec = max(90, abs(decimals) + 50)
            quant = Decimal(1).scaleb(-decimals)
            return float(str((Decimal(val.numerator) / Decimal(val.denominator)).quantize(quant, rounding=ROUND_HALF_EVEN)))
    else:
        est_f = float(val)
    _require(math.isfinite(est_f), f"Estimate must be finite, got {val!r}")
    with localcontext() as ctx:
        ctx.prec = max(90, abs(decimals) + 50)
        d_exact = Decimal.from_float(est_f)
        quant = Decimal(1).scaleb(-decimals)
        return float(str(d_exact.quantize(quant, rounding=ROUND_HALF_EVEN)))


def _get_exact_ub(mapping: Dict[str, Any], key: str) -> Any:
    """
    Extract an exact unrounded upper bound (`Decimal` or `mpmath.iv`) from an engine dict `mapping`,
    preferring `<key>_dec` or `<key>_iv` over pre-cast floats so `_fmt_upper_float` formats once.
    """
    dec_key = f"{key}_dec"
    if dec_key in mapping and mapping[dec_key] is not None:
        return Decimal(str(mapping[dec_key]))
    iv_key = f"{key}_iv"
    if iv_key in mapping and mapping[iv_key] is not None:
        return mapping[iv_key]
    raw = mapping[key]
    if isinstance(raw, str):
        return Decimal(raw)
    return raw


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


def _parse_strict_int(params: Dict[str, Any], key: str, default_val: Optional[int] = None) -> int:
    if key not in params or params[key] is None:
        if default_val is None:
            raise _ParamValidationError(f"Missing required integer parameter {key!r}.")
        out_def = int(default_val)
        if abs(out_def) > _MAX_BINARY64_INT:
            raise _ParamValidationError(
                f"Default parameter {key!r} exceeds finite IEEE-754 binary64 integer range."
            )
        return out_def
    raw = params[key]
    if isinstance(raw, bool):
        raise _ParamValidationError(f"Parameter {key!r} must be an integer, got boolean {raw!r}.")
    out_i: Optional[int] = None
    if isinstance(raw, int):
        out_i = int(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise _ParamValidationError(f"Parameter {key!r} must be a finite exact integer, got {_brief_repr(raw)}.")
        out_i = int(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            try:
                out_i = int(s)
            except (ValueError, OverflowError) as exc:
                raise _ParamValidationError(
                    f"Parameter {key!r} exceeds finite integer parsing limits, got {_brief_repr(raw)}."
                ) from exc
    if out_i is None:
        raise _ParamValidationError(f"Parameter {key!r} must be a finite integer, got {_brief_repr(raw)}.")
    if abs(out_i) > _MAX_BINARY64_INT:
        raise _ParamValidationError(
            f"Parameter {key!r} exceeds finite IEEE-754 binary64 integer range, got {_brief_repr(raw)}."
        )
    return out_i


def _parse_strict_float(params: Dict[str, Any], key: str, default_val: Optional[float] = None) -> float:
    if key not in params or params[key] is None:
        if default_val is None:
            raise _ParamValidationError(f"Missing required numeric parameter {key!r}.")
        try:
            def_f = float(default_val)
        except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
            raise _ParamValidationError(f"Default numeric parameter {key!r} exceeds finite binary64 range.") from exc
        if not math.isfinite(def_f):
            raise _ParamValidationError(f"Default numeric parameter {key!r} must be finite.")
        return def_f
    raw = params[key]
    if isinstance(raw, bool):
        raise _ParamValidationError(f"Parameter {key!r} must be a finite number, got boolean {raw!r}.")
    try:
        if isinstance(raw, str) and "/" in raw:
            val = float(Fraction(raw.strip()))
        else:
            val = float(raw)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError) as exc:
        raise _ParamValidationError(
            f"Parameter {key!r} must be a finite IEEE-754 binary64 number, got {_brief_repr(raw)}."
        ) from exc
    if not math.isfinite(val):
        raise _ParamValidationError(
            f"Parameter {key!r} must be finite (NaN/Inf rejected), got {_brief_repr(raw)}."
        )
    return val


def _parse_strict_bool(params: Dict[str, Any], key: str, default_val: bool = False) -> bool:
    if key not in params or params[key] is None:
        return bool(default_val)
    raw = params[key]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    raise _ParamValidationError(f"Parameter {key!r} must be a boolean (true/false), got {_brief_repr(raw)}.")


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (`NaN`, `+-Inf`) or oversized ints with string diagnostics so `json.dumps(..., allow_nan=False)` never crashes."""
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


_AMBIGUOUS_LOG_MODULUS_KEY_RE = re.compile(r"^(?:l[gn]|log(?:10)?)_q$")


def _reject_ambiguous_log_modulus_keys(mapping: Dict[str, Any]) -> None:
    """Reject non-canonical logarithm modulus keys (`use 'log2_q' or 'q'`)."""
    for k_name, v_val in mapping.items():
        if v_val is not None and isinstance(k_name, str) and _AMBIGUOUS_LOG_MODULUS_KEY_RE.match(k_name):
            raise _ParamValidationError(
                f"Unsupported modulus bit-length parameter {k_name!r}; use canonical 'log2_q' or 'q'."
            )


def _validate_general_nf_params(params: Dict[str, Any]) -> None:
    """Pre-validate numeric/boolean fields before delegating to `number_field_towers_iv`."""
    _reject_ambiguous_log_modulus_keys(params)
    for int_k in ("conductor_m", "d", "radicand_a", "p", "n", "N", "m", "k_lwe", "m_samples", "k_rank", "q", "beta", "bkz_beta"):
        if int_k in params and params[int_k] is not None:
            _parse_strict_int(params, int_k)
    for flt_k in ("log2_q", "sigma_s", "sigma_e", "rd_E", "rd_K", "lee_weight", "secret_l2_norm", "norm_over_sqrt_q"):
        if flt_k in params and params[flt_k] is not None:
            _parse_strict_float(params, flt_k)
    for bool_k in ("sub_minkowski", "weak_key", "has_complex_structure_J", "show_beta_sweep"):
        if bool_k in params and params[bool_k] is not None:
            _parse_strict_bool(params, bool_k)


def _iv_log2(x_iv: Any) -> Any:
    return iv.log(x_iv) / iv.log(iv.mpf(2))


def _extract_bkz_sweep_options(params: Dict[str, Any]) -> Tuple[Optional[int], bool]:
    b_main = _parse_strict_int(params, "beta") if ("beta" in params and params["beta"] is not None) else None
    b_alt = _parse_strict_int(params, "bkz_beta") if ("bkz_beta" in params and params["bkz_beta"] is not None) else None
    if b_main is not None and b_alt is not None and b_main != b_alt:
        raise _ParamValidationError(
            f"Conflicting 'beta' ({b_main}) and 'bkz_beta' ({b_alt}) parameters."
        )
    bkz_beta: Optional[int] = b_main if b_main is not None else b_alt
    if bkz_beta is not None and bkz_beta < 50:
        raise _ParamValidationError(
            f"Section 22 BKZ blocksize beta must be an integer >= 50, got {bkz_beta!r}."
        )
    show_sweep = _parse_strict_bool(params, "show_beta_sweep", False)
    return bkz_beta, show_sweep


def _reject_part3_bkz_beta_on_part5_family(params: Dict[str, Any], family_name: str) -> None:
    """Reject Section-22 Part-3 BKZ-beta Wishart form-seeding parameters on Part-5-only families."""
    bkz_beta, show_sweep = _extract_bkz_sweep_options(params)
    if bkz_beta is not None or show_sweep:
        raise _ParamValidationError(
            f"Section 22 BKZ-beta Wishart form seeding parameter ('beta' / 'bkz_beta' / 'show_beta_sweep') "
            f"does not apply to Part 4/5 family {family_name!r} (use 'beta_in_bits' for input Gram bit-length)."
        )


def _evaluate_part3_tiers_checked(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    try:
        return part3_bootstrap_iv.evaluate_part3_complete_tiers(*args, **kwargs)
    except ValueError as exc:
        if "bkz_beta" in str(exc) or "BKZ-beta" in str(exc):
            raise _ParamValidationError(str(exc)) from exc
        raise


def _extract_log2_q_param(params: Dict[str, Any], default_val: float) -> float:
    """Extract canonical base-2 modulus bit-length `log2_q` (`or math.log2(q)`), rejecting ambiguous log-modulus keys."""
    _reject_ambiguous_log_modulus_keys(params)
    if "log2_q" in params and params["log2_q"] is not None:
        return _parse_strict_float(params, "log2_q")
    if "q" in params and params["q"] is not None:
        q_val = _parse_strict_float(params, "q")
        if q_val <= 0.0:
            return q_val
        return math.log2(q_val)
    return float(default_val)


def _resolve_spec_and_params_log2_q(spec: Dict[str, Any]) -> Optional[float]:
    """Validate top-level / nested `log2_q` and reject any non-canonical logarithm-of-modulus keys."""
    _reject_ambiguous_log_modulus_keys(spec)
    params = spec.get("parameters") if isinstance(spec.get("parameters"), dict) else {}
    _reject_ambiguous_log_modulus_keys(params)
    found: List[Tuple[str, float]] = []
    for src_lbl, src_d in (("top-level", spec), ("parameters", params)):
        if "log2_q" in src_d and src_d["log2_q"] is not None:
            found.append((f"{src_lbl}.log2_q", _parse_strict_float(src_d, "log2_q")))
    if not found:
        return None
    base_lbl, base_val = found[0]
    base_q = Fraction(base_val)
    for other_lbl, other_val in found[1:]:
        if Fraction(other_val) != base_q:
            raise _ParamValidationError(
                f"Conflicting 'log2_q' values ({base_lbl}={base_val!r} vs {other_lbl}={other_val!r})."
            )
    return base_val


@lru_cache(maxsize=64)
def certify_radial_banaszczyk_t0_iv(n_ring: int) -> Dict[str, Any]:
    """
    Certify in 60-digit outward `mpmath.iv` the radial Banaszczyk ideal constant `t_0(n_ring)`
    satisfying `(c^2 * exp(1 - c^2))^{n_ring / 2} <= 1/3` (`c = t_0 * sqrt(2*pi / n_ring) > 1`)
    for rank-1 ideals dividing `q R` in `R = Z[x]/(x^{n_ring} + 1)`, capped by `Fact 12.3`
    `t_0^{paper}(n_ring) = 10 * (ln(n_ring) + 2)`.
    """
    _require(n_ring >= 4 and (n_ring & (n_ring - 1)) == 0, f"n_ring must be a power of two >= 4, got {n_ring}")
    old_dps = iv.dps
    try:
        iv.dps = 60
        n_iv = iv.mpf(n_ring)
        scale_iv = iv.sqrt(n_iv / (iv.mpf(2) * iv.pi))
        one_third = iv.mpf(1) / iv.mpf(3)

        lo_num = 1000001
        hi_num = 8000000
        denom = 1000000
        for _ in range(32):
            mid = (lo_num + hi_num) // 2
            c_cand = iv.mpf(mid) / iv.mpf(denom)
            c2 = c_cand * c_cand
            beta_iv = (c2 * iv.exp(iv.mpf(1) - c2)) ** (n_ring // 2)
            if bool(beta_iv.b <= one_third.a):
                hi_num = mid
            else:
                lo_num = mid + 1

        c_cert = iv.mpf(hi_num) / iv.mpf(denom)
        c2_cert = c_cert * c_cert
        beta_cert = (c2_cert * iv.exp(iv.mpf(1) - c2_cert)) ** (n_ring // 2)
        _require(bool(beta_cert.b <= one_third.a), f"Failed radial Banaszczyk certification at N={n_ring}")

        t0_rad_iv = c_cert * scale_iv
        t0_fact12_3_iv = iv.mpf(10) * (iv.log(n_iv) + iv.mpf(2))
        use_cap = bool(t0_fact12_3_iv.b < t0_rad_iv.a)
        best_iv = t0_fact12_3_iv if use_cap else t0_rad_iv
        log2_best_iv = _iv_log2(best_iv)
        return {
            "t0_ub": _iv_upper_float(best_iv),
            "t0_ub_dec": _fmt_upper_dec_str(best_iv, 12),
            "log2_t0_ub": _iv_upper_float(log2_best_iv),
            "log2_t0_ub_dec": _fmt_upper_dec_str(log2_best_iv, 12),
            "t0_fact12_3_ub": _iv_upper_float(t0_fact12_3_iv),
            "uses_fact12_3_cap": 1.0 if use_cap else 0.0,
        }
    finally:
        iv.dps = old_dps


@lru_cache(maxsize=16)
def _certify_mlkem_list_sizes_iv(k_lwe: int, eta_cbd: int) -> Dict[str, int]:
    """
    Certify in 60-digit `mpmath.iv` for NIST ML-KEM (`n = 256, q = 3329, d = m = k_lwe`)
    both:
      1. `j_asym`: least integer `J >= 1` with `v_J < gamma_0(eta -> 0^+)` under Theorem C `(Small ratio)`,
         and `k_star_asym = max(2*k_lwe + 1, 2*J - 1)` (`J = 3, 3, 6 -> k_* = 5, 7, 11`);
      2. `j_hoeff`: least integer `J >= 1` achieved at `0 < eta <= 1` where Theorem C(a)'s
         Hoeffding failure bound `12 (3/2)^k ln(2q) exp(-eta n / 5) + exp(-eta^2 k n / B_0^4) <= 1/2`,
         and `k_star_hoeff = max(2*k_lwe + 1, 2*J - 1)` (`J = 6, 5, 15 -> k_* = 11, 9, 29`).
    """
    old_iv_dps, old_mp_dps = iv.dps, mpmath.mp.dps
    iv.dps = max(60, old_iv_dps)
    mpmath.mp.dps = max(60, old_mp_dps)
    try:
        k_tot = 2 * k_lwe
        n_iv = iv.mpf(256)
        q_iv = iv.mpf(3329)
        sig_sq_iv = iv.mpf(eta_cbd) / iv.mpf(2)
        sig_iv = iv.sqrt(sig_sq_iv)
        b0_4_iv = (iv.mpf(eta_cbd) ** 4) / (sig_sq_iv ** 2)
        gam_asym_iv = iv.sqrt(q_iv) / (sig_iv * iv.sqrt(iv.mpf(k_tot) * n_iv))

        def _least_j_below(gam_iv_val: Any) -> int:
            ln_gam = iv.log(gam_iv_val)
            for j_cand in range(1, 256):
                ln_vj = (iv.mpf(j_cand + 1) * iv.log(iv.mpf(j_cand + 1)) - iv.mpf(j_cand) * iv.log(iv.mpf(j_cand))) / iv.mpf(2 * j_cand)
                if bool(ln_vj.b < ln_gam.a):
                    return j_cand
            raise RuntimeError(f"No J <= 255 found for gamma={gam_iv_val}")

        j_asym = _least_j_below(gam_asym_iv)
        best_j_hoeff = 256
        half_iv = iv.mpf(1) / iv.mpf(2)
        pref_iv = iv.mpf(12) * ((iv.mpf(3) / iv.mpf(2)) ** k_tot) * iv.log(iv.mpf(2) * q_iv)
        for step in range(1000, 3001):
            eta_iv = iv.mpf(step) / iv.mpf(10000)
            p_fail_iv = pref_iv * iv.exp(-eta_iv * n_iv / iv.mpf(5)) + iv.exp(-(eta_iv ** 2) * iv.mpf(k_tot) * n_iv / b0_4_iv)
            if bool(p_fail_iv.b <= half_iv.a):
                gam_eta_iv = gam_asym_iv / (iv.mpf(2) ** eta_iv)
                if bool(gam_eta_iv.a > iv.mpf("1.01").b):
                    j_h = _least_j_below(gam_eta_iv)
                    if j_h < best_j_hoeff:
                        best_j_hoeff = j_h
        _require(best_j_hoeff < 256, f"Failed to certify non-vacuous Hoeffding J for k_lwe={k_lwe}")
        return {
            "j_asym": j_asym,
            "k_star_asym": max(k_tot + 1, 2 * j_asym - 1),
            "j_hoeff": best_j_hoeff,
            "k_star_hoeff": max(k_tot + 1, 2 * best_j_hoeff - 1),
        }
    finally:
        iv.dps, mpmath.mp.dps = old_iv_dps, old_mp_dps


def _gsa_log2_delta(beta: int) -> float:
    """Chen-Nguyen `[CN11]` asymptotic GSA `log_2(delta_beta)` for `beta >= 36`."""
    b = float(max(36, beta))
    return (math.log2(b / (2.0 * math.pi * math.e)) + math.log2(math.pi * b) / b) / (2.0 * (b - 1.0))


def _estimate_primal_usvp_bkz_beta(
    n_ring: int,
    k_lwe: int,
    log2_q: float,
    sigma_s: float,
    sigma_e: float,
    *,
    m_max_samples: Optional[int] = None,
) -> int:
    """Standard `[ADPS16]` primal-uSVP GSA blocksize estimate optimizing sample count `m_rows`."""
    best_beta = 8192
    d_sec = k_lwe * n_ring
    log2_ratio_s = math.log2(max(1e-9, sigma_e / max(1e-9, sigma_s)))
    hi_rows = int(m_max_samples) if m_max_samples is not None else (3 * d_sec)
    lo_rows = max(32, min(hi_rows, d_sec // 2))
    step = max(1, (hi_rows - lo_rows) // 80)
    cand_rows = list(range(lo_rows, hi_rows + 1, step)) + ([hi_rows] if hi_rows >= lo_rows else [lo_rows])
    for m_rows in cand_rows:
        d_tot = d_sec + m_rows + 1
        log2_vol = float(m_rows) * float(log2_q) + float(d_sec) * log2_ratio_s
        rhs_log2 = log2_vol / float(d_tot) - math.log2(max(1e-9, sigma_e))
        found = d_tot
        for beta in range(40, min(8192, d_tot) + 1):
            lhs = 0.5 * math.log2(float(beta)) - float(2 * beta - d_tot - 1) * _gsa_log2_delta(beta)
            if lhs <= rhs_log2:
                found = beta
                break
        if found < best_beta:
            best_beta = found
    return best_beta


def _estimate_msis_dkl18_bkz_beta(n_ring: int, k_rows: int, l_cols: int, q: int, b_inf: int) -> int:
    """First-principles `[DKL+18, Sec. 5.1]` Module-SIS GSA blocksize optimizing lattice subdimension `d_tot`."""
    log2_q = math.log2(float(q))
    d_max = n_ring * (k_rows + l_cols + 1)
    best_beta = d_max
    for d_tot in range(n_ring * k_rows + 64, d_max + 1, 8):
        rhs = 0.5 * math.log2(float(d_tot) / 1.35) + math.log2(float(b_inf)) - (float(n_ring * k_rows) / float(d_tot)) * log2_q
        if rhs <= 0.0:
            continue
        for beta in range(40, d_tot + 1):
            if float(d_tot) * _gsa_log2_delta(beta) <= rhs:
                if beta < best_beta:
                    best_beta = beta
                break
    return best_beta


def _largest_odd_prime_factor(num: int) -> int:
    val = abs(int(num))
    for _ in range(val.bit_length() + 1):
        if val <= 1 or (val & 1) == 1:
            break
        val >>= 1
    if val <= 1:
        return 2
    best = 2
    limit = int(math.isqrt(val)) + 1
    for d in range(3, limit + 1, 2):
        if val % d == 0:
            best = d
            for _ in range(64):
                if val % d != 0:
                    break
                val //= d
    if val > 1:
        best = max(best, val)
    return best


def _certify_fhe_weyl_degree_m_cert(n_ring: int, log2_q: int, is_tern: bool, sigma_e: float = 3.19) -> int:
    """Certify the minimum `Proposition 12.7` `Sym^m` Weyl degree `m_cert >= 1` clearing radial Banaszczyk."""
    sig_s_tern = math.sqrt(2.0 / 3.0)
    if is_tern:
        sig_e_eff = max(sig_s_tern, float(sigma_e))
        sig_geom = 2.0 * sig_s_tern if sig_e_eff <= 4.0 * sig_s_tern else math.sqrt(sig_s_tern * sig_e_eff)
    else:
        sig_geom = float(sigma_e)
    gap_bits = 0.5 * float(log2_q) - math.log2(4.0 * math.sqrt(2.0 * float(n_ring)) * sig_geom)
    log2_t0 = certify_radial_banaszczyk_t0_iv(n_ring)["log2_t0_ub"]
    for m_deg in range(1, 32):
        dim_sym = ((m_deg + 1) * (m_deg + 2)) // 2
        req_bits = 0.5 * math.log2(float(n_ring * dim_sym)) + log2_t0 + 1.2
        if float(m_deg) * gap_bits >= req_bits:
            return m_deg
    return 32


@lru_cache(maxsize=32)
def _cited_manuscript_unit_svp_bounds(n: int) -> Tuple[Decimal, Decimal, Decimal]:
    """
    Evaluate from first principles the `[Cited]` Manuscript Part 5 `Theorem 38.3(d)` (`R_1 = 12 n`,
    schoolbook `Prep`) `(copies_log2, gates_log2)` and Part 1 `Theorem 5.2` `gates_log2` at rank `n`,
    returning exact outward `Decimal` bounds.
    """
    b_in = 2 * n * n
    log2_r_paper = math.log2(float((12 * n) ** 2))
    on_p5 = core_part5_iv.eval_part5_core_iv(
        "proved",
        n,
        1,
        log2_R_val=log2_r_paper,
        log2_R1_sq=log2_r_paper,
        allow_4b_imin2=False,
        beta_in_bits=b_in,
        use_rns_mw01=False,
    )
    a0_p5 = core_part5_iv.eval_a0_short_dual_iv(n, beta_in_bits=b_in, mode="proved", use_rns_mw01=False)
    c_p5 = Decimal(_fmt_upper_dec_str(max(Decimal(str(_get_exact_ub(on_p5, "log2_N_copy"))), Decimal(str(_get_exact_ub(a0_p5, "log2_N_copy")))) + Decimal("0.01"), 4))
    g_p5 = Decimal(_fmt_upper_dec_str(max(Decimal(str(_get_exact_ub(on_p5, "log2_G_total_schoolbook"))), Decimal(str(_get_exact_ub(a0_p5, "log2_G_total")))) + Decimal("0.01"), 4))
    on_p1 = core_part5_iv.eval_part5_core_iv(
        "proved",
        n,
        n,
        log2_R_val=log2_r_paper,
        log2_R1_sq=log2_r_paper,
        allow_4b_imin2=False,
        beta_in_bits=b_in,
        use_rns_mw01=False,
    )
    g_p1 = Decimal(_fmt_upper_dec_str(Decimal(str(_get_exact_ub(on_p1, "log2_G_total_schoolbook"))) + Decimal("0.01"), 4))
    return c_p5, g_p5, g_p1


# =============================================================================
# 2. Published Cryptographic Parameter Specifications (Input Definitions Only)
# =============================================================================

# NIST FIPS 203 ML-KEM input parameters `(k_lwe, eta_cbd, j1_iid_fraction_str)`
# (`J_asym = 3, 3, 6` and `J_hoeffding = 6, 5, 15` are certified dynamically by `_certify_mlkem_list_sizes_iv`):
_FIPS203_MLKEM_SPECS: Dict[str, Tuple[int, int, str]] = {
    "ml-kem-512": (2, 3, "99.84%"),
    "ml-kem-768": (3, 2, "99.985%"),
    "ml-kem-1024": (4, 2, "99.65%"),
}

# NIST FIPS 204 ML-DSA input parameters `(k_rows, l_cols, eta_inf, gamma1, gamma2, m_sub_wc, m_sub_heur)`:
_FIPS204_MLDSA_SPECS: Dict[str, Tuple[int, int, int, int, int, int, int]] = {
    "ml-dsa-44": (4, 4, 2, 131072, 95232, 2, 2),
    "ml-dsa-65": (6, 5, 4, 524288, 261888, 3, 3),
    "ml-dsa-87": (8, 7, 2, 524288, 261888, 4, 3),
}

# Module 03 exact one-step diagonal conjugate-invariant bi-shape dimension shortfalls (`k_* -> missing Hermitian dim`):
_DIAGONAL_BISHAPE_SHORTFALLS: Dict[int, int] = {
    5: 1395100,
    7: 374210256,
    9: 22730721552,
}

# Bossuat et al. (IACR CiC 2025 Table 5.2) 44 FHE Ring-LWE benchmark sets:
# `(lambda_target, N, dist_lower) -> (log2_q, published_bkz_beta)`
_CIC2025_TABLE52_INPUTS: Dict[Tuple[int, int, str], Tuple[int, int]] = {
    (128, 1024, "ternary"): (26, 366),
    (128, 1024, "gaussian"): (28, 365),
    (128, 2048, "ternary"): (53, 346),
    (128, 2048, "gaussian"): (55, 346),
    (128, 4096, "ternary"): (106, 341),
    (128, 4096, "gaussian"): (108, 341),
    (128, 8192, "ternary"): (214, 334),
    (128, 8192, "gaussian"): (216, 334),
    (128, 16384, "ternary"): (430, 330),
    (128, 16384, "gaussian"): (432, 330),
    (128, 32768, "ternary"): (868, 325),
    (128, 32768, "gaussian"): (870, 325),
    (128, 65536, "ternary"): (1747, 322),
    (128, 65536, "gaussian"): (1749, 322),
    (128, 131072, "ternary"): (3523, 318),
    (128, 131072, "gaussian"): (3525, 318),
    (192, 2048, "ternary"): (36, 590),
    (192, 2048, "gaussian"): (38, 590),
    (192, 4096, "ternary"): (73, 576),
    (192, 4096, "gaussian"): (75, 576),
    (192, 8192, "ternary"): (147, 569),
    (192, 8192, "gaussian"): (149, 568),
    (192, 16384, "ternary"): (297, 560),
    (192, 16384, "gaussian"): (299, 560),
    (192, 32768, "ternary"): (597, 555),
    (192, 32768, "gaussian"): (599, 555),
    (192, 65536, "ternary"): (1199, 552),
    (192, 65536, "gaussian"): (1201, 552),
    (192, 131072, "ternary"): (2411, 548),
    (192, 131072, "gaussian"): (2413, 548),
    (256, 2048, "ternary"): (27, 852),
    (256, 2048, "gaussian"): (30, 815),
    (256, 4096, "ternary"): (56, 818),
    (256, 4096, "gaussian"): (58, 817),
    (256, 8192, "ternary"): (114, 800),
    (256, 8192, "gaussian"): (116, 800),
    (256, 16384, "ternary"): (230, 792),
    (256, 16384, "gaussian"): (232, 791),
    (256, 32768, "ternary"): (462, 787),
    (256, 32768, "gaussian"): (464, 787),
    (256, 65536, "ternary"): (929, 782),
    (256, 65536, "gaussian"): (931, 782),
    (256, 131072, "ternary"): (1866, 777),
    (256, 131072, "gaussian"): (1868, 777),
}


def _build_cic2025_table52_sets() -> Dict[Tuple[int, int, str], Tuple[int, int, float, float, float, int]]:
    out: Dict[Tuple[int, int, str], Tuple[int, int, float, float, float, int]] = {}
    for (lam, n_ring, dist_low), (log2_q, beta_pub) in _CIC2025_TABLE52_INPUTS.items():
        cl21_b = _fmt_est_float(0.257 * float(beta_pub), 1)
        cl21_t = _fmt_est_float(cl21_b + 7.0 + math.log2(16.0 * float(n_ring)), 1)
        bdgl_b = _fmt_est_float(0.292 * float(beta_pub), 1)
        m_cert = _certify_fhe_weyl_degree_m_cert(n_ring, log2_q, dist_low == "ternary")
        out[(lam, n_ring, dist_low)] = (log2_q, beta_pub, cl21_b, cl21_t, bdgl_b, m_cert)
    return out


_CIC2025_TABLE52_SETS: Dict[Tuple[int, int, str], Tuple[int, int, float, float, float, int]] = _build_cic2025_table52_sets()


# =============================================================================
# 3. Schema Validation & Optional Dynamic Module Provider Discovery
# =============================================================================


def _default_source_module(problem_family: str, preset_id: str) -> str:
    pid = preset_id.lower()
    if problem_family in ("unit_svp", "dual_dgs", "ideal_svp", "z_lip"):
        return "modules/01_core_collimation_and_dgs"
    if problem_family == "barnes_wall_lip":
        return "modules/02_generalized_integral_lattices"
    if problem_family == "part3_subroutine":
        return "modules/03_cm_bishape_part3"
    if problem_family == "module_sis" or ("ml-dsa" in pid and problem_family == "module_lwe"):
        return "modules/06_mldsa_and_msis"
    if problem_family in ("module_lwe", "ring_lwe_fhe"):
        return "modules/05_mlkem_rlwe_and_fhe"
    if problem_family in ("falcon", "ntru"):
        return "modules/07_falcon_ntru_and_orders"
    if problem_family == "code_based":
        return "modules/08_number_fields_and_codes"
    return "evaluator/query_costs.py"


_ALLOWED_SCALING_IN_N: Tuple[str, ...] = (
    "quasi_polynomial",
    "polynomial",
    "exponential",
    "not_established",
)
_QUASIPOLY_WORD_RE = re.compile(r"quasi[- ]?polynomial", re.IGNORECASE)


def _normalize_estimate_row(
    row: Dict[str, Any],
    *,
    default_source: str,
    allowed_evidence: Optional[Tuple[str, ...]],
    expected_direction: str,
    allowed_units: Tuple[str, ...],
    is_withheld_bucket: bool = False,
    from_provider: bool = False,
) -> Dict[str, Any]:
    r = dict(row)
    if r.get("unit") == "quantum_gates_log2":
        r["unit"] = "log2_elementary_quantum_gates"
    ev = r.get("evidence_tag") or r.get("evidence")
    if expected_direction == "estimate" and bool(r.get("conditional_cm_lift", False)) and ev == "[Heuristic]":
        ev = "[Heuristic + Conditional CM lift]"
    if allowed_evidence is not None:
        _require(ev in allowed_evidence, f"Invalid evidence tag {ev!r} (expected one of {allowed_evidence}): {r}")
    else:
        _require(
            isinstance(ev, str) and ev.startswith("[") and ev.endswith("]"),
            f"Withheld subroutine row requires bracketed evidence_tag, got {ev!r}: {r}",
        )
    r["evidence_tag"] = ev
    r["evidence"] = ev
    alg_id = r.get("algorithm_id") or r.get("tier_id") or r.get("baseline_id") or r.get("id")
    _require(isinstance(alg_id, str) and bool(alg_id.strip()), f"Estimate row missing algorithm_id/tier_id: {r}")
    r["algorithm_id"] = alg_id
    desc = r.get("description") or r.get("label")
    _require(isinstance(desc, str) and bool(desc.strip()), f"Estimate row missing description/label: {r}")
    r["description"] = desc
    r.setdefault("label", desc)
    r.setdefault("source_module", default_source)
    inner_sub = r.get("inner_subroutine_cost")
    _require(
        isinstance(inner_sub, str) and bool(inner_sub.strip()),
        f"Estimate row missing non-empty inner_subroutine_cost: {r}",
    )
    scaling = r.get("scaling_in_n")
    _require(
        scaling in _ALLOWED_SCALING_IN_N,
        f"Estimate row scaling_in_n={scaling!r} must be one of {_ALLOWED_SCALING_IN_N}: {r}",
    )
    scaling_param = r.get("scaling_parameter")
    _require(
        isinstance(scaling_param, str) and bool(scaling_param.strip()),
        f"Estimate row missing non-empty scaling_parameter: {r}",
    )
    combined_lbl = f"{r.get('label', '')} {desc}"
    if _QUASIPOLY_WORD_RE.search(combined_lbl):
        _require(
            scaling == "quasi_polynomial",
            f"Row label/description mentions 'quasi-polynomial' while scaling_in_n={scaling!r} "
            f"(inner_subroutine_cost={inner_sub!r}): {r}",
        )
    _require(r.get("direction") == expected_direction, f"Row must have direction={expected_direction!r}: {r}")
    _require(r.get("unit") in allowed_units, f"Row unit={r.get('unit')!r} must be in {allowed_units}: {r}")
    val_dec_str = r.pop("value_dec", None)
    val_in = Decimal(str(val_dec_str)) if val_dec_str is not None else r.get("value")
    _require(
        val_in is not None and _is_accepted_bound_numeric(val_in),
        f"Estimate row value={r.get('value')!r} must be a finite positive numeric int/float/Decimal/Fraction/iv (excluding bool): {r}",
    )
    if expected_direction == "<=":
        r["value"] = _fmt_upper_float(val_in, 2)
    elif expected_direction == ">=":
        r["value"] = _fmt_lower_float(val_in, 2)
    else:
        val_est = _fmt_est_float(val_in, 2) if not isinstance(val_in, (int, float)) else float(val_in)
        _require(
            math.isfinite(val_est) and val_est > 0.0,
            f"Estimate row value={r.get('value')!r} must be finite and positive: {r}",
        )
        r["value"] = val_est

    cp_dec_str = r.pop("copies_log2_dec", None)
    if ("copies_log2" in r and r["copies_log2"] is not None) or cp_dec_str is not None:
        cp_val = Decimal(str(cp_dec_str)) if cp_dec_str is not None else r["copies_log2"]
        _require(
            _is_accepted_bound_numeric(cp_val),
            f"Estimate row copies_log2={cp_val!r} must be None or a finite positive numeric int/float/Decimal/Fraction/iv (excluding bool): {r}",
        )
        if expected_direction == "<=":
            r["copies_log2"] = _fmt_upper_float(cp_val, 2)
        elif expected_direction == ">=":
            r["copies_log2"] = _fmt_lower_float(cp_val, 2)
        else:
            cp_est = _fmt_est_float(cp_val, 2) if not isinstance(cp_val, (int, float)) else float(cp_val)
            _require(math.isfinite(cp_est) and cp_est > 0.0, f"Estimate row copies_log2={cp_val!r} must be finite and positive: {r}")
            r["copies_log2"] = cp_est
    if "blocksize_beta" in r and r["blocksize_beta"] is not None:
        bb_val = r["blocksize_beta"]
        _require(
            isinstance(bb_val, int) and not isinstance(bb_val, bool) and bb_val >= 2,
            f"Estimate row blocksize_beta={bb_val!r} must be None or an integer >= 2 (excluding bool): {r}",
        )
    for cls_key in ("inner_classical_ops_per_visit_log2", "inner_classical_ops_log2"):
        cls_dec_str = r.pop(f"{cls_key}_dec", None)
        if (cls_key in r and r[cls_key] is not None) or cls_dec_str is not None:
            cv = Decimal(str(cls_dec_str)) if cls_dec_str is not None else r[cls_key]
            _require(
                _is_accepted_bound_numeric(cv),
                f"Estimate row {cls_key}={cv!r} must be a finite non-negative numeric value: {r}",
            )
            if expected_direction == "<=":
                cv_f = _fmt_upper_float(cv, 2)
            elif expected_direction == ">=":
                cv_f = _fmt_lower_float(cv, 2)
            else:
                cv_f = _fmt_est_float(cv, 2) if not isinstance(cv, (int, float)) else float(cv)
            _require(math.isfinite(cv_f) and cv_f >= 0.0, f"Estimate row {cls_key}={cv!r} must be finite and >= 0: {r}")
            r[cls_key] = cv_f
    if is_withheld_bucket:
        _require(
            isinstance(r.get("scope_note"), str) and bool(str(r["scope_note"]).strip()),
            f"Withheld subroutine row missing non-empty scope_note: {r}",
        )
        obligs = r.get("transfer_obligations")
        _require(
            isinstance(obligs, (list, tuple)) and len(obligs) >= 1 and all(isinstance(x, str) and bool(x.strip()) for x in obligs),
            f"Withheld subroutine row missing non-empty transfer_obligations list: {r}",
        )
        r["transfer_obligations"] = list(obligs)
    return r


def _validate_and_finalize_record(rec: Dict[str, Any], *, from_provider: bool = False) -> Dict[str, Any]:
    """Validate and normalize all `schema_version = '1.0'` invariants on an evaluator output record."""
    out = dict(rec)
    out["schema_version"] = SCHEMA_VERSION
    out.setdefault("paper_anchor_pointer", PAPER_ANCHOR_POINTER)
    out.setdefault("monotone_lower_bounds_pointer", MONOTONE_LOWER_BOUNDS_POINTER)
    out.setdefault("open_problems_pointer", OPEN_PROBLEMS_POINTER)

    required_keys = (
        "schema_version",
        "preset_id",
        "problem_family",
        "label",
        "input_model",
        "parameters",
        "applicability_status",
        "applicability_scope",
        "applicability_reason",
        "dominant_subroutine",
        "estimates",
        "comparison_summary",
        "monotone_lower_bounds_pointer",
        "open_problems_pointer",
        "notes",
    )
    for key in required_keys:
        _require(key in out, f"Evaluator output missing required key {key!r}")

    _require(
        out["applicability_status"] in ("applicable", "inapplicable", "unknown"),
        f"Invalid applicability_status={out['applicability_status']!r}",
    )

    ests_raw = out["estimates"]
    _require(isinstance(ests_raw, dict), "'estimates' must be a dict")
    for sub_k in ("complete_proved", "complete_heuristic", "bkz_baselines"):
        _require(sub_k in ests_raw and isinstance(ests_raw[sub_k], list), f"estimates[{sub_k!r}] must be a list")
    withheld_raw = ests_raw.get("withheld_pending_transfer", [])
    _require(isinstance(withheld_raw, list), "estimates['withheld_pending_transfer'] must be a list")

    def_src = _default_source_module(str(out["problem_family"]), str(out["preset_id"]))
    out["estimates"] = {
        "complete_proved": [
            _normalize_estimate_row(
                row,
                default_source=def_src,
                allowed_evidence=("[Proved]", "[Cited]"),
                expected_direction="<=",
                allowed_units=("log2_elementary_quantum_gates", "log2_copies"),
                from_provider=from_provider,
            )
            for row in ests_raw["complete_proved"]
        ],
        "withheld_pending_transfer": [
            _normalize_estimate_row(
                row,
                default_source=def_src,
                allowed_evidence=None,
                expected_direction="<=",
                allowed_units=("log2_elementary_quantum_gates", "log2_copies"),
                is_withheld_bucket=True,
                from_provider=from_provider,
            )
            for row in withheld_raw
        ],
        "complete_heuristic": [
            _normalize_estimate_row(
                row,
                default_source=def_src,
                allowed_evidence=("[Heuristic]", "[Heuristic + Conditional CM lift]"),
                expected_direction="estimate",
                allowed_units=("log2_elementary_quantum_gates", "log2_copies"),
                from_provider=from_provider,
            )
            for row in ests_raw["complete_heuristic"]
        ],
        "bkz_baselines": [
            _normalize_estimate_row(
                row,
                default_source=def_src,
                allowed_evidence=("[Heuristic]",),
                expected_direction="estimate",
                allowed_units=("bkz_core_svp_proxy_log2",),
                from_provider=from_provider,
            )
            for row in ests_raw["bkz_baselines"]
        ],
    }

    pid_low = str(out["preset_id"]).lower()
    lbl_low = str(out["label"]).lower()
    fam = str(out["problem_family"])
    if fam == "module_lwe" and ("ml-dsa" in pid_low or "ml-dsa" in lbl_low):
        if "rounded" not in pid_low:
            _require(
                "uncompressed t supplied" in lbl_low and "uncompressed t supplied" in str(out["input_model"]).lower(),
                f"ML-DSA module_lwe record {out['preset_id']!r} must state 'uncompressed t supplied' in label and input_model",
            )

    serialized = json.dumps(out, allow_nan=False)
    m_bad = _FORBIDDEN_ORACLE_RE.search(serialized)
    _require(m_bad is None, f"Forbidden counterfactual free-oracle token {m_bad.group(0) if m_bad else ''!r} in output")

    return out


def _ordered_provider_dirs_for_spec(spec: Dict[str, Any]) -> Tuple[str, ...]:
    extra_dirs = spec.get("_provider_search_dirs")
    if isinstance(extra_dirs, (list, tuple)):
        return tuple(str(x) for x in extra_dirs)
    preferred = spec.get("provider_module")
    if isinstance(preferred, str) and preferred.strip():
        pref_s = preferred.strip()
        rest = tuple(d for d in _PROVIDER_MODULE_DIRS if d != pref_s)
        return (pref_s,) + rest
    return _PROVIDER_MODULE_DIRS


def _load_provider_module(rel_dir: str) -> Optional[Any]:
    prov_path = (_STAGING_ROOT / rel_dir / "provider.py").resolve()
    try:
        prov_path.relative_to(_STAGING_ROOT.resolve())
    except ValueError:
        return None
    if not prov_path.is_file():
        return None
    mod_name = "_staging_provider_" + re.sub(r"[^A-Za-z0-9_]", "_", rel_dir)
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(prov_path))
    if mod_spec is None or mod_spec.loader is None:
        return None
    module = importlib.util.module_from_spec(mod_spec)
    old_mp_dps, old_iv_dps = mpmath.mp.dps, iv.dps
    try:
        mod_spec.loader.exec_module(module)
    finally:
        mpmath.mp.dps, iv.dps = old_mp_dps, old_iv_dps
    return module


def _resolve_spec_and_params_bkz_options(spec: Dict[str, Any]) -> Tuple[Optional[int], bool, bool]:
    """
    Validate and reconcile all 4 BKZ blocksize slots (`spec['beta']`, `spec['bkz_beta']`,
    `parameters['beta']`, `parameters['bkz_beta']`) and both `show_beta_sweep` slots
    (`spec['show_beta_sweep']`, `parameters['show_beta_sweep']`), accepting equal duplicates
    and rejecting any unequal conflict with `_ParamValidationError`.
    Returns `(resolved_beta, resolved_show_sweep, explicit_show_sweep)`.
    """
    top_b, top_sw = _extract_bkz_sweep_options(spec)
    has_top_sw = "show_beta_sweep" in spec and spec["show_beta_sweep"] is not None
    p_sub = spec.get("parameters")
    if isinstance(p_sub, dict):
        sub_b, sub_sw = _extract_bkz_sweep_options(p_sub)
        has_sub_sw = "show_beta_sweep" in p_sub and p_sub["show_beta_sweep"] is not None
        if top_b is not None and sub_b is not None and top_b != sub_b:
            raise _ParamValidationError(
                f"Conflicting BKZ blocksize parameters between top-level spec ({top_b}) and parameters ({sub_b})."
            )
        if has_top_sw and has_sub_sw and top_sw != sub_sw:
            raise _ParamValidationError(
                f"Conflicting 'show_beta_sweep' values between top-level spec ({top_sw}) and parameters ({sub_sw})."
            )
        resolved_b = top_b if top_b is not None else sub_b
        resolved_sw = top_sw if has_top_sw else (sub_sw if has_sub_sw else False)
        return resolved_b, resolved_sw, (has_top_sw or has_sub_sw)
    return top_b, (top_sw if has_top_sw else False), has_top_sw


def _prepare_provider_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build clean provider input dict, validating `beta` / `bkz_beta` / `show_beta_sweep` across
    both top-level `spec` and nested `parameters` and forwarding resolved values onto top-level
    `clean_spec`.
    """
    clean_spec = {k: v for k, v in spec.items() if not k.startswith("_")}
    resolved_b, resolved_sw, explicit_sw = _resolve_spec_and_params_bkz_options(clean_spec)
    if resolved_b is not None:
        clean_spec["beta"] = resolved_b
    if explicit_sw:
        clean_spec["show_beta_sweep"] = resolved_sw
    return clean_spec


def _invoke_provider_fn(fn: Any, rel_dir: str, clean_spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Invoke `provider.evaluate_for_query_costs` under `(mp.dps, iv.dps) >= 80` isolation and exception translation."""
    old_mp_dps, old_iv_dps = mpmath.mp.dps, iv.dps
    try:
        mpmath.mp.dps = max(int(old_mp_dps), 80)
        iv.dps = max(int(old_iv_dps), 80)
        try:
            candidate = fn(clean_spec)
        except _ParamValidationError:
            raise
        except (ValueError, TypeError, OverflowError, KeyError) as exc:
            raise _ParamValidationError(f"Provider {rel_dir} rejected query parameters: {exc}") from exc
    finally:
        mpmath.mp.dps, iv.dps = old_mp_dps, old_iv_dps
    if isinstance(candidate, dict):
        return candidate
    return None


def _try_dynamic_module_providers(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Auto-discover optional `modules/<03..06_dir>/provider.py` (`evaluate_for_query_costs(spec)`)
    via `importlib.util` relative to the repository root, prioritizing `spec['provider_module']`.
    """
    prepared_spec: Optional[Dict[str, Any]] = None
    for rel_dir in _ordered_provider_dirs_for_spec(spec):
        module = _load_provider_module(rel_dir)
        if module is None:
            continue
        fn = getattr(module, "evaluate_for_query_costs", None)
        if callable(fn):
            if prepared_spec is None:
                prepared_spec = _prepare_provider_spec(spec)
            candidate = _invoke_provider_fn(fn, rel_dir, dict(prepared_spec))
            if candidate is not None:
                return _validate_and_finalize_record(candidate, from_provider=True)
    return None


def _is_general_number_field_query(params: Dict[str, Any]) -> bool:
    """Detect non-power-of-two cyclotomic, abelian-real, radical, or NTRU-Prime specifications."""
    if "conductor_m" in params or "radicand_a" in params:
        return True
    rf = str(params.get("ring_family", "")).strip().lower()
    rt = str(params.get("ring_type", "")).strip().lower()
    ft = str(params.get("field_type", "")).strip().lower()
    if rf in ("cyclotomic", "abelian_real", "radical", "ntru_prime"):
        return True
    if rt == "ntru_prime" or ft in ("cyclotomic", "abelian_real", "radical", "ntru_prime"):
        return True
    return False


# =============================================================================
# 4. First-Principles Family Evaluators (`Zero Lookup Tables`)
# =============================================================================


def _eval_unit_svp(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    _reject_part3_bkz_beta_on_part5_family(params, "unit_svp")
    n = _parse_strict_int(params, "n", 1024)
    if n < 16:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 1 Theorem 5.2 & Part 5 Theorem 31.2(a) / Theorem 38.3(d)",
            reason=f"Rank n = {n} is below the minimum supported integral lattice rank (n >= 16).",
        )
    k_mod2 = _parse_strict_int(params, "k_mod2_rank", 1)
    if k_mod2 == 0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Theorem 31.2(a) / Theorem 38.3(d) (unit-norm vector extraction)",
            reason=(
                "k_mod2_rank = 0 specifies an even integral lattice (b(x, x) in 2Z for all x in L), "
                "whose unit shell {u in L : b(u, u) = 1} is empty; Unit-SVP requires 1 <= k_mod2_rank <= n."
            ),
        )
    if k_mod2 < 1 or k_mod2 > n:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Theorem 31.2(a) / Theorem 38.3(d)",
            reason=f"Mod-2 Gram rank k_mod2_rank = {k_mod2} lies outside the valid range 1 <= k_mod2_rank <= n = {n}.",
        )
    beta_in = _parse_strict_int(params, "beta_in_bits", 2 * n * n)
    if beta_in < n:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Theorem 31.2(a) / Theorem 38.3(d)",
            reason=f"Input Gram bit-length beta_in_bits = {beta_in} must be >= rank n = {n}.",
        )
    params.update({"n": n, "k_mod2_rank": k_mod2, "beta_in_bits": beta_in})

    is_almost_even = k_mod2 == 1
    if is_almost_even:
        unit_sp = "n (integral lattice rank, with k_mod2_rank = 1 fixed and beta_in_bits = O(poly(n)))"
    elif k_mod2 == n:
        unit_sp = "n (integral lattice rank, with k_mod2_rank = n varying with n and beta_in_bits = O(poly(n)))"
    else:
        unit_sp = "n (integral lattice rank, with k_mod2_rank bounded by n and beta_in_bits = O(poly(n)))"

    res = core_part5_iv.evaluate_unit_svp_from_scratch(n, k_mod2, beta_in_bits=beta_in)
    prv_g_exact = _get_exact_ub(res, "proved_e2e_gates_le")
    prv_c_exact = _get_exact_ub(res, "proved_e2e_copies_le")
    prv_g = _fmt_upper_float(prv_g_exact, 2)
    on_g = _fmt_upper_float(_get_exact_ub(res, "proved_online_gates_le"), 2)
    on_c = _fmt_upper_float(_get_exact_ub(res, "proved_online_copies_le"), 2)
    sb_g = _fmt_upper_float(_get_exact_ub(res, "proved_e2e_gates_schoolbook_le"), 2)
    hq_g = _fmt_est_float(res["heur_pure_q_gates"], 2)
    hq_c = _fmt_est_float(res["heur_pure_q_copies"], 2)
    hyb_g = _fmt_est_float(res["heur_bn24_hybrid_gates"], 2)
    hyb_c = _fmt_est_float(res["heur_bn24_hybrid_copies"], 2)
    b_star = int(res["bn24_hybrid_beta_star_gates"])
    cl21 = _fmt_est_float(res["bkz_proxy_rank_n_cl21_0257n"], 2)
    bdgl = _fmt_est_float(res["bkz_proxy_rank_n_cls_0292n"], 2)
    bn24_q = _fmt_est_float(res["bn24_half_rank_proxy_cl21_01285n"], 2)
    bn24_c = _fmt_est_float(0.1460 * float(n), 2)

    proved_list: List[Dict[str, Any]] = [
        {
            "tier_id": "proved_part5_e2e" if is_almost_even else "proved_part5_odd_e2e",
            "label": (
                "Part 5 Theorem 31.2(a) + Section 34 schoolbook Prep + two-phase Form-4b A_0 (60-digit iv from scratch)"
                if is_almost_even
                else f"Part 5 Theorem 31.2(a) (k = {k_mod2}) + Section 34 schoolbook Prep + two-phase Form-4b A_0"
            ),
            "evidence": "[Proved]",
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": prv_g_exact,
            "copies_log2": prv_c_exact,
            "inner_subroutine_cost": "classical polynomial-time LLL basis normalization, poly(n, beta_in) ops (reported separately from quantum gates; zero classical BKZ)",
            "inner_classical_ops_log2": _get_exact_ub(res, "classical_ops_log2_ub"),
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": unit_sp,
            "scope_note": (
                f"Online call given certified A_0 dual basis takes <= {on_g} log2 gates ({on_c} log2 copies); "
                f"schoolbook Prep bound is <= {sb_g}."
            ),
        }
    ]
    if is_almost_even and beta_in == 2 * n * n:
        c_p5, g_p5, g_p1 = _cited_manuscript_unit_svp_bounds(n)
        g_p1_disp = _fmt_upper_float(g_p1, 2)
        proved_list.append(
            {
                "tier_id": "cited_manuscript_part5_e2e",
                "label": "Manuscript Part 5 Table 36.1 / Theorem 38.3(d) unpolished R_1 = 12n + schoolbook Prep",
                "evidence": "[Cited]",
                "direction": "<=",
                "unit": "log2_elementary_quantum_gates",
                "value": g_p5,
                "copies_log2": c_p5,
                "inner_subroutine_cost": "none beyond the quantum core",
                "scaling_in_n": "quasi_polynomial",
                "scaling_parameter": unit_sp,
                "scope_note": f"Part 1 Theorem 5.2 1-bit central-series bound at R_1 = 12n gives <= {g_p1_disp} log2 gates.",
            }
        )

    hyb_is_pure_q = b_star <= 0 or hyb_g >= hq_g
    hyb_tag = "Pure-quantum A_0 optimal" if hyb_is_pure_q else f"BKZ-{b_star}"
    heur_list = [
        {
            "tier_id": "heur_hybrid_bkz_conditioned_babai",
            "label": f"Hybrid [BN24]-domain preprocessing ({hyb_tag}) + conditioned Babai / Gaussian-heuristic collimation + Prep-RNS-MW01",
            "evidence": "[Heuristic]",
            "direction": "estimate",
            "unit": "log2_elementary_quantum_gates",
            "value": hq_g if hyb_is_pure_q else hyb_g,
            "copies_log2": hq_c if hyb_is_pure_q else hyb_c,
            "inner_subroutine_cost": (
                "none beyond the quantum core"
                if hyb_is_pure_q
                else f"tour-inclusive quantum {hyb_tag} dual preprocessing (beta < n/2, exponential in block size)"
            ),
            "scaling_in_n": "quasi_polynomial" if hyb_is_pure_q else "exponential",
            "scaling_parameter": unit_sp,
            "assumptions": "GSA dual Gram-Schmidt profile at beta < n/2 + conditioned Babai / Gaussian-heuristic collimation (c_emp = 2.25, d_i = 2).",
        },
        {
            "tier_id": "heur_pure_quantum_conditioned_babai",
            "label": "Pure-quantum two-phase A_0 + conditioned Babai / Gaussian-heuristic collimation + Prep-RNS-MW01 (without BKZ)",
            "evidence": "[Heuristic]",
            "direction": "estimate",
            "unit": "log2_elementary_quantum_gates",
            "value": hq_g,
            "copies_log2": hq_c,
            "inner_subroutine_cost": "none beyond the quantum core",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": unit_sp,
            "assumptions": "Empirical Fourier constant c_emp = 2.25, d_i = 2, and conditioned Babai rounding.",
        },
    ]

    bkz_list = [
        {
            "baseline_id": "bkz_full_rank_cl21",
            "label": f"Generic rank-{n} SVP quantum sieve ([CL21] 0.257 * n)",
            "evidence": "[Heuristic]",
            "direction": "estimate",
            "unit": "bkz_core_svp_proxy_log2",
            "value": cl21,
            "blocksize_beta": n,
            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at rank {n}",
            "scaling_in_n": "exponential",
            "scaling_parameter": unit_sp,
            "notes": f"Classical [BDGL16] 0.292 * n proxy is {bdgl}.",
        },
        {
            "baseline_id": "bn24_half_rank_cl21",
            "label": f"Specialized [BN24] half-rank unit-vector projection ([CL21] 0.1285 * n at V = 1)",
            "evidence": "[Heuristic]",
            "direction": "estimate",
            "unit": "bkz_core_svp_proxy_log2",
            "value": bn24_q,
            "blocksize_beta": max(2, n // 2),
            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at projected rank {max(2, n // 2)}",
            "scaling_in_n": "exponential",
            "scaling_parameter": unit_sp,
            "notes": f"Classical [BN24] 0.146 * n proxy is {bn24_c}.",
        },
    ]

    best_heur_g = hq_g if hyb_is_pure_q else hyb_g
    if prv_g < bn24_q:
        comp = (
            f"At n = {n}, both the complete proved upper bound (<={prv_g} log2 gates) "
            f"and the complete heuristic estimate ({best_heur_g} log2 gates) fall below both the generic rank-{n} [CL21] "
            f"proxy ({cl21}) and the specialized [BN24] n/2-projection proxy ({bn24_q})."
        )
    elif best_heur_g < cl21:
        comp = (
            f"At n = {n}, the pure-quantum proved upper bound (<={prv_g} log2 gates) "
            f"lies above the heuristic [CL21] proxies ({cl21} generic SVP; {bn24_q} [BN24] n/2-projection), while "
            f"the [BN24]-domain hybrid heuristic estimate ({best_heur_g} log2 gates) falls below generic rank-{n} [CL21] ({cl21})."
        )
    else:
        comp = (
            f"At n = {n}, both the complete proved bound (<={prv_g} log2 gates) "
            f"and the complete heuristic estimate ({best_heur_g} log2 gates) lie above the heuristic [CL21] proxies "
            f"({cl21} generic SVP; {bn24_q} [BN24])."
        )

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "unit_svp",
        "label": spec.get("label") or (
            f"Unit-SVP on Rank-{n} {'Almost-Even (k = 1)' if is_almost_even else f'Odd (k = {k_mod2})'} Integral Lattice"
        ),
        "input_model": spec.get("input_model") or (
            f"Integral Gram matrix G(L) of rank n = {n}, bit-length beta_in <= {beta_in}, rk_{{F_2}}(G(L) mod 2) = {k_mod2}"
        ),
        "parameters": params,
        "applicability_status": "applicable",
        "applicability_scope": "Anthropic (Nov 2026) Part 5 Theorem 31.2(a) & Theorem 38.3(d) (unit-norm orthogonal summand extraction)",
        "applicability_reason": (
            "Any integral lattice (L, b) satisfies L <= L^{#, b}; vectors u in L with b(u, u) = 1 are rank-1 "
            "unimodular orthogonal summands extracted by Theorem 38.3(d) on unscaled b (i_min = 3)."
        ),
        "dominant_subroutine": (
            "Part 5 Section 37 2-bit Z/4Z collimation + Section 34 schoolbook Prep"
            if is_almost_even
            else f"Part 5 Section 37 1-bit collimation (k = {k_mod2}) + Section 34 schoolbook Prep"
        ),
        "estimates": {
            "complete_proved": proved_list,
            "withheld_pending_transfer": [],
            "complete_heuristic": heur_list,
            "bkz_baselines": bkz_list,
        },
        "comparison_summary": comp,
        "notes": [
            "Form-4b rescaling b -> 2b is used inside short-dual preprocessing A_0 (always 2 (log_2 n)^2) but cannot be applied to the online Unit-SVP call because (2b)(u, u) = 2 is no longer unimodular.",
            f"Specific algebraic pitfalls and failed naive shortcuts are documented in {MONOTONE_LOWER_BOUNDS_POINTER}; leaf-preparation uncomputation directions are in {OPEN_PROBLEMS_POINTER}.",
        ],
    })


def _eval_dual_dgs(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    _reject_part3_bkz_beta_on_part5_family(params, "dual_dgs")
    n = _parse_strict_int(params, "n", 1024)
    if n < 16:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Proposition 38.2(a) & Corollary 38.4",
            reason=f"Rank n = {n} is below minimum supported integral lattice rank (n >= 16).",
        )
    eps_tv = _parse_strict_float(params, "eps_tv", 0.25)
    if eps_tv <= 0.0 or eps_tv >= 1.0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Proposition 38.2(a) & Corollary 38.4",
            reason=f"Total-variation target eps_tv = {eps_tv} must lie in (0, 1).",
        )
    beta_in = _parse_strict_int(params, "beta_in_bits", 2 * n * n)
    if beta_in < n:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Proposition 38.2(a) & Corollary 38.4",
            reason=f"Input Gram bit-length beta_in_bits = {beta_in} must be >= rank n = {n}.",
        )
    params.update({"n": n, "eps_tv": eps_tv, "beta_in_bits": beta_in})

    res = core_part5_iv.evaluate_dual_dgs_from_scratch(n, eps_tv=eps_tv, beta_in_bits=beta_in)
    pe_g_ex = _get_exact_ub(res, "tau_half_proved_e2e_gates_le")
    pe_c_ex = _get_exact_ub(res, "tau_half_proved_e2e_copies_le")
    pm_g_ex = _get_exact_ub(res, "tau_half_proved_online_gates_le")
    pm_c_ex = _get_exact_ub(res, "tau_half_proved_online_copies_le")
    pe_g = _fmt_upper_float(pe_g_ex, 2)
    pm_g = _fmt_upper_float(pm_g_ex, 2)
    pm_c = _fmt_upper_float(pm_c_ex, 2)
    tau0_g = _fmt_upper_float(_get_exact_ub(res, "cor38_4_tau0_proved_online_gates_le"), 2)
    hm_g = _fmt_est_float(res["tau_half_heuristic_online_gates"], 2)
    hm_c = _fmt_est_float(res["tau_half_heuristic_online_copies"], 2)
    hh_g = _fmt_est_float(res["tau_half_heuristic_hybrid_e2e_gates"], 2)
    hh_c = _fmt_est_float(res["tau_half_heuristic_hybrid_e2e_copies"], 2)
    b_star = int(res["hybrid_beta_star"])
    cl21 = _fmt_est_float(res["bkz_proxy_rank_n_cl21_0257n"], 2)
    bdgl = _fmt_est_float(res["bkz_proxy_rank_n_cls_0292n"], 2)

    hh_pure = b_star <= 0
    hh_tag = "Pure-quantum A_0 optimal" if hh_pure else f"BKZ-{b_star}"
    comp = (
        f"At n = {n}, the 1-sample hybrid heuristic E2E estimate ({hh_g} log2 gates) "
        f"{'falls below' if hh_g < cl21 else 'lies above'} the generic rank-{n} [CL21] SVP proxy ({cl21}), while "
        f"the pure-quantum proved bound (<={pm_g} marginal / <={pe_g} 1-sample E2E log2 gates) "
        f"{'falls below' if pe_g < cl21 else 'lies above'} {cl21}."
    )

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "dual_dgs",
        "label": spec.get("label") or f"Dual Discrete Gaussian Sampling on Rank-{n} Integral Lattice",
        "input_model": spec.get("input_model") or (
            f"Integral Gram matrix G(L) of rank n = {n}, bit-length beta_in <= {beta_in}, TV distance eps = {eps_tv}"
        ),
        "parameters": params,
        "applicability_status": "applicable",
        "applicability_scope": "Anthropic (Nov 2026) Part 5 Proposition 38.2(a) & Corollary 38.4 (even form 2b, Form-4b i_min = 2, [YLC14] fixed-point coset AA)",
        "applicability_reason": "Passing from (L, b) to the even form (L, 2b) sets k = 1 unconditionally for every integral lattice and outputs y = 2 y' in L^{#, b}.",
        "dominant_subroutine": "Part 5 Section 37 2-bit collimation on Form-4b + Section 34 schoolbook Prep + [YLC14] coset amplitude amplification",
        "estimates": {
            "complete_proved": [
                {
                    "tier_id": "proved_dual_dgs_e2e_1sample",
                    "label": "1-sample from-scratch E2E (two-phase Form-4b A_0 + 1 Proposition 38.2(a) sample)",
                    "evidence": "[Proved]",
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": pe_g_ex,
                    "copies_log2": pe_c_ex,
                    "inner_subroutine_cost": "classical polynomial-time LLL basis normalization, poly(n, beta_in) ops (reported separately from quantum gates; zero classical BKZ)",
                    "inner_classical_ops_log2": _get_exact_ub(res, "classical_ops_log2_ub"),
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": "n (integral lattice rank, with eps_tv fixed in (0, 1) and beta_in_bits = O(poly(n)))",
                    "scope_note": f"Marginal online cost per additional sample once A_0 is prepared: <= {pm_g} log2 gates ({pm_c} log2 copies).",
                },
                {
                    "tier_id": "proved_dual_dgs_marginal_online",
                    "label": "Marginal per-sample online Proposition 38.2(a) given certified A_0 basis",
                    "evidence": "[Proved]",
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": pm_g_ex,
                    "copies_log2": pm_c_ex,
                    "inner_subroutine_cost": "none beyond the quantum core",
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": "n (integral lattice rank, with eps_tv fixed in (0, 1) and beta_in_bits = O(poly(n)))",
                    "scope_note": "Applies across all Part 2/3 Definition 9.5 (Sampler) widths tau = 1/2 on 2b.",
                },
            ],
            "withheld_pending_transfer": [],
            "complete_heuristic": [
                {
                    "tier_id": "heur_dual_dgs_hybrid_e2e",
                    "label": f"1-sample E2E with offline {hh_tag} dual preprocessing + conditioned Babai / Gaussian-heuristic collimation",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": hh_g,
                    "copies_log2": hh_c,
                    "inner_subroutine_cost": (
                        "none beyond the quantum core"
                        if hh_pure
                        else f"offline {hh_tag} dual preprocessing (exponential in block size)"
                    ),
                    "scaling_in_n": "quasi_polynomial" if hh_pure else "exponential",
                    "scaling_parameter": "n (integral lattice rank, with eps_tv fixed in (0, 1) and beta_in_bits = O(poly(n)))",
                    "assumptions": "GSA dual profile + conditioned Babai / Gaussian-heuristic collimation (c_emp = 2.25).",
                },
                {
                    "tier_id": "heur_dual_dgs_marginal",
                    "label": "Marginal per-sample online conditioned Babai / Gaussian-heuristic collimation (after pure-quantum A_0)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": hm_g,
                    "copies_log2": hm_c,
                    "inner_subroutine_cost": "none beyond the quantum core",
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": "n (integral lattice rank, with eps_tv fixed in (0, 1) and beta_in_bits = O(poly(n)))",
                    "assumptions": "Empirical Fourier constant c_emp = 2.25, d_i = 2, and conditioned Babai rounding.",
                },
            ],
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_generic_rank_n_cl21",
                    "label": f"Generic rank-{n} SVP quantum sieve ([CL21] 0.257 * n)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21,
                    "blocksize_beta": n,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at rank {n}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "n (integral lattice rank, with eps_tv fixed in (0, 1) and beta_in_bits = O(poly(n)))",
                    "notes": f"Classical [BDGL16] 0.292 * n proxy is {bdgl} (above smoothing, classical Klein/Babai requires an SVP/BKZ-reduced basis).",
                }
            ],
        },
        "comparison_summary": comp,
        "notes": [
            f"At the literal Corollary 38.4 boundary (tau = 0 on 2b), Proposition 38.1(b) imposes the gluing floor R >= 10 n (<= {tau0_g} marginal online log2 gates at n = {n}).",
            f"Coherent dual sampling retains leaf workspaces (live qubits Q_2); see {OPEN_PROBLEMS_POINTER}.",
        ],
    })


def _eval_ideal_svp(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    _reject_part3_bkz_beta_on_part5_family(params, "ideal_svp")
    if _is_general_number_field_query(params):
        _validate_general_nf_params(params)
        return _validate_and_finalize_record(number_field_towers_iv.evaluate_general_number_field_query(spec))

    field_type = str(params.get("field_type", "cyclotomic_power_of_two")).lower()
    if field_type in ("non_galois_general", "arbitrary_number_field", "cubic_non_galois"):
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5",
            reason=(
                f"Field family {field_type!r} is not Galois over a totally real subfield F_0; "
                "Theorems 26.3 and 38.5 require K / F_0 Galois (or minimal conjugation-closed overfield K_* via Proposition 30.5)."
            ),
        )
    if field_type not in (
        "cyclotomic_power_of_two",
        "cm_bounded_rd",
        "totally_real_galois",
        "galois_over_totally_real",
    ):
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5",
            reason=f"Unrecognized or underspecified number-field family {field_type!r}.",
        )

    n = _parse_strict_int(params, "n", 1024)
    if n < 16:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5",
            reason=f"Field degree n = {n} is below minimum benchmark degree (n >= 16).",
        )
    if field_type == "cyclotomic_power_of_two" and (n & (n - 1)) != 0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5 (K = Q(zeta_{2n}))",
            reason=f"Power-of-two cyclotomic field K = Q(zeta_{{2n}}) requires degree n to be a power of 2, got n = {n}.",
        )

    d_c = 1 if field_type == "totally_real_galois" else _parse_strict_int(params, "d_c", 2)
    k_conj = (
        1
        if field_type in ("cyclotomic_power_of_two", "cm_bounded_rd", "totally_real_galois")
        else _parse_strict_int(params, "k_conj", 2)
    )
    rd_k = _parse_strict_float(params, "rd_K", float(n) if field_type == "cyclotomic_power_of_two" else 2.0)
    if d_c < 1 or k_conj < 1 or rd_k <= 0.0 or (n % max(1, d_c * k_conj)) != 0 or (n // max(1, d_c * k_conj)) < 4:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5",
            reason=f"Invalid Galois parameters (n={n}, k_conj={k_conj}, d_c={d_c}, rd_K={rd_k}): requires d_c*k_conj | n, m = n/(d_c*k_conj) >= 4, and rd_K > 0.",
        )
    params.update({"n": n, "field_type": field_type, "k_conj": k_conj, "d_c": d_c, "rd_K": rd_k})
    ideal_sp = (
        "n = 2^r (power-of-two cyclotomic field degree [Q(zeta_{2n}) : Q], with k_conj = 1, d_c = 2 fixed and rd_K = n)"
        if field_type == "cyclotomic_power_of_two"
        else f"n (number-field degree [K : Q] in {field_type}, with k_conj = {k_conj}, d_c = {d_c} fixed and rd_K = poly(n))"
    )

    res = core_part5_iv.evaluate_ideal_svp_from_scratch(n, field_type=field_type, k_conj=k_conj, d_c=d_c, rd_K=rd_k)
    prv_g_ex = _get_exact_ub(res, "proved_gates_le")
    prv_c_ex = _get_exact_ub(res, "proved_copies_le")
    prv_g = _fmt_upper_float(prv_g_ex, 2)
    hq_g = _fmt_est_float(res["heur_pure_q_gates"], 2)
    hq_c = _fmt_est_float(res["heur_pure_q_copies"], 2)
    log2_gam_p = _fmt_upper_float(_get_exact_ub(res, "log2_gamma_herm_proved_le"), 2)
    raw8n3_g = _fmt_upper_float(_get_exact_ub(res, "proved_gates_raw8n3_sb_le"), 2)
    log2_gam_h = _fmt_est_float(res["log2_gamma_herm_heur"], 2)
    beta_eq = int(res["beta_eq_heur"])
    bkz_q = _fmt_est_float(res["bkz_eq_heur_cl21_gates"], 2)
    bkz_c = _fmt_est_float(res["bkz_eq_heur_cls_gates"], 2)

    proved_entries = [
        {
            "tier_id": "proved_thm38_5_sharpened",
            "label": (
                f"Sharpened tensor-free Theorem 38.5 ([LLL82] Gram bound + rank-{n // max(1, d_c)} tree + Riesz Psi_theta)"
                if k_conj == 1
                else f"Sharpened tensor-free Theorem 38.5 ([LLL82] Gram bound, k = {k_conj}, d_c = {d_c})"
            ),
            "evidence": "[Proved]",
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": prv_g_ex,
            "copies_log2": prv_c_ex,
            "inner_subroutine_cost": "classical polynomial-time LLL basis normalization, poly(n) ops (reported separately from quantum gates)",
            "inner_classical_ops_log2": _get_exact_ub(res, "classical_ops_log2_ub"),
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": ideal_sp,
            "scope_note": (
                f"Achieves proved polynomial Hermite factor log_2(gamma_Herm) <= {log2_gam_p} with zero field preprocessing "
                f"(raw 8 n^3 schoolbook bound <= {raw8n3_g})."
            ),
        }
    ]

    comp = (
        f"At degree n = {n} ({field_type}), same-Hermite-factor BKZ-{beta_eq} "
        f"achieves log_2(gamma_Herm) ~= {log2_gam_h} in {bkz_q} log2 quantum gates ({bkz_c} classical); "
        f"the tensor-free quantum bounds (<={prv_g} proved, {hq_g} pure-quantum heuristic) "
        f"{'fall below' if hq_g < bkz_q else 'lie above'} same-Hermite-factor BKZ-{beta_eq}."
    )

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "ideal_svp",
        "label": spec.get("label") or f"Tensor-Free Ideal-SVP (n = {n}, {field_type})",
        "input_model": spec.get("input_model") or f"Fractional ideal I in degree-{n} number field ({field_type}, rd_K = {rd_k})",
        "parameters": params,
        "applicability_status": "applicable",
        "applicability_scope": "Anthropic (Nov 2026) Part 4 Theorem 26.3 & Part 5 Theorem 38.5 (polynomial Hermite factor Ideal-SVP)",
        "applicability_reason": "K is Galois over a totally real subfield F_0, enabling tensor-free Algorithm 30.3 squaring descent on rank m = n / d_c.",
        "dominant_subroutine": f"Algorithm 30.3 rank-{n // max(1, d_c)} squaring tree + outer rank-{n} Phase-I A_0 extraction",
        "estimates": {
            "complete_proved": proved_entries,
            "withheld_pending_transfer": [],
            "complete_heuristic": [
                {
                    "tier_id": "heur_pure_q_ideal_svp_tree",
                    "label": "Pure-quantum conditioned Babai / Gaussian-heuristic collimation + Prep-RNS-MW01 + constant-block leaf reduction",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": hq_g,
                    "copies_log2": hq_c,
                    "inner_subroutine_cost": "classical constant-block leaf basis reduction (beta = 60, O(1) per leaf), poly(n) ops",
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": ideal_sp,
                    "assumptions": f"Constant-block leaf reduction + [NS09] LLL Gram profile + conditioned Babai / Gaussian-heuristic collimation achieving log_2(gamma_Herm) ~= {log2_gam_h}.",
                }
            ],
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_same_hermite_cl21",
                    "label": f"Same-Hermite-factor {'LLL / ' if beta_eq <= 40 else ''}BKZ-{beta_eq} ([CL21] quantum)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": bkz_q,
                    "blocksize_beta": max(2, beta_eq),
                    "inner_subroutine_cost": (
                        "classical polynomial-time LLL basis reduction, poly(n) ops"
                        if beta_eq <= 40
                        else f"quantum [CL21] lattice sieve at block size beta_eq = {beta_eq} = Theta(n / log_2 n)"
                    ),
                    "scaling_in_n": "polynomial" if beta_eq <= 40 else "exponential",
                    "scaling_parameter": ideal_sp,
                    "notes": f"Matches Routine C's polynomial Hermite factor (2^{{{log2_gam_h}}}); classical proxy is {bkz_c}.",
                }
            ],
        },
        "comparison_summary": comp,
        "notes": [
            "Classical polynomial-time [LLL82] reduction + dyadic norm scaling bounds the input Gram bit-length by O(n^2) instead of raw 8 n^3.",
            "For general non-power-of-two cyclotomic, abelian, radical (Proposition 30.5), or NTRU Prime fields, pass conductor_m or field_type in {'radical', 'ntru_prime'}.",
        ],
    })


def _eval_z_lip(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    _reject_part3_bkz_beta_on_part5_family(params, "z_lip")
    n = _parse_strict_int(params, "n", 3000)
    if n < 16:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Theorem 38.3(d) applied to Z^n",
            reason=f"Dimension n = {n} is below minimum supported rank (n >= 16).",
        )
    beta_in = _parse_strict_int(params, "beta_in_bits", 2 * n * n)
    if beta_in < n:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Theorem 38.3(d) applied to Z^n",
            reason=f"Input Gram bit-length beta_in_bits = {beta_in} must be >= n = {n}.",
        )
    params.update({"n": n, "beta_in_bits": beta_in})

    res = core_part5_iv.evaluate_unit_svp_from_scratch(n, n, beta_in_bits=beta_in)
    prv_g_ex = _get_exact_ub(res, "proved_e2e_gates_le")
    prv_c_ex = _get_exact_ub(res, "proved_e2e_copies_le")
    prv_g = _fmt_upper_float(prv_g_ex, 2)
    hyb_g = _fmt_est_float(res["heur_bn24_hybrid_gates"], 2)
    hyb_c = _fmt_est_float(res["heur_bn24_hybrid_copies"], 2)
    b_star = int(res["bn24_hybrid_beta_star_gates"])
    hyb_pure = b_star <= 0 or hyb_g >= float(res["heur_pure_q_gates"])
    hyb_tag = "Pure-quantum A_0 optimal" if hyb_pure else f"BKZ-{b_star}"

    tour_bits = math.log2(8.0 * float(n))
    zlip_qram_bare = _fmt_est_float(0.1235 * float(n), 2)
    zlip_cl21_bare = _fmt_est_float(0.1285 * float(n), 2)
    zlip_cls_bare = _fmt_est_float(0.1460 * float(n), 2)
    zlip_cl21_tour = _fmt_est_float(0.1285 * float(n) + tour_bits, 2)
    zlip_cls_tour = _fmt_est_float(0.1460 * float(n) + tour_bits, 2)

    comp = (
        f"At n = {n}, the pure-quantum proved upper bound (<={prv_g} log2 gates) "
        f"{'falls below' if prv_g < zlip_qram_bare else 'lies above'} specialized half-dimension Z-LIP sieving "
        f"({zlip_cl21_bare} bare / {zlip_cl21_tour} tour [CL21] quantum; {zlip_cls_bare} bare / {zlip_cls_tour} tour [DPPvW22; Duc24] classical), "
        f"while the [BN24]-domain hybrid heuristic estimate ({hyb_g} log2 gates, {hyb_c} log2 copies) "
        f"{'falls below both' if hyb_g < zlip_cl21_tour else ('falls below tour-inclusive classical [DPPvW22; Duc24] and lies above' if hyb_g < zlip_cls_tour else 'lies above')} "
        f"tour-inclusive quantum [CL21] ({zlip_cl21_tour}) and classical [DPPvW22; Duc24] ({zlip_cls_tour})."
    )

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "z_lip",
        "label": spec.get("label") or f"Search Z-LIP (Lattice Isomorphism to Z^{n}, n = {n})",
        "input_model": spec.get("input_model") or f"Integral Gram matrix G(L) isometric to Z^{n} (k = {n} odd, beta_in <= {beta_in})",
        "parameters": params,
        "applicability_status": "applicable",
        "applicability_scope": "Anthropic (Nov 2026) Part 5 Theorem 38.3(d) (finding all +-e_1, ..., +-e_n unit vectors of L ~= Z^n)",
        "applicability_reason": "A lattice isometric to Z^n splits into n orthogonal unimodular summands recovered directly by Unit-SVP at k = n.",
        "dominant_subroutine": "Part 5 Section 37 1-bit collimation (k = n) + Section 34 schoolbook Prep + Form-4b A_0",
        "estimates": {
            "complete_proved": [
                {
                    "tier_id": "proved_zlip_e2e",
                    "label": "From-scratch Part 5 Theorem 38.3(d) + Section 34 schoolbook Prep + two-phase Form-4b A_0",
                    "evidence": "[Proved]",
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": prv_g_ex,
                    "copies_log2": prv_c_ex,
                    "inner_subroutine_cost": "classical polynomial-time LLL basis normalization, poly(n, beta_in) ops (reported separately from quantum gates; zero classical BKZ)",
                    "inner_classical_ops_log2": _get_exact_ub(res, "classical_ops_log2_ub"),
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": "n (Z^n lattice rank, with k_mod2_rank = n and beta_in_bits = O(poly(n)))",
                    "scope_note": "Recovers the full orthonormal Z^n frame up to signed permutation (without 1-bit pool reuse).",
                }
            ],
            "withheld_pending_transfer": [],
            "complete_heuristic": [
                {
                    "tier_id": "heur_zlip_hybrid",
                    "label": f"Hybrid {hyb_tag} (< n/2) + conditioned Babai / Gaussian-heuristic collimation + Prep-RNS-MW01",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": hyb_g,
                    "copies_log2": hyb_c,
                    "inner_subroutine_cost": (
                        "none beyond the quantum core"
                        if hyb_pure
                        else f"tour-inclusive (8*n tours) quantum {hyb_tag} dual preprocessing (beta < n/2, exponential in block size)"
                    ),
                    "scaling_in_n": "quasi_polynomial" if hyb_pure else "exponential",
                    "scaling_parameter": "n (Z^n lattice rank, with k_mod2_rank = n and beta_in_bits = O(poly(n)))",
                    "assumptions": "GSA dual profile at beta < n/2 + conditioned Babai / Gaussian-heuristic collimation (c_emp = 2.25).",
                }
            ],
            "bkz_baselines": [
                {
                    "baseline_id": "zlip_half_dim_cl21",
                    "label": f"Half-dimension Z-LIP quantum sieve ([BN24]/[CL21] 0.1285 * n + log_2(8n) tours)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": zlip_cl21_tour,
                    "blocksize_beta": n // 2,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at projected rank {n // 2} across 8*n BKZ tours",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "n (Z^n lattice rank, with k_mod2_rank = n and beta_in_bits = O(poly(n)))",
                    "notes": (
                        f"Bare single-SVP proxies: {zlip_cl21_bare} ([CL21]), {zlip_qram_bare} ([HKKL26] QRAM), "
                        f"{zlip_cls_bare} ([DPPvW22; Duc24] classical; {zlip_cls_tour} tour-inclusive)."
                    ),
                }
            ],
        },
        "comparison_summary": comp,
        "notes": [
            "Because G(Z^n) = I_n has mod-2 rank k = n, O_n(F_2) transitivity blocks any basis-oblivious mod-2 sublattice reduction to k' = 1 without 2^{Omega(n)} index loss.",
        ],
    })


def _eval_barnes_wall_lip(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    _reject_part3_bkz_beta_on_part5_family(params, "barnes_wall_lip")
    m = _parse_strict_int(params, "m", 4096)
    if m < 16 or (m & (m - 1)) != 0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 5 Theorem 31.7 & Section 41 Theorem 41.3 (Barnes-Wall LIP)",
            reason=f"Barnes-Wall lattice rank m must be a power of 2 >= 16, got m = {m}.",
        )
    has_j = _parse_strict_bool(params, "has_complex_structure_J", False)
    params.update({"m": m, "l_exp": m.bit_length() - 1, "has_complex_structure_J": has_j})

    bw = barnes_wall_iv.evaluate_barnes_wall_lip_general_m_iv(m, has_complex_structure_J=has_j)
    cl21 = _fmt_est_float(0.257 * float(m), 2)
    bdgl = _fmt_est_float(0.292 * float(m), 2)

    if not bool(bw["applicable"]):
        return _validate_and_finalize_record({
            "preset_id": spec.get("preset_id", "custom"),
            "problem_family": "barnes_wall_lip",
            "label": spec.get("label") or f"Barnes-Wall Lattice Isomorphism Problem (BW_{m}, m = {m}, odd l = {bw['l_exp']})",
            "input_model": spec.get("input_model") or f"Gram-only lattice pair (X, X') isometric to unimodular BW_{m} (odd l = {bw['l_exp']}, no complex structure J supplied)",
            "parameters": params,
            "applicability_status": "inapplicable",
            "applicability_scope": "Anthropic (Nov 2026) Section 41 Lemma 41.5(c), Corollary 41.6, and Remark 41.7 (Gram-only BW_m LIP)",
            "applicability_reason": str(bw["reason"]),
            "dominant_subroutine": "N/A (inapplicable: Gram-only odd-l BW_m = L_l is unimodular so E cap O^#(X) = {+-I_m})",
            "estimates": {
                "complete_proved": [],
                "withheld_pending_transfer": [],
                "complete_heuristic": [],
                "bkz_baselines": [
                    {
                        "baseline_id": "bkz_generic_rank_m_cl21",
                        "label": f"Generic rank-{m} SVP quantum sieve ([CL21] 0.257 * m)",
                        "evidence": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": cl21,
                        "blocksize_beta": m,
                        "inner_subroutine_cost": f"quantum [CL21] lattice sieve at rank {m}",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": "m = 2^l (Barnes-Wall lattice rank)",
                        "notes": f"Pass has_complex_structure_J = true to evaluate the Remark 41.7 complex-hermitian BW_m variant; classical [BDGL16] proxy is {bdgl}.",
                    }
                ],
            },
            "comparison_summary": (
                f"For odd l = {bw['l_exp']} (m = {m}), Gram-only Corollary 41.6 is inapplicable "
                f"(Lemma 41.5(c)); generic [CL21] SVP proxy is {cl21}."
            ),
            "notes": [
                "See modules/02_generalized_integral_lattices/NOTE.md for the exact even-vs.-odd l parity dichotomy and Remark 41.7 complex structure J.",
            ],
        })

    prv_g_ex = _get_exact_ub(bw, "e2e_gates_ub")
    prv_c_ex = _get_exact_ub(bw, "e2e_copies_ub")
    prv_g = _fmt_upper_float(prv_g_ex, 2)
    cited_c = _fmt_upper_float(_get_exact_ub(bw, "manuscript_thm41_3_raw_copies_2x_ub"), 2)
    heur_g = _fmt_est_float(bw["conditioned_babai_gates_est"], 2)
    heur_c = _fmt_est_float(bw["conditioned_babai_copies_est"], 2)
    burn_poly_ex = _get_exact_ub(bw, "classical_burnside_clifford_poly_ops_log2_ub")
    burn_poly = _fmt_upper_float(burn_poly_ex, 2)
    cls_tot_ex = _get_exact_ub(bw, "classical_ops_log2_ub")
    cls_tot = _fmt_upper_float(cls_tot_ex, 2)
    burn_ms = float(bw["classical_burnside_manuscript_tuples_log2"])
    even_l = (int(bw["l_exp"]) % 2) == 0
    bw_sp = (
        "m = 2^{2r} (even-exponent 2-modular Barnes-Wall lattice rank, with j_0 = 2 fixed)"
        if even_l
        else "m = 2^{2r+1} (odd-exponent Barnes-Wall lattice rank with Remark 41.7 complex structure J supplied)"
    )

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "barnes_wall_lip",
        "label": spec.get("label") or f"Barnes-Wall Lattice Isomorphism Problem (BW_{m}, m = {m})",
        "input_model": spec.get("input_model") or (
            f"Pair of Gram matrices (G(X), G(X')) isometric to Barnes-Wall lattice BW_{m} of rank m = {m}"
            + ("" if even_l else " with Remark 41.7 complex structure J supplied")
        ),
        "parameters": {
            **params,
            "classical_burnside_poly_ops_log2_ub": burn_poly,
            "classical_total_ops_log2_ub": cls_tot,
        },
        "applicability_status": "applicable",
        "applicability_scope": (
            "Anthropic (Nov 2026) Part 5 Theorem 31.7, Proposition 32.9(b) (j_0 = 2), and Section 41 Corollary 41.6"
            + ("" if even_l else " + Remark 41.7")
        ),
        "applicability_reason": (
            f"For even l = {bw['l_exp']}, BW_{m} = L_l is 2-modular with E cap O^#(X) = G_l^+ acting irreducibly (Lemma 41.5(c))."
            if even_l
            else f"With complex structure J supplied (Remark 41.7), <G_l^+, J> restores Burnside irreducibility at odd l = {bw['l_exp']}."
        ),
        "dominant_subroutine": "Two-lattice (2x) Theorem 31.7 / Proposition 32.9(b) j_0 = 2 collimation + Section 34 schoolbook Prep + O(m^3 log_2 m) Clifford-Witt-Skolem-Noether Burnside recovery",
        "estimates": {
            "complete_proved": [
                {
                    "tier_id": "proved_bw_lip_j0_2",
                    "label": "Two-lattice (2x) Theorem 41.3 / Proposition 32.9(b) + Section 34 schoolbook Prep (quantum gates only; Burnside recovery classical)",
                    "evidence": "[Proved]",
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": prv_g_ex,
                    "copies_log2": prv_c_ex,
                    "inner_subroutine_cost": f"classical 2x LLL + O(m^3 log_2 m) Clifford-Witt-Skolem-Noether Burnside recovery, <= 2^{cls_tot} total classical ops (<= 2^{burn_poly} Burnside recovery; reported separately from quantum gates, eliminating manuscript 2^{int(burn_ms)} tuple search)",
                    "inner_classical_ops_log2": cls_tot_ex,
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": bw_sp,
                    "scope_note": f"Includes 2x factor for both lattices (X, X'); manuscript Theorem 41.3 raw copy exponent is <= {cited_c} log2 copies.",
                }
            ],
            "withheld_pending_transfer": [],
            "complete_heuristic": [
                {
                    "tier_id": "heur_bw_lip_conditioned_babai",
                    "label": "Two-lattice (2x) Theorem 41.3 with conditioned Babai / Gaussian-heuristic collimation + Prep-RNS-MW01",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "log2_elementary_quantum_gates",
                    "value": heur_g,
                    "copies_log2": heur_c,
                    "inner_subroutine_cost": f"classical O(m^3 log_2 m) Clifford-Witt-Skolem-Noether Burnside recovery, <= 2^{burn_poly} ops (reported separately from quantum gates)",
                    "inner_classical_ops_log2": burn_poly,
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": bw_sp,
                    "assumptions": "Conditioned Babai / Gaussian-heuristic collimation empirical Fourier constant c_emp = 2.25 and d_i = 2.",
                }
            ],
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_generic_rank_m_cl21",
                    "label": f"Generic rank-{m} SVP quantum sieve ([CL21] 0.257 * m)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21,
                    "blocksize_beta": m,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at rank {m}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": bw_sp,
                    "notes": f"Classical [BDGL16] 0.292 * m proxy is {bdgl} (comparison is against generic geometry-only SVP sieving).",
                }
            ],
        },
        "comparison_summary": (
            f"At m = {m}, the complete 2x proved quantum gate bound (<={prv_g} log2 gates, "
            f"plus <= 2^{burn_poly} polynomial Clifford-Witt Burnside classical ops) "
            f"{'falls below' if prv_g < cl21 else 'lies above'} generic rank-{m} [CL21] SVP sieving ({cl21})."
        ),
        "notes": [
            f"Replaces Theorem 41.3(b)'s (2 m^2)^{{2l}} = 2^{{{int(burn_ms)}}} Burnside tuple enumeration by [Proved] O(m^3 log_2 m) Clifford-Witt-Skolem-Noether recovery (<= 2^{{{burn_poly}}} classical ops, tracked separately from quantum gates).",
            "See modules/02_generalized_integral_lattices/NOTE.md for interior 0 < j_* < kappa radical-filtration optimization on general 2^kappa L <= L* towers.",
        ],
    })


def _attach_consumer_scope_to_withheld(
    withheld_rows: Sequence[Dict[str, Any]],
    *,
    extra_real_note: str = "",
    extra_obligations: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in withheld_rows:
        r = dict(row)
        r.pop("value_dec2", None)
        r.pop("copies_log2_dec2", None)
        if "value_dec" not in r or r["value_dec"] is None:
            r["value"] = _get_exact_ub(r, "value")
        if r.get("copies_log2") is not None and ("copies_log2_dec" not in r or r["copies_log2_dec"] is None):
            r["copies_log2"] = _get_exact_ub(r, "copies_log2")
        if extra_real_note and "real_subfield" in str(r.get("algorithm_id", r.get("id", ""))):
            r["scope_note"] = f"{r.get('scope_note', '')} {extra_real_note}".strip()
        obligs = list(r.get("transfer_obligations", part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS))
        for eo in extra_obligations:
            if eo not in obligs:
                obligs.append(eo)
        r["transfer_obligations"] = obligs
        out.append(r)
    return out


_M03_SHIPPED_HEUR_SCOPE_NOTE = (
    "Module 03 certifies division-free off-diagonal CM Hermitian lift closure on free rational-determinant "
    "power-of-two cyclotomic R-modules (diagonal conjugate-invariant CM bi-shapes alone fall short at ranks "
    "k_* >= 5 by 1,395,100 / 374,210,256 / 22,730,721,552 dimensions at k_* = 5, 7, 9; non-free or "
    "non-rational-determinant CM modules remain conditional)."
)
_M03_SHIPPED_HEUR_ASSUMPTION = (
    "Off-diagonal conjugate-invariant CM Hermitian lift on free rational-determinant power-of-two cyclotomic "
    "R-modules (certified in Module 03; conditional outside free rational-determinant R-modules)."
)


def _scrub_m03_outside_scope_heur_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """Upgrade standalone conditional CM assumption/scope fields when `Module 03`'s free rational-determinant closure applies."""
    out = dict(row)
    assump = out.get("assumptions")
    if isinstance(assump, list):
        cleaned_a: List[str] = []
        for item in assump:
            s_it = str(item)
            if "outside the proved scope of Module 03" in s_it:
                cleaned_a.append(_M03_SHIPPED_HEUR_ASSUMPTION)
            else:
                cleaned_a.append(s_it)
        out["assumptions"] = cleaned_a
    elif isinstance(assump, str) and "outside the proved scope of Module 03" in assump:
        out["assumptions"] = assump.replace(
            "Conditional off-diagonal CM Hermitian lift on free rational-determinant R-modules (outside the proved scope of Module 03).",
            _M03_SHIPPED_HEUR_ASSUMPTION,
        ).replace("(outside the proved scope of Module 03)", "(certified on free rational-determinant R-modules in Module 03)")
    sc = str(out.get("scope_note", "")).strip()
    if "outside the proved scope of Module 03" in sc:
        out["scope_note"] = _M03_SHIPPED_HEUR_SCOPE_NOTE
    return out


def _build_part3_heuristic_rows(tiers: Dict[str, Any], *, m03_cm_closed: bool = False) -> List[Dict[str, Any]]:
    """
    Build `complete_heuristic` rows from `part3_bootstrap_iv.evaluate_part3_complete_tiers`,
    placing genuine real-subfield `O_N` (`zero CM lift`, tagged `'[Heuristic]'`) rows
    first (sorted ascending by value), followed by conjugate-invariant CM bi-shape heuristic rows
    explicitly tagged `'[Heuristic + Conditional CM lift]'` (sorted ascending by value).
    """
    real_in = tiers.get("real_on_complete_heuristic")
    cm_in = tiers.get("conditional_cm_complete_heuristic")
    if isinstance(real_in, list) and isinstance(cm_in, list):
        raw_real = [dict(r) for r in real_in]
        raw_cm = [dict(r) for r in cm_in]
    else:
        raw_real = []
        raw_cm = []
        for item in tiers.get("complete_heuristic", []):
            r_c = dict(item)
            alg_s = str(r_c.get("algorithm_id", r_c.get("id", ""))).lower()
            if r_c.get("conditional_cm_lift") is False or alg_s.startswith("real_"):
                raw_real.append(r_c)
            else:
                raw_cm.append(r_c)

    for r in raw_real:
        r["evidence_tag"] = "[Heuristic]"
        r["evidence"] = "[Heuristic]"
        r["evidence_status"] = "[Heuristic]"
        r["conditional_cm_lift"] = False

    cleaned_cm: List[Dict[str, Any]] = []
    for r in raw_cm:
        r["evidence_tag"] = "[Heuristic + Conditional CM lift]"
        r["evidence"] = "[Heuristic + Conditional CM lift]"
        r["evidence_status"] = "[Heuristic + Conditional CM lift]"
        r["conditional_cm_lift"] = True
        sc = str(r.get("scope_note", "")).strip()
        if "Module 03" not in sc:
            r["scope_note"] = (
                f"{sc} {_M03_SHIPPED_HEUR_SCOPE_NOTE if m03_cm_closed else part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE}"
            ).strip()
        cleaned_cm.append(_scrub_m03_outside_scope_heur_fields(r) if m03_cm_closed else r)

    raw_real.sort(key=lambda item: float(item["value"]))
    cleaned_cm.sort(key=lambda item: float(item["value"]))
    return raw_real + cleaned_cm


def _heur_summary_clause(heur_rows: Sequence[Dict[str, Any]]) -> str:
    real_vals = [float(r["value"]) for r in heur_rows if not bool(r.get("conditional_cm_lift", False))]
    cm_vals = [float(r["value"]) for r in heur_rows if bool(r.get("conditional_cm_lift", False))]
    if real_vals and cm_vals:
        return (
            f"real-subfield O_N heuristic {min(real_vals):.2e}..{max(real_vals):.2e} log2 quantum gates "
            f"(zero CM lift; [Heuristic + Conditional CM lift] {min(cm_vals):.2e}..{max(cm_vals):.2e})"
        )
    all_vals = [float(r["value"]) for r in heur_rows]
    return f"{min(all_vals):.2e}..{max(all_vals):.2e} log2 quantum gates"


def _estimate_sis_l2_bkz_beta(dim_tot: int, num_eqs: int, log2_q: float, l2_norm_bound: float) -> int:
    """Root-Hermite GSA fixed-point BKZ blocksize for Euclidean short-vector / forgery norm `l2_norm_bound`."""
    best_beta = max(40, dim_tot)
    for m_sub in range(max(32, num_eqs), dim_tot + 1, max(8, num_eqs // 8)):
        rhs = (float(num_eqs) / float(m_sub)) * log2_q
        for beta in range(40, m_sub + 1):
            lhs = float(m_sub) * _gsa_log2_delta(beta)
            if lhs + rhs <= math.log2(max(1.0001, l2_norm_bound)):
                if beta < best_beta:
                    best_beta = beta
                break
    return best_beta


_EXPECTED_M04_STDOUT_SHA256 = "da2e082caac79ebea13377e36f5a4bd36207533d76de6b62dc1134c68b91a76e"
_M04_REAL_PROVED_MIN_K = 2
_M04_CM_PROVED_MIN_K = 3
_M04_PROVED_MAX_K = 12
_M04_VERIFIER_MOD_BY_PATH: Dict[str, Any] = {}
_M04_A2_SUBROUTINE_PAIR_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def _validate_m04_archived_row_strict(row: Any) -> bool:
    """Validate an archived Section-4 Module 04 row against the shared type, height, and ordering contract."""
    if not isinstance(row, dict):
        return False
    n_r = row.get("n")
    k_r = row.get("k")
    if type(n_r) is not int or n_r < 16 or (n_r & (n_r - 1)) != 0:
        return False
    if type(k_r) is not int or not (_M04_CM_PROVED_MIN_K <= k_r <= _M04_PROVED_MAX_K):
        return False
    N_r = n_r // 2
    if type(row.get("N")) is not int or row.get("N") != N_r:
        return False
    if type(row.get("delta_real_on")) is not int or row.get("delta_real_on") != 2 * k_r:
        return False
    if "beta_input_bits" not in row or type(row.get("beta_input_bits")) is not int:
        return False
    if row["beta_input_bits"] != 30 * n_r * k_r:
        return False
    cnt80 = row.get("multiscale_inequalities_certified_80digit")
    if type(cnt80) is not int or cnt80 < 50:
        return False
    log2_N_r = N_r.bit_length() - 1
    p_floor = max(32, log2_N_r)
    for p_k, s_k, h_k, c0, cN, cP in (
        ("real_on_base_log2_P", "real_on_base_log2_S", "real_on_base_hnf_out_height_log2_ub", 138, 18, 8),
        ("real_on_log2_P", "real_on_log2_S", "real_on_hnf_out_height_log2_ub", 138, 18, 8),
        ("cm_base_log2_P", "cm_base_log2_S", "cm_base_hnf_out_height_log2_ub", 145, 28, 18),
        ("cm_log2_P", "cm_log2_S", "cm_hnf_out_height_log2_ub", 145, 28, 18),
    ):
        pv, sv, hv = row.get(p_k), row.get(s_k), row.get(h_k)
        if type(pv) is not int or pv < p_floor:
            return False
        if type(sv) is not int or not (1 <= sv <= pv):
            return False
        if type(hv) is not int or hv != c0 + cN * log2_N_r + cP * pv + sv:
            return False
    req_keys = (
        "real_on_e2e_log2_gates_ub",
        "real_on_base_e2e_log2_gates_ub",
        "real_on_classical_poly_ops_log2_ub",
        "real_on_base_classical_poly_ops_log2_ub",
        "multiscale_e2e_log2_gates_ub",
        "base_e2e_log2_gates_ub",
        "classical_poly_ops_log2_ub",
        "base_classical_poly_ops_log2_ub",
    )
    for rk in req_keys:
        v = row.get(rk)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False
    re_ms_g = Decimal(str(row["real_on_e2e_log2_gates_ub"]))
    re_bs_g = Decimal(str(row["real_on_base_e2e_log2_gates_ub"]))
    re_ms_c = Decimal(str(row["real_on_classical_poly_ops_log2_ub"]))
    re_bs_c = Decimal(str(row["real_on_base_classical_poly_ops_log2_ub"]))
    cm_ms_g = Decimal(str(row["multiscale_e2e_log2_gates_ub"]))
    cm_bs_g = Decimal(str(row["base_e2e_log2_gates_ub"]))
    cm_ms_c = Decimal(str(row["classical_poly_ops_log2_ub"]))
    cm_bs_c = Decimal(str(row["base_classical_poly_ops_log2_ub"]))
    if not (re_bs_g > re_ms_g > Decimal("1e5") and re_bs_c > re_ms_c > Decimal("100")):
        return False
    if not (cm_bs_g > cm_ms_g > Decimal("1e5") and cm_bs_c > cm_ms_c > Decimal("100")):
        return False
    return True


def _load_m04_a2_subroutine_bounds(n_ring: int, k_star: int) -> Optional[Dict[str, Any]]:
    """
    Load 80-digit A2 `Part 3 + Part 5` + propagated restricted-shear `RankTwo_{n/2}` quantum and
    classical upper bounds from `modules/04_rankl_section22_descent` within the proved arithmetic
    caller/return envelope domains (`2 <= k_* <= 12` / `4 <= delta <= 24` on Real; `3 <= k_* <= 12` on CM).
    Authenticates `M04/stdout.json` against `_EXPECTED_M04_STDOUT_SHA256` and the full Section-4 contract.
    Returns `None` if `Module 04` is absent, unauthentic, fails structural validation, or `k_* > 12`.
    """
    if n_ring < 16 or (n_ring & (n_ring - 1)) != 0:
        return None
    if not (_M04_REAL_PROVED_MIN_K <= k_star <= _M04_PROVED_MAX_K):
        return None
    m04_dir = _STAGING_ROOT / "modules" / "04_rankl_section22_descent"
    m04_stdout = m04_dir / "stdout.json"
    if not m04_stdout.is_file():
        return None
    try:
        m04_bytes = m04_stdout.read_bytes()
        if hashlib.sha256(m04_bytes).hexdigest() != _EXPECTED_M04_STDOUT_SHA256:
            return None
        m04_doc = json.loads(m04_bytes.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(m04_doc, dict):
        return None
    sec4 = m04_doc.get("section_4_multiscale_and_offcone_witness")
    sec5 = m04_doc.get("section_5_rankl_cost_tables")
    if not isinstance(sec4, dict) or not isinstance(sec5, dict):
        return None
    rk2_chk = sec4.get("construction_23_4_ranktwo_recursion_proof_check")
    br_chk = sec4.get("arithmetic_and_sampler_bridge_proof_check")
    if not isinstance(rk2_chk, dict) or not isinstance(br_chk, dict):
        return None
    if (
        rk2_chk.get("strictly_dominates_eta1_gates_and_visits_80digit") is not True
        or rk2_chk.get("clears_kappa0_three_thirtyseconds") is not True
        or type(rk2_chk.get("recursive_calls_per_stage2_visit")) is not int
        or rk2_chk.get("recursive_calls_per_stage2_visit") != 2
        or rk2_chk.get("propagated_restricted_shear_child_beta_cap_verified") is not True
        or rk2_chk.get("recursive_classical_restriction_return_and_gauss_base_included") is not True
        or rk2_chk.get("base_level_N1_classical_2d_gauss_zero_quantum_gates") is not True
        or type(rk2_chk.get("degree_shear_threshold_tower_nodes_certified")) is not int
        or rk2_chk.get("degree_shear_threshold_tower_nodes_certified") != 44
    ):
        return None
    if (
        br_chk.get("aggregate_hermitian_prefix_rank_d4_verified") is not True
        or br_chk.get("cubic_modular_lift_extension_verified") is not True
        or br_chk.get("phase1_gluing_coset_multiplier_and_20bit_reserve_verified") is not True
    ):
        return None
    proved_rows_04 = sec4.get("proved_multiscale_cm_bishape_table")
    if not isinstance(proved_rows_04, list) or len(proved_rows_04) != 6:
        return None
    if not all(_validate_m04_archived_row_strict(r_chk) for r_chk in proved_rows_04):
        return None
    for row in proved_rows_04:
        if row["n"] == n_ring and row["k"] == k_star:
            return {
                "real_gates_dec": Decimal(str(row["real_on_e2e_log2_gates_ub"])),
                "real_cl_dec": Decimal(str(row["real_on_classical_poly_ops_log2_ub"])),
                "cm_gates_dec": Decimal(str(row["multiscale_e2e_log2_gates_ub"])),
                "cm_cl_dec": Decimal(str(row["classical_poly_ops_log2_ub"])),
                "beta_input_bits": int(row["beta_input_bits"]),
            }

    vpath = m04_dir / "verify_rankl_section22_descent.py"
    if not vpath.is_file():
        return None
    ck = (str(vpath), n_ring, k_star)
    if ck in _M04_A2_SUBROUTINE_PAIR_CACHE:
        return dict(_M04_A2_SUBROUTINE_PAIR_CACHE[ck])
    try:
        vkey = str(vpath)
        if vkey not in _M04_VERIFIER_MOD_BY_PATH:
            spec_04 = importlib.util.spec_from_file_location("qc_mod04_verifier", vkey)
            if spec_04 is None or spec_04.loader is None:
                return None
            mod_04 = importlib.util.module_from_spec(spec_04)
            spec_04.loader.exec_module(mod_04)
            _M04_VERIFIER_MOD_BY_PATH[vkey] = mod_04
        mod_04 = _M04_VERIFIER_MOD_BY_PATH[vkey]
        re_04 = mod_04.certify_proved_real_on_iv(n_ring, k_star, use_multiscale=True)
        cm_in_dom = (_M04_CM_PROVED_MIN_K <= k_star <= _M04_PROVED_MAX_K)
        if cm_in_dom:
            cm_04 = mod_04.certify_proved_cm_bishape_iv(n_ring, k_star, use_multiscale=True)
            cm_g_d: Optional[Decimal] = Decimal(str(cm_04["e2e_log2_gates_ub"]))
            cm_c_d: Optional[Decimal] = Decimal(str(cm_04["classical_poly_ops_log2_ub"]))
        else:
            cm_g_d = None
            cm_c_d = None
        res_04: Dict[str, Any] = {
            "real_gates_dec": Decimal(str(re_04["e2e_log2_gates_ub"])),
            "real_cl_dec": Decimal(str(re_04["classical_poly_ops_log2_ub"])),
            "cm_gates_dec": cm_g_d,
            "cm_cl_dec": cm_c_d,
            "beta_input_bits": int(re_04["beta_input_bits"]),
        }
        _M04_A2_SUBROUTINE_PAIR_CACHE[ck] = res_04
        return dict(res_04)
    except Exception:
        return None


def _evaluate_part3_subroutine_tiers(
    n_ring: int,
    k_star: int,
    *,
    bkz_beta: Optional[int],
    show_beta_sweep: bool,
) -> Dict[str, Any]:
    """
    Evaluate `part3_bootstrap_iv` reference/heuristic tiers for `_eval_part3_subroutine`, handling
    the three optional `[CN11] BKZ-beta` comparators (`real form-seeding`, `CM hybrid`, `CM form-seeding`)
    independently per route whenever at least one route has `N * ell_max < 50`.
    """
    N = n_ring // 2
    delta_real = 2 * k_star
    ell_real_max = part3_bootstrap_iv._default_real_ell_max(delta_real)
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
    ell_form_max = 2 if k_star == 2 else min(14, ell_hyb_max + 2)

    D_real_max = N * ell_real_max
    D_hyb_max = N * ell_hyb_max
    D_form_max = N * ell_form_max
    D_any_max = max(D_real_max, D_hyb_max, D_form_max)

    if bkz_beta is not None:
        if D_any_max < 50:
            raise _ParamValidationError(
                f"Section 22 BKZ blocksize beta={bkz_beta!r} >= 50 exceeds all route inner Z-dimensions "
                f"(max {D_any_max} at n={n_ring}, k_*={k_star})."
            )
        if not (50 <= int(bkz_beta) <= D_any_max):
            raise _ParamValidationError(
                f"bkz_beta={bkz_beta!r} outside valid range [50, {D_any_max}]"
            )

    if min(D_real_max, D_hyb_max, D_form_max) >= 50:
        return _evaluate_part3_tiers_checked(
            n_ring, k_star, bkz_beta=bkz_beta, show_beta_sweep=show_beta_sweep
        )

    real_sub_proved = part3_bootstrap_iv.solve_and_certify_real_on_iv(
        n_ring,
        delta_real,
        dyadic_richardson=True,
        multiscale_adaptive=True,
        rational_det_basis=True,
    )
    cond_cm = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
        n_ring,
        k_star,
        dyadic_richardson=True,
        multiscale_adaptive=True,
    )
    real_wbkz_ell2 = part3_bootstrap_iv.solve_real_on_rankl_clean(
        n_ring,
        delta_real,
        ell=2,
        a0_model="without_bkz_ell2",
        dyadic_richardson=True,
        multiscale_adaptive=True,
    )
    real_heur: List[Dict[str, Any]] = [
        {
            "id": f"real_on_without_bkz_ell2_delta{delta_real}_gates",
            "algorithm_id": f"real_on_without_bkz_ell2_delta{delta_real}_gates",
            "label": f"Real-subfield O_N (delta={delta_real}, zero CM lift) Without-BKZ pure-quantum ell=2 RankTwo_N descent + H1-H4 + conditioned Babai",
            "value": _fmt_est_float(real_wbkz_ell2["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "evidence_status": real_wbkz_ell2["evidence_status"],
            "conditional_cm_lift": False,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(real_wbkz_ell2["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(real_wbkz_ell2["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": real_wbkz_ell2["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": real_wbkz_ell2["scaling_parameter"],
            "assumptions": real_wbkz_ell2["assumptions"],
            "scope_note": real_wbkz_ell2["scope_note"],
        }
    ]
    if delta_real >= 6:
        real_wbkz_ell4 = part3_bootstrap_iv.solve_real_on_rankl_clean(
            n_ring,
            delta_real,
            ell=4,
            a0_model="without_bkz_recursive_approx_ell4",
            dyadic_richardson=True,
            multiscale_adaptive=True,
        )
        real_heur.append({
            "id": f"real_on_without_bkz_recursive_approx_ell4_delta{delta_real}_gates",
            "algorithm_id": f"real_on_without_bkz_recursive_approx_ell4_delta{delta_real}_gates",
            "label": f"Real-subfield O_N (delta={delta_real}, zero CM lift) Without-BKZ pure-quantum ell=4 recursive Approx(delta=4) + RankTwo_N + H1-H4",
            "value": _fmt_est_float(real_wbkz_ell4["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "evidence_status": real_wbkz_ell4["evidence_status"],
            "conditional_cm_lift": False,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(real_wbkz_ell4["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(real_wbkz_ell4["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": real_wbkz_ell4["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": real_wbkz_ell4["scaling_parameter"],
            "assumptions": real_wbkz_ell4["assumptions"],
            "scope_note": real_wbkz_ell4["scope_note"],
        })

    omitted_bkz_routes: List[str] = []
    if D_real_max >= 50:
        real_ell_cands = sorted({2, 3, 4, 5, 6, 8, 11, ell_real_max} & set(range(2, ell_real_max + 1)))
        real_bkz = part3_bootstrap_iv._select_best_real_bkz_sol(
            n_ring,
            delta_real,
            ell_candidates=real_ell_cands,
            a0_model="bkz_beta_form_seeding",
            b_req=int(bkz_beta) if bkz_beta is not None else None,
            dyadic_richardson=True,
            multiscale_adaptive=True,
        )
        ell_real_chosen = int(real_bkz["ell"])
        beta_real_chosen = int(real_bkz["bkz_beta"])
        tag_real_b = f"HKZ (beta={beta_real_chosen})" if real_bkz["is_hkz_endpoint"] else f"[CN11] BKZ-{beta_real_chosen}"
        real_heur.append({
            "id": f"real_on_bkz_beta_ell{ell_real_chosen}_beta{beta_real_chosen}_delta{delta_real}_gates",
            "algorithm_id": f"real_on_bkz_beta_ell{ell_real_chosen}_beta{beta_real_chosen}_delta{delta_real}_gates",
            "label": f"Real-subfield O_N (delta={delta_real}, zero CM lift) Section-22 {tag_real_b} (ell={ell_real_chosen}) + dyadic Richardson + conditioned Babai",
            "bkz_beta": beta_real_chosen,
            "is_hkz_endpoint": real_bkz["is_hkz_endpoint"],
            "ell": ell_real_chosen,
            "value": _fmt_est_float(real_bkz["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "evidence_status": real_bkz["evidence_status"],
            "conditional_cm_lift": False,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(real_bkz["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(real_bkz["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": real_bkz["inner_subroutine_cost"],
            "scaling_in_n": real_bkz["scaling_in_n"],
            "scaling_parameter": real_bkz["scaling_parameter"],
            "assumptions": real_bkz["assumptions"],
            "scope_note": real_bkz["scope_note"],
        })
    else:
        omitted_bkz_routes.append(f"real-subfield O_{N} form-seeding (max inner Z-dim {D_real_max} < 50)")

    heur_wbkz_ell2 = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
        n_ring,
        k_star,
        ell=2,
        a0_model="without_bkz_ell2",
        dyadic_richardson=True,
        multiscale_adaptive=True,
    )
    cm_heur: List[Dict[str, Any]] = [
        {
            "id": "without_bkz_ell2_gates",
            "algorithm_id": "without_bkz_ell2_gates",
            "label": "[Conditional CM lift] Without-BKZ pure-quantum ell=2 RankTwo_N descent + H1-H4 + dyadic Richardson + conditioned Babai collimation",
            "value": _fmt_est_float(heur_wbkz_ell2["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(heur_wbkz_ell2["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(heur_wbkz_ell2["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": heur_wbkz_ell2["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": heur_wbkz_ell2["scaling_parameter"],
            "assumptions": heur_wbkz_ell2["assumptions"],
            "scope_note": heur_wbkz_ell2["scope_note"],
        }
    ]
    if k_star >= 5:
        heur_wbkz_ell4 = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
            n_ring,
            k_star,
            ell=4,
            a0_model="without_bkz_recursive_approx_ell4",
            dyadic_richardson=True,
            multiscale_adaptive=True,
        )
        cm_heur.append({
            "id": "without_bkz_recursive_approx_ell4_gates",
            "algorithm_id": "without_bkz_recursive_approx_ell4_gates",
            "label": "[Conditional CM lift] Without-BKZ pure-quantum ell=4 recursive Approx(delta=4) + RankTwo_N + H1-H4 + dyadic Richardson + conditioned Babai",
            "value": _fmt_est_float(heur_wbkz_ell4["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(heur_wbkz_ell4["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(heur_wbkz_ell4["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": heur_wbkz_ell4["inner_subroutine_cost"],
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": heur_wbkz_ell4["scaling_parameter"],
            "assumptions": heur_wbkz_ell4["assumptions"],
            "scope_note": heur_wbkz_ell4["scope_note"],
        })

    if D_hyb_max >= 50:
        if bkz_beta is not None:
            hyb_cands = sorted({2, 3, 4, 6, 9, 11, ell_hyb_max} & set(range(2, ell_hyb_max + 1)))
            heur_hyb = part3_bootstrap_iv._select_best_cm_bkz_sol(
                n_ring,
                k_star,
                ell_candidates=hyb_cands,
                a0_model="hybrid_bkz_form_quantum_submodule",
                b_req=int(bkz_beta),
                dyadic_richardson=True,
                multiscale_adaptive=True,
            )
        else:
            heur_hyb = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
                n_ring,
                k_star,
                ell=ell_hyb_max,
                a0_model="hybrid_bkz_form_quantum_submodule",
                bkz_beta=D_hyb_max,
                dyadic_richardson=True,
                multiscale_adaptive=True,
            )
        ell_hyb = int(heur_hyb["ell"])
        beta_hyb = int(heur_hyb["bkz_beta"])
        tag_hyb_b = f"HKZ (beta={beta_hyb})" if heur_hyb["is_hkz_endpoint"] else f"[CN11] BKZ-{beta_hyb}"
        cm_heur.append({
            "id": f"hybrid_bkz_form_quantum_submodule_ell{ell_hyb}_beta{beta_hyb}_gates",
            "algorithm_id": f"hybrid_bkz_form_quantum_submodule_ell{ell_hyb}_beta{beta_hyb}_gates",
            "label": f"[Conditional CM lift] Section-22 hybrid {tag_hyb_b} Wishart Form + quantum Approx(delta={ell_hyb}) Submodule + dyadic Richardson",
            "bkz_beta": beta_hyb,
            "is_hkz_endpoint": heur_hyb["is_hkz_endpoint"],
            "ell": ell_hyb,
            "value": _fmt_est_float(heur_hyb["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(heur_hyb["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(heur_hyb["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": heur_hyb["inner_subroutine_cost"],
            "scaling_in_n": heur_hyb["scaling_in_n"],
            "scaling_parameter": heur_hyb["scaling_parameter"],
            "assumptions": heur_hyb["assumptions"],
            "scope_note": heur_hyb["scope_note"],
        })
    else:
        omitted_bkz_routes.append(f"CM hybrid Wishart-form/quantum-submodule (max inner Z-dim {D_hyb_max} < 50)")

    if D_form_max >= 50:
        if bkz_beta is not None:
            form_cands = sorted({2, 3, 4, 5, 6, 8, 11, 13, ell_form_max} & set(range(2, ell_form_max + 1)))
            heur_bkz = part3_bootstrap_iv._select_best_cm_bkz_sol(
                n_ring,
                k_star,
                ell_candidates=form_cands,
                a0_model="bkz_beta_form_seeding",
                b_req=int(bkz_beta),
                dyadic_richardson=True,
                multiscale_adaptive=True,
            )
        else:
            heur_bkz = part3_bootstrap_iv.solve_cm_bishape_rankl_clean(
                n_ring,
                k_star,
                ell=ell_form_max,
                a0_model="bkz_beta_form_seeding",
                bkz_beta=D_form_max,
                dyadic_richardson=True,
                multiscale_adaptive=True,
            )
        ell_form = int(heur_bkz["ell"])
        beta_form = int(heur_bkz["bkz_beta"])
        tag_form_b = f"HKZ (beta={beta_form})" if heur_bkz["is_hkz_endpoint"] else f"[CN11] BKZ-{beta_form}"
        cm_heur.append({
            "id": f"bkz_beta_form_seeding_ell{ell_form}_beta{beta_form}_gates",
            "algorithm_id": f"bkz_beta_form_seeding_ell{ell_form}_beta{beta_form}_gates",
            "label": f"[Conditional CM lift] Section-22 {tag_form_b} Wishart form seeding (ell={ell_form}) + dyadic Richardson + conditioned Babai collimation",
            "bkz_beta": beta_form,
            "is_hkz_endpoint": heur_bkz["is_hkz_endpoint"],
            "ell": ell_form,
            "value": _fmt_est_float(heur_bkz["log2_e2e_gates"], 2),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic + Conditional CM lift]",
            "evidence_status": "[Heuristic + Conditional CM lift]",
            "conditional_cm_lift": True,
            "inner_classical_ops_per_visit_log2": _fmt_est_float(heur_bkz["inner_classical_ops_per_visit_log2"], 2),
            "inner_classical_ops_log2": _fmt_est_float(heur_bkz["inner_classical_ops_log2"], 2),
            "inner_subroutine_cost": heur_bkz["inner_subroutine_cost"],
            "scaling_in_n": heur_bkz["scaling_in_n"],
            "scaling_parameter": heur_bkz["scaling_parameter"],
            "assumptions": heur_bkz["assumptions"],
            "scope_note": heur_bkz["scope_note"],
        })
    else:
        omitted_bkz_routes.append(f"CM Wishart form-seeding (max inner Z-dim {D_form_max} < 50)")

    sweep_rows: List[Dict[str, Any]] = []
    real_sweep_rows: List[Dict[str, Any]] = []
    if show_beta_sweep:
        if D_form_max >= 50:
            sweep_rows = part3_bootstrap_iv.evaluate_bkz_beta_tradeoff_curve(
                n_ring,
                k_star,
                a0_model="bkz_beta_form_seeding",
            )
        if D_real_max >= 50:
            real_sweep_rows = part3_bootstrap_iv.evaluate_real_on_bkz_beta_tradeoff_curve(
                n_ring,
                delta_real,
                a0_model="bkz_beta_form_seeding",
            )

    return {
        "real_subroutine_proved_detail": real_sub_proved,
        "conditional_cm_bishape_detail": cond_cm,
        "real_on_complete_heuristic": real_heur,
        "conditional_cm_complete_heuristic": cm_heur,
        "bkz_beta_sweep": sweep_rows,
        "real_bkz_beta_sweep": real_sweep_rows,
        "omitted_bkz_routes": omitted_bkz_routes,
        "max_eligible_bkz_dim": D_any_max,
    }


def _eval_part3_subroutine(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate an isolated Part 3 `SquareRoot` + Part 5 collimation subroutine benchmark (`Module 03` / `Module 04`):
      - Proved bounds route through `Module 04`'s 80-digit `A2` recursion (propagated `Definition C.2`
        restricted-shear `RankTwo_N` child bit-lengths down to `Z`, `2` recursive calls per Stage-2 visit,
        Phase-I `A_0/A_1` Gaussian sampler compilation containment, and composed classical bit-operations);
      - Real-subfield `O_{n/2}` (`delta = 2 * k_*`) subroutine bound is `[Proved]` on the proved rank
        domain `2 <= k_* <= 12` (`4 <= delta <= 24`) when certified by `Module 04`;
      - Conjugate-invariant CM bi-shape subroutine bound (`k_*`) is `[Proved]` on `3 <= k_* <= 12` when
        **both** `Module 04`'s recursive + sampler + cubic modular-lift + height-domain (`S <= P`) premises
        **and** `Module 03`'s division-free off-diagonal CM Hermitian lift closure on free rational-determinant
        power-of-two cyclotomic `R`-modules hold; queries with `k_* > 12` (`delta > 24`) or CM at `k_* = 2`
        are placed in `withheld_pending_transfer`;
      - Heuristic rows lead with genuine real-subfield `O_{n/2}` (`[Heuristic]`, Without-BKZ `ell = 2` and
        `ell = 4` + `[CN11]` `BKZ-beta` when `N * ell_max >= 50`), followed by `[Heuristic + Conditional CM lift]`.
    """
    params = dict(spec.get("parameters", {}))
    n_candidates: List[int] = []
    for n_key in ("n", "cyclotomic_degree_n"):
        for src_d in (spec, params):
            if n_key in src_d and src_d[n_key] is not None:
                n_candidates.append(_parse_strict_int(src_d, n_key, 256))
    if len(set(n_candidates)) > 1:
        raise _ParamValidationError(f"Conflicting Part 3 degree parameters across aliases: {n_candidates!r}")
    n_ring = n_candidates[0] if n_candidates else 256

    k_candidates: List[int] = []
    for k_key in ("k_star", "k", "k_rank", "module_rank_k"):
        for src_d in (spec, params):
            if k_key in src_d and src_d[k_key] is not None:
                k_candidates.append(_parse_strict_int(src_d, k_key, 5))
    if len(set(k_candidates)) > 1:
        raise _ParamValidationError(f"Conflicting Part 3 rank parameters across aliases: {k_candidates!r}")
    k_star = k_candidates[0] if k_candidates else 5
    if n_ring < 16 or (n_ring & (n_ring - 1)) != 0 or k_star < 2:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 3 Section 22 SquareRoot + Section 23 RankTwo_N subroutine",
            reason=f"Isolated Part 3 subroutine requires power-of-two n >= 16 and rank k_star >= 2, got (n={n_ring}, k_star={k_star}).",
        )
    bkz_beta, show_sweep = _extract_bkz_sweep_options(params)
    tiers = _evaluate_part3_subroutine_tiers(
        n_ring, k_star, bkz_beta=bkz_beta, show_beta_sweep=show_sweep
    )

    shortfall = _DIAGONAL_BISHAPE_SHORTFALLS.get(k_star)
    shortfall_str = (
        f" (exact one-step diagonal bi-shape Hermitian shortfall at k_* = {k_star}: {shortfall:,} dimensions)"
        if shortfall is not None
        else ""
    )
    sp_sub = f"n = 2^r (cyclotomic ring degree, with isolated module rank k_star = {k_star} / real rank delta = {2 * k_star} fixed)"

    m03_cm_closed = False
    m03_stdout_p = _STAGING_ROOT / "modules" / "03_cm_bishape_part3" / "stdout.json"
    if m03_stdout_p.is_file():
        try:
            m03_doc = json.loads(m03_stdout_p.read_text(encoding="utf-8"))
            m03_cl = m03_doc.get("off_diagonal_cm_closure", {})
            m03_cm_closed = (
                isinstance(m03_cl, dict)
                and m03_cl.get("proved_in_this_release") is True
                and m03_cl.get("ring_scope") == "power_of_two_cyclotomic_Z_zeta_2n_n_ge_2"
                and m03_cl.get("ambient_module_scope") == "free_R_module_with_rational_place_independent_det"
            )
        except Exception:
            m03_cm_closed = False

    a2_bounds = _load_m04_a2_subroutine_bounds(n_ring, k_star)
    N_pl = n_ring // 2
    tower_steps = N_pl.bit_length() - 1
    proved_rows: List[Dict[str, Any]] = []
    withheld_rows: List[Dict[str, Any]] = []
    cm_is_proved = False

    if a2_bounds is not None:
        prv_real_g_ex = a2_bounds["real_gates_dec"]
        prv_real_cl_ex = a2_bounds["real_cl_dec"]
        cm_g_opt = a2_bounds["cm_gates_dec"]
        cm_cl_opt = a2_bounds["cm_cl_dec"]
        beta_in_a2 = a2_bounds["beta_input_bits"]
        proved_rows.append({
            "algorithm_id": f"proved_real_on_subroutine_delta{2 * k_star}",
            "label": f"Totally real subfield O_{{{N_pl}}} Schur SquareRoot + dyadic Richardson + uniform-D adaptive KKT + Part 5 collimation (delta = {2 * k_star})",
            "evidence_tag": "[Proved]",
            "problem_model": "worst_case_input_universal",
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": prv_real_g_ex,
            "value_dec": str(prv_real_g_ex),
            "inner_classical_ops_log2": prv_real_cl_ex,
            "inner_classical_ops_log2_dec": str(prv_real_cl_ex),
            "source_module": "modules/04_rankl_section22_descent",
            "inner_subroutine_cost": (
                f"Included in value: full {tower_steps}-step Section 23 RankTwo_{{{N_pl}}} dyadic tower with propagated "
                f"Definition C.2 restricted-shear child bit-lengths (composed classical bit-operations <= 2^{_fmt_upper_float(prv_real_cl_ex, 2)})"
            ),
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": sp_sub,
            "scope_note": (
                f"Certified 80-digit mpmath.iv input-universal expected-work upper bound over internal sampler coins on every admissible "
                f"free O_{{{N_pl}}}-module (delta = {2 * k_star}) with positive rational determinant, input bit-length <= {beta_in_a2}, "
                f"common-denominator height domain (P >= 2^32, S <= P, D <= P), Phase-I A_0/A_1 Gaussian sampler compilation containment, "
                f"canonical Definition C.2 HNF returns, propagated RankTwo_{{{N_pl}}} restricted-shear child bit-lengths (2 recursive calls per visit) down to Z, "
                f"and uniform Stage-1 cutoff D_g == D."
            ),
        })
        if cm_g_opt is not None and cm_cl_opt is not None:
            cm_g_ex = cm_g_opt
            cm_cl_ex = cm_cl_opt
            if m03_cm_closed:
                cm_is_proved = True
                proved_rows.insert(0, {
                    "algorithm_id": f"cm_bishape_subroutine_k{k_star}",
                    "label": f"Conjugate-invariant CM bi-shape Part 3 subroutine (k_* = {k_star}) + dyadic Richardson + uniform-D adaptive KKT",
                    "evidence_tag": "[Proved]",
                    "problem_model": "worst_case_input_universal",
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": cm_g_ex,
                    "value_dec": str(cm_g_ex),
                    "inner_classical_ops_log2": cm_cl_ex,
                    "inner_classical_ops_log2_dec": str(cm_cl_ex),
                    "source_module": "modules/04_rankl_section22_descent",
                    "inner_subroutine_cost": (
                        f"Included in value: full {tower_steps}-step Section 23 RankTwo_{{{N_pl}}} dyadic tower with propagated "
                        f"Definition C.2 restricted-shear child bit-lengths (composed classical bit-operations <= 2^{_fmt_upper_float(cm_cl_ex, 2)})"
                    ),
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": sp_sub,
                    "scope_note": (
                        f"Certified 80-digit mpmath.iv input-universal expected-work upper bound on every admissible free power-of-two cyclotomic "
                        f"R-module (R = Z[x]/(x^{n_ring} + 1)) with positive rational place-independent determinant, input bit-length <= {beta_in_a2}, "
                        f"cubic modular lift C*(Q*I - A) = -Q*F mod Q*O, common-denominator height domain (P >= 2^32, S <= P, D <= P), "
                        f"Phase-I A_0/A_1 Gaussian sampler compilation containment, canonical Definition C.2 HNF returns, propagated RankTwo_{{{N_pl}}} "
                        f"restricted-shear child bit-lengths (2 recursive calls per visit) down to Z, uniform Stage-1 cutoff D_g == D, and Module 03's "
                        f"division-free off-diagonal CM Hermitian lift closure" + shortfall_str + "."
                    ),
                })
            else:
                withheld_rows.append({
                    "algorithm_id": f"conditional_cm_bishape_subroutine_k{k_star}",
                    "label": f"Conditional conjugate-invariant CM bi-shape reference (k_* = {k_star}) + dyadic Richardson + uniform-D adaptive KKT",
                    "evidence_tag": part3_bootstrap_iv.CM_CONDITIONAL_EVIDENCE_STATUS,
                    "direction": "<=",
                    "unit": "log2_elementary_quantum_gates",
                    "value": cm_g_ex,
                    "value_dec": str(cm_g_ex),
                    "inner_classical_ops_log2": cm_cl_ex,
                    "inner_classical_ops_log2_dec": str(cm_cl_ex),
                    "source_module": "modules/04_rankl_section22_descent",
                    "inner_subroutine_cost": (
                        f"Included in value: full {tower_steps}-step Section 23 RankTwo_{{{N_pl}}} dyadic tower with propagated "
                        f"Definition C.2 restricted-shear child bit-lengths (composed classical bit-operations <= 2^{_fmt_upper_float(cm_cl_ex, 2)})"
                    ),
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": sp_sub,
                    "scope_note": part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE + shortfall_str,
                    "transfer_obligations": [
                        "Off-diagonal conjugate-invariant CM Hermitian lift closure across Section 22 independent bi-flags and Section 20 / Appendix D quotient bases."
                    ],
                })
        else:
            cm_det = tiers["conditional_cm_bishape_detail"]
            cm_g_ex = _get_exact_ub(cm_det, "log2_e2e_gates_ub")
            cm_c_ex = _get_exact_ub(cm_det, "log2_e2e_copies_ub")
            withheld_rows.append({
                "algorithm_id": f"conditional_cm_bishape_subroutine_k{k_star}",
                "label": f"Conditional conjugate-invariant CM bi-shape reference (k_* = {k_star}) outside proved CM height domain 3 <= k_* <= 12",
                "evidence_tag": "[Conditional on CM k_* >= 3 height domain & Module 04 caller envelope]",
                "direction": "<=",
                "unit": "log2_elementary_quantum_gates",
                "value": cm_g_ex,
                "copies_log2": cm_c_ex,
                "inner_subroutine_cost": "Included in value: unpropagated Section 23 RankTwo_N reference + Part 5 A_0/A_1 DGS",
                "scaling_in_n": "quasi_polynomial",
                "scaling_parameter": sp_sub,
                "scope_note": (
                    f"Withheld at k_* = {k_star} because Module 04's conjugate-invariant CM bi-shape common-denominator "
                    f"height domain (S <= P with f_bi = k_*(k_* - 1)) and proved caller/return classical work envelope "
                    f"cover 3 <= k_* <= 12; the totally real O_{{{N_pl}}} bound at delta = {2 * k_star} is certified in complete_proved."
                    + shortfall_str
                ),
                "transfer_obligations": [
                    "Common-denominator height-domain closure (S <= P) and Module 04 caller/return classical work-envelope verification for conjugate-invariant CM bi-shape rank k_* = 2 (proved CM domain: 3 <= k_* <= 12)."
                ],
            })
    else:
        real_det = tiers["real_subroutine_proved_detail"]
        prv_real_g_ex = _get_exact_ub(real_det, "log2_e2e_gates_ub")
        prv_real_c_ex = _get_exact_ub(real_det, "log2_e2e_copies_ub")
        cm_det = tiers["conditional_cm_bishape_detail"]
        cm_g_ex = _get_exact_ub(cm_det, "log2_e2e_gates_ub")
        cm_c_ex = _get_exact_ub(cm_det, "log2_e2e_copies_ub")
        if k_star > _M04_PROVED_MAX_K:
            real_w_tag = "[Conditional on delta <= 24 Module 04 caller/return envelope & propagated RankTwo_N]"
            real_w_note = (
                f"Withheld unpropagated reference at k_* = {k_star} (delta = {2 * k_star} > 24): Module 04's proved classical caller, "
                f"Definition C.2 HNF return-canonicalization, and Phase-I gluing work envelopes cover "
                f"2 <= k_* <= 12 (4 <= delta <= 24) on totally real O_{{{N_pl}}}, and promoting this point also requires "
                f"recomputing the 80-digit recursion with propagated Definition C.2 restricted-shear RankTwo_{{{N_pl}}} child bit-lengths."
            )
            real_w_obligs = [
                f"Extend Module 04's explicit classical caller, Definition C.2 HNF return-canonicalization, and Phase-I gluing work-envelope proofs beyond delta <= 24 (queried delta = {2 * k_star}).",
                "Recompute the 80-digit Section 23 RankTwo_N recursion with propagated Definition C.2 restricted-shear child bit-lengths and Phase-I A_0/A_1 sampler containment.",
            ]
            cm_w_tag = "[Conditional on k_* <= 12 Module 04 caller/return envelope & propagated RankTwo_N]"
            cm_w_note = (
                f"Withheld unpropagated reference at k_* = {k_star} (> 12): Module 04's proved conjugate-invariant CM bi-shape classical caller, "
                f"cubic modular-lift, and Definition C.2 HNF return-canonicalization work envelopes cover 3 <= k_* <= 12, and promoting this point "
                f"also requires recomputing the 80-digit recursion with propagated Definition C.2 restricted-shear RankTwo_{{{N_pl}}} child bit-lengths."
                + shortfall_str
            )
            cm_w_obligs = [
                f"Extend Module 04's explicit CM bi-shape classical caller, cubic modular-lift, and Definition C.2 HNF return-canonicalization work-envelope proofs beyond k_* <= 12 (queried k_* = {k_star}).",
                "Recompute the 80-digit Section 23 RankTwo_N recursion with propagated Definition C.2 restricted-shear child bit-lengths and Phase-I A_0/A_1 sampler containment.",
            ]
        else:
            real_w_tag = "[Conditional on Module 04 propagated RankTwo_N & sampler containment]"
            real_w_note = "Fallback reference when an authentic modules/04_rankl_section22_descent certificate is unavailable; withheld pending propagated Definition C.2 restricted-shear child bit-lengths and Phase-I sampler containment."
            real_w_obligs = [
                "Propagated Definition C.2 restricted-shear child bit-lengths across the Section 23 RankTwo_N tower and Phase-I A_0/A_1 Gaussian sampler compilation containment (modules/04_rankl_section22_descent)."
            ]
            if m03_cm_closed:
                cm_w_tag = "[Conditional on Module 04 propagated RankTwo_N & sampler containment]"
                cm_w_note = (
                    "Fallback reference when an authentic modules/04_rankl_section22_descent certificate is unavailable "
                    "(Module 03 certifies division-free off-diagonal CM Hermitian lift closure on free rational-determinant power-of-two cyclotomic R-modules); "
                    "withheld pending propagated Definition C.2 restricted-shear child bit-lengths and Phase-I sampler containment."
                    + shortfall_str
                )
                cm_w_obligs = [
                    "Propagated Definition C.2 restricted-shear child bit-lengths across the Section 23 RankTwo_N tower and Phase-I A_0/A_1 Gaussian sampler compilation containment (modules/04_rankl_section22_descent).",
                ]
            else:
                cm_w_tag = part3_bootstrap_iv.CM_CONDITIONAL_EVIDENCE_STATUS
                cm_w_note = part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE + shortfall_str
                cm_w_obligs = [
                    "Off-diagonal conjugate-invariant CM Hermitian lift closure across Section 22 independent bi-flags and Section 20 / Appendix D quotient bases.",
                    "Propagated Definition C.2 restricted-shear child bit-lengths across the Section 23 RankTwo_N tower and Phase-I A_0/A_1 Gaussian sampler compilation containment (modules/04_rankl_section22_descent).",
                ]
            if k_star < _M04_CM_PROVED_MIN_K:
                cm_w_obligs.insert(
                    0,
                    "Extend Module 04's conjugate-invariant CM bi-shape classical caller/return work and height-cap domain S <= P down to k_* = 2.",
                )
        withheld_rows.append({
            "algorithm_id": f"real_on_subroutine_unpropagated_ref_delta{2 * k_star}",
            "label": f"Real subfield O_{{{N_pl}}} Part 3 subroutine reference without Module 04 propagated-shear RankTwo_{{{N_pl}}} certificate (delta = {2 * k_star})",
            "evidence_tag": real_w_tag,
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": prv_real_g_ex,
            "copies_log2": prv_real_c_ex,
            "inner_subroutine_cost": "Included in value: unpropagated Section 23 RankTwo_N reference + Part 5 A_0/A_1 DGS",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": sp_sub,
            "scope_note": real_w_note,
            "transfer_obligations": real_w_obligs,
        })
        withheld_rows.append({
            "algorithm_id": f"conditional_cm_bishape_subroutine_k{k_star}",
            "label": f"Conditional conjugate-invariant CM bi-shape reference (k_* = {k_star}) + dyadic Richardson + uniform-D adaptive KKT",
            "evidence_tag": cm_w_tag,
            "direction": "<=",
            "unit": "log2_elementary_quantum_gates",
            "value": cm_g_ex,
            "copies_log2": cm_c_ex,
            "inner_subroutine_cost": "Included in value: unpropagated Section 23 RankTwo_N reference + Part 5 A_0/A_1 DGS",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": sp_sub,
            "scope_note": cm_w_note,
            "transfer_obligations": cm_w_obligs,
        })
    heur_rows = _build_part3_heuristic_rows(tiers, m03_cm_closed=m03_cm_closed)
    z_dim = n_ring * k_star
    bkz_ref = _fmt_est_float(0.257 * float(z_dim), 1)

    params.update({"n": n_ring, "k_star": k_star, "delta_real": 2 * k_star})
    if shortfall is not None:
        params["one_step_diagonal_bishape_shortfall"] = shortfall
    if bkz_beta is not None:
        params["beta"] = bkz_beta
    if show_sweep:
        raw_cm_sw = list(tiers["bkz_beta_sweep"])
        params["bkz_beta_sweep"] = [_scrub_m03_outside_scope_heur_fields(r_sw) for r_sw in raw_cm_sw] if m03_cm_closed else raw_cm_sw
        params["real_bkz_beta_sweep"] = list(tiers.get("real_bkz_beta_sweep", []))

    real_is_proved = a2_bounds is not None
    real_summary_lbl = "subroutine bound" if real_is_proved else "withheld unpropagated subroutine reference"
    cm_summary_lbl = "CM bi-shape bound" if cm_is_proved else "withheld conditional CM bi-shape reference"
    if cm_is_proved:
        cm_note_line = (
            "Module 03 certifies division-free off-diagonal CM Hermitian lift closure on free rational-determinant power-of-two cyclotomic R-modules; "
            "Module 04 certifies the 80-digit propagated-shear RankTwo_N + Phase-I sampler-containment recursion on 3 <= k_* <= 12 (and 2 <= k_* <= 12 on totally real O_{n/2})."
        )
    elif k_star > _M04_PROVED_MAX_K:
        cm_note_line = (
            f"Queried rank k_* = {k_star} (delta = {2 * k_star}) exceeds Module 04's proved caller/return classical work-envelope domain "
            "(2 <= k_* <= 12 / 4 <= delta <= 24 on O_{n/2}; 3 <= k_* <= 12 on CM); both unpropagated references are withheld in withheld_pending_transfer."
        )
    elif a2_bounds is not None and k_star < _M04_CM_PROVED_MIN_K:
        cm_note_line = (
            "At k_* = 2, the totally real O_{n/2} bound (delta = 4) is certified in complete_proved by Module 04, "
            "while conjugate-invariant CM bi-shape is withheld in withheld_pending_transfer (proved CM height/caller domain: 3 <= k_* <= 12)."
        )
    elif m03_cm_closed:
        cm_note_line = (
            "Module 03 certifies division-free off-diagonal CM Hermitian lift closure on free rational-determinant power-of-two cyclotomic R-modules; "
            "an authentic modules/04_rankl_section22_descent propagated-shear RankTwo_N + Phase-I sampler-containment certificate is unavailable, "
            "so both unpropagated references are withheld in withheld_pending_transfer."
        )
    else:
        cm_note_line = part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE
    omitted_routes = list(tiers.get("omitted_bkz_routes", []))
    max_elig_dim = int(tiers.get("max_eligible_bkz_dim", 50))
    if omitted_routes:
        if max_elig_dim >= 50:
            second_note_line = (
                f"Optional [CN11] BKZ-beta (beta >= 50) comparator omitted only for {', '.join(omitted_routes)}; "
                f"eligible routes with inner Z-dim >= 50 (max {max_elig_dim}) and pure-quantum Without-BKZ heuristic estimates are included."
            )
        else:
            second_note_line = (
                f"All three optional [CN11] BKZ-beta (beta >= 50) comparators are omitted because their inner Z-dimensions are below 50 "
                f"({', '.join(omitted_routes)}); pure-quantum Without-BKZ heuristic estimates are reported."
            )
    else:
        second_note_line = "Use `--beta <int>` (`>= 50`) or `--show-beta-sweep` to inspect the Section 22 [CN11] BKZ-beta quantum-vs-classical descent tradeoff curve."
    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", f"part3-subroutine-n{n_ring}-k{k_star}"),
        "problem_family": "part3_subroutine",
        "label": spec.get("label") or f"Part 3 SquareRoot Subroutine Benchmark (n = {n_ring}, CM Rank k = {k_star} / Real Rank delta = {2 * k_star})",
        "input_model": spec.get("input_model") or f"Isolated Part 3 Section 22 SquareRoot + Part 5 collimation subroutine on free rank-{k_star} R-module over Z[x]/(x^{n_ring} + 1)",
        "parameters": params,
        "applicability_status": "applicable",
        "applicability_scope": "Anthropic (Nov 2026) Part 3 Section 22 SquareRoot + Section 23 RankTwo_N + Part 5 Section 37 isolated subroutine",
        "applicability_reason": "Every free module X over R = Z[x]/(x^n + 1) restricts to a rank-(2 k_*) module over totally real O_{n/2}, admitting unconditional Part 3 + Part 5 norming.",
        "dominant_subroutine": "Part 3 Section 22 SquareRoot Weyl tensor-network bootstrap feeding Part 5 Section 37 2-bit collimation",
        "estimates": {
            "complete_proved": proved_rows,
            "withheld_pending_transfer": withheld_rows,
            "complete_heuristic": heur_rows,
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_ambient_z_rank_cl21",
                    "label": f"Ambient Z-rank-{z_dim} SVP quantum sieve reference ([CL21] 0.257 * k_* n)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": bkz_ref,
                    "blocksize_beta": z_dim,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at ambient Z-rank {z_dim}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": sp_sub,
                    "notes": "Ambient Z-rank reference for the isolated rank-(k_* n) module.",
                }
            ],
        },
        "comparison_summary": (
            f"At (n = {n_ring}, k_* = {k_star}), the isolated real-subfield O_{{{n_ring // 2}}} "
            f"{real_summary_lbl} (<={_fmt_sci_ub(prv_real_g_ex, 2)} log2 gates; {cm_summary_lbl} <={_fmt_sci_ub(cm_g_ex, 2)}) "
            f"and buildable heuristic estimates ({_heur_summary_clause(heur_rows)}) lie orders of "
            f"magnitude above ambient Z-rank [CL21] sieving ({bkz_ref})."
        ),
        "notes": [
            cm_note_line,
            second_note_line,
        ],
    })


def _eval_module_lwe(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    pid = str(spec.get("preset_id", "custom")).lower()
    scheme = str(params.get("scheme", pid)).lower()

    if _is_general_number_field_query(params):
        _validate_general_nf_params(params)
        return _validate_and_finalize_record(number_field_towers_iv.evaluate_general_number_field_query(spec))

    ring_family = str(params.get("ring_family", "power_of_two_cyclotomic")).lower()
    if ring_family not in ("power_of_two_cyclotomic", "cyclotomic_2n"):
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Anthropic (Nov 2026) Part 2 Section 12 & Part 3 Section 22 (cyclotomic/subfield-tower Module-LWE)",
            reason=f"Module-LWE over ring_family={ring_family!r} lies outside the verified cyclotomic/abelian/radical/NTRU-Prime families.",
        )

    bkz_beta_opt, show_sweep = _extract_bkz_sweep_options(params)

    # 1. Standardized NIST FIPS 203 ML-KEM-512 / 768 / 1024 (dynamic J_asym & J_hoeffding):
    for kem_key, (k_lwe, eta_cbd, j1_frac) in _FIPS203_MLKEM_SPECS.items():
        if scheme == kem_key or pid == kem_key:
            expected_kem_ints = {
                "n": 256,
                "k_lwe": k_lwe,
                "m_samples": k_lwe,
                "q": 3329,
                "eta_cbd": eta_cbd,
                "kannan_rank_R": 2 * k_lwe + 1,
            }
            for chk_k, exp_v in expected_kem_ints.items():
                if chk_k in params and params[chk_k] is not None:
                    got_v = _parse_strict_int(params, chk_k)
                    if got_v != exp_v:
                        raise _ParamValidationError(
                            f"Named scheme {kem_key!r} fixes {chk_k}={exp_v}, got conflicting override {chk_k}={got_v}; "
                            "omit 'scheme' to evaluate custom Module-LWE parameters."
                        )
            exp_sig_kem = math.sqrt(0.5 * float(eta_cbd))
            for flt_k, exp_fv in (("log2_q", math.log2(3329.0)), ("sigma_s", exp_sig_kem), ("sigma_e", exp_sig_kem)):
                if flt_k in params and params[flt_k] is not None:
                    got_fv = _parse_strict_float(params, flt_k)
                    if abs(got_fv - exp_fv) > 1e-4:
                        raise _ParamValidationError(
                            f"Named scheme {kem_key!r} fixes {flt_k}~={exp_fv:.6f}, got conflicting override {flt_k}={got_fv}; "
                            "omit 'scheme' to evaluate custom Module-LWE parameters."
                        )
            j_info = _certify_mlkem_list_sizes_iv(k_lwe, eta_cbd)
            k_star_j1 = 2 * k_lwe + 1
            j_asym = j_info["j_asym"]
            k_star_asym = j_info["k_star_asym"]
            j_hoeff = j_info["j_hoeff"]
            k_star_hoeff = j_info["k_star_hoeff"]

            t0_cert = certify_radial_banaszczyk_t0_iv(256)
            tiers = _evaluate_part3_tiers_checked(
                256, k_star_asym, J_planted=j_asym, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
            )
            hoeff_real = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                256, 2 * k_star_hoeff, J_planted=j_hoeff
            )
            base_cm = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                256, k_star_asym, dyadic_richardson=False, multiscale_adaptive=False, J_planted=j_asym
            )
            prv_cm_ex = _get_exact_ub(tiers["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
            prv_base_ex = _get_exact_ub(base_cm, "log2_e2e_gates_ub")
            prv_on_ex = _get_exact_ub(tiers["real_subroutine_proved_detail"], "log2_e2e_gates_ub")
            prv_hoeff_ex = _get_exact_ub(hoeff_real, "log2_e2e_gates_ub")
            prv_hoeff_cp_ex = _get_exact_ub(hoeff_real, "log2_e2e_copies_ub")

            j1_note_str = ""
            if k_star_asym > k_star_j1:
                j1_real = part3_bootstrap_iv.solve_and_certify_real_on_iv(256, 2 * k_star_j1, J_planted=1)
                j1_on_ex = _get_exact_ub(j1_real, "log2_e2e_gates_ub")
                j1_note_str = f"; planted J_planted = 1 (k_* = {k_star_j1}, delta = {2 * k_star_j1} on >= {j1_frac} of random keys) gives <= {_fmt_sci_ub(j1_on_ex, 2)}"

            sig_cbd = math.sqrt(0.5 * float(eta_cbd))
            bkz_beta = _estimate_primal_usvp_bkz_beta(256, k_lwe, math.log2(3329.0), sig_cbd, sig_cbd, m_max_samples=256 * k_lwe)
            bkz_cl21 = _fmt_est_float(0.257 * float(bkz_beta), 1)
            bkz_tour = _fmt_est_float(bkz_cl21 + 7.0 + math.log2(16.0 * float(256 * k_lwe)), 1)
            bkz_bdgl = _fmt_est_float(0.292 * float(bkz_beta), 1)
            sp_kem = f"n = 2^r (cyclotomic ring degree, with module rank k_lwe = {k_lwe} fixed and admissible q = poly(n))"

            withheld_kem = _attach_consumer_scope_to_withheld(
                tiers["withheld_pending_transfer"],
                extra_real_note=(
                    f"Evaluated at asymptotic Small-ratio list bound J = {j_asym} (k_* = max(2*k_lwe + 1, 2*J - 1) = {k_star_asym}, "
                    f"real rank delta = {2 * k_star_asym}) over O_128; Theorem C(a) non-vacuous Hoeffding failure bound <= 1/2 "
                    f"requires J >= {j_hoeff} (k_* = {k_star_hoeff}, delta = {2 * k_star_hoeff}, <= {_fmt_sci_ub(prv_hoeff_ex, 2)} log2 gates, "
                    f"included below{j1_note_str}; i.i.d. J_planted = 1 holds on >= {j1_frac} of random keys; "
                    f"unoptimized CM reference <= {_fmt_sci_ub(prv_base_ex, 2)})."
                ),
            )
            withheld_kem.append({
                "algorithm_id": f"real_subfield_subroutine_hoeffding_J{j_hoeff}_delta{2 * k_star_hoeff}_gates",
                "label": (
                    f"Real-subfield O_128 Schur bootstrap at Theorem C(a) non-vacuous Hoeffding list bound "
                    f"J = {j_hoeff} (k_* = {k_star_hoeff}, delta = {2 * k_star_hoeff}) + uniform-D adaptive KKT + Part-5 collimation"
                ),
                "value": prv_hoeff_ex,
                "copies_log2": prv_hoeff_cp_ex,
                "unit": "log2_elementary_quantum_gates",
                "direction": "<=",
                "evidence_tag": "[Proved]",
                "evidence_status": part3_bootstrap_iv.REAL_SUBROUTINE_EVIDENCE_STATUS,
                "inner_subroutine_cost": "Included in value: recursive Section-23 RankTwo_N dyadic tower + Part-5 verified A_0/A_1 DGS",
                "scaling_in_n": "quasi_polynomial",
                "scaling_parameter": sp_kem,
                "scope_note": (
                    f"{part3_bootstrap_iv.REAL_SUBROUTINE_EVIDENCE_STATUS} at Theorem C(a)'s non-vacuous Hoeffding "
                    f"tail parameter J = {j_hoeff} (eta > 0 satisfying 12*(3/2)^k*ln(2q)*exp(-eta*n/5) + exp(-eta^2*k*n/B_0^4) <= 1/2, "
                    f"giving k_* = max(2*k_lwe + 1, 2*J - 1) = {k_star_hoeff}); withheld from complete_proved pending Part-2 -> Part-3 consumer transfer."
                ),
                "transfer_obligations": list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS),
            })

            heur_rows = _build_part3_heuristic_rows(tiers)

            out_params: Dict[str, Any] = {
                "scheme": kem_key,
                "n": 256,
                "k_lwe": k_lwe,
                "m_samples": k_lwe,
                "q": 3329,
                "eta_cbd": eta_cbd,
                "kannan_rank_R": k_star_j1,
                "theorem_ca_asym_J": j_asym,
                "theorem_ca_asym_k_star": k_star_asym,
                "theorem_ca_hoeffding_J": j_hoeff,
                "theorem_ca_hoeffding_k_star": k_star_hoeff,
                "radial_t0_256_ub": _fmt_upper_float(_get_exact_ub(t0_cert, "t0_ub"), 4),
            }
            if bkz_beta_opt is not None:
                out_params["beta"] = bkz_beta_opt
            if show_sweep:
                out_params["bkz_beta_sweep"] = tiers["bkz_beta_sweep"]
                out_params["real_bkz_beta_sweep"] = tiers.get("real_bkz_beta_sweep", [])

            t0_disp = _fmt_upper_dec_str(_get_exact_ub(t0_cert, "t0_ub"), 4)
            return _validate_and_finalize_record({
                "preset_id": spec.get("preset_id", kem_key),
                "problem_family": "module_lwe",
                "label": spec.get("label") or f"{kem_key.upper()} Key Recovery (FIPS 203, n = 256, k_LWE = {k_lwe}, q = 3329)",
                "input_model": spec.get("input_model") or (
                    f"Module-LWE public key (A, u = A s + e mod q) over R = Z[x]/(x^256 + 1), q = 3329, CBD_{eta_cbd}"
                ),
                "parameters": out_params,
                "applicability_status": "applicable",
                "applicability_scope": (
                    "Anthropic (Nov 2026) Part 2 Theorem 9.1 & Section 12 Theorem C Module-LWE reduction + Part 3 Section 22 "
                    f"SquareRoot bootstrap (admissible at q = 3329 via radial Banaszczyk t_0(256) <= {t0_disp} => q_min ~= 3034 < 3329)"
                ),
                "applicability_reason": (
                    "Replacing the generic Fact 12.3 constant (t_0 = 75.45) with radial Banaszczyk on rank-1 ideals "
                    "dividing qR lowers the modulus floor below q = 3329 across all three FIPS 203 security levels."
                ),
                "dominant_subroutine": "Part 3 Section 22 SquareRoot Weyl tensor-network bootstrap feeding Part 5 Section 37 2-bit collimation",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": withheld_kem,
                    "complete_heuristic": heur_rows,
                    "bkz_baselines": [
                        {
                            "baseline_id": "bkz_primal_usvp_cl21",
                            "label": f"Primal-uSVP BKZ-{bkz_beta} ([CL21] quantum sieve 0.257 * beta)",
                            "evidence": "[Heuristic]",
                            "direction": "estimate",
                            "unit": "bkz_core_svp_proxy_log2",
                            "value": bkz_cl21,
                            "blocksize_beta": bkz_beta,
                            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {bkz_beta}",
                            "scaling_in_n": "exponential",
                            "scaling_parameter": sp_kem,
                            "notes": f"Tour-inclusive quantum estimate ~{bkz_tour}; classical [BDGL16] 0.292 * beta proxy is {bkz_bdgl}.",
                        }
                    ],
                },
                "comparison_summary": (
                    f"On {kem_key.upper()}, both the upstream Part-3/Part-5 subroutine bounds "
                    f"withheld pending Part-2 transfer (<={_fmt_sci_ub(prv_on_ex, 2)} real O_128 at J = {j_asym}, "
                    f"<={_fmt_sci_ub(prv_hoeff_ex, 2)} real O_128 at Hoeffding J = {j_hoeff}; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) "
                    f"and the complete buildable heuristic estimates ({_heur_summary_clause(heur_rows)}) lie "
                    f"many orders of magnitude above the heuristic [CL21] BKZ-{bkz_beta} proxy ({bkz_cl21} bare / ~{bkz_tour} tour)."
                ),
                "notes": [
                    "End-to-end complete_proved is empty pending the four Part-2 -> Part-3 consumer transfer obligations listed under estimates.withheld_pending_transfer (and off-diagonal CM Hermitian lift closure outside the proved scope of Module 03 on standalone CM bi-shape reference rows).",
                    f"Specific algebraic pitfalls and structural obstructions are documented in {MONOTONE_LOWER_BOUNDS_POINTER}.",
                    f"Potential algorithmic improvements and non-Wishart polynomial-degree Sym^m form-construction directions are documented in {OPEN_PROBLEMS_POINTER}.",
                ],
            })

    # 2. Standardized NIST FIPS 204 ML-DSA-44 / 65 / 87 (`uncompressed t supplied` & `rounded t_1`):
    for dsa_base, (k_rows, l_cols, eta_inf, _g1, _g2, m_sub_wc, m_sub_h) in _FIPS204_MLDSA_SPECS.items():
        if scheme in (dsa_base, f"{dsa_base}-uncompressed", f"{dsa_base}-rounded-t1") or pid in (
            dsa_base,
            f"{dsa_base}-uncompressed",
            f"{dsa_base}-rounded-t1",
        ):
            k_wc = l_cols + m_sub_wc + 1
            k_heur = l_cols + m_sub_h + 1
            raw_enc = params.get("public_key_encoding")
            enc_norm = str(raw_enc).strip().lower() if raw_enc is not None else "uncompressed_t"
            if pid == f"{dsa_base}-rounded-t1" or scheme == f"{dsa_base}-rounded-t1":
                if raw_enc is not None and enc_norm not in ("rounded_t1", "fips204_pkencode", "power2round", "compressed_t1"):
                    raise _ParamValidationError(
                        f"Scheme/preset {dsa_base}-rounded-t1 conflicts with public_key_encoding={raw_enc!r}."
                    )
                enc_norm = "rounded_t1"
            elif (pid == f"{dsa_base}-uncompressed" or scheme == f"{dsa_base}-uncompressed") and raw_enc is not None:
                if enc_norm not in ("uncompressed_t", "uncompressed", "full_t"):
                    raise _ParamValidationError(
                        f"Scheme/preset {dsa_base}-uncompressed conflicts with public_key_encoding={raw_enc!r}."
                    )
            is_rounded_enc = enc_norm in ("rounded_t1", "fips204_pkencode", "power2round", "compressed_t1")
            expected_dropped_d = 13 if is_rounded_enc else 0
            expected_dsa_ints = {
                "n": 256,
                "k_rows": k_rows,
                "l_cols": l_cols,
                "k_lwe": l_cols,
                "m_samples": k_rows,
                "q": 8380417,
                "eta_inf": eta_inf,
                "active_rank_R": k_wc,
                "dropped_bits_d": expected_dropped_d,
                "power2round_dropped_bits_d": expected_dropped_d,
            }
            for chk_k, exp_v in expected_dsa_ints.items():
                if chk_k in params and params[chk_k] is not None:
                    got_v = _parse_strict_int(params, chk_k)
                    if got_v != exp_v:
                        raise _ParamValidationError(
                            f"Named scheme {dsa_base!r} ({'rounded_t1' if is_rounded_enc else 'uncompressed_t'}) fixes {chk_k}={exp_v}, got conflicting override {chk_k}={got_v}; "
                            "omit 'scheme' to evaluate custom Module-LWE parameters."
                        )
            if "log2_q" in params and params["log2_q"] is not None:
                got_lq = _parse_strict_float(params, "log2_q")
                if abs(got_lq - math.log2(8380417.0)) > 1e-4:
                    raise _ParamValidationError(
                        f"Named scheme {dsa_base!r} fixes q=8380417 (log2_q~={math.log2(8380417.0):.6f}), got log2_q={got_lq}."
                    )
            tiers_wc = _evaluate_part3_tiers_checked(
                256, k_wc, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
            )
            tiers_h = (
                tiers_wc
                if k_heur == k_wc
                else _evaluate_part3_tiers_checked(
                    256, k_heur, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
                )
            )
            base_dsa = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                256, k_wc, dyadic_richardson=False, multiscale_adaptive=False
            )
            prv_cm_ex = _get_exact_ub(tiers_wc["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
            prv_cm_cp_ex = _get_exact_ub(tiers_wc["conditional_cm_bishape_detail"], "log2_e2e_copies_ub")
            prv_on_ex = _get_exact_ub(tiers_wc["real_subroutine_proved_detail"], "log2_e2e_gates_ub")
            prv_on_cp_ex = _get_exact_ub(tiers_wc["real_subroutine_proved_detail"], "log2_e2e_copies_ub")
            prv_base_ex = _get_exact_ub(base_dsa, "log2_e2e_gates_ub")

            sig_unif = math.sqrt(float((2 * eta_inf + 1) ** 2 - 1) / 12.0)
            bkz_beta = _estimate_primal_usvp_bkz_beta(256, l_cols, math.log2(8380417.0), sig_unif, sig_unif, m_max_samples=256 * k_rows)
            bkz_cl21 = _fmt_est_float(0.257 * float(bkz_beta), 1)
            bkz_bdgl = _fmt_est_float(0.292 * float(bkz_beta), 1)

            sig_rnd = (2.0 ** 13) / math.sqrt(12.0)
            rnd_beta = _estimate_primal_usvp_bkz_beta(256, l_cols, math.log2(8380417.0), sig_unif, sig_rnd, m_max_samples=256 * k_rows)
            rnd_cl21 = _fmt_est_float(0.257 * float(rnd_beta), 1)
            rnd_j2_real = part3_bootstrap_iv.solve_and_certify_real_on_iv(256, 2 * (l_cols + k_rows + 1), J_planted=2)
            rnd_j2_cm = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(256, l_cols + k_rows + 1, J_planted=2)
            rnd_j2_real_ex = _get_exact_ub(rnd_j2_real, "log2_e2e_gates_ub")
            rnd_j2_cm_ex = _get_exact_ub(rnd_j2_cm, "log2_e2e_gates_ub")

            if enc_norm in ("rounded_t1", "fips204_pkencode", "power2round", "compressed_t1"):
                sp_rnd = f"n = 2^r (cyclotomic ring degree, with (k, l) = ({k_rows}, {l_cols}) and dropped bits d = 13 fixed)"
                withheld_rnd = [
                    {
                        "tier_id": "subroutine_rounded_t1_outer_t0_real_on",
                        "label": f"Outer t_0-enumeration + real-subfield O_128 SquareRoot subroutine (delta = {2 * k_wc}, FIPS 204 rounded t_1)",
                        "evidence": "[Proved]",
                        "evidence_status": part3_bootstrap_iv.REAL_SUBROUTINE_EVIDENCE_STATUS,
                        "direction": "<=",
                        "unit": "log2_elementary_quantum_gates",
                        "value": prv_on_ex,
                        "copies_log2": prv_on_cp_ex,
                        "inner_subroutine_cost": "outer search over dropped d = 13 low bits t_0, 2^{O(n d)} branches (exponential in n, subdominant at n = 256)",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": sp_rnd,
                        "scope_note": f"{part3_bootstrap_iv.REAL_SUBROUTINE_EVIDENCE_STATUS}; direct J >= 2 real O_128 subroutine on full rank delta = {2 * (l_cols + k_rows + 1)} is <= {_fmt_sci_ub(rnd_j2_real_ex, 2)}.",
                        "transfer_obligations": list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS),
                    },
                    {
                        "tier_id": "conditional_rounded_t1_outer_t0_cm_bishape",
                        "label": f"Outer t_0-enumeration + conditional CM bi-shape reference (k_* = {k_wc}, FIPS 204 rounded t_1)",
                        "evidence": part3_bootstrap_iv.CM_CONDITIONAL_EVIDENCE_STATUS,
                        "direction": "<=",
                        "unit": "log2_elementary_quantum_gates",
                        "value": prv_cm_ex,
                        "copies_log2": prv_cm_cp_ex,
                        "inner_subroutine_cost": "outer search over dropped d = 13 low bits t_0, 2^{O(n d)} branches (exponential in n, subdominant at n = 256)",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": sp_rnd,
                        "scope_note": f"{part3_bootstrap_iv.CM_OFF_DIAGONAL_LIFT_SCOPE_NOTE} Direct J >= 2 conditional CM reference is <= {_fmt_sci_ub(rnd_j2_cm_ex, 2)}.",
                        "transfer_obligations": list(part3_bootstrap_iv.PART2_TO_PART3_TRANSFER_OBLIGATIONS),
                    },
                ]
                return _validate_and_finalize_record({
                    "preset_id": f"{dsa_base}-rounded-t1",
                    "problem_family": "module_lwe",
                    "label": (
                        f"{dsa_base.upper()} Key Recovery (FIPS 204 Power2Round rounded t_1 supplied, n = 256, "
                        f"(k, l) = ({k_rows}, {l_cols}), q = 8380417)"
                    ),
                    "input_model": (
                        f"FIPS 204 Algorithm 22 pkEncode public key (rho, t_1) dropping d = 13 low bits t_0 of "
                        f"t = A s_1 + s_2 mod q over R = Z[x]/(x^256 + 1), q = 8380417, ||s_1||_inf, ||s_2||_inf <= {eta_inf}"
                    ),
                    "parameters": {
                        "scheme": dsa_base,
                        "n": 256,
                        "k_rows": k_rows,
                        "l_cols": l_cols,
                        "q": 8380417,
                        "eta_inf": eta_inf,
                        "public_key_encoding": "rounded_t1",
                        "dropped_bits_d": 13,
                    },
                    "applicability_status": "applicable",
                    "applicability_scope": (
                        "Outer t_0-enumeration + Part 2 Section 12 unique decoding (J_wc = 1), or direct Part 2/3 "
                        "J >= 2 list module decoding on FIPS 204 Power2Round rounded t_1"
                    ),
                    "applicability_reason": (
                        "While direct J = 1 decoding on rounded t_1 is slope-inverted by ||t_0||_2 >> sqrt(q), "
                        "outer enumeration of dropped low bits or J >= 2 list decoding remains applicable (whereas "
                        "Dilithium's standard security reduction supplies uncompressed t; see preset "
                        f"'{dsa_base}-uncompressed')."
                    ),
                    "dominant_subroutine": "Outer t_0 search + Part 3 SquareRoot bootstrap (or J >= 2 list decoding)",
                    "estimates": {
                        "complete_proved": [],
                        "withheld_pending_transfer": withheld_rnd,
                        "complete_heuristic": [],
                        "bkz_baselines": [
                            {
                                "baseline_id": "bkz_rounded_t1_bg14_cl21",
                                "label": f"Rounded-LWE [BG14] primal-uSVP BKZ-{rnd_beta} ([CL21] quantum sieve proxy)",
                                "evidence": "[Heuristic]",
                                "direction": "estimate",
                                "unit": "bkz_core_svp_proxy_log2",
                                "value": rnd_cl21,
                                "blocksize_beta": rnd_beta,
                                "inner_subroutine_cost": f"quantum [CL21] lattice sieve on [BG14] rounded-LWE embedding (beta = {rnd_beta})",
                                "scaling_in_n": "exponential",
                                "scaling_parameter": f"n = 2^r (cyclotomic ring degree, with (k, l) = ({k_rows}, {l_cols}) fixed and admissible q = poly(n))",
                                "notes": f"Contrast with uncompressed-t [CL21] BKZ-{bkz_beta} proxy ({bkz_cl21}).",
                            }
                        ],
                    },
                    "comparison_summary": (
                        f"On {dsa_base.upper()} with FIPS 204 Power2Round rounded t_1, "
                        f"subroutine bounds withheld pending Part-2 transfer (<={_fmt_sci_ub(prv_on_ex, 2)} real O_128; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) "
                        f"lie many orders of magnitude above the rounded-t_1 [CL21] BKZ-{rnd_beta} proxy ({rnd_cl21})."
                    ),
                    "notes": [
                        f"Headline ML-DSA security reductions supply uncompressed t = A s_1 + s_2 mod q; query '{dsa_base}-uncompressed' for the standard reduction model.",
                    ],
                })

            if enc_norm not in ("uncompressed_t", "uncompressed", "full_t"):
                return _make_inapplicable_or_unknown(
                    spec,
                    status="unknown",
                    scope="ML-DSA Module-LWE public-key input model",
                    reason=(
                        f"Unrecognized public_key_encoding={raw_enc!r} for {dsa_base.upper()}; supported values are "
                        "'uncompressed_t' (headline security-reduction input) and 'rounded_t1' (FIPS 204 pkEncode)."
                    ),
                )

            sp_dsa = f"n = 2^r (cyclotomic ring degree, with module dimensions (k, l) = ({k_rows}, {l_cols}) fixed and admissible q = poly(n))"
            withheld_dsa = _attach_consumer_scope_to_withheld(
                tiers_wc["withheld_pending_transfer"],
                extra_real_note=f"Uncompressed t supplied (k_* = {k_wc}, real rank delta = {2 * k_wc}; unoptimized uniform-cutoff CM reference <= {_fmt_sci_ub(prv_base_ex, 2)}).",
            )
            heur_dsa = _build_part3_heuristic_rows(tiers_h)
            dsa_params: Dict[str, Any] = {
                "scheme": dsa_base,
                "n": 256,
                "k_rows": k_rows,
                "l_cols": l_cols,
                "q": 8380417,
                "eta_inf": eta_inf,
                "public_key_encoding": "uncompressed_t",
                "active_rank_R_wc": k_wc,
                "active_rank_R_heur": k_heur,
            }
            if bkz_beta_opt is not None:
                dsa_params["beta"] = bkz_beta_opt
            if show_sweep:
                dsa_params["bkz_beta_sweep"] = tiers_h["bkz_beta_sweep"]
                dsa_params["real_bkz_beta_sweep"] = tiers_h.get("real_bkz_beta_sweep", [])

            return _validate_and_finalize_record({
                "preset_id": spec.get("preset_id", f"{dsa_base}-uncompressed"),
                "problem_family": "module_lwe",
                "label": (
                    f"{dsa_base.upper()} Key Recovery (uncompressed t supplied, n = 256, "
                    f"(k, l) = ({k_rows}, {l_cols}), q = 8380417)"
                ),
                "input_model": (
                    f"Dilithium-reduction Module-LWE key-recovery input (A, t) with uncompressed t supplied "
                    f"(full t = A s_1 + s_2 mod q over R = Z[x]/(x^256 + 1), q = 8380417, ||s_1||_inf, ||s_2||_inf <= {eta_inf}; "
                    f"see notes for FIPS 204 Algorithm 22 Power2Round rounded t_1)"
                ),
                "parameters": dsa_params,
                "applicability_status": "applicable",
                "applicability_scope": (
                    "Anthropic (Nov 2026) Part 2 Section 12 Module-LWE unique decoding (J_wc = 1) + Part 3 "
                    "SquareRoot bootstrap (with uncompressed t supplied)"
                ),
                "applicability_reason": (
                    "At q = 8380417 with uncompressed t = A s_1 + s_2 mod q supplied, submatrix row selection "
                    f"achieves seed-free unique decoding on a free h = 0 module of rank k_* = {k_wc} (on keys with an invertible minor)."
                ),
                "dominant_subroutine": "Part 3 Section 22 SquareRoot bootstrap + Part 5 Section 37 2-bit collimation",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": withheld_dsa,
                    "complete_heuristic": heur_dsa,
                    "bkz_baselines": [
                        {
                            "baseline_id": "bkz_uncompressed_mlwe_cl21",
                            "label": f"Primal-uSVP BKZ-{bkz_beta} on uncompressed t ([CL21] 0.257 * beta)",
                            "evidence": "[Heuristic]",
                            "direction": "estimate",
                            "unit": "bkz_core_svp_proxy_log2",
                            "value": bkz_cl21,
                            "blocksize_beta": bkz_beta,
                            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {bkz_beta}",
                            "scaling_in_n": "exponential",
                            "scaling_parameter": sp_dsa,
                            "notes": f"Classical [BDGL16] 0.292 * beta proxy is {bkz_bdgl}.",
                        }
                    ],
                },
                "comparison_summary": (
                    f"On {dsa_base.upper()} (uncompressed t supplied), both the upstream "
                    f"subroutine bounds withheld pending Part-2 transfer (<={_fmt_sci_ub(prv_on_ex, 2)} real O_128; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) "
                    f"and the complete buildable heuristic estimates ({_heur_summary_clause(heur_dsa)}) "
                    f"lie many orders of magnitude above the heuristic [CL21] BKZ-{bkz_beta} proxy ({bkz_cl21})."
                ),
                "notes": [
                    "Input-model rationale: Dilithium's standard security reduction reduces unforgeability to Module-LWE with uncompressed t = A s_1 + s_2 mod q supplied to the adversary (matching Section 13 Module-SIS forgery security).",
                    f"Secondary note on FIPS 204 Algorithm 22 pkEncode (Power2Round rounded t_1 dropping d = 13 low bits t_0): J = 1 is slope-inverted by ||t_0||_2 >> sqrt(q), whereas outer t_0-enumeration subroutine bounds give <= {_fmt_sci_ub(prv_on_ex, 2)} (real O_128) / <= {_fmt_sci_ub(prv_cm_ex, 2)} (conditional CM) and direct J >= 2 gives <= {_fmt_sci_ub(rnd_j2_real_ex, 2)} / <= {_fmt_sci_ub(rnd_j2_cm_ex, 2)} (vs. rounded [BG14] [CL21] BKZ-{rnd_beta} proxy {rnd_cl21}).",
                ],
            })

    # 3. Generic custom power-of-two cyclotomic Module-LWE admissibility & 60-digit `mpmath.iv` cost:
    n_ring = _parse_strict_int(params, "n", 256)
    if n_ring < 16 or (n_ring & (n_ring - 1)) != 0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 12 & Part 3 Section 22",
            reason=f"Power-of-two cyclotomic Module-LWE requires ring degree n = 2^r >= 16, got n = {n_ring}.",
        )
    k_lwe = _parse_strict_int(params, "k_lwe", 2)
    m_samp = _parse_strict_int(params, "m_samples", k_lwe)
    log2_q = _extract_log2_q_param(params, 12.0)
    sigma_s = _parse_strict_float(params, "sigma_s", 1.225)
    sigma_e = _parse_strict_float(params, "sigma_e", 1.225)
    if k_lwe < 1 or m_samp < 1 or sigma_s <= 0.0 or sigma_e <= 0.0 or log2_q <= 1.0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 12 Theorem C Module-LWE admissibility",
            reason=(
                f"Invalid Module-LWE parameters (k_lwe={k_lwe}, m_samples={m_samp}, log2_q={log2_q}, "
                f"sigma_s={sigma_s}, sigma_e={sigma_e}): Theorem C requires k_lwe >= 1, m_samples >= 1, log2_q > 1, and sigma_s, sigma_e > 0."
            ),
        )
    t0_info = certify_radial_banaszczyk_t0_iv(n_ring)

    # Per `Definition 12.8`, `sigma_s, sigma_e > 0` are upper bounds satisfying `sigma_s <= sigma_e` (`omega >= 1`),
    # so `sigma_e_eff = max(sigma_s, sigma_e)` and `omega = sigma_e_eff / sigma_s >= 1`:
    sigma_e_eff_f = max(sigma_s, sigma_e)
    k_tot = k_lwe + m_samp
    old_dps = iv.dps
    try:
        iv.dps = 60
        sig_s_iv = part3_bootstrap_iv._exact_scalar_to_iv(sigma_s, "sigma_s")
        sig_e_eff_iv = part3_bootstrap_iv._ivmax(sig_s_iv, part3_bootstrap_iv._exact_scalar_to_iv(sigma_e, "sigma_e"))
        omega_iv = sig_e_eff_iv / sig_s_iv
        l_limbs = max(1, int(math.ceil(log2_q / 55.0)))
        lq_iv = part3_bootstrap_iv._exact_scalar_to_iv(log2_q, "log2_q")
        lhs_lm_iv = (iv.mpf(k_lwe * m_samp) / iv.mpf(k_tot)) * (lq_iv - _iv_log2(omega_iv))
        rhs_lm_iv = iv.mpf(2 * l_limbs) + iv.mpf(k_tot) * iv.mpf(t0_info["log2_t0_ub_dec"])
        lm_m = _iv_lower_float(lhs_lm_iv - rhs_lm_iv)
        eff_noise_log2 = (
            (iv.mpf(k_lwe) / iv.mpf(k_tot)) * _iv_log2(sig_s_iv)
            + (iv.mpf(m_samp) / iv.mpf(k_tot)) * _iv_log2(sig_e_eff_iv)
            + _iv_log2(iv.mpf(4) * iv.sqrt(iv.mpf(2 * n_ring * k_tot)))
        )
        cap_log2 = lq_iv * iv.mpf(m_samp) / iv.mpf(k_tot)
        sr_m = _iv_lower_float(cap_log2 - eff_noise_log2)
    finally:
        iv.dps = old_dps

    t0_disp_c = _fmt_upper_dec_str(_get_exact_ub(t0_info, "t0_ub"), 4)
    if lm_m < 0.0 or sr_m < 0.0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 12 Theorem C Module-LWE admissibility",
            reason=(
                f"Custom Module-LWE instance fails Section 12 Theorem C / Definition 12.8 admissibility "
                f"(sigma_e_eff = max(sigma_s, sigma_e) = {sigma_e_eff_f}): (Large modulus) margin = {lm_m:.2f} bits, "
                f"(Small ratio) margin = {sr_m:.2f} bits at radial t_0({n_ring}) <= {t0_disp_c}."
            ),
        )

    k_star = k_lwe + m_samp + 1
    cust_c2_beta = part3_bootstrap_iv.default_cm_c2_beta_ub(
        n_ring, k_star, coord_bits=4 * int(math.ceil(float(log2_q))) + 32
    )
    tiers_cust = _evaluate_part3_tiers_checked(
        n_ring, k_star, beta_input=cust_c2_beta, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
    )
    prv_real_ex = _get_exact_ub(tiers_cust["real_subroutine_proved_detail"], "log2_e2e_gates_ub")
    prv_cm_ex = _get_exact_ub(tiers_cust["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
    sp_cust = f"n = 2^r (cyclotomic ring degree, with k_lwe = {k_lwe}, m_samples = {m_samp} fixed and admissible log2_q)"
    withheld_cust = _attach_consumer_scope_to_withheld(tiers_cust["withheld_pending_transfer"])
    heur_cust = _build_part3_heuristic_rows(tiers_cust)
    beta_bkz = _estimate_primal_usvp_bkz_beta(n_ring, k_lwe, log2_q, sigma_s, sigma_e, m_max_samples=n_ring * m_samp)
    cl21 = _fmt_est_float(0.257 * float(beta_bkz), 1)

    cust_params = dict(params)
    cust_params["n"] = n_ring
    cust_params["k_lwe"] = k_lwe
    cust_params["m_samples"] = m_samp
    cust_params["kannan_rank_k_star"] = k_star
    cust_params["log2_q"] = log2_q
    cust_params["sigma_s"] = sigma_s
    cust_params["sigma_e"] = sigma_e
    cust_params["sigma_e_eff_def12_8"] = sigma_e_eff_f
    if bkz_beta_opt is not None:
        cust_params["beta"] = bkz_beta_opt
    if show_sweep:
        cust_params["bkz_beta_sweep"] = tiers_cust["bkz_beta_sweep"]
        cust_params["real_bkz_beta_sweep"] = tiers_cust.get("real_bkz_beta_sweep", [])

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "module_lwe",
        "label": spec.get("label") or f"Custom Cyclotomic Module-LWE (n = {n_ring}, k = {k_lwe}, log2 q = {log2_q})",
        "input_model": spec.get("input_model") or f"Module-LWE over Z[x]/(x^{n_ring} + 1), k = {k_lwe}, m = {m_samp}, log2 q = {log2_q}",
        "parameters": cust_params,
        "applicability_status": "applicable",
        "applicability_scope": "Anthropic (Nov 2026) Part 2 Section 12 Theorem C + Part 3 SquareRoot bootstrap",
        "applicability_reason": f"Passes Section 12 Theorem C (Large modulus) (+{lm_m:.2f}b) and (Small ratio) (+{sr_m:.2f}b) at t_0({n_ring}) <= {t0_disp_c}.",
        "dominant_subroutine": "Part 3 Section 22 SquareRoot bootstrap + Part 5 Section 37 2-bit collimation",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": withheld_cust,
            "complete_heuristic": heur_cust,
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_primal_usvp_cl21",
                    "label": f"Primal-uSVP BKZ-{beta_bkz} ([CL21] 0.257 * beta)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21,
                    "blocksize_beta": beta_bkz,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {beta_bkz}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": sp_cust,
                    "notes": f"Classical [BDGL16] 0.292 * beta proxy is {_fmt_est_float(0.292 * float(beta_bkz), 1)}.",
                }
            ],
        },
        "comparison_summary": (
            f"Both the upstream subroutine bounds withheld pending Part-2 transfer "
            f"(<={_fmt_sci_ub(prv_real_ex, 2)} real O_{{{n_ring // 2}}}; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) and the complete heuristic "
            f"estimates ({_heur_summary_clause(heur_cust)}) lie above [CL21] BKZ-{beta_bkz} ({cl21})."
        ),
        "notes": [
            f"For potential non-Wishart Sym^m form-construction directions, see {OPEN_PROBLEMS_POINTER}.",
        ],
    })


def _eval_module_sis(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    for chk_k in ("n", "k_rows", "l_cols", "q", "gamma1", "gamma2"):
        if chk_k in params and params[chk_k] is not None:
            _parse_strict_int(params, chk_k)
    pid = str(spec.get("preset_id", "custom")).lower()
    scheme = str(params.get("scheme", pid)).lower()
    bkz_beta_opt, show_sweep = _extract_bkz_sweep_options(params)

    for base_id, (k_rows, l_cols, _eta, g1, g2, _m_sub_wc, _m_sub_h) in _FIPS204_MLDSA_SPECS.items():
        if base_id in scheme or base_id in pid:
            k_sis = k_rows + l_cols + 1
            tiers_sis = _evaluate_part3_tiers_checked(
                256, k_sis, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
            )
            prv_real_ex = _get_exact_ub(tiers_sis["real_subroutine_proved_detail"], "log2_e2e_gates_ub")
            prv_cm_ex = _get_exact_ub(tiers_sis["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
            sp_msis = f"n = 2^r (cyclotomic ring degree, with Module-SIS dimensions (k, l) = ({k_rows}, {l_cols}) fixed and admissible q = poly(n))"
            m04_note = (
                ""
                if k_sis <= 12
                else f"; also conditional on extending Module 04's proved k <= 12 caller/return envelope to k_SIS = {k_sis}"
            )
            withheld_msis = _attach_consumer_scope_to_withheld(
                tiers_sis["withheld_pending_transfer"],
                extra_real_note=(
                    f"Homogeneous Module-SIS kernel subroutine A z_1 + z_2 = 0 mod q at k_SIS = {k_sis}; "
                    f"withheld pending inhomogeneous hash-coupled Fiat-Shamir SelfTargetMSIS transfer{m04_note}."
                ),
            )
            heur_msis = _build_part3_heuristic_rows(tiers_sis)

            beta_suf = _estimate_msis_dkl18_bkz_beta(256, k_rows, l_cols, 8380417, 2 * g2)
            beta_uf = _estimate_msis_dkl18_bkz_beta(256, k_rows, l_cols, 8380417, 2 * g1)
            beta_min = min(beta_suf, beta_uf)
            cl21_min = _fmt_est_float(0.257 * float(beta_min), 1)
            cl21_max = _fmt_est_float(0.257 * float(max(beta_suf, beta_uf)), 1)

            msis_params = dict(params)
            if bkz_beta_opt is not None:
                msis_params["beta"] = bkz_beta_opt
            if show_sweep:
                msis_params["bkz_beta_sweep"] = tiers_sis["bkz_beta_sweep"]
                msis_params["real_bkz_beta_sweep"] = tiers_sis.get("real_bkz_beta_sweep", [])

            return _validate_and_finalize_record({
                "preset_id": spec.get("preset_id", f"{base_id}-msis"),
                "problem_family": "module_sis",
                "label": spec.get("label") or f"{base_id.upper()} Section 13 Module-SIS Signature Forgery (FIPS 204)",
                "input_model": spec.get("input_model") or (
                    f"FIPS 204 {base_id.upper()} verification key (A, t_1) and Section 13 Module-SIS kernel / SelfTargetMSIS forgery target"
                ),
                "parameters": msis_params,
                "applicability_status": "applicable",
                "applicability_scope": (
                    "Anthropic (Nov 2026) Section 13 Theorem D(a) homogeneous Module-SIS kernel dual-sampling subroutine "
                    "(inhomogeneous Fiat-Shamir SelfTargetMSIS transfer unclosed)"
                ),
                "applicability_reason": (
                    f"Section 13 Theorem D(a) reduces homogeneous Module-SIS kernel sampling A z_1 + z_2 = 0 mod q at rank "
                    f"k_SIS = {k_sis} to Part 3 metric conditioning plus Part 5 dual Gaussian sampling, whereas transferring "
                    "homogeneous kernel samples to inhomogeneous hash-coupled Fiat-Shamir SelfTargetMSIS forgery is heuristic."
                ),
                "dominant_subroutine": "Part 3 Section 22 SquareRoot bootstrap + Part 5 dual Gaussian sampler",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": withheld_msis,
                    "complete_heuristic": heur_msis,
                    "bkz_baselines": [
                        {
                            "baseline_id": "bkz_dkl18_msis_cl21",
                            "label": f"[DKL+18] Module-SIS forgery BKZ-{beta_min} ([CL21] 0.257 * beta)",
                            "evidence": "[Heuristic]",
                            "direction": "estimate",
                            "unit": "bkz_core_svp_proxy_log2",
                            "value": cl21_min,
                            "blocksize_beta": beta_min,
                            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {beta_min}",
                            "scaling_in_n": "exponential",
                            "scaling_parameter": sp_msis,
                            "notes": f"Ranges from {cl21_min} to {cl21_max} across infinity-norm forgery targets (2*gamma_1, 2*gamma_2).",
                        }
                    ],
                },
                "comparison_summary": (
                    f"On {base_id.upper()} Module-SIS forgery, upstream subroutine bounds "
                    f"withheld pending transfer (<={_fmt_sci_ub(prv_real_ex, 2)} real O_128; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) and buildable "
                    f"heuristic ({_heur_summary_clause(heur_msis)}) bounds lie orders of magnitude "
                    f"above the [DKL+18]/[CL21] BKZ proxy ({cl21_min}..{cl21_max})."
                ),
                "notes": [
                    f"Direct Section 13 Sym^m norming without Part 3 requires solving the non-Wishart form-construction problem in {OPEN_PROBLEMS_POINTER}.",
                ],
            })

    return _make_inapplicable_or_unknown(
        spec,
        status="unknown",
        scope="Anthropic (Nov 2026) Section 13 Module-SIS",
        reason="Custom Module-SIS parameters require explicit kernel rank, infinity-norm bound, and ring degree.",
    )


def _eval_ring_lwe_fhe(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    if _is_general_number_field_query(params):
        _validate_general_nf_params(params)
        return _validate_and_finalize_record(number_field_towers_iv.evaluate_general_number_field_query(spec))

    default_n = _parse_strict_int(params, "n", 32768) if ("n" in params and "N" not in params) else 32768
    n_ring = _parse_strict_int(params, "N", default_n)
    if n_ring < 16 or (n_ring & (n_ring - 1)) != 0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 12 Ring-LWE & Bossuat et al. (IACR CiC 2025 Table 5.2)",
            reason=f"Power-of-two cyclotomic FHE Ring-LWE requires N = 2^r >= 16, got N = {n_ring}.",
        )

    log2_q_f = _extract_log2_q_param(params, 868.0)
    log2_q = int(math.floor(log2_q_f + 0.5)) if log2_q_f > 0.0 else int(math.floor(log2_q_f))
    dist_raw = str(params.get("secret_dist", "Ternary"))
    dist_low = dist_raw.strip().lower()
    if dist_low not in ("ternary", "gaussian"):
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Anthropic (Nov 2026) Part 2 Section 12 Ring-LWE secret distribution",
            reason=f"Unrecognized Ring-LWE secret_dist={dist_raw!r}; expected 'Ternary' or 'Gaussian'.",
        )
    is_tern = dist_low == "ternary"
    sigma_e = _parse_strict_float(params, "sigma_e", 3.19)
    sigma_s = math.sqrt(2.0 / 3.0) if is_tern else _parse_strict_float(params, "sigma_s", sigma_e)
    lam_target: Optional[int] = None
    if params.get("lambda_target") is not None:
        lam_target = _parse_strict_int(params, "lambda_target")
    if log2_q <= 1 or sigma_e <= 0.0 or sigma_s <= 0.0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 12 Theorem C Ring-LWE admissibility",
            reason=f"Invalid Ring-LWE parameters (log2_q={log2_q}, sigma_s={sigma_s}, sigma_e={sigma_e}): requires log2_q > 1 and sigma_s, sigma_e > 0.",
        )

    bkz_beta_opt, show_sweep = _extract_bkz_sweep_options(params)
    t0_info = certify_radial_banaszczyk_t0_iv(n_ring)
    l_limbs = max(1, (log2_q + 54) // 55)

    # Enforce `Definition 12.8` (`sigma_e_eff = max(sigma_s, sigma_e)`) using actual caller `sigma_e`
    # even when `secret_dist == 'Ternary'`:
    old_dps = iv.dps
    try:
        iv.dps = 60
        sig_e_raw_iv = part3_bootstrap_iv._exact_scalar_to_iv(sigma_e, "sigma_e")
        if is_tern:
            sig_s_iv = iv.sqrt(iv.mpf(2) / iv.mpf(3))
            four_sig_s_iv = iv.mpf(4) * sig_s_iv
            if bool(sig_e_raw_iv.b <= four_sig_s_iv.a):
                tilde_omega_iv = iv.mpf(4)
                tilde_sig_geom = iv.mpf(2) * sig_s_iv
            else:
                sig_e_eff_iv = part3_bootstrap_iv._ivmax(four_sig_s_iv, sig_e_raw_iv)
                tilde_omega_iv = sig_e_eff_iv / sig_s_iv
                tilde_sig_geom = iv.sqrt(sig_s_iv * sig_e_eff_iv)
        else:
            sig_s_iv = part3_bootstrap_iv._exact_scalar_to_iv(sigma_s, "sigma_s")
            sig_e_eff_iv = part3_bootstrap_iv._ivmax(sig_s_iv, sig_e_raw_iv)
            tilde_omega_iv = sig_e_eff_iv / sig_s_iv
            tilde_sig_geom = iv.sqrt(sig_s_iv * sig_e_eff_iv)

        half_lq_iv = iv.mpf("0.5") * part3_bootstrap_iv._exact_scalar_to_iv(log2_q, "log2_q")
        req_half_q_iv = iv.mpf("0.5") * _iv_log2(tilde_omega_iv) + iv.mpf(l_limbs) + iv.mpf(2) * iv.mpf(t0_info["log2_t0_ub_dec"])
        lm_m = _iv_lower_float(half_lq_iv - req_half_q_iv)
        req_sr_iv = _iv_log2(iv.mpf(4) * iv.sqrt(iv.mpf(2 * n_ring)) * tilde_sig_geom)
        sr_m = _iv_lower_float(half_lq_iv - req_sr_iv)
    finally:
        iv.dps = old_dps

    if lm_m < 0.0 or sr_m < 0.0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 12 Theorem C Ring-LWE unique-decoding admissibility",
            reason=(
                f"FHE Ring-LWE instance (N = {n_ring}, log2 q = {log2_q}, {dist_raw}, sigma_e = {sigma_e}) "
                f"fails J_wc = 1 admissibility: (Large modulus) margin = {lm_m:.2f}b, (Small ratio) margin = {sr_m:.2f}b."
            ),
        )

    fhe_c2_beta = part3_bootstrap_iv.default_cm_c2_beta_ub(
        n_ring, 3, coord_bits=4 * int(math.ceil(float(log2_q))) + 32
    )
    tiers = _evaluate_part3_tiers_checked(
        n_ring, 3, beta_input=fhe_c2_beta, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
    )
    base_cm = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
        n_ring, 3, dyadic_richardson=False, multiscale_adaptive=False, beta_input=fhe_c2_beta
    )
    prv_cm_ex = _get_exact_ub(tiers["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
    prv_cm_base_ex = _get_exact_ub(base_cm, "log2_e2e_gates_ub")
    prv_real_ex = _get_exact_ub(tiers["real_subroutine_proved_detail"], "log2_e2e_gates_ub")

    matched_cic: Optional[Tuple[int, int, float, float, float, int]] = None
    is_std_cic_noise = abs(sigma_e - 3.19) <= 1e-9 and (is_tern or abs(sigma_s - sigma_e) <= 1e-9)
    if is_std_cic_noise:
        if lam_target is not None and (int(lam_target), n_ring, dist_low) in _CIC2025_TABLE52_SETS:
            cand = _CIC2025_TABLE52_SETS[(int(lam_target), n_ring, dist_low)]
            if cand[0] == log2_q:
                matched_cic = cand
        if matched_cic is None:
            for (_lam_k, n_k, d_k), val_t in _CIC2025_TABLE52_SETS.items():
                if n_k == n_ring and d_k == dist_low and val_t[0] == log2_q:
                    matched_cic = val_t
                    lam_target = _lam_k
                    break

    if matched_cic is not None:
        _, bkz_beta, cl21_bare, cl21_tour, bdgl_bare, m_cert = matched_cic
    else:
        bkz_beta = _estimate_primal_usvp_bkz_beta(n_ring, 1, float(log2_q), sigma_s, sigma_e)
        cl21_bare = _fmt_est_float(0.257 * float(bkz_beta), 1)
        cl21_tour = _fmt_est_float(cl21_bare + 7.0 + math.log2(16.0 * float(n_ring)), 1)
        bdgl_bare = _fmt_est_float(0.292 * float(bkz_beta), 1)
        m_cert = _certify_fhe_weyl_degree_m_cert(n_ring, log2_q, is_tern, sigma_e=max(sigma_s, sigma_e))

    t0_disp_fhe = _fmt_upper_dec_str(_get_exact_ub(t0_info, "t0_ub"), 4)
    clean_params = dict(params)
    clean_params.update({
        "N": n_ring,
        "log2_q": log2_q,
        "secret_dist": "Ternary" if is_tern else "Gaussian",
        "sigma_e": sigma_e,
        "radial_t0_ub": _fmt_upper_float(_get_exact_ub(t0_info, "t0_ub"), 4),
        "certified_weyl_degree_m_cert": m_cert,
    })
    if lam_target is not None:
        clean_params["lambda_target"] = int(lam_target)
    if bkz_beta_opt is not None:
        clean_params["beta"] = bkz_beta_opt
    if show_sweep:
        clean_params["bkz_beta_sweep"] = tiers["bkz_beta_sweep"]
        clean_params["real_bkz_beta_sweep"] = tiers.get("real_bkz_beta_sweep", [])

    fhe_sp = "N = 2^r (cyclotomic ring degree, with module rank 1 / Kannan rank k_* = 3 fixed and admissible log2_q)"
    withheld_fhe = _attach_consumer_scope_to_withheld(
        tiers["withheld_pending_transfer"],
        extra_real_note=f"Scalar restriction to O_{{N/2}} doubles rank 3 -> 6 (unoptimized uniform-cutoff CM reference <= {_fmt_sci_ub(prv_cm_base_ex, 2)}).",
    )
    heur_fhe = _build_part3_heuristic_rows(tiers)

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "ring_lwe_fhe",
        "label": spec.get("label") or f"FHE Ring-LWE (N = {n_ring}, {'Ternary' if is_tern else 'Gaussian'}, log2 q = {log2_q})",
        "input_model": spec.get("input_model") or (
            f"Ring-LWE sample (a, u = a s + e mod q) over R = Z[x]/(x^{n_ring} + 1), log2 q = {log2_q}, sigma_e = {sigma_e}"
        ),
        "parameters": clean_params,
        "applicability_status": "applicable",
        "applicability_scope": (
            "Anthropic (Nov 2026) Part 2 Section 12 Ring-LWE unique decoding (J_wc = 1, k_* = 3) + Part 3 "
            f"SquareRoot bootstrap (t_0({n_ring}) <= {t0_disp_fhe})"
        ),
        "applicability_reason": (
            f"For every modulus q >= 2 (prime or RNS), Lambda_a and X_{{w, tilde_omega}} are free h = 0 R-modules "
            f"with place-independent determinant; radial Banaszczyk t_0({n_ring}) certifies J_wc = 1 across all 44 "
            "Bossuat et al. (IACR CiC 2025 Table 5.2) parameter sets."
        ),
        "dominant_subroutine": "Part 3 Section 22 SquareRoot bootstrap + Part 5 Section 37 2-bit collimation",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": withheld_fhe,
            "complete_heuristic": heur_fhe,
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_primal_usvp_cl21",
                    "label": f"Primal-uSVP BKZ-{bkz_beta} ([CL21] quantum sieve 0.257 * beta)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": cl21_bare,
                    "blocksize_beta": bkz_beta,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {bkz_beta}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": fhe_sp,
                    "notes": f"Tour-inclusive quantum proxy {cl21_tour}; classical [BDGL16] 0.292 * beta proxy is {bdgl_bare}.",
                }
            ],
        },
        "comparison_summary": (
            f"On (N = {n_ring}, log2 q = {log2_q}), all upstream subroutine bounds "
            f"withheld pending Part-2 transfer (<={_fmt_sci_ub(prv_real_ex, 2)} real O_{{N/2}}; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) "
            f"and complete buildable heuristic ({_heur_summary_clause(heur_fhe)}) "
            f"algorithms that include Part 3 metric construction lie orders of magnitude above [CL21] BKZ-{bkz_beta} "
            f"({cl21_bare} bare / {cl21_tour} tour)."
        ),
        "notes": [
            f"Full-width Proposition 12.7 certifies Weyl degree m_cert = {m_cert} (38/44 CiC 2025 Table 5.2 sets have m_cert = 1, 2/44 have m_cert = 2, and 4/44 have m_cert = 3), while bypassing Part 3's SquareRoot bootstrap at m_cert = {m_cert} requires a non-Wishart form-construction algorithm ({OPEN_PROBLEMS_POINTER}).",
            f"Specific algebraic pitfalls and structural obstructions are documented in {MONOTONE_LOWER_BOUNDS_POINTER}.",
        ],
    })


def _eval_falcon(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    if _is_general_number_field_query(params):
        _validate_general_nf_params(params)
        return _validate_and_finalize_record(number_field_towers_iv.evaluate_general_number_field_query(spec))

    n = _parse_strict_int(params, "n", 512)
    q = _parse_strict_int(params, "q", 12289)
    regime = str(params.get("key_regime", "standard_ntrugen")).strip().lower()
    if regime not in ("standard_ntrugen", "sub_minkowski_weak_key", "weak_key", "generic_key_p2_sparsification", "p2_sparsification"):
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Anthropic (Nov 2026) Part 2 Section 11 Falcon key regime",
            reason=f"Unrecognized Falcon key_regime={params.get('key_regime')!r}.",
        )
    is_weak_key_regime = regime in ("sub_minkowski_weak_key", "weak_key")
    norm_ratio = _parse_strict_float(params, "norm_over_sqrt_q", 0.95 if is_weak_key_regime else 1.17)
    if params.get("tail_fraction") is not None:
        _parse_strict_float(params, "tail_fraction")
    if q <= 2 or norm_ratio <= 0.0:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 11 rank-2 NTRU/Falcon module decoding",
            reason=f"Invalid Falcon parameters (q={q}, norm_over_sqrt_q={norm_ratio}): requires q > 2 and norm_over_sqrt_q > 0.",
        )
    bkz_beta_opt, show_sweep = _extract_bkz_sweep_options(params)
    params.update({"n": n, "q": q, "key_regime": regime, "norm_over_sqrt_q": norm_ratio})

    if n not in (512, 1024):
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Anthropic (Nov 2026) Part 2 Section 11 rank-2 NTRU/Falcon module decoding",
            reason=f"Falcon degree n = {n} is outside standardized power-of-two degrees {{512, 1024}}.",
        )

    is_512 = n == 512
    # Root-Hermite GSA fixed-point BKZ blocksize:
    sig_fg = norm_ratio * math.sqrt(float(q) / float(2 * n))
    bkz_beta = _estimate_primal_usvp_bkz_beta(n, 1, math.log2(float(q)), sig_fg, sig_fg, m_max_samples=n)
    bkz_kr_cl21 = _fmt_est_float(0.257 * float(bkz_beta), 1)
    bkz_kr_cls = _fmt_est_float(0.292 * float(bkz_beta), 1)
    forg_l2_bound = 1.1 * 1.55 * math.sqrt(2.0 * float(n) * float(q))
    forg_beta = _estimate_sis_l2_bkz_beta(2 * n, n, math.log2(float(q)), forg_l2_bound)
    bkz_forg_cl21 = _fmt_est_float(0.257 * float(forg_beta), 1)

    # Optional generic-key `p_2^s` sparsification regime (`1 <= s < n` has place-varying determinant):
    if regime in ("generic_key_p2_sparsification", "p2_sparsification"):
        default_s = int(math.ceil(2.0 * float(n) * math.log2(max(1.01, norm_ratio)))) + 16
        s_exp = _parse_strict_int(params, "p2_exponent_s", default_s)
        if s_exp < 1:
            return _make_inapplicable_or_unknown(
                spec,
                status="inapplicable",
                scope="Falcon p_2^s sparsification",
                reason=f"Prime-ideal exponent p2_exponent_s must be >= 1, got {s_exp}.",
            )
        root_det_gain = 2.0 ** (float(s_exp) / float(2 * n))
        clears_norm_check = bool(root_det_gain > norm_ratio)
        if not clears_norm_check:
            p2_reason = (
                f"At p2_exponent_s = {s_exp}, 2^(s/(2n)) = {root_det_gain:.6f} <= norm_over_sqrt_q = {norm_ratio:.4f}: "
                "because Parseval and AM-GM give nd_R(R(f, g)) <= ||(f, g)||_2, failing 2^(s/(2n)) > norm_over_sqrt_q "
                "neither certifies nor refutes nd_R(R(f, g)) < 2^(s/(2n)) sqrt(q) at J = 1, while the remaining "
                "place-varying determinant hypotheses and end-to-end transfer remain unestablished."
            )
        else:
            p2_reason = (
                f"At p2_exponent_s = {s_exp}, 2^(s/(2n)) = {root_det_gain:.6f} > norm_over_sqrt_q = {norm_ratio:.4f}, "
                "clearing the root-determinant inequality 2^(s/(2n)) sqrt(q) > ||(f, g)||_2 >= nd_R(R(f, g)); however, "
                "passing this threshold check alone does not establish applicability because for 1 <= s < n the "
                "place-varying determinant |(1 - zeta_{2n})^s|_v leaves rational-determinant stripping and the remaining "
                "Part 2 -> Part 3 transfer obligations to end-to-end Falcon key recovery are not closed here."
            )
        return _validate_and_finalize_record({
            "preset_id": spec.get("preset_id", f"falcon-{n}-p2-sparsification"),
            "problem_family": "falcon",
            "label": spec.get("label") or f"Generic-Key Falcon-{n} via p_2^s Sparsification + Real O_{{n/2}} (delta = 4)",
            "input_model": spec.get("input_model") or f"Falcon-{n} public polynomial h = g f^{{-1}} mod ({q}, x^{n} + 1), outer Grover search over p_2^{s_exp} cosets",
            "parameters": {**params, "p2_exponent_s": s_exp, "clears_root_det_norm_check": clears_norm_check},
            "applicability_status": "unknown",
            "applicability_scope": "Outer 2^{s/2} Grover search over p_2^s cosets + Part 3 Real O_{n/2} (delta = 4, general place-varying determinant; end-to-end transfer unestablished)",
            "applicability_reason": p2_reason,
            "dominant_subroutine": "N/A (unknown: p_2^s root-determinant check alone does not establish place-varying Part 2 -> Part 3 hypotheses and end-to-end transfer)",
            "estimates": {
                "complete_proved": [],
                "withheld_pending_transfer": [],
                "complete_heuristic": [],
                "bkz_baselines": [
                    {
                        "baseline_id": "bkz_falcon_key_recovery_cl21",
                        "label": f"NTRU key-recovery BKZ-{bkz_beta} ([CL21] 0.257 * beta)",
                        "evidence": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": bkz_kr_cl21,
                        "blocksize_beta": bkz_beta,
                        "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {bkz_beta}",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": "n = 2^r (cyclotomic ring degree)",
                    }
                ],
            },
            "comparison_summary": (
                f"Applicability of p_2^{s_exp} sparsification on Falcon-{n} is unknown "
                f"(2^(s/(2n)) = {root_det_gain:.4f} vs. norm_over_sqrt_q = {norm_ratio:.4f}; end-to-end transfer unestablished); "
                f"[CL21] BKZ-{bkz_beta} baseline is {bkz_kr_cl21}."
            ),
            "notes": ["See modules/07_falcon_ntru_and_orders/NOTE.md for place-independence analysis on p_2^s."],
        })

    is_std_falcon_q = (q == 12289)
    obs_sample_str = ("91/5000 (~1.82%)" if is_512 else "12/8000 (~0.15%)") if is_std_falcon_q else ""
    tail_label_clause = f", {obs_sample_str} Simulated q = 12289 Keys" if is_std_falcon_q else ""
    if not is_weak_key_regime and norm_ratio >= 1.0:
        obs_note = (
            f"Observed determinant-criterion sample count in Module 07 simulation at q = 12289 is {obs_sample_str} "
            f"satisfying nd_R(R(f, g)) < sqrt(q); query preset 'falcon-{n}-weak-key' for that weak-key regime."
            if is_std_falcon_q
            else f"Query preset 'falcon-{n}-weak-key' (or set key_regime = 'weak_key') to evaluate keys conditioned on nd_R(R(f, g)) < sqrt(q)."
        )
        return _validate_and_finalize_record({
            "preset_id": spec.get("preset_id", f"falcon-{n}-standard"),
            "problem_family": "falcon",
            "label": spec.get("label") or f"Standard Falcon-{n} Key Recovery (NTRUgen Typical Key, n = {n}, q = {q})",
            "input_model": spec.get("input_model") or (
                f"Falcon-{n} public polynomial h = g f^{{-1}} mod ({q}, x^{n} + 1), standard NTRUgen ||(f, g)||_2 ~= 1.16 sqrt(q)"
            ),
            "parameters": params,
            "applicability_status": "unknown",
            "applicability_scope": (
                "Anthropic (Nov 2026) Part 2 Section 11 direct s = 0 unique/list module decoding "
                "(J = 1 planted-line condition vs. unanalyzed higher-J / alternative reductions)"
            ),
            "applicability_reason": (
                f"Because Parseval and AM-GM give nd_R(R(f, g)) <= ||(f, g)||_2, the typical Falcon-{n} NTRUgen Euclidean norm "
                f"(||(f, g)||_2 ~= 1.16 sqrt(q), modeled cutoff {norm_ratio:.2f} sqrt(q) > sqrt(q) = det(M_h)^{{1/(2n)}}) "
                "alone neither certifies nor refutes nd_R(R(f, g)) < sqrt(q) for Part 2 Section 11's J = 1 planted-line condition"
                + (
                    f" (observed determinant-criterion sample count at q = 12289 is {obs_sample_str} in Module 07 simulation)"
                    if is_std_falcon_q
                    else ""
                )
                + ", while higher-J list-decoding thresholds and alternative reductions are not analyzed here."
            ),
            "dominant_subroutine": (
                "N/A (unknown: typical Euclidean norm ||(f, g)||_2 > sqrt(q) alone neither certifies nor refutes "
                "nd_R(R(f, g)) < sqrt(q) at J = 1; higher-J / alternative reductions unanalyzed)"
            ),
            "estimates": {
                "complete_proved": [],
                "withheld_pending_transfer": [],
                "complete_heuristic": [],
                "bkz_baselines": [
                    {
                        "baseline_id": "bkz_falcon_key_recovery_cl21",
                        "label": f"NTRU key-recovery BKZ-{bkz_beta} ([CL21] 0.257 * beta)",
                        "evidence": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": bkz_kr_cl21,
                        "blocksize_beta": bkz_beta,
                        "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {bkz_beta}",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": "n = 2^r (cyclotomic ring degree, with rank-2 NTRU module and q = poly(n))",
                        "notes": f"Classical [BDGL16] proxy {bkz_kr_cls}; signature-forgery BKZ-{forg_beta} [CL21] proxy is {bkz_forg_cl21}.",
                    }
                ],
            },
            "comparison_summary": (
                f"Direct s = 0 J = 1 unique-decoding applicability is unknown for standard Falcon-{n} keys "
                f"(typical ||(f, g)||_2 ~= 1.16 sqrt(q) alone neither certifies nor refutes nd_R(R(f, g)) < sqrt(q), while higher-J / alternative reductions are unanalyzed); "
                f"standard [CL21] BKZ-{bkz_beta} proxy is {bkz_kr_cl21} ({bkz_forg_cl21} forgery)."
            ),
            "notes": [obs_note],
        })

    tiers = _evaluate_part3_tiers_checked(
        n, 2, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
    )
    cm_det = tiers["conditional_cm_bishape_detail"]
    real_det = tiers["real_subroutine_proved_detail"]
    prv_complete_cm_ex = _get_exact_ub(cm_det, "log2_e2e_gates_ub")
    prv_outer_cm_ex = _get_exact_ub(cm_det, "log2_outer_only_e2e_gates_ub")
    prv_real_ex = _get_exact_ub(real_det, "log2_e2e_gates_ub")
    prv_outer_cm = _fmt_upper_float(prv_outer_cm_ex, 2)
    falc_sp = "n = 2^r (cyclotomic ring degree, conditioned on weak-key rank-2 NTRU module nd_R(R(f, g)) < sqrt(q) with q = poly(n))"
    withheld_falc = _attach_consumer_scope_to_withheld(
        tiers["withheld_pending_transfer"],
        extra_real_note=f"Includes recursive Lemma 23.3 / Construction 23.4 RankTwo_N (delta = 4, f = 6); outer k_* = 2 T_0 alone is <= {_fmt_sci_ub(prv_outer_cm_ex, 2)}.",
    )
    heur_falc = _build_part3_heuristic_rows(tiers)

    wk_params = {**params, "outer_k2_only_conditional_gates_ub": prv_outer_cm}
    if bkz_beta_opt is not None:
        wk_params["beta"] = bkz_beta_opt
    if show_sweep:
        wk_params["bkz_beta_sweep"] = tiers["bkz_beta_sweep"]
        wk_params["real_bkz_beta_sweep"] = tiers.get("real_bkz_beta_sweep", [])

    wk_sample_clause = f" ({obs_sample_str} observed determinant-criterion sample count at q = 12289)" if is_std_falcon_q else ""
    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", f"falcon-{n}-weak-key"),
        "problem_family": "falcon",
        "label": spec.get("label") or f"Falcon-{n} Weak-Key Regime (nd_R(R(f, g)) < sqrt(q){tail_label_clause})",
        "input_model": spec.get("input_model") or (
            f"Falcon-{n} public key h = g f^{{-1}} mod ({q}, x^{n} + 1) conditioned on nd_R(R(f, g)) < sqrt(q)"
        ),
        "parameters": wk_params,
        "applicability_status": "applicable",
        "applicability_scope": (
            "Anthropic (Nov 2026) Part 2 Section 11 s = 0 unique decoding (J = 1, k_* = 2) + Part 3 "
            "Lemma 23.3 / Construction 23.4 RankTwo_N tower + [BS16]/[CDPR16] PIP generator recovery"
        ),
        "applicability_reason": (
            f"Conditioned on the weak-key determinant criterion nd_R(R(f, g)) < sqrt(q){wk_sample_clause}, "
            "the planted secret line R(f, g) destabilizes the free rank-2 CM module M_h at J = 1."
        ),
        "dominant_subroutine": "Inner Construction 23.4 RankTwo_N (delta = 4, f = 6 over O_{n/2}) dominating outer k_* = 2 Approx (f_bi = 2)",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": withheld_falc,
            "complete_heuristic": heur_falc,
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_weak_falcon_cl21",
                    "label": f"Conditioned weak-key BKZ-{bkz_beta} ([CL21] 0.257 * beta)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": bkz_kr_cl21,
                    "blocksize_beta": bkz_beta,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {bkz_beta}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": falc_sp,
                    "notes": f"Classical [BDGL16] proxy is {bkz_kr_cls}.",
                }
            ],
        },
        "comparison_summary": (
            f"On the nd_R(R(f, g)) < sqrt(q) weak-key regime of Falcon-{n}{wk_sample_clause}, "
            f"both the upstream Lemma 23.3 subroutine bounds withheld pending transfer (<={_fmt_sci_ub(prv_real_ex, 2)} real O_{{n/2}}; "
            f"<={_fmt_sci_ub(prv_complete_cm_ex, 2)} conditional CM; outer T_0 <= {_fmt_sci_ub(prv_outer_cm_ex, 2)}) and the complete buildable heuristic "
            f"estimates ({_heur_summary_clause(heur_falc)}) lie orders of magnitude "
            f"above [CL21] BKZ ({bkz_kr_cl21})."
        ),
        "notes": [
            f"At k_* = 2, f_bi(2) = 2 < 6 = binom(4, 2), so Construction 23.4 RankTwo_N dominates total pure-quantum cost; see {OPEN_PROBLEMS_POINTER} and {MONOTONE_LOWER_BOUNDS_POINTER}.",
        ],
    })


_STD_PRIME_NTRU_SPECS: Dict[str, Tuple[int, int]] = {
    "ntruhps2048509": (509, 2048),
    "ntru-hps-2048-509": (509, 2048),
    "ntru-hps-509": (509, 2048),
    "ntruhps2048677": (677, 2048),
    "ntru-hps-2048-677": (677, 2048),
    "ntru-hps-677": (677, 2048),
    "ntruhps4096821": (821, 4096),
    "ntru-hps-4096-821": (821, 4096),
    "ntru-hps-821": (821, 4096),
    "ntruhrss701": (701, 8192),
    "ntru-hrss-701": (701, 8192),
}


def _eval_ntru(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    if _is_general_number_field_query(params):
        _validate_general_nf_params(params)
        return _validate_and_finalize_record(number_field_towers_iv.evaluate_general_number_field_query(spec))

    pid = str(spec.get("preset_id", "custom")).strip().lower()
    scheme = str(params.get("scheme", pid)).strip().lower()
    def_n, def_q = _STD_PRIME_NTRU_SPECS.get(scheme, (509, 2048))

    n = _parse_strict_int(params, "n", def_n)
    q = _parse_strict_int(params, "q", def_q)
    if n < 3 or q <= 2:
        return _make_inapplicable_or_unknown(
            spec,
            status="inapplicable",
            scope="Anthropic (Nov 2026) Part 2 Section 11 NTRU module decoding",
            reason=f"Invalid NTRU parameters (n={n}, q={q}): requires n >= 3 and q > 2.",
        )
    ring_type = str(params.get("ring_type", "prime_cyclotomic_quotient")).strip().lower()
    if ring_type not in ("power_of_two_cyclotomic", "prime_cyclotomic_quotient", "cyclotomic_quotient"):
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Anthropic (Nov 2026) Part 2 Section 11 NTRU ring model",
            reason=f"Unrecognized NTRU ring_type={params.get('ring_type')!r}.",
        )

    sec_l2_opt: Optional[float] = None
    if params.get("secret_l2_norm") is not None:
        sec_l2_opt = _parse_strict_float(params, "secret_l2_norm")
        if sec_l2_opt <= 0.0:
            return _make_inapplicable_or_unknown(
                spec,
                status="inapplicable",
                scope="Anthropic (Nov 2026) Part 2 Section 11 NTRU secret norm",
                reason=f"Parameter 'secret_l2_norm' must be > 0, got {sec_l2_opt}.",
            )
    if params.get("weak_key") is not None:
        wk_bool = _parse_strict_bool(params, "weak_key")
        if params.get("sub_minkowski") is not None and _parse_strict_bool(params, "sub_minkowski") != wk_bool:
            raise _ParamValidationError(
                f"Conflicting 'weak_key' ({wk_bool}) and 'sub_minkowski' ({_parse_strict_bool(params, 'sub_minkowski')}) parameters."
            )
        sub_mink = wk_bool
        if sec_l2_opt is not None and sec_l2_opt >= math.sqrt(float(q)):
            sub_mink = False
    elif params.get("sub_minkowski") is not None:
        sub_mink = _parse_strict_bool(params, "sub_minkowski")
        if sec_l2_opt is not None and sec_l2_opt >= math.sqrt(float(q)):
            sub_mink = False
    elif sec_l2_opt is not None:
        sub_mink = bool(sec_l2_opt < math.sqrt(float(q)))
    else:
        sub_mink = False

    bkz_beta_opt, show_sweep = _extract_bkz_sweep_options(params)

    if ring_type == "power_of_two_cyclotomic":
        if n < 16 or (n & (n - 1)) != 0:
            return _make_inapplicable_or_unknown(
                spec,
                status="inapplicable",
                scope="Anthropic (Nov 2026) Part 2 Section 11 + Part 3 rank-2 SquareRoot bootstrap",
                reason=f"Power-of-two cyclotomic NTRU requires ring degree n = 2^r >= 16, got n = {n}.",
            )
        # Root-Hermite GSA fixed-point BKZ blocksize:
        if sec_l2_opt is not None:
            sig_ntru = sec_l2_opt / math.sqrt(float(2 * n))
        elif sub_mink:
            sig_ntru = math.sqrt(2.0 / 3.0)
        else:
            sig_ntru = 1.17 * math.sqrt(float(q) / float(2 * n))
        beta_est = _estimate_primal_usvp_bkz_beta(n, 1, math.log2(float(q)), sig_ntru, sig_ntru, m_max_samples=n)
        cl21 = _fmt_est_float(0.257 * float(beta_est), 1)
        if not sub_mink:
            return _validate_and_finalize_record({
                "preset_id": spec.get("preset_id", "custom"),
                "problem_family": "ntru",
                "label": spec.get("label") or f"Power-of-Two Cyclotomic NTRU Without Certified Weak-Key Hypothesis (n = {n}, q = {q})",
                "input_model": spec.get("input_model") or f"NTRU public key over Z[x]/(x^{n} + 1) without certified nd_R(R(f, g)) < sqrt({q})",
                "parameters": {**params, "n": n, "q": q, "sub_minkowski": False},
                "applicability_status": "unknown",
                "applicability_scope": "Anthropic (Nov 2026) Part 2 Section 11 direct s = 0 unique/list module decoding",
                "applicability_reason": (
                    f"Because Parseval and AM-GM give nd_R(R(f, g)) <= ||(f, g)||_2, "
                    + (
                        f"having secret_l2_norm = {sec_l2_opt:.2f} >= sqrt({q}) without a determinant certificate "
                        if sec_l2_opt is not None
                        else "omitting an explicit weak-key norm or determinant certificate (or setting weak_key / sub_minkowski = false) "
                    )
                    + f"neither certifies nor refutes nd_R(R(f, g)) < sqrt({q}) for Part 2's s = 0, J = 1 planted-line condition, "
                    "while higher-J list decoding and alternative reductions are unanalyzed here."
                ),
                "dominant_subroutine": "N/A (unknown: weak-key determinant criterion nd_R(R(f, g)) < sqrt(q) neither certified nor refuted at J = 1)",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": [],
                    "complete_heuristic": [],
                    "bkz_baselines": [
                        {
                            "baseline_id": "bkz_ntru_semistable_cl21",
                            "label": f"Power-of-two NTRU BKZ-{beta_est} ([CL21] 0.257 * beta)",
                            "evidence": "[Heuristic]",
                            "direction": "estimate",
                            "unit": "bkz_core_svp_proxy_log2",
                            "value": cl21,
                            "blocksize_beta": beta_est,
                            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {beta_est}",
                            "scaling_in_n": "exponential",
                            "scaling_parameter": "n = 2^r (cyclotomic ring degree, with rank-2 NTRU module and q = poly(n))",
                            "notes": f"Classical [BDGL16] proxy is {_fmt_est_float(0.292 * float(beta_est), 1)}.",
                        }
                    ],
                },
                "comparison_summary": (
                    f"Direct s = 0 J = 1 module-decoding applicability is unknown without a certified weak-key bound "
                    f"nd_R(R(f, g)) < sqrt(q); standard [CL21] BKZ-{beta_est} proxy is {cl21}."
                ),
                "notes": [
                    "Set weak_key = true (or sub_minkowski = true, or supply secret_l2_norm < sqrt(q)) to evaluate the certified s = 0 weak-key regime.",
                ],
            })

        tiers = _evaluate_part3_tiers_checked(
            n, 2, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
        )
        prv_real_ex = _get_exact_ub(tiers["real_subroutine_proved_detail"], "log2_e2e_gates_ub")
        prv_cm_ex = _get_exact_ub(tiers["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
        prv_outer_ex = _get_exact_ub(tiers["conditional_cm_bishape_detail"], "log2_outer_only_e2e_gates_ub")
        prv_outer = _fmt_upper_float(prv_outer_ex, 2)
        ntru_sp = "n = 2^r (cyclotomic ring degree, with weak-key rank-2 NTRU module nd_R(L) < sqrt(q) and q = poly(n))"
        withheld_ntru = _attach_consumer_scope_to_withheld(
            tiers["withheld_pending_transfer"],
            extra_real_note=f"Assumes weak-key nd_R(R(f, g)) < sqrt(q); outer k_* = 2 T_0 alone is <= {_fmt_sci_ub(prv_outer_ex, 2)}.",
        )
        heur_ntru = _build_part3_heuristic_rows(tiers)

        ntru_params = {**params, "n": n, "q": q, "sub_minkowski": True, "outer_k2_only_conditional_gates_ub": prv_outer}
        if bkz_beta_opt is not None:
            ntru_params["beta"] = bkz_beta_opt
        if show_sweep:
            ntru_params["bkz_beta_sweep"] = tiers["bkz_beta_sweep"]
            ntru_params["real_bkz_beta_sweep"] = tiers.get("real_bkz_beta_sweep", [])

        return _validate_and_finalize_record({
            "preset_id": spec.get("preset_id", "custom"),
            "problem_family": "ntru",
            "label": spec.get("label") or f"Power-of-Two Cyclotomic NTRU Weak-Key Regime (n = {n}, q = {q})",
            "input_model": spec.get("input_model") or f"NTRU public key over Z[x]/(x^{n} + 1) with nd_R(R(f, g)) < sqrt({q})",
            "parameters": ntru_params,
            "applicability_status": "applicable",
            "applicability_scope": "Anthropic (Nov 2026) Part 2 Section 11 + Part 3 Lemma 23.3 / Construction 23.4 RankTwo_N tower",
            "applicability_reason": "Power-of-two cyclotomic ring in the weak-key regime (nd_R(R(f, g)) < sqrt(q)) with planted rank-1 secret submodule.",
            "dominant_subroutine": "Inner Construction 23.4 RankTwo_N (delta = 4, f = 6) dominating outer k_* = 2 Approx (f_bi = 2)",
            "estimates": {
                "complete_proved": [],
                "withheld_pending_transfer": withheld_ntru,
                "complete_heuristic": heur_ntru,
                "bkz_baselines": [
                    {
                        "baseline_id": "bkz_ntru_cl21",
                        "label": f"Weak-key NTRU BKZ-{beta_est} ([CL21] 0.257 * beta)",
                        "evidence": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": cl21,
                        "blocksize_beta": beta_est,
                        "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {beta_est}",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": ntru_sp,
                        "notes": f"Classical [BDGL16] proxy is {_fmt_est_float(0.292 * float(beta_est), 1)}.",
                    }
                ],
            },
            "comparison_summary": (
                f"At n = {n}, both the upstream subroutine bounds withheld pending transfer "
                f"(<={_fmt_sci_ub(prv_real_ex, 2)} real O_{{n/2}}; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) and heuristic "
                f"({_heur_summary_clause(heur_ntru)}) bounds lie orders of magnitude above [CL21] BKZ ({cl21})."
            ),
            "notes": [
                "At large degree with polynomial/super-polynomial modulus q (e.g. dense weak-key NTRU), quasi-polynomial scaling asymptotically crosses exponential BKZ at galactic dimensions.",
            ],
        })

    # Standardized prime-degree `NTRU-HPS` / `NTRU-HRSS` (GSA fixed-point BKZ solver):
    is_hrss = ("hrss" in scheme) or (n == 701) or (q >= 8192)
    if sec_l2_opt is not None:
        sig_prime = sec_l2_opt / math.sqrt(float(2 * max(2, n - 1)))
    elif is_hrss:
        sig_prime = math.sqrt(2.0 / 3.0)
    else:
        w_hps = min(2 * (n // 3), max(2, q // 8 - 2))
        sig_prime = math.sqrt(float(w_hps) / float(max(2, n)))
    d_ntru = max(16, n - 1)
    b_beta = _estimate_primal_usvp_bkz_beta(d_ntru, 1, math.log2(float(q)), sig_prime, sig_prime, m_max_samples=d_ntru)
    b_cl21 = _fmt_est_float(0.257 * float(b_beta), 1)
    b_cls = _fmt_est_float(0.292 * float(b_beta), 1)
    default_qmax = _largest_odd_prime_factor(max(2, (n - 1) // 2))
    q_max = _parse_strict_int(params, "largest_odd_prime_in_totient", default_qmax)

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": "ntru",
        "label": spec.get("label") or f"Standardized Prime-Degree NTRU (n = {n}, q = {q})",
        "input_model": spec.get("input_model") or f"Prime-degree NTRU public key (n = {n}, q = {q})",
        "parameters": {**params, "n": n, "q": q, "largest_odd_prime_in_totient": q_max},
        "applicability_status": "unknown",
        "applicability_scope": (
            "Anthropic (Nov 2026) Part 2/3 power-of-two cyclotomic tower descent & Remark 23.10 non-dyadic subfield-tower extension"
        ),
        "applicability_reason": (
            f"Standardized prime-degree NTRU (n = {n}, q = {q}) lies outside the proved power-of-two cyclotomic "
            f"tower: Remark 23.10's non-dyadic subfield-tower descent through Q(zeta_{n})^+ (encountering odd prime step degree "
            f"q_max = {q_max} | (n - 1)/2, inflating scalar-restricted rank by 2 * {q_max} = {2 * q_max}) and quotient-order / "
            "augmented-module reductions for ternary secrets are unclosed in this repository."
        ),
        "dominant_subroutine": "N/A (unknown: Remark 23.10 non-dyadic subfield-tower descent and prime-degree quotient-order reductions unclosed)",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": [
                {
                    "baseline_id": "bkz_prime_ntru_cl21",
                    "label": f"Standardized NTRU BKZ-{b_beta} ([CL21] 0.257 * beta)",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": b_cl21,
                    "blocksize_beta": b_beta,
                    "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {b_beta}",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "n (prime cyclotomic degree, with rank-2 NTRU quotient module and q = poly(n))",
                    "notes": f"Classical [BDGL16] 0.292 * beta proxy is {b_cls}; query conductor_m = {n} with ring_family = 'cyclotomic' to inspect conditional Remark 23.10 general-tower step costs.",
                }
            ],
        },
        "comparison_summary": (
            f"Applicability of Remark 23.10 non-dyadic subfield-tower descent to prime-degree NTRU (n = {n}, q_max = {q_max}) "
            f"is unknown (unclosed beyond the power-of-two cyclotomic tower); standard [CL21] BKZ-{b_beta} proxy is {b_cl21}."
        ),
        "notes": [
            "For general number-field tower step thresholds q_max <= polylog(n), lattice-conductor f(I) | f(O(I)) | f_0 on singular orders, and non-Galois NTRU Prime barriers, see modules/07_falcon_ntru_and_orders/NOTE.md and modules/08_number_fields_and_codes/NOTE.md.",
        ],
    })


def _eval_code_based(spec: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(spec.get("parameters", {}))
    if _is_general_number_field_query(params):
        _validate_general_nf_params(params)
        return _validate_and_finalize_record(number_field_towers_iv.evaluate_general_number_field_query(spec))

    pid = str(spec.get("preset_id", "custom")).lower()
    scheme = str(params.get("scheme", pid)).lower()
    metric = str(params.get("metric", "hamming")).lower()
    q_mod = _parse_strict_int(params, "q", 65521 if scheme == "qc-lee-kem-512" else 2)
    for chk_k in ("n", "hamming_weight"):
        if chk_k in params and params[chk_k] is not None:
            _parse_strict_int(params, chk_k)
    bkz_beta_opt, show_sweep = _extract_bkz_sweep_options(params)

    # Applicable boundary case: large-q smooth-cyclotomic short-error Lee-metric QC-KEM:
    if scheme == "qc-lee-kem-512" or ("lee" in metric and q_mod >= 256):
        m_deg = _parse_strict_int(params, "m", 512)
        k_rank = _parse_strict_int(params, "k_rank", 2)
        if m_deg < 16 or k_rank < 2 or q_mod < 2:
            return _make_inapplicable_or_unknown(
                spec,
                status="inapplicable",
                scope="Smooth-cyclotomic short-error Lee-metric Construction-A reduction",
                reason=f"Lee-metric cyclotomic degree m = {m_deg} / rank k_rank = {k_rank} is invalid (requires m >= 16, k_rank >= 2).",
            )
        if (m_deg & (m_deg - 1)) != 0:
            return _validate_and_finalize_record(
                number_field_towers_iv.evaluate_general_number_field_query({
                    **spec,
                    "problem_family": "code_based",
                    "parameters": {**params, "ring_family": "cyclotomic", "conductor_m": m_deg},
                })
            )

        t0_lee_info = certify_radial_banaszczyk_t0_iv(m_deg)
        old_dps = iv.dps
        try:
            iv.dps = 60
            t0_iv = iv.mpf(t0_lee_info["t0_ub_dec"])
            kannan_mult_iv = (
                iv.mpf(1)
                if k_rank == 2
                else (iv.mpf(21) / iv.mpf(10)) * (t0_iv ** max(0, k_rank - 3))
            )
            max_l2_iv = iv.sqrt(iv.mpf(q_mod)) / ((iv.mpf(102) / iv.mpf(100)) * kannan_mult_iv * t0_iv)
            max_l2_adm = _iv_lower_float(max_l2_iv)
            max_w_lee = int(mpmath.floor((max_l2_iv ** 2).a))
            max_l2_disp = _fmt_lower_float(max_l2_iv, 4)
        finally:
            iv.dps = old_dps

        if "lee_weight" in params and params["lee_weight"] is not None:
            w_in = _parse_strict_float(params, "lee_weight")
            if w_in <= 0.0:
                return _make_inapplicable_or_unknown(
                    spec,
                    status="inapplicable",
                    scope="Smooth-cyclotomic Lee-metric Construction-A reduction",
                    reason=f"Parameter 'lee_weight' must be > 0, got {w_in}.",
                )
            sec_l2 = math.sqrt(w_in)
        elif "secret_l2_norm" in params and params["secret_l2_norm"] is not None:
            sec_l2 = _parse_strict_float(params, "secret_l2_norm")
            if sec_l2 <= 0.0:
                return _make_inapplicable_or_unknown(
                    spec,
                    status="inapplicable",
                    scope="Smooth-cyclotomic Lee-metric Construction-A reduction",
                    reason=f"Parameter 'secret_l2_norm' must be > 0, got {sec_l2}.",
                )
        else:
            sec_l2 = 0.8 * max_l2_adm

        # Root-Hermite GSA fixed-point BKZ blocksize:
        sig_lee = max(0.05, sec_l2 / math.sqrt(float(max(2, k_rank) * m_deg)))
        beta_lee = _estimate_primal_usvp_bkz_beta(
            m_deg, max(1, k_rank - 1), math.log2(float(q_mod)), sig_lee, sig_lee, m_max_samples=m_deg
        )
        cl21 = _fmt_est_float(0.257 * float(beta_lee), 1)
        if sec_l2 > max_l2_adm or ("lee_weight" in params and params["lee_weight"] is not None and _parse_strict_float(params, "lee_weight") > float(max_w_lee)):
            return _validate_and_finalize_record({
                "preset_id": spec.get("preset_id", "custom"),
                "problem_family": "code_based",
                "label": spec.get("label") or f"Super-Minkowski QC Lee-Metric KEM (m = {m_deg}, q = {q_mod}, k = {k_rank})",
                "input_model": spec.get("input_model") or f"Quasi-cyclic Lee-metric public key over (Z/{q_mod}Z)[x]/(x^{m_deg} + 1), ||e||_2 = {sec_l2:.2f}",
                "parameters": {**params, "k_rank": k_rank, "max_admissible_l2": max_l2_disp, "max_admissible_ternary_lee_weight": max_w_lee},
                "applicability_status": "inapplicable",
                "applicability_scope": "Construction-A archimedean lift + Part 2 Section 11 unique decoding",
                "applicability_reason": (
                    f"Euclidean error norm ||e||_2 = {sec_l2:.2f} exceeds certified radial-Banaszczyk unique-decoding "
                    f"threshold {max_l2_disp:.4f} at k = {k_rank} (max ternary w_Lee <= {max_w_lee})."
                ),
                "dominant_subroutine": "N/A (inapplicable: Lee error above unique-decoding Euclidean threshold)",
                "estimates": {
                    "complete_proved": [],
                    "withheld_pending_transfer": [],
                    "complete_heuristic": [],
                    "bkz_baselines": [
                        {
                            "baseline_id": "bkz_lee_archimedean_cl21",
                            "label": f"Euclidean/Lee BKZ-{beta_lee} core-SVP proxy ([CL21])",
                            "evidence": "[Heuristic]",
                            "direction": "estimate",
                            "unit": "bkz_core_svp_proxy_log2",
                            "value": cl21,
                            "blocksize_beta": beta_lee,
                            "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {beta_lee}",
                            "scaling_in_n": "exponential",
                            "scaling_parameter": "m = 2^r (cyclotomic block length)",
                        }
                    ],
                },
                "comparison_summary": f"Inapplicable (||e||_2 = {sec_l2:.2f} > {max_l2_disp:.4f}); [CL21] BKZ-{beta_lee} proxy is {cl21}.",
                "notes": ["See modules/08_number_fields_and_codes/NOTE.md for the Lee-GV vs. short-error Euclidean unique-decoding boundary."],
            })

        tiers = _evaluate_part3_tiers_checked(
            m_deg, k_rank, bkz_beta=bkz_beta_opt, show_beta_sweep=show_sweep
        )
        prv_real_ex = _get_exact_ub(tiers["real_subroutine_proved_detail"], "log2_e2e_gates_ub")
        prv_cm_ex = _get_exact_ub(tiers["conditional_cm_bishape_detail"], "log2_e2e_gates_ub")
        prv_outer_ex = _get_exact_ub(tiers["conditional_cm_bishape_detail"], "log2_outer_only_e2e_gates_ub")
        prv_outer = _fmt_upper_float(prv_outer_ex, 2)
        lee_sp = f"m = 2^r (cyclotomic block length, with rank-{k_rank} quasi-cyclic module in short-error Lee regime and large q = poly(m))"
        withheld_lee = _attach_consumer_scope_to_withheld(
            tiers["withheld_pending_transfer"],
            extra_real_note=f"Short-error Construction-A lift (k = {k_rank}); outer k_* = {k_rank} T_0 alone is <= {_fmt_sci_ub(prv_outer_ex, 2)} log2 gates.",
        )
        heur_lee = _build_part3_heuristic_rows(tiers)

        lee_params = {
            **params,
            "k_rank": k_rank,
            "max_admissible_ternary_lee_weight": max_w_lee,
            "outer_k2_only_conditional_gates_ub": prv_outer,
        }
        if bkz_beta_opt is not None:
            lee_params["beta"] = bkz_beta_opt
        if show_sweep:
            lee_params["bkz_beta_sweep"] = tiers["bkz_beta_sweep"]
            lee_params["real_bkz_beta_sweep"] = tiers.get("real_bkz_beta_sweep", [])

        return _validate_and_finalize_record({
            "preset_id": spec.get("preset_id", "qc-lee-kem-512"),
            "problem_family": "code_based",
            "label": spec.get("label") or f"Smooth-Cyclotomic Short-Error Large-q QC Lee-Metric KEM (m = {m_deg}, q = {q_mod})",
            "input_model": spec.get("input_model") or (
                f"Quasi-cyclic Lee-metric public key over (Z/{q_mod}Z)[x]/(x^{m_deg} + 1) in short-error Lee regime (max ternary w_Lee <= {max_w_lee})"
            ),
            "parameters": lee_params,
            "applicability_status": "applicable",
            "applicability_scope": "Construction-A archimedean lift + Anthropic (Nov 2026) Part 2/3 Lemma 23.3 / Construction 23.4 RankTwo_N tower",
            "applicability_reason": (
                f"Large modulus q = {q_mod} and short Lee error (||e||_2 = {sec_l2:.2f} <= {max_l2_disp:.4f}) preserve "
                "archimedean Euclidean carries under Construction A over R = Z[x]/(x^m + 1)."
            ),
            "dominant_subroutine": (
                "Inner Construction 23.4 RankTwo_N (delta = 4, f = 6) dominating outer k_* = 2 Approx (f_bi = 2)"
                if k_rank == 2
                else f"Part 3 Section 22 SquareRoot bootstrap (k_* = {k_rank}) + Construction 23.4 RankTwo_N"
            ),
            "estimates": {
                "complete_proved": [],
                "withheld_pending_transfer": withheld_lee,
                "complete_heuristic": heur_lee,
                "bkz_baselines": [
                    {
                        "baseline_id": "bkz_lee_archimedean_cl21",
                        "label": f"Euclidean/Lee BKZ-{beta_lee} core-SVP proxy ([CL21])",
                        "evidence": "[Heuristic]",
                        "direction": "estimate",
                        "unit": "bkz_core_svp_proxy_log2",
                        "value": cl21,
                        "blocksize_beta": beta_lee,
                        "inner_subroutine_cost": f"quantum [CL21] lattice sieve at block size beta = {beta_lee}",
                        "scaling_in_n": "exponential",
                        "scaling_parameter": lee_sp,
                        "notes": f"At concrete m = {m_deg}, BKZ remains smaller than Part 3's bootstrap constant, crossing over asymptotically at galactic smooth m.",
                    }
                ],
            },
            "comparison_summary": (
                f"Asymptotically quasi-polynomial in m, while at concrete m = {m_deg} "
                f"both upstream subroutine bounds withheld pending transfer (<={_fmt_sci_ub(prv_real_ex, 2)} real O_{{m/2}}; <={_fmt_sci_ub(prv_cm_ex, 2)} conditional CM) "
                f"and heuristic ({_heur_summary_clause(heur_lee)}) bounds lie well above [CL21] BKZ ({cl21})."
            ),
            "notes": [
                "See modules/08_number_fields_and_codes/NOTE.md for the exact Lee-vs-Hamming applicability boundary.",
            ],
        })

    # Inapplicable finite-field Hamming / rank / equivalence code-based schemes (`HQC`, `BIKE`, `McEliece`, `LESS`, `MEDS`, `RYDE`, `CROSS`):
    hqc_isd = {"hqc-128": 132.4, "hqc-192": 200.4, "hqc-256": 262.4}
    isd_val = hqc_isd.get(scheme, 128.0)

    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", scheme or "custom"),
        "problem_family": "code_based",
        "label": spec.get("label") or f"Finite-Field Code-Based Scheme ({scheme.upper()})",
        "input_model": spec.get("input_model") or f"Finite-field code-based public key ({scheme}, q = {q_mod}, metric = {metric})",
        "parameters": params,
        "applicability_status": "inapplicable",
        "applicability_scope": "Anthropic (Nov 2026) Parts 1-5 (Construction-A lifts, Weyl tensor powers, Section 40 pi-lattices, and Section 42 LCD LIP)",
        "applicability_reason": (
            "Carry-free finite-field arithmetic (e.g. mod-2 XOR in HQC/BIKE/McEliece) inverts the Construction-A "
            "Euclidean slope gap (nd_R ~ 1.235 sqrt(w) >> sqrt(2)), CM-norm folding crosses the Gilbert-Varshamov "
            "bound into exponentially many spurious orbits, Krawtchouk/DQI dual decoding hits the semicircle barrier "
            "l >= 0.435 N >> d_GV, odd-prime separability forces Section 40 pi-lattice flag rank u >= n - 1, and "
            "Corollary 42.6 LCD LIP only removes continuous O_m(R) rotations rather than finite-field monomial/matrix equivalences."
        ),
        "dominant_subroutine": "N/A (inapplicable: structural barriers across all five candidate reductions)",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": [
                {
                    "baseline_id": "isd_or_algebraic_baseline_proxy",
                    "label": f"Standard Information-Set Decoding / combinatorial baseline ({scheme.upper()})",
                    "evidence": "[Heuristic]",
                    "direction": "estimate",
                    "unit": "bkz_core_svp_proxy_log2",
                    "value": isd_val,
                    "blocksize_beta": None,
                    "inner_subroutine_cost": "exponential information-set decoding / combinatorial search",
                    "scaling_in_n": "exponential",
                    "scaling_parameter": "n (code block length, with fixed code rate and error weight w = Theta(sqrt(n)) or Theta(n))",
                    "notes": "Classical Prange/BJMM ISD exponent reported in standard log2 bit-operations proxy slot.",
                }
            ],
        },
        "comparison_summary": (
            f"Quasi-polynomial Euclidean/Hermitian lattice reductions are inapplicable "
            f"to {scheme.upper()}; security remains governed by standard ISD / code-equivalence solvers (~{isd_val} log2 ops)."
        ),
        "notes": [
            "Full proofs and exact numerical checks of all code-based barriers are in modules/08_number_fields_and_codes/NOTE.md.",
        ],
    })


def _make_inapplicable_or_unknown(
    spec: Dict[str, Any],
    *,
    status: str,
    scope: str,
    reason: str,
) -> Dict[str, Any]:
    raw_params = spec.get("parameters")
    clean_params = _sanitize_json_value(dict(raw_params)) if isinstance(raw_params, dict) else {}
    return _validate_and_finalize_record({
        "preset_id": spec.get("preset_id", "custom"),
        "problem_family": str(spec.get("problem_family", "unknown")),
        "label": spec.get("label") or f"Custom Query ({spec.get('problem_family', 'unknown')})",
        "input_model": spec.get("input_model") or "Custom user-supplied problem specification",
        "parameters": clean_params,
        "applicability_status": status,
        "applicability_scope": scope,
        "applicability_reason": reason,
        "dominant_subroutine": f"N/A ({status})",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": [],
        },
        "comparison_summary": f"Applicability status is {status!r}: no quasi-polynomial runtime bound applies under {scope}.",
        "notes": [
            f"See {MONOTONE_LOWER_BOUNDS_POINTER} for algebraic pitfalls and {OPEN_PROBLEMS_POINTER} for potential algorithmic improvements.",
        ],
    })


# =============================================================================
# 5. Public Entry Points & CLI
# =============================================================================


def load_paper_anchor(*, strict: bool = False) -> Dict[str, Any]:
    anchor_path = _STAGING_ROOT / "paper_anchor.json"
    if not anchor_path.is_file():
        if strict:
            raise FileNotFoundError(f"Missing paper_anchor.json at {anchor_path}")
        return dict(_DEFAULT_PAPER_ANCHOR)
    data = json.loads(anchor_path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), "paper_anchor.json must decode to a JSON object")
    _require(
        data.get("commit") == "6bb031d7ecd6f25331359cd20e5d4333f389da9b"
        and data.get("pdf_sha256") == "7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22"
        and data.get("pages") == 283,
        f"Invalid paper_anchor.json metadata: {data}",
    )
    return data


@lru_cache(maxsize=2)
def load_presets_catalog() -> Dict[str, Any]:
    text = _PRESETS_PATH.read_text(encoding="utf-8")
    data = json.loads(text)
    _require(isinstance(data, dict) and isinstance(data.get("presets"), list), "Invalid presets.json format")
    presets_out = list(data["presets"])
    seen_ids = {str(p.get("preset_id", "")).lower() for p in presets_out}
    for rel_dir in _PROVIDER_MODULE_DIRS:
        module = _load_provider_module(rel_dir)
        if module is None:
            continue
        discovered_raw: List[Any] = []
        list_fn = getattr(module, "list_module_presets", None)
        if callable(list_fn):
            extra_list = list_fn()
            if isinstance(extra_list, (list, tuple)):
                discovered_raw.extend(extra_list)
        sup_presets = getattr(module, "SUPPORTED_PRESETS", ())
        if isinstance(sup_presets, (list, tuple)):
            discovered_raw.extend(sup_presets)

        eval_fn = getattr(module, "evaluate_for_query_costs", None)
        for item in discovered_raw:
            if isinstance(item, dict):
                pid_d = str(item.get("preset_id", "")).strip()
                if pid_d and pid_d.lower() not in seen_ids:
                    entry = dict(item)
                    entry.setdefault("provider_module", rel_dir)
                    entry.setdefault("problem_family", "provider_preset")
                    entry.setdefault("label", f"{pid_d} ({rel_dir})")
                    entry.setdefault("input_model", f"Provider preset ({rel_dir})")
                    entry.setdefault("parameters", {})
                    presets_out.append(entry)
                    seen_ids.add(pid_d.lower())
            elif isinstance(item, str):
                pid_s = item.strip()
                if not pid_s or pid_s.lower() in seen_ids:
                    continue
                entry_s: Dict[str, Any] = {
                    "preset_id": pid_s,
                    "problem_family": "provider_preset",
                    "provider_module": rel_dir,
                    "label": f"{pid_s} ({rel_dir})",
                    "input_model": f"Provider preset ({rel_dir})",
                    "parameters": {},
                }
                if callable(eval_fn):
                    try:
                        probed = _invoke_provider_fn(eval_fn, rel_dir, {"preset_id": pid_s})
                        if isinstance(probed, dict):
                            if isinstance(probed.get("problem_family"), str) and probed["problem_family"].strip():
                                entry_s["problem_family"] = probed["problem_family"].strip()
                            if isinstance(probed.get("label"), str) and probed["label"].strip():
                                entry_s["label"] = probed["label"].strip()
                            if isinstance(probed.get("input_model"), str) and probed["input_model"].strip():
                                entry_s["input_model"] = probed["input_model"].strip()
                            if isinstance(probed.get("parameters"), dict):
                                entry_s["parameters"] = dict(probed["parameters"])
                    except Exception:
                        pass
                presets_out.append(entry_s)
                seen_ids.add(pid_s.lower())
    out_cat = dict(data)
    out_cat["presets"] = presets_out
    return out_cat


def evaluate_spec(raw_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a preset or custom query specification into a validated `schema_version = '1.0'` dict."""
    _require(isinstance(raw_spec, dict), "Query specification must be a JSON object")
    spec = dict(raw_spec)
    if "parameters" not in spec or not isinstance(spec.get("parameters"), dict):
        reserved = {
            "preset_id",
            "problem_family",
            "provider_module",
            "descent_module",
            "label",
            "input_model",
            "parameters",
            "_provider_search_dirs",
        }
        spec["parameters"] = {k: v for k, v in spec.items() if k not in reserved}

    fam = str(spec.get("problem_family", "")).strip().lower()
    spec["problem_family"] = fam or "unknown"

    try:
        resolved_b, resolved_sw, explicit_sw = _resolve_spec_and_params_bkz_options(spec)
        resolved_lq = _resolve_spec_and_params_log2_q(spec)
        if resolved_b is not None or explicit_sw or resolved_lq is not None:
            p_merged = dict(spec["parameters"])
            if resolved_b is not None and p_merged.get("beta") is None and p_merged.get("bkz_beta") is None:
                p_merged["beta"] = resolved_b
            if explicit_sw and "show_beta_sweep" not in p_merged:
                p_merged["show_beta_sweep"] = resolved_sw
            if resolved_lq is not None and p_merged.get("log2_q") is None:
                p_merged["log2_q"] = resolved_lq
            spec["parameters"] = p_merged

        via_provider = _try_dynamic_module_providers(spec)
        if via_provider is not None:
            return via_provider

        dispatch = {
            "unit_svp": _eval_unit_svp,
            "dual_dgs": _eval_dual_dgs,
            "ideal_svp": _eval_ideal_svp,
            "z_lip": _eval_z_lip,
            "barnes_wall_lip": _eval_barnes_wall_lip,
            "part3_subroutine": _eval_part3_subroutine,
            "module_lwe": _eval_module_lwe,
            "module_sis": _eval_module_sis,
            "ring_lwe_fhe": _eval_ring_lwe_fhe,
            "falcon": _eval_falcon,
            "ntru": _eval_ntru,
            "code_based": _eval_code_based,
        }
        handler = dispatch.get(fam)
        if handler is None:
            return _make_inapplicable_or_unknown(
                spec,
                status="unknown",
                scope="Anthropic (Nov 2026) Parts 1-5 supported problem families",
                reason=(
                    f"Problem family {fam!r} is not among the verified families "
                    f"({', '.join(sorted(dispatch.keys()))}); applicability is unknown without a reduction."
                ),
            )
        try:
            return handler(spec)
        except OverflowError as exc:
            raise _ParamValidationError(
                f"Numeric parameter exceeds finite IEEE-754 binary64 evaluation range: {exc}"
            ) from exc
    except _ParamValidationError as exc:
        return _make_inapplicable_or_unknown(
            spec,
            status="unknown",
            scope="Input parameter schema and finite-domain validation",
            reason=str(exc),
        )


def evaluate_preset(
    preset_id: str,
    *,
    bkz_beta: Optional[Any] = None,
    show_beta_sweep: Any = False,
) -> Dict[str, Any]:
    """Resolve `preset_id` (including aliases and all 44 CiC 2025 Table 5.2 IDs) and evaluate."""
    catalog = load_presets_catalog()
    aliases: Dict[str, str] = dict(catalog.get("aliases", {}))
    clean_id = preset_id.strip()
    target_id = aliases.get(clean_id.lower(), clean_id)

    def _inject_opts(spec_d: Dict[str, Any]) -> Dict[str, Any]:
        s = dict(spec_d)
        p = dict(s.get("parameters", {}))
        if bkz_beta is not None:
            p["beta"] = bkz_beta
        if show_beta_sweep is not False:
            p["show_beta_sweep"] = show_beta_sweep
        s["parameters"] = p
        return s

    for item in catalog["presets"]:
        if str(item.get("preset_id", "")).lower() == target_id.lower():
            spec = dict(item)
            spec["preset_id"] = item["preset_id"]
            return evaluate_spec(_inject_opts(spec))

    m_cic = re.match(r"^fhe-rlwe-cic2025-(128|192|256)-(\d+)-(ternary|gaussian)$", target_id.lower())
    if m_cic:
        lam_v = int(m_cic.group(1))
        n_v = int(m_cic.group(2))
        dist_v = m_cic.group(3)
        key = (lam_v, n_v, dist_v)
        if key in _CIC2025_TABLE52_SETS:
            log2_q_v = _CIC2025_TABLE52_SETS[key][0]
            return evaluate_spec(
                _inject_opts({
                    "preset_id": target_id.lower(),
                    "problem_family": "ring_lwe_fhe",
                    "provider_module": "modules/05_mlkem_rlwe_and_fhe",
                    "descent_module": "modules/04_rankl_section22_descent",
                    "label": (
                        f"FHE Ring-LWE (Bossuat et al. CiC 2025 Table 5.2: lambda = {lam_v}, "
                        f"N = {n_v}, {dist_v.capitalize()}, log2 q = {log2_q_v})"
                    ),
                    "input_model": (
                        f"Ring-LWE sample (a, u = a s + e mod q) over R = Z[x]/(x^{n_v} + 1), "
                        f"log2 q = {log2_q_v}, {dist_v} secret, Gaussian error sigma_e = 3.19"
                    ),
                    "parameters": {
                        "N": n_v,
                        "log2_q": log2_q_v,
                        "secret_dist": dist_v.capitalize(),
                        "sigma_e": 3.19,
                        "lambda_target": lam_v,
                    },
                })
            )

    try:
        via_provider_alias = _try_dynamic_module_providers(_inject_opts({"preset_id": target_id}))
    except _ParamValidationError as exc:
        return _make_inapplicable_or_unknown(
            _inject_opts({"preset_id": target_id, "problem_family": "provider_preset"}),
            status="unknown",
            scope="Input parameter schema and finite-domain validation",
            reason=str(exc),
        )
    if via_provider_alias is not None:
        return via_provider_alias

    known = [str(p["preset_id"]) for p in catalog["presets"]] + sorted(aliases.keys())
    raise KeyError(f"Unknown preset_id={preset_id!r}. Run `--list-presets` to inspect {len(known)} available IDs.")


def _append_row_caveats(lines: List[str], r: Dict[str, Any]) -> None:
    p_mod = r.get("problem_model")
    cov_lb = r.get("certified_key_coverage_probability_lb")
    if isinstance(p_mod, str) and p_mod.strip():
        cov_clause = f"  (certified_key_coverage_probability_lb >= {cov_lb!r})" if isinstance(cov_lb, (int, float)) else ""
        lines.append(f"      model      : {p_mod.strip()}{cov_clause}")
    scope_note = r.get("scope_note")
    if isinstance(scope_note, str) and scope_note.strip():
        lines.append(f"      scope_note : {scope_note.strip()}")
    assumptions = r.get("assumptions")
    if isinstance(assumptions, str) and assumptions.strip():
        lines.append(f"      assumptions: {assumptions.strip()}")
    elif isinstance(assumptions, (list, tuple)) and assumptions:
        lines.append(f"      assumptions: {'; '.join(str(a).strip() for a in assumptions if str(a).strip())}")
    obligs = r.get("transfer_obligations")
    if isinstance(obligs, (list, tuple)) and obligs:
        lines.append("      transfer_obligations:")
        for idx, ob in enumerate(obligs, start=1):
            lines.append(f"        ({idx}) {ob}")
    row_notes = r.get("notes")
    if isinstance(row_notes, str) and row_notes.strip():
        lines.append(f"      notes      : {row_notes.strip()}")


def _format_human_report(rec: Dict[str, Any]) -> str:
    lines = [
        f"Preset / Query ID : {rec['preset_id']}  (schema v{rec['schema_version']})",
        f"Problem Family    : {rec['problem_family']}",
        f"Label             : {rec['label']}",
        f"Input Model       : {rec['input_model']}",
        f"Applicability     : {rec['applicability_status'].upper()}",
        f"Scope             : {rec['applicability_scope']}",
        f"Reason            : {rec['applicability_reason']}",
        f"Dominant Routine  : {rec['dominant_subroutine']}",
        "",
        "Estimates (all values in base-2 log_2; classical ops never max()-merged into quantum gates):",
    ]
    ests = rec["estimates"]
    if ests["complete_proved"]:
        lines.append("  Complete Proved / Cited End-to-End Upper Bounds (direction <=):")
        for r in ests["complete_proved"]:
            cp = f", copies_log2 <= {r['copies_log2']}" if r.get("copies_log2") is not None else ""
            lines.append(
                f"    - {r['evidence']} {r['label']}: <= {r['value']} {r['unit']}{cp} "
                f"[scaling={r['scaling_in_n']} ({r['scaling_parameter']}); inner={r['inner_subroutine_cost']}]"
            )
            _append_row_caveats(lines, r)
    else:
        lines.append("  Complete Proved / Cited End-to-End Upper Bounds: (none)")

    withheld = ests.get("withheld_pending_transfer", [])
    if withheld:
        lines.append("  Subroutine Bounds Withheld Pending Consumer Transfer / Lift Proof (direction <=):")
        for r in withheld:
            ev_disp = r.get("evidence_status") or r["evidence_tag"]
            cp = f", copies_log2 <= {r['copies_log2']}" if r.get("copies_log2") is not None else ""
            lines.append(
                f"    - {ev_disp} {r['label']}: <= {r['value']} {r['unit']}{cp} "
                f"[scaling={r['scaling_in_n']} ({r['scaling_parameter']}); inner={r['inner_subroutine_cost']}]"
            )
            _append_row_caveats(lines, r)

    if ests["complete_heuristic"]:
        lines.append("  Complete Buildable Heuristic Estimates (real O_N unconditional vs. [Heuristic + Conditional CM lift]):")
        for r in ests["complete_heuristic"]:
            cp = f", copies_log2 ~= {r['copies_log2']}" if r.get("copies_log2") is not None else ""
            cls_op = (
                f", inner_classical_ops_log2 ~= {r['inner_classical_ops_log2']}"
                if r.get("inner_classical_ops_log2") is not None
                else ""
            )
            lines.append(
                f"    - {r['evidence']} {r['label']}: ~= {r['value']} {r['unit']}{cp}{cls_op} "
                f"[scaling={r['scaling_in_n']} ({r['scaling_parameter']}); inner={r['inner_subroutine_cost']}]"
            )
            _append_row_caveats(lines, r)
    else:
        lines.append("  Complete Buildable Heuristic Estimates: (none)")

    if ests["bkz_baselines"]:
        lines.append("  Heuristic BKZ / Classical Baselines:")
        for r in ests["bkz_baselines"]:
            lines.append(
                f"    - {r['evidence']} {r['label']}: ~= {r['value']} {r['unit']} "
                f"[scaling={r['scaling_in_n']} ({r['scaling_parameter']})]"
            )
            _append_row_caveats(lines, r)

    sweep = rec.get("parameters", {}).get("bkz_beta_sweep")
    if isinstance(sweep, list) and sweep:
        lines.append("")
        lines.append("  Section 22 [CN11] BKZ-beta Quantum vs. Classical Tradeoff Sweep:")
        for pt in sweep:
            lines.append(
                f"    * beta={pt.get('bkz_beta')}: quantum_gates_log2 ~= {pt.get('value')} "
                f"(inner classical ops/visit ~= 2^{pt.get('inner_classical_ops_per_visit_log2')}, "
                f"total classical ops ~= 2^{pt.get('inner_classical_ops_log2')})"
            )

    lines.extend([
        "",
        f"Comparison        : {rec['comparison_summary']}",
        f"Paper Anchor      : {rec.get('paper_anchor_pointer', PAPER_ANCHOR_POINTER)}",
        f"Algebraic pitfalls: {rec['monotone_lower_bounds_pointer']}",
        f"Potential improvements: {rec['open_problems_pointer']}",
    ])
    if rec["notes"]:
        lines.append("Notes:")
        for n_item in rec["notes"]:
            lines.append(f"  * {n_item}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate applicability and concrete log2 gate bounds for quasi-polynomial quantum lattice algorithms."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-presets", action="store_true", help="List catalogue entries and published aliases")
    group.add_argument("--preset", type=str, help="Evaluate a built-in preset ID (or alias)")
    group.add_argument("--custom", type=str, help="Evaluate a custom JSON query object")
    group.add_argument("--spec", type=str, help="Evaluate a custom JSON query specification (emits JSON by default)")
    parser.add_argument("--beta", type=int, default=None, help="Optional Section 22 [CN11] BKZ blocksize beta >= 50")
    parser.add_argument("--show-beta-sweep", action="store_true", help="Include full [CN11] BKZ-beta tradeoff curve")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON (schema_version 1.0)")
    args = parser.parse_args(argv)

    if args.beta is not None:
        _require(args.beta >= 50, f"--beta must be >= 50, got {args.beta}")

    if args.list_presets:
        catalog = load_presets_catalog()
        anchor = load_paper_anchor()
        if args.json:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "paper_anchor": anchor,
                "presets": catalog["presets"],
                "aliases": catalog.get("aliases", {}),
                "dynamic_patterns": [
                    "fhe-rlwe-cic2025-<128|192|256>-<1024..131072>-<ternary|gaussian> (all 44 Bossuat et al. CiC 2025 Table 5.2 sets)"
                ],
            }
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            print(f"Available Presets ({len(catalog['presets'])} preset IDs + {len(catalog.get('aliases', {}))} aliases):")
            for item in catalog["presets"]:
                print(f"  {item['preset_id']:38s} [{item['problem_family']:16s}] {item['label']}")
            if catalog.get("aliases"):
                print("\nAliases:")
                for k_al, v_al in sorted(catalog["aliases"].items()):
                    print(f"  {k_al:38s} -> {v_al}")
            print("\nDynamic Pattern:")
            print("  fhe-rlwe-cic2025-<128|192|256>-<N>-<ternary|gaussian>  (all 44 Bossuat et al. CiC 2025 Table 5.2 sets)")
        return 0

    if args.preset is not None:
        rec = evaluate_preset(args.preset, bkz_beta=args.beta, show_beta_sweep=args.show_beta_sweep)
    else:
        custom_str = args.custom if args.custom is not None else args.spec
        try:
            raw_obj = json.loads(custom_str)
        except ValueError as exc:
            rec = _make_inapplicable_or_unknown(
                {"preset_id": "custom", "problem_family": "unknown", "parameters": {}},
                status="unknown",
                scope="Evaluator CLI JSON query specification parser",
                reason=f"Invalid or oversized JSON query specification: {exc}",
            )
        else:
            if not isinstance(raw_obj, dict):
                rec = _make_inapplicable_or_unknown(
                    {"preset_id": "custom", "problem_family": "unknown", "parameters": {}},
                    status="unknown",
                    scope="Evaluator CLI JSON query specification parser",
                    reason=f"--custom/--spec argument must decode to a JSON object, got {type(raw_obj).__name__}.",
                )
            else:
                raw_obj.setdefault("preset_id", "custom")
                if args.beta is not None or args.show_beta_sweep:
                    has_p_dict = isinstance(raw_obj.get("parameters"), dict)
                    p_sub = dict(raw_obj["parameters"]) if has_p_dict else {}
                    if args.beta is not None:
                        if raw_obj.get("beta") is None and raw_obj.get("bkz_beta") is None:
                            raw_obj["beta"] = int(args.beta)
                        elif has_p_dict and p_sub.get("beta") is None and p_sub.get("bkz_beta") is None:
                            p_sub["beta"] = int(args.beta)
                            raw_obj["parameters"] = p_sub
                        else:
                            # Both top-level and parameters already carry beta/bkz_beta; check if any differs from CLI --beta:
                            raw_obj.setdefault("_cli_beta_check", int(args.beta))
                            if raw_obj.get("beta") != int(args.beta):
                                p_sub["bkz_beta"] = int(args.beta)
                                raw_obj["parameters"] = p_sub
                    if args.show_beta_sweep:
                        if raw_obj.get("show_beta_sweep") is None:
                            raw_obj["show_beta_sweep"] = True
                        elif has_p_dict and p_sub.get("show_beta_sweep") is None:
                            p_sub["show_beta_sweep"] = True
                            raw_obj["parameters"] = p_sub
                        elif raw_obj.get("show_beta_sweep") is not True:
                            p_sub["show_beta_sweep"] = True
                            raw_obj["parameters"] = p_sub
                rec = evaluate_spec(raw_obj)

    if args.json or args.spec is not None:
        print(json.dumps(rec, indent=2, allow_nan=False))
    else:
        print(_format_human_report(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
