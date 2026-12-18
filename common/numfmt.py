"""Shared logarithm and directed-rounding helpers for the release tree.

Logarithms are always spelled out: log2_mp for the base-2 logarithm, ln_mp for
the natural one. This file never writes either abbreviation bare. The paper
uses the three-letter form for the base-2 logarithm and "ln" for the natural
one, so a reader comparing a formula here against the paper is seeing the same
mathematics in unambiguous symbols. Logarithms go through mpmath rather than
the C math library, so a platform's last-digit differences never enter a
computation.

Rendering is keyed to each estimate's own direction, because rounding a number
to fewer digits moves it, and a proved upper bound rounded to nearest can move
DOWN and stop being an upper bound:

    fmt_upper   for direction "<="        rounds toward +infinity
    fmt_lower   for direction ">="        rounds toward -infinity
    fmt_est     for direction "estimate"  rounds to nearest, ties to even

ROUND_CEILING and ROUND_FLOOR go toward +infinity and -infinity, unlike
ROUND_UP and ROUND_DOWN which go away from and toward zero. For a negative
value only the former keeps a bound valid.

For an mpmath interval, fmt_upper reports the upper endpoint .b and fmt_lower
the lower endpoint .a, so a certified enclosure is never displayed by its
midpoint.

HOW THE BOUND DIRECTIONS ARE MADE EXACT

The two bound directions carry a soundness obligation, so they avoid floating
point and fixed-precision decimal arithmetic entirely:

  * the input is converted to an exact Fraction. An mpmath mpf is a dyadic
    rational, so its mantissa and exponent give its value exactly, with no
    reference to any working precision. A Python float likewise converts
    exactly. Anything that cannot be converted exactly is refused rather than
    silently rounded.
  * the decimal exponent is found by comparing digit counts and then settling
    the remaining ambiguity with two exact comparisons, so no search loop is
    needed.
  * the rounding itself is integer division: floor division gives the floor,
    and negated floor division gives the ceiling. Both are exact for integers
    of any size.
  * the returned float is then checked against the exact input Fraction, and
    nudged by one representable step if the conversion to float landed on the
    wrong side. If it still fails, the function raises rather than returning a
    number that breaks its own bound.

Two things this costs care. Recasting the input to an mpf under a fixed
working context before the directed rounding would round it first, and the
directed step would then act on the already-rounded value: for an input
carrying more precision than the context, such as 1 + 2^-400, that returns
1.0000000 as an upper bound for a number strictly greater than 1. And a
verification step that compares the result against the rounded intermediate
rather than against the true input cannot see that happen. So nothing here is
rounded before the directed step, and the check is against the exact input.

fmt_est has no soundness obligation, so it stays on a decimal path.

A NOTE FOR THE HYGIENE GATE

mpmath's interval context provides only the three-letter natural-logarithm
name, with no two-letter or "ln" alias, so iv_ln and iv_log2 below must call it
by that name. This file is therefore the one place in the tree where that token
appears as a dotted attribute, and it exists precisely so that no other file
needs to call it. A gate banning the bare token should exempt dotted attribute
access, or exempt this file by name.

Runs under python3 -I -B -O: no assert statements, no while loops, 7-bit ASCII.
"""

import decimal
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction

import mpmath

# Deliberately NO module-level precision assignment here.
#
# This file is imported by every module, so setting mpmath's process-wide
# precision at import changed the precision of whatever imported it, including
# for a caller that only wanted to format a number. Each function below that
# needs precision takes it with mpmath.workdps, and the directed-rounding paths
# are exact over Fraction regardless of the ambient setting. A standalone
# script sets its own precision at its own top level.

WORK_DPS = 90
DECIMAL_PREC = 120
MAX_SIG_DIGITS = 60

DIRECTION_UPPER = "<="
DIRECTION_LOWER = ">="
DIRECTION_ESTIMATE = "estimate"


class _at_work_dps(object):
    """Both mpmath contexts at WORK_DPS, restored on exit.

    mpmath.workdps sets mp.dps only, which would leave the interval helpers
    below running at whatever iv.dps the caller happens to have rather than at
    WORK_DPS. Outward rounding would keep every result a valid enclosure, but
    the intervals would be wider than this file documents and their width
    would depend on the caller, so both contexts are set together here.
    """

    def __enter__(self):
        self._saved = (mpmath.mp.dps, mpmath.iv.dps)
        mpmath.mp.dps, mpmath.iv.dps = WORK_DPS, WORK_DPS
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        mpmath.mp.dps, mpmath.iv.dps = self._saved
        return False


def ln_mp(x):
    """Natural logarithm at WORK_DPS digits."""
    with _at_work_dps():
        return mpmath.ln(mpmath.mpf(x))


def log2_mp(x):
    """Base-2 logarithm at WORK_DPS digits."""
    with _at_work_dps():
        return mpmath.ln(mpmath.mpf(x)) / mpmath.ln(2)


def iv_ln(x):
    """Natural logarithm as an outward-rounded interval."""
    with _at_work_dps():
        return mpmath.iv.log(mpmath.iv.mpf(x))


def iv_log2(x):
    """Base-2 logarithm as an outward-rounded interval."""
    with _at_work_dps():
        return mpmath.iv.log(mpmath.iv.mpf(x)) / mpmath.iv.log(2)


def _check_sig_digits(sig_digits):
    if not isinstance(sig_digits, int):
        raise TypeError("sig_digits must be an int, got " + repr(sig_digits))
    if sig_digits < 1 or sig_digits > MAX_SIG_DIGITS:
        raise ValueError(
            "sig_digits must lie in 1.." + str(MAX_SIG_DIGITS) + ", got " + repr(sig_digits)
        )
    return sig_digits


def _fraction_from_raw(raw):
    """Exact Fraction from an mpmath raw mpf tuple (sign, mantissa, exponent, bc)."""
    # Coerce to plain int. When mpmath runs on its gmpy backend, which is the
    # default wherever gmpy2 is installed, these components arrive as
    # gmpy2.mpz. That type propagates through Fraction into the numerator and
    # denominator, and Decimal refuses to convert it, so the formatter would
    # raise TypeError on a machine that merely happens to have gmpy2 present.
    # int() is exact on mpz, so this changes no value on any backend.
    sign, man, exp = int(raw[0]), int(raw[1]), int(raw[2])
    if man == 0:
        if exp != 0:
            raise ValueError("cannot render a non-finite value: " + repr(raw))
        return Fraction(0)
    value = Fraction(man) * (Fraction(2) ** exp)
    return -value if sign else value


def exact_fraction(val):
    """Convert val to an exact Fraction, or refuse.

    No working precision is consulted, so no input is rounded on the way in.
    """
    if isinstance(val, bool):
        # True is an int in Python, so without this fmt_upper(True) would
        # return 1.0 as though a bound had been rendered for a quantity.
        raise TypeError("a bool is not a quantity: " + repr(val))
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            raise ValueError("cannot render a non-finite value: " + repr(val))
        return Fraction(val)
    if isinstance(val, Decimal):
        return Fraction(val)
    if isinstance(val, str):
        return Fraction(Decimal(val))
    if isinstance(val, tuple) and len(val) == 4:
        return _fraction_from_raw(val)
    interval = getattr(val, "_mpi_", None)
    if interval is not None:
        low = _fraction_from_raw(interval[0])
        high = _fraction_from_raw(interval[1])
        if low != high:
            raise ValueError(
                "exact_fraction needs a single value; got a non-degenerate interval. "
                "Take .a or .b first."
            )
        return low
    raw = getattr(val, "_mpf_", None)
    if raw is not None:
        if mpmath.isnan(val) or mpmath.isinf(val):
            raise ValueError("cannot render a non-finite value: " + repr(val))
        return _fraction_from_raw(raw)
    raise TypeError(
        "cannot convert " + repr(type(val)) + " to an exact Fraction; pass an mpf, "
        "float, int, Decimal, Fraction or decimal string"
    )


def _decimal_exponent(frac):
    """Largest e with 10**e <= abs(frac), by digit counts plus two comparisons."""
    magnitude = frac if frac > 0 else -frac
    numerator_digits = len(str(magnitude.numerator))
    denominator_digits = len(str(magnitude.denominator))
    estimate = numerator_digits - denominator_digits
    # abs(frac) lies in [10**(estimate-1), 10**(estimate+1)), so e is estimate-1
    # or estimate. Two exact comparisons settle it; no loop is needed.
    if magnitude >= Fraction(10) ** estimate:
        return estimate
    return estimate - 1


def _round_fraction_directed(frac, sig_digits, toward_positive):
    """Round frac to sig_digits significant figures, exactly, by integer division.

    Returns (coefficient, exponent) with value coefficient * 10**exponent.
    """
    if frac == 0:
        return 0, 0
    exponent = _decimal_exponent(frac) - (sig_digits - 1)
    scaled = frac / (Fraction(10) ** exponent)
    numerator, denominator = scaled.numerator, scaled.denominator
    if toward_positive:
        coefficient = -((-numerator) // denominator)
    else:
        coefficient = numerator // denominator
    return coefficient, exponent


def _round_fraction_nearest_even(frac, sig_digits):
    """Round frac to sig_digits significant figures, exactly, nearest-even.

    A fixed-precision Decimal intermediate would round away any perturbation
    below its own precision BEFORE applying the nearest rule, so a value just
    above a tie comes back as the tie resolved the wrong way:
    1.25 + 10^-150 at two significant figures gives 1.2, where the nearest
    two-digit value is 1.3. Integer quotient and remainder against half the
    divisor decides it exactly at any size of input, the same way the directed
    paths above are exact.

    Returns (coefficient, exponent) with value coefficient * 10**exponent.
    """
    if frac == 0:
        return 0, 0
    negative = frac < 0
    if negative:
        frac = -frac
    exponent = _decimal_exponent(frac) - (sig_digits - 1)
    scaled = frac / (Fraction(10) ** exponent)
    coefficient, remainder = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * remainder
    if twice > scaled.denominator:
        coefficient += 1
    elif twice == scaled.denominator and coefficient % 2:
        coefficient += 1
    if negative:
        coefficient = -coefficient
    return coefficient, exponent


def _format_coefficient(coefficient, exponent):
    """Plain decimal string for coefficient * 10**exponent."""
    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        return str(Decimal(coefficient).scaleb(exponent))


def _directed_float(frac, sig_digits, toward_positive):
    """Float at sig_digits significant figures, verified against the exact input."""
    coefficient, exponent = _round_fraction_directed(frac, sig_digits, toward_positive)
    rounded = Fraction(coefficient) * (Fraction(10) ** exponent)
    try:
        as_float = float(rounded)
    except OverflowError:
        raise RuntimeError(
            "value is outside the range of a float; use fmt_upper_str or "
            "fmt_lower_str, which have no range limit"
        ) from None
    if as_float in (float("inf"), float("-inf")):
        raise RuntimeError(
            "value is outside the range of a float; use fmt_upper_str or "
            "fmt_lower_str, which have no range limit"
        )
    # float() rounds to nearest, which can cross back over the input. One
    # representable step in the required direction is enough to recover; if it
    # is not, refuse rather than return a number that breaks its own bound.
    if toward_positive and Fraction(as_float) < frac:
        as_float = _next_float(as_float, True)
    if (not toward_positive) and Fraction(as_float) > frac:
        as_float = _next_float(as_float, False)
    if toward_positive and Fraction(as_float) < frac:
        raise RuntimeError("cannot render an upper bound for " + str(frac))
    if (not toward_positive) and Fraction(as_float) > frac:
        raise RuntimeError("cannot render a lower bound for " + str(frac))
    return as_float


def _next_float(value, toward_positive):
    target = float("inf") if toward_positive else float("-inf")
    import math

    return math.nextafter(value, target)


def _endpoint_upper(iv_or_mpf):
    interval = getattr(iv_or_mpf, "_mpi_", None)
    if interval is not None:
        return interval[1]
    return iv_or_mpf


def _endpoint_lower(iv_or_mpf):
    interval = getattr(iv_or_mpf, "_mpi_", None)
    if interval is not None:
        return interval[0]
    return iv_or_mpf


def _endpoint_mid(val):
    return val.mid if hasattr(val, "mid") else val


# IMPORTANT, on the difference between the float and string interfaces.
#
# The directed guarantee of fmt_upper and fmt_lower holds for the float object
# they return. It does NOT automatically survive decimal serialization, because
# the shortest decimal that round-trips a float can fall on the wrong side of
# the original value. Concretely, for
#
#     x = 3602879701896397 / 36028797018963968
#
# fmt_upper(x, 17) returns a float whose JSON form is 0.1, and 0.1 read as an
# exact decimal is strictly BELOW x, so the upper bound is lost. The string
# interface returns 0.10000000000000001, which is above x as written.
#
# So: for any value that is published as a certificate, or compared as an exact
# decimal, use fmt_upper_str / fmt_lower_str and keep the token. Use the float
# interface only where the consumer stays in binary floating point. This is a
# property of decimal serialization, not a defect in the rounding.


def fmt_upper(iv_or_mpf, sig_digits=8):
    """Ceiling-rounded display value for a proved upper bound (direction <=)."""
    _check_sig_digits(sig_digits)
    frac = exact_fraction(_endpoint_upper(iv_or_mpf))
    if frac == 0:
        return 0.0
    return _directed_float(frac, sig_digits, True)


def fmt_lower(iv_or_mpf, sig_digits=8):
    """Floor-rounded display value for a proved lower bound (direction >=)."""
    _check_sig_digits(sig_digits)
    frac = exact_fraction(_endpoint_lower(iv_or_mpf))
    if frac == 0:
        return 0.0
    return _directed_float(frac, sig_digits, False)


def fmt_upper_str(iv_or_mpf, sig_digits=8):
    """Exact decimal string of a proved upper bound."""
    _check_sig_digits(sig_digits)
    frac = exact_fraction(_endpoint_upper(iv_or_mpf))
    if frac == 0:
        return "0"
    return _format_coefficient(*_round_fraction_directed(frac, sig_digits, True))


def fmt_lower_str(iv_or_mpf, sig_digits=8):
    """Exact decimal string of a proved lower bound."""
    _check_sig_digits(sig_digits)
    frac = exact_fraction(_endpoint_lower(iv_or_mpf))
    if frac == 0:
        return "0"
    return _format_coefficient(*_round_fraction_directed(frac, sig_digits, False))


def _est_decimal(val, sig_digits):
    _check_sig_digits(sig_digits)
    frac = exact_fraction(_endpoint_mid(val))
    if frac == 0:
        return Decimal(0)
    coefficient, exponent = _round_fraction_nearest_even(frac, sig_digits)
    # Built from the exact integer pair rather than through a context, so no
    # precision limit applies between the rounding and the result.
    return Decimal("%de%d" % (coefficient, exponent))


def fmt_est(val, sig_digits=7):
    """Nearest-rounded display value for a heuristic estimate."""
    return float(_est_decimal(val, sig_digits))


def fmt_est_str(val, sig_digits=7):
    """Exact decimal string of a heuristic estimate."""
    return str(_est_decimal(val, sig_digits))


def self_check():
    """Deterministic checks a caller can fold into its own output."""
    out = []
    third = mpmath.mpf(1) / 3
    out.append(("upper_rounds_up", fmt_upper_str(third, 4)))
    out.append(("lower_rounds_down", fmt_lower_str(third, 4)))
    out.append(("estimate_rounds_near", fmt_est_str(third, 4)))
    out.append(("upper_of_negative", fmt_upper_str(-third, 4)))
    out.append(("lower_of_negative", fmt_lower_str(-third, 4)))
    out.append(("zero", fmt_upper_str(mpmath.mpf(0), 4)))
    out.append(("interval_upper_endpoint", fmt_upper_str(mpmath.iv.mpf([1, 2]), 4)))
    out.append(("interval_lower_endpoint", fmt_lower_str(mpmath.iv.mpf([1, 2]), 4)))
    out.append(("log2_3329_upper", fmt_upper_str(iv_log2(3329), 12)))
    out.append(("log2_3329_lower", fmt_lower_str(iv_log2(3329), 12)))
    out.append(("ln_1234_5", fmt_est_str(ln_mp("1234.5"), 12)))
    out.append(("sig_digits_above_double_precision", fmt_upper_str(third, 40)))
    # An input carrying far more precision than any working context must
    # still round outward rather than collapse onto the nearest value.
    tiny_above_one = Fraction(2 ** 400 + 1, 2 ** 400)
    tiny_below_one = Fraction(2 ** 400 - 1, 2 ** 400)
    out.append(("upper_of_one_plus_2_to_minus_400", fmt_upper_str(tiny_above_one, 8)))
    out.append(("lower_of_one_minus_2_to_minus_400", fmt_lower_str(tiny_below_one, 8)))
    return out
