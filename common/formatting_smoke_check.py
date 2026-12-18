"""Cross-platform formatting smoke check.

Dependencies: this loads the shared numfmt helper, which imports mpmath, so it
is NOT standard-library only.

Run the same command on each machine from the repository root and compare the two JSON files:

    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python3 -I -B -O common/formatting_smoke_check.py

Compare the formatting-smoke-check/2 reports in three steps.

  * "must_match_across_platforms" must agree exactly. Investigate any
    discrepancy in these values or in the formatter self-check.

  * "expected_to_match_but_library_dependent" contains renderings of platform
    math library results. If a rendering differs, compare the inputs before
    drawing a conclusion about the formatter.

  * "may_differ_across_platforms" includes the original doubles in "raw_hex".
    Last-bit differences can originate in the platform math library.

Use "platform_for_the_record" to identify the two environments.

Runs under python3 -I -B -O: no assert statements, no while loops, 7-bit
ASCII, with mpmath as the external dependency.
"""

import importlib.util
import json
import math
import os
import platform
import sys


def _load_sibling(filename, module_name):
    """Load a helper next to this file.

    Under python3 -I the script directory and the working directory are both
    absent from sys.path, so a plain import of a sibling cannot work. Deriving
    the path from __file__ works, and has the further advantage of not caring
    what the working directory is.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load " + path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


nf = _load_sibling("numfmt.py", "_common_numfmt")


# Which of the values below come out of the platform math library.
#
# Their renderings are EXPECTED to agree across platforms at twelve
# significant figures, and in practice they do, but that is not an invariant:
# Apple's libm and glibc may return different doubles for these functions, and
# a double near a decimal rounding boundary then renders differently. Grouping
# them with the exact values under a heading saying they must match would be
# claiming an invariant this file cannot enforce. The remaining values are
# deterministic: mpmath at a fixed precision, IEEE-754 arithmetic, and sqrt,
# which IEEE-754 requires to be correctly rounded.
LIBM_DEPENDENT = frozenset((
    "lgamma_1234_5", "lgamma_131072", "exp_12_345", "exp_minus_7",
    "pow_1_01082_600",
))


def _sensitive_values():
    """Values exercising the platform math library functions that differ."""
    out = []
    out.append(("ln_1234_5", nf.ln_mp("1234.5")))
    out.append(("ln_2", nf.ln_mp(2)))
    out.append(("log2_3329", nf.log2_mp(3329)))
    out.append(("log2_8380417", nf.log2_mp(8380417)))
    out.append(("lgamma_1234_5", math.lgamma(1234.5)))
    out.append(("lgamma_131072", math.lgamma(131072.0)))
    out.append(("exp_12_345", math.exp(12.345)))
    out.append(("exp_minus_7", math.exp(-7.0)))
    out.append(("pow_1_01082_600", math.pow(1.01082, 600.0)))
    out.append(("sqrt_2", math.sqrt(2.0)))
    out.append(("inner_sieve_exponent_N256_l6", 0.292 * 256.0 * 6.0 + 16.0))
    out.append(("inner_sieve_exponent_N131072_l3", 0.292 * 131072.0 * 3.0 + 16.0))
    out.append(("sum_of_many_lns", sum(nf.ln_mp(k) for k in range(2, 2001))))
    return out


def main():
    values = _sensitive_values()
    raw_hex = {}
    rendered_upper = {}
    rendered_lower = {}
    rendered_estimate = {}
    for name, value in values:
        raw_hex[name] = float(value).hex()
        rendered_upper[name] = nf.fmt_upper_str(value, 12)
        rendered_lower[name] = nf.fmt_lower_str(value, 12)
        rendered_estimate[name] = nf.fmt_est_str(value, 12)

    def _split(rendered, libm):
        return {k: v for k, v in rendered.items()
                if (k in LIBM_DEPENDENT) == libm}

    report = {
        "schema": "formatting-smoke-check/2",
        "must_match_across_platforms": {
            "rendered_upper_12sf": _split(rendered_upper, False),
            "rendered_lower_12sf": _split(rendered_lower, False),
            "rendered_estimate_12sf": _split(rendered_estimate, False),
            "numfmt_self_check": dict(nf.self_check()),
        },
        "expected_to_match_but_library_dependent": {
            "why": (
                "These inputs come from the platform math library, which may "
                "return different doubles on different systems. Their "
                "renderings agree at twelve significant figures in practice, "
                "and a disagreement here is a finding about the platform "
                "rather than about the formatter, so they are reported apart "
                "from the values whose agreement this file can guarantee."
            ),
            "rendered_upper_12sf": _split(rendered_upper, True),
            "rendered_lower_12sf": _split(rendered_lower, True),
            "rendered_estimate_12sf": _split(rendered_estimate, True),
        },
        "may_differ_across_platforms": {
            "raw_hex": raw_hex,
        },
        "platform_for_the_record": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "float_repr_style": sys.float_repr_style,
        },
    }
    sys.stdout.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
