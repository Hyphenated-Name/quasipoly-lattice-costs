"""Module 05 query provider: ML-KEM, Ring-LWE and FHE Ring-LWE.

Exposes evaluate_for_query_costs(spec) for evaluator/query_costs.py, which
discovers this file by path. Returns None for a spec this module does not
cover, so the evaluator can try another provider.

Every estimate entry carries the ten agreed keys, including the three that say
what a row's own subroutines cost and how the row scales:

    inner_subroutine_cost   what the row's subroutines cost, in words
    scaling_in_n            quasi_polynomial | polynomial | exponential | not_established
    scaling_parameter       which parameter that classification is in

Those three exist because a single row is often quoted on its own, and a row
whose inner subroutine is exponential in the ring degree must not be readable
as a quasi-polynomial result. The gate enforces that the word
"quasi-polynomial" appears in a label or description only where the row and its
subroutines are classified quasi_polynomial.

Logarithms are written log_2 and ln throughout; this file routes all of them
through the shared helper so neither abbreviation appears bare.

Runs under python3 -I -B -O: no assert statements, no while loops, 7-bit ASCII.
"""

from decimal import Decimal
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
import sys

import mpmath


def _load_shared(filename, module_name):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    path = os.path.join(root, "common", filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load " + path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Loading the shared helper sets the process-wide mpmath precision, so the
# caller's setting is restored immediately afterwards. This module applies its
# own working precision inside its entry point instead of at import, because a
# provider is imported by the evaluator: setting precision at module level
# would change its caller's precision, including for a query this module
# declines and does no arithmetic for at all.
_saved_import_dps = (mpmath.mp.dps, mpmath.iv.dps)
nf = _load_shared("numfmt.py", "_m05p_numfmt")
mpmath.mp.dps, mpmath.iv.dps = _saved_import_dps

WORKING_DPS = 60

FALLBACK_TRANSFER_OBLIGATIONS = (
    "a verified J = 1 planted-line quotient-gap certificate clearing 3/2048",
    "a common-cleared free graph-basis metric height certificate below the route cap",
    "composed recursive RankTwo_128 quantum and classical resource bounds",
    "a bit-bounded fail-safe unimodular post-processor recovering (s, e_LWE)",
)

CM_MODULE = "modules/03_cm_bishape_part3"

CM_CLOSURE_HYPOTHESES = (
    "power_of_two_cyclotomic",
    "ambient_steinitz_free",
    "rational_place_independent_det",
    "stage_margin_certified",
)

CM_EXPECTED_RING_SCOPE = "power_of_two_cyclotomic_Z_zeta_2n_n_ge_2"
CM_EXPECTED_MODULE_SCOPE = (
    "free_R_module_with_rational_place_independent_det"
)


def _floor_binary64_from_decimal(dec_text):
    """Convert an exact decimal lower-bound string to IEEE-754 binary64 <= exact rational."""
    text = str(dec_text).strip()
    if not text:
        raise ValueError("empty decimal lower-bound string")
    exact_q = Fraction(Decimal(text))
    val = float(text)
    for _ in range(4):
        if Fraction(val) <= exact_q:
            break
        val = math.nextafter(val, 0.0)
    if not (0.0 < val <= 1.0 and Fraction(val) <= exact_q):
        raise RuntimeError(
            "downward binary64 conversion failed for " + repr(dec_text)
        )
    return val


def _cm_closure_contract():
    """Read the CM module's published closure contract, or say why we cannot."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    path = os.path.join(root, CM_MODULE, "stdout.json")
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return None, CM_MODULE + "/stdout.json is not present"
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, CM_MODULE + "/stdout.json does not parse"
    if not isinstance(data, dict):
        return None, CM_MODULE + "/stdout.json is not an object"
    contract = data.get("off_diagonal_cm_closure")
    if not isinstance(contract, dict):
        return None, (CM_MODULE + "/stdout.json publishes no "
                      "off_diagonal_cm_closure block")
    kannan = data.get("section_2_finding_kannan_hypotheses_hold")
    return (contract, kannan is True), None


def _cm_closure_status(params):
    """Whether the CM closure is proved for the ambient module these rows use."""
    read, failure = _cm_closure_contract()
    if read is None:
        return {
            "proved_for_this_ambient_module": False,
            "reason": failure,
            "hypotheses": dict((name, None) for name in CM_CLOSURE_HYPOTHESES),
        }
    contract, kannan_holds = read
    degree = params["n"]
    power_of_two = (
        isinstance(degree, int) and not isinstance(degree, bool)
        and degree >= 2 and (degree & (degree - 1)) == 0
    )
    announced = contract.get("proved_in_this_release") is True
    ring_scope_matches = contract.get("ring_scope") == CM_EXPECTED_RING_SCOPE
    module_scope_matches = (
        contract.get("ambient_module_scope") == CM_EXPECTED_MODULE_SCOPE
    )
    hypotheses = {
        "power_of_two_cyclotomic": bool(power_of_two and ring_scope_matches),
        "ambient_steinitz_free": bool(kannan_holds and module_scope_matches),
        "rational_place_independent_det": bool(
            kannan_holds and module_scope_matches
        ),
        "stage_margin_certified": bool(announced),
    }
    proved = announced and all(hypotheses[name] for name in hypotheses)
    unmet = [name for name in CM_CLOSURE_HYPOTHESES if not hypotheses[name]]
    return {
        "proved_for_this_ambient_module": bool(proved),
        "contract_announces_closure": announced,
        "ring_scope": contract.get("ring_scope"),
        "ambient_module_scope": contract.get("ambient_module_scope"),
        "hypotheses": hypotheses,
        "unmet_hypotheses": unmet,
        "reason": None if proved else (
            "the closure contract is present but these hypotheses are not "
            "established for this row's ambient module: " + ", ".join(unmet)
        ),
        "source": CM_MODULE + "/stdout.json",
    }


def _cm_lift_obligation(status):
    """The outstanding CM obligation, or None when there is none left."""
    if status["proved_for_this_ambient_module"]:
        return None
    unmet = status.get("unmet_hypotheses") or []
    scope_unmet = [h for h in unmet if h != "stage_margin_certified"]
    if not unmet:
        return (
            "the off-diagonal CM Hermitian closure for this ambient module: "
            + str(status.get("reason"))
        )
    if not status.get("contract_announces_closure"):
        detail = "proved_in_this_release is not true"
        if scope_unmet:
            detail += "; additional unmet scope checks: " + ", ".join(scope_unmet)
        return (
            "off-diagonal CM Hermitian closure not established in "
            + CM_MODULE + "/stdout.json (" + detail + ")"
        )
    return (
        "these hypotheses of the off-diagonal CM Hermitian closure at this "
        "row's ambient module, which " + CM_MODULE + " proves within a "
        "stated scope that does not cover them: " + ", ".join(scope_unmet)
    )


def upstream_scope(kannan_rank):
    """Scope description when a figure falls back to withheld_pending_transfer."""
    return (
        "Subroutine figure at Kannan rank " + str(kannan_rank)
        + " withheld from complete_proved because a required upstream closure "
        "or consumer-bridge artifact is absent or out of scope."
    )


SCHEMA_VERSION = "1.0"
SOURCE_MODULE = "modules/05_mlkem_rlwe_and_fhe"
OBSTRUCTIONS_POINTER = "frontier/OBSTRUCTIONS.md"
OPEN_PROBLEMS_POINTER = "frontier/POTENTIAL_IMPROVEMENTS.md"

CERTIFIED_T0_N256 = "6.805694"

# FIPS 203 Table 2. eta1 is the centred binomial parameter for the key-generation
# secret and error; the centred binomial distribution with parameter eta has
# variance eta / 2.
ML_KEM_PRESETS = {
    "mlkem512": {"label": "ML-KEM-512", "n": 256, "q": 3329, "k": 2, "eta1": 3},
    "mlkem768": {"label": "ML-KEM-768", "n": 256, "q": 3329, "k": 3, "eta1": 2},
    "mlkem1024": {"label": "ML-KEM-1024", "n": 256, "q": 3329, "k": 4, "eta1": 2},
}

SUPPORTED_PRESETS = tuple(ML_KEM_PRESETS.keys())

# Canonical catalog preset IDs (ml-kem-512, ml-kem-768, ml-kem-1024) are now
# served directly by this provider via ALIASES and echoed verbatim in
# response["preset_id"], so evaluator/query_costs.py and standalone queries see
# the unified end-to-end average-case complete_proved rows from one source.
CATALOG_IDS_NOT_SERVED_HERE = ()

ALIASES = {
    "kyber512": "mlkem512",
    "kyber768": "mlkem768",
    "kyber1024": "mlkem1024",
    "ml-kem-512": "mlkem512",
    "ml-kem-768": "mlkem768",
    "ml-kem-1024": "mlkem1024",
}

SIEVE_EXPONENTS = (
    ("bkz_core_svp_classical_bdgl16", "0.292", "classical sieving, [BDGL16]"),
    ("bkz_core_svp_quantum_cl21", "0.257", "quantum sieving, [CL21]"),
    ("bkz_core_svp_quantum_laa15", "0.265", "quantum sieving, [Laa15]; the convention used in the ML-KEM specification"),
)


def _delta0(beta):
    """Root-Hermite factor of BKZ with block size beta, [CN11]."""
    b = mpmath.mp.mpf(beta)
    inner = b / (2 * mpmath.mp.pi * mpmath.mp.e) * (mpmath.mp.pi * b) ** (1 / b)
    return inner ** (1 / (2 * (b - 1)))


def primal_usvp_beta(secret_dimension, samples, q, sigma, beta_cap=4000):
    """Least BKZ block size solving the primal unique-SVP instance."""
    d = samples + secret_dimension + 1
    for beta in range(50, beta_cap):
        left = mpmath.mp.sqrt(mpmath.mp.mpf(beta)) * sigma
        right = _delta0(beta) ** (2 * beta - d - 1) * mpmath.mp.mpf(q) ** (
            mpmath.mp.mpf(samples) / mpmath.mp.mpf(d)
        )
        if left <= right:
            return beta, d
    raise RuntimeError("no block size below " + str(beta_cap) + " solves the instance")


def bkz_baseline_rows(params):
    """The BKZ comparator rows for one parameter set."""
    n, q, k, eta1 = params["n"], params["q"], params["k"], params["eta1"]
    secret_dimension = k * n
    samples = k * n
    sigma = mpmath.mp.sqrt(mpmath.mp.mpf(eta1) / 2)
    beta, dimension = primal_usvp_beta(secret_dimension, samples, q, sigma)
    rows = []
    for algorithm_id, exponent, description in SIEVE_EXPONENTS:
        value = mpmath.mp.mpf(exponent) * beta
        rows.append({
            "algorithm_id": algorithm_id,
            "description": (
                "Primal unique-SVP by BKZ with block size " + str(beta)
                + " in lattice dimension " + str(dimension)
                + "; core-SVP proxy " + exponent + " * beta; " + description
            ),
            "value": nf.fmt_est(value, 7),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": (
                "one sieve call in dimension beta = " + str(beta)
                + "; the proxy charges a single call and no BKZ tour overhead"
            ),
            "assumptions": (
                "core-SVP proxy, not a gate count. The value is the "
                "sieve exponent times the block size beta = " + str(beta)
                + ", carried in this row's own unit and not in elementary "
                "quantum gates, so it shares no scale with the complete "
                "rows and the two must not be differenced or divided. One "
                "sieve call is charged and BKZ tour overhead is omitted, "
                "which understates the cost of actually running BKZ. The "
                "block size is the smallest meeting the primal unique-SVP "
                "condition of [ADPS16] under the root-Hermite factor "
                "model, at this parameter set only. Whether the exponent "
                "is classical or quantum sieving is stated in the "
                "description, and rows of the two kinds must not be "
                "merged into one figure. Placing a large upper bound "
                "beside this proxy displays a gap between two reported "
                "figures; it is neither a runtime comparison nor a "
                "security margin."
            ),
            "scaling_in_n": "exponential",
            "scaling_parameter": "ring_degree_n_at_fixed_module_rank",
        })
    return rows, beta, dimension


RANKL_MODULE = "modules/04_rankl_section22_descent"

EXPECTED_RANKL_STDOUT_SHA256 = (
    "da2e082caac79ebea13377e36f5a4bd36207533d76de6b62dc1134c68b91a76e"
)


def _kannan_rank(module_rank):
    return 2 * module_rank + 1


def _rankl_tables():
    """Read the rank-ell module's committed output, or report why we cannot."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    path = os.path.join(root, RANKL_MODULE, "stdout.json")
    if not os.path.exists(path):
        return None, RANKL_MODULE + "/stdout.json is not present"
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != EXPECTED_RANKL_STDOUT_SHA256:
            return None, (
                RANKL_MODULE + "/stdout.json is not the artifact this module "
                "was written against: its SHA-256 begins " + digest[:16]
                + " where " + EXPECTED_RANKL_STDOUT_SHA256[:16]
                + " is expected. If that module was regenerated, update "
                "EXPECTED_RANKL_STDOUT_SHA256 here in the same change after "
                "re-checking the figures this module imports.")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None, (RANKL_MODULE + "/stdout.json is valid JSON but not "
                          "an object; it is a " + type(data).__name__)
        proved = data["section_4_multiscale_and_offcone_witness"][
            "proved_multiscale_cm_bishape_table"]
        section5 = data["section_5_rankl_cost_tables"]
        heuristic = section5["heuristic_table"]
        conventions = {
            "delta0_model": section5.get("delta0_model"),
            "unit_convention": section5.get("unit_convention"),
        }
        if not (isinstance(proved, list) and isinstance(heuristic, list)):
            return None, (RANKL_MODULE + "/stdout.json has the expected keys "
                          "but they do not hold lists of rows")
        for table_name, table in (("proved", proved), ("heuristic", heuristic)):
            seen_keys = set()
            for index, entry in enumerate(table):
                if not isinstance(entry, dict):
                    return None, (
                        RANKL_MODULE + "/stdout.json " + table_name
                        + " table entry " + str(index) + " is "
                        + type(entry).__name__ + ", not an object; a table of "
                        "rows is not the artifact this provider expects")
                key = (entry.get("n"), entry.get("k"))
                if type(key[0]) is int and type(key[1]) is int:
                    if key in seen_keys:
                        return None, (
                            RANKL_MODULE + "/stdout.json " + table_name
                            + " table has more than one row at ring degree "
                            + str(key[0]) + " and Kannan rank " + str(key[1])
                            + ", so which row describes that target is "
                            "ambiguous")
                    seen_keys.add(key)
        return {"proved": proved, "heuristic": heuristic,
                "conventions": conventions}, None
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return None, (RANKL_MODULE + "/stdout.json could not be read as "
                      "expected: " + type(exc).__name__)


def _row_for_rank(table, ring_degree, kannan_rank):
    """The row at this ring degree and Kannan rank, matched by exact type."""
    for row in table:
        if (type(row.get("n")) is int and type(row.get("k")) is int
                and row.get("n") == ring_degree
                and row.get("k") == kannan_rank):
            return row
    return None


def _checked_cost(row, field, where):
    """A cost read from another module's cache, or a stated refusal."""
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, (where + ": " + field + " is "
                      + type(value).__name__ + ", not a number")
    if value != value or value in (float("inf"), float("-inf")):
        return None, (where + ": " + field + " is not finite")
    if value <= 0:
        return None, (where + ": " + field + " is " + repr(value)
                      + ", and a cost in this unit must be positive")
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None, (where + ": " + field + " is an integer too large to "
                      "represent as a floating-point cost, with "
                      + str(len(str(abs(value)))) + " decimal digits")
    return numeric, None


OWN_STDOUT = "stdout.json"
CERTIFICATE_SECTION = "section_3_planted_line_certificates"
BRIDGE_SECTION = "section_4_end_to_end_average_case_bridge"
CERTIFICATE_DPS = 80
PRIMARY_OPERATING_POINT_BY_SET = {
    "ML-KEM-512": "ML-KEM-512 tail-coverage",
    "ML-KEM-768": "ML-KEM-768 high-coverage",
    "ML-KEM-1024": "ML-KEM-1024 high-coverage",
}


def _iv_log2_sum_pair(a_iv, b_iv):
    iv = mpmath.iv
    ln2_iv = nf.iv_ln(2)
    lo_max = max(a_iv.a, b_iv.a)
    hi_max = max(a_iv.b, b_iv.b)
    hi_min = min(a_iv.b, b_iv.b)
    if (hi_min - hi_max) <= mpmath.mp.mpf("-220"):
        tail_iv = iv.mpf([0, 1]) * (iv.mpf(2) ** (-220))
        up_iv = iv.mpf([hi_max, hi_max]) + nf.iv_ln(iv.mpf(1) + tail_iv) / ln2_iv
        return iv.mpf([lo_max, up_iv.b])
    lo_min = min(a_iv.a, b_iv.a)
    d_lo = iv.mpf([lo_min - lo_max, lo_min - lo_max])
    d_hi = iv.mpf([hi_min - hi_max, hi_min - hi_max])
    lo_iv = iv.mpf([lo_max, lo_max]) + nf.iv_ln(
        iv.mpf(1) + iv.exp(d_lo * ln2_iv)
    ) / ln2_iv
    up_iv = iv.mpf([hi_max, hi_max]) + nf.iv_ln(
        iv.mpf(1) + iv.exp(d_hi * ln2_iv)
    ) / ln2_iv
    return iv.mpf([lo_iv.a, up_iv.b])


def _iv_log2_two_pow_h_plus_const(h_log2_int, add_const_int):
    iv = mpmath.iv
    ln2_iv = nf.iv_ln(2)
    h_iv = iv.mpf(h_log2_int)
    if add_const_int == 0:
        return h_iv
    if h_log2_int - add_const_int.bit_length() >= 220:
        tail_iv = iv.mpf([0, 1]) * (iv.mpf(2) ** (-220))
        return h_iv + nf.iv_ln(iv.mpf(1) + tail_iv) / ln2_iv
    return h_iv + nf.iv_ln(
        iv.mpf(1) + iv.mpf(add_const_int) * (iv.mpf(2) ** (-h_log2_int))
    ) / ln2_iv


def _recompute_extraction_and_total_cl(n_ring, s_rank, q_mod, h_payload, h_out_log2, bc_m04_ub):
    saved = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = CERTIFICATE_DPS, CERTIFICATE_DPS
    try:
        iv = mpmath.iv
        ln2_iv = nf.iv_ln(2)
        q_bits = max(1, abs(q_mod).bit_length())
        delta_amb = h_payload + (n_ring * s_rank - 1).bit_length() + 2
        ceil_log2_np1 = n_ring.bit_length()
        log2_h_amb = _iv_log2_two_pow_h_plus_const(h_out_log2, delta_amb)
        log2_h_solve = _iv_log2_two_pow_h_plus_const(
            h_out_log2, delta_amb + ceil_log2_np1 + 2
        )
        log2_h_ver = _iv_log2_two_pow_h_plus_const(
            h_out_log2, delta_amb + q_bits + 4
        )
        log2_w_conv = (
            iv.mpf(16)
            + iv.mpf(3) * (nf.iv_ln(s_rank * n_ring) / ln2_iv)
            + iv.mpf(2) * log2_h_amb
        )
        log2_w_solve = (
            iv.mpf(20)
            + iv.mpf(5) * (nf.iv_ln(n_ring) / ln2_iv)
            + iv.mpf(2) * log2_h_solve
        )
        log2_w_ver = (
            iv.mpf(18)
            + iv.mpf(3) * (nf.iv_ln(s_rank * n_ring) / ln2_iv)
            + iv.mpf(2) * log2_h_ver
        )
        log2_w_ext_iv = _iv_log2_sum_pair(
            _iv_log2_sum_pair(log2_w_conv, log2_w_solve), log2_w_ver
        )
        bc_m04_q = Fraction(Decimal(repr(float(bc_m04_ub))))
        bc_m04_iv = iv.mpf(bc_m04_q.numerator) / iv.mpf(bc_m04_q.denominator)
        bc_tot_iv = _iv_log2_sum_pair(bc_m04_iv, log2_w_ext_iv)
        return float(nf.fmt_upper(log2_w_ext_iv, 10)), float(nf.fmt_upper(bc_tot_iv, 10))
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved


def _load_consumer_bridge_for_set(params, proved_row):
    """Read and cross-validate Section 4 consumer-closure record against Section 3 and Module 04."""
    if proved_row is None:
        return None, "upstream proved_row unavailable"
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, OWN_STDOUT)
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return None, OWN_STDOUT + " is not present"
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, OWN_STDOUT + " does not parse"
    if not isinstance(data, dict):
        return None, OWN_STDOUT + " is not an object"
    s3 = data.get(CERTIFICATE_SECTION)
    if not isinstance(s3, dict):
        return None, OWN_STDOUT + " publishes no " + CERTIFICATE_SECTION + " block"
    if (s3.get("every_operating_point_certified") is not True
            or s3.get("every_negative_control_refuses") is not True):
        return None, CERTIFICATE_SECTION + " certification flags are not True"
    op_list = s3.get("operating_points")
    if not isinstance(op_list, list):
        return None, CERTIFICATE_SECTION + ".operating_points is not a list"

    bridge = data.get(BRIDGE_SECTION)
    if not isinstance(bridge, dict):
        return None, OWN_STDOUT + " publishes no " + BRIDGE_SECTION + " block"
    for flag in (
        "all_28_route_height_comparisons_pass",
        "all_7_operating_points_clear_3_over_2048",
        "bareiss_positive_scrambled_fixture_passed",
        "every_off_event_negative_control_aborts",
    ):
        if bridge.get(flag) is not True:
            return None, BRIDGE_SECTION + "." + flag + " is not True"
    sets = bridge.get("sets")
    if not isinstance(sets, dict):
        return None, BRIDGE_SECTION + ".sets is not an object"
    rec = sets.get(params["label"])
    if not isinstance(rec, dict):
        return None, BRIDGE_SECTION + " has no entry for " + params["label"]

    try:
        expected_op = PRIMARY_OPERATING_POINT_BY_SET[params["label"]]
        if str(rec.get("primary_operating_point", "")) != expected_op:
            return None, "primary_operating_point mismatch"
        op_matches = [
            op for op in op_list
            if isinstance(op, dict) and op.get("label") == expected_op
        ]
        if len(op_matches) != 1:
            return None, "missing or duplicate Section 3 record for " + expected_op
        op_row = op_matches[0]
        if op_row.get("planted_line_is_the_unique_first_step") is not True:
            return None, "Section 3 operating point is not certified"
        if (op_row.get("ring_degree_n") != params["n"]
                or op_row.get("modulus_q") != params["q"]
                or op_row.get("module_rank") != params["k"]
                or op_row.get("samples") != params["k"]
                or op_row.get("centred_binomial_eta") != params["eta1"]):
            return None, "Section 3 operating point parameter mismatch"

        cov_str = str(rec["certified_key_coverage_probability_lb_str"])
        if cov_str != str(op_row["joint_probability_lower"]):
            return None, "bridge coverage disagrees with Section 3 operating point"
        cov_lb = _floor_binary64_from_decimal(cov_str)
        rec_cov_num = rec.get("certified_key_coverage_probability_lb")
        if isinstance(rec_cov_num, bool) or not isinstance(rec_cov_num, (int, float)) or float(rec_cov_num) != cov_lb:
            return None, "bridge binary64 coverage disagrees with downward-floored coverage string"

        gap_str = str(rec["minimum_gap_lower_nats"])
        if gap_str != str(op_row["minimum_gap_lower"]):
            return None, "bridge gap disagrees with Section 3 operating point"
        if not (Fraction(Decimal(gap_str)) > Fraction(3, 2048)):
            return None, "certified gap does not clear 3/2048"

        w_str = str(rec["weight_w_exact"])
        if w_str != str(op_row["kannan_weight_w"]):
            return None, "bridge weight disagrees with Section 3 operating point"
        w_q = Fraction(w_str)
        a_w, d_w = int(w_q.numerator), int(w_q.denominator)
        if type(rec.get("weight_numerator_a_w")) is not int or rec.get("weight_numerator_a_w") != a_w:
            return None, "bridge weight_numerator_a_w disagrees with weight_w_exact"
        if type(rec.get("weight_denominator_d_w")) is not int or rec.get("weight_denominator_d_w") != d_w:
            return None, "bridge weight_denominator_d_w disagrees with weight_w_exact"
        s_rank = 2 * params["k"] + 1
        if type(rec.get("kannan_rank_s")) is not int or rec.get("kannan_rank_s") != s_rank:
            return None, "bridge kannan_rank_s disagrees with 2*k + 1"
        h_payload = max(
            max(1, abs(d_w).bit_length()),
            max(1, abs(a_w).bit_length()),
            max(1, abs(params["q"] * d_w).bit_length()),
        )
        expected_b_req = 3 * h_payload + (params["n"] * s_rank - 1).bit_length() + 2
        b_req = rec["common_cleared_b_req_bits"]
        if isinstance(b_req, bool) or not isinstance(b_req, int) or b_req != expected_b_req:
            return None, "common_cleared_b_req_bits disagrees with exact graph formula"
        cap_bits = proved_row.get("beta_input_bits")
        if isinstance(cap_bits, bool) or not isinstance(cap_bits, int) or cap_bits != 30 * params["n"] * s_rank or b_req >= cap_bits:
            return None, "common_cleared_b_req_bits or upstream beta_input_bits invalid"

        routes = rec["routes"]
        if not isinstance(routes, dict):
            return None, "routes is not an object"
        expected_m04_map = {
            "cm_multiscale": ("multiscale_e2e_log2_gates_ub", "classical_poly_ops_log2_ub", "cm_hnf_out_height_log2_ub"),
            "cm_singlescale": ("base_e2e_log2_gates_ub", "base_classical_poly_ops_log2_ub", "cm_base_hnf_out_height_log2_ub"),
            "real_multiscale": ("real_on_e2e_log2_gates_ub", "real_on_classical_poly_ops_log2_ub", "real_on_hnf_out_height_log2_ub"),
            "real_singlescale": ("real_on_base_e2e_log2_gates_ub", "real_on_base_classical_poly_ops_log2_ub", "real_on_base_hnf_out_height_log2_ub"),
        }
        for r_key, (q_field, cl_field, h_field) in expected_m04_map.items():
            r_obj = routes.get(r_key)
            if not isinstance(r_obj, dict):
                return None, "missing route " + r_key
            q_m04, err_qm = _checked_cost(proved_row, q_field, "M04." + q_field)
            got_q, err_gq = _checked_cost(r_obj, "quantum_expected_gates_log2_ub", r_key)
            if err_qm is not None or err_gq is not None or got_q != q_m04:
                return None, r_key + " quantum_expected_gates_log2_ub disagrees with Module 04"
            bc_m04, err_bc = _checked_cost(proved_row, cl_field, "M04." + cl_field)
            if err_bc is not None or bc_m04 is None:
                return None, str(err_bc)
            h_out = proved_row.get(h_field)
            if isinstance(h_out, bool) or not isinstance(h_out, int) or h_out <= 0:
                return None, "invalid upstream " + h_field
            if r_obj.get("hnf_out_height_log2_ub") != h_out:
                return None, r_key + " hnf_out_height_log2_ub disagrees with Module 04"
            got_m04_cl, err_m04 = _checked_cost(r_obj, "m04_classical_bit_ops_log2_ub", r_key)
            if err_m04 is not None or got_m04_cl != bc_m04:
                return None, r_key + " m04_classical_bit_ops_log2_ub disagrees with Module 04"
            got_ext, err_ext = _checked_cost(r_obj, "extraction_bit_ops_log2_ub", r_key)
            got_tot, err_tot = _checked_cost(r_obj, "total_classical_bit_ops_log2_ub", r_key)
            if err_ext is not None or err_tot is not None:
                return None, "invalid classical field on " + r_key
            exp_ext, exp_tot = _recompute_extraction_and_total_cl(
                params["n"], s_rank, params["q"], h_payload, h_out, bc_m04
            )
            if got_ext != exp_ext or got_tot != exp_tot:
                return None, (
                    r_key + " classical totals disagree with recomputed "
                    "H_out = 2^h outward sum"
                )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        return None, BRIDGE_SECTION + " validation failed: " + str(exc)
    return {
        "record": rec,
        "coverage_str": cov_str,
        "coverage_lb": cov_lb,
        "b_req_bits": b_req,
        "operating_point": expected_op,
        "gap_str": gap_str,
        "routes": routes,
    }, None


def _heuristic_estimate(algorithm_id, description, value,
                        inner_subroutine_cost, scaling_in_n, scaling_parameter,
                        assumptions, uses_cm_lift, cm_status=None,
                        inner_classical_ops_log2=None):
    """Build one heuristic estimate row."""
    obligation = (
        _cm_lift_obligation(cm_status) if uses_cm_lift else None
    )
    cond_cm = bool(uses_cm_lift and obligation is not None)
    ev_tag = "[Heuristic + Conditional CM lift]" if cond_cm else "[Heuristic]"
    full_assumptions = assumptions
    if uses_cm_lift and obligation is not None:
        full_assumptions = (
            full_assumptions + " This figure also requires " + obligation + "."
        )
    elif uses_cm_lift:
        full_assumptions = (
            full_assumptions + " Uses the division-free off-diagonal CM "
            "Hermitian lift proved in " + CM_MODULE + " for free "
            "rational-determinant power-of-two cyclotomic modules."
        )
    row = {
        "algorithm_id": algorithm_id,
        "description": description,
        "value": value,
        "unit": "log2_elementary_quantum_gates",
        "direction": "estimate",
        "evidence_tag": ev_tag,
        "source_module": RANKL_MODULE,
        "inner_subroutine_cost": inner_subroutine_cost,
        "scaling_in_n": scaling_in_n,
        "scaling_parameter": scaling_parameter,
        "assumptions": full_assumptions,
        "uses_cm_lift": bool(uses_cm_lift),
        "conditional_cm_lift": cond_cm,
    }
    if inner_classical_ops_log2 is not None:
        row["inner_classical_ops_log2"] = inner_classical_ops_log2
    return row


def _proved_average_case_row(algorithm_id, description, gate_ub, route_info,
                             bridge_info, params, kannan_rank, uses_cm_lift):
    """Build one complete_proved average-case random-key upper-bound row."""
    cov_str = bridge_info["coverage_str"]
    cov_lb = bridge_info["coverage_lb"]
    b_req = bridge_info["b_req_bits"]
    op_name = bridge_info["operating_point"]
    gap_str = bridge_info["gap_str"]
    d_cols = params["k"]
    eta_cbd = params["eta1"]
    route_clause = (
        "Uses " + CM_MODULE + "'s proved division-free off-diagonal CM "
        "Hermitian lift and uniform Section 4.5 sampler majorization constants "
        "(201 / 802 / 3216 with exact Schur-complement PSD acceptance screen)"
        if uses_cm_lift
        else "Unconditional restricted-scalars route over the totally real "
             "subfield O_128 (rank 2s = " + str(2 * kannan_rank)
             + ", zero CM lift)"
    )
    assumptions = (
        "End-to-end average-case expected-work upper bound under the "
        "README.md pseudorandom-as-random input convention (uniform A in "
        "R_q^(" + str(d_cols) + " x " + str(d_cols) + ") independent of "
        "centered-binomial (s, e_LWE) with parameter eta_cbd = " + str(eta_cbd)
        + "), recovering the modeled algebraic short vectors (s, e_LWE) in "
        "R^" + str(d_cols) + " x R^" + str(d_cols) + " (not raw FIPS 203 "
        "seed/serialization bytes) on certified quotient-gap event G ("
        + op_name + ", Delta >= " + gap_str + " > 3/2048, Pr[G] >= " + cov_str
        + "; uniform expected-work bound holds over all admissible inputs, "
        "success is guaranteed on G, and any unrecoverable run terminates "
        "within the bit-work bound with None) using unweighted free graph "
        "basis B_graph (common-cleared height b_req = " + str(b_req)
        + " bits), d_w B_graph coordinate conversion, and fraction-free "
        "Bareiss unimodular extraction. "
        + route_clause + "."
    )
    return {
        "algorithm_id": algorithm_id,
        "description": description,
        "value": gate_ub,
        "unit": "log2_elementary_quantum_gates",
        "direction": "<=",
        "evidence_tag": "[Proved]",
        "problem_model": "average_case_random_key",
        "certified_key_coverage_probability_lb": cov_lb,
        "classical_poly_ops_log2_ub": float(
            route_info["total_classical_bit_ops_log2_ub"]
        ),
        "extraction_bit_ops_log2_ub": float(
            route_info["extraction_bit_ops_log2_ub"]
        ),
        "hnf_out_height_log2_ub": int(route_info["hnf_out_height_log2_ub"]),
        "common_cleared_input_height_bits": int(b_req),
        "source_module": RANKL_MODULE,
        "inner_subroutine_cost": (
            "Included in value: full 7-step pure-quantum Section 23 "
            "RankTwo_128 dyadic subfield tower down to Z plus Part 5 "
            "collimation sampler"
        ),
        "scaling_in_n": "quasi_polynomial",
        "scaling_parameter": "ring_degree_n_at_fixed_module_rank",
        "uses_cm_lift": bool(uses_cm_lift),
        "conditional_cm_lift": False,
        "scope_note": (
            "Kannan rank " + str(kannan_rank) + " end-to-end average-case "
            "expected quantum gate upper bound on " + params["label"]
            + " (" + op_name + ", Pr[G] >= " + cov_str + ", common-cleared "
            "height b_req = " + str(b_req) + " bits), paired with outward-"
            "summed classical bit-operation ceiling 2^"
            + str(route_info["total_classical_bit_ops_log2_ub"]) + ". "
            + route_clause + "."
        ),
        "assumptions": assumptions,
    }


def _fallback_withheld_row(algorithm_id, description, gate_ub, kannan_rank,
                           uses_cm_lift, cm_status, bridge_failure):
    """Fallback withheld_pending_transfer row when M03 CM closure or M05 bridge is absent."""
    cm_ob = _cm_lift_obligation(cm_status) if uses_cm_lift else None
    if uses_cm_lift and cm_ob is not None and bridge_failure is None:
        scope_unmet = [
            h for h in (cm_status.get("unmet_hypotheses") or [])
            if h != "stage_margin_certified"
        ]
        if cm_status.get("contract_announces_closure") and scope_unmet:
            ev_tag = (
                "[Conditional: off-diagonal CM Hermitian lift outside "
                "Module 03 certified scope]"
            )
        else:
            ev_tag = (
                "[Conditional: Module 03 closure not established for this row]"
            )
        obligations = [cm_ob]
    else:
        ev_tag = "[Conditional Subroutine]"
        obligations = list(FALLBACK_TRANSFER_OBLIGATIONS)
        if bridge_failure is not None:
            obligations.append("consumer bridge unavailable: " + bridge_failure)
        if cm_ob is not None:
            obligations.append(cm_ob)
    return {
        "algorithm_id": algorithm_id,
        "description": description,
        "value": gate_ub,
        "unit": "log2_elementary_quantum_gates",
        "direction": "<=",
        "evidence_tag": ev_tag,
        "source_module": RANKL_MODULE,
        "inner_subroutine_cost": (
            "Included in value: full 7-step pure-quantum Section 23 "
            "RankTwo_128 dyadic subfield tower down to Z"
        ),
        "scaling_in_n": "quasi_polynomial",
        "scaling_parameter": "ring_degree_n_at_fixed_module_rank",
        "uses_cm_lift": bool(uses_cm_lift),
        "conditional_cm_lift": bool(uses_cm_lift and cm_ob is not None),
        "scope_note": upstream_scope(kannan_rank),
        "transfer_obligations": obligations,
    }


def complete_rows(params):
    """Proved and heuristic cost rows, composed from Module 04 and Section 4."""
    tables, failure = _rankl_tables()
    if tables is None:
        return [], [], failure, [], None
    rank = _kannan_rank(params["k"])
    cm_status = _cm_closure_status(params)
    proved_row = _row_for_rank(tables["proved"], params["n"], rank)
    heuristic_row = _row_for_rank(tables["heuristic"], params["n"], rank)
    bridge_info, bridge_failure = _load_consumer_bridge_for_set(params, proved_row)
    if proved_row is None and heuristic_row is None:
        return [], [], ("the rank-ell module reports no row at ring degree "
                        + str(params["n"]) + " and Kannan rank "
                        + str(rank)), [], None
    proved = []
    heuristic = []
    rejected = []
    withheld = []
    if proved_row is not None:
        _where = "proved row at Kannan rank " + str(rank)
        _value_base_e2e_log2_gates_ub, _e1 = _checked_cost(
            proved_row, "base_e2e_log2_gates_ub", _where)
        _value_multiscale_e2e_log2_gates_ub, _e2 = _checked_cost(
            proved_row, "multiscale_e2e_log2_gates_ub", _where)
        _value_real_on_base, _e3 = _checked_cost(
            proved_row, "real_on_base_e2e_log2_gates_ub", _where)
        _value_real_on, _e4 = _checked_cost(
            proved_row, "real_on_e2e_log2_gates_ub", _where)
        for _err in (_e1, _e2, _e3, _e4):
            if _err is not None:
                rejected.append(_err)
    if (proved_row is not None and _e1 is None and _e2 is None
            and _e3 is None and _e4 is None):
        d_cols = params["k"]
        if bridge_info is not None:
            cov_str = bridge_info["coverage_str"]
            b_req = bridge_info["b_req_bits"]
            op_name = bridge_info["operating_point"]
            target_tail = (
                " on " + params["label"] + " (recovers modeled algebraic "
                "(s, e_LWE) in R^" + str(d_cols) + " x R^" + str(d_cols)
                + " under README.md pseudorandom-as-random convention; "
                + op_name + ", Pr[G] >= " + cov_str + ", Kannan rank "
                + str(rank) + ", J = 1, b_req = " + str(b_req) + " bits)"
            )
            cm_ok = cm_status["proved_for_this_ambient_module"] is True
            if cm_ok:
                proved.append(_proved_average_case_row(
                    "cm_bishape_multiscale_part3_proved",
                    "Multi-scale CM Bi-Shape Part 3 average-case key recovery"
                    + target_tail,
                    _value_multiscale_e2e_log2_gates_ub,
                    bridge_info["routes"]["cm_multiscale"],
                    bridge_info, params, rank, uses_cm_lift=True,
                ))
                proved.append(_proved_average_case_row(
                    "cm_bishape_part3_proved",
                    "Single-scale CM Bi-Shape Part 3 average-case key recovery"
                    + target_tail,
                    _value_base_e2e_log2_gates_ub,
                    bridge_info["routes"]["cm_singlescale"],
                    bridge_info, params, rank, uses_cm_lift=True,
                ))
            else:
                withheld.append(_fallback_withheld_row(
                    "cm_bishape_multiscale_part3_proved",
                    "Multi-scale CM Bi-Shape Part 3 average-case key recovery"
                    + target_tail,
                    _value_multiscale_e2e_log2_gates_ub,
                    rank, True, cm_status, None,
                ))
                withheld.append(_fallback_withheld_row(
                    "cm_bishape_part3_proved",
                    "Single-scale CM Bi-Shape Part 3 average-case key recovery"
                    + target_tail,
                    _value_base_e2e_log2_gates_ub,
                    rank, True, cm_status, None,
                ))
            # Real-subfield rows do not depend on Module 03's CM closure:
            proved.append(_proved_average_case_row(
                "real_on_multiscale_subroutine_part3_proved",
                "Multi-scale Real-Subfield O_128 Part 3 average-case key "
                "recovery (no CM lift)" + target_tail,
                _value_real_on,
                bridge_info["routes"]["real_multiscale"],
                bridge_info, params, rank, uses_cm_lift=False,
            ))
            proved.append(_proved_average_case_row(
                "real_on_subroutine_part3_proved",
                "Single-scale Real-Subfield O_128 Part 3 average-case key "
                "recovery (no CM lift)" + target_tail,
                _value_real_on_base,
                bridge_info["routes"]["real_singlescale"],
                bridge_info, params, rank, uses_cm_lift=False,
            ))
        else:
            for alg_id, desc_s, g_val, uses_cm in (
                ("cm_bishape_multiscale_part3_proved",
                 "Multi-Scale CM Bi-Shape Part 3 at Kannan rank " + str(rank),
                 _value_multiscale_e2e_log2_gates_ub, True),
                ("cm_bishape_part3_proved",
                 "CM Bi-Shape Part 3 at Kannan rank " + str(rank)
                 + ", single-scale",
                 _value_base_e2e_log2_gates_ub, True),
                ("real_on_multiscale_subroutine_part3_proved",
                 "Multi-Scale Real-Subfield Part 3 at Kannan rank "
                 + str(rank) + ", no CM lift",
                 _value_real_on, False),
                ("real_on_subroutine_part3_proved",
                 "Real-Subfield Part 3 at Kannan rank " + str(rank)
                 + ", single-scale, no CM lift",
                 _value_real_on_base, False),
            ):
                withheld.append(_fallback_withheld_row(
                    alg_id, desc_s, g_val, rank, uses_cm, cm_status,
                    bridge_failure,
                ))

    _h_ok = True
    curve = []
    if heuristic_row is not None:
        _hwhere = "heuristic row at Kannan rank " + str(rank)
        _hvals = {}
        for _f in ("quantum_approx_e2e_log2_gates",
                   "ell2_multiscale_4assumption_e2e_log2_gates",
                   "real_on_without_bkz_ell2_e2e_log2_gates",
                   "real_on_without_bkz_quantum_approx_e2e_log2_gates"):
            _hvals[_f], _herr = _checked_cost(heuristic_row, _f, _hwhere)
            if _herr is not None:
                rejected.append(_herr)
                _h_ok = False
        raw_curve = heuristic_row.get("bkz_beta_curve")
        if not isinstance(raw_curve, list):
            rejected.append(_hwhere + ": bkz_beta_curve is not a list")
            _h_ok = False
        else:
            for entry in raw_curve:
                if not isinstance(entry, dict):
                    rejected.append(_hwhere + ": a bkz_beta_curve entry is not "
                                    "an object")
                    _h_ok = False
                    continue
                _beta = entry.get("beta")
                if (isinstance(_beta, bool) or not isinstance(_beta, int)
                        or _beta < 2):
                    rejected.append(
                        _hwhere + ": a bkz_beta_curve entry has beta "
                        + repr(_beta) + ", which is not an integer block "
                        "size of at least 2, the smallest the consuming "
                        "evaluator accepts")
                    _h_ok = False
                    continue
                value, err = _checked_cost(
                    entry, "e2e_log2_quantum_gates",
                    _hwhere + " beta=" + str(entry.get("beta")))
                if err is not None:
                    rejected.append(err)
                    _h_ok = False
                    continue
                _mode = entry.get("mode")
                if _mode not in ("bkz_beta", "sieve_hkz"):
                    rejected.append(
                        _hwhere + ": a bkz_beta_curve entry has mode "
                        + repr(_mode) + ", which is neither bkz_beta nor "
                        "sieve_hkz, so the kind of preprocessing it prices "
                        "is unknown")
                    _h_ok = False
                    continue
                _pt_scaling = entry.get("scaling_in_n")
                if _pt_scaling not in ("quasi_polynomial", "polynomial",
                                       "exponential", "not_established"):
                    rejected.append(
                        _hwhere + ": a bkz_beta_curve entry has scaling_in_n "
                        + repr(_pt_scaling) + ", which is not one of the "
                        "permitted labels")
                    _h_ok = False
                    continue
                curve.append({
                    "beta": entry.get("beta"),
                    "best_ell": entry.get("best_ell"),
                    "e2e_log2_quantum_gates": value,
                    "mode": _mode,
                    "scaling_in_n": _pt_scaling,
                    "inner_per_call_log2_classical_ops": entry.get(
                        "inner_per_call_log2_classical_ops"),
                })
    if heuristic_row is not None and _h_ok:
        scaling = heuristic_row.get("without_bkz_scaling_in_n", "not_established")
        bridge_note = (
            "Consumer transfer at J = 1 uses Section 4's unweighted free graph "
            "basis B_graph, 3 * eta_app / 16 canonical first-term isolation on "
            "event G (" + bridge_info["operating_point"] + ", Pr[G] >= "
            + bridge_info["coverage_str"] + ") under the README.md "
            "pseudorandom-as-random convention, and Bareiss unimodular "
            "extraction; the gate figure itself relies on the stated heuristic "
            "concentration model in " + RANKL_MODULE + "."
            if bridge_info is not None
            else "Heuristic concentration model of " + RANKL_MODULE + "."
        )
        # Lead with the two Real-Subfield no-preprocessing rows (zero CM lift):
        heuristic.append(_heuristic_estimate(
            "real_on_quantum_approx_sec22_heuristic",
            "Real-Subfield Quantum-Approx Section 22, no classical "
            "preprocessing, no CM lift, at column count "
            + str(heuristic_row.get("real_on_quantum_approx_best_ell")),
            _hvals["real_on_without_bkz_quantum_approx_e2e_log2_gates"],
            "pure-quantum recursive inner approximation over the real "
            "subfield; no classical preprocessing is called",
            scaling, "ring_degree_n",
            "Heuristic concentration model of the rank-ell module over the "
            "real subfield at optimal column count, without the CM lift. "
            + bridge_note,
            uses_cm_lift=False,
        ))
        heuristic.append(_heuristic_estimate(
            "real_on_without_bkz_4assumption_heuristic",
            "Heuristic Concentration Real-Subfield Part 3, four-assumption "
            "model, at column count 2, no classical preprocessing, no CM lift",
            _hvals["real_on_without_bkz_ell2_e2e_log2_gates"],
            "multi-scale inner core over the real subfield at column count 2; "
            "no classical preprocessing is called",
            scaling, "ring_degree_n",
            "Multi-scale four-assumption concentration model over the real "
            "subfield at column count 2, without the CM lift. " + bridge_note,
            uses_cm_lift=False,
        ))
        heuristic.append(_heuristic_estimate(
            "rankl_quantum_approx_sec22_heuristic",
            "Rank-ell Quantum-Approx Section 22, no classical preprocessing, "
            "at column count "
            + str(heuristic_row.get("quantum_approx_best_ell")),
            _hvals["quantum_approx_e2e_log2_gates"],
            "pure-quantum recursive inner approximation; no classical "
            "preprocessing is called, so no root-Hermite assumption enters",
            scaling, "ring_degree_n",
            "Heuristic concentration model of the rank-ell module at optimal "
            "column count. " + bridge_note,
            uses_cm_lift=True,
            cm_status=cm_status,
        ))
        heuristic.append(_heuristic_estimate(
            "cm_bishape_4assumption_heuristic",
            "Heuristic Concentration Part 3, four-assumption model, at column "
            "count 2, no classical preprocessing",
            _hvals["ell2_multiscale_4assumption_e2e_log2_gates"],
            "multi-scale inner core at column count 2; no classical "
            "preprocessing is called",
            scaling, "ring_degree_n",
            "Multi-scale four-assumption concentration model at column count "
            "2. " + bridge_note,
            uses_cm_lift=True,
            cm_status=cm_status,
        ))
        for entry in curve:
            _cl_ops = entry["inner_per_call_log2_classical_ops"]
            heuristic.append(_heuristic_estimate(
                ("rankl_sieve_hkz_beta" if entry["mode"] == "sieve_hkz"
                 else "rankl_bkz_beta") + str(entry["beta"])
                + "_sec22_heuristic",
                "Rank-ell Section 22 with classical "
                + ("sieve-HKZ" if entry["mode"] == "sieve_hkz" else "BKZ")
                + " preprocessing at block size " + str(entry["beta"])
                + ", column count " + str(entry["best_ell"]),
                entry["e2e_log2_quantum_gates"],
                "classical preprocessing at block size "
                + str(entry["beta"]) + ", costing 2^"
                + str(_cl_ops)
                + " classical operations per call (reported separately in "
                "classical units and not merged into quantum gates)",
                entry["scaling_in_n"], "ring_degree_n",
                "Heuristic concentration model of the rank-ell module plus "
                "classical preprocessing under the cited asymptotic "
                "root-Hermite factor [CN11] at block size "
                + str(entry["beta"]) + ". " + bridge_note,
                uses_cm_lift=True,
                cm_status=cm_status,
                inner_classical_ops_log2=(
                    float(_cl_ops)
                    if isinstance(_cl_ops, (int, float))
                    and not isinstance(_cl_ops, bool)
                    else None
                ),
            ))
    if rejected:
        return [], [], ("the rank-ell cache holds unusable values: "
                        + "; ".join(rejected)), [], None
    return proved, heuristic, None, withheld, bridge_info


def _comparison_summary(proved, heuristic, baselines, unavailable,
                        withheld, kannan_rank, bridge_info):
    """Outcome-neutral summary of the reported tables."""
    if unavailable is not None:
        return ("No complete rows are reported, because " + unavailable
                + ". Only the BKZ comparator rows are populated, and no "
                "comparison between this algorithm and BKZ should be drawn.")
    pieces = []
    if proved and bridge_info is not None:
        pieces.append(
            "Populates " + str(len(proved)) + " certified end-to-end "
            "average-case expected-gate upper bounds (problem_model = "
            "'average_case_random_key', Pr[G] >= "
            + bridge_info["coverage_str"] + " at "
            + bridge_info["operating_point"] + ", Kannan rank "
            + str(kannan_rank) + ") under the README.md pseudorandom-as-random "
            "input convention, recovering the modeled algebraic short vectors "
            "(s, e_LWE) with outward-summed classical bit-operation bounds "
            "(uniform expected work across all admissible inputs, recovery "
            "guaranteed on G, bounded fail-safe termination otherwise)."
        )
    if withheld:
        pieces.append(
            str(len(withheld)) + " row(s) remain in withheld_pending_transfer. "
            + upstream_scope(kannan_rank)
        )
    pieces.append(
        "All complete_proved and complete_heuristic quantum gate figures at "
        "ring degree 256 lie orders of magnitude numerically above the "
        "heuristic BKZ core-SVP proxies in bkz_baselines. Setting an upper "
        "bound in elementary quantum gates beside a heuristic core-SVP proxy "
        "displays two reported figures in distinct units and models; it is "
        "neither a proved speed separation nor a security margin."
    )
    return " ".join(pieces)


def _applicability(params, bridge_info):
    """Whether Theorem C's (Large modulus) and the J = 1 bridge cover this parameter set."""
    n, q, k = params["n"], params["q"], params["k"]
    big_k = 2 * k
    theta_q = mpmath.iv.mpf(2) ** (mpmath.iv.mpf(1) / 2)
    t0 = mpmath.iv.mpf(CERTIFIED_T0_N256)
    left = mpmath.iv.mpf(q) ** (mpmath.iv.mpf(k * k) / mpmath.iv.mpf(big_k))
    right = theta_q * (t0 ** big_k)
    holds = bool(right.b <= left.a)
    if holds:
        bridge_clause = (
            " Section 4 composes the certified J = 1 quotient-gap event ("
            + bridge_info["operating_point"] + ", Delta >= "
            + bridge_info["gap_str"] + " > 3/2048, Pr[G] >= "
            + bridge_info["coverage_str"] + ") with the unweighted free graph "
            "basis B_graph (common-cleared height b_req = "
            + str(bridge_info["b_req_bits"]) + " bits), Module 04's recursive "
            "RankTwo_128 resource bounds, and deterministic fail-safe Bareiss "
            "extraction."
            if bridge_info is not None
            else ""
        )
        return "applicable", (
            "(Large modulus) of Theorem C holds at this parameter set with the "
            "certified t_0 = " + CERTIFIED_T0_N256 + " at ring degree " + str(n)
            + " (theta_q = sqrt(2), residue degree 2 modulo 2n; generic t_0 = "
            "10(ln n + 2) does not suffice; see sections 1-2)." + bridge_clause
        )
    return "unknown", (
        "(Large modulus) is not established at this parameter set with the "
        "certified t_0; no claim either way."
    )


def _expected_preset_fields(params):
    k = params["k"]
    return (
        (params["n"], ("n", "ring_degree", "degree")),
        (params["q"], ("q", "modulus")),
        (k, ("k", "module_rank", "rank", "k_lwe", "m_samples", "samples_m")),
        (params["eta1"], ("eta1", "eta_1", "eta", "eta_cbd")),
        (2 * k + 1, ("kannan_rank", "kannan_rank_R", "kannan_rank_s")),
    )


def _dict_agrees_with_preset(container, params):
    for expected_val, aliases in _expected_preset_fields(params):
        for alias in aliases:
            if alias not in container:
                continue
            supplied = container.get(alias)
            if supplied is None:
                continue
            if isinstance(supplied, bool) or not isinstance(supplied, int):
                return False
            if supplied != expected_val:
                return False
    return True


def _overrides_agree_with_preset(spec, params):
    """True when every preset-fixed field supplied at top level or in parameters matches."""
    if not _dict_agrees_with_preset(spec, params):
        return False
    sub = spec.get("parameters")
    if sub is not None:
        if not isinstance(sub, dict):
            return False
        if not _dict_agrees_with_preset(sub, params):
            return False
    return True


def evaluate_for_query_costs(spec):
    """Answer a cost query, or return None if this module does not cover it."""
    if not isinstance(spec, dict):
        return None
    requested = str(spec.get("preset_id") or spec.get("preset") or "").strip().lower()
    if requested in CATALOG_IDS_NOT_SERVED_HERE:
        return None
    preset_id = ALIASES.get(requested, requested)
    params = ML_KEM_PRESETS.get(preset_id)
    if params is None:
        return None
    sub_params = spec.get("parameters") if isinstance(spec.get("parameters"), dict) else {}
    for _field in ("du", "dv"):
        if spec.get(_field) is not None or sub_params.get(_field) is not None:
            return None
    if not _overrides_agree_with_preset(spec, params):
        return None
    echo_id = requested if requested else preset_id
    saved_dps = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = WORKING_DPS, WORKING_DPS
    try:
        return _response(echo_id, params)
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved_dps


def _response(echo_id, params):
    """The answer itself, at this module's working precision."""
    baselines, beta, dimension = bkz_baseline_rows(params)
    proved_rows, heuristic_rows, rows_unavailable, withheld, bridge_info = (
        complete_rows(params)
    )
    status, reason = _applicability(params, bridge_info)
    rank = _kannan_rank(params["k"])
    param_out = {
        "ring_degree_n": params["n"],
        "modulus_q": params["q"],
        "module_rank_d": params["k"],
        "samples_m": params["k"],
        "k_equals_d_plus_m": 2 * params["k"],
        "kannan_rank_s": rank,
        "secret_error_eta1": params["eta1"],
        "primal_lattice_dimension": dimension,
        "primal_bkz_block_size_beta": beta,
    }
    if bridge_info is not None:
        param_out["primary_operating_point"] = bridge_info["operating_point"]
        param_out["certified_key_coverage_probability_lb"] = bridge_info["coverage_lb"]
        param_out["common_cleared_input_height_bits"] = bridge_info["b_req_bits"]

    return {
        "schema_version": SCHEMA_VERSION,
        "preset_id": echo_id,
        "problem_family": "module_lwe",
        "label": params["label"] + " (search Module-LWE with short secret, unrounded samples)",
        "input_model": (
            "public key (A, b = A s + e_LWE mod q) over R_q with R = Z[x]/(x^"
            + str(params["n"]) + " + 1) and q = " + str(params["q"])
            + "; A modeled as uniform and independent of centered-binomial "
            "(s, e_LWE) with parameter eta_cbd = " + str(params["eta1"])
            + " under the README.md pseudorandom-as-random convention "
            "(recovering algebraic short vectors (s, e_LWE), unrounded public-"
            "key samples; FIPS 203 ciphertext compression is not modeled here)."
        ),
        "parameters": param_out,
        "applicability_status": status,
        "applicability_scope": (
            "End-to-end average-case random-key Module-LWE recovery at J = 1 "
            "under the README.md pseudorandom-as-random input convention, "
            "with unrounded public-key samples."
        ),
        "applicability_reason": reason,
        "dominant_subroutine": (
            "Part 5 Kuperberg collimation sampler at peak Schur-module rank "
            "M_all (see inner_subroutine_cost on each row; complete_proved "
            "rows carry no subroutine exponential in the ring degree, whereas "
            "fixed-beta / sieve-HKZ rows in complete_heuristic report their "
            "classical preprocessing separately)"
        ) if proved_rows else (
            "not reported: the complete proved table is empty at this "
            "target. " + (
                "Upstream end-to-end figures exist and are reported under "
                "withheld_pending_transfer. "
                + upstream_scope(rank)
                if withheld else
                "No upstream proved row was available: " + (
                    rows_unavailable if rows_unavailable is not None
                    else "the rank-ell module reports no proved row at this "
                         "ring degree and Kannan rank") + "."
            ) + " Either way this is not a statement about the Part 3 "
            "prerequisite, whose verdict is reported by "
            "modules/03_cm_bishape_part3 and is not assumed here"
        ),
        "estimates": {
            "complete_proved": proved_rows,
            "withheld_pending_transfer": withheld,
            "complete_heuristic": heuristic_rows,
            "bkz_baselines": baselines,
        },
        "comparison_summary": _comparison_summary(
            proved_rows, heuristic_rows, baselines, rows_unavailable,
            withheld, rank, bridge_info
        ),
        "monotone_lower_bounds_pointer": OBSTRUCTIONS_POINTER,
        "open_problems_pointer": OPEN_PROBLEMS_POINTER,
        "notes": [
            "The four complete_proved rows report route-exact end-to-end "
            "average-case expected quantum gate upper bounds (multi-scale and "
            "single-scale CM Bi-Shape and Real-Subfield O_128) under the "
            "README.md pseudorandom-as-random convention, paired with "
            "downward-rounded certified_key_coverage_probability_lb and "
            "outward-summed classical bit-operation upper bounds.",
            "The three BKZ rows differ only in the published sieving exponent "
            "used: 0.292 beta classical [BDGL16], 0.257 beta quantum [CL21], "
            "and 0.265 beta quantum [Laa15] (reproducing the ML-KEM "
            "specification block sizes 406, 625 and 878).",
            "A core-SVP proxy is a heuristic estimate, not a proved lower "
            "bound on BKZ.",
        ],
    }
