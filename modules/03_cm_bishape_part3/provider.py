"""Module 03 query provider: CM Bi-Shape Part 3.

Exposes evaluate_for_query_costs(spec) for evaluator/query_costs.py, which
discovers this file by path. Returns None for a spec this module does not
cover, so the evaluator can try another provider.

This module is structural rather than numeric. It produces no cost rows at all.
What it supplies is the answer to two prior questions about the CM bi-shape
route at a given rank:

    1. Do the route's structural hypotheses hold? Section 2 of the verifier
       discharges them for primal lattices by exhibiting a basis, and the
       argument holds for every matrix A rather than only the sets tested.
    2. Do diagonal bi-shapes suffice at ONE squaring step? Section 3 shows they
       do not, at every rank used in this release, by a criterion on the
       irreducibility of the two squares. That is a statement about a single
       squaring and not about an induction terminating.

complete_proved and complete_heuristic are empty here because this module
computes no costs, not because anything is pending. The cost rows for these
targets live in the ML-KEM module; nothing here gates them, and this module
makes no claim about whether they are populated.

Two things this module does NOT say:

    It does not claim a dimension threshold. The verdict is not a function of
    the Weyl module's dimension: two modules of dimension 5 get opposite
    verdicts, and the verifier prints that pair as a negative control.

    It does not supply cost rows. The off-diagonal sesquilinear closure that
    this obstruction forces any route to pay for IS proved in this release, in
    section 4 of the verifier beside this file, for power-of-two cyclotomic
    fields of degree at least 2 over a free ambient module with a rational
    place-independent determinant. That verifier publishes a machine-readable
    contract saying so, and the consuming modules gate on the contract rather
    than on prose. Outside that scope -- odd conductor, or a non-free ambient
    module -- a row remains conditional on the extension.

An obstruction to a shortcut is not a lower bound against the result.

Logarithms are written log_2 and ln throughout. This file performs no
logarithmic arithmetic at all: every quantity is an exact integer.

Runs under python3 -I -B -O: no assert statements, no while loops, 7-bit ASCII.
"""

import importlib.util
import os

import mpmath


MODULE_PATH = "modules/03_cm_bishape_part3"

# Targets this module speaks to, with the Weyl module dimension that the
# second stage of the induction has to control at each one. The rank-five
# entry is the one ML-KEM-512 uses, at two columns.
# Structural preset IDs, deliberately distinct from the target IDs used by the
# ML-KEM module. This module answers a structural question about a rank, not a
# cost question about a parameter set, and the evaluator resolves providers by
# preset ID: reusing the ML-KEM IDs here would make the two modules collide and
# whichever sorted first would answer.
TARGETS = {
    "cm_bishape_structural_r3": {"rank": 3, "columns": 2},
    "cm_bishape_structural_r5": {"rank": 5, "columns": 2},
    "cm_bishape_structural_r7": {"rank": 7, "columns": 2},
    "cm_bishape_structural_r9": {"rank": 9, "columns": 2},
}

SUPPORTED_PRESETS = tuple(sorted(TARGETS))

# Loading the verifier pulls in the shared helper, which sets the
# process-wide mpmath precision. This module applies that precision
# deliberately inside its entry point and restores the caller's on exit.
WORKING_DPS = 90


def _highest_weight(rank):
    """Two columns at the given rank."""
    return [2, 2] + [0] * (rank - 2)


def _load_verifier():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "verify_cm_bishape_part3.py")
    spec = importlib.util.spec_from_file_location("verify_cm_bishape_part3", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load " + path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _closure_status(rank):
    """Whether diagonal bi-shapes cover the target at one squaring, at this rank.

    Delegates to the verifier's general criterion rather than restating it, so
    the provider and the printed module can never drift apart. The criterion is
    irreducibility of both squares, decided by two evaluations of the Weyl
    dimension formula; it does not depend on the dimension alone.
    """
    verifier = _load_verifier()
    verdict = verifier.block_coverage_criterion(_highest_weight(rank))
    if verdict["diagonal_blocks_cover_target_at_this_squaring"]:
        return "applicable", verdict, (
            "Every nonzero square is irreducible at this rank, so diagonal "
            "bi-shapes span the target AT ONE SQUARING. That is not a "
            "statement that the induction closes; the next step squares a "
            "different module."
        )
    reducible = []
    if not verdict["symmetric_square_is_irreducible"]:
        reducible.append(
            "Sym^2 L has dimension "
            + str(verdict["symmetric_square_dimension"])
            + " but its Cartan square constituent only "
            + str(verdict["cartan_square_dimension"])
        )
    if not verdict["alternating_square_is_irreducible"]:
        reducible.append(
            "Lambda^2 L has dimension "
            + str(verdict["alternating_square_dimension"])
            + " but its leading constituent only "
            + str(verdict["alternating_square_leading_constituent_dimension"])
        )
    return "inapplicable", verdict, (
        "The diagonal bi-shapes do not span the second symmetric power at "
        "this target, because " + "; and ".join(reducible) + ". Since the "
        "target has dimension (dim Sym^2 L)^2 + (dim Lambda^2 L)^2 and the "
        "diagonal total is the sum of squared dimensions over the irreducible "
        "constituents, which strictly refine those two, the diagonal total is "
        "strictly smaller. So diagonal bi-shapes do not span the target at this "
        "squaring, and any route through this step must carry the off-diagonal "
        "same-parity sesquilinear pairs. That extension is proved in section 4 "
        "of the verifier beside this file, within the scope its published "
        "closure contract states; outside that scope a row depending on the "
        "extension is conditional on it. This module supplies no cost rows "
        "either way."
    )


def evaluate_for_query_costs(spec):
    """Return the structural verdict for a target, or None if not covered.

    Working precision is applied here and the caller's is restored on the way
    out, so asking this module a question does not change the precision of
    whatever asked.
    """
    preset_id = spec.get("preset_id")
    if preset_id not in TARGETS:
        return None
    saved_dps = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = WORKING_DPS, WORKING_DPS
    try:
        return _response(preset_id)
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved_dps


def _response(preset_id):
    """The verdict itself, at this module's working precision."""
    target = TARGETS[preset_id]
    status, verdict, reason = _closure_status(target["rank"])
    return {
        "schema_version": "1.0",
        "preset_id": preset_id,
        "problem_family": "module_lwe_primal",
        "label": "CM Bi-Shape Part 3 (structural prerequisites and closure)",
        "input_model": (
            "primal Module-LWE lattice, free of rank d + m, basis exhibited"
        ),
        "parameters": {
            "rank": target["rank"],
            "columns": target["columns"],
            "highest_weight": list(_highest_weight(target["rank"])),
            "weyl_module_dimension_D": verdict["weyl_module_dimension_D"],
        },
        "applicability_status": status,
        "applicability_scope": (
            "The structural hypotheses the CM route needs, and whether the "
            "second stage of the induction closes on diagonal bi-shapes. Not "
            "a cost statement, and not a statement about the overall result."
        ),
        "applicability_reason": reason,
        "dominant_subroutine": "not applicable; this module supplies no cost rows",
        "estimates": {
            "complete_proved": [],
            # Present and empty rather than omitted. The consuming evaluator
            # defaults a missing bucket to empty, but a reader of this raw
            # response should not have to know that to tell "no withheld
            # figures" from "this module does not report them".
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": [],
        },
        "comparison_summary": (
            "No comparison is offered, because this module supplies no cost "
            "rows. The structural hypotheses hold at this target by exhibited "
            "basis, for the primal lattice. The diagonal-only closure does "
            "not hold at this target. Those two findings point in opposite "
            "directions and both belong in the record: the prerequisites are "
            "met, and one route to using them is obstructed."
        ),
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": [
            "Structural hypotheses: proved for primal lattices at the stated "
            "parameter sets in section 2 of this module, by exhibiting the "
            "basis [[I, 0], [-A, q I]] and matching its determinant against "
            "the index that surjectivity of the congruence map forces.",
            "Kannan-embedded and dualised modules are out of scope. A "
            "signature-forgery analysis uses those, and their Steinitz class "
            "and determinant must be established separately. The non-free "
            "ambient case is open.",
            "Closure: within the rank-two family the shortfall is the exact "
            "count D (D - 1) (D - 2) (3 D + 1) / 6, verified two ways for D "
            "up to 39, zero exactly for D at most 2. On that family the closed "
            "form and the general criterion are independent routes and are "
            "checked to agree at every member.",
            "The criterion is general and the verdict at this target is "
            "established, not indicative: it needs only that one of the two "
            "squares is reducible, which two Weyl dimension evaluations "
            "settle. The exact SIZE of the shortfall is also established at "
            "these weights, from the six multiplicity-one constituents that "
            "Jacobi-Trudi gives at the weight (2, 2): 1395100 at rank 5, "
            "374210256 at rank 7, 22730721552 at rank 9. Nothing is borrowed "
            "from the rank-two family.",
            "The obstruction is not a function of the dimension D. Sym^4 of "
            "the rank-two standard module and the rank-five standard module "
            "both have dimension 5 and the criterion gives opposite verdicts. "
            "The module prints both as negative controls.",
            "An obstruction to this route is not a lower bound against the "
            "result, and not evidence that the result is wrong.",
            "Source module: " + MODULE_PATH,
        ],
    }
