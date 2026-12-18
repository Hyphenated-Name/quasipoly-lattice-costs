#!/usr/bin/env python3
"""Query-costs plugin provider for Module 04: Section 22 Rank-ell Improvement & Multi-Scale Schedule."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import mpmath


MODULE_DIR = pathlib.Path(__file__).resolve().parent
SOURCE_MODULE = "modules/04_rankl_section22_descent"
_EXPECTED_STDOUT_SHA256 = "da2e082caac79ebea13377e36f5a4bd36207533d76de6b62dc1134c68b91a76e"
_EXPECTED_ARCHIVED_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2048, 3),
    (256, 5),
    (256, 7),
    (256, 9),
    (256, 11),
    (256, 12),
)

SUPPORTED_PRESETS = (
    "sec22_rankl_k3_n2048",
    "sec22_rankl_k5_n256",
    "sec22_rankl_k7_n256",
    "sec22_rankl_k9_n256",
    "sec22_rankl_k11_n256",
    "sec22_rankl_k12_n256",
)

_PRESET_MAP = {
    "sec22_rankl_k3_n2048": (2048, 3, "Free rank-3 R-module over Z[x]/(x^2048 + 1) (N=1024 real places; FHE Ring-LWE n=2048 locus)"),
    "sec22_rankl_k5_n256": (256, 5, "Free rank-5 R-module over Z[x]/(x^256 + 1) (N=128 real places; ML-KEM-512 embedding locus)"),
    "sec22_rankl_k7_n256": (256, 7, "Free rank-7 R-module over Z[x]/(x^256 + 1) (N=128 real places; ML-KEM-768 / subsampled ML-DSA-44 locus)"),
    "sec22_rankl_k9_n256": (256, 9, "Free rank-9 R-module over Z[x]/(x^256 + 1) (N=128 real places; ML-KEM-1024 / subsampled ML-DSA-65 locus)"),
    "sec22_rankl_k11_n256": (256, 11, "Free rank-11 R-module over Z[x]/(x^256 + 1) (N=128 real places; idealized subsampled ML-DSA-87 locus)"),
    "sec22_rankl_k12_n256": (256, 12, "Free rank-12 R-module over Z[x]/(x^256 + 1) (N=128 real places; worst-case subsampled ML-DSA-87 locus)"),
}

_PRESET_ALIASES = {
    "sec22-rankl-k3-n2048": "sec22_rankl_k3_n2048",
    "sec22-rankl-k5-n256": "sec22_rankl_k5_n256",
    "sec22-rankl-k7-n256": "sec22_rankl_k7_n256",
    "sec22-rankl-k9-n256": "sec22_rankl_k9_n256",
    "sec22-rankl-k11-n256": "sec22_rankl_k11_n256",
    "sec22-rankl-k12-n256": "sec22_rankl_k12_n256",
    "sec22_rankl_k3_n1024": "sec22_rankl_k3_n2048",
    "sec22_rankl_k5_n128": "sec22_rankl_k5_n256",
    "sec22_rankl_k7_n128": "sec22_rankl_k7_n256",
    "sec22_rankl_k9_n128": "sec22_rankl_k9_n256",
    "sec22_rankl_k11_n128": "sec22_rankl_k11_n256",
    "sec22_rankl_k12_n128": "sec22_rankl_k12_n256",
}

_DEFAULT_CURVE_BETAS_BY_RANK: Dict[Tuple[int, int], Tuple[int, ...]] = {
    (2048, 3): (100, 400, 6144),
    (256, 5): (100, 396, 768),
    (256, 7): (100, 414, 615, 768),
    (256, 9): (100, 614, 768),
    (256, 11): (100, 400, 768),
    (256, 12): (100, 400, 768),
}

_CM_PROVED_SCOPE_NOTE = (
    "Input-universal expected-work upper bound over internal algorithm coins on every admissible free power-of-two cyclotomic "
    "R-module (R = Z[x]/(x^n + 1), n = 2^r >= 2) with positive rational place-independent determinant, valid majorized inputs "
    "and sum-graded integral filtration maps with free Hermitian step targets (cubic modular lift C*(Q*I - A) = -Q*F mod Q*O, "
    "aggregate prefix rank <= 4*N*P^4), common-denominator height domain (P >= 2^32, S <= P, D <= P), Phase-I Gaussian sampler "
    "compilation, exact Schur/augmented PSD acceptance screens, canonical Definition C.2 HNF returns, propagated RankTwo_N "
    "restricted-shear child bit-lengths down to Z, uniform Stage-1 cutoff D_g == D, and Module 03's division-free j_im = zeta_{2n}^{n/2} "
    "off-diagonal R-Hermitian lift + two-copy Cartan closure."
)

_REAL_PROVED_SCOPE_NOTE = (
    "Input-universal expected-work upper bound over internal algorithm coins on every admissible free O_N-module (delta = 2*k) "
    "with positive rational determinant, valid majorized inputs and ordinary Weyl integral filtration maps, common-denominator "
    "trace-basis height domain (P >= 2^32, S <= P, D <= P), Phase-I Gaussian sampler compilation, exact PSD acceptance screens, "
    "canonical Definition C.2 HNF returns, propagated RankTwo_N restricted-shear child bit-lengths down to Z, and uniform Stage-1 cutoff D_g == D."
)

_CM_UNVERIFIED_SCOPE_NOTE = (
    "Uses conjugate-invariant CM bi-shapes over Q(zeta_{2n})/O_N with a single uniform Stage-1 cutoff D_g == D "
    "across all 1 <= g <= k - 1 (preserving Section 21.1 descending-l SquareRoot induction); conditional on "
    "Module 03's off-diagonal CM Hermitian lift proof."
)

_CM_UNVERIFIED_OBLIGATIONS = [
    "Off-diagonal conjugate-invariant CM Hermitian lift proof from Module 03 on free power-of-two cyclotomic R-modules with rational place-independent determinant.",
    "Canonical-term slope detection threshold (ordinary real Delta > 3*eta/8; CM twice-degree 2*Delta > 3*eta/8 at eta = 1/(2N)) and common-cleared root input height <= 30*n*k in terminating executions per Proposition 17.14 / Remark 23.9.",
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _strict_int(val: Any, name: str) -> int:
    _require(isinstance(val, int) and not isinstance(val, bool), f"{name} must be an exact integer, got {val!r}")
    return int(val)


def _check_pos_float(val: Any, name: str, floor: float = 100.0) -> float:
    _require(isinstance(val, (int, float)) and not isinstance(val, bool), f"{name} must be numeric, got {val!r}")
    fv = float(val)
    _require(math.isfinite(fv) and fv > floor, f"{name}={fv} failed domain check (> {floor})")
    return fv


def _is_m03_cm_closure_proved(n_ring: int, k_rk: int, proved_row: Dict[str, Any]) -> bool:
    """Read the CM algebraic closure contract for the stated row scope (`n = 2^r >= 16, 3 <= k <= 12`)."""
    if n_ring < 16 or (n_ring & (n_ring - 1)) != 0 or k_rk < 3 or k_rk > 12:
        return False
    count = proved_row.get("multiscale_inequalities_certified_80digit")
    if type(count) is not int or count < 50:
        return False
    m03_stdout = MODULE_DIR.parent / "03_cm_bishape_part3" / "stdout.json"
    if not m03_stdout.exists():
        return False
    try:
        m03_data = json.loads(m03_stdout.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(m03_data, dict):
        return False
    blk = m03_data.get("off_diagonal_cm_closure")
    return (
        isinstance(blk, dict)
        and blk.get("proved_in_this_release") is True
        and blk.get("ring_scope") == "power_of_two_cyclotomic_Z_zeta_2n_n_ge_2"
        and blk.get("ambient_module_scope") == (
            "free_R_module_with_rational_place_independent_det"
        )
    )


def _validate_proved_row_contract(pr: Dict[str, Any], *, require_archived_domain: bool) -> None:
    """Validate a Section-4 proved row's types, input cap, height domain (P, S, HNF), and strict multiscale ordering."""
    _require(isinstance(pr, dict), f"Proved row must be a dict, got {type(pr).__name__}")
    n_r = pr.get("n")
    k_r = pr.get("k")
    _require(type(n_r) is int and n_r >= 16 and (n_r & (n_r - 1)) == 0, f"Invalid proved row n={n_r!r}")
    if require_archived_domain:
        _require(type(k_r) is int and 3 <= k_r <= 12, f"Archived proved row k={k_r!r} outside [3, 12]")
    else:
        _require(type(k_r) is int and 2 <= k_r <= 16, f"Custom row k={k_r!r} outside [2, 16]")
    N_r = n_r // 2
    if "N" in pr:
        _require(type(pr["N"]) is int and pr["N"] == N_r, f"Mismatched N={pr['N']!r} vs n//2={N_r}")
    if "delta_real_on" in pr:
        _require(type(pr["delta_real_on"]) is int and pr["delta_real_on"] == 2 * k_r, "Mismatched delta_real_on")
    beta_b = pr.get("beta_input_bits")
    _require(type(beta_b) is int and beta_b == 30 * n_r * k_r, f"beta_input_bits={beta_b!r} != 30*n*k={30 * n_r * k_r}")
    cnt80 = pr.get("multiscale_inequalities_certified_80digit")
    _require(type(cnt80) is int and cnt80 >= 50, f"Invalid multiscale_inequalities_certified_80digit={cnt80!r}")
    log2_N_r = N_r.bit_length() - 1
    p_floor = max(32, log2_N_r)
    for p_k, s_k, h_k, c0, cN, cP in (
        ("real_on_base_log2_P", "real_on_base_log2_S", "real_on_base_hnf_out_height_log2_ub", 138, 18, 8),
        ("real_on_log2_P", "real_on_log2_S", "real_on_hnf_out_height_log2_ub", 138, 18, 8),
        ("cm_base_log2_P", "cm_base_log2_S", "cm_base_hnf_out_height_log2_ub", 145, 28, 18),
        ("cm_log2_P", "cm_log2_S", "cm_hnf_out_height_log2_ub", 145, 28, 18),
    ):
        pv, sv, hv = pr.get(p_k), pr.get(s_k), pr.get(h_k)
        _require(type(pv) is int and pv >= p_floor, f"Invalid {p_k}={pv!r} (< {p_floor})")
        _require(type(sv) is int and 1 <= sv <= pv, f"Invalid {s_k}={sv!r} vs {p_k}={pv!r}")
        exp_h = c0 + cN * log2_N_r + cP * pv + sv
        _require(type(hv) is int and hv == exp_h, f"Invalid {h_k}={hv!r} != {exp_h}")
    re_ms_g = _check_pos_float(pr.get("real_on_e2e_log2_gates_ub"), "real_on_e2e_log2_gates_ub", 1e5)
    re_bs_g = _check_pos_float(pr.get("real_on_base_e2e_log2_gates_ub"), "real_on_base_e2e_log2_gates_ub", 1e5)
    re_ms_c = _check_pos_float(pr.get("real_on_classical_poly_ops_log2_ub"), "real_on_classical_poly_ops_log2_ub", 100.0)
    re_bs_c = _check_pos_float(pr.get("real_on_base_classical_poly_ops_log2_ub"), "real_on_base_classical_poly_ops_log2_ub", 100.0)
    cm_ms_g = _check_pos_float(pr.get("multiscale_e2e_log2_gates_ub"), "multiscale_e2e_log2_gates_ub", 1e5)
    cm_bs_g = _check_pos_float(pr.get("base_e2e_log2_gates_ub"), "base_e2e_log2_gates_ub", 1e5)
    cm_ms_c = _check_pos_float(pr.get("classical_poly_ops_log2_ub"), "classical_poly_ops_log2_ub", 100.0)
    cm_bs_c = _check_pos_float(pr.get("base_classical_poly_ops_log2_ub"), "base_classical_poly_ops_log2_ub", 100.0)
    _require(re_bs_g > re_ms_g and re_bs_c > re_ms_c, "Real uniform > multiscale ordering violated")
    _require(cm_bs_g > cm_ms_g and cm_bs_c > cm_ms_c, "CM uniform > multiscale ordering violated")


_VERIFIER_MOD_CACHE: Dict[str, Any] = {}


def _load_verifier_module() -> Any:
    if "mod" in _VERIFIER_MOD_CACHE:
        return _VERIFIER_MOD_CACHE["mod"]
    vpath = MODULE_DIR / "verify_rankl_section22_descent.py"
    spec = importlib.util.spec_from_file_location("mod04_verifier", str(vpath))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {vpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _VERIFIER_MOD_CACHE["mod"] = mod
    return mod


def _load_validated_cache() -> Dict[str, Any]:
    stdout_path = MODULE_DIR / "stdout.json"
    _require(stdout_path.exists(), f"Missing {stdout_path}")
    raw_bytes = stdout_path.read_bytes()
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    _require(
        got_sha == _EXPECTED_STDOUT_SHA256,
        f"Module 04 stdout.json SHA-256 mismatch against pinned certificate ({got_sha} != {_EXPECTED_STDOUT_SHA256})",
    )
    raw = json.loads(raw_bytes.decode("utf-8"))
    _require(isinstance(raw, dict), f"Malformed stdout.json root type: {type(raw).__name__}")
    _require("section_4_multiscale_and_offcone_witness" in raw and "section_5_rankl_cost_tables" in raw, "Missing Module 04 sections in stdout.json")
    s4 = raw["section_4_multiscale_and_offcone_witness"]
    s5 = raw["section_5_rankl_cost_tables"]
    _require(isinstance(s4, dict) and isinstance(s5, dict), "Malformed section_4 or section_5 in Module 04 stdout.json")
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
        "Invalid construction_23_4_ranktwo_recursion_proof_check in Module 04 stdout.json",
    )
    br_chk = s4.get("arithmetic_and_sampler_bridge_proof_check")
    _require(
        isinstance(br_chk, dict)
        and br_chk.get("aggregate_hermitian_prefix_rank_d4_verified") is True
        and br_chk.get("cubic_modular_lift_extension_verified") is True
        and br_chk.get("phase1_gluing_coset_multiplier_and_20bit_reserve_verified") is True,
        "Invalid arithmetic_and_sampler_bridge_proof_check in Module 04 stdout.json",
    )
    p_tbl = s4.get("proved_multiscale_cm_bishape_table")
    h_tbl = s5.get("heuristic_table")
    _require(isinstance(p_tbl, list) and len(p_tbl) == 6, "Invalid proved_multiscale_cm_bishape_table")
    _require(isinstance(h_tbl, list) and len(h_tbl) == 6, "Invalid section_5 heuristic_table")
    for p_row in p_tbl:
        _validate_proved_row_contract(p_row, require_archived_domain=True)
    _require(
        tuple((r.get("n"), r.get("k")) for r in p_tbl) == _EXPECTED_ARCHIVED_PAIRS,
        "Archived Section-4 proved_multiscale_cm_bishape_table (n, k) pair inventory mismatch",
    )
    _require(
        tuple((r.get("n"), r.get("k")) for r in h_tbl if isinstance(r, dict)) == _EXPECTED_ARCHIVED_PAIRS,
        "Archived Section-5 heuristic_table (n, k) pair inventory mismatch",
    )
    return raw


def _unknown_response(preset_id: str, reason: str, params_echo: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "preset_id": preset_id or "custom_sec22_unknown",
        "problem_family": "section22_rankl_bishape_part3",
        "label": f"Section 22 query ({preset_id or 'custom'})",
        "input_model": "Free R-module over Z[x]/(x^n + 1)",
        "parameters": dict(params_echo) if isinstance(params_echo, dict) else {},
        "applicability_status": "unknown",
        "applicability_scope": "Power-of-two cyclotomic Part 3 range (n=2^r >= 16; [Proved] real 2 <= k <= 12 / CM 3 <= k <= 12; conditional custom k <= 16; integer 50 <= beta <= 4*n)",
        "applicability_reason": reason,
        "dominant_subroutine": "unknown",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": [],
        },
        "comparison_summary": f"Query outside validated Module 04 parameter domain: {reason}",
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": [],
    }


def _extract_beta_and_sweep(spec: Dict[str, Any], n_ring: int) -> Tuple[Optional[int], bool]:
    params = spec.get("parameters")
    p_dict = params if isinstance(params, dict) else {}

    seen_betas: List[int] = []
    for src_d in (spec, p_dict):
        for bk in ("beta", "bkz_beta"):
            if bk in src_d and src_d[bk] is not None:
                seen_betas.append(_strict_int(src_d[bk], bk))
    _require(len(set(seen_betas)) <= 1, f"Conflicting beta / bkz_beta parameters: {seen_betas}")

    b_req: Optional[int] = seen_betas[0] if seen_betas else None
    if b_req is not None:
        max_b = 8 * (n_ring // 2)
        _require(50 <= b_req <= max_b, f"Requested beta={b_req} outside [50, {max_b}]")

    seen_sweeps: List[bool] = []
    for src_d in (spec, p_dict):
        if "show_beta_sweep" in src_d and src_d["show_beta_sweep"] is not None:
            sw_val = src_d["show_beta_sweep"]
            _require(isinstance(sw_val, bool), f"show_beta_sweep must be bool, got {sw_val!r}")
            seen_sweeps.append(sw_val)
    _require(len(set(seen_sweeps)) <= 1, f"Conflicting show_beta_sweep parameters: {seen_sweeps}")
    return b_req, (seen_sweeps[0] if seen_sweeps else False)


def _format_bkz_curve_row(pt: Dict[str, Any], beta_in: int, *, cm_proved: bool) -> Dict[str, Any]:
    beta_v = int(pt["beta"])
    b_eff = int(pt.get("effective_beta", beta_v))
    ell_v = int(pt["best_ell"])
    d_in = int(pt["inner_z_dim"])
    gates_v = _check_pos_float(pt["e2e_log2_quantum_gates"], f"bkz_beta_{beta_v}_gates", 1e5)
    in_cl = _check_pos_float(pt["inner_per_call_log2_classical_ops"], f"bkz_beta_{beta_v}_in_cl", 10.0)
    out_vis = _check_pos_float(pt["outer_log2_visits"], f"bkz_beta_{beta_v}_visits", 10.0)
    tot_cl = in_cl + out_vis
    cm_suffix = "" if cm_proved else "; conditional on Module 03 CM lift"
    cm_assump_suffix = (
        "Module 03 off-diagonal CM Hermitian lift on free rational-determinant power-of-two cyclotomic modules."
        if cm_proved
        else "conditional on Module 03's off-diagonal CM Hermitian lift."
    )
    is_hkz = b_eff == d_in
    if is_hkz:
        alg_id = f"rankl_hkz_ell{ell_v}_beta{beta_v}_sec22_heuristic" if beta_v != d_in else f"rankl_hkz_ell{ell_v}_sec22_heuristic"
        desc = (
            f"Section 22 rank-ell={ell_v} hybrid descent at block-size allowance beta={beta_v} reaching full inner-dimension HKZ "
            f"(effective beta = N*ell = {d_in}, quantum gates + ~2^{in_cl:.1f} classical sieve ops/visit for common-cleared root input height <= {beta_in}{cm_suffix})"
        )
        inner_str = (
            f"classical inner-dimension HKZ sieve on Z-dim {d_in} (~2^{in_cl} classical ops per call across ~2^{out_vis} outer visits; "
            f"reported separately in classical ops, not merged with quantum gates)"
        )
        assump = (
            "Heuristic typical-case Part 3 concentration; unsmoothed discrete-Gaussian higher-rank Lemma 22.9 tail at ell >= 3; "
            "Davidson-Szarek Wishart spectral envelope + GPV inner lattice profile; BDGL16 classical HKZ sieve on (Form) + exact HKZ (Submodule); "
            + cm_assump_suffix
        )
    else:
        alg_id = f"rankl_bkz_beta{beta_v}_sec22_heuristic"
        desc = (
            f"Section 22 rank-ell={ell_v} hybrid descent with classical BKZ-{beta_v} (~2^{in_cl:.1f} classical sieve ops/visit) on (Form) "
            f"+ quantum Approx/RankTwo tower on (Submodule) (Z-dim {d_in}, [CN11] delta_0={pt['delta_0_cn11']}, common-cleared root input height <= {beta_in}{cm_suffix})"
        )
        inner_str = (
            f"classical BKZ-{beta_v} on Z-dim {d_in} (~2^{in_cl} classical ops per call charging 8*{d_in} tours * {ell_v} columns across ~2^{out_vis} outer visits; "
            f"reported separately in classical ops, not merged with quantum gates) paired with quantum Approx(delta={ell_v}) + RankTwo tower on Stage 1 (Submodule)"
        )
        assump = (
            f"Heuristic typical-case Part 3 concentration; unsmoothed discrete-Gaussian higher-rank Lemma 22.9 tail at ell={ell_v}; "
            f"Chen-Nguyen [CN11] root-Hermite factor delta_0({b_eff})={pt['delta_0_cn11']} on (Form) paired with quantum Stage 1 (Submodule); "
            + cm_assump_suffix
        )
    return {
        "algorithm_id": alg_id,
        "description": desc,
        "value": gates_v,
        "unit": "log2_elementary_quantum_gates",
        "direction": "estimate",
        "evidence_tag": "[Heuristic]" if cm_proved else "[Heuristic + Conditional CM lift]",
        "conditional_cm_lift": not cm_proved,
        "blocksize_beta": b_eff,
        "inner_classical_ops_per_visit_log2": in_cl,
        "inner_classical_ops_log2": tot_cl,
        "scope_note": _CM_PROVED_SCOPE_NOTE if cm_proved else _CM_UNVERIFIED_SCOPE_NOTE,
        "source_module": SOURCE_MODULE,
        "inner_subroutine_cost": inner_str,
        "scaling_in_n": "exponential",
        "scaling_parameter": "ring_degree_N_at_fixed_ell_and_fixed_or_full_beta",
        "assumptions": assump,
    }


def _build_response(
    preset_id: str,
    label: str,
    n_ring: int,
    k_rk: int,
    proved_row: Dict[str, Any],
    h_row: Dict[str, Any],
    *,
    selected_curve_pts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    _validate_proved_row_contract(proved_row, require_archived_domain=False)
    N_pl = n_ring // 2
    delta_real = 2 * k_rk
    beta_in = int(proved_row["beta_input_bits"])
    real_in_domain = (16 <= n_ring and (n_ring & (n_ring - 1)) == 0 and 2 <= k_rk <= 12)
    cm_in_domain = (16 <= n_ring and (n_ring & (n_ring - 1)) == 0 and 3 <= k_rk <= 12)
    cm_proved = cm_in_domain and _is_m03_cm_closure_proved(n_ring, k_rk, proved_row)
    if cm_proved:
        cm_scope_note = _CM_PROVED_SCOPE_NOTE
    elif not cm_in_domain:
        cm_scope_note = (
            f"Conjugate-invariant CM bi-shape scalar recurrence evaluated at k = {k_rk}, outside Module 04's proved "
            f"CM caller and modular-lift work-envelope domain (3 <= k <= 12); withheld as [Conditional Subroutine]."
        )
    else:
        cm_scope_note = _CM_UNVERIFIED_SCOPE_NOTE
    cm_heur_tag = "[Heuristic]" if (16 <= n_ring and (n_ring & (n_ring - 1)) == 0 and _is_m03_cm_closure_proved(n_ring, min(12, max(3, k_rk)), proved_row)) else "[Heuristic + Conditional CM lift]"

    for req_key in (
        "real_on_e2e_log2_gates_ub",
        "real_on_base_e2e_log2_gates_ub",
        "real_on_classical_poly_ops_log2_ub",
        "real_on_base_classical_poly_ops_log2_ub",
        "base_e2e_log2_gates_ub",
        "multiscale_e2e_log2_gates_ub",
        "classical_poly_ops_log2_ub",
        "base_classical_poly_ops_log2_ub",
    ):
        _require(req_key in proved_row, f"Missing required proved_row field {req_key!r}")
    real_ms_e2e = _check_pos_float(proved_row["real_on_e2e_log2_gates_ub"], "real_on_e2e_log2_gates_ub", 1e5)
    real_base_e2e = _check_pos_float(proved_row["real_on_base_e2e_log2_gates_ub"], "real_on_base_e2e_log2_gates_ub", 1e5)
    _require(real_base_e2e > real_ms_e2e, "Expected uniform real_on_base_e2e_log2_gates_ub > real_on_e2e_log2_gates_ub")
    real_ms_cl = _check_pos_float(proved_row["real_on_classical_poly_ops_log2_ub"], "real_on_classical_poly_ops_log2_ub", 100.0)
    real_base_cl = _check_pos_float(proved_row["real_on_base_classical_poly_ops_log2_ub"], "real_on_base_classical_poly_ops_log2_ub", 100.0)
    _require(real_base_cl > real_ms_cl, "Expected uniform real_on_base_classical_poly_ops_log2_ub > real_on_classical_poly_ops_log2_ub")
    base_e2e = _check_pos_float(proved_row["base_e2e_log2_gates_ub"], "base_e2e_log2_gates_ub", 1e5)
    ms_e2e = _check_pos_float(proved_row["multiscale_e2e_log2_gates_ub"], "multiscale_e2e_log2_gates_ub", 1e5)
    _require(base_e2e > ms_e2e, "Expected uniform base_e2e_log2_gates_ub > multiscale_e2e_log2_gates_ub")
    cm_ms_cl = _check_pos_float(proved_row["classical_poly_ops_log2_ub"], "classical_poly_ops_log2_ub", 100.0)
    cm_base_cl = _check_pos_float(proved_row["base_classical_poly_ops_log2_ub"], "base_classical_poly_ops_log2_ub", 100.0)
    _require(cm_base_cl > cm_ms_cl, "Expected uniform base_classical_poly_ops_log2_ub > classical_poly_ops_log2_ub")

    real_ell2_e2e = _check_pos_float(h_row["real_on_without_bkz_ell2_e2e_log2_gates"], "real_ell2_e2e", 1e5)
    real_qa_e2e = _check_pos_float(h_row["real_on_without_bkz_quantum_approx_e2e_log2_gates"], "real_qa_e2e", 1e5)
    real_qa_ell = int(h_row["real_on_quantum_approx_best_ell"])

    ell2_e2e = _check_pos_float(h_row["ell2_multiscale_4assumption_e2e_log2_gates"], "ell2_e2e", 1e5)
    qa_e2e = _check_pos_float(h_row["quantum_approx_e2e_log2_gates"], "qa_e2e", 1e5)

    universal_cost_semantics = (
        "Input-universal expected-work upper bound over internal randomized Gaussian sampler and trial coins "
        "(holds for every admissible input in scope with zero input-distribution assumption; almost-sure termination per Proposition 17.14 / Remark 23.9)."
    )

    real_proved_rows: List[Dict[str, Any]] = [
        {
            "algorithm_id": "real_on_multiscale_subroutine_part3_proved",
            "problem_model": "worst_case_input_universal",
            "cost_semantics": universal_cost_semantics,
            "description": (
                f"Quasi-polynomial real-subfield O_{N_pl} (rank delta={delta_real}) Part 3 + Part 5 input-universal expected-gate subroutine bound "
                f"(Theorem M04.7 Cauchy-Schwarz-optimal 2-mantissa dyadic Richardson sketch weights 1749/512, 1236/512 with uniform Stage-1 cutoff D_g == D, "
                f"full {N_pl.bit_length() - 1}-step Section 23 RankTwo_{N_pl} dyadic tower with propagated Definition C.2 restricted-shear child bit-lengths down to Z, "
                f"canonical-term detection threshold Delta > 3*eta/8 at eta = 1/(2N), and common-cleared root input height <= {beta_in}; no CM lift required)"
            ),
            "value": real_ms_e2e,
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Proved]",
            "scope_note": _REAL_PROVED_SCOPE_NOTE,
            "source_module": SOURCE_MODULE,
            "classical_poly_ops_log2_ub": real_ms_cl,
            "inner_subroutine_cost": (
                f"full {N_pl.bit_length() - 1}-step pure-quantum Section 23 RankTwo_{N_pl} dyadic tower included in value "
                f"(composed recursive classical bit-operations <= 2^{real_ms_cl} including caller, restriction, child return, and 2D Gauss base)"
            ),
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
        {
            "algorithm_id": "real_on_subroutine_part3_proved",
            "problem_model": "worst_case_input_universal",
            "cost_semantics": universal_cost_semantics,
            "description": (
                f"Quasi-polynomial real-subfield O_{N_pl} (rank delta={delta_real}) Part 3 + Part 5 input-universal expected-gate subroutine bound "
                f"(unmodified Section 21 uniform dyadic sketch schedule with uniform Stage-1 cutoff D_g == D, "
                f"full {N_pl.bit_length() - 1}-step Section 23 RankTwo_{N_pl} dyadic tower with propagated Definition C.2 restricted-shear child bit-lengths down to Z, "
                f"canonical-term detection threshold Delta > 3*eta/8 at eta = 1/(2N), and common-cleared root input height <= {beta_in}; no CM lift required)"
            ),
            "value": real_base_e2e,
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Proved]",
            "scope_note": _REAL_PROVED_SCOPE_NOTE,
            "source_module": SOURCE_MODULE,
            "classical_poly_ops_log2_ub": real_base_cl,
            "inner_subroutine_cost": (
                f"full {N_pl.bit_length() - 1}-step pure-quantum Section 23 RankTwo_{N_pl} dyadic tower included in value "
                f"(composed recursive classical bit-operations <= 2^{real_base_cl} including caller, restriction, child return, and 2D Gauss base)"
            ),
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
    ]

    cm_desc_tail = (
        "; off-diagonal CM closure proved in Module 03)"
        if cm_proved
        else (
            f"; withheld outside Module 04's proved 3 <= k <= 12 caller/modular-lift domain at k = {k_rk})"
            if not cm_in_domain
            else "; conditional on Module 03 CM Hermitian lift)"
        )
    )
    cm_noun = "input-universal expected-gate subroutine bound" if cm_proved else "conditional subroutine reference"
    cm_ms_row: Dict[str, Any] = {
        "algorithm_id": "cm_bishape_multiscale_part3_proved" if cm_proved else "conditional_cm_bishape_multiscale_subroutine_gates",
        "description": (
            f"Quasi-polynomial conjugate-invariant CM bi-shape Part 3 + Part 5 {cm_noun} over R = Z[x]/(x^{n_ring} + 1) "
            f"(Theorem M04.7 Cauchy-Schwarz-optimal 2-mantissa dyadic Richardson sketch schedule 1749/512, 1236/512 "
            f"with uniform Stage-1 cutoff D_g == D, ell=2 + full {N_pl.bit_length() - 1}-step RankTwo_{N_pl} tower with propagated Definition C.2 restricted-shear child bit-lengths, "
            f"twice-degree CM polygon gap 2*Delta > 3*eta/8 at eta = 1/(2N), and common-cleared root input height <= {beta_in}"
            + cm_desc_tail
        ),
        "value": ms_e2e,
        "unit": "log2_elementary_quantum_gates",
        "direction": "<=",
        "evidence_tag": "[Proved]" if cm_proved else "[Conditional Subroutine]",
        "scope_note": cm_scope_note,
        "source_module": SOURCE_MODULE,
        "classical_poly_ops_log2_ub": cm_ms_cl,
        "inner_subroutine_cost": (
            f"full {N_pl.bit_length() - 1}-step pure-quantum Section 23 RankTwo_{N_pl} dyadic tower included in value "
            f"(composed recursive classical bit-operations <= 2^{cm_ms_cl} including CM caller, modular lifts, PSD screens, restriction, child return, and 2D Gauss base)"
        ),
        "scaling_in_n": "quasi_polynomial",
        "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
    }
    cm_base_row: Dict[str, Any] = {
        "algorithm_id": "cm_bishape_part3_proved" if cm_proved else "conditional_cm_bishape_subroutine_gates",
        "description": (
            f"Quasi-polynomial conjugate-invariant CM bi-shape Part 3 + Part 5 {cm_noun} over R = Z[x]/(x^{n_ring} + 1) "
            f"(uniform 10-bit dyadic sketch schedule with uniform Stage-1 cutoff D_g == D, ell=2 + full {N_pl.bit_length() - 1}-step RankTwo_{N_pl} tower "
            f"with propagated Definition C.2 restricted-shear child bit-lengths, twice-degree CM polygon gap 2*Delta > 3*eta/8 at eta = 1/(2N), and common-cleared root input height <= {beta_in}"
            + cm_desc_tail
        ),
        "value": base_e2e,
        "unit": "log2_elementary_quantum_gates",
        "direction": "<=",
        "evidence_tag": "[Proved]" if cm_proved else "[Conditional Subroutine]",
        "scope_note": cm_scope_note,
        "source_module": SOURCE_MODULE,
        "classical_poly_ops_log2_ub": cm_base_cl,
        "inner_subroutine_cost": (
            f"full {N_pl.bit_length() - 1}-step pure-quantum Section 23 RankTwo_{N_pl} dyadic tower included in value "
            f"(composed recursive classical bit-operations <= 2^{cm_base_cl} including CM caller, modular lifts, PSD screens, restriction, child return, and 2D Gauss base)"
        ),
        "scaling_in_n": "quasi_polynomial",
        "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
    }

    if not real_in_domain:
        withheld_real_ids = ("real_subfield_multiscale_subroutine_gates", "real_subfield_subroutine_gates")
        for idx_rw, r_rw in enumerate(real_proved_rows):
            r_rw.pop("problem_model", None)
            r_rw.pop("cost_semantics", None)
            r_rw["algorithm_id"] = withheld_real_ids[idx_rw]
            r_rw["description"] = (
                r_rw["description"]
                .replace(
                    "input-universal expected-gate subroutine bound (",
                    f"conditional subroutine reference (withheld outside Module 04's proved 4 <= delta <= 24 caller/return domain at delta = {delta_real}; ",
                )
            )
            r_rw["evidence_tag"] = "[Conditional Subroutine]"
            r_rw["scope_note"] = (
                f"Real-subfield O_{N_pl} scalar recurrence evaluated at delta = {delta_real}, outside Module 04's proved "
                f"real caller and <= 24*N-variable return work-envelope domain (4 <= delta <= 24); withheld as [Conditional Subroutine]."
            )
            r_rw["transfer_obligations"] = [
                f"Extend real-route finite-grid caller and <= 24*N-variable return bit-operation envelopes beyond 4 <= delta <= 24 to delta = {delta_real}."
            ]
        cm_obligs = [f"Extend CM-route caller and modular-lift bit-operation envelopes beyond 3 <= k <= 12 to k = {k_rk}."]
        if not _is_m03_cm_closure_proved(n_ring, 3, proved_row):
            cm_obligs.extend(_CM_UNVERIFIED_OBLIGATIONS)
        for c_rw in (cm_ms_row, cm_base_row):
            c_rw["transfer_obligations"] = list(cm_obligs)
        complete_proved = []
        withheld_pending_transfer: List[Dict[str, Any]] = [cm_ms_row, cm_base_row] + real_proved_rows
    elif cm_proved:
        cm_ms_row["problem_model"] = "worst_case_input_universal"
        cm_ms_row["cost_semantics"] = universal_cost_semantics
        cm_base_row["problem_model"] = "worst_case_input_universal"
        cm_base_row["cost_semantics"] = universal_cost_semantics
        complete_proved = [cm_ms_row, cm_base_row] + real_proved_rows
        withheld_pending_transfer = []
    else:
        complete_proved = real_proved_rows
        withheld_pending_transfer = [cm_ms_row, cm_base_row]
        cm_obligs_low = (
            [f"Extend CM-route caller and modular-lift bit-operation envelopes from 3 <= k <= 12 down to k = {k_rk}."]
            if not cm_in_domain
            else list(_CM_UNVERIFIED_OBLIGATIONS)
        )
        for row in withheld_pending_transfer:
            row["transfer_obligations"] = list(cm_obligs_low)

    cm_heur_desc_suffix = "" if cm_proved else "; conditional on Module 03 CM lift"
    cm_heur_assump_suffix = (
        "Module 03 off-diagonal CM Hermitian lift on free rational-determinant power-of-two cyclotomic modules."
        if cm_proved
        else "conditional on Module 03's off-diagonal CM Hermitian lift."
    )

    complete_heuristic: List[Dict[str, Any]] = [
        {
            "algorithm_id": "real_on_quantum_approx_sec22_heuristic",
            "description": (
                f"Quasi-polynomial Without-BKZ real-subfield O_{N_pl} (delta={delta_real}) rank-ell={real_qa_ell} Section 22 descent "
                f"with pure-quantum recursive Approx + RankTwo_{N_pl} tower (0 classical BKZ calls, no CM lift required, common-cleared root input height <= {beta_in})"
            ),
            "value": real_qa_e2e,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "conditional_cm_lift": False,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"pure-quantum recursive Approx(delta={real_qa_ell}) + {N_pl.bit_length() - 1}-step RankTwo_{N_pl} tower (zero classical BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "assumptions": f"Four-assumption typical-case Part 3 concentration over totally real O_{N_pl} (delta={delta_real}, no CM lift) plus unsmoothed discrete-Gaussian higher-rank Lemma 22.9 tail at ell={real_qa_ell}.",
        },
        {
            "algorithm_id": "real_on_without_bkz_4assumption_heuristic",
            "description": (
                f"Quasi-polynomial Without-BKZ real-subfield O_{N_pl} (delta={delta_real}) Part 3 + Part 5 under 4-assumption concentration "
                f"(ell=2 + full {N_pl.bit_length() - 1}-step RankTwo_{N_pl} tower, 0 classical BKZ calls, no CM lift required, common-cleared root input height <= {beta_in})"
            ),
            "value": real_ell2_e2e,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "conditional_cm_lift": False,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"pure-quantum {N_pl.bit_length() - 1}-step Section 23 RankTwo_{N_pl} dyadic tower included in value (no classical BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "assumptions": f"Four-assumption typical-case Part 3 concentration over totally real O_{N_pl} (delta={delta_real}, no CM lift).",
        },
        {
            "algorithm_id": "cm_bishape_4assumption_heuristic",
            "description": (
                f"Quasi-polynomial Without-BKZ conjugate-invariant bi-shape Part 3 + Part 5 under 4-assumption typical-case concentration "
                f"(ell=2 + RankTwo_{N_pl} tower, 0 classical BKZ calls, common-cleared root input height <= {beta_in}{cm_heur_desc_suffix})"
            ),
            "value": ell2_e2e,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_heur_tag,
            "conditional_cm_lift": not cm_proved,
            "scope_note": cm_scope_note,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "none beyond the quantum core (no classical BKZ pre-reduction)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "assumptions": "Four-assumption typical-case Part 3 concentration (GSA/typical Gaussian mass, typical JL sketch variance, sub-Gaussian coset rounding, and empirical Fourier collimation constant c_emp = 2.25); " + cm_heur_assump_suffix,
        },
        {
            "algorithm_id": "rankl_quantum_approx_sec22_heuristic",
            "description": (
                f"Quasi-polynomial Without-BKZ rank-ell={h_row['quantum_approx_best_ell']} Section 22 descent with pure-quantum recursive Approx + RankTwo_{N_pl} tower "
                f"(0 classical BKZ calls, common-cleared root input height <= {beta_in}{cm_heur_desc_suffix})"
            ),
            "value": qa_e2e,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_heur_tag,
            "conditional_cm_lift": not cm_proved,
            "scope_note": cm_scope_note,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "pure-quantum recursive Approx + RankTwo tower on rank-ell O_N-modules (quasi-polynomial in n at fixed k; zero classical BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "assumptions": f"Four-assumption typical-case Part 3 concentration plus unsmoothed discrete-Gaussian higher-rank Lemma 22.9 tail at ell={h_row['quantum_approx_best_ell']}; " + cm_heur_assump_suffix,
        },
    ]
    for pt in selected_curve_pts:
        complete_heuristic.append(_format_bkz_curve_row(pt, beta_in, cm_proved=cm_proved))

    curve_all = h_row.get("bkz_beta_curve", [])
    curve_summary = ", ".join(
        f"beta={p['beta']} (ell={p['best_ell']}, cl/visit~2^{p['inner_per_call_log2_classical_ops']}): {p['e2e_log2_quantum_gates']}"
        for p in selected_curve_pts
    )

    if real_in_domain:
        if cm_proved:
            cm_status_prose = (
                f"Conjugate-invariant CM bi-shape [Proved] input-universal subroutine bounds (Module 03 off-diagonal closure + CM arithmetic/sampler bridge) "
                f"are <= {ms_e2e} (Richardson, classical <= 2^{cm_ms_cl} bit-ops) and <= {base_e2e} (uniform, classical <= 2^{cm_base_cl} bit-ops) log_2 quantum gates."
            )
        elif not cm_in_domain:
            cm_status_prose = (
                f"The CM subroutine figures are in withheld_pending_transfer ([Conditional Subroutine]) because k = {k_rk} lies outside "
                f"Module 04's proved 3 <= k <= 12 CM caller/height domain."
            )
        else:
            cm_status_prose = "The CM subroutine figures are in withheld_pending_transfer pending Module 03 off-diagonal CM closure."
        note_0 = (
            f"Real-subfield O_{N_pl} (delta={delta_real}) [Proved] input-universal subroutine bounds are <= {real_ms_e2e} (Theorem M04.7 2-mantissa Richardson weights 1749/512, 1236/512; "
            f"composed classical <= 2^{real_ms_cl} bit-ops) and <= {real_base_e2e} (Section 21 uniform sketch weights; composed classical <= 2^{real_base_cl} bit-ops) log_2 quantum gates "
            f"(certified in 80-digit mpmath.iv with uniform Stage-1 cutoff D_g == D, full {N_pl.bit_length() - 1}-step Section 23 RankTwo_{N_pl} dyadic tower with propagated Definition C.2 "
            f"restricted-shear child bit-lengths, Proposition 38.1(a) (4*a_1)^n A_0 scaling, and Theorem 37.13 2-bit collimation without 0.5*D+1 pool reuse). "
            + cm_status_prose
        )
        scope_clause = (
            "(both CM bi-shape rank k and real-subfield O_N delta=2*k proved)"
            if cm_proved
            else "(real-subfield O_N delta=2*k proved; CM conditional in withheld_pending_transfer)"
        )
        comp_lead = (
            f"[Proved] input-universal subroutine upper bounds (<=): CM bi-shape {ms_e2e} (Richardson) / {base_e2e} (uniform); "
            f"real-O_{N_pl} {real_ms_e2e} (Richardson) / {real_base_e2e} (uniform) log_2 quantum gates. "
            if cm_proved
            else f"[Proved] input-universal subroutine upper bounds (<=): real-O_{N_pl} {real_ms_e2e} (Richardson) / {real_base_e2e} (uniform) log_2 quantum gates. Conditional CM figures are in withheld_pending_transfer. "
        )
    else:
        note_0 = (
            f"At k = {k_rk} (delta = {delta_real} > 24), complete_proved is empty and all four subroutine figures are withheld in withheld_pending_transfer "
            f"as [Conditional Subroutine] references because Module 04's proved classical caller, modular-lift, and <= 24*N-variable return work envelopes "
            f"cover 2 <= k <= 12 (4 <= delta <= 24) on totally real O_{N_pl} and 3 <= k <= 12 on CM: conditional scalar-recurrence references are "
            f"real-O_{N_pl} <= {real_ms_e2e} (Richardson, classical <= 2^{real_ms_cl}) / <= {real_base_e2e} (uniform, classical <= 2^{real_base_cl}) and "
            f"CM bi-shape <= {ms_e2e} (Richardson, classical <= 2^{cm_ms_cl}) / <= {base_e2e} (uniform, classical <= 2^{cm_base_cl}) log_2 quantum gates."
        )
        scope_clause = (
            f"(both real-subfield O_N delta={delta_real} and CM bi-shape rank k={k_rk} withheld in withheld_pending_transfer "
            "outside Module 04's proved 3 <= k <= 12 / 4 <= delta <= 24 caller/return domain)"
        )
        comp_lead = (
            f"Withheld [Conditional Subroutine] references (complete_proved = []; k = {k_rk}, delta = {delta_real} exceeds Module 04's proved k <= 12 / delta <= 24 caller/return domain): "
            f"CM bi-shape <= {ms_e2e} (Richardson) / <= {base_e2e} (uniform); real-O_{N_pl} <= {real_ms_e2e} (Richardson) / <= {real_base_e2e} (uniform) log_2 quantum gates. "
        )

    notes = [
        note_0,
        (
            f"Pure-quantum (Without BKZ) [Heuristic]: real-O_{N_pl} gives {real_qa_e2e} (recursive quantum Approx, ell={real_qa_ell}) to {real_ell2_e2e} (ell=2); "
            f"CM bi-shape ({cm_heur_tag}) gives {qa_e2e} (recursive quantum Approx, ell={h_row['quantum_approx_best_ell']}) to {ell2_e2e} (ell=2) log_2 quantum gates. "
            f"Hybrid [CN11] BKZ-beta on (Form) + quantum Approx/RankTwo on Stage 1 (Submodule) ({cm_heur_tag}): {curve_summary}."
        ),
        (
            f"Pass custom 'beta' (50 <= beta <= {8 * N_pl}) or 'show_beta_sweep': true (at top level or inside 'parameters') to inspect any block size."
        ),
    ]

    return {
        "schema_version": "1.0",
        "preset_id": preset_id,
        "problem_family": "section22_rankl_bishape_part3",
        "label": label,
        "input_model": (
            f"Part 3 input-universal subroutine model: free R-module X = B R^{k_rk} over R = Z[x]/(x^{n_ring} + 1), "
            f"positive rational place-independent |det_R B|, canonical-term detection threshold (real Delta > 3*eta/8; CM twice-degree 2*Delta > 3*eta/8 at eta = 1/(2N)), "
            f"and common-cleared root input height <= {beta_in} (30*n*k; distinct from total Definition C.2 encoding length, which is propagated separately on recursive RankTwo_N children)"
        ),
        "parameters": {
            "cyclotomic_degree_n": n_ring,
            "real_subfield_degree_N": N_pl,
            "module_rank_k": k_rk,
            "real_subfield_rank_delta": delta_real,
            "bishape_dimension_exponent": k_rk * (k_rk - 1),
            "assumed_input_bit_length_ub": beta_in,
            "cm_off_diagonal_closure_verified_from_m03": cm_proved,
            "evaluated_bkz_betas_available": sorted({int(p["beta"]) for p in curve_all}),
        },
        "applicability_status": "applicable",
        "applicability_scope": (
            "Part 3 + Part 5 input-universal subroutine on free rational-determinant R-modules over power-of-two cyclotomics "
            + scope_clause
            + ", detection threshold at eta = 1/(2N), common-cleared root input height <= 30*n*k"
        ),
        "applicability_reason": (
            "Theorem M04.1 (rank-ell Lemma 22.1 unitriangular shear rounding) and Theorem M04.7 (80-digit mpmath.iv Cauchy-Schwarz-optimal 2-mantissa dyadic Richardson sketch weights "
            "1749/512, 1236/512 with uniform Stage-1 cutoff D_g == D) apply to free R-modules of rank k >= 2 over Z[x]/(x^n + 1) under canonical-term detection at eta = 1/(2N) and common-cleared root input height <= 30*n*k."
        ),
        "dominant_subroutine": "Part 5 Kuperberg collimation sampler at peak Weyl-module rank M_all (plus full RankTwo_N tower, state-prep, QFT, Babai, and outer-loop visit overheads)",
        "estimates": {
            "complete_proved": complete_proved,
            "withheld_pending_transfer": withheld_pending_transfer,
            "complete_heuristic": complete_heuristic,
            "bkz_baselines": [],
        },
        "comparison_summary": (
            comp_lead
            + f"Pure-quantum Without-BKZ [Heuristic]: {real_qa_e2e}..{real_ell2_e2e} (real O_{N_pl}), {qa_e2e}..{ell2_e2e} (CM {cm_heur_tag}). "
            f"Hybrid [CN11] BKZ-beta ({cm_heur_tag}): {curve_summary}."
        ),
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": notes,
    }


def _select_curve_points(
    n_ring: int,
    k_rk: int,
    h_row: Dict[str, Any],
    b_req: Optional[int],
    show_sweep: bool,
) -> List[Dict[str, Any]]:
    curve_all: List[Dict[str, Any]] = list(h_row.get("bkz_beta_curve", []))
    by_beta = {int(p["beta"]): p for p in curve_all}
    if b_req is not None:
        if b_req in by_beta:
            return [by_beta[b_req]]
        vmod = _load_verifier_module()
        return [vmod.evaluate_bkz_beta_point(n_ring, k_rk, b_req)]
    if show_sweep:
        return curve_all
    default_betas = _DEFAULT_CURVE_BETAS_BY_RANK.get((n_ring, k_rk), (100, 400, 6 * (n_ring // 2)))
    selected: List[Dict[str, Any]] = []
    seen_hkz: set[Tuple[int, int]] = set()
    for b_v in default_betas:
        if b_v in by_beta:
            pt = by_beta[b_v]
            if pt.get("mode") == "sieve_hkz":
                hk = (int(pt["best_ell"]), int(pt["effective_beta"]))
                if hk in seen_hkz:
                    continue
                seen_hkz.add(hk)
            selected.append(pt)
    return selected if selected else curve_all[:3]


def evaluate_for_query_costs(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(spec, dict):
        return None
    raw_id = str(spec.get("preset_id") or spec.get("preset") or "").strip()
    preset = _PRESET_ALIASES.get(raw_id.lower(), raw_id.lower())
    fam = str(spec.get("problem_family", "")).strip().lower()

    if preset not in _PRESET_MAP and fam not in {"section22_rankl", "section22_rankl_bishape_part3"}:
        return None

    saved_dps = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        if preset in _PRESET_MAP:
            n_ring, k_rk, label = _PRESET_MAP[preset]
            params_p = spec.get("parameters")
            p_sub = params_p if isinstance(params_p, dict) else {}
            try:
                for nk in ("n", "cyclotomic_degree_n"):
                    for src_d in (spec, p_sub):
                        if nk in src_d and src_d[nk] is not None:
                            if _strict_int(src_d[nk], nk) != n_ring:
                                raise ValueError(f"Preset {preset!r} has fixed n={n_ring}, got {nk}={src_d[nk]!r}")
                for kk in ("k", "k_star", "k_rank", "module_rank_k"):
                    for src_d in (spec, p_sub):
                        if kk in src_d and src_d[kk] is not None:
                            if _strict_int(src_d[kk], kk) != k_rk:
                                raise ValueError(f"Preset {preset!r} has fixed k={k_rk}, got {kk}={src_d[kk]!r}")
                b_req, show_sweep = _extract_beta_and_sweep(spec, n_ring)
                cached_data = _load_validated_cache()
            except (ValueError, TypeError, OSError) as exc:
                return _unknown_response(raw_id or preset, str(exc), {"cyclotomic_degree_n": n_ring, "module_rank_k": k_rk})
            proved_list = cached_data["section_4_multiscale_and_offcone_witness"]["proved_multiscale_cm_bishape_table"]
            h_list = cached_data["section_5_rankl_cost_tables"]["heuristic_table"]
            p_match = next((r for r in proved_list if r.get("n") == n_ring and r.get("k") == k_rk), None)
            h_match = next((r for r in h_list if r.get("n") == n_ring and r.get("k") == k_rk), None)
            _require(p_match is not None and h_match is not None, f"Missing (n={n_ring}, k={k_rk}) row in Module 04 stdout.json")
            sel_pts = _select_curve_points(n_ring, k_rk, h_match, b_req, show_sweep)
            return _build_response(raw_id or preset, label, n_ring, k_rk, p_match, h_match, selected_curve_pts=sel_pts)

        params = spec.get("parameters")
        p_dict = params if isinstance(params, dict) else {}
        try:
            n_cands: List[int] = []
            for nk in ("n", "cyclotomic_degree_n"):
                for src_d in (spec, p_dict):
                    if nk in src_d and src_d[nk] is not None:
                        n_cands.append(_strict_int(src_d[nk], nk))
            if len(set(n_cands)) > 1:
                raise ValueError(f"Conflicting Section 22 degree parameters across aliases: {n_cands!r}")
            n_ring = n_cands[0] if n_cands else 256

            k_cands: List[int] = []
            for kk in ("k", "k_star", "k_rank", "module_rank_k"):
                for src_d in (spec, p_dict):
                    if kk in src_d and src_d[kk] is not None:
                        k_cands.append(_strict_int(src_d[kk], kk))
            if len(set(k_cands)) > 1:
                raise ValueError(f"Conflicting Section 22 rank parameters across aliases: {k_cands!r}")
            k_rk = k_cands[0] if k_cands else 5
        except (ValueError, TypeError) as exc:
            return _unknown_response(preset or "custom_sec22", str(exc))

        if n_ring < 16 or (n_ring & (n_ring - 1)) != 0 or k_rk < 3 or k_rk > 16:
            return _unknown_response(
                preset or f"custom_sec22_n{n_ring}_k{k_rk}",
                "Module 04's bi-shape provider covers power-of-two n >= 16 and 3 <= k <= 16 ([Proved] across 3 <= k <= 12; conditional across 13 <= k <= 16; isolated k = 2 real O_N is served by part3_subroutine).",
                {"cyclotomic_degree_n": n_ring, "module_rank_k": k_rk},
            )
        try:
            b_req, show_sweep = _extract_beta_and_sweep(spec, n_ring)
        except (ValueError, TypeError) as exc:
            return _unknown_response(preset or f"custom_sec22_n{n_ring}_k{k_rk}", str(exc), {"cyclotomic_degree_n": n_ring, "module_rank_k": k_rk})

        vmod = _load_verifier_module()
        N_pl = n_ring // 2
        r_real_base = vmod.certify_proved_real_on_iv(n_ring, k_rk, use_multiscale=False)
        r_real = vmod.certify_proved_real_on_iv(n_ring, k_rk, use_multiscale=True)
        r_base = vmod.certify_proved_cm_bishape_iv(n_ring, k_rk, use_multiscale=False)
        r_ms = vmod.certify_proved_cm_bishape_iv(n_ring, k_rk, use_multiscale=True)
        real_ell2 = vmod.solve_real_on_rankl_heur(n_ring, k_rk, ell=2, oracle_mode="quantum_approx")
        real_qa_best = min(
            (vmod.solve_real_on_rankl_heur(n_ring, k_rk, ell=el, oracle_mode="quantum_approx") for el in range(2, 9)),
            key=lambda d: float(d["e2e_total_log2_gates"]),
        )
        ell2_ms = vmod.solve_cm_bishape_rankl(n_ring, k_rk, ell=2, oracle_mode="quantum_approx", use_multiscale=True)
        qa_best = min(
            (vmod.solve_cm_bishape_rankl(n_ring, k_rk, ell=el, oracle_mode="quantum_approx", use_multiscale=True) for el in range(2, 9)),
            key=lambda d: float(d["e2e_total_log2_gates"]),
        )
        curve_pts = []
        seen_hkz_c: set[Tuple[int, int]] = set()
        for b_v in sorted({b_cand for b_cand in (100, 400, 6 * N_pl) if 50 <= b_cand <= 8 * N_pl}):
            pt_c = vmod.evaluate_bkz_beta_point(n_ring, k_rk, b_v)
            if pt_c.get("mode") == "sieve_hkz":
                hk = (int(pt_c["best_ell"]), int(pt_c["effective_beta"]))
                if hk in seen_hkz_c:
                    continue
                seen_hkz_c.add(hk)
                pt_c = dict(pt_c)
                pt_c["beta"] = int(pt_c["effective_beta"])
            curve_pts.append(pt_c)
        p_row = {
            "n": n_ring,
            "N": N_pl,
            "k": k_rk,
            "delta_real_on": 2 * k_rk,
            "beta_input_bits": 30 * n_ring * k_rk,
            "real_on_base_log2_P": r_real_base["log2_P"],
            "real_on_base_log2_S": r_real_base["log2_S"],
            "real_on_base_hnf_out_height_log2_ub": r_real_base["hnf_out_height_log2_ub"],
            "real_on_log2_P": r_real["log2_P"],
            "real_on_log2_S": r_real["log2_S"],
            "real_on_hnf_out_height_log2_ub": r_real["hnf_out_height_log2_ub"],
            "cm_base_log2_P": r_base["log2_P"],
            "cm_base_log2_S": r_base["log2_S"],
            "cm_base_hnf_out_height_log2_ub": r_base["hnf_out_height_log2_ub"],
            "cm_log2_P": r_ms["log2_P"],
            "cm_log2_S": r_ms["log2_S"],
            "cm_hnf_out_height_log2_ub": r_ms["hnf_out_height_log2_ub"],
            "real_on_base_e2e_log2_gates_ub": r_real_base["e2e_log2_gates_ub"],
            "real_on_e2e_log2_gates_ub": r_real["e2e_log2_gates_ub"],
            "real_on_base_classical_poly_ops_log2_ub": r_real_base["classical_poly_ops_log2_ub"],
            "real_on_classical_poly_ops_log2_ub": r_real["classical_poly_ops_log2_ub"],
            "base_two_log2M_sq_ub": r_base["two_log2M_sq_ub"],
            "multiscale_two_log2M_sq_ub": r_ms["two_log2M_sq_ub"],
            "base_e2e_log2_gates_ub": r_base["e2e_log2_gates_ub"],
            "multiscale_e2e_log2_gates_ub": r_ms["e2e_log2_gates_ub"],
            "base_classical_poly_ops_log2_ub": r_base["classical_poly_ops_log2_ub"],
            "classical_poly_ops_log2_ub": r_ms["classical_poly_ops_log2_ub"],
            "multiscale_inequalities_certified_80digit": r_ms["num_inequalities_certified_80digit"],
            "two_log2M2_pct_reduction": vmod.fmt_est(100.0 * (1.0 - r_ms["two_log2M_sq_ub"] / r_base["two_log2M_sq_ub"]), 5),
            "e2e_log2_gates_pct_reduction": vmod.fmt_est(100.0 * (1.0 - r_ms["e2e_log2_gates_ub"] / r_base["e2e_log2_gates_ub"]), 5),
        }
        h_row = {
            "real_on_without_bkz_ell2_e2e_log2_gates": vmod.fmt_est(float(real_ell2["e2e_total_log2_gates"]), 8),
            "real_on_quantum_approx_best_ell": int(real_qa_best["ell"]),
            "real_on_without_bkz_quantum_approx_e2e_log2_gates": vmod.fmt_est(float(real_qa_best["e2e_total_log2_gates"]), 8),
            "ell2_multiscale_4assumption_e2e_log2_gates": vmod.fmt_est(float(ell2_ms["e2e_total_log2_gates"]), 8),
            "quantum_approx_best_ell": int(qa_best["ell"]),
            "quantum_approx_e2e_log2_gates": vmod.fmt_est(float(qa_best["e2e_total_log2_gates"]), 8),
            "bkz_beta_curve": curve_pts,
        }
        sel_pts = _select_curve_points(n_ring, k_rk, h_row, b_req, show_sweep)
        return _build_response(
            preset or f"custom_sec22_n{n_ring}_k{k_rk}",
            f"Custom free rank-{k_rk} R-module over Z[x]/(x^{n_ring}+1)",
            n_ring,
            k_rk,
            p_row,
            h_row,
            selected_curve_pts=sel_pts,
        )
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved_dps
