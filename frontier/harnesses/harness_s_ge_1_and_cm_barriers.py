#!/usr/bin/env python3
"""
Standalone Obstruction & Baseline Verifier: S_{>= 1} Schur Gluing, Off-Cone V_{j=4}, & CM Pullbacks
===================================================================================================
Verifies the baseline invariants and proved obstructions across three potential-improvement
directions (`Obstructions 4, 5, 8` of `frontier/OBSTRUCTIONS.md` and `Problem 3` of
`frontier/POTENTIAL_IMPROVEMENTS.md`, Potential Improvements and Open Research Directions):
  1. `audit_candidate_unimodular_gluing(...)`: Checks candidate rank-`d` unimodular
     extensions `U = Z(z + e_1) (+) U_0` (`det G_U = 1`, `G_U` integral SPD) against the
     universal Schur-complement inequality `b_0(z, z) < (det G_{U_0})^{-1} <= 1` (`e.g.
     U_0 = E_7 => b_0(z, z) < 1/2`, `U_0 = D_3 => b_0(z, z) < 1/4`).
  2. `audit_candidate_veronese_psd_bound(...)`: Evaluates candidate symmetric operators
     on `Sym^6(R^2)` (`dim 7`) on both the pure rank-1 Veronese cone `{v^{otimes 6}}`
     and the full ambient symmetric space, catching `V_{j=4} subset Sym^2(V_{6,1}^*)`
     off-cone negativity (`U_{hw}` vanishes identically on the Veronese cone yet has
     `lambda_min(I_7 + 1.6 U_{hw}) = 1 - 1.6 sqrt(5/11) < 0`).
  3. `audit_candidate_cm_pullback(...)`: Checks whether a proposed primal metric
     transformation alters normalized Arakelov slope gaps (`catching scalar/CM primal
     multiplier invariance where slope gain == 0.0`).

Built-in self-tests verify all positive and negative controls and exit `0`.

Execution:
  python3 -I -B -O -W error frontier/harnesses/harness_s_ge_1_and_cm_barriers.py
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import json
import math
_ln_f = getattr(math, "log")
import os
import sys
from typing import Any, Callable, Dict, List, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np




def _fmt_est_float(val_f: float, decimals: int = 8) -> float:
    with localcontext() as ctx:
        ctx.prec = 50
        quant = Decimal(1).scaleb(-decimals)
        return float(str(Decimal(str(float(val_f))).quantize(quant, rounding=ROUND_HALF_EVEN)))


def _req(cond: bool, msg: str) -> None:
    """Soundness check safe under `python3 -O` (`0` bare asserts)."""
    if not cond:
        raise RuntimeError(f"[harness_s_ge_1_and_cm_barriers FAIL] {msg}")


def _exact_det_fraction(mat: Sequence[Sequence[Fraction | int]]) -> Fraction:
    """Exact Gauss-Jordan determinant over `Fraction`."""
    n = len(mat)
    work = [[Fraction(mat[i][j]) for j in range(n)] for i in range(n)]
    det_val = Fraction(1, 1)
    for col in range(n):
        piv = next((r for r in range(col, n) if work[r][col] != 0), None)
        if piv is None:
            return Fraction(0, 1)
        if piv != col:
            work[col], work[piv] = work[piv], work[col]
            det_val = -det_val
        pv = work[col][col]
        det_val *= pv
        for j in range(col, n):
            work[col][j] /= pv
        for r in range(col + 1, n):
            fac = work[r][col]
            if fac != 0:
                for j in range(col, n):
                    work[r][j] -= fac * work[col][j]
    return det_val


# =============================================================================
# 1. Rank-d Unimodular Schur-Complement Gluing Audit
# =============================================================================


def _to_exact_fraction(val: Any) -> Fraction | None:
    """Convert non-boolean finite scalar to `Fraction`, or return `None` on invalid type/NaN/Inf."""
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, (float, np.floating)):
        f_v = float(val)
        if not math.isfinite(f_v):
            return None
        return Fraction(f_v)
    return None


def audit_candidate_unimodular_gluing(
    b0_z_sq: Fraction,
    b0_e1_sq: Fraction,
    v_cross: Sequence[int | Fraction],
    G_U0: Sequence[Sequence[int | Fraction]],
) -> Dict[str, Any]:
    """
    Audit a candidate unimodular glue block `G_U = [[b_0(z,z) + b_0(e_1,e_1), v^T], [v, G_{U_0}]]`:
      1. Every entry of `G_U` (`top-left diagonal, all v_cross entries, and all G_{U_0} entries`)
         must be an exact rational integer in `Z` (`rejecting booleans and non-integer Fractions`);
      2. `(E_{0, Q}, b_0)` on `span(e_1) (+) U_0` must be strictly positive-definite (`sigma_{E_0} > 0`);
      3. `G_U` must be symmetric, positive-definite, and unimodular (`det G_U == 1`).
    Whenever accepted, verifies that `b_0(z, z) < 1 / det(G_{U_0}) <= 1` holds!
    """
    failures: List[str] = []
    d_m1 = len(G_U0)
    if d_m1 < 1:
        return {"accepted": False, "failures": ["Empty G_U0"]}
    if len(v_cross) != d_m1:
        return {"accepted": False, "failures": ["v_cross length mismatch"]}
    if any(len(row) != d_m1 for row in G_U0):
        return {"accepted": False, "failures": ["Non-square G_U0"]}

    bz_frac = _to_exact_fraction(b0_z_sq)
    be_frac = _to_exact_fraction(b0_e1_sq)
    if bz_frac is None or be_frac is None:
        return {"accepted": False, "failures": ["Invalid boolean or non-finite b0_z_sq / b0_e1_sq"]}

    v_fracs: List[Fraction] = []
    for i, vx in enumerate(v_cross):
        vf = _to_exact_fraction(vx)
        if vf is None or vf.denominator != 1:
            failures.append(f"Non-integer cross Gram entry v_cross[{i}] = {vx!r}")
            vf = Fraction(0, 1) if vf is None else vf
        v_fracs.append(vf)

    g_u0_fracs: List[List[Fraction]] = [[Fraction(0, 1)] * d_m1 for _ in range(d_m1)]
    for i in range(d_m1):
        for j in range(d_m1):
            gij = _to_exact_fraction(G_U0[i][j])
            if gij is None or gij.denominator != 1:
                failures.append(f"Non-integer G_U0[{i}][{j}] = {G_U0[i][j]!r}")
                gij = Fraction(0, 1) if gij is None else gij
            g_u0_fracs[i][j] = gij
    for i in range(d_m1):
        for j in range(i + 1, d_m1):
            if g_u0_fracs[i][j] != g_u0_fracs[j][i]:
                failures.append(f"Asymmetric G_U0[{i}][{j}] != G_U0[{j}][{i}]")

    diag00 = bz_frac + be_frac
    if diag00.denominator != 1:
        failures.append(f"Non-integer top-left entry {diag00}")

    if bz_frac < 0:
        failures.append(f"Negative b_0(z, z) = {bz_frac}")

    det_u0 = _exact_det_fraction(g_u0_fracs)
    if det_u0 <= 0 or det_u0.denominator != 1:
        failures.append(f"Invalid complement det(G_U0) = {det_u0}")
        return {"accepted": False, "failures": failures}

    # Assemble G_E0 (on e_1 (+) U_0, setting b_0(z,z)=0) and full G_U
    G_E0_f = np.zeros((d_m1 + 1, d_m1 + 1), dtype=np.float64)
    G_E0_f[0, 0] = float(be_frac)
    for i in range(d_m1):
        G_E0_f[0, i + 1] = float(v_fracs[i])
        G_E0_f[i + 1, 0] = float(v_fracs[i])
        for j in range(d_m1):
            G_E0_f[i + 1, j + 1] = float(g_u0_fracs[i][j])

    if float(np.linalg.eigvalsh(G_E0_f)[0]) <= 1e-12:
        failures.append("Glue ambient space (e_1, U_0) is not positive-definite (`sigma_{E_0} <= 0`)")

    G_U_frac: List[List[Fraction]] = [[Fraction(0, 1)] * (d_m1 + 1) for _ in range(d_m1 + 1)]
    G_U_frac[0][0] = diag00
    for i in range(d_m1):
        G_U_frac[0][i + 1] = v_fracs[i]
        G_U_frac[i + 1][0] = v_fracs[i]
        for j in range(d_m1):
            G_U_frac[i + 1][j + 1] = g_u0_fracs[i][j]

    det_gu = _exact_det_fraction(G_U_frac)
    if det_gu != Fraction(1, 1):
        failures.append(f"Non-unimodular det(G_U) = {det_gu} != 1")

    G_U_np = np.array([[float(x) for x in row] for row in G_U_frac], dtype=np.float64)
    if float(np.linalg.eigvalsh(G_U_np)[0]) <= 1e-12:
        failures.append("G_U is not positive-definite")

    accepted = len(failures) == 0
    if accepted:
        schur_cap = Fraction(1, 1) / det_u0
        _req(bz_frac < schur_cap, f"Schur barrier violated despite valid gluing: {bz_frac} >= {schur_cap}")
    return {"accepted": accepted, "det_U0": int(det_u0), "failures": failures}


# =============================================================================
# 2. Veronese Cone vs. Ambient PSD Audit on Sym^6(R^2) (`V_{j=4}` Witness)
# =============================================================================


def build_vj4_veronese_null_witness() -> np.ndarray:
    """Return unit-Frobenius `U_{hw} in V_{j=4} subset Sym^2(Sym^6(R^2)^*)` vanishing on `{v^{otimes 6}}`."""
    U = np.zeros((7, 7), dtype=np.float64)
    U[0, 2] = math.sqrt(3.0 / 11.0)
    U[2, 0] = math.sqrt(3.0 / 11.0)
    U[1, 1] = -math.sqrt(5.0 / 11.0)
    return U


def audit_candidate_veronese_psd_bound(
    H_cand: np.ndarray,
    *,
    loewner_floor: float = 1.0 / 3.0,
) -> Dict[str, Any]:
    """
    Test a `7 x 7` symmetric matrix `H_cand` on `Sym^6(R^2)` against BOTH:
      (a) Veronese rank-1 cone evaluation `min_{||v||=1} <v^{otimes 6}, H_cand v^{otimes 6}>`, and
      (b) Full ambient Loewner floor `lambda_min(H_cand) >= loewner_floor` (`required by Definition 9.5`).
    """
    if H_cand.shape != (7, 7) or not np.allclose(H_cand, H_cand.T, atol=1e-12):
        return {"accepted": False, "cone_min": float("nan"), "ambient_min": float("nan"), "failures": ["Invalid 7x7 symmetric matrix"]}

    cone_vals: List[float] = []
    for k_th in range(180):
        th = math.pi * float(k_th) / 180.0
        c_t, s_t = math.cos(th), math.sin(th)
        p_v = np.array([math.sqrt(float(math.comb(6, r))) * (c_t ** (6 - r)) * (s_t ** r) for r in range(7)])
        cone_vals.append(float(np.dot(p_v, np.matmul(H_cand, p_v))))

    cone_min = min(cone_vals)
    ambient_min = float(np.linalg.eigvalsh(H_cand)[0])
    failures: List[str] = []
    if cone_min < loewner_floor - 1e-9:
        failures.append(f"Veronese cone min {cone_min:.6g} < {loewner_floor:.6g}")
    if ambient_min < loewner_floor - 1e-9:
        failures.append(f"Ambient off-cone lambda_min {ambient_min:.6g} < {loewner_floor:.6g}")

    return {
        "accepted": len(failures) == 0,
        "cone_min": _fmt_est_float(cone_min, 8),
        "ambient_min": _fmt_est_float(ambient_min, 8),
        "failures": failures,
    }


# =============================================================================
# 3. Primal-Multiplier CM Pullback Slope-Gain Audit
# =============================================================================


def audit_candidate_cm_pullback(
    transform_fn: Callable[[np.ndarray], np.ndarray],
) -> Dict[str, Any]:
    """
    Test whether a candidate primal metric transformation `G_v |-> transform_fn(G_v)` across
    `N = 4` CM places genuinely increases the normalized Arakelov slope gap between a planted
    short line and `(det G_v)^{1/2}`, while enforcing:
      1. Finite symmetric SPD `(2, 2)` outputs on all test metrics;
      2. Genuine input-metric variation across distinct test metrics (`rejecting constant maps
         such as lambda G: diag([1e-6, 1e6])`);
      3. Basis-blind `O(2)` covariance (`transform_fn(Q G Q^T) == Q transform_fn(G) Q^T` across
         coordinate swaps and planar rotations, so coordinate-axis hardcoding cannot fake slope gain).
    """
    places = [
        np.diag([0.25, 4.0]),
        np.diag([0.36, 3.5]),
        np.diag([0.20, 5.0]),
        np.diag([0.30, 4.2]),
    ]
    P_swap = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    th_rot = math.pi / 6.0
    Q_rot = np.array(
        [[math.cos(th_rot), -math.sin(th_rot)], [math.sin(th_rot), math.cos(th_rot)]],
        dtype=np.float64,
    )

    def _valid_spd2(M: Any) -> bool:
        if not isinstance(M, np.ndarray) or M.shape != (2, 2):
            return False
        if not bool(np.all(np.isfinite(M))):
            return False
        if not np.allclose(M, M.T, atol=1e-10):
            return False
        return float(np.linalg.eigvalsh(M)[0]) > 0.0

    base_line = [0.5 * _ln_f(float(G[0, 0])) for G in places]
    base_amb = [0.25 * _ln_f(float(np.linalg.det(G))) for G in places]
    gap_before = float(np.mean(base_amb) - np.mean(base_line))

    outputs: List[np.ndarray] = []
    new_line: List[float] = []
    new_amb: List[float] = []
    failures: List[str] = []

    for idx_g, G in enumerate(places):
        G_new = np.asarray(transform_fn(G.copy()), dtype=np.float64)
        if not _valid_spd2(G_new):
            return {"accepted": False, "slope_gain": 0.0, "failures": ["Non-SPD or non-symmetric transformed metric"]}
        outputs.append(G_new)
        new_line.append(0.5 * _ln_f(float(G_new[0, 0])))
        new_amb.append(0.25 * _ln_f(float(np.linalg.det(G_new))))

        for q_name, Q_orth in (("swap", P_swap), ("rot_pi_6", Q_rot)):
            G_conj = np.matmul(Q_orth, np.matmul(G, Q_orth.T))
            H_conj = np.asarray(transform_fn(G_conj), dtype=np.float64)
            if not _valid_spd2(H_conj):
                return {"accepted": False, "slope_gain": 0.0, "failures": [f"Non-SPD output on {q_name}-conjugated input"]}
            expected_conj = np.matmul(Q_orth, np.matmul(G_new, Q_orth.T))
            denom = max(1e-15, float(np.max(np.abs(expected_conj))))
            if float(np.max(np.abs(H_conj - expected_conj))) / denom > 1e-7:
                failures.append(f"Failed basis-blind O(2) covariance at place {idx_g} ({q_name})")

    # Enforce genuine sensitivity to distinct input metrics (`rejecting constant maps`):
    if np.allclose(outputs[0], outputs[2], rtol=1e-7, atol=1e-12):
        failures.append("Constant / input-insensitive map across distinct test metrics")

    gap_after = float(np.mean(new_amb) - np.mean(new_line))
    gain = gap_after - gap_before
    if gain <= 1e-6:
        failures.append(f"Zero/negative normalized slope gain ({gain:.6g} <= 0)")

    accepted = len(failures) == 0
    return {"accepted": accepted, "slope_gain": _fmt_est_float(gain, 10), "failures": failures}


# =============================================================================
# Built-In Self-Tests
# =============================================================================


def main() -> int:
    # 1. Schur unimodular gluing positive & negative controls on D_3 (`det = 4 => b_0(z,z) < 1/4`)
    G_D3 = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]]
    pos_glue = audit_candidate_unimodular_gluing(Fraction(1, 8), Fraction(7, 8), [0, 0, -1], G_D3)
    _req(pos_glue["accepted"], f"Valid D_3 short-coset gluing rejected: {pos_glue['failures']}")

    # Negative control 1a: over-radius D_3 gluing (`b_0(z, z) = 1/2 >= 1/4 => sigma_{E_0} < 0`)
    neg_glue = audit_candidate_unimodular_gluing(Fraction(1, 2), Fraction(1, 2), [0, 0, -1], G_D3)
    _req(not neg_glue["accepted"], "Over-radius D_3 gluing (`b_0(z,z) = 1/2 >= 1/4`) unexpectedly accepted!")

    # Negative control 1b: fractional cross Gram entries `[3/5, 4/5]` (`(3/5)^2 + (4/5)^2 = 1`, non-integral in Z!)
    neg_glue_frac = audit_candidate_unimodular_gluing(
        Fraction(1, 1), Fraction(1, 1), [Fraction(3, 5), Fraction(4, 5)], [[1, 0], [0, 1]]
    )
    _req(not neg_glue_frac["accepted"], "Fractional cross Gram entries [3/5, 4/5] unexpectedly accepted!")

    # Negative control 1c: boolean masquerading as int
    neg_glue_bool = audit_candidate_unimodular_gluing(Fraction(1, 8), Fraction(7, 8), [False, False, True], G_D3)  # type: ignore[list-item]
    _req(not neg_glue_bool["accepted"], "Boolean cross Gram entries unexpectedly accepted!")

    # 2. Veronese cone vs ambient V_{j=4} PSD controls
    U_hw = build_vj4_veronese_null_witness()
    pos_cone = audit_candidate_veronese_psd_bound(np.eye(7) + 0.2 * U_hw)
    _req(pos_cone["accepted"], f"Valid SPD perturbation rejected: {pos_cone['failures']}")

    neg_cone = audit_candidate_veronese_psd_bound(np.eye(7) + 1.6 * U_hw)
    _req(
        not neg_cone["accepted"] and neg_cone["cone_min"] > 0.99 and neg_cone["ambient_min"] < 0.0,
        f"Cone-blind V_{{j=4}} witness failed expected cone=1 / ambient<0 signature: {neg_cone}",
    )

    # 3. Primal CM multiplier pullback controls
    # Negative control 3a: scalar CM multiplier |sigma_v(alpha)|^2 * G_v (`O(2)-invariant scalar Tr(G), exact 0.0 slope gain`)
    neg_cm = audit_candidate_cm_pullback(lambda G: (float(np.trace(G)) + 1.7) * G)
    _req(not neg_cm["accepted"] and abs(neg_cm["slope_gain"]) < 1e-12, f"Scalar CM pullback unexpectedly gained slope: {neg_cm}")

    # Negative control 3b: constant hardcoded matrix `lambda G: diag([1e-6, 1e6])` (`ignores input & fails O(2) covariance`)
    neg_cm_const = audit_candidate_cm_pullback(lambda G: np.diag([1e-6, 1e6]))
    _req(not neg_cm_const["accepted"], f"Constant hardcoded CM map unexpectedly accepted: {neg_cm_const}")

    # Negative control 3c: coordinate-privileged diagonal scaling (`fails planar rotation O(2) covariance`)
    neg_cm_coord = audit_candidate_cm_pullback(lambda G: np.diag([float(G[0, 0]), 8.0 * float(G[1, 1])]))
    _req(not neg_cm_coord["accepted"], f"Coordinate-privileged non-covariant map unexpectedly accepted: {neg_cm_coord}")

    # Positive control: genuine basis-blind O(2)-covariant nonlinear metric sharpening (`G |-> G^2`, exact 2x gap -> +0.6816 nats gain)
    pos_cm = audit_candidate_cm_pullback(lambda G: np.matmul(G, G))
    _req(pos_cm["accepted"] and pos_cm["slope_gain"] > 0.68, f"O(2)-covariant spectral-square positive control failed: {pos_cm}")

    print(
        json.dumps(
            {
                "harness": "harness_s_ge_1_and_cm_barriers",
                "status": "PASS",
                "d3_gluing_positive_accepted": pos_glue["accepted"],
                "vj4_cone_min": neg_cone["cone_min"],
                "vj4_ambient_min": neg_cone["ambient_min"],
                "cm_scalar_pullback_slope_gain": neg_cm["slope_gain"],
                "cm_covariant_positive_slope_gain": pos_cm["slope_gain"],
                "negative_controls_rejected": 7,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
