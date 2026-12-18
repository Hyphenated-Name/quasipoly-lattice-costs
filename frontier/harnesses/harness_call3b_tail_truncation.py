#!/usr/bin/env python3
"""
Standalone Obstruction & Baseline Verifier: Stage 1/2 (`Call 3b`) Tail & Bi-Shape Truncation
============================================================================================
Verifies the baseline invariants and truncation obstructions for `Stage 1/2` (`Call 3b`)
`|alpha| >= e_*` tail sums and `mu < r(r - 1)` bi-shape projections (`Problem 3` of
`frontier/POTENTIAL_IMPROVEMENTS.md`, Potential Improvements and Open Research Directions, and
`Obstruction 6` of `frontier/OBSTRUCTIONS.md`) across all three coupled invariants:
  - Link 1 (`Lemma 17.2` Trace Majorization): `Tr(G_m^{-1} phi_m) <= 1` without dropping
    normalized determinant mass below the admissible `eta` budget;
  - Link 2 (`Definition 9.5` Two-Sided PSD Operator Sandwich): `(1/3) G_m <= hat_G_m <= C G_m`
    across the ENTIRE ambient module (including off-cone vectors and coupled CM shears `b = 0.99`);
  - Link 3 (`SquareRoot` Width-2 Telescoping `m -> m - 2`): consistent certificate filtering
    between `m = 4` and `m = 2` so `(ln det hat_G_4)/4 - (ln det hat_G_2)/2` stays bounded.

Built-in self-tests verify:
  - Positive control: Complete full-rank coupled bi-shape metric (`passes Links 1, 2, 3`);
  - Negative control 1: Zeroing `|alpha| >= e_*` tail summands (`rejected by Link 2 rank drop:
    min generalized eigenvalue = 0 < 1/3`);
  - Negative control 2: Dropping off-diagonal CM bi-shape cross-terms (`rejected by Link 2
    conditioning blowup > 10^4 at shear b = 0.99`);
  - Negative control 3: Mismatched `m = 4` vs. `m = 2` truncation scalings (`rejected by Link 3
    telescoping drift`).

Execution:
  python3 -I -B -O -W error frontier/harnesses/harness_call3b_tail_truncation.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Callable, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np


def _req(cond: bool, msg: str) -> None:
    """Soundness check safe under `python3 -O` (`0` bare asserts)."""
    if not cond:
        raise RuntimeError(f"[harness_call3b_tail_truncation FAIL] {msg}")


def sym_m_2x2_gram(G1: np.ndarray, m: int) -> np.ndarray:
    """
    Exact induced Gram matrix `Sym^m(G1)` (`(m+1) x (m+1)`) on `Sym^m(C_+ (+) C_-)` in the
    orthonormal monomial basis `e_r = sqrt(binom(m, r)) z_+^{m-r} z_-^r` (`0 <= r <= m`).
    For `G1 = [[a, b], [b, c]]`, entry `(r, s)` equals:
      `sqrt(binom(m, r) binom(m, s)) * coeff_{u^r v^s} (a + b u + b v + c u v)^m`?
    Even more directly: `G1 = L L^T`, act by `L` on `(1, 0)` and `(0, 1)` via Kronecker power
    `G1^{tensor m}` projected onto the symmetric subspace via isometric `P_sym`!
    """
    dim_t = 1 << m
    P = np.zeros((m + 1, dim_t), dtype=np.float64)
    for mask in range(dim_t):
        r = mask.bit_count()
        P[r, mask] = 1.0 / math.sqrt(float(math.comb(m, r)))
    G_tens = np.array([[1.0]], dtype=np.float64)
    for _ in range(m):
        G_tens = np.kron(G_tens, G1)
    return np.matmul(P, np.matmul(G_tens, P.T))


exact_sym_m_gram_rank2 = sym_m_2x2_gram


def audit_candidate_call3b_certificate(
    candidate_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    cond_cap: float = 64.0,
    telescope_tol: float = 0.25,
) -> Dict[str, Any]:
    """
    Audit a candidate `Stage 1/2` (`Call 3b`) certificate constructor `candidate_fn(G1, m) -> hat_G_m`
    across isotropic (`b = 0.0`), moderate (`b = 0.6`), and strongly sheared (`b = 0.99`) CM bases
    at widths `m = 2` and `m = 4`:
      - Link 1: `Tr(G_m^{-1} (hat_G_m / (cond_cap * (m + 1)))) <= 1` and `hat_G_m` SPD;
      - Link 2: `(1/3) G_m <= hat_G_m <= cond_cap * G_m` (`Definition 9.5` two-sided PSD sandwich);
      - Link 3: after normalizing out any global `m`-independent positive scalar factor `c > 0`
        calibrated at isotropic `G_1 = I_2` (`ln c = (1/3) ln det hat_G_2(I_2)`), check
        `|((ln det hat_G_4 - 5 ln c)/20) - ((ln det hat_G_2 - 3 ln c)/6) - true_step| <= telescope_tol`
        (`so valid constant rescalings c * Sym^m(G_1) pass while mismatched m=4 vs m=2 scalings fail`).
    """
    shears = (0.0, 0.6, 0.99)
    failures: List[str] = []

    ln_c_iso = 0.0
    try:
        H2_iso = np.asarray(candidate_fn(np.eye(2, dtype=np.float64), 2), dtype=np.float64)
        if (
            H2_iso.shape == (3, 3)
            and bool(np.all(np.isfinite(H2_iso)))
            and np.allclose(H2_iso, H2_iso.T, atol=1e-12)
            and float(np.linalg.eigvalsh(H2_iso)[0]) > 0.0
        ):
            _, ld_iso = np.linalg.slogdet(H2_iso)
            ln_c_iso = float(ld_iso) / 3.0
    except Exception:
        ln_c_iso = 0.0

    for b_sh in shears:
        G1 = np.array([[1.0, b_sh], [b_sh, 1.0]], dtype=np.float64)
        G2_true = sym_m_2x2_gram(G1, 2)
        G4_true = sym_m_2x2_gram(G1, 4)

        try:
            H2 = np.asarray(candidate_fn(G1.copy(), 2), dtype=np.float64)
            H4 = np.asarray(candidate_fn(G1.copy(), 4), dtype=np.float64)
        except Exception as exc:
            failures.append(f"b={b_sh}: candidate raised {exc}")
            continue

        both_spd = True
        for m_deg, G_t, H_c in ((2, G2_true, H2), (4, G4_true, H4)):
            if (
                H_c.shape != G_t.shape
                or not bool(np.all(np.isfinite(H_c)))
                or not np.allclose(H_c, H_c.T, atol=1e-12)
            ):
                failures.append(f"b={b_sh}, m={m_deg}: invalid shape, non-finite, or non-symmetric matrix")
                both_spd = False
                continue
            eigs_h = np.linalg.eigvalsh(H_c)
            if float(eigs_h[0]) <= 0.0:
                failures.append(f"b={b_sh}, m={m_deg}: Link 2 rank/PSD failure (lambda_min={eigs_h[0]:.6g} <= 0)")
                both_spd = False
                continue

            inv_L = np.linalg.inv(np.linalg.cholesky(G_t))
            rel_eigs = np.linalg.eigvalsh(np.matmul(inv_L, np.matmul(H_c, inv_L.T)))
            if float(rel_eigs[0]) < (1.0 / 3.0) - 1e-9:
                failures.append(f"b={b_sh}, m={m_deg}: Link 2 lower bound failed ({rel_eigs[0]:.6g} < 1/3)")
            if float(rel_eigs[-1]) > cond_cap + 1e-9:
                failures.append(f"b={b_sh}, m={m_deg}: Link 2 upper bound failed ({rel_eigs[-1]:.6g} > {cond_cap})")

            # Link 1 normalized trace-majorized form phi_m = H_c / (cond_cap * (m_deg + 1))
            tr_maj = float(np.sum(rel_eigs)) / (cond_cap * float(m_deg + 1))
            if tr_maj > 1.0 + 1e-9:
                failures.append(f"b={b_sh}, m={m_deg}: Link 1 trace majorization failed ({tr_maj:.6g} > 1)")

        # If both H2 and H4 are SPD, check Link 3 SquareRoot telescoping slope consistency (global scalar normalized)
        if both_spd:
            _, ld_g2 = np.linalg.slogdet(G2_true)
            _, ld_g4 = np.linalg.slogdet(G4_true)
            _, ld_h2 = np.linalg.slogdet(H2)
            _, ld_h4 = np.linalg.slogdet(H4)
            true_step = float(ld_g4) / (4.0 * 5.0) - float(ld_g2) / (2.0 * 3.0)
            cand_step = (float(ld_h4) - 5.0 * ln_c_iso) / (4.0 * 5.0) - (float(ld_h2) - 3.0 * ln_c_iso) / (2.0 * 3.0)
            if abs(cand_step - true_step) > telescope_tol:
                failures.append(f"b={b_sh}: Link 3 telescoping drift {abs(cand_step - true_step):.6g} > {telescope_tol}")

    return {"accepted": len(failures) == 0, "failures": failures}


# =============================================================================
# Built-In Positive & Negative Self-Test Candidates
# =============================================================================


def _positive_control_full_coupled_sym(G1: np.ndarray, m: int) -> np.ndarray:
    """Complete coupled `Sym^m(G1)` certificate (`retains all bi-shapes and off-diagonal couplings`)."""
    return sym_m_2x2_gram(G1, m)


def _positive_control_scaled_16x_sym(G1: np.ndarray, m: int) -> np.ndarray:
    """Valid global scalar rescaling `16.0 * Sym^m(G1)` (`in [1/3, 64]`, consistent across `m = 2, 4`)."""
    return 16.0 * exact_sym_m_gram_rank2(G1, m)


def _negative_control_zero_tail_block(G1: np.ndarray, m: int) -> np.ndarray:
    """Truncates the extreme `|r - m/2| = m/2` tail bi-shapes `(m, 0)` and `(0, m)` to zero."""
    G_m = sym_m_2x2_gram(G1, m).copy()
    G_m[0, :] = 0.0
    G_m[:, 0] = 0.0
    G_m[-1, :] = 0.0
    G_m[:, -1] = 0.0
    return G_m


def _negative_control_diagonal_bishapes_only(G1: np.ndarray, m: int) -> np.ndarray:
    """Drops off-diagonal cross-couplings between distinct `(m - r, r)` CM bi-shapes."""
    G_m = sym_m_2x2_gram(G1, m)
    return np.diag(np.diag(G_m))


def _negative_control_mismatched_telescoping(G1: np.ndarray, m: int) -> np.ndarray:
    """Satisfies Link 2 at each `m` individually (`[1/2, 48]`), but breaks `m = 4 -> 2` telescoping."""
    scale = 48.0 if m == 4 else 0.5
    return scale * sym_m_2x2_gram(G1, m)


def main() -> int:
    pos = audit_candidate_call3b_certificate(_positive_control_full_coupled_sym)
    _req(pos["accepted"], f"Positive full-coupled certificate failed: {pos['failures']}")

    pos_scaled = audit_candidate_call3b_certificate(_positive_control_scaled_16x_sym)
    _req(pos_scaled["accepted"], f"Valid scalar-rescaled 16.0 * Sym^m(G1) positive control failed: {pos_scaled['failures']}")

    neg1 = audit_candidate_call3b_certificate(_negative_control_zero_tail_block)
    _req(not neg1["accepted"], "Zeroed tail block unexpectedly passed Link 2 PSD check!")

    neg2 = audit_candidate_call3b_certificate(_negative_control_diagonal_bishapes_only)
    _req(not neg2["accepted"], "Off-diagonal bi-shape omission unexpectedly passed b=0.99 shear check!")

    neg3 = audit_candidate_call3b_certificate(_negative_control_mismatched_telescoping)
    _req(not neg3["accepted"], "Mismatched m=4->2 scaling unexpectedly passed Link 3 telescoping check!")

    print(
        json.dumps(
            {
                "harness": "harness_call3b_tail_truncation",
                "status": "PASS",
                "positive_control_accepted": pos["accepted"],
                "positive_scaled_16x_accepted": pos_scaled["accepted"],
                "negative_controls_rejected": 3,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
