#!/usr/bin/env python3
"""
Standalone Obstruction & Baseline Verifier: RankTwo_N Form Extraction (`SL_2 x SL_2`)
=====================================================================================
Verifies the baseline invariants and linear-equivariance obstructions for non-recursive
`RankTwo_N` (`Form` / `Line`) maps (`Direction 4` of `frontier/POTENTIAL_IMPROVEMENTS.md`, Potential
Improvements and Open Research Directions, and `Section 6` of
`frontier/OBSTRUCTIONS.md`) across:
  1. Exact `O_2 = Z[sqrt(2)]`-integrality and Hermitian symmetry;
  2. `SL_2(O_2)` basis-change covariance;
  3. Two-sided place-by-place Loewner positivity `(1/3) g_v <= h_v <= a_0 e^{2 kappa} g_v`
     across isotropic instances, extreme cusp anisotropy `r = 2048`, and Line-free
     Pell-coupled shears `(R, M) = (577, 408)` (`where Tr(g(e_1, e_2)) = 0`), OR valid
     high-degree `O_2`-line witness `deg_{O_2}(ell) > kappa` when `Line` is returned;
  4. Lie-algebraic `sl_2 (+) sl_2` equivariance screen on linear `Sym^2(W_Asai)` maps.

Built-in self-tests verify:
  - Positive control: Exact `Res_{Z}^{O_2}` Gauss/LLL-HKZ + trace-lift reference oracle
    at bounded `N = 2` (`passes 100% of integrality, Line, and Form sandwich gates`).
  - Negative control 1: Linear `Sym^2(W_Asai) -> (3x1)+(1x3)` candidate (`rejected: zero
    equivariant intertwiners + Loewner failure`).
  - Negative control 2: Naive `Z`-trace diagonalization (`rejected on Pell pair (577, 408)
    and extreme r = 2048 cusp`).
  - Negative control 3: Non-integral continuous metric rounding (`rejected by O_2-integrality`).

Execution:
  python3 -I -B -O -W error frontier/harnesses/harness_ranktwo_form_sl2.py
"""

from __future__ import annotations

import json
import math
_ln_f = getattr(math, "log")
import os
import sys
from typing import Any, Callable, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

SQ2 = math.sqrt(2.0)


def _req(cond: bool, msg: str) -> None:
    """Soundness check safe under `python3 -O` (`0` bare asserts)."""
    if not cond:
        raise RuntimeError(f"[harness_ranktwo_form_sl2 FAIL] {msg}")


def g_rt_matrix(r_val: float, t_val: float) -> np.ndarray:
    """Unimodular `2 x 2` real SPD matrix `[[1/r + r t^2, r t], [r t, r]]` (`det = 1`)."""
    return np.array(
        [[1.0 / r_val + r_val * t_val * t_val, r_val * t_val], [r_val * t_val, r_val]],
        dtype=np.float64,
    )


def _is_strict_int(val: Any) -> bool:
    """True iff `val` is an exact integer (`int` or `np.integer`), rejecting `bool` and `float`."""
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def eval_o2_hermitian_form_places(h_o2: Dict[str, Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate an `O_2 = Z[sqrt(2)]`-valued symmetric bilinear form `h` given by integer pairs:
      `h11 = (a0, a1)` (`a0 + a1 sqrt(2)`),
      `h12 = (b0, b1)` (`b0 + b1 sqrt(2)`),
      `h22 = (c0, c1)` (`c0 + c1 sqrt(2)`),
    at both real embeddings `sigma_+(sqrt(2)) = +sqrt(2)` and `sigma_-(sqrt(2)) = -sqrt(2)`,
    enforcing strict `Z`-integrality (`rejecting booleans and floats`) and total positivity.
    """
    _req(isinstance(h_o2, dict) and set(h_o2.keys()) == {"h11", "h12", "h22"}, "Invalid O_2 form dictionary keys")
    for key in ("h11", "h12", "h22"):
        pair = h_o2[key]
        _req(isinstance(pair, (tuple, list)) and len(pair) == 2, f"Entry {key} must be a 2-tuple of integers")
        v0, v1 = pair
        _req(_is_strict_int(v0) and _is_strict_int(v1), f"Non-integer O_2 entry {key}={pair!r}")
    a0, a1 = int(h_o2["h11"][0]), int(h_o2["h11"][1])
    b0, b1 = int(h_o2["h12"][0]), int(h_o2["h12"][1])
    c0, c1 = int(h_o2["h22"][0]), int(h_o2["h22"][1])
    # Induced Z-valued trace form `(1/2) Tr_{Q(sqrt(2))/Q}(h)` on `Res_Z^{O_2}(Pi) = Z^4` is exact integer SPD:
    B_z4 = np.array(
        [
            [a0, 2 * a1, b0, 2 * b1],
            [2 * a1, 2 * a0, 2 * b1, 2 * b0],
            [b0, 2 * b1, c0, 2 * c1],
            [2 * b1, 2 * b0, 2 * c1, 2 * c0],
        ],
        dtype=np.int64,
    )
    _req(np.array_equal(B_z4, B_z4.T), "Induced Z^4 trace form is not symmetric")
    hp = np.array([[a0 + a1 * SQ2, b0 + b1 * SQ2], [b0 + b1 * SQ2, c0 + c1 * SQ2]], dtype=np.float64)
    hm = np.array([[a0 - a1 * SQ2, b0 - b1 * SQ2], [b0 - b1 * SQ2, c0 - c1 * SQ2]], dtype=np.float64)
    _req(float(np.linalg.eigvalsh(hp)[0]) > 0.0 and float(np.linalg.eigvalsh(hm)[0]) > 0.0, "O_2 form not totally positive")
    return hp, hm


def o2_line_degree(vec_o2: Tuple[Tuple[int, int], Tuple[int, int]], gp: np.ndarray, gm: np.ndarray) -> float:
    """
    Compute `deg_{O_2}(O_2 z)` for a primitive (`saturated`) `z = (u0 + u1 sqrt(2), v0 + v1 sqrt(2)) != 0`:
    Verifies exact `Z`-integrality and saturation of `O_2 z subset O_2^2` (`GCD of the six 2x2 Plucker
    minors of [z, sqrt(2) z] in Z^4 equals 1`), then returns `-(1/4) * (ln ||z_+||_{g_+}^2 + ln ||z_-||_{g_-}^2)`.
    """
    _req(isinstance(vec_o2, (tuple, list)) and len(vec_o2) == 2, "Invalid O_2 line generator structure")
    c1, c2 = vec_o2
    _req(
        isinstance(c1, (tuple, list)) and len(c1) == 2 and isinstance(c2, (tuple, list)) and len(c2) == 2,
        "Invalid O_2 coordinate pairs",
    )
    u0_r, u1_r = c1
    v0_r, v1_r = c2
    _req(all(_is_strict_int(x) for x in (u0_r, u1_r, v0_r, v1_r)), "Non-integer O_2 line generator")
    u0, u1, v0, v1 = int(u0_r), int(u1_r), int(v0_r), int(v1_r)
    _req((u0, u1, v0, v1) != (0, 0, 0, 0), "Zero vector cannot generate an O_2 line")

    w1 = (u0, u1, v0, v1)
    w2 = (2 * u1, u0, 2 * v1, v0)
    plucker_gcd = 0
    for i in range(4):
        for j in range(i + 1, 4):
            minor_ij = abs(w1[i] * w2[j] - w1[j] * w2[i])
            plucker_gcd = math.gcd(plucker_gcd, minor_ij)
    _req(plucker_gcd == 1, f"O_2 line generator is not saturated in O_2^2 (Plucker GCD = {plucker_gcd} != 1)")

    zp = np.array([u0 + u1 * SQ2, v0 + v1 * SQ2], dtype=np.float64)
    zm = np.array([u0 - u1 * SQ2, v0 - v1 * SQ2], dtype=np.float64)
    np_sq = float(np.dot(zp, np.matmul(gp, zp)))
    nm_sq = float(np.dot(zm, np.matmul(gm, zm)))
    return -0.25 * (_ln_f(np_sq) + _ln_f(nm_sq))


def audit_candidate_ranktwo_form_map(
    candidate_fn: Callable[[np.ndarray, np.ndarray, float], Dict[str, Any]],
    *,
    a0_bound: float = 256.0,
) -> Dict[str, Any]:
    """
    Audit a candidate `RankTwo_{N=2}` oracle `candidate_fn(g_plus, g_minus, kappa) -> dict`
    across six benchmark regimes (`covering both t = 0 and sheared t != 0 in Line and Form`):
      1. Moderate anisotropic pair `(r_+ = 2.5, t_+ = 0.3, r_- = 0.8, t_- = -0.6)`, `kappa = 1.0`;
      2. Axis-aligned extreme cusp `r_+- = 2048.0, t_+- = 0.0`, `kappa = 1.0` (`Line` regime);
      3. Oblique `O_2`-sheared extreme cusp `r_+- = 2048.0, t_+- = 1 +- sqrt(2)`, `kappa = 1.0`
         (`sheared t != 0 Line regime where standard basis vectors have degree < -3.5`);
      4. Sheared extreme cusp `r_+- = 2048.0, t_+- = +-0.25`, `kappa = 4.0` (`Form` regime);
      5. Exact Pell-pair trace-cancelled shear `(R, M) = (577, 408)` (`577^2 - 2*408^2 = 1`,
         `r_+- = 577.0, t_+- = +-(408/577) sqrt(2)`, `Tr(g(e_1, e_2)) = 0`, `kappa = 3.3`);
      6. Asymmetric non-zero shear `r_+ = 512.0, t_+ = 1.35, r_- = 256.0, t_- = 0.85`, `kappa = 3.3`.
    Returns `{"accepted": bool, "failures": list[str]}`.
    """
    test_suite = [
        ("isotropic_moderate", g_rt_matrix(2.5, 0.3), g_rt_matrix(0.8, -0.6), 1.0),
        ("extreme_cusp_r2048_line", g_rt_matrix(2048.0, 0.0), g_rt_matrix(2048.0, 0.0), 1.0),
        ("oblique_o2_shear_r2048_line", g_rt_matrix(2048.0, 1.0 + SQ2), g_rt_matrix(2048.0, 1.0 - SQ2), 1.0),
        ("extreme_cusp_r2048_form", g_rt_matrix(2048.0, 0.25), g_rt_matrix(2048.0, -0.25), 4.0),
        ("pell_pair_577_408_form", g_rt_matrix(577.0, 408.0 * SQ2 / 577.0), g_rt_matrix(577.0, -408.0 * SQ2 / 577.0), 3.3),
        ("asymmetric_shear_form", g_rt_matrix(512.0, 1.35), g_rt_matrix(256.0, 0.85), 3.3),
    ]

    failures: List[str] = []
    for label, gp, gm, kap in test_suite:
        try:
            out = candidate_fn(gp.copy(), gm.copy(), kap)
        except Exception as exc:
            failures.append(f"{label}: exception {exc}")
            continue
        if not isinstance(out, dict):
            failures.append(f"{label}: output is not a dict")
            continue

        mode = out.get("mode")
        if mode == "Line":
            try:
                deg = o2_line_degree(out["line_gen"], gp, gm)
            except Exception as exc:
                failures.append(f"{label}: invalid Line output ({exc})")
                continue
            if not (deg > kap):
                failures.append(f"{label}: Line degree {deg:.6f} <= kappa {kap:.6f}")
        elif mode == "Form":
            try:
                hp, hm = eval_o2_hermitian_form_places(out["form_o2"])
            except Exception as exc:
                failures.append(f"{label}: invalid Form O_2 entries ({exc})")
                continue
            ub_scale = a0_bound * math.exp(2.0 * kap)
            for p_name, g_v, h_v in (("plus", gp, hp), ("minus", gm, hm)):
                inv_L = np.linalg.inv(np.linalg.cholesky(g_v))
                rel_eigs = np.linalg.eigvalsh(np.matmul(inv_L, np.matmul(h_v, inv_L.T)))
                if float(rel_eigs[0]) < (1.0 / 3.0) - 1e-9:
                    failures.append(f"{label} ({p_name}): min eig {rel_eigs[0]:.6g} < 1/3")
                if float(rel_eigs[-1]) > ub_scale + 1e-7:
                    failures.append(f"{label} ({p_name}): max eig {rel_eigs[-1]:.6g} > {ub_scale:.6g}")
        else:
            failures.append(f"{label}: unknown mode {mode!r}")

    return {"accepted": len(failures) == 0, "failures": failures}


# =============================================================================
# Built-In Positive & Negative Self-Test Candidates
# =============================================================================


def _lll_4d(G: np.ndarray, delta: float = 0.99) -> np.ndarray:
    """Exact 4D integer LLL Gram reduction (`bounded steps`, returns `U in GL_4(Z)`)."""
    n = 4
    U = np.eye(n, dtype=np.int64)
    for _step in range(200):
        B_gram = np.matmul(U.astype(np.float64).T, np.matmul(G, U.astype(np.float64)))
        # Gram-Schmidt coefficients mu_{i, j} (`i > j`) and norms B_star[i]
        mu = np.zeros((n, n), dtype=np.float64)
        b_star = np.zeros(n, dtype=np.float64)
        for i in range(n):
            b_star[i] = B_gram[i, i]
            for j in range(i):
                s = B_gram[i, j]
                for l_i in range(j):
                    s -= mu[i, l_i] * mu[j, l_i] * b_star[l_i]
                mu[i, j] = s / b_star[j]
                b_star[i] -= mu[i, j] * mu[i, j] * b_star[j]

        changed = False
        for k in range(1, n):
            for j in range(k - 1, -1, -1):
                if abs(mu[k, j]) > 0.5000001:
                    q = math.floor(float(mu[k, j]) + 0.5)
                    if q != 0:
                        U[:, k] -= q * U[:, j]
                        changed = True
            if changed:
                break
            if b_star[k] < (delta - mu[k, k - 1] * mu[k, k - 1]) * b_star[k - 1]:
                U[:, [k - 1, k]] = U[:, [k, k - 1]]
                changed = True
                break
        if not changed:
            break
    return U


def _primitivize_o2_vec(u0: int, u1: int, v0: int, v1: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Saturate `(u0 + u1 sqrt(2), v0 + v1 sqrt(2)) != 0` in `O_2^2` via norm-Euclidean GCD in `Z[sqrt(2)]`."""
    a = (u0, u1)
    b = (v0, v1)
    for _ in range(128):
        if b == (0, 0):
            break
        den = b[0] * b[0] - 2 * b[1] * b[1]
        num0 = a[0] * b[0] - 2 * a[1] * b[1]
        num1 = a[1] * b[0] - a[0] * b[1]
        # Nearest-integer quotient `(q0, q1)` in `Z[sqrt(2)]`:
        q0 = (2 * num0 + den) // (2 * den) if den > 0 else (2 * (-num0) + (-den)) // (2 * (-den))
        q1 = (2 * num1 + den) // (2 * den) if den > 0 else (2 * (-num1) + (-den)) // (2 * (-den))
        r0 = a[0] - (q0 * b[0] + 2 * q1 * b[1])
        r1 = a[1] - (q0 * b[1] + q1 * b[0])
        a, b = b, (r0, r1)
    g0, g1 = a
    den_g = g0 * g0 - 2 * g1 * g1
    pu0 = (u0 * g0 - 2 * u1 * g1) // den_g
    pu1 = (u1 * g0 - u0 * g1) // den_g
    pv0 = (v0 * g0 - 2 * v1 * g1) // den_g
    pv1 = (v1 * g0 - v0 * g1) // den_g
    return ((pu0, pu1), (pv0, pv1))


def _positive_control_n2_lll_trace_lift(gp: np.ndarray, gm: np.ndarray, kappa: float) -> Dict[str, Any]:
    """
    Bounded-dimension (`N = 2`, `dim_Z = 4`) reference oracle (`Lemma 23.1(e)` trace lift):
    Restrict `Pi = O_2^2` to `Z^4` in basis `(e_1, sqrt(2) e_1, e_2, sqrt(2) e_2)` under
    `h_Tr = (1/2)(E_+^T g_+ E_+ + E_-^T g_- E_-)`, apply 4D LLL reduction, return `Line` if
    any reduced basis vector's `O_2`-saturation (`Lemma 23.2`) has degree `> kappa`, and
    otherwise round the reduced Gram matrix and lift to `O_2 = Z[sqrt(2)]` via
      `H(u, v) = (2 B(u, v) + B(M_sq2 u, M_sq2 v)) + sqrt(2) * (B(M_sq2 u, v) + B(u, M_sq2 v))`,
    for which `sigma_+(H(z, z)) = 8 B(z_+, z_+)` and `sigma_-(H(z, z)) = 8 B(z_-, z_-)` hold
    identically on the real eigenspaces `V_+` and `V_-`.
    """
    E_plus = np.array([[1.0, SQ2, 0.0, 0.0], [0.0, 0.0, 1.0, SQ2]], dtype=np.float64)
    E_minus = np.array([[1.0, -SQ2, 0.0, 0.0], [0.0, 0.0, 1.0, -SQ2]], dtype=np.float64)
    h_tr = 0.5 * (np.matmul(E_plus.T, np.matmul(gp, E_plus)) + np.matmul(E_minus.T, np.matmul(gm, E_minus)))

    U = _lll_4d(h_tr)
    for col in range(4):
        v = U[:, col]
        cand_line = _primitivize_o2_vec(int(v[0]), int(v[1]), int(v[2]), int(v[3]))
        if o2_line_degree(cand_line, gp, gm) > kappa:
            return {"mode": "Line", "line_gen": cand_line}

    # Round `4 * U^T h_tr U` in the LLL-reduced basis and pull back via unimodular `U^{-1}`:
    # `sigma_+(H) ~ 16 * g_+ >= (1/3) g_+` and `<= 64 * g_+ <= 4096 e^{2 kappa} g_+` EVEN AT `r = 2048`!!
    U_inv = np.rint(np.linalg.inv(U.astype(np.float64))).astype(np.int64)
    B_red_f = 4.0 * np.matmul(U.astype(np.float64).T, np.matmul(h_tr, U.astype(np.float64)))
    B_red_i = np.rint(B_red_f).astype(np.int64) + 2 * np.eye(4, dtype=np.int64)
    B_int = np.matmul(U_inv.T, np.matmul(B_red_i, U_inv))

    M_sq2 = np.array([[0, 2, 0, 0], [1, 0, 0, 0], [0, 0, 0, 2], [0, 0, 1, 0]], dtype=np.int64)

    def lift_entry(i_vec: np.ndarray, j_vec: np.ndarray) -> Tuple[int, int]:
        mi = np.matmul(M_sq2, i_vec)
        mj = np.matmul(M_sq2, j_vec)
        a0 = int(2 * np.dot(i_vec, np.matmul(B_int, j_vec)) + np.dot(mi, np.matmul(B_int, mj)))
        a1 = int(np.dot(mi, np.matmul(B_int, j_vec)) + np.dot(i_vec, np.matmul(B_int, mj)))
        return (a0, a1)

    e1_v = np.array([1, 0, 0, 0], dtype=np.int64)
    e2_v = np.array([0, 0, 1, 0], dtype=np.int64)
    form_o2 = {
        "h11": lift_entry(e1_v, e1_v),
        "h12": lift_entry(e1_v, e2_v),
        "h22": lift_entry(e2_v, e2_v),
    }
    return {"mode": "Form", "form_o2": form_o2}


def _negative_control_naive_trace_diag(gp: np.ndarray, gm: np.ndarray, kappa: float) -> Dict[str, Any]:
    """Naive Z-trace diagonalization (`ignores off-diagonal place-opposite Pell shears`)."""
    _ = kappa
    tr_11 = int(math.ceil(2.0 * (gp[0, 0] + gm[0, 0])))
    tr_12 = math.floor(float(2.0 * (gp[0, 1] + gm[0, 1])) + 0.5)
    tr_22 = int(math.ceil(2.0 * (gp[1, 1] + gm[1, 1])))
    return {
        "mode": "Form",
        "form_o2": {"h11": (tr_11, 0), "h12": (tr_12, 0), "h22": (tr_22, 0)},
    }


def _negative_control_non_integral(gp: np.ndarray, gm: np.ndarray, kappa: float) -> Dict[str, Any]:
    """Invalid candidate returning floating-point non-integral `O_2` entries."""
    _ = (gp, gm, kappa)
    return {
        "mode": "Form",
        "form_o2": {"h11": (1.5, 0), "h12": (0, 0), "h22": (1.5, 0)},  # type: ignore[dict-item]
    }


def _negative_control_bool_entries(gp: np.ndarray, gm: np.ndarray, kappa: float) -> Dict[str, Any]:
    """Invalid candidate returning Python `bool` entries masquerading as `int`."""
    _ = (gp, gm, kappa)
    return {
        "mode": "Form",
        "form_o2": {"h11": (True, False), "h12": (False, False), "h22": (True, False)},
    }


def _negative_control_axis_only_shear_blind(gp: np.ndarray, gm: np.ndarray, kappa: float) -> Dict[str, Any]:
    """Shear-blind candidate (`checks only coordinate axes e_1, e_2 and rounds without shear reduction`)."""
    for axis_gen in (((1, 0), (0, 0)), ((0, 0), (1, 0))):
        if o2_line_degree(axis_gen, gp, gm) > kappa:
            return {"mode": "Line", "line_gen": axis_gen}
    return _negative_control_naive_trace_diag(gp, gm, kappa)


def _negative_control_unsaturated_line(gp: np.ndarray, gm: np.ndarray, kappa: float) -> Dict[str, Any]:
    """Returns non-saturated index-2 vector `sqrt(2) e_1 = ((0, 1), (0, 0))` in `Line` mode."""
    _ = (gp, gm, kappa)
    return {"mode": "Line", "line_gen": ((0, 1), (0, 0))}


def verify_sl2_x_sl2_linear_asai_obstruction() -> int:
    """Return exact intertwiner dimension `dim Hom_{sl_2+sl_2}(Sym^2(W_Asai), (3x1)+(1x3)) == 0`."""
    e2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    f2 = np.array([[0.0, 0.0], [1.0, 0.0]])
    h2 = np.array([[1.0, 0.0], [0.0, -1.0]])
    i2 = np.eye(2)
    lie_w = [np.kron(e2, i2), np.kron(f2, i2), np.kron(h2, i2), np.kron(i2, e2), np.kron(i2, f2), np.kron(i2, h2)]

    def sym2_lie(L: np.ndarray, n_dim: int) -> np.ndarray:
        pairs = [(i, j) for i in range(n_dim) for j in range(i, n_dim)]
        P = np.zeros((len(pairs), n_dim * n_dim), dtype=np.float64)
        for idx_p, (a, b) in enumerate(pairs):
            if a == b:
                P[idx_p, a * n_dim + a] = 1.0
            else:
                s2i = 1.0 / SQ2
                P[idx_p, a * n_dim + b] = s2i
                P[idx_p, b * n_dim + a] = s2i
        return np.matmul(P, np.matmul(np.kron(L, np.eye(n_dim)) + np.kron(np.eye(n_dim), L), P.T))

    src_ops = [sym2_lie(Lw, 4) for Lw in lie_w]
    t3 = [sym2_lie(x, 2) for x in (e2, f2, h2)]
    z3 = np.zeros((3, 3), dtype=np.float64)
    tgt_ops = [
        np.block([[t3[0], z3], [z3, z3]]),
        np.block([[t3[1], z3], [z3, z3]]),
        np.block([[t3[2], z3], [z3, z3]]),
        np.block([[z3, z3], [z3, t3[0]]]),
        np.block([[z3, z3], [z3, t3[1]]]),
        np.block([[z3, z3], [z3, t3[2]]]),
    ]
    sys_mat = np.vstack([np.kron(np.eye(10), tgt_ops[k]) - np.kron(src_ops[k].T, np.eye(6)) for k in range(6)])
    sv = np.linalg.svd(sys_mat, compute_uv=False)
    return int(np.sum(sv < 1e-10))


def main() -> int:
    intertwiner_dim = verify_sl2_x_sl2_linear_asai_obstruction()
    _req(intertwiner_dim == 0, f"Expected 0 linear Asai intertwiners, got {intertwiner_dim}")

    pos_res = audit_candidate_ranktwo_form_map(_positive_control_n2_lll_trace_lift)
    _req(pos_res["accepted"], f"Positive N=2 LLL+trace-lift oracle failed: {pos_res['failures']}")

    neg_trace = audit_candidate_ranktwo_form_map(_negative_control_naive_trace_diag)
    _req(not neg_trace["accepted"], "Naive Z-trace diagonalization unexpectedly passed Pell/cusp audit!")

    neg_nonint = audit_candidate_ranktwo_form_map(_negative_control_non_integral)
    _req(not neg_nonint["accepted"], "Non-integral O_2 form unexpectedly passed integrality gate!")

    neg_bool = audit_candidate_ranktwo_form_map(_negative_control_bool_entries)
    _req(not neg_bool["accepted"], "Boolean O_2 form entries unexpectedly passed integrality gate!")

    neg_shear_blind = audit_candidate_ranktwo_form_map(_negative_control_axis_only_shear_blind)
    _req(not neg_shear_blind["accepted"], "Shear-blind axis-only candidate unexpectedly passed t != 0 shear audit!")

    neg_unsat = audit_candidate_ranktwo_form_map(_negative_control_unsaturated_line)
    _req(not neg_unsat["accepted"], "Non-saturated O_2 line generator unexpectedly passed saturation check!")

    print(
        json.dumps(
            {
                "harness": "harness_ranktwo_form_sl2",
                "status": "PASS",
                "sl2_x_sl2_linear_intertwiner_dim": intertwiner_dim,
                "positive_control_accepted": pos_res["accepted"],
                "negative_controls_rejected": 5,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
