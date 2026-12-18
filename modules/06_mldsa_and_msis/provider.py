#!/usr/bin/env python3
"""Query-costs plugin provider for Module 06: ML-DSA-44 / 65 / 87 and Module-SIS."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction
import importlib.util
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple
import mpmath


MODULE_DIR = pathlib.Path(__file__).resolve().parent
SOURCE_MODULE = "modules/06_mldsa_and_msis"

SUPPORTED_PRESETS = (
    "mldsa44_uncompressed_t",
    "mldsa65_uncompressed_t",
    "mldsa87_uncompressed_t",
    "mldsa44_msis_forgery",
    "mldsa65_msis_forgery",
    "mldsa87_msis_forgery",
    "mldsa44_fips204_rounded_t1",
    "mldsa65_fips204_rounded_t1",
    "mldsa87_fips204_rounded_t1",
)

_PRESET_ALIASES = {
    "mldsa-44": "mldsa44_uncompressed_t",
    "ml-dsa-44": "mldsa44_uncompressed_t",
    "ml-dsa-44-uncompressed": "mldsa44_uncompressed_t",
    "mldsa44": "mldsa44_uncompressed_t",
    "mldsa-44-uncompressed-t": "mldsa44_uncompressed_t",
    "mldsa-65": "mldsa65_uncompressed_t",
    "ml-dsa-65": "mldsa65_uncompressed_t",
    "ml-dsa-65-uncompressed": "mldsa65_uncompressed_t",
    "mldsa65": "mldsa65_uncompressed_t",
    "mldsa-65-uncompressed-t": "mldsa65_uncompressed_t",
    "mldsa-87": "mldsa87_uncompressed_t",
    "ml-dsa-87": "mldsa87_uncompressed_t",
    "ml-dsa-87-uncompressed": "mldsa87_uncompressed_t",
    "mldsa87": "mldsa87_uncompressed_t",
    "mldsa-87-uncompressed-t": "mldsa87_uncompressed_t",
    "ml-dsa-44-msis": "mldsa44_msis_forgery",
    "msis_mldsa44": "mldsa44_msis_forgery",
    "msis-mldsa-44": "mldsa44_msis_forgery",
    "mldsa-44-msis-forgery": "mldsa44_msis_forgery",
    "ml-dsa-65-msis": "mldsa65_msis_forgery",
    "msis_mldsa65": "mldsa65_msis_forgery",
    "msis-mldsa-65": "mldsa65_msis_forgery",
    "mldsa-65-msis-forgery": "mldsa65_msis_forgery",
    "ml-dsa-87-msis": "mldsa87_msis_forgery",
    "msis_mldsa87": "mldsa87_msis_forgery",
    "msis-mldsa-87": "mldsa87_msis_forgery",
    "mldsa-87-msis-forgery": "mldsa87_msis_forgery",
    "ml-dsa-44-rounded-t1": "mldsa44_fips204_rounded_t1",
    "mldsa44_rounded": "mldsa44_fips204_rounded_t1",
    "mldsa-44-rounded": "mldsa44_fips204_rounded_t1",
    "mldsa-44-fips204-rounded-t1": "mldsa44_fips204_rounded_t1",
    "ml-dsa-65-rounded-t1": "mldsa65_fips204_rounded_t1",
    "mldsa65_rounded": "mldsa65_fips204_rounded_t1",
    "mldsa-65-rounded": "mldsa65_fips204_rounded_t1",
    "mldsa-65-fips204-rounded-t1": "mldsa65_fips204_rounded_t1",
    "ml-dsa-87-rounded-t1": "mldsa87_fips204_rounded_t1",
    "mldsa87_rounded": "mldsa87_fips204_rounded_t1",
    "mldsa-87-rounded": "mldsa87_fips204_rounded_t1",
    "mldsa-87-fips204-rounded-t1": "mldsa87_fips204_rounded_t1",
}

_LEVEL_INFO: Dict[str, Tuple[str, int, int, int, int, str, str, int]] = {
    "44": ("ML-DSA-44", 4, 4, 2, 2, "7", "7", 9),
    "65": ("ML-DSA-65", 5, 6, 4, 3, "9", "9", 12),
    "87": ("ML-DSA-87", 7, 8, 2, 4, "12", "11", 16),
}

_GAMMA_BY_LEVEL: Dict[str, Tuple[int, int]] = {
    "44": (131072, 95232),
    "65": (524288, 261888),
    "87": (524288, 261888),
}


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


def _is_m03_cm_closure_proved(data: Dict[str, Any], k_str: str) -> bool:
    """Gate CM bi-shape promotion on Module 03's stdout.json contract + Module 06 row invariants."""
    s1_cm = data.get("section_1_uncompressed_mlwe", {}).get("thm_m06_4_cm_bishape_certified_k_6_to_16", {})
    cm_row = s1_cm.get(str(k_str))
    if not isinstance(cm_row, dict):
        return False
    if int(cm_row.get("num_inequalities_certified_80digit", 0)) < 50:
        return False
    st = data.get("section_3_section13_msis_forgery", {}).get("thm_m06_5a_steinitz_freeness_and_rational_det", {})
    if not isinstance(st, dict):
        return False
    if not (
        st.get("ambient_module_strictly_free_for_all_A_and_u") is True
        and st.get("det_R_rational_and_place_independent") is True
        and st.get("steinitz_class_primal_X_w") == 0
        and st.get("steinitz_class_dual_X_w_vee") == 0
    ):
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
        and (blk.get("proved_in_this_release") is True)
        and (blk.get("ring_scope") == "power_of_two_cyclotomic_Z_zeta_2n_n_ge_2")
        and (blk.get("ambient_module_scope") == "free_R_module_with_rational_place_independent_det")
    )


def _validate_fixed_mldsa_overrides(spec: Dict[str, Any], lvl_code: str, mode: str) -> None:
    """Reject boolean, malformed, or conflicting fixed-preset shape overrides on ML-DSA / Module-SIS."""
    name, d_cols, k_pub, eta_u, m_sub_wc, k_wc, _, k_sis = _LEVEL_INFO[lvl_code]
    g1_exp, g2_exp = _GAMMA_BY_LEVEL[lvl_code]
    raw_params = spec.get("parameters")
    if raw_params is not None:
        _require(isinstance(raw_params, dict), f"parameters must be a dict, got {type(raw_params).__name__}")
    p_dict = raw_params if isinstance(raw_params, dict) else {}

    expected_ints: Dict[str, int] = {
        "n": 256,
        "cyclotomic_degree_n": 256,
        "N": 128,
        "real_subfield_degree_N": 128,
        "q": 8380417,
        "modulus_q": 8380417,
        "k": k_pub,
        "k_rows": k_pub,
        "public_rows_k": k_pub,
        "l": d_cols,
        "l_cols": d_cols,
        "secret_columns_d": d_cols,
        "eta": eta_u,
        "eta_inf": eta_u,
        "secret_eta": eta_u,
        "gamma1": g1_exp,
        "gamma2": g2_exp,
    }
    if mode == "rounded":
        # FIPS 204 Power2Round dropped bits d = 13 on rounded_t1 queries.
        expected_ints["d"] = 13
        expected_ints["power2round_dropped_bits_d"] = 13
        expected_ints["dropped_bits_d"] = 13
        expected_ints["t0_enum_guessed_rows"] = m_sub_wc
    elif mode == "uncompressed":
        # On uncompressed_t queries, bare d aliases secret_columns_d (4/5/7), while dropped bits must be 0.
        expected_ints["d"] = d_cols
        expected_ints["power2round_dropped_bits_d"] = 0
        expected_ints["dropped_bits_d"] = 0
        expected_ints["active_rank_R"] = int(k_wc)
        expected_ints["optimal_wc_kannan_rank_k"] = int(k_wc)
        expected_ints["optimal_wc_subsample_rows"] = m_sub_wc
    elif mode == "msis":
        expected_ints["d"] = d_cols
        expected_ints["power2round_dropped_bits_d"] = 13
        expected_ints["dropped_bits_d"] = 13
        expected_ints["active_rank_R"] = int(k_sis)
        expected_ints["dual_bdd_module_rank_k_SIS"] = int(k_sis)

    for src_d in (spec, p_dict):
        for key, exp_val in expected_ints.items():
            if key in src_d and src_d[key] is not None:
                got_val = _strict_int(src_d[key], key)
                _require(
                    got_val == exp_val,
                    f"Fixed preset {name} ({mode}) requires {key} == {exp_val}, got {got_val}",
                )
        if "problem_family" in src_d and src_d["problem_family"] is not None:
            pf = src_d["problem_family"]
            _require(isinstance(pf, str), f"problem_family must be a string, got {pf!r}")
            pf_norm = pf.strip().lower()
            exp_pf = "module_sis" if mode == "msis" else "module_lwe"
            if pf_norm:
                _require(pf_norm == exp_pf, f"Fixed preset {name} ({mode}) requires problem_family={exp_pf!r}, got {pf!r}")
        if "scheme" in src_d and src_d["scheme"] is not None:
            sch = src_d["scheme"]
            _require(isinstance(sch, str), f"scheme must be a string, got {sch!r}")
            sch_norm = sch.strip().lower()
            if sch_norm:
                _require(
                    lvl_code in sch_norm and ("dsa" in sch_norm or "msis" in sch_norm),
                    f"Conflicting scheme={sch!r} for {name}",
                )
                if mode != "msis":
                    _require("msis" not in sch_norm, f"Conflicting scheme={sch!r} for Module-LWE preset {name}")
        if "public_key_encoding" in src_d and src_d["public_key_encoding"] is not None:
            enc = src_d["public_key_encoding"]
            _require(isinstance(enc, str), f"public_key_encoding must be a string, got {enc!r}")
            enc_norm = enc.strip().lower()
            if mode == "uncompressed":
                _require(
                    enc_norm in {"uncompressed_t", "uncompressed"},
                    f"Uncompressed {name} preset requires public_key_encoding='uncompressed_t', got {enc!r}",
                )
            elif mode == "rounded":
                _require(
                    enc_norm in {"rounded_t1", "rounded", "fips204_rounded_t1"},
                    f"Rounded {name} preset requires public_key_encoding='rounded_t1', got {enc!r}",
                )
            elif mode == "msis":
                _require(
                    enc_norm in {"rounded_t1", "standard_pk", "fips204_pk"},
                    f"MSIS {name} preset requires standard pk = (rho, t_1) encoding, got {enc!r}",
                )


_NUMFMT_CACHE: List[Any] = []
_REAL_H4_CACHE: Dict[int, float] = {}
_PROV_SMALL_SCHUR_INT_CACHE: Dict[Tuple[int, int], int] = {}
_PROV_SMALL_SCHUR_FLOAT_CACHE: Dict[Tuple[int, int], float] = {}
_PROV_PI_COL_FRAC_CACHE: Dict[int, Fraction] = {}
_PROV_PART_CACHE: Dict[Tuple[int, int], Tuple[Tuple[int, ...], ...]] = {}
_PROV_SCHUR_INT_CACHE: Dict[Tuple[int, Tuple[int, ...]], int] = {}
_PROV_RK_SIGMA_CACHE: Dict[Tuple[int, ...], int] = {}
_PROV_ON_HW_CACHE: Dict[Tuple[int, int], Tuple[bool, int, Any, Any]] = {}
_PROV_INNER_CACHE: Dict[Tuple[int, int, float], Dict[str, float]] = {}
_PROV_RANKTWO_TOWER_CACHE: Dict[int, Tuple[float, float]] = {}

_LN_2 = float.fromhex("0x1.62e42fefa39efp-1")


def _ln_f(x_val: float) -> float:
    return math.log2(float(x_val)) * _LN_2


def _ln_sum_exp_float(vals: Sequence[float]) -> float:
    if not vals:
        return -math.inf
    m = max(vals)
    if m == -math.inf:
        return -math.inf
    return m + _ln_f(sum(math.exp(v - m) for v in vals))


def _log2_sum(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log2(sum(2.0 ** (v - m) if (v - m) > -950.0 else 0.0 for v in vals))


def _dec_round_near(x_val: float, ndigits: int) -> float:
    _require(math.isfinite(float(x_val)) and ndigits >= 0, f"Invalid _dec_round_near({x_val!r}, {ndigits!r})")
    d_q = Decimal(str(float(x_val))).quantize(Decimal(1).scaleb(-ndigits), rounding=ROUND_HALF_EVEN)
    return float(d_q)


def _load_numfmt_mod() -> Any:
    if _NUMFMT_CACHE:
        return _NUMFMT_CACHE[0]
    saved_dps = (mpmath.mp.dps, mpmath.iv.dps)
    try:
        numfmt_path = MODULE_DIR.parent.parent / "common" / "numfmt.py"
        spec = importlib.util.spec_from_file_location("public_common_numfmt_m06p", str(numfmt_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load common/numfmt.py from {numfmt_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NUMFMT_CACHE.append(mod)
        return mod
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved_dps


def _sci_est(x_val: float, sig: int = 8) -> float:
    _require(math.isfinite(x_val) and sig >= 2, f"Invalid _sci_est input {x_val}")
    return float(_load_numfmt_mod().fmt_est(x_val, sig_digits=sig))


def _ln_superfactorial_float(d: int) -> float:
    return sum(math.lgamma(float(r + 1)) for r in range(1, d))


def _lobatto_max_ln_float(delta: int) -> float:
    if delta <= 2:
        return 0.0
    acc = 0.0
    for j in range(3, delta + 1):
        acc += (
            float(j - 2) * _ln_f(float(j - 2))
            + float(j) * _ln_f(float(j))
            - 2.0 * float(j - 1) * _LN_2
            - float(2 * j - 3) * _ln_f(float(2 * j - 3))
        )
    return 0.5 * acc


def _exact_max_schur_int_bins(delta: int, l_int: int) -> int:
    ck = (delta, l_int)
    if ck in _PROV_SMALL_SCHUR_INT_CACHE:
        return _PROV_SMALL_SCHUR_INT_CACHE[ck]
    best = 1
    counts = [0] * (l_int + 1)

    def rec(val: int, rem: int) -> None:
        nonlocal best
        if val == 0:
            if rem < 1:
                return
            counts[0] = rem
            pts: List[int] = []
            for v in range(l_int, -1, -1):
                pts.extend([v] * counts[v])
            prod = 1
            for a in range(delta):
                pa = pts[a] - a
                for b in range(a + 1, delta):
                    prod *= pa - (pts[b] - b)
            if prod > best:
                best = prod
            return
        for c in range(rem - 1, -1, -1):
            counts[val] = c
            rec(val - 1, rem - c)

    rec(l_int, delta)
    _PROV_SMALL_SCHUR_INT_CACHE[ck] = best
    return best


def _ln_max_schur_dim_float(delta: int, ln_l: float, *, exact_small_cap: Optional[int] = 10) -> float:
    cap_ok = True if exact_small_cap is None else (delta <= exact_small_cap)
    if ln_l <= _ln_f(6.0) + 1e-12 and cap_ok:
        lc = max(1, int(math.ceil(math.exp(ln_l) - 1e-12)))
        if lc <= 6:
            key = (delta, lc)
            if key not in _PROV_SMALL_SCHUR_FLOAT_CACHE:
                _PROV_SMALL_SCHUR_FLOAT_CACHE[key] = _ln_f(float(_exact_max_schur_int_bins(delta, lc))) - _ln_superfactorial_float(delta)
            return _PROV_SMALL_SCHUR_FLOAT_CACHE[key]
    fd = delta * (delta - 1) // 2
    lp = (ln_l + 1e-15) if ln_l >= 50.0 else (ln_l + math.log1p(float(delta - 1) / math.exp(ln_l)))
    return _lobatto_max_ln_float(delta) + float(fd) * lp - _ln_superfactorial_float(delta)


def _exact_pi_col_frac(delta: int) -> Fraction:
    if delta in _PROV_PI_COL_FRAC_CACHE:
        return _PROV_PI_COL_FRAC_CACHE[delta]
    best = Fraction(1, 1)
    mu_min = [0] * delta
    for mask in range(1, (1 << delta) - 1):
        mu_min[delta - 1] = 0
        for i in range(delta - 2, -1, -1):
            mu_min[i] = mu_min[i + 1] + (1 if (((mask >> i) & 1) == 0 and ((mask >> (i + 1)) & 1) == 1) else 0)
        num, den = 1, 1
        for a in range(delta):
            if (mask >> a) & 1:
                continue
            for b in range(a + 1, delta):
                if (mask >> b) & 1:
                    dab = (mu_min[a] - mu_min[b]) + (b - a)
                    num *= dab
                    den *= dab - 1
        cand = Fraction(num, den)
        if cand > best:
            best = cand
    _PROV_PI_COL_FRAC_CACHE[delta] = best
    return best


def _exact_ln_max_pi_col_float(delta: int) -> float:
    fr = _exact_pi_col_frac(delta)
    return _ln_f(float(fr.numerator)) - _ln_f(float(fr.denominator))


def _rankl_partitions_bounded(n_boxes: int, max_parts: int) -> Tuple[Tuple[int, ...], ...]:
    ck = (n_boxes, max_parts)
    if ck in _PROV_PART_CACHE:
        return _PROV_PART_CACHE[ck]
    if n_boxes == 0:
        _PROV_PART_CACHE[ck] = ((),)
        return ((),)
    out: List[Tuple[int, ...]] = []

    def rec(rem: int, mv: int, pl: int, pref: Tuple[int, ...]) -> None:
        if rem == 0:
            out.append(pref)
            return
        if pl == 0 or mv == 0 or mv * pl < rem:
            return
        for v in range(min(rem, mv), 0, -1):
            rec(rem - v, v, pl - 1, pref + (v,))

    rec(n_boxes, n_boxes, max_parts, ())
    ans = tuple(out)
    _PROV_PART_CACHE[ck] = ans
    return ans


def _rankl_schur_dim_int(d: int, shape: Tuple[int, ...]) -> int:
    ck = (d, shape)
    if ck in _PROV_SCHUR_INT_CACHE:
        return _PROV_SCHUR_INT_CACHE[ck]
    nu = list(shape) + [0] * max(0, d - len(shape))
    if len(nu) > d:
        if any(x > 0 for x in nu[d:]):
            _PROV_SCHUR_INT_CACHE[ck] = 0
            return 0
        nu = nu[:d]
    num, den = 1, 1
    for a in range(d):
        for b in range(a + 1, d):
            num *= nu[a] - nu[b] + (b - a)
            den *= b - a
    ans = num // den
    _PROV_SCHUR_INT_CACHE[ck] = ans
    return ans


def _rankl_rk_sigma_alpha(alpha: Tuple[int, ...]) -> int:
    if alpha in _PROV_RK_SIGMA_CACHE:
        return _PROV_RK_SIGMA_CACHE[alpha]
    e = sum(alpha)
    if e == 0:
        _PROV_RK_SIGMA_CACHE[alpha] = 1
        return 1
    a = alpha[0]
    c_max = len(alpha)
    prod_cols = 1
    for k_col in range(1, a + 1):
        ck = sum(1 for p in alpha if p >= k_col)
        prod_cols *= math.comb(2 * ck, ck)
    d_vars = c_max * c_max
    tot_poly = sum(math.comb(d_vars + min(i, e - i) - 1, min(i, e - i)) for i in range(e + 1))
    ans = min(prod_cols, tot_poly)
    _PROV_RK_SIGMA_CACHE[alpha] = ans
    return ans


def _rankl_precompute_on_hw(delta: int, de: int) -> Tuple[bool, int, Any, Any]:
    ck = (delta, de)
    if ck in _PROV_ON_HW_CACHE:
        return _PROV_ON_HW_CACHE[ck]
    g_half = delta // 2
    tau = g_half * (delta - g_half)
    E0 = max(20, 2 * math.ceil(float(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2)))
    snap_w = _ln_f(1.0 + 2.0 ** -10)
    if delta <= 5:
        base_ge: Dict[Tuple[int, int], Tuple[float, ...]] = {}
        a_ge: Dict[Tuple[int, int], Tuple[int, ...]] = {}
        for g in range(1, g_half + 1):
            tg = g * (delta - g)
            r0 = min(g, delta - g)
            for e in range(2, E0 + 1, 2):
                bl: List[float] = []
                al: List[int] = []
                for alpha in _rankl_partitions_bounded(e, r0):
                    rks = _rankl_rk_sigma_alpha(alpha)
                    dim_x = _rankl_schur_dim_int(g, alpha) * _rankl_schur_dim_int(delta - g, alpha)
                    if dim_x <= 0:
                        continue
                    a_v = alpha[0]
                    qa_num = a_v + len(alpha) - 1
                    bl.append(snap_w + float(tg) * _LN_2 + _ln_f(float(dim_x)) + _ln_f(float(rks)) + 0.5 * float(e) * _ln_f(float(qa_num)))
                    al.append(a_v)
                if bl:
                    tb_t, ta_t = tuple(bl), tuple(al)
                    base_ge[(g, e)] = tb_t
                    a_ge[(g, e)] = ta_t
                    if delta - g != g:
                        base_ge[(delta - g, e)] = tb_t
                        a_ge[(delta - g, e)] = ta_t
        ans = (False, E0, base_ge, a_ge)
        _PROV_ON_HW_CACHE[ck] = ans
        return ans

    e_pos = [float(ev) for ev in range(2, E0 + 1, 2)]
    m_pos = [0.5 * ev for ev in e_pos]
    lgamma_ep1 = [math.lgamma(ev + 1.0) for ev in e_pos]
    lgamma_mp1 = [math.lgamma(mv + 1.0) for mv in m_pos]
    half_e_ln_e = [0.5 * ev * _ln_f(ev) for ev in e_pos]
    ln4 = _ln_f(4.0)
    e_ln4 = [ev * ln4 for ev in e_pos]
    base_ge_lists: Dict[int, Tuple[float, ...]] = {}
    for g in range(1, g_half + 1):
        tg = g * (delta - g)
        d_vars = float(g * g)
        ln_gam_d1 = math.lgamma(d_vars + 1.0)
        ln_gam_tg = math.lgamma(float(tg))
        row_g: List[float] = []
        for idx, ev in enumerate(e_pos):
            mv = m_pos[idx]
            lrk = min(e_ln4[idx], math.lgamma(d_vars + mv + 1.0) - ln_gam_d1 - lgamma_mp1[idx] + _ln_f(1.0 + mv / (d_vars + mv)))
            ln_binom = math.lgamma(float(tg) + ev) - ln_gam_tg - lgamma_ep1[idx]
            row_g.append(snap_w + float(tg) * _LN_2 + ln_binom + lrk + half_e_ln_e[idx])
        base_ge_lists[g] = tuple(row_g)
    ans_c = (True, E0, base_ge_lists, None)
    _PROV_ON_HW_CACHE[ck] = ans_c
    return ans_c


def _rankl_c_series_on_h3(delta: int, N: int, ln_l: float = 0.0) -> float:
    vth_typ = 0.5 * _ln_f((float(N) / (2.0 * math.pi)) * (2.0 * _ln_f(4.0 * float(max(1, N)))))
    ln_fact_d = _ln_superfactorial_float(delta)
    pi_d = _exact_ln_max_pi_col_float(delta) if delta <= 14 else _ln_f(float(((delta // 2) + 1) ** (delta - (delta // 2))))
    c_phi = _ln_f(4.0)
    tot = 0.0
    for j in range(45):
        ll = ln_l + float(j) * _LN_2
        ld_nu = _ln_max_schur_dim_float(delta, ll, exact_small_cap=10)
        ld_dnu = ld_nu + ln_fact_d
        l_pi = 0.5 * (min(ld_dnu, math.exp(ll) * pi_d) if ll < 50.0 else ld_dnu)
        tot += (0.5 ** j) * (_ln_f(4.0) + 2.0 * ld_nu + l_pi)
    return 2.0 * vth_typ + c_phi + tot


def _eval_heur_e2e_only(*, log2_M_all: float, log2_D: float, delta: int, tau: int, N: int, beta_input: int) -> Tuple[float, float]:
    eta = 1.0 / (2.0 * float(N))
    A0 = 24.0 * float(beta_input) + 16.0 * _ln_f(2.0 * float(delta * N)) + 1.0
    A_star = eta / (4.0 * float(tau))
    N_outer = 1 + max(0, int(math.ceil(4.0 * float(tau) * _ln_f(max(1.0, A0 / A_star)))))
    log2_total_visits = math.log2(float(N_outer)) + float(delta - 1) * log2_D + 2.0 * log2_M_all
    log2_B_samp = 12.0 * (log2_M_all + math.log2(float(beta_input)))
    log2_r1_ht = log2_M_all + math.log2(0.0808)
    log2_R_ht = max(1.0, 2.0 * log2_r1_ht - 1.0)
    kappa_ht = max(7, int(math.ceil(math.log2(2.25) + log2_R_ht)))
    l_rem = kappa_ht - 2
    log2_N_ht = float(l_rem // 2) * (2.0 * log2_M_all + 1.0) + float(l_rem % 2) * (2.0 * log2_M_all - 1.0)
    log2_prep_ht = max(4.0 * log2_M_all + 14.0, 3.0 * log2_M_all + log2_B_samp + 10.0)
    log2_col_ht = 2.0 * log2_M_all + math.log2(float(kappa_ht)) + 5.0
    log2_core_ht = log2_N_ht + max(log2_prep_ht, log2_col_ht) + 0.1
    log2_Qc_ht = max(1.0, 0.5 * log2_M_all + 0.5 * log2_R_ht + 1.5)
    log2_A1_ht = log2_core_ht + 0.5 * log2_Qc_ht + 2.0
    log2_rnds_ht = max(1.0, log2_M_all + log2_B_samp + 4.0)
    log2_A0_ht = math.log2(log2_rnds_ht) + log2_M_all + math.log2(30.0 * (log2_M_all + log2_rnds_ht)) + log2_A1_ht
    return log2_total_visits + _log2_sum([log2_A1_ht, log2_A0_ht]), log2_total_visits


def _rankl_solve_inner_on_ell2(n: int, delta: int, eta_in: float) -> Dict[str, float]:
    ck = (n, delta, eta_in)
    if ck in _PROV_INNER_CACHE:
        return _PROV_INNER_CACHE[ck]
    N = n // 2
    g_half = delta // 2
    tau = g_half * (delta - g_half)
    gamma_I = 0.75
    c_chain = math.sqrt(2.0)
    c_phi = _ln_f(4.0)
    delta_y = 0.02
    e_star_extra = 2 * tau + 8
    used_cauchy, E0, obj1, obj2 = _rankl_precompute_on_hw(delta, e_star_extra)
    ln_a0 = _ln_f(max(6.0, float(N * N) * _ln_f(2.0 * float(max(2, N)))))
    ups_mult = 1.0 + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = 1.5 * (256.0 / 127.0) * ups_mult
    norm_c = (4.0 / 3.0) * 8.0

    if not used_cauchy:
        c_mu = {a_v: _rankl_c_series_on_h3(delta, N, _ln_f(float((2 * a_v) if (a_v % 2 == 0) else (2 * a_v + 2)))) for a_v in range(1, E0 + 1)}
        lw_ge_raw = {(g, e): _ln_sum_exp_float([b + 0.5 * c_mu[a_v] for b, a_v in zip(obj1[(g, e)], obj2[(g, e)])]) for (g, e) in obj1}
        e_int_list: List[int] = []
        half_cmu: List[float] = []
    else:
        lw_ge_raw = {}
        e_int_list = list(range(2, E0 + 1, 2))
        half_cmu = [0.5 * _rankl_c_series_on_h3(delta, N, _ln_f(2.0 * float(ev))) for ev in e_int_list]

    log2_D = 450.0
    cQ = 0.0
    for _it in range(12):
        ln_D = log2_D * _LN_2
        ld_D = _ln_max_schur_dim_float(delta, ln_D, exact_small_cap=10)
        ent_pair = 2.0 * float(tau) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))
        ln_L_hw = _ln_f(c_chain) + 0.5 * _ln_f(ent_pair)
        ln_Theta_rnd = 0.5 * _ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair))
        vth_chi = ln_Theta_rnd
        eps_jl = 2.0 ** -5
        ent_jl = 4.0 * float(tau) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))
        ln_ns = _ln_f(8.0 / (eps_jl ** 2)) + _ln_f(ent_jl)
        i_0 = int(math.ceil((_ln_f(16.0) + ld_D) / _LN_2))
        ln_GK = _ln_f(4.0 * float(i_0)) + ln_ns
        ln_GK_real = _ln_f(6.2 * float(i_0)) + ln_ns
        b1_txi = _ln_f(64.0 * float(N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = _ln_f((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_pair)) + 2.0 * ln_L_hw + ln_GK
        ln_Txi = 0.5 * max(b1_txi, b2_txi)

        n_ln = float(N) * _ln_f(2.0 * float(max(2, N)))
        cst_kap = _ln_f(8.0 * n_ln)
        floor_e2k = _ln_f(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o = 40 if _it == 11 else 6
        n_i = 60 if _it == 11 else 16
        for _o in range(n_o):
            ln_r = 0.0
            for _i in range(n_i):
                cQ = _ln_f(norm_c) + ln_Theta_rnd + _ln_sum_exp_float([_ln_f(16.0) + ln_GK, _ln_f(a_ups) + ln_a0 + ln_e2k + ln_r + 2.0 * ln_Txi])
                req_r = ln_L_hw + vth_chi + 0.5 * cQ - _ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (_ln_f(8.0) + ln_Theta_rnd)
                req_rk = _ln_f((2.0 / 3.0) / ups_mult) + ln_e2k - 2.0 * ln_Txi
                ln_r = max(ln_r, req_r, req_rk, ln_e2k - _ln_f(1.5))
            ln_e2k = max(floor_e2k, (cst_kap + ln_r) / 3.0)

        req_ln_M = 0.0
        if not used_cauchy:
            for g in range(1, delta):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                ln_gd = sum(_ln_f(float(i + j - 1)) for i in range(1, g + 1) for j in range(1, delta - g + 1))
                w_shift = _ln_f(c_chain) + 0.5 * _ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))) - float(tg) * _LN_2
                for e in range(2, E0 + 1, 2):
                    pinv = 0.5 * float(e) - (float(tg) if e >= eg else 0.0)
                    if pinv <= 0.0:
                        continue
                    ext = (_ln_f(2.01) - ln_gd) if e >= eg else 0.0
                    cand = (lw_ge_raw[(g, e)] + w_shift + ext + 0.5 * c_phi + cQ + delta_y + _ln_f(4.0)) / pinv
                    if cand > req_ln_M:
                        req_ln_M = cand
        else:
            const_shift = 0.5 * c_phi + delta_y + _ln_f(4.0) + cQ
            for g in range(1, g_half + 1):
                tg = g * (delta - g)
                eg = 2 * tg + e_star_extra
                ln_gd = sum(math.lgamma(float(i + delta - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
                w_shift = _ln_f(c_chain) + 0.5 * _ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))) - float(tg) * _LN_2
                idx_eg = (eg // 2) - 1
                ext_tail = _ln_f(2.01) - ln_gd
                row_obj = obj1[g]
                for idx, ev_i in enumerate(e_int_list):
                    tp_v = 0.5 * float(ev_i) - (float(tg) if idx >= idx_eg else 0.0)
                    if tp_v <= 0.0:
                        continue
                    val_v = row_obj[idx] + w_shift + half_cmu[idx] + const_shift + (ext_tail if idx >= idx_eg else 0.0)
                    cand_v = val_v / tp_v
                    if cand_v > req_ln_M:
                        req_ln_M = cand_v

        cD = _rankl_c_series_on_h3(delta, N, ln_D)
        c1 = _rankl_c_series_on_h3(delta, N, 0.0)
        ln_M_lin = _ln_f(16.0 * float(tau) / eta_in) + _ln_f(cD + c1 + cQ + 4.0)
        log2_M = max(req_ln_M, ln_M_lin) / _LN_2
        log2_D = log2_M + math.log2(4.0 * float(tau))

    log2_M_all = math.log2(float(max(1, N))) + _ln_max_schur_dim_float(delta, log2_D * _LN_2 + _LN_2, exact_small_cap=10) / _LN_2
    e2e_h, vis_h = _eval_heur_e2e_only(
        log2_M_all=log2_M_all,
        log2_D=log2_D,
        delta=delta,
        tau=tau,
        N=max(1, N),
        beta_input=max(64, 30 * n * delta),
    )
    ans_in = {
        "inner_log2_D": log2_D,
        "inner_log2_M_all": log2_M_all,
        "inner_two_log2M_sq": 2.0 * (log2_M_all ** 2),
        "inner_e2e_log2_gates": e2e_h,
        "inner_outer_log2_visits": vis_h,
    }
    _PROV_INNER_CACHE[ck] = ans_in
    return ans_in


def _bkz_root_hermite_delta0(beta: int) -> float:
    _require(beta >= 40, f"Expected beta >= 40, got {beta}")
    bf = float(beta)
    return ((bf / (2.0 * math.pi * math.e)) * ((math.pi * bf) ** (1.0 / bf))) ** (1.0 / (2.0 * (bf - 1.0)))


def _dyadic_ranktwo_tower_heur_m06(N: int) -> Tuple[float, float]:
    if N <= 1:
        return (0.0, 0.0)
    if N in _PROV_RANKTWO_TOWER_CACHE:
        return _PROV_RANKTWO_TOWER_CACHE[N]
    levels: List[int] = []
    cur = N // 2
    for _ in range(32):
        if cur < 1:
            break
        levels.append(cur)
        if cur == 1:
            break
        cur //= 2
    levels.reverse()
    tot_2m2 = 0.0
    tot_e2e = 0.0
    for idx, n_pl in enumerate(levels):
        st = _rankl_solve_inner_on_ell2(2 * n_pl, 4, 1.0)
        g_2m2 = float(st["inner_two_log2M_sq"])
        g_e2e = float(st["inner_e2e_log2_gates"])
        v_step = float(st["inner_outer_log2_visits"])
        if idx == 0:
            tot_2m2 = g_2m2
            tot_e2e = g_e2e
        else:
            tot_2m2 = _log2_sum([g_2m2, v_step + 1.0 + tot_2m2])
            tot_e2e = _log2_sum([g_e2e, v_step + 1.0 + tot_e2e])
    ans = (tot_2m2, tot_e2e)
    _PROV_RANKTWO_TOWER_CACHE[N] = ans
    return ans


def _rankl_inner_approx_with_tower_m06(N: int, ell: int, eta_in: float = 1.0) -> Dict[str, float]:
    tw_2m2, tw_e2e = _dyadic_ranktwo_tower_heur_m06(N)
    if ell == 2:
        st0 = _rankl_solve_inner_on_ell2(max(2, N), 4, 1.0)
        return {
            "inner_log2_D": float(st0["inner_log2_D"]),
            "inner_log2_M_all": float(st0["inner_log2_M_all"]),
            "inner_two_log2M_sq": tw_2m2,
            "inner_e2e_log2_gates": tw_e2e,
        }
    st = _rankl_solve_inner_on_ell2(2 * N, ell, eta_in)
    vis = float(st["inner_outer_log2_visits"])
    return {
        "inner_log2_D": float(st["inner_log2_D"]),
        "inner_log2_M_all": float(st["inner_log2_M_all"]),
        "inner_two_log2M_sq": _log2_sum([float(st["inner_two_log2M_sq"]), vis + tw_2m2]) if tw_2m2 > 0.0 else float(st["inner_two_log2M_sq"]),
        "inner_e2e_log2_gates": _log2_sum([float(st["inner_e2e_log2_gates"]), vis + tw_e2e]) if tw_e2e > 0.0 else float(st["inner_e2e_log2_gates"]),
    }


def _solve_rankl_sec22_mldsa_bkz(k: int, *, ell: int, beta: int) -> Dict[str, Any]:
    n = 256
    N = 128
    D_in = N * ell
    gs_sq_gh = 2.0 * (float(D_in) / (2.0 * math.pi * math.e)) * (2.0 ** (1.0 - 1.0 / float(N)))
    s_gpv_sq = (_ln_f(800.0 * float(D_in)) / math.pi) * gs_sq_gh
    K_wish = 8 * (ell + int(math.ceil(_ln_f(8.0 * float(N)))))
    p_upper_budget = 1.0 / (32.0 * float(max(1, ell - 1)))
    t_up = math.sqrt(2.0 * _ln_f(float(N) / p_upper_budget))
    ds_mult = ((math.sqrt(float(K_wish)) + math.sqrt(float(ell)) + t_up) ** 2) / float(K_wish)
    ln_a0_sieve = _ln_f(1.5 * ds_mult * float(K_wish) * (float(N) / (2.0 * math.pi)) * s_gpv_sq)
    if beta == D_in:
        ln_a0 = ln_a0_sieve
        in_q = 0.0
        in_q_e2e = 0.0
        in_cl = 0.292 * float(D_in) + 16.0 + math.log2(float(ell))
        b_out = D_in
    else:
        _require(50 <= int(beta) < D_in, f"Expected 50 <= beta < {D_in}, got {beta!r}")
        b_i = int(beta)
        delta_b = _bkz_root_hermite_delta0(b_i)
        ln_a0 = ln_a0_sieve + 2.0 * float(D_in) * _ln_f(delta_b)
        in_cl = 0.292 * float(b_i) + 16.0 + math.log2(8.0 * float(D_in)) + math.log2(float(ell))
        in_submod = _rankl_inner_approx_with_tower_m06(N, ell, 1.0 / (2.0 * float(N)))
        in_q = float(in_submod["inner_two_log2M_sq"])
        in_q_e2e = float(in_submod["inner_e2e_log2_gates"])
        b_out = b_i

    eta = 1.0 / (2.0 * float(N))
    gamma_I = 0.75
    delta_y = 0.02
    c_phi = _ln_f(4.0)
    c_chain = math.sqrt(2.0)
    snap_w = _ln_f(1.0 + 2.0 ** -10)
    tau = 2 * ((k * k) // 4)
    g_max = k // 2
    e_star_extra = 2 * tau + 8
    E0 = max(20, 2 * math.ceil(float(Fraction(8, 3) * (tau + Fraction(9, 2)) / 2)))
    vth_typ = 0.5 * _ln_f((float(N) / (2.0 * math.pi)) * (2.0 * _ln_f(4.0 * float(N))))
    ln_fact_bi = 2.0 * _ln_superfactorial_float(k)
    pi_k = _exact_ln_max_pi_col_float(k)

    def ln_dim_shape(ll: float) -> float:
        return 2.0 * _ln_max_schur_dim_float(k, ll, exact_small_cap=10)

    def z_sesq_bi(lw: float) -> float:
        return 2.0 * _ln_max_schur_dim_float(k, lw, exact_small_cap=10) + vth_typ + 0.5 * _ln_f(32.0)

    def z_stage2(ll: float) -> float:
        ld_nu = ln_dim_shape(ll)
        ld_dnu = ld_nu + ln_fact_bi
        l_pi = 0.5 * (min(ld_dnu, 2.0 * math.exp(ll) * pi_k) if ll < 50.0 else ld_dnu)
        return _ln_f(4.0) + 2.0 * ld_nu + l_pi + z_sesq_bi(ll + _LN_2)

    def c_series(ll: float) -> float:
        return 2.0 * vth_typ + c_phi + sum((0.5 ** j) * z_stage2(ll + float(j) * _LN_2) for j in range(45))

    e_list = list(range(2, E0 + 1, 2))
    half_cmu_map = {e_v: 0.5 * c_series(_ln_f(2.0 * float(e_v))) for e_v in e_list}
    sesq_2e_map = {e_v: z_sesq_bi(_ln_f(2.0 * float(e_v))) + _LN_2 for e_v in e_list}
    base_ge_cauchy: Dict[Tuple[int, int], float] = {}
    for g in range(1, g_max + 1):
        tg = 2 * g * (k - g)
        d_vars = float(2 * g * g)
        for e_v in e_list:
            m_v = 0.5 * float(e_v)
            lrk = min(
                float(e_v) * _ln_f(4.0),
                math.lgamma(d_vars + m_v + 1.0) - math.lgamma(d_vars + 1.0) - math.lgamma(m_v + 1.0) + _ln_f(1.0 + m_v / (d_vars + m_v)),
            )
            lbin = math.lgamma(float(tg + e_v)) - math.lgamma(float(tg)) - math.lgamma(float(e_v + 1))
            base_ge_cauchy[(g, e_v)] = snap_w + float(tg) * _LN_2 + lbin + lrk + 0.5 * float(e_v) * _ln_f(float(e_v)) + half_cmu_map[e_v] + sesq_2e_map[e_v]

    c1_val = c_series(0.0)
    el = float(ell)
    fr = 2.0 / el
    norm_c = (4.0 / 3.0) * 8.0
    ups_mult_lin = (el - 1.0) + (25.0 / 16.0) * (gamma_I ** 2)
    a_ups = (1.5 * (256.0 / 127.0) * ups_mult_lin) if ell == 2 else (1.5 * (128.0 / 127.0) * (((el - 1.0) + 1.25 * gamma_I) ** 2))
    gk_lead = 2985.0 / 128.0

    log2_D = float(max(350, 18 * tau))
    cQ = 0.0
    for _it in range(12):
        ln_D = log2_D * _LN_2
        ent_pair = 2.0 * float(tau) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))
        ent_xi = 2.0 * float(tau) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * max(1.0, el - 1.0) * float(N))
        ln_L_hw = _ln_f(c_chain) + 0.5 * _ln_f(ent_pair)
        ln_Theta_rnd = 0.5 * _ln_f((float(N) / (2.0 * math.pi)) * (2.0 * ent_pair))
        vth_chi = ln_Theta_rnd
        eps_jl = 2.0 ** -5
        ent_jl = 4.0 * float(tau) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))
        ln_ns = _ln_f(8.0 / (eps_jl ** 2)) + _ln_f(ent_jl)
        ln_GK = _ln_f(gk_lead) + ln_ns
        ln_GK_real = _ln_f(1.55 * gk_lead) + ln_ns
        b1_txi = _ln_f(64.0 * max(1.0, el - 1.0) * float(N) / (9.0 * (gamma_I ** 2))) + ln_GK_real
        b2_txi = _ln_f((4.0 / (2.0 * math.pi)) * float(N) * (2.0 * ent_xi)) + 2.0 * ln_L_hw + ln_GK
        ln_Txi = 0.5 * max(b1_txi, b2_txi)

        n_ln = float(N) * _ln_f(2.0 * float(N))
        cst_kap = _ln_f(8.0 * n_ln) + _ln_f(el / 2.0)
        floor_e2k = _ln_f(16.0 * n_ln)
        ln_e2k = floor_e2k
        n_o_cur = 40 if _it == 11 else 6
        n_i_cur = 60 if _it == 11 else 16
        for _o in range(n_o_cur):
            ln_r = 0.0
            for _i in range(n_i_cur):
                cQ = _ln_f(norm_c) + ln_Theta_rnd + _ln_sum_exp_float([_ln_f(128.0) + ln_GK, _ln_f(a_ups) + ln_a0 + ln_e2k + fr * ln_r + 2.0 * ln_Txi])
                req_r = ln_L_hw + vth_chi + 0.5 * cQ - _ln_f(0.25 * gamma_I) - ln_Txi - 0.5 * (_ln_f(8.0) + ln_Theta_rnd)
                req_rk = (_ln_f((2.0 / 3.0) / ups_mult_lin) + (ln_e2k / (el - 1.0)) - 2.0 * ln_Txi) / fr
                req_e = ((ln_e2k / (el - 1.0)) - _ln_f(1.5)) / (fr * (el - 1.0))
                ln_r = max(ln_r, req_r, req_rk, req_e)
            ln_e2k = max(floor_e2k, ((el - 1.0) * cst_kap + (2.0 * (el - 1.0) / el) * ln_r) / (el + 1.0))

        req_ln_M = 0.0
        for g in range(1, g_max + 1):
            tg = 2 * g * (k - g)
            eg = 2 * tg + e_star_extra
            ln_gd = 2.0 * sum(math.lgamma(float(i + k - g)) - math.lgamma(float(i)) for i in range(1, g + 1))
            w_shift = _ln_f(c_chain) + 0.5 * _ln_f(2.0 * float(max(1, tg)) * max(1.0, ln_D + _ln_f(6.0)) + _ln_f(4.0 * float(N))) - float(tg) * _LN_2
            for e_v in e_list:
                pinv = 0.5 * float(e_v) - (float(tg) if e_v >= eg else 0.0)
                if pinv <= 0.0:
                    continue
                ext = (_ln_f(2.01) - ln_gd) if e_v >= eg else 0.0
                cand = (base_ge_cauchy[(g, e_v)] + w_shift + ext + 0.5 * c_phi + cQ + delta_y + _ln_f(4.0)) / pinv
                if cand > req_ln_M:
                    req_ln_M = cand
        cD = c_series(ln_D)
        ln_M_lin = _ln_f(16.0 * float(tau) / eta) + _ln_f(cD + c1_val + cQ + 4.0)
        log2_M = max(req_ln_M, ln_M_lin) / _LN_2
        log2_D = log2_M + math.log2(4.0 * float(tau))

    log2_M_all = 1.0 + math.log2(float(N)) + ln_dim_shape(log2_D * _LN_2 + _LN_2) / _LN_2
    outer_two_log2M_sq = 2.0 * (log2_M_all ** 2)
    e2e_heur, outer_vis = _eval_heur_e2e_only(
        log2_M_all=log2_M_all, log2_D=log2_D, delta=k, tau=tau, N=N, beta_input=k * n * 30
    )
    q_two_log2M_sq = _log2_sum([outer_two_log2M_sq, outer_vis + in_q]) if in_q > 0.0 else outer_two_log2M_sq
    q_e2e_gates = _log2_sum([e2e_heur, outer_vis + in_q_e2e]) if in_q_e2e > 0.0 else e2e_heur
    return {
        "ell": ell,
        "beta": b_out,
        "inner_z_dim": D_in,
        "outer_log2_visits": outer_vis,
        "inner_log2_gates_classical": in_cl,
        "two_log2M_sq": q_two_log2M_sq,
        "e2e_heuristic_log2_G": q_e2e_gates,
    }


def _evaluate_rankl_bkz_beta_mldsa_pure(k: int, beta: int) -> Dict[str, Any]:
    old_dps = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        _require(isinstance(beta, int) and not isinstance(beta, bool) and beta >= 50, f"Invalid beta={beta!r}")
        N_pl = 128
        cands = [
            _solve_rankl_sec22_mldsa_bkz(k, ell=el, beta=min(int(beta), N_pl * el))
            for el in range(3, 9)
        ]
        best = min(cands, key=lambda d: float(d["e2e_heuristic_log2_G"]))
        b_eff = int(best["beta"])
        d_in = int(best["inner_z_dim"])
        return {
            "beta": int(beta),
            "effective_beta": b_eff,
            "mode": "sieve_hkz" if b_eff == d_in else "bkz_beta",
            "best_ell": int(best["ell"]),
            "inner_z_dim": d_in,
            "delta_0_cn11": _dec_round_near(_bkz_root_hermite_delta0(b_eff), 8) if b_eff < d_in else None,
            "e2e_log2_G": _dec_round_near(float(best["e2e_heuristic_log2_G"]), 1),
            "two_log2M_sq": _sci_est(float(best["two_log2M_sq"]), 8),
            "outer_log2_visits": _dec_round_near(float(best["outer_log2_visits"]), 2),
            "inner_per_call_log2_classical_ops": _dec_round_near(float(best["inner_log2_gates_classical"]), 2),
        }
    finally:
        mpmath.mp.dps, mpmath.iv.dps = old_dps


def _real_subfield_4assumption_e2e_gates(k_int: int) -> float:
    """
    First-principles Without-BKZ 4-assumption heuristic E2E log2 gates over totally real O_128
    (delta = 2*k, zero CM lift), explicitly summing the outer O_128 SquareRoot call and the
    7-step recursive Section 23 RankTwo_128 dyadic subfield tower down to Z with Lemma 23.3
    cumulative visit multiplicities.
    """
    key = int(k_int)
    if key in _REAL_H4_CACHE:
        return _REAL_H4_CACHE[key]
    saved = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        delta = 2 * key
        tau = (delta // 2) * (delta - (delta // 2))
        r_in = _rankl_solve_inner_on_ell2(256, delta, 1.0 / 256.0)
        e2e_h, vis_h = _eval_heur_e2e_only(
            log2_M_all=float(r_in["inner_log2_M_all"]),
            log2_D=float(r_in["inner_log2_D"]),
            delta=delta,
            tau=tau,
            N=128,
            beta_input=256 * delta * 30,
        )
        terms_log2: List[float] = [e2e_h]
        cum_visits_log2 = vis_h
        for n_sub in (128, 64, 32, 16, 8, 4, 2):
            N_sub = n_sub // 2
            r_rk2 = _rankl_solve_inner_on_ell2(n_sub, 4, 1.0)
            e_rk2_h, e_rk2_vis = _eval_heur_e2e_only(
                log2_M_all=float(r_rk2["inner_log2_M_all"]),
                log2_D=float(r_rk2["inner_log2_D"]),
                delta=4,
                tau=4,
                N=N_sub,
                beta_input=max(64, n_sub * 4 * 30),
            )
            terms_log2.append(cum_visits_log2 + e_rk2_h)
            cum_visits_log2 += 1.0 + e_rk2_vis
        tot_g = float(_log2_sum(terms_log2))
        ans = _check_pos_float(_dec_round_near(tot_g, 2), f"real_on_h4[k={key}]", 1e8)
        _REAL_H4_CACHE[key] = ans
        return ans
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved


_CM_PROVED_SCOPE_NOTE = (
    "Uses conjugate-invariant CM bi-shapes over Q(zeta_512)/O_128 (n = 256) with uniform Stage-1 cutoff D_g == D "
    "and Module 03's division-free j_im = zeta_512^128 off-diagonal R-Hermitian lift + two-copy Cartan closure "
    "on free rational-determinant R-modules."
)

_CM_UNVERIFIED_SCOPE_NOTE = (
    "Uses conjugate-invariant CM bi-shapes over Q(zeta_512)/O_128; conditional on Module 03's "
    "off-diagonal CM Hermitian lift proof."
)


def _load_cached_stdout() -> Dict[str, Any]:
    stdout_path = MODULE_DIR / "stdout.json"
    if not stdout_path.exists():
        raise RuntimeError(f"Missing precomputed {stdout_path}; run verify_mldsa_and_msis.py --write-stdout first.")
    raw = json.loads(stdout_path.read_text(encoding="utf-8"))
    _require(isinstance(raw, dict), f"Malformed stdout.json root type: {type(raw).__name__}")
    for sec in ("section_1_uncompressed_mlwe", "section_3_section13_msis_forgery", "section_4_deployed_rounded_fips204"):
        _require(sec in raw and isinstance(raw[sec], dict), f"Missing {sec} in Module 06 stdout.json")
    return raw


def _unknown_m06_response(
    preset_id: str,
    fam: str,
    name: str,
    reason: str,
    *,
    is_uncompressed: bool = False,
) -> Dict[str, Any]:
    if is_uncompressed:
        lbl = f"{name} key recovery query (uncompressed t supplied: t = A s_1 + s_2 mod q)"
        in_mod = f"{name} Module-LWE instance with uncompressed t supplied (t = A s_1 + s_2 mod q)"
    elif fam == "module_sis":
        lbl = f"{name} Section 13 Module-SIS query"
        in_mod = f"Standard FIPS 204 {name} public key pk = (rho, t_1)"
    else:
        lbl = f"{name} key recovery on deployed FIPS 204 compressed public key pk = (rho, rounded t_1)"
        in_mod = f"Deployed standardized FIPS 204 {name} public key pk = (rho, t_1)"
    return {
        "schema_version": "1.0",
        "preset_id": preset_id,
        "problem_family": fam,
        "label": lbl,
        "input_model": in_mod,
        "parameters": {"cyclotomic_degree_n": 256, "modulus_q": 8380417},
        "applicability_status": "unknown",
        "applicability_scope": "Module 06 ML-DSA / Module-SIS certified domain (n=256, q=8380417, integer 50 <= beta <= 1024, boolean show_beta_sweep)",
        "applicability_reason": reason,
        "dominant_subroutine": "unknown",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": [],
            "complete_heuristic": [],
            "bkz_baselines": [],
        },
        "comparison_summary": f"Query parameter validation failed on {preset_id}: {reason}",
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": [],
    }


def _dedup_curve_pts(pts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen_hkz: set[Tuple[int, int]] = set()
    for pt in pts:
        if str(pt.get("mode", "")) == "sieve_hkz":
            hk = (int(pt["best_ell"]), int(pt["effective_beta"]))
            if hk in seen_hkz:
                continue
            seen_hkz.add(hk)
            pt_c = dict(pt)
            pt_c["beta"] = int(pt["effective_beta"])
            out.append(pt_c)
        else:
            out.append(pt)
    return out


def _select_rankl_curve_points(
    k_str: str,
    rk_entry: Dict[str, Any],
    spec: Dict[str, Any],
    default_betas: Tuple[int, ...],
) -> List[Dict[str, Any]]:
    curve_all: List[Dict[str, Any]] = _dedup_curve_pts(list(rk_entry.get("bkz_beta_curve", [])))
    by_beta = {int(pt["beta"]): pt for pt in curve_all}
    params = spec.get("parameters")
    p_dict = params if isinstance(params, dict) else {}

    seen_betas: List[int] = []
    for src_d in (spec, p_dict):
        for bk in ("beta", "bkz_beta"):
            if bk in src_d and src_d[bk] is not None:
                seen_betas.append(_strict_int(src_d[bk], bk))
    _require(len(set(seen_betas)) <= 1, f"Conflicting beta / bkz_beta parameters: {seen_betas}")

    seen_sweeps: List[bool] = []
    for src_d in (spec, p_dict):
        if "show_beta_sweep" in src_d and src_d["show_beta_sweep"] is not None:
            swv = src_d["show_beta_sweep"]
            _require(isinstance(swv, bool), f"show_beta_sweep must be bool, got {swv!r}")
            seen_sweeps.append(swv)
    _require(len(set(seen_sweeps)) <= 1, f"Conflicting show_beta_sweep parameters: {seen_sweeps}")
    raw_sweep = seen_sweeps[0] if seen_sweeps else False

    if seen_betas:
        b_req = seen_betas[0]
        _require(50 <= b_req <= 1024, f"Requested beta={b_req} outside [50, 1024] for n=256 (N=128)")
        if b_req in by_beta:
            return [by_beta[b_req]]
        return [_evaluate_rankl_bkz_beta_mldsa_pure(int(k_str), b_req)]
    if bool(raw_sweep):
        return curve_all
    selected: List[Dict[str, Any]] = []
    for b_v in default_betas:
        if b_v in by_beta:
            selected.append(by_beta[b_v])
    return _dedup_curve_pts(selected if selected else curve_all[:3])


def _format_rankl_curve_row(
    pt: Dict[str, Any],
    *,
    cm_proved: bool,
    context_desc: str,
    additive_log2_offset: float = 0.0,
    extra_assumption: str = "",
) -> Dict[str, Any]:
    b_req = int(pt["beta"])
    b_eff = int(pt["effective_beta"])
    best_ell = int(pt["best_ell"])
    mode = str(pt["mode"])
    in_cl = _check_pos_float(pt["inner_per_call_log2_classical_ops"], f"inner_cl[beta={b_req}]", 10.0)
    out_vis = _check_pos_float(pt["outer_log2_visits"], f"outer_vis[beta={b_req}]", 10.0)
    base_val = _check_pos_float(pt["e2e_log2_G"], f"e2e_log2_G[beta={b_req}]", 1e8)
    val = base_val + additive_log2_offset
    tot_cl = in_cl + out_vis + additive_log2_offset
    cm_assump_tail = (
        " Uses Module 03's division-free off-diagonal CM Hermitian lift on free rational-determinant R-modules."
        if cm_proved
        else " Conditional on Module 03's off-diagonal CM Hermitian lift."
    )
    if mode == "sieve_hkz":
        alg_id = f"rankl_sieve_hkz_beta{b_eff}_sec22_heuristic"
        desc = (
            f"Section 22 rank-ell={best_ell} hybrid descent with classical sieve-HKZ (beta={b_eff}=N*ell) on {context_desc} "
            f"(quantum gates; ~2^{in_cl:.2f} classical sieve ops/visit reported separately)"
        )
        inner_cost = (
            f"classical BDGL sieve-HKZ in dimension {b_eff}: {in_cl:.2f} log2 classical ops/visit across ~2^{out_vis:.2f} outer visits "
            "(reported in classical units, never max-merged with quantum gates)"
        )
        assump = (
            f"Higher-rank Lemma 22.9 concentration at ell={best_ell}; Wishart [DS01] extreme-eigenvalue bound; "
            f"4-assumption Part 3/Part 5 concentration; classical BDGL sieve-HKZ at beta={b_eff}."
        )
    else:
        d0_v = float(pt["delta_0_cn11"])
        alg_id = f"rankl_bkz_beta{b_req}_sec22_heuristic"
        desc = (
            f"Section 22 rank-ell={best_ell} hybrid descent with classical [CN11] BKZ-{b_req} (delta_0={d0_v:.8f}) on {context_desc} "
            f"(quantum gates; ~2^{in_cl:.2f} classical BKZ ops/visit reported separately)"
        )
        inner_cost = (
            f"classical [CN11] BKZ-{b_eff} in Z-dim {pt['inner_z_dim']}: {in_cl:.2f} log2 classical ops/visit across ~2^{out_vis:.2f} outer visits "
            "(kept in classical units, never max-merged with quantum gates)"
        )
        assump = (
            f"Higher-rank Lemma 22.9 concentration at ell={best_ell}; Chen-Nguyen [CN11] root-Hermite delta_0({b_eff})={d0_v:.8f}; "
            f"Wishart [DS01] extreme-eigenvalue bound; 4-assumption Part 3/Part 5 concentration."
        )
    if extra_assumption:
        assump = assump + " " + extra_assumption
    assump = assump + cm_assump_tail
    return {
        "algorithm_id": alg_id,
        "description": desc,
        "value": val,
        "unit": "log2_elementary_quantum_gates",
        "direction": "estimate",
        "evidence_tag": "[Heuristic]" if cm_proved else "[Heuristic + Conditional CM lift]",
        "conditional_cm_lift": not cm_proved,
        "blocksize_beta": b_eff,
        "inner_classical_ops_per_visit_log2": in_cl,
        "inner_classical_ops_log2": tot_cl,
        "scope_note": _CM_PROVED_SCOPE_NOTE if cm_proved else _CM_UNVERIFIED_SCOPE_NOTE,
        "assumptions": assump,
        "source_module": SOURCE_MODULE,
        "inner_subroutine_cost": inner_cost,
        "scaling_in_n": "exponential",
        "scaling_parameter": "ring_degree_N_at_fixed_ell_or_beta_equals_N_ell",
    }


def _load_numfmt_helper() -> Any:
    nf_path = MODULE_DIR.parents[1] / "common" / "numfmt.py"
    spec = importlib.util.spec_from_file_location("_m06p_numfmt", str(nf_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {nf_path}")
    saved = (mpmath.mp.dps, mpmath.iv.dps)
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved


def _floor_binary64_from_decimal(dec_str: str) -> float:
    """Convert an exact decimal lower-bound string to an IEEE-754 binary64 float strictly <= the exact rational value."""
    _require(isinstance(dec_str, str) and len(dec_str.strip()) > 0, f"Invalid decimal string {dec_str!r}")
    exact_q = Fraction(Decimal(dec_str.strip()))
    val = float(dec_str.strip())
    for _ in range(4):
        if Fraction(val) <= exact_q:
            break
        val = math.nextafter(val, 0.0)
    _require(0.0 < val <= 1.0 and Fraction(val) <= exact_q, f"Downward binary64 conversion failed for {dec_str!r}")
    return val


def _recompute_m06_extraction_and_total_cl(
    n_ring: int, k_mod: int, s_full: int, q_mod: int, h_payload: int, h_out_log2: int, bc_m04_ub: float
) -> Tuple[float, float]:
    """Recompute 80-digit outward log2(W_extract) and log2(B_{C,M04} + W_extract) at H_out = 2^h_out_log2."""
    saved = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        iv = mpmath.iv
        numfmt_mod = _load_numfmt_helper()
        ln2_v = iv.log(iv.mpf(2))

        def _iv_lsum2(a_v: Any, b_v: Any) -> Any:
            lo_mx = max(a_v.a, b_v.a)
            hi_mx = max(a_v.b, b_v.b)
            hi_mn = min(a_v.b, b_v.b)
            if (hi_mn - hi_mx) <= mpmath.mp.mpf("-220"):
                up_v = iv.mpf([hi_mx, hi_mx]) + iv.log(iv.mpf(1) + iv.mpf([0, 1]) * (iv.mpf(2) ** -220)) / ln2_v
                return iv.mpf([lo_mx, up_v.b])
            lo_mn = min(a_v.a, b_v.a)
            lo_v = iv.mpf([lo_mx, lo_mx]) + iv.log(iv.mpf(1) + iv.exp(iv.mpf([lo_mn - lo_mx, lo_mn - lo_mx]) * ln2_v)) / ln2_v
            up_v = iv.mpf([hi_mx, hi_mx]) + iv.log(iv.mpf(1) + iv.exp(iv.mpf([hi_mn - hi_mx, hi_mn - hi_mx]) * ln2_v)) / ln2_v
            return iv.mpf([lo_v.a, up_v.b])

        def _iv_l2_pow_plus(h_i: int, c_i: int) -> Any:
            h_iv = iv.mpf(h_i)
            if c_i == 0:
                return h_iv
            if h_i - c_i.bit_length() >= 220:
                return h_iv + iv.log(iv.mpf(1) + iv.mpf([0, 1]) * (iv.mpf(2) ** -220)) / ln2_v
            return h_iv + iv.log(iv.mpf(1) + iv.mpf(c_i) * (iv.mpf(2) ** (-h_i))) / ln2_v

        q_bits = q_mod.bit_length()
        delta_amb = h_payload + ((n_ring * k_mod - 1).bit_length()) + 2
        ceil_log2_np1 = n_ring.bit_length()
        l2_h_amb = _iv_l2_pow_plus(h_out_log2, delta_amb)
        l2_h_slv = _iv_l2_pow_plus(h_out_log2, delta_amb + ceil_log2_np1 + 2)
        l2_h_ver = _iv_l2_pow_plus(h_out_log2, delta_amb + q_bits + 4)
        l2_wc = iv.mpf(16) + iv.mpf(3) * (iv.log(iv.mpf(k_mod * n_ring)) / ln2_v) + iv.mpf(2) * l2_h_amb
        l2_ws = iv.mpf(20) + iv.mpf(5) * (iv.log(iv.mpf(n_ring)) / ln2_v) + iv.mpf(2) * l2_h_slv
        l2_wv = iv.mpf(18) + iv.mpf(3) * (iv.log(iv.mpf(s_full * n_ring)) / ln2_v) + iv.mpf(2) * l2_h_ver
        l2_wext = _iv_lsum2(_iv_lsum2(l2_wc, l2_ws), l2_wv)
        bc_q = Fraction(Decimal(repr(float(bc_m04_ub))))
        bc_iv = iv.mpf(bc_q.numerator) / iv.mpf(bc_q.denominator)
        bc_tot = _iv_lsum2(bc_iv, l2_wext)
        return (
            float(numfmt_mod.fmt_upper(l2_wext._mpi_[1], sig_digits=10)),
            float(numfmt_mod.fmt_upper(bc_tot._mpi_[1], sig_digits=10)),
        )
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved


def _build_uncompressed_preset(preset_id: str, lvl_code: str, data: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    _validate_fixed_mldsa_overrides(spec, lvl_code, "uncompressed")
    name, d_cols, k_pub, eta_u, m_sub_wc, k_wc, k_id, _ = _LEVEL_INFO[lvl_code]
    cm_proved_wc = _is_m03_cm_closure_proved(data, str(k_wc))
    cm_proved_id = _is_m03_cm_closure_proved(data, str(k_id))

    s1 = data["section_1_uncompressed_mlwe"]
    cert_key_by_lvl = {"44": "ML-DSA-44_msub2_k7", "65": "ML-DSA-65_msub3_k9", "87": "ML-DSA-87_msub3_k11"}
    cert_j1 = s1["thm_m06_3_idealized_j1_certificates"][cert_key_by_lvl[lvl_code]]
    cm_id = s1["thm_m06_4_cm_bishape_certified_k_6_to_16"][k_id]
    rs_id = s1["thm_m06_4_real_subfield_certified_k_7_9_11_12_16"][k_id]
    rk_id_full = s1["sec22_rankl_descent_k_7_9_11_12_16"][k_id]
    rk_wb = rk_id_full["without_bkz_regimes"]
    bkz = s1["primal_usvp_bkz_by_level"][name]

    default_betas = {"44": (100, 414, 768), "65": (100, 614, 768), "87": (100, 400, 768)}[lvl_code]
    curve_pts = _select_rankl_curve_points(k_id, rk_id_full, spec, default_betas)

    cb_root = s1.get("thm_m06_4b_uncompressed_average_case_consumer_bridge", {})
    cb_levels = cb_root.get("levels") if isinstance(cb_root, dict) else None
    cb_lvl = cb_levels.get(name) if isinstance(cb_levels, dict) else None
    m_sub_avg = _strict_int(cert_j1["m_rows"], "cert_j1.m_rows")
    k_avg_int = _strict_int(cert_j1["k_mod"], "cert_j1.k_mod")
    _require(str(k_avg_int) == str(k_id), f"Expected average-case rank k={k_id} on {name}, got {k_avg_int}")
    delta_avg = 2 * k_avg_int
    cert_cov_str = str(cert_j1["p_joint_good_lb_9dec_str"])
    cov_lb = _floor_binary64_from_decimal(cert_cov_str)
    w_exact_q = {"44": Fraction(2466, 100), "65": Fraction(4387, 100), "87": Fraction(2387, 100)}[lvl_code]
    a_w_exp, d_w_exp = int(w_exact_q.numerator), int(w_exact_q.denominator)
    h_pay_exp = max(d_w_exp.bit_length(), a_w_exp.bit_length(), (8380417 * d_w_exp).bit_length())
    b_req_exp = 3 * h_pay_exp + ((256 * k_avg_int - 1).bit_length()) + 2
    s_full_exp = d_cols + k_pub + 1

    # Cross-validate bridge fields against Theorem M06.3 and Theorem M06.4 records:
    bridge_sync_reason: Optional[str] = None
    expected_route_sources = {
        "cm_multiscale": (
            float(cm_id["proved_multiscale_e2e_log2_G_ub_10sig"]),
            float(cm_id["proved_multiscale_classical_poly_ops_log2_ub"]),
            int(cm_id["proved_multiscale_hnf_out_height_log2_ub"]),
        ),
        "cm_singlescale": (
            float(cm_id["proved_single_scale_e2e_log2_G_ub_10sig"]),
            float(cm_id["proved_single_scale_classical_poly_ops_log2_ub"]),
            int(cm_id["proved_single_scale_hnf_out_height_log2_ub"]),
        ),
        "real_multiscale": (
            float(rs_id["proved_real_subfield_multiscale_e2e_log2_G_ub"]),
            float(rs_id["proved_real_subfield_multiscale_classical_poly_ops_log2_ub"]),
            int(rs_id["proved_real_subfield_multiscale_hnf_out_height_log2_ub"]),
        ),
        "real_singlescale": (
            float(rs_id["proved_real_subfield_e2e_log2_G_ub"]),
            float(rs_id["proved_real_subfield_classical_poly_ops_log2_ub"]),
            int(rs_id["proved_real_subfield_hnf_out_height_log2_ub"]),
        ),
    }
    try:
        _require(
            isinstance(cb_root, dict)
            and cb_root.get("all_12_route_height_comparisons_pass") is True
            and cb_root.get("bareiss_positive_scrambled_fixture_passed") is True
            and isinstance(cb_lvl, dict),
            "consumer bridge block missing or uncertified",
        )
        _require(
            _strict_int(cert_j1["J_idealized_certified"], "J_idealized") == 1
            and _strict_int(cb_lvl.get("m_sub"), "cb.m_sub") == m_sub_avg
            and _strict_int(cb_lvl.get("k_mod"), "cb.k_mod") == k_avg_int
            and _strict_int(cb_lvl.get("w_numerator"), "cb.a_w") == a_w_exp
            and _strict_int(cb_lvl.get("w_denominator"), "cb.d_w") == d_w_exp
            and Fraction(a_w_exp, d_w_exp) == Fraction(Decimal(str(cert_j1["w"])))
            and _strict_int(cb_lvl.get("common_cleared_b_req_bits"), "cb.b_req") == b_req_exp
            and b_req_exp < 30 * 256 * k_avg_int,
            "bridge rank/weight/height disagrees with Theorem M06.3",
        )
        _require(
            str(cb_lvl.get("p_joint_good_lb_9dec_str")) == cert_cov_str
            and float(cb_lvl.get("p_joint_good_lb_9dec", -1.0)) == float(cert_j1["p_joint_good_lb_9dec"])
            and str(cb_lvl.get("p_joint_good_lb_downward_binary64_repr")) == repr(cov_lb)
            and float(cb_lvl.get("min_planted_gap_lb_nats", -1.0)) == float(cert_j1["min_Delta_Q_lb_6dec"])
            and Fraction(Decimal(str(cert_j1["min_Delta_Q_lb_6dec"]))) > Fraction(3, 2048),
            "bridge coverage or planted gap disagrees with Theorem M06.3",
        )
        rt_map = cb_lvl["routes"]
        _require(isinstance(rt_map, dict), "cb_lvl.routes is not an object")
        for r_key, (exp_g, exp_m04_cl, exp_hout) in expected_route_sources.items():
            rt_obj = rt_map.get(r_key)
            _require(isinstance(rt_obj, dict), f"missing bridge route {r_key}")
            _require(
                float(rt_obj.get("quantum_expected_gates_log2_ub", -1.0)) == exp_g
                and float(rt_obj.get("m04_classical_bit_ops_log2_ub", -1.0)) == exp_m04_cl
                and _strict_int(rt_obj.get("hnf_out_height_log2_ub"), f"{r_key}.hout") == exp_hout,
                f"bridge route {r_key} disagrees with Theorem M06.4 upstream figures",
            )
            exp_wext, exp_tot_cl = _recompute_m06_extraction_and_total_cl(
                256, k_avg_int, s_full_exp, 8380417, h_pay_exp, exp_hout, exp_m04_cl
            )
            _require(
                float(rt_obj.get("extraction_bit_ops_log2_ub", -1.0)) == exp_wext
                and float(rt_obj.get("total_classical_bit_ops_log2_ub", -1.0)) == exp_tot_cl,
                f"bridge route {r_key} classical totals disagree with recomputed H_out = 2^h outward sum",
            )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        bridge_sync_reason = str(exc)
        rt_map = {}

    cov_str = cert_cov_str
    b_req_bits = b_req_exp
    avg_model_clause = (
        f"recovers modeled algebraic short vector (s_1, s_2) in R^{d_cols} x R^{k_pub} with ||(s_1, s_2)||_inf <= {eta_u} "
        f"from uncompressed t = A s_1 + s_2 mod q under the README.md pseudorandom-as-random convention "
        f"(uniform expected work across all admissible inputs, certified random-key success Pr[G] >= {cov_str} "
        f"on subsampled graph rank m_sub={m_sub_avg}, k={k_avg_int}, J=1, common-cleared basis height b_req={b_req_bits} bits, "
        "d_w B_DSA coordinate conversion, and bounded fail-safe Bareiss termination)"
    )

    def _mk_avg_proved_row(alg_id: str, route_key: str, desc_prefix: str, scope_prefix: str) -> Dict[str, Any]:
        rt = rt_map[route_key]
        return {
            "algorithm_id": alg_id,
            "description": f"{desc_prefix} on {name} with uncompressed t supplied ({avg_model_clause})",
            "value": _check_pos_float(rt["quantum_expected_gates_log2_ub"], f"{route_key}.gates", 1e8),
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Proved]",
            "problem_model": "average_case_random_key",
            "certified_key_coverage_probability_lb": cov_lb,
            "classical_poly_ops_log2_ub": _check_pos_float(rt["total_classical_bit_ops_log2_ub"], f"{route_key}.cl_ops", 1e5),
            "extraction_bit_ops_log2_ub": _check_pos_float(rt["extraction_bit_ops_log2_ub"], f"{route_key}.ext_ops", 50.0),
            "hnf_output_entry_height_log2_ub": _strict_int(rt["hnf_out_height_log2_ub"], f"{route_key}.hnf_out"),
            "common_cleared_input_height_bits": b_req_bits,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "Included in value: 7-step Section 23 RankTwo_128 dyadic subfield tower + Part 5 collimation",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "scope_note": (
                f"{scope_prefix}; 80-digit outward-rounded mpmath.iv uniform expected quantum gate upper bound over all admissible inputs "
                f"(guaranteeing recovery on event G with Pr[G] >= {cov_str}) plus outward-summed classical bit-operation upper bound "
                "(Module 04 recurrence + d_w B_DSA conversion + Bareiss unimodular extraction at H_out = 2^h). "
                "Applies to the Dilithium security-reduction uncompressed-t input model, not deployed FIPS 204 Power2Round-compressed pk = (rho, t_1)."
            ),
        }

    complete_proved: List[Dict[str, Any]] = []
    withheld_pending_transfer: List[Dict[str, Any]] = []
    if bridge_sync_reason is not None:
        sync_ob = [f"Consumer bridge failed cross-field integrity verification against Theorems M06.3/M06.4: {bridge_sync_reason}"]
        for alg_id, r_key, lbl_s, is_cm in [
            ("cm_bishape_multiscale_part3_proved", "cm_multiscale", "Multi-scale conjugate-invariant CM bi-shape", True),
            ("cm_bishape_part3_proved", "cm_singlescale", "Single-scale conjugate-invariant CM bi-shape", True),
            ("real_on_multiscale_subroutine_part3_proved", "real_multiscale", f"Multi-scale real-subfield O_128 (delta={delta_avg})", False),
            ("real_on_subroutine_part3_proved", "real_singlescale", f"Single-scale real-subfield O_128 (delta={delta_avg})", False),
        ]:
            exp_g, _, _ = expected_route_sources[r_key]
            obs = list(sync_ob)
            if is_cm and not cm_proved_id:
                obs.append("Off-diagonal conjugate-invariant CM Hermitian lift proof from Module 03 on free power-of-two cyclotomic R-modules with rational place-independent determinant.")
            withheld_pending_transfer.append({
                "algorithm_id": alg_id,
                "description": f"{lbl_s} (k={k_avg_int}) on {name} with uncompressed t supplied",
                "value": _check_pos_float(exp_g, f"{r_key}.gates", 1e8),
                "unit": "log2_elementary_quantum_gates",
                "direction": "<=",
                "evidence_tag": "[Conditional Subroutine]",
                "source_module": SOURCE_MODULE,
                "inner_subroutine_cost": "Included in value: 7-step Section 23 RankTwo_128 dyadic subfield tower + Part 5 collimation",
                "scaling_in_n": "quasi_polynomial",
                "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
                "scope_note": f"Withheld from complete_proved because consumer-bridge cross-field validation failed ({bridge_sync_reason}).",
                "transfer_obligations": obs,
            })
    else:
        real_proved_rows: List[Dict[str, Any]] = [
            _mk_avg_proved_row(
                "real_on_multiscale_subroutine_part3_proved",
                "real_multiscale",
                f"Multi-scale real-subfield O_128 (delta={delta_avg}) average-case key recovery",
                f"Unconditional Real-Subfield O_128 (delta={delta_avg}, 2-mantissa dyadic Richardson sketch weights, zero CM lift)",
            ),
            _mk_avg_proved_row(
                "real_on_subroutine_part3_proved",
                "real_singlescale",
                f"Single-scale real-subfield O_128 (delta={delta_avg}) average-case key recovery",
                f"Unconditional Real-Subfield O_128 (delta={delta_avg}, uniform Stage-1 sketch weights, zero CM lift)",
            ),
        ]
        if cm_proved_id:
            complete_proved.extend([
                _mk_avg_proved_row(
                    "cm_bishape_multiscale_part3_proved",
                    "cm_multiscale",
                    f"Multi-scale conjugate-invariant CM bi-shape (k={k_avg_int}) average-case key recovery",
                    f"Uses Module 03's division-free off-diagonal CM Hermitian lift on strictly free rational-determinant R-modules (k={k_avg_int}, Richardson weights 1749/512, 1236/512)",
                ),
                _mk_avg_proved_row(
                    "cm_bishape_part3_proved",
                    "cm_singlescale",
                    f"Single-scale conjugate-invariant CM bi-shape (k={k_avg_int}) average-case key recovery",
                    f"Uses Module 03's division-free off-diagonal CM Hermitian lift on strictly free rational-determinant R-modules (k={k_avg_int}, uniform Stage-1 sketch weights)",
                ),
            ])
            complete_proved.extend(real_proved_rows)
        else:
            complete_proved.extend(real_proved_rows)
            unverified_ob = [
                "Off-diagonal conjugate-invariant CM Hermitian lift proof from Module 03 on free power-of-two cyclotomic R-modules with rational place-independent determinant."
            ]
            for alg_id, r_key, lbl_s in [
                ("cm_bishape_multiscale_part3_proved", "cm_multiscale", "Multi-scale conjugate-invariant CM bi-shape"),
                ("cm_bishape_part3_proved", "cm_singlescale", "Single-scale conjugate-invariant CM bi-shape"),
            ]:
                rt = rt_map[r_key]
                withheld_pending_transfer.append({
                    "algorithm_id": alg_id,
                    "description": f"{lbl_s} (k={k_avg_int}) average-case key recovery on {name} with uncompressed t supplied ({avg_model_clause})",
                    "value": _check_pos_float(rt["quantum_expected_gates_log2_ub"], f"{r_key}.gates", 1e8),
                    "unit": "log2_elementary_quantum_gates",
                    "direction": "<=",
                    "evidence_tag": "[Conditional: Module 03 closure not established for this row]",
                    "source_module": SOURCE_MODULE,
                    "inner_subroutine_cost": "Included in value: 7-step Section 23 RankTwo_128 dyadic subfield tower + Part 5 collimation",
                    "scaling_in_n": "quasi_polynomial",
                    "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
                    "scope_note": f"Withheld from complete_proved because Module 03 off-diagonal CM lift closure is false or absent (k={k_avg_int}).",
                    "transfer_obligations": unverified_ob,
                })

    cm_id_ev_heur = "[Heuristic]" if cm_proved_id else "[Heuristic + Conditional CM lift]"
    cm_id_scope = _CM_PROVED_SCOPE_NOTE if cm_proved_id else _CM_UNVERIFIED_SCOPE_NOTE
    cm_id_assump_tail = (
        " Uses Module 03's division-free off-diagonal CM Hermitian lift on free rational-determinant R-modules."
        if cm_proved_id
        else " Conditional on Module 03's off-diagonal CM Hermitian lift."
    )

    real_on_h4 = _real_subfield_4assumption_e2e_gates(int(k_id))
    complete_heuristic: List[Dict[str, Any]] = [
        {
            "algorithm_id": "real_on_without_bkz_4assumption_heuristic",
            "description": f"Without-BKZ totally real subfield O_128 Part 3 under 4-assumption typical-case concentration on {name} with uncompressed t supplied (delta={2 * int(k_id)}, totally real subfield)",
            "value": real_on_h4,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "conditional_cm_lift": False,
            "assumptions": "Typical-case 4-assumption Part 3/Part 5 concentration over totally real O_128 (central-limit variance, collimation survival, no worst-case dyadic padding) without classical BKZ and without any CM Hermitian lift.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "Included in value: recursive Section 23 RankTwo_128 dyadic subfield tower + Part 5 collimation (Without BKZ, O_128 real subfield)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
        {
            "algorithm_id": "cm_bishape_4assumption_heuristic",
            "description": f"Without-BKZ CM bi-shape Part 3 under 4-assumption typical-case concentration on {name} with uncompressed t supplied (ell=2, k={k_id})",
            "value": _check_pos_float(cm_id["heuristic_4assumption_full_e2e_log2_G"], "heur_4a", 1e8),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_id_ev_heur,
            "conditional_cm_lift": not cm_proved_id,
            "scope_note": cm_id_scope,
            "assumptions": "Typical-case 4-assumption Part 3/Part 5 concentration (central-limit variance, collimation survival, no worst-case dyadic padding) without classical BKZ." + cm_id_assump_tail,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "none beyond the quantum core (Without BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
        {
            "algorithm_id": "rankl_quantum_approx_sec22_heuristic",
            "description": f"Without-BKZ rank-ell={rk_wb['quantum_approx_best_ell']} Section 22 descent with pure-quantum recursive Approx on {name} with uncompressed t supplied (k={k_id})",
            "value": _check_pos_float(rk_wb["quantum_approx_e2e_log2_G"], "heur_qa", 1e8),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_id_ev_heur,
            "conditional_cm_lift": not cm_proved_id,
            "scope_note": cm_id_scope,
            "assumptions": f"Higher-rank Lemma 22.9 concentration at ell={rk_wb['quantum_approx_best_ell']}; Wishart [DS01] extreme-eigenvalue bound; pure-quantum recursive Approx without classical BKZ." + cm_id_assump_tail,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "pure-quantum recursive Approx on rank-ell O_128-modules (Without BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
    ]
    for pt in curve_pts:
        complete_heuristic.append(
            _format_rankl_curve_row(
                pt,
                cm_proved=cm_proved_id,
                context_desc=f"{name} with uncompressed t supplied (k={k_id})",
            )
        )

    bkz_baselines: List[Dict[str, Any]] = [
        {
            "algorithm_id": "bkz_core_svp_classical_bdgl16",
            "description": f"Classical primal uSVP BKZ-{bkz['beta']} core-SVP proxy (0.292*beta, [BDGL16]) on {name} with uncompressed t supplied",
            "value": _check_pos_float(bkz["classical_bdgl16_0292"], "bkz_cls", 80.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "Geometric Series Assumption (GSA), Gaussian Heuristic (GH) uSVP embedding win condition, and asymptotic 0.292*beta [BDGL16] core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta lattice sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
        {
            "algorithm_id": "bkz_core_svp_quantum_cl21",
            "description": f"Quantum primal uSVP BKZ-{bkz['beta']} core-SVP proxy (0.257*beta, [CL21]) on {name} with uncompressed t supplied",
            "value": _check_pos_float(bkz["quantum_cl21_0257"], "bkz_q_cl21", 80.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "GSA, GH uSVP embedding win condition, and asymptotic 0.257*beta [CL21] quantum walk sieve core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta quantum sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
        {
            "algorithm_id": "bkz_core_svp_quantum_laa15",
            "description": f"Quantum primal uSVP BKZ-{bkz['beta']} core-SVP proxy (0.265*beta, [Laa15]; standards convention) on {name} with uncompressed t supplied",
            "value": _check_pos_float(bkz["quantum_0265"], "bkz_q_laa15", 80.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "GSA, GH uSVP embedding win condition, and asymptotic 0.265*beta [Laa15] NIST standards quantum core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta quantum sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
    ]

    cm_reason_clause = (
        "using Module 03's division-free off-diagonal CM Hermitian lift on free rational-determinant R-modules"
        if cm_proved_id
        else "with Real-Subfield O_128 routes unconditional and CM routes conditional on Module 03's off-diagonal CM lift"
    )
    best_proved_g = float(expected_route_sources["cm_multiscale" if cm_proved_id else "real_multiscale"][0])
    return {
        "schema_version": "1.0",
        "preset_id": preset_id,
        "problem_family": "module_lwe",
        "label": f"{name} key recovery (uncompressed t supplied: t = A s_1 + s_2 mod q)",
        "input_model": f"{name} Module-LWE instance over R_q = Z_q[x]/(x^256 + 1) (q = 8,380,417) with uncompressed t supplied (t = A s_1 + s_2 mod q; standing Dilithium security-reduction input under the README.md pseudorandom-as-random convention; deployed FIPS 204 compressed pk = (rho, t_1) is reported separately under mldsa{lvl_code}_fips204_rounded_t1 / ml-dsa-{lvl_code}-rounded-t1)",
        "parameters": {
            "cyclotomic_degree_n": 256,
            "real_subfield_degree_N": 128,
            "modulus_q": 8380417,
            "secret_columns_d": d_cols,
            "public_rows_k": k_pub,
            "secret_eta": eta_u,
            "average_case_subsample_rows": m_sub_avg,
            "average_case_kannan_rank_k": k_avg_int,
            "certified_key_coverage_probability_lb": cov_lb,
            "common_cleared_input_height_bits": b_req_bits,
            "optimal_wc_subsample_rows": m_sub_wc,
            "optimal_wc_kannan_rank_k": int(k_wc),
            "evaluated_bkz_betas_available": sorted({int(p["beta"]) for p in rk_id_full["bkz_beta_curve"]}),
        },
        "applicability_status": "applicable",
        "applicability_scope": f"End-to-end average-case random-key Module-LWE recovery (Pr[G] >= {cov_str}) at J = 1 (m_sub={m_sub_avg}, k={k_avg_int}) with full 7-step RankTwo_128 recursion and deterministic Bareiss secret extraction",
        "applicability_reason": (
            f"Theorem M06.3 certifies J = 1 and planted gap >= {cert_j1['min_Delta_Q_lb_6dec']} > 3/2048 across Pr[G] >= {cov_str} of random keys "
            f"on the strictly free unweighted subsampled graph basis (Steinitz class 0, factor det q^{m_sub_avg}*w, common-cleared height b_req={b_req_bits} bits, "
            f"zero invertible-minor side condition), composed with Theorem M06.4 ({cm_reason_clause}), full 7-step RankTwo_128 resource composition, "
            "and deterministic polynomial-time Bareiss unimodular extraction of (s_1, s_2) with bounded fail-safe Bareiss termination."
        ),
        "dominant_subroutine": "Part 5 Kuperberg collimation sampler at peak Schur-module rank M_all",
        "estimates": {
            "complete_proved": complete_proved,
            "withheld_pending_transfer": withheld_pending_transfer,
            "complete_heuristic": complete_heuristic,
            "bkz_baselines": bkz_baselines,
        },
        "comparison_summary": (
            f"On uncompressed-t {name} (Dilithium security-reduction Module-LWE input), primal uSVP BKZ-{bkz['beta']} requires "
            f"2^{bkz['quantum_cl21_0257']} quantum gates ([CL21]) and 2^{bkz['classical_bdgl16_0292']} classical ops ([BDGL16]), "
            f"whereas the fastest [Proved] average-case quasi-polynomial bound (Pr[G] >= {cov_str}) is <= 2^{best_proved_g:.4e} expected quantum gates."
        ),
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": [
            "Every headline ML-DSA row explicitly states 'uncompressed t supplied' so the Dilithium security-reduction Module-LWE input is never conflated with deployed FIPS 204 Power2Round-compressed public keys pk = (rho, t_1).",
            "Without-BKZ rows are separated from the deterministic [CN11] BKZ-beta hybrid tradeoff curve (pass custom 'beta' in [50, 1024] or 'show_beta_sweep': true to inspect any block size; inner classical ops per visit and total classical ops are reported in classical units and never max-merged with quantum gates).",
        ],
    }


def _build_msis_preset(preset_id: str, lvl_code: str, data: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    _validate_fixed_mldsa_overrides(spec, lvl_code, "msis")
    name, d_cols, k_pub, eta_u, m_sub_wc, k_wc, _, k_sis = _LEVEL_INFO[lvl_code]
    cm_proved_sis = _is_m03_cm_closure_proved(data, str(k_sis))
    cm_proved_wc = _is_m03_cm_closure_proved(data, str(k_wc))

    msis_lvl = data["section_3_section13_msis_forgery"]["levels"][name]
    comp = msis_lvl["complete_part3_compilation_at_k_SIS"]
    dkl_mh = msis_lvl["dkl18_bkz_baselines"]["direct_forgery_makehint_batch"]
    dkl_suf = msis_lvl["dkl18_bkz_baselines"]["strong_suf_zetaprime"]
    rk_sis_full = data["section_1_uncompressed_mlwe"]["sec22_rankl_descent_k_7_9_11_12_16"][str(k_sis)]

    default_betas = {"44": (100, 500, 768), "65": (100, 696, 768), "87": (100, 400, 768)}[lvl_code]
    curve_pts = _select_rankl_curve_points(str(k_sis), rk_sis_full, spec, default_betas)

    m04_sis_domain_ok = int(k_sis) <= 12
    msis_real_obligations: List[str] = []
    if not m04_sis_domain_ok:
        msis_real_obligations.append(
            f"Extending Module 04's proved 2 <= k <= 12 (4 <= delta <= 24) classical caller, modular-lift, and <= 24*N-variable return-height envelopes to k_SIS = {k_sis} (delta = {2 * int(k_sis)})."
        )
    msis_real_obligations.extend([
        "Theorem D(a) consumer wrapper composition and input basis bit-length beta / Appendix D Lemma D.3 polynomial bit-length factor (Theorem M06.5 already certifies h_Steinitz = 0, rational place-independent det_R, J = 1, and analytical l_inf norm coverage of zeta and zeta').",
        "Full outer Remark 23.9 recursive call coverage across terminating executions.",
        "Homogeneous Module-SIS kernel A z_1 + z_2 = 0 mod q vs. inhomogeneous hash-coupled Fiat-Shamir SelfTargetMSIS transfer.",
    ])
    msis_cm_obligations: List[str] = []
    if not cm_proved_sis:
        msis_cm_obligations.append(
            "Off-diagonal conjugate-invariant CM Hermitian lift proof from Module 03 on free power-of-two cyclotomic R-modules with rational place-independent determinant."
        )
    msis_cm_obligations.extend(msis_real_obligations)

    t0_msis_obligations: List[str] = []
    if not cm_proved_wc:
        t0_msis_obligations.append(
            "Off-diagonal conjugate-invariant CM Hermitian lift proof from Module 03 on free power-of-two cyclotomic R-modules with rational place-independent determinant."
        )
    t0_msis_obligations.extend([
        f"Theorem C consumer wrapper composition on the true Power2Round t_0 branch (Proposition M06.2 certifies J_wc = 1 and slope gap > 1/256 on keys carrying an invertible {m_sub_wc} x {m_sub_wc} minor over R_q).",
        "Concrete consumer input basis bit-length beta and Appendix D Lemma D.3 polynomial bit-length factor.",
        f"Full outer Remark 23.9 recursive call coverage across the 2^(13*n*{m_sub_wc}) t_0 branches, distributional Theorem C (s_1, s_2) candidate extraction, and classical verification against pk = (rho, t_1).",
    ])

    cm_sis_ev_tag = "[Conditional Subroutine]" if cm_proved_sis else "[Conditional: Module 03 closure not established for this row]"
    cm_wc_ev_tag = "[Conditional Subroutine]" if cm_proved_wc else "[Conditional: Module 03 closure not established for this row]"
    real_sis_desc_prefix = "unconditional real-subfield" if m04_sis_domain_ok else "real-subfield"
    real_sis_scope_note = (
        f"Unconditional Real-Subfield O_128 (delta={2 * int(k_sis)}, totally real subfield) homogeneous kernel bound at k_SIS={k_sis} (h_Steinitz=0); withheld from complete_proved pending homogeneous-to-inhomogeneous consumer transfer obligations."
        if m04_sis_domain_ok
        else f"Real-Subfield O_128 (delta={2 * int(k_sis)}, totally real subfield) homogeneous kernel scalar-recurrence reference at k_SIS={k_sis} (h_Steinitz=0); withheld from complete_proved pending Module 04's k <= 12 -> k = {k_sis} caller/return envelope extension and homogeneous-to-inhomogeneous consumer transfer obligations."
    )
    cm_sis_domain_clause = (
        ""
        if m04_sis_domain_ok
        else f"Module 04's k <= 12 -> k = {k_sis} caller/return envelope extension and "
    )

    withheld_msis: List[Dict[str, Any]] = [
        {
            "algorithm_id": f"real_subfield_homogeneous_msis_delta{2 * int(k_sis)}_proved",
            "description": (
                f"Theorem D(a) + {real_sis_desc_prefix} O_128 (delta={2 * int(k_sis)}) Part 3 + Part 5 subroutine bound on homogeneous {name} Module-SIS kernel "
                f"A z_1 + z_2 = 0 mod q at norms zeta, zeta' (uniform Stage-1 cutoff D_g == D, full 7-step RankTwo_128 dyadic tower, totally real subfield; k_SIS={k_sis}, h_Steinitz=0; "
                "does NOT alone solve inhomogeneous hash-coupled SelfTargetMSIS)"
            ),
            "value": _check_pos_float(comp["proved_homogeneous_msis_real_subfield_log2_G_ub"], "msis_homog_rs", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Conditional Subroutine]",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "Included in value: full 7-step pure-quantum Section 23 RankTwo_128 dyadic subfield tower down to Z",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "scope_note": real_sis_scope_note,
            "transfer_obligations": msis_real_obligations,
        },
        {
            "algorithm_id": "cm_bishape_multiscale_homogeneous_msis_proved",
            "description": (
                f"Theorem D(a) + multi-scale CM bi-shape Part 3 subroutine bound on homogeneous {name} Module-SIS kernel "
                f"A z_1 + z_2 = 0 mod q at norms zeta, zeta' (and balanced homogeneous (B_z, gamma_2) box on ML-DSA-87; k_SIS={k_sis}, h_Steinitz=0; "
                "does NOT alone solve inhomogeneous hash-coupled SelfTargetMSIS)"
            ),
            "value": _check_pos_float(comp["proved_homogeneous_msis_multiscale_cm_bishape_log2_G_ub"], "msis_homog_ms", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": cm_sis_ev_tag,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "Included in value: 7-step Section 23 RankTwo_128 dyadic tower",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "scope_note": (
                f"Homogeneous kernel bound at k_SIS={k_sis} (h_Steinitz=0) using Module 03's division-free off-diagonal CM Hermitian lift; withheld from complete_proved pending {cm_sis_domain_clause}homogeneous-to-inhomogeneous consumer transfer obligations."
                if cm_proved_sis
                else f"Homogeneous kernel bound at k_SIS={k_sis} (h_Steinitz=0); withheld from complete_proved pending {cm_sis_domain_clause}Module 03's off-diagonal CM lift proof and Part 2 -> Part 3 transfer obligations."
            ),
            "transfer_obligations": msis_cm_obligations,
        },
        {
            "algorithm_id": "fips204_rounded_t0_enum_cm_bishape_proved",
            "description": (
                f"Deployed {name} signing-key recovery on compressed pk = (rho, t_1) via exact t_0-enumeration + multi-scale CM bi-shape Part 3 "
                f"(enumerates all 2^(13*n*{m_sub_wc}) low-bit completions so the true completion enters Theorem C; distributional over Theorem C Module-LWE secret/error draw "
                f"on keys with an invertible {m_sub_wc} x {m_sub_wc} minor over R_q, returning a Theorem C list/sublattice candidate in terminating executions per Remark 23.9 "
                "with polynomial classical check against pk = (rho, t_1))"
            ),
            "value": _check_pos_float(comp["universal_signing_via_t0_enum_mlwe_proved_log2_G_ub"], "msis_t0_univ", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": cm_wc_ev_tag,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"classical outer enumeration over 2^(13*n*{m_sub_wc}) Power2Round low-bit branches",
            "scaling_in_n": "exponential",
            "scaling_parameter": "power2round_t0_enumeration_bits_13_n_msub",
            "scope_note": (
                "Subroutine gate upper bound across all t_0 branches using Module 03's off-diagonal CM Hermitian lift; withheld from complete_proved pending Theorem C consumer wrapper transfer obligations."
                if cm_proved_wc
                else "Withheld from complete_proved pending Module 03's off-diagonal CM lift proof and Part 2 -> Part 3 Theorem C transfer obligations."
            ),
            "transfer_obligations": t0_msis_obligations,
        },
    ]

    fiat_shamir_assump = (
        "Inhomogeneous Section 13 coset discrete-Gaussian l_inf box acceptance (lambda=1.05, J=1) "
        "plus heuristic Fiat-Shamir challenge decoupling c = H(tr || M' || w_1)."
    )
    cm_sis_ev_heur = "[Heuristic]" if cm_proved_sis else "[Heuristic + Conditional CM lift]"
    cm_sis_scope = _CM_PROVED_SCOPE_NOTE if cm_proved_sis else _CM_UNVERIFIED_SCOPE_NOTE
    cm_sis_assump_tail = (
        " Uses Module 03's division-free off-diagonal CM Hermitian lift on free rational-determinant R-modules."
        if cm_proved_sis
        else " Conditional on Module 03's off-diagonal CM Hermitian lift."
    )

    real_msis_h4 = _real_subfield_4assumption_e2e_gates(int(k_sis)) + 1.0
    complete_heuristic: List[Dict[str, Any]] = [
        {
            "algorithm_id": "real_on_without_bkz_4assumption_heuristic",
            "description": f"Without-BKZ Section 13 coherent dual-BDD direct {name} signature forgery over totally real O_128 under 4-assumption concentration + Gaussian box acceptance (delta={2 * int(k_sis)}, totally real subfield)",
            "value": real_msis_h4,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "conditional_cm_lift": False,
            "assumptions": "4-assumption Part 3/Part 5 concentration over totally real O_128 without classical BKZ and without any CM Hermitian lift; " + fiat_shamir_assump,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "Included in value: recursive Section 23 RankTwo_128 dyadic subfield tower + Part 5 collimation (Without BKZ, O_128 real subfield)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
        {
            "algorithm_id": "cm_bishape_4assumption_heuristic",
            "description": f"Without-BKZ Section 13 coherent dual-BDD direct {name} signature forgery under 4-assumption CM bi-shape concentration + Gaussian box acceptance (lambda=1.05, J=1, k_SIS={k_sis})",
            "value": _check_pos_float(comp["heuristic_direct_signature_4assumption_log2_G"], "msis_h4", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_sis_ev_heur,
            "conditional_cm_lift": not cm_proved_sis,
            "scope_note": cm_sis_scope,
            "assumptions": "4-assumption bi-shape Part 3/Part 5 concentration without classical BKZ; " + fiat_shamir_assump + cm_sis_assump_tail,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "none beyond the quantum core (Without BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
        {
            "algorithm_id": "rankl_quantum_approx_sec22_heuristic",
            "description": f"Without-BKZ Section 13 coherent dual-BDD direct {name} signature forgery with rank-ell pure-quantum recursive Approx (k_SIS={k_sis})",
            "value": _check_pos_float(comp["heuristic_direct_signature_rankl_quantum_approx_log2_G"], "msis_qa", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_sis_ev_heur,
            "conditional_cm_lift": not cm_proved_sis,
            "scope_note": cm_sis_scope,
            "assumptions": "Higher-rank Lemma 22.9 concentration + Wishart [DS01] + pure-quantum recursive Approx without classical BKZ; " + fiat_shamir_assump + cm_sis_assump_tail,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "pure-quantum recursive Approx on rank-ell O_128-modules (Without BKZ)",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
        },
    ]
    for pt in curve_pts:
        complete_heuristic.append(
            _format_rankl_curve_row(
                pt,
                cm_proved=cm_proved_sis,
                context_desc=f"Section 13 direct {name} signature forgery (k_SIS={k_sis})",
                additive_log2_offset=1.0,
                extra_assumption=fiat_shamir_assump,
            )
        )

    bkz_baselines: List[Dict[str, Any]] = [
        {
            "algorithm_id": "bkz_core_svp_classical_bdgl16",
            "description": f"Classical [DKL+18] direct inhomogeneous forgery BKZ-{dkl_mh['beta_cls']} (0.292*beta, [BDGL16]) with MakeHint batching on {name} (strong sUF-CMA reduction: BKZ-{dkl_suf['beta_cls']}, {dkl_suf['classical_bdgl16_0292']} bits)",
            "value": _check_pos_float(dkl_mh["classical_bdgl16_0292"], "dkl_cls", 80.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "[DKL+18] l_inf GSA + Gaussian box tail with MakeHint sieve batching and 0.292*beta [BDGL16] core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta lattice sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
        {
            "algorithm_id": "bkz_core_svp_quantum_cl21",
            "description": f"Quantum [DKL+18] direct inhomogeneous forgery BKZ-{dkl_mh['beta_q_cl21']} (0.257*beta, [CL21]) with MakeHint batching on {name} (strong sUF-CMA reduction: BKZ-{dkl_suf['beta_q_cl21']}, {dkl_suf['quantum_cl21_0257']} bits)",
            "value": _check_pos_float(dkl_mh["quantum_cl21_0257"], "dkl_q_cl21", 80.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "[DKL+18] l_inf GSA + Gaussian box tail with MakeHint sieve batching and 0.257*beta [CL21] quantum core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta quantum sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
        {
            "algorithm_id": "bkz_core_svp_quantum_laa15",
            "description": f"Quantum [DKL+18] direct inhomogeneous forgery BKZ-{dkl_mh['beta_q_0265']} (0.265*beta, [Laa15]; standards convention) with MakeHint batching on {name} (strong sUF-CMA reduction: BKZ-{dkl_suf['beta_q_0265']}, {dkl_suf['quantum_0265']} bits)",
            "value": _check_pos_float(dkl_mh["quantum_0265"], "dkl_q_laa15", 80.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "[DKL+18] l_inf GSA + Gaussian box tail with MakeHint sieve batching and 0.265*beta [Laa15] quantum core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta quantum sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
    ]

    return {
        "schema_version": "1.0",
        "preset_id": preset_id,
        "problem_family": "module_sis",
        "label": f"{name} Section 13 Module-SIS analysis & signature forgery on standard public key pk = (rho, t_1)",
        "input_model": f"Standard FIPS 204 {name} public key pk = (rho, t_1): homogeneous Module-SIS kernel A z_1 + z_2 = 0 mod q (Theorem D(a)) vs. inhomogeneous hash-coupled signature equation A z_1 - r_0 = c t_1 2^13 - 2*gamma_2*w_1 (mod q)",
        "parameters": {
            "cyclotomic_degree_n": 256,
            "modulus_q": 8380417,
            "secret_columns_d": d_cols,
            "public_rows_k": k_pub,
            "dual_bdd_module_rank_k_SIS": k_sis,
            "verifier_z_linf_bound": int(msis_lvl["B_z_verify"]),
            "verifier_r0_h0_halfwidth": int(msis_lvl["r0_verifier_h0_halfwidth"]),
            "uf_cma_zeta": int(msis_lvl["zeta_uf_cma_spec"]),
            "suf_cma_zetaprime": int(msis_lvl["zeta_suf_cma_spec"]),
            "evaluated_bkz_betas_available": sorted({int(p["beta"]) for p in rk_sis_full["bkz_beta_curve"]}),
        },
        "applicability_status": "applicable",
        "applicability_scope": (
            "Homogeneous Module-SIS norm bounds via Theorem D(a) ([Proved]) and heuristic Section 13 coherent dual-BDD coset sampling on X_w^vee at Steinitz class h = 0"
            if m04_sis_domain_ok
            else f"Homogeneous Module-SIS norm bounds via Theorem D(a) (Part 3 subroutine at k_SIS = {k_sis} conditional on extending Module 04's k <= 12 caller/return envelopes) and heuristic Section 13 coherent dual-BDD coset sampling on X_w^vee at Steinitz class h = 0"
        ),
        "applicability_reason": "Theorem M06.5(a) proves that the explicit identity block I_{k_pub} on z_2 = -r_0 makes both X_w and X_w^vee strictly free R-modules (h_Steinitz = 0) with rational place-independent det_R; direct Fiat-Shamir signature forgery remains [Heuristic] because Theorem D(a) bounds homogeneous kernel norms rather than hash-coupled inhomogeneous SelfTargetMSIS.",
        "dominant_subroutine": f"Coherent Part-3 / Part-5 collimation on free dual R-module X_w^vee of rank k_SIS = {k_sis}",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": withheld_msis,
            "complete_heuristic": complete_heuristic,
            "bkz_baselines": bkz_baselines,
        },
        "comparison_summary": (
            f"On {name} Module-SIS forgery, [DKL+18] MakeHint BKZ-{dkl_mh['beta_q_cl21']} requires 2^{dkl_mh['quantum_cl21_0257']} quantum gates ([CL21]); "
            "homogeneous Module-SIS kernel bounds remain in withheld_pending_transfer ([Conditional Subroutine]) because inhomogeneous hash-coupled "
            "Fiat-Shamir SelfTargetMSIS / MakeHint signature transfer is not proved"
            + ("." if m04_sis_domain_ok else f" (and k_SIS = {k_sis} exceeds Module 04's proved k <= 12 caller/return envelope domain).")
        ),
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": [
            f"Theorem D(a) proves homogeneous Module-SIS kernel norm bounds (covering zeta, zeta', and the balanced (B_z, gamma_2) box on ML-DSA-87), whereas direct accepted Fiat-Shamir signature forgery requires inhomogeneous hash-coupled SelfTargetMSIS (direct_accepted_signature_proved_via_sec13_alone = {comp['direct_accepted_signature_proved_via_sec13_alone']}).",
            (
                "Candidate directions for improving Part 3 and lowering concrete costs are outlined in frontier/POTENTIAL_IMPROVEMENTS.md."
                if m04_sis_domain_ok
                else f"At k_SIS = {k_sis} (delta = {2 * int(k_sis)}), both homogeneous kernel subroutine references also require extending Module 04's proved k <= 12 (delta <= 24) classical caller and return-height envelopes to k = {k_sis}; candidate directions for improving Part 3 are outlined in frontier/POTENTIAL_IMPROVEMENTS.md."
            ),
        ],
    }


def _build_rounded_preset(preset_id: str, lvl_code: str, data: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    _validate_fixed_mldsa_overrides(spec, lvl_code, "rounded")
    name, d_cols, k_pub, eta_u, m_sub_wc, k_wc, k_id, _ = _LEVEL_INFO[lvl_code]
    cm_proved_wc = _is_m03_cm_closure_proved(data, str(k_wc))
    cm_proved_id = _is_m03_cm_closure_proved(data, str(k_id))

    rnd = data["section_4_deployed_rounded_fips204"]["complete_rounded_costs_by_level"][name]
    dir_h = rnd["direct_halving_J_ge_2_unit_ideal"]
    t0_en = rnd["exact_t0_enumeration_plus_cm_bishape"]
    bkz_r = rnd["rounded_lwr_bg14_bkz"]
    rk_id_full = data["section_1_uncompressed_mlwe"]["sec22_rankl_descent_k_7_9_11_12_16"][k_id]
    m_id = 3 if lvl_code == "87" else m_sub_wc
    t0_bits_id = 13 * 256 * m_id

    curve_pts = _select_rankl_curve_points(k_id, rk_id_full, spec, (100, 400, 768))

    rnd_cm_obligations: List[str] = []
    if not cm_proved_wc:
        rnd_cm_obligations.append(
            "Off-diagonal conjugate-invariant CM Hermitian lift proof from Module 03 on free power-of-two cyclotomic R-modules with rational place-independent determinant."
        )
    rnd_cm_obligations.extend([
        f"Theorem C consumer wrapper composition on the true Power2Round t_0 branch (Proposition M06.2 certifies J_wc = 1 and slope gap > 1/256 on keys carrying an invertible {m_sub_wc} x {m_sub_wc} minor over R_q).",
        "Concrete consumer input basis bit-length beta and Appendix D Lemma D.3 polynomial bit-length factor.",
        f"Full outer Remark 23.9 recursive call coverage across the {t0_en['classical_t0_guess_bits_wc']}-bit t_0 branch loop, distributional Theorem C (s_1, s_2) candidate extraction, and classical verification against pk = (rho, t_1).",
    ])
    rnd_halving_obligations = [
        f"Extending Module 04's proved 2 <= k <= 12 (4 <= delta <= 24) classical caller, modular-lift, and <= 24*N-variable return-height envelopes to k* = {dir_h['k_star']} (delta = {2 * int(dir_h['k_star'])}).",
        "Single-seed FIPS 204 SHAKE-128 ExpandA public-matrix and SHAKE-256 secret-seed transfer from Theorem M06.7's idealized independent-input public-key certificate.",
        "Concrete consumer input basis bit-length beta and Appendix D Lemma D.3 polynomial bit-length factor.",
        "Full outer J >= 2 ring-halving call-multiplicity composition (Lemma 23.3 / Remark 23.9) and distributional Theorem C secret extraction.",
    ]

    withheld_rounded: List[Dict[str, Any]] = [
        {
            "algorithm_id": "fips204_rounded_t0_enum_cm_bishape_proved",
            "description": (
                f"Exact LWR-free / SHAKE-free t_0-enumeration ({t0_en['classical_t0_guess_bits_wc']} classical branch bits on m_sub={m_sub_wc} rows) + multi-scale CM bi-shape Part 3 "
                f"(k={k_wc}, J_wc=1) on compressed FIPS 204 {name} (true completion enters Theorem C; distributional over Module-LWE secret/error draw on keys with invertible m_sub minor, "
                "returning a Theorem C list/sublattice candidate in terminating executions per Remark 23.9)"
            ),
            "value": _check_pos_float(t0_en["proved_multiscale_total_log2_G_ub"], "rnd_t0_ms", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Conditional Subroutine]" if cm_proved_wc else "[Conditional: Module 03 closure not established for this row]",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"classical outer loop over 2^{t0_en['classical_t0_guess_bits_wc']} Power2Round low-bit branches (d=13, m_sub={m_sub_wc})",
            "scaling_in_n": "exponential",
            "scaling_parameter": "power2round_t0_enumeration_bits_13_n_msub",
            "scope_note": (
                f"Subroutine gate upper bound across all 2^{t0_en['classical_t0_guess_bits_wc']} t_0 branches using Module 03's division-free off-diagonal CM Hermitian lift; withheld from complete_proved pending Theorem C consumer wrapper transfer obligations."
                if cm_proved_wc
                else "Withheld from complete_proved pending Module 03's off-diagonal CM lift proof and Part 2 -> Part 3 Theorem C transfer obligations."
            ),
            "transfer_obligations": rnd_cm_obligations,
        },
        {
            "algorithm_id": "fips204_rounded_direct_halving_proved",
            "description": f"Direct zero-guessing Theorem C ring-halving subroutine bound (J={dir_h['J']}, k*={dir_h['k_star']}, Real-Subfield O_128 Part 3 + 7-step RankTwo_128 dyadic tower) on idealized independent-input compressed {name}",
            "value": _check_pos_float(dir_h["uniform_n256_closed_log2_G_ub"], "rnd_halving", 1e15),
            "unit": "log2_elementary_quantum_gates",
            "direction": "<=",
            "evidence_tag": "[Conditional Subroutine]",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "Included in value: full 7-step pure-quantum Section 23 RankTwo_128 dyadic subfield tower down to Z",
            "scaling_in_n": "quasi_polynomial",
            "scaling_parameter": "ambient_dimension_n_at_fixed_module_rank",
            "scope_note": (
                f"80-digit outward-rounded mpmath.iv Real-Subfield O_128 scalar-recurrence bound at k*={dir_h['k_star']} (delta={2 * int(dir_h['k_star'])}, including full 7-step RankTwo_128 tower, Proposition 38.1(a) (4*a_1)^n A_0 scaling, and Theorem 37.13 2-bit collimation) in the idealized independent-key model; "
                f"withheld from complete_proved pending Module 04's k <= 12 -> k* = {dir_h['k_star']} caller/return envelope extension, J >= 2 consumer transfer, and SHAKE-128/256 key-expansion model."
            ),
            "transfer_obligations": rnd_halving_obligations,
        },
    ]

    cm_id_ev_heur = "[Heuristic]" if cm_proved_id else "[Heuristic + Conditional CM lift]"
    cm_id_scope = _CM_PROVED_SCOPE_NOTE if cm_proved_id else _CM_UNVERIFIED_SCOPE_NOTE
    cm_id_assump_tail = (
        " Uses Module 03's division-free off-diagonal CM Hermitian lift on free rational-determinant R-modules."
        if cm_proved_id
        else " Conditional on Module 03's off-diagonal CM Hermitian lift."
    )

    real_rnd_h4 = _real_subfield_4assumption_e2e_gates(int(k_id)) + float(t0_bits_id)
    complete_heuristic: List[Dict[str, Any]] = [
        {
            "algorithm_id": "t0_enum_real_on_without_bkz_4assumption_heuristic",
            "description": f"Exact t_0-enumeration ({t0_bits_id} branch bits) + Without-BKZ totally real subfield O_128 4-assumption Part 3 heuristic on compressed FIPS 204 {name} (delta={2 * int(k_id)}, totally real subfield)",
            "value": real_rnd_h4,
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "conditional_cm_lift": False,
            "assumptions": "4-assumption Part 3/Part 5 typical-case concentration over totally real O_128 without classical BKZ and without any CM Hermitian lift, invoked inside exact outer t_0 branch enumeration.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"classical outer loop over 2^{t0_bits_id} Power2Round low-bit branches (recursive Section 23 RankTwo_128 dyadic tower included in quantum value; Without BKZ)",
            "scaling_in_n": "exponential",
            "scaling_parameter": "power2round_t0_enumeration_bits_13_n_msub",
        },
        {
            "algorithm_id": "t0_enum_cm_bishape_4assumption_heuristic",
            "description": f"Exact t_0-enumeration ({t0_bits_id} branch bits) + Without-BKZ 4-assumption CM bi-shape Part 3 heuristic on compressed FIPS 204 {name}",
            "value": _check_pos_float(t0_en["heuristic_4assumption_total_log2_G"], "rnd_h4", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_id_ev_heur,
            "conditional_cm_lift": not cm_proved_id,
            "scope_note": cm_id_scope,
            "assumptions": "4-assumption bi-shape Part 3/Part 5 typical-case concentration without classical BKZ, invoked inside exact outer t_0 branch enumeration." + cm_id_assump_tail,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"classical outer loop over 2^{t0_bits_id} Power2Round low-bit branches (Without BKZ)",
            "scaling_in_n": "exponential",
            "scaling_parameter": "power2round_t0_enumeration_bits_13_n_msub",
        },
        {
            "algorithm_id": "t0_enum_rankl_quantum_approx_sec22_heuristic",
            "description": f"Exact t_0-enumeration ({t0_bits_id} branch bits) + Without-BKZ rank-ell pure-quantum recursive Approx Section 22 heuristic on compressed FIPS 204 {name}",
            "value": _check_pos_float(t0_en["heuristic_rankl_quantum_approx_total_log2_G"], "rnd_qa", 1e9),
            "unit": "log2_elementary_quantum_gates",
            "direction": "estimate",
            "evidence_tag": cm_id_ev_heur,
            "conditional_cm_lift": not cm_proved_id,
            "scope_note": cm_id_scope,
            "assumptions": "Higher-rank Lemma 22.9 concentration + Wishart [DS01] + pure-quantum recursive Approx without classical BKZ, invoked inside exact outer t_0 branch enumeration." + cm_id_assump_tail,
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": f"classical outer loop over 2^{t0_bits_id} Power2Round branches + pure-quantum recursive Approx",
            "scaling_in_n": "exponential",
            "scaling_parameter": "power2round_t0_enumeration_bits_13_n_msub",
        },
    ]
    for pt in curve_pts:
        row_pt = _format_rankl_curve_row(
            pt,
            cm_proved=cm_proved_id,
            context_desc=f"compressed FIPS 204 {name} inside exact t_0-enumeration ({t0_bits_id} branch bits, k={k_id})",
            additive_log2_offset=float(t0_bits_id),
        )
        row_pt["algorithm_id"] = "t0_enum_" + row_pt["algorithm_id"]
        complete_heuristic.append(row_pt)

    bkz_baselines: List[Dict[str, Any]] = [
        {
            "algorithm_id": "bkz_core_svp_quantum_cl21",
            "description": f"Quantum [BG14] rounded-LWR primal uSVP BKZ-{bkz_r['beta']} core-SVP proxy (0.257*beta, [CL21]) on compressed FIPS 204 {name}",
            "value": _check_pos_float(bkz_r["quantum_cl21_0257"], "rnd_bkz_q_cl21", 150.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "Rounded-LWR [BG14] independent uniform rounding variance model, GSA, GH uSVP win condition, and 0.257*beta [CL21] quantum core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta quantum sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
        {
            "algorithm_id": "bkz_core_svp_classical_bdgl16",
            "description": f"Classical [BG14] rounded-LWR primal uSVP BKZ-{bkz_r['beta']} core-SVP proxy (0.292*beta, [BDGL16]) on compressed FIPS 204 {name}",
            "value": _check_pos_float(bkz_r["classical_bdgl16_0292"], "rnd_bkz_cls", 150.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "Rounded-LWR [BG14] independent uniform rounding variance model, GSA, GH uSVP win condition, and 0.292*beta [BDGL16] core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta lattice sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
        {
            "algorithm_id": "bkz_core_svp_quantum_laa15",
            "description": f"Quantum [BG14] rounded-LWR primal uSVP BKZ-{bkz_r['beta']} core-SVP proxy (0.265*beta, [Laa15]; standards convention) on compressed FIPS 204 {name}",
            "value": _check_pos_float(bkz_r["quantum_0265"], "rnd_bkz_q_laa15", 150.0),
            "unit": "bkz_core_svp_proxy_log2",
            "direction": "estimate",
            "evidence_tag": "[Heuristic]",
            "assumptions": "Rounded-LWR [BG14] independent uniform rounding variance model, GSA, GH uSVP win condition, and 0.265*beta [Laa15] quantum core-SVP exponent.",
            "source_module": SOURCE_MODULE,
            "inner_subroutine_cost": "exponential-in-beta quantum sieve SVP oracle",
            "scaling_in_n": "exponential",
            "scaling_parameter": "bkz_blocksize_beta",
        },
    ]

    return {
        "schema_version": "1.0",
        "preset_id": preset_id,
        "problem_family": "module_lwe",
        "label": f"{name} key recovery on deployed FIPS 204 compressed public key pk = (rho, rounded t_1) (Power2Round d = 13)",
        "input_model": f"Deployed standardized FIPS 204 {name} public key pk = (rho, t_1) with Power2Round d = 13 low bits t_0 omitted",
        "parameters": {
            "cyclotomic_degree_n": 256,
            "modulus_q": 8380417,
            "power2round_dropped_bits_d": 13,
            "secret_columns_d": d_cols,
            "public_rows_k": k_pub,
            "secret_eta": eta_u,
            "direct_halving_J": int(dir_h["J"]),
            "direct_halving_k_star": int(dir_h["k_star"]),
            "t0_enum_guessed_rows": m_sub_wc,
            "evaluated_bkz_betas_available": sorted({int(p["beta"]) for p in rk_id_full["bkz_beta_curve"]}),
        },
        "applicability_status": "applicable",
        "applicability_scope": "Full-key direct J >= 2 Theorem C ring-halving and exact LWR-free t_0-enumeration (2^(13*n*m_sub) branches) to J = 1 CM bi-shape Part 3",
        "applicability_reason": "Theorem M06.7 certifies full-key direct J = 25 / 60 / 39 admissibility in the idealized model via all-16,368-coset Lipschitz mpmath.iv CRT bounds, and LWR-free / SHAKE-free distributional Theorem C applicability via exact t_0-enumeration on m_sub in {2, 3, 4} rows (for keys with an invertible m_sub x m_sub minor over R_q, in terminating executions per Remark 23.9).",
        "dominant_subroutine": "Part 5 Kuperberg collimation sampler (with classical 2^(13*n*m_sub) t_0 branch enumeration in the hybrid route)",
        "estimates": {
            "complete_proved": [],
            "withheld_pending_transfer": withheld_rounded,
            "complete_heuristic": complete_heuristic,
            "bkz_baselines": bkz_baselines,
        },
        "comparison_summary": (
            f"On deployed FIPS 204 Power2Round-compressed {name} public keys pk = (rho, t_1) (d = 13 dropped low bits), "
            f"LWR BKZ-{bkz_r['beta']} requires 2^{bkz_r['quantum_cl21_0257']} quantum gates ([CL21]); "
            "unguessed J >= 2 ring-halving and 2^{13*n*m_sub} t_0-enumeration subroutine bounds remain in withheld_pending_transfer ([Conditional Subroutine]) "
            "pending outer non-gap branch / J >= 2 consumer transfer."
        ),
        "monotone_lower_bounds_pointer": "frontier/OBSTRUCTIONS.md",
        "open_problems_pointer": "frontier/POTENTIAL_IMPROVEMENTS.md",
        "notes": [
            "Proposition M06.6 proves that every proper row subsample 1 <= m_sub < k_pub on compressed pk = (rho, t_1) has Gamma_BG14 <= 0.836164 < 1 and is Theorem-C inapplicable without guessing.",
            "In 1,500 genuine FIPS 204 Algorithm 6 SHAKE-expanded keys (500 per level), 0/1,500 keys achieve positive unguessed J = 1 Kannan gap.",
        ],
    }


def evaluate_for_query_costs(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(spec, dict):
        return None
    raw_id = str(spec.get("preset_id") or spec.get("preset") or "").strip()
    preset = _PRESET_ALIASES.get(raw_id.lower(), raw_id.lower())
    saved_dps = (mpmath.mp.dps, mpmath.iv.dps)
    mpmath.mp.dps, mpmath.iv.dps = 80, 80
    try:
        if preset not in SUPPORTED_PRESETS:
            raw_params = spec.get("parameters")
            if raw_params is not None and not isinstance(raw_params, dict):
                return None
            params = raw_params if isinstance(raw_params, dict) else {}
            sch_val = params.get("scheme", "")
            enc_val = params.get("public_key_encoding", "")
            scheme = sch_val.strip().lower() if isinstance(sch_val, str) else ""
            enc = enc_val.strip().lower() if isinstance(enc_val, str) else ""
            if scheme in {"ml-dsa-44", "ml-dsa-65", "ml-dsa-87"} and enc == "rounded_t1":
                lvl_p = scheme[-2:]
                data = _load_cached_stdout()
                eff_id = raw_id if raw_id and raw_id.lower() != "custom" else f"{scheme}-rounded-t1"
                try:
                    return _build_rounded_preset(eff_id, lvl_p, data, spec)
                except (ValueError, TypeError) as exc:
                    return _unknown_m06_response(eff_id, "module_lwe", _LEVEL_INFO[lvl_p][0], str(exc), is_uncompressed=False)
            return None
        out_id = raw_id or preset
        data = _load_cached_stdout()
        if preset.endswith("_uncompressed_t"):
            lvl = preset[5:7]
            try:
                return _build_uncompressed_preset(out_id, lvl, data, spec)
            except (ValueError, TypeError) as exc:
                return _unknown_m06_response(out_id, "module_lwe", _LEVEL_INFO[lvl][0], str(exc), is_uncompressed=True)
        if preset.endswith("_msis_forgery"):
            lvl = preset[5:7]
            try:
                return _build_msis_preset(out_id, lvl, data, spec)
            except (ValueError, TypeError) as exc:
                return _unknown_m06_response(out_id, "module_sis", _LEVEL_INFO[lvl][0], str(exc), is_uncompressed=False)
        if preset.endswith("_fips204_rounded_t1"):
            lvl = preset[5:7]
            try:
                return _build_rounded_preset(out_id, lvl, data, spec)
            except (ValueError, TypeError) as exc:
                return _unknown_m06_response(out_id, "module_lwe", _LEVEL_INFO[lvl][0], str(exc), is_uncompressed=False)
        return None
    finally:
        mpmath.mp.dps, mpmath.iv.dps = saved_dps
