#!/usr/bin/env python3
"""
Clean-Room Zero-Table Part-5 & Part-4 Quantum Core Engine (`core_part5_iv.py`)
=====================================================================================

Self-contained first-principles evaluator for `evaluator/query_costs.py` and `Module 01`,
verified against Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and
module lattices", November 2026 (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`),
Sections 7, 28-31, 34, 36-38, and Appendices A-B:

  1. Tightened `[Proved]` 60-digit outward `mpmath.iv` certification of short-dual output norms
     `R_{1,2b}(m) = c_0(m) * m` (`and R_{1,b}(m) = sqrt(2) * R_{1,2b}(m)`) for all `m >= 1`:
       - Exact `Lemma 28.1` Step 1-3 isotropic polynomial shell counts `N_{b=k}(Lambda)` for
         `k = 1..8` at every integer rank `m >= 1` (`never linearly rescaling below m = 16`,
         respecting Minkowski's bound `R_{1,b}(m) >= 1` for all `m >= 1`);
       - Exact even-form scaling `rho_{alpha/s, 2b}(Lambda \\ {0}) = rho_{1/(s*sqrt(2)/alpha), b}(Lambda \\ {0})`
         in `Lemma A.6(b)` (`T_alpha u = alpha u` for `alpha in (1, sqrt(2)]`);
       - Direct `Proposition B.2` TV certification.
  2. `[Proved]` two-phase `Form-4b` + `[YLC14]` short-dual preprocessing `A_0`:
       - Full `(4 a_1)^n` `Proposition 38.1(a)` determinant scaling `0.5 * (log_2 det G + n log_2(4 a_1) + n)`
         in `[Proved]` mode (`keeping basis-update collapse strictly in conditioned_babai [Heuristic] mode`);
       - Strict separation of elementary quantum gates (`log2_G_total`) from classical preprocessing
         bit operations (`classical_ops_log2_ub`).
  3. `[Proved]` baseline `Section 34` schoolbook/Bareiss `Prep` (`Definition A.8` reversible `10 * b^2`
     schoolbook multiplication, enforced on all `mode == "proved"` paths), paired with `[Heuristic]`
     `Prep-RNS-MW01` (`on-demand 62-bit RNS primes <= 512` + dynamic-word `(2^(w-1), 2^(w+2))` above `512` +
     `[DKT87, MW01]` shrinking-modulus HNF + `[KO62, HvdH21]` multiplication in `conditioned_babai` mode),
     using `log2_R1_eff = max(log2_R_pos, log2_R1_sq)` in `Definition 34.4` / `Lemma 34.5` `log2_varpi_min`
     and `log2_s_star`, and exact `3 * b_T + b_Y` RNS prime allocation for `T_Y`.
  4. `[Proved]` classical polynomial-time `[LLL82]` (`delta = 3/4`) reduction + dyadic norm scaling `[1, 2)`
     on `Theorem 38.5` (`Ideal-SVP`), using exact `[LLL82]` primal Gram bound `2^{n-1} * 12 k n A_K rd_K^2`,
     exact dual-basis bound `n (3/sqrt(2))^{n-1}` (`for X_0 = (e_i^#) in Proposition 7.5`), and exact
     Euclidean trace-dual isometry `<J_R(z), w>_{||.||} = Tr_{K/Q}(z w)` (`keeping [NS09] / BKZ-beta`
     `strictly in [Heuristic] mode`).
  5. Exact dyadic `Decimal` string exports (`*_dec`) alongside outward ceiling floats so
     downstream consumers never suffer IEEE-754 binary64 fast-path inward rounding or double-rounding.

Clean-room invariants: `0` `ast.Assert`, `0` `ast.While`, `0` `round(...)` calls, caller `mp.dps`/`iv.dps`
preserved on every call, `stdlib` + `mpmath` only (`python3 -I -B -O -W error` + `MPMATH_NOGMPY=1`).
"""

from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN, localcontext
from functools import lru_cache
import math
from typing import Dict, List, Optional, Sequence, Tuple

from mpmath import iv, mp


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# Keep dyadic scalar sums, differences and products exact between interval
# evaluations. Scalar quotients used as upper bounds round toward +infinity.
def _add(x, y):
    return mp.fadd(x, y, exact=True)


def _sub(x, y):
    return mp.fsub(x, y, exact=True)


def _mul(x, y):
    return mp.fmul(x, y, exact=True)


def _iv_lo(x_iv: object) -> mp.mpf:
    return mp.make_mpf(x_iv._mpi_[0])  # type: ignore[attr-defined]


def _iv_hi(x_iv: object) -> mp.mpf:
    return mp.make_mpf(x_iv._mpi_[1])  # type: ignore[attr-defined]


def _iv_log2_ub(x_iv: object) -> mp.mpf:
    return _iv_hi(iv.log(x_iv) / iv.log(iv.mpf(2)))


def _iv_log2_int_ub(n_int: int) -> mp.mpf:
    _require(n_int >= 1, f"Expected n_int >= 1, got {n_int}")
    if n_int == 1:
        return mp.mpf(0)
    eb = n_int.bit_length() - 1
    if n_int == (1 << eb):
        return mp.mpf(eb)
    return _iv_log2_ub(iv.mpf(n_int))


def _iv_log2_sum_ub(log2_vals: Sequence[mp.mpf | float | Decimal | str]) -> mp.mpf:
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        finite: List[object] = []
        for v in log2_vals:
            # Interpret a float as its binary value. Callers can pass a
            # decimal string when the intended input is decimal instead.
            x = iv.mpf(str(v) if isinstance(v, Decimal) else v)
            hi = _iv_hi(x)
            if hi == -mp.inf:
                continue
            _require(mp.isfinite(hi), "Non-finite log-sum input")
            finite.append(x)
        if not finite:
            return mp.mpf("-inf")
        m_hi = max(_iv_hi(x) for x in finite)
        m_iv = iv.mpf(m_hi)
        ln2 = iv.log(iv.mpf(2))
        acc = iv.mpf(0)
        for x in finite:
            acc += iv.exp((x - m_iv) * ln2)
        return _iv_hi(m_iv + iv.log(acc) / ln2)
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _ceil_mpf_int(x_hi: mp.mpf) -> int:
    _require((not mp.isnan(x_hi)) and (not mp.isinf(x_hi)), f"Expected finite mpf in _ceil_mpf_int, got {x_hi!r}")
    return int(mp.ceil(x_hi, prec=max(mp.prec, x_hi._mpf_[3])))


def _dyadic_decimal(x: object, upper: bool = True) -> Decimal:
    """Exact selected endpoint. Neither the scalar nor Decimal context rounds it."""
    if hasattr(x, "_mpi_"):
        raw = x._mpi_[int(upper)]
    elif hasattr(x, "_mpf_"):
        raw = x._mpf_
    else:
        raw = iv.mpf(x)._mpi_[int(upper)]
    sign, man, exp, bits = map(int, raw)
    _require(bits >= 0, "Expected a finite endpoint")
    # man / 2**k = (man * 5**k) * 10**(-k). Decimal(int) is exact.
    coeff = man << exp if exp >= 0 else man * 5 ** (-exp)
    return Decimal((sign, Decimal(coeff).as_tuple().digits, min(0, exp)))


def _read_upper(s: str) -> mp.mpf:
    """Re-enter the interval context before composing a cached upper bound."""
    return _iv_hi(iv.mpf(s))


def _iv_ceil_dec_and_float(x_hi: object, decimals: int = 2) -> Tuple[str, float]:
    """Keep the exact dyadic for composition. Round only the display value."""
    _require(decimals >= 0, "Negative decimal places")
    exact = _dyadic_decimal(x_hi)
    with localcontext() as ctx:
        ctx.prec = max(32, exact.adjusted() + decimals + 4)
        tick = Decimal(1).scaleb(-decimals)
        grid = exact.quantize(tick, rounding=ROUND_CEILING)
        # Prefer the next decimal tick for readability. At large magnitudes
        # even a full tick can disappear in the conversion to binary64.
        value = float(grid)
        if Decimal.from_float(value) < exact or Decimal(str(value)) < exact:
            value = float(grid + tick)
            if Decimal.from_float(value) < exact or Decimal(str(value)) < exact:
                value = math.nextafter(value, math.inf)
        _require(math.isfinite(value) and Decimal.from_float(value) >= exact
                 and Decimal(str(value)) >= exact, "No enclosing finite display value")
        return str(exact), value


def _iv_ceil_float(x_hi: object, decimals: int = 2) -> float:
    return _iv_ceil_dec_and_float(x_hi, decimals)[1]


def _fmt_est_float(val_f: float, decimals: int = 2) -> float:
    """Format a heuristic estimate or proxy value (`direction='estimate'`, never `<=` or `>=`) to `decimals` places."""
    _require(math.isfinite(val_f), f"Non-finite heuristic estimate: {val_f!r}")
    with localcontext() as ctx:
        ctx.prec = 50
        quant = Decimal(1).scaleb(-decimals)
        return float(str(Decimal(str(float(val_f))).quantize(quant, rounding=ROUND_HALF_EVEN)))


def _log2_int_float(n_val: int) -> float:
    """Overflow-safe `float` `log_2(n_val)` for arbitrary-size positive Python integers."""
    _require(n_val >= 1, f"Expected positive integer in _log2_int_float, got {n_val}")
    bl = n_val.bit_length()
    if bl <= 900:
        return math.log2(float(n_val))
    shift = bl - 53
    top = n_val >> shift
    return float(shift) + math.log2(float(top))


# =============================================================================
# 0b. Constructive 62-Bit RNS Prime Generator & Multi-Prime `[DKT87, MW01]` HNF
# =============================================================================

_DET_MR64_BASES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_RNS_PRIMES_CACHE: List[int] = []


def _is_prime_64_det(n: int) -> bool:
    """Deterministic primality test exact for all `2 <= n < 2^64` (`0` `while` loops)."""
    if n < 2:
        return False
    if n in _DET_MR64_BASES:
        return True
    if (n & 1) == 0:
        return False
    for p_small in _DET_MR64_BASES:
        if n % p_small == 0:
            return False
    nm1 = n - 1
    lowbit = nm1 & -nm1
    s_two = lowbit.bit_length() - 1
    d_odd = nm1 >> s_two
    for a_base in _DET_MR64_BASES:
        if a_base >= n:
            continue
        x = pow(a_base, d_odd, n)
        if x == 1 or x == nm1:
            continue
        composite = True
        for _ in range(max(0, s_two - 1)):
            x = (x * x) % n
            if x == nm1:
                composite = False
                break
        if composite:
            return False
    return True


RNS_62BIT_CERTIFIED_MAX = 512
RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB = 52_000_000_000_000_000


def get_rns_primes_62bit(count: int) -> Tuple[int, ...]:
    """
    Generate `1 <= count <= RNS_62BIT_CERTIFIED_MAX` distinct 62-bit RNS primes in `(2^61, 2^62)`
    on demand via deterministic 64-bit Miller-Rabin, cached across calls (`0` `while` loops).
    Above `RNS_62BIT_CERTIFIED_MAX = 512`, `Prep-RNS-MW01` routes to the unconditionally proved
    three-octave dynamic-word prime band `(2^(w - 1), 2^(w + 2))`.
    """
    _require(
        1 <= count <= RNS_62BIT_CERTIFIED_MAX,
        f"62-bit fixed RNS runtime pool capped at {RNS_62BIT_CERTIFIED_MAX}, got {count}; "
        "use dynamic-word (2^(w-1), 2^(w+2)) band above cap",
    )
    if len(_RNS_PRIMES_CACHE) < count:
        need = count - len(_RNS_PRIMES_CACHE)
        start_cand = (_RNS_PRIMES_CACHE[-1] - 2) if _RNS_PRIMES_CACHE else ((1 << 62) - 57)
        if (start_cand & 1) == 0:
            start_cand -= 1
        max_steps = need * 128 + 512
        for idx in range(max_steps):
            cand = start_cand - 2 * idx
            _require(cand > (1 << 61), "62-bit prime pool underflow below 2^61")
            if _is_prime_64_det(cand):
                _RNS_PRIMES_CACHE.append(cand)
                if len(_RNS_PRIMES_CACHE) >= count:
                    break
        _require(len(_RNS_PRIMES_CACHE) >= count, f"Failed to generate {count} 62-bit primes")
    return tuple(_RNS_PRIMES_CACHE[:count])


def _ext_gcd_bounded(a: int, b: int) -> Tuple[int, int, int]:
    """Bounded-iteration extended GCD (`0` `while` loops): `u * a + v * b == g >= 0`."""
    if a == 0 and b == 0:
        return 0, 0, 0
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    limit = 2 * max(1, abs(a).bit_length() + abs(b).bit_length()) + 8
    for _ in range(limit):
        if r1 == 0:
            break
        q, r2 = divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
    _require(r1 == 0, "Bounded extended GCD did not terminate")
    if r0 < 0:
        r0, s0, t0 = -r0, -s0, -t0
    _require(s0 * a + t0 * b == r0, "Extended GCD identity failed")
    return r0, s0, t0


def _unit_stabilizer_mod(a: int, m_mod: int) -> int:
    """
    Compute a unit `c in (Z / m_mod Z)^x` such that `c * a == gcd(a, m_mod) (mod m_mod)`
    for arbitrary-bit-length modulus `m_mod >= 1` (`including m_mod = 2^kappa` for `kappa >= 70`,
    `0` `while` loops).
    """
    if m_mod <= 1:
        return 1
    g, u, _ = _ext_gcd_bounded(a % m_mod, m_mod)
    k_cop = m_mod // g
    u_mod = u % k_cop if k_cop > 1 else 0
    m_rem = m_mod
    m_1 = 1
    # Each non-trivial gcd step divides `m_rem` by >= 2, so `m_mod.bit_length() + 4` steps is exact for all `m_mod >= 2`:
    for _ in range(m_mod.bit_length() + 4):
        g_step = math.gcd(m_rem, k_cop)
        if g_step == 1:
            break
        m_1 *= g_step
        m_rem //= g_step
    m_2 = m_rem
    _require(math.gcd(m_1, m_2) == 1, "Coprime split failed in _unit_stabilizer_mod")
    _, e1, e2 = _ext_gcd_bounded(m_1, m_2)
    c_unit = (u_mod * m_2 * e2 + m_1 * e1) % m_mod
    if c_unit == 0:
        c_unit = 1
    _require(math.gcd(c_unit, m_mod) == 1, "Unit stabilizer not coprime to modulus")
    _require((c_unit * a - g) % m_mod == 0, "Unit stabilizer congruence mismatch")
    return c_unit


def _crt_reconstruct_signed(residues: Sequence[int], primes: Sequence[int]) -> int:
    """Garner / incremental CRT reconstruction into symmetric interval `(-M/2, M/2]`."""
    _require(len(residues) == len(primes) and len(primes) >= 1, "Empty CRT input")
    m_acc = primes[0]
    x_acc = residues[0] % m_acc
    for idx in range(1, len(primes)):
        p_i = primes[idx]
        r_i = residues[idx] % p_i
        _, inv_m, _ = _ext_gcd_bounded(m_acc % p_i, p_i)
        k_step = ((r_i - (x_acc % p_i)) * inv_m) % p_i
        x_acc += m_acc * k_step
        m_acc *= p_i
    if x_acc > m_acc // 2:
        x_acc -= m_acc
    return x_acc


def rns_mw01_row_hnf(
    M: Sequence[Sequence[int]],
    *,
    primes_override: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    Classical `<= 512`-prime fixed-pool (`RNS_62BIT_CERTIFIED_MAX = 512`) RNS + `[DKT87, MW01]`
    shrinking-modulus row-HNF fixture helper supporting:
      - Arbitrary rank `r` and column count `nu` within the `<= 512`-prime 62-bit pool
        (`raising RuntimeError when > 512 primes are requested`),
      - Multi-prime CRT pivot selection (`immune to single-prime p_0 | c_j collisions`),
      - Rank-deficient inputs (`rank_Q(M) < r`, zero `IndexError`).
    """
    r = len(M)
    nu = len(M[0]) if r > 0 else 0
    if r == 0 or nu == 0:
        return {"rank": 0, "pivots": [], "abs_det_minor": 1, "H_minor": [], "T_hnf": [[0] * nu for _ in range(r)]}

    max_abs = 1
    for row in M:
        for val in row:
            av = abs(int(val))
            if av > max_abs:
                max_abs = av
    # Hadamard bound on any `k x k` minor (`k <= r`) is `(sqrt(k) * max_abs)^k`:
    b_minor = r * (max_abs.bit_length() + 2) + r * max(1, r.bit_length()) + 16
    if primes_override is not None:
        prod_ov = 1
        for p_v in primes_override:
            prod_ov *= int(p_v)
        if prod_ov.bit_length() >= 3 * b_minor + 32:
            primes: Tuple[int, ...] = tuple(int(p_v) for p_v in primes_override)
        else:
            extra_n = max(4, (3 * b_minor + 120) // 60)
            extra = [p for p in get_rns_primes_62bit(extra_n + len(primes_override)) if p not in primes_override]
            primes = tuple(int(p_v) for p_v in primes_override) + tuple(extra[:extra_n])
    else:
        n_pr = max(4, (3 * b_minor + 120) // 60)
        primes = get_rns_primes_62bit(n_pr)

    # 1. Multi-prime column-pivot selection (`col` is independent of `pivots` over `Q` iff independent mod >= 1 prime):
    col_states: List[Tuple[int, List[Tuple[int, List[int]]]]] = [(p, []) for p in primes]
    pivots: List[int] = []
    for col in range(nu):
        if len(pivots) >= r:
            break
        k_cur = len(pivots)
        indep = False
        cand_updates: List[Optional[Tuple[int, List[int]]]] = []
        for p_mod, basis_p in col_states:
            if len(basis_p) < k_cur:
                cand_updates.append(None)
                continue
            v = [int(M[i][col]) % p_mod for i in range(r)]
            for piv_r, b_vec in basis_p:
                if v[piv_r] != 0:
                    fac = v[piv_r]
                    v = [(v[i] - fac * b_vec[i]) % p_mod for i in range(r)]
            piv_new = -1
            used_rows = {pr for pr, _ in basis_p}
            for i in range(r):
                if i not in used_rows and v[i] != 0:
                    piv_new = i
                    break
            if piv_new >= 0:
                indep = True
                inv_v = pow(v[piv_new], p_mod - 2, p_mod)
                v_norm = [(x * inv_v) % p_mod for x in v]
                cand_updates.append((piv_new, v_norm))
            else:
                cand_updates.append(None)
        if indep:
            pivots.append(col)
            for idx_p, upd in enumerate(cand_updates):
                if upd is not None:
                    p_mod, basis_p = col_states[idx_p]
                    new_b: List[Tuple[int, List[int]]] = []
                    piv_new, v_norm = upd
                    for pr_old, b_old in basis_p:
                        if b_old[piv_new] != 0:
                            f_o = b_old[piv_new]
                            b_old = [(b_old[i] - f_o * v_norm[i]) % p_mod for i in range(r)]
                        new_b.append((pr_old, b_old))
                    new_b.append((piv_new, v_norm))
                    col_states[idx_p] = (p_mod, new_b)

    rk = len(pivots)
    if rk == 0:
        return {"rank": 0, "pivots": [], "abs_det_minor": 1, "H_minor": [], "T_hnf": [[0] * nu for _ in range(r)]}

    # 2. Multi-prime independent row-subset selection on `M[:, pivots]` (`handles rank-deficient rk < r`):
    row_states: List[Tuple[int, List[Tuple[int, List[int]]]]] = [(p, []) for p in primes]
    row_pivs: List[int] = []
    for rw in range(r):
        if len(row_pivs) >= rk:
            break
        k_cur = len(row_pivs)
        indep_r = False
        r_updates: List[Optional[Tuple[int, List[int]]]] = []
        for p_mod, basis_p in row_states:
            if len(basis_p) < k_cur:
                r_updates.append(None)
                continue
            v = [int(M[rw][pivots[j]]) % p_mod for j in range(rk)]
            for piv_c, b_vec in basis_p:
                if v[piv_c] != 0:
                    fac = v[piv_c]
                    v = [(v[j] - fac * b_vec[j]) % p_mod for j in range(rk)]
            piv_new = -1
            used_cols = {pc for pc, _ in basis_p}
            for j in range(rk):
                if j not in used_cols and v[j] != 0:
                    piv_new = j
                    break
            if piv_new >= 0:
                indep_r = True
                inv_v = pow(v[piv_new], p_mod - 2, p_mod)
                v_norm = [(x * inv_v) % p_mod for x in v]
                r_updates.append((piv_new, v_norm))
            else:
                r_updates.append(None)
        if indep_r:
            row_pivs.append(rw)
            for idx_p, upd in enumerate(r_updates):
                if upd is not None:
                    p_mod, basis_p = row_states[idx_p]
                    new_b = []
                    piv_new, v_norm = upd
                    for pc_old, b_old in basis_p:
                        if b_old[piv_new] != 0:
                            f_o = b_old[piv_new]
                            b_old = [(b_old[j] - f_o * v_norm[j]) % p_mod for j in range(rk)]
                        new_b.append((pc_old, b_old))
                    new_b.append((piv_new, v_norm))
                    row_states[idx_p] = (p_mod, new_b)

    _require(len(row_pivs) == rk, "Row rank did not match column rank")

    # 3. Compute exact multiple `d_0` of `[Z^rk : rowspan_Z(M[:, pivots])]` via CRT of `det(M[row_pivs, pivots])`:
    det_res: List[int] = []
    for p_mod in primes:
        sub = [[int(M[row_pivs[i]][pivots[j]]) % p_mod for j in range(rk)] for i in range(rk)]
        sign = 1
        det_p = 1
        for col in range(rk):
            fnd = -1
            for rr in range(col, rk):
                if sub[rr][col] != 0:
                    fnd = rr
                    break
            if fnd < 0:
                det_p = 0
                break
            if fnd != col:
                sub[col], sub[fnd] = sub[fnd], sub[col]
                sign = -sign
            pv = sub[col][col]
            det_p = (det_p * pv) % p_mod
            inv_pv = pow(pv, p_mod - 2, p_mod)
            for rr in range(col + 1, rk):
                if sub[rr][col] != 0:
                    fac = (sub[rr][col] * inv_pv) % p_mod
                    for j in range(col, rk):
                        sub[rr][j] = (sub[rr][j] - fac * sub[col][j]) % p_mod
        det_res.append((sign * det_p) % p_mod if det_p != 0 else 0)

    d_0 = abs(_crt_reconstruct_signed(det_res, primes))
    _require(d_0 > 0, "Zero minor determinant in rns_mw01_row_hnf")

    # 4. `[DKT87, MW01]` shrinking-modulus HNF on all `r` rows of `M[:, pivots]` modulo `d_0`:
    W_mw = [[int(M[i][p]) % d_0 for p in pivots] for i in range(r)]
    H_mw = [[0] * rk for _ in range(rk)]
    d_cur = d_0
    for k in range(rk):
        for i in range(k + 1, r):
            if W_mw[i][k] % d_cur == 0:
                continue
            a_v = W_mw[k][k] % d_cur
            b_v = W_mw[i][k] % d_cur
            g_v, u_v, v_v = _ext_gcd_bounded(a_v, b_v)
            c1 = (-b_v // g_v) % d_cur
            c2 = (a_v // g_v) % d_cur
            rk_row = [(u_v * W_mw[k][j] + v_v * W_mw[i][j]) % d_cur for j in range(rk)]
            ri_row = [(c1 * W_mw[k][j] + c2 * W_mw[i][j]) % d_cur for j in range(rk)]
            W_mw[k], W_mw[i] = rk_row, ri_row
        c_stab = _unit_stabilizer_mod(W_mw[k][k], d_cur)
        W_mw[k] = [(c_stab * W_mw[k][j]) % d_cur for j in range(rk)]
        h_kk = math.gcd(W_mw[k][k], d_cur)
        if h_kk == 0:
            h_kk = d_cur
        H_mw[k][k] = h_kk
        for j in range(k + 1, rk):
            H_mw[k][j] = W_mw[k][j] % d_cur
        if d_cur % h_kk == 0:
            d_cur //= h_kk
        else:
            d_cur //= math.gcd(d_cur, h_kk)

    for k in range(1, rk):
        pk = H_mw[k][k]
        for i in range(k):
            q_ab = H_mw[i][k] // pk
            if q_ab != 0:
                for j in range(k, rk):
                    H_mw[i][j] -= q_ab * H_mw[k][j]

    # 5. Reconstruct full `rk x nu` non-zero HNF rows via `T_top = H_mw * H_sub^{-1} * T_sub` over invertible primes:
    # Since every row of `M` is in the `Q`-rowspan of `M[row_pivs, :]`, `M[row_pivs, pivots]` is invertible mod every
    # prime `p_mod` not dividing `d_0`, and `H_mw = U_rat * M[row_pivs, pivots]`, so `T_top = H_mw * M[row_pivs, pivots]^{-1} * M[row_pivs, :]`!
    good_primes: List[int] = []
    T_mods: List[List[List[int]]] = []
    for p_mod in primes:
        if d_0 % p_mod == 0:
            continue
        aug = [
            [int(M[row_pivs[i]][pivots[j]]) % p_mod for j in range(rk)] + [1 if i == j else 0 for j in range(rk)]
            for i in range(rk)
        ]
        ok_p = True
        for col in range(rk):
            piv = -1
            for rr in range(col, rk):
                if aug[rr][col] != 0:
                    piv = rr
                    break
            if piv < 0:
                ok_p = False
                break
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            inv_p = pow(aug[col][col], p_mod - 2, p_mod)
            aug[col] = [(x * inv_p) % p_mod for x in aug[col]]
            for rr in range(rk):
                if rr != col and aug[rr][col] != 0:
                    fac = aug[rr][col]
                    aug[rr] = [(aug[rr][j] - fac * aug[col][j]) % p_mod for j in range(2 * rk)]
        if not ok_p:
            continue
        sub_inv = [row[rk:] for row in aug]
        u_mat = [
            [sum((H_mw[i][t] % p_mod) * sub_inv[t][j] for t in range(rk)) % p_mod for j in range(rk)]
            for i in range(rk)
        ]
        ty_p = [
            [sum(u_mat[i][t] * (int(M[row_pivs[t]][j]) % p_mod) for t in range(rk)) % p_mod for j in range(nu)]
            for i in range(rk)
        ]
        good_primes.append(p_mod)
        T_mods.append(ty_p)

    _require(len(good_primes) >= 2, "Insufficient invertible RNS primes in rns_mw01_row_hnf")
    T_full = [[0] * nu for _ in range(r)]
    for i in range(rk):
        for j in range(nu):
            T_full[i][j] = _crt_reconstruct_signed([T_mods[ idx_p ][i][j] for idx_p in range(len(good_primes))], good_primes)

    return {
        "rank": rk,
        "pivots": pivots,
        "abs_det_minor": d_0,
        "H_minor": H_mw,
        "T_hnf": T_full,
    }


_RNS_PRIMES: Tuple[int, ...] = get_rns_primes_62bit(64)


# =============================================================================
# 1. Tightened `Lemma 28.1 / 28.2 / A.6(b)` Dual Norm Certification (`mpmath.iv`)
# =============================================================================

_SHELL_POLY_POS_COEFFS: Dict[int, List[Tuple[int, int]]] = {}


def _positive_shell_poly_coeffs(k: int) -> List[Tuple[int, int]]:
    """Exact positive coefficients `(deg, p_deg)` of `p(xi) = xi * prod_{1 <= a < k} (xi^2 - a^2)`."""
    got = _SHELL_POLY_POS_COEFFS.get(k)
    if got is not None:
        return got
    coeffs: Dict[int, int] = {1: 1}
    for a in range(1, k):
        a2 = a * a
        nxt: Dict[int, int] = {}
        for deg, c_val in coeffs.items():
            nxt[deg + 2] = nxt.get(deg + 2, 0) + c_val
            nxt[deg] = nxt.get(deg, 0) - a2 * c_val
        coeffs = nxt
    pos = sorted((deg, c_val) for deg, c_val in coeffs.items() if c_val > 0)
    _SHELL_POLY_POS_COEFFS[k] = pos
    return pos


def _exact_isotropic_shell_bound_iv(m: int, k: int) -> object:
    """
    Outward-rounded `mpmath.iv` upper bound on `#{y in Lambda : b(y, y) = k}` for any rank-`m`
    integral lattice `(Lambda, b)` (`m >= 1`), proved directly by `Lemma 28.1` Steps 1-3 with `A = I_m`
    and `S = sum_{l in K} p_l k^l I_m^{otimes l}`:
      `#{y : b(y, y) = k} <= (2 * |K| / (2k - 1)!) * sum_{l in K} p_l * (k * m)^l`.
    """
    pos = _positive_shell_poly_coeffs(k)
    k_pos = len(pos)
    km = k * m
    tr_s = sum(c_val * (km ** deg) for deg, c_val in pos)
    return (iv.mpf(2 * k_pos) / iv.mpf(math.factorial(2 * k - 1))) * iv.mpf(tr_s)


_C0_CACHE: Dict[Tuple[int, float, int], Dict[str, float]] = {}


def certified_dual_norm_c0_iv(
    m: int,
    *,
    tau_a: float = 1.0 / 64.0,
    max_shells: int = 8,
) -> Dict[str, float]:
    """
    Outward-rounded 60-digit `mpmath.iv` certification of short-dual output norms `R_{1,2b}(m)`
    and `R_{1,b}(m) = sqrt(2) * R_{1,2b}(m)` at EVERY integer rank `m >= 1` (zero linear
    downscaling below `m = 16`, guaranteeing `R_{1,b}(m) >= 1` for all `m >= 1` per Minkowski's theorem).
    """
    _require(m >= 1, f"Expected rank m >= 1 in certified_dual_norm_c0_iv, got {m}")
    key = (m, _fmt_est_float(tau_a, 8), max_shells)
    got = _C0_CACHE.get(key)
    if got is not None:
        return dict(got)

    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        rho = iv.mpf(1) - iv.mpf(str(tau_a))
        shells = [_exact_isotropic_shell_bound_iv(m, k) for k in range(1, max_shells + 1)]
        sqrt_m = iv.sqrt(iv.mpf(m))
        sqrt_8pi = iv.sqrt(iv.mpf(8) * iv.pi)
        sqrt_2pi = iv.sqrt(iv.mpf(2) * iv.pi)

        alpha_strs = ("1.06", "1.10", "1.14", "1.19", "1.25", "1.32", "1.40")
        xnorm_strs = ("2.35", "2.60", "2.90", "3.30", "3.80")

        def _certify_s(s_f: float) -> Optional[Tuple[mp.mpf, mp.mpf]]:
            s_iv = iv.mpf(str(s_f))
            s2 = s_iv * s_iv
            rem_dec = rho * sqrt_8pi * s_iv - sqrt_m
            if _iv_lo(rem_dec) <= mp.mpf("0.25"):
                return None
            exp_xdec = iv.exp(-iv.mpf("0.5") * rem_dec * rem_dec)

            rem_tail = iv.sqrt(iv.mpf(4 * (max_shells + 1)) * iv.pi) * s_iv - sqrt_m
            if _iv_lo(rem_tail) <= mp.mpf("0.25"):
                return None
            exp_xtail = iv.exp(-iv.mpf("0.5") * rem_tail * rem_tail)
            sh_sum = sum(shells[k - 1] * iv.exp(-iv.mpf(2 * k) * iv.pi * s2) for k in range(1, max_shells + 1))
            if _iv_hi(sh_sum + exp_xtail) >= mp.mpf("0.20"):
                return None
            delta_lam = (sh_sum + exp_xtail) / (iv.mpf(1) - exp_xtail)

            delta_c = iv.mpf("1e-4") + exp_xdec + delta_lam
            tv_samp = iv.sqrt(iv.mpf(2) * delta_c + iv.mpf(3) * delta_lam) + iv.mpf("0.005")
            if _iv_hi(tv_samp) >= mp.mpf("0.45"):
                return None

            best_r2b: Optional[mp.mpf] = None
            for a_str in alpha_strs:
                alp = iv.mpf(a_str)
                s_eff_sq = (iv.mpf(2) * s2) / (alp * alp)
                s_eff = iv.sqrt(s_eff_sq)
                rem_t2 = iv.sqrt(iv.mpf(2 * (max_shells + 1)) * iv.pi) * s_eff - sqrt_m
                if _iv_lo(rem_t2) <= mp.mpf("0.25"):
                    continue
                et2 = iv.exp(-iv.mpf("0.5") * rem_t2 * rem_t2)
                sh2 = sum(shells[k - 1] * iv.exp(-iv.mpf(k) * iv.pi * s_eff_sq) for k in range(1, max_shells + 1))
                if _iv_hi(sh2 + et2) >= mp.mpf("0.80"):
                    continue
                rho_sub = (sh2 + et2) / (iv.mpf(1) - et2)
                p_sub = (iv.mpf(1) + rho_sub) / alp
                for xn_str in xnorm_strs:
                    xn = iv.mpf(xn_str)
                    fail_sum = p_sub + iv.exp(-xn) + tv_samp
                    if _iv_hi(fail_sum) <= _iv_lo(iv.mpf(29) / iv.mpf(30)):
                        cand_r2b = _iv_hi((s_iv / sqrt_2pi) * (sqrt_m + iv.sqrt(iv.mpf(2) * xn)))
                        if best_r2b is None or cand_r2b < best_r2b:
                            best_r2b = cand_r2b

            if best_r2b is None:
                return None
            best_rb = _iv_hi(iv.sqrt(iv.mpf(2)) * iv.mpf(best_r2b))
            return best_r2b, best_rb

        s_lo = 0.14 * math.sqrt(float(m))
        s_hi = (0.90 if m >= 16 else 2.40) * math.sqrt(float(m))
        best_pair: Optional[Tuple[mp.mpf, mp.mpf]] = None
        lo_b = s_lo
        hi_b = s_hi
        for idx in range(1, 25):
            s_try = s_lo + (s_hi - s_lo) * (float(idx) / 24.0)
            cand = _certify_s(s_try)
            if cand is not None:
                best_pair = cand
                hi_b = s_try
                lo_b = s_lo + (s_hi - s_lo) * (float(idx - 1) / 24.0)
                break
        for _ in range(14):
            mid_b = 0.5 * (lo_b + hi_b)
            cand = _certify_s(mid_b)
            if cand is not None:
                best_pair = cand
                hi_b = mid_b
            else:
                lo_b = mid_b

        _require(best_pair is not None, f"Failed to certify dual norm c_0(m) at m={m}, tau_a={tau_a}")
        r2b_hi, rb_hi = best_pair  # type: ignore[misc]
        _require(rb_hi >= mp.mpf(1), f"Minkowski lower bound violated at m={m}: R1_on_b={rb_hi}")
        c0_ub = _iv_hi(iv.mpf(r2b_hi) / iv.mpf(m))
        res = {
            "R1_on_2b": _iv_ceil_float(r2b_hi, 6),
            "R1_on_b": _iv_ceil_float(rb_hi, 6),
            "c0_on_2b": _iv_ceil_float(c0_ub, 6),
        }
        _C0_CACHE[key] = res
        return dict(res)
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


# =============================================================================
# 2. `Section 34` `Prep` (`[Proved]` Schoolbook & `[Heuristic]` `Prep-RNS-MW01`) + `Section 37`
# =============================================================================


def _iv_log2_mul_rev_ub(b: int, *, allow_heuristic_fast_mul: bool = False) -> mp.mpf:
    """
    Outward-rounded `log2` gate upper bound for reversible `b`-bit multiplication:
      - `[Proved]` (`allow_heuristic_fast_mul=False`): `Definition A.8` schoolbook `10 * b^2`.
      - `[Heuristic]` (`allow_heuristic_fast_mul=True`): `min(schoolbook, Karatsuba [KO62], [HvdH21])`.
    """
    b_eff = max(2, int(b))
    log2_sb = _iv_log2_ub(iv.mpf(10) * (iv.mpf(b_eff) ** 2))
    if not allow_heuristic_fast_mul:
        return log2_sb
    log2_b = max(1, _ceil_mpf_int(_iv_log2_int_ub(b_eff)))
    log2_log2_b = max(1, _ceil_mpf_int(_iv_log2_int_ub(max(2, log2_b))))
    log2_kar = _add(_iv_log2_ub(iv.mpf(18)), _mul(_iv_log2_ub(iv.mpf(3)), _iv_log2_int_ub(b_eff)))
    log2_fft = _iv_log2_ub(iv.mpf(64) * iv.mpf(b_eff) * iv.mpf(log2_b) * iv.mpf(log2_log2_b))
    return min(log2_sb, log2_kar, log2_fft)


def _log2_mul_rev_float(b: int) -> float:
    b_eff = max(2, int(b))
    log2_b = max(1, math.ceil(_log2_int_float(b_eff)))
    log2_log2_b = max(1, math.ceil(_log2_int_float(max(2, log2_b))))
    lb_f = _log2_int_float(b_eff)
    return min(
        math.log2(10.0) + 2.0 * lb_f,
        math.log2(18.0) + math.log2(3.0) * lb_f,
        math.log2(64.0) + lb_f + _log2_int_float(log2_b) + _log2_int_float(log2_log2_b),
    )


def _log2_sum_float(vals: Sequence[float]) -> float:
    fin = [v for v in vals if v > -1e30]
    if not fin:
        return -math.inf
    mx = max(fin)
    return mx + math.log2(sum(2.0 ** (v - mx) for v in fin if (v - mx) > -105.0))


def _eval_prep_gates_rns_fast_float(
    log2_N_copy: float,
    r: int,
    kappa: int,
    log2_R_val: float | mp.mpf,
    log2_R1_sq: float | mp.mpf,
    log2_nu: float,
    a2: float,
    d_prep: float,
    beta_in_bits: int,
    *,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> float:
    """Fast `float64` `Prep-RNS-MW01` leaf gate evaluator used strictly for `mode == 'conditioned_babai'` sweeps."""
    log2_r = _log2_int_float(max(2, r))
    log2_R_pos = max(0.0, log2_R_val)
    # `s^2 = a^2 R_1^2` uses `R_1^2 >= R_val`, never `tau * R_1^2` when `tau < 1`:
    log2_R1_eff = max(0.0, log2_R_pos, log2_R1_sq)
    log2_R_eff = max(1.0, log2_R1_eff)
    log2_inv_covol = max(float(r), log2_inv_covol_override) if log2_inv_covol_override is not None else max(float(r), 0.5 * float(beta_in_bits))
    log2_q_denom = max(2.0 * float(r), float(beta_in_bits))

    log2_inv_eps1 = 8.0 + max(0.0, log2_N_copy) + log2_nu
    b_trunc_sq = math.ceil(2.0 * log2_inv_eps1 + 6.0 + log2_r)
    n0_klein = 2 + math.ceil(2.0 * math.sqrt(max(1.0, a2) * float(b_trunc_sq)))
    target_aa = 4.0 + 2.0 * log2_inv_eps1
    t_aa = max(1, math.ceil(math.log(max(2.0, target_aa)) / math.log(3.0)))
    n_aa_log2 = float(t_aa) * math.log2(3.0)
    b_mant = b_trunc_sq + 16
    b_Y = math.ceil(0.5 * float(r) * log2_R_eff + log2_inv_covol + _log2_int_float(n0_klein + 1) + 6.0)

    n_exp_muls = 14 + math.ceil(math.log2(max(2.0, float((n0_klein + 1) ** 2) / max(1.0, a2)))) + math.ceil(float(b_mant) / 10.0)
    ell_gr = math.ceil(_log2_int_float(2 * n0_klein))
    n_gr_muls = 4 * (ell_gr + 1) * math.ceil(_log2_int_float(max(2, b_mant)))
    log2_n1_rot = _log2_int_float(2 * r * (ell_gr + 1) + 2) + n_aa_log2
    gates_per_rot = 8 * math.ceil(log2_inv_eps1 + 3.0 + log2_n1_rot + _log2_int_float(b_mant)) + 32
    g_rot = (2 * r * (ell_gr + 1) * b_mant + 2) * gates_per_rot

    log2_w_mw = _log2_int_float(2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls)) + _log2_mul_rev_float(b_mant)
    B_c = b_Y + b_mant + math.ceil(log2_r) + 8
    n_p_c = (B_c + 61) // 60 + 1
    log2_s_star = 0.5 * (math.log2(max(1.0, a2) * (float(r) + 2.0 * d_prep) / 3.0) + log2_R1_eff)
    b_T = max(8, math.ceil(float(r) * max(0.5, log2_s_star) + log2_inv_covol + log2_r + 4.0))
    n_primes = (2 * b_T + 59) // 60 + 2
    n_p_T = math.ceil((float(3 * b_T + b_Y) + log2_r + 12.0) / 60.0) + 3
    log2_varpi_min = math.log2(max(1e-9, a2)) + log2_R1_eff - ((4.0 / 49.0) * math.pi * a2) / math.log(2.0)
    b_sin = max(16, math.ceil(4.0 + 2.0 * max(0.5, log2_s_star) - log2_varpi_min) + 2)
    b_Z = math.ceil(log2_nu + log2_q_denom + 2.0 * max(0.5, log2_s_star)) + b_sin + 4
    n_p_Z = math.ceil((float(b_Z + b_sin) + log2_r + 8.0) / 60.0) + 2

    g_fma_f = 24000
    if max(n_p_c, n_primes, n_p_T, n_p_Z) > RNS_62BIT_OCTAVE_PRIME_SUPPLY_LB:
        B_max_f = max(B_c + 2, 2 * b_T + 2, 3 * b_T + b_Y + math.ceil(log2_r) + 12, b_Z + b_sin + math.ceil(log2_r) + 8)
        w_f = max(62, math.ceil(_log2_int_float(B_max_f)) + 2)
        W_f = w_f + 2
        g_fma_f = max(24000, 120 * W_f * W_f)
        n_p_c = (B_c + 2 + w_f - 2) // (w_f - 1) + 1
        n_primes = (2 * b_T + 2 + w_f - 2) // (w_f - 1) + 2
        n_p_T = (3 * b_T + b_Y + math.ceil(log2_r) + 12 + w_f - 2) // (w_f - 1) + 3
        n_p_Z = (b_Z + b_sin + math.ceil(log2_r) + 8 + w_f - 2) // (w_f - 1) + 2

    log2_c_fma = _log2_int_float(r * max(1, r - 1) * n_p_c * g_fma_f)
    log2_c_crt = _log2_int_float(4 * r) + _log2_mul_rev_float(B_c) + 2.0 * _log2_int_float(math.ceil(_log2_int_float(max(2, n_p_c))) + 1)
    log2_p1 = log2_nu + n_aa_log2 + _log2_sum_float([log2_w_mw, log2_c_fma, log2_c_crt, _log2_int_float(g_rot)])

    log2_rank = _log2_int_float(n_primes * g_fma_f) + 2.0 * log2_r + log2_nu
    log2_hnf = _log2_sum_float([
        2.0 + 3.0 * log2_r + _log2_mul_rev_float(b_T),
        4.0 + 2.0 * log2_r + _log2_mul_rev_float(b_T) + _log2_int_float(max(2, math.ceil(_log2_int_float(b_T)))),
    ])
    log2_ty = _log2_sum_float([
        1.0 + 2.0 * log2_r + log2_nu + _log2_int_float(n_p_T * g_fma_f),
        2.0 + log2_r + log2_nu + _log2_mul_rev_float(max(2 * b_T, b_Y)) + 2.0 * _log2_int_float(math.ceil(_log2_int_float(max(2, n_p_T))) + 1),
    ])
    log2_p2 = _log2_sum_float([log2_rank, log2_hnf, log2_ty])

    log2_p3 = _log2_sum_float([
        2.0 + 2.0 * log2_r + log2_nu + _log2_int_float(n_p_Z * g_fma_f),
        2.0 + log2_r + log2_nu + _log2_mul_rev_float(b_Z + b_sin) + 2.0 * _log2_int_float(math.ceil(_log2_int_float(max(2, n_p_Z))) + 1),
        log2_r + log2_nu + math.log2(80.0) + _log2_mul_rev_float(b_sin),
    ])
    km2 = max(2, kappa - 1)
    log2_p4 = _log2_sum_float([
        2.0 + 3.0 * log2_r + _log2_sum_float([_log2_mul_rev_float(km2), _log2_int_float(8 * km2)]),
        2.0 + 3.0 * log2_r + _log2_mul_rev_float(max(2, kappa)),
    ])
    return _log2_sum_float([log2_p1, log2_p2, log2_p3, log2_p4])


def eval_prep_gates_schoolbook_and_rns_iv(
    log2_N_copy: mp.mpf,
    r: int,
    kappa: int,
    log2_R_val: mp.mpf,
    log2_R1_sq: mp.mpf,
    log2_nu: mp.mpf,
    a2: float,
    d_prep: float,
    beta_in_bits: int,
    *,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> Dict[str, mp.mpf]:
    """
    Outward-rounded 60-digit `mpmath.iv` `Definition A.8` per-leaf `Prep` gate upper bounds
    (`[Proved]` schoolbook/Bareiss `Prep` and `[Heuristic]` `Prep-RNS-MW01` `[DKT87, MW01]` reference).
    """
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_r = _iv_log2_int_ub(max(2, r))
        log2_R_pos = max(mp.mpf(0), log2_R_val)
        # `s = a R_1` (`Theorem 34.3`, `Definition 34.4`) uses `max(log2_R_pos, log2_R1_sq)`:
        log2_R1_eff = max(mp.mpf(0), log2_R_pos, log2_R1_sq)
        log2_R_eff = max(mp.mpf(1), log2_R1_eff)

        if log2_inv_covol_override is not None:
            log2_inv_covol = max(mp.mpf(r), _iv_hi(iv.mpf(log2_inv_covol_override)))
        else:
            log2_inv_covol = max(mp.mpf(r), _mul(mp.mpf("0.5"), mp.mpf(beta_in_bits)))
        log2_q_denom = max(mp.mpf(2 * r), mp.mpf(beta_in_bits))

        log2_inv_eps1 = _add(_add(mp.mpf(8), max(mp.mpf(0), log2_N_copy)), log2_nu)
        b_trunc_sq = _ceil_mpf_int(_add(_add(_mul(mp.mpf(2), log2_inv_eps1), mp.mpf(6)), log2_r))
        n0_klein = 2 + _ceil_mpf_int(
            _iv_hi(iv.mpf(2) * iv.sqrt(iv.mpf(str(max(1.0, a2)))) * iv.sqrt(iv.mpf(b_trunc_sq)))
        )
        target_aa = _add(mp.mpf(4), _mul(mp.mpf(2), log2_inv_eps1))
        t_aa = max(1, _ceil_mpf_int(_iv_hi(iv.log(iv.mpf(max(mp.mpf(2), target_aa))) / iv.log(iv.mpf(3)))))
        n_aa = 3 ** t_aa
        b_mant = b_trunc_sq + 16
        b_Y = _ceil_mpf_int(
            _add(_add(_add(_mul(_mul(mp.mpf("0.5"), mp.mpf(r)), log2_R_eff), log2_inv_covol), _iv_log2_int_ub(n0_klein + 1)), mp.mpf(6))
        )

        # --- Schoolbook / Bareiss `Prep` (`exact b_Y * (b_Y + b_mant)` center inner products) ---
        n_exp_muls = (
            14
            + _ceil_mpf_int(_iv_log2_ub(iv.mpf(max(mp.mpf(2), _iv_hi(iv.mpf((n0_klein + 1) ** 2) / iv.mpf(str(max(1.0, a2))))))))
            + _ceil_mpf_int(mp.fdiv(mp.mpf(b_mant), mp.mpf(10), rounding="c"))
        )
        ell_gr = _ceil_mpf_int(_iv_log2_int_ub(2 * n0_klein))
        n_gr_muls = 4 * (ell_gr + 1) * _ceil_mpf_int(_iv_log2_int_ub(max(2, b_mant)))
        g_weights_sb = 2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls) * (10 * b_mant * b_mant)
        g_centers_sb = r * max(1, r - 1) * 10 * b_Y * (b_Y + b_mant)
        n1_rot = (2 * r * (ell_gr + 1) + 2) * n_aa
        log2_inv_eps_bit = _add(_add(log2_inv_eps1, mp.mpf(3)), _iv_log2_int_ub(n1_rot * b_mant))
        gates_per_rot = 8 * _ceil_mpf_int(log2_inv_eps_bit) + 32
        g_rot_sb = (2 * r * (ell_gr + 1) * b_mant + 2) * gates_per_rot
        log2_p1_sb = _add(log2_nu, _iv_log2_int_ub(n_aa * (g_weights_sb + g_centers_sb + g_rot_sb)))

        log2_s_star = _mul(mp.mpf("0.5"), _add(_iv_log2_ub(iv.mpf(str(max(1.0, a2))) * (iv.mpf(r) + iv.mpf(str(2.0 * d_prep))) / iv.mpf(3)), log2_R1_eff))
        b_T = max(8, _ceil_mpf_int(_add(_add(_add(_mul(mp.mpf(r), max(mp.mpf("0.5"), log2_s_star)), log2_inv_covol), log2_r), mp.mpf(4))))
        log2_p2_sb = _iv_log2_sum_ub([
            _add(_add(_add(_iv_log2_ub(iv.mpf(30)), _mul(mp.mpf(4), log2_r)), log2_nu), _mul(mp.mpf(2), _iv_log2_int_ub(b_T))),
            _add(_add(_add(_iv_log2_ub(iv.mpf(40)), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(b_T * max(2 * b_T, b_Y))),
        ])
        log2_varpi_min = (
            _sub(_add(_iv_lo(iv.log(iv.mpf(str(max(1e-9, a2)))) / iv.log(iv.mpf(2))), log2_R1_eff), _iv_hi((iv.mpf(4) / iv.mpf(49)) * iv.pi * iv.mpf(str(a2)) / iv.log(iv.mpf(2))))
        )
        b_sin = max(16, _ceil_mpf_int(_sub(_add(mp.mpf(4), _mul(mp.mpf(2), max(mp.mpf("0.5"), log2_s_star))), log2_varpi_min)) + 2)
        b_Z = _ceil_mpf_int(_add(_add(log2_nu, log2_q_denom), _mul(mp.mpf(2), max(mp.mpf("0.5"), log2_s_star)))) + b_sin + 4
        log2_p3_sb = _add(_add(log2_r, log2_nu), _iv_log2_sum_ub([
            _add(log2_r, _iv_log2_int_ub(10 * b_Z * b_sin)),
            _iv_log2_int_ub(800 * b_sin * b_sin),
            _add(_mul(mp.mpf(2), log2_r), _iv_log2_int_ub(20 * b_Z * b_Z)),
        ]))
        km1 = max(1, kappa - 1)
        g_mul_sb = 28 * (r ** 3) * (km1 ** 3) + 40 * (r ** 3) * (km1 ** 2) + 20 * (r ** 3) * (kappa ** 2)
        log2_p4_sb = _iv_log2_int_ub(g_mul_sb)
        log2_prep_sb = _iv_log2_sum_ub([log2_p1_sb, log2_p2_sb, log2_p3_sb, log2_p4_sb])

        # --- `Prep-RNS-MW01` reference (`[Heuristic]` leaf-circuit model; `mode == "proved"` uses `log2_prep_schoolbook_ub` above) ---
        log2_w_mw = _add(_iv_log2_int_ub(2 * r * (2 * n0_klein * n_exp_muls + n_gr_muls)), _iv_log2_mul_rev_ub(b_mant))
        B_c = b_Y + b_mant + _ceil_mpf_int(log2_r) + 8
        n_p_c = (B_c + 2 + 59) // 60 + 1
        n_primes = (2 * b_T + 59) // 60 + 2
        B_2T = 3 * b_T + b_Y + _ceil_mpf_int(log2_r) + 12
        n_p_T = _ceil_mpf_int(mp.fdiv(_add(_add(mp.mpf(3 * b_T + b_Y), log2_r), mp.mpf(12)), mp.mpf(60), rounding="c")) + 3
        B_3Z = b_Z + b_sin + _ceil_mpf_int(log2_r) + 8
        n_p_Z = _ceil_mpf_int(mp.fdiv(_add(_add(mp.mpf(b_Z + b_sin), log2_r), mp.mpf(8)), mp.mpf(60), rounding="c")) + 2
        log2_hnf_mw = _iv_log2_sum_ub([
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_mul_rev_ub(b_T)),
            _add(_add(_add(mp.mpf(4), _mul(mp.mpf(2), log2_r)), _iv_log2_mul_rev_ub(b_T)), _iv_log2_int_ub(max(2, _ceil_mpf_int(_iv_log2_int_ub(b_T))))),
        ])
        km2 = max(2, kappa - 1)
        log2_p4_mw = _iv_log2_sum_ub([
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_sum_ub([_iv_log2_mul_rev_ub(km2), _iv_log2_int_ub(8 * km2)])),
            _add(_add(mp.mpf(2), _mul(mp.mpf(3), log2_r)), _iv_log2_mul_rev_ub(max(2, kappa))),
        ])

        n_p_max = max(n_p_c, n_primes, n_p_T, n_p_Z)
        if n_p_max <= RNS_62BIT_CERTIFIED_MAX:
            log2_c_fma = _iv_log2_int_ub(r * max(1, r - 1) * n_p_c * 24000)
            log2_c_crt = (
                _add(_add(_iv_log2_int_ub(4 * r), _iv_log2_mul_rev_ub(B_c)), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_c))) + 1)))
            )
            log2_p1_mw = _add(_add(log2_nu, _iv_log2_int_ub(n_aa)), _iv_log2_sum_ub([
                log2_w_mw,
                _iv_log2_sum_ub([log2_c_fma, log2_c_crt]),
                _iv_log2_int_ub(g_rot_sb),
            ]))
            log2_rank_mw = _add(_add(_iv_log2_int_ub(n_primes * 24000), _mul(mp.mpf(2), log2_r)), log2_nu)
            log2_ty_mw = _iv_log2_sum_ub([
                _add(_add(_add(mp.mpf(1), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_p_T * 24000)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(max(2 * b_T, b_Y))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_T))) + 1))),
            ])
            log2_p2_mw = _iv_log2_sum_ub([log2_rank_mw, log2_hnf_mw, log2_ty_mw])
            log2_p3_mw = _iv_log2_sum_ub([
                _add(_add(_add(mp.mpf(2), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_p_Z * 24000)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(b_Z + b_sin)), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p_Z))) + 1))),
                _add(_add(_add(log2_r, log2_nu), _iv_log2_int_ub(80)), _iv_log2_mul_rev_ub(b_sin)),
            ])
            log2_prep_mw = _iv_log2_sum_ub([log2_p1_mw, log2_p2_mw, log2_p3_mw, log2_p4_mw])
        else:
            B_1 = B_c + 2
            B_2rk = 2 * b_T + 2
            B_max = max(B_1, B_2rk, B_2T, B_3Z)
            w_dyn = max(8, _ceil_mpf_int(_iv_log2_int_ub(B_max)) + 2)
            W_dyn = w_dyn + 2
            g_fma_W = max(24000, 120 * W_dyn * W_dyn)
            n_p1 = (B_1 + w_dyn - 2) // (w_dyn - 1) + 1
            n_p2 = (B_2rk + w_dyn - 2) // (w_dyn - 1) + 2
            n_pT_dyn = (B_2T + w_dyn - 2) // (w_dyn - 1) + 3
            n_pZ_dyn = (B_3Z + w_dyn - 2) // (w_dyn - 1) + 2
            L_1 = n_p1 * W_dyn
            L_2 = n_p2 * W_dyn
            L_2T = n_pT_dyn * W_dyn
            L_3Z = n_pZ_dyn * W_dyn
            log2_prime_scan = _add(_iv_log2_int_ub(320 * W_dyn * W_dyn), mp.fdiv(mp.mpf(3 * w_dyn), mp.mpf(2), rounding="c"))

            g_p1_rem = 40 * (L_1 ** 2) + 640 * (r * max(1, r - 1) + r) * L_1 * (B_c + W_dyn)
            log2_c_fma = _iv_log2_int_ub(r * max(1, r - 1) * n_p1 * g_fma_W + g_p1_rem)
            log2_c_crt = (
                _add(_add(_iv_log2_int_ub(4 * r), _iv_log2_mul_rev_ub(max(B_c, L_1))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_p1))) + 1)))
            )
            log2_p1_mw = _add(_add(log2_nu, _iv_log2_int_ub(n_aa)), _iv_log2_sum_ub([
                log2_w_mw,
                _iv_log2_sum_ub([log2_c_fma, log2_c_crt]),
                _iv_log2_int_ub(g_rot_sb),
            ]))

            log2_rank_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_2 ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_2 * (b_Y + W_dyn))),
                _add(_iv_log2_int_ub(n_p2 * (W_dyn ** 2)), _iv_log2_sum_ub([
                    _add(log2_nu, _iv_log2_int_ub(120 * (r ** 2))),
                    _iv_log2_int_ub(80 * r * W_dyn),
                ])),
            ])
            log2_ty_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_2T ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_2T * (max(b_T, b_Y) + W_dyn))),
                _add(_add(_add(mp.mpf(1), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_pT_dyn * g_fma_W)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(max(2 * b_T, b_Y, L_2T))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_pT_dyn))) + 1))),
            ])
            log2_p2_mw = _iv_log2_sum_ub([log2_rank_mw, log2_hnf_mw, log2_ty_mw])

            log2_p3_mw = _iv_log2_sum_ub([
                _iv_log2_int_ub(40 * (L_3Z ** 2)),
                _add(log2_nu, _iv_log2_int_ub(640 * r * L_3Z * (b_Z + b_sin + W_dyn))),
                _add(_add(_add(mp.mpf(2), _mul(mp.mpf(2), log2_r)), log2_nu), _iv_log2_int_ub(n_pZ_dyn * g_fma_W)),
                _add(_add(_add(_add(mp.mpf(2), log2_r), log2_nu), _iv_log2_mul_rev_ub(max(b_Z + b_sin, L_3Z))), _mul(mp.mpf(2), _iv_log2_int_ub(_ceil_mpf_int(_iv_log2_int_ub(max(2, n_pZ_dyn))) + 1))),
                _add(_add(_add(log2_r, log2_nu), _iv_log2_int_ub(80)), _iv_log2_mul_rev_ub(b_sin)),
            ])
            log2_prep_mw = _iv_log2_sum_ub([log2_prime_scan, log2_p1_mw, log2_p2_mw, log2_p3_mw, log2_p4_mw])

        return {
            "log2_prep_schoolbook_ub": log2_prep_sb,
            "log2_prep_rns_mw01_ub": log2_prep_mw,
            "per_leaf_bits_saved": _sub(log2_prep_sb, log2_prep_mw),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def _g_rref_reversible(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0:
        return 0
    r_eff = min(rows, cols)
    return int(3 * (r_eff ** 2) * cols - (r_eff ** 3) + 6 * r_eff * cols)


def _g_lemma_37_10(n: int, n_prime: int, n_dprime: int, d: int) -> int:
    r1 = n_prime + n_dprime
    g1 = _g_rref_reversible(r1, n)
    dim_d = (n_dprime + 1) * (n_dprime + d)
    r_iso = n_dprime * (n_dprime + d)
    g_form = 4 * r_iso * n * dim_d
    g_iso = _g_rref_reversible(r_iso, dim_d)
    g3 = _g_rref_reversible(n_dprime, n_dprime + d)
    return int(g1 + g_form + g_iso + g3)


def _solve_d_prep_fixed_point_iv(log2_N_copy: mp.mpf, r: int) -> Tuple[float, float, mp.mpf]:
    ln2 = iv.log(iv.mpf(2))
    a2_floor = max(4, _ceil_mpf_int(_iv_hi(iv.log(iv.mpf(24 * r)) / iv.pi)))
    d_prep = max(
        9,
        _ceil_mpf_int(
            _iv_hi(iv.mpf(2) * (iv.mpf(log2_N_copy) + iv.mpf(6)) * ln2 + iv.log(iv.mpf(8 * r)) + iv.mpf(35) * ln2)
        ),
    )
    a2_prep = 14
    log2_nu = mp.mpf(32)
    for _ in range(12):
        prev_d = d_prep
        a2_prep = max(
            a2_floor,
            _ceil_mpf_int(
                _iv_hi((iv.mpf(49) / (iv.mpf(16) * iv.pi)) * iv.log(iv.mpf(20 * r) * iv.sqrt(iv.mpf(r + 2 * d_prep))))
            ),
        )
        log2_nu = _iv_hi(
            iv.log(iv.mpf(8 * d_prep * (r + 2 * d_prep))) / ln2
            + (iv.mpf(8) / iv.mpf(49)) * iv.pi * iv.mpf(a2_prep) / ln2
        )
        d_prep = max(
            9,
            _ceil_mpf_int(
                _iv_hi(iv.mpf(2) * (iv.mpf(log2_N_copy) + iv.mpf(5)) * ln2 + iv.log(iv.mpf(8 * r)) + iv.mpf(log2_nu) * ln2)
            ),
        )
        if d_prep == prev_d:
            break
    a2_prep = max(
        a2_floor,
        _ceil_mpf_int(
            _iv_hi((iv.mpf(49) / (iv.mpf(16) * iv.pi)) * iv.log(iv.mpf(20 * r) * iv.sqrt(iv.mpf(r + 2 * d_prep))))
        ),
    )
    log2_nu = _iv_hi(
        iv.log(iv.mpf(8 * d_prep * (r + 2 * d_prep))) / ln2
        + (iv.mpf(8) / iv.mpf(49)) * iv.pi * iv.mpf(a2_prep) / ln2
    )
    return float(d_prep), float(a2_prep), log2_nu


_COLLIM_TPL_CACHE: Dict[Tuple[str, int, int, int, bool, bool], Dict[str, str | float]] = {}


def eval_part5_core_iv(
    mode: str,
    r: int,
    k_mod2: int,
    *,
    log2_R_val: float | mp.mpf,
    log2_R1_sq: float | mp.mpf,
    allow_4b_imin2: bool,
    beta_in_bits: int,
    use_rns_mw01: bool = True,
    use_pool_1bit: bool = True,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> Dict[str, object]:
    """
    Evaluate 1 execution of the `Section 37` collimation core + `Section 34` `Prep` (`mode in {"proved", "conditioned_babai"}`):
      - In `mode == "proved"`, baseline `Section 34` schoolbook `Prep` (`use_rns_mw01_eff = False`) and
        `Theorem 32.16` `w = D + 1` (`0` unproved 1-bit pool reuse) are ALWAYS enforced;
        `use_rns_mw01` and `use_pool_1bit` apply strictly in `mode == "conditioned_babai"` (`[Heuristic]`).
      - Overflow-safe `mpmath.iv` log2-domain DAG supports arbitrary rank `r` (including `n = 2^{25}+`).
    """
    use_rns_mw01_eff = bool(use_rns_mw01) and (mode != "proved")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_R_eff = max(0.0, log2_R_val)
        log2_R1_eff = max(0.0, log2_R1_sq)
        if mode == "proved":
            kap = max(2, _ceil_mpf_int(_add(_iv_log2_ub(iv.mpf("3.5")), _iv_hi(iv.mpf(log2_R_eff)))))
            pool_eff = False
        elif mode == "conditioned_babai":
            log2_R_eff, log2_R1_eff = float(log2_R_eff), float(log2_R1_eff)
            kap = max(2, math.ceil(max(2.0, math.log2(2.25) + log2_R_eff) - 1e-12))
            pool_eff = bool(use_pool_1bit)
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        k_cap = min(r, max(1, k_mod2))
        min_i = 2 if (allow_4b_imin2 and k_cap == 1) else 3
        tpl_key = (mode, r, k_cap, kap, min_i == 2, pool_eff)
        tpl = _COLLIM_TPL_CACHE.get(tpl_key)
        if tpl is None:
            ell = max(1, kap - 1)
            D_mid = (r * (r - 1)) // 2
            D_top = D_mid + (1 if k_mod2 >= 1 else 0)
            mu_b = min(D_mid, k_cap * r - (k_cap * (k_cap + 1)) // 2)
            mu_c = D_mid - mu_b
            km1 = max(1, kap - 1)
            g_mul = int(28 * (r ** 3) * (km1 ** 3) + 40 * (r ** 3) * (km1 ** 2))

            if mode == "proved":
                # Branch A: `Theorem 32.16` 1-bit central series (`w = D_mid + 1`, zero unproved pool reuse):
                num_sub_1 = 1 + k_cap * (ell - 1)
                log2_pad_1 = math.ceil(_log2_int_float(max(1, 16 * num_sub_1)))
                log2_dmid1 = _iv_log2_int_ub(max(1, D_mid + 1))
                log2_cur_1 = _iv_log2_int_ub(max(1, D_top + log2_pad_1))
                if ell > 1:
                    log2_dem_mid_1 = _iv_log2_int_ub(max(1, k_cap * (D_mid + log2_pad_1)))
                    for _ in range(ell - 1):
                        log2_cur_1 = _iv_log2_sum_ub([_add(log2_cur_1, log2_dmid1), log2_dem_mid_1])
                log2_copies_1 = log2_cur_1

                # Branch B: 2-bit `Z/4Z` `Theorem 37.13` DAG (`overflow-safe log2-domain mpmath.iv`):
                uses_2bit = False
                log2_copies_best = log2_copies_1
                log2_collim_only = mp.mpf("-inf")
                if 1 <= mu_b < D_mid and kap >= min_i + 4:
                    wi_levels = list(range(min_i, kap - 3))
                    wtop_levels = list(range(min_i, kap - 2))
                    d_map: Dict[int, int] = {i: 420 for i in wi_levels}
                    d_top_map: Dict[int, int] = {j: 120 for j in wtop_levels}
                    d_base = 420
                    log2_wi_u: Dict[int, mp.mpf] = {}
                    log2_wt_u: Dict[int, mp.mpf] = {}
                    log2_u2_base: Optional[mp.mpf] = None
                    single_terms: List[mp.mpf] = []
                    log2_c2 = log2_copies_1

                    log2_dem_top = _iv_log2_int_ub(D_top + log2_pad_1)
                    log2_dem_mid = _iv_log2_int_ub(k_cap * (D_mid + log2_pad_1))

                    for _ in range(16):
                        prev_st = (dict(d_map), dict(d_top_map), d_base)
                        u2_log2: Dict[int, Optional[mp.mpf]] = {i: None for i in range(min_i, kap - 1)}
                        log2_wt_u = {}
                        single_terms = []
                        leaf_terms: List[mp.mpf] = []

                        if min_i == 2:
                            w_t2 = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (d_top_map[2] + 2) * mu_b + 3 * d_top_map[2])
                            log2_wt_u[2] = log2_dem_top
                            u2_log2[2] = _add(log2_dem_top, w_t2)
                            start_j = 3
                        else:
                            single_terms.append(log2_dem_top)
                            log2_n_u3 = _iv_log2_sum_ub([_add(log2_dem_top, log2_dmid1), log2_dem_mid])
                            w_t3 = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (d_top_map[3] + 2) * mu_b + 3 * d_top_map[3])
                            log2_wt_u[3] = log2_n_u3
                            u2_log2[3] = _add(log2_n_u3, w_t3)
                            start_j = 4

                        for j in range(start_j, kap + 1):
                            if j >= kap - 2:
                                leaf_terms.append(_add(log2_dem_mid, _mul(mp.mpf(kap - j), log2_dmid1)))
                                for pwr in range(kap - j):
                                    single_terms.append(_add(log2_dem_mid, _mul(mp.mpf(pwr), log2_dmid1)))
                            else:
                                dj = d_top_map[j]
                                w_tj = _iv_log2_int_ub(2 * mu_c + (mu_b ** 2) + (dj + 2) * mu_b + 3 * dj)
                                log2_wt_u[j] = log2_dem_mid if j not in log2_wt_u else _iv_log2_sum_ub([log2_wt_u[j], log2_dem_mid])
                                term_j = _add(log2_dem_mid, w_tj)
                                u2_log2[j] = term_j if u2_log2[j] is None else _iv_log2_sum_ub([u2_log2[j], term_j])  # type: ignore[list-item]

                        log2_wi_u = {}
                        for i in wi_levels:
                            cu = u2_log2[i]
                            if cu is not None:
                                log2_wi_u[i] = cu
                                di = d_map[i]
                                w_wi = _iv_log2_int_ub(5 * mu_c + 2 * (mu_b ** 2) + (2 * di + 4) * mu_b + 5 * di)
                                nxt_v = _add(cu, w_wi)
                                u2_log2[i + 2] = nxt_v if u2_log2[i + 2] is None else _iv_log2_sum_ub([u2_log2[i + 2], nxt_v])  # type: ignore[list-item]

                        log2_wb = _iv_log2_int_ub(2 * (mu_c + d_base) + 2)
                        base_uses_t: List[mp.mpf] = []
                        if u2_log2.get(kap - 2) is not None:
                            ue = u2_log2[kap - 2]  # type: ignore[assignment]
                            leaf_terms.append(_add(ue, log2_wb))
                            base_uses_t.append(ue)
                        if u2_log2.get(kap - 3) is not None:
                            uo = u2_log2[kap - 3]  # type: ignore[assignment]
                            single_terms.append(_add(uo, log2_wb))
                            leaf_terms.append(_add(_add(uo, log2_wb), log2_dmid1))
                            base_uses_t.append(uo)
                        log2_c2 = _iv_log2_sum_ub(leaf_terms)
                        log2_u2_base = _iv_log2_sum_ub(base_uses_t) if base_uses_t else None

                        l_src = max(1, len(log2_wi_u) + len(log2_wt_u) + (1 if base_uses_t else 0))
                        log2_lsrc = _iv_log2_int_ub(l_src)
                        for i, u_v in log2_wi_u.items():
                            d_map[i] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(u_v, mp.mpf(7)), log2_lsrc))))
                        for j, u_v in log2_wt_u.items():
                            d_top_map[j] = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(u_v, mp.mpf("6.5")), log2_lsrc))))
                        if log2_u2_base is not None:
                            d_base = max(1, _ceil_mpf_int(_mul(mp.mpf(2), _add(_add(log2_u2_base, mp.mpf(6)), log2_lsrc))))
                        if (d_map, d_top_map, d_base) == prev_st:
                            break

                    if log2_c2 < log2_copies_1:
                        uses_2bit = True
                        log2_copies_best = log2_c2
                        col_terms_iv: List[mp.mpf] = []
                        for i, u_v in log2_wi_u.items():
                            dv = d_map[i]
                            n0 = mu_c + mu_b + (mu_b + 1) * (mu_b + dv)
                            w_w = 2 * n0 + 3 * (mu_c + dv)
                            g_wi = 6 * w_w * g_mul + 4 * w_w * (16 * mu_c + 6 * mu_b) + 4 * _g_rref_reversible(mu_c, mu_c + dv) + 2 * _g_lemma_37_10(n0, mu_c, mu_b, dv)
                            col_terms_iv.append(_add(u_v, _iv_log2_int_ub(g_wi)))
                        for j, u_v in log2_wt_u.items():
                            dv = d_top_map[j]
                            n_top = mu_b + (mu_b + 1) * (mu_b + dv)
                            w_t = n_top + 2 * (mu_c + dv)
                            g_wt = 6 * w_t * g_mul + 4 * w_t * (6 * mu_c + 6 * mu_b) + 2 * _g_rref_reversible(mu_c, mu_c + dv) + _g_lemma_37_10(n_top, 0, mu_b, dv)
                            col_terms_iv.append(_add(u_v, _iv_log2_int_ub(g_wt)))
                        if log2_u2_base is not None:
                            w_b = 2 * (mu_c + d_base) + 2
                            g_wb = 4 * w_b * g_mul + 24 * w_b * mu_c + 2 * _g_rref_reversible(mu_c, mu_c + d_base)
                            col_terms_iv.append(_add(log2_u2_base, _iv_log2_int_ub(g_wb)))
                        if single_terms:
                            g_s1 = (D_mid + 1) * (4 * g_mul + 2 * D_mid) + _g_rref_reversible(D_mid, D_mid + 1)
                            col_terms_iv.append(_add(_iv_log2_sum_ub(single_terms), _iv_log2_int_ub(g_s1)))
                        if col_terms_iv:
                            log2_collim_only = _iv_log2_sum_ub(col_terms_iv)

                if not uses_2bit and ell > 1:
                    g_step = 4 * g_mul + 4 * D_mid + _g_rref_reversible(D_mid, D_mid + 1)
                    log2_collim_only = _add(log2_copies_best, _iv_log2_int_ub(g_step))

                d_prep, a2_prep, log2_nu = _solve_d_prep_fixed_point_iv(log2_copies_best, r)
                tpl = {
                    "log2_N_copy_str": str(_dyadic_decimal(log2_copies_best)),
                    "log2_collim_only_str": "-inf" if (mp.isinf(log2_collim_only) and log2_collim_only < 0) else str(_dyadic_decimal(log2_collim_only)),
                    "d_prep": d_prep,
                    "a2_prep": a2_prep,
                    "log2_nu_str": str(_dyadic_decimal(log2_nu)),
                }
            else:
                d_heur = 2
                simon_slack = 2
                log2_mult_1 = (_log2_int_float(D_mid + 2) - 1.0) if pool_eff else _log2_int_float(max(1, D_mid + 1))
                log2_cur_1_h = _log2_int_float(max(1, D_top + simon_slack))
                log2_dem_mid_1_h = _log2_int_float(max(1, k_cap * (D_mid + simon_slack)))
                for _ in range(ell - 1):
                    log2_cur_1_h = _log2_sum_float([log2_cur_1_h + log2_mult_1, log2_dem_mid_1_h])
                log2_copies_1_h = log2_cur_1_h

                log2_copies_2_h = math.inf
                log2_col_2_h = -math.inf
                if 1 <= mu_b < D_mid and kap >= min_i + 4:
                    w_wi_int = 5 * mu_c + 2 * (mu_b ** 2) + (2 * d_heur + 4) * mu_b + 5 * d_heur
                    w_top_int = 2 * mu_c + (mu_b ** 2) + (d_heur + 2) * mu_b + 3 * d_heur
                    w_base_int = 2 * (mu_c + d_heur) + 2
                    log2_w_top = _log2_int_float(w_top_int)
                    log2_w_wi = _log2_int_float(w_wi_int)
                    log2_w_base = _log2_int_float(w_base_int)
                    log2_dem_top_h = _log2_int_float(D_top + simon_slack)
                    log2_dem_mid_h = _log2_int_float(k_cap * (D_mid + simon_slack))
                    log2_u2: Dict[int, float] = {i: -math.inf for i in range(min_i, kap - 1)}
                    log2_wt_u_h: Dict[int, float] = {j: -math.inf for j in range(min_i, kap - 2)}
                    if min_i == 2:
                        log2_wt_u_h[2] = log2_dem_top_h
                        log2_u2[2] = log2_dem_top_h + log2_w_top
                        start_j = 3
                    else:
                        log2_n_u3_h = _log2_sum_float([log2_dem_top_h + log2_mult_1, log2_dem_mid_h])
                        log2_wt_u_h[3] = log2_n_u3_h
                        log2_u2[3] = log2_n_u3_h + log2_w_top
                        start_j = 4
                    sub_t: List[float] = []
                    for j in range(start_j, kap + 1):
                        if j >= kap - 2:
                            sub_t.append(log2_dem_mid_h + float(kap - j) * log2_mult_1)
                        else:
                            log2_wt_u_h[j] = _log2_sum_float([log2_wt_u_h[j], log2_dem_mid_h])
                            log2_u2[j] = _log2_sum_float([log2_u2[j], log2_dem_mid_h + log2_w_top])
                    log2_wi_u_h: Dict[int, float] = {}
                    for i in range(min_i, kap - 3):
                        log2_wi_u_h[i] = log2_u2[i]
                        if log2_u2[i] > -1e30:
                            log2_u2[i + 2] = _log2_sum_float([log2_u2[i + 2], log2_u2[i] + log2_w_wi])
                    tot_t = list(sub_t)
                    if log2_u2.get(kap - 2, -math.inf) > -1e30:
                        tot_t.append(log2_u2[kap - 2] + log2_w_base)
                    if log2_u2.get(kap - 3, -math.inf) > -1e30:
                        tot_t.append(log2_u2[kap - 3] + log2_w_base + log2_mult_1)
                    log2_copies_2_h = _log2_sum_float(tot_t)

                    n0_h = mu_c + mu_b + (mu_b + 1) * (mu_b + d_heur)
                    g_wi = 6 * w_wi_int * g_mul + 4 * w_wi_int * (16 * mu_c + 6 * mu_b) + 4 * _g_rref_reversible(mu_c, mu_c + d_heur) + 2 * _g_lemma_37_10(n0_h, mu_c, mu_b, d_heur)
                    nt_h = mu_b + (mu_b + 1) * (mu_b + d_heur)
                    g_wt = 6 * w_top_int * g_mul + 4 * w_top_int * (6 * mu_c + 6 * mu_b) + 2 * _g_rref_reversible(mu_c, mu_c + d_heur) + _g_lemma_37_10(nt_h, 0, mu_b, d_heur)
                    g_wb = 4 * w_base_int * g_mul + 24 * w_base_int * mu_c + 2 * _g_rref_reversible(mu_c, mu_c + d_heur)
                    col_t: List[float] = []
                    for _, log2_u in log2_wi_u_h.items():
                        if log2_u > -1e30:
                            col_t.append(log2_u + _log2_int_float(g_wi))
                    for _, log2_u in log2_wt_u_h.items():
                        if log2_u > -1e30:
                            col_t.append(log2_u + _log2_int_float(g_wt))
                    b_t = [v for v in (log2_u2.get(kap - 2, -math.inf), log2_u2.get(kap - 3, -math.inf)) if v > -1e30]
                    if b_t:
                        col_t.append(_log2_sum_float(b_t) + _log2_int_float(g_wb))
                    if col_t:
                        log2_col_2_h = _log2_sum_float(col_t)

                uses_2_h = log2_copies_2_h < log2_copies_1_h
                log2_c_best_h = log2_copies_2_h if uses_2_h else log2_copies_1_h
                if uses_2_h and log2_col_2_h > -1e30:
                    col_str_h = repr(log2_col_2_h)
                elif ell > 1:
                    g_step = 4 * g_mul + 4 * D_mid + _g_rref_reversible(D_mid, D_mid + 1)
                    col_str_h = repr(log2_c_best_h + _log2_int_float(g_step))
                else:
                    col_str_h = "-inf"

                a2_h = max(1.5, math.log(4.0 * float(r)) / math.pi)
                nu_h = 4 * r * math.ceil(math.log(float(max(3, r))))
                tpl = {
                    "log2_N_copy_str": repr(log2_c_best_h),
                    "log2_collim_only_str": col_str_h,
                    "d_prep": 6.0,
                    "a2_prep": a2_h,
                    "log2_nu_str": repr(_log2_int_float(nu_h)),
                }
            _COLLIM_TPL_CACHE[tpl_key] = tpl

        log2_copies_best = _read_upper(str(tpl["log2_N_copy_str"]))
        col_s = str(tpl["log2_collim_only_str"])
        log2_collim_only = mp.mpf("-inf") if col_s == "-inf" else _read_upper(col_s)
        d_prep = float(tpl["d_prep"])
        a2_prep = float(tpl["a2_prep"])
        log2_nu = _read_upper(str(tpl["log2_nu_str"]))

        if mode == "conditioned_babai" and use_rns_mw01_eff:
            log2_c_f = float(log2_copies_best)
            log2_col_f = -math.inf if col_s == "-inf" else float(log2_collim_only)
            log2_prep_f = _eval_prep_gates_rns_fast_float(
                log2_c_f, r, kap, log2_R_eff, log2_R1_eff, float(log2_nu), a2_prep, d_prep, beta_in_bits,
                log2_inv_covol_override=log2_inv_covol_override,
            )
            log2_tot_f = _log2_sum_float([log2_c_f + log2_prep_f, log2_col_f])
            return {
                "kappa": float(kap),
                "log2_N_copy": _fmt_est_float(log2_c_f, 4),
                "log2_G_total": _fmt_est_float(log2_tot_f, 4),
                "log2_G_total_schoolbook": _fmt_est_float(log2_tot_f, 4),
                "prep_rns_bits_saved_per_leaf": 0.0,
            }

        pr = eval_prep_gates_schoolbook_and_rns_iv(
            log2_copies_best,
            r,
            kap,
            _iv_hi(iv.mpf(log2_R_eff)),
            _iv_hi(iv.mpf(log2_R1_eff)),
            log2_nu,
            a2_prep,
            d_prep,
            beta_in_bits,
            log2_inv_covol_override=log2_inv_covol_override,
        )
        log2_prep_use = pr["log2_prep_rns_mw01_ub"] if use_rns_mw01_eff else pr["log2_prep_schoolbook_ub"]
        log2_gates_tot = _iv_log2_sum_ub([_add(log2_copies_best, log2_prep_use), log2_collim_only])
        log2_gates_sb = _iv_log2_sum_ub([_add(log2_copies_best, pr["log2_prep_schoolbook_ub"]), log2_collim_only])

        c_dec, c_f = _iv_ceil_dec_and_float(log2_copies_best, 4)
        g_dec, g_f = _iv_ceil_dec_and_float(log2_gates_tot, 4)
        sb_dec, sb_f = _iv_ceil_dec_and_float(log2_gates_sb, 4)
        return {
            "kappa": float(kap),
            "log2_N_copy": c_f,
            "log2_N_copy_dec": c_dec,
            "log2_G_total": g_f,
            "log2_G_total_dec": g_dec,
            "log2_G_total_schoolbook": sb_f,
            "log2_G_total_schoolbook_dec": sb_dec,
            "prep_rns_bits_saved_per_leaf": _fmt_est_float(float(pr["per_leaf_bits_saved"]), 2),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


# =============================================================================
# 3. `[YLC14]` AA, Two-Phase `Form-4b` `A_0`, & High-Level Evaluators
# =============================================================================


def _gsa_rhf(beta: int) -> float:
    """Standard Chen-Nguyen `[CN11]` root-Hermite factor `delta_beta` for `BKZ-beta`."""
    if beta < 36:
        return 1.0219 if beta <= 2 else (1.0128 + (1.0219 - 1.0128) * float(20 - min(20, beta)) / 18.0)
    b = float(beta)
    return ((b / (2.0 * math.pi * math.e)) * ((math.pi * b) ** (1.0 / b))) ** (1.0 / (2.0 * (b - 1.0)))


def _ylc_degree_certified(q_cosets: int, delta_amp: float) -> int:
    q_eff = max(16, int(q_cosets))
    ell = max(1, math.ceil(0.5 * math.sqrt(float(q_eff) / 0.75) * math.log(2.0 / delta_amp)))
    # The float estimate only seeds the search. Certify the degree by
    # enclosing cosh(acosh(1/delta)/L) * sqrt(1 - 3/(4q)).
    u = 1 / iv.mpf(str(delta_amp))
    angle = iv.log(u + iv.sqrt(u*u - 1))
    scale = iv.sqrt(1 - iv.mpf(3) / (4 * q_eff))
    for inc in range(64):
        l_cand = 2 * (ell + inc) + 1
        z = angle / l_cand
        lhs = (iv.exp(z) + iv.exp(-z)) * scale / 2
        if _iv_hi(lhs) <= 1:
            return l_cand
    raise RuntimeError("YLC Chebyshev degree search exceeded bound")


def eval_a0_short_dual_iv(
    n: int,
    *,
    beta_in_bits: int,
    mode: str,
    use_rns_mw01: bool = True,
    log2_ell0_override: Optional[int | float | mp.mpf] = None,
    phase1_only: bool = False,
    single_vector_final_round: bool = False,
    log2_inv_covol_override: Optional[float | mp.mpf] = None,
) -> Dict[str, object]:
    """
    Evaluate two-phase `Form-4b` + `[YLC14]` AA short-dual preprocessing `A_0` at rank `n`:
      - In `mode == "proved"`, baseline `Section 34` schoolbook `Prep` (`use_rns_mw01_eff = False`) is
        enforced and Phase I on `(L, 4 a_1 b)` includes the full `(4 a_1)^n` determinant scaling
        `0.5 * (log2_det_G + n * log2(4 * a_1) + n)` (`Proposition 38.1(a)` + `Proposition 7.5`),
        while `conditioned_babai` (`[Heuristic]`) models per-round basis-update normalization.
      - `log2_G_total` counts strictly elementary quantum gates; classical preprocessing
        bit operations (`40 n^5 (beta + 32)^2`) are reported separately in `classical_ops_log2_ub`.
    """
    use_rns_mw01_eff = bool(use_rns_mw01) and (mode != "proved")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        log2_ell0 = _mul(0.5, beta_in_bits) if log2_ell0_override is None else max(1.0, log2_ell0_override)
        if mode != "proved":
            log2_ell0 = float(log2_ell0)
            if log2_inv_covol_override is not None:
                log2_inv_covol_override = float(log2_inv_covol_override)
        r_glued = n + 1
        tau_I = 0.30
        c0_I = certified_dual_norm_c0_iv(n, tau_a=tau_I)
        r1_out_2b_I = c0_I["R1_on_2b"]
        r1_out_b_I = c0_I["R1_on_b"]

        c0_II = certified_dual_norm_c0_iv(n, tau_a=1.0 / 64.0)
        r1_target_2b = c0_II["R1_on_2b"]
        if phase1_only:
            polishing_II = 0
        elif iv.mpf(r1_out_2b_I).b <= (iv.sqrt(iv.mpf("2.01")) * iv.mpf(r1_target_2b)).a:
            polishing_II = 1
        else:
            polishing_II = 3

        log2_v_a0_iv = _iv_log2_ub(iv.mpf(40) * (iv.mpf(n) ** 5) * (iv.mpf(beta_in_bits + 32) ** 2))
        cl_dec, cl_f = _iv_ceil_dec_and_float(log2_v_a0_iv, 2)

        if mode == "proved":
            log2_det_G = _mul(2, log2_inv_covol_override) if log2_inv_covol_override is not None else beta_in_bits
            best_I: Optional[Tuple[mp.mpf, mp.mpf, mp.mpf, int]] = None
            for ratio_I in (2.08, 2.16, 2.28, 2.40):
                r1_sq_I = iv.mpf(str(ratio_I)) * iv.mpf(r1_out_2b_I)**2
                work_sq_I = r1_sq_I / 2
                step_bits_iv = iv.mpf("0.5") * (iv.log(iv.mpf(str(ratio_I)) / iv.mpf(2)) / iv.log(iv.mpf(2)))
                gap_bits_iv = max(mp.mpf(0), _iv_hi(iv.mpf(log2_ell0) - iv.log(iv.mpf(max(1.0, r1_out_b_I))) / iv.log(iv.mpf(2))))
                rounds_I = max(1, _ceil_mpf_int(_iv_hi(iv.mpf(gap_bits_iv) / step_bits_iv))) + 1
                tot_rnds = rounds_I + polishing_II

                # Full `(4 a_1)^n` scaling on `(L, 4 a_1 b)` (`2 a_1 >= ell_0^2 / R_{1,in,2b,I}^2`):
                gap = 2 * iv.mpf(log2_ell0) - iv.log(r1_sq_I) / iv.log(iv.mpf(2))
                log2_4a1_I = _add(3, max(0, _iv_hi(gap)))
                beta_in_I = int(beta_in_bits) + n * _ceil_mpf_int(log2_4a1_I) + 16
                log2_inv_covol_I = _mul(0.5, _add(log2_det_G, _mul(n, _add(log2_4a1_I, 1))))

                delta_4b = iv.sqrt(iv.mpf("0.998")) - iv.sqrt(iv.mpf(2)) * (1 - iv.mpf(str(tau_I)))
                q_I = max(16, 4 * _ceil_mpf_int(_iv_hi(iv.sqrt(n * work_sq_I) / (2 * delta_4b))))
                l_ylc = _ylc_degree_certified(q_I, 1e-3)
                log2_r_work_sq = _iv_log2_ub(iv.mpf(max(500, _iv_hi(work_sq_I))))
                log2_r1_work_sq = _iv_log2_ub(iv.mpf(max(1, _iv_hi(work_sq_I))))
                core_I = eval_part5_core_iv(
                    "proved", r_glued, 1,
                    log2_R_val=log2_r_work_sq,
                    log2_R1_sq=log2_r1_work_sq,
                    allow_4b_imin2=True, beta_in_bits=beta_in_I, use_rns_mw01=use_rns_mw01_eff,
                    log2_inv_covol_override=log2_inv_covol_I,
                )
                ln_tot_n = iv.log(iv.mpf(8 * n * tot_rnds))
                ln_tot_1 = iv.log(iv.mpf(8 * tot_rnds))
                samp_full = n * _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_n))
                samp_1 = _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_1))
                tot_s_I = (rounds_I - 1) * samp_full + (samp_1 if (phase1_only and single_vector_final_round) else samp_full)
                log2_m_I = _iv_log2_ub((iv.mpf(4) / iv.mpf(3)) * iv.mpf(max(1, tot_s_I)) * iv.mpf(2 * l_ylc))
                cand_g = _add(log2_m_I, _read_upper(str(core_I["log2_G_total_dec"])))
                cand_sb = _add(log2_m_I, _read_upper(str(core_I["log2_G_total_schoolbook_dec"])))
                cand_c = _add(log2_m_I, _read_upper(str(core_I["log2_N_copy_dec"])))
                if best_I is None or cand_g < best_I[0]:
                    best_I = (cand_g, cand_sb, cand_c, tot_rnds)

            _require(best_I is not None, "Phase-I optimization failed")
            g_I, sb_I, c_I, tot_rnds_f = best_I  # type: ignore[misc]
            if phase1_only:
                c_dec, c_f = _iv_ceil_dec_and_float(c_I, 2)
                g_dec, g_f = _iv_ceil_dec_and_float(g_I, 2)
                sb_dec, sb_f = _iv_ceil_dec_and_float(sb_I, 2)
                return {
                    "log2_N_copy": c_f,
                    "log2_N_copy_dec": c_dec,
                    "log2_G_total": g_f,
                    "log2_G_total_dec": g_dec,
                    "log2_G_total_schoolbook": sb_f,
                    "log2_G_total_schoolbook_dec": sb_dec,
                    "classical_ops_log2_ub": cl_f,
                    "classical_ops_log2_ub_dec": cl_dec,
                }

            target = iv.mpf(r1_target_2b)
            if polishing_II == 1:
                r1_in_II = iv.mpf(max(r1_out_2b_I, _iv_hi(target * iv.mpf("1.001"))))
            else:
                r1_in_II = iv.sqrt(iv.mpf("2.01")) * target
            q_II = max(16, 2 * _ceil_mpf_int(_iv_hi(iv.sqrt(iv.mpf(n)) * r1_in_II * 64)))
            reps_II = _ceil_mpf_int(_mul(0.5, _iv_log2_int_ub(q_II * 10**6)))
            beta_in_II = int(beta_in_bits) + n + 16
            log2_inv_covol_II = _mul(0.5, _add(log2_det_G, 2 * n))
            core_II = eval_part5_core_iv(
                "proved", r_glued, 1,
                log2_R_val=_iv_log2_ub(iv.mpf(max(64, _iv_hi(r1_in_II**2)))),
                log2_R1_sq=_iv_log2_ub(iv.mpf(max(1, _iv_hi(r1_in_II**2)))),
                allow_4b_imin2=False, beta_in_bits=beta_in_II, use_rns_mw01=use_rns_mw01_eff,
                log2_inv_covol_override=log2_inv_covol_II,
            )
            ln_tot_n_II = iv.log(iv.mpf(8 * n * tot_rnds_f))
            ln_tot_1_II = iv.log(iv.mpf(8 * tot_rnds_f))
            samp_full_II = n * _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_n_II))
            samp_1_II = _ceil_mpf_int(_iv_hi(iv.mpf(30) * ln_tot_1_II))
            s_II = (polishing_II - 1) * samp_full_II + (samp_1_II if single_vector_final_round else samp_full_II)
            log2_m_II = _iv_log2_ub((iv.mpf(4) / iv.mpf(3)) * iv.mpf(s_II * 2 * reps_II * q_II))
            tot_c_iv = _iv_log2_sum_ub([c_I, _add(log2_m_II, _read_upper(str(core_II["log2_N_copy_dec"])))])
            tot_g_iv = _iv_log2_sum_ub([g_I, _add(log2_m_II, _read_upper(str(core_II["log2_G_total_dec"])))])
            tot_sb_iv = _iv_log2_sum_ub([sb_I, _add(log2_m_II, _read_upper(str(core_II["log2_G_total_schoolbook_dec"])))])
            c_dec, c_f = _iv_ceil_dec_and_float(tot_c_iv, 2)
            g_dec, g_f = _iv_ceil_dec_and_float(tot_g_iv, 2)
            sb_dec, sb_f = _iv_ceil_dec_and_float(tot_sb_iv, 2)
            return {
                "log2_N_copy": c_f,
                "log2_N_copy_dec": c_dec,
                "log2_G_total": g_f,
                "log2_G_total_dec": g_dec,
                "log2_G_total_schoolbook": sb_f,
                "log2_G_total_schoolbook_dec": sb_dec,
                "classical_ops_log2_ub": cl_f,
                "classical_ops_log2_ub_dec": cl_dec,
            }

        # `mode == "conditioned_babai"` (`[Heuristic]`):
        ratio_h = 2.20
        r1_work_h = math.sqrt(ratio_h / 2.0) * r1_out_2b_I
        rounds_h = max(1, math.ceil(max(0.0, log2_ell0 - math.log2(max(1.0, r1_out_b_I))) / (0.5 * math.log2(ratio_h / 2.0)))) + 1
        tot_rnds_h = rounds_h + polishing_II
        q_bern_I = max(16.0, 4.0 * math.ceil(1.6 * r1_work_h * math.sqrt(math.log(float(n) + 16.0))))
        l_ylc_h = float(2 * math.ceil(0.5 * math.sqrt(q_bern_I / 0.75) * math.log(2.0 / 1e-3)) + 1)
        core_I_h = eval_part5_core_iv(
            "conditioned_babai", r_glued, 1,
            log2_R_val=math.log2(max(1.0, r1_work_h * r1_work_h)),
            log2_R1_sq=math.log2(max(1.0, r1_work_h * r1_work_h)),
            allow_4b_imin2=True, beta_in_bits=beta_in_bits, use_rns_mw01=use_rns_mw01_eff,
            log2_inv_covol_override=log2_inv_covol_override,
        )
        ln_h_n = math.log(8.0) + _log2_int_float(n * tot_rnds_h) * math.log(2.0)
        ln_h_1 = math.log(8.0) + _log2_int_float(tot_rnds_h) * math.log(2.0)
        samp_h = n * math.ceil(3.0 * ln_h_n)
        samp_h1 = math.ceil(3.0 * ln_h_1)
        tot_s_h = (rounds_h - 1) * samp_h + (samp_h1 if (phase1_only and single_vector_final_round) else samp_h)
        log2_m_h = math.log2(8.0 / 3.0) + _log2_int_float(max(1, tot_s_h)) + math.log2(l_ylc_h)
        if phase1_only:
            g_val_h = _fmt_est_float(log2_m_h + float(core_I_h["log2_G_total"]), 2)
            return {
                "log2_N_copy": _fmt_est_float(log2_m_h + float(core_I_h["log2_N_copy"]), 2),
                "log2_G_total": g_val_h,
                "log2_G_total_schoolbook": g_val_h,
                "classical_ops_log2_ub": cl_f,
                "classical_ops_log2_ub_dec": cl_dec,
            }
        r1_in_II_h = max(r1_out_2b_I, r1_target_2b * 1.001)
        q_bern_II = max(16.0, 2.0 * math.ceil(64.0 * r1_in_II_h * math.sqrt(math.log(float(n) + 16.0))))
        reps_h_II = math.ceil(0.5 * math.log2(q_bern_II / 1e-6))
        core_II_h = eval_part5_core_iv(
            "conditioned_babai", r_glued, 1,
            log2_R_val=math.log2(max(64.0, r1_in_II_h * r1_in_II_h)),
            log2_R1_sq=math.log2(max(1.0, r1_in_II_h * r1_in_II_h)),
            allow_4b_imin2=False, beta_in_bits=beta_in_bits, use_rns_mw01=use_rns_mw01_eff,
            log2_inv_covol_override=log2_inv_covol_override,
        )
        s_II_h = (polishing_II - 1) * samp_h + (samp_h1 if single_vector_final_round else samp_h)
        log2_mII_h = math.log2(8.0 / 3.0) + _log2_int_float(max(1, s_II_h)) + math.log2(q_bern_II * float(reps_h_II))
        g_tot_h = _fmt_est_float(_log2_sum_float([log2_m_h + float(core_I_h["log2_G_total"]), log2_mII_h + float(core_II_h["log2_G_total"])]), 2)
        return {
            "log2_N_copy": _fmt_est_float(_log2_sum_float([log2_m_h + float(core_I_h["log2_N_copy"]), log2_mII_h + float(core_II_h["log2_N_copy"])]), 2),
            "log2_G_total": g_tot_h,
            "log2_G_total_schoolbook": g_tot_h,
            "classical_ops_log2_ub": cl_f,
            "classical_ops_log2_ub_dec": cl_dec,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


@lru_cache(maxsize=128)
def evaluate_unit_svp_from_scratch(
    n: int,
    k_mod2: int = 1,
    *,
    beta_in_bits: Optional[int] = None,
) -> Dict[str, object]:
    """Zero-table first-principles `Unit-SVP` (`and Z-LIP when k_mod2 == n`) evaluator for any `n >= 16` (`including n = 2^{25}+`)."""
    _require(n >= 16, f"n must be >= 16, got {n}")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        b_in = (2 * n * n) if beta_in_bits is None else max(2 * n, int(beta_in_bits))
        c0 = certified_dual_norm_c0_iv(n, tau_a=1.0 / 64.0)
        log2_R = _iv_log2_ub(iv.mpf(max(1.0, c0["R1_on_b"]))**2)

        a0_prv = eval_a0_short_dual_iv(n, beta_in_bits=b_in, mode="proved", use_rns_mw01=True)
        a0_prv_sb = eval_a0_short_dual_iv(n, beta_in_bits=b_in, mode="proved", use_rns_mw01=False)
        a0_ht = eval_a0_short_dual_iv(n, beta_in_bits=b_in, mode="conditioned_babai", use_rns_mw01=True)

        on_prv = eval_part5_core_iv(
            "proved", n, k_mod2, log2_R_val=log2_R, log2_R1_sq=log2_R, allow_4b_imin2=False, beta_in_bits=b_in, use_rns_mw01=True
        )
        on_prv_sb = eval_part5_core_iv(
            "proved", n, k_mod2, log2_R_val=log2_R, log2_R1_sq=log2_R, allow_4b_imin2=False, beta_in_bits=b_in, use_rns_mw01=False
        )
        on_ht = eval_part5_core_iv(
            "conditioned_babai", n, k_mod2, log2_R_val=log2_R, log2_R1_sq=log2_R, allow_4b_imin2=False, beta_in_bits=b_in, use_rns_mw01=True
        )

        on_prv_c_dec, on_prv_c_f = _iv_ceil_dec_and_float(_read_upper(str(on_prv["log2_N_copy_dec"])), 2)
        on_prv_g_dec, on_prv_g_f = _iv_ceil_dec_and_float(_read_upper(str(on_prv["log2_G_total_dec"])), 2)
        e2e_prv_g_dec, e2e_prv_g = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([str(on_prv["log2_G_total_dec"]), str(a0_prv["log2_G_total_dec"])]), 2
        )
        e2e_prv_c_dec, e2e_prv_c = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([str(on_prv["log2_N_copy_dec"]), str(a0_prv["log2_N_copy_dec"])]), 2
        )
        e2e_prv_sb_dec, e2e_prv_sb_g = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([str(on_prv_sb["log2_G_total_dec"]), str(a0_prv_sb["log2_G_total_dec"])]), 2
        )
        e2e_ht_g = _fmt_est_float(_log2_sum_float([float(on_ht["log2_G_total"]), float(a0_ht["log2_G_total"])]), 2)
        e2e_ht_c = _fmt_est_float(_log2_sum_float([float(on_ht["log2_N_copy"]), float(a0_ht["log2_N_copy"])]), 2)

        # `[BN24]`-admissible hybrid search over `45 <= beta <= min((n // 2) - 1, bv_cap)` (`8n` tours):
        best_hyb_g = e2e_ht_g
        best_hyb_c = e2e_ht_c
        best_b_g = 0
        best_b_c = 0
        log2_8n = math.log2(8.0) + _log2_int_float(n)
        # Sieve term alone is `0.257 * bv + log2(8n)`, so `bv > ceil(e2e_ht_g / 0.257)` cannot beat pure-quantum `e2e_ht_g`:
        bv_sieve_cap = int(math.ceil(e2e_ht_g / 0.257)) + 16
        b_hi = min((n // 2) - 1, bv_sieve_cap)
        # Also ensure `2 * log2_r1 <= 80` so `kap` stays moderate (`for tiny bv on huge n = 2^{25}, collimation >> e2e_ht_g`):
        b_lo = 45
        if n > 8192:
            # `2 * (n / (2 * bv)) * log2(bv / (2 pi e)) <= 80` => `bv >= n * log2(...) / 80`:
            b_lo = max(45, int(float(n) * 1.4 / 80.0))
        if b_hi >= b_lo:
            stride = max(1, (b_hi - b_lo) // 160)
            coarse_pts = list(range(b_lo, b_hi + 1, stride)) + [b_hi]
            best_cg = math.inf
            best_cc = math.inf
            best_cb_g = b_lo
            best_cb_c = b_lo
            raw_best_g = _log2_sum_float([float(on_ht["log2_G_total"]), float(a0_ht["log2_G_total"])])
            raw_best_c = _log2_sum_float([float(on_ht["log2_N_copy"]), float(a0_ht["log2_N_copy"])])
            for bv in coarse_pts:
                log2_r1 = (float(n) / (2.0 * float(bv))) * math.log2(float(bv) / (2.0 * math.pi * math.e))
                if 2.0 * log2_r1 > 96.0:
                    continue
                c_ht = eval_part5_core_iv(
                    "conditioned_babai", n, k_mod2, log2_R_val=max(0.0, 2.0 * log2_r1), log2_R1_sq=max(0.0, 2.0 * log2_r1),
                    allow_4b_imin2=False, beta_in_bits=b_in, use_rns_mw01=True,
                )
                sieve_tour = 0.257 * float(bv) + log2_8n
                tg = _log2_sum_float([sieve_tour, float(c_ht["log2_G_total"])])
                tc = _log2_sum_float([sieve_tour, float(c_ht["log2_N_copy"])])
                if tg < best_cg:
                    best_cg, best_cb_g = tg, bv
                if tc < best_cc:
                    best_cc, best_cb_c = tc, bv
            fine_pts = sorted(
                set(range(max(b_lo, best_cb_g - stride), min(b_hi, best_cb_g + stride) + 1))
                | set(range(max(b_lo, best_cb_c - stride), min(b_hi, best_cb_c + stride) + 1))
            )
            for bv in fine_pts:
                log2_r1 = (float(n) / (2.0 * float(bv))) * math.log2(float(bv) / (2.0 * math.pi * math.e))
                if 2.0 * log2_r1 > 96.0:
                    continue
                c_ht = eval_part5_core_iv(
                    "conditioned_babai", n, k_mod2, log2_R_val=max(0.0, 2.0 * log2_r1), log2_R1_sq=max(0.0, 2.0 * log2_r1),
                    allow_4b_imin2=False, beta_in_bits=b_in, use_rns_mw01=True,
                )
                sieve_tour = 0.257 * float(bv) + log2_8n
                tg = _log2_sum_float([sieve_tour, float(c_ht["log2_G_total"])])
                tc = _log2_sum_float([sieve_tour, float(c_ht["log2_N_copy"])])
                if tg < raw_best_g:
                    raw_best_g, best_b_g = tg, bv
                    best_hyb_g = _fmt_est_float(tg, 2)
                if tc < raw_best_c:
                    raw_best_c, best_b_c = tc, bv
                    best_hyb_c = _fmt_est_float(tc, 2)

        return {
            "n": float(n),
            "k_mod2": float(k_mod2),
            "online_kappa": float(on_prv["kappa"]),  # type: ignore[arg-type]
            "proved_online_copies_le": on_prv_c_f,
            "proved_online_copies_le_dec": on_prv_c_dec,
            "proved_online_gates_le": on_prv_g_f,
            "proved_online_gates_le_dec": on_prv_g_dec,
            "proved_e2e_copies_le": e2e_prv_c,
            "proved_e2e_copies_le_dec": e2e_prv_c_dec,
            "proved_e2e_gates_le": e2e_prv_g,
            "proved_e2e_gates_le_dec": e2e_prv_g_dec,
            "proved_e2e_gates_schoolbook_le": e2e_prv_sb_g,
            "proved_e2e_gates_schoolbook_le_dec": e2e_prv_sb_dec,
            "classical_ops_log2_ub": float(a0_prv["classical_ops_log2_ub"]),  # type: ignore[arg-type]
            "classical_ops_log2_ub_dec": str(a0_prv["classical_ops_log2_ub_dec"]),
            "prep_rns_mw01_leaf_bits_saved": float(on_prv["prep_rns_bits_saved_per_leaf"]),  # type: ignore[arg-type]
            "heur_pure_q_copies": e2e_ht_c,
            "heur_pure_q_gates": e2e_ht_g,
            "heur_bn24_hybrid_copies": best_hyb_c,
            "heur_bn24_hybrid_gates": best_hyb_g,
            "bn24_hybrid_beta_star_gates": float(best_b_g),
            "bn24_hybrid_beta_star_copies": float(best_b_c),
            "bkz_proxy_rank_n_cl21_0257n": _fmt_est_float(0.257 * float(n), 2),
            "bkz_proxy_rank_n_cls_0292n": _fmt_est_float(0.292 * float(n), 2),
            "bn24_half_rank_proxy_cl21_01285n": _fmt_est_float(0.1285 * float(n), 2),
            "bn24_half_rank_tour_proxy_cl21": _fmt_est_float(0.1285 * float(n) + log2_8n, 2),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


@lru_cache(maxsize=128)
def evaluate_dual_dgs_from_scratch(
    n: int,
    *,
    eps_tv: float = 0.25,
    beta_in_bits: Optional[int] = None,
) -> Dict[str, object]:
    """Zero-table first-principles `Dual DGS` evaluator (`Proposition 38.2(a)` `tau=1/2` & `Corollary 38.4` `tau=0`)."""
    _require(n >= 16 and 0.0 < eps_tv < 1.0, f"Invalid Dual DGS parameters n={n}, eps_tv={eps_tv}")
    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        b_in = (2 * n * n) if beta_in_bits is None else max(2 * n, int(beta_in_bits))
        c0 = certified_dual_norm_c0_iv(n, tau_a=1.0 / 64.0)
        r1_2b = c0["R1_on_2b"]
        r1_4b = r1_2b / math.sqrt(2.0)

        q_c = max(16, 4 * _ceil_mpf_int(_iv_hi(iv.sqrt(iv.mpf(n) / 2) * iv.mpf(r1_2b) / (2 * (iv.sqrt(iv.mpf("0.998")) - iv.sqrt(iv.mpf("0.5")))))))
        l_ylc = _ylc_degree_certified(q_c, eps_tv / 16.0)
        core_prv = eval_part5_core_iv(
            "proved", n + 1, 1,
            log2_R_val=_iv_log2_ub(iv.mpf(max(4.0, _iv_hi(iv.mpf(r1_2b)**2 / 2)))),
            log2_R1_sq=_iv_log2_ub(iv.mpf(max(1.0, _iv_hi(iv.mpf(r1_2b)**2 / 2)))),
            allow_4b_imin2=True, beta_in_bits=b_in, use_rns_mw01=True,
        )
        a0_prv = eval_a0_short_dual_iv(n, beta_in_bits=b_in, mode="proved", use_rns_mw01=True)
        log2_call_prv = _iv_log2_ub(iv.mpf(2 * l_ylc))
        on_prv_c_iv = _add(log2_call_prv, _read_upper(str(core_prv["log2_N_copy_dec"])))
        on_prv_g_iv = _add(log2_call_prv, _read_upper(str(core_prv["log2_G_total_dec"])))
        on_prv_c_dec, on_prv_c = _iv_ceil_dec_and_float(on_prv_c_iv, 2)
        on_prv_g_dec, on_prv_g = _iv_ceil_dec_and_float(on_prv_g_iv, 2)
        e2e_prv_c_dec, e2e_prv_c = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([on_prv_c_iv, _read_upper(str(a0_prv["log2_N_copy_dec"]))]), 2
        )
        e2e_prv_g_dec, e2e_prv_g = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([on_prv_g_iv, _read_upper(str(a0_prv["log2_G_total_dec"]))]), 2
        )

        # Literal `Corollary 38.4` (`tau = 0` on `2b`, `2n + 1` shifts, `min_i = 3`):
        q_tau0 = (2 * n + 1) * max(16, 2 * _ceil_mpf_int(_iv_hi(10 * n * iv.sqrt(iv.mpf(n)) * iv.mpf(r1_2b))))
        t_rep0 = _ceil_mpf_int(_mul(0.5, _iv_log2_ub(iv.mpf(256 * q_tau0) / iv.mpf(eps_tv)**2)))
        core_tau0 = eval_part5_core_iv(
            "proved", n + 1, 1,
            log2_R_val=_iv_log2_ub(iv.mpf(max(10.0 * float(n), _iv_hi(iv.mpf(r1_2b)**2)))),
            log2_R1_sq=_iv_log2_ub(iv.mpf(max(1.0, _iv_hi(iv.mpf(r1_2b)**2)))),
            allow_4b_imin2=False, beta_in_bits=b_in, use_rns_mw01=True,
        )
        on_tau0_dec, on_tau0_g = _iv_ceil_dec_and_float(
            _add(_iv_log2_ub(iv.mpf(2 * t_rep0 * q_tau0)), _read_upper(str(core_tau0["log2_G_total_dec"]))), 2
        )

        # Heuristic pure-quantum & unrestricted (`45 <= beta < n`) hybrid `BKZ`:
        a0_ht = eval_a0_short_dual_iv(n, beta_in_bits=b_in, mode="conditioned_babai", use_rns_mw01=True)
        q_hb_p = max(16.0, 4.0 * math.ceil(1.6 * r1_4b * math.sqrt(math.log(float(n) + 16.0))))
        l_hb_p = 2 * math.ceil(0.5 * math.sqrt(q_hb_p / 0.75) * math.log(2.0 / (eps_tv / 16.0))) + 1
        core_ht = eval_part5_core_iv(
            "conditioned_babai", n + 1, 1,
            log2_R_val=math.log2(max(4.0, r1_4b * r1_4b)),
            log2_R1_sq=math.log2(max(1.0, r1_4b * r1_4b)),
            allow_4b_imin2=True, beta_in_bits=b_in, use_rns_mw01=True,
        )
        on_ht_c = _fmt_est_float(math.log2(2.0 * float(l_hb_p)) + float(core_ht["log2_N_copy"]), 2)
        on_ht_g = _fmt_est_float(math.log2(2.0 * float(l_hb_p)) + float(core_ht["log2_G_total"]), 2)
        e2e_ht_c = _fmt_est_float(_log2_sum_float([on_ht_c, float(a0_ht["log2_N_copy"])]), 2)
        e2e_ht_g = _fmt_est_float(_log2_sum_float([on_ht_g, float(a0_ht["log2_G_total"])]), 2)

        best_hyb_g = e2e_ht_g
        best_hyb_c = e2e_ht_c
        best_b = 0
        log2_8n = math.log2(8.0) + _log2_int_float(n)
        bv_sieve_cap = int(math.ceil(e2e_ht_g / 0.257)) + 16
        b_hi = min(n - 1, bv_sieve_cap)
        b_lo = 45 if n <= 8192 else max(45, int(float(n) * 1.4 / 80.0))
        if b_hi >= b_lo:
            stride = max(1, (b_hi - b_lo) // 160)
            pts = list(range(b_lo, b_hi + 1, stride)) + [b_hi]
            best_cb = b_lo
            best_cg = math.inf
            for bv in pts:
                log2_r4b_b = float(n - 1) * math.log2(_gsa_rhf(bv)) - 1.0
                if 2.0 * log2_r4b_b > 96.0:
                    continue
                r4b_b = 2.0 ** max(-20.0, log2_r4b_b)
                q_hb = max(16.0, 4.0 * math.ceil(1.6 * r4b_b * math.sqrt(math.log(float(n) + 16.0))))
                l_hb = 2 * math.ceil(0.5 * math.sqrt(q_hb / 0.75) * math.log(2.0 / (eps_tv / 16.0))) + 1
                c_ht = eval_part5_core_iv(
                    "conditioned_babai", n + 1, 1,
                    log2_R_val=max(2.0, 2.0 * log2_r4b_b),
                    log2_R1_sq=max(0.0, 2.0 * log2_r4b_b),
                    allow_4b_imin2=True, beta_in_bits=b_in, use_rns_mw01=True,
                )
                a1_g = math.log2(2.0 * float(l_hb)) + float(c_ht["log2_G_total"])
                tg = _log2_sum_float([0.257 * float(bv) + log2_8n, a1_g])
                if tg < best_cg:
                    best_cg, best_cb = tg, bv
            for bv in range(max(b_lo, best_cb - stride), min(b_hi, best_cb + stride) + 1):
                log2_r4b_b = float(n - 1) * math.log2(_gsa_rhf(bv)) - 1.0
                if 2.0 * log2_r4b_b > 96.0:
                    continue
                r4b_b = 2.0 ** max(-20.0, log2_r4b_b)
                q_hb = max(16.0, 4.0 * math.ceil(1.6 * r4b_b * math.sqrt(math.log(float(n) + 16.0))))
                l_hb = 2 * math.ceil(0.5 * math.sqrt(q_hb / 0.75) * math.log(2.0 / (eps_tv / 16.0))) + 1
                c_ht = eval_part5_core_iv(
                    "conditioned_babai", n + 1, 1,
                    log2_R_val=max(2.0, 2.0 * log2_r4b_b),
                    log2_R1_sq=max(0.0, 2.0 * log2_r4b_b),
                    allow_4b_imin2=True, beta_in_bits=b_in, use_rns_mw01=True,
                )
                a1_g = math.log2(2.0 * float(l_hb)) + float(c_ht["log2_G_total"])
                a1_c = math.log2(2.0 * float(l_hb)) + float(c_ht["log2_N_copy"])
                sieve_tour = 0.257 * float(bv) + log2_8n
                tg = _log2_sum_float([sieve_tour, a1_g])
                if tg < best_hyb_g:
                    best_hyb_g = _fmt_est_float(tg, 2)
                    best_hyb_c = _fmt_est_float(_log2_sum_float([sieve_tour, a1_c]), 2)
                    best_b = bv

        return {
            "n": float(n),
            "tau_half_proved_online_copies_le": on_prv_c,
            "tau_half_proved_online_copies_le_dec": on_prv_c_dec,
            "tau_half_proved_online_gates_le": on_prv_g,
            "tau_half_proved_online_gates_le_dec": on_prv_g_dec,
            "tau_half_proved_e2e_copies_le": e2e_prv_c,
            "tau_half_proved_e2e_copies_le_dec": e2e_prv_c_dec,
            "tau_half_proved_e2e_gates_le": e2e_prv_g,
            "tau_half_proved_e2e_gates_le_dec": e2e_prv_g_dec,
            "cor38_4_tau0_proved_online_gates_le": on_tau0_g,
            "cor38_4_tau0_proved_online_gates_le_dec": on_tau0_dec,
            "classical_ops_log2_ub": float(a0_prv["classical_ops_log2_ub"]),  # type: ignore[arg-type]
            "classical_ops_log2_ub_dec": str(a0_prv["classical_ops_log2_ub_dec"]),
            "tau_half_heuristic_online_copies": on_ht_c,
            "tau_half_heuristic_online_gates": on_ht_g,
            "tau_half_heuristic_pure_q_e2e_copies": e2e_ht_c,
            "tau_half_heuristic_pure_q_e2e_gates": e2e_ht_g,
            "tau_half_heuristic_hybrid_e2e_copies": best_hyb_c,
            "tau_half_heuristic_hybrid_e2e_gates": best_hyb_g,
            "hybrid_beta_star": float(best_b),
            "bkz_proxy_rank_n_cl21_0257n": _fmt_est_float(0.257 * float(n), 2),
            "bkz_proxy_rank_n_cls_0292n": _fmt_est_float(0.292 * float(n), 2),
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


@lru_cache(maxsize=128)
def evaluate_ideal_svp_from_scratch(
    n: int,
    *,
    field_type: str = "cyclotomic_power_of_two",
    k_conj: int = 1,
    d_c: int = 2,
    rd_K: Optional[float] = None,
    single_vector: bool = True,
) -> Dict[str, object]:
    """
    Zero-table first-principles `Theorem 26.3 / 38.5` tensor-free `Ideal-SVP` evaluator for arbitrary
    `(n >= 16, k_conj >= 1, d_c in {1, 2}, rd_K)`:
      - Uses exact rational polynomial-time `[LLL82]` (`delta = 3/4`) reduction + dyadic norm
        scaling `Nm(I)^{1/n} in [1, 2)` (`NOT heuristic [NS09]`), exact Euclidean trace-dual isometry
        `<J_R(z), w>_{||.||} = Tr_{K/Q}(z w)` (`covol_{||.||}(I^vee) = |disc(O_K)|^{-1/2} Nm(I)^{-1}`),
        exact primal Gram bit-length `n(n - 1) + n * ceil(log_2(12 k n A_K rd_K^2))`, and exact `[LLL82]`
        dual-basis bound `||e_i^#||_{b_theta} <= n (3 / sqrt(2))^{n - 1}` for `X_0 = (e_i^#)` in `Proposition 7.5`.
    """
    _require(n >= 16 and k_conj >= 1 and d_c in (1, 2), f"Invalid Ideal-SVP params n={n}, k={k_conj}, d_c={d_c}")
    m_inner = max(1, n // d_c)
    rd_eff = (float(n) if field_type == "cyclotomic_power_of_two" else 2.0) if rd_K is None else max(1.0, float(rd_K))
    log2_d60 = math.log2(_gsa_rhf(60))

    old_iv_dps, old_mp_dps = iv.dps, mp.dps
    iv.dps = max(60, old_iv_dps)
    mp.dps = max(60, old_mp_dps)
    try:
        ln2 = iv.log(iv.mpf(2))
        z_iv = iv.mpf(k_conj) + iv.log(iv.mpf(2 * n)) / ln2
        rat_l302 = iv.mpf(8193) / iv.mpf(8191)
        c_raw = (iv.mpf(1) + iv.sqrt(iv.mpf(2) * iv.log(iv.mpf(16 * max(16, m_inner) * k_conj) * rat_l302))) / iv.sqrt(iv.mpf(2) * iv.pi)
        c2_iv = c_raw / iv.sqrt(z_iv)
        sigma_n = ((iv.sqrt(iv.mpf(2 * n)) + iv.sqrt(iv.mpf(16) * iv.log(iv.mpf(128 * k_conj)))) ** 2) / (iv.mpf(2) * iv.pi)
        b_mult = iv.mpf(48) if k_conj == 1 else (iv.mpf(3072) / iv.mpf(49))
        b_tight = b_mult * (c_raw ** 2) * sigma_n

        # Exact `Proposition 30.4` inner depth `j_1`: `(2^m m^2)^{2^{-j_1}} <= 2 <=> m + 2 log_2 m <= 2^{j_1}`:
        j1_prv = max(2, _ceil_mpf_int(_iv_log2_ub(iv.mpf(max(2, m_inner)) + iv.mpf(2) * (iv.log(iv.mpf(max(2, m_inner))) / ln2))))
        j1_b60 = max(1, math.ceil(math.log2(max(2.0, 2.0 * float(max(1, m_inner - 1)) * log2_d60 + 2.0 * _log2_int_float(max(2, m_inner))))))
        g_exp = iv.mpf(2) ** (-j1_prv)
        log2_ratio = iv.mpf(max(0, m_inner - 1)) + iv.mpf(2) * (iv.log(iv.mpf(max(1, m_inner))) / ln2) - (iv.log(b_tight) / ln2)
        t_mult = b_tight * (iv.mpf(2) ** (g_exp * log2_ratio))

        # Exact `[LLL82]` (`delta = 3/4`) Gram bit-length & dual-basis norm `(3 / sqrt(2))^{r - 1} * r`:
        rd_iv = iv.mpf(rd_eff)
        log2_12_k_n_ak_rd2 = max(
            2,
            _ceil_mpf_int(_iv_log2_ub(iv.mpf(12 * k_conj * n) * b_tight * (rd_iv ** 2))),
        )
        beta_lll_outer = n * (n - 1) + n * log2_12_k_n_ak_rd2
        log2_inv_covol_outer = _iv_hi(iv.mpf("0.5") * iv.mpf(n) * (iv.log(iv.mpf(12 * k_conj) * b_tight * rd_iv) / ln2)
        )
        beta_lll_inner = m_inner * max(0, m_inner - 1) + m_inner * log2_12_k_n_ak_rd2

        slope_lll_dual_iv = iv.log(iv.mpf(3)) / ln2 - iv.mpf("0.5")  # log_2(3 / sqrt(2))
        log2_lll_m = _iv_hi(iv.mpf(max(0, m_inner - 1)) * slope_lll_dual_iv + iv.log(iv.mpf(max(2, m_inner))) / ln2)
        log2_lll_n = _iv_hi(iv.mpf(n - 1) * slope_lll_dual_iv + iv.log(iv.mpf(n)) / ln2)
        log2_b60_m = max(1.0, float(max(1, m_inner - 1)) * log2_d60)
        log2_b60_n = max(1.0, float(n - 1) * log2_d60)

        # 1. Inner `Algorithm 30.3` squaring tree:
        n_nodes_prv = sum(k_conj ** idx for idx in range(j1_prv))
        n_nodes_h = sum(k_conj ** idx for idx in range(j1_b60))
        m_eval = max(16, m_inner)
        in_a0_p = eval_a0_short_dual_iv(m_eval, beta_in_bits=beta_lll_inner, mode="proved", log2_ell0_override=log2_lll_m)
        in_dgs_p = evaluate_dual_dgs_from_scratch(m_eval, eps_tv=min(0.25, 1.0 / (16.0 * float(k_conj))), beta_in_bits=beta_lll_inner)
        log2_node_mult_p = _iv_log2_ub(iv.mpf(2 * k_conj * n_nodes_prv))
        log2_inner_g_p = _add(_iv_log2_sum_ub([str(in_a0_p["log2_G_total_dec"]), str(in_dgs_p["tau_half_proved_online_gates_le_dec"])]), log2_node_mult_p)
        log2_inner_c_p = _add(_iv_log2_sum_ub([str(in_a0_p["log2_N_copy_dec"]), str(in_dgs_p["tau_half_proved_online_copies_le_dec"])]), log2_node_mult_p)

        in_a0_h = eval_a0_short_dual_iv(m_eval, beta_in_bits=beta_lll_inner, mode="conditioned_babai", log2_ell0_override=log2_b60_m)
        log2_node_mult_h = _log2_int_float(max(1, k_conj * n_nodes_h))
        log2_inner_g_h = _log2_sum_float([float(in_a0_h["log2_G_total"]), float(in_dgs_p["tau_half_heuristic_online_gates"])]) + log2_node_mult_h
        log2_inner_c_h = _log2_sum_float([float(in_a0_h["log2_N_copy"]), float(in_dgs_p["tau_half_heuristic_online_copies"])]) + log2_node_mult_h

        # 2. Outer rank-`n` extraction:
        out_a0_p = eval_a0_short_dual_iv(
            n, beta_in_bits=beta_lll_outer, mode="proved", log2_ell0_override=log2_lll_n,
            phase1_only=(k_conj == 1), single_vector_final_round=(k_conj == 1 and single_vector),
            log2_inv_covol_override=log2_inv_covol_outer,
        )
        out_a0_p_raw8n3 = eval_a0_short_dual_iv(
            n, beta_in_bits=8 * (n ** 3), mode="proved", use_rns_mw01=False, log2_ell0_override=4 * n**3,
            phase1_only=(k_conj == 1), single_vector_final_round=(k_conj == 1 and single_vector),
        )
        out_a0_h = eval_a0_short_dual_iv(
            n, beta_in_bits=beta_lll_outer, mode="conditioned_babai", log2_ell0_override=log2_b60_n,
            phase1_only=(k_conj == 1), single_vector_final_round=(k_conj == 1 and single_vector),
            log2_inv_covol_override=log2_inv_covol_outer,
        )
        if k_conj == 1:
            log2_out_g_p = _read_upper(str(out_a0_p["log2_G_total_dec"]))
            log2_out_c_p = _read_upper(str(out_a0_p["log2_N_copy_dec"]))
            log2_out_g_h = float(out_a0_h["log2_G_total"])
            log2_out_c_h = float(out_a0_h["log2_N_copy"])
        else:
            out_dgs = evaluate_dual_dgs_from_scratch(n, eps_tv=0.125, beta_in_bits=beta_lll_outer)
            n_s_p = 2 if single_vector else (3 * n * math.ceil(_log2_int_float(2 * n)))
            log2_ns_iv = _iv_log2_int_ub(n_s_p)
            log2_out_g_p = _iv_log2_sum_ub([str(out_a0_p["log2_G_total_dec"]), _add(log2_ns_iv, _read_upper(str(out_dgs["tau_half_proved_online_gates_le_dec"])))])
            log2_out_c_p = _iv_log2_sum_ub([str(out_a0_p["log2_N_copy_dec"]), _add(log2_ns_iv, _read_upper(str(out_dgs["tau_half_proved_online_copies_le_dec"])))])
            log2_out_g_h = _log2_sum_float([float(out_a0_h["log2_G_total"]), _log2_int_float(n_s_p) + float(out_dgs["tau_half_heuristic_online_gates"])])
            log2_out_c_h = _log2_sum_float([float(out_a0_h["log2_N_copy"]), _log2_int_float(n_s_p) + float(out_dgs["tau_half_heuristic_online_copies"])])

        tot_g_p_dec, tot_g_p = _iv_ceil_dec_and_float(_iv_log2_sum_ub([log2_inner_g_p, log2_out_g_p]), 2)
        tot_c_p_dec, tot_c_p = _iv_ceil_dec_and_float(_iv_log2_sum_ub([log2_inner_c_p, log2_out_c_p]), 2)
        tot_g_raw_dec, tot_g_p_raw = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([log2_inner_g_p, str(out_a0_p_raw8n3["log2_G_total_schoolbook_dec"])]), 2
        )
        tot_g_h = _fmt_est_float(_log2_sum_float([log2_inner_g_h, log2_out_g_h]), 2)
        tot_c_h = _fmt_est_float(_log2_sum_float([log2_inner_c_h, log2_out_c_h]), 2)

        # Classical `[LLL82]` preprocessing operations (`inner tree + outer`):
        cl_tot_dec, cl_tot_f = _iv_ceil_dec_and_float(
            _iv_log2_sum_ub([
                _add(_read_upper(str(in_a0_p["classical_ops_log2_ub_dec"])), log2_node_mult_p),
                _read_upper(str(out_a0_p["classical_ops_log2_ub_dec"])),
            ]),
            2,
        )

        # Concrete Hermite approximation factors `||y||_K / covol(I)^{1/n}`:
        c0_I = certified_dual_norm_c0_iv(n, tau_a=0.30)
        if k_conj == 1:
            pref_prv = _iv_hi(iv.sqrt((iv.mpf(4) / iv.mpf(3)) * t_mult) * iv.mpf(str(c0_I["R1_on_b"])) * iv.sqrt(rd_iv))
            herm_prv_dec, log2_herm_prv = _iv_ceil_dec_and_float(_iv_log2_ub(iv.mpf(pref_prv)), 2)
        else:
            sn_sq_int = _ceil_mpf_int(_iv_hi((iv.mpf(2) / iv.pi) * ((iv.sqrt(iv.mpf(n)) + iv.sqrt(iv.mpf(17))) ** 2)))
            pref_prv = _iv_hi(iv.sqrt(iv.mpf(6 * n * sn_sq_int) * t_mult * rd_iv))
            herm_prv_dec, log2_herm_prv = _iv_ceil_dec_and_float(_iv_log2_ub(iv.mpf(pref_prv)), 2)

        c_dev_h = (float(k_conj) + 2.0 * math.log(2.0 * float(max(2, m_inner)))) / (2.0 * math.pi)
        b_heur = 12.0 * c_dev_h * (float(n) / math.pi)
        r1_h = math.sqrt(2.0) * float(n) / (2.0 * math.pi)
        log2_herm_h = _fmt_est_float(math.log2(math.sqrt(b_heur) * r1_h * math.sqrt(rd_eff)), 2)

        def _beq(log2_hm: float) -> Tuple[int, float, float]:
            tgt = log2_hm / float(n - 1)
            beq = 2 if tgt >= math.log2(1.0219) else (n - 1)
            if beq > 2:
                for bc in range(20, n):
                    if math.log2(_gsa_rhf(bc)) <= tgt:
                        beq = bc
                        break
            ns_ops = 3.0 * _log2_int_float(n) + _log2_int_float(n + 64)
            if beq < 36:
                return beq, _fmt_est_float(ns_ops, 2), _fmt_est_float(ns_ops, 2)
            log2_8n_loc = math.log2(8.0) + _log2_int_float(n)
            q_s = _fmt_est_float(_log2_sum_float([0.257 * float(beq) + log2_8n_loc, ns_ops]), 2)
            c_s = _fmt_est_float(_log2_sum_float([0.292 * float(beq) + log2_8n_loc, ns_ops]), 2)
            return beq, q_s, c_s

        beq_p, bkz_q_p, _ = _beq(log2_herm_prv)
        beq_h, bkz_q_h, bkz_c_h = _beq(log2_herm_h)
        c2_dec, c2_f = _iv_ceil_dec_and_float(_iv_hi(c2_iv), 4)

        return {
            "n": float(n),
            "m_inner": float(m_inner),
            "C2_ub": c2_f,
            "C2_ub_dec": c2_dec,
            "j1_proved": float(j1_prv),
            "j1_bkz60": float(j1_b60),
            "beta_lll_outer": float(beta_lll_outer),
            "proved_copies_le": tot_c_p,
            "proved_copies_le_dec": tot_c_p_dec,
            "proved_gates_le": tot_g_p,
            "proved_gates_le_dec": tot_g_p_dec,
            "proved_gates_raw8n3_sb_le": tot_g_p_raw,
            "proved_gates_raw8n3_sb_le_dec": tot_g_raw_dec,
            "classical_ops_log2_ub": cl_tot_f,
            "classical_ops_log2_ub_dec": cl_tot_dec,
            "heur_pure_q_copies": tot_c_h,
            "heur_pure_q_gates": tot_g_h,
            "log2_gamma_herm_proved_le": log2_herm_prv,
            "log2_gamma_herm_proved_le_dec": herm_prv_dec,
            "log2_gamma_herm_heur": log2_herm_h,
            "beta_eq_proved": float(beq_p),
            "bkz_eq_proved_cl21_gates": bkz_q_p,
            "beta_eq_heur": float(beq_h),
            "bkz_eq_heur_cl21_gates": bkz_q_h,
            "bkz_eq_heur_cls_gates": bkz_c_h,
        }
    finally:
        iv.dps, mp.dps = old_iv_dps, old_mp_dps


def find_ideal_svp_crossovers() -> Dict[str, Dict[str, float]]:
    """Locate crossovers `n*` vs same-Hermite-factor `[CL21]` `BKZ-beta_eq(n)` on `rd_K = 2` CM & `Q(zeta_{2n})`."""
    grid = [1024 * t for t in range(8, 26)]
    row_cache: Dict[Tuple[str, int], Dict[str, object]] = {}

    def _row(field_type: str, ng: int) -> Dict[str, object]:
        key = (field_type, ng)
        if key not in row_cache:
            row_cache[key] = evaluate_ideal_svp_from_scratch(ng, field_type=field_type, k_conj=1, d_c=2)
        return row_cache[key]

    def _locate(field_type: str, use_proved: bool) -> Dict[str, float]:
        def _diff(ng: int) -> Tuple[float, Dict[str, object]]:
            rw = _row(field_type, ng)
            if use_proved:
                return float(rw["bkz_eq_proved_cl21_gates"]) - float(rw["proved_gates_le"]), rw  # type: ignore[arg-type]
            return float(rw["bkz_eq_heur_cl21_gates"]) - float(rw["heur_pure_q_gates"]), rw  # type: ignore[arg-type]

        lo_i = 0
        hi_i = len(grid) - 1
        d_lo, _ = _diff(grid[lo_i])
        d_hi, _ = _diff(grid[hi_i])
        _require(d_lo < 0.0 <= d_hi, f"Crossover not bracketed for ({field_type}, proved={use_proved})")
        for _ in range(8):
            if hi_i - lo_i <= 1:
                break
            mid = (lo_i + hi_i) // 2
            d_m, _ = _diff(grid[mid])
            if d_m >= 0.0:
                hi_i, d_hi = mid, d_m
            else:
                lo_i, d_lo = mid, d_m
        _, rw_hi = _diff(grid[hi_i])
        q_g = float(rw_hi["proved_gates_le"] if use_proved else rw_hi["heur_pure_q_gates"])  # type: ignore[arg-type]
        b_g = float(rw_hi["bkz_eq_proved_cl21_gates"] if use_proved else rw_hi["bkz_eq_heur_cl21_gates"])  # type: ignore[arg-type]
        beq = float(rw_hi["beta_eq_proved"] if use_proved else rw_hi["beta_eq_heur"])  # type: ignore[arg-type]
        frac = (-d_lo) / (d_hi - d_lo)
        return {
            "n_star_interpolated": _fmt_est_float(float(grid[lo_i]) + frac * float(grid[hi_i] - grid[lo_i]), 1),
            "grid_n_winning": float(grid[hi_i]),
            "routine_c_gates": q_g,
            "bkz_eq_cl21_gates": b_g,
            "beta_eq": beq,
        }

    return {
        "bounded_rd2_cm_heuristic": _locate("cm_bounded_rd", False),
        "cyclotomic_2pow_heuristic": _locate("cyclotomic_power_of_two", False),
        "cyclotomic_2pow_proved": _locate("cyclotomic_power_of_two", True),
    }
