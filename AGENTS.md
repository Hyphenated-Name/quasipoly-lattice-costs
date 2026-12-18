# Technical & Schema Reference (`AGENTS.md`)

Overview and context are in [README.md](README.md). Target manuscript metadata (`commit 6bb031d7ecd6f25331359cd20e5d4333f389da9b`) is in [paper_anchor.json](paper_anchor.json).

> **Note:** This repository was largely AI-generated and is provided as-is as a research aid. It should not be taken as gospel and may contain errors, oversights, or flawed modeling assumptions. Runtime figures are estimates and upper bounds on specific analyzed variants—not lower bounds or tight optimal costs—and claims or assumptions should be verified independently.

## 1. Cost & Applicability Calculator (`evaluator/query_costs.py`)

Requires Python 3.10+ and `mpmath` (`MPMATH_NOGMPY=1` forces pure-Python arithmetic). Invoked from the repository root:

```bash
python3 -I -B -O evaluator/query_costs.py --list-presets
python3 -I -B -O evaluator/query_costs.py --preset <preset_id> [--beta <int>] [--show-beta-sweep] [--json]
python3 -I -B -O evaluator/query_costs.py --custom '<json_object>' [--json]
python3 -I -B -O evaluator/query_costs.py --spec '<json_object>'
```

### `--custom` / `--spec` Input Families (`{"problem_family": ..., "parameters": {...}}`)
A custom `scheme` field can follow a different path from a named preset. Compare the returned `input_model`, `applicability_scope` and evidence fields before treating two results as equivalent. The catalogue lists published aliases. Providers also recognize compatibility spellings, and multiple catalogue IDs can refer to one preset.

- `"unit_svp"`: `n`, `k_mod2_rank` (`1` = even complement, `n` = general), `beta_in_bits`
- `"dual_dgs"`: `n`, `eps_tv`, `beta_in_bits`
- `"ideal_svp"`: `field_type` selects the field family. Parameters depend on that choice and include `n`, `k_conj`, `d_c`, `rd_K`, `conductor_m` or `p`. For a radical field, `d` denotes the degree and `radicand_a` the radicand.
- `"z_lip"`: `n`, `beta_in_bits`
- `"barnes_wall_lip"`: `m`, `has_complex_structure_J`
- `"part3_subroutine"` (and `Module 04` provider families `"section22_rankl"`, `"section22_rankl_bishape_part3"`): `n`, `k_star` (or `k`), `beta`, `show_beta_sweep`
- `"module_lwe"`: named `scheme` (`"ml-kem-512|768|1024"`, `"ml-dsa-44|65|87"` [uncompressed `t`]), or custom `n`, `k_lwe`, `m_samples`, `log2_q`, `sigma_s`, `sigma_e`, `ring_family`, `conductor_m`, `beta`, `show_beta_sweep`
- `"module_sis"`: `scheme` (`"ml-dsa-44|65|87"`), `beta`, `show_beta_sweep`
- `"ring_lwe_fhe"`: `N`, `log2_q`, `secret_dist`, `sigma_e`, `lambda_target` (or `ring_family`, `conductor_m`), `beta`
- `"falcon"`: `n`, `q`, `key_regime`, `norm_over_sqrt_q`, `beta`
- `"ntru"`: `n`, `q`, `ring_type` (or `ring_family = "ntru_prime"`, `p`), `beta`
- `"code_based"`: `scheme`, `q`, `metric`, `m`, `lee_weight`, `conductor_m`, `beta`

### `--json` Output Fields (`schema_version = "1.0"`)
- `applicability_status`: `"applicable"` (hypotheses of the analyzed reduction hold; does not imply faster than `BKZ`), `"inapplicable"` (a structural hypothesis fails), or `"unknown"` (outside the verified compilations without an impossibility proof here).
- `estimates.complete_proved`: upward-rounded (`direction = "<="`) expected gate/copy upper bounds, with optional `problem_model` in `{"worst_case_input_universal", "average_case_random_key"}` (the latter includes `certified_key_coverage_probability_lb`, modeling PRF/XOF-expanded inputs as random; omitted on standalone sampler presets such as `dual-dgs-1024`; internal provider decimal-string helpers `value_dec`, `copies_log2_dec`, and `inner_classical_ops_log2_dec` are stripped before JSON serialization).
- `estimates.withheld_pending_transfer`: `Part 3` / `Part 5` subroutine upper bounds for problems where an end-to-end cryptographic reduction step or rank-domain envelope extension is unclosed (listed in `transfer_obligations`).
- `estimates.complete_heuristic`: typical-case estimates (`direction = "estimate"`, with and without `BKZ-\beta`; quantum gates and classical operations reported in separate fields; rows with `conditional_cm_lift = true` assume an off-diagonal CM Hermitian lift outside `Module 03`'s proved domain).
- `estimates.bkz_baselines`: rough Core-SVP / ISD ballpark estimates (`[CL21]` $0.257\beta$ quantum, `[BDGL16]` $0.292\beta$ classical).
- `open_problems_pointer` and `monotone_lower_bounds_pointer`: relative file paths to `frontier/POTENTIAL_IMPROVEMENTS.md` and `frontier/OBSTRUCTIONS.md` (the latter retains its legacy `schema_version = "1.0"` JSON key name).
- Logarithm convention: $\log_2$ (`log2_*`) is base-$2$ and $\ln$ (`ln_*`) is natural log (the November 2026 manuscript writes unsubscripted $\log$ for $\log_2$).

## 2. Modules, Potential Improvements & Verifiers (`modules/` & `frontier/`)

Install `mpmath` and `numpy` for the full suite, including `evaluator/test_query_costs.py`. The evaluator tests include three of the six frontier harnesses.

- `modules/01..09/`: self-contained mathematical notes (`NOTE.md`), standalone verification scripts (`python3 -I -B -O -W error modules/<dir>/verify_*.py`), committed outputs (`stdout.json`), and `provider.py` plugins for `Modules 03–06`.
- `frontier/POTENTIAL_IMPROVEMENTS.md` & `frontier/harnesses/harness_*.py`: non-exhaustive candidate directions for improving the algorithms and standalone small-dimension test harnesses.
- `frontier/OBSTRUCTIONS.md` & `frontier/verify_obstructions.py`: calculations showing where specific naive shortcuts fail.

### Reading verifier output

A normal run compares the computed report with the committed `stdout.json`. Modules 01–06 print a one-line confirmation, Modules 07–08 print the report, and Module 09 prints a JSON summary. The full reports are in the module directories. Modules 03–06 also accept `--out <path>` to save a separate report without comparing it. The `--write-stdout` option replaces the reference file, so leave it off when checking a release.
