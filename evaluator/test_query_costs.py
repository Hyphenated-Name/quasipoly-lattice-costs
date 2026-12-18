#!/usr/bin/env python3
"""
Run python3 -I -B -O -W error evaluator/test_query_costs.py from the repository root with mpmath and NumPy installed. The frontier subprocesses use the same interpreter. Set MPMATH_NOGMPY=1 to select pure-Python mpmath.
"""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
for _thr_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import query_costs as qc  # noqa: E402


REQUIRED_SCHEMA_KEYS = (
    "schema_version",
    "preset_id",
    "problem_family",
    "label",
    "input_model",
    "parameters",
    "applicability_status",
    "applicability_scope",
    "applicability_reason",
    "dominant_subroutine",
    "estimates",
    "comparison_summary",
    "monotone_lower_bounds_pointer",
    "open_problems_pointer",
    "notes",
)


class TestQueryCostsEvaluator(unittest.TestCase):
    def test_large_degree_schoolbook_override(self):
        from unittest.mock import patch

        # At this degree, a binary64 cast loses four units even though the
        # displayed bound is unchanged. Check the argument at the A0 boundary.
        n = 262145
        core = qc.core_part5_iv
        core.evaluate_ideal_svp_from_scratch.cache_clear()
        with patch.object(core, "eval_a0_short_dual_iv", wraps=core.eval_a0_short_dual_iv) as a0:
            result = qc.evaluate_spec({
                "problem_family": "ideal_svp",
                "parameters": {"field_type": "totally_real_galois", "n": n, "rd_K": 8.0},
            })
        self.assertEqual(result["applicability_status"], "applicable")
        overrides = [
            call.kwargs["log2_ell0_override"] for call in a0.call_args_list
            if call.args[0] == n and call.kwargs.get("beta_in_bits") == 8 * n**3
            and call.kwargs.get("use_rns_mw01") is False
        ]
        self.assertEqual(overrides, [4 * n**3])

    def test_exact_endpoint_composition_and_display(self):
        from mpmath import iv, mp
        import runpy

        old = mp.dps, iv.dps
        try:
            mp.dps, iv.dps = 15, 90
            eps = iv.mpf(2) ** -200
            window = iv.mpf([(1 - eps).a, (1 + eps).b])
            routines = [vars(qc.core_part5_iv), vars(qc.barnes_wall_iv)]
            for prefix in ("01_", "02_"):
                path = next(Path(_THIS_DIR).parent.glob("modules/" + prefix + "*/verify*.py"))
                routines.append(runpy.run_path(str(path)))
            for impl in routines:
                with self.subTest(source=impl["__file__"]):
                    self.assertEqual(impl["_iv_lo"](window)._mpf_, window._mpi_[0])
                    self.assertEqual(impl["_iv_hi"](window)._mpf_, window._mpi_[1])
                    for v in (0.1, -0.3, -1e31):
                        total = impl["_iv_log2_sum_ub"]([v, -float("inf")])
                        self.assertGreaterEqual(Fraction(impl["_dyadic_decimal"](total)), Fraction(v))
                    for val in (window, 1 - eps, iv.mpf(1), 1 + eps, -1 - eps, -1 + eps,
                                iv.mpf(2**60 + 1), iv.mpf("0.03"), iv.mpf(0)):
                        sign, man, exp, _ = map(int, val._mpi_[1])
                        ref = (-1)**sign * man * Fraction(2)**exp
                        for places in (0, 2, 4):
                            s, f = impl["_iv_ceil_dec_and_float"](val, places)
                            self.assertEqual(Fraction(Decimal(s)), ref)
                            self.assertGreaterEqual(Fraction(f), ref)
                            self.assertGreaterEqual(Fraction(json.dumps(f)), ref)
                            x = impl["_read_upper"](s)
                            result = impl["_add"](x, mp.mpf(1))
                            self.assertGreaterEqual(Fraction(impl["_dyadic_decimal"](result)), ref + 1)
                    for bad in (mp.inf, mp.nan, mp.mpf(2)**1024):
                        with self.assertRaises((RuntimeError, ValueError)):
                            impl["_iv_ceil_dec_and_float"](bad)
            self.assertEqual(qc._fmt_upper_dec_str(window, 2), "1.01")
            self.assertGreater(qc._fmt_upper_float(window, 2), 1)
            self.assertLess(qc._fmt_lower_float(window, 2), 1)
        finally:
            mp.dps, iv.dps = old

    def _check_schema_v1(self, rec: dict) -> None:
        self.assertEqual(rec.get("schema_version"), "1.0")
        for key in REQUIRED_SCHEMA_KEYS:
            self.assertIn(key, rec, f"Missing required key {key!r}")
        self.assertIn(rec["applicability_status"], ("applicable", "inapplicable", "unknown"))
        self.assertEqual(rec["monotone_lower_bounds_pointer"], "frontier/OBSTRUCTIONS.md")
        self.assertEqual(rec["open_problems_pointer"], "frontier/POTENTIAL_IMPROVEMENTS.md")
        self.assertIsInstance(rec["notes"], list)

        ests = rec["estimates"]
        self.assertIsInstance(ests, dict)
        for k_est in ("complete_proved", "withheld_pending_transfer", "complete_heuristic", "bkz_baselines"):
            self.assertIn(k_est, ests)
            self.assertIsInstance(ests[k_est], list)

        allowed_scaling = ("quasi_polynomial", "polynomial", "exponential", "not_established")

        for row in ests["complete_proved"]:
            self.assertEqual(row["direction"], "<=")
            self.assertIn(row["evidence_tag"], ("[Proved]", "[Cited]"))
            self.assertEqual(row["evidence"], row["evidence_tag"])
            self.assertIn(row["unit"], ("log2_elementary_quantum_gates", "log2_copies"))
            self.assertTrue(bool(row["algorithm_id"]))
            self.assertTrue(bool(row["description"]))
            self.assertTrue(bool(row["source_module"]))
            self.assertTrue(bool(row["inner_subroutine_cost"]))
            self.assertIn(row["scaling_in_n"], allowed_scaling)
            self.assertIsInstance(row.get("scaling_parameter"), str)
            self.assertTrue(bool(row["scaling_parameter"].strip()))
            if "quasi-polynomial" in row["description"].lower() or "quasipolynomial" in row["description"].lower():
                self.assertEqual(row["scaling_in_n"], "quasi_polynomial")
            self.assertIsInstance(row["value"], (int, float))
            self.assertNotIsInstance(row["value"], bool)
            self.assertTrue(math.isfinite(float(row["value"])))
            self.assertGreater(float(row["value"]), 0.0)

        for row in ests["withheld_pending_transfer"]:
            self.assertEqual(row["direction"], "<=")
            self.assertTrue(str(row["evidence_tag"]).startswith("["))
            self.assertTrue(str(row["evidence_tag"]).endswith("]"))
            self.assertIn(row["unit"], ("log2_elementary_quantum_gates", "log2_copies"))
            self.assertTrue(bool(row["algorithm_id"]))
            self.assertTrue(bool(row["description"]))
            self.assertTrue(bool(row["source_module"]))
            self.assertTrue(bool(row["inner_subroutine_cost"]))
            self.assertIn(row["scaling_in_n"], allowed_scaling)
            self.assertIsInstance(row.get("scaling_parameter"), str)
            self.assertTrue(bool(row["scaling_parameter"].strip()))
            self.assertIsInstance(row.get("scope_note"), str)
            self.assertTrue(bool(str(row["scope_note"]).strip()))
            self.assertIsInstance(row.get("transfer_obligations"), list)
            self.assertGreaterEqual(len(row["transfer_obligations"]), 1)
            self.assertIsInstance(row["value"], (int, float))
            self.assertNotIsInstance(row["value"], bool)
            self.assertTrue(math.isfinite(float(row["value"])))
            self.assertGreater(float(row["value"]), 0.0)

        for row in ests["complete_heuristic"]:
            self.assertEqual(row["direction"], "estimate")
            self.assertIn(row["evidence_tag"], ("[Heuristic]", "[Heuristic + Conditional CM lift]"))
            if bool(row.get("conditional_cm_lift", False)):
                self.assertEqual(row["evidence_tag"], "[Heuristic + Conditional CM lift]")
            self.assertEqual(row["evidence"], row["evidence_tag"])
            self.assertIn(row["unit"], ("log2_elementary_quantum_gates", "log2_copies"))
            self.assertTrue(bool(row["algorithm_id"]))
            self.assertTrue(bool(row["description"]))
            self.assertTrue(bool(row["source_module"]))
            self.assertTrue(bool(row["inner_subroutine_cost"]))
            self.assertIn(row["scaling_in_n"], allowed_scaling)
            self.assertIsInstance(row.get("scaling_parameter"), str)
            self.assertTrue(bool(row["scaling_parameter"].strip()))
            if "quasi-polynomial" in row["description"].lower() or "quasipolynomial" in row["description"].lower():
                self.assertEqual(row["scaling_in_n"], "quasi_polynomial")
            self.assertIsInstance(row["value"], (int, float))
            self.assertNotIsInstance(row["value"], bool)
            self.assertTrue(math.isfinite(float(row["value"])))
            self.assertGreater(float(row["value"]), 0.0)

        for row in ests["bkz_baselines"]:
            self.assertEqual(row["direction"], "estimate")
            self.assertEqual(row["evidence_tag"], "[Heuristic]")
            self.assertEqual(row["evidence"], "[Heuristic]")
            self.assertEqual(row["unit"], "bkz_core_svp_proxy_log2")
            self.assertTrue(bool(row["algorithm_id"]))
            self.assertTrue(bool(row["description"]))
            self.assertTrue(bool(row["source_module"]))
            self.assertTrue(bool(row["inner_subroutine_cost"]))
            self.assertIn(row["scaling_in_n"], allowed_scaling)
            self.assertIsInstance(row.get("scaling_parameter"), str)
            self.assertTrue(bool(row["scaling_parameter"].strip()))
            if "quasi-polynomial" in row["description"].lower() or "quasipolynomial" in row["description"].lower():
                self.assertEqual(row["scaling_in_n"], "quasi_polynomial")
            self.assertIsInstance(row["value"], (int, float))
            self.assertNotIsInstance(row["value"], bool)
            self.assertTrue(math.isfinite(float(row["value"])))
            self.assertGreater(float(row["value"]), 0.0)

        self.assertIn(rec["preset_id"], qc._format_human_report(rec))
        self.assertTrue(bool(json.dumps(rec, allow_nan=False)))

    def test_01_list_presets_cli_and_catalog(self) -> None:
        buf_txt = io.StringIO()
        with redirect_stdout(buf_txt):
            rc_txt = qc.main(["--list-presets"])
        self.assertEqual(rc_txt, 0)
        self.assertIn("unit-svp-1024", buf_txt.getvalue())
        self.assertIn("ml-dsa-44-uncompressed", buf_txt.getvalue())
        self.assertIn("part3-subroutine-n256-k5", buf_txt.getvalue())

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_json = qc.main(["--list-presets", "--json"])
        self.assertEqual(rc_json, 0)
        payload = json.loads(buf_json.getvalue())
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["paper_anchor"]["pages"], 283)
        self.assertGreaterEqual(len(payload["presets"]), 40)
        self.assertIn("ml-dsa-44", payload["aliases"])
        self.assertIn("cm-bishape-n256-k5", payload["aliases"])

    def test_02_all_catalog_presets_aliases_and_44_cic_fhe_sets(self) -> None:
        catalog = qc.load_presets_catalog()
        for item in catalog["presets"]:
            pid = item["preset_id"]
            rec = qc.evaluate_preset(pid)
            self._check_schema_v1(rec)
            self.assertEqual(rec["preset_id"], pid)

        for alias_id, target_id in catalog.get("aliases", {}).items():
            rec_al = qc.evaluate_preset(alias_id)
            self._check_schema_v1(rec_al)
            self.assertEqual(rec_al["preset_id"], target_id)

        self.assertEqual(len(qc._CIC2025_TABLE52_SETS), 44)
        for (lam, n_ring, dist_low), (log2_q, _beta, cl21_b, _cl21_t, _bdgl, m_cert) in qc._CIC2025_TABLE52_SETS.items():
            dyn_id = f"fhe-rlwe-cic2025-{lam}-{n_ring}-{dist_low}"
            rec_fhe = qc.evaluate_preset(dyn_id)
            self._check_schema_v1(rec_fhe)
            self.assertEqual(rec_fhe["applicability_status"], "applicable")
            self.assertEqual(rec_fhe["parameters"]["log2_q"], log2_q)
            self.assertEqual(rec_fhe["parameters"]["certified_weyl_degree_m_cert"], m_cert)
            self.assertEqual(rec_fhe["estimates"]["complete_proved"], [])
            self.assertGreaterEqual(len(rec_fhe["estimates"]["withheld_pending_transfer"]), 2)
            for w_row in rec_fhe["estimates"]["withheld_pending_transfer"]:
                if w_row["unit"] == "log2_elementary_quantum_gates":
                    self.assertGreaterEqual(float(w_row["value"]), 2.5e7)
                    self.assertEqual(len(w_row["transfer_obligations"]), 4)
            for h_row in rec_fhe["estimates"]["complete_heuristic"]:
                self.assertGreaterEqual(float(h_row["value"]), 4.7e6)
            self.assertAlmostEqual(float(rec_fhe["estimates"]["bkz_baselines"][0]["value"]), cl21_b, places=1)

    def test_03_mldsa_uncompressed_t_supplied_enforcement(self) -> None:
        for dsa_id in (
            "ml-dsa-44",
            "ml-dsa-65",
            "ml-dsa-87",
            "ml-dsa-44-uncompressed",
            "ml-dsa-65-uncompressed",
            "ml-dsa-87-uncompressed",
        ):
            rec = qc.evaluate_preset(dsa_id)
            self.assertEqual(rec["problem_family"], "module_lwe")
            self.assertIn("uncompressed t supplied", rec["label"].lower())
            self.assertIn("uncompressed t supplied", rec["input_model"].lower())
            joined_notes = " ".join(rec["notes"]).lower()
            self.assertIn("dilithium", joined_notes)
            self.assertIn("power2round", joined_notes)

        bad_rec = qc.evaluate_preset("ml-dsa-44")
        bad_rec["label"] = "ML-DSA-44 Key Recovery"
        with self.assertRaises(ValueError):
            qc._validate_and_finalize_record(bad_rec)

    def test_04_verified_numerical_spot_checks(self) -> None:
        u1024 = qc.evaluate_preset("unit-svp-1024")
        self.assertEqual(u1024["applicability_status"], "applicable")
        self.assertAlmostEqual(u1024["estimates"]["complete_proved"][0]["value"], 407.26, places=2)
        self.assertAlmostEqual(u1024["estimates"]["complete_heuristic"][0]["value"], 221.63, places=2)
        self.assertAlmostEqual(u1024["estimates"]["bkz_baselines"][0]["value"], 263.17, places=2)

        u8192 = qc.evaluate_preset("unit-svp-8192")
        self.assertAlmostEqual(u8192["estimates"]["complete_proved"][0]["value"], 573.10, places=1)
        self.assertAlmostEqual(u8192["estimates"]["complete_heuristic"][0]["value"], 487.98, places=1)
        self.assertLess(u8192["estimates"]["complete_proved"][0]["value"], u8192["estimates"]["bkz_baselines"][0]["value"])

        dgs = qc.evaluate_preset("dual-dgs-1024")
        self.assertAlmostEqual(dgs["estimates"]["complete_proved"][1]["value"], 318.14, places=1)
        self.assertAlmostEqual(dgs["estimates"]["complete_heuristic"][0]["value"], 188.70, places=1)

        id1024 = qc.evaluate_preset("ideal-svp-1024")
        self.assertAlmostEqual(id1024["estimates"]["complete_proved"][0]["value"], 377.24, places=1)
        self.assertAlmostEqual(id1024["estimates"]["complete_heuristic"][0]["value"], 295.99, places=1)

        zlip = qc.evaluate_preset("z-lip-3000")
        self.assertAlmostEqual(zlip["estimates"]["complete_proved"][0]["value"], 530.50, places=1)
        self.assertAlmostEqual(zlip["estimates"]["complete_heuristic"][0]["value"], 380.87, places=1)
        self.assertLess(zlip["estimates"]["complete_heuristic"][0]["value"], zlip["estimates"]["bkz_baselines"][0]["value"])

        bw = qc.evaluate_preset("barnes-wall-lip-4096")
        self.assertAlmostEqual(bw["estimates"]["complete_proved"][0]["value"], 602.89, places=2)
        self.assertLessEqual(bw["parameters"]["classical_burnside_poly_ops_log2_ub"], 58.1)

        kem512 = qc.evaluate_preset("ml-kem-512")
        self.assertEqual(kem512["applicability_status"], "applicable")
        if kem512["estimates"]["complete_proved"]:
            for r_kp in kem512["estimates"]["complete_proved"]:
                self.assertEqual(r_kp.get("problem_model"), "average_case_random_key")
                self.assertGreater(float(r_kp["certified_key_coverage_probability_lb"]), 0.998)
                self.assertLessEqual(float(r_kp["certified_key_coverage_probability_lb"]), 1.0)
            kem_p_vals = [float(r["value"]) for r in kem512["estimates"]["complete_proved"]]
            self.assertAlmostEqual(min(kem_p_vals), 5.26e8, delta=1e7)
        else:
            kem_w = {r["algorithm_id"]: r["value"] for r in kem512["estimates"]["withheld_pending_transfer"]}
            self.assertAlmostEqual(kem_w["real_subfield_subroutine_delta10_gates"], 4.23e9, delta=5e7)
            self.assertAlmostEqual(kem_w["conditional_cm_bishape_subroutine_gates"], 5.25e8, delta=5e6)

        dsa65 = qc.evaluate_preset("ml-dsa-65")
        self.assertEqual(len(dsa65["estimates"]["complete_proved"]), 4)
        self.assertEqual(dsa65["estimates"]["withheld_pending_transfer"], [])
        for r_dp in dsa65["estimates"]["complete_proved"]:
            self.assertEqual(r_dp.get("problem_model"), "average_case_random_key")
            self.assertGreater(float(r_dp["certified_key_coverage_probability_lb"]), 0.999999)
            self.assertLessEqual(float(r_dp["certified_key_coverage_probability_lb"]), 1.0)
        dsa_p = {r["algorithm_id"]: r["value"] for r in dsa65["estimates"]["complete_proved"]}
        self.assertAlmostEqual(dsa_p["cm_bishape_multiscale_part3_proved"], 2.97e10, delta=2e8)

        dsa65_msis = qc.evaluate_preset("ml-dsa-65-msis")
        self.assertEqual(dsa65_msis["estimates"]["complete_proved"], [])
        self.assertGreaterEqual(len(dsa65_msis["estimates"]["withheld_pending_transfer"]), 2)

        f_std = qc.evaluate_preset("falcon-512-standard")
        self.assertEqual(f_std["applicability_status"], "unknown")
        self.assertEqual(len(f_std["estimates"]["complete_proved"]), 0)

        f_wk = qc.evaluate_preset("falcon-512-weak-key")
        self.assertEqual(f_wk["applicability_status"], "applicable")
        self.assertEqual(f_wk["estimates"]["complete_proved"], [])
        fwk_w = {r["algorithm_id"]: r["value"] for r in f_wk["estimates"]["withheld_pending_transfer"]}
        self.assertAlmostEqual(fwk_w["conditional_cm_bishape_subroutine_gates"], 1.80e7, delta=3e5)
        self.assertAlmostEqual(f_wk["parameters"]["outer_k2_only_conditional_gates_ub"], 2.02e6, delta=5e4)

        ntru_p = qc.evaluate_preset("ntru-hps-2048-509")
        self.assertEqual(ntru_p["applicability_status"], "unknown")

        hqc = qc.evaluate_preset("hqc-128")
        self.assertEqual(hqc["applicability_status"], "inapplicable")

        lee = qc.evaluate_preset("qc-lee-kem-512")
        self.assertEqual(lee["applicability_status"], "applicable")
        self.assertEqual(lee["estimates"]["complete_proved"], [])
        lee_w = {r["algorithm_id"]: r["value"] for r in lee["estimates"]["withheld_pending_transfer"]}
        self.assertAlmostEqual(lee_w["conditional_cm_bishape_subroutine_gates"], 1.80e7, delta=3e5)

    def test_05_custom_applicable_inapplicable_and_unknown_queries(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = qc.main([
                "--custom",
                json.dumps({"problem_family": "unit_svp", "parameters": {"n": 1536, "k_mod2_rank": 1}}),
                "--json",
            ])
        self.assertEqual(rc, 0)
        rec_u = json.loads(buf.getvalue())
        self._check_schema_v1(rec_u)
        self.assertEqual(rec_u["applicability_status"], "applicable")

        rec_id = qc.evaluate_spec({
            "problem_family": "ideal_svp",
            "parameters": {"n": 32768, "field_type": "cyclotomic_power_of_two"},
        })
        self._check_schema_v1(rec_id)
        self.assertEqual(rec_id["applicability_status"], "applicable")
        self.assertLess(
            rec_id["estimates"]["complete_heuristic"][0]["value"],
            rec_id["estimates"]["bkz_baselines"][0]["value"],
        )

        rec_inapp = qc.evaluate_spec({
            "problem_family": "ring_lwe_fhe",
            "parameters": {"N": 1024, "log2_q": 8, "secret_dist": "Ternary", "sigma_e": 3.19},
        })
        self._check_schema_v1(rec_inapp)
        self.assertEqual(rec_inapp["applicability_status"], "inapplicable")

        rec_ng = qc.evaluate_spec({
            "problem_family": "ideal_svp",
            "parameters": {"n": 256, "field_type": "cubic_non_galois"},
        })
        self.assertEqual(rec_ng["applicability_status"], "inapplicable")

        rec_unk1 = qc.evaluate_spec({"problem_family": "multilinear_map", "parameters": {"n": 512}})
        self._check_schema_v1(rec_unk1)
        self.assertEqual(rec_unk1["applicability_status"], "unknown")

        rec_unk2 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"n": 256, "ring_family": "non_galois_trinomial"},
        })
        self._check_schema_v1(rec_unk2)
        self.assertEqual(rec_unk2["applicability_status"], "unknown")

    def test_06_dynamic_provider_discovery_and_oracle_guardrail(self) -> None:
        orig_root = qc._STAGING_ROOT
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                mod_dir = tmp_path / "modules" / "05_mlkem_rlwe_and_fhe"
                mod_dir.mkdir(parents=True, exist_ok=True)
                prov_file = mod_dir / "provider.py"
                prov_file.write_text(
                    "def evaluate_for_query_costs(spec):\n"
                    "    if spec.get('preset_id') != 'mock-provider-test':\n"
                    "        return None\n"
                    "    return {\n"
                    "        'preset_id': 'mock-provider-test',\n"
                    "        'problem_family': 'ring_lwe_fhe',\n"
                    "        'label': 'Mock Provider Ring-LWE',\n"
                    "        'input_model': 'Mock input',\n"
                    "        'parameters': {'N': 1024},\n"
                    "        'applicability_status': 'applicable',\n"
                    "        'applicability_scope': 'Mock scope',\n"
                    "        'applicability_reason': 'Mock reason',\n"
                    "        'dominant_subroutine': 'Mock subroutine',\n"
                    "        'estimates': {\n"
                    "            'complete_proved': [{\n"
                    "                'algorithm_id': 'p1', 'description': 'Proved', 'evidence_tag': '[Proved]',\n"
                    "                'direction': '<=', 'unit': 'log2_elementary_quantum_gates', 'value': 25700000,\n"
                    "                'inner_subroutine_cost': 'none beyond the quantum core',\n"
                    "                'scaling_in_n': 'quasi_polynomial',\n"
                    "                'scaling_parameter': 'N = 2^r (cyclotomic ring degree, module rank fixed)',\n"
                    "                'source_module': 'modules/05_mlkem_rlwe_and_fhe'\n"
                    "            }],\n"
                    "            'complete_heuristic': [],\n"
                    "            'bkz_baselines': [{\n"
                    "                'algorithm_id': 'b1', 'description': 'BKZ', 'evidence_tag': '[Heuristic]',\n"
                    "                'direction': 'estimate', 'unit': 'bkz_core_svp_proxy_log2', 'value': 94.1,\n"
                    "                'inner_subroutine_cost': 'quantum [CL21] lattice sieve',\n"
                    "                'scaling_in_n': 'exponential',\n"
                    "                'scaling_parameter': 'N = 2^r (cyclotomic ring degree, module rank fixed)',\n"
                    "                'source_module': 'modules/05_mlkem_rlwe_and_fhe'\n"
                    "            }],\n"
                    "        },\n"
                    "        'comparison_summary': 'Outcome-neutral mock summary.',\n"
                    "        'notes': [],\n"
                    "    }\n",
                    encoding="utf-8",
                )
                qc._STAGING_ROOT = tmp_path
                qc.load_presets_catalog.cache_clear()
                rec_mock = qc.evaluate_spec({"preset_id": "mock-provider-test", "problem_family": "ring_lwe_fhe"})
                self._check_schema_v1(rec_mock)
                self.assertEqual(rec_mock["label"], "Mock Provider Ring-LWE")

                rec_fb = qc.evaluate_preset("ml-kem-512")
                self.assertEqual(rec_fb["preset_id"], "ml-kem-512")
        finally:
            qc._STAGING_ROOT = orig_root
            qc.load_presets_catalog.cache_clear()

        with self.assertRaises(KeyError):
            qc.evaluate_preset("nonexistent-preset-xyz")

    def test_07_radial_banaszczyk_iv_certification(self) -> None:
        t256 = qc.certify_radial_banaszczyk_t0_iv(256)
        self.assertLess(t256["t0_ub"], 6.81)
        self.assertGreater(t256["t0_ub"], 6.80)

        t1024 = qc.certify_radial_banaszczyk_t0_iv(1024)
        self.assertLess(t1024["t0_ub"], 13.19)

        t131072 = qc.certify_radial_banaszczyk_t0_iv(131072)
        self.assertLess(t131072["t0_ub"], 137.84)
        self.assertEqual(t131072["uses_fact12_3_cap"], 1.0)

    def test_08_custom_proved_soundness_admissibility_and_dispatch(self) -> None:
        dyn_1024 = qc.core_part5_iv.evaluate_unit_svp_from_scratch(1024, 1)
        self.assertAlmostEqual(dyn_1024["proved_e2e_gates_le"], 407.26, places=2)
        dyn_4096 = qc.core_part5_iv.evaluate_unit_svp_from_scratch(4096, 1)
        self.assertAlmostEqual(dyn_4096["proved_e2e_gates_le"], 507.85, places=2)
        dyn_odd_1024 = qc.core_part5_iv.evaluate_unit_svp_from_scratch(1024, 1024)
        self.assertGreaterEqual(dyn_odd_1024["proved_e2e_gates_le"], 422.00)

        for k_lwe, m_samp, true_floor in ((2, 2, 5.20e8), (3, 3, 4.70e9), (4, 4, 2.95e10), (5, 6, 3.22e11)):
            rec_mlwe = qc.evaluate_spec({
                "problem_family": "module_lwe",
                "parameters": {
                    "n": 256,
                    "k_lwe": k_lwe,
                    "m_samples": m_samp,
                    "log2_q": 24.0,
                    "sigma_s": 1.225,
                    "sigma_e": 1.225,
                },
            })
            self._check_schema_v1(rec_mlwe)
            self.assertEqual(rec_mlwe["applicability_status"], "applicable")
            self.assertEqual(rec_mlwe["estimates"]["complete_proved"], [])
            w_map = {r["algorithm_id"]: r["value"] for r in rec_mlwe["estimates"]["withheld_pending_transfer"]}
            self.assertGreaterEqual(w_map["conditional_cm_bishape_subroutine_gates"], true_floor)

        rec_zero_sig = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"n": 256, "k_lwe": 2, "m_samples": 2, "log2_q": 12.0, "sigma_s": 0.0, "sigma_e": 1.2},
        })
        self.assertEqual(rec_zero_sig["applicability_status"], "inapplicable")

        rec_skew_rect = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"n": 256, "k_lwe": 1, "m_samples": 8, "log2_q": 12.0, "sigma_s": 1.0, "sigma_e": 1.0},
        })
        self.assertEqual(rec_skew_rect["applicability_status"], "inapplicable")

        f512 = qc.evaluate_spec({"problem_family": "ring_lwe_fhe", "parameters": {"N": 512, "log2_q": 40, "secret_dist": "Ternary"}})
        f1024 = qc.evaluate_spec({"problem_family": "ring_lwe_fhe", "parameters": {"N": 1024, "log2_q": 40, "secret_dist": "Ternary"}})
        f262k = qc.evaluate_spec({"problem_family": "ring_lwe_fhe", "parameters": {"N": 262144, "log2_q": 80, "secret_dist": "Ternary"}})
        w512 = {r["algorithm_id"]: r["value"] for r in f512["estimates"]["withheld_pending_transfer"]}
        w1024 = {r["algorithm_id"]: r["value"] for r in f1024["estimates"]["withheld_pending_transfer"]}
        w262k = {r["algorithm_id"]: r["value"] for r in f262k["estimates"]["withheld_pending_transfer"]}
        self.assertLess(w512["conditional_cm_bishape_subroutine_gates"], w1024["conditional_cm_bishape_subroutine_gates"])
        self.assertGreater(w262k["conditional_cm_bishape_subroutine_gates"], 3.80e7)

        rec_rnd = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"scheme": "ml-dsa-44", "public_key_encoding": "rounded_t1"},
        })
        self._check_schema_v1(rec_rnd)
        self.assertEqual(rec_rnd["preset_id"], "ml-dsa-44-rounded-t1")
        self.assertIn("rounded t_1", rec_rnd["label"].lower())
        self.assertEqual(rec_rnd["estimates"]["complete_proved"], [])
        self.assertEqual(len(rec_rnd["estimates"]["withheld_pending_transfer"]), 2)
        self.assertAlmostEqual(rec_rnd["estimates"]["bkz_baselines"][0]["value"], 234.1, places=1)

        rec_bad_enc = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"scheme": "ml-dsa-44", "public_key_encoding": "mystery_encoding"},
        })
        self.assertEqual(rec_bad_enc["applicability_status"], "unknown")

        ntru_semi = qc.evaluate_spec({
            "problem_family": "ntru",
            "parameters": {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic", "sub_minkowski": False},
        })
        self.assertEqual(ntru_semi["applicability_status"], "unknown")
        self.assertNotIn("prime-degree", ntru_semi["label"].lower())

        ntru_64 = qc.evaluate_spec({
            "problem_family": "ntru",
            "parameters": {"n": 64, "q": 2048, "ring_type": "power_of_two_cyclotomic", "sub_minkowski": True},
        })
        self.assertEqual(ntru_64["applicability_status"], "applicable")
        self.assertEqual(ntru_64["estimates"]["complete_proved"], [])
        self.assertGreaterEqual(ntru_64["estimates"]["withheld_pending_transfer"][0]["value"], 1.4e7)

        lee_2048 = qc.evaluate_spec({
            "problem_family": "code_based",
            "parameters": {"scheme": "qc-lee-kem", "metric": "lee", "q": 65521, "m": 2048},
        })
        self.assertEqual(lee_2048["applicability_status"], "applicable")
        self.assertEqual(lee_2048["estimates"]["complete_proved"], [])
        self.assertGreaterEqual(lee_2048["estimates"]["withheld_pending_transfer"][0]["value"], 2.0e7)

    def test_09_subroutine_cost_scaling_in_n_and_quasipoly_label_gate(self) -> None:
        kem = qc.evaluate_preset("ml-kem-512")
        qp_rows = [r for r in kem["estimates"]["complete_heuristic"] if r["scaling_in_n"] == "quasi_polynomial"]
        self.assertGreaterEqual(len(qp_rows), 1)
        exp_rows = [r for r in kem["estimates"]["complete_heuristic"] if r["scaling_in_n"] == "exponential"]
        self.assertGreaterEqual(len(exp_rows), 1)
        for er in exp_rows:
            self.assertNotIn("quasi-polynomial", er["description"].lower())
            self.assertTrue(bool(str(er.get("inner_subroutine_cost", "")).strip()))

        fhe_b = qc.evaluate_preset("part3-subroutine-n256-k5")
        by_id_b = {r["algorithm_id"]: r for r in fhe_b["estimates"]["complete_heuristic"]}
        self.assertEqual(by_id_b["without_bkz_ell2_gates"]["scaling_in_n"], "quasi_polynomial")
        self.assertEqual(by_id_b["without_bkz_recursive_approx_ell4_gates"]["scaling_in_n"], "quasi_polynomial")
        for er_b in [r for r in fhe_b["estimates"]["complete_heuristic"] if r["scaling_in_n"] == "exponential"]:
            self.assertIn("not merged into quantum gates", er_b["inner_subroutine_cost"])
            self.assertIsNotNone(er_b.get("inner_classical_ops_log2"))

        bad = qc.evaluate_preset("ml-kem-512")
        bad["estimates"]["complete_heuristic"][0]["label"] = "Quasi-polynomial classical-sieve descent"
        bad["estimates"]["complete_heuristic"][0]["description"] = "Quasi-polynomial classical-sieve descent"
        bad["estimates"]["complete_heuristic"][0]["scaling_in_n"] = "exponential"
        with self.assertRaises(ValueError):
            qc._validate_and_finalize_record(bad)

        bad2 = qc.evaluate_preset("unit-svp-1024")
        bad2["estimates"]["complete_proved"][0]["inner_subroutine_cost"] = ""
        with self.assertRaises(ValueError):
            qc._validate_and_finalize_record(bad2)

    def test_10_provider_boundary_value_and_scaling_parameter_validation(self) -> None:
        orig_root = qc._STAGING_ROOT
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                mod_dir = tmp_path / "modules" / "05_mlkem_rlwe_and_fhe"
                mod_dir.mkdir(parents=True, exist_ok=True)
                prov_file = mod_dir / "provider.py"
                prov_file.write_text(
                    "def evaluate_for_query_costs(spec):\n"
                    "    mode = spec.get('parameters', {}).get('bad_mode')\n"
                    "    if not mode:\n"
                    "        return None\n"
                    "    row = {\n"
                    "        'algorithm_id': 'p_bad',\n"
                    "        'description': 'Proved candidate row',\n"
                    "        'evidence_tag': '[Proved]',\n"
                    "        'direction': '<=',\n"
                    "        'unit': 'log2_elementary_quantum_gates',\n"
                    "        'value': 123.4,\n"
                    "        'inner_subroutine_cost': 'none beyond the quantum core',\n"
                    "        'scaling_in_n': 'quasi_polynomial',\n"
                    "        'scaling_parameter': 'N = 2^r (cyclotomic ring degree, module rank fixed)',\n"
                    "        'source_module': 'modules/05_mlkem_rlwe_and_fhe',\n"
                    "    }\n"
                    "    if mode == 'missing_value':\n"
                    "        del row['value']\n"
                    "    elif mode == 'bool_true':\n"
                    "        row['value'] = True\n"
                    "    elif mode == 'bool_false':\n"
                    "        row['value'] = False\n"
                    "    elif mode == 'str_unknown':\n"
                    "        row['value'] = 'unknown'\n"
                    "    elif mode == 'float_nan':\n"
                    "        row['value'] = float('nan')\n"
                    "    elif mode == 'float_inf':\n"
                    "        row['value'] = float('inf')\n"
                    "    elif mode == 'non_positive':\n"
                    "        row['value'] = 0.0\n"
                    "    elif mode == 'bad_copies_bool':\n"
                    "        row['copies_log2'] = True\n"
                    "    elif mode == 'bad_copies_nan':\n"
                    "        row['copies_log2'] = float('nan')\n"
                    "    elif mode == 'bad_beta_bool':\n"
                    "        row['blocksize_beta'] = True\n"
                    "    elif mode == 'missing_scaling_parameter':\n"
                    "        del row['scaling_parameter']\n"
                    "    elif mode == 'blank_scaling_parameter':\n"
                    "        row['scaling_parameter'] = '   '\n"
                    "    return {\n"
                    "        'preset_id': 'bad-provider-case',\n"
                    "        'problem_family': 'ring_lwe_fhe',\n"
                    "        'label': 'Bad Provider Case',\n"
                    "        'input_model': 'Mock input',\n"
                    "        'parameters': {'N': 1024},\n"
                    "        'applicability_status': 'applicable',\n"
                    "        'applicability_scope': 'Mock scope',\n"
                    "        'applicability_reason': 'Mock reason',\n"
                    "        'dominant_subroutine': 'Mock subroutine',\n"
                    "        'estimates': {\n"
                    "            'complete_proved': [row],\n"
                    "            'complete_heuristic': [],\n"
                    "            'bkz_baselines': [],\n"
                    "        },\n"
                    "        'comparison_summary': 'Mock comparison.',\n"
                    "        'notes': [],\n"
                    "    }\n",
                    encoding="utf-8",
                )
                qc._STAGING_ROOT = tmp_path
                for bad_mode in (
                    "missing_value",
                    "bool_true",
                    "bool_false",
                    "str_unknown",
                    "float_nan",
                    "float_inf",
                    "non_positive",
                    "bad_copies_bool",
                    "bad_copies_nan",
                    "bad_beta_bool",
                    "missing_scaling_parameter",
                    "blank_scaling_parameter",
                ):
                    with self.subTest(bad_mode=bad_mode):
                        with self.assertRaises(ValueError):
                            qc.evaluate_spec({
                                "preset_id": "bad-provider-case",
                                "problem_family": "ring_lwe_fhe",
                                "parameters": {"bad_mode": bad_mode},
                            })
        finally:
            qc._STAGING_ROOT = orig_root

    def test_11_general_number_fields_barnes_wall_parity_and_oracle_gate(self) -> None:
        bw_odd_gram = qc.evaluate_spec({"problem_family": "barnes_wall_lip", "parameters": {"m": 2048}})
        self._check_schema_v1(bw_odd_gram)
        self.assertEqual(bw_odd_gram["applicability_status"], "inapplicable")
        self.assertEqual(len(bw_odd_gram["estimates"]["complete_proved"]), 0)

        bw_odd_with_j = qc.evaluate_spec({
            "problem_family": "barnes_wall_lip",
            "parameters": {"m": 2048, "has_complex_structure_J": True},
        })
        self._check_schema_v1(bw_odd_with_j)
        self.assertEqual(bw_odd_with_j["applicability_status"], "applicable")
        # 526.34 is the rough CL21 quantum Core-SVP proxy at rank 2048 (0.257 * 2048, rounded to two decimals).
        self.assertLess(bw_odd_with_j["estimates"]["complete_proved"][0]["value"], 526.34)

        mlwe_729 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "k_lwe": 2, "m_samples": 2, "log2_q": 24, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        self._check_schema_v1(mlwe_729)
        self.assertEqual(mlwe_729["applicability_status"], "applicable")
        self.assertEqual(mlwe_729["estimates"]["complete_proved"], [])
        self.assertGreaterEqual(len(mlwe_729["estimates"]["withheld_pending_transfer"]), 1)
        self.assertFalse(mlwe_729["parameters"]["real_tower_subroutine_breakdown"]["ranktwo_dominates_top_level"])
        self.assertFalse(mlwe_729["parameters"]["conditional_cm_tower_breakdown"]["ranktwo_dominates_top_level"])

        rlwe_729 = qc.evaluate_spec({
            "problem_family": "ring_lwe_fhe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "log2_q": 40, "sigma_e": 3.19},
        })
        self._check_schema_v1(rlwe_729)
        self.assertEqual(rlwe_729["applicability_status"], "applicable")
        self.assertEqual(rlwe_729["estimates"]["complete_proved"], [])
        self.assertTrue(rlwe_729["parameters"]["conditional_cm_tower_breakdown"]["ranktwo_dominates_top_level"])

        rlwe_864 = qc.evaluate_spec({
            "problem_family": "ring_lwe_fhe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 864, "log2_q": 40, "sigma_e": 3.19},
        })
        self._check_schema_v1(rlwe_864)
        self.assertEqual(rlwe_864["parameters"]["field_analysis"]["m_tr_real_O_E"], 3)

        rlwe_503 = qc.evaluate_spec({
            "problem_family": "ring_lwe_fhe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 503, "log2_q": 60, "sigma_e": 3.19},
        })
        self.assertEqual(rlwe_503["estimates"]["complete_proved"], [])
        self.assertEqual(rlwe_503["estimates"]["withheld_pending_transfer"][0]["scaling_in_n"], "exponential")

        isvp_503 = qc.evaluate_spec({
            "problem_family": "ideal_svp",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 503},
        })
        self.assertEqual(isvp_503["applicability_status"], "applicable")
        self.assertEqual(isvp_503["estimates"]["complete_proved"][0]["scaling_in_n"], "quasi_polynomial")

        rad_lwe = qc.evaluate_spec({"problem_family": "module_lwe", "parameters": {"field_type": "radical", "d": 8, "radicand_a": 3}})
        self.assertEqual(rad_lwe["applicability_status"], "inapplicable")
        rad_svp = qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": {"field_type": "radical", "d": 8, "radicand_a": 3}})
        self.assertEqual(rad_svp["applicability_status"], "applicable")
        self.assertEqual(rad_svp["parameters"]["field_analysis"]["n_K_star"], 16)

        sntrup_ntru = qc.evaluate_spec({"problem_family": "ntru", "parameters": {"ring_family": "ntru_prime", "p": 761}})
        sntrup_svp = qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": {"ring_family": "ntru_prime", "p": 761}})
        self.assertEqual(sntrup_ntru["applicability_status"], "inapplicable")
        self.assertEqual(sntrup_svp["applicability_status"], "inapplicable")

        lee_ok = qc.evaluate_spec({"problem_family": "code_based", "parameters": {"scheme": "qc-lee-kem-512", "m": 512, "q": 65521, "lee_weight": 705}})
        lee_hi = qc.evaluate_spec({"problem_family": "code_based", "parameters": {"scheme": "qc-lee-kem-512", "m": 512, "q": 65521, "lee_weight": 800}})
        self.assertEqual(lee_ok["applicability_status"], "applicable")
        self.assertEqual(lee_hi["applicability_status"], "inapplicable")

        bad_oracle = qc.evaluate_preset("ml-kem-512")
        bad_oracle["estimates"]["complete_heuristic"][0]["label"] = "Shifted-JL off-cone postulate descent"
        bad_oracle["estimates"]["complete_heuristic"][0]["description"] = "shifted_jl_off_cone_postulate descent"
        with self.assertRaises(ValueError):
            qc._validate_and_finalize_record(bad_oracle)

    def test_12_caller_mp_dps_invariance_and_module_stdout_concordance(self) -> None:
        import mpmath
        import barnes_wall_iv
        import core_part5_iv
        import part3_bootstrap_iv

        def _clear_caches() -> None:
            for fn in (
                core_part5_iv.evaluate_unit_svp_from_scratch,
                barnes_wall_iv.evaluate_barnes_wall_lip_general_m_iv,
                part3_bootstrap_iv.solve_and_certify_cm_bishape_iv,
            ):
                if hasattr(fn, "cache_clear"):
                    fn.cache_clear()

        old_dps = mpmath.mp.dps
        try:
            mpmath.mp.dps = 60
            _clear_caches()
            u_60 = qc.evaluate_preset("unit-svp-1024")["estimates"]["complete_proved"][0]["value"]
            bw_60 = qc.evaluate_preset("barnes-wall-lip-4096")["estimates"]["complete_proved"][0]["value"]
            _mk60_e = qc.evaluate_preset("ml-kem-512")["estimates"]
            mk_60 = (_mk60_e["complete_proved"] or _mk60_e["withheld_pending_transfer"])[0]["value"]
            wf_60 = part3_bootstrap_iv.format_iv_ub_decimal(
                part3_bootstrap_iv.certify_weyl_f_budget_iv(5, 2, 10 ** 6), 12
            )

            mpmath.mp.dps = 15
            _clear_caches()
            u_15 = qc.evaluate_preset("unit-svp-1024")["estimates"]["complete_proved"][0]["value"]
            bw_15 = qc.evaluate_preset("barnes-wall-lip-4096")["estimates"]["complete_proved"][0]["value"]
            _mk15_e = qc.evaluate_preset("ml-kem-512")["estimates"]
            mk_15 = (_mk15_e["complete_proved"] or _mk15_e["withheld_pending_transfer"])[0]["value"]
            wf_15 = part3_bootstrap_iv.format_iv_ub_decimal(
                part3_bootstrap_iv.certify_weyl_f_budget_iv(5, 2, 10 ** 6), 12
            )
            self.assertEqual(mpmath.mp.dps, 15)
            self.assertEqual(u_15, u_60)
            self.assertEqual(bw_15, bw_60)
            self.assertEqual(mk_15, mk_60)
            self.assertEqual(wf_15, wf_60)
        finally:
            mpmath.mp.dps = old_dps

        staging = Path(__file__).resolve().parent.parent
        m01 = json.loads((staging / "modules" / "01_core_collimation_and_dgs" / "stdout.json").read_text(encoding="utf-8"))
        m02 = json.loads((staging / "modules" / "02_generalized_integral_lattices" / "stdout.json").read_text(encoding="utf-8"))

        u_rows_m01 = {int(r["n"]): r for r in m01["unit_svp_and_zlip_benchmarks"]["unit_svp_almost_even_k1"]}
        for pid, n_rk in (("unit-svp-1024", 1024), ("unit-svp-8192", 8192)):
            rec = qc.evaluate_preset(pid)
            self.assertEqual(rec["estimates"]["complete_proved"][0]["value"], u_rows_m01[n_rk]["complete_proved_e2e_gates_le"])
            self.assertEqual(rec["estimates"]["complete_heuristic"][0]["value"], u_rows_m01[n_rk]["complete_heuristic_bn24_hybrid_gates"])
            self.assertEqual(rec["estimates"]["complete_heuristic"][1]["value"], u_rows_m01[n_rk]["complete_heuristic_pure_q_gates"])

        dgs_m01 = {int(r["n"]): r for r in m01["dual_dgs_benchmarks"]}[1024]
        rec_dgs = qc.evaluate_preset("dual-dgs-1024")
        self.assertEqual(rec_dgs["estimates"]["complete_proved"][0]["value"], dgs_m01["tau_half_proved_e2e_gates_le"])
        self.assertEqual(rec_dgs["estimates"]["complete_proved"][1]["value"], dgs_m01["tau_half_proved_online_gates_le"])
        self.assertEqual(rec_dgs["estimates"]["complete_heuristic"][0]["value"], dgs_m01["tau_half_heuristic_hybrid_e2e_gates"])

        id_m01 = {int(r["n"]): r for r in m01["ideal_svp_tensor_free_benchmarks"]["cyclotomic_cm_rows"]}
        rec_id_1k = qc.evaluate_preset("ideal-svp-1024")
        self.assertEqual(rec_id_1k["estimates"]["complete_proved"][0]["value"], id_m01[1024]["complete_proved_gates_le"])
        self.assertEqual(rec_id_1k["estimates"]["complete_heuristic"][0]["value"], id_m01[1024]["complete_heuristic_pure_q_gates"])
        rec_id_16k = qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": {"n": 16384, "field_type": "cyclotomic_power_of_two"}})
        self.assertEqual(rec_id_16k["estimates"]["complete_proved"][0]["value"], id_m01[16384]["complete_proved_gates_le"])
        self.assertEqual(rec_id_16k["estimates"]["complete_heuristic"][0]["value"], id_m01[16384]["complete_heuristic_pure_q_gates"])

        zlip_m01 = m01["unit_svp_and_zlip_benchmarks"]["zlip_n3000"]
        rec_zl = qc.evaluate_preset("z-lip-3000")
        self.assertEqual(rec_zl["estimates"]["complete_proved"][0]["value"], zlip_m01["complete_proved_gates_le"])
        self.assertEqual(rec_zl["estimates"]["complete_heuristic"][0]["value"], zlip_m01["complete_heuristic_hybrid_gates"])

        bw_m02 = m02["congruence_flag_and_burnside_lip"]["barnes_wall_lip_general_m_iv_ledger"]["4096"]
        rec_bw = qc.evaluate_preset("barnes-wall-lip-4096")
        self.assertEqual(rec_bw["estimates"]["complete_proved"][0]["value"], bw_m02["e2e_gates_ub"])
        self.assertEqual(rec_bw["estimates"]["complete_heuristic"][0]["value"], bw_m02["conditioned_babai_gates_est"])

        m07 = json.loads((staging / "modules" / "07_falcon_ntru_and_orders" / "stdout.json").read_text(encoding="utf-8"))
        fal_m07 = m07["falcon_rank2_cm_bishape_and_baselines"]["falcon_destabilizing_key_benchmarks"]
        for pid_fal, key_fal in (("falcon-512-weak-key", "Falcon-512"), ("falcon-1024-weak-key", "Falcon-1024")):
            rec_fal = qc.evaluate_preset(pid_fal)
            row_fal = fal_m07[key_fal]
            w_fal = {r["algorithm_id"]: r["value"] for r in rec_fal["estimates"]["withheld_pending_transfer"]}
            h_fal = {r["algorithm_id"]: r["value"] for r in rec_fal["estimates"]["complete_heuristic"]}
            self.assertEqual(
                w_fal["real_subfield_subroutine_delta4_gates"],
                row_fal["proved_real_subfield_subroutine"]["complete_with_ranktwo_log2_gates_ub"],
            )
            self.assertEqual(
                w_fal["real_subfield_subroutine_delta4_copies"],
                row_fal["proved_real_subfield_subroutine"]["complete_with_ranktwo_log2_copies_ub"],
            )
            self.assertEqual(
                w_fal["conditional_cm_bishape_subroutine_gates"],
                row_fal["conditional_cm_bishape_subroutine"]["log2_gates_e2e_ub"],
            )
            self.assertEqual(
                w_fal["conditional_cm_bishape_subroutine_copies"],
                row_fal["conditional_cm_bishape_subroutine"]["log2_copies_e2e_ub"],
            )
            self.assertEqual(
                h_fal["without_bkz_ell2_gates"],
                row_fal["heuristic_without_bkz_and_bkz_beta"]["without_bkz_ell2_complete_log2_gates"],
            )
            hkz_alg = [k for k in h_fal if k.startswith("bkz_beta_form_seeding_")][0]
            hyb_alg = [k for k in h_fal if k.startswith("hybrid_bkz_form_quantum_submodule_")][0]
            self.assertEqual(
                h_fal[hkz_alg],
                row_fal["heuristic_without_bkz_and_bkz_beta"]["remark_23_8_cn11_bkz_beta_sweep"][-1]["log2_quantum_gates"],
            )
            self.assertEqual(
                h_fal[hyb_alg],
                row_fal["heuristic_without_bkz_and_bkz_beta"]["section_22_hybrid_ell3_hkz_log2_gates"],
            )

        ntru_m07 = m07["ntru_hps_hrss_and_cyclotomic_contrast"]["power_of_two_cyclotomic_ntru_contrast"]
        rec_ntru512 = qc.evaluate_preset("ntru-cyclotomic-512-subminkowski")
        w_ntru = {r["algorithm_id"]: r["value"] for r in rec_ntru512["estimates"]["withheld_pending_transfer"]}
        h_ntru = {r["algorithm_id"]: r["value"] for r in rec_ntru512["estimates"]["complete_heuristic"]}
        self.assertEqual(w_ntru["real_subfield_subroutine_delta4_gates"], ntru_m07["proved_real_subfield_subroutine_log2_gates_ub"])
        self.assertEqual(w_ntru["conditional_cm_bishape_subroutine_gates"], ntru_m07["conditional_cm_bishape_complete_log2_gates_ub"])
        self.assertEqual(h_ntru["without_bkz_ell2_gates"], ntru_m07["heuristic_without_bkz_ell2_log2_gates"])
        self.assertEqual(h_ntru["bkz_beta_form_seeding_ell2_beta512_gates"], ntru_m07["heuristic_bkz_beta_hkz_endpoint_log2_gates"])

        m08 = json.loads((staging / "modules" / "08_number_fields_and_codes" / "stdout.json").read_text(encoding="utf-8"))
        sylow_m08 = {int(r["conductor_m"]): r for r in m08["number_field_towers_and_ntru_prime"]["sylow_bottom_heavy_ordering_iv60"]}
        for m_ord, top_steps, mtr_s in (
            (625, (2, 5, 5, 5), 5),
            (769, (2, 2, 2, 2, 2, 2, 2, 3), 769),
            (864, (2, 2, 2, 2, 3, 3), 3),
        ):
            nb_cur = 1
            la0_cur = math.log(6.0)
            max_p3 = 0.0
            for d_st in top_steps:
                nc_cur = nb_cur * d_st
                r_p3 = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                    max(4, 2 * nb_cur),
                    2 * d_st,
                    n_places_override=nb_cur,
                    eta_override=part3_bootstrap_iv.Fraction(1, 2 * nc_cur),
                    ln_a0_override_f=la0_cur,
                    m_tr_mult=(1 if nb_cur == 1 else mtr_s),
                    skip_inner_ranktwo=True,
                )
                max_p3 = max(max_p3, float(r_p3["two_log2_M_sq_ub"]))
                la0_cur = 0.1875 + float(r_p3["c1_ub"])
                nb_cur = nc_cur
            self.assertGreaterEqual(sylow_m08[m_ord]["top_heavy_two_log2_M_sq_ub"], max_p3 - 1e-2)

        mlwe_rect = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {
                "ring_family": "cyclotomic",
                "conductor_m": 729,
                "k_lwe": 2,
                "m_samples": 3,
                "log2_q": 28,
                "sigma_s": 4.0,
                "sigma_e": 0.5,
            },
        })
        self._check_schema_v1(mlwe_rect)
        self.assertEqual(mlwe_rect["applicability_status"], "applicable")
        self.assertEqual(mlwe_rect["parameters"]["conditional_cm_tower_breakdown"]["top_level"]["rank_top"], 6)
        self.assertEqual(mlwe_rect["parameters"]["real_tower_subroutine_breakdown"]["top_level"]["rank_top"], 12)

        bad_rect = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {
                "ring_family": "cyclotomic",
                "conductor_m": 729,
                "k_lwe": 2,
                "m_samples": 2,
                "log2_q": 24,
                "sigma_s": -1.0,
                "sigma_e": 1.2,
            },
        })
        self._check_schema_v1(bad_rect)
        self.assertEqual(bad_rect["applicability_status"], "unknown")
        self.assertEqual(len(bad_rect["estimates"]["complete_proved"]), 0)

    def test_13_outward_ceiling_withheld_cli_beta_sweep_anchor_and_nogmpy(self) -> None:
        # 1. Verify zero `round(...)` AST calls in `query_costs.py` and exact outward ceiling rounding:
        qc_src = (Path(__file__).resolve().parent / "query_costs.py").read_text(encoding="utf-8")
        qc_tree = ast.parse(qc_src)
        for node in ast.walk(qc_tree):
            self.assertNotIsInstance(node, ast.Assert)
            self.assertNotIsInstance(node, ast.While)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "round", "Forbidden nearest-even round(...) call in query_costs.py")

        import mpmath
        from mpmath import iv as mp_iv

        for base_v in (10.0, 100.0, 364.68, 523262770.95):
            bumped = math.nextafter(base_v, math.inf)
            out_ub = qc._fmt_upper_float(bumped, 2)
            self.assertGreaterEqual(Decimal.from_float(out_ub), Decimal.from_float(bumped))
            self.assertGreaterEqual(Decimal(str(out_ub)), Decimal.from_float(bumped))
        self.assertGreaterEqual(qc._fmt_upper_float(100.0000001, 2), 100.01)

        # Finding 1a/1b/1c regressions: `iv.mpf`, `mpmath.mpf`, `Decimal`, `Fraction`, `0.024`, `Decimal("0.03")`, `nextafter(0.03)`:
        self.assertEqual(qc._fmt_upper_float(mp_iv.mpf("100.001"), 2), 100.01)
        self.assertEqual(qc._fmt_upper_float(mp_iv.mpf("0.03"), 2), 0.04)
        self.assertEqual(qc._fmt_lower_float(mp_iv.mpf("99.999"), 2), 99.99)
        self.assertEqual(qc._fmt_upper_float(mpmath.mpf("100.001"), 2), 100.01)
        self.assertEqual(qc._fmt_upper_float(Decimal("100") + Decimal("1e-20"), 2), 100.01)
        self.assertEqual(qc._fmt_lower_float(Decimal("100") - Decimal("1e-20"), 2), 99.99)
        self.assertEqual(qc._fmt_upper_float(0.024, 2), 0.03)
        self.assertEqual(str(qc._fmt_upper_float(0.024, 2)), "0.03")
        self.assertEqual(qc._fmt_upper_float(Decimal("0.03"), 2), 0.04)
        self.assertEqual(qc._fmt_upper_float(Fraction(3, 100), 2), 0.04)
        f_bump_03 = math.nextafter(0.03, math.inf)
        out_bump_03 = qc._fmt_upper_float(f_bump_03, 2)
        self.assertEqual(out_bump_03, 0.04)
        self.assertGreaterEqual(Decimal.from_float(out_bump_03), Decimal.from_float(f_bump_03))
        self.assertGreaterEqual(Decimal(str(out_bump_03)), Decimal.from_float(f_bump_03))
        f_drop_03 = math.nextafter(0.03, -math.inf)
        out_drop_03 = qc._fmt_lower_float(f_drop_03, 2)
        self.assertEqual(out_drop_03, 0.02)
        self.assertLessEqual(Decimal.from_float(out_drop_03), Decimal.from_float(f_drop_03))
        self.assertLessEqual(Decimal(str(out_drop_03)), Decimal.from_float(f_drop_03))

        # Verify `_normalize_estimate_row` accepts `Decimal` and `mpmath.iv` from `provider.py` plugins:
        row_dec = qc._normalize_estimate_row(
            {
                "algorithm_id": "plugin_dec_test",
                "label": "Plugin Decimal test",
                "evidence_tag": "[Proved]",
                "direction": "<=",
                "unit": "log2_elementary_quantum_gates",
                "value": Decimal("100") + Decimal("1e-20"),
                "copies_log2": mp_iv.mpf("50.001"),
                "inner_subroutine_cost": "none",
                "scaling_in_n": "quasi_polynomial",
                "scaling_parameter": "n",
            },
            default_source="modules/03_cm_bishape_part3",
            allowed_evidence=("[Proved]",),
            expected_direction="<=",
            allowed_units=("log2_elementary_quantum_gates",),
        )
        self.assertEqual(row_dec["value"], 100.01)
        self.assertEqual(row_dec["copies_log2"], 50.01)

        # Exact outward rounding without inward float fast-path (`0.1 -> 0.11`, `0.3 -> 0.29`):
        self.assertEqual(qc._fmt_upper_float(0.1, 2), 0.11)
        self.assertEqual(qc._fmt_lower_float(0.3, 2), 0.29)
        self.assertEqual(qc._fmt_upper_float(mp_iv.mpf("0.100000000000000002"), 2), 0.11)
        self.assertEqual(qc._fmt_lower_float(mp_iv.mpf("0.299999999999999995"), 2), 0.29)
        for exact_s in ("0.024", "0.03", "550.974", "550.98", "4190218665.36", "284435906684.66"):
            d_ex = Decimal(exact_s)
            once = qc._fmt_upper_float(d_ex, 2)
            self.assertGreaterEqual(Decimal.from_float(once), d_ex)
            self.assertGreaterEqual(Decimal(str(once)), d_ex)

        # 2. Verify `paper_anchor.json` strict loading:
        anchor = qc.load_paper_anchor(strict=True)
        self.assertEqual(anchor["commit"], "6bb031d7ecd6f25331359cd20e5d4333f389da9b")
        self.assertEqual(anchor["pdf_sha256"], "7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22")
        self.assertEqual(anchor["pages"], 283)

        # 3. Verify Module 03's 4 structural subroutine presets (`part3-subroutine-n256-k3/5/7/9`) & shortfalls:
        expected_shortfalls = {3: None, 5: 1395100, 7: 374210256, 9: 22730721552}
        for k_sub, exp_sf in expected_shortfalls.items():
            rec_sub = qc.evaluate_preset(f"cm-bishape-n256-k{k_sub}")
            self._check_schema_v1(rec_sub)
            self.assertEqual(rec_sub["preset_id"], f"part3-subroutine-n256-k{k_sub}")
            if rec_sub["estimates"]["withheld_pending_transfer"]:
                self.assertEqual(len(rec_sub["estimates"]["complete_proved"]), 1)
                self.assertEqual(len(rec_sub["estimates"]["withheld_pending_transfer"]), 1)
                self.assertIn("Module 03", rec_sub["estimates"]["withheld_pending_transfer"][0]["evidence_tag"])
            else:
                self.assertEqual(len(rec_sub["estimates"]["complete_proved"]), 2)
                for r_sp in rec_sub["estimates"]["complete_proved"]:
                    self.assertEqual(r_sp.get("problem_model"), "worst_case_input_universal")
            if exp_sf is not None:
                self.assertEqual(rec_sub["parameters"]["one_step_diagonal_bishape_shortfall"], exp_sf)

        # 4. Verify CLI human-readable report prints `withheld_pending_transfer`, `scope_note`,
        #    `assumptions`, `transfer_obligations`, `notes`, and `--show-beta-sweep`:
        buf_cli = io.StringIO()
        with redirect_stdout(buf_cli):
            rc_cli = qc.main(["--preset", "fhe-rlwe-cic2025-128-32768-ternary", "--beta", "120", "--show-beta-sweep"])
        self.assertEqual(rc_cli, 0)
        cli_txt = buf_cli.getvalue()
        self.assertIn("Subroutine Bounds Withheld Pending Consumer Transfer", cli_txt)
        self.assertIn("scope_note :", cli_txt)
        self.assertIn("assumptions:", cli_txt)
        self.assertIn("transfer_obligations:", cli_txt)
        self.assertIn("notes      :", cli_txt)
        self.assertIn("Section 22 [CN11] BKZ-beta Quantum vs. Classical Tradeoff Sweep:", cli_txt)
        self.assertIn("beta=50:", cli_txt)

        buf_kem_cli = io.StringIO()
        with redirect_stdout(buf_kem_cli):
            rc_kem_cli = qc.main(["--preset", "ml-kem-512"])
        self.assertEqual(rc_kem_cli, 0)

        # 5. Verify `--beta` tradeoff monotonicity and rejection of `--beta < 50`:
        with self.assertRaises(ValueError):
            qc.main(["--preset", "ml-kem-512", "--beta", "30"])
        r_b60 = qc.evaluate_preset("part3-subroutine-n256-k5", bkz_beta=60)
        r_b300 = qc.evaluate_preset("part3-subroutine-n256-k5", bkz_beta=300)
        g_b60 = [x for x in r_b60["estimates"]["complete_heuristic"] if "bkz_beta_form_seeding" in x["algorithm_id"]][0]
        g_b300 = [x for x in r_b300["estimates"]["complete_heuristic"] if "bkz_beta_form_seeding" in x["algorithm_id"]][0]
        self.assertGreater(g_b60["value"], g_b300["value"])
        self.assertLess(g_b60["inner_classical_ops_per_visit_log2"], g_b300["inner_classical_ops_per_visit_log2"])

        # 6. Verify `MPMATH_NOGMPY=1` subprocess parity:
        staging = Path(__file__).resolve().parent.parent
        env_nogmpy = dict(os.environ)
        env_nogmpy["MPMATH_NOGMPY"] = "1"
        env_nogmpy["PYTHONDONTWRITEBYTECODE"] = "1"
        for pid_chk in ("unit-svp-1024", "ml-kem-512"):
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-O", "-W", "error", "evaluator/query_costs.py", "--preset", pid_chk, "--json"],
                cwd=str(staging),
                env=env_nogmpy,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rec_ng = json.loads(proc.stdout)
            rec_def = qc.evaluate_preset(pid_chk)
            self.assertEqual(rec_ng["estimates"], rec_def["estimates"])

    def test_14_mathematical_and_input_validation_regressions(self) -> None:
        from mpmath import iv as mp_iv
        import barnes_wall_iv
        import core_part5_iv
        import number_field_towers_iv
        import part3_bootstrap_iv

        staging = Path(__file__).resolve().parent.parent

        # 1. Exact single-shot outward Decimal/iv rounding without binary64 float fast-path:
        self.assertEqual(qc._fmt_upper_float(0.1, 2), 0.11)
        self.assertEqual(qc._fmt_lower_float(0.3, 2), 0.29)
        x_hi = mp_iv.mpf("0.100000000000000002")
        x_lo = mp_iv.mpf("0.299999999999999995")
        self.assertEqual(qc._fmt_upper_float(part3_bootstrap_iv._iv_upper_float(x_hi), 2), 0.11)
        self.assertEqual(qc._fmt_lower_float(part3_bootstrap_iv._iv_lower_float(x_lo), 2), 0.29)
        self.assertEqual(qc._fmt_sci_ub(Decimal("4227100516.36"), 2), "4.23e+09")
        self.assertEqual(qc._fmt_sci_ub(Decimal("285463028380.09"), 2), "2.86e+11")

        u_odd_raw = core_part5_iv.evaluate_unit_svp_from_scratch(1024, 1024)
        u_odd_rec = qc.evaluate_preset("unit-svp-1024-odd")
        v_odd = u_odd_rec["estimates"]["complete_proved"][0]["value"]
        self.assertGreaterEqual(Decimal(str(v_odd)), Decimal(u_odd_raw["proved_e2e_gates_le_dec"]))
        self.assertGreaterEqual(Decimal.from_float(v_odd), Decimal(u_odd_raw["proved_e2e_gates_le_dec"]))

        bw_raw = barnes_wall_iv.evaluate_barnes_wall_lip_general_m_iv(4096)
        bw_rec = qc.evaluate_preset("barnes-wall-lip-4096")
        v_bw = bw_rec["estimates"]["complete_proved"][0]["value"]
        self.assertGreaterEqual(Decimal(str(v_bw)), Decimal(bw_raw["e2e_gates_ub_dec"]))

        # 2. General-field `Without-BKZ` ell=4 includes full recursive `RankTwo` tower (`m = 729` & `m = 625`):
        r_729 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "k_lwe": 2, "m_samples": 2, "log2_q": 24, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        h_729 = {r["algorithm_id"]: r["value"] for r in r_729["estimates"]["complete_heuristic"]}
        self.assertGreater(h_729["real_on_without_bkz_recursive_approx_ell4_tower"], 6.0e8)
        self.assertGreater(h_729["without_bkz_recursive_approx_ell4_tower"], 1.35e8)

        r_625 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 625, "k_lwe": 4, "m_samples": 3, "log2_q": 32, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        h_625 = {r["algorithm_id"]: r["value"] for r in r_625["estimates"]["complete_heuristic"]}
        self.assertGreater(h_625["real_on_without_bkz_recursive_approx_ell4_tower"], 9.0e9)
        self.assertGreater(h_625["without_bkz_recursive_approx_ell4_tower"], 2.4e9)

        # 3. `BKZ-beta` at `50 <= beta < N*ell` includes quantum `Submodule` + `RankTwo` tower (`m = 503`)
        #    and avoids `ell >= 3` blow-up on `N = 131072` FHE:
        r_503_b50 = qc.evaluate_spec({
            "problem_family": "ring_lwe_fhe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 503, "log2_q": 60, "sigma_e": 3.19, "beta": 50},
        })
        self.assertEqual(r_503_b50["parameters"]["field_analysis"]["m_tr_real_O_E"], 503)
        for hr in r_503_b50["estimates"]["complete_heuristic"]:
            self.assertGreater(hr["value"], 1.0e19)

        fhe_131k_b50 = qc.evaluate_preset("fhe-rlwe-cic2025-256-131072-gaussian", bkz_beta=50)
        h_131k = {r["algorithm_id"]: r["value"] for r in fhe_131k_b50["estimates"]["complete_heuristic"]}
        bkz50_k = [k for k in h_131k if k.startswith("bkz_beta_form_seeding_")][0]
        self.assertLessEqual(h_131k[bkz50_k], h_131k["without_bkz_ell2_gates"] + 1.0)

        # 4. Genuine real-subfield `O_N` (`[Heuristic]`, zero CM lift) primary heuristic rows
        #    vs. `[Heuristic + Conditional CM lift]` rows + README table concordance:
        for pid_p3 in ("part3-subroutine-n256-k3", "part3-subroutine-n256-k5", "ml-kem-512", "ml-dsa-44-uncompressed"):
            rec_p3 = qc.evaluate_preset(pid_p3)
            h_list = rec_p3["estimates"]["complete_heuristic"]
            self.assertEqual(h_list[0]["evidence_tag"], "[Heuristic]")
            self.assertFalse(bool(h_list[0].get("conditional_cm_lift", False)))
            cm_h = [r for r in h_list if bool(r.get("conditional_cm_lift", False))]
            for r_cm in cm_h:
                self.assertEqual(r_cm["evidence_tag"], "[Heuristic + Conditional CM lift]")

        readme_txt = (staging / "README.md").read_text(encoding="utf-8")
        for expected_readme_fig in (
            "422.07",
            "672.34",
            "407.26",
            "573.10",
            "318.14",
            "377.24",
            "600.75",
            "530.50",
            "602.89",
            "5.27e+08",
            "4.82e+09",
            "2.97e+10",
            "1.55e+11",
            "3.25e+11",
            "3.57e+12",
            "1.92e+07",
            "2.05e+07",
        ):
            self.assertIn(expected_readme_fig, readme_txt)

        # Row-by-row live parity check across all 10 `[Proved]` displays on the 9 standalone Part 1 / 4 / 5 rows in `README.md`:
        readme_lines = readme_txt.splitlines()
        standalone_row_specs = (
            ("**Unit-SVP** ($n = 1024$, general integral)", lambda: qc.evaluate_preset("unit-svp-1024-odd"), (0,)),
            ("**Unit-SVP** ($n = 8192$, general integral)", lambda: qc.evaluate_preset("unit-svp-8192-odd"), (0,)),
            ("**Unit-SVP** ($n = 1024$, even complement)", lambda: qc.evaluate_preset("unit-svp-1024"), (0,)),
            ("**Unit-SVP** ($n = 8192$, even complement)", lambda: qc.evaluate_preset("unit-svp-8192"), (0,)),
            ("**Dual DGS** ($n = 1024$", lambda: qc.evaluate_preset("dual-dgs-1024"), (0, 1)),
            ("**Approx Ideal-SVP** ($n = 1024$", lambda: qc.evaluate_preset("ideal-svp-1024"), (0,)),
            (
                "**Approx Ideal-SVP** ($n = 16384$",
                lambda: qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": {"n": 16384, "field_type": "cyclotomic_power_of_two"}}),
                (0,),
            ),
            ("**Search $\\mathbb{Z}$-LIP** ($n = 3000$", lambda: qc.evaluate_preset("z-lip-3000"), (0,)),
            ("**Barnes-Wall LIP** ($m = 4096$", lambda: qc.evaluate_preset("barnes-wall-lip-4096"), (0,)),
        )
        for row_prefix, eval_fn, cp_indices in standalone_row_specs:
            matching_rows = [ln for ln in readme_lines if ln.startswith("|") and row_prefix in ln]
            self.assertEqual(len(matching_rows), 1, f"Expected unique README row matching {row_prefix!r}")
            cells = [c.strip() for c in matching_rows[0].split("|")[1:-1]]
            proved_cell = cells[2]
            rec_row = eval_fn()
            for cp_idx in cp_indices:
                live_str = f"`{rec_row['estimates']['complete_proved'][cp_idx]['value']:.2f}`"
                self.assertIn(live_str, proved_cell, f"README row {row_prefix!r} proved cell {proved_cell!r} missing {live_str}")

        # Verify built-in Part 3 CLI (`part3_subroutine` custom & named presets) routes through Module 04's A2 recurrence
        # on the proved rank domains (`2 <= k <= 12` Real, `3 <= k <= 12` CM) and withholds out-of-domain ranks (`k > 12`, CM `k = 2`):
        rec_2048_k3 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 2048, "k": 3}})
        self._check_schema_v1(rec_2048_k3)
        cp_2048 = {r["algorithm_id"]: r["value"] for r in rec_2048_k3["estimates"]["complete_proved"]}
        self.assertGreaterEqual(cp_2048["cm_bishape_subroutine_k3"], 29259182.29)
        self.assertLessEqual(cp_2048["cm_bishape_subroutine_k3"], 29259182.31)
        self.assertGreaterEqual(cp_2048["proved_real_on_subroutine_delta6"], 287442088.40)
        self.assertLessEqual(cp_2048["proved_real_on_subroutine_delta6"], 287442088.42)
        rec_256_k3 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 256, "k": 3}})
        self._check_schema_v1(rec_256_k3)
        cp_256_k3 = {r["algorithm_id"]: r["value"] for r in rec_256_k3["estimates"]["complete_proved"]}
        self.assertGreaterEqual(cp_256_k3["cm_bishape_subroutine_k3"], 24397663.45)
        self.assertLessEqual(cp_256_k3["cm_bishape_subroutine_k3"], 24397663.47)
        self.assertGreaterEqual(cp_256_k3["proved_real_on_subroutine_delta6"], 247233411.30)
        self.assertLessEqual(cp_256_k3["proved_real_on_subroutine_delta6"], 247233411.32)
        rec_256_k2 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 256, "k": 2}})
        self._check_schema_v1(rec_256_k2)
        self.assertEqual([r["algorithm_id"] for r in rec_256_k2["estimates"]["complete_proved"]], ["proved_real_on_subroutine_delta4"])
        self.assertEqual([r["algorithm_id"] for r in rec_256_k2["estimates"]["withheld_pending_transfer"]], ["conditional_cm_bishape_subroutine_k2"])
        for n_out_k13 in (256, 32):
            rec_k13 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": n_out_k13, "k": 13}})
            self._check_schema_v1(rec_k13)
            self.assertEqual(rec_k13["estimates"]["complete_proved"], [])
            self.assertEqual(len(rec_k13["estimates"]["withheld_pending_transfer"]), 2)
            self.assertIn("withheld unpropagated subroutine reference", rec_k13["comparison_summary"])
            self.assertNotIn("subroutine bound (<=", rec_k13["comparison_summary"])
        rec_s22_k13 = qc.evaluate_spec({"problem_family": "section22_rankl", "parameters": {"n": 32, "k": 13}})
        self._check_schema_v1(rec_s22_k13)
        self.assertEqual(rec_s22_k13["estimates"]["complete_proved"], [])
        self.assertEqual(len(rec_s22_k13["estimates"]["withheld_pending_transfer"]), 4)
        self.assertNotIn("[Proved]", rec_s22_k13["comparison_summary"])
        self.assertNotIn("[Proved]", rec_s22_k13["notes"][0])
        self.assertNotIn("proved", rec_s22_k13["applicability_scope"].lower().split("outside")[0])
        for w_row_s22 in rec_s22_k13["estimates"]["withheld_pending_transfer"]:
            self.assertFalse(str(w_row_s22["algorithm_id"]).endswith("_proved"))
        for n_sm, k_sm, exp_cp_cnt in ((16, 2, 1), (16, 3, 2), (32, 2, 1), (32, 3, 2), (16, 4, 2), (16, 5, 2)):
            rec_sm = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": n_sm, "k": k_sm}})
            self._check_schema_v1(rec_sm)
            self.assertEqual(rec_sm["applicability_status"], "applicable")
            self.assertEqual(len(rec_sm["estimates"]["complete_proved"]), exp_cp_cnt)
            self.assertNotIn("outside the proved scope of Module 03", json.dumps(rec_sm["estimates"]["complete_heuristic"]))
            self.assertNotIn("not shipped" + " in Module 03", json.dumps(rec_sm["estimates"]["complete_heuristic"]))
        rec_32_3_def = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 32, "k": 3}})
        rec_32_3_b50 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 32, "k": 3, "beta": 50}})
        rec_32_3_sw = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 32, "k": 3, "show_beta_sweep": True}})
        self._check_schema_v1(rec_32_3_b50)
        self._check_schema_v1(rec_32_3_sw)
        self.assertEqual(rec_32_3_b50["estimates"]["complete_proved"], rec_32_3_def["estimates"]["complete_proved"])
        self.assertEqual(rec_32_3_sw["estimates"]["complete_proved"], rec_32_3_def["estimates"]["complete_proved"])
        self.assertGreaterEqual(len(rec_32_3_sw["parameters"]["bkz_beta_sweep"]), 1)
        self.assertGreaterEqual(len(rec_32_3_sw["parameters"]["real_bkz_beta_sweep"]), 1)
        self.assertIn("CM hybrid Wishart-form/quantum-submodule (max inner Z-dim 48 < 50)", rec_32_3_def["notes"][1])
        rec_32_3_b100 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 32, "k": 3, "beta": 100}})
        self.assertEqual(rec_32_3_b100["applicability_status"], "unknown")
        rec_16_3_b50 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 16, "k": 3, "beta": 50}})
        self.assertEqual(rec_16_3_b50["applicability_status"], "unknown")
        rec_16_3_sw = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 16, "k": 3, "show_beta_sweep": True}})
        self.assertEqual(len(rec_16_3_sw["estimates"]["complete_proved"]), 2)
        self.assertEqual(rec_16_3_sw["parameters"]["bkz_beta_sweep"], [])
        self.assertEqual(rec_16_3_sw["parameters"]["real_bkz_beta_sweep"], [])
        orig_m04_loader = qc._load_m04_a2_subroutine_bounds
        try:
            qc._load_m04_a2_subroutine_bounds = lambda _n, _k: None
            rec_m04_missing = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 32, "k": 3}})
            rec_m04_missing_k2 = qc.evaluate_spec({"problem_family": "part3_subroutine", "parameters": {"n": 16, "k": 2}})
        finally:
            qc._load_m04_a2_subroutine_bounds = orig_m04_loader
        self._check_schema_v1(rec_m04_missing)
        self.assertEqual(rec_m04_missing["estimates"]["complete_proved"], [])
        self.assertEqual(len(rec_m04_missing["estimates"]["withheld_pending_transfer"]), 2)
        blob_m04_missing = json.dumps(rec_m04_missing)
        self.assertNotIn("outside the proved scope of Module 03", blob_m04_missing)
        self.assertNotIn("not shipped" + " in Module 03", blob_m04_missing)
        self.assertNotIn("Off-diagonal conjugate-invariant CM Hermitian lift closure", blob_m04_missing)
        self.assertIn("Module 03 certifies division-free off-diagonal CM Hermitian lift closure", rec_m04_missing["notes"][0])
        self._check_schema_v1(rec_m04_missing_k2)
        cm_w_k2 = [r for r in rec_m04_missing_k2["estimates"]["withheld_pending_transfer"] if "cm_bishape" in r["algorithm_id"]][0]
        self.assertEqual(len(cm_w_k2["transfer_obligations"]), 2)
        self.assertTrue(any("k_* = 2" in ob for ob in cm_w_k2["transfer_obligations"]))
        rec_top_k13 = qc.evaluate_spec({"problem_family": "part3_subroutine", "k": 13, "parameters": {"n": 256}})
        self.assertEqual(rec_top_k13["parameters"]["k_star"], 13)
        self.assertEqual(rec_top_k13["estimates"]["complete_proved"], [])
        for conflict_spec in (
            {"problem_family": "part3_subroutine", "k": 3, "parameters": {"n": 256, "k": 13}},
            {"problem_family": "section22_rankl", "parameters": {"n": 32, "k": 3, "module_rank_k": 13}},
        ):
            rec_conf = qc.evaluate_spec(conflict_spec)
            self._check_schema_v1(rec_conf)
            self.assertEqual(rec_conf["applicability_status"], "unknown")
            self.assertEqual(rec_conf["estimates"]["complete_proved"], [])
        rec_p3_k5 = qc.evaluate_preset("part3-subroutine-n256-k5")
        cp_p3_k5 = {r["algorithm_id"]: r["value"] for r in rec_p3_k5["estimates"]["complete_proved"]}
        self.assertGreaterEqual(cp_p3_k5["cm_bishape_subroutine_k5"], 526395313.70)
        self.assertLessEqual(cp_p3_k5["cm_bishape_subroutine_k5"], 526395313.72)
        self.assertGreaterEqual(cp_p3_k5["proved_real_on_subroutine_delta10"], 5529515321.00)
        self.assertLessEqual(cp_p3_k5["proved_real_on_subroutine_delta10"], 5529515321.02)

        # 5. Uniform Stage-1 `D_g == D_stage2`, Phase-B `a_0` tamper rejection, and `Lemma 23.3` tower multiplicities:
        cm_5 = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(256, 5)
        on_10 = part3_bootstrap_iv.solve_and_certify_real_on_iv(256, 10)
        self.assertTrue(bool(cm_5["uniform_stage1_cutoff"]))
        self.assertTrue(bool(on_10["uniform_stage1_cutoff"]))
        self.assertAlmostEqual(cm_5["log2_D_gmax_ub"], cm_5["log2_D_stage2_ub"], places=10)
        with self.assertRaises(ValueError):
            part3_bootstrap_iv.solve_and_certify_real_on_iv(256, 10, _tamper_snaps_override=(("a0", 1024, -10),))

        r_729_rlwe = qc.evaluate_spec({
            "problem_family": "ring_lwe_fhe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, "log2_q": 40, "sigma_e": 3.19},
        })
        w_729_rlwe = {r["algorithm_id"]: r["value"] for r in r_729_rlwe["estimates"]["withheld_pending_transfer"]}
        self.assertGreaterEqual(w_729_rlwe["real_subfield_tower_subroutine_iv"], 235000000.0)
        self.assertGreaterEqual(w_729_rlwe["conditional_cm_bishape_tower_subroutine_iv"], 217176000.0)

        # 6. `code_based` (`k >= 3`), `ntru` (`secret_l2_norm`), `abelian_real`, `radical` (`Capelli` & `Q(3^{1/12})`), and prime `NTRU` schemes:
        for k3_lee_params in (
            {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 65521, "k_rank": 3, "lee_weight": 500},
            {"scheme": "qc-lee-kem-512", "m": 512, "q": 65521, "k_rank": 3, "lee_weight": 500, "metric": "lee"},
        ):
            self.assertEqual(qc.evaluate_spec({"problem_family": "code_based", "parameters": k3_lee_params})["applicability_status"], "inapplicable")

        for ntru_ok_params in (
            {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 2048, "secret_l2_norm": 22.63},
            {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic", "secret_l2_norm": 22.63},
        ):
            self.assertEqual(qc.evaluate_spec({"problem_family": "ntru", "parameters": ntru_ok_params})["applicability_status"], "applicable")

        ab_bad = qc.evaluate_spec({"problem_family": "module_lwe", "parameters": {"ring_family": "abelian_real", "n": 256, "rd_E": 1.0e20, "log2_q": 30}})
        self.assertEqual(ab_bad["applicability_status"], "inapplicable")
        ab_ok = qc.evaluate_spec({"problem_family": "module_lwe", "parameters": {"ring_family": "abelian_real", "n": 256, "rd_E": 4.0, "k_lwe": 2, "m_samples": 2, "log2_q": 40}})
        self.assertEqual(ab_ok["applicability_status"], "unknown")
        self.assertEqual(ab_ok["parameters"]["kannan_rank_k_star"], 5)
        self.assertEqual(ab_ok["estimates"]["withheld_pending_transfer"], [])
        self.assertEqual(ab_ok["estimates"]["complete_heuristic"], [])
        ab_isvp = qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": {"ring_family": "abelian_real", "n": 256, "rd_E": 4.0}})
        self.assertEqual(ab_isvp["applicability_status"], "applicable")
        self.assertEqual(ab_isvp["estimates"]["complete_proved"][0]["evidence_tag"], "[Proved]")

        for bad_rad in ({"field_type": "radical", "d": 3, "radicand_a": 0}, {"field_type": "radical", "d": 4, "radicand_a": 9}):
            self.assertEqual(qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": bad_rad})["applicability_status"], "inapplicable")
        rad_12 = qc.evaluate_spec({"problem_family": "ideal_svp", "parameters": {"field_type": "radical", "d": 12, "radicand_a": 3}})
        self.assertEqual(rad_12["applicability_status"], "applicable")
        self.assertEqual(rad_12["parameters"]["field_analysis"]["n_K_star"], 24)

        for ntru_sch in ("ntruhps2048677", "ntruhps4096821", "ntruhrss701"):
            r_ns = qc.evaluate_spec({"problem_family": "ntru", "parameters": {"scheme": ntru_sch}})
            self.assertEqual(r_ns["applicability_status"], "unknown")
            self.assertGreaterEqual(r_ns["estimates"]["bkz_baselines"][0]["blocksize_beta"], 350)
            r_nf_ns = number_field_towers_iv.evaluate_general_number_field_query({"problem_family": "ntru", "parameters": {"scheme": ntru_sch}})
            self.assertEqual(r_nf_ns["applicability_status"], "unknown")
        r_nf_701_gen = number_field_towers_iv.evaluate_general_number_field_query({
            "problem_family": "ntru",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 701, "q": 8192, "weak_key": True},
        })
        self.assertEqual(r_nf_701_gen["applicability_status"], "applicable")

        # 7. `Definition 12.8` (`sigma_e_eff = max(sigma_s, sigma_e)`), ternary `sigma_e`, `NaN`/`"false"`/`k_mod2_rank = 0`:
        self.assertEqual(
            qc.evaluate_spec({
                "problem_family": "module_lwe",
                "parameters": {"n": 256, "k_lwe": 1, "m_samples": 4, "log2_q": 22, "sigma_s": 25000, "sigma_e": 0.5},
            })["applicability_status"],
            "inapplicable",
        )
        self.assertEqual(
            qc.evaluate_spec({
                "problem_family": "ring_lwe_fhe",
                "parameters": {"N": 1024, "log2_q": 26, "secret_dist": "Ternary", "sigma_e": 1.0e6},
            })["applicability_status"],
            "inapplicable",
        )
        for unk_spec in (
            {"problem_family": "falcon", "parameters": {"n": 512, "norm_over_sqrt_q": "nan"}},
            {"problem_family": "ring_lwe_fhe", "parameters": {"sigma_e": "nan"}},
            {"problem_family": "ring_lwe_fhe", "parameters": {"sigma_e": float("inf")}},
            {"problem_family": "module_lwe", "parameters": {"n": 256, "k_lwe": True}},
            {"problem_family": "barnes_wall_lip", "parameters": {"m": 4096, "has_complex_structure_J": "maybe"}},
        ):
            r_u = qc.evaluate_spec(unk_spec)
            self._check_schema_v1(r_u)
            self.assertEqual(r_u["applicability_status"], "unknown")

        self.assertEqual(
            qc.evaluate_spec({"problem_family": "barnes_wall_lip", "parameters": {"m": 2048, "has_complex_structure_J": "false"}})["applicability_status"],
            "inapplicable",
        )
        self.assertEqual(
            qc.evaluate_spec({"problem_family": "unit_svp", "parameters": {"n": 1024, "k_mod2_rank": 0}})["applicability_status"],
            "inapplicable",
        )
        with self.assertRaises(ValueError):
            qc._iv_upper_float(mp_iv.mpf("nan"))

        # 8. Core `Part 5` (`m = 1` Minkowski `>= 1.0`, `n = 2^{25}` no overflow, separate classical ops),
        #    `ML-KEM` `J_asym` + `J_hoeffding`, GSA `BKZ`, and `OBSTRUCTIONS.md` + frontier harnesses:
        self.assertGreaterEqual(core_part5_iv.certified_dual_norm_c0_iv(1)["R1_on_b"], 1.0)
        u_2p25 = core_part5_iv.evaluate_unit_svp_from_scratch(1 << 25, 1)
        self.assertGreater(u_2p25["proved_e2e_gates_le"], 1500.0)

        u1k = qc.evaluate_preset("unit-svp-1024")
        self.assertAlmostEqual(u1k["estimates"]["complete_proved"][0]["inner_classical_ops_log2"], 97.33, places=2)
        zlip3k = qc.evaluate_preset("z-lip-3000")
        self.assertAlmostEqual(zlip3k["estimates"]["bkz_baselines"][0]["value"], 400.05, places=2)

        kem_checks = (
            ("ml-kem-512", 3, 5, 6, 11),
            ("ml-kem-768", 3, 7, 5, 9),
            ("ml-kem-1024", 6, 11, 15, 29),
        )
        for kem_id, exp_ja, exp_ka, exp_jh, exp_kh in kem_checks:
            rk_p = qc.evaluate_preset(kem_id)
            if rk_p["estimates"]["complete_proved"]:
                for r_kp in rk_p["estimates"]["complete_proved"]:
                    self.assertEqual(r_kp.get("problem_model"), "average_case_random_key")
                    self.assertGreater(float(r_kp["certified_key_coverage_probability_lb"]), 0.996)
            rk = qc._eval_module_lwe({"preset_id": kem_id, "problem_family": "module_lwe", "parameters": {"scheme": kem_id}})
            self.assertEqual(rk["parameters"]["theorem_ca_asym_J"], exp_ja)
            self.assertEqual(rk["parameters"]["theorem_ca_asym_k_star"], exp_ka)
            self.assertEqual(rk["parameters"]["theorem_ca_hoeffding_J"], exp_jh)
            self.assertEqual(rk["parameters"]["theorem_ca_hoeffding_k_star"], exp_kh)
            hoeff_id = f"real_subfield_subroutine_hoeffding_J{exp_jh}_delta{2 * exp_kh}_gates"
            w_ids = {r["algorithm_id"]: r["value"] for r in rk["estimates"]["withheld_pending_transfer"]}
            self.assertIn(hoeff_id, w_ids)

        obs_txt = (staging / "frontier" / "OBSTRUCTIONS.md").read_text(encoding="utf-8")
        self.assertNotIn("nd}(W)^{1/", obs_txt)

        env_clean = dict(os.environ)
        env_clean["PYTHONDONTWRITEBYTECODE"] = "1"
        for h_rel in (
            "frontier/harnesses/harness_s_ge_1_and_cm_barriers.py",
            "frontier/harnesses/harness_call3b_tail_truncation.py",
            "frontier/harnesses/harness_ranktwo_form_sl2.py",
        ):
            proc_h = subprocess.run(
                [sys.executable, "-I", "-B", "-O", "-W", "error", h_rel],
                cwd=str(staging),
                env=env_clean,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_h.returncode, 0, msg=f"{h_rel} failed:\n{proc_h.stderr}\n{proc_h.stdout}")

    def test_15_provider_rounding_kummer_entanglements_cm_tags_beta_and_asai_hn_jump(self) -> None:
        import mpmath
        from mpmath import iv as mp_iv
        import number_field_towers_iv
        import part3_bootstrap_iv

        staging = Path(__file__).resolve().parent.parent

        # 1. Provider `direction == "<="` rows ALWAYS pass through outward 2-decimal ceiling (`value`, `copies_log2`, `inner_classical_ops_log2`),
        #    optional `value_dec` / `copies_log2_dec` / `inner_classical_ops_log2_dec` single-shot quantization, `SUPPORTED_PRESETS` string-tuple
        #    discovery, `parameters.beta` -> top-level `spec["beta"]` forwarding, `(mp.dps, iv.dps) >= 80` isolation, and `ValueError` -> `"unknown"`:
        orig_root = qc._STAGING_ROOT
        orig_presets_path = qc._PRESETS_PATH
        old_mp_dps, old_iv_dps = mpmath.mp.dps, mp_iv.dps
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                (tmp_path / "evaluator").mkdir(parents=True)
                (tmp_path / "evaluator" / "presets.json").write_text(orig_presets_path.read_text(encoding="utf-8"), encoding="utf-8")
                mod_dir = tmp_path / "modules" / "05_mlkem_rlwe_and_fhe"
                mod_dir.mkdir(parents=True)
                (mod_dir / "provider.py").write_text(
                    "import math\n"
                    "import mpmath\n"
                    "from mpmath import iv\n"
                    "SUPPORTED_PRESETS = ('mock_supported_str_preset',)\n"
                    "def evaluate_for_query_costs(spec):\n"
                    "    pid = spec.get('preset_id')\n"
                    "    if pid == 'mock-provider-raise':\n"
                    "        raise ValueError('simulated malformed provider input')\n"
                    "    if pid not in ('mock-provider-rounding', 'mock_supported_str_preset'):\n"
                    "        return None\n"
                    "    if mpmath.mp.dps < 80 or iv.dps < 80:\n"
                    "        raise RuntimeError(f'provider precision not elevated: mp={mpmath.mp.dps}, iv={iv.dps}')\n"
                    "    hi = iv.mpf('0.100000000000000002').b\n"
                    "    v_float = float(hi)\n"
                    "    if bool(iv.mpf(v_float).a < hi):\n"
                    "        v_float = math.nextafter(v_float, math.inf)\n"
                    "    seen_beta = spec.get('beta')\n"
                    "    seen_sweep = bool(spec.get('show_beta_sweep', False))\n"
                    "    return {\n"
                    "        'preset_id': pid,\n"
                    "        'problem_family': 'ring_lwe_fhe',\n"
                    "        'label': 'Mock Provider Rounding',\n"
                    "        'input_model': 'Mock input',\n"
                    "        'parameters': {'N': 1024, 'seen_top_beta': seen_beta, 'seen_top_sweep': seen_sweep},\n"
                    "        'applicability_status': 'applicable',\n"
                    "        'applicability_scope': 'Mock scope',\n"
                    "        'applicability_reason': 'Mock reason',\n"
                    "        'dominant_subroutine': 'Mock subroutine',\n"
                    "        'estimates': {\n"
                    "            'complete_proved': [{\n"
                    "                'algorithm_id': 'p_flt', 'description': 'Float bound', 'evidence_tag': '[Proved]',\n"
                    "                'direction': '<=', 'unit': 'log2_elementary_quantum_gates',\n"
                    "                'value': v_float,\n"
                    "                'copies_log2': 523262770.94406503,\n"
                    "                'inner_classical_ops_log2': 0.1,\n"
                    "                'inner_subroutine_cost': 'classical LLL',\n"
                    "                'scaling_in_n': 'quasi_polynomial',\n"
                    "                'scaling_parameter': 'N = 2^r',\n"
                    "            }, {\n"
                    "                'algorithm_id': 'p_dec', 'description': 'Dec bound', 'evidence_tag': '[Proved]',\n"
                    "                'direction': '<=', 'unit': 'log2_elementary_quantum_gates',\n"
                    "                'value': 0.1, 'value_dec': '0.10000000000000000000000000001',\n"
                    "                'copies_log2': 10.0, 'copies_log2_dec': '10.0000000000000000000001',\n"
                    "                'inner_classical_ops_log2': 5.0, 'inner_classical_ops_log2_dec': '5.000000000000001',\n"
                    "                'inner_subroutine_cost': 'classical LLL',\n"
                    "                'scaling_in_n': 'quasi_polynomial',\n"
                    "                'scaling_parameter': 'N = 2^r',\n"
                    "            }],\n"
                    "            'withheld_pending_transfer': [],\n"
                    "            'complete_heuristic': [],\n"
                    "            'bkz_baselines': [],\n"
                    "        },\n"
                    "        'comparison_summary': 'Outcome-neutral mock comparison.',\n"
                    "        'notes': [],\n"
                    "    }\n",
                    encoding="utf-8",
                )
                qc._STAGING_ROOT = tmp_path
                qc._PRESETS_PATH = tmp_path / "evaluator" / "presets.json"
                qc.load_presets_catalog.cache_clear()

                cat_disc = qc.load_presets_catalog()
                disc_ids = {p["preset_id"] for p in cat_disc["presets"]}
                self.assertIn("mock_supported_str_preset", disc_ids)

                mpmath.mp.dps = 5
                mp_iv.dps = 5
                rec_sup = qc.evaluate_preset("mock_supported_str_preset", bkz_beta=120, show_beta_sweep=True)
                self.assertEqual(mpmath.mp.dps, 5)
                self.assertEqual(mp_iv.dps, 5)
                self._check_schema_v1(rec_sup)
                self.assertEqual(rec_sup["preset_id"], "mock_supported_str_preset")
                self.assertEqual(rec_sup["parameters"]["seen_top_beta"], 120)
                self.assertTrue(rec_sup["parameters"]["seen_top_sweep"])

                rec_pr = qc.evaluate_spec({
                    "preset_id": "mock-provider-rounding",
                    "problem_family": "ring_lwe_fhe",
                    "parameters": {"bkz_beta": 150, "show_beta_sweep": True},
                })
                self._check_schema_v1(rec_pr)
                self.assertEqual(rec_pr["parameters"]["seen_top_beta"], 150)
                self.assertTrue(rec_pr["parameters"]["seen_top_sweep"])
                p_flt, p_dec = rec_pr["estimates"]["complete_proved"]
                self.assertEqual(p_flt["value"], 0.11)
                self.assertGreaterEqual(Decimal(str(p_flt["value"])), Decimal("0.100000000000000002"))
                self.assertEqual(p_flt["copies_log2"], 523262770.95)
                self.assertEqual(p_flt["inner_classical_ops_log2"], 0.11)
                self.assertEqual(p_dec["value"], 0.11)
                self.assertEqual(p_dec["copies_log2"], 10.01)
                self.assertEqual(p_dec["inner_classical_ops_log2"], 5.01)
                self.assertNotIn("value_dec", p_dec)
                self.assertNotIn("copies_log2_dec", p_dec)
                self.assertNotIn("inner_classical_ops_log2_dec", p_dec)

                rec_err = qc.evaluate_spec({"preset_id": "mock-provider-raise", "problem_family": "ring_lwe_fhe"})
                self._check_schema_v1(rec_err)
                self.assertEqual(rec_err["applicability_status"], "unknown")
                self.assertIn("simulated malformed provider input", rec_err["applicability_reason"])
        finally:
            mpmath.mp.dps, mp_iv.dps = old_mp_dps, old_iv_dps
            qc._STAGING_ROOT = orig_root
            qc._PRESETS_PATH = orig_presets_path
            qc.load_presets_catalog.cache_clear()

        agents_txt = (staging / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("value_dec", agents_txt)
        self.assertIn("copies_log2_dec", agents_txt)

        # 2. Schinzel / Kummer dyadic, m=12, abelian-CM, & mixed radical entanglements + Remark 23.10 scoping:
        for d_cyc, a_cyc, m_iso in ((4, -1, 8), (4, -16, 8), (4, -36, 12), (4, -576, 12), (8, -16, 16), (16, -256, 32), (8, -1, 16)):
            nf_c = number_field_towers_iv.analyze_number_field_spec({"field_type": "radical", "d": d_cyc, "radicand_a": a_cyc})
            self.assertTrue(nf_c["part23_applicable"])
            self.assertTrue(nf_c["is_cyclotomic_isomorphic"])
            self.assertEqual(nf_c["isomorphic_cyclotomic_conductor"], m_iso)
            self.assertEqual(nf_c["maximal_totally_real_subfield_degree"], d_cyc // 2)
            self.assertEqual(nf_c["n_K_star"], d_cyc)
            self.assertEqual(nf_c["k_K_star"], 1)
        rec_4_m36 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"field_type": "radical", "d": 4, "radicand_a": -36, "k_lwe": 2, "m_samples": 2, "log2_q": 28, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        rec_m12_ref = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"ring_family": "cyclotomic", "conductor_m": 12, "k_lwe": 2, "m_samples": 2, "log2_q": 28, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        self._check_schema_v1(rec_4_m36)
        self.assertEqual(rec_4_m36["applicability_status"], "applicable")
        self.assertEqual(rec_4_m36["estimates"]["withheld_pending_transfer"], rec_m12_ref["estimates"]["withheld_pending_transfer"])
        self.assertEqual(rec_4_m36["estimates"]["complete_heuristic"], rec_m12_ref["estimates"]["complete_heuristic"])
        for grp_12 in ("complete_proved", "withheld_pending_transfer", "complete_heuristic", "bkz_baselines"):
            for row_12 in rec_4_m36["estimates"][grp_12]:
                self.assertNotEqual(row_12["evidence_tag"], "[Proved]")
        for w_12 in rec_4_m36["estimates"]["withheld_pending_transfer"]:
            self.assertIn("Remark 23.10", w_12["evidence_tag"])
            self.assertIn("Remark 23.10", w_12["scope_note"])
            self.assertTrue(any("Remark 23.10" in ob for ob in w_12["transfer_obligations"]))

        rec_8_m16 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"field_type": "radical", "d": 8, "radicand_a": -16, "k_lwe": 2, "m_samples": 2, "log2_q": 24, "sigma_s": 1.2, "sigma_e": 1.2},
        })
        self._check_schema_v1(rec_8_m16)
        self.assertEqual(rec_8_m16["applicability_status"], "applicable")
        self.assertEqual(rec_8_m16["estimates"]["withheld_pending_transfer"][0]["evidence_tag"], "[Proved]")

        for d_ab, a_ab, deg_f0_ab in ((4, -9, 2), (4, -100, 2), (8, -1296, 4)):
            nf_ab = number_field_towers_iv.analyze_number_field_spec({"field_type": "radical", "d": d_ab, "radicand_a": a_ab})
            self.assertFalse(nf_ab["part23_applicable"])
            self.assertEqual(nf_ab["part23_applicability_status"], "unknown")
            self.assertFalse(nf_ab["is_cyclotomic_isomorphic"])
            self.assertTrue(nf_ab["is_abelian_cm"])
            self.assertEqual(nf_ab["maximal_totally_real_subfield_degree"], deg_f0_ab)
            self.assertEqual((nf_ab["galois_closure_degree"], nf_ab["n_K_star"], nf_ab["k_K_star"]), (d_ab, d_ab, 1))
            rec_ab_isvp = qc.evaluate_spec({
                "problem_family": "ideal_svp",
                "parameters": {"field_type": "radical", "d": d_ab, "radicand_a": a_ab},
            })
            self._check_schema_v1(rec_ab_isvp)
            self.assertEqual(rec_ab_isvp["applicability_status"], "applicable")
            self.assertEqual(rec_ab_isvp["estimates"]["complete_proved"][0]["evidence_tag"], "[Proved]")

        for rad_unk_params in (
            {"ring_family": "radical", "d": 4, "radicand_a": -100, "k_lwe": 2, "m_samples": 2, "log2_q": 30, "sigma_s": 1.0, "sigma_e": 1.0},
            {"field_type": "radical", "d": 4, "radicand_a": -9, "k_lwe": 2, "m_samples": 2, "log2_q": 30, "sigma_s": 1.0, "sigma_e": 1.0},
            {"field_type": "radical", "d": 8, "radicand_a": -1296, "k_lwe": 2, "m_samples": 2, "log2_q": 32, "sigma_s": 1.2, "sigma_e": 1.2},
        ):
            rec_ab_unk = qc.evaluate_spec({"problem_family": "module_lwe", "parameters": rad_unk_params})
            self._check_schema_v1(rec_ab_unk)
            self.assertEqual(rec_ab_unk["applicability_status"], "unknown")
            self.assertEqual(rec_ab_unk["estimates"]["complete_proved"], [])
            self.assertEqual(rec_ab_unk["estimates"]["withheld_pending_transfer"], [])
            self.assertEqual(rec_ab_unk["estimates"]["complete_heuristic"], [])
            self.assertGreaterEqual(len(rec_ab_unk["estimates"]["bkz_baselines"]), 1)
            self.assertEqual(rec_ab_unk["parameters"]["kannan_rank_k_star"], 5)

        nf_12_3 = number_field_towers_iv.analyze_number_field_spec({"field_type": "radical", "d": 12, "radicand_a": 3})
        self.assertFalse(nf_12_3["part23_applicable"])
        self.assertEqual(nf_12_3["maximal_totally_real_subfield_degree"], 2)
        self.assertEqual((nf_12_3["galois_closure_degree"], nf_12_3["n_K_star"], nf_12_3["k_K_star"]), (24, 24, 6))

        for d_nc, a_nc, deg_f0_nc, exp_tup in (
            (12, -36, 2, (12, 12, 3)),
            (12, -9, 2, (24, 24, 3)),
            (24, -1296, 4, (48, 48, 3)),
        ):
            nf_nc = number_field_towers_iv.analyze_number_field_spec({"field_type": "radical", "d": d_nc, "radicand_a": a_nc})
            self.assertFalse(nf_nc["part23_applicable"])
            self.assertEqual(nf_nc["maximal_totally_real_subfield_degree"], deg_f0_nc)
            self.assertIn(f"F_0 of degree {deg_f0_nc}", nf_nc["reason"])
            self.assertNotIn("subfield Q ", nf_nc["reason"])
            self.assertEqual((nf_nc["galois_closure_degree"], nf_nc["n_K_star"], nf_nc["k_K_star"]), exp_tup)

        # 3. Non-dyadic cyclotomic Remark 23.10 conditional tags (`0` `[Proved]` rows) & `[Heuristic + Conditional CM lift]` tags:
        for m_cond in (729, 121, 625, 864, 503):
            r_mc = qc.evaluate_spec({
                "problem_family": "ring_lwe_fhe",
                "parameters": {"ring_family": "cyclotomic", "conductor_m": m_cond, "log2_q": 60, "sigma_e": 3.19, "show_beta_sweep": (m_cond == 729)},
            })
            self._check_schema_v1(r_mc)
            for grp_mc in ("complete_proved", "withheld_pending_transfer", "complete_heuristic", "bkz_baselines"):
                for row_mc in r_mc["estimates"][grp_mc]:
                    self.assertNotEqual(row_mc["evidence_tag"], "[Proved]")
            for w_mc in r_mc["estimates"]["withheld_pending_transfer"]:
                self.assertIn("Remark 23.10", w_mc["evidence_tag"])
                self.assertIn("Remark 23.10", w_mc["scope_note"])
                self.assertTrue(any("Remark 23.10" in ob for ob in w_mc["transfer_obligations"]))
            for h_mc in r_mc["estimates"]["complete_heuristic"]:
                joined_a = " ".join(h_mc["assumptions"]) if isinstance(h_mc.get("assumptions"), list) else str(h_mc.get("assumptions", ""))
                self.assertIn("Remark 23.10", joined_a)
            cm_rows = [r for r in r_mc["estimates"]["complete_heuristic"] if bool(r.get("conditional_cm_lift", False))]
            self.assertGreaterEqual(len(cm_rows), 1)
            for cr in cm_rows:
                self.assertEqual(cr["evidence_tag"], "[Heuristic + Conditional CM lift]")
                self.assertEqual(cr["evidence"], "[Heuristic + Conditional CM lift]")
            if m_cond == 729:
                for sw_r in r_mc["parameters"]["bkz_beta_sweep"]:
                    self.assertEqual(sw_r["evidence_tag"], "[Heuristic + Conditional CM lift]")

        for sw_256 in part3_bootstrap_iv.evaluate_bkz_beta_tradeoff_curve(256, 5, ell=8):
            self.assertEqual(sw_256["evidence_tag"], "[Heuristic + Conditional CM lift]")

        # 4. `beta` / `bkz_beta` validation, cross-slot conflicts, named-scheme override checks, and `evaluate_preset` delegation:
        for bad_b_key in ("beta", "bkz_beta"):
            for bad_b_val in ("inf", "nan", True, 10, -5, 999999):
                r_bb = qc.evaluate_spec({
                    "problem_family": "module_lwe",
                    "parameters": {"n": 256, "log2_q": 24, bad_b_key: bad_b_val},
                })
                self._check_schema_v1(r_bb)
                self.assertEqual(r_bb["applicability_status"], "unknown")

        # Equal duplicate `beta` / `bkz_beta` across top-level `spec` and `parameters` succeeds; unequal conflicts return `"unknown"`:
        r_dup_ok = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "beta": 100,
            "bkz_beta": 100,
            "show_beta_sweep": False,
            "parameters": {"n": 256, "log2_q": 24, "beta": 100, "bkz_beta": 100, "show_beta_sweep": False},
        })
        self._check_schema_v1(r_dup_ok)
        self.assertEqual(r_dup_ok["applicability_status"], "applicable")
        self.assertEqual(r_dup_ok["parameters"]["n"], 256)
        self.assertEqual(r_dup_ok["parameters"]["k_lwe"], 2)
        self.assertEqual(r_dup_ok["parameters"]["m_samples"], 2)
        self.assertEqual(r_dup_ok["parameters"]["kannan_rank_k_star"], 5)

        for conflict_spec in (
            {"problem_family": "module_lwe", "beta": 60, "parameters": {"n": 256, "log2_q": 24, "bkz_beta": 120}},
            {"problem_family": "module_lwe", "bkz_beta": 80, "parameters": {"n": 256, "log2_q": 24, "beta": 100}},
            {"problem_family": "module_lwe", "beta": 60, "bkz_beta": 120, "parameters": {"n": 256, "log2_q": 24}},
            {"problem_family": "module_lwe", "show_beta_sweep": True, "parameters": {"n": 256, "log2_q": 24, "show_beta_sweep": False}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-kem-512", "m_samples": 3}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-kem-512", "n": 512}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-kem-512", "k_lwe": 3}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-kem-512", "q": 12289}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-kem-512", "eta_cbd": 2}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-kem-512", "kannan_rank_R": 7}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-dsa-44", "k_rows": 6}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-dsa-44", "l_cols": 5}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-dsa-44", "m_samples": 2}},
            {"problem_family": "module_lwe", "parameters": {"scheme": "ml-dsa-44", "active_rank_R": 9}},
        ):
            r_conf = qc.evaluate_spec(conflict_spec)
            self._check_schema_v1(r_conf)
            self.assertEqual(r_conf["applicability_status"], "unknown")

        for kem_p, exp_m in (("ml-kem-512", 2), ("ml-kem-768", 3), ("ml-kem-1024", 4)):
            r_kem_p = qc.evaluate_preset(kem_p)
            got_m = r_kem_p["parameters"].get("m_samples", r_kem_p["parameters"].get("samples_m"))
            self.assertEqual(got_m, exp_m)

        buf_cli_conf = io.StringIO()
        with redirect_stdout(buf_cli_conf):
            rc_conf = qc.main([
                "--custom",
                json.dumps({"problem_family": "module_lwe", "parameters": {"n": 256, "log2_q": 24, "bkz_beta": 120}}),
                "--beta",
                "60",
                "--json",
            ])
        self.assertEqual(rc_conf, 0)
        rec_cli_conf = json.loads(buf_cli_conf.getvalue())
        self._check_schema_v1(rec_cli_conf)
        self.assertEqual(rec_cli_conf["applicability_status"], "unknown")

        for pid_bad_b, b_arg in (
            ("unit-svp-1024", 10),
            ("unit-svp-1024", 100),
            ("ml-kem-512", 30),
            ("ml-kem-512", "nan"),
        ):
            r_pb = qc.evaluate_preset(pid_bad_b, bkz_beta=b_arg)
            self._check_schema_v1(r_pb)
            self.assertEqual(r_pb["applicability_status"], "unknown")

        part5_base_specs = (
            ("unit_svp", {"n": 1024}),
            ("dual_dgs", {"n": 1024}),
            ("ideal_svp", {"n": 1024}),
            ("ideal_svp", {"ring_family": "cyclotomic", "conductor_m": 512}),
            ("z_lip", {"n": 3000}),
            ("barnes_wall_lip", {"m": 4096}),
        )
        for p5_fam, p5_params in part5_base_specs:
            for bad_b_key in ("beta", "bkz_beta"):
                for bad_b_val in ("nan", "inf", True, -5, 10, 100, 999999):
                    r_p5 = qc.evaluate_spec({"problem_family": p5_fam, "parameters": {**p5_params, bad_b_key: bad_b_val}})
                    self._check_schema_v1(r_p5)
                    self.assertEqual(r_p5["applicability_status"], "unknown")
            r_p5_sw = qc.evaluate_spec({"problem_family": p5_fam, "parameters": {**p5_params, "show_beta_sweep": True}})
            self._check_schema_v1(r_p5_sw)
            self.assertEqual(r_p5_sw["applicability_status"], "unknown")
            r_p5_top = qc.evaluate_spec({"problem_family": p5_fam, "beta": "nan", "parameters": dict(p5_params)})
            self._check_schema_v1(r_p5_top)
            self.assertEqual(r_p5_top["applicability_status"], "unknown")

        # 5. Module 09 consecutive Harder-Narasimhan jump `mu_1 - mu_2 = 4*kappa` (`kappa -> 0+` vs `kappa >= 3/32` at `eta = 2/5`):
        m09 = json.loads((staging / "modules" / "09_gl4_specht_murphy_ranktwo" / "stdout.json").read_text(encoding="utf-8"))
        lo_mu = m09["section_4_asai_and_form_obstruction"]["line_only_mu_reduction"]
        self.assertEqual(lo_mu["bounded_away_kappa0_threshold"], "3/32")
        self.assertEqual(lo_mu["constant_eta_for_kappa_ge_kappa0"], "2/5")
        diag_checks = {row["kappa"]: row for row in lo_mu["diagonal_split_hn_jump_checks"]}
        self.assertAlmostEqual(diag_checks[0.01]["hn_jump_mu1_minus_mu2"], 0.04, places=5)
        self.assertFalse(diag_checks[0.01]["clears_3_8_eta_2_5"])
        self.assertAlmostEqual(diag_checks[0.09375]["hn_jump_mu1_minus_mu2"], 0.375, places=5)
        self.assertTrue(diag_checks[0.09375]["clears_3_8_eta_2_5"])
        for g_row in lo_mu["general_N_asai_slope_checks"]:
            self.assertTrue(g_row["clears_kappa_ge_3_32_at_eta_2_5_in_1_run"])
            self.assertFalse(g_row["clears_kappa_to_0_at_constant_eta"])
            self.assertLessEqual(g_row["witness_consecutive_hn_jump_ub"], 0.0625)

    def test_18_c2_contracts_c0_iv_a0_override_exact_binary64_and_canonical_log2_q(self) -> None:
        """Verify Definition C.2 beta_input contracts, inner RankTwo propagation, C6R0 half-ULP override, exact binary64, _ivmax, _certified_c0_iv, and canonical log2_q."""
        from fractions import Fraction
        import mpmath
        from mpmath import iv
        import number_field_towers_iv
        import part3_bootstrap_iv

        old_iv, old_mp = iv.dps, mpmath.mp.dps
        iv.dps = 60
        mpmath.mp.dps = 60
        try:
            # 1. Exact IEEE-754 binary64 `1.1` (`2476979795053773 / 2^51 > 11/10`) vs `Decimal('1.1')`:
            iv_f11 = part3_bootstrap_iv._exact_scalar_to_iv(1.1, "bin64_1_1")
            iv_d11 = part3_bootstrap_iv._exact_scalar_to_iv(Decimal("1.1"), "dec_1_1")
            self.assertEqual(iv_f11.a, iv_f11.b)
            self.assertTrue(bool(iv_f11.a > iv_d11.b))

            # 2. Overlapping `_ivmax` intervals (`[1.0, 2.0]` vs `[1.5, 3.0]` -> `[1.5, 3.0]`):
            u_ov = iv.mpf(["1.0", "2.0"])
            v_ov = iv.mpf(["1.5", "3.0"])
            for m_ov in (part3_bootstrap_iv._ivmax(u_ov, v_ov), part3_bootstrap_iv._ivmax(v_ov, u_ov)):
                self.assertEqual(m_ov.a, iv.mpf("1.5").a)
                self.assertEqual(m_ov.b, iv.mpf("3.0").b)

            # 3. `C6R0` override boundary: `math.nextafter(math.log(6.0), math.inf)` vs `math.log(6.0)` and `iv.log(6).b`:
            ov_up = math.nextafter(math.log(6.0), math.inf)
            ov_up_iv = part3_bootstrap_iv._exact_scalar_to_iv(ov_up)
            self.assertTrue(bool(ov_up_iv.a > iv.log(iv.mpf(6)).b))

            sol_up_real = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                16, 4, ln_a0_override_f=ov_up, skip_inner_ranktwo=True
            )
            a0_up_real = part3_bootstrap_iv._dyadic_fraction(*sol_up_real["snapped_dyadics"]["a0"])
            self.assertGreater(a0_up_real, Fraction(6, 1))
            self.assertTrue(bool(part3_bootstrap_iv._iv_log_q(a0_up_real).a >= ov_up_iv.b))

            sol_up_cm = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                16, 2, ln_a0_override_f=ov_up, skip_inner_ranktwo=True
            )
            a0_up_cm = part3_bootstrap_iv._dyadic_fraction(*sol_up_cm["snapped_dyadics"]["a0"])
            self.assertGreater(a0_up_cm, Fraction(6, 1))
            self.assertTrue(bool(part3_bootstrap_iv._iv_log_q(a0_up_cm).a >= ov_up_iv.b))

            with self.assertRaises(ValueError):
                part3_bootstrap_iv.solve_and_certify_real_on_iv(
                    16,
                    4,
                    ln_a0_override_f=ov_up,
                    skip_inner_ranktwo=True,
                    _tamper_snaps_override=(("a0", 1536, -8),),
                )

            ov_tie = math.log(6.0)
            ov_tie_iv = part3_bootstrap_iv._exact_scalar_to_iv(ov_tie)
            sol_tie = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                16, 4, ln_a0_override_f=ov_tie, skip_inner_ranktwo=True
            )
            a0_tie = part3_bootstrap_iv._dyadic_fraction(*sol_tie["snapped_dyadics"]["a0"])
            self.assertEqual(a0_tie, Fraction(6, 1))
            self.assertTrue(bool(part3_bootstrap_iv._iv_log_q(a0_tie).a >= ov_tie_iv.b))

            ov_dec_ln6 = Decimal(part3_bootstrap_iv.format_iv_ub_decimal(iv.log(iv.mpf(6)), sig_digits=65))
            sol_dec = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                16, 4, ln_a0_override_f=ov_dec_ln6, skip_inner_ranktwo=True
            )
            a0_dec = part3_bootstrap_iv._dyadic_fraction(*sol_dec["snapped_dyadics"]["a0"])
            self.assertGreater(a0_dec, Fraction(6, 1))
            self.assertTrue(bool(part3_bootstrap_iv._iv_log_q(a0_dec).a >= part3_bootstrap_iv._exact_scalar_to_iv(ov_dec_ln6).b))

            # 4. Outward `_certified_c0_iv` monotonicity and enclosure (`zero * 1.0001`):
            for tau_q in (Fraction(31, 100), Fraction(1, 64)):
                c0_8 = part3_bootstrap_iv._certified_c0_iv(iv.mpf(8), tau_a=tau_q)
                c0_12 = part3_bootstrap_iv._certified_c0_iv(iv.mpf(12), tau_a=tau_q)
                c0_64 = part3_bootstrap_iv._certified_c0_iv(iv.mpf(64), tau_a=tau_q)
                c0_80 = part3_bootstrap_iv._certified_c0_iv(iv.mpf(80), tau_a=tau_q)
                c0_500 = part3_bootstrap_iv._certified_c0_iv(iv.mpf(500), tau_a=tau_q)
                self.assertTrue(bool(c0_8.a > 0 and c0_8.b < iv.mpf("0.25").a))
                self.assertTrue(bool(c0_8.a > c0_12.b > c0_64.b > c0_80.b))
                self.assertEqual(c0_80.b, c0_500.b)

            # 5. Definition C.2 `beta_input` contracts & inner `RankTwo_N` shared-grid propagation:
            self.assertGreaterEqual(
                part3_bootstrap_iv.default_real_on_c2_beta_ub(128, 10),
                part3_bootstrap_iv.min_real_on_c2_beta(128, 10),
            )
            self.assertGreaterEqual(
                part3_bootstrap_iv.default_cm_c2_beta_ub(256, 5),
                part3_bootstrap_iv.min_cm_c2_beta(256, 5),
            )
            with self.assertRaises(ValueError):
                part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(256, 5, beta_input=18496)
            with self.assertRaises(ValueError):
                part3_bootstrap_iv.solve_and_certify_real_on_iv(256, 10, beta_input=37120)

            rho_test = 180
            exp_rk2_lat = 2 * (128 * 128) + 2 + 128 * (5 * rho_test + 9 * 8 + 33) + rho_test
            self.assertEqual(
                part3_bootstrap_iv.bound_ranktwo_dyadic_approx_c2(128, rho_test),
                2 * exp_rk2_lat + rho_test + 24 * 128 + 2,
            )
            self.assertEqual(part3_bootstrap_iv.bound_ranktwo_general_top_approx_c2(1000), 8002)

            nf_27 = number_field_towers_iv.analyze_number_field_spec({"ring_family": "cyclotomic", "conductor_m": 27})
            tw_27 = number_field_towers_iv.evaluate_tower_part3_iv(nf_27, 6, is_cm_top=False)
            self.assertGreaterEqual(
                tw_27["top_level"]["beta_input_c2_ub"],
                part3_bootstrap_iv.min_real_on_c2_beta(9, 6),
            )
            for st_rec in tw_27["ranktwo_tower_steps"]:
                self.assertGreaterEqual(
                    st_rec["beta_input_c2_ub"],
                    part3_bootstrap_iv.min_real_on_c2_beta(st_rec["base_degree_N"], st_rec["weyl_rank_delta"]),
                )
        finally:
            iv.dps, mpmath.mp.dps = old_iv, old_mp

        # 6. Canonical `log2_q` works while removed legacy key `"l" + "g_q"` is cleanly rejected (`status == "unknown"`):
        removed_legacy_key = "l" + "g_q"
        rec_lq = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"n": 256, "k_lwe": 2, "log2_q": 24, "sigma_s": 1.0, "sigma_e": 1.0},
        })
        self._check_schema_v1(rec_lq)
        self.assertEqual(rec_lq["applicability_status"], "applicable")
        self.assertEqual(rec_lq["parameters"]["log2_q"], 24.0)

        for bad_lq_spec in (
            {"problem_family": "module_lwe", "parameters": {"n": 256, "k_lwe": 2, removed_legacy_key: 24, "sigma_s": 1.0, "sigma_e": 1.0}},
            {"problem_family": "module_lwe", "parameters": {"n": 256, "k_lwe": 2, "log2_q": 24, removed_legacy_key: 28}},
            {"problem_family": "module_lwe", "log2_q": 24, "parameters": {"n": 256, "k_lwe": 2, "log2_q": 28}},
            {"problem_family": "ring_lwe_fhe", "parameters": {"N": 32768, removed_legacy_key: 868}},
            {"problem_family": "module_lwe", "parameters": {"ring_family": "cyclotomic", "conductor_m": 729, removed_legacy_key: 28}},
        ):
            r_bad_lq = qc.evaluate_spec(bad_lq_spec)
            self._check_schema_v1(r_bad_lq)
            self.assertEqual(r_bad_lq["applicability_status"], "unknown")

    def test_19_eta_visits_c2_eta_bits_dyadic_cm_steps_exact_rd_ceil_and_dppvw22_citations(self) -> None:
        """Verify Part-5 eta visit outer-round growth, Definition C.2 eta_c2_bits, genuine CM RankTwo steps, exact rd_E ceiling, Prop 23.5(a) local Phase-B distinction, and [DPPvW22; Duc24] citations."""
        import mpmath
        from mpmath import iv
        import number_field_towers_iv
        import part3_bootstrap_iv

        old_iv, old_mp = iv.dps, mpmath.mp.dps
        iv.dps = 60
        mpmath.mp.dps = 60
        try:
            # 1. `evaluate_part5_e2e_proved_iv` and `solve_and_certify_*_iv` outer-round visit growth under `eta_override = Fraction(1, 2**32)`:
            eta_tiny = Fraction(1, 2 ** 32)
            p5_def = part3_bootstrap_iv.evaluate_part5_e2e_proved_iv(
                iv.mpf(2500),
                iv.mpf(2510),
                d_weights=4,
                tau=4,
                N_places=8,
                beta_input=20000,
                eta=Fraction(1, 16),
            )
            p5_tiny = part3_bootstrap_iv.evaluate_part5_e2e_proved_iv(
                iv.mpf(2500),
                iv.mpf(2510),
                d_weights=4,
                tau=4,
                N_places=8,
                beta_input=20000,
                eta=eta_tiny,
            )
            self.assertGreater(
                Decimal(p5_tiny["log2_total_visits_ub_dec"]),
                Decimal(p5_def["log2_total_visits_ub_dec"]) + Decimal("0.25"),
            )

            sol_r_def = part3_bootstrap_iv.solve_and_certify_real_on_iv(16, 4, skip_inner_ranktwo=True)
            sol_r_tiny = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                16, 4, eta_override=eta_tiny, skip_inner_ranktwo=True
            )
            self.assertGreater(
                Decimal(sol_r_tiny["log2_total_visits_ub_dec"]),
                Decimal(sol_r_def["log2_total_visits_ub_dec"]),
            )
            sol_cm_def = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(16, 2, skip_inner_ranktwo=True)
            sol_cm_tiny = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                16, 2, eta_override=eta_tiny, skip_inner_ranktwo=True
            )
            self.assertGreater(
                Decimal(sol_cm_tiny["log2_total_visits_ub_dec"]),
                Decimal(sol_cm_def["log2_total_visits_ub_dec"]),
            )

            # 2. Exact reduced `eta_c2_bits` (`10,005` on `Fraction(2**5000 - 1, 2**5004)`) + sub-floor `beta_input` rejection:
            eta_huge_bits = Fraction((1 << 5000) - 1, 1 << 5004)
            self.assertEqual(part3_bootstrap_iv.eta_c2_bits(eta_huge_bits), 10005)
            min_r_huge = part3_bootstrap_iv.min_real_on_c2_beta(8, 4, eta_q=eta_huge_bits)
            min_cm_huge = part3_bootstrap_iv.min_cm_c2_beta(16, 2, eta_q=eta_huge_bits)
            self.assertGreaterEqual(min_r_huge, 10005)
            self.assertGreaterEqual(min_cm_huge, 10005)

            sol_r_hb = part3_bootstrap_iv.solve_and_certify_real_on_iv(
                16, 4, eta_override=eta_huge_bits, skip_inner_ranktwo=True
            )
            self.assertGreaterEqual(sol_r_hb["beta_input_c2_bits"], min_r_huge)
            sol_cm_hb = part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                16, 2, eta_override=eta_huge_bits, skip_inner_ranktwo=True
            )
            self.assertGreaterEqual(sol_cm_hb["beta_input_c2_bits"], min_cm_huge)

            with self.assertRaises(ValueError):
                part3_bootstrap_iv.solve_and_certify_real_on_iv(
                    16, 4, eta_override=eta_huge_bits, beta_input=min_r_huge - 1, skip_inner_ranktwo=True
                )
            with self.assertRaises(ValueError):
                part3_bootstrap_iv.solve_and_certify_cm_bishape_iv(
                    16, 2, eta_override=eta_huge_bits, beta_input=min_cm_huge - 1, skip_inner_ranktwo=True
                )

            # 3. Genuine per-step dyadic CM `ranktwo_tower_steps` on `conductor_m = 32` (`is_cm_top=True`):
            nf_32 = number_field_towers_iv.analyze_number_field_spec({"ring_family": "cyclotomic", "conductor_m": 32})
            tw_32_cm = number_field_towers_iv.evaluate_tower_part3_iv(nf_32, 2, is_cm_top=True)
            steps_32 = tw_32_cm["ranktwo_tower_steps"]
            self.assertEqual(len(steps_32), 3)
            self.assertEqual([s["base_degree_N"] for s in steps_32], [1, 2, 4])
            for s_rec in steps_32:
                self.assertGreater(s_rec["log2_M_all_ub"], 100.0)
                self.assertGreater(s_rec["log2_D_ub"], 100.0)
            step_n4 = [s for s in steps_32 if s["base_degree_N"] == 4][0]
            self.assertAlmostEqual(step_n4["log2_M_all_ub"], 2486.87, places=1)
            self.assertIn("ranktwo_subtree_aggregate", tw_32_cm)

            # 4. Exact decimal/rational ceiling before binary64 conversion (`rd_E = "4.0000000000000001"` -> `m_tr_real_O_E == 5`):
            nf_ab_exact = number_field_towers_iv.analyze_number_field_spec({
                "ring_family": "abelian_real",
                "n": 4,
                "rd_E": "4.0000000000000001",
            })
            self.assertEqual(nf_ab_exact["m_tr_real_O_E"], 5)
            rec_ab_exact = qc.evaluate_spec({
                "problem_family": "module_lwe",
                "parameters": {"ring_family": "abelian_real", "n": 4, "rd_E": "4.0000000000000001", "k_lwe": 2, "m_samples": 2, "log2_q": 48},
            })
            self._check_schema_v1(rec_ab_exact)
            self.assertEqual(rec_ab_exact["parameters"]["field_analysis"]["m_tr_real_O_E"], 5)
            self.assertIn("repository's Phase-B", rec_ab_exact["applicability_reason"])
            self.assertIn("Proposition 23.5(a)", rec_ab_exact["applicability_reason"])
        finally:
            iv.dps, mpmath.mp.dps = old_iv, old_mp

        # 5. `[DPPvW22; Duc24]` citation replacement and `0` stale `"DPW" + "25"` tokens across the repository root:
        rec_zlip = qc.evaluate_preset("z-lip-3000")
        self._check_schema_v1(rec_zlip)
        self.assertIn("[DPPvW22; Duc24]", rec_zlip["comparison_summary"])
        self.assertIn("[DPPvW22; Duc24]", rec_zlip["estimates"]["bkz_baselines"][0]["notes"])
        stale_dpw_tok = "DPW" + "25"
        repo_root = Path(__file__).resolve().parent.parent
        readme_txt = (repo_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("[DPPvW22]", readme_txt)
        self.assertIn("[Duc24]", readme_txt)
        for p_chk in sorted(repo_root.rglob("*")):
            if p_chk.is_file() and p_chk.suffix in {".md", ".py", ".json"}:
                self.assertNotIn(stale_dpw_tok, p_chk.read_text(encoding="utf-8"), f"Stale token in {p_chk}")

    def test_20_unit_ideal_c2_notes_and_oversized_rational_overflow_fail_closed(self) -> None:
        """Verify explicit unit-ideal HNF entry bits <= 1 Definition C.2 notes and fail-closed OverflowError guards."""
        from fractions import Fraction
        import number_field_towers_iv

        # 1. Explicit `unit ideals U_i = O_E` / `unit ideals U_i = O_K` (`d_i = 1, HNF entry bits <= 1`) root Definition C.2 notes:
        for cond_m in (12, 16):
            rec_nf = qc.evaluate_spec({
                "problem_family": "module_lwe",
                "parameters": {
                    "ring_family": "cyclotomic",
                    "conductor_m": cond_m,
                    "k_lwe": 2,
                    "m_samples": 2,
                    "log2_q": 28,
                },
            })
            self._check_schema_v1(rec_nf)
            self.assertEqual(rec_nf["applicability_status"], "applicable")
            w_by_id = {r["algorithm_id"]: r["scope_note"] for r in rec_nf["estimates"]["withheld_pending_transfer"]}
            self.assertIn("unit ideals U_i = O_E, d_i = 1, HNF entry bits <= 1", w_by_id["real_subfield_tower_subroutine_iv"])
            self.assertIn("unit ideals U_i = O_K, d_i = 1, HNF entry bits <= 1", w_by_id["conditional_cm_bishape_tower_subroutine_iv"])

        # 2. Oversized rationals/decimals/ints fail closed to schema-valid `"unknown"` (`0` uncaught `OverflowError`):
        huge_rat = str(10**400) + "/1"
        neg_huge_rat = "-" + str(10**400) + "/1"
        oversized_vals = (
            huge_rat,
            neg_huge_rat,
            "1e400",
            "-1e400",
            10**400,
            Fraction(10**400, 1),
            10**5000,
        )
        param_cases = (
            ("module_lwe", {"ring_family": "abelian_real", "n": 4, "k_lwe": 2, "m_samples": 2, "log2_q": 48}, "rd_E"),
            ("ideal_svp", {"n": 1024, "field_type": "cm_bounded_rd"}, "rd_K"),
            ("module_lwe", {"n": 256, "k_lwe": 2, "m_samples": 2}, "log2_q"),
            ("module_lwe", {"n": 256, "k_lwe": 2, "m_samples": 2, "log2_q": 24}, "sigma_s"),
            ("ring_lwe_fhe", {"N": 1024, "log2_q": 40, "secret_dist": "Ternary"}, "sigma_e"),
            ("code_based", {"scheme": "qc-lee-kem-512", "m": 512, "q": 65521}, "lee_weight"),
            ("ntru", {"n": 509, "q": 2048}, "secret_l2_norm"),
            ("falcon", {"n": 512, "q": 12289}, "norm_over_sqrt_q"),
            ("dual_dgs", {"n": 1024}, "eps_tv"),
            ("falcon", {"n": 512}, "q"),
            ("ntru", {"n": 509}, "q"),
            ("code_based", {"scheme": "qc-lee-kem-512", "m": 512}, "q"),
            ("unit_svp", {"k_mod2_rank": 1}, "n"),
            ("barnes_wall_lip", {}, "m"),
        )
        for fam_k, base_p, bad_key in param_cases:
            for bad_v in oversized_vals:
                rec_bad = qc.evaluate_spec({"problem_family": fam_k, "parameters": {**base_p, bad_key: bad_v}})
                self._check_schema_v1(rec_bad)
                self.assertEqual(rec_bad["applicability_status"], "unknown")

        # Also check near-`sys.float_info.max` `rd_E` where `t0_can * rd_E` overflows `binary64`, plus direct general-NF API:
        for near_ov in (huge_rat, "1.75e308"):
            rec_near = qc.evaluate_spec({
                "problem_family": "module_lwe",
                "parameters": {"ring_family": "abelian_real", "n": 4, "k_lwe": 2, "m_samples": 2, "log2_q": 48, "rd_E": near_ov},
            })
            self._check_schema_v1(rec_near)
            self.assertEqual(rec_near["applicability_status"], "unknown")
            rec_nf_direct = number_field_towers_iv.evaluate_general_number_field_query({
                "problem_family": "module_lwe",
                "parameters": {"ring_family": "abelian_real", "n": 4, "k_lwe": 2, "m_samples": 2, "log2_q": 48, "rd_E": near_ov},
            })
            self._check_schema_v1(rec_nf_direct)
            self.assertEqual(rec_nf_direct["applicability_status"], "unknown")

        # 3. Direct `analyze_number_field_spec` raises `ValueError` (never `OverflowError`) on oversized inputs:
        for bad_nf_val in (*oversized_vals, "1.75e308"):
            with self.assertRaises(ValueError) as cm_nf:
                number_field_towers_iv.analyze_number_field_spec({
                    "ring_family": "abelian_real",
                    "n": 4,
                    "rd_E": bad_nf_val,
                })
            self.assertNotIsInstance(cm_nf.exception, OverflowError)

        # 4. CLI subprocess verification for both `--spec` (default JSON) and `--custom ... --json`:
        repo_root = Path(__file__).resolve().parent.parent
        env_clean = dict(os.environ)
        env_clean["PYTHONDONTWRITEBYTECODE"] = "1"
        cli_spec_payload = json.dumps({
            "problem_family": "module_lwe",
            "parameters": {
                "ring_family": "abelian_real",
                "n": 4,
                "k_lwe": 2,
                "m_samples": 2,
                "log2_q": 48,
                "rd_E": huge_rat,
            },
        })
        for cli_args in (
            ["evaluator/query_costs.py", "--spec", cli_spec_payload],
            ["evaluator/query_costs.py", "--spec", cli_spec_payload, "--json"],
            ["evaluator/query_costs.py", "--custom", cli_spec_payload, "--json"],
            ["evaluator/number_field_towers_iv.py", "--spec", cli_spec_payload],
        ):
            proc_cli = subprocess.run(
                [sys.executable, "-I", "-B", "-O", "-W", "error", *cli_args],
                cwd=str(repo_root),
                env=env_clean,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_cli.returncode, 0, proc_cli.stderr or proc_cli.stdout)
            rec_cli_out = json.loads(proc_cli.stdout)
            self._check_schema_v1(rec_cli_out)
            self.assertEqual(rec_cli_out["applicability_status"], "unknown")

    def test_21_evaluator_cli_huge_json_and_prep_leaf_invariants(self) -> None:
        """
        Verify:
          (a) `query_costs.py` evaluates representative presets when `sys.modules['numpy'] = None`,
          (b) CLI `--spec` / `--custom` handles >4300-digit unquoted JSON integer literals and non-object
              JSON payloads with exit code 0 and schema-valid `applicability_status == 'unknown'`,
          (c) all four standard `Falcon` / `NTRU` presets return `'unknown'` while weak-key presets and
              `'weak_key'` aliases return `'applicable'`, and
          (d) `[Proved]` `_iv_log2_mul_rev_ub` uses pure `Definition A.8` schoolbook `10 * b^2`, the fixed
              62-bit RNS runtime pool enforces `RNS_62BIT_CERTIFIED_MAX = 512`, and huge `beta_in_bits`
              leaves route cleanly through the three-octave dynamic-word `(2^(w-1), 2^(w+2))` prime band.
        """
        repo_root = Path(__file__).resolve().parent.parent
        env_clean = dict(os.environ)
        env_clean["PYTHONDONTWRITEBYTECODE"] = "1"

        # (a) Subprocess blocking `numpy` import (`sys.modules['numpy'] = None`):
        np_free_code = (
            "import sys\n"
            "sys.modules['numpy'] = None\n"
            "sys.path.insert(0, 'evaluator')\n"
            "import query_costs as qc\n"
            "for pid in ('unit-svp-1024', 'ml-kem-512', 'falcon-512-standard', 'ntru-hrss-701'):\n"
            "    r = qc.evaluate_preset(pid)\n"
            "    if r.get('schema_version') != '1.0':\n"
            "        raise RuntimeError(f'Bad schema on {pid}')\n"
        )
        proc_np = subprocess.run(
            [sys.executable, "-I", "-B", "-O", "-W", "error", "-c", np_free_code],
            cwd=str(repo_root),
            env=env_clean,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc_np.returncode, 0, proc_np.stderr or proc_np.stdout)

        # (b) CLI >4300-digit unquoted JSON integer literal (`int_max_str_digits` ValueError) & non-object JSON:
        huge_unquoted_json = '{"problem_family": "unit_svp", "parameters": {"n": ' + ("9" * 5000) + "}}"
        for bad_cli_json in (huge_unquoted_json, "[1, 2, 3]"):
            for script_rel in ("evaluator/query_costs.py", "evaluator/number_field_towers_iv.py"):
                proc_bad = subprocess.run(
                    [sys.executable, "-I", "-B", "-O", "-W", "error", script_rel, "--spec", bad_cli_json],
                    cwd=str(repo_root),
                    env=env_clean,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc_bad.returncode, 0, proc_bad.stderr or proc_bad.stdout)
                rec_bad = json.loads(proc_bad.stdout)
                self._check_schema_v1(rec_bad)
                self.assertEqual(rec_bad["applicability_status"], "unknown")

        # (c) Standard `Falcon` / `NTRU` `'unknown'` vs. weak-key `'applicable'`:
        for std_pid in ("falcon-512-standard", "falcon-1024-standard", "ntru-hps-2048-509", "ntru-hrss-701"):
            rec_std = qc.evaluate_preset(std_pid)
            self._check_schema_v1(rec_std)
            self.assertEqual(rec_std["applicability_status"], "unknown")
            self.assertEqual(rec_std["estimates"]["complete_proved"], [])
            self.assertEqual(rec_std["estimates"]["withheld_pending_transfer"], [])
            self.assertEqual(rec_std["estimates"]["complete_heuristic"], [])
            self.assertGreaterEqual(len(rec_std["estimates"]["bkz_baselines"]), 1)

        for wk_pid in ("falcon-512-weak-key", "falcon-1024-weak-key", "ntru-cyclotomic-512-weak-key"):
            rec_wk = qc.evaluate_preset(wk_pid)
            self._check_schema_v1(rec_wk)
            self.assertEqual(rec_wk["applicability_status"], "applicable")

        rec_falc_wk_alias = qc.evaluate_spec({"problem_family": "falcon", "parameters": {"n": 512, "key_regime": "weak_key"}})
        self._check_schema_v1(rec_falc_wk_alias)
        self.assertEqual(rec_falc_wk_alias["applicability_status"], "applicable")
        rec_ntru_wk_alias = qc.evaluate_spec({
            "problem_family": "ntru",
            "parameters": {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic", "weak_key": True},
        })
        self._check_schema_v1(rec_ntru_wk_alias)
        self.assertEqual(rec_ntru_wk_alias["applicability_status"], "applicable")

        # (d) `[Proved]` schoolbook `10 * b^2`, 62-bit RNS pool cap (`<= 512`), and dynamic-word routing above 62-bit octave:
        _iv = qc.core_part5_iv.iv
        sb_8192 = qc.core_part5_iv._iv_log2_ub(_iv.mpf(10) * (_iv.mpf(8192) ** 2))
        self.assertEqual(qc.core_part5_iv._iv_log2_mul_rev_ub(8192), sb_8192)
        self.assertGreater(
            float(qc.core_part5_iv._iv_log2_mul_rev_ub(8192)),
            float(qc.core_part5_iv._iv_log2_mul_rev_ub(8192, allow_heuristic_fast_mul=True)),
        )
        self.assertEqual(len(qc.core_part5_iv.get_rns_primes_62bit(512)), 512)
        with self.assertRaises((RuntimeError, ValueError)):
            qc.core_part5_iv.get_rns_primes_62bit(513)
        with self.assertRaises((RuntimeError, ValueError)):
            qc.core_part5_iv.rns_mw01_row_hnf([[1 << 11000]])

        huge_beta = 10 ** 18
        rec_huge_beta = qc.evaluate_spec({
            "problem_family": "unit_svp",
            "parameters": {"n": 1024, "k_mod2_rank": 1, "beta_in_bits": huge_beta},
        })
        self._check_schema_v1(rec_huge_beta)
        self.assertEqual(rec_huge_beta["applicability_status"], "applicable")
        c0_1024 = qc.core_part5_iv.certified_dual_norm_c0_iv(1024, tau_a=1.0 / 64.0)
        log2_R_1024 = qc.core_part5_iv._iv_log2_ub(_iv.mpf(max(1.0, c0_1024["R1_on_b"])) ** 2)
        a0_sb_huge = qc.core_part5_iv.eval_a0_short_dual_iv(1024, beta_in_bits=huge_beta, mode="proved", use_rns_mw01=False)
        on_sb_huge = qc.core_part5_iv.eval_part5_core_iv(
            "proved", 1024, 1, log2_R_val=log2_R_1024, log2_R1_sq=log2_R_1024,
            allow_4b_imin2=False, beta_in_bits=huge_beta, use_rns_mw01=False,
        )
        _, exp_e2e_sb_huge = qc.core_part5_iv._iv_ceil_dec_and_float(
            qc.core_part5_iv._iv_log2_sum_ub([
                str(on_sb_huge["log2_G_total_schoolbook_dec"]),
                str(a0_sb_huge["log2_G_total_schoolbook_dec"]),
            ]),
            2,
        )
        self.assertEqual(rec_huge_beta["estimates"]["complete_proved"][0]["value"], exp_e2e_sb_huge)

        # (e) Preset `unit-svp-8192-odd`, Falcon `p2_sparsification` & non-12289 `q`, custom NTRU/ML-DSA, CLI `--custom ""` & labels:
        rec_u8192_odd = qc.evaluate_preset("unit-svp-8192-odd")
        self._check_schema_v1(rec_u8192_odd)
        self.assertEqual(rec_u8192_odd["estimates"]["complete_proved"][0]["value"], 672.34)
        human_u8192 = qc._format_human_report(rec_u8192_odd)
        self.assertIn("Algebraic pitfalls:", human_u8192)
        self.assertIn("Potential improvements:", human_u8192)
        buf_lp = io.StringIO()
        with redirect_stdout(buf_lp):
            self.assertEqual(qc.main(["--list-presets"]), 0)
        self.assertIn("preset IDs +", buf_lp.getvalue())

        self.assertEqual(
            qc.evaluate_spec({"problem_family": "falcon", "parameters": {"n": 512, "key_regime": "p2_sparsification", "p2_exponent_s": 0}})["applicability_status"],
            "inapplicable",
        )
        for s_p2 in (1, 300):
            rec_p2 = qc.evaluate_spec({"problem_family": "falcon", "parameters": {"n": 512, "key_regime": "p2_sparsification", "p2_exponent_s": s_p2}})
            self._check_schema_v1(rec_p2)
            self.assertEqual(rec_p2["applicability_status"], "unknown")
        rec_falc_alt_q = qc.evaluate_spec({"problem_family": "falcon", "parameters": {"n": 512, "q": 40961, "key_regime": "standard_ntrugen"}})
        self.assertEqual(rec_falc_alt_q["applicability_status"], "unknown")
        self.assertNotIn("1.82%", json.dumps(rec_falc_alt_q))
        self.assertNotIn("91/5000", json.dumps(rec_falc_alt_q))

        for ntru_unk_spec in (
            {"problem_family": "ntru", "parameters": {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic"}},
            {"problem_family": "ntru", "parameters": {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic", "sub_minkowski": False}},
            {"problem_family": "ntru", "parameters": {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic", "secret_l2_norm": 60.0}},
            {"problem_family": "ntru", "parameters": {"n": 512, "q": 2048, "ring_type": "power_of_two_cyclotomic", "weak_key": True, "sub_minkowski": False}},
            {"problem_family": "ntru", "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 2048}},
            {"problem_family": "ntru", "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 2048, "sub_minkowski": False}},
            {"problem_family": "ntru", "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 2048, "secret_l2_norm": 60.0}},
            {"problem_family": "ntru", "parameters": {"ring_family": "cyclotomic", "conductor_m": 1024, "q": 2048, "weak_key": True, "sub_minkowski": False}},
        ):
            r_nu = qc.evaluate_spec(ntru_unk_spec)
            self._check_schema_v1(r_nu)
            self.assertEqual(r_nu["applicability_status"], "unknown", f"Expected unknown for {ntru_unk_spec}")

        rec_dsa_d0 = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"scheme": "ml-dsa-44", "public_key_encoding": "uncompressed_t", "dropped_bits_d": 0},
        })
        self._check_schema_v1(rec_dsa_d0)
        self.assertEqual(rec_dsa_d0["applicability_status"], "applicable")
        rec_dsa_d13_bad = qc.evaluate_spec({
            "problem_family": "module_lwe",
            "parameters": {"scheme": "ml-dsa-44", "public_key_encoding": "uncompressed_t", "dropped_bits_d": 13},
        })
        self.assertEqual(rec_dsa_d13_bad["applicability_status"], "unknown")

        for empty_flag in ("--custom", "--spec"):
            proc_emp = subprocess.run(
                [sys.executable, "-I", "-B", "-O", "-W", "error", "evaluator/number_field_towers_iv.py", empty_flag, ""],
                cwd=str(repo_root),
                env=env_clean,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_emp.returncode, 0, proc_emp.stderr or proc_emp.stdout)
            rec_emp = json.loads(proc_emp.stdout)
            self._check_schema_v1(rec_emp)
            self.assertEqual(rec_emp["applicability_status"], "unknown")


if __name__ == "__main__":
    unittest.main()
