"""The manifest carries model facts only for poot; a cell poot refuses is recorded with poot's own text."""

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HARNESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS_DIR))

import bench  # noqa: E402
import observer  # noqa: E402
from result_contract import BUILD_IDENTITY_FIELDS  # noqa: E402
from runner_fixtures import BUILD_SHA, POOT_IDENTITY, run_fixture_runner, valid_single  # noqa: E402

REFUSAL = "exact model stub_model has no accepted Wgpu Decode route"


def manifest():
    return bench.load_toml(bench.BENCH_ROOT / "manifest.toml")


class ManifestTests(unittest.TestCase):
    def test_a_model_id_is_declared_once(self):
        ids = [model["id"] for model in manifest()["model"]]
        self.assertEqual(
            sorted({i for i in ids if ids.count(i) > 1}), [],
            "a model declared twice runs every one of its cells twice per repeat, and the rows pool into one cell",
        )

    def test_no_poot_entry_carries_a_hand_written_support_list(self):
        for model in manifest()["model"]:
            entry = model["frameworks"].get("poot")
            with self.subTest(model=model["id"]):
                self.assertIsNotNone(
                    entry,
                    "an undeclared framework is recorded unsupported: poot must be declared for every model",
                )
                self.assertNotIn(
                    "support",
                    entry,
                    "whether poot runs a model is the runner's answer (a refusal), never a manifest flag",
                )
                self.assertNotIn("reason", entry)

    def test_every_poot_cell_is_run(self):
        poot_cells = [
            (model["id"], scenario["id"], fw_cfg)
            for model, scenario, fw, fw_cfg in bench.cells(manifest())
            if fw == "poot"
        ]

        self.assertTrue(poot_cells)
        for model_id, scenario_id, fw_cfg in poot_cells:
            with self.subTest(model=model_id, scenario=scenario_id):
                self.assertTrue(bench.is_supported(fw_cfg))

    def test_external_tools_keep_their_checked_gaps(self):
        gaps = [
            (model["id"], fw)
            for model, _scenario, fw, fw_cfg in bench.cells(manifest())
            if fw != "poot" and not bench.is_supported(fw_cfg)
        ]

        self.assertIn(("phi-4", "candle"), gaps)
        for model in manifest()["model"]:
            for fw, fw_cfg in model["frameworks"].items():
                if fw != "poot":
                    # An absent key means "run" (that is poot's rule); an external tool says so explicitly.
                    self.assertIn("support", fw_cfg, f"{model['id']}/{fw}: declare support explicitly")
                if fw_cfg.get("support") is False:
                    self.assertTrue(fw_cfg.get("reason"), f"{model['id']}/{fw}: a known gap needs its reason")

    def test_gpu_classes_and_model_assignments_are_valid(self):
        m = manifest()
        classes = bench.validate_gpu_classes(m)
        self.assertTrue(classes, "manifest must declare at least one [[gpu_class]]")
        referenced = set()
        for model in m["model"]:
            with self.subTest(model=model["id"]):
                assigned = model.get("gpu_classes")
                self.assertTrue(assigned, f"{model['id']}: must declare non-empty gpu_classes")
                for cid in assigned:
                    self.assertIn(cid, classes)
                    referenced.add(cid)
        self.assertEqual(set(classes), referenced, "every declared [[gpu_class]] must be referenced by a model")
        for cid, cfg in classes.items():
            # Owner Q11: Secure first wherever a class allows it.
            if "SECURE" in cfg["clouds"]:
                self.assertEqual(cfg["clouds"][0], "SECURE", f"{cid}: SECURE must come before COMMUNITY")

    def test_gpu_class_validator_rejects_v1_and_cut_fields(self):
        base = {
            "gpu_class": [
                {
                    "id": "rtx3090",
                    "gpu_types": ["NVIDIA GeForce RTX 3090"],
                    "clouds": ["SECURE", "COMMUNITY"],
                    "image": "ghcr.io/kikijiki/poot-bench:latest",
                    "container_disk_gb": 120,
                    "min_cuda": "12.8",
                    "max_price_per_hour": 0.50,
                    "idle_ttl_min": 15,
                    "max_age_h": 12,
                }
            ],
            "model": [{"id": "qwen3-0.6b", "gpu_classes": ["rtx3090"]}],
        }
        self.assertIn("rtx3090", bench.validate_gpu_classes(base))
        for forbidden in ({"max_pods": 2}, {"park": True}, {"minDownloadMbps": 500}):
            bad = {
                "gpu_class": [{**base["gpu_class"][0], **forbidden}],
                "model": base["model"],
            }
            with self.subTest(forbidden=forbidden):
                with self.assertRaisesRegex(ValueError, "unknown field"):
                    bench.validate_gpu_classes(bad)
        unknown_ref = {
            "gpu_class": base["gpu_class"],
            "model": [{"id": "qwen3-0.6b", "gpu_classes": ["nonexistent"]}],
        }
        with self.assertRaisesRegex(ValueError, "unknown gpu_classes"):
            bench.validate_gpu_classes(unknown_ref)

    def test_plan_cells_from_empty_results_lists_every_required_cell_and_tracks_verified(self):
        m = manifest()
        manifest_path = bench.BENCH_ROOT / "manifest.toml"
        with tempfile.TemporaryDirectory() as empty_dir:
            plan = bench.plan_cells(m, manifest_path, results_dir=empty_dir, repeats=5)
            expected_count = sum(
                len(model["gpu_classes"])
                for model, _scen, _fw, fw_cfg in bench.cells(m)
                if bench.is_supported(fw_cfg)
            )
            self.assertEqual(plan["summary"]["total_required"], expected_count)
            self.assertEqual(plan["summary"]["missing"], expected_count)
            self.assertEqual(plan["summary"]["verified"], 0)
            self.assertEqual(plan["summary"]["unverified"], 0)
            self.assertEqual(len(plan["cells"]), expected_count)
            self.assertTrue(all(c["status"] == "missing" and c["repeats_needed"] == 5 for c in plan["cells"]))

        # A populated results root with 5 tight repeats marks that cell verified and drops it from planned cells,
        # while a cell with only 2 repeats is reported as unverified with repeats_have=2, repeats_needed=5.
        with tempfile.TemporaryDirectory() as results_dir:
            root = Path(results_dir)
            for r in range(1, 6):
                d = root / f"2026-12-01-rtx3090-qwen2-5-0-5b-000000-r{r}"
                d.mkdir()
                (d / "env.json").write_text(json.dumps({
                    "captured_at_utc": "2026-12-01T00:00:00+00:00",
                    "gpu_name": "NVIDIA GeForce RTX 3090",
                    "gpu_driver": "570.124",
                    "cpu": "AMD EPYC 7763",
                    "image_digest": "sha256:abc",
                }))
                row = {
                    **valid_single(),
                    "status": "ok",
                    "binary_sha256": "a" * 64,
                    "model": "qwen2.5-0.5b",
                    "scenario": "decode-128",
                    "framework": "poot",
                    "backend": "ptx",
                    "device": "NVIDIA GeForce RTX 3090",
                    "precision": "bf16",
                    "decode_tok_s": 100.0 + r * 0.2,
                    "ttft_ms": 10.0 + r * 0.05,
                    "tpot_ms": 10.0 - r * 0.02,
                    "e2e_ms": 1290.0,
                    "page_cache": {"warm": True, "major_faults": 0},
                }
                (d / "results.jsonl").write_text(json.dumps(row) + "\n")
            for r in range(1, 3):
                d = root / f"2026-12-01-rtx3090-qwen3-0-6b-000000-r{r}"
                d.mkdir()
                (d / "env.json").write_text(json.dumps({
                    "captured_at_utc": "2026-12-01T00:00:00+00:00",
                    "gpu_name": "NVIDIA GeForce RTX 3090",
                    "gpu_driver": "570.124",
                    "cpu": "AMD EPYC 7763",
                    "image_digest": "sha256:abc",
                }))
                row = {
                    **valid_single(),
                    "status": "ok",
                    "binary_sha256": "a" * 64,
                    "model": "qwen3-0.6b",
                    "scenario": "decode-128",
                    "framework": "poot",
                    "backend": "ptx",
                    "device": "NVIDIA GeForce RTX 3090",
                    "precision": "bf16",
                    "decode_tok_s": 90.0 + r * 0.1,
                    "ttft_ms": 11.0,
                    "tpot_ms": 11.0,
                    "e2e_ms": 1419.0,
                    "page_cache": {"warm": True, "major_faults": 0},
                }
                (d / "results.jsonl").write_text(json.dumps(row) + "\n")

            filtered = bench.plan_cells(
                m,
                manifest_path,
                results_dir=results_dir,
                repeats=5,
                scenario_filter="decode-128",
                gpu_class_filter="rtx3090",
            )
            by_key = {(c["model"], c["framework"]): c for c in filtered["cells"]}
            self.assertNotIn(("qwen2.5-0.5b", "poot"), by_key, "5 verified repeats must drop cell from plan")
            self.assertEqual(filtered["summary"]["verified"], 1)
            q3 = by_key[("qwen3-0.6b", "poot")]
            self.assertEqual(q3["status"], "unverified")
            self.assertEqual(q3["repeats_have"], 2)
            self.assertEqual(q3["repeats_needed"], 5)


def refusing_runner(directory, payload):
    """A runner that reports `payload` as its result line and exits 0, as the poot runner does on a refusal."""
    path = Path(directory) / "refuser"
    path.write_text(f"#!/bin/sh\nprintf '%s\\n' '{json.dumps(payload)}'\n", encoding="ascii")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def refusal_payload(**overrides):
    payload = {
        "framework": "poot",
        **{field: POOT_IDENTITY[field] for field in BUILD_IDENTITY_FIELDS},
        "backend": "wgpu",
        "mode": "single",
        "precision": "bf16",
        "status": "unsupported",
        "reason": REFUSAL,
    }
    return payload | overrides


def run_poot_cell(binary, *, fw_cfg=None):
    with (
        mock.patch.object(observer, "run_observed", side_effect=run_fixture_runner),
        mock.patch.dict(os.environ, {"POOT_BENCH_BACKEND": "wgpu"}),
    ):
        return bench.run_cell(
            model={"id": "fixture", "match_precision": "bf16"},
            scen={"id": "single", "gen_tokens": 4},
            fw="poot",
            fw_cfg=fw_cfg or {"precision": "bf16"},
            runners={"poot": {"bin": str(binary), "cmd": ["{bin}"]}},
            models_dir=".",
            suite={},
            interval_ms=50,
            device="fixture-gpu",
        )


class RefusalTests(unittest.TestCase):
    def test_a_cell_the_runner_refuses_is_recorded_with_the_runners_own_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = run_poot_cell(refusing_runner(tmp, refusal_payload()))

        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["reason"], REFUSAL)
        self.assertEqual(row["build_sha"], BUILD_SHA)
        self.assertEqual({field: row[field] for field in BUILD_IDENTITY_FIELDS}, {
            field: POOT_IDENTITY[field] for field in BUILD_IDENTITY_FIELDS
        })
        self.assertEqual(row["backend"], "wgpu")

    def test_the_manifest_has_no_say_when_the_runner_answers(self):
        # A poot entry says nothing about support, so a runner that measures is recorded as ok.
        with tempfile.TemporaryDirectory() as tmp:
            measured = valid_single() | {"backend": "wgpu"}
            row = run_poot_cell(refusing_runner(tmp, measured))

        self.assertEqual(row["status"], "ok")

    def test_a_refusal_without_a_reason_is_an_error_not_a_silent_unsupported(self):
        for payload in (
            refusal_payload(reason=""),
            {k: v for k, v in refusal_payload().items() if k != "reason"},
        ):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                row = run_poot_cell(refusing_runner(tmp, payload))

            self.assertEqual(row["status"], "error")
            self.assertIn("reason", row["reason"])

    def test_a_refusal_names_the_build_and_backend_it_came_from(self):
        for payload in (
            refusal_payload(backend="rocm"),
            refusal_payload(build_profile="debug"),
            *({k: v for k, v in refusal_payload().items() if k != field} for field in BUILD_IDENTITY_FIELDS),
        ):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                row = run_poot_cell(refusing_runner(tmp, payload))

            self.assertEqual(row["status"], "error")
            self.assertIn("invalid runner result", row["reason"])


if __name__ == "__main__":
    unittest.main()
