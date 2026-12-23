"""Persistent-server scenarios (`serve-throughput` and `real-usage-serve`): result contract, cell identity,
manifest cells, `run_cell` integration, `runners.toml` Rust `poot-orchestrator serve-cell` routing, and
performance-page generation.

The Python `benchmarks/runners/serve/` scripts are retired in favour of the Rust-native serving benchmark
engine inside `crates/poot-orchestrator/src/serve_bench/` (POOT-1791, Spec POOT-1792).
"""

import json
import os
import re
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HARNESS_DIR = Path(__file__).resolve().parents[1]
BENCH_ROOT = HARNESS_DIR.parent
sys.path.insert(0, str(HARNESS_DIR))

import bench  # noqa: E402
import observer  # noqa: E402
import performance_receipt as receipts  # noqa: E402
import result_contract as contract  # noqa: E402
from runner_fixtures import POOT_IDENTITY, run_fixture_runner  # noqa: E402
from schema_validator import schema_errors  # noqa: E402
from test_benchmark_compare import DEVICE, DRIVER, HOST_CPU, verdicts  # noqa: E402
from test_perf_page import ROW as PAGE_ROW, generate_classes, write_set  # noqa: E402

PROMPT = 128
OUTPUT = 128
SCENARIO = {
    "id": "serve-throughput",
    "kind": "serve",
    "concurrency": 4,
    "prompt_tokens": PROMPT,
    "output_tokens": OUTPUT,
    "warmup_requests": 8,
    "requests": 32,
}
REAL_USAGE_SCENARIO = {
    "id": "real-usage-serve",
    "kind": "serve",
    "corpus": "real-usage-v1",
    "concurrency": 1,
    "prompt_lengths": [512, 1024, 2048, 4096, 8192],
    "prompt_tokens": 8192,
    "output_tokens": OUTPUT,
    "warmup_requests": 2,
    "requests": 20,
}


def serve_request(i=0, *, ttft=20.0, e2e=148.0, tokens=OUTPUT, prompt=PROMPT, itl=None):
    rec = {
        "ok": True,
        "ttft_ms": ttft + i * 0.1,
        "e2e_ms": e2e + i * 0.1,
        "tokens": tokens,
        "prompt_tokens": prompt,
    }
    if itl is not None:
        rec["itl_ms"] = itl
    return rec


def serve_payload(framework="poot", *, concurrency=4, requests=None, wall_ms=1000.0, slots=None, prompt_tokens=PROMPT, **overrides):
    payload = {
        "framework": framework,
        "precision": "bf16",
        "mode": "serve",
        "backend": "ptx" if framework == "poot" else "cuda",
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "output_tokens": OUTPUT,
        "server_slots": concurrency if slots is None else slots,
        "wall_ms": wall_ms,
        "requests": [serve_request(i, prompt=prompt_tokens) for i in range(32)] if requests is None else requests,
    }
    if framework == "poot":
        payload.update({k: v for k, v in POOT_IDENTITY.items() if k != "prefill_chunk"}, family="qwen3")
    else:
        payload["framework_version"] = "fixture-1"
    return {**payload, **overrides}


def validate(payload, framework="poot", base_scenario=None, **scenario):
    scen = {**(base_scenario or SCENARIO), **scenario}
    return contract.validate_runner_result(
        payload,
        framework=framework,
        precision="bf16",
        scenario=scen,
        gen_tokens=OUTPUT,
        backend=payload.get("backend") if framework == "poot" else None,
    )


class ContractTests(unittest.TestCase):
    def errors(self, payload, **kwargs):
        with self.assertRaises(contract.ResultValidationError) as raised:
            validate(payload, **kwargs)
        return raised.exception.errors

    def test_a_valid_serve_run_aggregates_the_requests_into_throughput_and_percentiles(self):
        prepared = validate(serve_payload(wall_ms=2000.0))
        summary = prepared["serve"]
        self.assertEqual(summary["output_tok_s"], 32 * OUTPUT / 2.0)
        self.assertEqual((summary["requests"], summary["failed_requests"], summary["concurrency"]), (32, 0, 4))
        self.assertAlmostEqual(summary["ttft_ms"]["p50"], 20.0 + 15.5 * 0.1)
        self.assertAlmostEqual(summary["tpot_ms"]["p50"], (148.0 - 20.0) / (OUTPUT - 1))
        self.assertIn("p99", summary["ttft_ms"])
        self.assertIn("p90", summary["tpot_ms"])

    def test_real_usage_serve_aggregates_varied_prompt_lengths_itl_percentiles_and_corpus_id(self):
        lengths = REAL_USAGE_SCENARIO["prompt_lengths"]
        reqs = [
            serve_request(
                i,
                ttft=40.0 + i * 2.0,
                e2e=300.0 + i * 2.5,
                prompt=lengths[i % len(lengths)],
                itl=[18.0 + (g % 5) * 0.2 for g in range(OUTPUT - 1)],
            )
            for i in range(20)
        ]
        payload = serve_payload(concurrency=1, slots=1, prompt_tokens=8192, requests=reqs, wall_ms=5000.0)
        prepared = validate(payload, base_scenario=REAL_USAGE_SCENARIO)
        summary = prepared["serve"]
        self.assertEqual(summary["corpus"], "real-usage-v1")
        self.assertEqual((summary["prompt_tokens_min"], summary["prompt_tokens_max"]), (512, 8192))
        self.assertIn("p99", summary["ttft_ms"])
        self.assertIn("itl_ms", summary)
        self.assertIn("p99", summary["itl_ms"])

        # Prompt exceeding max(prompt_lengths) is rejected cleanly.
        bad_reqs = list(reqs)
        bad_reqs[0] = serve_request(0, prompt=9000)
        bad_payload = serve_payload(concurrency=1, slots=1, prompt_tokens=8192, requests=bad_reqs)
        errs = self.errors(bad_payload, base_scenario=REAL_USAGE_SCENARIO)
        self.assertTrue(any("expected between 1 and 8192" in e for e in errs), errs)

    def test_the_timing_claim_of_a_serve_cell_is_the_load_clients_for_every_engine(self):
        for framework in ("poot", "vllm", "llamacpp"):
            self.assertEqual(contract.timing_claim(framework, SCENARIO), contract.CLIENT_STREAM)
            self.assertEqual(contract.timing_claim(framework, REAL_USAGE_SCENARIO), contract.CLIENT_STREAM)
        self.assertEqual(contract.timing_claim("poot"), contract.REQUEST_WINDOW)
        self.assertEqual(contract.timing_claim("vllm"), contract.ROW_LEVEL)

    def test_a_failed_request_fails_the_cell_with_the_count_and_the_first_error(self):
        requests = [serve_request(i) for i in range(32)]
        requests[5] = {"ok": False, "error": "HTTP 503: queue full"}
        requests[9] = {"ok": False, "error": "timeout"}
        errors = self.errors(serve_payload(requests=requests))
        self.assertEqual(list(errors), ["2 of 32 requests failed at concurrency 4 (first: HTTP 503: queue full)"])

    def test_a_request_that_stopped_early_is_refused_never_averaged(self):
        requests = [serve_request(i) for i in range(32)]
        requests[3] = serve_request(3, tokens=100)
        errors = self.errors(serve_payload(requests=requests))
        self.assertEqual(list(errors), ["requests[3].generated 100 tokens, expected 128"])

    def test_a_prompt_of_another_length_is_refused_on_fixed_length_serve_throughput(self):
        requests = [serve_request(i) for i in range(32)]
        requests[0] = serve_request(0, prompt=PROMPT + 1)
        self.assertIn("requests[0].prompt was 129 tokens, expected 128", self.errors(serve_payload(requests=requests)))

    def test_a_server_with_fewer_slots_than_the_concurrency_is_not_that_concurrency(self):
        errors = self.errors(serve_payload(concurrency=16, slots=4), concurrency=16)
        self.assertTrue(any("server_slots must be an integer of at least the concurrency 16" in e for e in errors), errors)

    def test_the_run_must_hold_every_timed_request(self):
        errors = self.errors(serve_payload(requests=[serve_request(i) for i in range(31)]))
        self.assertEqual(list(errors), ["requests must hold the 32 timed requests; got 31"])

    def test_a_run_at_another_concurrency_than_the_cells_is_refused(self):
        errors = self.errors(serve_payload(concurrency=1, slots=1), concurrency=4)
        self.assertIn("concurrency mismatch: requested 4, reported 1", errors)

    def test_first_token_and_finish_must_be_ordered(self):
        requests = [serve_request(i) for i in range(32)]
        requests[2] = serve_request(2, ttft=50.0, e2e=50.0)
        self.assertIn("requests[2].e2e_ms must be greater than ttft_ms", self.errors(serve_payload(requests=requests)))

    def test_a_poot_server_states_the_identity_of_what_it_runs_on(self):
        for field in ("adapter", "driver_version", "checkpoint_digest", "compute_dtype", "family", "build_sha"):
            payload = serve_payload()
            del payload[field]
            with self.subTest(field=field):
                self.assertTrue(any(field in e for e in self.errors(payload)), field)

    def test_an_external_server_names_its_version_and_needs_no_build(self):
        validate(serve_payload("vllm"), framework="vllm")
        payload = serve_payload("vllm")
        del payload["framework_version"]
        self.assertTrue(any("framework_version" in e for e in self.errors(payload, framework="vllm")))

    def test_a_serve_result_is_not_a_single_stream_result(self):
        with self.assertRaises(contract.ResultValidationError) as raised:
            validate(serve_payload(mode="single"))
        self.assertTrue(any("mode mismatch" in e for e in raised.exception.errors))


def serve_row(output_tok_s, *, concurrency=4, ttft=20.0, binary="bin-1", model="m", **extra):
    return {
        "framework": "poot",
        "model": model,
        "precision": "bf16",
        "scenario": "serve-throughput",
        "status": "ok",
        "backend": "ptx",
        "device": DEVICE,
        "host_cpu": HOST_CPU,
        "gpu_driver": DRIVER,
        "binary_sha256": binary,
        **{k: v for k, v in POOT_IDENTITY.items() if k != "prefill_chunk"},
        "build_sha": binary.ljust(40, "0"),
        "concurrency": concurrency,
        "prompt_tokens": PROMPT,
        "gen_tokens": OUTPUT,
        "output_tok_s": output_tok_s,
        "ttft_ms": ttft,
        "tpot_ms": 5.0,
        "e2e_ms": 700.0,
        "peak_vram_bytes": 2**30,
        **extra,
    }


QUIET = [98.0, 99.0, 100.0, 101.0, 102.0]


def serve_repeats(samples, *, ttft=20.0, **kwargs):
    return [
        serve_row(tok_s, ttft=ttft + jitter, tpot_ms=5.0 + jitter / 10, **kwargs)
        for tok_s, jitter in zip(samples, (-0.4, -0.2, 0.0, 0.2, 0.4))
    ]


class CellIdentityTests(unittest.TestCase):
    def test_two_concurrencies_of_one_engine_are_two_cells_never_one_pooled_band(self):
        rows = serve_repeats(QUIET, concurrency=1) + serve_repeats([x * 4 for x in QUIET], concurrency=4)
        cells = bench.compare_cells(rows, rows, receipts.POLICY)

        self.assertEqual(sorted(cell["key"][7] for cell in cells), [1, 4])
        self.assertEqual({cell["key"][7]: cell["median_a"] for cell in cells}, {1: 100.0, 4: 400.0})
        self.assertEqual({cell["n_a"] for cell in cells}, {5})

    def test_a_loss_at_one_concurrency_is_that_cells_regression_and_not_the_others(self):
        base = serve_repeats(QUIET, concurrency=1) + serve_repeats(QUIET, concurrency=4)
        cand = serve_repeats(QUIET, concurrency=1) + serve_repeats([x * 0.7 for x in QUIET], concurrency=4)
        found = {key[7]: verdict for key, verdict in verdicts(base, cand).items()}
        self.assertEqual(found, {1: receipts.WITHIN_NOISE, 4: receipts.REGRESSION})

    def test_a_serve_cell_is_judged_by_output_tokens_per_second(self):
        base, cand = serve_repeats(QUIET), serve_repeats([x * 1.5 for x in QUIET])
        self.assertEqual(list(verdicts(base, cand).values()), [receipts.IMPROVEMENT])

    def test_latency_at_a_fixed_concurrency_is_part_of_the_verdict(self):
        base = serve_repeats(QUIET, ttft=20.0)
        cand = serve_repeats(QUIET, ttft=40.0)
        (cell,) = bench.compare_cells(base, cand, receipts.POLICY)
        self.assertEqual(cell["verdict"], receipts.REGRESSION)
        self.assertIn("latency ttft_ms", cell["note"])

    def test_a_row_with_no_concurrency_keeps_the_key_it_had_with_none_in_the_new_place(self):
        row = {**serve_row(1.0), "scenario": "decode-128"}
        del row["concurrency"]
        self.assertIsNone(bench.cell_key(row)[7])

    def test_a_serve_row_is_identified_without_a_prefill_chunk_or_a_profiled_flag(self):
        fields = receipts.row_identity_fields("poot", serve=True)
        self.assertNotIn("prefill_chunk", fields)
        self.assertNotIn("profiled", fields)
        self.assertIn("checkpoint_digest", fields)
        self.assertIn("prefill_chunk", receipts.row_identity_fields("poot"))


class ManifestCellTests(unittest.TestCase):
    def manifest(self):
        return bench.load_toml(BENCH_ROOT / "manifest.toml")

    def serve_cells(self, scenario_id=None):
        return [
            c
            for c in bench.cells(self.manifest())
            if c[1].get("kind") == "serve" and (scenario_id is None or c[1]["id"] == scenario_id)
        ]

    def test_each_concurrency_of_serve_scenarios_is_its_own_cell_with_a_scalar_concurrency(self):
        poot_tp = [c for c in self.serve_cells("serve-throughput") if c[0]["id"] == "qwen3-0.6b" and c[2] == "poot"]
        self.assertEqual([c[1]["concurrency"] for c in poot_tp], [1, 4, 16])
        for _, scen, _, _ in poot_tp:
            self.assertNotIn("concurrencies", scen)
            self.assertEqual((scen["prompt_tokens"], scen["output_tokens"]), (128, 128))
            self.assertGreaterEqual(scen["requests"], 20)

        poot_ru = [c for c in self.serve_cells("real-usage-serve") if c[0]["id"] == "qwen4-35b-a3b-q6" and c[2] == "poot"]
        self.assertEqual([c[1]["concurrency"] for c in poot_ru], [1, 4])
        for _, scen, _, _ in poot_ru:
            self.assertNotIn("concurrencies", scen)
            self.assertEqual(scen["corpus"], "real-usage-v1")
            self.assertEqual(scen["prompt_lengths"], [512, 1024, 2048, 4096, 8192])
            self.assertGreaterEqual(scen["requests"], 20)

    def test_an_engine_with_no_concurrent_server_is_unsupported_with_the_scenarios_reason(self):
        for scen_id in ("serve-throughput", "real-usage-serve"):
            reasons = {
                c[2]: c[3]
                for c in self.serve_cells(scen_id)
                if c[0]["id"] == "qwen3-0.6b" and c[1]["concurrency"] == 4
            }
            for framework in ("candle", "transformers"):
                self.assertFalse(bench.is_supported(reasons[framework]))
                self.assertIn("single-stream", reasons[framework]["reason"])
            self.assertTrue(bench.is_supported(reasons["poot"]))

    def test_every_serve_command_routes_to_rust_poot_orchestrator_with_no_python_serve_runner(self):
        self.assertFalse(
            (BENCH_ROOT / "runners" / "serve").exists(),
            "Python benchmarks/runners/serve/ must stay deleted (owned by Rust poot-orchestrator)",
        )
        runners = bench.load_toml(BENCH_ROOT / "runners.toml")
        for framework in ("poot", "vllm", "llamacpp"):
            self.assertIn("serve_cmd", runners[framework], framework)
            cmd = runners[framework]["serve_cmd"]
            self.assertEqual(cmd[:2], ["{orchestrator_bin}", "serve-cell"], framework)
            self.assertFalse(any("run.py" in tok for tok in cmd), cmd)
        self.assertIn("serve_bin", runners["poot"])
        self.assertIn("serve_bin", runners["llamacpp"])
        for framework in ("candle", "transformers"):
            self.assertNotIn("serve_cmd", runners[framework])

    def test_the_other_scenarios_are_unchanged_cells(self):
        scenarios = [c[1]["id"] for c in bench.cells(self.manifest()) if c[0]["id"] == "qwen3-0.6b" and c[2] == "poot"]
        self.assertEqual(scenarios.count("serve-throughput"), 3)
        self.assertEqual(scenarios.count("real-usage-serve"), 2)
        self.assertEqual(scenarios.count("decode-128"), 1)


def executable(directory, name, payload=None):
    path = Path(directory) / name
    path.write_text(
        "#!/bin/sh\n" + (f"printf '%s\\n' '{json.dumps(payload)}'\n" if payload is not None else ""),
        encoding="ascii",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def run_serve_cell(directory, payload, *, fw="poot", fw_cfg=None, scenario=None):
    server = executable(directory, "poot-serve")
    runner = executable(directory, "serve-runner", payload)
    runners = {fw: {"bin": str(runner), "cmd": ["{bin}"], "serve_bin": str(server), "serve_cmd": ["{bin}"]}}
    with (
        mock.patch.object(observer, "run_observed", side_effect=run_fixture_runner),
        mock.patch.dict(os.environ, {"POOT_BENCH_BACKEND": "ptx"}),
    ):
        return bench.run_cell(
            model={"id": "fixture", "match_precision": "bf16"},
            scen=scenario or SCENARIO,
            fw=fw,
            fw_cfg=fw_cfg or {"precision": "bf16"},
            runners=runners,
            models_dir=".",
            suite={},
            interval_ms=50,
            device="fixture-gpu",
        )


def row_server_path(directory):
    return str(Path(directory) / "poot-serve")


class RunCellTests(unittest.TestCase):
    def test_a_serve_cell_becomes_one_row_of_its_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = run_serve_cell(tmp, serve_payload(wall_ms=2000.0))
            served_digest = bench.binary_sha256(row_server_path(tmp))

        self.assertEqual(row["status"], "ok", row.get("reason"))
        self.assertEqual((row["concurrency"], row["scenario"]), (4, "serve-throughput"))
        self.assertEqual(row["output_tok_s"], 32 * OUTPUT / 2.0)
        self.assertEqual((row["prompt_tokens"], row["gen_tokens"], row["server_slots"]), (PROMPT, OUTPUT, 4))
        self.assertEqual(row["timing_claim"], "client-stream")
        self.assertEqual(row["ttft_ms"], row["serve"]["ttft_ms"]["p50"])
        self.assertEqual(row["family"], "qwen3")
        self.assertEqual(row["build_sha"], POOT_IDENTITY["build_sha"])
        self.assertEqual(row["binary_sha256"], served_digest)

    def test_real_usage_serve_row_with_itl_and_anon_file_rss_validates_against_schema(self):
        schema = json.loads((BENCH_ROOT / "schema" / "result.schema.json").read_text())
        lengths = REAL_USAGE_SCENARIO["prompt_lengths"]
        reqs = [
            serve_request(
                i,
                ttft=35.0 + i * 1.5,
                e2e=290.0 + i * 2.0,
                prompt=lengths[i % len(lengths)],
                itl=[16.5 + (g % 4) * 0.1 for g in range(OUTPUT - 1)],
            )
            for i in range(20)
        ]
        payload = serve_payload(concurrency=1, slots=1, prompt_tokens=8192, requests=reqs, wall_ms=4000.0)
        with tempfile.TemporaryDirectory() as tmp:
            row = run_serve_cell(tmp, payload, scenario=REAL_USAGE_SCENARIO)
        row["peak_rss_bytes"] = 24_000_000_000
        row["peak_rss_anon_bytes"] = 1_200_000_000
        row["peak_rss_file_bytes"] = 22_800_000_000
        row["mem_available_min_bytes"] = 80_000_000_000
        self.assertEqual(schema_errors(row, schema), [])
        self.assertIn("p99", row["serve"]["itl_ms"])
        self.assertEqual(row["serve"]["corpus"], "real-usage-v1")
        broken = {**row, "concurrency": 0}
        self.assertTrue(schema_errors(broken, schema))

    def test_a_cell_with_a_failed_request_is_an_error_row_that_says_so(self):
        requests = [serve_request(i) for i in range(32)]
        requests[0] = {"ok": False, "error": "HTTP 500: boom"}
        with tempfile.TemporaryDirectory() as tmp:
            row = run_serve_cell(tmp, serve_payload(requests=requests))
        self.assertEqual(row["status"], "error")
        self.assertIn("1 of 32 requests failed at concurrency 4 (first: HTTP 500: boom)", row["reason"])
        self.assertNotIn("output_tok_s", row)

    def test_a_runner_that_could_not_start_its_server_reports_why(self):
        payload = {"framework": "poot", "mode": "serve", "error": "the server exited with code 1 before it was healthy"}
        with tempfile.TemporaryDirectory() as tmp:
            row = run_serve_cell(tmp, payload)
        self.assertEqual(row["status"], "error")
        self.assertIn("exited with code 1", row["reason"])

    def test_an_engine_the_scenario_declares_without_a_server_runs_nothing(self):
        cells = [
            c
            for c in bench.cells(bench.load_toml(BENCH_ROOT / "manifest.toml"))
            if c[1].get("kind") == "serve" and c[2] == "transformers"
        ][0]
        model, scen, fw, fw_cfg = cells
        row = bench.run_cell(model, scen, fw, fw_cfg, {}, ".", {}, 50)
        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["concurrency"], scen["concurrency"])
        self.assertIn("single-stream", row["reason"])


class PageTests(unittest.TestCase):
    def rows(self, concurrency, base):
        served = {k: v for k, v in PAGE_ROW.items() if k != "decode_tok_s"}
        return [
            {
                **served,
                "scenario": "serve-throughput",
                "concurrency": concurrency,
                "gen_tokens": 128,
                "prompt_tokens": 128,
                "output_tok_s": base + delta,
                "ttft_ms": 20.0,
                "tpot_ms": 5.0,
                "e2e_ms": 700.0,
            }
            for delta in (-1.0, -0.5, 0.0, 0.5, 1.0)
        ]

    def test_each_concurrency_is_a_point_of_its_own_on_the_page_and_none_is_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(5):
                run = Path(tmp) / f"serve-r{i + 1}"
                run.mkdir()
                (run / "results.jsonl").write_text(
                    "".join(json.dumps(row[i]) + "\n" for row in (self.rows(1, 100.0), self.rows(4, 400.0)))
                )
                (run / "env.json").write_text(
                    json.dumps({"captured_at_utc": "2026-10-21T00:00:00+00:00", "cpu": "Test CPU"})
                )
            (cls,) = generate_classes(tmp)

        points = sorted(cls["points"], key=lambda p: p["concurrency"])
        self.assertEqual([p["concurrency"] for p in points], [1, 4])
        self.assertEqual([p["metrics"]["output_tok_s"]["median"] for p in points], [100.0, 400.0])
        self.assertTrue(all(p["isl"] == 128 for p in points))
        self.assertTrue(all("decode_tok_s" not in p["metrics"] for p in points))
        self.assertTrue(all(p["latest"] and p["verified"] for p in points))

    def test_a_single_stream_point_carries_no_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_set(
                Path(tmp),
                "single",
                [{**PAGE_ROW, "decode_tok_s": 166.0 + d} for d in (-1.0, -0.5, 0.0, 0.5, 1.0)],
            )
            (cls,) = generate_classes(tmp)
        (point,) = cls["points"]
        self.assertNotIn("concurrency", point)


class IdentityNamesTests(unittest.TestCase):
    """The names a poot server and the poot bench runner state their identity under are one list in Rust
    (`RunIdentity::fields`, `BuildIdentity::fields`); the contract that reads them must name exactly those."""

    def stated(self):
        root = BENCH_ROOT.parent / "crates"
        sources = (
            (root / "poot-llm/src/driver/identity.rs").read_text()
            + (root / "poot-build-identity/src/lib.rs").read_text()
        )
        return set(re.findall(r'\("([a-z_]+)",\s', sources))

    def test_the_contract_reads_exactly_the_fields_the_binaries_state(self):
        read = {*contract.BUILD_IDENTITY_FIELDS, *contract.MEASUREMENT_IDENTITY_FIELDS, "family", "precision"}
        stated = self.stated()
        self.assertEqual(read - stated, set(), "the contract reads a field no poot binary states")
        self.assertEqual(
            {n for n in stated if n.islower()} - read, set(), "a binary states a field the contract does not read"
        )


if __name__ == "__main__":
    unittest.main()
