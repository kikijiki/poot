"""Unit tests for live progress emission (`progress.json`) and ETA math in `bench.py` (POOT-1771 SC-001)."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

import bench
import live_progress
import thermal


class FakeThermalSource:
    def __init__(self, readings):
        self.sensors = {"gpu": "fake-gpu", "cpu": "fake-cpu"}
        self._readings = list(readings)
        self._idx = 0

    def read(self):
        r = self._readings[min(self._idx, len(self._readings) - 1)]
        self._idx += 1
        return r

    def driver_throttle_c(self, _role):
        return None


class FakeLoadMeter:
    def __init__(self, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def result(self):
        return {
            "available": True,
            "quiet": True,
            "contended": False,
            "foreign_share_max": 0.015,
            "foreign_share_mean": 0.008,
            "windows_over_limit": 0,
        }


class LiveProgressTests(unittest.TestCase):
    def test_curve_and_step_eta_math_matches_superlinear_growth_and_clamps_bounds(self):
        f = lambda isl: 2.0 + 0.001 * isl + 1e-6 * (isl * isl)
        pts = [(512, f(512)), (1024, f(1024)), (2048, f(2048))]
        eta = live_progress.estimate_isl_curve_eta(pts, [4096, 8192])
        self.assertAlmostEqual(eta, f(4096) + f(8192), places=5)

        # Downward noise still clamps >= last measured context duration.
        clamped = live_progress.estimate_isl_curve_eta([(512, 12.0), (1024, 30.0), (2048, 22.0)], [4096])
        self.assertGreaterEqual(clamped, 22.0)

        # 1-point bootstrap scales proportionally instead of returning None.
        bootstrap = live_progress.estimate_isl_curve_eta([(1024, 4.0)], [2048, 4096])
        self.assertAlmostEqual(bootstrap, 24.0, places=5)

        # Multi-repeat step ETA combines remaining steps, cells, and repeats.
        total_eta = live_progress.estimate_step_eta(
            completed_steps=2,
            total_steps=4,
            step_elapsed_secs=10.0,
            cell_current=1,
            cell_total=2,
            completed_cells_in_repeat=0,
            completed_cells_elapsed_secs=0.0,
            repeat_current=1,
            repeat_total=3,
            completed_repeats=0,
            completed_repeats_elapsed_secs=0.0,
        )
        # 5s/step -> 10s left in cell 1 + 20s cell 2 + 2 * 40s repeats 2..3 = 110s.
        self.assertAlmostEqual(total_eta, 110.0, places=2)

    def test_phase_transitions_emit_cooling_thermals_isl_steps_metrics_and_leave_results_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_root = Path(tmp) / "results"
            run_dir = results_root / "2026-12-23-radeon-qwen4-140000"
            run_dir.mkdir(parents=True)

            clock = [100.0]

            def now_mono():
                return clock[0]

            def advance(sec):
                clock[0] += sec

            tracker = live_progress.ProgressTracker(
                results_root=results_root,
                run_id="2026-12-23-radeon-qwen4-140000",
                repeat_total=2,
                cell_total=1,
                now_mono=now_mono,
                now_iso=lambda: "2026-12-23T14:00:00Z",
            )
            tracker.begin_repeat(1, run_dir)
            tracker.begin_cell(
                1,
                model="qwen4-35b-a3b-q6",
                scenario="decode-curve",
                framework="poot",
                backend="rocm",
            )

            observed_phases = []
            orig_write = live_progress.write_atomic_json

            def spy_write(path, payload):
                orig_write(path, payload)
                if Path(path).name == "progress.json":
                    observed_phases.append((payload["phase"], dict(payload)))

            # Hot on poll 1 (74C > 65C), cool on poll 2 (58C <= 65C).
            source = FakeThermalSource([
                {"gpu_c": 74.0, "cpu_c": 70.0, "sclk_mhz": 2755.0},
                {"gpu_c": 58.0, "cpu_c": 61.0, "sclk_mhz": 2755.0},
                {"gpu_c": 58.0, "cpu_c": 61.0, "sclk_mhz": 2755.0},
                {"gpu_c": 62.0, "cpu_c": 64.0, "sclk_mhz": 2755.0},
            ])
            gate = thermal.Gate(source=source, timeout_s=60.0, poll_s=5.0, sleep=advance, now=now_mono)

            isls = [128, 512, 1024, 2048]

            def fake_once():
                tracker.emit("cache_warmup", phase_detail="warming Qwen4")
                cb = bench._curve_progress("poot", isls, progress=tracker)
                for isl in isls:
                    advance(3.0)
                    cb(f"isl={isl} done tok/s=48.5")
                return {
                    "framework": "poot",
                    "model": "qwen4-35b-a3b-q6",
                    "precision": "q6_k",
                    "scenario": "decode-curve",
                    "status": "ok",
                    "decode_tok_s": 48.5,
                    "ttft_ms": 112.4,
                    "peak_rss_bytes": 24_000_000_000,
                    "peak_rss_anon_bytes": 1_200_000_000,
                    "peak_rss_file_bytes": 22_800_000_000,
                    "peak_vram_bytes": 1_073_741_824,
                }

            with (
                mock.patch.object(live_progress, "write_atomic_json", side_effect=spy_write),
                mock.patch.object(bench.host_load, "wait_quiet", return_value=(True, 0.0, {"quiet": True, "foreign_share_max": 0.01})),
                mock.patch.object(bench.host_load, "LoadMeter", FakeLoadMeter),
            ):
                row = bench.run_quiet_cell(fake_once, 0.0, gate=gate, lock_paths=(), progress=tracker)
                tracker.finish_cell(row)
                tracker.finish_repeat()
                tracker.emit("done", phase_detail="all repeats complete")

            # Write a clean results.jsonl + env.json to confirm load_runs and results.iterdir() are completely unaffected.
            (run_dir / "env.json").write_text(json.dumps({"captured_at_utc": "2026-12-23T14:00:00Z", "gpu_name": "Radeon 8060S"}))
            (run_dir / "results.jsonl").write_text(json.dumps(row) + "\n")

            phase_names = [name for name, _ in observed_phases]
            for expected in ("cooling", "quiet_wait", "cache_warmup", "measuring", "done"):
                self.assertIn(expected, phase_names)

            cooling_snaps = [snap for name, snap in observed_phases if name == "cooling"]
            self.assertEqual(cooling_snaps[0]["thermal"]["gpu_c"], 74.0)
            self.assertEqual(cooling_snaps[0]["thermal"]["gpu_limit_c"], 65.0)
            self.assertEqual(cooling_snaps[0]["thermal"]["cpu_c"], 70.0)
            self.assertEqual(cooling_snaps[0]["thermal"]["cpu_limit_c"], 67.0)

            measuring_snaps = [snap for name, snap in observed_phases if name == "measuring" and snap.get("step_current")]
            self.assertEqual([s["step_current"] for s in measuring_snaps], [1, 2, 3, 4])
            self.assertEqual(measuring_snaps[0]["step_total"], 4)
            self.assertEqual(measuring_snaps[0]["repeat_current"], 1)
            self.assertEqual(measuring_snaps[0]["repeat_total"], 2)
            self.assertGreater(measuring_snaps[0]["eta_secs"], 0.0)

            final_sidecar = json.loads(
                live_progress.progress_side_file(results_root, "2026-12-23-radeon-qwen4-140000").read_text()
            )
            self.assertEqual(final_sidecar["phase"], "done")
            self.assertEqual(final_sidecar["eta_secs"], 0.0)
            self.assertEqual(final_sidecar["latest"]["tok_s"], 48.5)
            self.assertEqual(final_sidecar["latest"]["vm_rss_bytes"], 24_000_000_000)
            self.assertEqual(final_sidecar["latest"]["rss_anon_bytes"], 1_200_000_000)
            self.assertEqual(final_sidecar["latest"]["rss_file_bytes"], 22_800_000_000)
            self.assertFalse(final_sidecar["contention"]["contended"])

            # Zero impact on result directory listing and load_runs:
            self.assertEqual([p.name for p in results_root.iterdir()], ["2026-12-23-radeon-qwen4-140000"])
            loaded = bench.load_runs(results_root)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0][2], [row])


if __name__ == "__main__":
    unittest.main()
