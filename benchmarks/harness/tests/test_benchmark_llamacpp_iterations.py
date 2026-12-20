import importlib.util
import statistics
import sys
import unittest
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS_DIR))

import bench  # noqa: E402
import short_pass  # noqa: E402


def llamacpp_runner():
    spec = importlib.util.spec_from_file_location("llamacpp_run", bench.BENCH_ROOT / "runners" / "llamacpp" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rate(ms, tokens=128):
    """The tokens/s of a repetition that took `ms` to process `tokens`."""
    return tokens / ms * 1000.0


class CurveIterations(unittest.TestCase):
    def test_the_warm_up_repetition_is_discarded(self):
        # Flash-Next on ROCm: the first repetition of a fresh process is about 10% slower than the rest.
        pp = {"samples_ts": [rate(406), rate(364), rate(369)], "avg_ts": 0}
        tg = {"samples_ts": [30.0, 31.0, 31.0], "avg_ts": 0}
        iters = llamacpp_runner().curve_iterations(128, 128, pp, tg, warmup=1)
        self.assertEqual(len(iters), 2)
        self.assertAlmostEqual(iters[0]["ttft_ms"], 364, places=3)
        self.assertAlmostEqual(iters[0]["itl_ms"][0], 1000 / 31.0, places=6)
        self.assertEqual(len(iters[0]["itl_ms"]), 127)

    def test_one_slow_repetition_does_not_move_the_median_of_the_iterations(self):
        # llama-bench's avg_ts is a mean: 400, 363 and a 690 ms spike average 484 ms. The runner reports the
        # repetitions, so the contract's median is the typical one.
        pp = {"samples_ts": [rate(x) for x in (404, 363, 366, 690, 365)], "avg_ts": 0}
        tg = {"samples_ts": [31.0] * 5, "avg_ts": 0}
        iters = llamacpp_runner().curve_iterations(128, 128, pp, tg, warmup=1)
        self.assertAlmostEqual(statistics.median(i["ttft_ms"] for i in iters), 365.5, places=3)

    def test_a_short_prefill_pass_is_repeated_for_a_timed_window_and_a_long_one_is_not(self):
        run = llamacpp_runner()
        self.assertEqual(run.prefill_repetitions(0.4, warmup=1, iters=3), 1 + 63)  # 20 s x 1.25 / 0.4 s
        # Fast GPU (e.g. RTX PRO 6000 Blackwell qwen3-0.6b ISL=128 at ~2.92 ms): must not cap below 20 s.
        blackwell_reps = run.prefill_repetitions(0.00292, warmup=1, iters=3)
        self.assertGreaterEqual((blackwell_reps - 1) * 0.00292, short_pass.TIMED_WINDOW_S)
        self.assertLess(blackwell_reps - 1, run.MAX_REPETITIONS)
        self.assertEqual(run.prefill_repetitions(0.001, warmup=1, iters=3), 1 + 25000)
        self.assertEqual(run.prefill_repetitions(0.0001, warmup=1, iters=3), 1 + run.MAX_REPETITIONS)
        self.assertEqual(run.prefill_repetitions(2.0, warmup=1, iters=3), 4)  # long passes keep the suite's count
        self.assertEqual(run.prefill_repetitions(18.0, warmup=1, iters=3), 4)

    def test_warm_pilot_discards_cold_first_pass_and_sizes_for_fast_gpu(self):
        # Cold first pass is 1.5x slower than warm steady state (15 ms vs 10 ms on qwen3-4b ISL=128), with
        # occasional spikes during the full run so coverage depends on n * p50 >= TIMED_WINDOW_S.
        run = llamacpp_runner()
        calls = []

        def fake_bench(extra, repetitions=None):
            calls.append((extra, repetitions))
            samples = [rate(15.0)] + [rate(9.9)] * (repetitions - 1)
            if repetitions > 10:
                samples[5] = rate(90.0)  # spike breaks the flat branch
            return [{"backends": "CUDA", "n_prompt": 128, "n_gen": 0, "avg_ts": sum(samples) / len(samples),
                     "samples_ts": samples}]

        _, pp = run.measure_prefill(128, warmup=1, iters=3, bench=fake_bench)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], 4)  # warmup + iters pilot
        timed = [128 / ts * 1000.0 for ts in run.timed_samples(pp, warmup=1)]
        point = {"isl": 128, "iters": len(timed),
                 "ttft_ms": {"p50": statistics.median(timed), "min": min(timed), "max": max(timed)}}
        covered, window_s, _ = short_pass.coverage(point)
        self.assertTrue(covered)
        self.assertGreaterEqual(window_s, short_pass.TIMED_WINDOW_S)

    def test_measure_prefill_resizes_when_pilot_hit_a_slow_episode(self):
        # Even if the pilot lands inside a slow episode (25 ms warm), the measured run (10 ms warm) would fall
        # short of 20 s; measure_prefill detects the shortfall and re-runs sized from the measured median.
        run = llamacpp_runner()
        calls = []

        def fake_bench(extra, repetitions=None):
            calls.append(repetitions)
            if len(calls) == 1:
                samples = [rate(40.0), rate(25.0), rate(25.0), rate(25.0)]
            else:
                samples = [rate(15.0)] + [rate(10.0)] * (repetitions - 1)
                samples[2] = rate(85.0)
            return [{"backends": "CUDA", "n_prompt": 128, "n_gen": 0, "avg_ts": sum(samples) / len(samples),
                     "samples_ts": samples}]

        _, pp = run.measure_prefill(128, warmup=1, iters=3, bench=fake_bench)
        self.assertEqual(len(calls), 3)  # pilot -> undersized run -> resized run
        self.assertGreater(calls[2], calls[1])
        timed = [128 / ts * 1000.0 for ts in run.timed_samples(pp, warmup=1)]
        point = {"isl": 128, "iters": len(timed),
                 "ttft_ms": {"p50": statistics.median(timed), "min": min(timed), "max": max(timed)}}
        covered, window_s, _ = short_pass.coverage(point)
        self.assertTrue(covered)
        self.assertGreaterEqual(window_s, short_pass.TIMED_WINDOW_S)

    def test_measure_prefill_reuses_pilot_for_long_passes(self):
        run = llamacpp_runner()
        calls = []

        def fake_bench(extra, repetitions=None):
            calls.append(repetitions)
            samples = [rate(3500.0, 8192)] + [rate(3000.0, 8192)] * (repetitions - 1)
            return [{"backends": "CUDA", "n_prompt": 8192, "n_gen": 0, "avg_ts": sum(samples) / len(samples),
                     "samples_ts": samples}]

        _, pp = run.measure_prefill(8192, warmup=1, iters=3, bench=fake_bench)
        self.assertEqual(calls, [4])
        self.assertEqual(len(run.timed_samples(pp, warmup=1)), 3)

    def test_every_timed_prefill_repetition_is_an_iteration_whatever_the_decode_count(self):
        pp = {"samples_ts": [rate(406)] + [rate(365)] * 50 + [rate(900)] * 8}  # one episode of 8 slow passes
        tg = {"samples_ts": [30.0, 31.0, 31.0, 32.0]}
        iters = llamacpp_runner().curve_iterations(128, 128, pp, tg, warmup=1)
        self.assertEqual(len(iters), 58)
        self.assertAlmostEqual(statistics.median(i["ttft_ms"] for i in iters), 365, places=3)
        self.assertAlmostEqual(iters[0]["itl_ms"][0], 1000 / 31.0, places=6)  # median of the timed decode rates

    def test_a_run_with_no_repetition_after_the_warm_up_is_refused(self):
        with self.assertRaises(ValueError):
            llamacpp_runner().timed_samples({"samples_ts": [30.0]}, warmup=1)

    def test_the_runner_command_passes_the_suite_warm_up(self):
        runners = bench.load_toml(bench.BENCH_ROOT / "runners.toml")
        self.assertIn("{warmup}", runners["llamacpp"]["cmd"])

    def test_cgroup_cpu_quota_parses_v2_and_v1_and_caps_threads(self):
        import tempfile

        run = llamacpp_runner()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unlimited cgroup v2 (`max 100000`) -> None
            (root / "cpu.max").write_text("max 100000\n")
            self.assertIsNone(run.cgroup_cpu_quota(str(root)))
            self.assertEqual(run.effective_threads(None, str(root), affinity_cpus=64), run.FULL_GPU_MAX_THREADS)
            self.assertEqual(run.effective_threads("exps=CPU", str(root), affinity_cpus=64), 64)

            # Capped cgroup v2 (16 vCPUs on a 64-core host)
            (root / "cpu.max").write_text("1600000 100000\n")
            self.assertEqual(run.cgroup_cpu_quota(str(root)), 16)
            self.assertEqual(run.effective_threads(None, str(root), affinity_cpus=64), run.FULL_GPU_MAX_THREADS)
            self.assertEqual(run.effective_threads("exps=CPU", str(root), affinity_cpus=64), 16)

            # Sub-2-vCPU cgroup v2 (2 vCPUs) caps even full-GPU threads to 2
            (root / "cpu.max").write_text("200000 100000\n")
            self.assertEqual(run.effective_threads(None, str(root), affinity_cpus=64), 2)

            # Fractional quota (< 1 CPU) floors at 1
            (root / "cpu.max").write_text("50000 100000\n")
            self.assertEqual(run.cgroup_cpu_quota(str(root)), 1)

            # Cgroup v1 fallback when cpu.max is absent
            (root / "cpu.max").unlink()
            (root / "cpu").mkdir()
            (root / "cpu" / "cpu.cfs_quota_us").write_text("800000\n")
            (root / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
            self.assertEqual(run.cgroup_cpu_quota(str(root)), 8)
            self.assertEqual(run.effective_threads("exps=CPU", str(root), affinity_cpus=64), 8)
            (root / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
            self.assertIsNone(run.cgroup_cpu_quota(str(root)))


if __name__ == "__main__":
    unittest.main()
