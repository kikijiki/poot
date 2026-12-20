"""Structural invariants of the candle runner (`benchmarks/runners/candle/src/main.rs`).

Loading weights once (resetting only the KV cache between iterations), running greedy argmax on device
instead of copying full-vocab logits to host CPU every decode token, and printing both observer memory marks
are what keep small-model candle runs free of reload and host-CPU jitter on shared cloud pods.
"""

import unittest
from pathlib import Path

CANDLE_MAIN = Path(__file__).resolve().parents[2] / "runners" / "candle" / "src" / "main.rs"


class CandleRunnerInvariantsTest(unittest.TestCase):
    def setUp(self):
        self.source = CANDLE_MAIN.read_text()

    def test_model_is_loaded_once_outside_iteration_loops(self):
        self.assertEqual(self.source.count("LoadedModel::load("), 1)
        self.assertEqual(self.source.count("VarBuilder::from_mmaped_safetensors("), 1)
        self.assertIn("clear_kv_cache", self.source)

    def test_greedy_sampling_stays_on_device_without_host_logits_processor(self):
        self.assertIn("logits.argmax(0)?.to_scalar::<u32>()", self.source)
        self.assertNotIn("LogitsProcessor", self.source)

    def test_observer_memory_marks_are_emitted_for_load_and_warmup(self):
        self.assertIn('const MARK_PREFIX: &str = "POOT_BENCH_MARK";', self.source)
        self.assertIn("mark(LOAD_END);", self.source)
        self.assertIn("mark(WARMUP_END);", self.source)


if __name__ == "__main__":
    unittest.main()
