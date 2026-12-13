"""The website's headline numbers are derived from the committed data, and a changed claim fails (POOT-1630)."""

import copy
import json
import sys
import unittest
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS_DIR))

import headline_claims as hc  # noqa: E402

PERFORMANCE = json.loads(hc.PERFORMANCE.read_text())
LIMITATIONS = hc.limitations_from_page(hc.STATUS.read_text())
GAPS = hc.load_gaps()


def failures(limitations=LIMITATIONS, performance=PERFORMANCE, gaps=GAPS):
    return hc.run(performance, limitations, gaps)[1]


def stated(old, new):
    out = [line.replace(old, new) for line in LIMITATIONS]
    assert out != LIMITATIONS, f"{old!r} is not in the committed limitations"
    return out


class CommittedTextTests(unittest.TestCase):
    def test_the_committed_text_reproduces_with_no_declared_gap(self):
        checks, fails = hc.run(PERFORMANCE, LIMITATIONS, GAPS)
        self.assertEqual(fails, [])
        self.assertEqual([c.claim for c in checks if not c.reproduces], [])

    def test_the_27_cells_are_the_same_backend_pairs_only(self):
        cells = hc.cells(PERFORMANCE)
        self.assertEqual(len(cells), 27)
        self.assertEqual({c.pair for c in cells}, {"vulkan", "rocm", "cuda"})


class ChangedClaimTests(unittest.TestCase):
    def assert_red(self, limitations, claim):
        fails = failures(limitations)
        self.assertTrue(any(f.startswith(claim) for f in fails), fails)

    def test_a_changed_decode_bound_fails(self):
        self.assert_red(stated("from 1.04x", "from 1.05x"), "decode-low")
        self.assert_red(stated("to 3.6x slower", "to 3.7x slower"), "decode-high")

    def test_a_changed_first_token_count_or_max_fails(self):
        self.assert_red(stated("in 16 of 27", "in 15 of 27"), "first-token-behind-cells")
        self.assert_red(stated("in 16 of 27", "in 16 of 26"), "first-token-cells")
        self.assert_red(stated("up to 2.7x slower", "up to 2.8x slower"), "first-token-max")

    def test_a_changed_gap_number_fails_even_though_it_was_declared(self):
        gap = {"first-token-max": {"claim": "first-token-max", "stated": "2.5", "derived": "2.7"}}
        fails = failures(stated("up to 2.7x slower", "up to 4.0x slower"), gaps=gap)
        self.assertTrue(any("review the entry" in f for f in fails), fails)

    def test_the_gap_fails_when_the_prose_is_fixed_to_the_data(self):
        gap = {"first-token-max": {"claim": "first-token-max", "stated": "2.5", "derived": "2.7"}}
        fails = failures(LIMITATIONS, gaps=gap)
        self.assertTrue(any("delete the entry" in f for f in fails), fails)

    def test_a_changed_memory_or_grid_number_fails(self):
        self.assert_red(stated("up to 1.3x", "up to 1.4x"), "memory-max")
        self.assert_red(stated("two machines", "three machines"), "grid-machines")
        self.assert_red(stated("three models", "four models"), "grid-models")

    def test_a_new_number_without_a_derivation_fails(self):
        fails = failures(LIMITATIONS + ["Decodes at 40 tok/s."])
        self.assertTrue(any("no claim derives" in f for f in fails), fails)

    def test_a_rewritten_claim_line_fails(self):
        fails = failures(stated("Behind on first token in", "Behind on prefill in"))
        self.assertTrue(any("exactly one must" in f for f in fails), fails)


class ChangedDataTests(unittest.TestCase):
    def test_a_slower_llamacpp_decode_makes_the_decode_claims_fail(self):
        data = copy.deepcopy(PERFORMANCE)
        for h in data["hardware"]:
            for p in h["points"]:
                if p["framework"] == "llamacpp" and p["latest"] and "decode_tok_s" in p["metrics"]:
                    p["metrics"]["decode_tok_s"]["median"] *= 0.5
        self.assertTrue(any(f.startswith("decode-") for f in failures(performance=data)))

    def test_a_pair_never_crosses_backends(self):
        data = copy.deepcopy(PERFORMANCE)
        for h in data["hardware"]:
            h["points"] = [p for p in h["points"] if not (p["framework"] == "llamacpp" and p["backend"] == "vulkan")]
        self.assertNotIn("vulkan", {c.pair for c in hc.cells(data)})


class PageSectionTests(unittest.TestCase):
    STATUS_TEXT = hc.STATUS.read_text()

    def test_the_full_status_page_reproduces_with_no_declared_gap(self):
        checks, fails = hc.run_page(PERFORMANCE, self.STATUS_TEXT, GAPS)
        self.assertEqual(fails, [])
        self.assertEqual([c.claim for c in checks if not c.reproduces], [])
        names = {c.claim for c in checks}
        self.assertTrue(
            {
                "works-grid-machines",
                "works-grid-models",
                "building-decode-behind-everywhere",
                "building-vram-behind-everywhere",
                "building-first-token-ahead-small-qwen3",
                "building-rss-lower-everywhere",
                "building-grid-machines",
                "building-grid-models",
            }
            <= names,
            names,
        )

    def test_works_and_building_grid_drift_fails(self):
        drifted_works = self.STATUS_TEXT.replace("on two machines and\n  three models.", "on four machines and\n  three models.")
        _, fails = hc.run_page(PERFORMANCE, drifted_works, GAPS)
        self.assertTrue(any(f.startswith("works-grid-machines:") for f in fails), fails)

        drifted_building = self.STATUS_TEXT.replace("three models measured", "four models measured")
        _, fails = hc.run_page(PERFORMANCE, drifted_building, GAPS)
        self.assertTrue(any(f.startswith("building-grid-models:") for f in fails), fails)

    def test_building_directional_vram_and_rss_claims_fail_when_data_flips(self):
        data_vram = copy.deepcopy(PERFORMANCE)
        for h in data_vram["hardware"]:
            for p in h["points"]:
                if p["framework"] == "poot" and "peak_vram_bytes" in p["metrics"]:
                    p["metrics"]["peak_vram_bytes"]["median"] *= 0.1
        _, fails_vram = hc.run_page(data_vram, self.STATUS_TEXT, GAPS)
        self.assertTrue(any(f.startswith("building-vram-behind-everywhere:") for f in fails_vram), fails_vram)

        data_rss = copy.deepcopy(PERFORMANCE)
        for h in data_rss["hardware"]:
            for p in h["points"]:
                if p["framework"] == "poot" and "peak_rss_bytes" in p["metrics"]:
                    p["metrics"]["peak_rss_bytes"]["median"] *= 10.0
        _, fails_rss = hc.run_page(data_rss, self.STATUS_TEXT, GAPS)
        self.assertTrue(any(f.startswith("building-rss-lower-everywhere:") for f in fails_rss), fails_rss)

    def test_uncovered_performance_claim_outside_known_limitations_fails(self):
        extra = self.STATUS_TEXT.replace(
            "## Next\n",
            "- **[Extra perf](/docs/performance)** - 2x faster than llama.cpp.\n\n## Next\n",
        )
        _, fails = hc.run_page(PERFORMANCE, extra, GAPS)
        self.assertTrue(any("no derivation covers" in f for f in fails), fails)

    def test_no_stale_status_json_reference(self):
        self.assertNotIn("status.json", hc.GAPS.read_text())
        self.assertNotIn("status.json", Path(hc.__file__).read_text())


if __name__ == "__main__":
    unittest.main()
