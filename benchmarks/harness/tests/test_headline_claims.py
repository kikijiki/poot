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

    def test_the_42_cells_are_the_same_backend_pairs_only(self):
        cells = hc.cells(PERFORMANCE)
        self.assertEqual(len(cells), 42)
        self.assertEqual({c.pair for c in cells}, {"vulkan", "rocm", "cuda"})


class ChangedClaimTests(unittest.TestCase):
    def assert_red(self, limitations, claim):
        fails = failures(limitations)
        self.assertTrue(any(f.startswith(claim) for f in fails), fails)

    def test_a_changed_decode_bound_fails(self):
        self.assert_red(stated("in 28 of 42 cells, up to 1.5x", "in 27 of 42 cells, up to 1.5x"), "decode-behind-cells")
        self.assert_red(stated("up to 1.5x slower", "up to 1.6x slower"), "decode-high")
        self.assert_red(stated("ahead in 14 cells", "ahead in 15 cells"), "decode-ahead-cells")
        self.assert_red(stated("down to 0.95x", "down to 0.96x"), "decode-low")

    def test_a_changed_first_token_count_or_max_fails(self):
        self.assert_red(stated("in 19 of 42", "in 18 of 42"), "first-token-behind-cells")
        self.assert_red(stated("in 19 of 42", "in 19 of 41"), "first-token-cells")
        self.assert_red(stated("up to 2.0x slower", "up to 2.1x slower"), "first-token-max")

    def test_a_changed_gap_number_fails_even_though_it_was_declared(self):
        gap = {"first-token-max": {"claim": "first-token-max", "stated": "1.5", "derived": "2.0"}}
        fails = failures(stated("up to 2.0x slower", "up to 2.5x slower"), gaps=gap)
        self.assertTrue(any("review the entry" in f for f in fails), fails)

    def test_the_gap_fails_when_the_prose_is_fixed_to_the_data(self):
        gap = {"first-token-max": {"claim": "first-token-max", "stated": "1.5", "derived": "2.0"}}
        fails = failures(LIMITATIONS, gaps=gap)
        self.assertTrue(any("delete the entry" in f for f in fails), fails)

    def test_a_changed_memory_or_grid_number_fails(self):
        self.assert_red(stated("up to 1.02x", "up to 1.05x"), "memory-max")
        self.assert_red(stated("lower in 11 of 14 cells", "lower in 10 of 14 cells"), "memory-lower-cells")
        self.assert_red(stated("two machines", "three machines"), "grid-machines")
        self.assert_red(stated("five models", "four models"), "grid-models")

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
    ROADMAP = json.loads(hc.ROADMAP.read_text())

    def test_the_full_status_page_reproduces_with_no_declared_gap(self):
        checks, fails = hc.run_page(PERFORMANCE, self.STATUS_TEXT, GAPS, roadmap=self.ROADMAP)
        self.assertEqual(fails, [])
        self.assertEqual([c.claim for c in checks if not c.reproduces], [])
        names = {c.claim for c in checks}
        self.assertTrue(
            {
                "works-grid-machines",
                "works-grid-models",
                "building-decode-ahead",
                "building-decode-behind",
                "building-vram-lower",
                "building-vram-max",
                "building-first-token-ahead",
                "building-rss-lower",
                "building-rss-cells",
                "building-grid-machines",
                "building-grid-models",
            }
            <= names,
            names,
        )

    def test_works_and_building_grid_drift_fails(self):
        drifted_works = copy.deepcopy(self.ROADMAP)
        for card in drifted_works["kanbanCards"]:
            if card["id"] == "k-bench":
                card["line"] = card["line"].replace("two machines", "four machines")
        _, fails = hc.run_page(PERFORMANCE, self.STATUS_TEXT, GAPS, roadmap=drifted_works)
        self.assertTrue(any(f.startswith("works-grid-machines:") for f in fails), fails)

        drifted_building = copy.deepcopy(self.ROADMAP)
        for card in drifted_building["kanbanCards"]:
            if card["id"] == "k-grid-wide":
                card["line"] = card["line"].replace("five models measured", "four models measured")
        _, fails = hc.run_page(PERFORMANCE, self.STATUS_TEXT, GAPS, roadmap=drifted_building)
        self.assertTrue(any(f.startswith("building-grid-models:") for f in fails), fails)

    def test_building_directional_vram_and_rss_claims_fail_when_data_flips(self):
        data_vram = copy.deepcopy(PERFORMANCE)
        for h in data_vram["hardware"]:
            for p in h["points"]:
                if p["framework"] == "poot" and "peak_vram_bytes" in p["metrics"]:
                    p["metrics"]["peak_vram_bytes"]["median"] *= 0.1
        _, fails_vram = hc.run_page(data_vram, self.STATUS_TEXT, GAPS, roadmap=self.ROADMAP)
        self.assertTrue(any(f.startswith("building-vram-lower:") for f in fails_vram), fails_vram)

        data_rss = copy.deepcopy(PERFORMANCE)
        for h in data_rss["hardware"]:
            for p in h["points"]:
                if p["framework"] == "poot" and "peak_rss_bytes" in p["metrics"]:
                    p["metrics"]["peak_rss_bytes"]["median"] *= 10.0
        _, fails_rss = hc.run_page(data_rss, self.STATUS_TEXT, GAPS, roadmap=self.ROADMAP)
        self.assertTrue(any(f.startswith("building-rss-lower:") for f in fails_rss), fails_rss)

    def test_uncovered_performance_claim_outside_known_limitations_fails(self):
        extra = copy.deepcopy(self.ROADMAP)
        extra["kanbanCards"].append(
            {
                "id": "k-extra-perf",
                "lane": "core",
                "col": "building",
                "status": "building",
                "badge": "Building",
                "scopeTag": "All GPUs",
                "title": "Extra perf",
                "line": "2x faster than llama.cpp.",
                "doc": "/docs/performance",
            }
        )
        _, fails = hc.run_page(PERFORMANCE, self.STATUS_TEXT, GAPS, roadmap=extra)
        self.assertTrue(any("no derivation covers" in f for f in fails), fails)

    def test_uncovered_performance_card_metadata_fails(self):
        extra = copy.deepcopy(self.ROADMAP)
        for card in extra["kanbanCards"]:
            if card["id"] == "k-bench":
                card["badge"] = "39/39 Verified"
        _, fails = hc.run_page(PERFORMANCE, self.STATUS_TEXT, GAPS, roadmap=extra)
        self.assertTrue(any("uncovered number or claim" in f for f in fails), fails)

    def test_missing_status_view_in_page_fails(self):
        no_view = self.STATUS_TEXT.replace("<StatusView />", "")
        _, fails = hc.run_page(PERFORMANCE, no_view, GAPS, roadmap=self.ROADMAP)
        self.assertTrue(any("does not render <StatusView />" in f for f in fails), fails)

    def test_no_stale_status_json_reference(self):
        self.assertNotIn("status.json", hc.GAPS.read_text())
        self.assertNotIn("status.json", Path(hc.__file__).read_text())


if __name__ == "__main__":
    unittest.main()
