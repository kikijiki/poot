import { describe, expect, test } from "bun:test";
import committedData from "../../data/performance.json";
import roadmapData from "./roadmap.json";
import type { PerformanceData, Point } from "../performance/types";
import {
  extractPairedCells,
  formatRatio,
  gaugeBarLayout,
  median,
  summarizeStatusPerformance,
} from "./statusMetrics";

const committed = committedData as unknown as PerformanceData;

function makePoint(overrides: Partial<Point> = {}): Point {
  return {
    set: "test-set",
    date: "2026-10-01",
    model: "qwen3-0.6b",
    framework: "poot",
    backend: "vulkan",
    series: "poot vulkan",
    precision: "bf16",
    isl: 128,
    repeats: 5,
    hosts: 1,
    host_labels: ["host-a"],
    cells: { verified: 1, unverified: 0 },
    spread: {},
    latest: true,
    verified: true,
    memory_scope: "inference",
    band: 0.02,
    metrics: {
      decode_tok_s: { median: 50, min: 49, max: 51, n: 5 },
      ttft_ms: { median: 20, min: 19, max: 21, n: 5 },
      peak_vram_bytes: { median: 2 * 2 ** 30, min: 2 * 2 ** 30, max: 2 * 2 ** 30, n: 5 },
      peak_rss_bytes: { median: 0.5 * 2 ** 30, min: 0.5 * 2 ** 30, max: 0.5 * 2 ** 30, n: 5 },
    },
    identity: {},
    ...overrides,
  };
}

describe("median", () => {
  test("computes odd and even medians without mutating input", () => {
    const odd = [3, 1, 2];
    expect(median(odd)).toBe(2);
    expect(odd).toEqual([3, 1, 2]);
    expect(median([10, 2, 6, 4])).toBe(5);
  });
});

describe("committed benchmark summary", () => {
  const summary = summarizeStatusPerformance(committed);

  test("derives exact overall counts across standing grid", () => {
    expect(summary.machines).toBe(2);
    expect(summary.models).toBe(5);
    expect(summary.pairs).toBe(42);
    expect(summary.overall).not.toBeNull();
    expect(summary.overall!.decode.count).toBe(42);
    expect(summary.overall!.decode.behindCount).toBe(28);
    expect(summary.overall!.decode.aheadCount).toBe(14);
    expect(formatRatio(summary.overall!.decode.min)).toBe("0.95x");
    expect(summary.overall!.decode.max).toBeCloseTo(1.5448, 3);

    expect(summary.overall!.ttft.count).toBe(42);
    expect(summary.overall!.ttft.aheadCount).toBe(23);
    expect(summary.overall!.ttft.behindCount).toBe(19);
    expect(formatRatio(summary.overall!.ttft.min)).toBe("0.25x");
    expect(summary.overall!.ttft.max).toBeCloseTo(1.9998, 3);

    expect(summary.overall!.vram).not.toBeNull();
    expect(summary.overall!.vram!.count).toBe(14);
    expect(summary.overall!.vram!.aheadCount).toBe(11);
    expect(summary.overall!.vram!.max).toBeCloseTo(1.0152, 3);

    expect(summary.overall!.rss).not.toBeNull();
    expect(summary.overall!.rss!.count).toBe(14);
    expect(summary.overall!.rss!.aheadCount).toBe(12);
    expect(summary.overall!.rss!.behindCount).toBe(2);
  });

  test("derives per-backend paired summaries for Vulkan, ROCm, and PTX / CUDA", () => {
    expect(summary.backends.map((b) => b.key)).toEqual(["vulkan", "rocm", "cuda"]);
    expect(summary.backends.map((b) => b.label)).toEqual(["Vulkan", "ROCm", "PTX / CUDA"]);
    for (const b of summary.backends) {
      expect(b.pairs).toBe(14);
    }

    const cuda = summary.backends.find((b) => b.key === "cuda")!;
    expect(cuda.decode.aheadCount).toBe(2);
    expect(cuda.decode.behindCount).toBe(12);
    expect(cuda.ttft.aheadCount).toBe(8);
    expect(cuda.ttft.behindCount).toBe(6);
    expect(cuda.vram!.aheadCount).toBe(4);
    expect(cuda.vram!.count).toBe(5);

    const rocm = summary.backends.find((b) => b.key === "rocm")!;
    expect(rocm.decode.aheadCount).toBe(10);
    expect(rocm.decode.behindCount).toBe(4);
    expect(rocm.ttft.aheadCount).toBe(8);
    expect(rocm.ttft.behindCount).toBe(6);
    expect(rocm.vram!.aheadCount).toBe(3);
    expect(rocm.vram!.count).toBe(5);

    const vulkan = summary.backends.find((b) => b.key === "vulkan")!;
    expect(vulkan.decode.aheadCount).toBe(2);
    expect(vulkan.decode.behindCount).toBe(12);
    expect(vulkan.ttft.aheadCount).toBe(7);
    expect(vulkan.ttft.behindCount).toBe(7);
    expect(vulkan.vram!.aheadCount).toBe(4);
    expect(vulkan.vram!.count).toBe(4);
  });

  test("derives standalone wgpu reference summary without cross-backend pairing", () => {
    expect(summary.wgpu).not.toBeNull();
    expect(summary.wgpu!.cells).toBe(14);
    expect(summary.wgpu!.models).toBe(5);
    expect(summary.wgpu!.decodeTokS!.count).toBe(14);
    expect(summary.wgpu!.vramGib!.count).toBe(5);
    expect(summary.wgpu!.rssGib!.count).toBe(5);
  });
});

describe("pairing rules on synthetic data", () => {
  test("excludes unverified, superseded, concurrent, and cross-backend points", () => {
    const report: PerformanceData = {
      schema: 1,
      policy: { min_repeats: 5, max_uncertainty: 0.1 },
      hardware: [
        {
          id: "gpu-a",
          label: "GPU A",
          not_run: [],
          points: [
            // Valid Vulkan pair (isl 128)
            makePoint({ framework: "poot", backend: "vulkan", series: "poot vulkan" }),
            makePoint({
              framework: "llamacpp",
              backend: "vulkan",
              series: "llamacpp vulkan",
              metrics: {
                decode_tok_s: { median: 100, min: 99, max: 101, n: 5 },
                ttft_ms: { median: 40, min: 39, max: 41, n: 5 },
                peak_vram_bytes: { median: 4 * 2 ** 30, min: 4 * 2 ** 30, max: 4 * 2 ** 30, n: 5 },
                peak_rss_bytes: { median: 1 * 2 ** 30, min: 1 * 2 ** 30, max: 1 * 2 ** 30, n: 5 },
              },
            }),
            // Unverified pair (isl 512) -> excluded
            makePoint({ isl: 512, verified: false }),
            makePoint({ isl: 512, framework: "llamacpp", backend: "vulkan", series: "llamacpp vulkan" }),
            // Concurrent serve pair -> excluded
            makePoint({ isl: 128, concurrency: 4 }),
            makePoint({ isl: 128, concurrency: 4, framework: "llamacpp", backend: "vulkan", series: "llamacpp vulkan" }),
            // Cross-backend points (poot rocm + llamacpp cuda) -> never paired
            makePoint({ isl: 2048, framework: "poot", backend: "rocm", series: "poot rocm" }),
            makePoint({ isl: 2048, framework: "llamacpp", backend: "cuda", series: "llamacpp cuda" }),
            // Non-latest point -> excluded
            makePoint({ isl: 4096, latest: false }),
            makePoint({ isl: 4096, framework: "llamacpp", backend: "vulkan", series: "llamacpp vulkan" }),
          ],
        },
      ],
    };

    const cells = extractPairedCells(report);
    expect(cells).toHaveLength(1);
    expect(cells[0].pairKey).toBe("vulkan");
    expect(cells[0].decodeRatio).toBe(2);
    expect(cells[0].ttftRatio).toBe(0.5);
    expect(cells[0].vramRatio).toBe(0.5);
    expect(cells[0].rssRatio).toBe(0.5);
  });

  test("excludes non-inference memory scope from VRAM/RSS ratios and collapses multiple points by median", () => {
    const report: PerformanceData = {
      schema: 1,
      policy: { min_repeats: 5, max_uncertainty: 0.1 },
      hardware: [
        {
          id: "gpu-b",
          label: "NVIDIA RTX Test",
          not_run: [],
          points: [
            makePoint({
              framework: "poot",
              backend: "ptx",
              series: "poot ptx",
              memory_scope: "includes_load",
              metrics: {
                decode_tok_s: { median: 40, min: 39, max: 41, n: 5 },
                ttft_ms: { median: 10, min: 9, max: 11, n: 5 },
                peak_vram_bytes: { median: 8 * 2 ** 30, min: 8 * 2 ** 30, max: 8 * 2 ** 30, n: 5 },
              },
            }),
            makePoint({
              framework: "poot",
              backend: "ptx",
              series: "poot ptx",
              memory_scope: "includes_load",
              metrics: {
                decode_tok_s: { median: 60, min: 59, max: 61, n: 5 },
                ttft_ms: { median: 30, min: 29, max: 31, n: 5 },
                peak_vram_bytes: { median: 8 * 2 ** 30, min: 8 * 2 ** 30, max: 8 * 2 ** 30, n: 5 },
              },
            }),
            makePoint({
              framework: "llamacpp",
              backend: "cuda",
              series: "llamacpp cuda",
              memory_scope: "inference",
              metrics: {
                decode_tok_s: { median: 100, min: 99, max: 101, n: 5 },
                ttft_ms: { median: 20, min: 19, max: 21, n: 5 },
                peak_vram_bytes: { median: 4 * 2 ** 30, min: 4 * 2 ** 30, max: 4 * 2 ** 30, n: 5 },
              },
            }),
          ],
        },
      ],
    };

    const summary = summarizeStatusPerformance(report);
    expect(summary.pairs).toBe(1);
    expect(summary.overall!.decode.median).toBe(2);
    expect(summary.overall!.ttft.median).toBe(1);
    expect(summary.overall!.vram).toBeNull();
    expect(summary.backends[0].hardwareLabel).toBe("RTX Test");
  });
});

describe("gaugeBarLayout", () => {
  test("classifies ahead, behind, and mixed ranges", () => {
    const ahead = gaugeBarLayout({ min: 0.02, median: 0.3, max: 0.63 }, 1.2);
    expect(ahead.tone).toBe("ahead");
    expect(ahead.splitWithinPct).toBeNull();

    const behind = gaugeBarLayout({ min: 1.01, median: 1.28, max: 1.83 }, 2.5);
    expect(behind.tone).toBe("behind");
    expect(behind.splitWithinPct).toBeNull();

    const mixed = gaugeBarLayout({ min: 0.25, median: 1.3, max: 3.45 }, 4.0);
    expect(mixed.tone).toBe("mixed");
    expect(mixed.splitWithinPct).not.toBeNull();
    expect(mixed.splitWithinPct!).toBeGreaterThan(5);
    expect(mixed.splitWithinPct!).toBeLessThan(95);
  });
});

describe("kanban card badges", () => {
  const ALLOWED_BADGES: Readonly<Record<string, string>> = {
    Partial: "partial",
    Experimental: "experimental",
  };

  test("only Partial and Experimental qualifier badges appear on Kanban cards", () => {
    const badgedCards: Array<{ id: string; badge: string; status: string }> = [];
    for (const card of roadmapData.kanbanCards as Array<{
      id: string;
      badge?: string;
      status?: string;
    }>) {
      if (card.badge === undefined && card.status === undefined) continue;
      expect(card.badge).toBeDefined();
      expect(card.status).toBeDefined();
      expect(ALLOWED_BADGES[card.badge!]).toBe(card.status!);
      badgedCards.push({ id: card.id, badge: card.badge!, status: card.status! });
    }

    expect(badgedCards).toEqual([
      { id: "k-tp", badge: "Partial", status: "partial" },
      { id: "k-npu", badge: "Experimental", status: "experimental" },
    ]);
  });
});
