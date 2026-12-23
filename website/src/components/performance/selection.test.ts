import { describe, expect, test } from "bun:test";
import data from "../../data/performance.json";
import {
  CHART_METRICS,
  FOOTPRINT_METRICS,
  FRAMEWORK_COLORS,
  MS,
  SPEED_METRICS,
  TOK_S,
  frameworkColor,
  hardwareTag,
  metricInfo,
  seriesColor,
  seriesFramework,
} from "./format";
import {
  NO_DATA,
  activeFrameworks,
  allBackendColumns,
  allModelNotRun,
  allModelPoints,
  allModels,
  chartMetrics,
  commonMetrics,
  contextBarGroups,
  defaultModel,
  footprintMetricKeys,
  formatPairDelta,
  fromQuery,
  hardwareBackendColumns,
  hostRssBreakdown,
  metricStat,
  modelPointsByHardware,
  modelSize,
  orderedHardware,
  pointSeries,
  resolve,
  runBars,
  selectPoints,
  selectServePoints,
  serveLines,
  serveRowsAt,
  speedMetricKeys,
  toQuery,
} from "./selection";
import type { Hardware, NotRun, PerformanceData, Point, Stat } from "./types";

const stat = (median: number): Stat => ({ median, min: median * 0.99, max: median * 1.01, n: 5 });

type Spec = { framework: string; backend: string; model: string; isl: number; decode?: number; prefill?: number; extra?: Partial<Point> };

function point(s: Spec): Point {
  return {
    set: "set",
    date: "2026-10-23",
    model: s.model,
    framework: s.framework,
    backend: s.backend,
    series: `${s.framework} (${s.backend})`,
    precision: "bf16",
    isl: s.isl,
    repeats: 5,
    hosts: 1,
    host_labels: ["Host A"],
    cells: { verified: 1, unverified: 0 },
    spread: {},
    latest: true,
    verified: true,
    memory_scope: "inference",
    band: 0.01,
    metrics: { ...(s.decode ? { decode_tok_s: stat(s.decode) } : {}), ...(s.prefill ? { prefill_tok_s: stat(s.prefill) } : {}) },
    identity: {},
    ...s.extra,
  };
}

const poot = (model: string, isl: number, decode: number, prefill?: number, extra?: Partial<Point>, backend = "ptx") =>
  point({ framework: "poot", backend, model, isl, decode, prefill, extra });
const llama = (model: string, isl: number, decode: number, prefill?: number, extra?: Partial<Point>) =>
  point({ framework: "llamacpp", backend: "cuda", model, isl, decode, prefill, extra });

const hw = (id: string, points: Point[], not_run: NotRun[] = [], label = id): Hardware => ({ id, label, points, not_run });

const strix = hw(
  "amd-radeon-8060s-graphics",
  [
    poot("m1", 128, 100, 900, undefined, "rocm"),
    poot("m1", 128, 80, 700, undefined, "vulkan"),
    poot("m1", 8192, 50, 400, undefined, "rocm"),
    poot("m2", 128, 20, 90, undefined, "rocm"),
    poot("m2", 6, 22, undefined, undefined, "rocm"),
  ],
  [],
  "AMD Radeon 8060S Graphics",
);
const blackwell = hw(
  "nvidia-rtx-pro-6000-blackwell",
  [poot("m1", 128, 500), llama("m1", 128, 600), poot("m1", 8192, 400), llama("m1", 8192, 500), poot("n2", 128, 200)],
  [],
  "NVIDIA RTX PRO 6000 Blackwell",
);
const report: PerformanceData = { schema: 6, policy: { min_repeats: 5, max_uncertainty: 0.1 }, hardware: [blackwell, strix] };
const sel = (raw: Parameters<typeof resolve>[1]) => resolve(report, raw);

describe("defaults and hardware ordering", () => {
  test("Strix Halo is ordered first, followed by other hardware", () => {
    expect(orderedHardware(report).map((h) => h.id)).toEqual(["amd-radeon-8060s-graphics", "nvidia-rtx-pro-6000-blackwell"]);
  });

  test("hardwareTag produces concise labels for backend column headers", () => {
    expect(hardwareTag("amd-radeon-8060s-graphics", "AMD Radeon 8060S Graphics")).toBe("Strix Halo");
    expect(hardwareTag("nvidia-rtx-pro-6000-blackwell", "NVIDIA RTX PRO 6000 Blackwell")).toBe("Blackwell");
    expect(hardwareTag("other", "NVIDIA H100 SXM")).toBe("H100 SXM");
  });

  test("selection carries model only (no hardware toggle, no Bars/Lines view toggle, no Compare) and keeps URL clean", () => {
    expect(Object.keys(sel({})).sort()).toEqual(["model"]);
    expect(toQuery(sel({}))).toBe("model=m1");
    expect(fromQuery("hw=a100&view=lines&compare=1&model2=m1&host=h2&model=m2")).toEqual({ model: "m2" });
  });

  test("allModels unions latest models across all hardware entries", () => {
    expect(allModels(report)).toEqual(["m1", "m2", "n2"]);
  });
});

describe("one model across all hardware", () => {
  test("only the latest single-stream points of the selected model are selected", () => {
    expect(new Set(allModelPoints(report, "m2").map((p) => p.model))).toEqual(new Set(["m2"]));
    expect(allModelPoints(report, "m1")).toHaveLength(7);
  });

  test("an unknown model falls back to the default model", () => {
    expect(sel({ model: "nope" }).model).toBe("m1");
  });

  test("a superseded set is left out of the charts", () => {
    const old = poot("m1", 128, 10, undefined, { latest: false }, "rocm");
    const withOld = hw("amd-radeon-8060s-graphics", [...strix.points, old]);
    expect(selectPoints(withOld, "m1")).toHaveLength(selectPoints(strix, "m1").length);
  });
});

describe("charts", () => {
  const withMetrics = (model: string, metrics: Point["metrics"], isl = 128, backend = "ptx") => poot(model, isl, 1, undefined, { metrics }, backend);
  const reportOf = (...hardware: Hardware[]): PerformanceData => ({ ...report, hardware });
  const all: Point["metrics"] = {
    peak_rss_bytes: stat(1),
    ttft_ms: stat(2),
    decode_tok_s: stat(3),
    e2e_ms: stat(4),
    energy_j: stat(5),
    peak_vram_bytes: stat(6),
    prefill_tok_s: stat(7),
    weights_bytes: stat(8),
  };
  const full = hw("full", [withMetrics("m", all)]);

  test("every metric all hardware entries have is charted in order, with weights_bytes excluded", () => {
    const r = reportOf(full, hw("full2", [withMetrics("m", all)]));
    expect(chartMetrics(r, allModelPoints(r, "m"))).toEqual([
      "decode_tok_s",
      "prefill_tok_s",
      "ttft_ms",
      "e2e_ms",
      "peak_vram_bytes",
      "peak_rss_bytes",
      "energy_j",
    ]);
  });

  test("weights_bytes is excluded from CHART_METRICS, FOOTPRINT_METRICS, commonMetrics, and chartMetrics", () => {
    const committed = data as unknown as PerformanceData;
    expect(CHART_METRICS.map((m) => m.key)).not.toContain("weights_bytes");
    expect(FOOTPRINT_METRICS.map((m) => m.key)).not.toContain("weights_bytes");
    expect(commonMetrics(committed)).not.toContain("weights_bytes");
    for (const model of allModels(committed)) {
      const pts = allModelPoints(committed, model);
      expect(chartMetrics(committed, pts)).not.toContain("weights_bytes");
      expect(footprintMetricKeys(chartMetrics(committed, pts))).not.toContain("weights_bytes");
    }
  });

  test("a metric one hardware entry lacks is charted on none, and appears once that hardware has it", () => {
    const lacking = hw("lacking", [withMetrics("m", { decode_tok_s: stat(3), ttft_ms: stat(1) })]);
    const r = reportOf(full, lacking);
    expect(commonMetrics(r)).toEqual(["decode_tok_s", "ttft_ms"]);
    expect(chartMetrics(r, selectPoints(full, "m"))).toEqual(["decode_tok_s", "ttft_ms"]);
    const sampled = hw("lacking", [withMetrics("m", { decode_tok_s: stat(3), ttft_ms: stat(1), peak_vram_bytes: stat(2), energy_j: stat(5) })]);
    expect(commonMetrics(reportOf(full, sampled))).toEqual(["decode_tok_s", "ttft_ms", "peak_vram_bytes", "energy_j"]);
  });

  test("a superseded point does not make a metric common, and a model without the metric has no chart for it", () => {
    const old = hw("old", [poot("m", 128, 1, undefined, { latest: false, metrics: { energy_j: stat(1), decode_tok_s: stat(1) } })]);
    expect(commonMetrics(reportOf(full, old))).not.toContain("energy_j");
    const other = hw("other", [withMetrics("m", all), withMetrics("n", { decode_tok_s: stat(3) })]);
    expect(chartMetrics(reportOf(other, full), selectPoints(other, "n"))).toEqual(["decode_tok_s"]);
    expect(chartMetrics(reportOf(other, full), [])).toEqual([]);
  });

  test("a whole-run metric is one bar per framework and backend, on the longest input length that carries it", () => {
    const points = [
      withMetrics("m", { peak_rss_bytes: stat(10) }, 128),
      withMetrics("m", { peak_rss_bytes: stat(30) }, 8192),
      withMetrics("m", { peak_rss_bytes: stat(20) }, 128, "rocm"),
      withMetrics("m", { decode_tok_s: stat(1) }, 128, "vulkan"),
    ];
    expect(runBars(points, "peak_rss_bytes").map((b) => [b.label, b.value])).toEqual([
      ["poot (rocm)", 20],
      ["poot (ptx)", 30],
    ]);
    expect(CHART_METRICS.filter((m) => m.wholeRun).map((m) => m.key)).toEqual([
      "peak_vram_bytes",
      "peak_rss_bytes",
      "kv_bytes",
      "workspace_bytes",
      "energy_j",
    ]);
  });

  test("e2e_ms derives ttft_ms + 128 * tpot_ms when e2e_ms is absent, so all 4 speed metrics render on committed data", () => {
    const curvePt = withMetrics("m", { ttft_ms: stat(100), tpot_ms: stat(10) });
    expect(metricStat(curvePt, "e2e_ms")?.median).toBeCloseTo(1380, 6);
    const directPt = withMetrics("m", { ttft_ms: stat(100), tpot_ms: stat(10), e2e_ms: stat(1500) });
    expect(metricStat(directPt, "e2e_ms")?.median).toBe(1500);

    const committed = data as unknown as PerformanceData;
    const common = commonMetrics(committed);
    expect(speedMetricKeys(common).map((m) => m.key)).toEqual(SPEED_METRICS.map((m) => m.key));
    expect(common).toEqual([
      "decode_tok_s",
      "prefill_tok_s",
      "ttft_ms",
      "e2e_ms",
      "peak_vram_bytes",
      "peak_rss_bytes",
      "kv_bytes",
      "workspace_bytes",
      "energy_j",
    ]);
  });

  test("a memory bar says it includes the load only when the run has no load boundary", () => {
    const GiB = 2 ** 30;
    const split = withMetrics("m", { peak_rss_bytes: stat(6 * GiB), load_rss_bytes: stat(26 * GiB) });
    const lifetime = withMetrics("m", { peak_rss_bytes: stat(53 * GiB) }, 128, "rocm");
    lifetime.memory_scope = "includes_load";
    expect(runBars([split, lifetime], "peak_rss_bytes").map((b) => [b.label, b.note])).toEqual([
      ["poot (rocm)", "includes load"],
      ["poot (ptx)", null],
    ]);
    expect(runBars([withMetrics("m", { energy_j: stat(1) })], "energy_j").map((b) => b.note)).toEqual([null]);
  });

  test("host memory chart and metric labels explicitly identify process RSS and cover anon, file and shmem backing", () => {
    const rssChart = CHART_METRICS.find((m) => m.key === "peak_rss_bytes");
    expect(rssChart?.title).toBe("Host memory (RSS) at inference");
    expect(metricInfo("peak_rss_bytes").label).toBe("Host memory (RSS) at inference");
    expect(metricInfo("load_rss_bytes").label).toBe("Host memory (RSS) while loading");
    expect(metricInfo("rss_anon_bytes").label).toContain("anonymous");
    expect(metricInfo("rss_file_bytes").label).toContain("file-backed");
    expect(metricInfo("rss_shmem_bytes").label).toContain("shared");
  });
});

describe("URL round trip", () => {
  test("a model selection survives the query string", () => {
    const s = sel({ model: "n2" });
    expect(resolve(report, fromQuery(toQuery(s)))).toEqual(s);
  });

  test("the default URL has model only: no hw, no view, no compare, no metrics, no host", () => {
    expect([...new URLSearchParams(toQuery(sel({}))).keys()]).toEqual(["model"]);
  });

  test("a query with unknown values or legacy parameters resolves cleanly to defaults", () => {
    expect(resolve(report, fromQuery("hw=zzz&compare=1&model2=m2&metrics=bogus&host=h&view=lines&model=x"))).toEqual(sel({}));
  });
});

describe("unified 4 backend-hardware columns, per-hardware scaling, and best-competitor deltas", () => {
  test("displays all 4 backend-hardware columns for every committed model with hardware inside the backend label", () => {
    const committed = data as unknown as PerformanceData;
    for (const model of allModels(committed)) {
      const cols = allBackendColumns(committed, model);
      expect(cols.map((c) => c.label)).toEqual([
        "ROCm (Strix Halo)",
        "Vulkan (Strix Halo)",
        "wgpu (Strix Halo)",
        "PTX / CUDA (Blackwell)",
      ]);
      expect(cols[0].seriesIds).toEqual(["poot rocm", "llamacpp rocm"]);
      expect(cols[1].seriesIds).toEqual(["poot vulkan", "llamacpp vulkan"]);
      expect(cols[2].seriesIds).toEqual(["poot wgpu"]);
    }

    const q4Cols = allBackendColumns(committed, "qwen3-4b");
    expect(q4Cols[3].seriesIds).toEqual(["poot ptx", "llamacpp cuda", "candle cuda", "transformers cuda"]);
  });

  test("preserves not-run entries tagged with hardware across all hardware entries", () => {
    const committed = data as unknown as PerformanceData;
    const gaps = allModelNotRun(committed, "gpt-oss-20b");
    expect(gaps).toHaveLength(1);
    expect(gaps[0].framework).toBe("transformers");
    expect(gaps[0].hwTag).toBe("Blackwell");
  });

  test("scales each context length independently and keeps Strix Halo and Blackwell on independent hardware scales", () => {
    const byHw = modelPointsByHardware(report, "m1");
    const cols = allBackendColumns(report, "m1");
    const rocmStrix = cols.find((c) => c.label === "ROCm (Strix Halo)")!;
    const ptxBlackwell = cols.find((c) => c.label === "PTX / CUDA (Blackwell)")!;

    const strixGroups = contextBarGroups(rocmStrix.points, "decode_tok_s", rocmStrix, byHw.get(rocmStrix.hwId));
    const bwGroups = contextBarGroups(ptxBlackwell.points, "decode_tok_s", ptxBlackwell, byHw.get(ptxBlackwell.hwId));

    // Strix ROCm at 128 tok is 100 tok/s (max on Strix Halo = 100) -> 100% bar width, NOT squished by Blackwell's 600 tok/s
    expect(strixGroups[0].maxValue).toBe(100);
    expect(Math.round(strixGroups[0].entries[0].pct)).toBe(100);

    // Blackwell at 128 tok scales against Blackwell's own 600 tok/s
    expect(bwGroups[0].maxValue).toBe(600);
    expect(bwGroups[0].entries.map((e) => Math.round(e.pct))).toEqual([83, 100]);
  });

  test("multi-framework cells compare poot against the strongest competitor and name it explicitly", () => {
    const pts = [
      point({ framework: "poot", backend: "ptx", model: "q", isl: 8192, extra: { metrics: { ttft_ms: stat(120) } } }),
      point({ framework: "llamacpp", backend: "cuda", model: "q", isl: 8192, extra: { metrics: { ttft_ms: stat(417) } } }),
      point({ framework: "transformers", backend: "cuda", model: "q", isl: 8192, extra: { metrics: { ttft_ms: stat(67) } } }),
      point({ framework: "candle", backend: "cuda", model: "q", isl: 8192, extra: { metrics: { ttft_ms: stat(968) } } }),
    ];
    const [col] = hardwareBackendColumns(hw("nvidia-rtx-pro-6000-blackwell", pts), pts, "q");
    const groups = contextBarGroups(pts, "ttft_ms", col, pts);
    // Must compare poot (120 ms) against transformers (67 ms, the fastest competitor), NOT llama.cpp (417 ms)
    expect(groups[0].delta?.refLabel).toBe("transformers");
    expect(groups[0].delta?.outcome).toBe("behind");
    expect(groups[0].delta?.text).toBe("+79.1% vs transformers");
  });

  test("formatPairDelta classifies ahead vs behind vs tie cleanly for both directions and names the baseline", () => {
    expect(formatPairDelta(120, 100, true, "llama.cpp")).toEqual({
      text: "1.20x vs llama.cpp",
      refLabel: "llama.cpp",
      outcome: "ahead",
    });
    expect(formatPairDelta(80, 100, true, "llama.cpp")).toEqual({
      text: "0.80x vs llama.cpp",
      refLabel: "llama.cpp",
      outcome: "behind",
    });
    expect(formatPairDelta(101, 100, true, "llama.cpp")?.outcome).toBe("tie");

    expect(formatPairDelta(80, 100, false, "llama.cpp")).toEqual({
      text: "-20.0% vs llama.cpp",
      refLabel: "llama.cpp",
      outcome: "ahead",
    });
    expect(formatPairDelta(125, 100, false, "transformers")).toEqual({
      text: "+25.0% vs transformers",
      refLabel: "transformers",
      outcome: "behind",
    });
    expect(formatPairDelta(200, 100, false, "transformers")).toEqual({
      text: "2.0x higher vs transformers",
      refLabel: "transformers",
      outcome: "behind",
    });
    expect(formatPairDelta(101, 100, false, "llama.cpp")?.outcome).toBe("tie");
  });

  test("activeFrameworks lists distinct frameworks across all hardware in display order", () => {
    const committed = data as unknown as PerformanceData;
    expect(activeFrameworks(allModelPoints(committed, "qwen3-4b")).map((f) => f.label)).toEqual([
      "poot",
      "llama.cpp",
      "candle",
      "transformers",
    ]);
    expect(activeFrameworks(allModelPoints(committed, "qwen3-4b-q4km")).map((f) => f.label)).toEqual(["poot", "llama.cpp"]);
  });
});

describe("default model", () => {
  test("a model's size is read from its id; an id without one is the largest", () => {
    expect([modelSize("qwen3-0.6b"), modelSize("qwen3-4b-q4km"), modelSize("qwen4-35b-a3b-q6")]).toEqual([0.6, 4, 35]);
    expect(modelSize("model-without-size")).toBe(Number.POSITIVE_INFINITY);
  });

  test("prefers qwen4 when present, otherwise picks the smallest model", () => {
    expect(defaultModel(["qwen4-35b-a3b-q6", "qwen3-4b", "qwen3-0.6b", "model-without-size"])).toBe("qwen4-35b-a3b-q6");
    expect(defaultModel(["model-without-size", "qwen3-4b-q4km", "qwen3-0.6b"])).toBe("qwen3-0.6b");
    expect(defaultModel(["qwen3-4b-q4km", "qwen3-4b"])).toBe("qwen3-4b");
  });

  test("the page opens on qwen4 on the committed data", () => {
    const committed = data as unknown as PerformanceData;
    expect(resolve(committed, {}).model).toBe("qwen4-35b-a3b-q6");
  });
});

describe("consistent framework colors", () => {
  const committed = data as unknown as PerformanceData;
  const allSeries = [...new Set(committed.hardware.flatMap((h) => h.points.map(pointSeries)))];

  test("every framework in the committed data has a registered color token", () => {
    const frameworks = [...new Set(allSeries.map(seriesFramework))];
    expect(frameworks.filter((fw) => !(fw in FRAMEWORK_COLORS))).toEqual([]);
    expect(new Set(Object.values(FRAMEWORK_COLORS)).size).toBe(Object.keys(FRAMEWORK_COLORS).length);
  });

  test("every poot series shares one identical color token regardless of backend", () => {
    const pootBackends = ["poot rocm", "poot vulkan", "poot wgpu", "poot ptx"];
    const tokens = new Set(pootBackends.map(seriesColor));
    expect(tokens.size).toBe(1);
    expect(seriesColor("poot rocm")).toBe("var(--color-poot)");
  });

  test("every llama.cpp series shares one identical color token regardless of backend", () => {
    const llamaBackends = ["llamacpp rocm", "llamacpp vulkan", "llamacpp cuda"];
    const tokens = new Set(llamaBackends.map(seriesColor));
    expect(tokens.size).toBe(1);
    expect(seriesColor("llamacpp rocm")).toBe("var(--color-llamacpp)");
  });

  test("distinct frameworks use distinct color tokens across every committed series", () => {
    expect(frameworkColor("poot")).not.toBe(frameworkColor("llamacpp"));
    expect(frameworkColor("poot")).not.toBe(frameworkColor("candle"));
    expect(frameworkColor("poot")).not.toBe(frameworkColor("transformers"));

    const byFramework = new Map<string, Set<string>>();
    for (const id of allSeries) {
      const fw = seriesFramework(id);
      const set = byFramework.get(fw) ?? new Set<string>();
      set.add(seriesColor(id));
      byFramework.set(fw, set);
    }
    for (const [, colors] of byFramework) {
      expect(colors.size).toBe(1);
    }
  });
});

describe("serve-throughput points", () => {
  const serve = (model: string, framework: string, concurrency: number, outputTokS: number, extra?: Partial<Point>) =>
    point({
      framework,
      backend: "ptx",
      model,
      isl: 128,
      extra: { concurrency, metrics: { output_tok_s: stat(outputTokS), ttft_ms: stat(20 + concurrency), tpot_ms: stat(5) }, ...extra },
    });
  const served = hw("srv", [
    poot("m1", 128, 100),
    serve("m1", "poot", 16, 900),
    serve("m1", "poot", 1, 120),
    serve("m1", "poot", 4, 400),
    serve("m1", "llamacpp", 1, 150),
    serve("m1", "llamacpp", 4, 300),
    serve("m1", "poot", 4, 1, { latest: false }),
    serve("m2", "poot", 1, 50),
  ]);

  test("a serve point is never drawn on the input-token axis, and a single stream never on the serve axis", () => {
    expect(selectPoints(served, "m1").every((p) => p.concurrency === undefined)).toBe(true);
    expect(selectPoints(served, "m1")).toHaveLength(1);
    const serving = selectServePoints(served, "m1");
    expect(serving).toHaveLength(5);
    expect(serving.every((p) => p.concurrency !== undefined && p.latest && p.model === "m1")).toBe(true);
  });

  test("each framework and backend is one line over the concurrency, in ascending order", () => {
    const lines = serveLines(selectServePoints(served, "m1"), "output_tok_s");
    expect(lines.map((l) => l.id)).toEqual(["poot ptx", "llamacpp ptx"]);
    expect(lines[0].points.map((p) => [p.concurrency, p.stat.median])).toEqual([
      [1, 120],
      [4, 400],
      [16, 900],
    ]);
    expect(lines[1].points.map((p) => p.concurrency)).toEqual([1, 4]);
  });

  test("serve tooltip rows match visual top-to-bottom order at each concurrency, with missing series at the bottom", () => {
    const lines = serveLines(selectServePoints(served, "m1"), "output_tok_s");
    expect(serveRowsAt(lines, 1, TOK_S).map((r) => [r.id, r.value])).toEqual([
      ["llamacpp ptx", "150.0 tok/s"],
      ["poot ptx", "120.0 tok/s"],
    ]);
    expect(serveRowsAt(lines, 16, TOK_S).map((r) => [r.id, r.value])).toEqual([
      ["poot ptx", "900.0 tok/s"],
      ["llamacpp ptx", NO_DATA],
    ]);

    const lat = serveLines(
      [
        serve("m1", "poot", 4, 400, { metrics: { ttft_ms: stat(18.5) } }),
        serve("m1", "llamacpp", 4, 300, { metrics: { ttft_ms: stat(42.0) } }),
      ],
      "ttft_ms",
    );
    expect(serveRowsAt(lat, 4, MS).map((r) => [r.id, r.value])).toEqual([
      ["llamacpp ptx", "42.0 ms"],
      ["poot ptx", "18.5 ms"],
    ]);
  });

  test("a metric no serve point carries has no line", () => {
    expect(serveLines(selectServePoints(served, "m1"), "decode_tok_s")).toEqual([]);
  });

  test("hostRssBreakdown surfaces private (anon) vs reclaimable (file) GiB on peak_rss_bytes bars only", () => {
    const GIB = 1024 ** 3;
    const pt = poot("qwen4-35b-a3b-q6", 8192, 50, 800, {
      metrics: {
        peak_rss_bytes: stat(21.5 * GIB),
        rss_anon_bytes: stat(1.12 * GIB),
        rss_file_bytes: stat(20.38 * GIB),
        peak_vram_bytes: stat(1.0 * GIB),
      },
    });
    expect(hostRssBreakdown(pt, "peak_rss_bytes")).toBe("private (anon) 1.12 GiB, reclaimable (file) 20.38 GiB");
    expect(hostRssBreakdown(pt, "peak_vram_bytes")).toBeNull();
    const bars = runBars([pt], "peak_rss_bytes");
    expect(bars[0].rssBreakdown).toBe("private (anon) 1.12 GiB, reclaimable (file) 20.38 GiB");
  });
});
