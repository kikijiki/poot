import { describe, expect, test } from "bun:test";
import data from "../../data/performance.json";
import { SERIES_SLOTS, seriesColor } from "./format";
import { CHART_METRICS, MS, TOK_S, metricInfo } from "./format";
import { legendGroups, legendSeries, NO_DATA, rowsAt, selectServePoints, serveLines, serveRowsAt, chartMetrics, commonMetrics, runBars, defaultSecond, yTop, defaultHardware, defaultModel, modelSize, fromQuery, options, pointSeries, resolve, selectPoints, seriesLines, toQuery } from "./selection";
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

const hw = (id: string, points: Point[], not_run: NotRun[] = []): Hardware => ({ id, label: id, points, not_run });

const strix = hw("amd-radeon-8060s-graphics", [
  poot("m1", 128, 100, 900),
  poot("m1", 128, 80, 700, undefined, "vulkan"),
  llama("m1", 128, 150, 3000),
  poot("m1", 8192, 50, 400),
  llama("m1", 8192, 100, 2000),
  poot("m2", 128, 20, 90),
  poot("m2", 6, 22),
]);
const a100 = hw("a100", [poot("n1", 128, 50), llama("n1", 128, 200), poot("n2", 128, 20)]);
const report: PerformanceData = { schema: 6, policy: { min_repeats: 5, max_uncertainty: 0.1 }, hardware: [a100, strix] };
const sel = (raw: Parameters<typeof resolve>[1]) => resolve(report, raw);

describe("defaults", () => {
  test("the page opens on the Strix Halo entry, whatever the other hardware has", () => {
    expect(defaultHardware(report).id).toBe("amd-radeon-8060s-graphics");
  });

  test("without a Strix Halo entry the first hardware is the default", () => {
    expect(defaultHardware({ ...report, hardware: [a100] }).id).toBe("a100");
  });

  test("the selection has no host: one hardware choice per GPU model, hosts only inform the point", () => {
    expect(Object.keys(sel({})).sort()).toEqual(["hw", "model"]);
    expect(toQuery(sel({}))).toBe("hw=amd-radeon-8060s-graphics&model=m1");
    expect(fromQuery("hw=a100&host=h2&model=n1")).not.toHaveProperty("host");
  });

  test("the default selection is Strix Halo and its first model", () => {
    expect(sel({})).toEqual({ hw: "amd-radeon-8060s-graphics", model: "m1" });
  });
});

describe("one model at a time", () => {
  test("only the points of the selected model are selected", () => {
    expect(new Set(selectPoints(strix, sel({ model: "m2" })).map((p) => p.model))).toEqual(new Set(["m2"]));
  });

  test("an unknown model falls back to the first model of the hardware", () => {
    expect(sel({ model: "nope" }).model).toBe("m1");
  });

  test("a superseded set is left out of the charts", () => {
    const old = poot("m1", 128, 10, undefined, { latest: false });
    const withOld = hw("amd-radeon-8060s-graphics", [...strix.points, old]);
    const s = resolve({ ...report, hardware: [withOld] }, {});
    expect(selectPoints(withOld, s)).toHaveLength(selectPoints(strix, s).length);
  });

  test("an unknown hardware falls back to the default", () => {
    expect(sel({ hw: "nope" }).hw).toBe("amd-radeon-8060s-graphics");
  });
});

describe("charts", () => {
  const withMetrics = (model: string, metrics: Point["metrics"], isl = 128, backend = "ptx") => poot(model, isl, 1, undefined, { metrics }, backend);
  const reportOf = (...hardware: Hardware[]): PerformanceData => ({ ...report, hardware });
  const all: Point["metrics"] = { peak_rss_bytes: stat(1), ttft_ms: stat(2), decode_tok_s: stat(3), e2e_ms: stat(4), energy_j: stat(5), peak_vram_bytes: stat(6), prefill_tok_s: stat(7) };
  const full = hw("full", [withMetrics("m", all)]);

  test("every metric all hardware entries have is charted, in the page's order", () => {
    const r = reportOf(full, hw("full2", [withMetrics("m", all)]));
    expect(chartMetrics(r, selectPoints(full, { hw: "full", model: "m" }))).toEqual(["decode_tok_s", "prefill_tok_s", "ttft_ms", "e2e_ms", "peak_rss_bytes", "peak_vram_bytes", "energy_j"]);
  });

  test("a metric one hardware entry lacks is charted on none, and appears once that hardware has it", () => {
    const lacking = hw("lacking", [withMetrics("m", { decode_tok_s: stat(3), ttft_ms: stat(1) })]);
    const r = reportOf(full, lacking);
    expect(commonMetrics(r)).toEqual(["decode_tok_s", "ttft_ms"]);
    expect(chartMetrics(r, selectPoints(full, { hw: "full", model: "m" }))).toEqual(["decode_tok_s", "ttft_ms"]);
    const sampled = hw("lacking", [withMetrics("m", { decode_tok_s: stat(3), ttft_ms: stat(1), peak_vram_bytes: stat(2), energy_j: stat(5) })]);
    expect(commonMetrics(reportOf(full, sampled))).toEqual(["decode_tok_s", "ttft_ms", "peak_vram_bytes", "energy_j"]);
  });

  test("a superseded point does not make a metric common, and a model without the metric has no chart for it", () => {
    const old = hw("old", [poot("m", 128, 1, undefined, { latest: false, metrics: { energy_j: stat(1), decode_tok_s: stat(1) } })]);
    expect(commonMetrics(reportOf(full, old))).not.toContain("energy_j");
    const other = hw("other", [withMetrics("m", all), withMetrics("n", { decode_tok_s: stat(3) })]);
    expect(chartMetrics(reportOf(other, full), selectPoints(other, { hw: "other", model: "n" }))).toEqual(["decode_tok_s"]);
    expect(chartMetrics(reportOf(other, full), [])).toEqual([]);
  });

  test("a whole-run metric is one bar per framework and backend, on the longest input length that carries it", () => {
    const points = [
      withMetrics("m", { peak_rss_bytes: stat(10) }, 128),
      withMetrics("m", { peak_rss_bytes: stat(30) }, 8192),
      withMetrics("m", { peak_rss_bytes: stat(20) }, 128, "rocm"),
      withMetrics("m", { decode_tok_s: stat(1) }, 128, "vulkan"),
    ];
    expect(runBars(points, "peak_rss_bytes").map((b) => [b.label, b.value])).toEqual([["poot (rocm)", 20], ["poot (ptx)", 30]]);
    expect(CHART_METRICS.filter((m) => m.wholeRun).map((m) => m.key)).toEqual(["peak_rss_bytes", "peak_vram_bytes", "weights_bytes", "kv_bytes", "workspace_bytes", "energy_j"]);
  });

  test("the engine-reported memory classes are charted only for the hardware whose runs recorded them", () => {
    const GiB = 2 ** 30;
    const classes = { weights_bytes: stat(GiB), kv_bytes: stat(GiB / 4), workspace_bytes: stat(GiB / 8) };
    const recorded = hw("full", [withMetrics("m", { decode_tok_s: stat(1), ...classes })]);
    const stored = hw("old", [withMetrics("m", { decode_tok_s: stat(1) })]);
    expect(commonMetrics(reportOf(recorded))).toEqual(["decode_tok_s", "weights_bytes", "kv_bytes", "workspace_bytes"]);
    expect(commonMetrics(reportOf(recorded, stored))).toEqual(["decode_tok_s"]);
  });

  test("a memory bar says it includes the load only when the run has no load boundary", () => {
    const GiB = 2 ** 30;
    const split = withMetrics("m", { peak_rss_bytes: stat(6 * GiB), load_rss_bytes: stat(26 * GiB) });
    const lifetime = withMetrics("m", { peak_rss_bytes: stat(53 * GiB) }, 128, "rocm");
    lifetime.memory_scope = "includes_load";
    expect(runBars([split, lifetime], "peak_rss_bytes").map((b) => [b.label, b.note])).toEqual([["poot (rocm)", "includes load"], ["poot (ptx)", null]]);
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
  test("a selection survives the query string", () => {
    const s = sel({ hw: "a100", model: "n2" });
    expect(resolve(report, fromQuery(toQuery(s)))).toEqual(s);
  });

  test("the URL has hardware and model only: no metrics, no host, no scenario, no view", () => {
    expect([...new URLSearchParams(toQuery(sel({}))).keys()]).toEqual(["hw", "model"]);
  });

  test("a query with unknown values or the dropped parameters resolves to the defaults", () => {
    expect(resolve(report, fromQuery("hw=zzz&metrics=bogus&host=h&view=table&model=x"))).toEqual(sel({}));
  });
});

describe("series over the input tokens", () => {
  test("one line per framework and backend, ordered by input tokens, only points that carry the metric", () => {
    const lines = seriesLines(selectPoints(strix, sel({})), "decode_tok_s");
    expect(lines.map((l) => l.label).sort()).toEqual(["llamacpp (cuda)", "poot (ptx)", "poot (vulkan)"]);
    const llamaLine = lines.find((l) => l.label === "llamacpp (cuda)")!;
    expect(llamaLine.points.map((p) => p.isl)).toEqual([128, 8192]);
    const prefill = seriesLines(selectPoints(strix, sel({})), "prefill_tok_s");
    expect(prefill.find((l) => l.label === "llamacpp (cuda)")!.points).toHaveLength(2);
  });

  test("a line with an unverified point is not verified", () => {
    const pts = [poot("m", 128, 10), poot("m", 512, 9, undefined, { verified: false })];
    expect(seriesLines(pts, "decode_tok_s")[0].verified).toBe(false);
  });

  test("single points and sweep points of one series share the axis", () => {
    const lines = seriesLines(selectPoints(strix, sel({ model: "m2" })), "decode_tok_s");
    expect(lines[0].points.map((p) => p.isl)).toEqual([6, 128]);
  });
});

describe("points aggregated over hosts", () => {
  const merged = hw("g", [
    poot("m", 128, 120, undefined, { hosts: 3, cells: { verified: 3, unverified: 0 }, spread: { decode_tok_s: { min: 100, max: 400 } } }),
    llama("m", 128, 60),
  ]);

  test("a multi-host point is one point of one series, never a split line", () => {
    const lines = seriesLines(selectPoints(merged, resolve({ ...report, hardware: [merged] }, {})), "decode_tok_s");
    expect(lines.map((l) => l.points.length)).toEqual([1, 1]);
  });

});

describe("default model", () => {
  test("a model's size is read from its id; an id without one is the largest", () => {
    expect([modelSize("qwen3-0.6b"), modelSize("qwen3-4b-q4km"), modelSize("qwen4-35b-a3b-q6")]).toEqual([0.6, 4, 35]);
    expect(modelSize("model-without-size")).toBe(Number.POSITIVE_INFINITY);
  });

  test("the smallest model the hardware has is the default, whatever the data order", () => {
    expect(defaultModel(["qwen4-35b-a3b-q6", "qwen3-4b", "qwen3-0.6b", "model-without-size"])).toBe("qwen3-0.6b");
    expect(defaultModel(["model-without-size", "qwen4-35b-a3b-q6", "qwen3-4b-q4km"])).toBe("qwen3-4b-q4km");
    expect(defaultModel(["qwen3-4b-q4km", "qwen3-4b"])).toBe("qwen3-4b");
  });

  test("sizes are compared as numbers, not text", () => {
    expect(defaultModel(["m-10b", "m-9b", "m-2.5b"])).toBe("m-2.5b");
  });

  test("a hardware with no sized model opens on its first model by name", () => {
    expect(defaultModel(["other", "another"])).toBe("another");
    expect(defaultModel([])).toBe("");
  });

  test("an unknown model in the URL resolves to the smallest, and a known one wins", () => {
    const g = hw("g", [poot("big-8b", 128, 1), poot("qwen3-0.6b", 128, 1)]);
    expect(resolve({ ...report, hardware: [g] }, { model: "nope" }).model).toBe("qwen3-0.6b");
    expect(resolve({ ...report, hardware: [g] }, { model: "big-8b" }).model).toBe("big-8b");
  });

  test("the page opens on the smallest model of the committed data", () => {
    const committed = data as unknown as PerformanceData;
    expect(resolve(committed, {}).model).toBe("qwen3-0.6b");
  });

  test("the second column opens on the same model elsewhere, else the smallest other model", () => {
    const c: PerformanceData = { ...report, hardware: [hw("x", [poot("m-8b", 128, 1), poot("m-1b", 128, 1), poot("m-3b", 128, 1)])] };
    expect(defaultSecond(c, { hw: "x", model: "m-1b" }).model).toBe("m-3b");
  });
});

describe("comparison mode", () => {
  const two = (id: string, models: string[]) => hw(id, models.map((m) => poot(m, 128, 10)));
  const cmp: PerformanceData = { ...report, hardware: [two("g1", ["a", "b"]), two("g2", ["a"]), two("g3", ["c"])] };

  test("switched on, column B is the same model on another hardware that has it", () => {
    expect(defaultSecond(cmp, { hw: "g1", model: "a" })).toEqual({ hw: "g2", model: "a" });
  });

  test("with no other hardware having the model, column B is another model of the same hardware", () => {
    expect(defaultSecond(cmp, { hw: "g1", model: "b" })).toEqual({ hw: "g1", model: "a" });
    expect(defaultSecond(cmp, { hw: "g3", model: "c" })).toEqual({ hw: "g3", model: "c" });
  });

  test("the second column resolves on its own and a model stays when its new hardware has it", () => {
    const s = resolve(cmp, { hw: "g1", model: "a", b: { hw: "g2", model: "b" } });
    expect(s).toEqual({ hw: "g1", model: "a", b: { hw: "g2", model: "a" } });
    expect(resolve(cmp, { hw: "g2", model: "a" }).b).toBeUndefined();
  });

  test("the URL carries compare=1 with hw2 and model2, and a shared link restores both columns", () => {
    const s = resolve(cmp, { hw: "g1", model: "b", b: { hw: "g2", model: "a" } });
    const q = new URLSearchParams(toQuery(s));
    expect([q.get("compare"), q.get("hw2"), q.get("model2")]).toEqual(["1", "g2", "a"]);
    expect(resolve(cmp, fromQuery(toQuery(s)))).toEqual(s);
    expect(new URLSearchParams(toQuery(resolve(cmp, { hw: "g1", model: "a" }))).has("compare")).toBe(false);
  });

  test("a compare link with unknown column B values resolves to a valid column B", () => {
    expect(resolve(cmp, fromQuery("hw=g1&model=a&compare=1&hw2=zzz&model2=zzz")).b).toEqual({ hw: "g2", model: "a" });
  });

  test("charts of one metric in two columns share one y range, so equal values are equal heights", () => {
    const small = seriesLines([poot("m", 128, 40)], "decode_tok_s");
    const big = seriesLines([poot("m", 128, 900)], "decode_tok_s");
    expect(yTop([small], 1)).toBe(50);
    expect(yTop([small, big], 1)).toBe(yTop([big, small], 1));
    expect(yTop([small, big], 1)).toBeGreaterThanOrEqual(900);
  });

  test("a metric missing in one column adds nothing to the shared range", () => {
    const withTtft = poot("m", 128, 10, undefined, { metrics: { decode_tok_s: stat(10), ttft_ms: stat(500) } });
    expect(yTop([seriesLines([withTtft], "ttft_ms"), seriesLines([poot("m", 128, 10)], "ttft_ms")], 1)).toBe(yTop([seriesLines([withTtft], "ttft_ms")], 1));
  });
});

describe("series colours", () => {
  const pairs = [...new Set((data as unknown as PerformanceData).hardware.flatMap((h) => h.points.map(pointSeries)))];

  test("every framework and backend pair of the committed data has its own slot", () => {
    expect(pairs.filter((id) => !(id in SERIES_SLOTS))).toEqual([]);
    expect(new Set(Object.values(SERIES_SLOTS)).size).toBe(Object.keys(SERIES_SLOTS).length);
  });

  test("a colour depends on the pair alone", () => {
    expect(seriesColor("poot ptx")).toBe("var(--series-1)");
    expect(seriesColor("poot rocm")).not.toBe(seriesColor("poot ptx"));
    expect(seriesColor("llamacpp cuda")).not.toBe(seriesColor("llamacpp vulkan"));
  });
});

describe("tooltip rows", () => {
  const lines = seriesLines(selectPoints(strix, { hw: strix.id, model: "m1" }), "decode_tok_s");

  test("rows match visual top-to-bottom order on the chart at the hovered x", () => {
    const at128 = rowsAt(lines, 128, TOK_S);
    expect(at128.map((r) => [r.id, r.value])).toEqual([
      ["llamacpp cuda", "150.0 tok/s"],
      ["poot ptx", "100.0 tok/s"],
      ["poot vulkan", "80.0 tok/s"],
    ]);
  });

  test("series declared as [47.5, 33.3, 38.1] render in visual order [47.5, 38.1, 33.3]", () => {
    const pts = [
      point({ framework: "llamacpp", backend: "vulkan", model: "q", isl: 8192, decode: 47.5 }),
      point({ framework: "poot", backend: "rocm", model: "q", isl: 8192, decode: 33.3 }),
      point({ framework: "llamacpp", backend: "rocm", model: "q", isl: 8192, decode: 38.1 }),
    ];
    const declared = seriesLines(pts, "decode_tok_s");
    expect(declared.map((l) => l.id)).toEqual(["llamacpp vulkan", "poot rocm", "llamacpp rocm"]);
    expect(rowsAt(declared, 8192, TOK_S).map((r) => [r.id, r.value])).toEqual([
      ["llamacpp vulkan", "47.5 tok/s"],
      ["llamacpp rocm", "38.1 tok/s"],
      ["poot rocm", "33.3 tok/s"],
    ]);
  });

  test("latency charts also sort descending to match their upward y axis", () => {
    const pts = [
      point({ framework: "poot", backend: "vulkan", model: "q", isl: 128, extra: { metrics: { ttft_ms: stat(12.34) } } }),
      point({ framework: "poot", backend: "rocm", model: "q", isl: 128, extra: { metrics: { ttft_ms: stat(45.6) } } }),
      point({ framework: "llamacpp", backend: "rocm", model: "q", isl: 128, extra: { metrics: { ttft_ms: stat(25.0) } } }),
    ];
    const ms = seriesLines(pts, "ttft_ms");
    expect(rowsAt(ms, 128, MS).map((r) => [r.id, r.value])).toEqual([
      ["poot rocm", "45.6 ms"],
      ["llamacpp rocm", "25.0 ms"],
      ["poot vulkan", "12.3 ms"],
    ]);
  });

  test("missing and non-finite values sit at the bottom in series order, while zero is finite", () => {
    const at8192 = rowsAt(lines, 8192, TOK_S);
    expect(at8192.map((r) => [r.id, r.value])).toEqual([
      ["llamacpp cuda", "100.0 tok/s"],
      ["poot ptx", "50.0 tok/s"],
      ["poot vulkan", NO_DATA],
    ]);

    const edge = seriesLines(
      [
        point({ framework: "poot", backend: "vulkan", model: "e", isl: 128, extra: { metrics: { decode_tok_s: stat(Number.NaN) } } }),
        point({ framework: "llamacpp", backend: "vulkan", model: "e", isl: 128, extra: { metrics: { decode_tok_s: stat(0) } } }),
        point({ framework: "poot", backend: "rocm", model: "e", isl: 128, extra: { metrics: { decode_tok_s: stat(Number.POSITIVE_INFINITY) } } }),
        point({ framework: "llamacpp", backend: "rocm", model: "e", isl: 128, extra: { metrics: { decode_tok_s: stat(15) } } }),
        point({ framework: "poot", backend: "ptx", model: "e", isl: 512, extra: { metrics: { decode_tok_s: stat(99) } } }),
      ],
      "decode_tok_s",
    );
    expect(rowsAt(edge, 128, TOK_S).map((r) => [r.id, r.value])).toEqual([
      ["llamacpp rocm", "15.0 tok/s"],
      ["llamacpp vulkan", "0.0 tok/s"],
      ["poot vulkan", NO_DATA],
      ["poot rocm", NO_DATA],
      ["poot ptx", NO_DATA],
    ]);
  });

  test("exact ties preserve original series order and crossing lines flip order per x", () => {
    const pts = [
      point({ framework: "poot", backend: "vulkan", model: "c", isl: 128, decode: 50 }),
      point({ framework: "llamacpp", backend: "vulkan", model: "c", isl: 128, decode: 80 }),
      point({ framework: "poot", backend: "rocm", model: "c", isl: 128, decode: 50 }),
      point({ framework: "poot", backend: "vulkan", model: "c", isl: 8192, decode: 90 }),
      point({ framework: "llamacpp", backend: "vulkan", model: "c", isl: 8192, decode: 40 }),
      point({ framework: "poot", backend: "rocm", model: "c", isl: 8192, decode: 60 }),
    ];
    const crossed = seriesLines(pts, "decode_tok_s");
    expect(rowsAt(crossed, 128, TOK_S).map((r) => r.id)).toEqual(["llamacpp vulkan", "poot vulkan", "poot rocm"]);
    expect(rowsAt(crossed, 8192, TOK_S).map((r) => r.id)).toEqual(["poot vulkan", "poot rocm", "llamacpp vulkan"]);
  });

  test("every line and serve chart in the committed data lists tooltip rows in descending value order", () => {
    const committed = data as unknown as PerformanceData;
    for (const h of committed.hardware) {
      const models = [...new Set(h.points.filter((p) => p.latest).map((p) => p.model))];
      for (const model of models) {
        const pts = selectPoints(h, { hw: h.id, model });
        for (const m of CHART_METRICS.filter((c) => !c.wholeRun)) {
          const ls = seriesLines(pts, m.key);
          const isls = [...new Set(ls.flatMap((l) => l.points.map((p) => p.isl)))];
          for (const isl of isls) {
            const vals = rowsAt(ls, isl, TOK_S).map((r) => ls.find((l) => l.id === r.id)?.points.find((p) => p.isl === isl)?.stat.median);
            const firstMissing = vals.findIndex((v) => v === undefined || !Number.isFinite(v));
            const finite = firstMissing < 0 ? vals : vals.slice(0, firstMissing);
            const tail = firstMissing < 0 ? [] : vals.slice(firstMissing);
            expect(tail.every((v) => v === undefined || !Number.isFinite(v))).toBe(true);
            for (let i = 1; i < finite.length; i++) {
              expect(finite[i - 1]!).toBeGreaterThanOrEqual(finite[i]!);
            }
          }
        }
        const spts = selectServePoints(h, { hw: h.id, model });
        for (const key of ["output_tok_s", "ttft_ms", "tpot_ms"] as const) {
          const sls = serveLines(spts, key);
          const concs = [...new Set(sls.flatMap((l) => l.points.map((p) => p.concurrency)))];
          for (const c of concs) {
            const vals = serveRowsAt(sls, c, TOK_S).map((r) => sls.find((l) => l.id === r.id)?.points.find((p) => p.concurrency === c)?.stat.median);
            const firstMissing = vals.findIndex((v) => v === undefined || !Number.isFinite(v));
            const finite = firstMissing < 0 ? vals : vals.slice(0, firstMissing);
            const tail = firstMissing < 0 ? [] : vals.slice(firstMissing);
            expect(tail.every((v) => v === undefined || !Number.isFinite(v))).toBe(true);
            for (let i = 1; i < finite.length; i++) {
              expect(finite[i - 1]!).toBeGreaterThanOrEqual(finite[i]!);
            }
          }
        }
      }
    }
  });
});

describe("legend", () => {
  test("one entry per series of the model, in chart order, whatever the metric or input length", () => {
    const points = selectPoints(strix, { hw: strix.id, model: "m1" });
    expect(legendSeries(points).map((s) => s.id)).toEqual(["poot vulkan", "poot ptx", "llamacpp cuda"]);
    expect(legendSeries(points)[2].label).toBe("llamacpp (cuda)");
    expect(legendSeries(points).map((s) => s.id)).toEqual(seriesLines(points, "decode_tok_s").map((l) => l.id));
  });

  test("a model another hardware has does not add its series", () => {
    expect(legendSeries(selectPoints(a100, { hw: a100.id, model: "n1" })).map((s) => s.id)).toEqual(["poot ptx", "llamacpp cuda"]);
    expect(legendSeries([])).toEqual([]);
  });
});

describe("legend groups", () => {
  const gap = (model: string, framework: string, backend: string, reason: string): NotRun => ({ model, framework, backend, series: `${framework} (${backend})`, reason });
  const vk = (model: string, framework: string, backend: string, decode: number) => point({ framework, backend, model, isl: 128, decode });

  test("a pair keeps poot and llama.cpp of one backend together, poot first, and no pair mixes backends", () => {
    const points = [vk("m", "llamacpp", "rocm", 3), vk("m", "poot", "rocm", 2), vk("m", "llamacpp", "vulkan", 6), vk("m", "poot", "vulkan", 5), vk("m", "poot", "wgpu", 1)];
    const groups = legendGroups(points, [], "m");
    expect(groups.map((g) => [g.key, g.entries.map((e) => e.id)])).toEqual([
      ["vulkan", ["poot vulkan", "llamacpp vulkan"]],
      ["rocm", ["poot rocm", "llamacpp rocm"]],
      ["extras", ["poot wgpu"]],
    ]);
  });

  test("a side the grid declares not run is a gap with its reason inside its pair; another model's gap is not shown", () => {
    const points = [vk("m", "llamacpp", "vulkan", 6)];
    const notRun = [gap("m", "poot", "vulkan", "refused: PackedSourceAddressing"), gap("other", "poot", "rocm", "x")];
    const groups = legendGroups(points, notRun, "m");
    expect(groups).toHaveLength(1);
    expect(groups[0].entries).toEqual([
      { id: "poot vulkan", label: "poot (vulkan)", notRun: "refused: PackedSourceAddressing" },
      { id: "llamacpp vulkan", label: "llamacpp (vulkan)" },
    ]);
  });

  test("a pair with nothing measured is not a group", () => {
    expect(legendGroups([], [gap("m", "poot", "vulkan", "r"), gap("m", "llamacpp", "vulkan", "r")], "m")).toEqual([]);
  });
});

// serve-throughput: a cell per concurrency, on its own axis.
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
  const side = { hw: "srv", model: "m1" };

  test("a serve point is never drawn on the input-token axis, and a single stream never on the serve axis", () => {
    expect(selectPoints(served, side).every((p) => p.concurrency === undefined)).toBe(true);
    expect(selectPoints(served, side)).toHaveLength(1);
    const serving = selectServePoints(served, side);
    expect(serving).toHaveLength(5);
    expect(serving.every((p) => p.concurrency !== undefined && p.latest && p.model === "m1")).toBe(true);
  });

  test("each framework and backend is one line over the concurrency, in ascending order", () => {
    const lines = serveLines(selectServePoints(served, side), "output_tok_s");
    expect(lines.map((l) => l.id)).toEqual(["poot ptx", "llamacpp ptx"]);
    expect(lines[0].points.map((p) => [p.concurrency, p.stat.median])).toEqual([[1, 120], [4, 400], [16, 900]]);
    expect(lines[1].points.map((p) => p.concurrency)).toEqual([1, 4]);
  });

  test("serve tooltip rows match visual top-to-bottom order at each concurrency, with missing series at the bottom", () => {
    const lines = serveLines(selectServePoints(served, side), "output_tok_s");
    expect(serveRowsAt(lines, 1, TOK_S).map((r) => [r.id, r.value])).toEqual([
      ["llamacpp ptx", "150.0 tok/s"],
      ["poot ptx", "120.0 tok/s"],
    ]);
    expect(serveRowsAt(lines, 4, TOK_S).map((r) => [r.id, r.value])).toEqual([
      ["poot ptx", "400.0 tok/s"],
      ["llamacpp ptx", "300.0 tok/s"],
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
    expect(serveLines(selectServePoints(served, side), "decode_tok_s")).toEqual([]);
  });

  test("a serve metric does not make a single-stream chart common to every hardware", () => {
    const only = hw("only-serve", [serve("m1", "poot", 1, 100)]);
    const streams = hw("streams", [poot("m1", 128, 100, undefined, { metrics: { decode_tok_s: stat(100), ttft_ms: stat(30) } })]);
    expect(commonMetrics({ ...report, hardware: [only, streams] })).not.toContain("ttft_ms");
    expect(commonMetrics({ ...report, hardware: [streams] })).toContain("ttft_ms");
  });
});
