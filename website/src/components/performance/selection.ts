// What the Performance page draws: a selection of hardware, one model, and the global Bars | Lines chart view, resolved
// against the data (a pick the data cannot satisfy falls back), offered only the options that exist, and kept in the URL
// query. Pure functions of the data, so filtering, column grouping, bar scaling, and tooltip ordering are tested without a browser.
import {
  BACKEND_PAIRS,
  CHART_METRICS,
  FOOTPRINT_METRICS,
  MEMORY_METRICS,
  SPEED_METRICS,
  engineShortName,
  frameworkLabel,
  frameworkRank,
  metricInfo,
  num,
  seriesBackend,
  seriesFramework,
  seriesId,
  seriesPair,
  seriesRank,
  type Unit,
} from "./format";
import type { Hardware, NotRun, PerformanceData, Point, PointMetric, Stat } from "./types";

export type ChartView = "bars" | "lines";
export const DEFAULT_CHART_VIEW: ChartView = "bars";

// One column of the page: a hardware and a model.
export type Side = { hw: string; model: string };

// Column A, the active chart view (Bars | Lines), and column B when comparison mode is on.
export type Selection = Side & { view: ChartView; b?: Side };

// What a URL or a control asks for: any part may be missing or unknown.
export type RawSelection = Partial<Side> & { view?: string; b?: Partial<Side> };

export const pointSeries = (p: Point) => seriesId(p.framework, p.backend);
const bySeries = (a: string, b: string) => seriesRank(a) - seriesRank(b) || a.localeCompare(b);

export function resolveChartView(raw?: string): ChartView {
  return raw === "lines" ? "lines" : DEFAULT_CHART_VIEW;
}

export function findHardware(report: PerformanceData, id: string): Hardware | undefined {
  return report.hardware.find((h) => h.id === id);
}

// The page opens on the AMD Radeon 8060S (Strix Halo), the box poot is developed on; any other first entry if it is absent.
const DEFAULT_HARDWARE = "amd-radeon-8060s-graphics";

// The size of a model in billions of parameters, read from the `<n>b` token of its id ("qwen3-0.6b" is 0.6, "qwen4-35b-a3b-q6" is 35); the data
// carries no parameter count. A model whose id has no such token has an unknown size and counts as the largest.
export function modelSize(model: string): number {
  const size = /(?:^|[-_])(\d+(?:\.\d+)?)b(?=$|[-_])/.exec(model);
  return size ? Number(size[1]) : Number.POSITIVE_INFINITY;
}

// The model the page opens on: the smallest the hardware has (ties and unknown sizes by name), so the first view loads and compares the
// cheapest rows.
export function defaultModel(models: string[]): string {
  return [...models].sort((a, b) => (modelSize(a) === modelSize(b) ? a.localeCompare(b) : modelSize(a) < modelSize(b) ? -1 : 1))[0] ?? "";
}

export function defaultHardware(report: PerformanceData): Hardware {
  return findHardware(report, DEFAULT_HARDWARE) ?? report.hardware[0];
}

// A point of a single stream, on the input-token axis. A serve-throughput point (it has a concurrency) is on its own axis.
export const isSingleStream = (p: Point) => p.concurrency === undefined;

// The points of the selected model on the input-token axis. Charts draw the newest set of each series and input length only.
export function selectPoints(hw: Hardware, sel: Side): Point[] {
  return hw.points.filter((p) => p.latest && p.model === sel.model && isSingleStream(p));
}

// The serve-throughput points of the selected model: the newest set of each series at each concurrency.
export function selectServePoints(hw: Hardware, sel: Side): Point[] {
  return hw.points.filter((p) => p.latest && p.model === sel.model && !isSingleStream(p));
}

// The measured or derived stat for one metric on one point.
// End-to-end (128 tokens) uses the recorded e2e_ms when present, otherwise derives ttft_ms + 128 * tpot_ms
// (curve rows carry ttft_ms and tpot_ms only for 128-token decode runs).
export function metricStat(p: Point, metric: PointMetric): Stat | undefined {
  const direct = p.metrics[metric];
  if (direct) return direct;
  if (metric === "e2e_ms") {
    const ttft = p.metrics.ttft_ms;
    const tpot = p.metrics.tpot_ms;
    if (ttft && tpot) {
      return {
        median: ttft.median + 128 * tpot.median,
        min: ttft.min + 128 * tpot.min,
        max: ttft.max + 128 * tpot.max,
        n: Math.min(ttft.n, tpot.n),
      };
    }
  }
  return undefined;
}

export type Options = {
  hardware: { id: string; label: string }[];
  models: string[];
};

export function options(report: PerformanceData, sel: Pick<Side, "hw">): Options {
  const hw = findHardware(report, sel.hw) as Hardware;
  return {
    hardware: report.hardware.map((h) => ({ id: h.id, label: h.label })),
    models: [...new Set(hw.points.filter((p) => p.latest).map((p) => p.model))].sort(),
  };
}

// The metrics the page may chart: those some newest point measured on every hardware entry. A metric one hardware lacks is drawn on
// none, so the columns of a comparison always hold the same charts; it appears by itself once that hardware has the data.
export function commonMetrics(report: PerformanceData): PointMetric[] {
  return CHART_METRICS.map((m) => m.key).filter((key) =>
    report.hardware.every((h) => h.points.some((p) => p.latest && isSingleStream(p) && metricStat(p, key))),
  );
}

// The charts of the selected model, in the page's order: every common metric some point of it measured (no empty card).
export function chartMetrics(report: PerformanceData, points: Point[]): PointMetric[] {
  const common = commonMetrics(report);
  return CHART_METRICS.map((m) => m.key).filter((key) => common.includes(key) && points.some((p) => metricStat(p, key)));
}

// Maps every active speed metric to the global Bars | Lines view so all 4 speed metrics switch together.
export function speedMetricViews(activeMetrics: PointMetric[], view: ChartView): { key: PointMetric; title: string; view: ChartView }[] {
  return SPEED_METRICS.filter((m) => activeMetrics.includes(m.key)).map((m) => ({
    key: m.key,
    title: m.title,
    view,
  }));
}

// The active compact Memory & Energy metrics (in display order, excluding GPU weights).
export function footprintMetricKeys(activeMetrics: PointMetric[]): PointMetric[] {
  return FOOTPRINT_METRICS.map((m) => m.key).filter((key) => activeMetrics.includes(key));
}

function resolveSide(report: PerformanceData, raw: Partial<Side>, fallbackHw: Hardware): Side {
  const hw = findHardware(report, raw.hw ?? "") ?? fallbackHw;
  const models = options(report, { hw: hw.id }).models;
  return { hw: hw.id, model: models.find((m) => m === raw.model) ?? defaultModel(models) };
}

// The second column when comparison is switched on: the same model on another hardware if one has it, else the smallest other model of
// the same hardware.
export function defaultSecond(report: PerformanceData, a: Side): Side {
  const other = report.hardware.find((h) => h.id !== a.hw && options(report, { hw: h.id }).models.includes(a.model));
  if (other) return { hw: other.id, model: a.model };
  const another = defaultModel(options(report, { hw: a.hw }).models.filter((m) => m !== a.model));
  return { hw: a.hw, model: another || a.model };
}

// A pick the data cannot satisfy is dropped: an unknown hardware is replaced by the default, an unknown model by the
// smallest model of the hardware. A model stays when the new hardware has it.
export function resolve(report: PerformanceData, raw: RawSelection): Selection {
  const a = resolveSide(report, raw, defaultHardware(report));
  const view = resolveChartView(raw.view);
  if (!raw.b) return { ...a, view };
  return { ...a, view, b: resolveSide(report, raw.b, findHardware(report, defaultSecond(report, a).hw) as Hardware) };
}

export function toQuery(sel: Selection): string {
  const q = new URLSearchParams({ hw: sel.hw, model: sel.model });
  if (sel.view !== DEFAULT_CHART_VIEW) q.set("view", sel.view);
  if (sel.b) {
    q.set("compare", "1");
    q.set("hw2", sel.b.hw);
    q.set("model2", sel.b.model);
  }
  return q.toString();
}

export function fromQuery(query: string): RawSelection {
  const q = new URLSearchParams(query);
  return {
    hw: q.get("hw") ?? undefined,
    model: q.get("model") ?? undefined,
    view: q.get("view") ?? undefined,
    ...(q.get("compare") === "1" ? { b: { hw: q.get("hw2") ?? undefined, model: q.get("model2") ?? undefined } } : {}),
  };
}

// One side-by-side backend column inside a metric row container (e.g. ROCm / HIP, Vulkan, wgpu, or PTX / CUDA).
export type BackendColumn = {
  key: string;
  label: string;
  note: string;
  pootId?: string;
  llamaId?: string;
  seriesIds: string[];
  notRun: NotRun[];
};

const BACKEND_COLUMN_ORDER = ["rocm", "vulkan", "wgpu", "cuda"];

const BACKEND_COLUMN_LABELS: Readonly<Record<string, string>> = {
  rocm: "ROCm / HIP",
  vulkan: "Vulkan",
  wgpu: "wgpu",
  cuda: "PTX / CUDA",
};

function columnKeyOfSeries(id: string): string {
  const pair = seriesPair(id);
  if (pair) return pair.key;
  const backend = seriesBackend(id);
  if (backend === "ptx" || backend === "cuda") return "cuda";
  return backend || "other";
}

// Groups the model's measured series (and any not-run cells for the model) into ordered side-by-side backend columns.
// On Strix Halo: ROCm / HIP | Vulkan | wgpu. On RTX PRO 6000: PTX / CUDA.
export function backendColumns(points: Point[], notRun: NotRun[], model: string): BackendColumn[] {
  const present = new Set(points.map(pointSeries));
  const modelGaps = notRun.filter((n) => n.model === model);
  const byCol = new Map<string, Set<string>>();
  const gapsByCol = new Map<string, NotRun[]>();

  for (const id of present) {
    const key = columnKeyOfSeries(id);
    const set = byCol.get(key) ?? new Set<string>();
    set.add(id);
    byCol.set(key, set);
  }
  for (const gap of modelGaps) {
    const id = seriesId(gap.framework, gap.backend);
    const key = columnKeyOfSeries(id);
    const list = gapsByCol.get(key) ?? [];
    list.push(gap);
    gapsByCol.set(key, list);
  }

  const keys = [...byCol.keys()].sort((a, b) => {
    const ia = BACKEND_COLUMN_ORDER.indexOf(a);
    const ib = BACKEND_COLUMN_ORDER.indexOf(b);
    if (ia >= 0 && ib >= 0) return ia - ib;
    if (ia >= 0) return -1;
    if (ib >= 0) return 1;
    return a.localeCompare(b);
  });

  return keys.map((key) => {
    const seriesIds = [...(byCol.get(key) ?? [])].sort(
      (a, b) => frameworkRank(seriesFramework(a)) - frameworkRank(seriesFramework(b)) || a.localeCompare(b),
    );
    const pootId = seriesIds.find((id) => seriesFramework(id) === "poot");
    const llamaId = seriesIds.find((id) => seriesFramework(id) === "llamacpp");
    const extras = seriesIds.filter((id) => id !== pootId && id !== llamaId).map(engineShortName);
    let note: string;
    if (pootId && llamaId && extras.length > 0) {
      note = `poot vs llama.cpp, ${extras.join(", ")}`;
    } else if (pootId && llamaId) {
      note = "poot vs llama.cpp";
    } else if (pootId) {
      note = "poot only (no llama.cpp twin)";
    } else {
      note = seriesIds.map(engineShortName).join(", ");
    }
    return {
      key,
      label: BACKEND_COLUMN_LABELS[key] ?? key.toUpperCase(),
      note,
      pootId,
      llamaId,
      seriesIds,
      notRun: gapsByCol.get(key) ?? [],
    };
  });
}

// The frameworks present across the model's measured points, in display order, for the color key bar.
export function activeFrameworks(points: Point[]): { id: string; label: string }[] {
  const seen = new Set(points.map((p) => p.framework));
  return [...seen]
    .sort((a, b) => frameworkRank(a) - frameworkRank(b) || a.localeCompare(b))
    .map((id) => ({ id, label: frameworkLabel(id) }));
}

export type PairDelta = { text: string; winner: "poot" | "llama" | "tie" };

// Compares poot against llama.cpp on the same backend and context length.
export function formatPairDelta(pootVal: number | undefined, llamaVal: number | undefined, higherIsBetter: boolean): PairDelta | null {
  if (
    pootVal === undefined ||
    llamaVal === undefined ||
    !Number.isFinite(pootVal) ||
    !Number.isFinite(llamaVal) ||
    pootVal <= 0 ||
    llamaVal <= 0
  ) {
    return null;
  }
  if (higherIsBetter) {
    const ratio = pootVal / llamaVal;
    const pct = (ratio - 1) * 100;
    if (Math.abs(pct) <= 2) return { text: `parity (${ratio.toFixed(2)}x)`, winner: "tie" };
    if (ratio > 1) return { text: `poot ${ratio.toFixed(2)}x`, winner: "poot" };
    return { text: `poot ${ratio.toFixed(2)}x`, winner: "llama" };
  }
  const pct = ((pootVal - llamaVal) / llamaVal) * 100;
  if (Math.abs(pct) <= 2) return { text: "parity", winner: "tie" };
  if (pootVal < llamaVal) {
    const ratioLower = llamaVal / pootVal;
    return { text: ratioLower >= 1.8 ? `poot ${ratioLower.toFixed(1)}x lower` : `poot ${pct.toFixed(1)}%`, winner: "poot" };
  }
  const ratioHigher = pootVal / llamaVal;
  return { text: ratioHigher >= 1.8 ? `poot ${ratioHigher.toFixed(1)}x higher` : `poot +${pct.toFixed(1)}%`, winner: "llama" };
}

export type ContextBarEntry = {
  id: string;
  shortLabel: string;
  label: string;
  value: number;
  stat: Stat;
  verified: boolean;
  hosts: number;
  pct: number;
  point: Point;
};

export type ContextBarGroup = {
  isl: number;
  maxValue: number;
  delta: PairDelta | null;
  entries: ContextBarEntry[];
};

// Independent-scale horizontal bar groups per context length for one backend column.
// Each context length scales to the max across all points in `scalePoints` (all backend columns, plus the
// partner column in compare mode), so short and long prompts each fill the bar width independently.
export function contextBarGroups(
  points: Point[],
  metric: PointMetric,
  column: BackendColumn,
  scalePoints: Point[] = points,
): ContextBarGroup[] {
  const info = metricInfo(metric);
  const isls = [...new Set(points.filter((p) => column.seriesIds.includes(pointSeries(p)) && metricStat(p, metric)).map((p) => p.isl))].sort(
    (a, b) => a - b,
  );
  return isls.map((isl) => {
    let maxValue = 0;
    for (const p of scalePoints) {
      if (p.isl !== isl) continue;
      const st = metricStat(p, metric);
      if (st && st.median > maxValue) maxValue = st.median;
    }
    const ceiling = maxValue > 0 ? maxValue : 1;
    const entries: ContextBarEntry[] = [];
    let pootVal: number | undefined;
    let llamaVal: number | undefined;
    for (const id of column.seriesIds) {
      const p = points.find((pt) => pointSeries(pt) === id && pt.isl === isl && metricStat(pt, metric));
      if (!p) continue;
      const st = metricStat(p, metric)!;
      if (id === column.pootId) pootVal = st.median;
      if (id === column.llamaId) llamaVal = st.median;
      entries.push({
        id,
        shortLabel: engineShortName(id),
        label: p.series,
        value: st.median,
        stat: st,
        verified: p.verified,
        hosts: p.hosts,
        pct: Math.max(2, (st.median / ceiling) * 100),
        point: p,
      });
    }
    return {
      isl,
      maxValue: ceiling,
      delta: formatPairDelta(pootVal, llamaVal, info.higherIsBetter),
      entries,
    };
  });
}

// One line per framework and backend over the concurrency, for one serve metric. A line is verified when all its points are.
export type ServeLine = { id: string; label: string; verified: boolean; points: { concurrency: number; stat: Stat; point: Point }[] };

export function serveLines(points: Point[], metric: PointMetric, allowedIds?: string[]): ServeLine[] {
  const lines = new Map<string, ServeLine>();
  for (const p of [...points].sort((a, b) => (a.concurrency ?? 0) - (b.concurrency ?? 0))) {
    const stat = p.metrics[metric];
    if (!stat || p.concurrency === undefined) continue;
    const id = pointSeries(p);
    if (allowedIds && !allowedIds.includes(id)) continue;
    const line = lines.get(id) ?? { id, label: p.series, verified: true, points: [] };
    line.points.push({ concurrency: p.concurrency, stat, point: p });
    line.verified &&= p.verified;
    lines.set(id, line);
  }
  return [...lines.values()].sort((a, b) => bySeries(a.id, b.id));
}

// The top of a serve chart's y axis in the unit's scale, fitting every line.
export function serveTop(lines: ServeLine[], scale: number): number {
  const vals = lines.flatMap((l) => l.points.map((p) => p.stat.max));
  return niceMax((vals.length ? Math.max(...vals) : 1) * scale);
}

// Every series of a serve chart at one concurrency, ordered top-to-bottom to match the chart (highest value first, ties in
// series order, missing or non-finite values at the bottom as "no data").
export function serveRowsAt(lines: ServeLine[], concurrency: number, unit: Unit): TipRow[] {
  return sortTipRows(
    lines.map((l) => ({ id: l.id, label: l.label, raw: l.points.find((q) => q.concurrency === concurrency)?.stat.median })),
    unit,
  );
}

export type Line = { id: string; label: string; verified: boolean; points: { isl: number; stat: Stat; point: Point }[] };

// One line per framework and backend over the input tokens, for one point metric. A line is verified when all its points are.
export function seriesLines(points: Point[], metric: PointMetric, allowedIds?: string[]): Line[] {
  const lines = new Map<string, Line>();
  for (const p of [...points].sort((a, b) => a.isl - b.isl)) {
    const stat = metricStat(p, metric);
    if (!stat) continue;
    const id = pointSeries(p);
    if (allowedIds && !allowedIds.includes(id)) continue;
    const line = lines.get(id) ?? { id, label: p.series, verified: true, points: [] };
    line.points.push({ isl: p.isl, stat, point: p });
    line.verified &&= p.verified;
    lines.set(id, line);
  }
  return [...lines.values()].sort((a, b) => bySeries(a.id, b.id));
}

// One bar per framework and backend for a whole-run metric: the value of the point on its longest input length that carries it
// (the harness puts a run's peaks and energy there).
export function runBars(points: Point[], metric: PointMetric, allowedIds?: string[]): Bar[] {
  const bars = new Map<string, Bar>();
  for (const p of [...points].sort((a, b) => a.isl - b.isl)) {
    const stat = metricStat(p, metric);
    if (!stat) continue;
    const id = pointSeries(p);
    if (allowedIds && !allowedIds.includes(id)) continue;
    bars.set(id, { id, label: p.series, value: stat.median, verified: p.verified, note: memoryNote(p, metric), point: p });
  }
  return [...bars.values()].sort((a, b) => bySeries(a.id, b.id));
}

// The series of the selected model, one entry per framework and backend in the order the charts draw them: the page's one legend.
export function legendSeries(points: Point[]): { id: string; label: string }[] {
  const series = new Map(points.map((p) => [pointSeries(p), p.series]));
  return [...series].sort(([a], [b]) => bySeries(a, b)).map(([id, label]) => ({ id, label }));
}

// One row of the legend: a measured series, or a series the grid declares not run, with its reason.
export type LegendEntry = { id: string; label: string; notRun?: string };

// A legend group: a same-backend pair (poot and llama.cpp on one API) or the extras that have no twin.
export type LegendGroup = { key: string; title: string; entries: LegendEntry[] };

// The legend as groups: each backend pair that has a measured series or a not-run cell for the model, with a missing side shown as
// its not-run reason, then the extras (series in no pair). `notRun` is the hardware's list; only the model's cells count.
export function legendGroups(points: Point[], notRun: NotRun[], model: string): LegendGroup[] {
  const measured = new Map(legendSeries(points).map((s) => [s.id, s.label]));
  const gaps = new Map(notRun.filter((n) => n.model === model).map((n) => [seriesId(n.framework, n.backend), n]));
  const entry = (id: string): LegendEntry | undefined => {
    const label = measured.get(id);
    if (label) return { id, label };
    const gap = gaps.get(id);
    return gap && { id, label: gap.series, notRun: gap.reason };
  };
  const groups: LegendGroup[] = [];
  for (const pair of BACKEND_PAIRS) {
    const entries = [entry(pair.poot), entry(pair.llamacpp)].filter((e): e is LegendEntry => !!e);
    if (entries.some((e) => !e.notRun)) groups.push({ key: pair.key, title: `${pair.label}: poot and llama.cpp`, entries });
  }
  const extras = [...new Set([...measured.keys(), ...gaps.keys()])].filter((id) => !seriesPair(id)).sort(bySeries).map((id) => entry(id) as LegendEntry);
  if (extras.length) groups.push({ key: "extras", title: "No llama.cpp twin", entries: extras });
  return groups;
}

export type Bar = { id: string; label: string; value: number; verified: boolean; note: string | null; point: Point };

// What a memory bar measures beyond its title: a run with no usable load boundary says its peak includes the load. Null otherwise
// and for a metric that is not memory.
export function memoryNote(p: Point, metric: PointMetric): string | null {
  return MEMORY_METRICS.includes(metric) && p.memory_scope === "includes_load" ? "includes load" : null;
}

function niceMax(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const exp = 10 ** Math.floor(Math.log10(value));
  for (const step of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (step * exp >= value) return step * exp;
  return 10 * exp;
}

// The top of the y axis (in the unit's scale) that fits every line of every set. Charts of one metric in two columns or across
// backend columns pass every set so the same value is the same height in all of them.
export function yTop(lineSets: Line[][], scale: number): number {
  const vals = lineSets.flatMap((lines) => lines.flatMap((l) => l.points.map((p) => p.stat.max)));
  return niceMax((vals.length ? Math.max(...vals) : 1) * scale);
}

// One row of a chart tooltip: a series and its value, formatted with the chart's unit. A series with no point at the input length
// reads "no data".
export type TipRow = { id: string; label: string; value: string };

export const NO_DATA = "no data";

// Order tooltip rows top-to-bottom to match the chart's upward y axis: highest finite value first, preserving original
// series order on exact ties and placing missing or non-finite values at the bottom.
function sortTipRows(entries: { id: string; label: string; raw?: number }[], unit: Unit): TipRow[] {
  return entries
    .map((entry, index) => ({ entry, index, finite: entry.raw !== undefined && Number.isFinite(entry.raw) }))
    .sort((a, b) => {
      if (a.finite !== b.finite) return a.finite ? -1 : 1;
      if (a.finite && b.finite && a.entry.raw !== b.entry.raw) return b.entry.raw! - a.entry.raw!;
      return a.index - b.index;
    })
    .map(({ entry, finite }) => ({
      id: entry.id,
      label: entry.label,
      value: finite ? `${num(entry.raw!, unit)} ${unit.suffix}` : NO_DATA,
    }));
}

// Every series of the chart at one input length, ordered top-to-bottom to match the chart (highest value first, ties in
// series order, missing or non-finite values at the bottom as "no data").
export function rowsAt(lines: Line[], isl: number, unit: Unit): TipRow[] {
  return sortTipRows(
    lines.map((l) => ({ id: l.id, label: l.label, raw: l.points.find((q) => q.isl === isl)?.stat.median })),
    unit,
  );
}
