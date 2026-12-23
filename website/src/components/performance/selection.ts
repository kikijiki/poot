// What the Performance page draws: one selected model across every hardware and backend column,
// resolved against the data (falling back to qwen4 or the smallest model) and kept in the URL query.
// Pure functions of the data, so filtering, column grouping, bar scaling, and delta comparison are tested without a browser.
import {
  CHART_METRICS,
  FOOTPRINT_METRICS,
  MEMORY_METRICS,
  SPEED_METRICS,
  engineShortName,
  frameworkLabel,
  frameworkRank,
  hardwareTag,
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

// The active page selection: one model rendered across all hardware-backend columns.
export type Selection = { model: string };

// What a URL or control asks for: may be missing or unknown.
export type RawSelection = Partial<Selection>;

export const pointSeries = (p: Point) => seriesId(p.framework, p.backend);
const bySeries = (a: string, b: string) => seriesRank(a) - seriesRank(b) || a.localeCompare(b);

export function findHardware(report: PerformanceData, id: string): Hardware | undefined {
  return report.hardware.find((h) => h.id === id);
}

// Strix Halo columns appear first (the development machine), followed by any other hardware in report order.
const PRIMARY_HARDWARE = "amd-radeon-8060s-graphics";

// Default showcase model when opening the Performance page without a query parameter.
const DEFAULT_MODEL_PREFIX = "qwen4";

export function orderedHardware(report: PerformanceData): Hardware[] {
  return [...report.hardware].sort((a, b) => {
    const ap = a.id === PRIMARY_HARDWARE ? 0 : 1;
    const bp = b.id === PRIMARY_HARDWARE ? 0 : 1;
    return ap - bp;
  });
}

// The size of a model in billions of parameters, read from the `<n>b` token of its id ("qwen3-0.6b" is 0.6, "qwen4-35b-a3b-q6" is 35); the data
// carries no parameter count. A model whose id has no such token has an unknown size and counts as the largest.
export function modelSize(model: string): number {
  const size = /(?:^|[-_])(\d+(?:\.\d+)?)b(?=$|[-_])/.exec(model);
  return size ? Number(size[1]) : Number.POSITIVE_INFINITY;
}

// The model the page opens on: qwen4 when available, otherwise the smallest available model (ties by name).
export function defaultModel(models: string[]): string {
  const sorted = [...models].sort((a, b) =>
    modelSize(a) === modelSize(b) ? a.localeCompare(b) : modelSize(a) < modelSize(b) ? -1 : 1,
  );
  const qwen4 = sorted.find((m) => m.startsWith(DEFAULT_MODEL_PREFIX));
  return qwen4 ?? sorted[0] ?? "";
}

// Every model that has at least one latest point on any hardware entry, sorted by name.
export function allModels(report: PerformanceData): string[] {
  const models = new Set<string>();
  for (const h of report.hardware) {
    for (const p of h.points) {
      if (p.latest) models.add(p.model);
    }
  }
  return [...models].sort();
}

// A point of a single stream, on the input-token axis. A serve-throughput point (it has a concurrency) is on its own axis.
export const isSingleStream = (p: Point) => p.concurrency === undefined;

// The points of one model on one hardware on the input-token axis. Charts draw the newest set of each series and input length only.
export function selectPoints(hw: Hardware, model: string): Point[] {
  return hw.points.filter((p) => p.latest && p.model === model && isSingleStream(p));
}

// The serve-throughput points of one model on one hardware: the newest set of each series at each concurrency.
export function selectServePoints(hw: Hardware, model: string): Point[] {
  return hw.points.filter((p) => p.latest && p.model === model && !isSingleStream(p));
}

// Every latest single-stream point for `model` across all hardware entries.
export function allModelPoints(report: PerformanceData, model: string): Point[] {
  return orderedHardware(report).flatMap((h) => selectPoints(h, model));
}

// Per-hardware single-stream points for `model` (used for independent per-hardware bar scaling).
export function modelPointsByHardware(report: PerformanceData, model: string): Map<string, Point[]> {
  const out = new Map<string, Point[]>();
  for (const h of orderedHardware(report)) {
    const pts = selectPoints(h, model);
    if (pts.length > 0) out.set(h.id, pts);
  }
  return out;
}

// Every not-run entry for `model` across all hardware entries, tagged with its concise hardware name.
export type HardwareNotRun = NotRun & { hwId: string; hwTag: string };

export function allModelNotRun(report: PerformanceData, model: string): HardwareNotRun[] {
  const gaps: HardwareNotRun[] = [];
  for (const h of orderedHardware(report)) {
    const tag = hardwareTag(h.id, h.label);
    for (const gap of h.not_run) {
      if (gap.model === model) gaps.push({ ...gap, hwId: h.id, hwTag: tag });
    }
  }
  return gaps;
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

// The metrics the page may chart: those some newest point measured on every hardware entry. A metric one hardware lacks is drawn on
// none, so every backend column holds the same metrics; it appears by itself once that hardware has the data.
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

// The active speed and latency metrics in display order.
export function speedMetricKeys(activeMetrics: PointMetric[]): { key: PointMetric; title: string }[] {
  return SPEED_METRICS.filter((m) => activeMetrics.includes(m.key)).map((m) => ({
    key: m.key,
    title: m.title,
  }));
}

// The active compact Memory & Energy metrics (in display order, excluding GPU weights).
export function footprintMetricKeys(activeMetrics: PointMetric[]): PointMetric[] {
  return FOOTPRINT_METRICS.map((m) => m.key).filter((key) => activeMetrics.includes(key));
}

// A pick the data cannot satisfy falls back to the default model (qwen4 when present, else smallest).
export function resolve(report: PerformanceData, raw: RawSelection): Selection {
  const models = allModels(report);
  const fallback = defaultModel(models);
  return { model: models.find((m) => m === raw.model) ?? fallback };
}

export function toQuery(sel: Selection): string {
  return new URLSearchParams({ model: sel.model }).toString();
}

export function fromQuery(query: string): RawSelection {
  const q = new URLSearchParams(query);
  return { model: q.get("model") ?? undefined };
}

// One side-by-side backend-hardware column inside a metric row container
// (e.g. "ROCm (Strix Halo)", "Vulkan (Strix Halo)", "wgpu (Strix Halo)", "PTX / CUDA (Blackwell)").
export type BackendColumn = {
  key: string;
  hwId: string;
  hwTag: string;
  backendKey: string;
  label: string;
  pootId?: string;
  seriesIds: string[];
  points: Point[];
  notRun: NotRun[];
};

const BACKEND_COLUMN_ORDER = ["rocm", "vulkan", "wgpu", "cuda"];

const BACKEND_COLUMN_LABELS: Readonly<Record<string, string>> = {
  rocm: "ROCm",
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

// Groups one hardware's measured series for `model` into ordered backend columns labeled with the hardware tag.
export function hardwareBackendColumns(hw: Hardware, points: Point[], model: string): BackendColumn[] {
  const tag = hardwareTag(hw.id, hw.label);
  const present = new Set(points.map(pointSeries));
  const modelGaps = hw.not_run.filter((n) => n.model === model);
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

  return keys.map((backendKey) => {
    const seriesIds = [...(byCol.get(backendKey) ?? [])].sort(
      (a, b) => frameworkRank(seriesFramework(a)) - frameworkRank(seriesFramework(b)) || a.localeCompare(b),
    );
    const pootId = seriesIds.find((id) => seriesFramework(id) === "poot");
    const baseLabel = BACKEND_COLUMN_LABELS[backendKey] ?? backendKey.toUpperCase();
    return {
      key: `${hw.id}:${backendKey}`,
      hwId: hw.id,
      hwTag: tag,
      backendKey,
      label: `${baseLabel} (${tag})`,
      pootId,
      seriesIds,
      points: points.filter((p) => seriesIds.includes(pointSeries(p))),
      notRun: gapsByCol.get(backendKey) ?? [],
    };
  });
}

// All backend-hardware columns for `model` across every hardware entry in display order:
// ROCm (Strix Halo), Vulkan (Strix Halo), wgpu (Strix Halo), PTX / CUDA (Blackwell).
export function allBackendColumns(report: PerformanceData, model: string): BackendColumn[] {
  return orderedHardware(report).flatMap((h) => hardwareBackendColumns(h, selectPoints(h, model), model));
}

// All serve-throughput backend-hardware columns for `model` across every hardware entry.
export function allServeBackendColumns(report: PerformanceData, model: string): BackendColumn[] {
  return orderedHardware(report).flatMap((h) => hardwareBackendColumns(h, selectServePoints(h, model), model));
}

// The frameworks present across the model's measured points, in display order, for the color key bar.
export function activeFrameworks(points: Point[]): { id: string; label: string }[] {
  const seen = new Set(points.map((p) => p.framework));
  return [...seen]
    .sort((a, b) => frameworkRank(a) - frameworkRank(b) || a.localeCompare(b))
    .map((id) => ({ id, label: frameworkLabel(id) }));
}

export type PairDelta = { text: string; refLabel: string; outcome: "ahead" | "behind" | "tie" };

// Compares poot against the best non-poot competitor in the same backend cell and context length,
// naming that competitor explicitly (e.g. "llama.cpp", "transformers") so multi-framework cells never mislead.
export function formatPairDelta(
  pootVal: number | undefined,
  refVal: number | undefined,
  higherIsBetter: boolean,
  refLabel = "llama.cpp",
): PairDelta | null {
  if (
    pootVal === undefined ||
    refVal === undefined ||
    !Number.isFinite(pootVal) ||
    !Number.isFinite(refVal) ||
    pootVal <= 0 ||
    refVal <= 0
  ) {
    return null;
  }
  if (higherIsBetter) {
    const ratio = pootVal / refVal;
    const pct = (ratio - 1) * 100;
    if (Math.abs(pct) <= 2) return { text: `parity vs ${refLabel}`, refLabel, outcome: "tie" };
    if (ratio > 1) return { text: `${ratio.toFixed(2)}x vs ${refLabel}`, refLabel, outcome: "ahead" };
    return { text: `${ratio.toFixed(2)}x vs ${refLabel}`, refLabel, outcome: "behind" };
  }
  const pct = ((pootVal - refVal) / refVal) * 100;
  if (Math.abs(pct) <= 2) return { text: `parity vs ${refLabel}`, refLabel, outcome: "tie" };
  if (pootVal < refVal) {
    const ratioLower = refVal / pootVal;
    return {
      text: ratioLower >= 1.8 ? `${ratioLower.toFixed(1)}x lower vs ${refLabel}` : `${pct.toFixed(1)}% vs ${refLabel}`,
      refLabel,
      outcome: "ahead",
    };
  }
  const ratioHigher = pootVal / refVal;
  return {
    text: ratioHigher >= 1.8 ? `${ratioHigher.toFixed(1)}x higher vs ${refLabel}` : `+${pct.toFixed(1)}% vs ${refLabel}`,
    refLabel,
    outcome: "behind",
  };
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

// Independent-scale horizontal bar groups per context length for one backend-hardware column.
// Each context length scales to the max across `scalePoints` (the same hardware's backends),
// and compares poot against the strongest non-poot competitor in that cell.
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
    let bestCompetitor: { label: string; value: number } | undefined;

    for (const id of column.seriesIds) {
      const p = points.find((pt) => pointSeries(pt) === id && pt.isl === isl && metricStat(pt, metric));
      if (!p) continue;
      const st = metricStat(p, metric)!;
      const shortLabel = engineShortName(id);
      if (id === column.pootId) {
        pootVal = st.median;
      } else if (
        bestCompetitor === undefined ||
        (info.higherIsBetter ? st.median > bestCompetitor.value : st.median < bestCompetitor.value)
      ) {
        bestCompetitor = { label: shortLabel, value: st.median };
      }
      entries.push({
        id,
        shortLabel,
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
      delta: bestCompetitor ? formatPairDelta(pootVal, bestCompetitor.value, info.higherIsBetter, bestCompetitor.label) : null,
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

// One bar per framework and backend for a whole-run metric: the value of the point on its longest input length that carries it
// (the harness puts a run's peaks and energy there).
export function runBars(points: Point[], metric: PointMetric, allowedIds?: string[]): Bar[] {
  const bars = new Map<string, Bar>();
  for (const p of [...points].sort((a, b) => a.isl - b.isl)) {
    const stat = metricStat(p, metric);
    if (!stat) continue;
    const id = pointSeries(p);
    if (allowedIds && !allowedIds.includes(id)) continue;
    bars.set(id, {
      id,
      label: p.series,
      value: stat.median,
      verified: p.verified,
      note: memoryNote(p, metric),
      rssBreakdown: hostRssBreakdown(p, metric),
      point: p,
    });
  }
  return [...bars.values()].sort((a, b) => bySeries(a.id, b.id));
}

export type Bar = {
  id: string;
  label: string;
  value: number;
  verified: boolean;
  note: string | null;
  rssBreakdown?: string | null;
  point: Point;
};

// Host RSS breakdown into private anonymous allocations vs reclaimable file-backed page-cache mappings.
export function hostRssBreakdown(p: Point, metric: PointMetric): string | null {
  if (metric !== "peak_rss_bytes") return null;
  const anon = p.metrics.rss_anon_bytes;
  const file = p.metrics.rss_file_bytes;
  if (!anon && !file) return null;
  const unit = metricInfo("peak_rss_bytes").unit;
  const parts: string[] = [];
  if (anon) parts.push(`private (anon) ${num(anon.median, unit)} ${unit.suffix}`);
  if (file) parts.push(`reclaimable (file) ${num(file.median, unit)} ${unit.suffix}`);
  return parts.join(", ");
}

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
