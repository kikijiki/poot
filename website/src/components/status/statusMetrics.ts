// Pure benchmark parity and standalone backend aggregation for the Status page.
// Implements the same single-stream, verified, same-backend pairing rule used across the site.
import { BACKEND_PAIRS, GIB, MS, TOK_S, num, seriesId } from "../performance/format";
import type { Hardware, PerformanceData, Point, PointMetric } from "../performance/types";

export type PairedCell = {
  hardwareId: string;
  hardwareLabel: string;
  pairKey: string;
  model: string;
  isl: number;
  decodeRatio: number;
  ttftRatio: number;
  vramRatio: number | null;
  rssRatio: number | null;
  memoryScope: string;
};

export type RatioStats = {
  min: number;
  median: number;
  max: number;
  count: number;
  aheadCount: number;
  behindCount: number;
};

export type ValueRange = {
  min: number;
  median: number;
  max: number;
  count: number;
};

export type ParityGroup = {
  pairs: number;
  decode: RatioStats;
  ttft: RatioStats;
  vram: RatioStats | null;
  rss: RatioStats | null;
};

export type BackendParitySummary = ParityGroup & {
  key: string;
  label: string;
  hardwareLabel: string;
};

export type WgpuReferenceSummary = {
  hardwareLabel: string;
  cells: number;
  models: number;
  decodeTokS: ValueRange | null;
  ttftMs: ValueRange | null;
  vramGib: ValueRange | null;
  rssGib: ValueRange | null;
};

export type StatusPerformanceSummary = {
  machines: number;
  models: number;
  pairs: number;
  overall: ParityGroup | null;
  backends: BackendParitySummary[];
  wgpu: WgpuReferenceSummary | null;
};

export type GaugeTone = "ahead" | "behind" | "mixed";

export type GaugeBarLayout = {
  parityPct: number;
  leftPct: number;
  widthPct: number;
  medianPct: number;
  tone: GaugeTone;
  splitWithinPct: number | null;
};

const PAIR_DISPLAY_LABELS: Readonly<Record<string, string>> = {
  vulkan: "Vulkan",
  rocm: "ROCm",
  cuda: "PTX / CUDA",
};

const PAIR_LOOKUP = new Map<string, { key: string; framework: "poot" | "llamacpp" }>(
  BACKEND_PAIRS.flatMap((pair) => [
    [pair.poot, { key: pair.key, framework: "poot" as const }],
    [pair.llamacpp, { key: pair.key, framework: "llamacpp" as const }],
  ]),
);

export function shortHardwareLabel(label: string): string {
  return label
    .replace(/^NVIDIA\s+/, "")
    .replace("AMD Radeon 8060S Graphics", "AMD Radeon 8060S (Strix Halo)");
}

export function median(values: readonly number[]): number {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function sideMedian(points: readonly Point[], metric: PointMetric): number | null {
  const values = points
    .map((p) => p.metrics[metric]?.median)
    .filter((v): v is number => v !== undefined && Number.isFinite(v));
  return values.length > 0 ? median(values) : null;
}

function summarizeRatios(values: readonly number[]): RatioStats | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return {
    min: sorted[0],
    median: median(sorted),
    max: sorted[sorted.length - 1],
    count: sorted.length,
    aheadCount: sorted.filter((v) => v < 1).length,
    behindCount: sorted.filter((v) => v > 1).length,
  };
}

function summarizeValues(values: readonly number[]): ValueRange | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return {
    min: sorted[0],
    median: median(sorted),
    max: sorted[sorted.length - 1],
    count: sorted.length,
  };
}

export function extractPairedCells(report: PerformanceData): PairedCell[] {
  const buckets = new Map<
    string,
    {
      hardwareId: string;
      hardwareLabel: string;
      pairKey: string;
      model: string;
      isl: number;
      poot: Point[];
      llamacpp: Point[];
    }
  >();

  for (const hw of report.hardware) {
    for (const p of hw.points) {
      if (!p.latest || !p.verified || p.concurrency !== undefined) continue;
      const matched = PAIR_LOOKUP.get(seriesId(p.framework, p.backend));
      if (!matched) continue;
      const bucketKey = `${hw.id}\0${matched.key}\0${p.model}\0${p.isl}`;
      let bucket = buckets.get(bucketKey);
      if (!bucket) {
        bucket = {
          hardwareId: hw.id,
          hardwareLabel: shortHardwareLabel(hw.label),
          pairKey: matched.key,
          model: p.model,
          isl: p.isl,
          poot: [],
          llamacpp: [],
        };
        buckets.set(bucketKey, bucket);
      }
      bucket[matched.framework].push(p);
    }
  }

  const cells: PairedCell[] = [];
  for (const key of [...buckets.keys()].sort()) {
    const bucket = buckets.get(key)!;
    if (bucket.poot.length === 0 || bucket.llamacpp.length === 0) continue;

    const pootDecode = sideMedian(bucket.poot, "decode_tok_s");
    const llamaDecode = sideMedian(bucket.llamacpp, "decode_tok_s");
    const pootTtft = sideMedian(bucket.poot, "ttft_ms");
    const llamaTtft = sideMedian(bucket.llamacpp, "ttft_ms");
    if (!pootDecode || !llamaDecode || !pootTtft || !llamaTtft) continue;

    const pootVram = sideMedian(bucket.poot, "peak_vram_bytes");
    const llamaVram = sideMedian(bucket.llamacpp, "peak_vram_bytes");
    const pootRss = sideMedian(bucket.poot, "peak_rss_bytes");
    const llamaRss = sideMedian(bucket.llamacpp, "peak_rss_bytes");
    const scopes = [...new Set([...bucket.poot, ...bucket.llamacpp].map((p) => p.memory_scope))].sort();

    cells.push({
      hardwareId: bucket.hardwareId,
      hardwareLabel: bucket.hardwareLabel,
      pairKey: bucket.pairKey,
      model: bucket.model,
      isl: bucket.isl,
      decodeRatio: llamaDecode / pootDecode,
      ttftRatio: pootTtft / llamaTtft,
      vramRatio: pootVram && llamaVram ? pootVram / llamaVram : null,
      rssRatio: pootRss && llamaRss ? pootRss / llamaRss : null,
      memoryScope: scopes.join("/"),
    });
  }

  return cells;
}

function summarizeGroup(cells: readonly PairedCell[]): ParityGroup | null {
  if (cells.length === 0) return null;
  const decode = summarizeRatios(cells.map((c) => c.decodeRatio));
  const ttft = summarizeRatios(cells.map((c) => c.ttftRatio));
  if (!decode || !ttft) return null;

  const vram = summarizeRatios(
    cells
      .filter((c) => c.memoryScope === "inference" && c.vramRatio !== null)
      .map((c) => c.vramRatio as number),
  );
  const rss = summarizeRatios(
    cells
      .filter((c) => c.memoryScope === "inference" && c.rssRatio !== null)
      .map((c) => c.rssRatio as number),
  );

  return { pairs: cells.length, decode, ttft, vram, rss };
}

function extractWgpuReference(hardwareList: readonly Hardware[]): WgpuReferenceSummary | null {
  const matched: { hwLabel: string; point: Point }[] = [];
  for (const hw of hardwareList) {
    const hwLabel = shortHardwareLabel(hw.label);
    for (const p of hw.points) {
      if (p.latest && p.verified && p.concurrency === undefined && p.framework === "poot" && p.backend === "wgpu") {
        matched.push({ hwLabel, point: p });
      }
    }
  }
  if (matched.length === 0) return null;

  const points = matched.map((m) => m.point);
  const hardwareLabels = [...new Set(matched.map((m) => m.hwLabel))];
  const models = new Set(points.map((p) => p.model));

  const decodeValues = points
    .map((p) => p.metrics.decode_tok_s?.median)
    .filter((v): v is number => v !== undefined && Number.isFinite(v));
  const ttftValues = points
    .map((p) => p.metrics.ttft_ms?.median)
    .filter((v): v is number => v !== undefined && Number.isFinite(v));
  const vramValues = points
    .filter((p) => p.memory_scope === "inference")
    .map((p) => p.metrics.peak_vram_bytes?.median)
    .filter((v): v is number => v !== undefined && Number.isFinite(v))
    .map((v) => v * GIB.scale);
  const rssValues = points
    .filter((p) => p.memory_scope === "inference")
    .map((p) => p.metrics.peak_rss_bytes?.median)
    .filter((v): v is number => v !== undefined && Number.isFinite(v))
    .map((v) => v * GIB.scale);

  return {
    hardwareLabel: hardwareLabels.join(", "),
    cells: points.length,
    models: models.size,
    decodeTokS: summarizeValues(decodeValues),
    ttftMs: summarizeValues(ttftValues),
    vramGib: summarizeValues(vramValues),
    rssGib: summarizeValues(rssValues),
  };
}

export function summarizeStatusPerformance(report: PerformanceData): StatusPerformanceSummary {
  const cells = extractPairedCells(report);
  const modelSet = new Set<string>();
  for (const hw of report.hardware) {
    for (const p of hw.points) {
      if (p.concurrency === undefined && PAIR_LOOKUP.has(seriesId(p.framework, p.backend))) {
        modelSet.add(p.model);
      }
    }
  }

  const backends: BackendParitySummary[] = [];
  for (const pair of BACKEND_PAIRS) {
    const pairCells = cells.filter((c) => c.pairKey === pair.key);
    const group = summarizeGroup(pairCells);
    if (!group) continue;
    const hwLabels = [...new Set(pairCells.map((c) => c.hardwareLabel))];
    backends.push({
      key: pair.key,
      label: PAIR_DISPLAY_LABELS[pair.key] ?? pair.label,
      hardwareLabel: hwLabels.join(", "),
      ...group,
    });
  }

  return {
    machines: report.hardware.length,
    models: modelSet.size,
    pairs: cells.length,
    overall: summarizeGroup(cells),
    backends,
    wgpu: extractWgpuReference(report.hardware),
  };
}

export function formatRatio(value: number, digits = 2): string {
  return `${value.toFixed(digits)}x`;
}

export function formatTokS(value: number): string {
  return num(value, TOK_S);
}

export function formatMs(value: number): string {
  return num(value, MS);
}

export function formatGib(value: number): string {
  return value.toFixed(GIB.digits);
}

export function clampPct(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

export function gaugeBarLayout(stats: Pick<RatioStats, "min" | "median" | "max">, scaleMax: number): GaugeBarLayout {
  const parityPct = clampPct((1 / scaleMax) * 100, 4, 96);
  const leftPct = clampPct((stats.min / scaleMax) * 100, 0.5, 98);
  const rightPct = clampPct((stats.max / scaleMax) * 100, leftPct + 2, 99.5);
  const widthPct = Math.max(2, rightPct - leftPct);
  const medianPct = clampPct((stats.median / scaleMax) * 100, 1, 99);

  if (stats.max <= 1) {
    return { parityPct, leftPct, widthPct, medianPct, tone: "ahead", splitWithinPct: null };
  }
  if (stats.min >= 1) {
    return { parityPct, leftPct, widthPct, medianPct, tone: "behind", splitWithinPct: null };
  }
  const splitWithinPct = clampPct(((parityPct - leftPct) / widthPct) * 100, 5, 95);
  return { parityPct, leftPct, widthPct, medianPct, tone: "mixed", splitWithinPct };
}
