import type { PointMetric } from "./types";

export type Unit = { suffix: string; scale: number; digits: number };

export const TOK_S: Unit = { suffix: "tok/s", scale: 1, digits: 1 };
export const MS: Unit = { suffix: "ms", scale: 1, digits: 1 };
export const GIB: Unit = { suffix: "GiB", scale: 1 / 2 ** 30, digits: 2 };
export const JOULE: Unit = { suffix: "J", scale: 1, digits: 0 };

export type ChartMetricDef = {
  key: PointMetric;
  title: string;
  wholeRun?: true;
};

// The 4 speed and latency metrics rendered as independent-scale horizontal bars
// across side-by-side backend-hardware columns.
export const SPEED_METRICS: readonly ChartMetricDef[] = [
  { key: "decode_tok_s", title: "Decode tok/s" },
  { key: "prefill_tok_s", title: "Prefill tok/s" },
  { key: "ttft_ms", title: "Time to first token" },
  { key: "e2e_ms", title: "End-to-end (128 tokens)" },
];

// The compact Memory & Energy whole-run metrics rendered at the bottom of the page.
// Engine-reported GPU weights (weights_bytes) are intentionally excluded from rendered charts.
export const FOOTPRINT_METRICS: readonly ChartMetricDef[] = [
  { key: "peak_vram_bytes", title: "GPU memory at inference", wholeRun: true },
  { key: "peak_rss_bytes", title: "Host memory (RSS) at inference", wholeRun: true },
  { key: "kv_bytes", title: "GPU KV cache and state", wholeRun: true },
  { key: "workspace_bytes", title: "GPU workspace", wholeRun: true },
  { key: "energy_j", title: "Energy (whole run)", wholeRun: true },
];

// All rendered chart metrics of the page, in order. A metric is drawn only when every
// hardware entry has data for it (see commonMetrics).
export const CHART_METRICS: ChartMetricDef[] = [...SPEED_METRICS, ...FOOTPRINT_METRICS];

// The charts of the serve section, over the number of requests in flight: aggregate throughput, then what each request waited.
export const SERVE_CHARTS: { key: PointMetric; title: string }[] = [
  { key: "output_tok_s", title: "Aggregate output tok/s" },
  { key: "ttft_ms", title: "Time to first token" },
  { key: "tpot_ms", title: "Time per output token" },
];

export const MEMORY_METRICS: PointMetric[] = ["peak_rss_bytes", "peak_vram_bytes"];

export type MetricInfo = { key: PointMetric; label: string; unit: Unit; higherIsBetter: boolean };

// Every measured quantity, for tooltips and labels.
export const POINT_METRICS: MetricInfo[] = [
  { key: "decode_tok_s", label: "Decode", unit: TOK_S, higherIsBetter: true },
  { key: "output_tok_s", label: "Aggregate output", unit: TOK_S, higherIsBetter: true },
  { key: "tpot_ms", label: "Time per output token", unit: MS, higherIsBetter: false },
  { key: "prefill_tok_s", label: "Prefill", unit: TOK_S, higherIsBetter: true },
  { key: "ttft_ms", label: "First token", unit: MS, higherIsBetter: false },
  { key: "e2e_ms", label: "End to end", unit: MS, higherIsBetter: false },
  { key: "peak_vram_bytes", label: "GPU memory at inference", unit: GIB, higherIsBetter: false },
  { key: "peak_rss_bytes", label: "Host memory (RSS) at inference", unit: GIB, higherIsBetter: false },
  { key: "load_vram_bytes", label: "GPU memory while loading", unit: GIB, higherIsBetter: false },
  { key: "load_rss_bytes", label: "Host memory (RSS) while loading", unit: GIB, higherIsBetter: false },
  { key: "rss_anon_bytes", label: "Host memory, anonymous (at inference)", unit: GIB, higherIsBetter: false },
  { key: "rss_file_bytes", label: "Host memory, file-backed (at inference)", unit: GIB, higherIsBetter: false },
  { key: "rss_shmem_bytes", label: "Host memory, shared (at inference)", unit: GIB, higherIsBetter: false },
  { key: "weights_bytes", label: "GPU weights, engine-reported", unit: GIB, higherIsBetter: false },
  { key: "kv_bytes", label: "GPU KV cache and state, engine-reported", unit: GIB, higherIsBetter: false },
  { key: "workspace_bytes", label: "GPU workspace, engine-reported", unit: GIB, higherIsBetter: false },
  { key: "staging_bytes", label: "GPU staging, engine-reported", unit: GIB, higherIsBetter: false },
  { key: "energy_j", label: "Energy, whole run", unit: JOULE, higherIsBetter: false },
];

export function metricInfo(key: PointMetric): MetricInfo {
  return POINT_METRICS.find((m) => m.key === key) as MetricInfo;
}

export function num(value: number, unit: Unit): string {
  const v = value * unit.scale;
  // Large values need no decimals; small ones keep their digits.
  return v >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(unit.digits);
}

// Human-readable duration for bar readouts and tooltips: switches from ms to s at 1000 ms.
export function formatDurationHuman(ms: number): string {
  if (!Number.isFinite(ms)) return "n/a";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 100) return `${Math.round(ms)} ms`;
  return `${ms.toFixed(1)} ms`;
}

// Compact duration for axis ticks and range bounds.
export function formatDurationCompact(ms: number): string {
  if (!Number.isFinite(ms)) return "n/a";
  if (ms === 0) return "0";
  if (ms >= 1000) {
    const s = ms / 1000;
    return `${Number.isInteger(s) ? String(s) : s.toFixed(1)} s`;
  }
  if (ms >= 100) return `${Math.round(ms)} ms`;
  return `${ms.toFixed(1)} ms`;
}

// Crisp single-value readout for horizontal bars.
export function formatBarValue(value: number, metric: PointMetric): string {
  const unit = metricInfo(metric).unit;
  if (unit === MS) return formatDurationHuman(value);
  return `${num(value, unit)} ${unit.suffix}`;
}

export function range(stat: { min: number; max: number }, unit: Unit): string {
  return `${num(stat.min, unit)} to ${num(stat.max, unit)}`;
}

export function hostCount(hosts: number): string {
  return `${hosts} ${hosts === 1 ? "host" : "hosts"}`;
}

// One consistent color token per framework across every backend, hardware, and model.
// Backends are separated into their own columns, so framework colors never vary by backend.
export const FRAMEWORK_COLORS: Readonly<Record<string, string>> = {
  poot: "var(--color-poot)",
  llamacpp: "var(--color-llamacpp)",
  candle: "var(--color-candle)",
  transformers: "var(--color-transformers)",
};

const UNASSIGNED_COLOR = "var(--color-other)";

export const FRAMEWORK_LABELS: Readonly<Record<string, string>> = {
  poot: "poot",
  llamacpp: "llama.cpp",
  candle: "candle",
  transformers: "transformers",
};

const FRAMEWORK_ORDER = ["poot", "llamacpp", "candle", "transformers"];

export function seriesFramework(id: string): string {
  const sep = id.indexOf(" ");
  return sep < 0 ? id : id.slice(0, sep);
}

export function seriesBackend(id: string): string {
  const sep = id.indexOf(" ");
  return sep < 0 ? "" : id.slice(sep + 1);
}

export function frameworkLabel(framework: string): string {
  return FRAMEWORK_LABELS[framework] ?? framework;
}

export function engineShortName(id: string): string {
  return frameworkLabel(seriesFramework(id));
}

export function frameworkColor(framework: string): string {
  return FRAMEWORK_COLORS[framework] ?? UNASSIGNED_COLOR;
}

export function seriesColor(id: string): string {
  return frameworkColor(seriesFramework(id));
}

export function frameworkRank(framework: string): number {
  const idx = FRAMEWORK_ORDER.indexOf(framework);
  return idx < 0 ? FRAMEWORK_ORDER.length : idx;
}

// poot is compared with llama.cpp only on the same backend API: these are the pairs. The columns and charts keep a pair's two
// series together, poot first; poot's CUDA driver path is PTX, so PTX pairs with llama.cpp's CUDA backend. A series in no pair (poot
// wgpu, candle, transformers) is an extra, drawn after the pairs.
export type BackendPair = { key: string; label: string; poot: string; llamacpp: string };
export const BACKEND_PAIRS: readonly BackendPair[] = [
  { key: "vulkan", label: "Vulkan", poot: "poot vulkan", llamacpp: "llamacpp vulkan" },
  { key: "rocm", label: "ROCm / HIP", poot: "poot rocm", llamacpp: "llamacpp rocm" },
  { key: "cuda", label: "PTX / CUDA", poot: "poot ptx", llamacpp: "llamacpp cuda" },
];

// The pair a series belongs to, if any.
export function seriesPair(id: string): BackendPair | undefined {
  return BACKEND_PAIRS.find((p) => p.poot === id || p.llamacpp === id);
}

// The chart order: the pairs in BACKEND_PAIRS order with poot before llama.cpp, then the extras by framework rank.
export function seriesRank(id: string): number {
  const at = BACKEND_PAIRS.findIndex((p) => p.poot === id || p.llamacpp === id);
  if (at >= 0) return at * 2 + (BACKEND_PAIRS[at].poot === id ? 0 : 1);
  return BACKEND_PAIRS.length * 2 + frameworkRank(seriesFramework(id));
}

export function seriesId(framework: string, backend: string): string {
  return `${framework} ${backend}`;
}

export function hardwareShortLabel(label: string): string {
  return label
    .replace("NVIDIA ", "")
    .replace("AMD Radeon 8060S Graphics", "AMD Radeon 8060S (Strix Halo)");
}

// Concise hardware tag shown inside each backend column header (e.g. "ROCm (Strix Halo)", "PTX / CUDA (Blackwell)").
export function hardwareTag(id: string, label: string): string {
  if (id === "amd-radeon-8060s-graphics") return "Strix Halo";
  if (id === "nvidia-rtx-pro-6000-blackwell") return "Blackwell";
  return label
    .replace(/^NVIDIA\s+/i, "")
    .replace(/^AMD\s+/i, "")
    .replace(/\s+Graphics$/i, "")
    .trim();
}

export function shortSha(sha?: string): string {
  return sha ? sha.slice(0, 8) : "";
}
