import React, { useEffect, useState } from "react";
import data from "@site/src/data/performance.json";
import ContextBars from "./ContextBars";
import Lines from "./Lines";
import MemoryEnergySection from "./MemoryEnergySection";
import MetricSection from "./MetricSection";
import ServeLines from "./ServeLines";
import {
  MS,
  SERVE_CHARTS,
  frameworkColor,
  hardwareShortLabel,
  metricInfo,
  seriesColor,
  seriesId,
} from "./format";
import {
  activeFrameworks,
  backendColumns,
  chartMetrics,
  contextBarGroups,
  defaultSecond,
  findHardware,
  footprintMetricKeys,
  fromQuery,
  options,
  resolve,
  selectPoints,
  selectServePoints,
  serveLines,
  serveTop,
  seriesLines,
  speedMetricViews,
  toQuery,
  yTop,
  type ChartView,
  type Selection,
  type Side,
} from "./selection";
import styles from "./performance.module.css";
import type { Hardware, PerformanceData, PointMetric } from "./types";

const report = data as unknown as PerformanceData;

// Segmented button pickers for Hardware and Model in single-column mode.
function SegmentedPickers({
  report: perfData,
  side,
  onChange,
}: {
  report: PerformanceData;
  side: Side;
  onChange: (patch: Partial<Side>) => void;
}) {
  const opts = options(perfData, side);
  return (
    <>
      <div className={styles.controlGroup}>
        <span className={styles.controlLabel}>Hardware</span>
        <div className={styles.segGroup} role="group" aria-label="Hardware">
          {opts.hardware.map((h) => {
            const active = h.id === side.hw;
            return (
              <button
                key={h.id}
                type="button"
                aria-pressed={active}
                className={`${styles.segBtn} ${active ? styles.segBtnActive : ""}`}
                onClick={() => onChange({ hw: h.id })}
              >
                {hardwareShortLabel(h.label)}
              </button>
            );
          })}
        </div>
      </div>

      <div className={styles.controlGroup}>
        <span className={styles.controlLabel}>Model</span>
        <div className={`${styles.segGroup} ${styles.segGroupWrap}`} role="group" aria-label="Model">
          {opts.models.map((m) => {
            const active = m === side.model;
            return (
              <button
                key={m}
                type="button"
                aria-pressed={active}
                className={`${styles.segBtn} ${styles.segBtnMono} ${active ? styles.segBtnActive : ""}`}
                onClick={() => onChange({ model: m })}
              >
                {m}
              </button>
            );
          })}
        </div>
      </div>
    </>
  );
}

// Compact select pickers used inside each side when Compare mode is active.
function CompactPickers({
  report: perfData,
  side,
  onChange,
}: {
  report: PerformanceData;
  side: Side;
  onChange: (patch: Partial<Side>) => void;
}) {
  const opts = options(perfData, side);
  return (
    <div className={styles.knobs}>
      <label className={styles.knob}>
        <span className={styles.controlLabel}>Hardware</span>
        <select className={styles.select} value={side.hw} onChange={(e) => onChange({ hw: e.target.value })}>
          {opts.hardware.map((h) => (
            <option key={h.id} value={h.id}>
              {hardwareShortLabel(h.label)}
            </option>
          ))}
        </select>
      </label>
      <label className={styles.knob}>
        <span className={styles.controlLabel}>Model</span>
        <select className={styles.select} value={side.model} onChange={(e) => onChange({ model: e.target.value })}>
          {opts.models.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}

// Global 2-way Bars | Lines toggle controlling all 4 speed and latency metrics.
function ChartViewToggle({ view, onChange }: { view: ChartView; onChange: (next: ChartView) => void }) {
  return (
    <div className={styles.controlGroup}>
      <span className={styles.controlLabel}>Charts</span>
      <div className={styles.segGroup} role="group" aria-label="Chart view">
        <button
          type="button"
          aria-pressed={view === "bars"}
          className={`${styles.segBtn} ${view === "bars" ? styles.segBtnActive : ""}`}
          onClick={() => onChange("bars")}
        >
          Bars
        </button>
        <button
          type="button"
          aria-pressed={view === "lines"}
          className={`${styles.segBtn} ${view === "lines" ? styles.segBtnActive : ""}`}
          onClick={() => onChange("lines")}
        >
          Lines
        </button>
      </div>
    </div>
  );
}

function chartsOf(side: Side): PointMetric[] {
  return chartMetrics(report, selectPoints(findHardware(report, side.hw) as Hardware, side));
}

function SideView(props: {
  sideKey: string;
  side: Side;
  view: ChartView;
  other?: Side;
  slots?: PointMetric[];
  onChange: (patch: Partial<Side>) => void;
}) {
  const { sideKey, side, view, other, slots, onChange } = props;
  const compare = !!slots;
  const hw = findHardware(report, side.hw) as Hardware;
  const points = selectPoints(hw, side);
  const otherPoints = other ? selectPoints(findHardware(report, other.hw) as Hardware, other) : [];
  const scalePoints = other ? [...points, ...otherPoints] : points;
  const activeMetrics = chartMetrics(report, points);
  const effectiveMetrics = slots ?? activeMetrics;
  const speedRows = speedMetricViews(effectiveMetrics, view);
  const fpKeys = footprintMetricKeys(activeMetrics);
  const columns = backendColumns(points, hw.not_run, side.model);
  const frameworks = activeFrameworks(points);
  const modelNotRun = hw.not_run.filter((n) => n.model === side.model);
  const servePoints = selectServePoints(hw, side);
  const serveColumns = servePoints.length > 0 ? backendColumns(servePoints, hw.not_run, side.model) : [];

  return (
    <div className={styles.column}>
      {compare && <CompactPickers report={report} side={side} onChange={onChange} />}

      {frameworks.length > 0 && (
        <div className={styles.keyBar} role="region" aria-label="Framework color key">
          <div className={styles.keyItems}>
            {frameworks.map((fw) => (
              <span key={fw.id} className={styles.keyItem}>
                <span className={styles.keySwatch} style={{ background: frameworkColor(fw.id) }} />
                <strong className={styles.keyName}>{fw.label}</strong>
              </span>
            ))}
          </div>
          <span className={styles.keyNote}>
            {columns.length > 1
              ? `Side-by-side backend columns (${columns.map((c) => c.label).join(" | ")})`
              : columns.length === 1
                ? `${columns[0].label} on ${side.model}`
                : side.model}
          </span>
        </div>
      )}

      {modelNotRun.length > 0 && (
        <div className={styles.notRunBanner} role="note">
          {modelNotRun.map((gap) => {
            const id = seriesId(gap.framework, gap.backend);
            return (
              <span key={id} className={styles.notRunItem}>
                <span className={styles.swatchGap} style={{ borderColor: seriesColor(id) }} />
                <span>
                  <strong>{gap.series}</strong>: not run -- {gap.reason}
                </span>
              </span>
            );
          })}
        </div>
      )}

      <div className={styles.sections}>
        {speedRows.map((m) => {
          if (!activeMetrics.includes(m.key)) {
            return <div key={m.key} className={styles.slot} />;
          }
          const info = metricInfo(m.key);
          const isDuration = info.unit === MS;
          const isls = [...new Set(points.map((p) => p.isl))].sort((a, b) => a - b);

          if (m.view === "bars") {
            return (
              <MetricSection
                key={m.key}
                sectionKey={m.key}
                title={m.title}
                unitText={isDuration ? "ms / s" : info.unit.suffix}
                higherIsBetter={info.higherIsBetter}
                subtitle={`Each context length (${isls.join(" / ")} tok) scales independently to its own max across backends.`}
                columns={columns}
                renderColumn={(col) => (
                  <ContextBars
                    metric={m.key}
                    metricTitle={m.title}
                    groups={contextBarGroups(points, m.key, col, scalePoints)}
                  />
                )}
              />
            );
          }

          const perColLines = columns.map((col) => seriesLines(points, m.key, col.seriesIds));
          const otherLines = other ? [seriesLines(otherPoints, m.key)] : [];
          const sharedTop = yTop([...perColLines, ...otherLines], info.unit.scale);
          const syncId = `${sideKey}-${m.key}`;
          const chartHeight = columns.length > 1 ? 205 : 230;

          return (
            <MetricSection
              key={m.key}
              sectionKey={m.key}
              title={m.title}
              unitText={info.unit.suffix}
              higherIsBetter={info.higherIsBetter}
              subtitle={
                columns.length > 1
                  ? "Shared linear Y-axis across backend columns."
                  : "Linear Y-axis across input context lengths."
              }
              columns={columns}
              renderColumn={(col, idx) => (
                <Lines
                  title={`${m.title} (${col.label})`}
                  metric={m.key}
                  lines={perColLines[idx]}
                  top={sharedTop}
                  syncId={syncId}
                  height={chartHeight}
                />
              )}
            />
          );
        })}

        {fpKeys.length > 0 && (
          <MemoryEnergySection points={points} scalePoints={scalePoints} metrics={fpKeys} columns={columns} />
        )}

        {servePoints.length > 0 &&
          SERVE_CHARTS.map((m) => {
            const info = metricInfo(m.key);
            const perColLines = serveColumns.map((col) => serveLines(servePoints, m.key, col.seriesIds));
            if (perColLines.every((ls) => ls.length === 0)) return null;
            const sharedTop = serveTop(perColLines.flat(), info.unit.scale);
            const prompt = servePoints[0].isl;
            return (
              <MetricSection
                key={`serve-${m.key}`}
                sectionKey={`serve-${m.key}`}
                title={`Serve: ${m.title}`}
                unitText={info.unit.suffix}
                higherIsBetter={info.higherIsBetter}
                subtitle={`${side.model}, ${info.unit.suffix} over concurrent requests of ${prompt} input tokens.`}
                columns={serveColumns}
                renderColumn={(col, idx) => (
                  <ServeLines
                    title={`Serve: ${m.title} (${col.label})`}
                    metric={m.key}
                    lines={perColLines[idx]}
                    top={sharedTop}
                    syncId={`${sideKey}-serve-${m.key}`}
                  />
                )}
              />
            );
          })}
      </div>

      {effectiveMetrics.length === 0 && servePoints.length === 0 && (
        <p className={styles.sentence}>No measurement for this model.</p>
      )}
    </div>
  );
}

// The Performance page: hardware, model, and global Bars | Lines chart toggle over the committed measurements.
// Side-by-side backend columns sit inside per-metric row containers, followed by a compact Memory & Energy section.
export default function PerformanceView() {
  const [sel, setSel] = useState<Selection>(() => resolve(report, {}));
  useEffect(() => {
    setSel(resolve(report, fromQuery(window.location.search)));
  }, []);
  const apply = (raw: Parameters<typeof resolve>[1]) => {
    const next = resolve(report, raw);
    setSel(next);
    window.history.replaceState(null, "", `${window.location.pathname}?${toQuery(next)}${window.location.hash}`);
  };
  const sideB = sel.b;
  const slots = sideB ? [...new Set([...chartsOf(sel), ...chartsOf(sideB)])] : undefined;

  return (
    <div className={`${styles.root} performance-root`}>
      <div className={styles.controlsBar}>
        <div className={styles.controlsLeft}>
          {!sideB && <SegmentedPickers report={report} side={sel} onChange={(patch) => apply({ ...sel, ...patch })} />}
          <ChartViewToggle view={sel.view} onChange={(view) => apply({ ...sel, view })} />
        </div>
        <label className={styles.switch}>
          <input
            type="checkbox"
            role="switch"
            checked={!!sideB}
            onChange={(e) => apply({ ...sel, b: e.target.checked ? defaultSecond(report, sel) : undefined })}
          />
          Compare
        </label>
      </div>
      <div className={sideB ? styles.sides : undefined}>
        <SideView
          sideKey="a"
          side={sel}
          view={sel.view}
          other={sideB}
          slots={slots}
          onChange={(patch) => apply({ ...sel, ...patch })}
        />
        {sideB && (
          <SideView
            sideKey="b"
            side={sideB}
            view={sel.view}
            other={sel}
            slots={slots}
            onChange={(patch) => apply({ ...sel, b: { ...sideB, ...patch } })}
          />
        )}
      </div>
    </div>
  );
}
