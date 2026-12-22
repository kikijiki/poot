import React, { useEffect, useState } from "react";
import data from "@site/src/data/performance.json";
import ContextBars from "./ContextBars";
import MemoryEnergySection from "./MemoryEnergySection";
import MetricSection from "./MetricSection";
import ServeLines from "./ServeLines";
import { MS, SERVE_CHARTS, frameworkColor, metricInfo, seriesColor, seriesId } from "./format";
import {
  activeFrameworks,
  allBackendColumns,
  allModelNotRun,
  allModelPoints,
  allModels,
  allServeBackendColumns,
  chartMetrics,
  contextBarGroups,
  footprintMetricKeys,
  fromQuery,
  modelPointsByHardware,
  resolve,
  serveLines,
  serveTop,
  speedMetricKeys,
  toQuery,
  type Selection,
} from "./selection";
import styles from "./performance.module.css";
import type { PerformanceData } from "./types";

const report = data as unknown as PerformanceData;

// Segmented model picker across all standing-grid models.
function ModelPicker({ models, activeModel, onChange }: { models: string[]; activeModel: string; onChange: (model: string) => void }) {
  return (
    <div className={styles.controlGroup}>
      <span className={styles.controlLabel}>Model</span>
      <div className={`${styles.segGroup} ${styles.segGroupWrap}`} role="group" aria-label="Model">
        {models.map((m) => {
          const active = m === activeModel;
          return (
            <button
              key={m}
              type="button"
              aria-pressed={active}
              className={`${styles.segBtn} ${styles.segBtnMono} ${active ? styles.segBtnActive : ""}`}
              onClick={() => onChange(m)}
            >
              {m}
            </button>
          );
        })}
      </div>
    </div>
  );
}

// The Performance page: pick a model (defaulting to qwen4) and view all four hardware-backend columns
// side by side (ROCm, Vulkan, wgpu on Strix Halo, and PTX / CUDA on Blackwell) as horizontal bars,
// followed by a compact Memory & Energy section.
export default function PerformanceView() {
  const models = allModels(report);
  const [sel, setSel] = useState<Selection>(() => resolve(report, {}));
  useEffect(() => {
    setSel(resolve(report, fromQuery(window.location.search)));
  }, []);
  const apply = (raw: Parameters<typeof resolve>[1]) => {
    const next = resolve(report, raw);
    setSel(next);
    window.history.replaceState(null, "", `${window.location.pathname}?${toQuery(next)}${window.location.hash}`);
  };

  const points = allModelPoints(report, sel.model);
  const byHw = modelPointsByHardware(report, sel.model);
  const activeMetrics = chartMetrics(report, points);
  const speedRows = speedMetricKeys(activeMetrics);
  const fpKeys = footprintMetricKeys(activeMetrics);
  const columns = allBackendColumns(report, sel.model);
  const frameworks = activeFrameworks(points);
  const modelNotRun = allModelNotRun(report, sel.model);
  const serveColumns = allServeBackendColumns(report, sel.model);

  return (
    <div className={`${styles.root} performance-root`}>
      <div className={styles.controlsBar}>
        <div className={styles.controlsLeft}>
          <ModelPicker models={models} activeModel={sel.model} onChange={(model) => apply({ model })} />
        </div>
      </div>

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
          <span className={styles.keyNote}>{columns.map((c) => c.label).join(" | ")}</span>
        </div>
      )}

      {modelNotRun.length > 0 && (
        <div className={styles.notRunBanner} role="note">
          {modelNotRun.map((gap) => {
            const id = seriesId(gap.framework, gap.backend);
            return (
              <span key={`${gap.hwId}:${id}`} className={styles.notRunItem}>
                <span className={styles.swatchGap} style={{ borderColor: seriesColor(id) }} />
                <span>
                  <strong>
                    {gap.series} ({gap.hwTag})
                  </strong>
                  : not run -- {gap.reason}
                </span>
              </span>
            );
          })}
        </div>
      )}

      <div className={styles.sections}>
        {speedRows.map((m) => {
          const info = metricInfo(m.key);
          const isDuration = info.unit === MS;
          const isls = [...new Set(points.map((p) => p.isl))].sort((a, b) => a - b);

          return (
            <MetricSection
              key={m.key}
              sectionKey={m.key}
              title={m.title}
              unitText={isDuration ? "ms / s" : info.unit.suffix}
              higherIsBetter={info.higherIsBetter}
              subtitle={`Each context length (${isls.join(" / ")} tok) scales independently per hardware.`}
              columns={columns}
              renderColumn={(col) => (
                <ContextBars
                  metric={m.key}
                  metricTitle={m.title}
                  groups={contextBarGroups(col.points, m.key, col, byHw.get(col.hwId) ?? col.points)}
                />
              )}
            />
          );
        })}

        {fpKeys.length > 0 && <MemoryEnergySection scalePointsByHw={byHw} metrics={fpKeys} columns={columns} />}

        {serveColumns.length > 0 &&
          SERVE_CHARTS.map((m) => {
            const info = metricInfo(m.key);
            const perColLines = serveColumns.map((col) => serveLines(col.points, m.key, col.seriesIds));
            if (perColLines.every((ls) => ls.length === 0)) return null;
            const sharedTop = serveTop(perColLines.flat(), info.unit.scale);
            const prompt = serveColumns[0].points[0]?.isl ?? 128;
            return (
              <MetricSection
                key={`serve-${m.key}`}
                sectionKey={`serve-${m.key}`}
                title={`Serve: ${m.title}`}
                unitText={info.unit.suffix}
                higherIsBetter={info.higherIsBetter}
                subtitle={`${sel.model}, ${info.unit.suffix} over concurrent requests of ${prompt} input tokens.`}
                columns={serveColumns}
                renderColumn={(col, idx) => (
                  <ServeLines
                    title={`Serve: ${m.title} (${col.label})`}
                    metric={m.key}
                    lines={perColLines[idx]}
                    top={sharedTop}
                    syncId={`serve-${m.key}`}
                  />
                )}
              />
            );
          })}
      </div>

      {activeMetrics.length === 0 && serveColumns.length === 0 && <p className={styles.sentence}>No measurement for this model.</p>}
    </div>
  );
}
