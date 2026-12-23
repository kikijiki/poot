import React, { useState } from "react";
import { FOOTPRINT_METRICS, engineShortName, metricInfo, num, seriesColor, seriesFramework } from "./format";
import MetricSection from "./MetricSection";
import { runBars, type BackendColumn, type Bar } from "./selection";
import styles from "./performance.module.css";
import type { Point, PointMetric } from "./types";

// Compact backend-grouped Memory & Energy section at the bottom of the Performance page.
// Scales each metric within each hardware entry (and across both models in compare mode),
// preserves the "Host memory (RSS) at inference" label and "includes load" notes, and excludes GPU weights.
export default function MemoryEnergySection(props: {
  scalePointsByHw: Map<string, Point[]>;
  metrics: PointMetric[];
  columns: BackendColumn[];
}) {
  const { scalePointsByHw, metrics, columns } = props;
  const [hovered, setHovered] = useState<{ colKey: string; metric: PointMetric; bar: Bar } | null>(null);

  const defs = FOOTPRINT_METRICS.filter((m) => metrics.includes(m.key));
  if (defs.length === 0 || columns.length === 0) return null;

  const maxByHwMetric = new Map<string, number>();
  for (const [hwId, hwPts] of scalePointsByHw) {
    for (const def of defs) {
      const scaleBars = runBars(hwPts, def.key);
      const mx = Math.max(0, ...scaleBars.map((b) => b.value));
      maxByHwMetric.set(`${hwId}:${def.key}`, mx > 0 ? mx : 1);
    }
  }

  return (
    <MetricSection
      sectionKey="memory_energy"
      title="Memory & Energy"
      unitText="GiB / J"
      higherIsBetter={false}
      subtitle="Whole-run peaks after load and warmup. Bars scale per metric within each hardware."
      columns={columns}
      renderColumn={(col) => {
        const barsByMetric = new Map<PointMetric, Bar[]>();
        for (const def of defs) {
          barsByMetric.set(def.key, runBars(col.points, def.key, col.seriesIds));
        }
        const hasUnverified = defs.some((def) => (barsByMetric.get(def.key) ?? []).some((b) => !b.verified));
        return (
          <div className={styles.memList}>
            {defs.map((def) => {
              const info = metricInfo(def.key);
              const bars = barsByMetric.get(def.key) ?? [];
              if (bars.length === 0) return null;
              const maxVal = maxByMetric(maxByHwMetric, col.hwId, def.key, bars);
              return (
                <div key={def.key} className={styles.memGroup}>
                  <div className={styles.memHead}>
                    <span className={styles.memTitle}>{def.title}</span>
                    <span className={styles.memUnit}>{info.unit.suffix}</span>
                  </div>
                  <div className={styles.memRows}>
                    {bars.map((b) => {
                      const isPoot = seriesFramework(b.id) === "poot";
                      const color = seriesColor(b.id);
                      const pct = Math.max(2, (b.value / maxVal) * 100);
                      const valText = `${num(b.value, info.unit)} ${info.unit.suffix}`;
                      const titleText = `${def.title} (${col.label}) -- ${b.label}: ${valText}${b.rssBreakdown ? ` [${b.rssBreakdown}]` : ""}${b.note ? ` (${b.note})` : ""}${b.verified ? "" : " [unverified]"}`;
                      const isHovered = hovered?.colKey === col.key && hovered.metric === def.key && hovered.bar.id === b.id;
                      return (
                        <div
                          key={b.id}
                          className={styles.memRow}
                          title={titleText}
                          onMouseEnter={() => setHovered({ colKey: col.key, metric: def.key, bar: b })}
                          onMouseLeave={() => setHovered(null)}
                        >
                          <span className={`${styles.barEng} ${isPoot ? styles.barEngPoot : ""}`}>{engineShortName(b.id)}</span>
                          <div className={styles.memTrack}>
                            <div
                              className={`${styles.memFill} ${b.verified ? "" : styles.barFillUnverified}`}
                              style={{
                                width: `${pct.toFixed(1)}%`,
                                background: color,
                                borderColor: b.verified ? undefined : color,
                              }}
                            />
                          </div>
                          <span className={styles.memVal}>
                            {num(b.value, info.unit)}
                            {b.note && <span className={styles.memNote}> ({b.note})</span>}
                          </span>
                          {isHovered && (
                            <div className={styles.barPopover} role="tooltip">
                              <div className={styles.tooltipTitle}>{def.title}</div>
                              <div className={styles.tooltipRow}>
                                <span className={styles.swatch} style={{ background: color }} />
                                <span className={styles.tooltipLabel}>{b.label}</span>
                                <span className={styles.tooltipValue}>{valText}</span>
                              </div>
                              {b.rssBreakdown && <div className={styles.barPopoverSub}>{b.rssBreakdown}</div>}
                              {b.note && <div className={styles.barPopoverSub}>{b.note}</div>}
                              {!b.verified && <div className={styles.barPopoverSub}>unverified: noisy host</div>}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
            {hasUnverified && <div className={styles.colNote}>Muted, dashed: unverified, noisy host</div>}
          </div>
        );
      }}
    />
  );
}

function maxByMetric(maxByHwMetric: Map<string, number>, hwId: string, metric: PointMetric, bars: Bar[]): number {
  const fromHw = maxByHwMetric.get(`${hwId}:${metric}`);
  if (fromHw && fromHw > 0) return fromHw;
  const local = Math.max(0, ...bars.map((b) => b.value));
  return local > 0 ? local : 1;
}
