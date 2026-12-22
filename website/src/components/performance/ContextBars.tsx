import React, { useState } from "react";
import { MS, formatBarValue, formatDurationCompact, metricInfo, num, seriesColor, seriesFramework } from "./format";
import type { ContextBarEntry, ContextBarGroup } from "./selection";
import styles from "./performance.module.css";
import type { PointMetric } from "./types";

function formatRangeText(entry: ContextBarEntry, metric: PointMetric): string | null {
  if (entry.hosts !== 1 || entry.stat.max <= entry.stat.min) return null;
  const unit = metricInfo(metric).unit;
  if (unit === MS) {
    return `${formatDurationCompact(entry.stat.min)}..${formatDurationCompact(entry.stat.max)}`;
  }
  return `${num(entry.stat.min, unit)}..${num(entry.stat.max, unit)} ${unit.suffix}`;
}

// Independent-scale horizontal paired bars grouped by context length (e.g. 128, 2048, 8192 tok)
// for one backend column of a speed or latency metric.
export default function ContextBars(props: {
  metric: PointMetric;
  metricTitle: string;
  groups: ContextBarGroup[];
}) {
  const { metric, metricTitle, groups } = props;
  const [hovered, setHovered] = useState<{ isl: number; entry: ContextBarEntry } | null>(null);

  if (groups.length === 0) {
    return <div className={styles.emptyNote}>No measurement for this backend.</div>;
  }

  const hasUnverified = groups.some((g) => g.entries.some((e) => !e.verified));

  return (
    <div className={styles.islList}>
      {groups.map((g) => (
        <div key={g.isl} className={styles.islBlock} data-isl={g.isl}>
          <div className={styles.islHead}>
            <span className={styles.islLabel}>{g.isl} tok</span>
            {g.delta ? (
              <span
                className={`${styles.islDelta} ${
                  g.delta.outcome === "ahead"
                    ? styles.islDeltaAhead
                    : g.delta.outcome === "behind"
                      ? styles.islDeltaBehind
                      : styles.islDeltaTie
                }`}
              >
                {g.delta.text}
              </span>
            ) : (
              <span className={styles.islScale}>max {formatBarValue(g.maxValue, metric)}</span>
            )}
          </div>
          <div className={styles.barRows}>
            {g.entries.map((entry) => {
              const isPoot = seriesFramework(entry.id) === "poot";
              const color = seriesColor(entry.id);
              const valText = formatBarValue(entry.value, metric);
              const rangeText = formatRangeText(entry, metric);
              const titleText = `${metricTitle} at ${g.isl} input tokens -- ${entry.label}: ${valText}${rangeText ? ` (${rangeText})` : ""}${entry.verified ? "" : " [unverified]"}`;
              const isHovered = hovered?.isl === g.isl && hovered.entry.id === entry.id;
              return (
                <div
                  key={entry.id}
                  className={styles.barRow}
                  title={titleText}
                  onMouseEnter={() => setHovered({ isl: g.isl, entry })}
                  onMouseLeave={() => setHovered(null)}
                >
                  <span className={`${styles.barEng} ${isPoot ? styles.barEngPoot : ""}`}>{entry.shortLabel}</span>
                  <div className={styles.barTrack}>
                    <div
                      className={`${styles.barFill} ${entry.verified ? "" : styles.barFillUnverified}`}
                      style={{
                        width: `${entry.pct.toFixed(1)}%`,
                        background: color,
                        borderColor: entry.verified ? undefined : color,
                      }}
                    />
                  </div>
                  <span className={styles.barVal}>{valText}</span>
                  {isHovered && (
                    <div className={styles.barPopover} role="tooltip">
                      <div className={styles.tooltipTitle}>
                        {g.isl} input tokens
                      </div>
                      <div className={styles.tooltipRow}>
                        <span className={styles.swatch} style={{ background: color }} />
                        <span className={styles.tooltipLabel}>{entry.label}</span>
                        <span className={styles.tooltipValue}>{valText}</span>
                      </div>
                      {rangeText && <div className={styles.barPopoverSub}>range {rangeText} ({entry.stat.n} repeats)</div>}
                      {!entry.verified && <div className={styles.barPopoverSub}>unverified: noisy host</div>}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ))}
      {hasUnverified && <div className={styles.colNote}>Muted, dashed: unverified, noisy host</div>}
    </div>
  );
}
