import React from "react";
import type { BackendColumn } from "./selection";
import styles from "./performance.module.css";

function DirectionCue({ higherIsBetter, compact }: { higherIsBetter: boolean; compact?: boolean }) {
  return (
    <span className={`${styles.dirCue} ${compact ? styles.dirCueCompact : ""}`}>
      <span className={styles.dirIcon} aria-hidden="true">
        {higherIsBetter ? (
          <svg width="10" height="10" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="6" y1="10" x2="6" y2="2" />
            <polyline points="2.5 5.5 6 2 9.5 5.5" />
          </svg>
        ) : (
          <svg width="10" height="10" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="6" y1="2" x2="6" y2="10" />
            <polyline points="2.5 6.5 6 10 9.5 6.5" />
          </svg>
        )}
      </span>
      <span>{higherIsBetter ? "Higher is better" : "Lower is better"}</span>
    </span>
  );
}

// Per-metric row container wrapping side-by-side backend-hardware columns
// (ROCm (Strix Halo), Vulkan (Strix Halo), wgpu (Strix Halo), PTX / CUDA (Blackwell)).
// Repeats the unit and Higher/Lower-is-better cue inside every cell header so each card reads on its own.
export default function MetricSection(props: {
  sectionKey: string;
  title: string;
  unitText?: string;
  higherIsBetter: boolean;
  subtitle?: string;
  columns: BackendColumn[];
  renderColumn: (col: BackendColumn, index: number) => React.ReactNode;
}) {
  const { sectionKey, title, unitText, higherIsBetter, subtitle, columns, renderColumn } = props;
  const gridClass =
    columns.length === 1
      ? `${styles.colGrid} ${styles.colGridOne}`
      : columns.length === 2
        ? `${styles.colGrid} ${styles.colGridTwo}`
        : columns.length >= 4
          ? `${styles.colGrid} ${styles.colGridFour}`
          : styles.colGrid;

  return (
    <section className={styles.metricSection} data-metric-section={sectionKey}>
      <div className={styles.sectionHead}>
        <div className={styles.sectionTitleRow}>
          <h2 className={styles.sectionTitle}>{title}</h2>
          {unitText && <span className={styles.sectionUnit}>({unitText})</span>}
          <DirectionCue higherIsBetter={higherIsBetter} />
        </div>
        {subtitle && <div className={styles.sectionSub}>{subtitle}</div>}
      </div>
      <div className={gridClass}>
        {columns.map((col, idx) => (
          <div key={col.key} className={styles.cell} data-backend={col.key}>
            <div className={styles.cellHead}>
              <h3 className={styles.cellBackend}>{col.label}</h3>
              <span className={styles.cellMeta}>
                {unitText && <span className={styles.cellUnit}>{unitText}</span>}
                <DirectionCue higherIsBetter={higherIsBetter} compact />
              </span>
            </div>
            {renderColumn(col, idx)}
          </div>
        ))}
      </div>
    </section>
  );
}
