import React from "react";
import { CartesianGrid, ErrorBar, Line as RLine, LineChart, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { MS, formatDurationCompact, metricInfo, num, seriesColor } from "./format";
import styles from "./performance.module.css";
import { rowsAt, yTop, type Line } from "./selection";
import Tooltip from "./Tooltip";
import type { PointMetric } from "./types";

const PLOT_H = 215;
const TICKS = 4;
const X_TICKS = [128, 512, 2048, 8192];

// One row of the chart data per input length: the median of every series there and, for a point of one host, its min..max as the
// distances below and above the median (a point over several hosts shows no whisker).
type Row = { isl: number } & Record<string, number | [number, number] | undefined>;

function chartData(lines: Line[]): Row[] {
  const rows = new Map<number, Row>();
  for (const l of lines) {
    for (const p of l.points) {
      const row = rows.get(p.isl) ?? { isl: p.isl };
      row[l.id] = p.stat.median;
      if (p.point.hosts === 1) row[`${l.id}:err`] = [p.stat.median - p.stat.min, p.stat.max - p.stat.median];
      rows.set(p.isl, row);
    }
  }
  return [...rows.values()].sort((a, b) => a.isl - b.isl);
}

// One line per series over the input tokens (log scale), a marker per point and min..max whiskers (of one host).
// Designed to sit inside a MetricSection backend column cell with a shared Y axis (`top`) and synchronized hover (`syncId`).
// Tooltips strictly sort series top-to-bottom matching plotted Y position.
export default function Lines(props: {
  title: string;
  metric: PointMetric;
  lines: Line[];
  top?: number;
  syncId?: string;
  height?: number;
}) {
  const { lines, syncId } = props;
  if (lines.length === 0) {
    return <div className={styles.emptyNote}>No measurement for this backend.</div>;
  }
  const unit = metricInfo(props.metric).unit;
  const top = props.top ?? yTop([lines], unit.scale);
  const isls = [...new Set(lines.flatMap((l) => l.points.map((p) => p.isl)))].sort((a, b) => a - b);
  const padOctaves = isls.length <= 2 ? 0.5 : 0.38;
  const lo = Math.min(...isls) / 2 ** padOctaves;
  const hi = Math.max(...isls) * 2 ** padOctaves;
  const xTicks = isls.length >= 2 ? isls : X_TICKS.filter((t) => t >= lo && t <= hi);
  const yTicks = Array.from({ length: TICKS + 1 }, (_, i) => (top * i) / TICKS / unit.scale);
  const height = props.height ?? PLOT_H;
  const useCompactMs = unit === MS && top >= 1000;

  return (
    <div className={styles.lineWrap}>
      <div
        className={styles.plot}
        role="img"
        aria-label={`${props.title}: ${lines.map((l) => `${l.label}: ${l.points.map((p) => `${p.isl} tokens ${num(p.stat.median, unit)} ${unit.suffix}`).join(", ")}`).join("; ")}`}
      >
        <ResponsiveContainer width="100%" height={height} minWidth={0} initialDimension={{ width: 420, height }}>
          <LineChart data={chartData(lines)} syncId={syncId} margin={{ top: 12, right: 14, bottom: 4, left: 2 }}>
            <CartesianGrid stroke="var(--grid)" />
            <XAxis
              dataKey="isl"
              type="number"
              scale="log"
              domain={[lo, hi]}
              ticks={xTicks.length > 0 ? xTicks : isls}
              allowDataOverflow
              tick={{ className: styles.axisText }}
              label={{ value: "Input tokens", position: "insideBottom", offset: -2, className: styles.axisText }}
              height={42}
            />
            <YAxis
              type="number"
              domain={[0, top / unit.scale]}
              ticks={yTicks}
              tickFormatter={(v: number) => (useCompactMs ? formatDurationCompact(v) : num(v, unit))}
              tick={{ className: styles.axisText }}
              width={54}
            />
            <RTooltip
              isAnimationActive={false}
              cursor={{ stroke: "var(--text-secondary)", strokeDasharray: "3 3" }}
              allowEscapeViewBox={{ x: false, y: false }}
              wrapperStyle={{ zIndex: 10, outline: "none" }}
              content={({ active, label }) =>
                active && typeof label === "number" ? <Tooltip title={`${label} input tokens`} rows={rowsAt(lines, label, unit)} /> : null
              }
            />
            {lines.map((l) => {
              const color = seriesColor(l.id);
              return (
                <RLine
                  key={l.id}
                  dataKey={l.id}
                  stroke={color}
                  strokeWidth={2.2}
                  strokeDasharray={l.verified ? undefined : "5 3"}
                  connectNulls
                  isAnimationActive={false}
                  dot={({ cx, cy, payload, index }) => {
                    const verified = l.points.find((p) => p.isl === payload.isl)?.point.verified;
                    return (
                      <circle
                        key={index}
                        cx={cx}
                        cy={cy}
                        r={4.2}
                        fill={verified ? color : "var(--surface)"}
                        stroke={verified ? "var(--surface)" : color}
                        strokeWidth={1.8}
                      />
                    );
                  }}
                  activeDot={{ r: 6, stroke: "var(--surface)", strokeWidth: 2 }}
                >
                  <ErrorBar dataKey={`${l.id}:err`} stroke={color} strokeWidth={1.4} width={7} />
                </RLine>
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
      {lines.some((l) => !l.verified) && <div className={styles.colNote}>Dashed, hollow: unverified, noisy host</div>}
    </div>
  );
}
