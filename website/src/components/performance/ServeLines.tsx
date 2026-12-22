import React from "react";
import { CartesianGrid, ErrorBar, Line as RLine, LineChart, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { metricInfo, num, seriesColor } from "./format";
import styles from "./performance.module.css";
import { serveRowsAt, serveTop, type ServeLine } from "./selection";
import Tooltip from "./Tooltip";
import type { PointMetric } from "./types";

const PLOT_H = 215;
const TICKS = 4;

// One row of the chart data per concurrency: the median of every series there and, for a point of one host, its min..max as the
// distances below and above the median.
type Row = { concurrency: number } & Record<string, number | [number, number] | undefined>;

function chartData(lines: ServeLine[]): Row[] {
  const rows = new Map<number, Row>();
  for (const l of lines) {
    for (const p of l.points) {
      const row = rows.get(p.concurrency) ?? { concurrency: p.concurrency };
      row[l.id] = p.stat.median;
      if (p.point.hosts === 1) row[`${l.id}:err`] = [p.stat.median - p.stat.min, p.stat.max - p.stat.median];
      rows.set(p.concurrency, row);
    }
  }
  return [...rows.values()].sort((a, b) => a.concurrency - b.concurrency);
}

// One line per series over the requests in flight, a marker per concurrency measured and min..max whiskers (of one host).
// Designed to sit inside a MetricSection backend column cell with a shared Y axis (`top`) and synchronized hover (`syncId`).
export default function ServeLines(props: {
  title: string;
  metric: PointMetric;
  lines: ServeLine[];
  top?: number;
  syncId?: string;
}) {
  const { lines, syncId } = props;
  if (lines.length === 0) {
    return <div className={styles.emptyNote}>No serve measurement for this backend.</div>;
  }
  const unit = metricInfo(props.metric).unit;
  const top = props.top ?? serveTop(lines, unit.scale);
  const levels = [...new Set(lines.flatMap((l) => l.points.map((p) => p.concurrency)))].sort((a, b) => a - b);
  const yTicks = Array.from({ length: TICKS + 1 }, (_, i) => (top * i) / TICKS / unit.scale);

  return (
    <div className={styles.lineWrap}>
      <div
        className={styles.plot}
        role="img"
        aria-label={`${props.title}: ${lines.map((l) => `${l.label}: ${l.points.map((p) => `${p.concurrency} requests ${num(p.stat.median, unit)} ${unit.suffix}`).join(", ")}`).join("; ")}`}
      >
        <ResponsiveContainer width="100%" height={PLOT_H} minWidth={0} initialDimension={{ width: 420, height: PLOT_H }}>
          <LineChart data={chartData(lines)} syncId={syncId} margin={{ top: 12, right: 14, bottom: 4, left: 2 }}>
            <CartesianGrid stroke="var(--grid)" />
            <XAxis
              dataKey="concurrency"
              type="number"
              scale="linear"
              domain={[0, Math.max(...levels) + 1]}
              ticks={levels}
              allowDataOverflow
              tick={{ className: styles.axisText }}
              label={{ value: "Concurrent requests", position: "insideBottom", offset: -2, className: styles.axisText }}
              height={42}
            />
            <YAxis
              type="number"
              domain={[0, top / unit.scale]}
              ticks={yTicks}
              tickFormatter={(v: number) => num(v, unit)}
              tick={{ className: styles.axisText }}
              width={54}
            />
            <RTooltip
              isAnimationActive={false}
              cursor={{ stroke: "var(--text-secondary)", strokeDasharray: "3 3" }}
              allowEscapeViewBox={{ x: false, y: false }}
              wrapperStyle={{ zIndex: 10, outline: "none" }}
              content={({ active, label }) =>
                active && typeof label === "number" ? <Tooltip title={`${label} concurrent requests`} rows={serveRowsAt(lines, label, unit)} /> : null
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
                    const verified = l.points.find((p) => p.concurrency === payload.concurrency)?.point.verified;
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
