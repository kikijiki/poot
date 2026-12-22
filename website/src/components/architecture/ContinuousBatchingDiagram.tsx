import React from "react";
import styles from "./architecture.module.css";

// Shows continuous batching vs static batching for 5 requests of varying length.
// X-axis = decode step (token number). Y-axis = batch slot.

type Bar = {
  slot: number;
  label: string;
  start: number;
  end: number;
  fill: string;
  stroke: string;
};

const REQ_TONE = {
  A: { fill: "var(--diag-teal-bg)", stroke: "var(--diag-teal-border)" },
  B: { fill: "var(--diag-green-bg)", stroke: "var(--diag-green-border)" },
  C: { fill: "var(--diag-rose-bg)", stroke: "var(--diag-rose-border)" },
  D: { fill: "var(--diag-amber-bg)", stroke: "var(--diag-amber-border)" },
  E: { fill: "var(--diag-purple-bg)", stroke: "var(--diag-purple-border)" },
};

const STATIC_SLOTS: Bar[] = [
  { slot: 0, label: "A", start: 0, end: 12, ...REQ_TONE.A },
  { slot: 1, label: "B", start: 0, end: 6, ...REQ_TONE.B },
  { slot: 2, label: "C", start: 0, end: 18, ...REQ_TONE.C },
  // In static batching: batch 1 runs until step 18 (slowest), then batch 2 starts
  { slot: 0, label: "D", start: 18, end: 30, ...REQ_TONE.D },
  { slot: 1, label: "E", start: 18, end: 40, ...REQ_TONE.E },
];

const CONTINUOUS_SLOTS: Bar[] = [
  { slot: 0, label: "A", start: 0, end: 12, ...REQ_TONE.A },
  { slot: 1, label: "B", start: 0, end: 6, ...REQ_TONE.B },
  { slot: 2, label: "C", start: 0, end: 18, ...REQ_TONE.C },
  { slot: 1, label: "D", start: 6, end: 22, ...REQ_TONE.D }, // B finishes at 6 -> D takes slot 1
  { slot: 0, label: "E", start: 12, end: 28, ...REQ_TONE.E }, // A finishes at 12 -> E takes slot 0
];

const N_SLOTS = 3;
const MAX_T_CONT = 28;
const MAX_T_STATIC = 40;
const AXIS_T = 40;

const FONT = "var(--ifm-font-family-monospace)";
const SLOT_H = 30;
const SLOT_GAP = 8;
const T_SCALE = 13.5;
const PAD = { left: 58, top: 54, right: 20, bottom: 26 };

type Mode = "continuous" | "static";

function BatchChart({ mode }: { mode: Mode }): React.ReactElement {
  const slots = mode === "continuous" ? CONTINUOUS_SLOTS : STATIC_SLOTS;
  const maxT = mode === "continuous" ? MAX_T_CONT : MAX_T_STATIC;
  const W = PAD.left + AXIS_T * T_SCALE + PAD.right;
  const H = PAD.top + N_SLOTS * (SLOT_H + SLOT_GAP) - SLOT_GAP + PAD.bottom;

  const totalSlotSteps = slots.reduce((s, r) => s + (r.end - r.start), 0);
  const maxSlotSteps = N_SLOTS * maxT;
  const util = Math.round((100 * totalSlotSteps) / maxSlotSteps);

  const idleGaps =
    mode === "static"
      ? [
          { slot: 1, start: 6, end: 18 },
          { slot: 0, start: 12, end: 18 },
          { slot: 2, start: 18, end: 40 },
          { slot: 0, start: 30, end: 40 },
        ]
      : [
          { slot: 2, start: 18, end: 28 },
          { slot: 1, start: 22, end: 28 },
        ];

  const badgeW = 94;
  const badgeX = W - PAD.right - badgeW - 3;

  return (
    <svg
      role="img"
      aria-label="Request slots over time: requests join and leave slots as they finish"
      viewBox={`0 0 ${W} ${H}`}
      style={{
        display: "block",
        margin: "0 auto",
        width: "100%",
        maxWidth: W,
        height: "auto",
      }}
    >
      {/* Header label + Utilization badge */}
      <text
        x={PAD.left}
        y={21}
        fontFamily={FONT}
        fontSize={11.5}
        fontWeight={700}
        fill="var(--diag-text)"
      >
        Finish step: t = {maxT}
      </text>
      <rect
        x={badgeX}
        y={6}
        width={badgeW}
        height={24}
        rx={5}
        fill={util > 80 ? "var(--diag-green-bg)" : "var(--diag-amber-bg)"}
        stroke={util > 80 ? "var(--diag-green-border)" : "var(--diag-amber-border)"}
        strokeWidth={1.6}
      />
      <text
        x={badgeX + badgeW / 2}
        y={22}
        textAnchor="middle"
        fontFamily={FONT}
        fontSize={10.5}
        fontWeight={700}
        fill="var(--diag-text)"
      >
        {util}% slot util
      </text>

      {/* Slot labels */}
      {Array.from({ length: N_SLOTS }).map((_, s) => (
        <text
          key={s}
          x={PAD.left - 10}
          y={PAD.top + s * (SLOT_H + SLOT_GAP) + SLOT_H / 2 + 4}
          textAnchor="end"
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="var(--diag-text)"
        >
          slot {s}
        </text>
      ))}

      {/* Time axis ticks */}
      {Array.from({ length: AXIS_T + 1 }).map(
        (_, t) =>
          t % 4 === 0 && (
            <g key={t}>
              <line
                x1={PAD.left + t * T_SCALE}
                y1={PAD.top - 4}
                x2={PAD.left + t * T_SCALE}
                y2={PAD.top + N_SLOTS * (SLOT_H + SLOT_GAP) - SLOT_GAP + 2}
                stroke="var(--diag-border-strong)"
                strokeOpacity={0.55}
                strokeWidth={1.2}
                strokeDasharray="3 3"
              />
              <text
                x={PAD.left + t * T_SCALE}
                y={PAD.top - 9}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fontWeight={600}
                fill="var(--diag-text-muted)"
              >
                {t}
              </text>
            </g>
          )
      )}

      {/* Idle gaps within active horizon */}
      {idleGaps.map((g, i) => {
        const x = PAD.left + g.start * T_SCALE + 1;
        const y = PAD.top + g.slot * (SLOT_H + SLOT_GAP);
        const w = (g.end - g.start) * T_SCALE - 4;
        return (
          <g key={i}>
            <rect
              x={x}
              y={y}
              width={w}
              height={SLOT_H}
              rx={5}
              fill="var(--diag-panel)"
              stroke="var(--diag-border-strong)"
              strokeWidth={1.4}
              strokeDasharray="4 3"
            />
            <text
              x={x + w / 2}
              y={y + SLOT_H / 2 + 4}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={9.5}
              fill="var(--diag-text-muted)"
            >
              idle
            </text>
          </g>
        );
      })}

      {/* Request bars */}
      {slots.map((r, i) => {
        const x = PAD.left + r.start * T_SCALE;
        const y = PAD.top + r.slot * (SLOT_H + SLOT_GAP);
        const w = (r.end - r.start) * T_SCALE - 4;
        return (
          <g key={`${r.label}-${i}`}>
            <rect
              x={x}
              y={y}
              width={w}
              height={SLOT_H}
              rx={5}
              fill={r.fill}
              stroke={r.stroke}
              strokeWidth={1.6}
            />
            <text
              x={x + w / 2}
              y={y + SLOT_H / 2 + 4}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={11}
              fontWeight={700}
              fill="var(--diag-text)"
            >
              req {r.label}
            </text>
          </g>
        );
      })}

      {/* Axis label */}
      <text
        x={PAD.left + (AXIS_T * T_SCALE) / 2}
        y={H - 5}
        textAnchor="middle"
        fontFamily={FONT}
        fontSize={10}
        fontWeight={600}
        fill="var(--diag-text-muted)"
      >
        decode token step
      </text>
    </svg>
  );
}

export default function ContinuousBatchingDiagram(): React.ReactElement {
  const [mode, setMode] = React.useState<Mode>("static");

  return (
    <div className={styles.diagramCard}>
      <div className={styles.controlRow}>
        {(["static", "continuous"] as Mode[]).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => setMode(m)}
            className={`${styles.neoBtn} ${
              mode === m
                ? m === "continuous"
                  ? styles.neoBtnActiveBlue
                  : styles.neoBtnActiveRed
                : ""
            }`}
          >
            {m === "static" ? "Static batching" : "Continuous batching"}
          </button>
        ))}
      </div>

      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramSubtitle}>
          {mode === "static"
            ? "Static: slots idle until the slowest request in the batch finishes (t = 18)."
            : "Continuous: request D claims slot 1 the moment B finishes (t = 6), finishing all 5 by t = 28."}
        </div>
      </div>

      <BatchChart mode={mode} />
    </div>
  );
}
