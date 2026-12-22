import React, { useState } from "react";
import styles from "./architecture.module.css";

// Visualizes the flash attention decode algorithm.
// Shows Q (single row), K/V cache (chunked), LDS accumulator, and the chunk-by-chunk update.

const N_CHUNKS = 5;
const CHUNK_TOKENS = 4;

const FILL = {
  q: "#c4f1a4",
  k: "#9be7ff",
  v: "#d3b8ff",
  acc: "#ffe066",
  idle: "#ffffff",
  out: "#ffb3c7",
  active: "#ffe066",
  done: "#c4f1a4",
};

const FONT = "var(--ifm-font-family-monospace)";
const COL1 = 16; // Q column (w=82 -> 16..98)
const COL2 = 124; // K cache column (w=172 -> 124..296)
const COL3 = 320; // V cache column (w=172 -> 320..492)
const COL4 = 524; // Accumulator column (w=146 -> 524..670)
const SVG_W = 686;

const TOP = 44;
const ROW_H = 30;
const CHUNK_H = 84;
const CHUNK_GAP = 8;
const CACHE_H = N_CHUNKS * CHUNK_H + (N_CHUNKS - 1) * CHUNK_GAP;
const SVG_H = TOP + CACHE_H + 68;

function chunkY(chunk: number) {
  return TOP + chunk * (CHUNK_H + CHUNK_GAP);
}

export default function FlashAttentionDiagram(): React.ReactElement {
  const [step, setStep] = useState(0); // 0 = start, 1..N_CHUNKS = after chunk i
  const maxStep = N_CHUNKS;

  function stepLabel(s: number) {
    if (s === 0) return "Before processing any chunk";
    if (s === maxStep) return "Done: output = acc / l_running";
    return `After chunk ${s} of ${N_CHUNKS}`;
  }

  const outY = SVG_H - 42;

  return (
    <div className={styles.diagramCard}>
      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramTitle}>
          Streaming flash-attention decode
        </div>
        <div className={styles.diagramSubtitle}>
          One workgroup per query row, streaming over K/V chunks in LDS
        </div>
      </div>

      <svg
        role="img"
        aria-label="Flash attention streaming over K/V chunks with a running max, denominator and accumulator"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        style={{
          display: "block",
          margin: "0 auto",
          width: "100%",
          maxWidth: SVG_W,
          height: "auto",
        }}
      >
        <defs>
          <marker
            id="faArrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="5.5"
            markerHeight="5.5"
            orient="auto"
          >
            <path d="M0 0 L10 5 L0 10 z" fill="var(--diag-ink)" />
          </marker>
        </defs>

        {/* Column headers */}
        {[
          [COL1 + 41, "Q (query)"],
          [COL2 + 86, "K cache (chunked)"],
          [COL3 + 86, "V cache (chunked)"],
          [COL4 + 73, "LDS Accumulator"],
        ].map(([x, label]) => (
          <text
            key={label as string}
            x={x as number}
            y={26}
            textAnchor="middle"
            fontFamily={FONT}
            fontSize={11.5}
            fontWeight={700}
            fill="var(--diag-ink)"
          >
            {label as string}
          </text>
        ))}

        {/* Q: a single row */}
        <rect
          x={COL1 + 3}
          y={TOP + 3}
          width={82}
          height={ROW_H}
          rx={6}
          fill="#111111"
        />
        <rect
          x={COL1}
          y={TOP}
          width={82}
          height={ROW_H}
          rx={6}
          fill={FILL.q}
          stroke="#111111"
          strokeWidth={2.5}
        />
        <text
          x={COL1 + 41}
          y={TOP + ROW_H / 2 + 4}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={11}
          fontWeight={700}
          fill="#111111"
        >
          q [D]
        </text>

        {/* K and V cache chunks */}
        {Array.from({ length: N_CHUNKS }).map((_, chunk) => {
          const y = chunkY(chunk);
          const isActive = step > 0 && step - 1 === chunk;
          const isDone = step > chunk + 1;
          const kFill = isDone ? FILL.done : isActive ? FILL.active : FILL.k;
          const vFill = isDone ? FILL.done : isActive ? FILL.active : FILL.v;

          return (
            <g key={chunk}>
              {/* K chunk */}
              <rect
                x={COL2 + 4}
                y={y + 4}
                width={172}
                height={CHUNK_H}
                rx={7}
                fill="#111111"
              />
              <rect
                x={COL2}
                y={y}
                width={172}
                height={CHUNK_H}
                rx={7}
                fill={kFill}
                stroke="#111111"
                strokeWidth={isActive ? 3 : 2.2}
              />
              <text
                x={COL2 + 86}
                y={y + CHUNK_H / 2 - 3}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={11}
                fontWeight={700}
                fill="#111111"
              >
                K[{chunk * CHUNK_TOKENS}..{(chunk + 1) * CHUNK_TOKENS}]
              </text>
              <text
                x={COL2 + 86}
                y={y + CHUNK_H / 2 + 13}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fill="#222222"
              >
                {isDone ? "merged" : isActive ? "active tile" : "queued"}
              </text>

              {/* V chunk */}
              <rect
                x={COL3 + 4}
                y={y + 4}
                width={172}
                height={CHUNK_H}
                rx={7}
                fill="#111111"
              />
              <rect
                x={COL3}
                y={y}
                width={172}
                height={CHUNK_H}
                rx={7}
                fill={vFill}
                stroke="#111111"
                strokeWidth={isActive ? 3 : 2.2}
              />
              <text
                x={COL3 + 86}
                y={y + CHUNK_H / 2 - 3}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={11}
                fontWeight={700}
                fill="#111111"
              >
                V[{chunk * CHUNK_TOKENS}..{(chunk + 1) * CHUNK_TOKENS}]
              </text>
              <text
                x={COL3 + 86}
                y={y + CHUNK_H / 2 + 13}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fill="#222222"
              >
                {isDone ? "merged" : isActive ? "active tile" : "queued"}
              </text>

              {/* Active chunk flow arrows */}
              {isActive && (
                <>
                  <line
                    x1={COL1 + 85}
                    y1={TOP + ROW_H / 2}
                    x2={COL2 - 3}
                    y2={y + CHUNK_H / 2}
                    stroke="var(--diag-ink)"
                    strokeWidth={2.2}
                    markerEnd="url(#faArrow)"
                  />
                  <line
                    x1={COL2 + 176}
                    y1={y + CHUNK_H / 2}
                    x2={COL3 - 3}
                    y2={y + CHUNK_H / 2}
                    stroke="var(--diag-ink)"
                    strokeWidth={2.2}
                    markerEnd="url(#faArrow)"
                  />
                  <line
                    x1={COL3 + 176}
                    y1={y + CHUNK_H / 2}
                    x2={COL4 - 3}
                    y2={y + CHUNK_H / 2}
                    stroke="var(--diag-ink)"
                    strokeWidth={2.5}
                    markerEnd="url(#faArrow)"
                  />
                </>
              )}
            </g>
          );
        })}

        {/* Accumulator box */}
        <rect
          x={COL4 + 4}
          y={TOP + 4}
          width={146}
          height={CACHE_H}
          rx={9}
          fill="#111111"
        />
        <rect
          x={COL4}
          y={TOP}
          width={146}
          height={CACHE_H}
          rx={9}
          fill={step > 0 ? FILL.acc : FILL.idle}
          stroke="#111111"
          strokeWidth={2.5}
        />
        {[
          [
            "m_running",
            step === 0 ? "-inf" : step < maxStep ? "updating..." : "final",
          ],
          [
            "l_running",
            step === 0 ? "0" : step < maxStep ? "updating..." : "final",
          ],
          [
            "o [D]",
            step === 0
              ? "0...0"
              : step < maxStep
                ? "accumulating..."
                : "/ l_running",
          ],
        ].map(([key, val], i) => (
          <g key={key}>
            <rect
              x={COL4 + 12}
              y={TOP + 28 + i * 74}
              width={122}
              height={54}
              rx={6}
              fill="#ffffff"
              stroke="#111111"
              strokeWidth={2}
            />
            <text
              x={COL4 + 73}
              y={TOP + 49 + i * 74}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={11}
              fontWeight={700}
              fill="#111111"
            >
              {key}
            </text>
            <text
              x={COL4 + 73}
              y={TOP + 68 + i * 74}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={10}
              fill="#222222"
            >
              {val}
            </text>
          </g>
        ))}
        <text
          x={COL4 + 73}
          y={TOP + CACHE_H - 16}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10}
          fontWeight={600}
          fill="#222222"
        >
          workgroup LDS
        </text>

        {/* Output arrow */}
        {step === maxStep && (
          <>
            <line
              x1={COL4 + 73}
              y1={TOP + CACHE_H + 4}
              x2={COL4 + 73}
              y2={outY - 3}
              stroke="var(--diag-ink)"
              strokeWidth={2.5}
              markerEnd="url(#faArrow)"
            />
            <rect
              x={COL4 + 3}
              y={outY + 3}
              width={146}
              height={30}
              rx={7}
              fill="#111111"
            />
            <rect
              x={COL4}
              y={outY}
              width={146}
              height={30}
              rx={7}
              fill={FILL.out}
              stroke="#111111"
              strokeWidth={2.5}
            />
            <text
              x={COL4 + 73}
              y={outY + 19}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={11}
              fontWeight={700}
              fill="#111111"
            >
              out [D] written
            </text>
          </>
        )}
      </svg>

      {/* Controls */}
      <div
        className={styles.controlRow}
        style={{ marginTop: "0.95rem", marginBottom: 0 }}
      >
        <button
          type="button"
          className={styles.neoBtn}
          onClick={() => setStep((s) => Math.max(0, s - 1))}
          disabled={step === 0}
        >
          &lt;- Prev
        </button>
        <span
          style={{
            fontSize: "0.82rem",
            fontWeight: 700,
            color: "var(--diag-ink)",
            minWidth: 220,
            textAlign: "center",
          }}
        >
          {stepLabel(step)}
        </span>
        <button
          type="button"
          className={styles.neoBtn}
          onClick={() => setStep((s) => Math.min(maxStep, s + 1))}
          disabled={step === maxStep}
        >
          Next -&gt;
        </button>
      </div>

      <div className={styles.diagramFooter}>
        No [H x cap] score matrix is ever materialized. Peak memory:
        O(head_dim) per workgroup.
      </div>
    </div>
  );
}
