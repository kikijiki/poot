import React, { useState } from "react";
import styles from "./architecture.module.css";

type Mode = "fixed" | "paged";

const MAX_SEQ = 16;
const ACTUAL_TOKENS = 6;
const BLOCK_SIZE = 4;
const N_BLOCKS_POOL = 6;
const CELL_W = 30;
const CELL_H = 30;
const CELL_GAP = 4;
const FONT = "var(--ifm-font-family-monospace)";

export default function KVCacheDiagram(): React.ReactElement {
  const [mode, setMode] = useState<Mode>("fixed");

  return (
    <div className={styles.diagramCard}>
      <div className={styles.controlRow}>
        {(["fixed", "paged"] as Mode[]).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => setMode(m)}
            className={`${styles.neoBtn} ${mode === m ? styles.neoBtnActive : ""}`}
          >
            {m === "fixed" ? "Fixed-capacity + masking" : "Paged KV cache"}
          </button>
        ))}
      </div>

      {mode === "fixed" ? <FixedView /> : <PagedView />}
    </div>
  );
}

function FixedView(): React.ReactElement {
  const PAD_X = 20;
  const STEP = CELL_W + CELL_GAP;
  const W = PAD_X * 2 + MAX_SEQ * STEP - CELL_GAP + 4;
  const H = 166;
  const filledEnd = PAD_X + ACTUAL_TOKENS * STEP - CELL_GAP;
  const emptyStart = PAD_X + ACTUAL_TOKENS * STEP;
  const totalEnd = PAD_X + MAX_SEQ * STEP - CELL_GAP;

  return (
    <div>
      <svg
        role="img"
        aria-label="Fixed-capacity K/V allocation: a pre-allocated bar of cap positions"
        viewBox={`0 0 ${W} ${H}`}
        style={{
          display: "block",
          margin: "0 auto",
          width: "100%",
          maxWidth: W,
          height: "auto",
        }}
      >
        <text
          x={W / 2}
          y={18}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={11.5}
          fontWeight={700}
          fill="var(--diag-ink)"
        >
          K/V allocation: cap = {MAX_SEQ} positions (pre-allocated)
        </text>
        {Array.from({ length: MAX_SEQ }).map((_, i) => {
          const x = PAD_X + i * STEP;
          const filled = i < ACTUAL_TOKENS;
          return (
            <g key={i}>
              <rect
                x={x + 2}
                y={28 + 2}
                width={CELL_W}
                height={CELL_H}
                rx={5}
                fill="#111111"
              />
              <rect
                x={x}
                y={28}
                width={CELL_W}
                height={CELL_H}
                rx={5}
                fill={filled ? "#9be7ff" : "#ffffff"}
                stroke="#111111"
                strokeWidth={2}
              />
              {filled && (
                <text
                  x={x + CELL_W / 2}
                  y={28 + CELL_H / 2 + 4}
                  textAnchor="middle"
                  fontFamily={FONT}
                  fontSize={10.5}
                  fontWeight={700}
                  fill="#111111"
                >
                  {i}
                </text>
              )}
            </g>
          );
        })}

        {/* Range markers */}
        <line
          x1={PAD_X}
          y1={70}
          x2={filledEnd}
          y2={70}
          stroke="var(--diag-ink)"
          strokeWidth={2.5}
        />
        <line
          x1={emptyStart}
          y1={70}
          x2={totalEnd}
          y2={70}
          stroke="var(--diag-sub)"
          strokeWidth={2}
          strokeDasharray="4 3"
        />
        <text
          x={(PAD_X + filledEnd) / 2}
          y={85}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="var(--diag-ink)"
        >
          {ACTUAL_TOKENS} filled
        </text>
        <text
          x={(emptyStart + totalEnd) / 2}
          y={85}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10.5}
          fill="var(--diag-sub)"
        >
          {MAX_SEQ - ACTUAL_TOKENS} empty (still allocated)
        </text>

        {/* Mask row */}
        <text
          x={W / 2}
          y={112}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={11}
          fontWeight={700}
          fill="var(--diag-ink)"
        >
          Additive mask: positions past pos receive -inf before softmax
        </text>
        {Array.from({ length: MAX_SEQ }).map((_, i) => {
          const x = PAD_X + i * STEP;
          const valid = i < ACTUAL_TOKENS;
          return (
            <g key={i}>
              <rect
                x={x + 2}
                y={122 + 2}
                width={CELL_W}
                height={CELL_H}
                rx={5}
                fill="#111111"
              />
              <rect
                x={x}
                y={122}
                width={CELL_W}
                height={CELL_H}
                rx={5}
                fill={valid ? "#c4f1a4" : "#ffb3c7"}
                stroke="#111111"
                strokeWidth={2}
              />
              <text
                x={x + CELL_W / 2}
                y={122 + CELL_H / 2 + 4}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fontWeight={700}
                fill="#111111"
              >
                {valid ? "0" : "-inf"}
              </text>
            </g>
          );
        })}
      </svg>

      <div className={styles.diagramFooter}>
        Grid dimensions are constant every token, so one captured graph serves
        all positions.
      </div>
    </div>
  );
}

function PagedView(): React.ReactElement {
  const blocks = [
    { id: 0, label: "Block 0", fill: "#c4f1a4", note: "shared prefix" },
    { id: 1, label: "Block 1", fill: "#9be7ff", note: "seq A" },
    { id: 2, label: "Block 2", fill: "#d3b8ff", note: "seq B" },
    { id: 3, label: "Block 3", fill: "#ffffff", note: "free" },
    { id: 4, label: "Block 4", fill: "#ffffff", note: "free" },
    { id: 5, label: "Block 5", fill: "#ffffff", note: "free" },
  ];
  const BW = 88;
  const BH = 54;
  const GAP = 10;
  const PAD = 18;
  const W = N_BLOCKS_POOL * (BW + GAP) - GAP + PAD * 2 + 4;
  const H = 224;

  return (
    <div>
      <svg
        role="img"
        aria-label="Paged K/V: a shared block pool with per-sequence block tables"
        viewBox={`0 0 ${W} ${H}`}
        style={{
          display: "block",
          margin: "0 auto",
          width: "100%",
          maxWidth: W,
          height: "auto",
        }}
      >
        <defs>
          <marker
            id="kvArrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="5"
            markerHeight="5"
            orient="auto"
          >
            <path d="M0 0 L10 5 L0 10 z" fill="var(--diag-ink)" />
          </marker>
        </defs>

        <text
          x={W / 2}
          y={18}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={11.5}
          fontWeight={700}
          fill="var(--diag-ink)"
        >
          Shared block pool: {BLOCK_SIZE} tokens/block
        </text>
        {blocks.map((b, i) => {
          const x = PAD + i * (BW + GAP);
          return (
            <g key={b.id}>
              <rect
                x={x + 3}
                y={28 + 3}
                width={BW}
                height={BH}
                rx={7}
                fill="#111111"
              />
              <rect
                x={x}
                y={28}
                width={BW}
                height={BH}
                rx={7}
                fill={b.fill}
                stroke="#111111"
                strokeWidth={2.2}
              />
              <text
                x={x + BW / 2}
                y={28 + BH / 2 - 5}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10.5}
                fontWeight={700}
                fill="#111111"
              >
                {b.label}
              </text>
              <text
                x={x + BW / 2}
                y={28 + BH / 2 + 11}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fill="#222222"
              >
                {b.note}
              </text>
            </g>
          );
        })}

        {/* Seq A block table */}
        <text
          x={PAD + 14}
          y={128}
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="var(--diag-ink)"
        >
          Seq A table:
        </text>
        {[0, 1].map((physBlock, i) => {
          const x = PAD + 116 + i * 80;
          const targetX = PAD + physBlock * (BW + GAP) + BW / 2;
          return (
            <g key={physBlock}>
              <line
                x1={x + 34}
                y1={109}
                x2={targetX}
                y2={28 + BH + 5}
                stroke="var(--diag-ink)"
                strokeWidth={1.8}
                strokeDasharray="4 3"
                markerEnd="url(#kvArrow)"
              />
              <rect
                x={x + 2.5}
                y={110 + 2.5}
                width={68}
                height={28}
                rx={5}
                fill="#111111"
              />
              <rect
                x={x}
                y={110}
                width={68}
                height={28}
                rx={5}
                fill="#ffe066"
                stroke="#111111"
                strokeWidth={2}
              />
              <text
                x={x + 34}
                y={128}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10}
                fontWeight={700}
                fill="#111111"
              >
                -&gt; blk {physBlock}
              </text>
            </g>
          );
        })}

        {/* Seq B block table */}
        <text
          x={PAD + 14}
          y={184}
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="var(--diag-ink)"
        >
          Seq B table:
        </text>
        {[0, 2].map((physBlock, i) => {
          const x = PAD + 116 + i * 80;
          const targetX = PAD + physBlock * (BW + GAP) + BW / 2;
          return (
            <g key={physBlock}>
              <line
                x1={x + 34}
                y1={165}
                x2={targetX}
                y2={28 + BH + 5}
                stroke="var(--diag-ink)"
                strokeWidth={1.8}
                strokeDasharray="4 3"
                markerEnd="url(#kvArrow)"
              />
              <rect
                x={x + 2.5}
                y={166 + 2.5}
                width={68}
                height={28}
                rx={5}
                fill="#111111"
              />
              <rect
                x={x}
                y={166}
                width={68}
                height={28}
                rx={5}
                fill="#ffe066"
                stroke="#111111"
                strokeWidth={2}
              />
              <text
                x={x + 34}
                y={184}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10}
                fontWeight={700}
                fill="#111111"
              >
                -&gt; blk {physBlock}
              </text>
            </g>
          );
        })}

        {/* Shared prefix badge */}
        <rect
          x={PAD + 306 + 2.5}
          y={140 + 2.5}
          width={254}
          height={46}
          rx={7}
          fill="#111111"
        />
        <rect
          x={PAD + 306}
          y={140}
          width={254}
          height={46}
          rx={7}
          fill="#c4f1a4"
          stroke="#111111"
          strokeWidth={2}
        />
        <text
          x={PAD + 433}
          y={160}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="#111111"
        >
          Block 0 shared across Seq A &amp; B
        </text>
        <text
          x={PAD + 433}
          y={176}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={9.5}
          fill="#222222"
        >
          zero duplicate prefix KV memory
        </text>
      </svg>

      <div className={styles.diagramFooter}>
        Freed blocks return to the pool immediately, so memory scales with
        actual usage.
      </div>
    </div>
  );
}
