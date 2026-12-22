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
          fill="var(--diag-text)"
        >
          K/V allocation: cap = {MAX_SEQ} positions (pre-allocated)
        </text>
        {Array.from({ length: MAX_SEQ }).map((_, i) => {
          const x = PAD_X + i * STEP;
          const filled = i < ACTUAL_TOKENS;
          return (
            <g key={i}>
              <rect
                x={x}
                y={28}
                width={CELL_W}
                height={CELL_H}
                rx={5}
                fill={filled ? "var(--diag-teal-bg)" : "var(--diag-panel)"}
                stroke={filled ? "var(--diag-teal-border)" : "var(--diag-border-strong)"}
                strokeWidth={1.6}
              />
              {filled && (
                <text
                  x={x + CELL_W / 2}
                  y={28 + CELL_H / 2 + 4}
                  textAnchor="middle"
                  fontFamily={FONT}
                  fontSize={10.5}
                  fontWeight={700}
                  fill="var(--diag-text)"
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
          stroke="var(--diag-teal-border)"
          strokeWidth={2}
        />
        <line
          x1={emptyStart}
          y1={70}
          x2={totalEnd}
          y2={70}
          stroke="var(--diag-text-muted)"
          strokeWidth={1.6}
          strokeDasharray="4 3"
        />
        <text
          x={(PAD_X + filledEnd) / 2}
          y={85}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="var(--diag-text)"
        >
          {ACTUAL_TOKENS} filled
        </text>
        <text
          x={(emptyStart + totalEnd) / 2}
          y={85}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10.5}
          fill="var(--diag-text-muted)"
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
          fill="var(--diag-text)"
        >
          Additive mask: positions past pos receive -inf before softmax
        </text>
        {Array.from({ length: MAX_SEQ }).map((_, i) => {
          const x = PAD_X + i * STEP;
          const valid = i < ACTUAL_TOKENS;
          return (
            <g key={i}>
              <rect
                x={x}
                y={122}
                width={CELL_W}
                height={CELL_H}
                rx={5}
                fill={valid ? "var(--diag-green-bg)" : "var(--diag-rose-bg)"}
                stroke={valid ? "var(--diag-green-border)" : "var(--diag-rose-border)"}
                strokeWidth={1.6}
              />
              <text
                x={x + CELL_W / 2}
                y={122 + CELL_H / 2 + 4}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fontWeight={700}
                fill="var(--diag-text)"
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
    { id: 0, label: "Block 0", fill: "var(--diag-green-bg)", stroke: "var(--diag-green-border)", note: "shared prefix" },
    { id: 1, label: "Block 1", fill: "var(--diag-teal-bg)", stroke: "var(--diag-teal-border)", note: "seq A" },
    { id: 2, label: "Block 2", fill: "var(--diag-purple-bg)", stroke: "var(--diag-purple-border)", note: "seq B" },
    { id: 3, label: "Block 3", fill: "var(--diag-panel)", stroke: "var(--diag-border-strong)", note: "free" },
    { id: 4, label: "Block 4", fill: "var(--diag-panel)", stroke: "var(--diag-border-strong)", note: "free" },
    { id: 5, label: "Block 5", fill: "var(--diag-panel)", stroke: "var(--diag-border-strong)", note: "free" },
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
            <path d="M0 0 L10 5 L0 10 z" fill="var(--diag-line)" />
          </marker>
        </defs>

        <text
          x={W / 2}
          y={18}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={11.5}
          fontWeight={700}
          fill="var(--diag-text)"
        >
          Shared block pool: {BLOCK_SIZE} tokens/block
        </text>
        {blocks.map((b, i) => {
          const x = PAD + i * (BW + GAP);
          return (
            <g key={b.id}>
              <rect
                x={x}
                y={28}
                width={BW}
                height={BH}
                rx={7}
                fill={b.fill}
                stroke={b.stroke}
                strokeWidth={1.6}
              />
              <text
                x={x + BW / 2}
                y={28 + BH / 2 - 5}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10.5}
                fontWeight={700}
                fill="var(--diag-text)"
              >
                {b.label}
              </text>
              <text
                x={x + BW / 2}
                y={28 + BH / 2 + 11}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={9.5}
                fill="var(--diag-text-sub)"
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
          fill="var(--diag-text)"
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
                stroke="var(--diag-line)"
                strokeWidth={1.6}
                strokeDasharray="4 3"
                markerEnd="url(#kvArrow)"
              />
              <rect
                x={x}
                y={110}
                width={68}
                height={28}
                rx={5}
                fill="var(--diag-amber-bg)"
                stroke="var(--diag-amber-border)"
                strokeWidth={1.6}
              />
              <text
                x={x + 34}
                y={128}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10}
                fontWeight={700}
                fill="var(--diag-text)"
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
          fill="var(--diag-text)"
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
                stroke="var(--diag-line)"
                strokeWidth={1.6}
                strokeDasharray="4 3"
                markerEnd="url(#kvArrow)"
              />
              <rect
                x={x}
                y={166}
                width={68}
                height={28}
                rx={5}
                fill="var(--diag-amber-bg)"
                stroke="var(--diag-amber-border)"
                strokeWidth={1.6}
              />
              <text
                x={x + 34}
                y={184}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10}
                fontWeight={700}
                fill="var(--diag-text)"
              >
                -&gt; blk {physBlock}
              </text>
            </g>
          );
        })}

        {/* Shared prefix badge */}
        <rect
          x={PAD + 306}
          y={140}
          width={254}
          height={46}
          rx={7}
          fill="var(--diag-green-bg)"
          stroke="var(--diag-green-border)"
          strokeWidth={1.6}
        />
        <text
          x={PAD + 433}
          y={160}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={10.5}
          fontWeight={700}
          fill="var(--diag-text)"
        >
          Block 0 shared across Seq A &amp; B
        </text>
        <text
          x={PAD + 433}
          y={176}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={9.5}
          fill="var(--diag-text-sub)"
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
