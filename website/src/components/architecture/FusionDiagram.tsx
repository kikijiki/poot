import React, { useState } from "react";
import styles from "./architecture.module.css";

// Shows the same 9-eqn attention softmax subgraph in two states:
// unfused (individual dispatch per eqn) vs fused (one flash-attention dispatch).

type View = "unfused" | "fused";

type Group = "none" | "pointwise" | "reduction" | "flash";

type NodeSpec = {
  id: string;
  label: string;
  sublabel: string;
  col: number; // 0-based
  row: number; // 0-based
  group: Group;
};

const NODES: NodeSpec[] = [
  { id: "qk", label: "MatMul", sublabel: "Q @ K^T", col: 1, row: 0, group: "none" },
  { id: "scale", label: "Mul", sublabel: "* 1/sqrt(D)", col: 1, row: 1, group: "pointwise" },
  { id: "mask", label: "Add", sublabel: "+ causal mask", col: 1, row: 2, group: "pointwise" },
  { id: "rmax", label: "Reduce Max", sublabel: "axis=-1", col: 0, row: 3, group: "reduction" },
  { id: "sub", label: "Sub", sublabel: "x - max", col: 1, row: 3, group: "reduction" },
  { id: "exp", label: "Exp", sublabel: "e^x", col: 1, row: 4, group: "reduction" },
  { id: "rsum", label: "Reduce Sum", sublabel: "axis=-1", col: 0, row: 4, group: "reduction" },
  { id: "div", label: "Div", sublabel: "p = e/sum(e)", col: 1, row: 5, group: "reduction" },
  { id: "pv", label: "MatMul", sublabel: "p @ V", col: 1, row: 6, group: "none" },
];

type Edge = { from: string; to: string };
const EDGES: Edge[] = [
  { from: "qk", to: "scale" },
  { from: "scale", to: "mask" },
  { from: "mask", to: "rmax" },
  { from: "mask", to: "sub" },
  { from: "rmax", to: "sub" },
  { from: "sub", to: "exp" },
  { from: "exp", to: "rsum" },
  { from: "exp", to: "div" },
  { from: "rsum", to: "div" },
  { from: "div", to: "pv" },
];

const GROUP_FILL: Record<Group, string> = {
  none: "#ffffff",
  pointwise: "#9be7ff",
  reduction: "#ffe066",
  flash: "#c4f1a4",
};

const FONT = "var(--ifm-font-family-monospace)";
const CELL_W = 148;
const CELL_H = 52;
const GAP_X = 28;
const GAP_Y = 20;
const PAD = 14;
const COLS = 2;
const ROWS = 7;
const SVG_W = COLS * CELL_W + (COLS - 1) * GAP_X + PAD * 2 + 4;
const SVG_H = ROWS * CELL_H + (ROWS - 1) * GAP_Y + PAD * 2 + 4;

function nodeX(col: number) {
  return PAD + col * (CELL_W + GAP_X);
}
function nodeY(row: number) {
  return PAD + row * (CELL_H + GAP_Y);
}

export default function FusionDiagram(): React.ReactElement {
  const [view, setView] = useState<View>("unfused");
  const [hovered, setHovered] = useState<string | null>(null);
  const nodeMap = Object.fromEntries(NODES.map((n) => [n.id, n]));
  const isFused = view === "fused";

  const FUSED_W = 264;
  const FUSED_H = 114;
  const FUSED_SVG_H = 148;
  const fusedX = (SVG_W - FUSED_W) / 2 - 2;
  const fusedY = 16;

  return (
    <div className={styles.diagramCard}>
      <div className={styles.controlRow}>
        <button
          type="button"
          className={`${styles.neoBtn} ${view === "unfused" ? styles.neoBtnActiveRed : ""}`}
          onClick={() => setView("unfused")}
        >
          Unfused: {NODES.length} dispatches
        </button>
        <button
          type="button"
          className={`${styles.neoBtn} ${view === "fused" ? styles.neoBtnActiveBlue : ""}`}
          onClick={() => setView("fused")}
        >
          Fused: 1 dispatch
        </button>
      </div>

      {!isFused ? (
        <div>
          <div className={styles.diagramHeaderCenter}>
            <div className={styles.diagramSubtitle}>
              9 primitive eqns -&gt; 9 separate kernel dispatches (hover to highlight)
            </div>
          </div>
          <svg
            role="img"
            aria-label="The attention subgraph unfused: nine primitive eqns, nine dispatches"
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
                id="fusionArrow"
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
            {EDGES.map((e) => {
              const a = nodeMap[e.from];
              const b = nodeMap[e.to];
              if (!a || !b) return null;
              const active = hovered === e.from || hovered === e.to;
              let x1: number;
              let y1: number;
              let x2: number;
              let y2: number;
              if (a.row === b.row && a.col < b.col) {
                x1 = nodeX(a.col) + CELL_W + 4;
                y1 = nodeY(a.row) + CELL_H / 2;
                x2 = nodeX(b.col) - 3;
                y2 = nodeY(b.row) + CELL_H / 2;
              } else if (a.row === b.row && a.col > b.col) {
                x1 = nodeX(a.col);
                y1 = nodeY(a.row) + CELL_H / 2;
                x2 = nodeX(b.col) + CELL_W + 6;
                y2 = nodeY(b.row) + CELL_H / 2;
              } else {
                x1 = nodeX(a.col) + CELL_W / 2;
                y1 = nodeY(a.row) + CELL_H + 4;
                x2 = nodeX(b.col) + CELL_W / 2;
                y2 = nodeY(b.row) - 3;
              }
              return (
                <line
                  key={`${e.from}-${e.to}`}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="var(--diag-ink)"
                  strokeWidth={active ? 3 : 2}
                  markerEnd="url(#fusionArrow)"
                />
              );
            })}
            {NODES.map((n) => {
              const active = hovered === n.id;
              const x = nodeX(n.col) - (active ? 1 : 0);
              const y = nodeY(n.row) - (active ? 1 : 0);
              const sh = active ? 5 : 4;
              return (
                <g
                  key={n.id}
                  onMouseEnter={() => setHovered(n.id)}
                  onMouseLeave={() => setHovered(null)}
                  style={{ cursor: "default" }}
                >
                  <rect
                    x={nodeX(n.col) + sh}
                    y={nodeY(n.row) + sh}
                    width={CELL_W}
                    height={CELL_H}
                    rx={8}
                    fill="#111111"
                  />
                  <rect
                    x={x}
                    y={y}
                    width={CELL_W}
                    height={CELL_H}
                    rx={8}
                    fill={GROUP_FILL[n.group]}
                    stroke="#111111"
                    strokeWidth={2.5}
                  />
                  <text
                    x={x + CELL_W / 2}
                    y={y + CELL_H / 2 - 6}
                    textAnchor="middle"
                    fontFamily={FONT}
                    fontSize={12.5}
                    fontWeight={700}
                    fill="#111111"
                  >
                    {n.label}
                  </text>
                  <text
                    x={x + CELL_W / 2}
                    y={y + CELL_H / 2 + 11}
                    textAnchor="middle"
                    fontFamily={FONT}
                    fontSize={10.5}
                    fill="#222222"
                  >
                    {n.sublabel}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className={styles.legend}>
            <span className={styles.legendItem}>
              <span className={`${styles.legendSwatch} ${styles.fillGrey}`} />
              Stand-alone (MatMul boundary)
            </span>
            <span className={styles.legendItem}>
              <span className={`${styles.legendSwatch} ${styles.fillTeal}`} />
              Pointwise chain -&gt; fuses with reduction
            </span>
            <span className={styles.legendItem}>
              <span className={`${styles.legendSwatch} ${styles.fillAmber}`} />
              Reduction-rooted region
            </span>
          </div>
        </div>
      ) : (
        <div>
          <div className={styles.diagramHeaderCenter}>
            <div className={styles.diagramSubtitle}>
              After compile&apos;s flash-attention rewrite: both matmuls, scale, mask, and softmax -&gt; one fused dispatch
            </div>
          </div>
          <svg
            role="img"
            aria-label="The attention subgraph fused: one flash attention eqn, one dispatch"
            viewBox={`0 0 ${SVG_W} ${FUSED_SVG_H}`}
            style={{
              display: "block",
              margin: "0 auto",
              width: "100%",
              maxWidth: SVG_W,
              height: "auto",
            }}
          >
            <rect
              x={fusedX + 5}
              y={fusedY + 5}
              width={FUSED_W}
              height={FUSED_H}
              rx={10}
              fill="#111111"
            />
            <rect
              x={fusedX}
              y={fusedY}
              width={FUSED_W}
              height={FUSED_H}
              rx={10}
              fill={GROUP_FILL.flash}
              stroke="#111111"
              strokeWidth={2.5}
            />
            <text
              x={fusedX + FUSED_W / 2}
              y={fusedY + 40}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={13.5}
              fontWeight={700}
              fill="#111111"
            >
              FlashAttention dispatch
            </text>
            <text
              x={fusedX + FUSED_W / 2}
              y={fusedY + 64}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={11}
              fill="#222222"
            >
              one eqn, one dispatch
            </text>
            <text
              x={fusedX + FUSED_W / 2}
              y={fusedY + 88}
              textAnchor="middle"
              fontFamily={FONT}
              fontSize={10.5}
              fontWeight={700}
              fill="#111111"
            >
              replaces 9 primitive eqns
            </text>
          </svg>
          <div className={styles.diagramFooter}>
            The planner chooses the kernel for this one op: a synthesized region
            kernel within the LDS head-dim cap; a softcapped prefill uses the
            imported <code>#[kernel]</code> flash kernel.
          </div>
        </div>
      )}
    </div>
  );
}
