import React, { useState } from "react";
import styles from "./architecture.module.css";

type Category = "matmul" | "reduce" | "elemwise" | "io";

type NodeDef = {
  id: string;
  label: string;
  shape: string;
  category: Category;
  x: number;
  y: number;
};

type Edge = { from: string; to: string };

// A small slice of a decode attention step: Q@K^T -> scale -> +mask -> softmax -> @V
const NODES: NodeDef[] = [
  { id: "q", label: "q", shape: "[H,D]", category: "io", x: 76, y: 18 },
  { id: "k", label: "k_cache", shape: "[H,cap,D]", category: "io", x: 276, y: 18 },
  { id: "v", label: "v_cache", shape: "[H,cap,D]", category: "io", x: 476, y: 18 },
  { id: "qk", label: "MatMul", shape: "[H,cap]", category: "matmul", x: 176, y: 128 },
  { id: "mask", label: "causal_mask", shape: "[cap]", category: "io", x: 376, y: 128 },
  { id: "scale", label: "Mul / sqrt(D)", shape: "[H,cap]", category: "elemwise", x: 176, y: 232 },
  { id: "masked", label: "Add mask", shape: "[H,cap]", category: "elemwise", x: 276, y: 336 },
  { id: "rmax", label: "Reduce Max", shape: "[H,1]", category: "reduce", x: 76, y: 444 },
  { id: "sub", label: "Sub", shape: "[H,cap]", category: "elemwise", x: 276, y: 444 },
  { id: "rsum", label: "Reduce Sum", shape: "[H,1]", category: "reduce", x: 76, y: 548 },
  { id: "exp", label: "Exp", shape: "[H,cap]", category: "elemwise", x: 276, y: 548 },
  { id: "div", label: "Div", shape: "[H,cap]", category: "elemwise", x: 276, y: 652 },
  { id: "out", label: "MatMul", shape: "[H,D]", category: "matmul", x: 376, y: 746 },
];

const EDGES: Edge[] = [
  { from: "q", to: "qk" },
  { from: "k", to: "qk" },
  { from: "qk", to: "scale" },
  { from: "scale", to: "masked" },
  { from: "mask", to: "masked" },
  { from: "masked", to: "rmax" },
  { from: "masked", to: "sub" },
  { from: "rmax", to: "sub" },
  { from: "sub", to: "exp" },
  { from: "exp", to: "rsum" },
  { from: "exp", to: "div" },
  { from: "rsum", to: "div" },
  { from: "div", to: "out" },
  { from: "v", to: "out" },
];

const CAT_STYLE: Record<Category, { fill: string; stroke: string }> = {
  matmul: { fill: "var(--diag-green-bg)", stroke: "var(--diag-green-border)" },
  reduce: { fill: "var(--diag-amber-bg)", stroke: "var(--diag-amber-border)" },
  elemwise: { fill: "var(--diag-teal-bg)", stroke: "var(--diag-teal-border)" },
  io: { fill: "var(--diag-neutral-bg)", stroke: "var(--diag-neutral-border)" },
};

const CAT_SWATCH: Record<Category, string> = {
  io: styles.fillGrey,
  matmul: styles.fillBlue,
  elemwise: styles.fillTeal,
  reduce: styles.fillAmber,
};

const CAT_LABEL: Record<Category, string> = {
  io: "Input / const",
  matmul: "MatMul",
  elemwise: "Elementwise",
  reduce: "Reduction",
};

const FONT = "var(--ifm-font-family-monospace)";
const W = 138;
const H = 44;
const R = 8;
const SVG_W = 636;
const SVG_H = 808;

export default function GraphDagDiagram(): React.ReactElement {
  const [hovered, setHovered] = useState<string | null>(null);
  const nodeMap = Object.fromEntries(NODES.map((n) => [n.id, n]));

  return (
    <div className={styles.diagramCard}>
      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramTitle}>
          Decode attention dataflow subgraph
        </div>
        <div className={styles.diagramSubtitle}>
          Primitive SSA eqns as nodes, typed tensor values as edges (hover a
          node to highlight)
        </div>
      </div>

      <svg
        role="img"
        aria-label="Example dataflow graph: eqns as nodes, values as edges"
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
            id="dagArrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="5.5"
            markerHeight="5.5"
            orient="auto"
          >
            <path d="M0 0 L10 5 L0 10 z" fill="var(--diag-line)" />
          </marker>
        </defs>

        {/* Edges */}
        {EDGES.map((e) => {
          const a = nodeMap[e.from];
          const b = nodeMap[e.to];
          if (!a || !b) return null;
          const active = hovered === e.from || hovered === e.to;
          let x1: number;
          let y1: number;
          let x2: number;
          let y2: number;
          if (a.y === b.y && a.x < b.x) {
            x1 = a.x + W + 4;
            y1 = a.y + H / 2;
            x2 = b.x - 3;
            y2 = b.y + H / 2;
          } else if (a.y === b.y && a.x > b.x) {
            x1 = a.x;
            y1 = a.y + H / 2;
            x2 = b.x + W + 6;
            y2 = b.y + H / 2;
          } else {
            x1 = a.x + W / 2;
            y1 = a.y + H + 4;
            x2 = b.x + W / 2;
            y2 = b.y - 3;
          }
          return (
            <line
              key={`${e.from}-${e.to}`}
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke="var(--diag-line)"
              strokeWidth={active ? 2.5 : 1.75}
              markerEnd="url(#dagArrow)"
            />
          );
        })}

        {/* Nodes */}
        {NODES.map((n) => {
          const active = hovered === n.id;
          const dy = active ? -1 : 0;
          const tone = CAT_STYLE[n.category];
          return (
            <g
              key={n.id}
              onMouseEnter={() => setHovered(n.id)}
              onMouseLeave={() => setHovered(null)}
              style={{ cursor: "default" }}
            >
              <rect
                x={n.x}
                y={n.y + dy}
                width={W}
                height={H}
                rx={R}
                fill={tone.fill}
                stroke={tone.stroke}
                strokeWidth={active ? 2.4 : 1.6}
              />
              <text
                x={n.x + W / 2}
                y={n.y + dy + H / 2 - 5}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={12}
                fontWeight={700}
                fill="var(--diag-text)"
              >
                {n.label}
              </text>
              <text
                x={n.x + W / 2}
                y={n.y + dy + H / 2 + 11}
                textAnchor="middle"
                fontFamily={FONT}
                fontSize={10.5}
                fill="var(--diag-text-sub)"
              >
                {n.shape}
              </text>
            </g>
          );
        })}
      </svg>

      <div className={styles.legend}>
        {(["io", "matmul", "elemwise", "reduce"] as Category[]).map((cat) => (
          <span key={cat} className={styles.legendItem}>
            <span className={`${styles.legendSwatch} ${CAT_SWATCH[cat]}`} />
            {CAT_LABEL[cat]}
          </span>
        ))}
      </div>
    </div>
  );
}
