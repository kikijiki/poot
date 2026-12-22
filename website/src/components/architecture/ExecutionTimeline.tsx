import React, { useState } from "react";
import styles from "./architecture.module.css";

type Strategy = {
  id: string;
  label: string;
  description: string;
  dispatches: number;
  hostCalls: number;
  fill: string;
  activeBtnClass: string;
};

const STRATEGIES: Strategy[] = [
  {
    id: "naive",
    label: "Naive",
    description:
      "One dispatch per primitive eqn, per token: over a thousand for a 24-layer decoder (illustrative count).",
    dispatches: 1400,
    hostCalls: 1400,
    fill: "var(--diag-fill-rose)",
    activeBtnClass: styles.neoBtnActiveRed,
  },
  {
    id: "fused",
    label: "Fused",
    description:
      "Pointwise, reduction, and flash-attention fusion: tens of dispatches (illustrative count).",
    dispatches: 80,
    hostCalls: 80,
    fill: "var(--diag-fill-amber)",
    activeBtnClass: styles.neoBtnActive,
  },
  {
    id: "captured",
    label: "Native replay",
    description:
      "Illustrative native replay: one graph launch for the recorded dispatch sequence on PTX. ROCm replays AQL packets; raw Vulkan resubmits recorded command buffers, one fence wait per submission; wgpu re-encodes cached dispatches and may split submissions. Full token steps also update inputs and read outputs.",
    dispatches: 80,
    hostCalls: 1,
    fill: "var(--diag-fill-green)",
    activeBtnClass: styles.neoBtnActiveBlue,
  },
];

const MAX_DISPATCHES = 1400;

export default function ExecutionTimeline(): React.ReactElement {
  const [active, setActive] = useState<string>("captured");
  const strategy = STRATEGIES.find((s) => s.id === active)!;
  const dispatchPct = (strategy.dispatches / MAX_DISPATCHES) * 100;
  const hostCallPct = (strategy.hostCalls / MAX_DISPATCHES) * 100;

  return (
    <div className={styles.diagramCard}>
      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramTitle}>
          Decode dispatch and host-call budget
        </div>
      </div>

      <div className={styles.controlRow}>
        {STRATEGIES.map((s) => (
          <button
            key={s.id}
            type="button"
            className={`${styles.neoBtn} ${active === s.id ? s.activeBtnClass : ""}`}
            onClick={() => setActive(s.id)}
          >
            {s.label}
          </button>
        ))}
      </div>

      <div className={styles.timelinePanel}>
        <div className={styles.timelineDesc}>{strategy.description}</div>
        <div className={styles.timelineRow}>
          <span className={styles.timelineMetaLabel}>Dispatches per token</span>
          <div className={styles.timelineBar}>
            <div
              className={styles.timelineBarFill}
              style={{
                width: `${dispatchPct}%`,
                background: strategy.fill,
                borderRight: dispatchPct >= 99.5 ? "none" : undefined,
              }}
            />
          </div>
          <span className={styles.timelineMetaValue}>
            {strategy.dispatches.toLocaleString()}
          </span>
        </div>
        <div className={styles.timelineRow} style={{ marginBottom: 0 }}>
          <span className={styles.timelineMetaLabel}>
            Dispatch or replay calls
          </span>
          <div className={styles.timelineBar}>
            <div
              className={styles.timelineBarFill}
              style={{
                width: `${hostCallPct}%`,
                background: strategy.fill,
                minWidth: strategy.hostCalls <= 10 ? 8 : undefined,
                borderRight: hostCallPct >= 99.5 ? "none" : undefined,
              }}
            />
          </div>
          <span className={styles.timelineMetaValue}>
            {strategy.hostCalls.toLocaleString()}
          </span>
        </div>
      </div>

      <div className={styles.diagramFooter}>
        Counts are illustrative and exclude slot writes, sampling and readback.{" "}
        <code>poot_graph_ir::analysis::dispatch_count</code> estimates graph
        dispatches, not host calls or token latency.
      </div>
    </div>
  );
}
