import React from "react";
import Link from "@docusaurus/Link";
import styles from "./architecture.module.css";

type Tone = "teal" | "blue" | "purple" | "amber" | "red" | "grey";

type Layer = {
  label: string;
  sublabel: string;
  tone: Tone;
};

const BRANCHES: Layer[] = [
  { label: "wgpu", sublabel: "llc -> SPIR-V -> shader module", tone: "purple" },
  { label: "Raw Vulkan", sublabel: "llc -> SPIR-V -> ash pipeline", tone: "purple" },
  { label: "PTX", sublabel: "llc -> PTX -> cudarc JIT", tone: "amber" },
  { label: "ROCm", sublabel: "clang -> HSACO -> HSA queue", tone: "red" },
];

const TONE_CLASS: Record<Tone, string> = {
  teal: styles.fillTeal,
  blue: styles.fillBlue,
  purple: styles.fillPurple,
  amber: styles.fillAmber,
  red: styles.fillRed,
  grey: styles.fillGrey,
};

function Box({ layer, href }: { layer: Layer; href?: string }) {
  if (href) {
    return (
      <Link to={href} className={`${styles.layerBox} ${TONE_CLASS[layer.tone]}`}>
        <span className={styles.layerLabel}>{layer.label}</span>
        <span className={styles.layerSublabel}>{layer.sublabel}</span>
      </Link>
    );
  }
  return (
    <div
      className={`${styles.layerBox} ${styles.layerBoxStatic} ${TONE_CLASS[layer.tone]}`}
    >
      <span className={styles.layerLabel}>{layer.label}</span>
      <span className={styles.layerSublabel}>{layer.sublabel}</span>
    </div>
  );
}

export default function BackendDiagram(): React.ReactElement {
  return (
    <div className={styles.diagramCard}>
      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramTitle}>From kernel IR to each backend</div>
        <div className={styles.diagramSubtitle}>
          One shared LLVM emitter, four target toolchains, one Engine
        </div>
      </div>
      <div className={styles.pipeline}>
        <Box
          layer={{
            label: "Kernel IR",
            sublabel: "one source for every backend",
            tone: "blue",
          }}
          href="/docs/architecture/kernel-import"
        />
        <div className={styles.arrow} />
        <Box
          layer={{
            label: "poot-codegen",
            sublabel: "LLVM IR, per-target address spaces and intrinsics",
            tone: "grey",
          }}
        />
        <div className={styles.arrow} />
        <div className={styles.forkRow}>
          {BRANCHES.map((b) => (
            <div key={b.label} className={styles.forkBranch}>
              <Box layer={b} />
            </div>
          ))}
        </div>
        <div className={styles.arrow} />
        <Box
          layer={{
            label: "Executor",
            sublabel: "one Engine over a per-backend Device",
            tone: "teal",
          }}
          href="/docs/architecture/execution"
        />
      </div>
    </div>
  );
}
