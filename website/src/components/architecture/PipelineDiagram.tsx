import React, { useState } from "react";
import Link from "@docusaurus/Link";
import styles from "./architecture.module.css";

type Layer = {
  id: string;
  label: string;
  sublabel?: string;
  href?: string;
  color: "model" | "ir" | "compile" | "runtime";
};

type Fork = { fork: Layer[] };

type Step = Layer | Fork;

const STEPS: Step[] = [
  {
    id: "model",
    label: "Model definition",
    sublabel: "Rust tracer fns over Builder + ops::*",
    href: "/docs/architecture/tracing",
    color: "model",
  },
  {
    id: "tracer",
    label: "Builder",
    sublabel: "records SSA eqns into graph",
    href: "/docs/architecture/tracing",
    color: "model",
  },
  {
    id: "graph",
    label: "Graph IR",
    sublabel: "flat SSA of primitive eqns",
    href: "/docs/architecture/graph-ir",
    color: "ir",
  },
  {
    id: "optimize",
    label: "compile(graph, target, options)",
    sublabel: "passes, packed claims, legalization, planning",
    href: "/docs/architecture/fusion",
    color: "ir",
  },
  {
    id: "plan",
    label: "Program",
    sublabel: "equation plans, storage, slots and numerics",
    href: "/docs/architecture/fusion",
    color: "ir",
  },
  {
    fork: [
      {
        id: "pootc",
        label: "pootc",
        sublabel: "#[kernel] fn -> Stable MIR -> kernel IR",
        href: "/docs/architecture/kernel-import",
        color: "compile",
      },
      {
        id: "kernelgen",
        label: "poot-kernelgen",
        sublabel: "kernel IR synthesized from shapes",
        href: "/docs/architecture/fusion",
        color: "compile",
      },
    ],
  },
  {
    id: "codegen",
    label: "poot-codegen",
    sublabel: "kernel IR -> LLVM IR (one shared emitter)",
    href: "/docs/architecture/backends",
    color: "compile",
  },
  {
    fork: [
      {
        id: "spirv",
        label: "SPIR-V",
        sublabel: "llc, wgpu / raw Vulkan (ash)",
        href: "/docs/architecture/backends",
        color: "runtime",
      },
      {
        id: "ptx",
        label: "PTX",
        sublabel: "llc, cudarc / CUDA graph",
        href: "/docs/architecture/backends",
        color: "runtime",
      },
      {
        id: "rocm",
        label: "HSACO",
        sublabel: "ROCm clang, raw HSA / AQL",
        href: "/docs/architecture/backends",
        color: "runtime",
      },
    ],
  },
  {
    id: "executor",
    label: "Backend executors",
    sublabel: "one Engine over a per-backend Device: native replay or cached encoding",
    href: "/docs/architecture/execution",
    color: "runtime",
  },
];

function isFork(step: Step): step is Fork {
  return "fork" in step;
}

const COLOR_CLASS: Record<Layer["color"], string> = {
  model: styles.fillTeal,
  ir: styles.fillBlue,
  compile: styles.fillPurple,
  runtime: styles.fillAmber,
};

function LayerBox({
  layer,
  active,
  onHover,
}: {
  layer: Layer;
  active: boolean;
  onHover: (id: string | null) => void;
}) {
  return (
    <Link
      to={layer.href ?? "/docs/architecture"}
      className={`${styles.layerBox} ${COLOR_CLASS[layer.color]} ${active ? styles.layerBoxActive : ""}`}
      onMouseEnter={() => onHover(layer.id)}
      onMouseLeave={() => onHover(null)}
    >
      <span className={styles.layerLabel}>{layer.label}</span>
      {layer.sublabel && (
        <span className={styles.layerSublabel}>{layer.sublabel}</span>
      )}
    </Link>
  );
}

export default function PipelineDiagram(): React.ReactElement {
  const [activeId, setActiveId] = useState<string | null>(null);

  return (
    <div className={styles.diagramCard}>
      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramTitle}>
          Full compilation and execution pipeline
        </div>
        <div className={styles.diagramSubtitle}>
          Click any stage to open its architecture chapter
        </div>
      </div>
      <div className={styles.pipeline}>
        {STEPS.map((step, i) => {
          if (isFork(step)) {
            return (
              <React.Fragment key={step.fork[0].id}>
                <div className={styles.arrow} />
                <div className={styles.forkRow}>
                  {step.fork.map((layer) => (
                    <div key={layer.id} className={styles.forkBranch}>
                      <LayerBox
                        layer={layer}
                        active={activeId === layer.id}
                        onHover={setActiveId}
                      />
                    </div>
                  ))}
                </div>
              </React.Fragment>
            );
          }
          return (
            <React.Fragment key={step.id}>
              {i > 0 && <div className={styles.arrow} />}
              <LayerBox
                layer={step}
                active={activeId === step.id}
                onHover={setActiveId}
              />
            </React.Fragment>
          );
        })}
      </div>
      <div className={styles.legend}>
        <span className={styles.legendItem}>
          <span className={`${styles.legendSwatch} ${styles.fillTeal}`} />
          Model
        </span>
        <span className={styles.legendItem}>
          <span className={`${styles.legendSwatch} ${styles.fillBlue}`} />
          IR &amp; transforms
        </span>
        <span className={styles.legendItem}>
          <span className={`${styles.legendSwatch} ${styles.fillPurple}`} />
          Codegen
        </span>
        <span className={styles.legendItem}>
          <span className={`${styles.legendSwatch} ${styles.fillAmber}`} />
          Runtime
        </span>
      </div>
    </div>
  );
}
