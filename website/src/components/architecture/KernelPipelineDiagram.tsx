import React, { useState } from "react";
import CodeBlock from "@theme/CodeBlock";
import styles from "./architecture.module.css";

type StepDef = {
  title: string;
  artifact: string;
  code: string;
  lang: "rust" | "json" | "llvm" | "nasm" | "text";
  note: string;
};

const STEPS: StepDef[] = [
  {
    title: "1. Rust source",
    artifact: "add.rs (a #[kernel] fn, simplified)",
    lang: "rust",
    code: `#[kernel]
pub fn elementwise_add(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let i = thread_index_x();
    if i < out.len() {
        out[i] = a[i] + b[i];
    }
}`,
    note: "Full Rust: type-checked and borrow-checked by rustc.",
  },
  {
    title: "2. Stable MIR import",
    artifact: "pootc -> kernel IR (in memory)",
    lang: "text",
    code: `Body "__poot_kernel_elementwise_add" {
  params: a: &[f32], b: &[f32], out: &mut [f32]
  blocks: [
    BB0: ThreadIndexCall { dest: i, dim: X } -> BB1
    BB1: SwitchInt(i < out.len()) -> BB2 | BB3
    BB2: {
      t0 = a[i]
      t1 = b[i]
      out[i] = t0 + t1
    } Goto BB3
    BB3: Return
  ]
}`,
    note: "pootc reads Stable MIR (rustc_public). Unsupported constructs -> named diagnostic.",
  },
  {
    title: "3. .kir.json asset",
    artifact: "<crate>/assets/<kernel>.kir.json (shape only)",
    lang: "json",
    code: `{
  "name": "__poot_kernel_elementwise_add",
  "param_count": 3,
  "locals": [
    {"ty": "Unit", "mutable": true},
    {"ty": {"Ref": {"mutable": false, "pointee": {"Slice": "F32"}}},
     "mutable": false},
    ...
  ],
  "blocks": [ ... ]
}`,
    note: "Committed to the repo. Drift-guarded: test fails if source changes without regen.",
  },
  {
    title: "4. LLVM IR (SPIR-V, NVPTX, or AMDGCN)",
    artifact: "poot-codegen emits inline",
    lang: "llvm",
    code: `; SPIR-V target (illustrative):
define spir_kernel void @elementwise_add(
    ptr addrspace(1) %a, i64 %a_len,
    ptr addrspace(1) %b, i64 %b_len,
    ptr addrspace(1) %out, i64 %out_len) {
entry:
  %i = call i64 @llvm.spv.thread.id(i32 0)
  %cmp = icmp ult i64 %i, %out_len
  br i1 %cmp, %live, %dead
live:
  %ap = getelementptr float, ptr as(1) %a, i64 %i
  %a_val = load float, ptr as(1) %ap
  ...
  ret void
}`,
    note: "Target-specific address spaces and intrinsics. Same kernel IR, one emitter with per-target choices.",
  },
  {
    title: "5. GPU binary",
    artifact: ".spv, .ptx, or .hsaco",
    lang: "nasm",
    code: `; nvptx64 output (illustrative excerpt):
.visible .entry elementwise_add(
    .param .u64 a, .param .u64 a_len,
    .param .u64 b, .param .u64 b_len,
    .param .u64 out, .param .u64 out_len)
{
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;
    .reg .pred %p<2>;
    mov.u32    %r0, %tid.x;
    cvt.u64.u32 %rd0, %r0;
    ld.param.u64 %rd1, [out_len];
    setp.lt.u64  %p0, %rd0, %rd1;
    @!%p0 bra  $done;
    ...
$done: ret;
}`,
    note: "llc produces SPIR-V and PTX; the ROCm-flavored clang links a loadable HSACO. Loaded by wgpu or raw Vulkan (SPIR-V), cudarc (PTX), or HSA (HSACO), and dispatched per Plan entry.",
  },
];

export default function KernelPipelineDiagram(): React.ReactElement {
  const [step, setStep] = useState(0);
  const s = STEPS[step];

  return (
    <div className={styles.diagramCard}>
      <div className={styles.diagramHeaderCenter}>
        <div className={styles.diagramTitle}>
          From #[kernel] Rust fn to GPU binary
        </div>
        <div className={styles.diagramSubtitle}>
          Step through each lowering artifact
        </div>
      </div>

      <div className={styles.controlRow}>
        {STEPS.map((st, i) => (
          <button
            key={st.title}
            type="button"
            onClick={() => setStep(i)}
            className={`${styles.neoBtn} ${step === i ? styles.neoBtnActive : ""}`}
          >
            {st.title}
          </button>
        ))}
      </div>

      <div>
        <div className={styles.kernelArtifactBadge}>{s.artifact}</div>
        <div className={styles.kernelCodeFrame}>
          <CodeBlock language={s.lang}>{s.code}</CodeBlock>
        </div>
        <div className={styles.kernelNoteBox}>{s.note}</div>
      </div>

      <div className={styles.stepDots}>
        {STEPS.map((st, i) => (
          <button
            key={st.title}
            type="button"
            aria-label={`Select ${st.title}`}
            onClick={() => setStep(i)}
            className={`${styles.stepDot} ${i === step ? styles.stepDotActive : ""}`}
          />
        ))}
      </div>
    </div>
  );
}
