import React, { useMemo, useState } from "react";
import Link from "@docusaurus/Link";
import benchmarkData from "@site/src/data/performance.json";
import roadmapData from "./roadmap.json";
import {
  formatGib,
  formatMs,
  formatRatio,
  formatTokS,
  gaugeBarLayout,
  summarizeStatusPerformance,
  type ParityGroup,
  type RatioStats,
  type WgpuReferenceSummary,
} from "./statusMetrics";
import type { PerformanceData } from "../performance/types";
import styles from "./status.module.css";

type CellStatus = "verified" | "partial" | "experimental" | "building" | "planned" | "no" | "muted";
type KanbanColId = "shipped" | "building" | "next";
type PerfMode = "overall" | "per-backend";

type MatrixCapability = { id: string; label: string; sub: string };
type MatrixCell = { status: CellStatus; label: string; short: string; detail: string };
type MatrixBackend = {
  id: string;
  name: string;
  kind: "gpu" | "npu";
  kindLabel: string;
  sub: string;
  cells: Record<string, MatrixCell>;
};
type KanbanQualifierStatus = "partial" | "experimental";
type KanbanQualifierBadge = "Partial" | "Experimental";
type KanbanLane = { id: string; title: string; desc: string };
type KanbanCard = {
  id: string;
  lane: string;
  col: KanbanColId;
  status?: KanbanQualifierStatus;
  badge?: KanbanQualifierBadge;
  scopeTag: string;
  title: string;
  line: string;
  doc: string;
};
type RoadmapConfig = {
  matrixCapabilities: MatrixCapability[];
  matrixBackends: MatrixBackend[];
  kanbanLanes: KanbanLane[];
  kanbanCards: KanbanCard[];
};

const report = benchmarkData as unknown as PerformanceData;
const roadmap = roadmapData as unknown as RoadmapConfig;

const KANBAN_COLS: readonly { id: KanbanColId; label: string }[] = [
  { id: "shipped", label: "Shipped & Verified" },
  { id: "building", label: "Building Now" },
  { id: "next", label: "Next / Planned" },
];

const PILL_CLASS: Readonly<Record<CellStatus, string>> = {
  verified: styles.pillVerified,
  partial: styles.pillPartial,
  experimental: styles.pillExperimental,
  building: styles.pillBuilding,
  planned: styles.pillPlanned,
  no: styles.pillNo,
  muted: styles.pillMuted,
};

function StatusPill({ status, label }: { status: CellStatus; label: string }) {
  return <span className={`${styles.pill} ${PILL_CLASS[status]}`}>{label}</span>;
}

type GaugeMetricSpec = {
  id: string;
  label: string;
  stats: RatioStats | null;
  scaleMax: number;
  footer: (stats: RatioStats) => string;
  statTone: (stats: RatioStats) => "ahead" | "behind" | "neutral";
};

const GAUGE_SPECS: readonly GaugeMetricSpec[] = [
  {
    id: "decode",
    label: "Decode latency",
    stats: null,
    scaleMax: 2.5,
    footer: (s) => `med ${formatRatio(s.median)} | ${s.behindCount}/${s.count} behind`,
    statTone: (s) => (s.aheadCount === s.count ? "ahead" : s.behindCount === s.count ? "behind" : "neutral"),
  },
  {
    id: "ttft",
    label: "First token (TTFT)",
    stats: null,
    scaleMax: 4.0,
    footer: (s) => `med ${formatRatio(s.median)} | ${s.aheadCount}/${s.count} ahead`,
    statTone: (s) => (s.aheadCount > s.behindCount ? "ahead" : "neutral"),
  },
  {
    id: "vram",
    label: "GPU memory (VRAM)",
    stats: null,
    scaleMax: 1.6,
    footer: (s) => `med ${formatRatio(s.median)} | ${s.aheadCount}/${s.count} lower`,
    statTone: (s) => (s.aheadCount > 0 && s.median < 1 ? "ahead" : "behind"),
  },
  {
    id: "rss",
    label: "Host memory (RSS)",
    stats: null,
    scaleMax: 1.2,
    footer: (s) => `med ${formatRatio(s.median)} | ${s.aheadCount}/${s.count} lower`,
    statTone: (s) => (s.aheadCount === s.count ? "ahead" : "neutral"),
  },
];

function GaugeCard({
  label,
  stats,
  scaleMax,
  footer,
  statTone,
}: {
  label: string;
  stats: RatioStats | null;
  scaleMax: number;
  footer: (stats: RatioStats) => string;
  statTone: (stats: RatioStats) => "ahead" | "behind" | "neutral";
}) {
  if (!stats) {
    return (
      <div className={styles.gaugeCard}>
        <div className={styles.gaugeKicker}>{label}</div>
        <div className={styles.gaugeStat}>--</div>
      </div>
    );
  }

  const layout = gaugeBarLayout(stats, scaleMax);
  const tone = statTone(stats);
  const statClass =
    tone === "ahead"
      ? `${styles.gaugeStat} ${styles.gaugeStatAhead}`
      : tone === "behind"
        ? `${styles.gaugeStat} ${styles.gaugeStatBehind}`
        : styles.gaugeStat;

  const rangeClass =
    layout.tone === "ahead"
      ? `${styles.gaugeRange} ${styles.gaugeRangeAhead}`
      : layout.tone === "behind"
        ? `${styles.gaugeRange} ${styles.gaugeRangeBehind}`
        : `${styles.gaugeRange} ${styles.gaugeRangeMixed}`;

  const rangeStyle: React.CSSProperties = {
    left: `${layout.leftPct.toFixed(2)}%`,
    width: `${layout.widthPct.toFixed(2)}%`,
    ...(layout.splitWithinPct !== null
      ? {
          background: `linear-gradient(90deg, rgba(20, 184, 166, 0.52) 0%, rgba(20, 184, 166, 0.52) ${layout.splitWithinPct.toFixed(1)}%, rgba(209, 52, 79, 0.42) ${layout.splitWithinPct.toFixed(1)}%, rgba(209, 52, 79, 0.42) 100%)`,
        }
      : {}),
  };

  const rangeLabel = `${formatRatio(stats.min)} - ${formatRatio(stats.max)}`;

  return (
    <div className={styles.gaugeCard}>
      <div>
        <div className={styles.gaugeKicker}>{label}</div>
        <div className={statClass}>{rangeLabel}</div>
      </div>
      <div>
        <div className={styles.gaugeTrack} title={`${label}: ${rangeLabel} (median ${formatRatio(stats.median)})`}>
          <div className={styles.gaugeParity} style={{ left: `${layout.parityPct.toFixed(2)}%` }} />
          <div className={rangeClass} style={rangeStyle} />
          <div
            className={styles.gaugeMedianPip}
            style={{ left: `${layout.medianPct.toFixed(2)}%` }}
            title={`Median ${formatRatio(stats.median)}`}
          />
        </div>
        <div className={styles.gaugeScale}>
          <span>0.0x</span>
          <span>1.0x</span>
          <span>{scaleMax.toFixed(1)}x</span>
        </div>
        <div className={styles.gaugeFooter}>{footer(stats)}</div>
      </div>
    </div>
  );
}

function ParityGaugeRow({ group }: { group: ParityGroup }) {
  const byId: Readonly<Record<string, RatioStats | null>> = {
    decode: group.decode,
    ttft: group.ttft,
    vram: group.vram,
    rss: group.rss,
  };
  return (
    <div className={styles.gaugeGrid}>
      {GAUGE_SPECS.map((spec) => (
        <GaugeCard
          key={spec.id}
          label={spec.label}
          stats={byId[spec.id]}
          scaleMax={spec.scaleMax}
          footer={spec.footer}
          statTone={spec.statTone}
        />
      ))}
    </div>
  );
}

function WgpuReferenceCard({ wgpu }: { wgpu: WgpuReferenceSummary }) {
  return (
    <div className={styles.wgpuCard}>
      <div className={styles.backendCardHead}>
        <h3 className={styles.backendCardTitle}>wgpu (reference, unpaired)</h3>
        <span className={styles.metaText}>
          {wgpu.hardwareLabel} | {wgpu.cells} cells | {wgpu.models} models
        </span>
      </div>
      <div className={styles.wgpuGrid}>
        {wgpu.decodeTokS && (
          <div className={styles.wgpuTile}>
            <div className={styles.gaugeKicker}>Decode</div>
            <div className={styles.wgpuVal}>
              {formatTokS(wgpu.decodeTokS.min)} - {formatTokS(wgpu.decodeTokS.max)} tok/s
            </div>
            <div className={styles.wgpuMed}>med {formatTokS(wgpu.decodeTokS.median)} tok/s</div>
          </div>
        )}
        {wgpu.ttftMs && (
          <div className={styles.wgpuTile}>
            <div className={styles.gaugeKicker}>First token (TTFT)</div>
            <div className={styles.wgpuVal}>
              {formatMs(wgpu.ttftMs.min)} - {formatMs(wgpu.ttftMs.max)} ms
            </div>
            <div className={styles.wgpuMed}>med {formatMs(wgpu.ttftMs.median)} ms</div>
          </div>
        )}
        {wgpu.vramGib && (
          <div className={styles.wgpuTile}>
            <div className={styles.gaugeKicker}>GPU memory (VRAM)</div>
            <div className={styles.wgpuVal}>
              {formatGib(wgpu.vramGib.min)} - {formatGib(wgpu.vramGib.max)} GiB
            </div>
            <div className={styles.wgpuMed}>med {formatGib(wgpu.vramGib.median)} GiB</div>
          </div>
        )}
        {wgpu.rssGib && (
          <div className={styles.wgpuTile}>
            <div className={styles.gaugeKicker}>Host memory (RSS)</div>
            <div className={styles.wgpuVal}>
              {formatGib(wgpu.rssGib.min)} - {formatGib(wgpu.rssGib.max)} GiB
            </div>
            <div className={styles.wgpuMed}>med {formatGib(wgpu.rssGib.median)} GiB</div>
          </div>
        )}
      </div>
    </div>
  );
}

export default function StatusView() {
  const perf = useMemo(() => summarizeStatusPerformance(report), []);
  const [perfMode, setPerfMode] = useState<PerfMode>("overall");
  const [selectedCell, setSelectedCell] = useState<{ backendId: string; capId: string }>({
    backendId: "ptx",
    capId: "multigpu",
  });

  const activeBackend =
    roadmap.matrixBackends.find((b) => b.id === selectedCell.backendId) ?? roadmap.matrixBackends[0];
  const activeCap =
    roadmap.matrixCapabilities.find((c) => c.id === selectedCell.capId) ?? roadmap.matrixCapabilities[0];
  const activeCell = activeBackend.cells[activeCap.id];

  return (
    <div className={`${styles.root} status-root`}>
      {/* Pillar 01: Performance Gauges */}
      <section className={styles.section} aria-label="Performance parity">
        <div className={styles.scoreboardShell}>
          <div className={styles.sectionHead}>
            <div className={styles.sectionTitleGroup}>
              <span className={styles.pillarTag}>01 Performance</span>
              <h2 className={styles.sectionHeading}>Parity vs. llama.cpp</h2>
            </div>
            <div className={styles.scoreboardControls}>
              <div className={styles.segmented} role="group" aria-label="Performance view">
                <button
                  type="button"
                  className={`${styles.segmentedBtn} ${perfMode === "overall" ? styles.segmentedBtnActive : ""}`}
                  aria-pressed={perfMode === "overall"}
                  onClick={() => setPerfMode("overall")}
                >
                  Overall
                </button>
                <button
                  type="button"
                  className={`${styles.segmentedBtn} ${perfMode === "per-backend" ? styles.segmentedBtnActive : ""}`}
                  aria-pressed={perfMode === "per-backend"}
                  onClick={() => setPerfMode("per-backend")}
                >
                  Per-backend
                </button>
              </div>
              <Link className={styles.perfLink} to="/docs/performance">
                Full charts -&gt;
              </Link>
            </div>
          </div>

          <div className={styles.scoreboardSubhead}>
            <span className={styles.metaText}>1.0x = llama.cpp parity (lower is better)</span>
            <span className={styles.metaText}>
              {perf.machines} machines | {perf.models} models | {perf.pairs} same-backend pairs
            </span>
          </div>

          {perfMode === "overall" && perf.overall && <ParityGaugeRow group={perf.overall} />}

          {perfMode === "per-backend" && (
            <div className={styles.backendStack}>
              {perf.backends.map((backend) => (
                <div key={backend.key} className={styles.backendCard}>
                  <div className={styles.backendCardHead}>
                    <h3 className={styles.backendCardTitle}>{backend.label}</h3>
                    <span className={styles.metaText}>
                      {backend.hardwareLabel} | {backend.pairs} pairs
                    </span>
                  </div>
                  <ParityGaugeRow group={backend} />
                </div>
              ))}
              {perf.wgpu && <WgpuReferenceCard wgpu={perf.wgpu} />}
            </div>
          )}
        </div>
      </section>

      {/* Pillar 02: Backend x Capability Matrix */}
      <section className={styles.section} aria-label="Backend capability matrix">
        <div className={styles.sectionHead}>
          <div className={styles.sectionTitleGroup}>
            <span className={styles.pillarTag}>02 Hardware x Capability</span>
            <h2 className={styles.sectionHeading}>Backend capability matrix</h2>
          </div>
          <span className={styles.metaText}>Click any cell for details</span>
        </div>

        <div className={`table-scroll ${styles.matrixFrame}`}>
          <table className={styles.matrixTable}>
            <thead>
              <tr>
                <th>
                  Backend
                  <span className={styles.matrixThSub}>Target runtime</span>
                </th>
                {roadmap.matrixCapabilities.map((cap) => (
                  <th key={cap.id}>
                    {cap.label}
                    <span className={styles.matrixThSub}>{cap.sub}</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {roadmap.matrixBackends.map((backend) => (
                <tr key={backend.id}>
                  <td className={styles.backendCell}>
                    <div className={styles.backendName}>
                      {backend.name}
                      <StatusPill
                        status={backend.kind === "gpu" ? "muted" : "experimental"}
                        label={backend.kindLabel}
                      />
                    </div>
                    <div className={styles.backendSub}>{backend.sub}</div>
                  </td>
                  {roadmap.matrixCapabilities.map((cap) => {
                    const cell = backend.cells[cap.id];
                    const isSelected =
                      selectedCell.backendId === backend.id && selectedCell.capId === cap.id;
                    return (
                      <td key={cap.id}>
                        <button
                          type="button"
                          className={`${styles.matrixCellBtn} ${isSelected ? styles.matrixCellBtnSelected : ""}`}
                          aria-pressed={isSelected}
                          onClick={() => setSelectedCell({ backendId: backend.id, capId: cap.id })}
                        >
                          <StatusPill status={cell.status} label={cell.label} />
                          <span className={styles.matrixCellNote}>{cell.short}</span>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className={styles.inspectorBar} aria-live="polite">
          <div className={styles.inspectorTitle}>
            <span>
              {activeBackend.name} x {activeCap.label}
            </span>
            <StatusPill status={activeCell.status} label={activeCell.label} />
          </div>
          <p className={styles.inspectorDetail}>{activeCell.detail}</p>
        </div>
      </section>

      {/* Pillar 03: Swimlane Feature Kanban */}
      <section className={styles.section} aria-label="Roadmap">
        <div className={styles.sectionHead}>
          <div className={styles.sectionTitleGroup}>
            <span className={styles.pillarTag}>03 Roadmap</span>
            <h2 className={styles.sectionHeading}>Features and roadmap</h2>
          </div>
          <span className={styles.metaText}>{roadmap.kanbanCards.length} tracked items</span>
        </div>

        <div className={styles.kanbanColHeaders}>
          <div />
          {KANBAN_COLS.map((col) => {
            const count = roadmap.kanbanCards.filter((c) => c.col === col.id).length;
            return (
              <div key={col.id} className={styles.kanbanColHead}>
                <span>{col.label}</span>
                <span>{count}</span>
              </div>
            );
          })}
        </div>

        {roadmap.kanbanLanes.map((lane) => {
          const laneCards = roadmap.kanbanCards.filter((c) => c.lane === lane.id);
          return (
            <div key={lane.id} className={styles.swimlane}>
              <div className={styles.swimlaneLabel}>
                <div>
                  <h3 className={styles.swimlaneTitle}>{lane.title}</h3>
                  <p className={styles.swimlaneDesc}>{lane.desc}</p>
                </div>
                <div className={styles.swimlaneCount}>{laneCards.length} items</div>
              </div>

              {KANBAN_COLS.map((col) => {
                const cards = laneCards.filter((c) => c.col === col.id);
                return (
                  <div key={col.id} className={styles.swimlaneCell}>
                    <span className={styles.mobileColLabel}>{col.label}</span>
                    {cards.map((card) => (
                      <article key={card.id} className={styles.kcard}>
                        <div className={styles.kcardTop}>
                          <span className={styles.kcardTitle}>
                            <Link to={card.doc}>{card.title}</Link>
                          </span>
                          {card.status && card.badge ? (
                            <StatusPill status={card.status} label={card.badge} />
                          ) : null}
                        </div>
                        <p className={styles.kcardLine}>{card.line}</p>
                        <div className={styles.kcardFooter}>
                          <span className={styles.kcardScope}>{card.scopeTag}</span>
                        </div>
                      </article>
                    ))}
                  </div>
                );
              })}
            </div>
          );
        })}
      </section>
    </div>
  );
}
