import React from 'react';
import type {ManifestClassView, PlanDashboardView, State, SubmittedPlan} from '../api';
import {formatAgo, formatDuration, formatUsd, shortGpu} from '../model';
import {Async, Empty, Kpi, Pill, ProgressBar} from '../ui';
import type {Loadable} from '../ui';

const EMPTY_PLAN: PlanDashboardView = {
  manifest_path: null,
  manifest_classes: [],
  submitted_plans: [],
};

function ManifestClassesTable(props: {classes: ManifestClassView[]}) {
  if (props.classes.length === 0) {
    return (
      <Empty title="No manifest GPU classes loaded">
        Run the dashboard inside a poot checkout with [[gpu_class]] entries in benchmarks/manifest.toml.
      </Empty>
    );
  }
  return (
    <div className="tablewrap stack">
      <table>
        <thead>
          <tr>
            <th>Class</th>
            <th>GPU types</th>
            <th>Clouds</th>
            <th className="n">Cap $/h</th>
            <th className="n">Disk</th>
            <th>Min CUDA</th>
            <th className="n">Idle / Max age</th>
            <th className="n">E[start]</th>
            <th>Models</th>
          </tr>
        </thead>
        <tbody>
          {props.classes.map((c) => (
            <tr key={c.id}>
              <td data-label="Class" className="mono">
                <strong>{c.id}</strong>
              </td>
              <td data-label="GPU types" className="wrap">
                {c.gpu_types.map(shortGpu).join(', ')}
              </td>
              <td data-label="Clouds" className="mono">
                {c.clouds.join(' -> ')}
              </td>
              <td data-label="Cap $/h" className="n">
                ${c.max_price_per_hour.toFixed(2)}
              </td>
              <td data-label="Disk" className="n">
                {c.container_disk_gb} GB
              </td>
              <td data-label="Min CUDA" className="mono">
                {c.min_cuda ?? '-'}
              </td>
              <td data-label="Idle / Max age" className="n">
                {c.idle_ttl_min}m / {c.max_age_h}h
              </td>
              <td data-label="E[start]" className="n">
                {formatDuration(c.expected_start_secs)}
              </td>
              <td data-label="Models" className="wrap mono">
                {c.models.length > 0 ? c.models.join(', ') : '-'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SubmittedPlans(props: {plans: SubmittedPlan[]; now: number; onOpen: (runId: string) => void}) {
  if (props.plans.length === 0) {
    return (
      <Empty title="No submitted plans yet">
        Generate a plan with <code>poot-orchestrator plan --simulate</code> or{' '}
        <code>poot-orchestrator plan -o plan.toml</code>, then submit with{' '}
        <code>poot-orchestrator run --plan plan.toml --budget-usd ...</code>.
      </Empty>
    );
  }
  return (
    <div className="tablewrap stack">
      <table>
        <thead>
          <tr>
            <th>Plan</th>
            <th>Status</th>
            <th>Progress</th>
            <th className="n">Est hours</th>
            <th className="n">Billed / Budget</th>
            <th>Per-class job order</th>
          </tr>
        </thead>
        <tbody>
          {props.plans.map((p) => (
            <tr key={p.plan_id}>
              <td data-label="Plan">
                <button type="button" className="link mono" onClick={() => props.onOpen(p.plan_id)}>
                  {p.plan_id}
                </button>
                <div className="muted">{formatAgo(p.created_at, props.now)}</div>
              </td>
              <td data-label="Status">
                <Pill
                  spec={{
                    label: p.status,
                    tone:
                      p.status === 'done'
                        ? 'ok'
                        : p.status === 'failed'
                          ? 'fail'
                          : p.status === 'blocked'
                            ? 'warn'
                            : 'run',
                  }}
                />
              </td>
              <td data-label="Progress">
                <ProgressBar
                  done={p.repeats_done}
                  total={p.repeats_total}
                  label={`${p.jobs_done}/${p.jobs_total} jobs · ${p.repeats_done}/${p.repeats_total} rep`}
                />
              </td>
              <td data-label="Est hours" className="n">
                {p.est_hours.toFixed(2)}h
              </td>
              <td data-label="Billed / Budget" className="n">
                {formatUsd(p.billed_usd)} / {formatUsd(p.budget_usd)}
              </td>
              <td data-label="Per-class job order" className="wrap">
                {p.classes.map((c) => (
                  <div key={c.class_id} className="mono">
                    <strong>{c.class_id}</strong> ({formatDuration(c.est_s)}):{' '}
                    {c.jobs
                      .map((j) => `${j.model ?? j.kind}[${j.repeats_gathered}/${j.repeats} ${j.state}]`)
                      .join(' -> ')}
                  </div>
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Plan(props: {
  state: Loadable<State>;
  now: number;
  onOpen: (runId: string) => void;
  onRetry: () => void;
}) {
  return (
    <Async what="the matrix plan" data={props.state} onRetry={props.onRetry}>
      {(state) => {
        const plan = state.plan ?? EMPTY_PLAN;
        const totalModels = new Set(plan.manifest_classes.flatMap((c) => c.models)).size;

        return (
          <div className="plan-view">
            <div className="kpis">
              <Kpi label="Manifest GPU classes" value={plan.manifest_classes.length} note={plan.manifest_path ?? 'not loaded'} />
              <Kpi label="Assigned models" value={totalModels} />
              <Kpi label="Submitted plans" value={plan.submitted_plans.length} />
            </div>

            <div className="callout" style={{marginTop: '1rem'}}>
              <strong>Matrix planning CLI:</strong>{' '}
              <code>poot-orchestrator plan</code> inspects missing/unverified cells via{' '}
              <code>bench.py plan-cells --json</code>; add <code>--simulate</code> to dry-run the schedule locally
              without touching RunPod or reading <code>RUNPOD_API_KEY</code>.
            </div>

            <h2>Manifest GPU classes ({plan.manifest_classes.length})</h2>
            <ManifestClassesTable classes={plan.manifest_classes} />

            <h2>Submitted plans ({plan.submitted_plans.length})</h2>
            <SubmittedPlans plans={plan.submitted_plans} now={props.now} onOpen={props.onOpen} />
          </div>
        );
      }}
    </Async>
  );
}
