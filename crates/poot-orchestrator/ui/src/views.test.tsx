import assert from 'node:assert/strict';
import {test} from 'node:test';
import React from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {LOGFILES, NOW, OVERVIEW, PODS, RUNS, STATE} from './fixtures.ts';
import {PAGES} from './pages.tsx';
import {VIEWS} from './urlstate.ts';
import {Async, Empty} from './ui.tsx';
import Overview from './views/Overview.tsx';
import Plan from './views/Plan.tsx';
import Pods from './views/Pods.tsx';
import Pool from './views/Pool.tsx';
import Queue from './views/Queue.tsx';
import {RunDetail} from './views/Runs.tsx';
import Runs from './views/Runs.tsx';
import Images from './views/Images.tsx';
import Compare from './views/Compare.tsx';
import Spend from './views/Spend.tsx';
import {filterLines} from './views/LogPane.tsx';

const html = (node: React.ReactElement) => renderToStaticMarkup(node);
const noop = () => {};
const ready = <T,>(value: T) => ({kind: 'ready', value}) as const;
const run = (id: string) => RUNS.find((r) => r.id.startsWith(id))!;

test('every view has a page and every page a view', () => {
  assert.deepEqual(PAGES.map((p) => p.id), [...VIEWS]);
});

test('Async shows loading, then the error with a retry, then the content', () => {
  const loading = html(<Async what="pods" data={{kind: 'loading'}}>{() => <i>x</i>}</Async>);
  assert.match(loading, /Loading pods…/);
  const error = html(<Async what="pods" data={{kind: 'error', message: 'HTTP 500'}} onRetry={noop}>{() => <i>x</i>}</Async>);
  assert.match(error, /Could not load pods/);
  assert.match(error, /HTTP 500/);
  assert.match(error, /Retry/);
  assert.match(html(<Async what="pods" data={ready(1)}>{(n) => <i>got {n}</i>}</Async>), /got 1/);
});

test('the overview shows what runs, what waits, the spend and the failures with their reasons', () => {
  const out = html(<Overview state={ready(STATE)} overview={ready(OVERVIEW)} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(out, /Running now/);
  assert.match(out, /decode-curve · qwen3-4b · RTX 3090/);
  assert.match(out, /Waiting for capacity/);
  assert.match(out, /\$0\.5\/h/); // the price cap of the waiting run
  assert.match(out, /\$18\.6/); // spend, last 24 h
  assert.match(out, /\$1\.61\/h/); // burn rate
  assert.match(out, /no instance has the CUDA floor 13\.0/); // a failure's reason
  assert.match(out, /missing at RunPod/); // the stale pod
});

test('the overview says why it is empty or broken: loading, error, no runs', () => {
  assert.match(html(<Overview state={{kind: 'loading'}} overview={{kind: 'loading'}} now={NOW} onOpen={noop} onRetry={noop} />), /Loading the overview/);
  assert.match(html(<Overview state={{kind: 'error', message: 'HTTP 500'}} overview={{kind: 'loading'}} now={NOW} onOpen={noop} onRetry={noop} />), /Could not load the overview/);
  const empty = html(<Overview state={ready({runs: [], pods: []})} overview={ready({...OVERVIEW, failures: [], spend_24h_usd: 0, burn_usd_per_hr: 0, billing_pods: 0})} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(empty, /Nothing is running/);
  assert.match(empty, /Nothing is waiting/);
  assert.match(empty, /No failures/);
  assert.match(empty, /No finished runs/);
});

test('the overview still shows the runs when only the totals failed to load', () => {
  const out = html(<Overview state={ready(STATE)} overview={{kind: 'error', message: 'HTTP 500'}} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(out, /Running now/);
  assert.match(out, /Could not load failures/);
});

test('an exec run has no Results tab; a sweep has one', () => {
  const props = {pods: PODS, logfiles: LOGFILES, tab: 'summary', sub: 'charts', now: NOW, onTab: noop, onSub: noop} as const;
  const exec = html(<RunDetail run={run('exec-1792798000')} {...props} />);
  assert.doesNotMatch(exec, />Results</);
  assert.match(exec, />Log</);
  assert.match(html(<RunDetail run={run('run-1792790000')} {...props} />), />Results</);
});

test('a link to the Results tab of an exec run shows its summary, not an empty page', () => {
  const out = html(<RunDetail run={run('exec-1792798000')} pods={PODS} logfiles={LOGFILES} tab="results" sub="charts" now={NOW} onTab={noop} onSub={noop} />);
  assert.match(out, /Command/);
  assert.doesNotMatch(out, /No result sets|Loading results/);
});

test('a run waiting for capacity shows the pass, the minutes and the price cap on its summary', () => {
  const out = html(<RunDetail run={run('run-1792799000')} pods={PODS} logfiles={LOGFILES} tab="summary" sub="charts" now={NOW} onTab={noop} onSub={noop} />);
  assert.match(out, /pass 4, 85 min so far/);
  assert.match(out, /price cap \$0\.5\/h/);
});

test('an incomplete run says which models are short of sets', () => {
  const out = html(<RunDetail run={run('run-1792788000')} pods={PODS} logfiles={LOGFILES} tab="summary" sub="charts" now={NOW} onTab={noop} onSub={noop} />);
  assert.match(out, /Incomplete/);
  assert.match(out, /qwen3-32b 0\/3/);
});

test('the run list says when there are no runs, no match, or a run that is not in the list', () => {
  const props = {pods: [], logfiles: [], selected: null, tab: 'summary', sub: 'charts', now: NOW, onSelect: noop, onTab: noop, onSub: noop} as const;
  assert.match(html(<Runs runs={[]} {...props} />), /No runs yet/);
  assert.match(html(<Runs runs={RUNS} {...props} selected="run-nope" />), /Run not found/);
  assert.match(html(<Runs runs={RUNS} {...props} />), /Select a run/);
});

test('pods lists live pods first and folds the terminated ones', () => {
  const out = html(<Pods state={ready(STATE)} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(out, /Live \(4\)/);
  assert.match(out, /Terminated \(3\)/);
  assert.match(out, /does not list it/);
  assert.match(out, /not checked: RUNPOD_API_KEY is not set/);
  assert.match(html(<Pods state={ready({runs: [], pods: []})} now={NOW} onOpen={noop} onRetry={noop} />), /No live pods/);
});

test('the pods table joins a pod to the plan of the job it runs, not by plan id', () => {
  // Plan P holds pod-old (its first job's pod) while its second job runs on pod-new: pods.current_run names that
  // job, so only the job-id join can point pod-new's row at P.
  const planId = 'run-1792810000-abc123';
  const plan = {...RUNS[0], id: planId, pod_id: 'pod-old', job_ids: [`${planId}-old`, `${planId}-qwen3-4b`]};
  const busy = {...PODS[0], id: 'pod-new', current_run: `${planId}-qwen3-4b`};
  const idle = {...PODS[0], id: 'pod-idle', status: 'idle' as const, current_run: null};
  const out = html(<Overview state={ready({runs: [plan], pods: [busy, idle]})} overview={ready(OVERVIEW)} now={NOW} onOpen={noop} onRetry={noop} />);
  const podsTable = out.slice(out.indexOf('<h2>Pods</h2>'));
  const row = (id: string) => podsTable.split('</tr>').find((tr) => tr.includes(`>${id}</td>`)) ?? '';
  const runCell = (id: string) => /<td data-label="Run">([\s\S]*?)<\/td>/.exec(row(id))?.[1] ?? '';
  assert.match(runCell('pod-new'), /<button[^>]*>…-abc123<\/button>/);
  assert.equal(runCell('pod-idle'), '<span class="muted">none</span>');
});

test('the images view and the compare view have empty states', () => {
  assert.match(html(<Images logfiles={[]} selected={null} now={NOW} onSelect={noop} onTriggered={noop} />), /No image builds yet/);
  assert.match(html(<Compare state={ready({runs: [], pods: []})} selected={[]} now={NOW} onSelect={noop} onRetry={noop} />), /Nothing to compare yet/);
  assert.match(html(<Compare state={ready(STATE)} selected={[]} now={NOW} onSelect={noop} onRetry={noop} />), /No run picked/);
});

test('Empty renders its title and detail', () => {
  assert.match(html(<Empty title="Nothing">because</Empty>), /Nothing.*because/);
});

test('the log search keeps the matching lines, case-insensitively', () => {
  const text = 'a line\nERROR boom\nanother\nerror again';
  assert.deepEqual(filterLines(text, 'error'), ['ERROR boom', 'error again']);
  assert.equal(filterLines(text, '').length, 4);
  assert.deepEqual(filterLines(text, 'nope'), []);
});

test('Queue renders loading, error, jobs, attempts with typed causes, blocked reasons, and empty state', () => {
  assert.match(html(<Queue state={{kind: 'loading'}} now={NOW} onOpen={noop} onRetry={noop} />), /Loading the job queue/);
  const err = html(<Queue state={{kind: 'error', message: 'HTTP 500'}} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(err, /Could not load the job queue/);
  assert.match(err, /HTTP 500/);
  const out = html(<Queue state={ready(STATE)} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(out, /qwen3-4b/);
  assert.match(out, /BootFault/);
  assert.match(out, /BenchDeterministic/);
  assert.match(out, /budget insufficient for remaining liability/);
  const empty = html(<Queue state={ready({runs: [], pods: [], queue: []})} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(empty, /No jobs in queue/);
});

test('Pool renders live and terminated pool pods with leases, models, uplink, host key, and events', () => {
  const out = html(<Pool state={ready(STATE)} now={NOW} onRetry={noop} />);
  assert.match(out, /Live pool pods \(1\)/);
  assert.match(out, /Terminated pool pods \(1\)/);
  assert.match(out, /#14 \(bench\)/);
  assert.match(out, /qwen3-0\.6b, qwen3-4b/);
  assert.match(out, /48\.2 MB\/s/);
  assert.match(out, /SHA256:pootFixtureHostKey3090/);
  assert.match(out, /probe_ok/);
  const empty = html(<Pool state={ready({runs: [], pods: [], pool: []})} now={NOW} onRetry={noop} />);
  assert.match(empty, /No live pool pods/);
});

test('Spend renders account balance, burn, reserve, per-plan ledger spend, and latched halt alert', () => {
  const out = html(<Spend state={ready(STATE)} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(out, /1 spend halt\(s\) latched/);
  assert.match(out, /account burn exceeded plan cap/);
  assert.match(out, /\$42\.5/);
  assert.match(out, /\$1\.61\/h/);
  assert.match(out, /LATCHED/);
  assert.match(out, /rollout complete/);
  const empty = html(<Spend state={ready({runs: [], pods: []})} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(empty, /No plans recorded/);
  assert.match(empty, /No halts/);
});

test('Plan renders manifest GPU classes, assigned models, E[start], submitted plans, and empty state', () => {
  const out = html(<Plan state={ready(STATE)} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(out, /Manifest GPU classes \(2\)/);
  assert.match(out, /rtx3090/);
  assert.match(out, /SECURE -&gt; COMMUNITY/);
  assert.match(out, /Submitted plans \(1\)/);
  assert.match(out, /0\.75h/);
  const empty = html(<Plan state={ready({runs: [], pods: []})} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(empty, /No manifest GPU classes loaded/);
  assert.match(empty, /No submitted plans yet/);
});

test('Overview and RunDetail render structured live progress, thermals, anon/file Host RSS, and rolling ETA for local and RunPod runs', () => {
  const localRun = {
    ...RUNS[0],
    id: 'local-1798034400-4242',
    pod_id: null,
    gpu_types: 'AMD Radeon 8060S',
    status: 'running',
    eta_secs: 95,
    cost_usd: 0,
    live_progress: {
      schema_version: 1,
      run_id: '2026-12-23-radeon-8060s-qwen4-35b-a3b-q6-rocm-140000',
      plan_id: 'local-1798034400-4242',
      target: 'local' as const,
      pid: 4242,
      started_at_utc: '2026-12-23T14:00:00Z',
      updated_at_utc: '2026-12-23T14:01:12Z',
      elapsed_secs: 72,
      eta_secs: 95,
      phase: 'measuring',
      phase_detail: 'request 6/20 (prompt=2048 tok)',
      model: 'qwen4-35b-a3b-q6',
      scenario: 'real-usage-serve',
      framework: 'poot',
      backend: 'rocm',
      concurrency: 1,
      repeat_current: 1,
      repeat_total: 1,
      cell_current: 1,
      cell_total: 2,
      step_unit: 'request',
      step_current: 6,
      step_total: 20,
      current_isl: 2048,
      thermal: {gpu_c: 61.4, gpu_limit_c: 65.0, cpu_c: 63.2, cpu_limit_c: 67.0, throttled: false},
      latest: {
        tok_s: 52.8,
        ttft_ms: 284.5,
        itl_p50_ms: 18.4,
        vm_rss_bytes: 24 * 1024 * 1024 * 1024,
        rss_anon_bytes: 1.2 * 1024 * 1024 * 1024,
        rss_file_bytes: 22.8 * 1024 * 1024 * 1024,
      },
      contention: {cpu_foreign_pct: 1.2, contended: false, discarded_attempts: 0},
    },
  };

  const ov = html(<Overview state={ready({runs: [localRun], pods: []})} overview={ready(OVERVIEW)} now={NOW} onOpen={noop} onRetry={noop} />);
  assert.match(ov, /\[local\] measuring/);
  assert.match(ov, /request 6\/20/);
  assert.match(ov, /GPU 61\/65C/);
  assert.match(ov, /52\.8 tok\/s/);
  assert.match(ov, /1\.2 anon \/ 22\.8 file/);

  const detail = html(<RunDetail run={localRun} pods={[]} logfiles={[]} tab="summary" sub="charts" now={NOW} onTab={noop} onSub={noop} />);
  assert.match(detail, /Live phase &amp; telemetry \(local\)/);
  assert.match(detail, /1\.20 GiB private anon \/ 22\.80 GiB reclaimable file/);
  assert.match(detail, /GPU 61\.4C \/ 65C limit/);
  assert.match(detail, /ITL p50 18\.40 ms/);
});
