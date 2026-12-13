import React, {useState} from 'react';
import type {JobAttempt, QueueJob, QueueJobState, State} from '../api';
import {formatAgo, formatDuration, shortId} from '../model';
import type {PillSpec} from '../model';
import {Async, Empty, Kpi, Pill, ProgressBar} from '../ui';
import type {Loadable} from '../ui';

const ACTIVE_JOB_STATES = new Set<QueueJobState>(['queued', 'setup', 'running', 'retry_wait', 'blocked']);

export function isActiveJob(job: QueueJob): boolean {
  return ACTIVE_JOB_STATES.has(job.state);
}

export function jobStatePill(state: QueueJobState): PillSpec {
  switch (state) {
    case 'running':
    case 'setup':
      return {label: state, tone: 'run'};
    case 'queued':
      return {label: 'queued', tone: 'idle'};
    case 'retry_wait':
      return {label: 'retry wait', tone: 'warn'};
    case 'blocked':
      return {label: 'blocked', tone: 'warn'};
    case 'done':
      return {label: 'done', tone: 'ok'};
    case 'failed':
      return {label: 'failed', tone: 'fail'};
    case 'cancelled':
      return {label: 'cancelled', tone: 'idle'};
  }
}

function AttemptList(props: {attempts: JobAttempt[]; now: number}) {
  if (props.attempts.length === 0) return <span className="muted">none</span>;
  const last = props.attempts[props.attempts.length - 1];
  const summary = last.cause
    ? `${props.attempts.length} (${last.cause})`
    : `${props.attempts.length} (ok)`;
  return (
    <details className="inline-details">
      <summary className="mono">{summary}</summary>
      <ul className="attempt-list">
        {props.attempts.map((a) => (
          <li key={a.attempt_n}>
            <span className="mono">#{a.attempt_n}</span>{' '}
            <Pill spec={{label: a.cause ?? 'ok', tone: a.cause ? (a.charged ? 'fail' : 'warn') : 'ok'}} />{' '}
            {a.charged ? <span className="muted">charged</span> : null}{' '}
            {a.pod_id ? <span className="mono">{a.pod_id}</span> : null}{' '}
            {a.repeats_gathered > 0 ? <span className="muted">{a.repeats_gathered} rep</span> : null}{' '}
            <span className="muted">{formatAgo(a.started_at, props.now)}</span>
            {a.detail ? <div className="reason-line mono">{a.detail}</div> : null}
          </li>
        ))}
      </ul>
    </details>
  );
}

export default function Queue(props: {
  state: Loadable<State>;
  now: number;
  onOpen: (runId: string) => void;
  onRetry: () => void;
}) {
  const [text, setText] = useState('');
  const [show, setShow] = useState<'all' | 'active' | 'blocked' | 'failed'>('all');
  const [classFilter, setClassFilter] = useState<string>('all');

  return (
    <Async what="the job queue" data={props.state} onRetry={props.onRetry}>
      {(state) => {
        const jobs = state.queue ?? [];
        const classes = Array.from(new Set(jobs.map((j) => j.class_id))).sort();
        const q = text.trim().toLowerCase();
        const filtered = jobs.filter((j) => {
          if (show === 'active' && !isActiveJob(j)) return false;
          if (show === 'blocked' && j.state !== 'blocked') return false;
          if (show === 'failed' && j.state !== 'failed') return false;
          if (classFilter !== 'all' && j.class_id !== classFilter) return false;
          return (
            !q ||
            `${j.id} ${j.plan_id} ${j.class_id} ${j.model ?? ''} ${j.scenario ?? ''} ${j.reason ?? ''}`
              .toLowerCase()
              .includes(q)
          );
        });
        const running = jobs.filter((j) => j.state === 'running' || j.state === 'setup').length;
        const queued = jobs.filter((j) => j.state === 'queued' || j.state === 'retry_wait').length;
        const blocked = jobs.filter((j) => j.state === 'blocked').length;
        const failed = jobs.filter((j) => j.state === 'failed').length;
        const done = jobs.filter((j) => j.state === 'done').length;

        return (
          <div className="queue">
            <div className="kpis">
              <Kpi label="Running / setup" value={running} />
              <Kpi label="Queued" value={queued} />
              <Kpi label="Blocked" value={blocked} tone={blocked > 0 ? 'warn' : undefined} />
              <Kpi label="Failed" value={failed} tone={failed > 0 ? 'fail' : undefined} />
              <Kpi label="Done" value={done} />
            </div>

            <div className="filters" style={{marginTop: '1rem'}}>
              <input
                type="search"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Filter model, class, plan, reason..."
                aria-label="Filter queue jobs"
              />
              <select value={show} onChange={(e) => setShow(e.target.value as typeof show)} aria-label="Filter by job state">
                <option value="all">All states ({jobs.length})</option>
                <option value="active">Active ({running + queued + blocked})</option>
                <option value="blocked">Blocked ({blocked})</option>
                <option value="failed">Failed ({failed})</option>
              </select>
              <select value={classFilter} onChange={(e) => setClassFilter(e.target.value)} aria-label="Filter by GPU class">
                <option value="all">All classes</option>
                {classes.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            {filtered.length === 0 ? (
              <Empty title="No jobs in queue">
                {jobs.length === 0
                  ? 'Submit work with poot-orchestrator run, exec, or hold.'
                  : 'No jobs match the active filters.'}
              </Empty>
            ) : (
              <div className="tablewrap stack">
                <table>
                  <thead>
                    <tr>
                      <th>State</th>
                      <th>Class</th>
                      <th>Model / Job</th>
                      <th>Repeats</th>
                      <th className="n">Est / Elapsed</th>
                      <th>Attempts</th>
                      <th>Blocked / Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((j) => (
                      <tr key={j.id} className={j.state === 'done' || j.state === 'cancelled' ? 'dim' : ''}>
                        <td data-label="State">
                          <Pill spec={jobStatePill(j.state)} />
                        </td>
                        <td data-label="Class" className="mono">
                          {j.class_id}
                        </td>
                        <td data-label="Model / Job">
                          <div>
                            <strong>{j.model ?? j.kind}</strong>{' '}
                            {j.scenario ? <span className="muted">{j.scenario}</span> : null}
                          </div>
                          <div className="muted mono">
                            <button type="button" className="link mono" onClick={() => props.onOpen(j.plan_id)}>
                              {shortId(j.plan_id)}
                            </button>
                            {j.pod_id ? ` · ${j.pod_id}` : ''}
                            {j.lease_token !== null ? ` #${j.lease_token}` : ''}
                          </div>
                        </td>
                        <td data-label="Repeats">
                          {j.kind === 'bench' ? (
                            <ProgressBar
                              done={j.repeats_gathered}
                              total={j.repeats}
                              label={`${j.repeats_gathered}/${j.repeats}`}
                            />
                          ) : (
                            <span className="muted">{j.kind}</span>
                          )}
                        </td>
                        <td data-label="Est / Elapsed" className="n">
                          <div>{formatDuration(j.est_s)}</div>
                          <div className="muted">
                            {j.elapsed_s !== null ? `${formatDuration(j.elapsed_s)} elapsed` : 'not started'}
                          </div>
                        </td>
                        <td data-label="Attempts">
                          <AttemptList attempts={j.attempts} now={props.now} />
                          {j.attempts_charged > 0 ? (
                            <div className="muted mono">{j.attempts_charged} charged</div>
                          ) : null}
                        </td>
                        <td data-label="Blocked / Reason" className="wrap">
                          {j.reason ? <span className="mono">{j.reason}</span> : <span className="muted">-</span>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        );
      }}
    </Async>
  );
}
