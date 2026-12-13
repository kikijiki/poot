import React from 'react';
import type {PoolPodState, PoolPodView, State} from '../api';
import {formatAgo, formatDuration, formatUsd, shortGpu} from '../model';
import type {PillSpec} from '../model';
import {Async, Empty, Kpi, Pill} from '../ui';
import type {Loadable} from '../ui';

export function poolStatePill(pod: PoolPodView): PillSpec {
  if (pod.state !== 'terminated' && pod.verified.state === 'gone') {
    return {label: `missing at RunPod (${pod.state})`, tone: 'fail'};
  }
  const map: Record<PoolPodState, PillSpec> = {
    booting: {label: 'booting', tone: 'warn'},
    idle: {label: 'idle', tone: 'run'},
    leased: {label: 'leased', tone: 'ok'},
    terminating: {label: 'terminating', tone: 'warn'},
    terminated: {label: 'terminated', tone: 'idle'},
  };
  return map[pod.state];
}

function PoolTable(props: {pods: PoolPodView[]; now: number}) {
  if (props.pods.length === 0) return <Empty title="No pool pods">No pooled pods in this bucket.</Empty>;
  return (
    <div className="tablewrap stack">
      <table>
        <thead>
          <tr>
            <th>Pod / Class</th>
            <th>State</th>
            <th>Lease</th>
            <th className="n">Deadline</th>
            <th className="n">Cost so far</th>
            <th>Models</th>
            <th className="n">Uplink</th>
            <th>Host key</th>
            <th>Events</th>
          </tr>
        </thead>
        <tbody>
          {props.pods.map((p) => (
            <tr key={p.id} className={p.state === 'terminated' ? 'dim' : ''}>
              <td data-label="Pod / Class">
                <div className="mono">{p.id}</div>
                <div className="muted mono">
                  {p.class_id} · {shortGpu(p.gpu_type)} ({p.cloud.toLowerCase()}
                  {p.data_center ? `/${p.data_center}` : ''})
                </div>
              </td>
              <td data-label="State">
                <Pill spec={poolStatePill(p)} />
                {p.terminated_reason ? <div className="muted mono">{p.terminated_reason}</div> : null}
              </td>
              <td data-label="Lease">
                {p.lease ? (
                  <div>
                    <div className="mono">
                      #{p.lease.token} ({p.lease.kind})
                    </div>
                    <div className="muted mono">{p.lease.job_id}</div>
                  </div>
                ) : (
                  <span className="muted">none</span>
                )}
              </td>
              <td data-label="Deadline" className="n">
                {p.state === 'terminated' ? (
                  <span className="muted">-</span>
                ) : (
                  <div>
                    <div>{formatDuration(p.deadline_left_secs)} left</div>
                    <div className="muted mono">{p.deadline_at.slice(11, 16)}Z</div>
                  </div>
                )}
              </td>
              <td data-label="Cost so far" className="n">
                <div>{formatUsd(p.accrued_usd)}</div>
                <div className="muted mono">
                  {p.cost_per_hr !== null ? `$${p.cost_per_hr.toFixed(2)}/h` : '-'}
                </div>
              </td>
              <td data-label="Models" className="wrap">
                {p.models.length > 0 ? (
                  <span className="mono">{p.models.join(', ')}</span>
                ) : (
                  <span className="muted">none</span>
                )}
              </td>
              <td data-label="Uplink" className="n">
                {p.uplink_mbps !== null ? `${p.uplink_mbps.toFixed(1)} MB/s` : '-'}
              </td>
              <td data-label="Host key" className="mono" title={p.host_key ?? undefined}>
                {p.host_key ? p.host_key.slice(0, 32) : <span className="muted">-</span>}
              </td>
              <td data-label="Events">
                {p.events.length === 0 ? (
                  <span className="muted">none</span>
                ) : (
                  <details className="inline-details">
                    <summary className="mono">
                      {p.events.length} ({p.events[p.events.length - 1].kind})
                    </summary>
                    <ul className="attempt-list">
                      {p.events.map((e, i) => (
                        <li key={`${e.at}-${e.kind}-${i}`}>
                          <span className="mono">{e.kind}</span>{' '}
                          <span className="muted">{formatAgo(e.at, props.now)}</span>
                          {e.detail ? <div className="reason-line mono">{e.detail}</div> : null}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Pool(props: {state: Loadable<State>; now: number; onRetry: () => void}) {
  return (
    <Async what="the pod pool" data={props.state} onRetry={props.onRetry}>
      {(state) => {
        const pool = state.pool ?? [];
        const live = pool.filter((p) => p.state !== 'terminated');
        const ended = pool.filter((p) => p.state === 'terminated');
        const leased = live.filter((p) => p.state === 'leased').length;
        const idle = live.filter((p) => p.state === 'idle').length;
        const booting = live.filter((p) => p.state === 'booting').length;
        const liveRate = live.reduce((sum, p) => sum + (p.cost_per_hr ?? 0), 0);

        return (
          <div className="pool">
            <div className="kpis">
              <Kpi label="Live pool pods" value={live.length} />
              <Kpi label="Leased" value={leased} />
              <Kpi label="Idle (warm)" value={idle} />
              <Kpi label="Booting" value={booting} tone={booting > 0 ? 'warn' : undefined} />
              <Kpi label="Pool burn" value={`${formatUsd(liveRate)}/h`} note="compute rates of live pool pods" />
            </div>

            <h2>Live pool pods ({live.length})</h2>
            {live.length === 0 ? (
              <Empty title="No live pool pods">The pool is empty until a job is queued.</Empty>
            ) : (
              <PoolTable pods={live} now={props.now} />
            )}

            <details className="ended">
              <summary>Terminated pool pods ({ended.length})</summary>
              <PoolTable pods={ended} now={props.now} />
            </details>
          </div>
        );
      }}
    </Async>
  );
}
