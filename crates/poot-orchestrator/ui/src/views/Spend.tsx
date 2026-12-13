import React from 'react';
import type {HaltEntry, PlanSpend, SpendView, State} from '../api';
import {formatAgo, formatUsd, shortId} from '../model';
import {Async, Empty, Kpi, Pill} from '../ui';
import type {Loadable} from '../ui';

const EMPTY_SPEND: SpendView = {
  plans: [],
  account: {
    balance_usd: null,
    billing_mode: null,
    burn_usd_per_hr: 0,
    account_burn_usd_per_hr: null,
    account_burn_limit_usd_per_hr: null,
    reserve_usd: 1.0,
    total_liability_usd: 0,
    billing_pods: 0,
    checked_secs_ago: null,
    account_error: null,
  },
  halts: [],
};

function AccountStrip(props: {spend: SpendView}) {
  const {account} = props.spend;
  const headroom =
    account.balance_usd !== null
      ? account.balance_usd - account.total_liability_usd - account.reserve_usd
      : null;
  const balanceNote =
    account.balance_usd !== null
      ? `${account.billing_mode ?? 'account'}${account.checked_secs_ago !== null ? ` · checked ${account.checked_secs_ago}s ago` : ''}`
      : (account.account_error ?? 'RunPod balance not checked yet');
  const burnNote =
    account.account_burn_usd_per_hr !== null
      ? `${account.billing_pods} billing · account ${formatUsd(account.account_burn_usd_per_hr)}/h${account.account_burn_limit_usd_per_hr !== null ? ` / ${formatUsd(account.account_burn_limit_usd_per_hr)}/h` : ''}`
      : `${account.billing_pods} pod(s) / intent(s) in guard ledger`;
  const headroomTone = headroom !== null && headroom < 0 ? 'fail' : headroom !== null && headroom < 1 ? 'warn' : undefined;

  return (
    <div className="kpis">
      <Kpi label="Account balance" value={formatUsd(account.balance_usd)} note={balanceNote} />
      <Kpi label="Burn rate (ledger)" value={`${formatUsd(account.burn_usd_per_hr)}/h`} note={burnNote} />
      <Kpi
        label="Total liability"
        value={formatUsd(account.total_liability_usd)}
        note="remaining commitment to deadlines"
      />
      <Kpi
        label="Reserve floor"
        value={formatUsd(account.reserve_usd)}
        tone={headroomTone}
        note={headroom !== null ? `${formatUsd(headroom)} headroom` : 'PREPAID floor over liability'}
      />
    </div>
  );
}

function PlanSpendTable(props: {plans: PlanSpend[]; onOpen: (runId: string) => void}) {
  if (props.plans.length === 0) {
    return <Empty title="No plans recorded">Submitted plans and their guard ledger spend appear here.</Empty>;
  }
  return (
    <div className="tablewrap stack">
      <table>
        <thead>
          <tr>
            <th>Plan</th>
            <th className="n">Budget</th>
            <th className="n">Billed</th>
            <th className="n">Liability</th>
            <th className="n">Committed</th>
            <th className="n">Remaining</th>
            <th className="n">Max burn</th>
            <th className="n">Jobs</th>
          </tr>
        </thead>
        <tbody>
          {props.plans.map((p) => {
            const remaining = p.budget_usd !== null ? p.budget_usd - p.committed_usd : null;
            const over = remaining !== null && remaining < 0;
            return (
              <tr key={p.plan_id}>
                <td data-label="Plan" className="mono">
                  <button type="button" className="link mono" onClick={() => props.onOpen(p.plan_id)}>
                    {p.plan_id}
                  </button>{' '}
                  <span className="muted">{shortId(p.plan_id)}</span>
                </td>
                <td data-label="Budget" className="n">
                  {formatUsd(p.budget_usd)}
                </td>
                <td data-label="Billed" className="n">
                  {formatUsd(p.billed_usd)}
                </td>
                <td data-label="Liability" className="n">
                  {formatUsd(p.liability_usd)}
                </td>
                <td data-label="Committed" className="n">
                  {formatUsd(p.committed_usd)}
                </td>
                <td data-label="Remaining" className={`n${over ? ' tone-fail' : ''}`}>
                  {formatUsd(remaining)}
                </td>
                <td data-label="Max burn" className="n">
                  {p.max_burn_usd_per_hour !== null ? `${formatUsd(p.max_burn_usd_per_hour)}/h` : '-'}
                </td>
                <td data-label="Jobs" className="n">
                  {p.active_jobs}/{p.total_jobs} active
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function HaltsTable(props: {halts: HaltEntry[]; now: number}) {
  if (props.halts.length === 0) {
    return <Empty title="No halts">No spend halt has been latched.</Empty>;
  }
  return (
    <div className="tablewrap stack">
      <table>
        <thead>
          <tr>
            <th className="n">ID</th>
            <th>Status</th>
            <th>Kind</th>
            <th>Set</th>
            <th>Reason</th>
            <th>Cleared</th>
          </tr>
        </thead>
        <tbody>
          {props.halts.map((h) => (
            <tr key={h.id} className={h.active ? '' : 'dim'}>
              <td data-label="ID" className="n mono">
                {h.id}
              </td>
              <td data-label="Status">
                <Pill spec={h.active ? {label: 'LATCHED', tone: 'fail'} : {label: 'cleared', tone: 'idle'}} />
              </td>
              <td data-label="Kind" className="mono">
                {h.kind}
                {h.pod_id ? ` (${h.pod_id})` : ''}
              </td>
              <td data-label="Set" className="muted">
                {formatAgo(h.set_at, props.now)}
              </td>
              <td data-label="Reason" className="wrap mono">
                {h.reason}
              </td>
              <td data-label="Cleared" className="wrap muted">
                {h.cleared_at ? (
                  <>
                    {formatAgo(h.cleared_at, props.now)}
                    {h.clear_reason ? ` (${h.clear_reason})` : ''}
                  </>
                ) : (
                  'active'
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Spend(props: {
  state: Loadable<State>;
  now: number;
  onOpen: (runId: string) => void;
  onRetry: () => void;
}) {
  return (
    <Async what="spend and halts" data={props.state} onRetry={props.onRetry}>
      {(state) => {
        const spend = state.spend ?? EMPTY_SPEND;
        const activeHalts = spend.halts.filter((h) => h.active);

        return (
          <div className="spend">
            {activeHalts.length > 0 ? (
              <div className="callout tone-fail" role="alert">
                <strong>
                  {activeHalts.length} spend halt(s) latched: creates are refused until cleared by a human.
                </strong>{' '}
                <span className="mono">
                  {activeHalts.map((h) => `#${h.id} ${h.kind}: ${h.reason}`).join(' | ')}
                </span>
              </div>
            ) : null}

            <p className="muted" style={{marginTop: '0.8rem'}}>
              Every billed and liability figure below comes from the SpendGuard ledger (compute + container disk).
            </p>

            <AccountStrip spend={spend} />

            <h2>Per-plan budget, billed and liability ({spend.plans.length})</h2>
            <PlanSpendTable plans={spend.plans} onOpen={props.onOpen} />

            <h2>Halts ({activeHalts.length} active / {spend.halts.length} total)</h2>
            <HaltsTable halts={spend.halts} now={props.now} />
          </div>
        );
      }}
    </Async>
  );
}
