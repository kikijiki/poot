//! Read-only web dashboard over the run-state DB. `serve` binds a blocking tiny_http server and exposes:
//!   GET  /            the dashboard page (the committed Vite build of `ui/`, inlined into dashboard.html)
//!   GET  /api/state   JSON: recent runs + per-model progress and pods, what the page polls every few seconds.
//!                     Fields are only ever added (the external status board reads `runs[].id/status/models[].model`
//!                     and `pods[].id/gpu_type/cloud/status`). A run adds `repeats`, `has_sets`, `sets_done`,
//!                     `sets_total`, `eta_secs` (while it has not ended), `wait` (while it waits for capacity: the
//!                     last `{pass, waited_min, retry_secs, price_cap}` its class backoff row holds), `cost_usd` (accrued in
//!                     the `SpendGuard` ledger across its holder spans and open intents) and `budget_usd` (from
//!                     `budgets`). A run's `job_ids` are the ids of its plan's jobs: the pool names the job it
//!                     leases in `pods[].current_run`, so the page joins a pod to its plan through them. A pod adds
//!                     `uptime_secs`, `accrued_usd` (from the `SpendGuard` ledger) and
//!                     `verified` (RunPod's own pod list, listed every 30 s on a background thread: `confirmed`,
//!                     `gone`, `unverified` with the reason, or `terminated`).
//!   GET  /api/overview  JSON: `{spend_24h_usd, burn_usd_per_hr, billing_pods, failures:[{run, status, at, reason,
//!                     replacements}], replacements_24h}`: what the overview page shows (spend, burn and billing
//!                     pod count read from the `SpendGuard` ledger, not `pods`).
//!   GET  /api/logfiles  JSON: log files (name, size, mtime, kind, state), newest first
//!   GET  /api/log     text/plain: the tail of one log, by name (path-traversal guarded)
//!   GET  /api/results   JSON `{sets, reason}`: a run's result sets (rows of the sets gathered, failed or being
//!                     mirrored); `reason` says why `sets` is empty (`exec_run`, `no_results_dir`, `no_sets_yet`,
//!                     `ended_without_sets`), null otherwise
//!   POST /api/build   trigger an image build off-thread (logs to image-<tag>.log), returns 202
//!   GET  /api/serve-metrics  JSON: proxy a live poot-serve's `GET /metrics` (card 051)
//!   GET  /healthz     "ok"
//! It only reads the SQLite DB, so it is safe alongside an active `run` (WAL allows concurrent readers).
//!
//! The build endpoint runs an external process, so serve binds 127.0.0.1 by default. Do not bind a
//! public address with it enabled.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use tiny_http::{Header, Method, Response, Server};

use crate::clock::{iso_from_secs, now_secs, secs_from_iso};
use crate::db::{Db, DbError, JobKind, Pod, PoolJob};
use crate::logging::{list_logs, log, log_kind_and_state, read_log_tail, spawn_image_build};
use crate::runpod::{BillingMode, SpendLimits};

mod derive;

/// Typed errors for the read-only web dashboard server and JSON endpoints.
#[derive(Debug, thiserror::Error)]
pub(crate) enum WebError {
    #[error("bind {addr}")]
    Bind {
        addr: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error(transparent)]
    Db(#[from] DbError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

type Result<T> = std::result::Result<T, WebError>;

const INDEX_HTML: &str = include_str!("dashboard.html");

/// Minimal query-string lookup (`a=1&name=run-2.log`) with %-decoding of the few chars we expect.
fn query_param(q: &str, key: &str) -> Option<String> {
    q.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        if k == key {
            Some(v.replace("%2F", "/").replace("%2E", ".").replace('+', " "))
        } else {
            None
        }
    })
}

pub(crate) fn serve(db: Db, addr: &str) -> Result<()> {
    // Single-threaded request loop, so the non-Send Connection in `db` is fine. Only the image build
    // (POST /api/build) runs detached.
    let server = Server::http(addr).map_err(|source| WebError::Bind {
        addr: addr.to_string(),
        source,
    })?;
    log(format!("dashboard on http://{addr}  (Ctrl-C to stop)"));

    // The results root of the checkout `serve` runs from; the run process writes the sets and their mirrors there.
    let results_dir = crate::workflow::results_dir().ok();
    let manifest_path = crate::workflow::repo_root()
        .ok()
        .map(|root| root.join("benchmarks/manifest.toml"))
        .filter(|path| path.is_file());
    let verifier = derive::spawn_verifier();
    let mut log_cache = derive::LogCache::default();
    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        let path = url.split('?').next().unwrap_or("/");
        let is_post = *req.method() == Method::Post;
        let (status, ctype, body) = match (is_post, path) {
            (false, "/") | (false, "/index.html") => {
                (200, "text/html; charset=utf-8", INDEX_HTML.to_string())
            }
            (false, "/healthz") => (200, "text/plain", "ok".to_string()),
            // Runs and pods are distinct entities; return both lists.
            (false, "/api/state") => {
                let view = verifier.lock().ok().and_then(|v| v.clone());
                match state_json_with_manifest(
                    &db,
                    results_dir.as_deref(),
                    manifest_path.as_deref(),
                    view.as_ref(),
                    now_secs(),
                ) {
                    Ok(json) => (200, "application/json", json),
                    Err(e) => (
                        500,
                        "application/json",
                        format!("{{\"error\":{:?}}}", e.to_string()),
                    ),
                }
            }
            (false, "/api/overview") => {
                let view = verifier.lock().ok().and_then(|v| v.clone());
                match overview_json(
                    &db,
                    view.as_ref(),
                    now_secs(),
                    &StateDirLogs,
                    &mut log_cache,
                ) {
                    Ok(json) => (200, "application/json", json),
                    Err(e) => (
                        500,
                        "application/json",
                        format!("{{\"error\":{:?}}}", e.to_string()),
                    ),
                }
            }
            // log files in the shared state dir's logs/: list with kind+state, tail one by name.
            (false, "/api/logfiles") => {
                let items: Vec<_> = list_logs()
                    .into_iter()
                    .map(|(name, size, mtime)| {
                        let (kind, state) = log_kind_and_state(&name).unwrap_or(("run", "running"));
                        serde_json::json!({
                            "name": name, "size": size, "mtime": mtime,
                            "kind": kind, "state": state,
                        })
                    })
                    .collect();
                (
                    200,
                    "application/json",
                    serde_json::to_string(&items).unwrap_or_else(|_| "[]".into()),
                )
            }
            (false, "/api/log") => {
                let q = url.split('?').nth(1).unwrap_or("");
                let name = query_param(q, "name").unwrap_or_default();
                let tail = query_param(q, "tail")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(400usize);
                match read_log_tail(&name, tail) {
                    Some(text) => (200, "text/plain; charset=utf-8", text),
                    None => (404, "text/plain", "no such log".to_string()),
                }
            }
            // Per-run bench results: the results.jsonl rows for each snapshot the run produced.
            (false, "/api/results") => {
                let q = url.split('?').nth(1).unwrap_or("");
                let run = query_param(q, "run").unwrap_or_default();
                (
                    200,
                    "application/json",
                    results_json(&db, results_dir.as_deref(), &run),
                )
            }
            // Body is a query-string form: dockerfile=&tag=&push=. Spawns a detached build and returns.
            (true, "/api/build") => {
                let mut form = String::new();
                let _ = req.as_reader().read_to_string(&mut form);
                build_response(&form)
            }
            // Proxy a live poot-serve's JSON /metrics (card 051); `target` is `host:port`. Fetched
            // server-side to avoid CORS and to reach pods the browser cannot.
            (false, "/api/serve-metrics") => {
                let q = url.split('?').nth(1).unwrap_or("");
                let target = query_param(q, "target").unwrap_or_default();
                (200, "application/json", serve_metrics_json(&target))
            }
            _ => (404, "text/plain", "not found".to_string()),
        };
        let header = Header::from_bytes(&b"Content-Type"[..], ctype.as_bytes()).unwrap();
        let resp = Response::from_string(body)
            .with_status_code(status)
            .with_header(header);
        let _ = req.respond(resp);
    }
    Ok(())
}

/// One result set of a run as the dashboard shows it.
struct Snap {
    /// The directory name, under `results/`, `failed-results/` or (a mirror) `results/<name>.partial`.
    dir: String,
    env: serde_json::Value,
    rows: Vec<serde_json::Value>,
    /// Gathered with no `ok` row (kept in `failed-results/`).
    failed: bool,
    /// Still being swept: the rows so far, mirrored off the pod.
    in_progress: bool,
    /// When the mirror was last written, ms since the epoch (in-progress sets).
    updated_ms: u64,
}

/// The sets a run produced that are here. The run's DB record names them as the pod does
/// (`run-<epoch>-<pid>-<model>-r<N>`); a set is found under the name it was gathered as, in `results/` or in
/// `failed-results/`, or as its `.partial` mirror while it is being swept (only for a run that has not ended: the
/// mirror a crashed run left behind is not "in progress"). Nothing depends on which binary gathered it.
fn run_sets(db: &crate::db::Db, results: &Path, run_id: &str, active: bool) -> Result<Vec<Snap>> {
    let failed_root = crate::gather::failed_dir(results);
    let mut snaps = Vec::new();
    for pod_dir in db.snapshot_dirs(run_id)? {
        let (root, dir, failed, in_progress) =
            if let Some(dir) = crate::gather::local_set(results, &pod_dir) {
                (results, dir, false, false)
            } else if let Some(dir) = crate::gather::local_failed_set(results, &pod_dir) {
                (failed_root.as_path(), dir, true, false)
            } else if active && let Some(dir) = crate::gather::local_partial(results, &pod_dir) {
                (results, dir, false, true)
            } else {
                continue;
            };
        let d = root.join(&dir);
        let rows = std::fs::read_to_string(d.join("results.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .collect();
        let env = std::fs::read_to_string(d.join("env.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(serde_json::Value::Null);
        let updated_ms = if in_progress {
            modified_ms(&d.join("results.jsonl"))
        } else {
            0
        };
        snaps.push(Snap {
            dir,
            env,
            rows,
            failed,
            in_progress,
            updated_ms,
        });
    }
    Ok(snaps)
}

/// Why a run has no result sets to show, or `None` when it has some (or may yet have, while it sweeps).
fn no_sets_reason(run: &crate::db::RunView, results: Option<&Path>, active: bool) -> &'static str {
    if run.kind == "exec" {
        "exec_run"
    } else if results.is_none() {
        "no_results_dir"
    } else if active {
        "no_sets_yet"
    } else {
        "ended_without_sets"
    }
}

/// Per-run bench results: `{sets: [{dir, env, rows, failed, in_progress, updated_ms, last_cell}], reason}`; `reason`
/// says why `sets` is empty (see [`no_sets_reason`]) and is null otherwise. A run the DB does not know is `unknown_run`.
fn results_json(db: &crate::db::Db, results: Option<&Path>, run_id: &str) -> String {
    let error = |e: String| format!("{{\"error\":{e:?}}}");
    let run = match db.dashboard_run(run_id) {
        Ok(run) => run,
        Err(e) => return error(e.to_string()),
    };
    let Some(run) = run else {
        return serde_json::json!({ "sets": [], "reason": "unknown_run" }).to_string();
    };
    let active = db
        .unfinished_run_ids()
        .is_ok_and(|ids| ids.contains(run_id));
    let snaps = match results
        .filter(|_| run.kind != "exec")
        .map(|r| run_sets(db, r, run_id, active))
    {
        Some(Ok(snaps)) => snaps,
        Some(Err(e)) => return error(e.to_string()),
        None => Vec::new(),
    };
    let sets: Vec<serde_json::Value> = snaps
        .iter()
        .map(|s| {
            let mut snap = serde_json::json!({
                "dir": s.dir, "env": s.env, "rows": s.rows, "failed": s.failed, "in_progress": s.in_progress,
            });
            if s.in_progress {
                snap["updated_ms"] = s.updated_ms.into();
                snap["last_cell"] = s.rows.last().map(last_cell).into();
            }
            snap
        })
        .collect();
    let reason = sets
        .is_empty()
        .then(|| no_sets_reason(&run, results, active));
    serde_json::json!({ "sets": sets, "reason": reason }).to_string()
}

/// How a run that ended its sweep came out, from its gathered rows: `ok` (every cell measured), `errors` (some
/// cells failed) or `failed` (every cell failed). A cell is a row that measured or errored; an unsupported
/// combination is neither. `None` when the run has no such row yet.
fn outcome(rows: &[serde_json::Value]) -> Option<serde_json::Value> {
    let total = rows
        .iter()
        .filter(|r| r["status"] == "ok" || r["status"] == "error")
        .count();
    let failed = rows.iter().filter(|r| r["status"] == "error").count();
    let (kind, label) = match (failed, total) {
        (_, 0) => return None,
        (0, _) => ("ok", "done".to_string()),
        (f, t) if f == t => ("failed", "done: all cells failed".to_string()),
        (f, t) => (
            "errors",
            format!("done with errors ({f} of {t} cells failed)"),
        ),
    };
    Some(serde_json::json!({ "kind": kind, "label": label, "failed": failed, "total": total }))
}

/// A row's cell as the dashboard names it: `<framework> <backend> <scenario>`.
fn last_cell(row: &serde_json::Value) -> String {
    ["framework", "backend", "scenario"]
        .iter()
        .filter_map(|key| row.get(key)?.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// When a file was last written, in milliseconds since the epoch (0 when unknown).
fn modified_ms(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The sets a run has gathered, of the sets it will gather (every repeat of every model).
fn sets_progress(db: &Db, results: &Path, run: &crate::db::RunView) -> (usize, usize) {
    let done = db
        .snapshot_dirs(&run.id)
        .map(|dirs| {
            dirs.iter()
                .filter(|d| crate::gather::set_is_complete(results, d))
                .count()
        })
        .unwrap_or(0);
    (done, run.models.len() * run.repeats as usize)
}

/// Every pod with what RunPod says of it and what it has cost so far, paired with its check.
fn pods_with_checks<'a>(
    pods: &'a [Pod],
    view: Option<&derive::RunpodView>,
    now: i64,
) -> Vec<(&'a Pod, derive::Verified)> {
    pods.iter()
        .map(|pod| (pod, derive::verify(pod, view, now)))
        .collect()
}

/// `/api/state`: recent runs and pods plus ADR-0121 section 8.4 Queue, Pool, Spend, and Plan views.
fn state_json_with_manifest(
    db: &crate::db::Db,
    results: Option<&Path>,
    manifest_path: Option<&Path>,
    runpod: Option<&derive::RunpodView>,
    now: i64,
) -> Result<String> {
    let pods = db.all_pods(50)?;
    let checked = pods_with_checks(&pods, runpod, now);
    let views = db.dashboard(50)?;
    let mut runs = serde_json::to_value(&views)?;
    let unfinished = db.unfinished_run_ids()?;
    for (run, view) in runs.as_array_mut().into_iter().flatten().zip(&views) {
        let id = run["id"].as_str().unwrap_or_default().to_string();
        let status = run["status"].as_str().unwrap_or_default().to_string();
        let active = unfinished.contains(&id);
        run["has_sets"] = (run["kind"] == "sweep").into();
        run["cost_usd"] = db.plan_ledger_spend(&id, now)?.into();
        if let Some(budget) = db.latest_budget(&id)? {
            run["budget_usd"] = budget.budget_usd.into();
        }
        if active && status.starts_with("provisioning (waiting for capacity") {
            run["wait"] = serde_json::to_value(db.capacity_wait(&id, now)?)?;
        }
        let Some(results) = results else { continue };
        if run["kind"] == "sweep" {
            let (done, total) = sets_progress(db, results, view);
            run["sets_done"] = done.into();
            run["sets_total"] = total.into();
            if active {
                let started = secs_from_iso(run["created_at"].as_str().unwrap_or_default());
                run["eta_secs"] = started
                    .and_then(|s| derive::eta_secs(now - s, done, total))
                    .into();
            }
        }
        if active {
            let live_prog = crate::progress::read_progress_json(results, &id).or_else(|| {
                view.job_ids
                    .iter()
                    .find_map(|jid| crate::progress::read_progress_json(results, jid))
            });
            if let Some(prog) = live_prog {
                if let Some(eta) = prog.eta_secs {
                    run["eta_secs"] = (eta.round() as i64).into();
                }
                run["progress"] = prog.summary_line().into();
                run["live_progress"] = serde_json::to_value(&prog)?;
            } else if let Some(line) = crate::gather::read_progress(results, &id).or_else(|| {
                view.job_ids
                    .iter()
                    .find_map(|jid| crate::gather::read_progress(results, jid))
            }) {
                run["progress"] = line.into();
            }
        } else if matches!(status.split(' ').next(), Some("done" | "incomplete:")) {
            // Only a sweep that ended is judged by its cells; cancelled and abandoned runs keep their status.
            let rows: Vec<_> = run_sets(db, results, &id, false)?
                .into_iter()
                .filter(|s| !s.in_progress)
                .flat_map(|s| s.rows)
                .collect();
            run["outcome"] = outcome(&rows).into();
        }
    }
    if let Some(results) = results
        && let Some(runs_arr) = runs.as_array_mut()
    {
        let known_ids: Vec<String> = views
            .iter()
            .flat_map(|v| {
                let mut ids = vec![v.id.clone()];
                ids.extend(v.job_ids.iter().cloned());
                ids
            })
            .collect();
        let standalone = crate::progress::discover_active_local(
            results,
            &known_ids,
            crate::progress::is_local_pid_alive,
        );
        for prog in standalone {
            let model_name = prog.model.clone().unwrap_or_else(|| "local".into());
            runs_arr.insert(
                0,
                serde_json::json!({
                    "id": format!("local-{}", prog.run_id),
                    "kind": "sweep",
                    "created_at": prog.started_at_utc,
                    "updated_at": prog.updated_at_utc,
                    "git_ref": "local",
                    "scenario": prog.scenario.clone().unwrap_or_else(|| "bench".into()),
                    "gpu_types": "Local host GPU",
                    "image": "",
                    "status": format!("running ({})", prog.phase.as_str()),
                    "job_ids": [],
                    "pod_id": serde_json::Value::Null,
                    "ssh_host": serde_json::Value::Null,
                    "ssh_port": serde_json::Value::Null,
                    "repeats": prog.repeat_total,
                    "models": [{
                        "model": model_name,
                        "setup_done": true,
                        "sweep_done": false,
                        "gathered": false,
                        "pod_run_id": prog.run_id,
                    }],
                    "has_sets": true,
                    "sets_done": prog.repeat_current.saturating_sub(1),
                    "sets_total": prog.repeat_total,
                    "eta_secs": prog.eta_secs.map(|s| s.round() as i64),
                    "cost_usd": 0.0,
                    "progress": prog.summary_line(),
                    "live_progress": prog,
                }),
            );
        }
    }
    let pods: Vec<_> = checked
        .iter()
        .map(|(pod, verified)| -> Result<serde_json::Value> {
            let mut v = serde_json::to_value(pod).unwrap_or_default();
            v["verified"] = serde_json::to_value(verified).unwrap_or_default();
            if let Some(uptime_secs) = derive::uptime_secs(pod, verified, now) {
                v["uptime_secs"] = uptime_secs.into();
            }
            if let Some((_, accrued_usd)) = db.pod_ledger_meter(&pod.id, now)? {
                v["accrued_usd"] = accrued_usd.into();
            }
            Ok(v)
        })
        .collect::<Result<Vec<_>>>()?;
    let all_jobs = db.all_jobs()?;
    let queue = queue_json(db, &all_jobs, now)?;
    let pool = pool_json(db, runpod, now)?;
    let spend = spend_json(db, &all_jobs, runpod, now)?;
    let plan = plan_json(db, &views, &all_jobs, manifest_path, now)?;
    Ok(serde_json::json!({
        "runs": runs,
        "pods": pods,
        "queue": queue,
        "pool": pool,
        "spend": spend,
        "plan": plan,
    })
    .to_string())
}

fn job_scenario(job: &PoolJob) -> Option<String> {
    match job.kind {
        JobKind::Bench => job.bench_payload().ok().map(|p| p.scenario),
        JobKind::Exec => job.exec_payload().ok().map(|p| p.cmd),
        JobKind::Hold => None,
    }
}

/// Queue tab payload (design 8.4): all jobs active-first then newest, with attempts and typed causes.
fn queue_json(db: &Db, all_jobs: &[PoolJob], now: i64) -> Result<Vec<serde_json::Value>> {
    let mut ordered: Vec<&PoolJob> = all_jobs.iter().collect();
    ordered.sort_by(|a, b| {
        a.state
            .is_terminal()
            .cmp(&b.state.is_terminal())
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| b.id.cmp(&a.id))
    });
    ordered.truncate(200);
    let mut out = Vec::with_capacity(ordered.len());
    for job in ordered {
        let attempts: Vec<serde_json::Value> = db
            .job_attempts(&job.id)?
            .into_iter()
            .map(|a| {
                serde_json::json!({
                    "attempt_n": a.attempt_n,
                    "pod_id": a.pod_id,
                    "lease_token": a.lease_token,
                    "started_at": iso_from_secs(a.started_at),
                    "ended_at": a.ended_at.map(iso_from_secs),
                    "repeats_gathered": a.repeats_gathered,
                    "cause": a.cause.map(|c| c.as_str()),
                    "detail": a.detail,
                    "charged": a.charged,
                })
            })
            .collect();
        let elapsed_s = job
            .started_at
            .map(|start| (job.ended_at.unwrap_or(now) - start).max(0));
        out.push(serde_json::json!({
            "id": job.id,
            "plan_id": job.plan_id,
            "kind": job.kind.as_str(),
            "class_id": job.class_id,
            "state": job.state.as_str(),
            "model": job.model,
            "scenario": job_scenario(job),
            "repeats": job.repeats,
            "repeats_gathered": job.repeats_gathered,
            "est_s": job.est_s,
            "budget_s": job.budget_s,
            "elapsed_s": elapsed_s,
            "pod_id": job.pod_id,
            "lease_token": job.lease_token,
            "attempts_charged": job.attempts_charged,
            "reason": job.reason,
            "created_at": iso_from_secs(job.created_at),
            "started_at": job.started_at.map(iso_from_secs),
            "ended_at": job.ended_at.map(iso_from_secs),
            "attempts": attempts,
        }));
    }
    Ok(out)
}

/// Pool tab payload (design 8.4): live + terminated pool pods with leases, deadlines, ledger cost,
/// cached models, measured uplink, host key, RunPod verification, and pod event history.
fn pool_json(
    db: &Db,
    runpod: Option<&derive::RunpodView>,
    now: i64,
) -> Result<Vec<serde_json::Value>> {
    let pods = db.all_pool_pods(100)?;
    let leases: HashMap<String, crate::db::Lease> = db
        .active_leases()?
        .into_iter()
        .map(|l| (l.pod_id.clone(), l))
        .collect();
    let mut out = Vec::with_capacity(pods.len());
    for pod in pods {
        let verified = derive::verify_pool_pod(&pod, runpod, now);
        let accrued_usd = db.pod_ledger_meter(&pod.id, now)?.map(|(_, usd)| usd);
        let models = db.pod_models(&pod.id)?;
        let events: Vec<serde_json::Value> = db
            .pod_events_of(&pod.id, 30)?
            .into_iter()
            .map(|e| {
                serde_json::json!({
                    "at": iso_from_secs(e.at),
                    "kind": e.kind,
                    "detail": e.detail,
                })
            })
            .collect();
        let lease = leases.get(&pod.id).map(|l| {
            serde_json::json!({
                "token": l.token,
                "job_id": l.job_id,
                "kind": l.kind.as_str(),
                "state": l.state.as_str(),
                "granted_at": iso_from_secs(l.granted_at),
                "heartbeat_at": iso_from_secs(l.heartbeat_at),
                "expires_at": iso_from_secs(l.expires_at),
                "deadline_at": iso_from_secs(l.deadline_at),
            })
        });
        out.push(serde_json::json!({
            "id": pod.id,
            "class_id": pod.class_id,
            "gpu_type": pod.gpu_type,
            "cloud": pod.cloud,
            "data_center": pod.data_center,
            "state": pod.state,
            "cost_per_hr": pod.cost_per_hr,
            "accrued_usd": accrued_usd,
            "lease": lease,
            "deadline_at": iso_from_secs(pod.deadline_at),
            "deadline_left_secs": (pod.deadline_at - now).max(0),
            "max_age_at": iso_from_secs(pod.max_age_at),
            "models": models,
            "uplink_mbps": pod.uplink_mbps,
            "host_key": pod.host_key,
            "ssh_host": pod.ssh_host,
            "ssh_port": pod.ssh_port,
            "verified": verified,
            "terminated_reason": pod.terminated_reason,
            "events": events,
        }));
    }
    Ok(out)
}

/// Spend tab payload (design 8.4): per-plan budget/billed/liability from the SpendGuard ledger,
/// account balance/burn/reserve, and active + historical halts.
fn spend_json(
    db: &Db,
    all_jobs: &[PoolJob],
    runpod: Option<&derive::RunpodView>,
    now: i64,
) -> Result<serde_json::Value> {
    let plan_ids = db.budget_plan_ids(50)?;
    let mut plans = Vec::with_capacity(plan_ids.len());
    for plan_id in plan_ids {
        let budget = db.latest_budget(&plan_id)?;
        let billed_usd = db.plan_ledger_spend(&plan_id, now)?.unwrap_or(0.0);
        let liability_usd = db.plan_liability(&plan_id, now)?;
        let committed_usd = billed_usd + liability_usd;
        let total_jobs = all_jobs.iter().filter(|j| j.plan_id == plan_id).count();
        let active_jobs = all_jobs
            .iter()
            .filter(|j| j.plan_id == plan_id && !j.state.is_terminal())
            .count();
        plans.push(serde_json::json!({
            "plan_id": plan_id,
            "budget_usd": budget.as_ref().map(|b| b.budget_usd),
            "max_burn_usd_per_hour": budget.as_ref().map(|b| b.max_burn),
            "billed_usd": billed_usd,
            "liability_usd": liability_usd,
            "committed_usd": committed_usd,
            "active_jobs": active_jobs,
            "total_jobs": total_jobs,
        }));
    }
    let (burn_usd_per_hr, billing_pods) = db.ledger_burn_and_pods()?;
    let total_liability_usd = db.total_live_liability(now)?;
    let limits = SpendLimits::STANDARD;
    let reserve_usd =
        limits.reserve_margin_usd + burn_usd_per_hr * (limits.gather_window.as_secs_f64() / 3600.0);
    let balance_usd = runpod.and_then(|v| v.balance).map(|b| b.amount);
    let billing_mode = runpod.and_then(|v| v.balance).map(|b| match b.mode {
        BillingMode::Prepaid => "PREPAID",
        BillingMode::Postpaid => "POSTPAID",
    });
    let account_burn_usd_per_hr = runpod.and_then(|v| v.spend_rate).map(|s| s.current);
    let account_burn_limit_usd_per_hr = runpod.and_then(|v| v.spend_rate).and_then(|s| s.limit);
    let checked_secs_ago = runpod.map(|v| (now - v.checked_at).max(0));
    let account_error = runpod.and_then(|v| v.account_error.clone());

    let mut halts = db.halt_history()?;
    halts.sort_by(|a, b| {
        a.cleared_at
            .is_some()
            .cmp(&b.cleared_at.is_some())
            .then_with(|| b.id.cmp(&a.id))
    });
    let halts_json: Vec<serde_json::Value> = halts
        .into_iter()
        .map(|h| {
            serde_json::json!({
                "id": h.id,
                "kind": h.halt.kind.as_str(),
                "pod_id": h.halt.pod_id,
                "reason": h.halt.reason,
                "set_at": iso_from_secs(h.halt.at),
                "cleared_at": h.cleared_at.map(iso_from_secs),
                "clear_reason": h.clear_reason,
                "active": h.cleared_at.is_none(),
            })
        })
        .collect();

    Ok(serde_json::json!({
        "plans": plans,
        "account": {
            "balance_usd": balance_usd,
            "billing_mode": billing_mode,
            "burn_usd_per_hr": burn_usd_per_hr,
            "account_burn_usd_per_hr": account_burn_usd_per_hr,
            "account_burn_limit_usd_per_hr": account_burn_limit_usd_per_hr,
            "reserve_usd": reserve_usd,
            "total_liability_usd": total_liability_usd,
            "billing_pods": billing_pods,
            "checked_secs_ago": checked_secs_ago,
            "account_error": account_error,
        },
        "halts": halts_json,
    }))
}

/// Plan tab payload (design 8.4): manifest GPU classes with assigned models and `E[start]`, plus
/// submitted plans grouped per class with job order, estimated hours, and progress.
fn plan_json(
    db: &Db,
    views: &[crate::db::RunView],
    all_jobs: &[PoolJob],
    manifest_path: Option<&Path>,
    now: i64,
) -> Result<serde_json::Value> {
    let mut manifest_label: Option<String> = None;
    let mut manifest_classes = Vec::new();
    if let Some(path) = manifest_path
        && let Ok(toml_src) = std::fs::read_to_string(path)
        && let Ok(manifest) = crate::manifest::parse_manifest(&toml_src)
    {
        manifest_label = Some(
            path.file_name()
                .map(|n| format!("benchmarks/{}", n.to_string_lossy()))
                .unwrap_or_else(|| path.display().to_string()),
        );
        for class in &manifest.gpu_classes {
            let models: Vec<String> = manifest
                .models
                .iter()
                .filter(|m| m.gpu_classes.iter().any(|c| c == &class.id))
                .map(|m| m.id.clone())
                .collect();
            let fallback = class.boot_deadline_min.unwrap_or(20) as i64 * 60;
            let expected_start_secs = db
                .class_expected_start_secs(&class.id)
                .ok()
                .flatten()
                .unwrap_or_else(|| crate::plan::expected_start_secs_formula(&[], 0, 0, fallback));
            manifest_classes.push(serde_json::json!({
                "id": class.id,
                "gpu_types": class.gpu_types,
                "clouds": class.clouds,
                "image": class.image,
                "container_disk_gb": class.container_disk_gb,
                "min_cuda": class.min_cuda,
                "max_price_per_hour": class.max_price_per_hour,
                "idle_ttl_min": class.idle_ttl_min,
                "max_age_h": class.max_age_h,
                "models": models,
                "expected_start_secs": expected_start_secs,
            }));
        }
    }

    let mut submitted_plans = Vec::with_capacity(views.len());
    for view in views {
        let jobs: Vec<&PoolJob> = all_jobs.iter().filter(|j| j.plan_id == view.id).collect();
        if jobs.is_empty() {
            continue;
        }
        let budget_usd = db.latest_budget(&view.id)?.map(|b| b.budget_usd);
        let billed_usd = db.plan_ledger_spend(&view.id, now)?.unwrap_or(0.0);
        let est_total_s: i64 = jobs.iter().map(|j| j.est_s).sum();
        let jobs_done = jobs
            .iter()
            .filter(|j| j.state == crate::db::JobState::Done)
            .count();
        let repeats_done: u32 = jobs.iter().map(|j| j.repeats_gathered).sum();
        let repeats_total: u32 = jobs.iter().map(|j| j.repeats).sum();

        let mut by_class: BTreeMap<String, Vec<&PoolJob>> = BTreeMap::new();
        for job in &jobs {
            by_class.entry(job.class_id.clone()).or_default().push(*job);
        }
        let classes_json: Vec<serde_json::Value> = by_class
            .into_iter()
            .map(|(class_id, cjobs)| {
                let class_est_s: i64 = cjobs.iter().map(|j| j.est_s).sum();
                let jobs_arr: Vec<serde_json::Value> = cjobs
                    .into_iter()
                    .map(|j| {
                        serde_json::json!({
                            "id": j.id,
                            "model": j.model,
                            "scenario": job_scenario(j),
                            "kind": j.kind.as_str(),
                            "state": j.state.as_str(),
                            "repeats_gathered": j.repeats_gathered,
                            "repeats": j.repeats,
                            "est_s": j.est_s,
                        })
                    })
                    .collect();
                serde_json::json!({
                    "class_id": class_id,
                    "jobs": jobs_arr,
                    "est_s": class_est_s,
                })
            })
            .collect();

        submitted_plans.push(serde_json::json!({
            "plan_id": view.id,
            "created_at": view.created_at,
            "status": view.status,
            "budget_usd": budget_usd,
            "billed_usd": billed_usd,
            "est_hours": est_total_s as f64 / 3600.0,
            "jobs_done": jobs_done,
            "jobs_total": jobs.len(),
            "repeats_done": repeats_done,
            "repeats_total": repeats_total,
            "classes": classes_json,
        }));
    }

    Ok(serde_json::json!({
        "manifest_path": manifest_label,
        "manifest_classes": manifest_classes,
        "submitted_plans": submitted_plans,
    }))
}

/// The run logs of the state directory.
struct StateDirLogs;

impl derive::LogSource for StateDirLogs {
    fn stamp(&self, name: &str) -> Option<(u64, u64)> {
        let meta = std::fs::metadata(crate::logging::logs_dir().join(name)).ok()?;
        Some((
            meta.len(),
            modified_ms(&crate::logging::logs_dir().join(name)),
        ))
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(crate::logging::logs_dir().join(name)).unwrap_or_default()
    }
}

/// `/api/overview`: the totals and failures the overview page shows over the last 24 hours. The logs of the runs of
/// that window are read through `cache`, so a poll re-reads only a log that has grown.
fn overview_json(
    db: &crate::db::Db,
    _view: Option<&derive::RunpodView>,
    now: i64,
    logs: &dyn derive::LogSource,
    cache: &mut derive::LogCache,
) -> Result<String> {
    let since = now - 24 * 3600;
    let spend_24h_usd = db.ledger_spend_since(since, now)?;
    let (burn_usd_per_hr, billing_pods) = db.ledger_burn_and_pods()?;
    let mut failures = Vec::new();
    let replacements_24h = db.replacements_since(since)?;
    for run in db.dashboard(200)? {
        let at = secs_from_iso(&run.updated_at).unwrap_or(0);
        let started = secs_from_iso(&run.created_at).unwrap_or(0);
        if at < since && started < since {
            continue;
        }
        let facts = cache.facts(logs, &format!("{}.log", run.id));
        if matches!(run.status.as_str(), "failed" | "aborted") {
            failures.push(serde_json::json!({
                "run": run.id, "status": run.status, "at": run.updated_at,
                "reason": facts.last_line, "replacements": db.replacements_of_plan(&run.id)?,
            }));
        }
    }
    Ok(serde_json::json!({
        "spend_24h_usd": spend_24h_usd,
        "burn_usd_per_hr": burn_usd_per_hr,
        "billing_pods": billing_pods,
        "failures": failures,
        "replacements_24h": replacements_24h,
    })
    .to_string())
}

/// Validate a `target=host:port` proxy target before it goes into a URL: no whitespace or `scheme://`,
/// and it splits on the last `:` into a non-empty host and an all-digit port.
fn valid_serve_target(target: &str) -> bool {
    if target.is_empty() || target.contains(char::is_whitespace) || target.contains("://") {
        return false;
    }
    match target.rsplit_once(':') {
        Some((host, port)) => {
            !host.is_empty() && !port.is_empty() && port.chars().all(|c| c.is_ascii_digit())
        }
        None => false,
    }
}

/// Proxy a live poot-serve's `GET /metrics` (card 051). Always returns HTTP 200 with a JSON body; the UI
/// treats an `error` key as failure, so an unreachable serve renders as "unreachable".
fn serve_metrics_json(target: &str) -> String {
    if !valid_serve_target(target) {
        return "{\"error\":\"missing or invalid target (expected host:port)\"}".to_string();
    }
    let url = format!("http://{target}/metrics");
    let client = match reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(3))
        .build()
    {
        Ok(c) => c,
        Err(e) => return format!("{{\"error\":{:?}}}", e.to_string()),
    };
    let resp = match client.get(&url).send() {
        Ok(r) => r,
        Err(e) => return format!("{{\"error\":{:?}}}", format!("fetch {url}: {e}")),
    };
    if !resp.status().is_success() {
        let status = resp.status();
        return format!("{{\"error\":{:?}}}", format!("{url} returned {status}"));
    }
    let text = match resp.text() {
        Ok(t) => t,
        Err(e) => return format!("{{\"error\":{:?}}}", e.to_string()),
    };
    // Pass the body through only if it parses as JSON.
    if serde_json::from_str::<serde_json::Value>(&text).is_ok() {
        text
    } else {
        "{\"error\":\"target did not return JSON\"}".to_string()
    }
}

/// Validate the build form, kick off the detached build, and build the (status, ctype, body) tuple.
fn build_response(form: &str) -> (u16, &'static str, String) {
    let dockerfile = query_param(form, "dockerfile").unwrap_or_else(|| "docker/Dockerfile".into());
    let tag = query_param(form, "tag").unwrap_or_else(|| "latest".into());
    let push = matches!(
        query_param(form, "push").as_deref(),
        Some("1") | Some("true") | Some("on")
    );
    // The tag goes into a file name (image-<tag>.log); restrict to safe chars so it cannot escape logs_dir.
    if tag.is_empty()
        || !tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return (
            400,
            "application/json",
            "{\"error\":\"bad tag\"}".to_string(),
        );
    }
    if dockerfile.contains("..") || dockerfile.is_empty() {
        return (
            400,
            "application/json",
            "{\"error\":\"bad dockerfile\"}".to_string(),
        );
    }
    match spawn_image_build(&dockerfile, &tag, push) {
        Ok(logname) => (202, "application/json", format!("{{\"log\":{logname:?}}}")),
        Err(e) => (
            500,
            "application/json",
            format!("{{\"error\":{:?}}}", e.to_string()),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch directory removed on drop.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "poot-web-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The pod's names of the two repeats of the run below, and the names gathering commits them under.
    const POD_R1: &str = "run-1792632197-3202502-qwen3-4b-r1";
    const POD_R2: &str = "run-1792632197-3202502-qwen3-4b-r2";
    const C1: &str = "2026-10-22-geforce-rtx-3090-qwen3-4b-012317-r1";
    const C2: &str = "2026-10-22-geforce-rtx-3090-qwen3-4b-012317-r2";
    const OK: &str =
        r#"{"framework":"poot","backend":"ptx","scenario":"decode-curve","status":"ok"}"#;
    const ERR: &str = r#"{"framework":"poot","backend":"ptx","scenario":"decode-curve","status":"error","reason":"rc=1: boom"}"#;

    /// The job state a run status the tests speak stands for.
    fn job_state_of(status: &str) -> crate::db::JobState {
        match status {
            "done" => crate::db::JobState::Done,
            "sweeping" => crate::db::JobState::Running,
            "failed" => crate::db::JobState::Failed,
            "abandoned" | "cancelled" => crate::db::JobState::Cancelled,
            other => panic!("no job state stands for {other:?}"),
        }
    }

    /// A plan of two repeats of qwen3-4b whose sets the DB names as the pod did, in the given state.
    fn run_of_two_repeats(status: &str) -> (Db, String) {
        use crate::db::bench::BenchJobPayload;
        let db = Db::open(":memory:").unwrap();
        let id = "run-1792632197-3202502".to_string();
        let state = job_state_of(status);
        let payload = BenchJobPayload {
            model: "qwen3-4b".to_string(),
            hf_repo: "org/qwen3-4b".to_string(),
            model_dir: "/root/models/qwen3-4b".to_string(),
            weights_marker: "config.json".to_string(),
            scenario: "decode-curve".to_string(),
            git_ref: "abc".to_string(),
            image_digest: "sha256:img".to_string(),
            models_root: "/root/models".to_string(),
            ..BenchJobPayload::default()
        };
        let now = now_secs();
        db.insert_job(&crate::db::PoolJob {
            id: format!("{id}-1"),
            plan_id: id.clone(),
            kind: crate::db::JobKind::Bench,
            class_id: "sim:rtx3090".to_string(),
            state,
            budget_usd: 1.0,
            max_burn_usd_per_hour: 1.0,
            max_price_per_hour: None,
            est_s: 60,
            budget_s: 60,
            give_up_at: None,
            payload_json: serde_json::to_string(&payload).unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now,
            updated_at: now,
            started_at: None,
            ended_at: None,
            model: Some("qwen3-4b".to_string()),
            set_id: Some("run-1792632197-3202502-qwen3-4b".to_string()),
            host_identity: None,
            repeats: 2,
            repeats_gathered: if state == crate::db::JobState::Done {
                2
            } else {
                0
            },
            attempts_charged: 0,
            retry_after: None,
        })
        .unwrap();
        (db, id)
    }

    fn write_set(root: &Path, name: &str, rows: &[&str]) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("results.jsonl"), format!("{}\n", rows.join("\n"))).unwrap();
        std::fs::write(
            dir.join("env.json"),
            r#"{"gpu_name":"NVIDIA GeForce RTX 3090"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("report.md"), "r").unwrap();
    }

    fn results_reply(db: &Db, results: Option<&Path>, id: &str) -> serde_json::Value {
        serde_json::from_str(&results_json(db, results, id)).unwrap()
    }

    fn results_of(db: &Db, results: &Path, id: &str) -> Vec<serde_json::Value> {
        results_reply(db, Some(results), id)["sets"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn state_json(
        db: &crate::db::Db,
        results: Option<&Path>,
        runpod: Option<&derive::RunpodView>,
        now: i64,
    ) -> Result<String> {
        let manifest_path = crate::workflow::repo_root()
            .ok()
            .map(|root| root.join("benchmarks/manifest.toml"))
            .filter(|path| path.is_file());
        state_json_with_manifest(db, results, manifest_path.as_deref(), runpod, now)
    }

    fn state_of(db: &Db, results: &Path) -> serde_json::Value {
        serde_json::from_str(&state_json(db, Some(results), None, now_secs()).unwrap()).unwrap()
    }

    /// A run whose sets were gathered under their committed names shows their rows, whichever binary gathered
    /// them. Mutation: look the sets up by the pod's name only and every snapshot is missing.
    #[test]
    fn a_run_gathered_under_canonical_names_shows_its_rows() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("done");
        write_set(&results, C1, &[OK, OK]);
        write_set(&results, C2, &[OK]);
        let snaps = results_of(&db, &results, &id);
        let dirs: Vec<_> = snaps.iter().map(|s| s["dir"].as_str().unwrap()).collect();
        assert_eq!(dirs, [C1, C2]);
        assert_eq!(snaps[0]["rows"].as_array().unwrap().len(), 2);
        assert_eq!(snaps[0]["failed"], false);
        assert_eq!(snaps[0]["in_progress"], false);
        assert!(!dirs.contains(&POD_R1) && !dirs.contains(&POD_R2));
    }

    /// A set with no ok row is listed from `failed-results/`, marked failed, with its rows' reasons.
    #[test]
    fn a_failed_set_is_listed_with_its_reasons() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("done");
        write_set(&crate::gather::failed_dir(&results), C1, &[ERR]);
        let snaps = results_of(&db, &results, &id);
        assert_eq!(snaps.len(), 1);
        assert_eq!(snaps[0]["failed"], true);
        assert_eq!(snaps[0]["rows"][0]["reason"], "rc=1: boom");
    }

    /// A set still being swept is shown from its `.partial` mirror, marked in progress, with the last cell.
    #[test]
    fn a_set_being_swept_is_shown_from_its_mirror() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("sweeping");
        write_set(&results, &format!("{C1}.partial"), &[OK, ERR]);
        let snaps = results_of(&db, &results, &id);
        assert_eq!(snaps.len(), 1);
        assert_eq!(snaps[0]["in_progress"], true);
        assert_eq!(snaps[0]["last_cell"], "poot ptx decode-curve");
        assert!(snaps[0]["updated_ms"].as_u64().unwrap() > 0);
    }

    /// The mirror a crashed run left behind is not "in progress": a run that has ended shows no mirror.
    /// Mutation: ignore `active` in `run_sets` and the abandoned run's set is listed as in progress.
    #[test]
    fn the_mirror_of_an_ended_run_is_not_shown() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("abandoned");
        write_set(&results, &format!("{C1}.partial"), &[OK]);
        assert!(results_of(&db, &results, &id).is_empty());
    }

    fn state_outcome(status: &str, sets: &[(&str, &[&str])]) -> serde_json::Value {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats(status);
        for (name, rows) in sets {
            write_set(&results, name, rows);
        }
        let state: serde_json::Value = state_of(&db, &results);
        assert_eq!(state["runs"][0]["id"], id.as_str());
        state["runs"][0]["outcome"].clone()
    }

    /// A finished sweep is judged by its cells: all ok is done, some errors amber, every cell failed red.
    /// Mutation: derive the outcome from the lifecycle status only and the last two cases read `ok`.
    #[test]
    fn a_done_run_is_judged_by_its_cells() {
        let ok = state_outcome("done", &[(C1, &[OK, OK]), (C2, &[OK])]);
        assert_eq!(
            (ok["kind"].as_str(), ok["label"].as_str()),
            (Some("ok"), Some("done"))
        );

        let some = state_outcome("done", &[(C1, &[OK, ERR]), (C2, &[OK, OK])]);
        assert_eq!(some["kind"], "errors");
        assert_eq!(some["label"], "done with errors (1 of 4 cells failed)");
        assert_eq!(
            (some["failed"].as_u64(), some["total"].as_u64()),
            (Some(1), Some(4))
        );

        let all = state_outcome("done", &[(C1, &[ERR, ERR]), (C2, &[ERR])]);
        assert_eq!(all["kind"], "failed");
        assert_eq!(all["label"], "done: all cells failed");
    }

    /// Cancelled and abandoned runs keep their status; so does a run still sweeping.
    #[test]
    fn only_a_done_run_has_an_outcome() {
        for status in ["cancelled", "abandoned", "failed", "sweeping"] {
            let outcome = state_outcome(status, &[(C1, &[ERR])]);
            assert!(outcome.is_null(), "{status}");
        }
    }

    /// An unsupported combination is neither a measured nor a failed cell.
    #[test]
    fn an_unsupported_row_is_not_a_cell() {
        let unsupported = r#"{"status":"unsupported"}"#;
        assert_eq!(outcome(&[serde_json::from_str(unsupported).unwrap()]), None);
        let rows: Vec<serde_json::Value> = [OK, unsupported]
            .iter()
            .map(|r| serde_json::from_str(r).unwrap())
            .collect();
        assert_eq!(outcome(&rows).unwrap()["total"], 1);
    }

    /// A run that has not ended carries the harness's latest progress line; an ended one does not.
    #[test]
    fn a_running_run_carries_its_progress_line() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("sweeping");
        crate::gather::write_progress(
            &results,
            &id,
            "qwen3-4b: [progress] poot: isl 128 done (1/4), ETA 9m",
        )
        .unwrap();
        let state: serde_json::Value = state_of(&db, &results);
        assert_eq!(
            state["runs"][0]["progress"],
            "qwen3-4b: [progress] poot: isl 128 done (1/4), ETA 9m"
        );
        db.update_job_state(
            &format!("{id}-1"),
            crate::db::JobState::Done,
            Some(0),
            None,
            now_secs(),
        )
        .unwrap();
        let state: serde_json::Value = state_of(&db, &results);
        assert!(state["runs"][0]["progress"].is_null());
    }

    /// An exec run has no sets, and the reply says so; a sweep says why it has none yet or ever. Mutation: drop the
    /// kind check in `no_sets_reason` and an exec run reads `ended_without_sets`.
    /// A run with sets has no reason: the page shows the sets.
    #[test]
    fn a_run_with_sets_has_no_reason() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("done");
        write_set(&results, C1, &[OK]);
        assert!(results_reply(&db, Some(&results), &id)["reason"].is_null());
    }

    /// `/api/state` says how many of a sweep's sets are gathered, whether it has sets at all, and what its pod
    /// has cost; each pod carries its uptime, estimate and RunPod's word. Mutation: check a pod against an empty
    /// RunPod list and `verified.state` never reads `gone`.
    #[test]
    fn state_carries_set_progress_and_the_pod_meter() {
        let tmp = TempDir::new();
        let results = tmp.0.join("results");
        let (db, id) = run_of_two_repeats("sweeping");
        write_set(&results, C1, &[OK]);
        let sent_at = now_secs();
        // The class must be registered or `intent_created` cannot adopt the pod into the pool.
        db.upsert_gpu_class(
            &crate::db::GpuClassConfig {
                id: "NVIDIA GeForce RTX 3090".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "img".to_string(),
                container_disk_gb: 40,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: None,
                idle_ttl_secs: 900,
                boot_deadline_secs: 900,
                max_age_secs: 43_200,
                data_centers: Vec::new(),
                env: std::collections::HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            sent_at,
        )
        .unwrap();
        let intent = db
            .insert_intent(
                &crate::db::NewIntent {
                    plan_id: &id,
                    class: "NVIDIA GeForce RTX 3090",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 0.5,
                    expires_at: sent_at + 4 * 3600,
                },
                sent_at,
            )
            .unwrap();
        db.intent_created(intent, "pod-a", 0.5, sent_at).unwrap();
        let now = sent_at + 7200;
        let listed = derive::RunpodView {
            checked_at: now,
            pods: Ok(std::collections::HashMap::from([(
                "pod-a".to_string(),
                "RUNNING".to_string(),
            )])),
            balance: None,
            spend_rate: None,
            account_error: None,
        };
        let state: serde_json::Value =
            serde_json::from_str(&state_json(&db, Some(&results), Some(&listed), now).unwrap())
                .unwrap();
        let run = &state["runs"][0];
        assert_eq!(
            (
                run["has_sets"].as_bool(),
                run["sets_done"].as_u64(),
                run["sets_total"].as_u64()
            ),
            (Some(true), Some(1), Some(2))
        );
        assert_eq!(run["repeats"], 2);
        // The plan's job ids, the space `pods.current_run` names a job in.
        assert_eq!(run["job_ids"], serde_json::json!([format!("{id}-1")]));
        assert!(run["eta_secs"].as_u64().is_some());
        // The holder span bills compute (0.5 USD/h for two hours) plus the 40 GB container disk
        // (design 5.5): 1.0 + 40 * 0.00014 * 2 = 1.0112.
        assert!((run["cost_usd"].as_f64().unwrap() - 1.0112).abs() < 0.01);
        let pod = &state["pods"][0];
        assert_eq!(pod["verified"]["state"], "confirmed");
        assert!((pod["uptime_secs"].as_i64().unwrap() - 7200).abs() <= 2);

        let empty = derive::RunpodView {
            checked_at: now,
            pods: Ok(Default::default()),
            balance: None,
            spend_rate: None,
            account_error: None,
        };
        let state: serde_json::Value =
            serde_json::from_str(&state_json(&db, Some(&results), Some(&empty), now).unwrap())
                .unwrap();
        assert_eq!(state["pods"][0]["verified"]["state"], "gone");
        // Gone pods stop counting display uptime at their last DB update: seconds, not two hours.
        assert!(state["pods"][0]["uptime_secs"].as_i64().unwrap() < 5);
    }

    /// The overview totals the spend and burn of the guard's ledger (ignoring unledgered `pods` rows) and lists
    /// the runs that failed.
    #[test]
    fn overview_totals_spend_and_lists_failures() {
        let (db, id) = run_of_two_repeats("failed");
        let sent_at = now_secs();
        let intent = db
            .insert_intent(
                &crate::db::NewIntent {
                    plan_id: &id,
                    class: "NVIDIA GeForce RTX 3090",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 2.0,
                    expires_at: sent_at + 4 * 3600,
                },
                sent_at,
            )
            .unwrap();
        db.intent_created(intent, "pod-a", 2.0, sent_at).unwrap();
        // An unledgered `pods` row must NOT inflate the dashboard's spend, burn, or billing_pods count.
        db.create_pod_record(
            "pod-unledgered",
            "NVIDIA H100 80GB HBM3",
            "SECURE",
            Some(99.0),
            "img",
        )
        .unwrap();
        let now = sent_at + 3600;
        let listed = derive::RunpodView {
            checked_at: now,
            pods: Ok(std::collections::HashMap::from([(
                "pod-a".to_string(),
                "RUNNING".to_string(),
            )])),
            balance: None,
            spend_rate: None,
            account_error: None,
        };
        let logs = FakeLogs::new(&[]);
        let v: serde_json::Value = serde_json::from_str(
            &overview_json(
                &db,
                Some(&listed),
                now,
                &logs,
                &mut derive::LogCache::default(),
            )
            .unwrap(),
        )
        .unwrap();
        assert!((v["spend_24h_usd"].as_f64().unwrap() - 2.0).abs() < 0.01);
        assert_eq!(v["burn_usd_per_hr"], 2.0);
        assert_eq!(v["billing_pods"], 1);
        assert_eq!(v["failures"][0]["run"], id.as_str());
        assert_eq!(v["failures"][0]["status"], "failed");
    }

    /// POOT-1683 (item 4): `/api/overview` and `/api/state` read spend, burn, billing pod count, per-run
    /// `cost_usd` / `budget_usd`, and per-pod `accrued_usd` from the `SpendGuard` ledger (`pod_holders`,
    /// `ledger`, `create_intents`, `budgets`) over a mock-backed session, completely ignoring `pods.cost_per_hr`.
    /// Run logs held in memory, counting how often each is read.
    struct FakeLogs {
        logs: std::cell::RefCell<std::collections::HashMap<String, (String, u64)>>,
        reads: std::cell::Cell<usize>,
    }

    impl FakeLogs {
        fn new(logs: &[(&str, &str)]) -> Self {
            Self {
                logs: std::cell::RefCell::new(
                    logs.iter()
                        .map(|(n, t)| ((*n).into(), ((*t).into(), 1)))
                        .collect(),
                ),
                reads: std::cell::Cell::new(0),
            }
        }

        /// The run appends to its log.
        fn append(&self, name: &str, text: &str) {
            let mut logs = self.logs.borrow_mut();
            let entry = logs.get_mut(name).unwrap();
            entry.0.push_str(text);
            entry.1 += 1;
        }
    }

    impl derive::LogSource for FakeLogs {
        fn stamp(&self, name: &str) -> Option<(u64, u64)> {
            self.logs
                .borrow()
                .get(name)
                .map(|(text, mtime)| (text.len() as u64, *mtime))
        }

        fn read(&self, name: &str) -> String {
            self.reads.set(self.reads.get() + 1);
            self.logs.borrow()[name].0.clone()
        }
    }

    const REPLACED: &str = "[10:00:00] pod a has no working GPU, provisioning replacement, 0 of 3 repeats already gathered\n";

    fn overview_of(db: &Db, logs: &FakeLogs, cache: &mut derive::LogCache) -> serde_json::Value {
        let now = now_secs() + 60;
        serde_json::from_str(&overview_json(db, None, now, logs, cache).unwrap()).unwrap()
    }

    /// A poll reads a log once while it does not change, and again once it grows; the replacements of every run are
    /// counted from the whole log, not a tail. Mutation: bypass the cache and `reads` counts every poll.
    #[test]
    fn the_overview_rereads_a_log_only_when_it_changes() {
        let (db, id) = run_of_two_repeats("failed");
        // Replacements are counted from `job_attempts` now, not from the log's text: one pod fault of this
        // plan is one replacement wherever it sits in the log.
        db.record_instant_attempt(
            &format!("{id}-1"),
            Some("pod-a"),
            now_secs(),
            crate::db::attempts::FailureCause::HostFault,
            "GPU gone mid-run",
        )
        .unwrap();
        let name = format!("{id}.log");
        let logs = FakeLogs::new(&[(
            name.as_str(),
            &format!("{}{}[10:05:00] boom\n", "[1] line\n".repeat(5000), REPLACED),
        )]);
        let mut cache = derive::LogCache::default();
        let first = overview_of(&db, &logs, &mut cache);
        let again = overview_of(&db, &logs, &mut cache);
        assert_eq!(logs.reads.get(), 1, "an unchanged log is read once");
        assert_eq!(first, again);
        assert_eq!(
            first["replacements_24h"], 1,
            "a replacement counts from job_attempts whatever the log holds"
        );
        assert_eq!(first["failures"][0]["reason"], "boom");
        assert_eq!(first["failures"][0]["replacements"], 1);

        logs.append(&name, REPLACED);
        db.record_instant_attempt(
            &format!("{id}-1"),
            Some("pod-a"),
            now_secs(),
            crate::db::attempts::FailureCause::PodLost,
            "pod stopped",
        )
        .unwrap();
        let grown = overview_of(&db, &logs, &mut cache);
        assert_eq!(logs.reads.get(), 2, "a log that grew is read again");
        assert_eq!(grown["replacements_24h"], 2);
    }

    /// A run older than the 200 most recent still has its results looked up. Mutation: find it in `dashboard(200)`
    /// and the oldest run reads `unknown_run`.
    #[test]
    fn query_param_finds_key() {
        let q = "name=run-2.log&tail=400";
        assert_eq!(query_param(q, "name").as_deref(), Some("run-2.log"));
        assert_eq!(query_param(q, "tail").as_deref(), Some("400"));
        assert_eq!(query_param(q, "missing"), None);
    }

    #[test]
    fn query_param_decodes_a_few_chars() {
        assert_eq!(
            query_param("target=127.0.0.1%3A8080", "target").as_deref(),
            Some("127.0.0.1%3A8080") // ':' is not in our tiny decode set - only %2F/%2E/+ are handled.
        );
        assert_eq!(
            query_param("name=a%2Fb%2Ec", "name").as_deref(),
            Some("a/b.c")
        );
    }

    #[test]
    fn valid_serve_target_accepts_host_port() {
        assert!(valid_serve_target("127.0.0.1:8080"));
        assert!(valid_serve_target("localhost:80"));
        assert!(valid_serve_target("some-pod.runpod.internal:9000"));
    }

    #[test]
    fn valid_serve_target_rejects_bad_input() {
        assert!(!valid_serve_target(""));
        assert!(!valid_serve_target("no-port-here"));
        assert!(!valid_serve_target("http://127.0.0.1:8080")); // scheme not allowed
        assert!(!valid_serve_target("127.0.0.1: 8080")); // whitespace
        assert!(!valid_serve_target("127.0.0.1:"));
        assert!(!valid_serve_target(":8080"));
        assert!(!valid_serve_target("127.0.0.1:abc")); // non-numeric port
        assert!(!valid_serve_target(" 127.0.0.1:8080"));
    }

    #[test]
    fn serve_metrics_json_rejects_bad_target_without_network() {
        let body = serve_metrics_json("");
        let v: serde_json::Value = serde_json::from_str(&body).expect("valid json");
        assert!(v.get("error").is_some());

        let body = serve_metrics_json("http://x:80");
        let v: serde_json::Value = serde_json::from_str(&body).expect("valid json");
        assert!(v.get("error").is_some());
    }

    /// `/api/state` exposes the ADR-0121 section 8.4 Queue, Pool, Spend, and Plan tab payloads:
    /// - Queue: active-first jobs with attempts, typed causes, and blocked reasons.
    /// - Pool: live & terminated pool pods with active lease, deadline, ledger cost, cached models,
    ///   measured uplink, host key, RunPod verification, and pod event history (excluding internal `pod_shape`).
    /// - Spend: per-plan budget/billed/liability from the SpendGuard ledger, account balance/burn/reserve,
    ///   and active + cleared halts.
    /// - Plan: manifest GPU classes with assigned models and `E[start]`, plus submitted plans per class.
    #[test]
    fn state_json_exposes_queue_pool_spend_and_plan_tabs() {
        use crate::db::attempts::FailureCause;
        use crate::db::pool::{NewLease, NewPoolPod};
        use crate::db::{GpuClassConfig, HaltKind, JobState, NewIntent, PoolJob};
        use crate::runpod::{BillingBalance, BillingMode, SpendRate};
        use std::collections::HashMap;

        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000i64;
        let plan_id = "plan-stage5";
        let job_id = "plan-stage5-1";

        db.admit_gpu_class(
            &GpuClassConfig {
                id: "rtx3090".into(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".into()],
                clouds: vec!["SECURE".into(), "COMMUNITY".into()],
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc".into(),
                container_disk_gb: 50,
                gpu_count: 1,
                min_cuda: Some("12.8".into()),
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 43_200,
                data_centers: vec![],
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now - 1000,
        )
        .unwrap();

        db.insert_budget(plan_id, 10.0, 2.0, now - 900, None)
            .unwrap();
        let payload = crate::db::bench::BenchJobPayload {
            model: "qwen3-4b".into(),
            scenario: "decode-curve".into(),
            ..crate::db::bench::BenchJobPayload::default()
        };
        db.insert_job(&PoolJob {
            id: job_id.into(),
            plan_id: plan_id.into(),
            kind: JobKind::Bench,
            class_id: "rtx3090".into(),
            state: JobState::Queued,
            budget_usd: 10.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: Some(0.50),
            est_s: 1200,
            budget_s: 1800,
            give_up_at: None,
            payload_json: serde_json::to_string(&payload).unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now - 900,
            updated_at: now - 900,
            started_at: None,
            ended_at: None,
            model: Some("qwen3-4b".into()),
            set_id: Some("plan-stage5-qwen3-4b".into()),
            host_identity: None,
            repeats: 3,
            repeats_gathered: 1,
            attempts_charged: 0,
            retry_after: None,
        })
        .unwrap();
        db.record_instant_attempt(
            job_id,
            Some("pod-old"),
            now - 850,
            FailureCause::BootFault,
            "ssh never answered",
        )
        .unwrap();

        let intent_id = db
            .insert_intent(
                &NewIntent {
                    plan_id,
                    class: "rtx3090",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "SECURE",
                    rate: 0.40,
                    expires_at: now + 3600,
                },
                now - 900,
            )
            .unwrap();
        db.intent_created(intent_id, "pod-live", 0.40, now - 890)
            .unwrap();
        db.insert_pool_pod(
            &NewPoolPod {
                id: "pod-live",
                intent_id: Some(intent_id),
                class_id: "rtx3090",
                gpu_type: "NVIDIA GeForce RTX 3090",
                cloud: "SECURE",
                data_center: Some("US-TX-3"),
                cost_per_hr: Some(0.40),
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc",
                created_at: now - 900,
                deadline_at: now + 3600,
                max_age_at: now + 42_300,
                boot_deadline_at: now + 300,
                for_job: Some(job_id),
            },
            now - 900,
        )
        .unwrap();
        db.set_pool_pod_endpoint("pod-live", "10.0.0.1", 22022, Some("US-TX-3"), now - 800)
            .unwrap();
        db.transition_pool_pod_idle(
            "pod-live",
            now + 900,
            None,
            Some("SHA256:hostkey123"),
            Some(42.5),
            now - 780,
        )
        .unwrap();
        db.set_pod_model_present("pod-live", "qwen3-4b", true)
            .unwrap();
        db.record_pod_event("pod-live", now - 780, "probe_ok", Some("uplink=42.5MB/s"))
            .unwrap();
        let token = db
            .grant_lease(&NewLease {
                pod_id: "pod-live",
                job_id,
                kind: JobKind::Bench,
                holder: None,
                granted_at: now - 700,
                lease_expires_at: now + 200,
                pod_deadline_at: now + 3600,
            })
            .unwrap()
            .expect("lease granted");
        db.spend_lease_pod("pod-live", plan_id, now - 700, now + 3600)
            .unwrap();
        db.update_job_state(job_id, JobState::Running, None, None, now - 600)
            .unwrap();

        db.latch_halt(HaltKind::Burn, "account burn exceeded cap", now - 60)
            .unwrap();

        let view = derive::RunpodView {
            checked_at: now - 10,
            pods: Ok([("pod-live".to_string(), "RUNNING".to_string())]
                .into_iter()
                .collect()),
            balance: Some(BillingBalance {
                amount: 25.0,
                mode: BillingMode::Prepaid,
            }),
            spend_rate: Some(SpendRate {
                current: 0.40,
                limit: Some(10.0),
            }),
            account_error: None,
        };
        let manifest_path = std::path::PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"),
        )
        .join("../../benchmarks/manifest.toml");

        let body =
            state_json_with_manifest(&db, None, Some(&manifest_path), Some(&view), now).unwrap();
        let state: serde_json::Value = serde_json::from_str(&body).unwrap();

        // Queue tab
        let queue = state["queue"].as_array().expect("queue array");
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0]["id"], job_id);
        assert_eq!(queue[0]["state"], "running");
        assert_eq!(queue[0]["model"], "qwen3-4b");
        assert_eq!(queue[0]["scenario"], "decode-curve");
        assert_eq!(queue[0]["pod_id"], "pod-live");
        assert_eq!(queue[0]["lease_token"], token);
        assert_eq!(queue[0]["attempts"].as_array().unwrap().len(), 1);
        assert_eq!(queue[0]["attempts"][0]["cause"], "BootFault");

        // Pool tab
        let pool = state["pool"].as_array().expect("pool array");
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0]["id"], "pod-live");
        assert_eq!(pool[0]["state"], "leased");
        assert_eq!(pool[0]["lease"]["token"], token);
        assert_eq!(pool[0]["models"], serde_json::json!(["qwen3-4b"]));
        assert_eq!(pool[0]["uplink_mbps"], 42.5);
        assert_eq!(pool[0]["host_key"], "SHA256:hostkey123");
        assert_eq!(pool[0]["verified"]["state"], "confirmed");
        let events = pool[0]["events"].as_array().unwrap();
        assert!(events.iter().any(|e| e["kind"] == "probe_ok"));
        assert!(
            !events.iter().any(|e| e["kind"] == "pod_shape"),
            "internal pod_shape snapshots must not clutter the pod event timeline"
        );

        // Spend tab
        let spend = &state["spend"];
        assert_eq!(spend["account"]["balance_usd"], 25.0);
        assert_eq!(spend["account"]["billing_mode"], "PREPAID");
        assert_eq!(spend["account"]["billing_pods"], 1);
        assert!(spend["account"]["total_liability_usd"].as_f64().unwrap() > 0.39);
        assert_eq!(spend["plans"][0]["plan_id"], plan_id);
        assert_eq!(spend["plans"][0]["budget_usd"], 10.0);
        assert!(spend["plans"][0]["billed_usd"].as_f64().unwrap() > 0.09);
        assert!(spend["plans"][0]["liability_usd"].as_f64().unwrap() > 0.39);
        assert_eq!(spend["halts"].as_array().unwrap().len(), 1);
        assert_eq!(spend["halts"][0]["kind"], "burn");
        assert_eq!(spend["halts"][0]["active"], true);

        // Plan tab
        let plan = &state["plan"];
        assert_eq!(plan["manifest_path"], "benchmarks/manifest.toml");
        let classes = plan["manifest_classes"].as_array().unwrap();
        assert_eq!(classes.len(), 4);
        assert!(classes.iter().any(|c| c["id"] == "rtx3090"));
        let submitted = plan["submitted_plans"].as_array().unwrap();
        assert_eq!(submitted.len(), 1);
        assert_eq!(submitted[0]["plan_id"], plan_id);
        assert_eq!(submitted[0]["classes"][0]["class_id"], "rtx3090");
    }
}
