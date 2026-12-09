//! Non-blocking background transfer pool (`TransferPool`) for uploads and result-set fetches (design 5 step 3,
//! 9.2, SC-015).
//!
//! - Production uses [`LocalTransferPool`]: a bounded worker pool of [`MAX_CONCURRENT_UPLOADS`] (2) upload
//!   threads executing [`SshShell`] `PodOp::Upload` (checking `/workspace/cache/<sha256>` first) and
//!   `PodOp::FetchSet`, polled non-blockingly by the scheduler loop on every tick.
//! - Simulation uses [`SimTransferPool`]: wraps [`crate::sim::shell::BackgroundOpRunner`] so virtual time
//!   advances cleanly across ticks without blocking any tick past its 60 s virtual bound.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use crate::clock::{Clock, Deadline, Tick};
use crate::shell::{PodError, PodOp, PodReply, PodShell, SshShell};
use crate::sim::shell::{
    BackgroundOpRunner, BackgroundOpState, MAX_CONCURRENT_UPLOADS, TransferRequest,
};
use crate::sim::world::SimWorld;
use crate::ssh;

/// Spec for starting one background upload.
#[derive(Debug, Clone)]
pub(crate) struct UploadJob {
    pub(crate) db_op_id: i64,
    pub(crate) pod_id: String,
    pub(crate) endpoint: Option<(String, u16, String, PathBuf)>,
    pub(crate) local_path: PathBuf,
    pub(crate) remote_path: String,
    pub(crate) sha256: String,
    pub(crate) total_bytes: u64,
    pub(crate) deadline: Deadline,
}

/// Spec for starting one background copy of a result-set directory off the pod.
#[derive(Debug, Clone)]
pub(crate) struct FetchJob {
    pub(crate) db_op_id: i64,
    pub(crate) pod_id: String,
    pub(crate) endpoint: Option<(String, u16, String, PathBuf)>,
    /// The set's directory on the pod.
    pub(crate) remote_dir: String,
    /// The local directory the pod's directory is copied into (its parent: the copy keeps its own name).
    pub(crate) local_dir: PathBuf,
    pub(crate) deadline: Deadline,
}

/// One queued background transfer.
#[derive(Debug, Clone)]
enum Task {
    Upload(UploadJob),
    Fetch(FetchJob),
}

impl Task {
    fn db_op_id(&self) -> i64 {
        match self {
            Self::Upload(job) => job.db_op_id,
            Self::Fetch(job) => job.db_op_id,
        }
    }

    fn pod_id(&self) -> &str {
        match self {
            Self::Upload(job) => &job.pod_id,
            Self::Fetch(job) => &job.pod_id,
        }
    }
}

/// Polled status of a tracked background transfer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TransferStatus {
    Queued,
    Running { transferred_bytes: u64 },
    Completed { bytes: u64, cached: bool },
    Failed(PodError),
}

/// Non-blocking transfer driver polled by the scheduler on each tick.
pub(crate) trait TransferPool {
    /// Enqueue an upload (never blocks the caller).
    fn enqueue_upload(&mut self, job: UploadJob, now: Tick);
    /// Enqueue a copy of a result-set directory off the pod (never blocks the caller).
    fn enqueue_fetch(&mut self, job: FetchJob, now: Tick);
    /// Cancel one queued or in-flight transfer by `db_op_id`.
    fn cancel(&mut self, db_op_id: i64);
    /// Cancel every queued or in-flight transfer targeting `pod_id`.
    fn cancel_pod(&mut self, pod_id: &str);
    /// Advance/poll active transfers at `now`, returning snapshots keyed by `db_op_id` and pruning terminal
    /// entries once observed.
    fn poll(&mut self, now: Tick) -> HashMap<i64, TransferStatus>;
}

/// Bytes the simulated pod reports for one result-set copy (a few rows and a report).
const SIM_SET_BYTES: u64 = 4 * 1024 * 1024;

/// Simulated [`TransferPool`] backed by [`BackgroundOpRunner`] and [`SimWorld`] (zero real sleeps/threads).
pub(crate) struct SimTransferPool {
    world: Arc<SimWorld>,
    runner: BackgroundOpRunner,
    op_map: HashMap<i64, u64>,
}

impl SimTransferPool {
    pub(crate) fn new(world: Arc<SimWorld>) -> Self {
        Self {
            world,
            runner: BackgroundOpRunner::new(),
            op_map: HashMap::new(),
        }
    }
}

impl TransferPool for SimTransferPool {
    fn enqueue_upload(&mut self, job: UploadJob, now: Tick) {
        if self.op_map.contains_key(&job.db_op_id) {
            return;
        }
        let sim_id = self.runner.start_upload(
            TransferRequest {
                pod_id: job.pod_id,
                total_bytes: job.total_bytes,
                now,
                deadline: job.deadline,
            },
            job.sha256,
            job.remote_path,
        );
        self.op_map.insert(job.db_op_id, sim_id);
    }

    fn enqueue_fetch(&mut self, job: FetchJob, now: Tick) {
        if self.op_map.contains_key(&job.db_op_id) {
            return;
        }
        let sim_id = self.runner.start_fetch(
            TransferRequest {
                pod_id: job.pod_id,
                total_bytes: SIM_SET_BYTES,
                now,
                deadline: job.deadline,
            },
            job.remote_dir,
            job.local_dir.to_string_lossy().into_owned(),
        );
        self.op_map.insert(job.db_op_id, sim_id);
    }

    fn cancel(&mut self, db_op_id: i64) {
        if let Some(sim_id) = self.op_map.remove(&db_op_id) {
            self.runner.cancel(sim_id);
        }
    }

    fn cancel_pod(&mut self, pod_id: &str) {
        self.runner.cancel_pod(pod_id);
        self.op_map
            .retain(|_, sim_id| self.runner.get(*sim_id).is_some());
    }

    fn poll(&mut self, now: Tick) -> HashMap<i64, TransferStatus> {
        self.runner.poll(&self.world, now);
        let mut out = HashMap::new();
        let mut finished = Vec::new();
        for (&db_op_id, &sim_id) in &self.op_map {
            if let Some(op) = self.runner.get(sim_id) {
                let st = match &op.state {
                    BackgroundOpState::Queued => TransferStatus::Queued,
                    BackgroundOpState::Running => TransferStatus::Running {
                        transferred_bytes: op.transferred_bytes,
                    },
                    BackgroundOpState::Completed { cached } => {
                        finished.push((db_op_id, sim_id));
                        TransferStatus::Completed {
                            bytes: op.total_bytes,
                            cached: *cached,
                        }
                    }
                    BackgroundOpState::Failed(err) => {
                        finished.push((db_op_id, sim_id));
                        TransferStatus::Failed(err.clone())
                    }
                };
                out.insert(db_op_id, st);
            }
        }
        for (db_op_id, sim_id) in finished {
            self.op_map.remove(&db_op_id);
            self.runner.cancel(sim_id);
        }
        out
    }
}

struct SharedQueue {
    tasks: VecDeque<Task>,
    statuses: HashMap<i64, TransferStatus>,
    pod_ops: HashMap<i64, String>,
    cancelled: HashSet<i64>,
    shutdown: bool,
}

/// Production bounded-worker-pool [`TransferPool`] (`MAX_CONCURRENT_UPLOADS = 2` threads, design 5 step 3).
pub(crate) struct LocalTransferPool {
    shared: Arc<(Mutex<SharedQueue>, Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl LocalTransferPool {
    pub(crate) fn start(clock: Arc<dyn Clock + Send + Sync>) -> Self {
        let shared = Arc::new((
            Mutex::new(SharedQueue {
                tasks: VecDeque::new(),
                statuses: HashMap::new(),
                pod_ops: HashMap::new(),
                cancelled: HashSet::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(MAX_CONCURRENT_UPLOADS);
        for idx in 0..MAX_CONCURRENT_UPLOADS {
            let shared = Arc::clone(&shared);
            let clock = Arc::clone(&clock);
            let handle = std::thread::Builder::new()
                .name(format!("poot-transfer-{idx}"))
                .spawn(move || worker_loop(shared, clock))
                .expect("spawn transfer worker thread");
            workers.push(handle);
        }
        Self { shared, workers }
    }
}

impl LocalTransferPool {
    fn enqueue(&mut self, task: Task) {
        let (lock, cv) = &*self.shared;
        let mut q = lock.lock().unwrap();
        let id = task.db_op_id();
        if q.statuses.contains_key(&id) {
            return;
        }
        q.cancelled.remove(&id);
        q.pod_ops.insert(id, task.pod_id().to_string());
        q.statuses.insert(id, TransferStatus::Queued);
        q.tasks.push_back(task);
        cv.notify_one();
    }
}

impl Drop for LocalTransferPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut q = lock.lock().unwrap();
            q.shutdown = true;
            cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Run one transfer to its end over a fresh [`SshShell`] and report how it ended.
fn run_task(task: &Task, clock: &Arc<dyn Clock + Send + Sync>) -> TransferStatus {
    let (endpoint, deadline) = match task {
        Task::Upload(job) => (&job.endpoint, job.deadline),
        Task::Fetch(job) => (&job.endpoint, job.deadline),
    };
    let Some((host, port, ssh_key, known_hosts)) = endpoint else {
        return TransferStatus::Failed(PodError::Unreachable(format!(
            "pod {} has no SSH endpoint",
            task.pod_id()
        )));
    };
    let ep = ssh::Endpoint::new(host.clone(), *port, ssh_key.clone(), known_hosts.clone());
    let shell = SshShell::new(ep, Arc::clone(clock));
    let reply = match task {
        Task::Upload(job) => shell.run(
            PodOp::Upload {
                local: &job.local_path,
                remote: &job.remote_path,
                sha256: &job.sha256,
            },
            deadline,
        ),
        Task::Fetch(job) => shell.run(
            PodOp::FetchSet {
                remote: &job.remote_dir,
                local: &job.local_dir,
            },
            deadline,
        ),
    };
    match reply {
        Ok(PodReply::Uploaded { bytes, cached }) => TransferStatus::Completed { bytes, cached },
        Ok(PodReply::FetchedSet { bytes }) => TransferStatus::Completed {
            bytes,
            cached: false,
        },
        Ok(other) => TransferStatus::Failed(PodError::Parse(format!(
            "unexpected transfer reply: {other:?}"
        ))),
        Err(err) => TransferStatus::Failed(err),
    }
}

fn worker_loop(shared: Arc<(Mutex<SharedQueue>, Condvar)>, clock: Arc<dyn Clock + Send + Sync>) {
    loop {
        let task = {
            let (lock, cv) = &*shared;
            let mut q = lock.lock().unwrap();
            while q.tasks.is_empty() && !q.shutdown {
                q = cv.wait(q).unwrap();
            }
            if q.shutdown && q.tasks.is_empty() {
                return;
            }
            let Some(task) = q.tasks.pop_front() else {
                continue;
            };
            if q.cancelled.remove(&task.db_op_id()) {
                continue;
            }
            q.statuses.insert(
                task.db_op_id(),
                TransferStatus::Running {
                    transferred_bytes: 0,
                },
            );
            task
        };
        let db_op_id = task.db_op_id();
        let status = run_task(&task, &clock);

        let (lock, _) = &*shared;
        let mut q = lock.lock().unwrap();
        if q.cancelled.remove(&db_op_id) {
            q.statuses.remove(&db_op_id);
            q.pod_ops.remove(&db_op_id);
        } else {
            q.statuses.insert(db_op_id, status);
        }
    }
}

impl TransferPool for LocalTransferPool {
    fn enqueue_upload(&mut self, job: UploadJob, _now: Tick) {
        self.enqueue(Task::Upload(job));
    }

    fn enqueue_fetch(&mut self, job: FetchJob, _now: Tick) {
        self.enqueue(Task::Fetch(job));
    }

    fn cancel(&mut self, db_op_id: i64) {
        let (lock, _) = &*self.shared;
        let mut q = lock.lock().unwrap();
        q.tasks.retain(|t| t.db_op_id() != db_op_id);
        let was_running = matches!(
            q.statuses.get(&db_op_id),
            Some(TransferStatus::Running { .. })
        );
        q.statuses.remove(&db_op_id);
        q.pod_ops.remove(&db_op_id);
        if was_running {
            q.cancelled.insert(db_op_id);
        }
    }

    fn cancel_pod(&mut self, pod_id: &str) {
        let (lock, _) = &*self.shared;
        let mut q = lock.lock().unwrap();
        let ids: Vec<i64> = q
            .pod_ops
            .iter()
            .filter(|(_, p)| p.as_str() == pod_id)
            .map(|(&id, _)| id)
            .collect();
        q.tasks.retain(|t| t.pod_id() != pod_id);
        for id in ids {
            let was_running = matches!(q.statuses.get(&id), Some(TransferStatus::Running { .. }));
            q.statuses.remove(&id);
            q.pod_ops.remove(&id);
            if was_running {
                q.cancelled.insert(id);
            }
        }
    }

    fn poll(&mut self, _now: Tick) -> HashMap<i64, TransferStatus> {
        let (lock, _) = &*self.shared;
        let mut q = lock.lock().unwrap();
        let snapshot = q.statuses.clone();
        let finished: Vec<i64> = q
            .statuses
            .iter()
            .filter(|(_, st)| {
                matches!(
                    st,
                    TransferStatus::Completed { .. } | TransferStatus::Failed(_)
                )
            })
            .map(|(&id, _)| id)
            .collect();
        for id in finished {
            q.statuses.remove(&id);
            q.pod_ops.remove(&id);
        }
        snapshot
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::clock::SystemClock;

    /// Finding 3 (rv1679): `LocalTransferPool` prunes terminal entries after `poll()` and supports cancelling
    /// queued/pod transfers cleanly.
    #[test]
    fn finding3_local_transfer_pool_prunes_finished_and_cancels_pod() {
        let clock: Arc<dyn Clock + Send + Sync> = Arc::new(SystemClock::start());
        let mut pool = LocalTransferPool::start(Arc::clone(&clock));
        let now = clock.monotonic();
        // Enqueue an upload with no endpoint so worker immediately finishes with Failed(Unreachable).
        pool.enqueue_upload(
            UploadJob {
                db_op_id: 1,
                pod_id: "pod-a".to_string(),
                endpoint: None,
                local_path: PathBuf::from("/nonexistent"),
                remote_path: "/root/x".to_string(),
                sha256: "a".repeat(64),
                total_bytes: 10,
                deadline: clock.deadline(Duration::from_secs(60)),
            },
            now,
        );
        // Wait briefly for worker thread to report Failed, then confirm second poll is pruned empty.
        let mut saw_failed = false;
        for _ in 0..50 {
            let snap = pool.poll(clock.monotonic());
            if matches!(snap.get(&1), Some(TransferStatus::Failed(_))) {
                saw_failed = true;
                break;
            }
            clock.sleep(Duration::from_millis(10));
        }
        assert!(saw_failed, "worker should complete failing op 1");
        let after = pool.poll(clock.monotonic());
        assert!(
            !after.contains_key(&1),
            "completed/failed status entry must be pruned after poll: {after:?}"
        );

        // Verify cancel_pod clears status/pod_ops immediately.
        pool.cancel_pod("pod-a");
        assert!(pool.shared.0.lock().unwrap().statuses.is_empty());
        assert!(pool.shared.0.lock().unwrap().pod_ops.is_empty());
    }
}
