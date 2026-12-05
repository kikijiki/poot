use super::{Db, Result, now_iso, params};

/// A pod (worker) record, spec 030. Its lifecycle is independent of any run: provisioned, `idle`,
/// assigned to a run (`busy`), released to `idle`, eventually `terminated`. A re-run can adopt an idle pod.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Pod {
    pub id: String,
    pub gpu_type: String,
    pub cloud: String,
    /// What the pod bills per hour (USD), as RunPod reported it at create.
    pub cost_per_hr: Option<f64>,
    pub image: String,
    pub status: String, // provisioning | idle | busy | unresponsive | reaping | terminated
    pub ssh_host: Option<String>,
    pub ssh_port: Option<u16>,
    pub current_run: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// The `idle` pods with a matching image and an SSH endpoint, in the order of `pods` (oldest first from
/// [`Db::live_pods`]).
pub(crate) fn idle_pods<'a>(pods: &'a [Pod], image: &str) -> impl Iterator<Item = &'a Pod> {
    pods.iter().filter(move |p| {
        p.status == "idle"
            && p.image == image
            && p.ssh_host.as_deref().is_some_and(|h| !h.is_empty())
            && p.ssh_port.is_some()
    })
}

// --- pods (spec 030): workers with a lifecycle independent of runs. ---
impl Db {
    pub(crate) fn set_pod_status(&self, id: &str, status: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE pods SET status=?2, updated_at=?3 WHERE id=?1",
            params![id, status, now_iso()],
        )?;
        Ok(())
    }

    /// Mark `id`'s record `reaping` before its `DELETE` is sent, so [`Self::claim_pod`] refuses a claim that
    /// arrives while the delete is at RunPod (or after a delete was attempted). A `terminated` or already
    /// `reaping` record is left as it is.
    pub(crate) fn fence_pod_reaping(&self, id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE pods SET status='reaping', current_run=NULL, updated_at=?2
             WHERE id=?1 AND status NOT IN ('terminated', 'reaping')",
            params![id, now_iso()],
        )?;
        Ok(())
    }

    /// Runpod confirmed the delete of `id`: the ledger records `delete_confirmed = 1` and stops accruing it, and
    /// its record, if it has one, is `terminated`.
    pub(crate) fn pod_confirmed_deleted(&self, id: &str, at: i64) -> Result<()> {
        self.spend_confirm_pod_deleted(id, at)?;
        self.conn.execute(
            "UPDATE pods SET status='terminated', updated_at=?2 WHERE id=?1 AND status != 'terminated'",
            params![id, now_iso()],
        )?;
        Ok(())
    }

    /// Pod ids whose `pods` record is marked `reaping` (an orphan taken for deletion, or a pod whose create
    /// resolved after its run ended or its intent closed `absent`).
    pub(crate) fn reaping_pod_ids(&self) -> Result<std::collections::HashSet<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id FROM pods WHERE status = 'reaping'")?;
        let ids = stmt
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(ids)
    }

    /// Ledger-backed pods marked `reaping` whose `DELETE` has not yet been confirmed, oldest first.
    pub(crate) fn reaping_ledger_pods(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT l.pod_id
             FROM ledger l
             JOIN pods p ON p.id = l.pod_id
             JOIN create_intents i ON i.id = l.intent
             WHERE p.status = 'reaping' AND l.delete_confirmed = 0
             ORDER BY i.sent_at, i.id",
        )?;
        let ids = stmt
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(ids)
    }

    /// Record a pod RunPod no longer has (a successful list omits it, or a read of it answers that it is gone) as
    /// `terminated`, keeping `updated_at`: the dashboard ends the pod's billing span there, so the time it was found
    /// gone must not stretch it. False when it was already terminated.
    pub(crate) fn mark_pod_gone(&self, id: &str) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE pods SET status='terminated' WHERE id=?1 AND status != 'terminated'",
            params![id],
        )?;
        Ok(n > 0)
    }

    pub(crate) fn set_pod_endpoint(&self, id: &str, host: &str, port: u16) -> Result<()> {
        self.conn.execute(
            "UPDATE pods SET ssh_host=?2, ssh_port=?3, updated_at=?4 WHERE id=?1",
            params![id, host, port as i64, now_iso()],
        )?;
        Ok(())
    }

    /// Mark a pod `busy` and record its holder. The run's own `pod_id` is set separately.
    pub(crate) fn assign_pod(&self, id: &str, run_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE pods SET status='busy', current_run=?2, updated_at=?3 WHERE id=?1",
            params![id, run_id, now_iso()],
        )?;
        Ok(())
    }

    /// Release a pod after a run: back to `idle`.
    pub(crate) fn release_pod(&self, id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE pods SET status='idle', current_run=NULL, updated_at=?2 WHERE id=?1",
            params![id, now_iso()],
        )?;
        Ok(())
    }

    /// One pod record by id, whatever its status.
    pub(crate) fn pod_record(&self, id: &str) -> Result<Option<Pod>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, gpu_type, cloud, image, status, ssh_host, ssh_port, current_run, created_at, updated_at, cost_per_hr
             FROM pods WHERE id = ?1",
        )?;
        let mut rows = stmt.query_map([id], Self::row_to_pod)?;
        Ok(rows.next().transpose()?)
    }

    /// All pods not yet `terminated`.
    pub(crate) fn live_pods(&self) -> Result<Vec<Pod>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, gpu_type, cloud, image, status, ssh_host, ssh_port, current_run, created_at, updated_at, cost_per_hr
             FROM pods WHERE status != 'terminated' ORDER BY created_at",
        )?;
        let rows = stmt
            .query_map([], Self::row_to_pod)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// All pods (any status), newest first.
    pub(crate) fn all_pods(&self, limit: i64) -> Result<Vec<Pod>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, gpu_type, cloud, image, status, ssh_host, ssh_port, current_run, created_at, updated_at, cost_per_hr
             FROM pods ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], Self::row_to_pod)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn row_to_pod(row: &rusqlite::Row) -> rusqlite::Result<Pod> {
        Ok(Pod {
            id: row.get(0)?,
            gpu_type: row.get(1)?,
            cloud: row.get(2)?,
            image: row.get(3)?,
            status: row.get(4)?,
            ssh_host: row.get(5)?,
            ssh_port: row.get::<_, Option<i64>>(6)?.map(|p| p as u16),
            current_run: row.get(7)?,
            created_at: row.get(8)?,
            updated_at: row.get(9)?,
            cost_per_hr: row.get(10)?,
        })
    }
}
