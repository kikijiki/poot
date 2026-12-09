use super::*;

impl Db {
    /// Seed a `provisioning` pod record created now, for a test about what happens to an existing record. The
    /// program itself writes one only through `intent_created`.
    pub(crate) fn create_pod_record(
        &self,
        id: &str,
        gpu_type: &str,
        cloud: &str,
        cost_per_hr: Option<f64>,
        image: &str,
    ) -> Result<()> {
        let now = now_iso();
        self.conn.execute(
            "INSERT INTO pods (id, gpu_type, cloud, cost_per_hr, image, status, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 'provisioning', ?6, ?6)",
            params![id, gpu_type, cloud, cost_per_hr, image, now],
        )?;
        Ok(())
    }
}

#[test]
fn pods_table_lifecycle_roundtrips() {
    let db = Db::open(":memory:").unwrap();
    db.create_pod_record("p1", "RTX 3090", "COMMUNITY", Some(0.22), "img-a")
        .unwrap();
    // the cloud and the hourly price RunPod reported are kept with the record.
    let recorded = &db.live_pods().unwrap()[0];
    assert_eq!(recorded.cloud, "COMMUNITY");
    assert_eq!(recorded.cost_per_hr, Some(0.22));
    // A pod fenced for deletion is `reaping` and its pool state `terminating`: leases see it, `reap`
    // protects nothing and the retry path deletes it (ADR-0121 invariant 2).
    db.fence_pod_reaping("p1").unwrap();
    let fenced = db.live_pods().unwrap();
    assert_eq!(fenced[0].status, "reaping");
    // terminate -> drops out of live_pods, but stays in history.
    db.pod_confirmed_deleted("p1", 1_000).unwrap();
    assert!(db.live_pods().unwrap().is_empty());
    assert_eq!(db.all_pods(10).unwrap().len(), 1); // still in history
}
