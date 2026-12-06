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
    db.set_pod_endpoint("p1", "1.2.3.4", 8700).unwrap();
    db.set_pod_status("p1", "idle").unwrap();
    let idle = db.live_pods().unwrap();
    assert_eq!(idle[0].status, "idle");
    assert_eq!(idle[0].ssh_host.as_deref(), Some("1.2.3.4"));
    assert_eq!(idle[0].ssh_port, Some(8700));
    // assign -> busy; release -> idle again.
    db.assign_pod("p1", "run-1").unwrap();
    let busy = db.live_pods().unwrap();
    assert_eq!(busy[0].status, "busy");
    assert_eq!(busy[0].current_run.as_deref(), Some("run-1"));
    db.release_pod("p1").unwrap();
    assert_eq!(db.live_pods().unwrap()[0].status, "idle");
    // terminate -> drops out of live_pods.
    db.set_pod_status("p1", "terminated").unwrap();
    assert!(db.live_pods().unwrap().is_empty());
    assert_eq!(db.all_pods(10).unwrap().len(), 1); // still in history
}
