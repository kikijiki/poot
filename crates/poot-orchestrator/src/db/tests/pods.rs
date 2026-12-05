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

/// The ids [`idle_pods`] offers a run of `image`.
fn offered(pods: &[Pod], image: &str) -> Vec<String> {
    idle_pods(pods, image).map(|p| p.id.clone()).collect()
}

#[test]
fn idle_pods_match_idle_image_with_ssh_oldest_first() {
    let pods = vec![
        pod("busy", "busy", "img-a", true),     // wrong status
        pod("nossh", "idle", "img-a", false),   // idle but no endpoint yet
        pod("wrongimg", "idle", "img-b", true), // idle but different image
        pod("good", "idle", "img-a", true),     // adoptable, offered first
        pod("good2", "idle", "img-a", true),    // adoptable, offered after `good`
    ];
    assert_eq!(offered(&pods, "img-a"), ["good", "good2"]);
    assert_eq!(offered(&pods, "img-z"), [""; 0]); // no idle pod for this image
    assert_eq!(offered(&[], "img-a"), [""; 0]); // empty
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
    // provisioning, no endpoint -> not adoptable.
    assert_eq!(offered(&db.live_pods().unwrap(), "img-a"), [""; 0]);
    db.set_pod_endpoint("p1", "1.2.3.4", 8700).unwrap();
    db.set_pod_status("p1", "idle").unwrap();
    // now idle + endpoint -> adoptable.
    assert_eq!(offered(&db.live_pods().unwrap(), "img-a"), ["p1"]);
    // assign -> busy, not adoptable; release -> idle again.
    db.assign_pod("p1", "run-1").unwrap();
    assert_eq!(offered(&db.live_pods().unwrap(), "img-a"), [""; 0]);
    let busy = db.live_pods().unwrap();
    assert_eq!(busy[0].status, "busy");
    assert_eq!(busy[0].current_run.as_deref(), Some("run-1"));
    db.release_pod("p1").unwrap();
    assert_eq!(offered(&db.live_pods().unwrap(), "img-a"), ["p1"]);
    // terminate -> drops out of live_pods.
    db.set_pod_status("p1", "terminated").unwrap();
    assert!(db.live_pods().unwrap().is_empty());
    assert_eq!(db.all_pods(10).unwrap().len(), 1); // still in history
}
