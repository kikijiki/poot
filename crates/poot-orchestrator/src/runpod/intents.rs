//! Resolving create intents against Runpod's pod list (design 5.7).
//!
//! A create whose answer is lost may or may not have rented a pod, and Runpod's list lags a create. So an open
//! intent is judged only by a list read at least [`RESOLVE_AFTER_SECS`] after its POST: a pod of its name is
//! adopted; two such lists, [`MISS_SPACING_SECS`] apart, without it close the intent `absent`. A list that
//! fails says nothing.

use anyhow::Result;

use super::Pod;
use crate::clock::LISTING_GRACE_SECS;
use crate::db::{Db, OpenIntent};
use crate::logging::log;

/// How long after its POST an intent is first judged: twice the listing grace (the create call itself times
/// out after 60 s).
pub(crate) const RESOLVE_AFTER_SECS: i64 = 2 * LISTING_GRACE_SECS;

/// The least time between the two lists that close an intent `absent`: two reads of the same instant are one
/// observation.
pub(crate) const MISS_SPACING_SECS: i64 = LISTING_GRACE_SECS;

/// A create that cannot be followed by another yet: an open intent stands in the way. The caller waits for
/// that intent to resolve.
#[derive(Debug, thiserror::Error)]
pub(crate) enum CreateHold {
    /// This call's POST got no definite answer (a 5xx, a timeout, a transport error or an unreadable 201): the
    /// pod may exist and bill.
    #[error(
        "ambiguous create (intent i{intent}): the pod may exist, so no create of its class is sent until a pod \
         list resolves it: {cause}"
    )]
    Ambiguous { intent: i64, cause: String },
    /// An earlier create of this class has no known outcome; nothing was sent.
    #[error(
        "create intent i{intent} of this GPU class is unresolved, so nothing is sent until it resolves"
    )]
    Blocked { intent: i64 },
}

/// Whether a list read now could judge `intent`.
pub(super) fn is_due(intent: &OpenIntent, now: i64) -> bool {
    now >= intent.sent_at + RESOLVE_AFTER_SECS
}

/// Judge every due open intent, and any intent earlier closed `absent` whose pod appeared late, against
/// `listed`, a SUCCESSFUL pod list whose request was sent at `listed_at`.
pub(crate) fn resolve_intents(db: &Db, listed: &[Pod], listed_at: i64) -> Result<()> {
    let due: Vec<OpenIntent> = db
        .open_intents()?
        .into_iter()
        .filter(|intent| is_due(intent, listed_at))
        .collect();
    let absent = db.absent_intents()?;
    if due.is_empty() && absent.is_empty() {
        return Ok(());
    }
    let owner = db.pod_owner_prefix()?;
    for intent in due {
        let name = owner.intent_name(intent.id);
        match listed.iter().find(|pod| pod.name == name) {
            Some(pod) => {
                let price = pod
                    .cost_per_hr
                    .filter(|cost| *cost > 0.0)
                    .unwrap_or(intent.rate);
                log(format!(
                    "  the create {name} did rent pod {} ({price:.2} per hour): adopted",
                    pod.id
                ));
                db.intent_created(intent.id, &pod.id, price, listed_at)?;
            }
            None => {
                if db.intent_missed(intent.id, listed_at, MISS_SPACING_SECS)? {
                    log(format!(
                        "  the create {name} rented nothing: two lists do not show it"
                    ));
                } else {
                    log(format!(
                        "  the create {name} is not listed yet; it stays open until a second list"
                    ));
                }
            }
        }
    }
    for intent in absent {
        let name = owner.intent_name(intent.id);
        if let Some(pod) = listed.iter().find(|pod| pod.name == name) {
            let price = pod
                .cost_per_hr
                .filter(|cost| *cost > 0.0)
                .unwrap_or(intent.rate);
            log(format!(
                "  the create {name}, earlier judged absent, rented pod {} ({price:.2} per hour): marking for deletion",
                pod.id
            ));
            db.intent_created(intent.id, &pod.id, price, listed_at)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::db::{GpuClassConfig, NewIntent, PoolPodState};

    /// The class these tests admit, so a resolved intent's pod is adopted into the pool in `booting`
    /// (without it `intent_created` still records the ledger row but no `pods` row).
    fn admit(db: &Db, class: &str) {
        db.admit_gpu_class(
            &GpuClassConfig {
                id: class.to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["SECURE".to_string()],
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
                container_disk_gb: 40,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.40),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 43_200,
                data_centers: vec![],
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            0,
        )
        .unwrap();
    }

    fn open_intent(db: &Db, class: &str, sent_at: i64) -> i64 {
        db.insert_intent(
            &NewIntent {
                plan_id: "run-1",
                class,
                gpu: "NVIDIA GeForce RTX 3090",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: sent_at + 3600,
            },
            sent_at,
        )
        .unwrap()
    }

    fn listed_pod(db: &Db, id: &str, intent: i64, cost: &str) -> Pod {
        let name = db.pod_owner_prefix().unwrap().intent_name(intent);
        serde_json::from_str(&format!(
            r#"{{"id":"{id}","name":"{name}","status":"RUNNING","cost":{cost}}}"#
        ))
        .unwrap()
    }

    /// Design 5.7 (SC-006): an intent is `absent` only after two SUCCESSFUL lists [`MISS_SPACING_SECS`]
    /// apart that do not show its pod, and no list before [`RESOLVE_AFTER_SECS`] judges it at all. A pod
    /// that appears only after the intent closed `absent` is marked for deletion, never adopted.
    /// Mutations shown RED and restored GREEN: judge at any age (the too-early assertion is red) or close on
    /// the first miss / drop the spacing (the two shorter assertions are red).
    #[test]
    fn an_intent_is_absent_only_after_two_spaced_lists_without_it() {
        let db = Db::open(":memory:").unwrap();
        admit(&db, "rtx3090");
        let sent = 1_000;
        let intent = open_intent(&db, "rtx3090", sent);

        // Too early to look: a list lags the create, so a young intent is not judged.
        resolve_intents(&db, &[], sent + RESOLVE_AFTER_SECS - 1).unwrap();
        assert_eq!(db.open_intents().unwrap().len(), 1, "judged too early");

        let first = sent + RESOLVE_AFTER_SECS;
        resolve_intents(&db, &[], first).unwrap();
        assert_eq!(
            db.open_intents().unwrap().len(),
            1,
            "one miss closes nothing"
        );

        resolve_intents(&db, &[], first + MISS_SPACING_SECS - 1).unwrap();
        assert_eq!(
            db.open_intents().unwrap().len(),
            1,
            "two misses closer than the spacing are one observation"
        );

        resolve_intents(&db, &[], first + MISS_SPACING_SECS).unwrap();
        assert!(
            db.open_intents().unwrap().is_empty(),
            "two spaced lists without the pod must close it"
        );
        assert_eq!(db.absent_intents().unwrap().len(), 1);

        // The pod shows only now: it is marked for deletion (nothing recorded the create's answer).
        resolve_intents(
            &db,
            &[listed_pod(&db, "pod-9", intent, "0.25")],
            first + 2 * MISS_SPACING_SECS,
        )
        .unwrap();
        assert_eq!(
            db.reaping_ledger_pods().unwrap(),
            vec!["pod-9".to_string()],
            "a pod of an intent already closed absent is deleted, not adopted"
        );
    }

    /// Design 5.7: a list read at or after [`RESOLVE_AFTER_SECS`] that shows the intent's pod adopts it at
    /// the list's price into the pool (`booting`), and the ledger counts exactly that one pod - the
    /// no-double-buy rule of SC-006.
    /// Mutation: judge a young intent (the too-early assertion is red) or adopt at the intent's rate (the
    /// price assertion is red).
    #[test]
    fn a_late_list_that_shows_the_pod_adopts_it() {
        let db = Db::open(":memory:").unwrap();
        admit(&db, "rtx3090");
        let sent = 1_000;
        let intent = open_intent(&db, "rtx3090", sent);

        resolve_intents(
            &db,
            &[listed_pod(&db, "pod-9", intent, "0.25")],
            sent + RESOLVE_AFTER_SECS - 1,
        )
        .unwrap();
        assert_eq!(
            db.open_intents().unwrap().len(),
            1,
            "too early to look: the list must not judge it"
        );

        resolve_intents(
            &db,
            &[listed_pod(&db, "pod-9", intent, "0.25")],
            sent + RESOLVE_AFTER_SECS,
        )
        .unwrap();
        assert!(db.open_intents().unwrap().is_empty(), "the intent resolved");
        let pod = db
            .pool_pod("pod-9")
            .unwrap()
            .expect("the pod is adopted into the pool");
        assert_eq!(pod.state, PoolPodState::Booting);
        assert_eq!(
            pod.cost_per_hr,
            Some(0.25),
            "adopted at the list's price, not the intent's rate"
        );
        assert_eq!(
            db.spend_live_pods().unwrap().len(),
            1,
            "exactly one pod in the ledger: no second create of the class is sent"
        );
    }
}
