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
