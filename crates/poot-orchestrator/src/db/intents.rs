//! Create intents (POOT-ADR-0121, design 5.7): the durable record, committed before a create call, that a pod
//! of this name may exist. Runpod's create has no idempotency key, so the pod name `<owner prefix>i<intent id>`
//! is the one handle that ties a lost answer to its pod.
//!
//! An intent is `open` until the outcome is known: `created` (a ledger row carries the pod), `refused` (Runpod
//! definitely made nothing) or `absent` (two resolving lists did not show it).

use super::{Db, Result, now_iso, params};
use crate::clock::iso_from_secs;

/// What a create is about to ask for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NewIntent<'a> {
    pub(crate) plan_id: &'a str,
    pub(crate) class: &'a str,
    pub(crate) gpu: &'a str,
    pub(crate) cloud: &'a str,
    pub(crate) rate: f64,
    /// Unix seconds the pod may live to if created (`sent_at` plus the plan's maximum pod age).
    pub(crate) expires_at: i64,
}

/// An intent whose outcome is not known: a pod of its name may exist and bill.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OpenIntent {
    pub(crate) id: i64,
    pub(crate) plan_id: String,
    pub(crate) class: String,
    pub(crate) rate: f64,
    /// Unix seconds the pod may live to if it was rented.
    pub(crate) expires_at: i64,
    /// Unix seconds, taken just before the POST.
    pub(crate) sent_at: i64,
}

impl OpenIntent {
    /// The most a pod rented by this intent can bill up to its limit.
    pub(crate) fn liability(&self) -> f64 {
        self.rate * (self.expires_at - self.sent_at).max(0) as f64 / 3600.0
    }
}

/// Where an intent stands.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum IntentOutcome {
    Open,
    Created {
        pod_id: String,
        price_per_hr: f64,
    },
    /// The create rented `pod_id` and the ledger already has it as gone: deleted by a halt or its age, or no
    /// longer listed.
    Deleted {
        pod_id: String,
    },
    Refused,
    Absent,
}

impl Db {
    /// Commit an open intent and return its id. Called by the spend guard inside its check transaction.
    pub(crate) fn insert_intent(&self, new: &NewIntent<'_>, at: i64) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, expires_at, state, sent_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'open', ?7)",
            params![
                new.plan_id,
                new.class,
                new.gpu,
                new.cloud,
                new.rate,
                new.expires_at,
                at
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Every open intent, oldest first.
    pub(crate) fn open_intents(&self) -> Result<Vec<OpenIntent>> {
        let mut statement = self.conn.prepare(
            "SELECT id, plan_id, class, rate, expires_at, sent_at FROM create_intents
             WHERE state = 'open' ORDER BY id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(OpenIntent {
                id: row.get(0)?,
                plan_id: row.get(1)?,
                class: row.get(2)?,
                rate: row.get(3)?,
                expires_at: row.get(4)?,
                sent_at: row.get(5)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub(crate) fn intent_outcome(&self, intent: i64) -> Result<IntentOutcome> {
        let (state, pod_id, price, deleted_at): (String, Option<String>, Option<f64>, Option<i64>) =
            self.conn.query_row(
                "SELECT i.state, l.pod_id, l.price_per_hr, l.deleted_at FROM create_intents i
             LEFT JOIN ledger l ON l.intent = i.id WHERE i.id = ?1",
                params![intent],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )?;
        match (state.as_str(), pod_id, price) {
            ("open", ..) => Ok(IntentOutcome::Open),
            ("created", Some(pod_id), Some(price_per_hr)) => Ok(match deleted_at {
                None => IntentOutcome::Created {
                    pod_id,
                    price_per_hr,
                },
                Some(_) => IntentOutcome::Deleted { pod_id },
            }),
            ("refused", ..) => Ok(IntentOutcome::Refused),
            ("absent", ..) => Ok(IntentOutcome::Absent),
            (state, ..) => anyhow::bail!("create intent {intent} is {state} with no ledger row"),
        }
    }

    /// Runpod definitely refused the create: nothing was rented.
    pub(crate) fn intent_refused(&self, intent: i64, at: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE create_intents SET state = 'refused', resolved_at = ?2 WHERE id = ?1 AND state = 'open'",
            params![intent, at],
        )?;
        Ok(())
    }

    /// The create rented `pod_id` (its answer said so, or a list showed its name). One transaction closes the
    /// intent, puts the pod and its explicit limit in the ledger, records the creator's holder span from
    /// `sent_at`, records the pod and, while the plan's run is unfinished, makes it that run's pod: from this
    /// commit on, a crash leaves a pod that a resume or `reap` can see. A `created` intent is left as it is; one
    /// already closed `absent` takes the pod after all.
    pub(crate) fn intent_created(
        &self,
        intent: i64,
        pod_id: &str,
        price_per_hr: f64,
        at: i64,
    ) -> Result<()> {
        self.spend_atomically(|| {
            let closed = self.conn.execute(
                "UPDATE create_intents SET state = 'created', resolved_at = ?2
                 WHERE id = ?1 AND state IN ('open', 'absent')",
                params![intent, at],
            )?;
            if closed == 0 {
                return Ok(());
            }
            let (plan_id, sent_at, expires_at): (String, i64, i64) = self.conn.query_row(
                "SELECT plan_id, sent_at, expires_at FROM create_intents WHERE id = ?1",
                params![intent],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            self.conn.execute(
                "INSERT INTO ledger (intent, pod_id, price_per_hr, expires_at) VALUES (?1, ?2, ?3, ?4)",
                params![intent, pod_id, price_per_hr, expires_at],
            )?;
            self.conn.execute(
                "INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES (?1, ?2, ?3)",
                params![pod_id, &plan_id, sent_at],
            )?;
            self.conn.execute(
                "INSERT OR IGNORE INTO pods (id, gpu_type, cloud, cost_per_hr, image, status, created_at, updated_at)
                 SELECT ?2, i.gpu, i.cloud, ?3, r.image, 'provisioning', ?4, ?5
                 FROM create_intents i JOIN runs r ON r.id = i.plan_id WHERE i.id = ?1",
                params![
                    intent,
                    pod_id,
                    price_per_hr,
                    iso_from_secs(sent_at),
                    now_iso()
                ],
            )?;
            self.attach_pod_to_unfinished_run(&plan_id, pod_id)
        })
    }

    /// A successful list read at `listed_at`, late enough to resolve the intent, did not show its pod. The
    /// first such list is remembered; a second one at least `spacing` seconds later closes the intent `absent`.
    /// Returns whether it closed.
    pub(crate) fn intent_missed(&self, intent: i64, listed_at: i64, spacing: i64) -> Result<bool> {
        self.conn.execute(
            "UPDATE create_intents SET missed_at = ?2 WHERE id = ?1 AND state = 'open' AND missed_at IS NULL",
            params![intent, listed_at],
        )?;
        let closed = self.conn.execute(
            "UPDATE create_intents SET state = 'absent', resolved_at = ?2
             WHERE id = ?1 AND state = 'open' AND missed_at <= ?2 - ?3",
            params![intent, listed_at, spacing],
        )?;
        Ok(closed > 0)
    }
}
