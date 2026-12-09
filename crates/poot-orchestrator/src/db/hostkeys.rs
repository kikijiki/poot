//! Host keys (design 4.6, ADR-0121 stage 4): a pod's best-effort host identity is
//! `(data center, ssh direct host, probed GPU name + driver + host CPU)`. A probe failure or a host
//! fault records that key with a 24-hour expiry, and a new pod that lands on a recorded key is
//! discarded at its first probe: "discard on landing", never "exclude on create" - v2 has no
//! machine id and no host-exclusion filter.

use super::{Db, OptionalExtension, Result, params};

/// How long a recorded host key refuses pods (design 4.6: 24 hours).
pub(crate) const HOST_KEY_TTL_SECS: i64 = 24 * 60 * 60;

/// A recorded host key: what was wrong with the host, and the instant the record stops applying.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HostKeyRecord {
    pub(crate) key: String,
    pub(crate) until: i64,
    pub(crate) reason: String,
}

impl Db {
    /// Record `key` as bad for the next [`HOST_KEY_TTL_SECS`] seconds (design 4.6: a probe failure or a
    /// host fault), replacing an earlier record's window and reason. Expired records are pruned here,
    /// so the table only ever holds keys still inside their window.
    pub(crate) fn record_host_key(&self, key: &str, reason: &str, now: i64) -> Result<()> {
        self.conn
            .execute("DELETE FROM host_keys WHERE until <= ?1", params![now])?;
        self.conn.execute(
            "INSERT INTO host_keys (key, until, reason) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET until = excluded.until, reason = excluded.reason",
            params![key, now + HOST_KEY_TTL_SECS, reason],
        )?;
        Ok(())
    }

    /// The live record refusing `key` at `now`, if one was recorded less than 24 hours ago.
    pub(crate) fn active_host_key(&self, key: &str, now: i64) -> Result<Option<HostKeyRecord>> {
        Ok(self
            .conn
            .query_row(
                "SELECT key, until, reason FROM host_keys WHERE key = ?1 AND until > ?2",
                params![key, now],
                |row| {
                    Ok(HostKeyRecord {
                        key: row.get(0)?,
                        until: row.get(1)?,
                        reason: row.get(2)?,
                    })
                },
            )
            .optional()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str =
        "EU-RO-1|198.51.100.7|NVIDIA GeForce RTX 3090|570.124|AMD EPYC 7763 64-Core Processor";

    /// A recorded host key is live for exactly 24 hours from the record, refuses nothing else, and a
    /// second record refreshes the window (the real entry point `Db::record_host_key` is what the
    /// engine's probe paths call; `Db::active_host_key` is what they check).
    ///
    /// Mutation shown RED and restored GREEN on POOT-1681: drop the `until > ?2` window from
    /// `Db::active_host_key` -> this test fails at `the key must expire exactly at 24 hours`.
    #[test]
    fn a_host_key_refuses_for_exactly_24_hours_then_expires() {
        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000;
        db.record_host_key(KEY, "Unhealthy: uplink 0.50 < 1.00 MB/s", now)
            .unwrap();

        let record = db
            .active_host_key(KEY, now)
            .unwrap()
            .expect("the fresh key must refuse");
        assert_eq!(record.until, now + HOST_KEY_TTL_SECS);
        assert_eq!(record.reason, "Unhealthy: uplink 0.50 < 1.00 MB/s");
        assert!(
            db.active_host_key(KEY, now + HOST_KEY_TTL_SECS - 1)
                .unwrap()
                .is_some(),
            "the key must refuse one second before its 24-hour end"
        );
        assert!(
            db.active_host_key(KEY, now + HOST_KEY_TTL_SECS)
                .unwrap()
                .is_none(),
            "the key must expire exactly at 24 hours"
        );
        assert!(
            db.active_host_key("EU-RO-1|203.0.113.9|other gpu", now)
                .unwrap()
                .is_none(),
            "a key that was never recorded refuses nothing"
        );

        // A later fault on the same host refreshes the window and the reason.
        db.record_host_key(KEY, "HostFault: cuInit failed", now + 3600)
            .unwrap();
        let refreshed = db.active_host_key(KEY, now + 3600).unwrap().unwrap();
        assert_eq!(refreshed.until, now + 3600 + HOST_KEY_TTL_SECS);
        assert_eq!(refreshed.reason, "HostFault: cuInit failed");

        // Recording prunes keys already outside their window.
        db.record_host_key(
            "other|host|gpu|driver|cpu",
            "HostFault: GPU vanished",
            now + HOST_KEY_TTL_SECS + 4000,
        )
        .unwrap();
        assert!(
            db.active_host_key(KEY, now + HOST_KEY_TTL_SECS + 4000)
                .unwrap()
                .is_none(),
            "an expired record must be pruned by the next record"
        );
    }
}
