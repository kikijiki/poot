//! How complete a bounded window of retained detail is.

/// Coverage of a bounded, retained window of *detail* (per-dispatch timing records, query
/// resources): never a property of the cumulative counters, which are always complete. A report that
/// carries detail must carry this alongside it, so sampled or truncated detail can never be read as
/// a complete per-dispatch account (Card 552 scope: "a report cannot silently claim complete
/// per-dispatch coverage from a sampled or truncated window").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Every eligible record in the requested window was retained and attributed.
    Complete,
    /// Sampling was configured on: only `sampled` of `total` eligible records were ever collected,
    /// by policy (not because of a resource bound).
    Unsampled {
        /// Records collected.
        sampled: u64,
        /// Eligible records.
        total: u64,
    },
    /// A record/byte/in-flight-resource bound was hit: `dropped` records beyond `retained` were
    /// evicted or never retained, not sampled out by policy.
    Truncated {
        /// Records kept.
        retained: u64,
        /// Records evicted or never retained.
        dropped: u64,
    },
    /// No detail was collected for this window at all (counters-only mode, or the device/backend
    /// cannot measure it).
    Unavailable,
}

impl Coverage {
    /// Whether the window is a complete per-dispatch account.
    pub fn is_complete(self) -> bool {
        matches!(self, Coverage::Complete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_complete_is_the_only_complete_variant() {
        assert!(Coverage::Complete.is_complete());
        assert!(!Coverage::Unavailable.is_complete());
        assert!(
            !Coverage::Truncated {
                retained: 1,
                dropped: 1
            }
            .is_complete()
        );
        assert!(
            !Coverage::Unsampled {
                sampled: 1,
                total: 2
            }
            .is_complete()
        );
    }
}
