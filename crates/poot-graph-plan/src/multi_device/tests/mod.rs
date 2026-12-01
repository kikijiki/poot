//! Card 360 acceptance table row "Per-device capacity", and the POOT-1274 exchange and residency rows. Every
//! row's fixture device count and required mutation are named by its card; these tests honor them directly
//! rather than a uniform two-device default (see the card's own review note).

mod accounting;
mod exchange;
mod residency;

/// Small shared fixture builders, the handoff rows' too.
pub(crate) mod fixtures;
