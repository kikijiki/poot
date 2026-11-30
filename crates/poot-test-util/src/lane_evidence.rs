//! What a device-lane row reports about the run it made.
//!
//! The supported-models page counts some features by the cases that show them, not by what a case is
//! called. Such a case asserts what the engine did and prints a `POOT-EVIDENCE` line.
//! `scripts/check-required-cases.py` reads that line from the lane's results and holds it against the lane's
//! committed evidence list: a listed case that reports nothing fails the lane, and so does a required case
//! that reports and is not listed.

/// Assert that a driver of this case decoded a batch (two or more rows of a model in one device step) and
/// report it. `steps` is that driver's `DriverStats::batched_decode_steps`.
#[track_caller]
pub fn batched_decode(steps: u64) {
    assert!(
        steps > 0,
        "no device step of the driver decoded two or more rows"
    );
    println!("POOT-EVIDENCE batched-decode: {steps} steps");
}
