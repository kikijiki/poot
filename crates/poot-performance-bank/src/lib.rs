//! The two tools every device crate runs over its own device, from its `performance_bank` and `calibrate_launch`
//! examples: the performance bank's measurement of one case of `benchmarks/performance-bank/cases.json`
//! ([`runner`]) and the fit of the planner's launch-cost ratios ([`calibrate`]).
//!
//! A library, not a file the examples include by path: a file compiled in from outside a package is judged by the
//! path of the checkout that built it, so in a shared target directory an example could measure with another
//! checkout's runner (POOT-1700).

pub mod calibrate;
pub mod runner;
