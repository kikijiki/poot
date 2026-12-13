//! A gather of two rows of a four-row table, shared by the integration binaries that compile or dump a
//! representative movement body.

use poot_kernel_ir::{Body, Ty};
use poot_kernelgen::{BodyLimits, KernelRequest, LaneStorage, MovementOp, MovementSpec, generate};

/// A gather of two rows of a four-row `[4, rest]` table in element type `dt`, with an `I32` index cast to
/// usize internally: a [`KernelRequest::Movement`] over a fixed shape, for the tests that compile or
/// dump a representative body.
pub(crate) fn gather_axis0_dt(name: &str, dt: Ty, rest: usize) -> Body {
    let limits = BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 16).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 12).unwrap(),
    };
    let mut body = generate(
        &KernelRequest::Movement(MovementSpec::new(
            LaneStorage::Elements { carrier: dt },
            vec![2, rest],
            MovementOp::Gather {
                in_shape: vec![4, rest],
                axis: 0,
                index_numel: 2,
            },
        )),
        &poot_target::DeviceCaps::ptx_default(),
        &limits,
    )
    .expect("a two-row gather over a four-row table is a valid movement")
    .body;
    body.name = name.to_string();
    body
}
