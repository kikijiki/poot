//! CPU-oracle fixtures with no production caller, for the executor, planner and device tests above this crate
//! (card 643, card 671: dead under the strict dead-pub rule, a test reference is never a use): the live-attention
//! graph, staged-chain evaluator, and the oracle for a graph whose weights bind through a `WeightMap`.
//!
//! Pure-public I32 gather fixtures moved to dev-only `poot-executor-parity`. The modules kept here are shared by
//! lower-rank crates (`poot-graph-plan`, `poot-models`) that cannot depend on `poot-executor-parity`.

pub mod live_attention;
pub mod stage_chain;
pub mod weight_map_oracle;

/// One step's slot value for a fixture graph: the slot's key and its typed host tensor. Defined beside the
/// shared CPU oracle ([`weight_map_oracle::oracle_for`]) that takes it, so `poot-executor-parity`, `poot_models::test_support`
/// and the device crates name one type.
#[derive(Clone)]
pub struct StepFixture {
    /// The slot the tensor binds to.
    pub key: poot_graph_ir::SlotKey,
    /// The slot's value for the step.
    pub tensor: poot_tensor::HostTensor,
}
