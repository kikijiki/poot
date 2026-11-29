//! What a prepared program set retains on the host, and the limits on it.

use super::{HashSet, NonZeroU64, NonZeroUsize, StagedProgram};

/// The bound on what a driver retains: prepared entries by count, and by the bytes their charge
/// ([`DriverOptions::charge`](super::DriverOptions::charge)) reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedSetLimits {
    /// Most prepared entries the driver holds.
    pub max_entries: NonZeroUsize,
    /// Most host bytes those entries retain together, as [`DriverOptions::charge`](super::DriverOptions::charge) counts them.
    pub max_retained_bytes: NonZeroU64,
}

/// One owner of retained bytes that several prepared entries can hold at once, such as a kernel every
/// entry of one shape family shares. Identity is the key: two entries naming the same key hold the same
/// owner, whatever copies of its data their programs carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedOwner {
    /// Identity of the owner: entries naming the same key hold the one owner.
    pub key: String,
    /// Host bytes the owner holds, charged once however many entries hold it.
    pub bytes: u64,
}

/// What a program retains on the host while its entry stays prepared. The first entry to hold a shared
/// owner is charged its bytes, later holders are charged nothing for it, and the last release returns
/// them; `private` bytes belong to the one entry. Weights are shared by every entry of an executable and
/// are never charged here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Retention {
    /// The shared owners this entry holds, each charged once across the entries that hold it.
    pub shared: Vec<SharedOwner>,
    /// Bytes held by this entry alone.
    pub private: u64,
}

impl Retention {
    /// A retention of `bytes` held by one entry alone.
    pub fn private(bytes: u64) -> Self {
        Self {
            shared: Vec::new(),
            private: bytes,
        }
    }
}

/// How a driver measures what a compiled program retains.
pub type RetentionCharge = fn(&StagedProgram) -> Retention;

/// The host bytes a program's graph, plans and kernel bodies retain. Its value table, equations and
/// per-equation plans are private to the entry. Each distinct kernel body, keyed by its plan key, is a
/// shared owner: entries of one executable load a kernel once however many plans name it. The bytes are
/// the body's own size; the compiled artifact is the executor's and is bounded by
/// `CompileLimits::max_artifact_bytes` where it is loaded, and device memory is not counted here.
pub fn program_retention(program: &StagedProgram) -> Retention {
    let mut retention = Retention::default();
    let mut seen = HashSet::new();
    let mut own = |key: &str, body: &poot_kernel_ir::Body, retention: &mut Retention| {
        if seen.insert(key.to_string()) {
            retention.shared.push(SharedOwner {
                key: key.to_string(),
                bytes: body_bytes(body),
            });
        }
    };
    for (_, _, p) in program.stages() {
        let graph = p.graph();
        let values = graph.values().len() * size_of::<poot_graph_ir::ValueMeta>();
        let eqns = graph.eqns().len()
            * (size_of::<poot_graph_ir::Eqn>() + size_of::<poot_graph_plan::Plan>());
        retention.private += (values + eqns) as u64;
        for (_, plan) in p.planned() {
            match plan {
                poot_graph_plan::Plan::Dispatches(dispatches) => {
                    for dispatch in dispatches.iter() {
                        own(dispatch.key(), dispatch.body(), &mut retention);
                    }
                }
                poot_graph_plan::Plan::Alias(_)
                | poot_graph_plan::Plan::View { .. }
                | poot_graph_plan::Plan::Graph
                | poot_graph_plan::Plan::SideOutput { .. } => {}
            }
        }
    }
    retention
}

/// The host bytes of a kernel body: its locals, blocks and statements.
pub(super) fn body_bytes(body: &poot_kernel_ir::Body) -> u64 {
    let blocks: usize = body
        .blocks
        .iter()
        .map(|block| {
            size_of::<poot_kernel_ir::BasicBlock>()
                + block.statements.len() * size_of::<poot_kernel_ir::Statement>()
        })
        .sum();
    (body.locals.len() * size_of::<poot_kernel_ir::LocalDecl>() + blocks) as u64
}
