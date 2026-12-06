//! The devices and the step graph the exchange and residency rows share. Model-free: no shape, dtype, or name
//! is tied to any real checkpoint.
//!
//! Three targets differ in which stored extents of a 512-position, 128-wide KV cache they can use (a 2048-byte
//! head stride): [`plain`] has no DRAM channel data, so the capacity and one position more are both legal and
//! it chooses the capacity; [`camping`] is gfx1151 with the Strix Halo channel map, on which the capacity
//! camps, so only one position more is legal; [`declining`] plans no fused attention (its workgroup memory
//! holds no end combine), so the cache is read by position and only the capacity is legal.

use std::num::NonZeroU64;

use poot_graph_ir::ops::{AttentionKeys, MaskedAttention, attention_live, causal_mask_from_pos};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, Graph, IndexRange, Outputs, Scalar, Slot, StateRole, TensorType,
};
use poot_target::{
    AmdArch, Backend, DeviceCaps, LinkCost, MemoryDomain, MemoryTopology, Queried, ShareMechanism,
    ShareMechanisms, SubgroupSupport,
};
use poot_tensor::DType;
use poot_test_util::device_caps::default_caps_for;

use crate::multi_device::topology::DeviceId;
use crate::staged::TargetSet;
use crate::{CompileLimits, CompileOptions, Target};

pub(crate) const GIB: u64 = 1 << 30;
pub(crate) const CAPACITY: usize = 512;
pub(crate) const HEADS: usize = 2;
pub(crate) const HEAD_DIM: usize = 128;

pub(super) const DMA_BUF: &[ShareMechanism] = &[ShareMechanism::DmaBuf];

/// A staging cost of `latency_ns` and `bytes_per_second`.
pub(crate) fn link(latency_ns: u64, bytes_per_second: u64) -> Queried<LinkCost> {
    Queried::Known(LinkCost {
        latency_ns,
        bytes_per_second: NonZeroU64::new(bytes_per_second).expect("a link that moves bytes"),
    })
}

/// The host memory the fixtures' devices report: far more than any fixture's homes take.
pub(super) const HOST_MEMORY: u64 = 64 * GIB;

/// A topology of `domain` that exports through `export` and imports through `import`, on a host of
/// [`HOST_MEMORY`] bytes.
pub(crate) fn memory(
    domain: MemoryDomain,
    export: &'static [ShareMechanism],
    import: &'static [ShareMechanism],
) -> MemoryTopology {
    MemoryTopology {
        domain,
        share: ShareMechanisms { export, import },
        staging: Queried::Unknown,
        visibility_ns: Queried::Unknown,
        completion_wait_ns: Queried::Unknown,
        host_memory_bytes: Queried::Known(HOST_MEMORY),
        pci_address: Queried::Unknown,
    }
}

/// A `Host` device that exports a dma-buf of its allocations and imports nothing.
pub(crate) fn exporter() -> MemoryTopology {
    memory(MemoryDomain::Host, DMA_BUF, &[])
}

/// A `Host` device that imports a dma-buf and exports nothing.
pub(crate) fn importer() -> MemoryTopology {
    memory(MemoryDomain::Host, &[], DMA_BUF)
}

/// A `Host` device that shares nothing.
pub(crate) fn unshared() -> MemoryTopology {
    memory(MemoryDomain::Host, &[], &[])
}

fn gpu(backend: Backend, mut caps: DeviceCaps) -> Target {
    caps.memory_budget_bytes = Some(GIB);
    Target::Gpu { backend, caps }
}

/// A target with no DRAM channel data that plans the fused attention.
pub(crate) fn plain() -> Target {
    gpu(Backend::Nvptx, default_caps_for(Backend::Nvptx))
}

/// gfx1151 with the Strix Halo channel map, wave32 as its agent reports it.
pub(crate) fn camping() -> Target {
    let arch = AmdArch::gfx1151();
    gpu(
        Backend::AmdGcn(arch),
        DeviceCaps {
            dram_channels: poot_target::dram_channels::DramChannels::of_device_name("gfx1151"),
            subgroup: Queried::Known(SubgroupSupport::Present {
                min_size: 32,
                max_size: 32,
            }),
            ..DeviceCaps::rocm_default()
        },
    )
}

/// A target with no DRAM channel data and no subgroup, which the fused attention needs: it keeps the
/// attention decomposed.
pub(crate) fn declining() -> Target {
    gpu(
        Backend::AmdGcn(AmdArch::gfx1151()),
        DeviceCaps {
            dram_channels: None,
            subgroup: Queried::Unknown,
            ..DeviceCaps::rocm_default()
        },
    )
}

/// `target` with a memory budget of `bytes`.
pub(super) fn with_budget(target: Target, bytes: Option<u64>) -> Target {
    let Target::Gpu { backend, mut caps } = target else {
        panic!("the fixtures are GPU targets");
    };
    caps.memory_budget_bytes = bytes;
    Target::Gpu { backend, caps }
}

/// A set of `devices`, device `i` the `i`-th of them.
pub(crate) fn set(devices: &[(Target, MemoryTopology)]) -> TargetSet {
    TargetSet::new(
        devices
            .iter()
            .enumerate()
            .map(|(id, &(target, memory))| (DeviceId(id as u32), target, memory))
            .collect(),
    )
    .expect("distinct devices")
}

/// Devices `0..count`.
pub(crate) fn devices(count: u32) -> Vec<DeviceId> {
    (0..count).map(DeviceId).collect()
}

pub(crate) fn options() -> CompileOptions {
    CompileOptions::new(CompileLimits::STANDARD)
}

/// One decode step with all three kinds of carried state: a `[1, HEADS, CAPACITY, HEAD_DIM]` K and V cache
/// written at `Slot::Pos` and read by one attention, a paged `[64, 8, HEAD_DIM]` pool written at a slot, and a
/// recurrent `[1, HEAD_DIM]` matrix.
pub(super) fn step_graph() -> Graph {
    let b = Builder::for_tests();
    let constant =
        |name: &str, shape: Vec<usize>| b.constant(name, TensorType::f32(shape)).unwrap();
    let query = constant("q", vec![1, HEADS, 1, HEAD_DIM]);
    let new_key = constant("new_k", vec![1, HEADS, 1, HEAD_DIM]);
    let new_value = constant("new_v", vec![1, HEADS, 1, HEAD_DIM]);
    let pos = b
        .slot_ranged(
            Slot::Pos,
            TensorType::new(vec![1, 1], DType::I32),
            IndexRange::below(CAPACITY).expect("a non-empty range"),
        )
        .unwrap();
    let at = b.reshape(pos, vec![]).unwrap();
    let cache = |name: &str| {
        b.state_input(
            name,
            TensorType::f32(vec![1, HEADS, CAPACITY, HEAD_DIM]),
            StateRole::Positional { axis: 2 },
        )
        .unwrap()
    };
    let (key_in, value_in) = (cache("kv.k"), cache("kv.v"));
    let key = b.dynamic_update_slice_dyn(key_in, new_key, at, 2).unwrap();
    let value = b
        .dynamic_update_slice_dyn(value_in, new_value, at, 2)
        .unwrap();
    let mask = causal_mask_from_pos(&b, pos, CAPACITY, None).unwrap();
    let live = b
        .binary_scalar(
            ElementwiseBinOp::Add,
            b.reshape(pos, vec![1]).unwrap(),
            Scalar::I32(1),
        )
        .unwrap();
    let attended = attention_live(
        &b,
        MaskedAttention {
            q: query,
            keys: AttentionKeys::Single(key),
            v: value,
            mask,
            n_rep: 1,
            scale: 0.125,
            attn_logit_softcap: None,
            sinks: None,
        },
        live,
    )
    .unwrap()
    .out;

    let pool_in = b
        .state_input(
            "pool",
            TensorType::f32(vec![64, 8, HEAD_DIM]),
            StateRole::Positional { axis: 0 },
        )
        .unwrap();
    let row = constant("pool_row", vec![1, 8, HEAD_DIM]);
    let slot = b.slot(Slot::Token, TensorType::scalar(DType::I32)).unwrap();
    let pool = b.dynamic_update_slice_dyn(pool_in, row, slot, 0).unwrap();

    let mix_in = b
        .state_input(
            "mix",
            TensorType::f32(vec![1, HEAD_DIM]),
            StateRole::Recurrent,
        )
        .unwrap();
    let drive = constant("drive", vec![1, HEAD_DIM]);
    let mix = b.binary(ElementwiseBinOp::Add, mix_in, drive).unwrap();

    b.finish(Outputs::new(attended).with_state(&[
        (key_in, key),
        (value_in, value),
        (pool_in, pool),
        (mix_in, mix),
    ]))
    .unwrap()
}
