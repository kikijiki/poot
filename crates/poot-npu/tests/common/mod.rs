//! Shared support for the XDNA2 device rows: the device lock, an engine over the NPU, fixture constants and
//! the oracle comparison. `tests/common/mod.rs` compiles once per test binary that declares `mod common;`,
//! and each binary uses a different subset, so the blanket allow below is the only way to share them.
#![allow(
    dead_code,
    reason = "compiled once per test binary, each using a different subset"
)]

pub(crate) mod judge;
pub(crate) mod linked;

use std::fs::File;

use poot_eval::test_support::StepFixture;
use poot_executor::Engine;
use poot_executor_parity::Fixture;
use poot_graph_ir::{Graph, Slot, SlotKey};
use poot_npu::{XdnaConfig, XdnaDevice};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::{DType, HostTensor};

/// The held lock and an engine over the NPU. The lock is released when this drops.
pub(crate) struct Npu {
    pub(crate) engine: Engine<XdnaDevice>,
    _lock: File,
}

/// Hold `/tmp/poot-npu.lock` until the returned file drops: two runs never share the device.
pub(crate) fn lock() -> File {
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open("/tmp/poot-npu.lock")
        .expect("open the NPU lock file");
    lock.lock().expect("take the NPU lock");
    lock
}

/// The lock, and the device opened under it with `config`; `None` (a printed SKIP) when the device or the
/// Peano/IRON toolchain is absent and `POOT_REQUIRE_NPU` is not `1`. With it set, either absence fails the
/// row: the lane never passes on skips.
pub(crate) fn device(config: XdnaConfig) -> Option<(File, XdnaDevice)> {
    let lock = lock();
    let get = |name: &str| std::env::var(name).ok();
    for variable in ["POOT_AIE_LLC", "POOT_AIE_IRON"] {
        if get(variable).is_none() {
            let missing = format!("${variable} is unset (run under `nix develop .#npu`)");
            let reason = poot_runtime_common::device_skip::fail_if_required(
                DeviceBackend::Npu,
                get,
                missing,
            );
            eprintln!("POOT-SKIP: NPU toolchain unavailable: {reason}");
            return None;
        }
    }
    let device = open_or_skip(DeviceBackend::Npu, XdnaDevice::open_with(config))?;
    Some((lock, device))
}

/// An engine over the NPU (see [`device`]).
pub(crate) fn npu() -> Option<Npu> {
    let (lock, device) = device(XdnaConfig::default())?;
    Some(Npu {
        engine: Engine::new(device),
        _lock: lock,
    })
}

/// A named dense constant of the fixture's weight store, F32 or BF16 as stored.
pub(crate) struct Const {
    name: &'static str,
    shape: Vec<usize>,
    dtype: DType,
    bytes: Vec<u8>,
}

pub(crate) fn constant(name: &'static str, shape: &[usize], f: impl Fn(usize) -> f32) -> Const {
    let numel = shape.iter().product();
    Const {
        name,
        shape: shape.to_vec(),
        dtype: DType::F32,
        bytes: (0..numel).flat_map(|i| f(i).to_le_bytes()).collect(),
    }
}

/// A BF16 constant: `f`'s values rounded to bf16 to nearest even, stored as BF16 words.
pub(crate) fn constant_bf16(
    name: &'static str,
    shape: &[usize],
    f: impl Fn(usize) -> f32,
) -> Const {
    constant_bf16_words(name, shape, |i| poot_tensor::float::f32_to_bf16(f(i)))
}

/// A BF16 constant holding the words `f` gives, whatever they encode.
pub(crate) fn constant_bf16_words(
    name: &'static str,
    shape: &[usize],
    f: impl Fn(usize) -> u16,
) -> Const {
    let numel = shape.iter().product();
    Const {
        name,
        shape: shape.to_vec(),
        dtype: DType::BF16,
        bytes: (0..numel).flat_map(|i| f(i).to_le_bytes()).collect(),
    }
}

pub(crate) fn store(consts: &[Const]) -> WeightStore {
    let mut builder = WeightStore::builder();
    for c in consts {
        let dense =
            DenseWeight::try_new(c.dtype, c.shape.clone(), StoredBytes::from(c.bytes.clone()))
                .unwrap();
        builder.insert(c.name, WeightEntry::Dense(dense)).unwrap();
    }
    builder.build()
}

pub(crate) fn slot_key(name: &str) -> SlotKey {
    SlotKey::new(Slot::Activation, Some(name))
}

pub(crate) fn x_step(name: &str, shape: &[usize], f: impl Fn(usize) -> f32) -> Vec<StepFixture> {
    let numel: usize = shape.iter().product();
    vec![StepFixture {
        key: slot_key(name),
        tensor: HostTensor::f32(shape.to_vec(), (0..numel).map(f).collect()),
    }]
}

/// One fixture of the bank: whether its values are small integers, which every IEEE or AIE rounding of
/// `+ - *` and `max` reproduces exactly, so the device must equal the oracle bit for bit.
pub(crate) struct Row {
    pub(crate) fixture: Fixture,
    pub(crate) exact: bool,
}

pub(crate) fn assert_matches(
    name: &str,
    step: usize,
    got: &HostTensor,
    want: &HostTensor,
    exact: bool,
) {
    assert_eq!(got.dtype(), want.dtype(), "{name} step {step}: dtype");
    assert_eq!(got.shape(), want.shape(), "{name} step {step}: shape");
    let (got, want) = (got.to_f32().unwrap(), want.to_f32().unwrap());
    if !exact {
        poot_test_util::check_close_unit_floor(&got, &want, 1e-5)
            .unwrap_or_else(|worst| panic!("{name} step {step}: {worst}"));
        return;
    }
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() && !g.is_nan(),
            "{name} step {step} element {i}: the NPU computed {g}, the oracle {w}"
        );
    }
}

/// Compile `graph` for `target` the way every executor entry does, returning the error the planner raised.
pub(crate) fn refusal_of(
    graph: Graph,
    target: poot_graph_plan::Target,
) -> poot_graph_plan::Refusal {
    use poot_graph_plan::staged::StagedCompileError;
    use poot_graph_plan::{CompileError, CompileLimits, CompileOptions, PlanError};
    let Err(error) = poot_graph_plan::test_support::compile_single(
        &graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    ) else {
        panic!("the equation is admitted for the NPU");
    };
    match error {
        StagedCompileError::Compile(CompileError::Plan(plan)) => match *plan {
            PlanError::Refused(refusal) => *refusal,
            other => panic!("expected a typed refusal, got {other:?}"),
        },
        other => panic!("expected a planner refusal, got {other:?}"),
    }
}

/// A deterministic stream of values in `[0, 1)`.
pub(crate) struct Stream(pub(crate) u64);

impl Stream {
    pub(crate) fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// `n` values uniform in `[lo, hi)`.
    pub(crate) fn linear(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| lo + (hi - lo) * self.next()).collect()
    }

    /// `n` values of both signs spread over 25 binades around 1, with mantissas uniform in `[1, 2)`: their
    /// f32 sums round, and their rounding to bf16 moves each of them.
    pub(crate) fn heavy_tailed(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let mantissa = 1.0 + self.next();
                let exponent = (self.next() * 25.0) as i32 - 12;
                let sign = if self.next() < 0.5 { -1.0 } else { 1.0 };
                sign * mantissa * 2f32.powi(exponent)
            })
            .collect()
    }

    /// `n` values whose logarithm is uniform in `[ln lo, ln hi)`.
    pub(crate) fn logarithmic(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| (lo.ln() + (hi.ln() - lo.ln()) * self.next()).exp())
            .collect()
    }
}
