//! Test-support kernels (card 559, R468-016; POOT-1237): the executor-contract fixtures and importer-capability
//! probes, none with a planner call site. Each is loaded directly by the crate whose test needs it -
//! `poot-rocm-device`'s executor-contract fixtures (a device trap, an atomic counter, a busy-spin) and
//! `poot-wgpu-device`'s importer-capability probes (multi-array LDS + barrier, a runtime-value loop bound).
//! Authored in Rust (`pootc/kernels/probe/*.rs`). The assets are this package's, like every embedded asset, even
//! though only other crates' tests dispatch them (POOT-1700).
//! Compiled only for tests and the `test-support` feature: the shipped planner carries none of them.

kernel_assets! {
    kind = ProbeKernel;
    family = body_probe;

    AssertTrap {
        name: "assert_trap",
        json: include_str!("../../assets/assert_trap.kir.json"),
        source: "assert_trap",
        entry: "__poot_kernel_assert_trap",
        params: 3,
    },
    AtomicAddSumSmoke {
        name: "atomic_add_sum_smoke",
        json: include_str!("../../assets/atomic_add_sum_smoke.kir.json"),
        source: "atomic_add_sum_smoke",
        entry: "__poot_kernel_atomic_add_sum_smoke",
        params: 1,
    },
    SpinBusy {
        name: "spin_busy",
        json: include_str!("../../assets/spin_busy.kir.json"),
        source: "spin_busy",
        entry: "__poot_kernel_spin_busy",
        params: 2,
    },
    RowsumFor {
        name: "rowsum_for",
        json: include_str!("../../assets/rowsum_for.kir.json"),
        source: "rowsum_for",
        entry: "__poot_kernel_rowsum_for",
        params: 2,
    },
    RmsnormDyn {
        name: "rmsnorm_dyn",
        json: include_str!("../../assets/rmsnorm_dyn.kir.json"),
        source: "rmsnorm_dyn",
        entry: "__poot_kernel_rmsnorm_dyn",
        params: 4,
    },
}
