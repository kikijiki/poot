//! Card 559: the one authoring route and one asset manifest for kernels authored in ordinary Rust
//! (`pootc/kernels/<family>/*.rs`), imported by `pootc` to a [`Body`], shipped as a committed
//! `assets/*.kir.json` and parsed once per process via `OnceLock`. One file per family
//! ([`packed`], [`sampling`], [`state`], and the test-only [`probe`]) so a later card
//! that retires a whole family deletes one file plus its lines here, never a
//! scattered edit. [`MANIFEST`] is the single source of truth `pootc/tests/import_run.rs`'s
//! `committed_assets_match_their_kernel_sources` iterates: every committed asset has exactly one entry,
//! and every entry's source regenerates its committed bytes exactly (`just regen-kernel-assets`, card
//! 559 R-559-1..2).
//!
//! [`ImportedKernel`] is the one production accessor: `ImportedKernel::ArgmaxChunk.body()`. It holds only
//! kernels with a production consumer. The executor-contract fixtures (a device trap, a busy-spin, an
//! atomic counter, importer-capability probes) are [`ProbeKernel`]s, test support the crates that
//! load them reach through `poot-graph-plan`'s `test-support` feature. Each family file defines its own slice of
//! its kernel enum's variants (via `kernel_assets!`) plus the matching [`AssetEntry`] table. The macro also
//! emits each family's own equivalence tests (name, param count, distinct `OnceLock` cells), so no family
//! file hand-duplicates that test module.

use std::sync::OnceLock;

use poot_kernel_ir::Body;

/// Parse `json` into a [`Body`] on first access and cache it in `cell` for the process (every embedded
/// asset's `.body()` accessor shares this one parse-once helper).
pub(crate) fn parse_once(cell: &'static OnceLock<Body>, json: &str, name: &str) -> &'static Body {
    cell.get_or_init(|| {
        serde_json::from_str(json)
            .unwrap_or_else(|e| panic!("embedded {name} Body must deserialize: {e}"))
    })
}

/// One manifest row: a committed asset under this package's `assets/`, the kernel source it is regenerated from,
/// and the kernel's own entry-point name (its `body.name` once imported) and parameter count.
#[derive(Clone, Copy, Debug)]
#[cfg(any(test, feature = "test-support"))]
pub struct AssetEntry {
    /// The asset's file stem (`assets/<name>.kir.json`) and, for every entry but the coarsened tiled-GEMM
    /// family, the kernel source's file stem too.
    pub name: &'static str,
    /// The embedded text of the asset, which `manifest_tests` holds to the file `name` states.
    pub json: &'static str,
    /// The kernel source's file stem under `pootc/kernels/<family>/` (differs from `name` only for the
    /// coarsened tiled-GEMM bodies).
    pub source: &'static str,
    /// The imported `Body`'s own entry-point name (`__poot_kernel_<source>`), checked against the
    /// parsed body so an entry can never silently point at the wrong asset.
    pub entry: &'static str,
    /// The kernel's expected parameter count (buffers + metadata), checked against the parsed body.
    pub params: u32,
    /// The row's parsed body, so a consumer walks the variants through the one manifest.
    pub body: fn() -> &'static Body,
}

/// Define one family's variants of the kernel enum `kind` ([`ImportedKernel`] or [`ProbeKernel`]), their
/// [`AssetEntry`] table, and the family's `<kind>::body_<family>` arm (the entry/param-count, parse-once and
/// pairwise-distinct body checks over every family's entries live in `manifest_tests`). `family` names the
/// generated method (`body_packed`, `body_probe`, ...), dispatched from the kind's `body` below. `json` is the
/// `include_str!` of `assets/<name>.kir.json`, written in the family file: a path a macro builds cannot be
/// scanned for leaving the package (POOT-1700), so `manifest_tests` holds it to `name` instead.
macro_rules! kernel_assets {
    (
        kind = $kind:ident;
        family = $family:ident;
        $(
            $variant:ident {
                name: $name:literal,
                json: $json:expr,
                source: $source:literal,
                entry: $entry:literal,
                params: $params:expr $(,)?
            }
        ),+ $(,)?
    ) => {
        #[cfg(any(test, feature = "test-support"))]
        pub(crate) const ENTRIES: &[$crate::imported::AssetEntry] = &[
            $(
                $crate::imported::AssetEntry {
                    name: $name,
                    json: $json,
                    source: $source,
                    entry: $entry,
                    params: $params,
                    body: || $crate::imported::$kind::$variant.body(),
                }
            ),+
        ];

        impl $crate::imported::$kind {
            pub(crate) fn $family(self) -> ::std::option::Option<&'static ::poot_kernel_ir::Body> {
                $(
                    if self == $crate::imported::$kind::$variant {
                        static BODY: ::std::sync::OnceLock<::poot_kernel_ir::Body> =
                            ::std::sync::OnceLock::new();
                        return ::std::option::Option::Some($crate::imported::parse_once(
                            &BODY, $json, $name,
                        ));
                    }
                )+
                ::std::option::Option::None
            }
        }
    };
}

mod packed;
#[cfg(any(test, feature = "test-support"))]
mod probe;
mod sampling;
mod state;

/// The one kernel-authoring accessor: `ImportedKernel::ArgmaxChunk.body()`. One variant per shipped
/// kernel with a production consumer, contributed by its family file's `kernel_assets!` invocation. `pub`,
/// not `pub(crate)`: the executor engine reaches `CopyWords` through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportedKernel {
    // packed.rs
    /// Axis-0 embedding gather over a dense BF16 table read as packed `u32` lanes, widened to F32 in the kernel.
    PackedBf16RowGather,
    /// The `Cast(BF16 -> F32)` of a BF16 const read from its packed `u32` lanes.
    PackedBf16ToF32,
    /// Axis-0 embedding gather over a dense E4M3FN table read as packed `u32` lanes, widened to F32 in the kernel.
    PackedE4m3RowGather,
    // sampling.rs
    /// Greedy sampling stage 1: one workgroup per (row, chunk) reduces a chunk of logits to a partial `(value, index, bad index)`.
    ArgmaxChunk,
    /// Greedy sampling stage 2: reduces a row's chunk partials to the row's `(token, non_finite_index)`.
    ArgmaxCombine,
    /// Temperature and min-p sampling by the Gumbel-max trick, one workgroup per row (`SampleRule::Gumbel`).
    SampleGumbelArgmaxBatched,
    /// Top-k, temperature and min-p sampling: the Gumbel-max pass behind a top-k threshold bisection (`SampleRule::GumbelTopK`).
    SampleTruncatedGumbelArgmaxBatched,
    /// Top-p, top-k, temperature and min-p sampling in one dispatch (`SampleRule::GumbelTopKTopP`).
    SampleToppGumbelArgmaxBatched,
    /// Exact uniform noise for `OpKind::RandomUniform`, one thread per output element.
    RandomUniform,
    // state.rs
    /// A raw word-for-word copy, the engine's state-copy kernel for a device with no native buffer copy
    /// (`CopyMechanism::Kernel`).
    CopyWords,
}

impl ImportedKernel {
    /// Whether this template is one thread per output element, with a global index that follows its
    /// workgroup size: the planner generates its launch at the narrowest workgroup that clears the device's
    /// grid cap. Every other template owns its launch (a workgroup per row or chunk, whose reduction is sized
    /// for the shipped width), and nothing resizes it.
    pub(crate) fn is_elementwise(self) -> bool {
        match self {
            Self::PackedBf16RowGather
            | Self::PackedBf16ToF32
            | Self::PackedE4m3RowGather
            | Self::RandomUniform => true,
            Self::ArgmaxChunk
            | Self::ArgmaxCombine
            | Self::SampleGumbelArgmaxBatched
            | Self::SampleTruncatedGumbelArgmaxBatched
            | Self::SampleToppGumbelArgmaxBatched
            | Self::CopyWords => false,
        }
    }

    /// Parse (once per process) and return this kernel's imported `Body`. Tries each family's
    /// generated arm in turn; exactly one ever matches (`kernel_assets!`'s per-family match is
    /// exhaustive over that family's own variants).
    pub fn body(self) -> &'static Body {
        self.body_packed()
            .or_else(|| self.body_sampling())
            .or_else(|| self.body_state())
            .unwrap_or_else(|| unreachable!("{self:?} has no family body() arm"))
    }
}

/// A kernel authored in Rust for a test: an executor-contract fixture or an importer-capability probe. None
/// has a planner call site; each is loaded directly by the crate whose test needs it (`poot-rocm-device`'s
/// contract rows, `poot-wgpu-device`'s importer probes, `pootc`'s import-and-run rows). Not part of the shipped
/// [`ImportedKernel`] menu.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeKernel {
    /// A reachable bounds-check `Assert`, to prove it lowers to a real device trap.
    AssertTrap,
    /// Every lane atomically adds 1 into one `u32` counter, an exact order-independent reduction.
    AtomicAddSumSmoke,
    /// A finite busy-spin of a caller-chosen length, used to force a real completion-wait timeout.
    SpinBusy,
    /// Row sums over a constant column count, a loop with a compile-time bound.
    RowsumFor,
    /// RMSNorm whose hidden width is a runtime value from `dims`.
    RmsnormDyn,
}

#[cfg(any(test, feature = "test-support"))]
impl ProbeKernel {
    /// Parse (once per process) and return this probe's imported `Body`.
    pub fn body(self) -> &'static Body {
        self.body_probe()
            .unwrap_or_else(|| unreachable!("{self:?} has no probe body() arm"))
    }
}

/// The one kernel-asset manifest: every committed `.kir.json` this workspace ships, grouped by family.
/// `pootc/tests/import_run.rs::committed_assets_match_their_kernel_sources` iterates it to prove this
/// package's `assets/` directory holds exactly these files, byte-identical to regenerating each entry
/// from its `pootc/kernels/<family>/<source>.rs`.
#[cfg(any(test, feature = "test-support"))]
pub const MANIFEST: &[&[AssetEntry]] = &[
    packed::ENTRIES,
    sampling::ENTRIES,
    state::ENTRIES,
    probe::ENTRIES,
];

#[cfg(test)]
mod manifest_tests {
    use super::*;

    fn all_bodies() -> impl Iterator<Item = &'static Body> {
        MANIFEST
            .iter()
            .flat_map(|family| family.iter().map(|entry| (entry.body)()))
    }

    /// Every row embeds the asset its name states, the file the staleness test regenerates and compares.
    /// Mutation (observed red): point one row's `json` at another asset.
    #[test]
    fn each_entry_embeds_the_asset_its_name_states() {
        let assets = poot_test_util::manifest_dir().join("assets");
        for entry in MANIFEST.iter().flat_map(|family| family.iter()) {
            let path = assets.join(format!("{}.kir.json", entry.name));
            let committed = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            assert!(
                entry.json == committed,
                "the row {} does not embed {}",
                entry.name,
                path.display()
            );
        }
    }

    /// Every manifest row's body is the entry point and arity the row declares, with blocks.
    #[test]
    fn each_body_matches_its_manifest_entry() {
        for entry in MANIFEST.iter().flat_map(|family| family.iter()) {
            let body = (entry.body)();
            assert_eq!(body.name, entry.entry, "asset {}", entry.name);
            assert_eq!(
                body.params().count() as u32,
                entry.params,
                "asset {}",
                entry.name
            );
            assert!(!body.blocks.is_empty(), "{} has no blocks", entry.name);
        }
    }

    #[test]
    fn each_body_is_parsed_once_and_static() {
        for entry in MANIFEST.iter().flat_map(|family| family.iter()) {
            assert!(
                std::ptr::eq((entry.body)(), (entry.body)()),
                "{} reparsed",
                entry.name
            );
        }
    }

    #[test]
    fn bodies_do_not_share_a_cell_or_a_kernel_name() {
        let bodies: Vec<_> = all_bodies().collect();
        for (i, a) in bodies.iter().enumerate() {
            for b in &bodies[i + 1..] {
                assert!(
                    !std::ptr::eq(*a, *b),
                    "{} and {} share a Body",
                    a.name,
                    b.name
                );
                assert_ne!(a.name, b.name, "two bodies share a kernel name");
            }
        }
    }
}
