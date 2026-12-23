//! The indexed packed contraction's row selection: output row `m` of `out[m, n] = sum over k of x[m, k] *
//! decode(expert ids[m], n, k)` reads the slab of expert `ids[m]` in every source of an expert-stacked table.
//!
//! Row selection is a property of the contraction's index map, not of the decode: the shared Gemv loop nest
//! ([`crate::contraction::gemv_body`]) and the descriptor-driven decode ([`super::decode_plan::DecodePlan`],
//! [`super::planar::PlanarPlan`]) are unchanged, and only the source each decode reads moves. Flat output
//! column `m * N + n` is the "weight row" of the Gemv; this module turns it into the weight row `n` of expert
//! `ids[m]`, each source's slab word offset (`expert * slab_words`), and the NaN poison of an invalid id.
//!
//! Metadata, in order: the dense indexed contraction's `K`, `N`, `M`, `x_groups`, `tile_offset` and `E` (the
//! register-tiled schedule's words, then the expert count; the Gemv reads `K`, `N` and `E`), then one word per
//! source, in [`poot_quant::PackedWeight::sources`] order, holding that source's slab stride in `u32` words
//! ([`poot_quant::PackedWeight::slab_words`], the per-expert word padding of the uploaded table).

use poot_kernel_ir::{BinOp, Body, Local, Ty};
use poot_quant::OperandStorage;

use super::decode_plan::DecodePlan;
use super::planar::{PlanarPlan, PlanarRow};
use super::source::{PieceAlignment, Source};
use crate::KernelGenError;
use crate::contraction::{
    Epilogue, GroupedRows, META_EXPERTS, META_N, META_PACKED_SLAB_WORDS, RowExpert, TiledBody,
    TiledLaunch, TiledWeight, emit_poison, emit_row_expert, tiled_body,
};
use crate::emit::{Emit, bin, copy, cu, emit_read_meta};
use crate::helpers::{ld, local, slice_dtype};
use crate::precision::{ProductRead, stored_ty};

/// The row selection of an indexed packed Gemv: the `ids` buffer, the `metadata` buffer to read it
/// from, and the launch-known per-source slab strides (`META_PACKED_SLAB_WORDS..`) when provided.
#[derive(Clone, Copy)]
pub(crate) struct ExpertRows<'a> {
    pub(crate) ids: Local,
    pub(crate) metadata: Local,
    pub(crate) slab_strides: &'a [u32],
}

/// What a lane's `rows` flat output columns read from an expert-stacked table, resolved once per
/// lane before the `K` loop: the activation row `m`, each lane row's within-expert weight row, the
/// expert's slab word offset in each source, the output row width `N`, and the poison to combine
/// into each row's reduced sum after the `K` loop.
pub(crate) struct SelectedRows {
    /// Activation row `m` (`weight_rows[0] / N`).
    pub(crate) m: Local,
    /// Within-expert weight row `n_r = weight_rows[r] % N` for each `r in 0..rows`.
    weight_rows: Vec<Local>,
    /// `N`: the weight's `out`, which a planar decode needs as its out extent.
    pub(crate) out_rows: Local,
    /// `0.0` for a valid expert id and NaN otherwise.
    pub(crate) poison: Local,
    /// `(u32-word offset, proven slab alignment in bits)` of the selected expert's slab in each source.
    slab_words: Vec<(Local, u32)>,
}

impl SelectedRows {
    /// Within-expert weight row for lane row `row_index`.
    pub(crate) fn weight_row(&self, row_index: usize) -> Local {
        self.weight_rows[row_index]
    }

    /// All within-expert weight rows in lane-row order.
    pub(crate) fn weight_rows(&self) -> &[Local] {
        &self.weight_rows
    }

    /// Source `index` (a buffer of `words`) read relative to the selected expert's slab.
    pub(crate) fn source(&self, index: usize, words: Local) -> Source {
        let (slab_word, align_bits) = self.slab_words[index];
        Source::in_slab(words, slab_word, align_bits)
    }
}

impl ExpertRows<'_> {
    /// Resolve expert selection once per lane before the `K` loop over `weight_rows` and `sources`
    /// source buffers. All `rows` of a lane share `m = weight_rows[0] / N` whenever `rows` divides
    /// `N` (otherwise the Gemv frame's block-straddle poison already turns every row's sum to NaN).
    pub(crate) fn select_rows(
        self,
        e: &mut Emit,
        weight_rows: &[Local],
        sources: usize,
    ) -> SelectedRows {
        self.select_rows_with_divisor(e, weight_rows, sources, 1)
    }

    /// [`Self::select_rows`] when `metadata[META_N]` holds `N * act_row_divisor` so `gemv_body`
    /// indexes activation row `m / act_row_divisor`.
    pub(crate) fn select_rows_with_divisor(
        self,
        e: &mut Emit,
        weight_rows: &[Local],
        sources: usize,
        act_row_divisor: usize,
    ) -> SelectedRows {
        let n_meta = emit_read_meta(e, self.metadata, META_N);
        let n = if act_row_divisor > 1 {
            bin(e, Ty::Usize, BinOp::Div, copy(n_meta), cu(act_row_divisor))
        } else {
            n_meta
        };
        let experts = emit_read_meta(e, self.metadata, META_EXPERTS);
        let m = bin(e, Ty::Usize, BinOp::Div, copy(weight_rows[0]), copy(n));
        let mapped_rows: Vec<Local> = weight_rows
            .iter()
            .map(|&row| bin(e, Ty::Usize, BinOp::Rem, copy(row), copy(n)))
            .collect();
        let RowExpert { expert, valid } = emit_row_expert(e, self.ids, m, experts);
        let poison = emit_poison(e, valid);
        let slab_words = slab_words(e, self.metadata, expert, sources)
            .into_iter()
            .enumerate()
            .map(|(source, word)| {
                let align_bits = self
                    .slab_strides
                    .get(source)
                    .copied()
                    .map_or(32, PieceAlignment::slab_align_bits);
                (word, align_bits)
            })
            .collect();
        SelectedRows {
            m,
            weight_rows: mapped_rows,
            out_rows: n,
            poison,
            slab_words,
        }
    }
}

/// The `u32`-word offset of `expert`'s slab in each of `sources` source buffers: `expert * slab_words`.
fn slab_words(e: &mut Emit, metadata: Local, expert: Local, sources: usize) -> Vec<Local> {
    (0..sources)
        .map(|source| {
            let words = emit_read_meta(e, metadata, META_PACKED_SLAB_WORDS + source);
            bin(e, Ty::Usize, BinOp::Mul, copy(expert), copy(words))
        })
        .collect()
}

/// The descriptor's decode of an expert-stacked table, by storage: the block layouts address a block in one
/// source ([`DecodePlan`]); a planar layout reads several ([`PlanarPlan`]).
enum Decode {
    Block(DecodePlan),
    Planar(PlanarPlan),
}

impl Decode {
    /// The constant tables the decode reads ([`DecodePlan::constant_tables`]); a planar layout has none.
    fn constant_tables(&self) -> Vec<poot_kernel_ir::ConstantTableDecl> {
        match self {
            Self::Block(plan) => plan.constant_tables(),
            Self::Planar(_) => Vec::new(),
        }
    }
}

/// The register-tiled schedule of an indexed packed contraction (prefill, many rows): params `(activation, groups,
/// sources.., epilogue leaves.., metadata, out)` like the Gemv's (the expert operand is the rows' grouping,
/// [`poot_graph_ir::ExpertRows::Grouped`]), the body [`tiled_body`] over the grouped rows ([`GroupedRows`]) that the
/// dense indexed contraction shares, each tile reading its expert's slab in every source and each staged run
/// decoding weight row `n` of that slab.
#[expect(
    clippy::too_many_arguments,
    reason = "indexed packed tiled body takes name, format, launch, k, row divisor, epilogue, read, and conversions"
)]
pub(super) fn indexed_register_tiled(
    name: &str,
    format: poot_quant::WeightFormat,
    launch: TiledLaunch,
    k: usize,
    act_row_divisor: usize,
    epilogue: Option<&Epilogue>,
    read: ProductRead,
    conversions: poot_target::RoundingConversions,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    let decode = match descriptor.storage {
        OperandStorage::Planar(_) => {
            Decode::Planar(PlanarPlan::of(&descriptor)?.on(conversions).with_k(Some(k)))
        }
        _ => Decode::Block(DecodePlan::of(&descriptor)?.on(conversions)),
    };
    let sources = match &decode {
        Decode::Block(_) => 1,
        Decode::Planar(plan) => plan.source_count(),
    };
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("packed_contraction")?,
        None => Vec::new(),
    };
    let store = epilogue.and_then(Epilogue::store);
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(stored_ty(read.activation_stored), false), false),
        ld(slice_dtype(Ty::I32, false), false),
    ];
    params.extend((0..sources).map(|_| ld(slice_dtype(Ty::U32, false), false)));
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_dtype(stored_ty(store), true), true));
    let words: Vec<Local> = (0..sources as u32).map(|index| local(3 + index)).collect();
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(3 + (sources + j) as u32))
        .collect();
    let metadata = local(3 + (sources + leaf_count) as u32);
    let tables = decode.constant_tables();
    let mut slabs = |e: &mut Emit, expert: Local| slab_words(e, metadata, expert, sources);
    // Each source read relative to the step's expert slab (`step`, one word offset per source).
    let in_slab = |step: &[Local]| -> Vec<Source> {
        words
            .iter()
            .zip(step)
            .map(|(&words, &slab_word)| Source::in_slab(words, slab_word, 32))
            .collect()
    };
    let mut run = |e: &mut Emit,
                   step: &[Local],
                   row: Local,
                   k0: Local,
                   count: usize,
                   k: Local,
                   weight_rows: Local| {
        let sources = in_slab(step);
        match &decode {
            Decode::Block(plan) => plan.emit_run(e, sources[0], row, k0, count, k),
            Decode::Planar(plan) => plan.emit_run(
                e,
                PlanarRow {
                    src: &sources,
                    o: row,
                    k_total: k,
                    out_total: weight_rows,
                },
                k0,
                count,
            ),
        }
    };
    let spec = TiledBody {
        name,
        params,
        activation: local(1),
        metadata,
        out: local(4 + (sources + leaf_count) as u32),
        epilogue: epilogue.map(|epilogue| crate::contraction::BoundEpilogue {
            epilogue,
            leaves: &leaves,
            lanes: &lanes,
        }),
        grouped: Some(GroupedRows {
            groups: local(2),
            experts_word: META_EXPERTS,
            act_row_divisor,
            step: &mut slabs,
        }),
        read,
    };
    let mut body = tiled_body(spec, launch, TiledWeight::Rows(&mut run));
    body.constant_tables = tables;
    Ok(body)
}

/// The 32-bit registers one staged run of `run` aligned values of a `format` expert row holds across a tiled round's
/// multiply (POOT-1505): the run [`indexed_register_tiled`] stages, emitted alone and counted by
/// [`crate::contraction::held_registers`] (the reads the round issues ahead of the multiply that its decode reads
/// after it). A descriptor the decode emitter cannot state is its typed [`KernelGenError`].
pub(crate) fn packed_run_held_registers(
    format: poot_quant::WeightFormat,
    run: usize,
) -> Result<u32, KernelGenError> {
    let stub = emit_stub_run(format, run, false)?;
    Ok(crate::contraction::held_registers(
        stub.statements,
        &stub.locals,
    ))
}

/// The 32-bit registers the loads of one run of `run` aligned values of a `format` expert row carry to its decode
/// (POOT-1560): what [`DecodePlan::emit_run_load`] or [`PlanarPlan::emit_run_load`] returns, which a Gemv trip keeps
/// live from its issue until its decode and a deeper pipeline multiplies by its depth. A run that reads each
/// element where it decodes it carries only the factors it shares.
pub(crate) fn packed_run_carried_registers(
    format: poot_quant::WeightFormat,
    run: usize,
) -> Result<u32, KernelGenError> {
    let stub = emit_stub_run(format, run, true)?;
    Ok(crate::contraction::register_words_of(
        &stub.carried,
        &stub.locals,
    ))
}

/// One run emitted alone ([`emit_stub_run`]): its statements, the locals they declare and the locals its loads return.
struct StubRun {
    statements: Vec<poot_kernel_ir::Statement>,
    locals: Vec<poot_kernel_ir::LocalDecl>,
    carried: Vec<Local>,
}

/// One run of `format` emitted alone over stub parameters: its statements, the locals they declare and, when
/// `loads_only`, the locals the run's loads return (otherwise the whole run is emitted and none are).
fn emit_stub_run(
    format: poot_quant::WeightFormat,
    run: usize,
    loads_only: bool,
) -> Result<StubRun, KernelGenError> {
    let descriptor = format.descriptor();
    let decode = match descriptor.storage {
        OperandStorage::Planar(_) => Decode::Planar(PlanarPlan::of(&descriptor)?),
        _ => Decode::Block(DecodePlan::of(&descriptor)?),
    };
    let sources = match &decode {
        Decode::Block(_) => 1,
        Decode::Planar(plan) => plan.source_count(),
    };
    let mut params = vec![ld(Ty::Unit, false)];
    params.extend((0..sources).map(|_| ld(slice_dtype(Ty::U32, false), false)));
    let mut al = crate::helpers::Alloc::new(params);
    let slabs: Vec<Local> = (0..sources).map(|_| al.add(Ty::Usize, false)).collect();
    let [row, k0, k, weight_rows] = [(); 4].map(|()| al.add(Ty::Usize, false));
    let mut e = Emit::new(&mut al);
    let words = |index: usize| local(1 + index as u32);
    let mut carried = Vec::new();
    match &decode {
        Decode::Block(plan) => {
            let source = Source::in_slab(words(0), slabs[0], 32);
            if loads_only {
                carried = plan.emit_run_load(&mut e, source, row, k0, run, k);
            } else {
                plan.emit_run(&mut e, source, row, k0, run, k);
            }
        }
        Decode::Planar(plan) => {
            let sources: Vec<Source> = slabs
                .iter()
                .enumerate()
                .map(|(index, &slab)| Source::in_slab(words(index), slab, 32))
                .collect();
            if loads_only {
                let at = PlanarRow {
                    src: &sources,
                    o: row,
                    k_total: k,
                    out_total: weight_rows,
                };
                carried = plan.emit_run_load(&mut e, at, k0, run);
            } else {
                plan.emit_run(
                    &mut e,
                    PlanarRow {
                        src: &sources,
                        o: row,
                        k_total: k,
                        out_total: weight_rows,
                    },
                    k0,
                    run,
                );
            }
        }
    }
    let statements = e.take();
    Ok(StubRun {
        statements,
        locals: al.locals,
        carried,
    })
}

#[cfg(test)]
mod tests {
    //! The indexed packed Gemv in the KIR interpreter (GPU-free): every packed layout (block, K-quant and
    //! planar) over a stacked, word-padded table against `PackedPayload::decode_row`.

    use std::sync::Arc;

    use poot_kernel_ir::interp::{Buffer, run};
    use poot_quant::WeightFormat;
    use poot_quant::test_support::formats::packed_formats;
    use poot_quant::{PackedPayload, PackedStack, packed_source_words};

    use super::super::fixtures::{GEMV_SCHEDULES, schedule_tag};
    use super::super::kernel::packed_contraction;
    use crate::PackedRows;
    use crate::contraction::{Schedule, TileSize};

    const EXPERTS: usize = 3;

    /// Every packed format of the shared list with the contraction length its rows use: 256, a whole number
    /// of blocks of every block format and of groups of every planar one.
    fn formats() -> Vec<(WeightFormat, usize)> {
        packed_formats()
            .into_iter()
            .map(|format| (format, 256))
            .collect()
    }

    /// The pieces of one indexed packed launch over `EXPERTS` random experts of `format` at `[out, k]`.
    struct Case {
        stack: Arc<PackedStack>,
        sources: Vec<Vec<u32>>,
    }

    impl Case {
        /// The launch metadata for `rows` activation rows on a grid `x_groups` tiles wide (`0` for a Gemv).
        fn metadata(&self, rows: usize, x_groups: usize) -> Vec<u32> {
            let weight = self.stack.weight();
            let [out, k] = weight.shape();
            [k, out, rows, x_groups, 0, EXPERTS]
                .into_iter()
                .chain(
                    weight
                        .sources()
                        .into_iter()
                        .map(|role| weight.slab_words(role)),
                )
                .map(|word| word as u32)
                .collect()
        }
    }

    fn case(format: WeightFormat, out: usize, k: usize) -> Case {
        case_of(
            (0..EXPERTS)
                .map(|e| {
                    Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
                        format,
                        [out, k],
                        31 + 7 * e as u64,
                    ))
                })
                .collect(),
        )
    }

    fn case_of(owners: Vec<Arc<PackedPayload>>) -> Case {
        let stack = Arc::new(PackedStack::try_new(owners).unwrap());
        let weight = stack.weight();
        let sources = weight
            .sources()
            .into_iter()
            .map(|role| {
                // The stacked source as the executor binder uploads it: every expert's bytes padded to the
                // slab stride, back to back.
                let slab = weight.slab_bytes(role);
                let mut bytes = Vec::with_capacity(slab * stack.experts());
                for expert in 0..stack.experts() {
                    bytes.extend_from_slice(stack.owner(expert).bytes(role));
                    bytes.resize((expert + 1) * slab, 0);
                }
                packed_source_words(&bytes)
            })
            .collect();
        Case { stack, sources }
    }

    /// The register tiling of `rows x cols` per lane on the 8x8 lane grid, `K` staged in runs of 4: a 16-row or
    /// 32-row tile over 32 columns.
    fn tiled(rows: u32) -> Schedule {
        Schedule::RegisterTiled {
            lanes: TileSize::new(8).unwrap(),
            rows: crate::LaneRows(rows),
            cols: crate::MicroCols::new(4),
            run: crate::contraction::RunLength::dividing(64),
        }
    }

    /// The block-aligned grouping of `ids` in tiles of `block` ([`poot_graph_ir::ExpertGrouping`]), built on the
    /// host bucket by bucket: what an `ExpertGroup` computes.
    fn grouping(ids: &[i32], block: usize) -> Vec<i32> {
        let layout = poot_graph_ir::ExpertGrouping {
            rows: ids.len(),
            experts: EXPERTS,
            block,
        };
        let bucket = |id: i32| {
            usize::try_from(id)
                .ok()
                .filter(|&e| e < EXPERTS)
                .unwrap_or(EXPERTS)
        };
        let (mut order, mut tiles) = (Vec::new(), Vec::new());
        for b in 0..=EXPERTS {
            let rows: Vec<i32> = (0..ids.len())
                .filter(|&r| bucket(ids[r]) == b)
                .map(|r| r as i32)
                .collect();
            for chunk in rows.chunks(block) {
                order.extend_from_slice(chunk);
                order.resize(order.len() + block - chunk.len(), ids.len() as i32);
                tiles.push(b as i32);
            }
        }
        order.resize(layout.positions(), ids.len() as i32);
        tiles.resize(layout.tiles(), EXPERTS as i32);
        order.extend(tiles);
        order
    }

    /// Every launch shape the indexed rows run: the Gemv shapes and the register-tiled schedule over the rows'
    /// grouping at two tile heights (16 and 32 rows: an expert's rows fill a tile or part of one). Every tile has
    /// edge columns at the fixtures' `N = 4..6`.
    fn schedules() -> Vec<Schedule> {
        GEMV_SCHEDULES
            .into_iter()
            .chain([tiled(2), tiled(4)])
            .collect()
    }

    /// The outputs of `body` for activation `x [m, k]` routed by `ids`; a tiled launch's grid is `fold` tiles
    /// wide when set (folded onto `GroupY`), else the unfolded tile count.
    fn launch(
        case: &Case,
        schedule: Schedule,
        (x, ids): (&[f32], &[i32]),
        name: &str,
        format: WeightFormat,
    ) -> Vec<f32> {
        launch_with(case, schedule, (x, ids), name, format, None, None)
    }

    fn launch_with(
        case: &Case,
        schedule: Schedule,
        (x, ids): (&[f32], &[i32]),
        name: &str,
        format: WeightFormat,
        fold: Option<usize>,
        epilogue: Option<(&crate::contraction::Epilogue, &[f32])>,
    ) -> Vec<f32> {
        let [out, depth] = case.stack.weight().shape();
        let m = ids.len();
        let body = packed_contraction(
            name,
            format,
            schedule,
            &[depth as u32, out as u32],
            epilogue.map(|(epilogue, _)| epilogue),
            PackedRows::Indexed,
            crate::contraction::TiledRead {
                precision: poot_graph_ir::OperandPrecision::Exact,
                activation_stored: None,
                conversions: poot_target::RoundingConversions::NONE,
            },
            65_536,
        )
        .unwrap_or_else(|error| panic!("{format:?}: {error}"));
        // The Gemv reads the ids; a tiled schedule reads their grouping in tiles of its rows, over the grouping's
        // positions.
        let (grid, x_groups, rows, experts) = match schedule {
            Schedule::Gemv { .. } => (
                [schedule.grid_threads(1, m, out) as u32, 1, 1],
                0,
                m,
                ids.to_vec(),
            ),
            Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. } => {
                let (tile_rows, tile_cols) = schedule.output_tile().unwrap();
                let lanes = crate::RegisterTiling::of(schedule)
                    .unwrap()
                    .workgroup_lanes();
                let positions = poot_graph_ir::ExpertGrouping {
                    rows: m,
                    experts: EXPERTS,
                    block: tile_rows,
                }
                .positions();
                let tiles = positions.div_ceil(tile_rows) * out.div_ceil(tile_cols);
                let x_groups = fold.unwrap_or(tiles);
                (
                    [
                        (x_groups * lanes) as u32,
                        tiles.div_ceil(x_groups) as u32,
                        1,
                    ],
                    x_groups,
                    positions,
                    grouping(ids, tile_rows),
                )
            }
        };
        let mut buffers = vec![Buffer::from_f32s(x), Buffer::from_i32s(&experts)];
        buffers.extend(case.sources.iter().map(|words| Buffer::from_u32s(words)));
        if let Some((_, leaf)) = epilogue {
            buffers.push(Buffer::from_f32s(leaf));
        }
        buffers.push(Buffer::from_u32s(&case.metadata(rows, x_groups)));
        buffers.push(Buffer::from_f32s(&vec![f32::MIN; m * out]));
        let last = buffers.len() - 1;
        let wg = body.workgroup_size[0];
        run(&body, [grid[0].div_ceil(wg), grid[1], 1], &mut buffers)
            .unwrap_or_else(|error| panic!("{format:?} {name}: interpreter: {error}"));
        buffers[last].to_f32s().unwrap()
    }

    /// SC-001 (kernel tier, GPU-free): with one-hot activation rows, every output is exactly one decoded
    /// weight, so row `m` routed to expert `ids[m]` equals `decode_row(n, k_m)` of that expert bit for bit
    /// (zero sign canonicalized), for every layout and every Gemv launch shape. Mutation: a slab stride of
    /// zero (`metadata[3 + source]` zeroed); every row reads expert 0 and the rows routed to experts 1 and 2
    /// go red.
    #[test]
    fn one_hot_rows_equal_the_selected_experts_decoded_column() {
        let (out, rows) = (5, 7);
        for (format, k) in formats() {
            let case = case(format, out, k);
            let ids: Vec<i32> = (0..rows).map(|m| ((m * 2 + 1) % EXPERTS) as i32).collect();
            let column = |m: usize| (m * 37 + 11) % k;
            let mut x = vec![0.0f32; rows * k];
            for m in 0..rows {
                x[m * k + column(m)] = 1.0;
            }
            for schedule in schedules() {
                let name = format!("indexed_{format:?}_{}", schedule_tag(schedule));
                let got = launch(&case, schedule, (&x, &ids), &name, format);
                let mut row = vec![0.0f32; k];
                for m in 0..rows {
                    let expert = ids[m] as usize;
                    for n in 0..out {
                        case.stack.decode_row(expert, n, &mut row).unwrap();
                        assert_eq!(
                            (got[m * out + n] + 0.0).to_bits(),
                            (row[column(m)] + 0.0).to_bits(),
                            "{format:?} {schedule:?} row {m} (expert {expert}) col {n}: {} vs {}",
                            got[m * out + n],
                            row[column(m)]
                        );
                    }
                }
            }
        }
    }

    /// A dense random activation makes every output a sum over all of `K`: the launch matches the sequential
    /// reference `sum_k x[m, k] * decode(expert ids[m], n, k)` within f32 tree-reduction tolerance, for every
    /// layout and Gemv shape (a dropped K block or a mis-strided slab moves the sum by far more).
    #[test]
    fn dense_rows_match_the_per_row_expert_product() {
        let (out, rows) = (6, 5);
        for (format, k) in formats() {
            let case = case(format, out, k);
            let ids: Vec<i32> = (0..rows).map(|m| ((m * 2 + 2) % EXPERTS) as i32).collect();
            let x: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.0625)
                .collect();
            let mut expected = vec![0.0f32; rows * out];
            let mut row = vec![0.0f32; k];
            for m in 0..rows {
                for n in 0..out {
                    case.stack.decode_row(ids[m] as usize, n, &mut row).unwrap();
                    expected[m * out + n] = (0..k).map(|c| x[m * k + c] * row[c]).sum();
                }
            }
            for schedule in schedules() {
                let name = format!("indexed_dense_{format:?}_{}", schedule_tag(schedule));
                let got = launch(&case, schedule, (&x, &ids), &name, format);
                for (i, (got, want)) in got.iter().zip(&expected).enumerate() {
                    // An inf weight meets a zero activation as NaN in both.
                    assert!(
                        (got.is_nan() && want.is_nan())
                            || (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{format:?} {schedule:?} output {i}: {got} vs {want}"
                    );
                }
            }
        }
    }

    /// MXFP4 scale bytes at the ends of the admitted range cycle over the blocks of every expert and a one-hot row
    /// is compared with the oracle's sum `x . decode_row(n)` bit for bit. With `0xfe` (2^127) in the table, the
    /// oracle's weights overflow to inf and every row's `0 * inf` is NaN: the kernel must propagate it, not
    /// flush or clamp it. With `0xfc` (2^125) and `0x00` (2^-127, an f32 subnormal) every weight stays finite
    /// and the sums are exact large and tiny values. A scale byte of `0xff` (NaN) is not an admitted payload
    /// (`PackedPayload::try_new` refuses it; `poot-quant`'s `an_all_zero_block_is_valid...` test pins that), so
    /// no kernel can be handed one. Mutation: clamp the E8M0 decode with `min(bits, 0xf0)`; both cases go red.
    #[test]
    fn extreme_e8m0_scales_propagate_like_the_oracle() {
        let (out, k, rows) = (4, 128, 16);
        let format = WeightFormat::Mxfp4;
        for (scales, expect_non_finite) in
            [([0x00u8, 0xfe, 0x7f], true), ([0x00, 0xfc, 0x7f], false)]
        {
            let case = case_of(
                (0..EXPERTS)
                    .map(|e| {
                        Arc::new(poot_quant::test_support::packed::e8m0_scaled_payload(
                            format,
                            [out, k],
                            31 + 7 * e as u64,
                            |block| scales[(block + e) % scales.len()],
                        ))
                    })
                    .collect(),
            );
            let ids: Vec<i32> = (0..rows).map(|m| (m % EXPERTS) as i32).collect();
            // Row `m` is hot in 32-wide scale block `m % 4`, at a column that moves with `m`.
            let mut x = vec![0.0f32; rows * k];
            for m in 0..rows {
                x[m * k + 32 * (m % 4) + (m * 5) % 32] = 1.0;
            }
            for schedule in schedules() {
                let name = format!("indexed_e8m0_extreme_{}", schedule_tag(schedule));
                let got = launch(&case, schedule, (&x, &ids), &name, format);
                let mut row = vec![0.0f32; k];
                let mut non_finite = 0;
                for m in 0..rows {
                    for n in 0..out {
                        case.stack.decode_row(ids[m] as usize, n, &mut row).unwrap();
                        let want: f32 = (0..k).map(|c| x[m * k + c] * row[c]).sum();
                        non_finite += usize::from(!want.is_finite());
                        let value = got[m * out + n];
                        assert!(
                            (value.is_nan() && want.is_nan())
                                || (value + 0.0).to_bits() == (want + 0.0).to_bits(),
                            "{scales:x?} {schedule:?} row {m} col {n}: {value} vs oracle {want}"
                        );
                    }
                }
                assert_eq!(
                    non_finite > 0,
                    expect_non_finite,
                    "{scales:x?}: fixture reach"
                );
            }
        }
    }

    /// An expert id outside `0..E` (negative, at or past `E`, or `i32::MIN`) makes its whole output row NaN and leaves
    /// every other row untouched (R-632-4), as for the dense indexed contraction; no read leaves the table.
    #[test]
    fn an_invalid_expert_id_makes_only_its_row_nan() {
        let (out, k) = (4, 64);
        let format = WeightFormat::Q8_0;
        let case = case(format, out, k);
        let ids = [1, EXPERTS as i32, -1, 7 * EXPERTS as i32, i32::MIN, 2];
        let x: Vec<f32> = (0..ids.len() * k).map(|i| 0.25 + (i % 5) as f32).collect();
        for schedule in schedules() {
            let name = format!("indexed_invalid_ids_{}", schedule_tag(schedule));
            let got = launch(&case, schedule, (&x, &ids), &name, format);
            let mut row = vec![0.0f32; k];
            for (m, &id) in ids.iter().enumerate() {
                let valid = (0..EXPERTS as i32).contains(&id);
                for n in 0..out {
                    let value = got[m * out + n];
                    if valid {
                        case.stack.decode_row(id as usize, n, &mut row).unwrap();
                        let want: f32 = (0..k).map(|c| x[m * k + c] * row[c]).sum();
                        assert!(
                            (value - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "{schedule:?} row {m}: {value} vs {want}"
                        );
                    } else {
                        assert!(
                            value.is_nan(),
                            "{schedule:?} row {m} (id {id}) col {n}: {value}"
                        );
                    }
                }
            }
        }
    }

    /// The routed gate weighting fuses into the indexed Gemv as an epilogue: `out[m, n] = (sum_k x[m, k] *
    /// decode(expert ids[m], n, k)) * gate[m]` with the gate a `[M, 1]` leaf between the table's sources and
    /// the metadata, applied once to each completed sum (an epilogue applied per lane would scale every
    /// partial sum and miss the reference for every launch shape with more than one lane per column).
    #[test]
    fn the_gate_weighting_epilogue_scales_each_rows_completed_sum() {
        use crate::contraction::{
            Epilogue, EpilogueInput as In, EpilogueLeaf, EpilogueStep as Step,
        };
        use crate::fused::FusedScalarOp as Op;
        let (out, rows, k) = (6, 5, 64);
        let format = WeightFormat::Q8_0;
        let case = case(format, out, k);
        let ids: Vec<i32> = (0..rows).map(|m| ((m * 2 + 1) % EXPERTS) as i32).collect();
        let x: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.0625)
            .collect();
        let gate: Vec<f32> = (0..rows).map(|m| 0.25 + 0.5 * m as f32).collect();
        let epilogue = Epilogue {
            dt: poot_kernel_ir::Ty::F32,
            out_shape: vec![rows, out],
            leaves: vec![EpilogueLeaf {
                shape: vec![rows, 1],
                storage: None,
            }],
            steps: vec![Step {
                op: crate::FloatOp::new(Op::Binary(poot_kernel_ir::BinOp::Mul)).expect("an f32 op"),
                inputs: vec![In::Head, In::Leaf(0)],
            }],
            output: In::Step(0),
        };
        for schedule in schedules() {
            let name = format!("indexed_epilogue_{}", schedule_tag(schedule));
            let got = launch_with(
                &case,
                schedule,
                (&x, &ids),
                &name,
                format,
                None,
                Some((&epilogue, &gate)),
            );
            let mut row = vec![0.0f32; k];
            for m in 0..rows {
                for n in 0..out {
                    case.stack.decode_row(ids[m] as usize, n, &mut row).unwrap();
                    let dot: f32 = (0..k).map(|c| x[m * k + c] * row[c]).sum();
                    let want = dot * gate[m];
                    let value = got[m * out + n];
                    assert!(
                        (value - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{schedule:?} row {m} col {n}: {value} vs {want}"
                    );
                }
            }
        }
    }

    /// Rows that select a subset of the experts with a gap (here experts 0 and 2 of three, in an order that is
    /// neither sorted nor grouped) each read their own expert's slab through the grouping: ids `{2, 0, 2, 0, 0, 2,
    /// 2, 0}` group into 16-row tiles 0 (expert 0) and 1 (expert 2), so a tile's expert is its word, not its index.
    /// Mutation: in `tiled_body` hand the grouped step the tile index instead of the tile's expert word; the rows
    /// routed to expert 2 read expert 1 and go red.
    #[test]
    fn a_tile_whose_rows_skip_an_expert_reads_each_rows_own_slab() {
        let (out, k) = (5, 64);
        for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
            let k = if format == WeightFormat::Q4_K { 256 } else { k };
            let case = case(format, out, k);
            let ids = [2, 0, 2, 0, 0, 2, 2, 0];
            let rows = ids.len();
            let x: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.03125)
                .collect();
            let schedule = tiled(2);
            let got = launch(
                &case,
                schedule,
                (&x, &ids),
                "indexed_skipped_expert",
                format,
            );
            let mut row = vec![0.0f32; k];
            for m in 0..rows {
                for n in 0..out {
                    case.stack.decode_row(ids[m] as usize, n, &mut row).unwrap();
                    let want: f32 = (0..k).map(|c| x[m * k + c] * row[c]).sum();
                    let value = got[m * out + n];
                    assert!(
                        (value - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{format:?} row {m} (expert {}) col {n}: {value} vs {want}",
                        ids[m]
                    );
                }
            }
        }
    }

    /// A tiled grid folded onto `GroupY` (here 2 tiles wide over 3 tiles) computes what the unfolded grid does,
    /// bit for bit: `g = gy * x_groups + gx` recovers the tile, and the padding workgroup of the last fold row
    /// stores nothing. Mutation: read `g` from `GroupX` alone; the tile past the first fold row is never computed
    /// (its outputs stay `f32::MIN`) and this row goes red.
    #[test]
    fn a_folded_tiled_grid_equals_the_unfolded_one() {
        let (out, rows, k) = (6, 40, 64);
        let format = WeightFormat::Q8_0;
        let case = case(format, out, k);
        let ids: Vec<i32> = (0..rows).map(|m| ((m * 2 + 1) % EXPERTS) as i32).collect();
        let x: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.0625)
            .collect();
        let schedule = tiled(2);
        let run_with = |fold| {
            launch_with(
                &case,
                schedule,
                (&x, &ids),
                "indexed_fold",
                format,
                fold,
                None,
            )
        };
        let (unfolded, folded) = (run_with(None), run_with(Some(2)));
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&folded), bits(&unfolded));
        assert!(
            unfolded.iter().all(|&v| v != f32::MIN),
            "every output is stored"
        );
    }

    /// POOT-1339 Option A (KIR interpreter, model-free): `PackedContraction { rows: Indexed }` (`Q8_0` and `Q4_K`)
    /// with narrowed `f16`/`bf16` activations and a narrow-storing epilogue matches the CPU oracle and the wide
    /// f32-activation narrowed body across `RegisterTiled` and `FragmentTiled` schedules, including invalid expert ID
    /// NaN propagation; `M == 1` Gemv refuses narrowed activations and narrow stores.
    #[test]
    fn packed_indexed_narrow_activation_and_store_match_cpu_oracle() {
        use poot_graph_ir::{FragmentDtype, OperandPrecision};
        use poot_kernel_ir::Ty;
        use poot_target::{
            DeviceCaps, FragmentConfig, FragmentLayout, LaneMap, MatrixUnits, Queried,
            SubgroupSupport,
        };

        use crate::contraction::{
            Epilogue, EpilogueInput, EpilogueStep, RegisterTiling, TiledRead, TiledShape,
        };
        use crate::fused::FusedScalarOp;
        use crate::{FloatOp, StagedWeight, TiledRows, WeightLayout};

        let mut caps = DeviceCaps::rocm_default();
        caps.matrix_units = Queried::Known(MatrixUnits::of([
            FragmentConfig::m16n16k16(
                FragmentDtype::F16,
                FragmentLayout::Declared(LaneMap::Rdna3),
                32,
                FragmentConfig::ANY_WAVES,
                Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
            ),
            FragmentConfig::m16n16k16(
                FragmentDtype::Bf16,
                FragmentLayout::Declared(LaneMap::Rdna3),
                32,
                FragmentConfig::ANY_WAVES,
                Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
            ),
        ]));
        caps.subgroup = Queried::Known(SubgroupSupport::Present {
            min_size: 32,
            max_size: 32,
        });

        let narrow_epilogue = |dtype: FragmentDtype, rows: usize, out: usize| Epilogue {
            dt: Ty::F32,
            out_shape: vec![rows, out],
            leaves: Vec::new(),
            steps: vec![EpilogueStep {
                op: FloatOp::new(FusedScalarOp::Narrow(dtype))
                    .expect("a narrowing has an f32 form"),
                inputs: vec![EpilogueInput::Head],
            }],
            output: EpilogueInput::Step(0),
        };

        // M == 1 indexed Gemv refuses narrowed activation storage.
        for dtype in [FragmentDtype::F16, FragmentDtype::Bf16] {
            let err = packed_contraction(
                "indexed_gemv_narrow_act",
                WeightFormat::Q8_0,
                GEMV_SCHEDULES[0],
                &[64, 8, 1, 0, 0, EXPERTS as u32, 32],
                None,
                PackedRows::Indexed,
                TiledRead {
                    precision: OperandPrecision::Exact,
                    activation_stored: Some(dtype),
                    conversions: poot_target::RoundingConversions::NONE,
                },
                caps.lds_bytes,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    crate::KernelGenError::Unsupported {
                        request: "packed_contraction",
                        ..
                    }
                ),
                "indexed Gemv must refuse narrow activation {dtype:?}: {err}"
            );
        }

        // Exact M == 1 indexed Gemv parity against CPU oracle.
        for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
            let (out, k) = (8, 256);
            let case = case(format, out, k);
            let ids = [1i32];
            let x: Vec<f32> = (0..k)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
                .collect();
            let got = launch(
                &case,
                GEMV_SCHEDULES[1],
                (&x, &ids),
                "indexed_m1_exact",
                format,
            );
            let mut row = vec![0.0f32; k];
            for (n, &got_n) in got.iter().enumerate().take(out) {
                case.stack.decode_row(1, n, &mut row).unwrap();
                let want: f32 = (0..k).map(|c| x[c] * row[c]).sum();
                assert!(
                    (got_n - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{format:?} M=1 col {n}: {got_n} vs {want}",
                );
            }
        }

        // M > 1 indexed RegisterTiled & FragmentTiled with narrowed f16/bf16 activation and narrow store.
        let (out, k) = (19, 256);
        let ids = [
            0,
            2,
            1,
            -1,
            0,
            1,
            2,
            0,
            1,
            2,
            EXPERTS as i32,
            0,
            2,
            1,
            0,
            2,
            1,
            2,
            0,
        ];
        let m = ids.len();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.02 + (i % 7) as f32 * 1.13e-3)
            .collect();

        for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
            let case = case(format, out, k);
            for dtype in [FragmentDtype::F16, FragmentDtype::Bf16] {
                let precision = OperandPrecision::Narrow(dtype);
                let half_ty = match dtype {
                    FragmentDtype::F16 => Ty::F16,
                    FragmentDtype::Bf16 => Ty::BF16,
                };
                let epilogue = narrow_epilogue(dtype, m, out);
                let shape = TiledShape {
                    blocks: 1,
                    m_per_block: m,
                    out_per_block: out,
                    k,
                    layout: WeightLayout::Nk,
                    rows: TiledRows::Grouped {
                        groups: EXPERTS + 1,
                        block: 16,
                    },
                    narrowed: Some(dtype),
                    weight: StagedWeight::Packed(format),
                    activation_stored: Some(dtype),
                };
                let frag = RegisterTiling::choose(shape, &caps).schedule();
                assert!(
                    matches!(frag, Schedule::FragmentTiled { .. }),
                    "{format:?} {dtype:?}: expected FragmentTiled, got {frag:?}"
                );

                // Verify FragmentTiled body IR: narrowed param/out types, valid KIR, and activation rounding eliminated.
                let wide_frag = packed_contraction(
                    "indexed_wide_frag",
                    format,
                    frag,
                    &[k as u32, out as u32],
                    None,
                    PackedRows::Indexed,
                    TiledRead {
                        precision,
                        activation_stored: None,
                        conversions: caps.rounding_conversions,
                    },
                    caps.lds_bytes,
                )
                .unwrap();
                let narrow_frag = packed_contraction(
                    "indexed_narrow_frag",
                    format,
                    frag,
                    &[k as u32, out as u32],
                    Some(&epilogue),
                    PackedRows::Indexed,
                    TiledRead {
                        precision,
                        activation_stored: Some(dtype),
                        conversions: caps.rounding_conversions,
                    },
                    caps.lds_bytes,
                )
                .unwrap();
                narrow_frag
                    .verify()
                    .expect("narrow indexed FragmentTiled verifies");
                assert_eq!(
                    narrow_frag.local_ty(crate::helpers::local(1)),
                    &crate::helpers::slice_dtype(half_ty.clone(), false),
                    "{format:?} {dtype:?}: indexed FragmentTiled activation param must be {half_ty:?}"
                );
                assert_eq!(
                    narrow_frag.local_ty(crate::helpers::local(narrow_frag.param_count)),
                    &crate::helpers::slice_dtype(half_ty.clone(), true),
                    "{format:?} {dtype:?}: indexed FragmentTiled out param must be {half_ty:?}"
                );
                let narrow_frag_no_ep = packed_contraction(
                    "indexed_narrow_frag_no_ep",
                    format,
                    frag,
                    &[k as u32, out as u32],
                    None,
                    PackedRows::Indexed,
                    TiledRead {
                        precision,
                        activation_stored: Some(dtype),
                        conversions: caps.rounding_conversions,
                    },
                    caps.lds_bytes,
                )
                .unwrap();
                let stmt_count = |b: &poot_kernel_ir::Body| -> usize {
                    b.blocks.iter().map(|bb| bb.statements.len()).sum()
                };
                assert!(
                    stmt_count(&narrow_frag_no_ep) < stmt_count(&wide_frag),
                    "{format:?} {dtype:?}: narrow indexed activation should eliminate per-element activation rounding ({} vs {})",
                    stmt_count(&narrow_frag_no_ep),
                    stmt_count(&wide_frag),
                );

                // Compute CPU oracle with narrowed operands.
                let mut oracle = vec![0.0f32; m * out];
                let mut w_row = vec![0.0f32; k];
                for (r, &id) in ids.iter().enumerate() {
                    if !(0..EXPERTS as i32).contains(&id) {
                        for n in 0..out {
                            oracle[r * out + n] = f32::NAN;
                        }
                        continue;
                    }
                    for n in 0..out {
                        case.stack.decode_row(id as usize, n, &mut w_row).unwrap();
                        let dot: f32 = (0..k)
                            .map(|c| {
                                poot_eval::round_to_fragment(dtype, x[r * k + c])
                                    * poot_eval::round_to_fragment(dtype, w_row[c])
                            })
                            .sum();
                        oracle[r * out + n] = poot_eval::round_to_fragment(dtype, dot);
                    }
                }

                // Execute RegisterTiled in the KIR interpreter against wide body and CPU oracle.
                let schedule = tiled(2);
                {
                    let (tile_rows, tile_cols) = schedule.output_tile().unwrap();
                    let positions = poot_graph_ir::ExpertGrouping {
                        rows: m,
                        experts: EXPERTS,
                        block: tile_rows,
                    }
                    .positions();
                    let tiles = positions.div_ceil(tile_rows) * out.div_ceil(tile_cols);
                    let experts = grouping(&ids, tile_rows);
                    let meta = case.metadata(positions, tiles);

                    let wide = packed_contraction(
                        "indexed_wide",
                        format,
                        schedule,
                        &[k as u32, out as u32],
                        None,
                        PackedRows::Indexed,
                        TiledRead {
                            precision,
                            activation_stored: None,
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    let narrow = packed_contraction(
                        "indexed_narrow",
                        format,
                        schedule,
                        &[k as u32, out as u32],
                        Some(&epilogue),
                        PackedRows::Indexed,
                        TiledRead {
                            precision,
                            activation_stored: Some(dtype),
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    narrow.verify().expect("narrow indexed body verifies");

                    let run_body = |body: &poot_kernel_ir::Body, act: Buffer, out_buf: Buffer| {
                        let mut bufs = vec![act, Buffer::from_i32s(&experts)];
                        bufs.extend(case.sources.iter().map(|words| Buffer::from_u32s(words)));
                        bufs.push(Buffer::from_u32s(&meta));
                        bufs.push(out_buf);
                        run(body, [tiles as u32, 1, 1], &mut bufs).unwrap();
                        bufs.pop().unwrap()
                    };

                    let wide_out = run_body(
                        &wide,
                        Buffer::from_f32s(&x),
                        Buffer::from_f32s(&vec![0.0; m * out]),
                    )
                    .to_f32s()
                    .unwrap();
                    let narrow_out = run_body(
                        &narrow,
                        Buffer::from_halves(half_ty.clone(), &x),
                        Buffer::from_halves(half_ty.clone(), &vec![0.0; m * out]),
                    )
                    .to_halves()
                    .unwrap();

                    for (idx, ((&g, &w_wide), &w_oracle)) in
                        narrow_out.iter().zip(&wide_out).zip(&oracle).enumerate()
                    {
                        let want_wide = poot_eval::round_to_fragment(dtype, w_wide);
                        if w_oracle.is_nan() {
                            assert!(
                                g.is_nan(),
                                "{format:?} {dtype:?} {schedule:?} out[{idx}]: expected NaN, got {g}"
                            );
                        } else {
                            assert_eq!(
                                g.to_bits(),
                                want_wide.to_bits(),
                                "{format:?} {dtype:?} {schedule:?} out[{idx}]: narrow {g} vs rounded(wide {w_wide})"
                            );
                            let tol = match dtype {
                                FragmentDtype::F16 => 2e-2,
                                FragmentDtype::Bf16 => 5e-2,
                            };
                            assert!(
                                (g - w_oracle).abs() <= tol * w_oracle.abs().max(1.0),
                                "{format:?} {dtype:?} {schedule:?} out[{idx}]: {g} vs oracle {w_oracle}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// POOT-1768 (kernel tier, GPU-free): indexed decode Gemvs (`PackedContraction { rows: Indexed }` and
    /// `SiblingGemvWeights::PackedIndexed`) preserve proven 64/128-bit vector weight loads across expert slabs whose
    /// `slab_words` stride is word-vector aligned (`E2m1Row32` and `Q4_K`), emit pure vector-only accesses on planar
    /// `codes` when `K` is a known multiple of `unroll`, and fall back safely to scalar 32-bit reads when an expert
    /// slab has an odd word stride (`slab_words % 2 == 1`).
    #[test]
    fn aligned_expert_slabs_emit_vector_weight_loads_and_odd_slabs_stay_scalar() {
        use poot_graph_ir::OperandPrecision;
        use poot_kernel_ir::{Local, Rvalue, Statement};
        use poot_target::{DeviceCaps, RoundingConversions};

        use crate::contraction::{
            Epilogue, EpilogueInput, EpilogueStep, SiblingGemvMode, SiblingGemvSpec,
            SiblingGemvWeights, TiledRead, sibling_contraction,
        };
        use crate::fused::FusedScalarOp;
        use crate::helpers::local;
        use crate::{FloatOp, GemvActivation, GemvRows, LoadDepth};

        let count_accesses = |body: &poot_kernel_ir::Body, target: Local| -> (usize, usize) {
            let mut vec_loads = 0usize;
            let mut all_reads = 0usize;
            for stmt in body.blocks.iter().flat_map(|bb| &bb.statements) {
                stmt.for_each_read(|l| all_reads += usize::from(l == target));
                if let Statement::Assign(_, Rvalue::VectorLoad { place, align_bytes }) = stmt
                    && place.local == target
                {
                    assert!(
                        *align_bytes >= 8,
                        "expected >= 8B alignment on {target:?}, got {align_bytes}"
                    );
                    vec_loads += 1;
                }
            }
            (vec_loads, all_reads.saturating_sub(vec_loads))
        };

        let schedule = Schedule::Gemv {
            width: 256,
            cols: 8,
            unroll: 32,
            activation: GemvActivation::Scalar,
            rows: GemvRows::ONE,
            depth: LoadDepth::ONE,
        };
        let exact_read = TiledRead {
            precision: OperandPrecision::Exact,
            activation_stored: None,
            conversions: RoundingConversions::NONE,
        };
        let (out, k, rows) = (8usize, 256usize, 4usize);

        for format in [WeightFormat::E2m1Row32, WeightFormat::Q4_K] {
            let aligned_case = case(format, out, k);
            let aligned_meta = aligned_case.metadata(rows, 0);
            assert!(
                aligned_meta[6..].iter().all(|&w| w.is_multiple_of(4)),
                "{format:?}: expected 16-byte aligned slab_words, got {:?}",
                &aligned_meta[6..]
            );
            let aligned_body = packed_contraction(
                "indexed_vec_aligned",
                format,
                schedule,
                &aligned_meta,
                None,
                PackedRows::Indexed,
                exact_read,
                65_536,
            )
            .unwrap();
            aligned_body.verify().unwrap();
            let (vec_loads, other_reads) = count_accesses(&aligned_body, local(3));
            assert!(
                vec_loads > 0,
                "{format:?}: expected VectorLoad on primary weight source local(3)"
            );
            if format == WeightFormat::E2m1Row32 {
                assert_eq!(
                    other_reads, 0,
                    "E2m1Row32 K%unroll==0 must keep local(3) codes pure VectorLoad for SPIR-V vector_binding"
                );
            }

            // Odd slab stride (`slab_words + 1`) shifts odd experts to 4-mod-16 byte offsets: must emit 0 vector loads
            // and still decode every routed expert accurately in the KIR interpreter.
            let mut odd_meta = aligned_meta.clone();
            odd_meta[6] += 1;
            let odd_body = packed_contraction(
                "indexed_odd_slab",
                format,
                schedule,
                &odd_meta,
                None,
                PackedRows::Indexed,
                exact_read,
                65_536,
            )
            .unwrap();
            odd_body.verify().unwrap();
            let (odd_vec_loads, odd_scalar_reads) = count_accesses(&odd_body, local(3));
            assert_eq!(
                odd_vec_loads, 0,
                "{format:?}: odd slab_words={} must not emit VectorLoad on local(3)",
                odd_meta[6]
            );
            assert!(odd_scalar_reads > 0);

            // Pad source 0 to `odd_meta[6]` words per expert and verify KIR interpreter execution against `decode_row`.
            let orig_slab_words = aligned_meta[6] as usize;
            let odd_slab_words = odd_meta[6] as usize;
            let mut odd_src0 = Vec::with_capacity(odd_slab_words * EXPERTS + 1);
            for e in 0..EXPERTS {
                let start = e * orig_slab_words;
                odd_src0
                    .extend_from_slice(&aligned_case.sources[0][start..start + orig_slab_words]);
                odd_src0.push(0);
            }
            odd_src0.push(0);

            let ids = [2i32, 1, 0, 1];
            let x: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.0625)
                .collect();
            let mut buffers = vec![Buffer::from_f32s(&x), Buffer::from_i32s(&ids)];
            buffers.push(Buffer::from_u32s(&odd_src0));
            for src in &aligned_case.sources[1..] {
                buffers.push(Buffer::from_u32s(src));
            }
            buffers.push(Buffer::from_u32s(&odd_meta));
            buffers.push(Buffer::from_f32s(&vec![0.0; rows * out]));
            let grid_threads = schedule.grid_threads(1, rows, out) as u32;
            let wg = odd_body.workgroup_size[0];
            run(&odd_body, [grid_threads.div_ceil(wg), 1, 1], &mut buffers).unwrap();
            let got = buffers.pop().unwrap().to_f32s().unwrap();
            let mut w_row = vec![0.0f32; k];
            for (m, &id) in ids.iter().enumerate() {
                for n in 0..out {
                    aligned_case
                        .stack
                        .decode_row(id as usize, n, &mut w_row)
                        .unwrap();
                    let want: f32 = (0..k).map(|c| x[m * k + c] * w_row[c]).sum();
                    let val = got[m * out + n];
                    assert!(
                        (val.is_nan() && want.is_nan())
                            || (val - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{format:?} odd-slab row {m} (expert {id}) col {n}: {val} vs {want}"
                    );
                }
            }
        }

        // Combined PackedIndexed SiblingGemv also threads proven slab alignment to every sibling weight reader.
        let caps = DeviceCaps::rocm_default();
        let epilogue = Epilogue {
            dt: poot_kernel_ir::Ty::F32,
            out_shape: vec![rows, out],
            leaves: Vec::new(),
            steps: vec![EpilogueStep {
                op: FloatOp::new(FusedScalarOp::Binary(poot_kernel_ir::BinOp::Mul)).unwrap(),
                inputs: vec![EpilogueInput::Head, EpilogueInput::Sibling(1)],
            }],
            output: EpilogueInput::Step(0),
        };
        let sib_schedule = Schedule::Gemv {
            width: 256,
            cols: 2,
            unroll: 16,
            activation: GemvActivation::Scalar,
            rows: GemvRows::ONE,
            depth: LoadDepth::ONE,
        };
        for (format, sib_code_locals) in [
            (WeightFormat::Q4_K, [local(2), local(3)]),
            (WeightFormat::E2m1Row32, [local(2), local(4)]),
        ] {
            let spec = SiblingGemvSpec {
                weights: SiblingGemvWeights::PackedIndexed {
                    format,
                    experts: EXPERTS,
                    m: rows,
                    broadcast_activation: false,
                },
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n: out,
                    epilogue: epilogue.clone(),
                },
                schedule: sib_schedule,
                k,
                prologue: None,
            };
            let sib_body = sibling_contraction("indexed_sibling_vec", &spec, &caps).unwrap();
            sib_body.verify().unwrap();
            for code_local in sib_code_locals {
                let (vec_loads, other_reads) = count_accesses(&sib_body, code_local);
                assert!(
                    vec_loads > 0,
                    "{format:?}: expected VectorLoad on sibling weight code param {code_local:?}"
                );
                if format == WeightFormat::E2m1Row32 {
                    assert_eq!(
                        other_reads, 0,
                        "E2m1Row32 sibling code param {code_local:?} must have zero scalar reads"
                    );
                }
            }
        }
    }
}
