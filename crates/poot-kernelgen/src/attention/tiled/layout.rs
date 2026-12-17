//! [`TiledLayout`]: shape, staging chunks, lane/wave grids and workgroup-memory layout of [`AttentionSchedule::Tiled`].

use poot_graph_ir::OperandPrecision;
use poot_kernel_ir::{AsyncCopyCache, Local, Ty, WorkgroupLocalDecl};

use super::{
    AttentionMicro, AttentionSchedule, AttentionSpec, GENERATOR, KeyLayout, LaneTile, MaskKind,
    QOperand, WaveTile, f32_array,
};
use crate::KernelGenError;
use crate::emit::Emit;
use crate::microtile::{
    FragmentTile, Geometry, LaneRows, MicroCols, MicroTile, StagePipeline, Staged,
};

/// `K^T` (element `(d, key j)` at `d * (bc + 1) + j`) for the score product, then `V` (element `(j, channel c)`
/// at `j * dv + c`) for the value product: one region, staged in turn. A fragment tile has `K` as `[key][d]` and `V`
/// as `[channel][key]`, the depth of each product adjacent. A held Q ([`QOperand::Held`]) passes through it in
/// depth chunks before the key loop.
pub(super) const KV_ARRAY: u8 = 0;
/// `P^T`: element `(key j, row r)` at `j * (rows + 1) + r`; a fragment tile has the keys of a row adjacent, at
/// `r * (bc + 8) + j`.
pub(super) const P_ARRAY: u8 = 1;
/// The rows' partial maxima, then (once the new maxima are folded and read) their partial sums, of a block: row
/// `r`'s owner `o` at `r * owners + o`. The two are never live together, so they share one array.
pub(super) const RED_ARRAY: u8 = 2;
/// The running maximum `m` and the running sum `l` of each row.
pub(super) const M_ARRAY: u8 = 3;
pub(super) const L_ARRAY: u8 = 4;
/// The running maximum each row moves to in a block and the factor its state is rescaled by.
pub(super) const NEW_M_ARRAY: u8 = 5;
pub(super) const ALPHA_ARRAY: u8 = 6;
/// The arrays every tiled body declares; a staged Q tile ([`TiledLayout::q_array`]), the scratch of an `Opaque`
/// fragment accumulator ([`TiledLayout::scratch_array`]) and the resolved candidates of a block selection
/// ([`TiledLayout::cand_array`]) follow, each only where the schedule has it.
pub(super) const FIXED_ARRAYS: u8 = 7;

/// Words a fragment tile's row is padded past its depth: 16 bytes of the 2-byte operand, so every row stays
/// aligned for a vector load and the rows spread over the banks.
pub(super) const FRAGMENT_PAD: usize = 8;

/// A tiled schedule's shape, checked once: the tile rows (padded to a fragment edge where needed), the logical
/// rows (`br * n_rep`), the key block, the staging chunk depths, and the two register tiles with the lane grids
/// they form.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TiledLayout {
    pub(super) rows: usize,
    pub(super) logical_rows: usize,
    pub(super) br: usize,
    pub(super) bc: usize,
    pub(super) lanes: usize,
    pub(super) score: Grid,
    pub(super) out: Grid,
    pub(super) q: QOperand,
    pub(super) k_chunk: usize,
    pub(super) v_chunk: usize,
    pub(super) selected: bool,
    /// Whether the staged Q array (`Self::q_array`) packs two 16-bit fragment elements per `Ty::U32` LDS word.
    pub(super) packed_q: bool,
    /// Whether `KV_ARRAY` packs two 16-bit fragment elements per `Ty::U32` LDS word.
    pub(super) packed_kv: bool,
    /// Whether the dedicated V array (`Self::v_array_dedicated`, under `StagePipeline::DoubleAsync`) packs two 16-bit elements per `Ty::U32` word.
    pub(super) packed_v: bool,
    /// Shared-memory staging pipeline (`Single` shared KV array or `DoubleAsync` disjoint K + V ring).
    pub(super) pipeline: StagePipeline,
}

/// Widest `AsyncCopyGlobalToLds` transfer `(bytes, cache)` (`16/BypassL1`, `8/CacheAll`, or `4/CacheAll`)
/// for cooperatively copying a `rows x width` slice of 2-byte elements at `lds_col_offset` from global rows of
/// stride `width` across `lanes` lanes.
pub(super) const fn async_k_copy_width(
    rows: usize,
    width: usize,
    lds_col_offset: usize,
    lanes: usize,
) -> Option<(u8, AsyncCopyCache)> {
    if lanes == 0 {
        return None;
    }
    if width.is_multiple_of(8)
        && lds_col_offset.is_multiple_of(8)
        && (rows * (width / 8)).is_multiple_of(lanes)
    {
        Some((16, AsyncCopyCache::BypassL1))
    } else if width.is_multiple_of(4)
        && lds_col_offset.is_multiple_of(4)
        && (rows * (width / 4)).is_multiple_of(lanes)
    {
        Some((8, AsyncCopyCache::CacheAll))
    } else if width.is_multiple_of(2)
        && lds_col_offset.is_multiple_of(2)
        && (rows * (width / 2)).is_multiple_of(lanes)
    {
        Some((4, AsyncCopyCache::CacheAll))
    } else {
        None
    }
}

/// Widest aligned vector-load lane count (`4`, `2`, or `1`) for cooperatively staging a `rows x width` slice
/// at `col_offset` of a `row_stride`-wide row of `elem_bytes`-byte elements across `lanes` threads.
pub(super) fn vec_lanes_for(
    rows: usize,
    width: usize,
    col_offset: usize,
    row_stride: usize,
    lanes: usize,
    elem_bytes: usize,
) -> usize {
    let max_lanes = (poot_kernel_ir::BUFFER_PARAM_ALIGN as usize / elem_bytes).min(4);
    [4usize, 2, 1]
        .into_iter()
        .find(|&l| {
            l <= max_lanes
                && width.is_multiple_of(l)
                && col_offset.is_multiple_of(l)
                && row_stride.is_multiple_of(l)
                && (rows * (width / l)).is_multiple_of(lanes)
        })
        .unwrap_or(1)
}

/// One product's register tile and its `lanes_m x lanes_n` lane grid.
#[derive(Clone, Copy, Debug)]
pub(super) struct Grid {
    pub(super) micro: MicroTile,
    pub(super) lanes_m: usize,
    pub(super) lanes_n: usize,
}

impl Grid {
    /// The grid `tile` forms over a `rows x cols` tile in a workgroup of `lanes` lanes.
    fn scalar(
        what: &str,
        tile: LaneTile,
        (rows, cols): (usize, usize),
        lanes: usize,
    ) -> Result<Self, KernelGenError> {
        for (dim, value, divisor) in [("rows", rows, tile.rows), ("columns", cols, tile.cols)] {
            if divisor == 0 {
                return Err(super::super::bad(&format!("{what} lane-tile {dim}"), 0, 1));
            }
            if !value.is_multiple_of(divisor) {
                return Err(KernelGenError::NotDivisible {
                    generator: GENERATOR,
                    dim: format!("{what} tile {dim}"),
                    value,
                    divisor,
                });
            }
        }
        let (lanes_m, lanes_n) = (rows / tile.rows, cols / tile.cols);
        if lanes_m * lanes_n != lanes {
            return Err(KernelGenError::NotDivisible {
                generator: GENERATOR,
                dim: format!(
                    "workgroup lanes over the {what} tile's {lanes_m} x {lanes_n} lane grid"
                ),
                value: lanes,
                divisor: lanes_m * lanes_n,
            });
        }
        let narrow = |value: usize| {
            u32::try_from(value).map_err(|_| KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: format!("{what} lane tile"),
                value,
                bound: u32::MAX as usize,
            })
        };
        Ok(Self {
            micro: MicroTile::Scalar {
                rows: LaneRows(narrow(tile.rows)?),
                cols: MicroCols::new(narrow(tile.cols)?),
            },
            lanes_m,
            lanes_n,
        })
    }

    /// The grid of waves `wave` forms over a `rows x cols` tile in a workgroup of `lanes` lanes.
    fn fragment(
        what: &str,
        tile: FragmentTile,
        wave: WaveTile,
        (rows, cols): (usize, usize),
        lanes: usize,
    ) -> Result<Self, KernelGenError> {
        for (dim, value) in [
            ("waves along rows", wave.waves_m),
            ("waves along columns", wave.waves_n),
            ("fragments along rows", tile.rows as usize),
            ("fragments along columns", tile.cols as usize),
        ] {
            if value == 0 {
                return Err(super::super::bad(&format!("{what} {dim}"), 0, 1));
            }
        }
        let micro = MicroTile::Fragment(tile);
        let covered = micro.output_tile(wave.waves_m, wave.waves_n);
        for (dim, value, covered) in [("rows", rows, covered.0), ("columns", cols, covered.1)] {
            if value != covered {
                return Err(KernelGenError::NotDivisible {
                    generator: GENERATOR,
                    dim: format!("{what} tile {dim} over its wave grid of whole fragments"),
                    value,
                    divisor: covered,
                });
            }
        }
        let wave_lanes = wave.waves_m * wave.waves_n * micro.owner_lanes();
        if wave_lanes != lanes {
            return Err(KernelGenError::NotDivisible {
                generator: GENERATOR,
                dim: format!("workgroup lanes over the {what} tile's wave grid"),
                value: lanes,
                divisor: wave_lanes,
            });
        }
        Ok(Self {
            micro,
            lanes_m: wave.waves_m,
            lanes_n: wave.waves_n,
        })
    }

    pub(super) fn geometry(self, e: &mut Emit, lane: Local) -> Geometry {
        self.micro.geometry(e, lane, self.lanes_m, self.lanes_n)
    }

    /// The lanes that own elements of one row of this product's tile (the partials a row publishes).
    pub(super) fn row_owners(self) -> usize {
        self.micro.row_owners(self.lanes_n)
    }

    /// The f32 words of scratch this product's `Opaque` accumulator spills to, 0 for any other.
    pub(super) fn scratch_words(self) -> usize {
        self.micro.scratch_words(self.lanes_m * self.lanes_n)
    }
}

impl TiledLayout {
    /// The layout of `spec`'s tiled schedule, or the typed reason it cannot be built.
    pub(crate) fn of(spec: &AttentionSpec) -> Result<Self, KernelGenError> {
        let AttentionSchedule::Tiled {
            br,
            bc,
            lanes,
            micro,
        } = spec.schedule
        else {
            unreachable!("only a tiled schedule has a tiled layout")
        };
        for (what, value) in [("br", br), ("bc", bc)] {
            if value == 0 {
                return Err(super::super::bad(what, value, 1));
            }
        }
        let selected = matches!(spec.mask, MaskKind::Blocks { .. });
        if selected && br != 1 {
            return Err(KernelGenError::Unsupported {
                request: "attention",
                reason: "a block-selected tiled attention serves one query position per workgroup (br == 1)",
            });
        }
        let logical_rows = br * spec.n_rep;
        let rows = match micro {
            AttentionMicro::Scalar { .. } => {
                if selected {
                    return Err(KernelGenError::Unsupported {
                        request: "attention",
                        reason: "the scalar tiled schedule walks dense key blocks, not a block selection",
                    });
                }
                logical_rows
            }
            AttentionMicro::Fragment { .. } => logical_rows.next_multiple_of(micro_edge()),
        };
        let (k_chunk, v_chunk) = match micro {
            AttentionMicro::Scalar { .. } => (spec.dk, bc),
            AttentionMicro::Fragment {
                k_chunk, v_chunk, ..
            } => {
                for (what, value, bound) in
                    [("k_chunk", k_chunk, spec.dk), ("v_chunk", v_chunk, bc)]
                {
                    if value == 0 {
                        return Err(super::super::bad(what, 0, 1));
                    }
                    if value > bound {
                        return Err(KernelGenError::ExceedsBound {
                            generator: GENERATOR,
                            what: what.to_string(),
                            value,
                            bound,
                        });
                    }
                }
                if !spec.dk.is_multiple_of(k_chunk) {
                    return Err(KernelGenError::NotDivisible {
                        generator: GENERATOR,
                        dim: "head width over k_chunk".to_string(),
                        value: spec.dk,
                        divisor: k_chunk,
                    });
                }
                if !bc.is_multiple_of(v_chunk) {
                    return Err(KernelGenError::NotDivisible {
                        generator: GENERATOR,
                        dim: "key block over v_chunk".to_string(),
                        value: bc,
                        divisor: v_chunk,
                    });
                }
                (k_chunk, v_chunk)
            }
        };
        // Every lane stages the same share of each tile ([`super::stage_strided_tile`]).
        let shared_dim = match spec.key {
            KeyLayout::Split { shared_dim } => shared_dim,
            KeyLayout::Single | KeyLayout::Paged { .. } => 0,
        };
        if k_chunk < spec.dk && !(spec.dk - shared_dim).is_multiple_of(k_chunk) {
            return Err(KernelGenError::NotDivisible {
                generator: GENERATOR,
                dim: "dk - shared_dim over k_chunk".to_string(),
                value: spec.dk - shared_dim,
                divisor: k_chunk,
            });
        }
        let mut staged_totals = vec![
            ("staged query", rows * spec.dk),
            ("staged value", v_chunk * spec.dv),
        ];
        if k_chunk == spec.dk {
            staged_totals.push(("staged key", bc * (spec.dk - shared_dim)));
            staged_totals.push(("staged shared key", bc * shared_dim));
        } else {
            staged_totals.push(("staged key chunk", bc * k_chunk));
        }
        for (what, total) in staged_totals {
            if lanes == 0 || !total.is_multiple_of(lanes) {
                return Err(KernelGenError::NotDivisible {
                    generator: GENERATOR,
                    dim: format!("{what} elements"),
                    value: total,
                    divisor: lanes,
                });
            }
        }
        let (score, out, q, pipeline) = match micro {
            AttentionMicro::Scalar { score, out } => (
                Grid::scalar("score", score, (rows, bc), lanes)?,
                Grid::scalar("output", out, (rows, spec.dv), lanes)?,
                QOperand::Staged,
                StagePipeline::Single,
            ),
            AttentionMicro::Fragment {
                dtype,
                layout,
                score,
                out,
                q,
                pipeline,
                ..
            } => {
                // The operands are staged already narrowed, so the dtype the fragments multiply in is the
                // precision's.
                if spec.precision != OperandPrecision::Narrow(dtype) {
                    return Err(KernelGenError::Unsupported {
                        request: "attention_tiled",
                        reason: "a fragment attention narrows its operands to the fragment dtype",
                    });
                }
                if matches!(pipeline, StagePipeline::DoubleAsync) {
                    if spec.kv.fragment() != Some(dtype) {
                        return Err(KernelGenError::Unsupported {
                            request: "attention_tiled",
                            reason: "async tiled attention requires KV storage matching fragment dtype",
                        });
                    }
                    if k_chunk != spec.dk || v_chunk != bc {
                        return Err(KernelGenError::Unsupported {
                            request: "attention_tiled",
                            reason: "async tiled attention requires unchunked K and V staging",
                        });
                    }
                    let head_dim = spec.dk - shared_dim;
                    if !spec.dk.is_multiple_of(16)
                        || (shared_dim > 0 && !(shared_dim * 2).is_multiple_of(4))
                        || async_k_copy_width(bc, head_dim, 0, lanes).is_none()
                        || (shared_dim > 0
                            && async_k_copy_width(bc, shared_dim, head_dim, lanes).is_none())
                    {
                        return Err(KernelGenError::Unsupported {
                            request: "attention_tiled",
                            reason: "async tiled attention requires 16B-aligned dk and even async K copy geometry",
                        });
                    }
                }
                let tile = |wave: WaveTile| FragmentTile {
                    dtype,
                    layout,
                    rows: wave.rows,
                    cols: wave.cols,
                };
                (
                    Grid::fragment("score", tile(score), score, (rows, bc), lanes)?,
                    Grid::fragment("output", tile(out), out, (rows, spec.dv), lanes)?,
                    q,
                    pipeline,
                )
            }
        };
        // The score product's depth (and each staged key chunk) and the value product's key block (and each
        // staged value chunk) are whole steps of each micro-tile.
        for (what, depth, micro) in [
            ("head width", spec.dk, score.micro),
            ("key chunk", k_chunk, score.micro),
            ("key block", bc, out.micro),
            ("value chunk", v_chunk, out.micro),
        ] {
            if !depth.is_multiple_of(micro.kappa()) {
                return Err(KernelGenError::NotDivisible {
                    generator: GENERATOR,
                    dim: format!("{what} over the micro-tile's depth step"),
                    value: depth,
                    divisor: micro.kappa(),
                });
            }
        }
        let mut layout = Self {
            rows,
            logical_rows,
            br,
            bc,
            lanes,
            score,
            out,
            q,
            k_chunk,
            v_chunk,
            selected,
            packed_q: false,
            packed_kv: false,
            packed_v: false,
            pipeline,
        };
        let q_chunk = layout.q_chunk(spec.dk, spec.dv);
        if q == QOperand::Held && q_chunk.is_none() {
            return Err(KernelGenError::NotDivisible {
                generator: GENERATOR,
                dim: "a held query's depth chunks through the key/value array".into(),
                value: spec.dk,
                divisor: micro_edge(),
            });
        }
        if matches!(score.micro, MicroTile::Fragment(_)) {
            let kv_bytes = spec.kv.bytes();
            let head_dim = spec.dk - shared_dim;
            layout.packed_q =
                q == QOperand::Staged && vec_lanes_for(rows, spec.dk, 0, spec.dk, lanes, 4) >= 2;
            let held_ok = match q_chunk {
                None => true,
                Some(chunk) => vec_lanes_for(rows, chunk, 0, spec.dk, lanes, 4) >= 2,
            };
            let v_ok = lanes.is_multiple_of(spec.dv)
                && v_chunk.is_multiple_of(lanes / spec.dv)
                && (v_chunk / (lanes / spec.dv)).is_multiple_of(2);
            if matches!(pipeline, StagePipeline::DoubleAsync) {
                if !held_ok {
                    return Err(KernelGenError::Unsupported {
                        request: "attention_tiled",
                        reason: "async tiled attention with held Q requires packed u32 Q staging through K_ARRAY",
                    });
                }
                layout.packed_kv = true;
                layout.packed_v = v_ok;
            } else {
                let k_ok = if k_chunk == spec.dk {
                    vec_lanes_for(bc, head_dim, 0, head_dim, lanes, kv_bytes) >= 2
                        && (shared_dim == 0
                            || (head_dim.is_multiple_of(2)
                                && vec_lanes_for(bc, shared_dim, 0, shared_dim, lanes, kv_bytes)
                                    >= 2))
                } else {
                    vec_lanes_for(bc, k_chunk, 0, head_dim, lanes, kv_bytes) >= 2
                        && (shared_dim == 0
                            || vec_lanes_for(bc, k_chunk, 0, shared_dim, lanes, kv_bytes) >= 2)
                };
                layout.packed_kv = held_ok && k_ok && v_ok;
                layout.packed_v = layout.packed_kv;
            }
        }
        Ok(layout)
    }

    pub(super) const fn is_double_async(&self) -> bool {
        matches!(self.pipeline, StagePipeline::DoubleAsync)
    }

    /// The depth a held Q is staged in per pass through the key/value array before the key loop: the widest
    /// multiple of the fragment depth dividing `dk` whose `rows x (chunk + FRAGMENT_PAD)` elements fit the array and
    /// split evenly over the lanes. `None` for a staged Q, or where not even one fragment depth fits.
    fn q_chunk(&self, dk: usize, dv: usize) -> Option<usize> {
        if self.q != QOperand::Held {
            return None;
        }
        let edge = micro_edge();
        let capacity = self.kv_len(dk, dv);
        (1..=dk / edge)
            .rev()
            .map(|steps| steps * edge)
            .find(|&chunk| {
                dk.is_multiple_of(chunk)
                    && self.rows * (chunk + FRAGMENT_PAD) <= capacity
                    && (self.rows * chunk).is_multiple_of(self.lanes)
            })
    }

    /// The elements of the key/value array (`K_ARRAY` alone under `DoubleAsync`, or `max(K, V)` under `Single`).
    fn kv_len(&self, dk: usize, dv: usize) -> usize {
        let Self {
            bc,
            score,
            k_chunk,
            v_chunk,
            ..
        } = *self;
        match score.micro {
            MicroTile::Scalar { .. } => (dk * (bc + 1)).max(bc * dv),
            MicroTile::Fragment(_) if self.is_double_async() => bc * (k_chunk + FRAGMENT_PAD),
            MicroTile::Fragment(_) => {
                (bc * (k_chunk + FRAGMENT_PAD)).max(dv * (v_chunk + FRAGMENT_PAD))
            }
        }
    }

    /// The elements of the dedicated V array (`Self::v_array_dedicated`) under `StagePipeline::DoubleAsync` (`0` under `Single`).
    fn v_len(&self, dv: usize) -> usize {
        if self.is_double_async() {
            dv * (self.v_chunk + FRAGMENT_PAD)
        } else {
            0
        }
    }

    /// The array of a staged Q tile, `None` for a held one.
    fn q_array(&self) -> Option<u8> {
        (self.q == QOperand::Staged).then_some(FIXED_ARRAYS)
    }

    /// The array an `Opaque` fragment accumulator spills to, after a staged Q's; `None` for any other micro-tile.
    pub(super) fn scratch_array(&self) -> Option<u8> {
        (self.score.scratch_words().max(self.out.scratch_words()) > 0)
            .then(|| FIXED_ARRAYS + u8::from(self.q_array().is_some()))
    }

    /// The `I32 [bc]` array holding the resolved key index (or `-1` when masked) of each candidate in the
    /// current block of a block-selected attention (`None` for dense/causal masks).
    pub(super) fn cand_array(&self) -> Option<u8> {
        self.selected.then(|| {
            FIXED_ARRAYS
                + u8::from(self.q_array().is_some())
                + u8::from(self.scratch_array().is_some())
        })
    }

    /// Dedicated V array under `StagePipeline::DoubleAsync`, disjoint from `KV_ARRAY`.
    pub(super) fn v_array_dedicated(&self) -> Option<u8> {
        self.is_double_async().then(|| {
            FIXED_ARRAYS
                + u8::from(self.q_array().is_some())
                + u8::from(self.scratch_array().is_some())
                + u8::from(self.cand_array().is_some())
        })
    }

    /// Dedicated row-sum reduction array under `StagePipeline::DoubleAsync`, disjoint from `RED_ARRAY` (maxima)
    /// so row maxima can be read and row sums published between Barrier 2 and Barrier 3 without a WAR barrier.
    pub(super) fn red_sum_array(&self) -> Option<u8> {
        self.v_array_dedicated().map(|v| v + 1)
    }

    /// The staged operand tiles of the two products and the elements of each one's array.
    pub(super) fn tiles(&self, dk: usize, dv: usize) -> StagedTiles {
        let Self {
            rows, bc, score, ..
        } = *self;
        let x_major = Staged::x_major;
        let kv_len = self.kv_len(dk, dv);
        let v_len = self.v_len(dv);
        match score.micro {
            MicroTile::Scalar { .. } => StagedTiles {
                q: QTile::Staged(Staged::k_major(FIXED_ARRAYS, rows + 1)),
                k: Staged::k_major(KV_ARRAY, bc + 1),
                p: Staged::k_major(P_ARRAY, rows + 1),
                v: Staged::k_major(KV_ARRAY, dv),
                q_len: dk * (rows + 1),
                kv_len,
                v_len: 0,
                p_len: bc * (rows + 1),
            },
            MicroTile::Fragment(_) => {
                let staged_tile = |array: u8, stride: usize, packed: bool| {
                    if packed {
                        Staged::x_major_packed_u32(array, 0, stride)
                    } else {
                        x_major(array, stride)
                    }
                };
                let v_array = self.v_array_dedicated().unwrap_or(KV_ARRAY);
                StagedTiles {
                    q: match self.q_chunk(dk, dv) {
                        None => QTile::Staged(staged_tile(
                            FIXED_ARRAYS,
                            dk + FRAGMENT_PAD,
                            self.packed_q,
                        )),
                        Some(chunk) => QTile::Held {
                            through: staged_tile(KV_ARRAY, chunk + FRAGMENT_PAD, self.packed_kv),
                            chunk,
                        },
                    },
                    k: staged_tile(KV_ARRAY, self.k_chunk + FRAGMENT_PAD, self.packed_kv),
                    p: x_major(P_ARRAY, bc + FRAGMENT_PAD),
                    v: staged_tile(v_array, self.v_chunk + FRAGMENT_PAD, self.packed_v),
                    q_len: rows * (dk + FRAGMENT_PAD),
                    kv_len,
                    v_len,
                    p_len: rows * (bc + FRAGMENT_PAD),
                }
            }
        }
    }

    /// The workgroup-memory arrays the body declares, in array order.
    pub(super) fn locals(&self, dk: usize, dv: usize) -> Vec<WorkgroupLocalDecl> {
        let Self {
            rows, score, out, ..
        } = *self;
        let tiles = self.tiles(dk, dv);
        let staged = |len: usize, packed: bool| {
            if packed {
                debug_assert_eq!(len % 2, 0, "packed fragment LDS length is even");
                WorkgroupLocalDecl {
                    elem_ty: Ty::U32,
                    len: (len / 2) as u32,
                }
            } else {
                WorkgroupLocalDecl {
                    elem_ty: score.micro.staged_ty(),
                    len: len as u32,
                }
            }
        };
        let mut locals = vec![
            staged(tiles.kv_len, self.packed_kv),
            staged(tiles.p_len, false),
            f32_array(rows * score.row_owners()),
            f32_array(rows),
            f32_array(rows),
            f32_array(rows),
            f32_array(rows),
        ];
        if self.q_array().is_some() {
            locals.push(staged(tiles.q_len, self.packed_q));
        }
        if self.scratch_array().is_some() {
            locals.push(f32_array(score.scratch_words().max(out.scratch_words())));
        }
        if self.cand_array().is_some() {
            locals.push(WorkgroupLocalDecl {
                elem_ty: Ty::I32,
                len: self.bc as u32,
            });
        }
        if self.v_array_dedicated().is_some() {
            locals.push(staged(tiles.v_len, self.packed_v));
        }
        if self.red_sum_array().is_some() {
            locals.push(f32_array(rows * score.row_owners()));
        }
        locals
    }
}

/// The workgroup-memory bytes the tiled schedule of `spec` declares, or the typed reason the schedule cannot be
/// built.
pub(crate) fn lds_bytes(spec: &AttentionSpec) -> Result<usize, KernelGenError> {
    let layout = TiledLayout::of(spec)?;
    Ok(layout
        .locals(spec.dk, spec.dv)
        .iter()
        .map(|local| {
            local.len as usize
                * match local.elem_ty {
                    Ty::F32 | Ty::I32 | Ty::U32 => 4,
                    Ty::F16 | Ty::BF16 => 2,
                    _ => {
                        unreachable!("the body declares only f32, i32, u32 and 16-bit float arrays")
                    }
                }
        })
        .sum())
}

/// The staged operand tiles of the two products ([`TiledLayout::tiles`]) and the elements of each array.
pub(super) struct StagedTiles {
    pub(super) q: QTile,
    pub(super) k: Staged,
    pub(super) p: Staged,
    pub(super) v: Staged,
    pub(super) q_len: usize,
    pub(super) kv_len: usize,
    pub(super) v_len: usize,
    pub(super) p_len: usize,
}

/// Where the score product reads Q from.
#[derive(Clone, Copy)]
pub(super) enum QTile {
    /// Its own array, for the whole key loop.
    Staged(Staged),
    /// Held fragments, staged `chunk` channels at a time through `through` (the key/value array, K's layout)
    /// before the key loop.
    Held { through: Staged, chunk: usize },
}

/// The depth one fragment step consumes (every fragment config lowers 16x16x16).
const fn micro_edge() -> usize {
    poot_target::FragmentShape::M16N16K16.k as usize
}
