//! The AIE core's matrix-unit tile program of `C[M, N] = A[M, K] @ B[K, N]` (POOT-1665): the contraction over
//! the unit's bf16 fragments ([`FRAGMENT`], `C[4, 8] += A[4, 8] @ B[8, 8]`), with f32 accumulators.
//!
//! One program runs one run of `K` of one tile. For each `4 x 8` output block it starts an accumulator (zero in
//! the first run, loaded from the output tile in a carried one), multiplies in the `K` blocks in `k` order and
//! stores it back. Each output element is therefore accumulated in `k` order across every block and every run,
//! as the narrowed contraction is defined ([`poot_graph_ir::OperandPrecision::Narrow`]).
//!
//! The operands arrive in the blocks the unit multiplies, so a block is one contiguous tile
//! ([`FragmentBlocks`]): the DMA that fills the core's buffers delivers them so. An operand bound as F32 is
//! rounded to bf16 by the core, to nearest even (every core sets that mode on entry, POOT-1663), into a private
//! tile the fragment loads from.

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, FragmentRole, FragmentTy, Local, Operand, Place,
    ProjectionElem, Rvalue, Statement, Terminator, Ty, WmmaDtype, WmmaMat, WmmaShape,
};
use poot_target::ElementKind;

use crate::helpers::{Alloc, copy, elem, guard, ld, local, slice_dtype, slice_f32};
use crate::request::AieFragmentStep;

/// The matrix fragment the AIE2p core multiplies: `C[4, 8] += A[4, 8] @ B[8, 8]`.
pub const FRAGMENT: WmmaShape = WmmaShape::M4N8K8;

/// How one operand of a fragment contraction is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FragmentOperand {
    /// BF16 as stored: the unit's own operand.
    Bf16,
    /// F32, rounded to bf16 by the core before the unit multiplies it.
    F32,
}

impl FragmentOperand {
    /// The element type the operand's buffer holds.
    pub const fn ty(self) -> Ty {
        match self {
            Self::Bf16 => Ty::BF16,
            Self::F32 => Ty::F32,
        }
    }

    /// The element kind the operand's buffer holds.
    pub const fn element(self) -> ElementKind {
        match self {
            Self::Bf16 => ElementKind::Bf16,
            Self::F32 => ElementKind::F32,
        }
    }
}

/// The fragments of one run over a tile of `rows` rows and `n` columns, and the order its operands are read in:
/// `A`'s run arrives one block of 8 of `k` after the other, each the `rows` rows of that block's columns, so
/// every full `4 x 8` `A` fragment is 32 consecutive elements and an optional tail block of `rows % 4` rows is
/// `(rows % 4) * 8` consecutive elements (zero-padded in staging). Untransposed `B`'s run arrives one block of 8
/// of `n` after the other, each the run's rows of those columns; transposed `B` (`[n, run_k]`) arrives row-major
/// and each `8 x 8` block is transposed on load with row stride `run_k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentBlocks {
    /// Total rows of the run (`rows >= 1`).
    pub rows: usize,
    /// `n / 8`.
    pub column_blocks: usize,
    /// `run_k / 8`.
    pub k_blocks: usize,
}

impl FragmentBlocks {
    /// The blocks of a `[m, run_k] x [run_k, n]` run; `None` unless `m > 0` and both `run_k` and `n` are
    /// positive multiples of 8 (`FRAGMENT.k` and `FRAGMENT.n`).
    pub fn new(m: usize, run_k: usize, n: usize) -> Option<Self> {
        let blocks = |extent: usize, block: u16| {
            let block = usize::from(block);
            (extent > 0 && extent.is_multiple_of(block)).then(|| extent / block)
        };
        if m == 0 {
            return None;
        }
        Some(Self {
            rows: m,
            column_blocks: blocks(n, FRAGMENT.n)?,
            k_blocks: blocks(run_k, FRAGMENT.k)?,
        })
    }

    /// Number of full 4-row blocks (`rows / 4`).
    pub const fn full_row_blocks(&self) -> usize {
        self.rows / FRAGMENT.m as usize
    }

    /// Residual rows in the final partial row block (`rows % 4`, in `0..4`).
    pub(crate) const fn tail_rows(&self) -> usize {
        self.rows % FRAGMENT.m as usize
    }

    /// Contracted extent of one run (`k_blocks * 8`).
    pub const fn run_k(&self) -> usize {
        self.k_blocks * FRAGMENT.k as usize
    }

    /// The elements of one `A` fragment and of one `B` fragment.
    pub(crate) const fn fragment_elements() -> (usize, usize) {
        let (m, n, k) = (
            FRAGMENT.m as usize,
            FRAGMENT.n as usize,
            FRAGMENT.k as usize,
        );
        (m * k, k * n)
    }

    /// The element of `A`'s run its fragment `(row_block, k_block)` starts at.
    pub const fn a_fragment(&self, row_block: usize, k_block: usize) -> usize {
        (k_block * self.rows + row_block * FRAGMENT.m as usize) * FRAGMENT.k as usize
    }

    /// The element of `B`'s run its fragment `(k_block, column_block)` starts at.
    pub const fn b_fragment(&self, k_block: usize, column_block: usize) -> usize {
        (column_block * self.k_blocks + k_block) * Self::fragment_elements().1
    }

    /// The element of a transposed row-major `[run_n, run_k]` `B` run its fragment `(k_block, column_block)`
    /// starts at: row `column_block * 8`, column `k_block * 8`.
    pub(crate) const fn b_fragment_transposed(&self, k_block: usize, column_block: usize) -> usize {
        column_block * (FRAGMENT.n as usize * self.run_k()) + k_block * FRAGMENT.k as usize
    }
}

/// One run's program over a tile of `layout`: parameters `(A run, B run, C tile [m, n])` (plus a 4th
/// tile-local `F32` scratch parameter `[m, n]` when `step.has_scratch()`). `step` chooses whether the
/// accumulator starts at zero or loads from `C`/`scratch`, and whether the finished accumulator stores as `F32`
/// to `C`/`scratch` or narrows once to `BF16` into `C`. When `b_transposed` is true, `B` arrives row-major
/// `[run_n, run_k]` from a checkpoint `[N, K]` weight and each `8 x 8` block is transposed into `B`'s staging
/// tile before the matrix-unit load.
pub(crate) fn tile_program(
    name: &str,
    a: FragmentOperand,
    b: FragmentOperand,
    b_transposed: bool,
    layout: FragmentBlocks,
    tile_n: usize,
    step: AieFragmentStep,
) -> Body {
    let mut program = Program::new(a, b, b_transposed, layout, tile_n, step);
    let blocks = program.blocks();
    let param_count = if step.has_scratch() { 4 } else { 3 };
    let mut body = Body::new(name, param_count, program.al.locals, blocks);
    body.workgroup_size = [1, 1, 1];
    body
}

/// A private tile an F32, transposed, or tail-row operand is staged into.
#[derive(Clone, Copy)]
struct Staging {
    array: Local,
    /// The element the staging loop is at.
    element: Local,
    /// The element read and its staged bf16 value.
    value: Local,
    rounded: Local,
    /// Whether the staged element is F32 (needs `Cast` to BF16) or already BF16.
    cast_to_bf16: bool,
    /// Row stride in the source buffer when transposing an `8 x 8` block (`Some(run_k)` for transposed `B`).
    transpose_stride: Option<usize>,
}

/// Private `[f32; 32]` staging tile and loop locals for partial tail row blocks (`1..=3` rows) and/or
/// single-rounding `F32 -> BF16` output stores.
#[derive(Clone, Copy)]
struct OutStaging {
    array: Local,
    bf16_zero: Local,
    row_i: Local,
    col_i: Local,
    src_idx: Local,
    dst_idx: Local,
    val: Local,
    bf16_val: Local,
}

/// Direction and dtype conversion of a `rows x 8` tile transfer between `OutStaging` and `acc_buf`/`out`.
#[derive(Clone, Copy)]
enum TileTransfer {
    /// Load `F32` elements from `acc_buf` into `OutStaging`.
    LoadF32ToStaging,
    /// Store `F32` elements from `OutStaging` into `acc_buf`.
    StoreStagingToF32,
    /// Narrow `F32` elements from `OutStaging` once to `BF16` (RNE) and store into `out`.
    StoreStagingToBf16,
}

/// How one operand's fragment is filled.
#[derive(Clone, Copy)]
struct OperandLoad {
    param: Local,
    /// The fragment local filled.
    fragment: Local,
    role: WmmaMat,
    /// The elements of one fragment.
    elements: usize,
    /// The private tile of an F32, transposed, or tail-padded operand; `None` when always loaded directly.
    staging: Option<Staging>,
}

struct Program {
    al: Alloc,
    layout: FragmentBlocks,
    tile_n: usize,
    step_role: AieFragmentStep,
    b_transposed: bool,
    /// Host-visible output buffer parameter (`param 3`: `&mut [f32]` or `&mut [bf16]`).
    out: Local,
    /// `F32` buffer carrying the running accumulator (`out` for F32 output, `scratch` param 4 for K-streamed BF16).
    acc_buf: Local,
    a: OperandLoad,
    b: OperandLoad,
    out_staging: Option<OutStaging>,
    /// Temporaries `(f32_val, bf16_val)` for `LastScratchBf16`'s final flat `scratch -> out` cast loop.
    cast_val: Option<(Local, Local)>,
    accumulator: Local,
    row: Local,
    column: Local,
    step: Local,
    condition: Local,
    /// The output element the accumulator of `(row, column)` starts at.
    out_at: Local,
    /// Whether the current row block is the partial tail row block (`row == full_row_blocks`).
    is_tail: Local,
    /// The operand element the fragment being loaded starts at.
    first: Local,
    /// A scratch index and its product.
    scaled: Local,
    index: Local,
    /// The zero index a private tile's first element is named with.
    zero: Local,
}

/// The block indices of the program's control-flow graph.
mod block {
    pub(super) const ENTRY: u32 = 0;
    pub(super) const ROWS: u32 = 1;
    pub(super) const ROW_BODY: u32 = 2;
    pub(super) const COLUMNS: u32 = 3;
    pub(super) const COLUMN_BODY: u32 = 4;
    pub(super) const STEPS: u32 = 5;
    pub(super) const STEP_BODY: u32 = 6;
    pub(super) const COLUMN_DONE: u32 = 7;
    pub(super) const ROW_DONE: u32 = 8;
    pub(super) const EXIT: u32 = 9;
}

fn usize_const(value: usize) -> Operand {
    Operand::Const(Constant::Usize(value as u64))
}

fn assign(dst: Local, value: Rvalue) -> Statement {
    Statement::Assign(Place::local(dst), value)
}

fn set(dst: Local, value: usize) -> Statement {
    assign(dst, Rvalue::Use(usize_const(value)))
}

fn binary(dst: Local, op: BinOp, a: Local, b: Operand) -> Statement {
    assign(dst, Rvalue::BinaryOp(op, copy(Place::local(a)), b))
}

fn goto(target: u32) -> Terminator {
    Terminator::Goto {
        target: BlockId { index: target },
    }
}

fn block(statements: Vec<Statement>, terminator: Terminator) -> BasicBlock {
    BasicBlock {
        statements,
        terminator,
    }
}

fn private(array: Local, index: Local) -> Place {
    Place {
        local: array,
        projection: vec![ProjectionElem::Index(index)],
    }
}

/// A control-flow graph under construction: block indices are reserved before their blocks are written.
struct Cfg(Vec<Option<BasicBlock>>);

impl Cfg {
    /// `count` reserved blocks, indices `0 .. count`.
    fn with_reserved(count: u32) -> Self {
        Self((0..count).map(|_| None).collect())
    }

    fn reserve(&mut self) -> u32 {
        self.0.push(None);
        self.0.len() as u32 - 1
    }

    fn fill(&mut self, at: u32, statements: Vec<Statement>, terminator: Terminator) {
        let slot = &mut self.0[at as usize];
        debug_assert!(slot.is_none(), "block {at} is written once");
        *slot = Some(block(statements, terminator));
    }

    fn finish(self) -> Vec<BasicBlock> {
        self.0
            .into_iter()
            .map(|slot| slot.expect("every reserved block is written"))
            .collect()
    }
}

/// A block being written: its index and the statements it holds so far.
struct Open {
    at: u32,
    statements: Vec<Statement>,
}

impl Program {
    fn new(
        a: FragmentOperand,
        b: FragmentOperand,
        b_transposed: bool,
        layout: FragmentBlocks,
        tile_n: usize,
        step_role: AieFragmentStep,
    ) -> Self {
        let mut params = vec![
            ld(Ty::Unit, false),
            ld(slice_dtype(a.ty(), false), false),
            ld(slice_dtype(b.ty(), false), false),
            ld(slice_dtype(step_role.out_ty(), true), true),
        ];
        if step_role.has_scratch() {
            params.push(ld(slice_f32(true), true));
        }
        let mut al = Alloc::new(params);
        let dtype = WmmaDtype::Bf16;
        let (a_elements, b_elements) = FragmentBlocks::fragment_elements();
        let has_tail = layout.tail_rows() > 0;
        // `LastScratchBf16` writes its final `F32` sums into `scratch` and runs one flat `F32 -> BF16` cast
        // pass at the end, so it only needs `OutStaging` when `has_tail` (unlike `SingleBf16`, which has no
        // scratch buffer and narrows each 4x8 tile directly out of `OutStaging`).
        let direct_bf16_store = step_role == AieFragmentStep::SingleBf16;
        let final_scratch_cast = step_role == AieFragmentStep::LastScratchBf16;
        let operand = |al: &mut Alloc,
                       param: u32,
                       source: FragmentOperand,
                       role: WmmaMat,
                       elements: usize,
                       need_staging: bool,
                       transpose_stride: Option<usize>| {
            let fragment = al.add(
                Ty::Fragment(FragmentTy::matrix(role, dtype, FRAGMENT)),
                true,
            );
            let cast_to_bf16 = source == FragmentOperand::F32;
            let staging =
                (cast_to_bf16 || need_staging || transpose_stride.is_some()).then(|| Staging {
                    array: al.add(
                        Ty::Array {
                            elem: Box::new(Ty::BF16),
                            len: elements as u32,
                        },
                        true,
                    ),
                    element: al.add(Ty::Usize, true),
                    value: al.add(source.ty(), true),
                    rounded: al.add(Ty::BF16, true),
                    cast_to_bf16,
                    transpose_stride,
                });
            OperandLoad {
                param: local(param),
                fragment,
                role,
                elements,
                staging,
            }
        };
        let a = operand(&mut al, 1, a, WmmaMat::A, a_elements, has_tail, None);
        let b = operand(
            &mut al,
            2,
            b,
            WmmaMat::B,
            b_elements,
            false,
            b_transposed.then(|| layout.run_k()),
        );
        let out_staging = (has_tail || direct_bf16_store).then(|| OutStaging {
            array: al.add(
                Ty::Array {
                    elem: Box::new(Ty::F32),
                    len: (FRAGMENT.m as u32) * (FRAGMENT.n as u32),
                },
                true,
            ),
            bf16_zero: al.add(Ty::BF16, true),
            row_i: al.add(Ty::Usize, true),
            col_i: al.add(Ty::Usize, true),
            src_idx: al.add(Ty::Usize, true),
            dst_idx: al.add(Ty::Usize, true),
            val: al.add(Ty::F32, true),
            bf16_val: al.add(Ty::BF16, true),
        });
        let cast_val = final_scratch_cast.then(|| (al.add(Ty::F32, true), al.add(Ty::BF16, true)));
        let accumulator = al.add(Ty::Fragment(FragmentTy::accumulator(dtype, FRAGMENT)), true);
        let row = al.add(Ty::Usize, true);
        let column = al.add(Ty::Usize, true);
        let step = al.add(Ty::Usize, true);
        let condition = al.add(Ty::Bool, true);
        let out_at = al.add(Ty::Usize, true);
        let is_tail = al.add(Ty::Bool, true);
        let first = al.add(Ty::Usize, true);
        let scaled = al.add(Ty::Usize, true);
        let index = al.add(Ty::Usize, true);
        let zero = al.add(Ty::Usize, true);
        let acc_buf = if step_role.has_scratch() {
            local(4)
        } else {
            local(3)
        };
        Self {
            al,
            layout,
            tile_n,
            step_role,
            b_transposed,
            out: local(3),
            acc_buf,
            a,
            b,
            out_staging,
            cast_val,
            accumulator,
            row,
            column,
            step,
            condition,
            out_at,
            is_tail,
            first,
            scaled,
            index,
            zero,
        }
    }

    /// A loop header: go on to `body` while `counter < bound`, else to `done`.
    fn header(&self, counter: Local, bound: usize, body: u32, done: u32) -> BasicBlock {
        self.header_op(counter, usize_const(bound), body, done)
    }

    /// A loop header with an arbitrary `Usize` bound operand.
    fn header_op(&self, counter: Local, bound: Operand, body: u32, done: u32) -> BasicBlock {
        block(
            vec![binary(self.condition, BinOp::Lt, counter, bound)],
            guard(self.condition, done, body),
        )
    }

    /// Zero-pad `a_staging.array[valid_a..32]` before reading a partial tail row block.
    fn emit_pad_a_tail(&self, valid_a: usize, cfg: &mut Cfg, open: &mut Open) {
        let tail = self
            .out_staging
            .expect("output staging allocated for tail_rows > 0");
        let a_staging = self
            .a
            .staging
            .expect("A staging allocated for tail_rows > 0");
        let (pad_hdr, pad_body, pad_after) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
        open.statements.push(assign(
            tail.bf16_zero,
            Rvalue::Cast {
                to: Ty::BF16,
                operand: Operand::Const(Constant::F32(0.0)),
            },
        ));
        open.statements.push(set(a_staging.element, valid_a));
        cfg.fill(open.at, std::mem::take(&mut open.statements), goto(pad_hdr));
        let pad_test = self.header(a_staging.element, self.a.elements, pad_body, pad_after);
        cfg.fill(pad_hdr, pad_test.statements, pad_test.terminator);
        cfg.fill(
            pad_body,
            vec![
                Statement::Assign(
                    private(a_staging.array, a_staging.element),
                    Rvalue::Use(copy(Place::local(tail.bf16_zero))),
                ),
                binary(
                    a_staging.element,
                    BinOp::Add,
                    a_staging.element,
                    usize_const(1),
                ),
            ],
            goto(pad_hdr),
        );
        open.at = pad_after;
    }

    /// Load `rem` carried `F32` rows from `acc_buf` into `tail.array`, zero-fill padding rows `rem..4`,
    /// and load `self.accumulator` from `tail.array`.
    fn emit_tail_acc_load(&self, rem: usize, cfg: &mut Cfg, open: &mut Open) {
        let tail = self
            .out_staging
            .expect("output staging allocated for tail_rows > 0");
        self.copy_out_tile(
            tail,
            usize_const(rem),
            TileTransfer::LoadF32ToStaging,
            cfg,
            open,
        );
        let (z_hdr, z_body, z_after) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
        open.statements
            .push(set(tail.dst_idx, rem * usize::from(FRAGMENT.n)));
        cfg.fill(open.at, std::mem::take(&mut open.statements), goto(z_hdr));
        let z_test = self.header(
            tail.dst_idx,
            usize::from(FRAGMENT.m) * usize::from(FRAGMENT.n),
            z_body,
            z_after,
        );
        cfg.fill(z_hdr, z_test.statements, z_test.terminator);
        cfg.fill(
            z_body,
            vec![
                Statement::Assign(
                    private(tail.array, tail.dst_idx),
                    Rvalue::Use(Operand::Const(Constant::F32(0.0))),
                ),
                binary(tail.dst_idx, BinOp::Add, tail.dst_idx, usize_const(1)),
            ],
            goto(z_hdr),
        );
        open.at = z_after;
        open.statements.push(Statement::WmmaLoad {
            role: FragmentRole::Accumulator,
            dtype: WmmaDtype::Bf16,
            shape: FRAGMENT,
            tile: private(tail.array, self.zero),
            stride: u32::from(FRAGMENT.n),
            dst: self.accumulator,
        });
    }

    /// `first = i * i_stride + j * j_stride`: the start of the operand fragment the two loop counters name, from
    /// the strides [`FragmentBlocks`] gives one step of each.
    fn fragment_start(
        &self,
        (i, i_stride): (Local, usize),
        (j, j_stride): (Local, usize),
    ) -> Vec<Statement> {
        vec![
            binary(self.scaled, BinOp::Mul, i, usize_const(i_stride)),
            binary(self.index, BinOp::Mul, j, usize_const(j_stride)),
            binary(
                self.first,
                BinOp::Add,
                self.scaled,
                copy(Place::local(self.index)),
            ),
        ]
    }

    /// Fill `operand`'s fragment from the tile its buffer holds at `first`: directly for an untransposed full BF16
    /// fragment, and otherwise from the private tile a loop stages its elements into. When `valid_elements` is
    /// `Some(n)`, only `0..n` are copied/cast into the private tile (the caller zero-padded `n..elements`).
    fn load_operand(
        &self,
        which: WmmaMat,
        valid_elements: Option<usize>,
        cfg: &mut Cfg,
        open: &mut Open,
    ) {
        let operand = match which {
            WmmaMat::A => &self.a,
            WmmaMat::B => &self.b,
        };
        let stride = u32::from(match which {
            WmmaMat::A => FRAGMENT.k,
            WmmaMat::B => FRAGMENT.n,
        });
        let load = |tile: Place| Statement::WmmaLoad {
            role: FragmentRole::Matrix(operand.role),
            dtype: WmmaDtype::Bf16,
            shape: FRAGMENT,
            tile,
            stride,
            dst: operand.fragment,
        };
        let needs_staging = valid_elements.is_some()
            || operand
                .staging
                .is_some_and(|s| s.cast_to_bf16 || s.transpose_stride.is_some());
        if !needs_staging {
            open.statements.push(load(elem(operand.param, self.first)));
            return;
        }
        let staging = operand
            .staging
            .expect("staging allocated whenever staging is needed");
        let count = valid_elements.unwrap_or(operand.elements);
        let (header, body, after) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
        open.statements.push(set(staging.element, 0));
        cfg.fill(open.at, std::mem::take(&mut open.statements), goto(header));
        let test = self.header(staging.element, count, body, after);
        cfg.fill(header, test.statements, test.terminator);
        let mut stmts = Vec::new();
        if let Some(row_stride) = staging.transpose_stride {
            // `element = k_i * 8 + n_i`; source `[run_n, run_k]` lies at `first + n_i * run_k + k_i`.
            stmts.push(binary(
                self.scaled,
                BinOp::Rem,
                staging.element,
                usize_const(8),
            ));
            stmts.push(binary(
                self.scaled,
                BinOp::Mul,
                self.scaled,
                usize_const(row_stride),
            ));
            stmts.push(binary(
                self.index,
                BinOp::Div,
                staging.element,
                usize_const(8),
            ));
            stmts.push(binary(
                self.index,
                BinOp::Add,
                self.scaled,
                copy(Place::local(self.index)),
            ));
            stmts.push(binary(
                self.index,
                BinOp::Add,
                self.first,
                copy(Place::local(self.index)),
            ));
        } else {
            stmts.push(binary(
                self.index,
                BinOp::Add,
                self.first,
                copy(Place::local(staging.element)),
            ));
        }
        stmts.push(assign(
            staging.value,
            Rvalue::Use(copy(elem(operand.param, self.index))),
        ));
        let staged = if staging.cast_to_bf16 {
            stmts.push(assign(
                staging.rounded,
                Rvalue::Cast {
                    to: Ty::BF16,
                    operand: copy(Place::local(staging.value)),
                },
            ));
            staging.rounded
        } else {
            staging.value
        };
        stmts.push(Statement::Assign(
            private(staging.array, staging.element),
            Rvalue::Use(copy(Place::local(staged))),
        ));
        stmts.push(binary(
            staging.element,
            BinOp::Add,
            staging.element,
            usize_const(1),
        ));
        cfg.fill(body, stmts, goto(header));
        open.at = after;
        open.statements
            .push(load(private(staging.array, self.zero)));
    }

    /// Emit a nested `0..rows` x `0..8` transfer between `acc_buf`/`out` at `out_at + r * tile_n + c` and
    /// `staging.array[r * 8 + c]`.
    fn copy_out_tile(
        &self,
        staging: OutStaging,
        rows: Operand,
        transfer: TileTransfer,
        cfg: &mut Cfg,
        open: &mut Open,
    ) {
        let (r_hdr, r_body, c_hdr, c_body, r_done, after) = (
            cfg.reserve(),
            cfg.reserve(),
            cfg.reserve(),
            cfg.reserve(),
            cfg.reserve(),
            cfg.reserve(),
        );
        open.statements.push(set(staging.row_i, 0));
        cfg.fill(open.at, std::mem::take(&mut open.statements), goto(r_hdr));
        let r_test = self.header_op(staging.row_i, rows, r_body, after);
        cfg.fill(r_hdr, r_test.statements, r_test.terminator);
        cfg.fill(r_body, vec![set(staging.col_i, 0)], goto(c_hdr));
        let c_test = self.header(staging.col_i, usize::from(FRAGMENT.n), c_body, r_done);
        cfg.fill(c_hdr, c_test.statements, c_test.terminator);
        let mut stmts = vec![
            binary(
                self.scaled,
                BinOp::Mul,
                staging.row_i,
                usize_const(self.tile_n),
            ),
            binary(
                self.index,
                BinOp::Add,
                self.out_at,
                copy(Place::local(self.scaled)),
            ),
            binary(
                staging.src_idx,
                BinOp::Add,
                self.index,
                copy(Place::local(staging.col_i)),
            ),
            binary(
                self.scaled,
                BinOp::Mul,
                staging.row_i,
                usize_const(usize::from(FRAGMENT.n)),
            ),
            binary(
                staging.dst_idx,
                BinOp::Add,
                self.scaled,
                copy(Place::local(staging.col_i)),
            ),
        ];
        match transfer {
            TileTransfer::LoadF32ToStaging => {
                stmts.push(assign(
                    staging.val,
                    Rvalue::Use(copy(elem(self.acc_buf, staging.src_idx))),
                ));
                stmts.push(Statement::Assign(
                    private(staging.array, staging.dst_idx),
                    Rvalue::Use(copy(Place::local(staging.val))),
                ));
            }
            TileTransfer::StoreStagingToF32 => {
                stmts.push(assign(
                    staging.val,
                    Rvalue::Use(copy(private(staging.array, staging.dst_idx))),
                ));
                stmts.push(Statement::Assign(
                    elem(self.acc_buf, staging.src_idx),
                    Rvalue::Use(copy(Place::local(staging.val))),
                ));
            }
            TileTransfer::StoreStagingToBf16 => {
                stmts.push(assign(
                    staging.val,
                    Rvalue::Use(copy(private(staging.array, staging.dst_idx))),
                ));
                stmts.push(assign(
                    staging.bf16_val,
                    Rvalue::Cast {
                        to: Ty::BF16,
                        operand: copy(Place::local(staging.val)),
                    },
                ));
                stmts.push(Statement::Assign(
                    elem(self.out, staging.src_idx),
                    Rvalue::Use(copy(Place::local(staging.bf16_val))),
                ));
            }
        }
        stmts.push(binary(
            staging.col_i,
            BinOp::Add,
            staging.col_i,
            usize_const(1),
        ));
        cfg.fill(c_body, stmts, goto(c_hdr));
        cfg.fill(
            r_done,
            vec![binary(
                staging.row_i,
                BinOp::Add,
                staging.row_i,
                usize_const(1),
            )],
            goto(r_hdr),
        );
        open.at = after;
    }

    /// Emit one flat loop narrowing `scratch[0 .. rows * tile_n]` once (RNE) into `out[0 .. rows * tile_n]`
    /// for `LastScratchBf16`.
    fn emit_scratch_cast(&self, start: u32, done: u32, cfg: &mut Cfg) {
        let (f32_val, bf16_val) = self
            .cast_val
            .expect("cast temporaries allocated for LastScratchBf16");
        let total = self.layout.rows * self.tile_n;
        let (hdr, body) = (cfg.reserve(), cfg.reserve());
        cfg.fill(start, vec![set(self.index, 0)], goto(hdr));
        let test = self.header(self.index, total, body, done);
        cfg.fill(hdr, test.statements, test.terminator);
        cfg.fill(
            body,
            vec![
                assign(f32_val, Rvalue::Use(copy(elem(self.acc_buf, self.index)))),
                assign(
                    bf16_val,
                    Rvalue::Cast {
                        to: Ty::BF16,
                        operand: copy(Place::local(f32_val)),
                    },
                ),
                Statement::Assign(
                    elem(self.out, self.index),
                    Rvalue::Use(copy(Place::local(bf16_val))),
                ),
                binary(self.index, BinOp::Add, self.index, usize_const(1)),
            ],
            goto(hdr),
        );
    }

    /// The program's blocks: a single `row -> column -> step` loop nest covering all full 4-row blocks and
    /// any trailing `rows % 4` partial row block (sharing `WmmaLoad(B)` and `WmmaMma` across full and tail
    /// rows so multi-step tiles fit in the 16 KB AIE2p program memory), followed by `LastScratchBf16`'s flat
    /// `scratch -> out` cast pass.
    fn blocks(&mut self) -> Vec<BasicBlock> {
        let layout = self.layout;
        let full_rows = layout.full_row_blocks();
        let rem = layout.tail_rows();
        let has_tail = rem > 0;
        let tail_only = has_tail && full_rows == 0;
        let mixed = has_tail && full_rows > 0;
        let total_row_blocks = full_rows + usize::from(has_tail);
        let valid_a = rem * usize::from(FRAGMENT.k);
        let has_final_cast = self.step_role == AieFragmentStep::LastScratchBf16;

        let mut cfg = Cfg::with_reserved(block::EXIT + 1);
        let after_rows = if has_final_cast {
            cfg.reserve()
        } else {
            block::EXIT
        };

        cfg.fill(
            block::ENTRY,
            vec![set(self.zero, 0), set(self.row, 0)],
            goto(block::ROWS),
        );
        let rows = self.header(self.row, total_row_blocks, block::ROW_BODY, after_rows);
        cfg.fill(block::ROWS, rows.statements, rows.terminator);

        // Prepare tail zero-padding on entry to the tail row block.
        let mut row_open = Open {
            at: block::ROW_BODY,
            statements: Vec::new(),
        };
        if mixed {
            row_open.statements.push(binary(
                self.is_tail,
                BinOp::Eq,
                self.row,
                usize_const(full_rows),
            ));
            let (pad_start, after_pad) = (cfg.reserve(), cfg.reserve());
            cfg.fill(
                row_open.at,
                std::mem::take(&mut row_open.statements),
                guard(self.is_tail, after_pad, pad_start),
            );
            let mut pad_open = Open {
                at: pad_start,
                statements: Vec::new(),
            };
            self.emit_pad_a_tail(valid_a, &mut cfg, &mut pad_open);
            cfg.fill(pad_open.at, pad_open.statements, goto(after_pad));
            row_open.at = after_pad;
        } else if tail_only {
            self.emit_pad_a_tail(valid_a, &mut cfg, &mut row_open);
        }
        row_open.statements.push(set(self.column, 0));
        cfg.fill(row_open.at, row_open.statements, goto(block::COLUMNS));

        let columns = self.header(
            self.column,
            layout.column_blocks,
            block::COLUMN_BODY,
            block::ROW_DONE,
        );
        cfg.fill(block::COLUMNS, columns.statements, columns.terminator);

        // Compute `out_at = row * 4 * tile_n + column * 8` and initialize `accumulator`.
        let mut col_open = Open {
            at: block::COLUMN_BODY,
            statements: vec![
                binary(
                    self.scaled,
                    BinOp::Mul,
                    self.row,
                    usize_const(usize::from(FRAGMENT.m) * self.tile_n),
                ),
                binary(
                    self.index,
                    BinOp::Mul,
                    self.column,
                    usize_const(usize::from(FRAGMENT.n)),
                ),
                binary(
                    self.out_at,
                    BinOp::Add,
                    self.scaled,
                    copy(Place::local(self.index)),
                ),
            ],
        };
        if !self.step_role.loads_accumulator() {
            col_open.statements.push(Statement::WmmaZero {
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                dst: self.accumulator,
            });
        } else if !has_tail {
            col_open.statements.push(Statement::WmmaLoad {
                role: FragmentRole::Accumulator,
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                tile: elem(self.acc_buf, self.out_at),
                stride: self.tile_n as u32,
                dst: self.accumulator,
            });
        } else if tail_only {
            self.emit_tail_acc_load(rem, &mut cfg, &mut col_open);
        } else {
            let (full_acc, tail_acc, after_acc) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
            cfg.fill(
                col_open.at,
                std::mem::take(&mut col_open.statements),
                guard(self.is_tail, full_acc, tail_acc),
            );
            cfg.fill(
                full_acc,
                vec![Statement::WmmaLoad {
                    role: FragmentRole::Accumulator,
                    dtype: WmmaDtype::Bf16,
                    shape: FRAGMENT,
                    tile: elem(self.acc_buf, self.out_at),
                    stride: self.tile_n as u32,
                    dst: self.accumulator,
                }],
                goto(after_acc),
            );
            let mut tail_open = Open {
                at: tail_acc,
                statements: Vec::new(),
            };
            self.emit_tail_acc_load(rem, &mut cfg, &mut tail_open);
            cfg.fill(tail_open.at, tail_open.statements, goto(after_acc));
            col_open.at = after_acc;
        }
        col_open.statements.push(set(self.step, 0));
        cfg.fill(col_open.at, col_open.statements, goto(block::STEPS));

        let steps = self.header(
            self.step,
            layout.k_blocks,
            block::STEP_BODY,
            block::COLUMN_DONE,
        );
        cfg.fill(block::STEPS, steps.statements, steps.terminator);

        // One block of `k`: `A` fragment (full or tail-padded), shared `B` fragment, shared `WmmaMma`.
        let mut open = Open {
            at: block::STEP_BODY,
            statements: self.fragment_start(
                (self.row, layout.a_fragment(1, 0)),
                (self.step, layout.a_fragment(0, 1)),
            ),
        };
        if !has_tail {
            self.load_operand(WmmaMat::A, None, &mut cfg, &mut open);
        } else if tail_only {
            self.load_operand(WmmaMat::A, Some(valid_a), &mut cfg, &mut open);
        } else {
            let (full_a, tail_a, after_a) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
            cfg.fill(
                open.at,
                std::mem::take(&mut open.statements),
                guard(self.is_tail, full_a, tail_a),
            );
            let mut full_open = Open {
                at: full_a,
                statements: Vec::new(),
            };
            self.load_operand(WmmaMat::A, None, &mut cfg, &mut full_open);
            cfg.fill(full_open.at, full_open.statements, goto(after_a));
            let mut tail_open = Open {
                at: tail_a,
                statements: Vec::new(),
            };
            self.load_operand(WmmaMat::A, Some(valid_a), &mut cfg, &mut tail_open);
            cfg.fill(tail_open.at, tail_open.statements, goto(after_a));
            open.at = after_a;
        }
        let (b_k_stride, b_c_stride) = if self.b_transposed {
            (
                layout.b_fragment_transposed(1, 0),
                layout.b_fragment_transposed(0, 1),
            )
        } else {
            (layout.b_fragment(1, 0), layout.b_fragment(0, 1))
        };
        open.statements
            .extend(self.fragment_start((self.step, b_k_stride), (self.column, b_c_stride)));
        self.load_operand(WmmaMat::B, None, &mut cfg, &mut open);
        open.statements.push(Statement::WmmaMma {
            dtype: WmmaDtype::Bf16,
            shape: FRAGMENT,
            a: self.a.fragment,
            b: self.b.fragment,
            c: self.accumulator,
            dst: self.accumulator,
        });
        open.statements
            .push(binary(self.step, BinOp::Add, self.step, usize_const(1)));
        cfg.fill(open.at, open.statements, goto(block::STEPS));

        // Store the finished `4 x 8` accumulator to `acc_buf` (`F32`) or narrow to `out` (`BF16`).
        let mut done_open = Open {
            at: block::COLUMN_DONE,
            statements: Vec::new(),
        };
        if self.step_role == AieFragmentStep::SingleBf16 {
            let staging = self
                .out_staging
                .expect("output staging allocated for SingleBf16");
            done_open.statements.push(Statement::WmmaStore {
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                tile: private(staging.array, self.zero),
                stride: u32::from(FRAGMENT.n),
                src: self.accumulator,
            });
            let copy_rows = if !has_tail {
                usize_const(usize::from(FRAGMENT.m))
            } else if tail_only {
                usize_const(rem)
            } else {
                let (full_r, tail_r, after_r) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
                cfg.fill(
                    done_open.at,
                    std::mem::take(&mut done_open.statements),
                    guard(self.is_tail, full_r, tail_r),
                );
                cfg.fill(
                    full_r,
                    vec![set(self.first, usize::from(FRAGMENT.m))],
                    goto(after_r),
                );
                cfg.fill(tail_r, vec![set(self.first, rem)], goto(after_r));
                done_open.at = after_r;
                copy(Place::local(self.first))
            };
            self.copy_out_tile(
                staging,
                copy_rows,
                TileTransfer::StoreStagingToBf16,
                &mut cfg,
                &mut done_open,
            );
        } else if !has_tail {
            done_open.statements.push(Statement::WmmaStore {
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                tile: elem(self.acc_buf, self.out_at),
                stride: self.tile_n as u32,
                src: self.accumulator,
            });
        } else if tail_only {
            let staging = self
                .out_staging
                .expect("output staging allocated for tail_rows > 0");
            done_open.statements.push(Statement::WmmaStore {
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                tile: private(staging.array, self.zero),
                stride: u32::from(FRAGMENT.n),
                src: self.accumulator,
            });
            self.copy_out_tile(
                staging,
                usize_const(rem),
                TileTransfer::StoreStagingToF32,
                &mut cfg,
                &mut done_open,
            );
        } else {
            let staging = self
                .out_staging
                .expect("output staging allocated for tail_rows > 0");
            let (full_st, tail_st, after_st) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
            cfg.fill(
                done_open.at,
                std::mem::take(&mut done_open.statements),
                guard(self.is_tail, full_st, tail_st),
            );
            cfg.fill(
                full_st,
                vec![Statement::WmmaStore {
                    dtype: WmmaDtype::Bf16,
                    shape: FRAGMENT,
                    tile: elem(self.acc_buf, self.out_at),
                    stride: self.tile_n as u32,
                    src: self.accumulator,
                }],
                goto(after_st),
            );
            let mut tail_open = Open {
                at: tail_st,
                statements: vec![Statement::WmmaStore {
                    dtype: WmmaDtype::Bf16,
                    shape: FRAGMENT,
                    tile: private(staging.array, self.zero),
                    stride: u32::from(FRAGMENT.n),
                    src: self.accumulator,
                }],
            };
            self.copy_out_tile(
                staging,
                usize_const(rem),
                TileTransfer::StoreStagingToF32,
                &mut cfg,
                &mut tail_open,
            );
            cfg.fill(tail_open.at, tail_open.statements, goto(after_st));
            done_open.at = after_st;
        }
        done_open
            .statements
            .push(binary(self.column, BinOp::Add, self.column, usize_const(1)));
        cfg.fill(done_open.at, done_open.statements, goto(block::COLUMNS));

        cfg.fill(
            block::ROW_DONE,
            vec![binary(self.row, BinOp::Add, self.row, usize_const(1))],
            goto(block::ROWS),
        );
        if has_final_cast {
            self.emit_scratch_cast(after_rows, block::EXIT, &mut cfg);
        }
        cfg.fill(block::EXIT, Vec::new(), Terminator::Return);
        cfg.finish()
    }
}
