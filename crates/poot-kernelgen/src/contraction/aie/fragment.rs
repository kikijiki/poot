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

/// The fragments of one run over a tile of `m` rows and `n` columns, and the order its operands are read in:
/// `A`'s run arrives one block of `k` after the other, each the `m` rows of that block's columns, and `B`'s run
/// one block of `n` after the other, each the run's rows of that block's columns, row-major. So the `A` fragment
/// `(mb, kb)` and the `B` fragment `(kb, nb)` are each one run of consecutive elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentBlocks {
    /// `m / 4`.
    pub row_blocks: usize,
    /// `n / 8`.
    pub column_blocks: usize,
    /// `run_k / 8`.
    pub k_blocks: usize,
}

impl FragmentBlocks {
    /// The blocks of a `[m, run_k] x [run_k, n]` run; `None` unless every extent is a positive multiple of the
    /// fragment's.
    pub fn new(m: usize, run_k: usize, n: usize) -> Option<Self> {
        let blocks = |extent: usize, block: u16| {
            let block = usize::from(block);
            (extent > 0 && extent.is_multiple_of(block)).then(|| extent / block)
        };
        Some(Self {
            row_blocks: blocks(m, FRAGMENT.m)?,
            column_blocks: blocks(n, FRAGMENT.n)?,
            k_blocks: blocks(run_k, FRAGMENT.k)?,
        })
    }

    /// The elements of one `A` fragment and of one `B` fragment.
    pub const fn fragment_elements() -> (usize, usize) {
        let (m, n, k) = (
            FRAGMENT.m as usize,
            FRAGMENT.n as usize,
            FRAGMENT.k as usize,
        );
        (m * k, k * n)
    }

    /// The element of `A`'s run its fragment `(row_block, k_block)` starts at.
    pub const fn a_fragment(&self, row_block: usize, k_block: usize) -> usize {
        (k_block * self.row_blocks + row_block) * Self::fragment_elements().0
    }

    /// The element of `B`'s run its fragment `(k_block, column_block)` starts at.
    pub const fn b_fragment(&self, k_block: usize, column_block: usize) -> usize {
        (column_block * self.k_blocks + k_block) * Self::fragment_elements().1
    }
}

/// One run's program over a tile of `layout`: parameters `(A run, B run, C tile [m, n] row-major f32)`. A
/// `carried` program adds its run to the sums the `C` tile holds; the first one starts them at zero.
pub(crate) fn tile_program(
    name: &str,
    a: FragmentOperand,
    b: FragmentOperand,
    layout: FragmentBlocks,
    tile_n: usize,
    carried: bool,
) -> Body {
    let mut program = Program::new(a, b, layout, tile_n, carried);
    let blocks = program.blocks();
    let mut body = Body::new(name, 3, program.al.locals, blocks);
    body.workgroup_size = [1, 1, 1];
    body
}

/// A private tile an F32 operand is rounded into.
#[derive(Clone, Copy)]
struct Staging {
    array: Local,
    /// The element the rounding loop is at.
    element: Local,
    /// The element read and its rounded value.
    value: Local,
    rounded: Local,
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
    /// The private tile of an F32 operand; `None` for a BF16 one, loaded from its buffer.
    staging: Option<Staging>,
}

struct Program {
    al: Alloc,
    layout: FragmentBlocks,
    tile_n: usize,
    carried: bool,
    out: Local,
    a: OperandLoad,
    b: OperandLoad,
    accumulator: Local,
    row: Local,
    column: Local,
    step: Local,
    condition: Local,
    /// The output element the accumulator of `(row, column)` starts at.
    out_at: Local,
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
        layout: FragmentBlocks,
        tile_n: usize,
        carried: bool,
    ) -> Self {
        let mut al = Alloc::new(vec![
            ld(Ty::Unit, false),
            ld(slice_dtype(a.ty(), false), false),
            ld(slice_dtype(b.ty(), false), false),
            ld(slice_f32(true), true),
        ]);
        let dtype = WmmaDtype::Bf16;
        let (a_elements, b_elements) = FragmentBlocks::fragment_elements();
        let operand = |al: &mut Alloc,
                       param: u32,
                       source: FragmentOperand,
                       role: WmmaMat,
                       elements: usize| {
            let fragment = al.add(
                Ty::Fragment(FragmentTy::matrix(role, dtype, FRAGMENT)),
                true,
            );
            let staging = (source == FragmentOperand::F32).then(|| Staging {
                array: al.add(
                    Ty::Array {
                        elem: Box::new(Ty::BF16),
                        len: elements as u32,
                    },
                    true,
                ),
                element: al.add(Ty::Usize, true),
                value: al.add(Ty::F32, true),
                rounded: al.add(Ty::BF16, true),
            });
            OperandLoad {
                param: local(param),
                fragment,
                role,
                elements,
                staging,
            }
        };
        let a = operand(&mut al, 1, a, WmmaMat::A, a_elements);
        let b = operand(&mut al, 2, b, WmmaMat::B, b_elements);
        let accumulator = al.add(Ty::Fragment(FragmentTy::accumulator(dtype, FRAGMENT)), true);
        let row = al.add(Ty::Usize, true);
        let column = al.add(Ty::Usize, true);
        let step = al.add(Ty::Usize, true);
        let condition = al.add(Ty::Bool, true);
        let out_at = al.add(Ty::Usize, true);
        let first = al.add(Ty::Usize, true);
        let scaled = al.add(Ty::Usize, true);
        let index = al.add(Ty::Usize, true);
        let zero = al.add(Ty::Usize, true);
        Self {
            al,
            layout,
            tile_n,
            carried,
            out: local(3),
            a,
            b,
            accumulator,
            row,
            column,
            step,
            condition,
            out_at,
            first,
            scaled,
            index,
            zero,
        }
    }

    /// A loop header: go on to `body` while `counter < bound`, else to `done`.
    fn header(&self, counter: Local, bound: usize, body: u32, done: u32) -> BasicBlock {
        block(
            vec![binary(
                self.condition,
                BinOp::Lt,
                counter,
                usize_const(bound),
            )],
            guard(self.condition, done, body),
        )
    }

    /// `out_at = row * 4 * tile_n + column * 8`, and the accumulator's start: zero, or the sums at `out_at`.
    fn start_accumulator(&mut self) -> Vec<Statement> {
        let mut statements = vec![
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
        ];
        statements.push(if self.carried {
            Statement::WmmaLoad {
                role: FragmentRole::Accumulator,
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                tile: elem(self.out, self.out_at),
                stride: self.tile_n as u32,
                dst: self.accumulator,
            }
        } else {
            Statement::WmmaZero {
                dtype: WmmaDtype::Bf16,
                shape: FRAGMENT,
                dst: self.accumulator,
            }
        });
        statements.push(set(self.step, 0));
        statements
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

    /// Fill `operand`'s fragment from the tile its buffer holds at `first`: directly for a BF16 buffer, and for
    /// an F32 one from the private tile a loop rounds its elements into. The statements go on the end of the
    /// `open` block; a rounding loop ends that block and leaves the load in the one after the loop.
    fn load_operand(&self, which: WmmaMat, cfg: &mut Cfg, open: &mut Open) {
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
        let Some(staging) = operand.staging else {
            open.statements.push(load(elem(operand.param, self.first)));
            return;
        };
        let (header, body, after) = (cfg.reserve(), cfg.reserve(), cfg.reserve());
        open.statements.push(set(staging.element, 0));
        cfg.fill(open.at, std::mem::take(&mut open.statements), goto(header));
        let test = self.header(staging.element, operand.elements, body, after);
        cfg.fill(header, test.statements, test.terminator);
        cfg.fill(
            body,
            vec![
                binary(
                    self.index,
                    BinOp::Add,
                    self.first,
                    copy(Place::local(staging.element)),
                ),
                assign(
                    staging.value,
                    Rvalue::Use(copy(elem(operand.param, self.index))),
                ),
                assign(
                    staging.rounded,
                    Rvalue::Cast {
                        to: Ty::BF16,
                        operand: copy(Place::local(staging.value)),
                    },
                ),
                Statement::Assign(
                    private(staging.array, staging.element),
                    Rvalue::Use(copy(Place::local(staging.rounded))),
                ),
                binary(staging.element, BinOp::Add, staging.element, usize_const(1)),
            ],
            goto(header),
        );
        open.at = after;
        open.statements
            .push(load(private(staging.array, self.zero)));
    }

    /// The program's blocks: rows of fragments, columns of fragments, and the blocks of `k` of one accumulator.
    fn blocks(&mut self) -> Vec<BasicBlock> {
        let layout = self.layout;
        // The fixed blocks; each F32 operand's rounding loop reserves its own after them.
        let mut cfg = Cfg::with_reserved(block::EXIT + 1);
        cfg.fill(
            block::ENTRY,
            vec![set(self.zero, 0), set(self.row, 0)],
            goto(block::ROWS),
        );
        let rows = self.header(self.row, layout.row_blocks, block::ROW_BODY, block::EXIT);
        cfg.fill(block::ROWS, rows.statements, rows.terminator);
        cfg.fill(
            block::ROW_BODY,
            vec![set(self.column, 0)],
            goto(block::COLUMNS),
        );
        let columns = self.header(
            self.column,
            layout.column_blocks,
            block::COLUMN_BODY,
            block::ROW_DONE,
        );
        cfg.fill(block::COLUMNS, columns.statements, columns.terminator);
        let start = self.start_accumulator();
        cfg.fill(block::COLUMN_BODY, start, goto(block::STEPS));
        let steps = self.header(
            self.step,
            layout.k_blocks,
            block::STEP_BODY,
            block::COLUMN_DONE,
        );
        cfg.fill(block::STEPS, steps.statements, steps.terminator);

        // One block of `k`: the fragments `a_fragment(row, step)` and `b_fragment(step, column)` of the runs, and
        // their product.
        let mut open = Open {
            at: block::STEP_BODY,
            statements: self.fragment_start(
                (self.row, layout.a_fragment(1, 0)),
                (self.step, layout.a_fragment(0, 1)),
            ),
        };
        self.load_operand(WmmaMat::A, &mut cfg, &mut open);
        open.statements.extend(self.fragment_start(
            (self.step, layout.b_fragment(1, 0)),
            (self.column, layout.b_fragment(0, 1)),
        ));
        self.load_operand(WmmaMat::B, &mut cfg, &mut open);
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

        cfg.fill(
            block::COLUMN_DONE,
            vec![
                Statement::WmmaStore {
                    dtype: WmmaDtype::Bf16,
                    shape: FRAGMENT,
                    tile: elem(self.out, self.out_at),
                    stride: self.tile_n as u32,
                    src: self.accumulator,
                },
                binary(self.column, BinOp::Add, self.column, usize_const(1)),
            ],
            goto(block::COLUMNS),
        );
        cfg.fill(
            block::ROW_DONE,
            vec![binary(self.row, BinOp::Add, self.row, usize_const(1))],
            goto(block::ROWS),
        );
        cfg.fill(block::EXIT, Vec::new(), Terminator::Return);
        cfg.finish()
    }
}
