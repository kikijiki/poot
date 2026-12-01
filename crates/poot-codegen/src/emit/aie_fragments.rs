//! The matrix fragments of the AIE2p core: the bf16 multiply `C[4, 8] += A[4, 8] * B[8, 8]` with f32
//! accumulators (aie_api's native `aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>`), lowered to the
//! intrinsics aie_api itself uses for it, since Peano selects them and not an arbitrary `shufflevector`.
//!
//! One core holds each fragment whole, as one row-major vector (see [`aie_fragment_llty`]). The unit has no
//! matrix instruction: the multiply is eight 32-lane elementwise multiply-accumulates (`vmac.f`), one for each
//! `k`, in `k` order. Lane `8 r + c` of every one of them is `acc[r][c] += A[r][k] * B[k][c]`, so the
//! accumulator stays row-major, and the operands of step `k` are column `k` of `A` spread along each row and
//! row `k` of `B` repeated for every row.
//!
//! Each add is faithful rather than correctly rounded and a subnormal result flushes to zero (measured on
//! XDNA2, POOT-1656), so the core equals the serial matmul bit for bit exactly where every partial sum is
//! exact. Memory is read and written one element at a time: a tile place carries no alignment a vector access
//! could use.

use std::fmt::Write as _;

use poot_kernel_ir::{FragmentRole, FragmentTy};

use super::{EmitError, Emitter, Local, Place, align_of, wmma::MmaOperands};

/// `vshuffle` mode `T16_4x8`: transposes the sixteen-bit elements of a 4 x 8 tile, so that four adjacent
/// elements of the result are one column of the tile.
const TRANSPOSE_16BIT_4X8: u32 = 29;
/// `vshuffle` mode `T16_8x4`: transposes an 8 x 4 tile. Applied to one column of `A` repeated eight times, it
/// gives lanes `8 r .. 8 r + 8` the value `A[r][k]`.
const TRANSPOSE_16BIT_8X4: u32 = 28;
/// The configuration word of the 32-lane bf16 multiply-accumulate into f32 (Peano's `mac_elem_32`:
/// `aie2p_compute_control` of unsigned inputs, `amode` 2, `bmode` 3, `variant` 1 and no negation or zeroing).
const MAC_ELEMENTWISE_32: u32 = 60;

/// The LLVM type of a fragment local: the whole tile, row-major.
pub(super) fn aie_fragment_llty(fragment: FragmentTy) -> String {
    let (rows, cols) = fragment.extents();
    let element = match fragment.role {
        FragmentRole::Matrix(_) => "bfloat",
        FragmentRole::Accumulator => "float",
    };
    format!("<{} x {element}>", rows * cols)
}

impl Emitter<'_> {
    /// Declare an intrinsic and call it, returning the result register.
    fn aie_call(
        &mut self,
        result: &str,
        intrinsic: &str,
        arguments: &[(&str, &str)],
        w: &mut String,
    ) -> String {
        let types: Vec<&str> = arguments.iter().map(|(ty, _)| *ty).collect();
        self.declares.insert(format!(
            "declare {result} @{intrinsic}({})",
            types.join(", ")
        ));
        let values: Vec<String> = arguments
            .iter()
            .map(|(ty, value)| format!("{ty} {value}"))
            .collect();
        let out = self.fresh();
        let _ = writeln!(
            w,
            "  {out} = call {result} @{intrinsic}({})",
            values.join(", ")
        );
        out
    }

    /// `bitcast` `value` from `from` to `to`, returning the result register.
    fn aie_bitcast(&mut self, value: &str, from: &str, to: &str, w: &mut String) -> String {
        let out = self.fresh();
        let _ = writeln!(w, "  {out} = bitcast {from} {value} to {to}");
        out
    }

    /// A 32-lane bf16 vector as the sixteen 32-bit words the shuffle intrinsics take.
    fn aie_words(&mut self, value: &str, w: &mut String) -> String {
        self.aie_bitcast(value, "<32 x bfloat>", "<16 x i32>", w)
    }

    /// The pointer to element `offset` of a tile whose first element is `first`.
    fn aie_tile_element(
        &mut self,
        element: &str,
        first: &str,
        offset: u64,
        w: &mut String,
    ) -> String {
        let out = self.fresh();
        let _ = writeln!(
            w,
            "  {out} = getelementptr inbounds {element}, ptr {first}, i32 {offset}"
        );
        out
    }

    /// `WmmaLoad`: lane `r * cols + c` of `dst` is element `(r, c)` of the row-major tile whose first element
    /// `tile` names, its rows `stride` elements apart: a bf16 operand tile or an f32 accumulator tile.
    pub(super) fn emit_wmma_load_aie(
        &mut self,
        tile: &Place,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let llty = self.local_llty(dst)?;
        let (rows, cols) = self.aie_fragment_extents(dst);
        let (first, element, _) = self.element_ptr(tile, w)?;
        let mut tile_value = "poison".to_string();
        for row in 0..rows {
            for col in 0..cols {
                let offset = u64::from(row) * u64::from(stride) + u64::from(col);
                let pointer = self.aie_tile_element(&element, &first, offset, w);
                let value = self.fresh();
                let align = align_of(&element);
                let _ = writeln!(
                    w,
                    "  {value} = load {element}, ptr {pointer}, align {align}"
                );
                let next = self.fresh();
                let _ = writeln!(
                    w,
                    "  {next} = insertelement {llty} {tile_value}, {element} {value}, i32 {}",
                    row * cols + col
                );
                tile_value = next;
            }
        }
        self.store_place(&Place::local(dst), &tile_value, &llty, w)
    }

    /// `WmmaMma`: `dst = a * b + accumulator`, as one `vmac.f` per column of `a`.
    pub(super) fn emit_wmma_mma_aie(
        &mut self,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let MmaOperands {
            a,
            b,
            accumulator,
            dst,
        } = operands;
        let (a_value, _) = self.load_place(&Place::local(a), w)?;
        let (b_value, b_ty) = self.load_place(&Place::local(b), w)?;
        let (mut sum, sum_ty) = self.load_place(&Place::local(accumulator), w)?;

        // Four adjacent elements of `columns` are one column of `a`.
        let a_words = self.aie_words(&a_value, w);
        let mode = TRANSPOSE_16BIT_4X8.to_string();
        let columns = self.aie_call(
            "<16 x i32>",
            "llvm.aie2p.vshuffle",
            &[
                ("<16 x i32>", &a_words),
                ("<16 x i32>", &a_words),
                ("i32", &mode),
            ],
            w,
        );
        // The two halves of `b`, four rows of eight each.
        let halves = [0u32, 1].map(|half| {
            let lanes: Vec<String> = (0..32).map(|i| format!("i32 {}", half * 32 + i)).collect();
            let rows = self.fresh();
            let _ = writeln!(
                w,
                "  {rows} = shufflevector {b_ty} {b_value}, {b_ty} poison, <32 x i32> <{}>",
                lanes.join(", ")
            );
            self.aie_words(&rows, w)
        });

        let (_, reduced) = self.aie_fragment_extents(a);
        for k in 0..reduced {
            // `x`: lane `8 r + c` is `a[r][k]`.
            let pair = self.fresh();
            let _ = writeln!(
                w,
                "  {pair} = shufflevector <16 x i32> {columns}, <16 x i32> poison, <2 x i32> <i32 {}, i32 {}>",
                2 * k,
                2 * k + 1
            );
            let column = self.aie_bitcast(&pair, "<2 x i32>", "<4 x bfloat>", w);
            let repeated = self.aie_call(
                "<32 x bfloat>",
                "llvm.aie2p.vbroadcast64.bf512",
                &[("<4 x bfloat>", &column)],
                w,
            );
            let repeated = self.aie_words(&repeated, w);
            let mode = TRANSPOSE_16BIT_8X4.to_string();
            let spread = self.aie_call(
                "<16 x i32>",
                "llvm.aie2p.vshuffle",
                &[
                    ("<16 x i32>", &repeated),
                    ("<16 x i32>", "undef"),
                    ("i32", &mode),
                ],
                w,
            );
            let x = self.aie_bitcast(&spread, "<16 x i32>", "<32 x bfloat>", w);
            // `y`: lane `8 r + c` is `b[k][c]`, row `k` of `b` for every `r`.
            let row_in_half = (k % 4).to_string();
            let row = self.aie_call(
                "<16 x i32>",
                "llvm.aie2p.vextract.broadcast128.I512",
                &[
                    ("<16 x i32>", &halves[(k / 4) as usize]),
                    ("i32", &row_in_half),
                ],
                w,
            );
            let y = self.aie_bitcast(&row, "<16 x i32>", "<32 x bfloat>", w);
            let conf = MAC_ELEMENTWISE_32.to_string();
            sum = self.aie_call(
                "<32 x float>",
                "llvm.aie2p.I512.I512.ACC1024.bf.mac.conf",
                &[
                    ("<32 x bfloat>", &x),
                    ("<32 x bfloat>", &y),
                    (&sum_ty, &sum),
                    ("i32", &conf),
                ],
                w,
            );
        }
        self.store_place(&Place::local(dst), &sum, &sum_ty, w)
    }

    /// `WmmaStore`: element `(r, c)` of the accumulator `src` to the row-major tile whose first element `tile`
    /// names, its rows `stride` elements apart.
    pub(super) fn emit_wmma_store_aie(
        &mut self,
        tile: &Place,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (value, llty) = self.load_place(&Place::local(src), w)?;
        let (rows, cols) = self.aie_fragment_extents(src);
        let (first, element, _) = self.element_ptr(tile, w)?;
        for row in 0..rows {
            for col in 0..cols {
                let lane = self.fresh();
                let _ = writeln!(
                    w,
                    "  {lane} = extractelement {llty} {value}, i32 {}",
                    row * cols + col
                );
                let offset = u64::from(row) * u64::from(stride) + u64::from(col);
                let pointer = self.aie_tile_element(&element, &first, offset, w);
                let _ = writeln!(w, "  store {element} {lane}, ptr {pointer}, align 4");
            }
        }
        Ok(())
    }

    /// The logical `(rows, columns)` of fragment local `local`.
    fn aie_fragment_extents(&self, local: Local) -> (u32, u32) {
        match &self.body.locals[local.index as usize].ty {
            poot_kernel_ir::Ty::Fragment(fragment) => fragment.extents(),
            _ => unreachable!("the verifier admits only fragment locals in a fragment op"),
        }
    }
}
