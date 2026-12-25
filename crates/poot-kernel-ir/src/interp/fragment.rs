//! The `Wmma*` statements: the one definition of what a matrix fragment holds and computes.
//!
//! A fragment's value is its whole logical tile. How a target spreads it over lanes and registers is its
//! layout, which only [`Statement::WmmaElemRead`](crate::Statement::WmmaElemRead) and its write can see, so
//! those stay refused by name. A one-core fragment ([`FragmentHolder::Core`]) belongs to the one
//! thread that runs its ops; a subgroup-held one ([`FragmentHolder::Subgroup`]) is run by the lanes of one
//! collective together ([`Workgroup::exchange`]), each of which then holds the same tile.
//!
//! The multiply-accumulate is the scalar serial one: `d[i][j] = c[i][j] + a[i][0] * b[0][j] + ...`, in `f32`,
//! in `k` order, rounding every product and every add to nearest even. A matrix unit may add in another order
//! or round an add less tightly, so a device equals this bit for bit exactly where every partial sum is exact,
//! as on integer-valued data.
//!
//! [`FragmentHolder::Core`]: crate::FragmentHolder::Core
//! [`FragmentHolder::Subgroup`]: crate::FragmentHolder::Subgroup

use poot_tensor::float::{bf16_to_f32, f16_to_f32};

use super::{Cell, Fault, Lane, Scalar, Site, Value, Workgroup, element, put, statement_site};
use crate::{
    FragmentMajor, FragmentRole, FragmentTy, LaneMap, Local, Operand, Place, Ty, WmmaDtype, WmmaMat,
};

/// Workgroup-local tile address for [`Workgroup::wmma_load_lds`] and [`Workgroup::wmma_store_lds`].
pub(super) struct LdsTile<'a> {
    pub(super) array: u8,
    pub(super) base: &'a Operand,
    pub(super) major: FragmentMajor,
    pub(super) stride: u32,
}

/// One fragment's logical tile.
#[derive(Clone, Debug)]
pub(super) struct Tile {
    rows: usize,
    cols: usize,
    /// Row-major: the operand dtype's scalars in an `A` or `B` tile, `f32` in an accumulator.
    elements: Vec<Scalar>,
}

impl Tile {
    /// The element at `(row, col)`.
    fn at(&self, row: usize, col: usize) -> Result<Scalar, Fault> {
        (row < self.rows && col < self.cols)
            .then(|| self.elements[row * self.cols + col])
            .ok_or(Fault::IllTyped {
                invariant: "a fragment operand has the wrong extents",
            })
    }

    /// The `f32` value of the element at `(row, col)`.
    fn value_at(&self, row: usize, col: usize) -> Result<f32, Fault> {
        match self.at(row, col)? {
            Scalar::F16(v) | Scalar::BF16(v) | Scalar::F32(v) => Ok(v),
            _ => Err(Fault::IllTyped {
                invariant: "a float fragment holds floats",
            }),
        }
    }

    /// The `i32` value of the element at `(row, col)` (for `WmmaDtype::S8`).
    fn i32_at(&self, row: usize, col: usize) -> Result<i32, Fault> {
        match self.at(row, col)? {
            Scalar::I32(v) => Ok(v),
            _ => Err(Fault::IllTyped {
                invariant: "an S8 fragment holds i32 elements",
            }),
        }
    }
}

/// The tile extents the declared type of fragment local `ty` names, as host sizes.
fn extents(ty: &Ty) -> Result<(FragmentTy, usize, usize), Fault> {
    let Ty::Fragment(fragment) = ty else {
        return Err(Fault::IllTyped {
            invariant: "a fragment op names a fragment local",
        });
    };
    let (rows, cols) = fragment.extents();
    Ok((*fragment, rows as usize, cols as usize))
}

impl Workgroup<'_> {
    /// `WmmaZero`: every element of `dst` is `0` (`+0.0` for float fragments, `0i32` for `S8`).
    pub(super) fn wmma_zero(&self, lane: &mut Lane, dst: Local) -> Result<(), Fault> {
        let (fragment, rows, cols) = extents(self.body.local_ty(dst))?;
        let zero = match fragment.dtype {
            WmmaDtype::Bf16 | WmmaDtype::F16 => Scalar::F32(0.0),
            WmmaDtype::S8 => Scalar::I32(0),
        };
        let tile = Tile {
            rows,
            cols,
            elements: vec![zero; rows * cols],
        };
        lane.locals[dst.index as usize] = Some(Value::Fragment(tile));
        Ok(())
    }

    /// `WmmaPackS8`: collectively assemble a `16x16` signed-int8 matrix tile from each lane's packed
    /// `u32` (`s8x4`) words according to `layout` (`LaneMap::Rdna3` or `LaneMap::NvptxM16N8K16`).
    pub(super) fn wmma_pack_s8(
        &self,
        lanes: &mut [Lane],
        run: &[usize],
        which: WmmaMat,
        layout: LaneMap,
        words: &[Operand],
        dst: Local,
    ) -> Result<(), (u32, Site, Fault)> {
        let mut elements = vec![Scalar::I32(0); 16 * 16];
        let mut rdna3_lo_half: Vec<Vec<u32>> = if layout == LaneMap::Rdna3 {
            Vec::with_capacity(16)
        } else {
            Vec::new()
        };
        for (lane_in_sub, &id) in run.iter().enumerate() {
            let here = statement_site(&lanes[id]);
            let mut lane_words = Vec::with_capacity(words.len());
            for op in words {
                let s = self
                    .scalar_operand(&lanes[id], op)
                    .map_err(|f| (id as u32, here, f))?;
                let Scalar::U32(w) = s else {
                    return Err((
                        id as u32,
                        here,
                        Fault::IllTyped {
                            invariant: "WmmaPackS8 words must be U32",
                        },
                    ));
                };
                lane_words.push(w);
            }
            match layout {
                LaneMap::Rdna3 => {
                    // Wave32 RDNA3: lane `l` holds A row `l % 16` or B col `l % 16` across 4 u32 words
                    // (16 bytes along K); lanes 16..32 must replicate lanes 0..16 identically.
                    if lane_in_sub < 16 {
                        let rc = lane_in_sub;
                        for (w_idx, &word) in lane_words.iter().enumerate() {
                            for byte in 0..4 {
                                let k = w_idx * 4 + byte;
                                let v = ((word >> (byte * 8)) & 0xff) as i8;
                                let (row, col) = match which {
                                    WmmaMat::A => (rc, k),
                                    WmmaMat::B => (k, rc),
                                };
                                elements[row * 16 + col] = Scalar::I32(i32::from(v));
                            }
                        }
                        rdna3_lo_half.push(lane_words);
                    } else if rdna3_lo_half.get(lane_in_sub - 16) != Some(&lane_words) {
                        return Err((
                            id as u32,
                            here,
                            Fault::DivergentCollective {
                                invariant: "RDNA3 WmmaPackS8 lanes 16..32 must replicate lanes 0..16",
                            },
                        ));
                    }
                }
                LaneMap::NvptxM16N8K16 => {
                    // Paired NVPTX m16n8k16.row.col.s8: group = lane / 4 (0..8), tid = lane % 4 (0..4).
                    // Word 0 holds row/col `group`, word 1 holds row/col `group + 8`, each packing 4 bytes
                    // at `k = 4 * tid + byte`.
                    let group = lane_in_sub / 4;
                    let tid = lane_in_sub % 4;
                    for (half, &word) in lane_words.iter().enumerate() {
                        let rc = group + half * 8;
                        for byte in 0..4 {
                            let k = tid * 4 + byte;
                            let v = ((word >> (byte * 8)) & 0xff) as i8;
                            let (row, col) = match which {
                                WmmaMat::A => (rc, k),
                                WmmaMat::B => (k, rc),
                            };
                            elements[row * 16 + col] = Scalar::I32(i32::from(v));
                        }
                    }
                }
                LaneMap::CdnaMfma => {
                    // Wave64 CDNA MFMA 16x16x16: group = lane / 16 (0..4), rc = lane % 16 (0..16),
                    // 1 word of 4 signed bytes at k = 4 * group + byte.
                    let group = lane_in_sub / 16;
                    let rc = lane_in_sub % 16;
                    let word = lane_words[0];
                    for byte in 0..4 {
                        let k = group * 4 + byte;
                        let v = ((word >> (byte * 8)) & 0xff) as i8;
                        let (row, col) = match which {
                            WmmaMat::A => (rc, k),
                            WmmaMat::B => (k, rc),
                        };
                        elements[row * 16 + col] = Scalar::I32(i32::from(v));
                    }
                }
            }
        }
        let tile = Tile {
            rows: 16,
            cols: 16,
            elements,
        };
        for &id in run {
            lanes[id].locals[dst.index as usize] = Some(Value::Fragment(tile.clone()));
        }
        Ok(())
    }

    /// `WmmaLoad`: `dst` is the row-major tile whose first element `tile` names, its rows `stride` elements
    /// apart: an operand tile of the operand dtype (`u32` packed `s8x4` words for `S8`), or an accumulator tile.
    pub(super) fn wmma_load(
        &self,
        lane: &mut Lane,
        role: FragmentRole,
        tile: &Place,
        stride: u32,
        dst: Local,
    ) -> Result<(), Fault> {
        let (fragment, rows, cols) = extents(self.body.local_ty(dst))?;
        let start = self.tile_start(lane, tile)?;
        let mut elements = Vec::with_capacity(rows * cols);
        if matches!(role, FragmentRole::Matrix(_)) && fragment.dtype == WmmaDtype::S8 {
            // Packed `u32` words: 4 signed bytes per word along the row (cols / 4 words per row).
            for row in 0..rows {
                for word_col in 0..(cols / 4) {
                    let cell = tile_cell(start, row, word_col, stride)?;
                    let Scalar::U32(word) = self.load(lane, &cell)?.scalar()? else {
                        return Err(Fault::IllTyped {
                            invariant: "an S8 fragment matrix load reads U32 words",
                        });
                    };
                    for byte in 0..4 {
                        let v = ((word >> (byte * 8)) & 0xff) as i8;
                        elements.push(Scalar::I32(i32::from(v)));
                    }
                }
            }
        } else {
            for row in 0..rows {
                for col in 0..cols {
                    let cell = tile_cell(start, row, col, stride)?;
                    let element = self.load(lane, &cell)?.scalar()?;
                    let reads_role = match role {
                        FragmentRole::Matrix(_) => matches!(
                            (fragment.dtype, element),
                            (WmmaDtype::Bf16, Scalar::BF16(_)) | (WmmaDtype::F16, Scalar::F16(_))
                        ),
                        FragmentRole::Accumulator => match fragment.dtype {
                            WmmaDtype::Bf16 | WmmaDtype::F16 => matches!(element, Scalar::F32(_)),
                            WmmaDtype::S8 => matches!(element, Scalar::I32(_)),
                        },
                    };
                    if !reads_role {
                        return Err(Fault::IllTyped {
                            invariant: "a fragment load reads elements of its operand or accumulator dtype",
                        });
                    }
                    elements.push(element);
                }
            }
        }
        let tile = Tile {
            rows,
            cols,
            elements,
        };
        lane.locals[dst.index as usize] = Some(Value::Fragment(tile));
        Ok(())
    }

    /// `WmmaMma`: `dst = a * b + c`.
    pub(super) fn wmma_mma(
        &self,
        lane: &mut Lane,
        [a, b, c]: [Local; 3],
        dst: Local,
    ) -> Result<(), Fault> {
        let (fragment, rows, cols) = extents(self.body.local_ty(dst))?;
        let (_, _, reduced) = extents(self.body.local_ty(a))?;
        let (left, right) = (fragment_of(lane, a)?, fragment_of(lane, b)?);
        let accumulator = fragment_of(lane, c)?;
        let mut elements = Vec::with_capacity(rows * cols);
        match fragment.dtype {
            WmmaDtype::Bf16 | WmmaDtype::F16 => {
                for row in 0..rows {
                    for col in 0..cols {
                        let mut sum = accumulator.value_at(row, col)?;
                        for k in 0..reduced {
                            sum += left.value_at(row, k)? * right.value_at(k, col)?;
                        }
                        elements.push(Scalar::F32(sum));
                    }
                }
            }
            WmmaDtype::S8 => {
                for row in 0..rows {
                    for col in 0..cols {
                        let mut sum = accumulator.i32_at(row, col)?;
                        for k in 0..reduced {
                            sum = sum.wrapping_add(
                                left.i32_at(row, k)?.wrapping_mul(right.i32_at(k, col)?),
                            );
                        }
                        elements.push(Scalar::I32(sum));
                    }
                }
            }
        }
        let tile = Tile {
            rows,
            cols,
            elements,
        };
        lane.locals[dst.index as usize] = Some(Value::Fragment(tile));
        Ok(())
    }

    /// `WmmaStore`: the accumulator `src` to the row-major `f32` tile whose first element `tile` names, its
    /// rows `stride` elements apart.
    pub(super) fn wmma_store(
        &mut self,
        lane: &mut Lane,
        tile: &Place,
        stride: u32,
        src: Local,
    ) -> Result<(), Fault> {
        let start = self.tile_start(lane, tile)?;
        let source = fragment_of(lane, src)?.clone();
        for row in 0..source.rows {
            for col in 0..source.cols {
                let cell = tile_cell(start, row, col, stride)?;
                self.store(lane, &cell, Value::Scalar(source.at(row, col)?))?;
            }
        }
        Ok(())
    }

    /// `WmmaLoadLds`: load a logical fragment tile from workgroup-local `lds_tile` (`array`, `base`, `major`,
    /// `stride` elements between rows (`Row`) or columns (`Col`)). Supports both typed arrays
    /// (`F16`/`BF16`/`F32`) and packed `U32` word pools.
    pub(super) fn wmma_load_lds(
        &self,
        lane: &mut Lane,
        role: FragmentRole,
        lds_tile: LdsTile<'_>,
        dst: Local,
    ) -> Result<(), Fault> {
        let LdsTile {
            array,
            base,
            major,
            stride,
        } = lds_tile;
        let (fragment, rows, cols) = extents(self.body.local_ty(dst))?;
        let base_idx = self.index_operand(lane, base)?;
        let lds_ty = &self.body.workgroup_locals[array as usize].elem_ty;
        let lds = &self.lds[array as usize];
        let stride = stride as usize;
        let mut elements = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                let (outer, inner) = match major {
                    FragmentMajor::Row => (row, col),
                    FragmentMajor::Col => (col, row),
                };
                let scalar = match (role, lds_ty) {
                    (FragmentRole::Matrix(_), Ty::U32) => match fragment.dtype {
                        WmmaDtype::S8 => {
                            let word_idx = outer
                                .checked_mul(stride)
                                .and_then(|o| o.checked_add(inner / 4))
                                .and_then(|o| base_idx.checked_add(o))
                                .ok_or(Fault::IllTyped {
                                    invariant: "a fragment tile's index overflows",
                                })?;
                            let Scalar::U32(word) = element(lds, "workgroup array", word_idx)?
                            else {
                                return Err(Fault::IllTyped {
                                    invariant: "packed fragment LDS holds u32 words",
                                });
                            };
                            let byte = ((word >> ((inner & 3) * 8)) & 0xff) as i8;
                            Scalar::I32(i32::from(byte))
                        }
                        WmmaDtype::F16 | WmmaDtype::Bf16 => {
                            let word_idx = outer
                                .checked_mul(stride / 2)
                                .and_then(|o| o.checked_add(inner / 2))
                                .and_then(|o| base_idx.checked_add(o))
                                .ok_or(Fault::IllTyped {
                                    invariant: "a fragment tile's index overflows",
                                })?;
                            let Scalar::U32(word) = element(lds, "workgroup array", word_idx)?
                            else {
                                return Err(Fault::IllTyped {
                                    invariant: "packed fragment LDS holds u32 words",
                                });
                            };
                            let half_bits = ((word >> ((inner & 1) * 16)) & 0xffff) as u16;
                            match fragment.dtype {
                                WmmaDtype::F16 => Scalar::F16(f16_to_f32(half_bits)),
                                WmmaDtype::Bf16 => Scalar::BF16(bf16_to_f32(half_bits)),
                                WmmaDtype::S8 => unreachable!(),
                            }
                        }
                    },
                    (FragmentRole::Accumulator, Ty::U32) => {
                        let word_idx = outer
                            .checked_mul(stride)
                            .and_then(|o| o.checked_add(inner))
                            .and_then(|o| base_idx.checked_add(o))
                            .ok_or(Fault::IllTyped {
                                invariant: "a fragment tile's index overflows",
                            })?;
                        let Scalar::U32(word) = element(lds, "workgroup array", word_idx)? else {
                            return Err(Fault::IllTyped {
                                invariant: "aliased accumulator LDS holds u32 words",
                            });
                        };
                        match fragment.dtype {
                            WmmaDtype::S8 => Scalar::I32(word as i32),
                            WmmaDtype::F16 | WmmaDtype::Bf16 => Scalar::F32(f32::from_bits(word)),
                        }
                    }
                    _ => {
                        let elem_idx = outer
                            .checked_mul(stride)
                            .and_then(|o| o.checked_add(inner))
                            .and_then(|o| base_idx.checked_add(o))
                            .ok_or(Fault::IllTyped {
                                invariant: "a fragment tile's index overflows",
                            })?;
                        let value = element(lds, "workgroup array", elem_idx)?;
                        let reads_role = match role {
                            FragmentRole::Matrix(_) => matches!(
                                (fragment.dtype, value),
                                (WmmaDtype::Bf16, Scalar::BF16(_))
                                    | (WmmaDtype::F16, Scalar::F16(_))
                            ),
                            FragmentRole::Accumulator => match fragment.dtype {
                                WmmaDtype::F16 | WmmaDtype::Bf16 => matches!(value, Scalar::F32(_)),
                                WmmaDtype::S8 => matches!(value, Scalar::I32(_)),
                            },
                        };
                        if !reads_role {
                            return Err(Fault::IllTyped {
                                invariant: "a fragment LDS load reads elements of its operand dtype or accumulator scalar",
                            });
                        }
                        value
                    }
                };
                elements.push(scalar);
            }
        }
        lane.locals[dst.index as usize] = Some(Value::Fragment(Tile {
            rows,
            cols,
            elements,
        }));
        Ok(())
    }

    /// `WmmaStoreLds`: store the accumulator `src` to workgroup-local `lds_tile` (`F32`, `I32`, or aliased `U32`).
    pub(super) fn wmma_store_lds(
        &mut self,
        lane: &Lane,
        lds_tile: LdsTile<'_>,
        src: Local,
    ) -> Result<(), Fault> {
        let LdsTile {
            array,
            base,
            major,
            stride,
        } = lds_tile;
        let (fragment, _, _) = extents(self.body.local_ty(src))?;
        let base_idx = self.index_operand(lane, base)?;
        let lds_ty = self.body.workgroup_locals[array as usize].elem_ty.clone();
        let source = fragment_of(lane, src)?.clone();
        let stride = stride as usize;
        for row in 0..source.rows {
            for col in 0..source.cols {
                let (outer, inner) = match major {
                    FragmentMajor::Row => (row, col),
                    FragmentMajor::Col => (col, row),
                };
                let elem_idx = outer
                    .checked_mul(stride)
                    .and_then(|o| o.checked_add(inner))
                    .and_then(|o| base_idx.checked_add(o))
                    .ok_or(Fault::IllTyped {
                        invariant: "a fragment tile's index overflows",
                    })?;
                let scalar = match fragment.dtype {
                    WmmaDtype::S8 => {
                        let value = source.i32_at(row, col)?;
                        match lds_ty {
                            Ty::I32 => Scalar::I32(value),
                            Ty::U32 => Scalar::U32(value as u32),
                            _ => {
                                return Err(Fault::IllTyped {
                                    invariant: "an S8 fragment LDS store targets an i32 or u32 workgroup array",
                                });
                            }
                        }
                    }
                    WmmaDtype::F16 | WmmaDtype::Bf16 => {
                        let value = source.value_at(row, col)?;
                        match lds_ty {
                            Ty::F32 => Scalar::F32(value),
                            Ty::U32 => Scalar::U32(value.to_bits()),
                            _ => {
                                return Err(Fault::IllTyped {
                                    invariant: "a fragment LDS store targets an f32 or u32 workgroup array",
                                });
                            }
                        }
                    }
                };
                put(
                    &mut self.lds[array as usize],
                    "workgroup array",
                    elem_idx,
                    scalar,
                )?;
            }
        }
        Ok(())
    }

    /// `WmmaElemRead`: read one lane-owned accumulator element under `lane_map`.
    pub(super) fn wmma_elem_read(
        &self,
        lane: &mut Lane,
        src: Local,
        idx: u8,
        dst: Local,
        lane_map: LaneMap,
    ) -> Result<(), Fault> {
        let tile = fragment_of(lane, src)?;
        let (row, col) = accumulator_coord(lane.local_id[0], idx, lane_map)?;
        let scalar = tile.at(row, col)?;
        lane.locals[dst.index as usize] = Some(Value::Scalar(scalar));
        Ok(())
    }

    /// `WmmaElemWrite`: overwrite one lane-owned accumulator element under `lane_map`.
    pub(super) fn wmma_elem_write(
        &self,
        lane: &mut Lane,
        dst: Local,
        idx: u8,
        value: &Operand,
        lane_map: LaneMap,
    ) -> Result<(), Fault> {
        let scalar = self.scalar_operand(lane, value)?;
        let (row, col) = accumulator_coord(lane.local_id[0], idx, lane_map)?;
        let Some(Value::Fragment(tile)) = &mut lane.locals[dst.index as usize] else {
            return Err(Fault::Uninitialized {
                what: "fragment local",
                index: dst.index as usize,
            });
        };
        if row >= tile.rows || col >= tile.cols {
            return Err(Fault::IllTyped {
                invariant: "a fragment operand has the wrong extents",
            });
        }
        tile.elements[row * tile.cols + col] = scalar;
        Ok(())
    }

    /// The element a fragment op's `tile` place names, of a buffer or of a private array.
    pub(super) fn tile_start(&self, lane: &Lane, tile: &Place) -> Result<Cell, Fault> {
        match self.cell(lane, tile)? {
            Cell::Local(_) => Err(Fault::IllTyped {
                invariant: "a fragment tile is an element",
            }),
            start => Ok(start),
        }
    }
}

/// The element `(row, col)` of the tile starting at `start`.
fn tile_cell(start: Cell, row: usize, col: usize, stride: u32) -> Result<Cell, Fault> {
    let first = match start {
        Cell::Private { index, .. } | Cell::Buffer { index, .. } => index,
        Cell::Local(_) => {
            return Err(Fault::IllTyped {
                invariant: "a fragment tile is an element",
            });
        }
    };
    let index = row
        .checked_mul(stride as usize)
        .and_then(|offset| offset.checked_add(col))
        .and_then(|offset| offset.checked_add(first))
        .ok_or(Fault::IllTyped {
            invariant: "a fragment tile's index overflows",
        })?;
    Ok(match start {
        Cell::Private { local, .. } => Cell::Private { local, index },
        Cell::Buffer { param, .. } => Cell::Buffer { param, index },
        Cell::Local(local) => Cell::Local(local),
    })
}

/// Map `(local_x, idx)` to `(row, col)` of a 16x16 accumulator fragment under `lane_map`.
fn accumulator_coord(local_x: u32, idx: u8, lane_map: LaneMap) -> Result<(usize, usize), Fault> {
    let in_wave = local_x % lane_map.subgroup_lanes();
    let idx_u32 = u32::from(idx);
    if idx_u32 >= lane_map.accumulator_elements() {
        return Err(Fault::IllTyped {
            invariant: "accumulator element index exceeds the lane map's elements per lane",
        });
    }
    Ok(match lane_map {
        LaneMap::Rdna3 => {
            let (r, c) = crate::accumulator_map::position(in_wave, idx_u32);
            (r as usize, c as usize)
        }
        LaneMap::NvptxM16N8K16 => {
            let group = in_wave / 4;
            let tid = in_wave % 4;
            let half = idx_u32 / 4;
            let in_half = idx_u32 % 4;
            let r = group + (in_half / 2) * 8;
            let c = half * 8 + tid * 2 + (in_half % 2);
            (r as usize, c as usize)
        }
        LaneMap::CdnaMfma => {
            let group = in_wave / 16;
            let rc = in_wave % 16;
            ((4 * group + idx_u32) as usize, rc as usize)
        }
    })
}

/// The tile fragment local `local` of `lane` holds.
fn fragment_of(lane: &Lane, local: Local) -> Result<&Tile, Fault> {
    match &lane.locals[local.index as usize] {
        Some(Value::Fragment(tile)) => Ok(tile),
        Some(_) => Err(Fault::IllTyped {
            invariant: "a fragment local holds a fragment",
        }),
        None => Err(Fault::Uninitialized {
            what: "fragment local",
            index: local.index as usize,
        }),
    }
}

#[cfg(test)]
mod tests;
