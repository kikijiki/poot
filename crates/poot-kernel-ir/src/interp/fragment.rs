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

use super::{Cell, Fault, Lane, Scalar, Value, Workgroup, element, put};
use crate::{FragmentMajor, FragmentRole, FragmentTy, Local, Operand, Place, Ty, WmmaDtype};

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
                invariant: "a fragment holds floats",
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
    /// `WmmaZero`: every element of `dst` is `+0.0`.
    pub(super) fn wmma_zero(&self, lane: &mut Lane, dst: Local) -> Result<(), Fault> {
        let (_, rows, cols) = extents(self.body.local_ty(dst))?;
        let tile = Tile {
            rows,
            cols,
            elements: vec![Scalar::F32(0.0); rows * cols],
        };
        lane.locals[dst.index as usize] = Some(Value::Fragment(tile));
        Ok(())
    }

    /// `WmmaLoad`: `dst` is the row-major tile whose first element `tile` names, its rows `stride` elements
    /// apart: an operand tile of the operand dtype, or an `f32` accumulator tile.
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
        for row in 0..rows {
            for col in 0..cols {
                let cell = tile_cell(start, row, col, stride)?;
                let element = self.load(lane, &cell)?.scalar()?;
                let reads_role = match role {
                    FragmentRole::Matrix(_) => matches!(
                        (fragment.dtype, element),
                        (WmmaDtype::Bf16, Scalar::BF16(_)) | (WmmaDtype::F16, Scalar::F16(_))
                    ),
                    FragmentRole::Accumulator => matches!(element, Scalar::F32(_)),
                };
                if !reads_role {
                    return Err(Fault::IllTyped {
                        invariant: "a fragment load reads elements of its operand dtype, an accumulator load f32",
                    });
                }
                elements.push(element);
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
        let (_, rows, cols) = extents(self.body.local_ty(dst))?;
        let (_, _, reduced) = extents(self.body.local_ty(a))?;
        let (left, right) = (fragment_of(lane, a)?, fragment_of(lane, b)?);
        let accumulator = fragment_of(lane, c)?;
        let mut elements = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                let mut sum = accumulator.value_at(row, col)?;
                for k in 0..reduced {
                    sum += left.value_at(row, k)? * right.value_at(k, col)?;
                }
                elements.push(Scalar::F32(sum));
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
                    (FragmentRole::Matrix(_), Ty::U32) => {
                        let word_idx = outer
                            .checked_mul(stride / 2)
                            .and_then(|o| o.checked_add(inner / 2))
                            .and_then(|o| base_idx.checked_add(o))
                            .ok_or(Fault::IllTyped {
                                invariant: "a fragment tile's index overflows",
                            })?;
                        let Scalar::U32(word) = element(lds, "workgroup array", word_idx)? else {
                            return Err(Fault::IllTyped {
                                invariant: "packed fragment LDS holds u32 words",
                            });
                        };
                        let half_bits = ((word >> ((inner & 1) * 16)) & 0xffff) as u16;
                        match fragment.dtype {
                            WmmaDtype::F16 => Scalar::F16(f16_to_f32(half_bits)),
                            WmmaDtype::Bf16 => Scalar::BF16(bf16_to_f32(half_bits)),
                        }
                    }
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
                        Scalar::F32(f32::from_bits(word))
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
                            FragmentRole::Accumulator => matches!(value, Scalar::F32(_)),
                        };
                        if !reads_role {
                            return Err(Fault::IllTyped {
                                invariant: "a fragment LDS load reads elements of its operand dtype or f32",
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

    /// `WmmaStoreLds`: store the `f32` accumulator `src` to workgroup-local `lds_tile` (`F32` or aliased `U32`).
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
                let value = source.value_at(row, col)?;
                let scalar = match lds_ty {
                    Ty::F32 => Scalar::F32(value),
                    Ty::U32 => Scalar::U32(value.to_bits()),
                    _ => {
                        return Err(Fault::IllTyped {
                            invariant: "a fragment LDS store targets an f32 or u32 workgroup array",
                        });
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
