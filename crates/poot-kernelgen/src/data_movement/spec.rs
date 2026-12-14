//! What a data-movement request names: how the tensors are stored, and the index mapping from an output
//! element to the input element it copies.

use poot_kernel_ir::Ty;
use poot_target::DeviceCaps;

use crate::KernelGenError;
use crate::helpers::Layout;
use crate::request::Fold;

const G: &str = "data_movement";

/// How a tensor's logical elements sit in its buffer. Movement never decodes or re-encodes a payload:
/// every element moves as the bits its storage holds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LaneStorage {
    /// One logical element per buffer element. `carrier` is the buffer's element type (`F32`, `I32`, `F16`,
    /// `BF16`); a copy never converts, so a carrier names a bit width, not an interpretation.
    Elements {
        /// The buffer's element type.
        carrier: Ty,
    },
    /// `lane_bits`-wide lanes packed little-endian into `u32` words, element `c` of a row at bit
    /// `(c % lanes) * lane_bits` of word `c / lanes`, with every row (the last axis) padded to a whole
    /// word. The padding bits are unspecified, so a movement neither reads nor requires them.
    PackedRows {
        /// Width of one lane in bits: 8 or 16 (a 32-bit lane is one element, use `Elements`).
        lane_bits: u32,
    },
}

impl LaneStorage {
    /// The narrowest packed-row lane the generator writes: one byte (E4M3FN).
    pub const BYTE_LANES: LaneStorage = LaneStorage::PackedRows { lane_bits: 8 };

    /// Logical elements one buffer unit holds: a buffer element for [`LaneStorage::Elements`], a `u32` word for
    /// [`LaneStorage::PackedRows`]. The unit is what one thread owns, so two threads never write one word.
    pub(super) fn lanes(&self) -> usize {
        match self {
            LaneStorage::Elements { .. } => 1,
            LaneStorage::PackedRows { lane_bits } => (32 / lane_bits) as usize,
        }
    }

    /// The type of one buffer element, as a kernel parameter's slice element.
    pub(super) fn unit_ty(&self) -> Ty {
        match self {
            LaneStorage::Elements { carrier } => carrier.clone(),
            LaneStorage::PackedRows { .. } => Ty::U32,
        }
    }

    /// Buffer units a tensor of `shape` occupies.
    pub fn units(&self, shape: &[usize]) -> usize {
        match self {
            LaneStorage::Elements { .. } => shape.iter().product(),
            LaneStorage::PackedRows { .. } => {
                let (rows, row_len) = rows_of(shape);
                rows.saturating_mul(row_len.div_ceil(self.lanes()))
            }
        }
    }

    fn check(&self) -> Result<(), KernelGenError> {
        match self {
            LaneStorage::Elements { .. } => Ok(()),
            LaneStorage::PackedRows { lane_bits: 8 | 16 } => Ok(()),
            LaneStorage::PackedRows { lane_bits: 32 } => Err(KernelGenError::Unsupported {
                request: G,
                reason: "a 32-bit lane is one element: use LaneStorage::Elements",
            }),
            LaneStorage::PackedRows { .. } => Err(KernelGenError::Unsupported {
                request: G,
                reason: "packed-row lanes are 8 or 16 bits wide",
            }),
        }
    }
}

/// `shape` as `(rows, row_len)`: the last axis is the row, a scalar is one row of one element.
pub(super) fn rows_of(shape: &[usize]) -> (usize, usize) {
    match shape.split_last() {
        Some((&row_len, leading)) => (leading.iter().product(), row_len),
        None => (1, 1),
    }
}

/// Where a runtime or baked update slice starts along its axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum UpdateIndex {
    /// Baked into the body.
    Static(usize),
    /// Read from the first element of an `I32` index buffer, so one captured dispatch serves every
    /// position.
    Runtime,
}

/// A window of a scatter's source units one dispatch writes: the unit `offset` the window starts at and the
/// `threads` it launches. Consecutive windows cover every source unit once, so a wide scatter splits into
/// dispatches that each stay under a device's watchdog budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnitWindow {
    /// First output unit the window writes.
    pub offset: usize,
    /// Threads (one per unit) the window launches.
    pub threads: usize,
}

/// One input of a movement read through a layout: the logical `shape` it presents, the logical shape `source` of
/// the buffer that holds it, and the `from` layout that places each logical element in that buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MovementRead {
    /// The logical shape read.
    pub shape: Vec<usize>,
    /// The logical shape of the buffer read (a view's root; `shape` itself for a value that is no view).
    pub source: Vec<usize>,
    /// One stride per axis of `shape` and a flat offset, in the elements of `source`.
    pub from: Layout,
}

impl MovementRead {
    /// A value read row-major from its own buffer.
    pub fn contiguous(shape: Vec<usize>) -> Self {
        Self {
            from: Layout::contiguous(&shape),
            source: shape.clone(),
            shape,
        }
    }

    /// Whether the layout is the row-major default, which a body reads by the flat index alone.
    pub(crate) fn is_contiguous(&self) -> bool {
        self.from == Layout::contiguous(&self.shape)
    }

    /// The layout's checks against its source: one stride per axis, and every element inside the buffer.
    pub(super) fn validate(&self, what: &str) -> Result<(), KernelGenError> {
        if self.from.strides.len() != self.shape.len() {
            return Err(KernelGenError::CountMismatch {
                generator: G,
                what: format!("{what} layout strides"),
                expected: self.shape.len(),
                actual: self.from.strides.len(),
            });
        }
        let end = self.from.extent_end(&self.shape);
        let bound = self.source.iter().product::<usize>();
        if end > bound {
            return Err(KernelGenError::ExceedsBound {
                generator: G,
                what: format!("{what} layout extent"),
                value: end,
                bound,
            });
        }
        Ok(())
    }
}

/// The index mapping of one movement. The output shape is [`MovementSpec::out_shape`]; every input shape a
/// variant carries is the logical shape, whatever the storage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MovementOp {
    /// `out[i] = source[from(i)]`: every output element read through `from`, a [`Layout`] over the logical
    /// shape `source`. A transpose, a slice, a broadcast, a reshape of a view and any chain of them is one
    /// `Copy` whose layout is the chain's composition over the chain's root. A packed payload is read by its
    /// logical flat index in `source`, which is then the input itself (a packed value is never a view).
    Copy {
        /// The logical shape of the buffer read (the chain's root).
        source: Vec<usize>,
        /// Where each output element sits in `source`: one stride per output axis and a flat offset.
        from: Layout,
    },
    /// `out[.., g, ..] = in[.., index[g], ..]` along `axis`; `index` is an `I32` buffer of `index_numel`
    /// elements (a scalar index is 1).
    Gather {
        /// The input's logical shape.
        in_shape: Vec<usize>,
        /// The axis the index selects along.
        axis: usize,
        /// Elements in the `I32` index buffer (`1` for a scalar index).
        index_numel: usize,
    },
    /// The inputs joined along `axis`; their extents on it sum to `out_shape[axis]`.
    Concat {
        /// The axis the inputs are joined along.
        axis: usize,
        /// Each input in join order, read through its own layout.
        inputs: Vec<MovementRead>,
    },
    /// `out = operand` with `update` written at `[.., index..index + extent, ..]` on `axis`, where the
    /// operand has `out_shape` and the update has `update_shape`.
    UpdateSlice {
        /// The shape of the update tensor.
        update_shape: Vec<usize>,
        /// The axis the update is written along.
        axis: usize,
        /// Where the update starts on `axis`.
        index: UpdateIndex,
    },
    /// [`MovementOp::UpdateSlice`] written in place: the kernel's output buffer already holds the operand
    /// (a state donated to its update), so only the update and, for a runtime index, the `I32` index buffer
    /// are inputs. A thread owns one unit of the window the update covers and nothing outside it is read
    /// or written, so the launch is `O(update)`, not `O(out)`. Positions of the window past the end of
    /// `axis` (a runtime index too large) are not written, as the copy form keeps the operand there.
    WriteSlice {
        /// The shape of the update tensor.
        update_shape: Vec<usize>,
        /// The axis the update is written along.
        axis: usize,
        /// Where the update starts on `axis`.
        index: UpdateIndex,
    },
    /// [`MovementOp::ScatterRows`] in copy form: `out = base`, with `out[slots[t], ..] = src[t, ..]` for
    /// each source row `t` with `0 <= slots[t] < out_shape[0]` (distinct slots per `ForwardSlotMap`).
    /// Takes three inputs (`base`, `src`, `slots`) and writes `out`, for targets without in-place state
    /// donation (such as AIE regions).
    ScatterUpdate {
        /// The shape of the source rows' tensor (rows, then the trailing axes the output shares).
        src_shape: Vec<usize>,
    },
    /// `out[slots[t], ..] = src[t, ..]` for each source row `t` with `slots[t] >= 0`: the paged-KV append,
    /// written in place. The kernel's output buffer is the pool itself (it already holds the base), so only
    /// the `src` rows and the `I32` `slots` buffer of `src_shape[0]` entries are inputs; `out_shape` is the
    /// pool's. One thread owns one source unit, so the launch is `O(src)`, not `O(out)`. `window`
    /// restricts the dispatch to part of the source units. The slots must be distinct (the graph's
    /// `ForwardSlotMap`): two rows naming one slot race.
    ScatterRows {
        /// The shape of the source rows' tensor (rows, then the trailing axes the output shares).
        src_shape: Vec<usize>,
        /// When set, the dispatch writes only this window of the output's units.
        window: Option<UnitWindow>,
    },
}

impl MovementOp {
    /// Whether the kernel writes into an output buffer that already holds its base, launching over the
    /// units it writes rather than the whole output: [`MovementOp::ScatterRows`] and
    /// [`MovementOp::WriteSlice`].
    pub fn writes_in_place(&self) -> bool {
        matches!(
            self,
            MovementOp::ScatterRows { .. } | MovementOp::WriteSlice { .. }
        )
    }
}

/// How a 4-lane vectorized thread reads 4 consecutive output elements `[4g .. 4g + 4)` from a source
/// buffer through a [`Layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Vec4ReadMode {
    /// Source indices are `[s, s + 1, s + 2, s + 3]` with `s % 4 == 0`: one 16-byte `VectorLoad`.
    VectorLoad,
    /// All 4 lanes read the same source element `s` (inner-axis broadcast): one scalar load + `VectorSplat`.
    Splat,
}

/// Prove whether reading `out_shape` through `from` can safely execute 4 elements per thread.
///
/// Soundness:
/// - `VectorLoad`: finds the maximal contiguous unit-stride inner suffix `inner_prod` (ignoring unit
///   axes). When `inner_prod % 4 == 0`, `from.offset % 4 == 0`, and every outer non-unit axis stride is
///   a multiple of 4, any `4g` starts on a 4-element boundary inside that inner block, so `4g + 0..4`
///   map to `s + 0..4` with `s % 4 == 0` (16-byte aligned for 4-byte elements).
/// - `Splat`: finds the maximal trailing product `bcast_prod` of axes with unit extent or zero stride.
///   When `bcast_prod % 4 == 0`, `4g + 0..4` share identical coordinates on every non-zero-stride axis
///   and therefore read the same source element `s`.
pub(crate) fn layout_vec4_mode(out_shape: &[usize], from: &Layout) -> Option<Vec4ReadMode> {
    if from.strides.len() != out_shape.len() {
        return None;
    }
    let out_numel: usize = out_shape.iter().product();
    if out_numel < 4 || !out_numel.is_multiple_of(4) {
        return None;
    }
    // Check contiguous inner suffix for aligned VectorLoad.
    let mut inner_prod = 1usize;
    let mut split = out_shape.len();
    for d in (0..out_shape.len()).rev() {
        if out_shape[d] == 1 {
            split = d;
            continue;
        }
        if from.strides[d] == inner_prod {
            inner_prod *= out_shape[d];
            split = d;
        } else {
            break;
        }
    }
    let outer_aligned = (0..split).all(|d| out_shape[d] == 1 || from.strides[d].is_multiple_of(4));
    if inner_prod.is_multiple_of(4) && from.offset.is_multiple_of(4) && outer_aligned {
        return Some(Vec4ReadMode::VectorLoad);
    }
    // Check inner zero-stride broadcast suffix for scalar load + VectorSplat.
    let mut bcast_prod = 1usize;
    for d in (0..out_shape.len()).rev() {
        if out_shape[d] == 1 || from.strides[d] == 0 {
            bcast_prod *= out_shape[d];
        } else {
            break;
        }
    }
    if bcast_prod.is_multiple_of(4) {
        return Some(Vec4ReadMode::Splat);
    }
    None
}

/// A data-movement kernel: the storage its tensors share, the output shape, the index mapping and how the
/// launch folds past the device's x-grid cap. `fold.numel` is [`MovementSpec::threads`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MovementSpec {
    /// How every tensor of the movement is stored.
    pub storage: LaneStorage,
    /// The logical shape of the output.
    pub out_shape: Vec<usize>,
    /// The index mapping from output elements to input elements.
    pub op: MovementOp,
    /// How the launch folds past the device's x-grid cap; `fold.numel` is the thread count.
    pub fold: Fold,
    /// The element type of the values an update or a row scatter writes, when it is not the output's
    /// carrier: f32 values a two-byte buffer stores narrowed on the write (a narrow KV cache's new entries,
    /// POOT-1395). `None` when the written values are stored as they are.
    pub written: Option<Ty>,
    /// When true, each thread moves 4 contiguous aligned 32-bit elements via 128-bit `VectorLoad`/
    /// `VectorStore` (or scalar load + `VectorSplat` + `VectorStore` for an inner broadcast), and
    /// [`Self::threads`] is `units / 4`.
    pub vec4: bool,
}

impl MovementSpec {
    /// A request launched flat; [`Self::launched`] folds it onto a 2-D grid.
    pub fn new(storage: LaneStorage, out_shape: Vec<usize>, op: MovementOp) -> Self {
        let mut spec = Self {
            storage,
            out_shape,
            op,
            written: None,
            vec4: false,
            fold: Fold::flat(0),
        };
        spec.fold = Fold::flat(spec.threads());
        spec
    }

    /// Whether this movement has a proven-aligned 4-element vector lowering (`vec4`).
    pub fn supports_vec4(&self) -> bool {
        if self.written.is_some() {
            return false;
        }
        if !matches!(
            self.storage,
            LaneStorage::Elements {
                carrier: Ty::F32 | Ty::I32
            }
        ) {
            return false;
        }
        let units = self.storage.units(&self.out_shape);
        if units < 4 || !units.is_multiple_of(4) {
            return false;
        }
        match &self.op {
            MovementOp::Copy { from, .. } => layout_vec4_mode(&self.out_shape, from).is_some(),
            MovementOp::Gather { in_shape, axis, .. } => {
                *axis < in_shape.len()
                    && in_shape[*axis + 1..]
                        .iter()
                        .product::<usize>()
                        .is_multiple_of(4)
            }
            MovementOp::Concat { axis, inputs } => {
                if *axis >= self.out_shape.len() || inputs.is_empty() {
                    return false;
                }
                let inner: usize = self.out_shape[*axis + 1..].iter().product();
                let split_aligned = inner.is_multiple_of(4)
                    || (inner == 1 && inputs.iter().all(|inp| inp.shape[*axis].is_multiple_of(4)));
                split_aligned
                    && inputs.iter().all(|inp| {
                        layout_vec4_mode(&inp.shape, &inp.from) == Some(Vec4ReadMode::VectorLoad)
                    })
            }
            MovementOp::UpdateSlice { .. }
            | MovementOp::WriteSlice { .. }
            | MovementOp::ScatterUpdate { .. }
            | MovementOp::ScatterRows { .. } => false,
        }
    }

    /// Enable 4-element vectorization (`vec4`), updating `fold.numel` to the vector-group thread count.
    pub fn vectorized(mut self) -> Self {
        self.vec4 = true;
        self.fold = Fold::flat(self.threads());
        self
    }

    /// This request writing values of `written` that it stores converted to the output's carrier (an update or a
    /// row scatter of f32 values into a two-byte buffer).
    pub fn writing(mut self, written: Ty) -> Self {
        self.written = Some(written);
        self
    }

    /// This request launched for `caps` covering `elements` logical elements: on a 2-D grid of wide
    /// workgroups when `two_d`, else flat on the workgroup width chosen by [`Fold::new_for_elements`].
    pub fn launched_for_elements(
        mut self,
        elements: usize,
        two_d: bool,
        caps: &DeviceCaps,
    ) -> Self {
        self.fold = Fold::new_for_elements(elements, self.threads(), two_d, caps);
        self
    }

    /// This request launched for `caps`: on a 2-D grid of wide workgroups when `two_d`, else flat on the
    /// workgroup width chosen by [`Fold::new`].
    pub fn launched(mut self, two_d: bool, caps: &DeviceCaps) -> Self {
        let elements = self.storage.units(&self.out_shape);
        self.fold = Fold::new_for_elements(elements, self.threads(), two_d, caps);
        self
    }

    /// Threads the dispatch launches: one per output buffer unit (or one per 4-element vector group when
    /// `vec4` is set; one per source unit for [`MovementOp::ScatterRows`], one per window thread for a
    /// windowed scatter, one per unit of the written window for [`MovementOp::WriteSlice`]).
    pub fn threads(&self) -> usize {
        let units = match &self.op {
            MovementOp::ScatterRows {
                window: Some(window),
                ..
            } => window.threads,
            MovementOp::ScatterRows {
                src_shape,
                window: None,
            } => self.storage.units(src_shape),
            MovementOp::WriteSlice {
                update_shape, axis, ..
            } => self.write_window_units(update_shape, *axis),
            _ => self.storage.units(&self.out_shape),
        };
        if self.vec4 { units / 4 } else { units }
    }

    /// The output units an in-place update of `update_shape` along `axis` covers. Off the row axis of
    /// packed lanes the update's rows are whole output rows, so it covers its own units; along it, each
    /// output row covers [`Self::row_window_words`] words.
    fn write_window_units(&self, update_shape: &[usize], axis: usize) -> usize {
        if !self.updates_inside_words(axis) {
            return self.storage.units(update_shape);
        }
        let (rows, _) = rows_of(&self.out_shape);
        rows.saturating_mul(self.row_window_words(update_shape[axis]))
    }

    /// Whether an update along `axis` can start or end inside a buffer unit: along the row axis of packed
    /// lanes, where a word holds several positions of the axis.
    pub(super) fn updates_inside_words(&self, axis: usize) -> bool {
        matches!(self.storage, LaneStorage::PackedRows { .. }) && axis + 1 == self.out_shape.len()
    }

    /// The words of one output row an update of `extent` lanes along the row axis can touch: the window can
    /// start inside a word, so at most one word more than its lanes fill, and never more than the row holds.
    pub(super) fn row_window_words(&self, extent: usize) -> usize {
        let (_, row_len) = rows_of(&self.out_shape);
        let lanes = self.storage.lanes();
        (extent.div_ceil(lanes) + 1).min(row_len.div_ceil(lanes))
    }

    /// A packed payload moves by its logical flat index, so every input read of a packed movement is row-major.
    fn packed_reads_are_contiguous(&self, read: &MovementRead) -> Result<(), KernelGenError> {
        if matches!(self.storage, LaneStorage::PackedRows { .. }) && !read.is_contiguous() {
            return Err(KernelGenError::Unsupported {
                request: G,
                reason: "a packed payload is read by its logical flat index: only the contiguous \
                         layout is a packed read",
            });
        }
        Ok(())
    }

    /// The generator's own preconditions on the request, checked before a statement exists.
    pub(super) fn validate(&self) -> Result<(), KernelGenError> {
        self.storage.check()?;
        if let Some(written) = &self.written {
            let writes = matches!(
                self.op,
                MovementOp::UpdateSlice { .. }
                    | MovementOp::WriteSlice { .. }
                    | MovementOp::ScatterUpdate { .. }
                    | MovementOp::ScatterRows { .. }
            );
            let narrowing = *written == Ty::F32
                && matches!(
                    self.storage,
                    LaneStorage::Elements {
                        carrier: Ty::F16 | Ty::BF16
                    }
                );
            if !(writes && narrowing) {
                return Err(KernelGenError::Unsupported {
                    request: G,
                    reason: "only an update or a row scatter converts, and only f32 values into a \
                             two-byte element buffer",
                });
            }
        }
        if self.vec4 && !self.supports_vec4() {
            return Err(KernelGenError::Unsupported {
                request: G,
                reason: "vec4 movement requires 32-bit element storage, no conversion, and a 4-element aligned layout",
            });
        }
        if self.fold.numel != self.threads() {
            return Err(KernelGenError::NotEqualTo {
                generator: G,
                dim: "fold.numel".to_string(),
                value: self.fold.numel,
                expected: self.threads(),
            });
        }
        if let Some(axis) = self.out_shape.iter().position(|&extent| extent == 0) {
            return Err(KernelGenError::BelowMinimum {
                generator: G,
                what: format!("out_shape[{axis}]"),
                value: 0,
                min: 1,
            });
        }
        let rank = self.out_shape.len();
        let same_rank = |what: &str, shape: &[usize]| {
            if shape.len() == rank {
                return Ok(());
            }
            Err(KernelGenError::CountMismatch {
                generator: G,
                what: format!("{what} rank"),
                expected: rank,
                actual: shape.len(),
            })
        };
        let axis_in_range = |axis: usize, rank: usize| {
            if axis < rank {
                return Ok(());
            }
            Err(KernelGenError::AxisOutOfRange {
                generator: G,
                axis,
                rank,
            })
        };
        let nonempty = |what: &str, shape: &[usize]| match shape.iter().position(|&e| e == 0) {
            Some(axis) => Err(KernelGenError::BelowMinimum {
                generator: G,
                what: format!("{what}[{axis}]"),
                value: 0,
                min: 1,
            }),
            None => Ok(()),
        };
        match &self.op {
            MovementOp::Copy { source, from } => {
                nonempty("source", source)?;
                MovementRead {
                    shape: self.out_shape.clone(),
                    source: source.clone(),
                    from: from.clone(),
                }
                .validate("copy")
            }
            MovementOp::Gather {
                in_shape,
                axis,
                index_numel,
            } => {
                nonempty("in_shape", in_shape)?;
                axis_in_range(*axis, in_shape.len())?;
                if *index_numel == 0 {
                    return Err(KernelGenError::BelowMinimum {
                        generator: G,
                        what: "index_numel".to_string(),
                        value: 0,
                        min: 1,
                    });
                }
                Ok(())
            }
            MovementOp::Concat { axis, inputs } => {
                axis_in_range(*axis, rank)?;
                // One input is a copy, the degenerate concat.
                if inputs.is_empty() {
                    return Err(KernelGenError::BelowMinimum {
                        generator: G,
                        what: "concat inputs".to_string(),
                        value: 0,
                        min: 1,
                    });
                }
                let mut total = 0;
                for input in inputs {
                    let shape = &input.shape;
                    same_rank("concat input", shape)?;
                    nonempty("concat input", shape)?;
                    nonempty("concat input source", &input.source)?;
                    self.packed_reads_are_contiguous(input)?;
                    input.validate("concat input")?;
                    for d in (0..rank).filter(|&d| d != *axis) {
                        if shape[d] != self.out_shape[d] {
                            return Err(KernelGenError::ShapeMismatch {
                                generator: G,
                                what: format!("concat input off axis {axis}"),
                                a: shape.clone(),
                                b: self.out_shape.clone(),
                            });
                        }
                    }
                    total += shape[*axis];
                }
                if total != self.out_shape[*axis] {
                    return Err(KernelGenError::NotEqualTo {
                        generator: G,
                        dim: format!("concat extents on axis {axis}"),
                        value: total,
                        expected: self.out_shape[*axis],
                    });
                }
                Ok(())
            }
            MovementOp::UpdateSlice {
                update_shape,
                axis,
                index,
            }
            | MovementOp::WriteSlice {
                update_shape,
                axis,
                index,
            } => {
                same_rank("update_shape", update_shape)?;
                nonempty("update_shape", update_shape)?;
                axis_in_range(*axis, rank)?;
                let extent = update_shape[*axis];
                if extent > self.out_shape[*axis] {
                    return Err(KernelGenError::ExceedsBound {
                        generator: G,
                        what: "update extent".to_string(),
                        value: extent,
                        bound: self.out_shape[*axis],
                    });
                }
                if (0..rank).any(|d| d != *axis && update_shape[d] != self.out_shape[d]) {
                    return Err(KernelGenError::ShapeMismatch {
                        generator: G,
                        what: format!("update off axis {axis}"),
                        a: update_shape.clone(),
                        b: self.out_shape.clone(),
                    });
                }
                match index {
                    UpdateIndex::Static(start) => {
                        let end = start.saturating_add(extent);
                        if end > self.out_shape[*axis] {
                            return Err(KernelGenError::ExceedsBound {
                                generator: G,
                                what: "update end".to_string(),
                                value: end,
                                bound: self.out_shape[*axis],
                            });
                        }
                        Ok(())
                    }
                    UpdateIndex::Runtime => Ok(()),
                }
            }
            MovementOp::ScatterUpdate { src_shape } => {
                same_rank("src_shape", src_shape)?;
                nonempty("src_shape", src_shape)?;
                if matches!(self.storage, LaneStorage::PackedRows { .. }) {
                    return Err(KernelGenError::Unsupported {
                        request: G,
                        reason: "copy-form scatter update supports element storage only",
                    });
                }
                if rank == 0 || src_shape[1..] != self.out_shape[1..] {
                    return Err(KernelGenError::ShapeMismatch {
                        generator: G,
                        what: "scatter source off axis 0".to_string(),
                        a: src_shape.clone(),
                        b: self.out_shape.clone(),
                    });
                }
                Ok(())
            }
            MovementOp::ScatterRows { src_shape, window } => {
                same_rank("src_shape", src_shape)?;
                nonempty("src_shape", src_shape)?;
                // A thread copies one whole unit to the same offset of the named slot, which only holds
                // when a slot is a whole number of units. Packed lanes share a word along the last axis,
                // so a rank-1 pool (one lane per slot) has no such unit.
                if matches!(self.storage, LaneStorage::PackedRows { .. }) && rank == 1 {
                    return Err(KernelGenError::Unsupported {
                        request: G,
                        reason: "a packed row scatter writes whole words, so a rank-1 pool (one lane per slot) has no unit to copy",
                    });
                }
                if rank == 0 || src_shape[1..] != self.out_shape[1..] {
                    return Err(KernelGenError::ShapeMismatch {
                        generator: G,
                        what: "scatter source off axis 0".to_string(),
                        a: src_shape.clone(),
                        b: self.out_shape.clone(),
                    });
                }
                let units = self.storage.units(src_shape);
                if let Some(window) = window
                    && window.offset >= units
                {
                    return Err(KernelGenError::ExceedsBound {
                        generator: G,
                        what: "scatter window offset".to_string(),
                        value: window.offset,
                        bound: units,
                    });
                }
                Ok(())
            }
        }
    }
}
