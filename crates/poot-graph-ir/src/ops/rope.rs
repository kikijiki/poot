use super::{Builder, BuilderError, ElementwiseBinOp, ElementwiseUnOp, Requirement, Traced};

/// RoPE (non-interleaved half-split) on a per-head tensor `x[.., D]`. cos/sin are `[max_pos, D]`
/// constants; the row at `pos` is gathered (the only per-token input here).
pub fn rope(
    b: &Builder,
    x: Traced,
    cos_table: Traced,
    sin_table: Traced,
    pos: Traced,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(x)?.shape;
    let d = super::last_axis("rope", &shape)?;
    let last = shape.len() - 1;
    // Rotary width = cos/sin table width. Equals head_dim for every arch except phi3's partial rotary,
    // where only the leading `rot` dims rotate and `[rot, d)` passes through (see rope_partial).
    let rot = super::last_axis("rope", &b.aval(cos_table)?.shape)?;
    let cos = b.gather_scalar(cos_table, 0, pos)?; // [rot]
    let sin = b.gather_scalar(sin_table, 0, pos)?; // [rot]
    rope_partial(b, x, cos, sin, d, rot, last)
}

/// The shared rope core: apply (already-position-selected) `cos`/`sin` of width `rot` to `x`'s leading
/// `rot` dims via the half-split rotate, passing `[rot, d)` through unrotated. `rot == d` is the common
/// full-rotary case (no passthrough). `last` is x's last axis. cos/sin must broadcast against x[.., 0:rot].
///
/// The one rope definition (Card 556): [`rope`], [`rope_batched`], [`rope_prefill`] and, through
/// [`rope_sectioned_partial`], the sectioned variants all end here, and it is the decomposition of
/// `OpKind::Rope { rot }` (`crate::decompose`), so the half-split pairing is stated once.
#[cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        unreachable_pub,
        reason = "ADR-0113: rope_partial is re-exported under test-support while rope calls it internally"
    )
)]
pub fn rope_partial(
    b: &Builder,
    x: Traced,
    cos: Traced,
    sin: Traced,
    d: usize,
    rot: usize,
    last: usize,
) -> Result<Traced, BuilderError> {
    let half = rot / 2;
    let xr = if rot < d {
        b.slice(x, last, 0, rot)?
    } else {
        x
    };
    let x1 = b.slice(xr, last, 0, half)?;
    let x2 = b.slice(xr, last, half, rot)?;
    let neg_x2 = b.unary(ElementwiseUnOp::Neg, x2)?;
    let rh = b.concat(last, &[neg_x2, x1])?; // rotate_half
    let xc = b.binary(ElementwiseBinOp::Mul, xr, cos)?;
    let rs = b.binary(ElementwiseBinOp::Mul, rh, sin)?;
    let out = b.binary(ElementwiseBinOp::Add, xc, rs)?;
    if rot < d {
        let xp = b.slice(x, last, rot, d)?; // pass-through dims
        b.concat(last, &[out, xp])
    } else {
        Ok(out)
    }
}

/// Batched-decode RoPE: like [`rope`] but `pos` is a `[B]` vector (one position per batch row) and `x` is
/// `[B, H, 1, D]`. The cos/sin gather by a `[B]` index yields `[B, D]`, reshaped to `[B, 1, 1, D]` to
/// broadcast over the head and query axes. Same primitives as [`rope`].
#[cfg(any(test, feature = "test-support"))]
pub fn rope_batched(
    b: &Builder,
    x: Traced,
    cos_table: Traced,
    sin_table: Traced,
    pos: Traced,
    batch: usize,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(x)?.shape;
    let d = super::last_axis("rope", &shape)?;
    let last = shape.len() - 1;
    let rot = super::last_axis("rope", &b.aval(cos_table)?.shape)?;
    let cos = b.gather(cos_table, 0, pos)?; // [B, rot]
    let sin = b.gather(sin_table, 0, pos)?; // [B, rot]
    let cos = b.reshape(cos, vec![batch, 1, 1, rot])?;
    let sin = b.reshape(sin, vec![batch, 1, 1, rot])?;
    rope_partial(b, x, cos, sin, d, rot, last)
}

/// Batched-decode sectioned ("mRoPE") RoPE: the `[B,H,1,D]` counterpart to [`rope_sectioned`].
/// Each entry in `pos` is one section's `[B]` position vector, reshaped to `[B,1,1]` so the shared
/// composition's gathers produce `[B,1,1,rot]` rows that broadcast over the head axis. The section
/// math stays in [`rope_sectioned`].
#[cfg(any(test, feature = "test-support"))]
pub fn rope_sectioned_batched(
    b: &Builder,
    x: Traced,
    cos_table: Traced,
    sin_table: Traced,
    pos: &[Traced],
    sections: &[usize],
    batch: usize,
) -> Result<Traced, BuilderError> {
    let pos = pos
        .iter()
        .map(|&position| b.reshape(position, vec![batch, 1, 1]))
        .collect::<Result<Vec<Traced>, _>>()?;
    rope_sectioned(b, x, cos_table, sin_table, &pos, sections)
}

/// Sectioned ("mRoPE") RoPE on a per-head tensor `x[.., D]`, generalizing [`rope`] from one shared
/// position id to `sections.len()` independent ones (Qwen2-VL/2.5-VL temporal/height/width position
/// ids; spec 267). `cos_table`/`sin_table` are the same `[max_pos, rot]` tables `rope` uses (one
/// `inv_freq` for all sections); only the gathered position id differs per section. `sections`
/// partitions the half-dim frequency axis `[0, rot/2)` into contiguous groups (must sum to `rot/2`);
/// `pos[j]` is section `j`'s per-token position id, one `Traced` per section
/// (`pos.len() == sections.len()`): a scalar for decode (as in `rope`) or a vector for a whole
/// sequence. Unlike `rope_prefill`'s implicit `0..L`, mRoPE height/width ids are not contiguous
/// within an image grid, so they are passed explicitly. All positions equal reduces bit-exactly to
/// `rope`/`rope_prefill` (see [`rope_sectioned_partial`]).
pub fn rope_sectioned(
    b: &Builder,
    x: Traced,
    cos_table: Traced,
    sin_table: Traced,
    pos: &[Traced],
    sections: &[usize],
) -> Result<Traced, BuilderError> {
    if pos.len() != sections.len() {
        return Err(BuilderError::Requirement {
            operation: "rope_sectioned",
            requirement: Requirement::SectionCount {
                expected: sections.len(),
                found: pos.len(),
            },
        });
    }
    let shape = b.aval(x)?.shape;
    let d = super::last_axis("rope", &shape)?;
    let last = shape.len() - 1;
    let rot = super::last_axis("rope", &b.aval(cos_table)?.shape)?;
    // Refused before any section is gathered: the widths are a property of the parameters alone.
    let total: usize = sections.iter().sum();
    if total != rot / 2 {
        return Err(BuilderError::Requirement {
            operation: "rope_sectioned_partial",
            requirement: Requirement::SectionWidths {
                expected: rot / 2,
                found: total,
            },
        });
    }
    let cos_secs = pos
        .iter()
        .map(|&p| b.gather(cos_table, 0, p))
        .collect::<Result<Vec<Traced>, _>>()?;
    let sin_secs = pos
        .iter()
        .map(|&p| b.gather(sin_table, 0, p))
        .collect::<Result<Vec<Traced>, _>>()?;
    rope_sectioned_partial(
        b,
        x,
        SectionRows {
            cos: &cos_secs,
            sin: &sin_secs,
        },
        SectionedRope {
            sections,
            width: d,
            rot,
            last_axis: last,
        },
    )
}

/// One position-selected cos row and sin row per section, each at full rotated width.
#[derive(Clone, Copy)]
pub struct SectionRows<'a> {
    /// The cos row of each section.
    pub cos: &'a [Traced],
    /// The sin row of each section.
    pub sin: &'a [Traced],
}

/// The geometry of a sectioned rotation.
#[derive(Clone, Copy)]
pub struct SectionedRope<'a> {
    /// The widths of the contiguous sections of the half-dim frequency axis; they sum to `rot / 2`.
    pub sections: &'a [usize],
    /// The width of the rotated tensor's last axis.
    pub width: usize,
    /// The leading channels of that axis which are rotated.
    pub rot: usize,
    /// The index of that axis.
    pub last_axis: usize,
}

/// The sectioned-rope core: reassemble one `rot`-wide cos/sin row from `sections.len()` independently
/// gathered rows (`cos_secs[j]`/`sin_secs[j]`, each position-selected for section `j` at full `rot`
/// width), then hand off to [`rope_partial`]. Section `j` covering half-dim columns
/// `[start_j, start_j+w_j)` contributes `cos_secs[j]`'s columns at `[start_j, start_j+w_j)` (first
/// half) and `[half+start_j, half+start_j+w_j)` (the mirrored second half). Concatenating all
/// first-half slices then all second-half slices in section order restores the original column order.
///
/// If every `cos_secs[j]` is the same row (all position ids equal), the slices partition `[0, half)`
/// and `[half, rot)` exactly once with no arithmetic, so the row is reconstructed bit-exactly and the
/// result matches [`rope`]/[`rope_prefill`].
pub(super) fn rope_sectioned_partial(
    b: &Builder,
    x: Traced,
    rows: SectionRows<'_>,
    geometry: SectionedRope<'_>,
) -> Result<Traced, BuilderError> {
    let SectionRows {
        cos: cos_secs,
        sin: sin_secs,
    } = rows;
    let SectionedRope {
        sections,
        width: d,
        rot,
        last_axis: last,
    } = geometry;
    for found in [cos_secs.len(), sin_secs.len()] {
        if found != sections.len() {
            return Err(BuilderError::Requirement {
                operation: "rope_sectioned_partial",
                requirement: Requirement::SectionCount {
                    expected: sections.len(),
                    found,
                },
            });
        }
    }
    let half = rot / 2;
    let total: usize = sections.iter().sum();
    if total != half {
        return Err(BuilderError::Requirement {
            operation: "rope_sectioned_partial",
            requirement: Requirement::SectionWidths {
                expected: half,
                found: total,
            },
        });
    }
    let (Some(&cos_first_row), Some(&sin_first_row)) = (cos_secs.first(), sin_secs.first()) else {
        return Err(BuilderError::Requirement {
            operation: "rope_sectioned_partial",
            requirement: Requirement::SectionCount {
                expected: 1,
                found: 0,
            },
        });
    };
    let cos_last = b.aval(cos_first_row)?.shape.len() - 1;
    let sin_last = b.aval(sin_first_row)?.shape.len() - 1;

    let mut cos_first = Vec::with_capacity(sections.len());
    let mut cos_second = Vec::with_capacity(sections.len());
    let mut sin_first = Vec::with_capacity(sections.len());
    let mut sin_second = Vec::with_capacity(sections.len());
    let mut start = 0;
    for (j, &w) in sections.iter().enumerate() {
        cos_first.push(b.slice(cos_secs[j], cos_last, start, start + w)?);
        cos_second.push(b.slice(cos_secs[j], cos_last, half + start, half + start + w)?);
        sin_first.push(b.slice(sin_secs[j], sin_last, start, start + w)?);
        sin_second.push(b.slice(sin_secs[j], sin_last, half + start, half + start + w)?);
        start += w;
    }
    cos_first.extend(cos_second);
    sin_first.extend(sin_second);
    let cos = b.concat(cos_last, &cos_first)?;
    let sin = b.concat(sin_last, &sin_first)?;
    rope_partial(b, x, cos, sin, d, rot, last)
}

/// Interleaved sectioned ("IMRoPE") RoPE on a per-head tensor `x[.., D]` (Qwen3-VL / Qwen4Exp):
/// the three axes `[temporal, height, width]` interleave in frequency pairs `(T, H, W, T, H, W, ...)`
/// across the leading `3 * min(sections)` pairs, with each remaining pair `j` taking axis 1 if
/// `j % 3 == 1 && j < 3 * sections[1]`, axis 2 if `j % 3 == 2 && j < 3 * sections[2]`, else axis 0.
/// Matches `llama.cpp`'s `GGML_ROPE_TYPE_IMROPE` and HF's `apply_interleaved_mrope`.
pub fn rope_sectioned_interleaved(
    b: &Builder,
    x: Traced,
    cos_table: Traced,
    sin_table: Traced,
    pos: &[Traced],
    sections: &[usize; 3],
) -> Result<Traced, BuilderError> {
    if pos.len() != 3 {
        return Err(BuilderError::Requirement {
            operation: "rope_sectioned_interleaved",
            requirement: Requirement::SectionCount {
                expected: 3,
                found: pos.len(),
            },
        });
    }
    let shape = b.aval(x)?.shape;
    let d = super::last_axis("rope", &shape)?;
    let last = shape.len() - 1;
    let rot = super::last_axis("rope", &b.aval(cos_table)?.shape)?;
    let total: usize = sections.iter().sum();
    if total != rot / 2 {
        return Err(BuilderError::Requirement {
            operation: "rope_sectioned_interleaved",
            requirement: Requirement::SectionWidths {
                expected: rot / 2,
                found: total,
            },
        });
    }
    let cos_secs = pos
        .iter()
        .map(|&p| b.gather(cos_table, 0, p))
        .collect::<Result<Vec<Traced>, _>>()?;
    let sin_secs = pos
        .iter()
        .map(|&p| b.gather(sin_table, 0, p))
        .collect::<Result<Vec<Traced>, _>>()?;
    let half = rot / 2;
    let cos = assemble_interleaved_rows(b, &cos_secs, sections, half)?;
    let sin = assemble_interleaved_rows(b, &sin_secs, sections, half)?;
    rope_partial(b, x, cos, sin, d, rot, last)
}

/// Assemble one `[.., 2 * half]` cos or sin tensor from three `[.., 2 * half]` per-axis rows in
/// interleaved `(T, H, W, ...)` pair order, mirrored identically across the two halves.
fn assemble_interleaved_rows(
    b: &Builder,
    secs: &[Traced],
    sections: &[usize; 3],
    half: usize,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(secs[0])?.shape;
    let last = shape.len() - 1;
    let triples = sections[0].min(sections[1]).min(sections[2]);
    let prefix = 3 * triples;
    let half_parts = |offset: usize| -> Result<Vec<Traced>, BuilderError> {
        let mut parts = Vec::new();
        if triples > 0 {
            let mut triple_shape = shape[..last].to_vec();
            triple_shape.extend([triples, 3]);
            let mut flat_shape = shape[..last].to_vec();
            flat_shape.push(prefix);
            let cols: Vec<Traced> = (0..3)
                .map(|axis| {
                    let sliced = b.slice(secs[axis], last, offset, offset + prefix)?;
                    let reshaped = b.reshape(sliced, triple_shape.clone())?;
                    b.slice(reshaped, last + 1, axis, axis + 1)
                })
                .collect::<Result<_, _>>()?;
            let joined = b.concat(last + 1, &cols)?;
            parts.push(b.reshape(joined, flat_shape)?);
        }
        for j in prefix..half {
            let axis = if j % 3 == 1 && j < 3 * sections[1] {
                1
            } else if j % 3 == 2 && j < 3 * sections[2] {
                2
            } else {
                0
            };
            parts.push(b.slice(secs[axis], last, offset + j, offset + j + 1)?);
        }
        Ok(parts)
    };
    let mut all = half_parts(0)?;
    all.extend(half_parts(half)?);
    b.concat(last, &all)
}
