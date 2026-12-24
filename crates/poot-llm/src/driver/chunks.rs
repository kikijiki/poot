//! The exact prefill chunk plan (Card 734).
//!
//! Alignment is semantic, not a size cap: every prefill piece starts at and is sized in multiples of the
//! model's `prefill_granule`, and a tail below one granule runs as decode steps. The plan emits full
//! `prefill_chunk` pieces, then decomposes the remaining whole granules into descending powers of two,
//! so for one immutable scope (and one capacity, row count, layout and head) the prefill token sizes the
//! driver ever asks for are the full chunk plus the power-of-two multiples of the granule not above it:
//! a finite, enumerable set ([`admitted_pieces`]). The chunk is also bounded by the caller's
//! `max_tokens` independently of alignment: an aligned chunk above the limit is refused.
//!
//! Under a width split ([`Placement::ByStepWidth`](super::Placement)) the wide device never picks: of the
//! prompt segment that ends in a pick, it takes only whole granules before the last token, and the narrow
//! device runs the rest, that token among it, and picks.
//!
//! The wide device is fed only the widths its target declares ([`poot_graph_plan::Target::step_widths`]): a
//! device whose region artifacts have static shapes compiles one per width and refuses any other. One that
//! declares none is fed the policy's own sizes from the split's width up. A prompt then runs as the largest of
//! those widths that fit, a tail the declared widths do not reach is padded up to the smallest of them, and
//! what is left runs as the narrow device's own pieces, below the split. A tail is padded only where both the
//! model's state and the KV layout take padding: a recurrent state folds a pad token in, and a contiguous
//! cache writes a left-padded row's real tokens late. Elsewhere the tail is not padded and runs as the narrow
//! device's own pieces too. The driver names no width itself.

use std::num::NonZeroUsize;

use poot_models::model::LogitRows;
use poot_target::StepWidths;

use crate::driver::error::InvalidOptions;
use crate::driver::placement::runs_wide;

/// One step of a prompt's plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Piece {
    /// A prefill step over this many prompt tokens.
    Prefill(NonZeroUsize),
    /// One prompt token below the granule, run as a decode step.
    Decode,
}

/// What a width split feeds its two devices.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SplitFeed {
    /// The fewest tokens per row of a step the wide device runs.
    from: NonZeroUsize,
    /// Every width the wide device's target declares, rows times tokens of one entry; `None` for one that
    /// runs a step of any width.
    declared: Option<StepWidths>,
    /// The widths the driver feeds the wide device one row at a time, ascending: the declared ones, or the
    /// policy's own sizes where none is declared, each at least `from`, within the chunk and the trace limit,
    /// and a multiple of the granule.
    widths: Vec<NonZeroUsize>,
    /// Whether the model's state takes padding: attention masks it out, a recurrent state folds it in.
    state_pads: bool,
    /// Whether the KV layout takes padding. A paged step writes no slot for a pad token; a contiguous cache
    /// writes the step's window consecutively from the row's first position, so a left-padded row would land
    /// its real tokens late. Known when the layout is admitted ([`ChunkPolicy::for_layout`]).
    layout_pads: bool,
    /// The largest piece the narrow device runs: below `from`, within the chunk, a multiple of the granule;
    /// `None` when the granule leaves none, so the narrow device runs single tokens only.
    narrow_chunk: Option<NonZeroUsize>,
}

/// The validated chunking of a prompt: `chunk` is a multiple of `granule` and not above `max_tokens`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChunkPolicy {
    chunk: NonZeroUsize,
    granule: NonZeroUsize,
    /// What a width split feeds its two devices; `None` for every other placement.
    wide: Option<SplitFeed>,
    /// Whether multi-token prefill steps (`width > 1`, `LogitRows::Last`, outside a wide device's
    /// declared `StepWidths`) prepare and execute one row at a time (`rows == 1`).
    single_row_prefill: bool,
}

impl ChunkPolicy {
    pub(crate) fn new(
        chunk: NonZeroUsize,
        granule: NonZeroUsize,
        max_tokens: NonZeroUsize,
    ) -> Result<Self, InvalidOptions> {
        if !chunk.get().is_multiple_of(granule.get()) {
            return Err(InvalidOptions::ChunkNotGranuleAligned {
                chunk: chunk.get(),
                granule: granule.get(),
            });
        }
        if chunk > max_tokens {
            return Err(InvalidOptions::ChunkAboveTraceLimit {
                chunk: chunk.get(),
                max_tokens: max_tokens.get(),
            });
        }
        Ok(Self {
            chunk,
            granule,
            wide: None,
            single_row_prefill: false,
        })
    }

    /// Enable or disable single-row multi-token prefill preparation and execution.
    #[must_use]
    pub(crate) fn with_single_row_prefill(mut self, on: bool) -> Self {
        self.single_row_prefill = on;
        self
    }

    /// Whether single-row multi-token prefill is enabled on this policy.
    pub(crate) fn is_single_row_prefill(&self) -> bool {
        self.single_row_prefill
    }

    /// This policy under a width split that sends steps of at least `from` tokens to a device whose target
    /// declares `declared` ([`poot_graph_plan::Target::step_widths`]): `None` declares no width, so that
    /// device runs a step of any width and is fed the policy's own sizes from `from` up. With declared widths,
    /// `state_pads` says whether the model's state takes a padded tail; whether the layout does is known later
    /// ([`Self::for_layout`]), and the two together decide ([`Self::pads`]).
    ///
    /// # Errors
    ///
    /// [`InvalidOptions::NoStepWidth`] when the device declares widths and none is one the driver can feed.
    pub(crate) fn split(
        self,
        from: NonZeroUsize,
        declared: Option<StepWidths>,
        state_pads: bool,
        max_tokens: NonZeroUsize,
    ) -> Result<Self, InvalidOptions> {
        let granule = self.granule.get();
        let feedable = |width: usize| {
            width >= from.get()
                && width <= self.chunk.get()
                && width <= max_tokens.get()
                && width.is_multiple_of(granule)
        };
        let widths: Vec<NonZeroUsize> = match declared {
            Some(declared) => declared
                .iter()
                .filter(|&width| feedable(width))
                .filter_map(NonZeroUsize::new)
                .collect(),
            None => {
                let mut own: Vec<NonZeroUsize> = self
                    .admitted_below(self.chunk.get())
                    .into_iter()
                    .filter_map(|piece| match piece {
                        Piece::Prefill(tokens) => feedable(tokens.get()).then_some(tokens),
                        Piece::Decode => None,
                    })
                    .collect();
                own.sort_unstable();
                own
            }
        };
        if let Some(declared) = declared
            && widths.is_empty()
        {
            return Err(InvalidOptions::NoStepWidth {
                declared,
                wide_from: from.get(),
                chunk: self.chunk.get(),
                max_tokens: max_tokens.get(),
                granule,
            });
        }
        let narrow_chunk =
            NonZeroUsize::new(self.chunk.get().min((from.get() - 1) / granule * granule));
        Ok(Self {
            wide: Some(SplitFeed {
                from,
                declared,
                widths,
                state_pads,
                layout_pads: true,
                narrow_chunk,
            }),
            ..self
        })
    }

    /// This policy for the KV layout the driver admits: a contiguous cache takes no padded row, so a tail the
    /// widths do not reach runs as the narrow device's own pieces, as for a model whose state cannot pad.
    #[must_use]
    pub(crate) fn for_layout(mut self, paged: bool) -> Self {
        if let Some(wide) = &mut self.wide {
            wide.layout_pads = paged;
        }
        self
    }

    /// Whether a tail the declared widths do not reach is padded up to the smallest of them.
    fn pads(&self) -> bool {
        self.wide
            .as_ref()
            .is_some_and(|wide| wide.declared.is_some() && wide.state_pads && wide.layout_pads)
    }

    /// The widths a wide device declares, when a step of `width` tokens per row read at `logits` runs on one:
    /// they bound how many rows it runs too, since the device counts rows times tokens.
    fn row_bound(&self, width: usize, logits: LogitRows) -> Option<StepWidths> {
        let wide = self.wide.as_ref()?;
        wide.declared
            .filter(|_| runs_wide(wide.from, width, logits))
    }

    /// Whether a step of `width` tokens per row read at `logits` is bounded to one row by
    /// `single_row_prefill` (`width > 1 && logits == LogitRows::Last` where no declared wide-device
    /// `StepWidths` governs the step).
    fn bounds_to_single_row(&self, width: usize, logits: LogitRows) -> bool {
        self.single_row_prefill
            && width > 1
            && logits == LogitRows::Last
            && self.row_bound(width, logits).is_none()
    }

    /// Whether a step of `width` tokens per row read at `logits` runs on a wide device that declares widths,
    /// or is a multi-token prefill piece bounded to one row, so how many rows it runs is bounded.
    pub(crate) fn bounds_rows(&self, width: usize, logits: LogitRows) -> bool {
        self.row_bound(width, logits).is_some() || self.bounds_to_single_row(width, logits)
    }

    /// The row counts to walk when preparing entries for the buckets `named`: those, and one row under
    /// `single_row_prefill` or a split over a wide device that declares widths.
    pub(crate) fn row_counts(&self, named: &[NonZeroUsize]) -> Vec<NonZeroUsize> {
        let mut counts = named.to_vec();
        let needs_one = self.single_row_prefill
            || self
                .wide
                .as_ref()
                .is_some_and(|wide| wide.declared.is_some());
        if needs_one && !counts.contains(&NonZeroUsize::MIN) {
            counts.insert(0, NonZeroUsize::MIN);
        }
        counts
    }

    /// Whether the entry of `rows` rows of `width` tokens each read at `logits` is prepared, for the buckets
    /// `named`. Where `single_row_prefill` bounds a multi-token prefill piece it is one row; where a wide
    /// device's widths bound the rows ([`Self::row_bound`]) it is one row, or a named bucket whose rows times
    /// `width` the device declares; everywhere else it is a named bucket. A width the device declares for no
    /// row count is left to its planner to refuse, at one row.
    pub(crate) fn prepares(
        &self,
        rows: NonZeroUsize,
        named: &[NonZeroUsize],
        width: usize,
        logits: LogitRows,
    ) -> bool {
        if self.bounds_to_single_row(width, logits) {
            return rows == NonZeroUsize::MIN;
        }
        match self.row_bound(width, logits) {
            Some(declared) => {
                rows == NonZeroUsize::MIN
                    || named.contains(&rows)
                        && rows
                            .get()
                            .checked_mul(width)
                            .is_some_and(|total| declared.contains(total))
            }
            None => named.contains(&rows),
        }
    }

    /// The width of the entry that runs a step whose widest row feeds `fed` tokens: the smallest width the
    /// wide device declares that holds them, when the step goes to that device and padding is taken, else
    /// `fed` itself. A padded row is left-padded to it.
    pub(crate) fn entry_width(&self, fed: usize) -> usize {
        match &self.wide {
            Some(wide) if self.pads() && fed >= wide.from.get() => wide
                .widths
                .iter()
                .map(|width| width.get())
                .find(|&width| width >= fed)
                .unwrap_or(fed),
            _ => fed,
        }
    }

    /// The pieces covering `tokens` prompt tokens, in execution order. With `ends_prompt` the last of those
    /// tokens ends the prompt, so the step that feeds it picks: under a width split that step is the narrow
    /// device's.
    pub(crate) fn plan(&self, tokens: usize, ends_prompt: bool) -> Vec<Piece> {
        let Some(wide) = &self.wide else {
            return self.decompose(tokens, self.chunk.get());
        };
        // The whole granules the wide device is offered: all of them but the one that ends the prompt.
        let granule = self.granule.get();
        let offered = tokens.saturating_sub(usize::from(ends_prompt)) / granule * granule;
        let mut pieces = Vec::new();
        let mut unfed = offered;
        while let Some(width) = wide.widths.iter().rev().find(|width| width.get() <= unfed) {
            pieces.push(Piece::Prefill(*width));
            unfed -= width.get();
        }
        if self.pads()
            && unfed >= wide.from.get()
            && let Some(padded) = NonZeroUsize::new(unfed)
        {
            pieces.push(Piece::Prefill(padded));
            unfed = 0;
        }
        let narrow = tokens - offered + unfed;
        match wide.narrow_chunk {
            Some(chunk) => pieces.extend(self.decompose(narrow, chunk.get())),
            None => pieces.extend(std::iter::repeat_n(Piece::Decode, narrow)),
        }
        pieces
    }

    /// The pieces the policy's own sizes make of `prompt_len` tokens, none above `chunk`.
    fn decompose(&self, prompt_len: usize, chunk: usize) -> Vec<Piece> {
        let granule = self.granule.get();
        let full = NonZeroUsize::new(chunk).expect("a chunk is at least one token");
        let mut pieces = vec![Piece::Prefill(full); prompt_len / chunk];
        let tail = prompt_len % chunk;
        let mut granules = tail / granule;
        let mut power = granules.checked_ilog2().map(|bits| 1usize << bits);
        while let Some(p) = power {
            if granules >= p {
                pieces.push(Piece::Prefill(
                    NonZeroUsize::new(p * granule).expect("a power of two times a granule"),
                ));
                granules -= p;
            }
            power = (p > 1).then_some(p / 2);
        }
        pieces.extend(std::iter::repeat_n(Piece::Decode, tail % granule));
        pieces
    }

    /// Every piece any prompt can plan to, each once: the full chunk, the power-of-two multiples of the
    /// granule below it, and the decode step when the granule is above one. Under a width split, the wide
    /// device's widths and the narrow device's own pieces. A padded piece feeds fewer tokens than the width
    /// it runs at, which is among them.
    pub(crate) fn admitted_pieces(&self) -> Vec<Piece> {
        match &self.wide {
            None => self.admitted_below(self.chunk.get()),
            Some(wide) => {
                let mut pieces: Vec<Piece> =
                    wide.widths.iter().map(|&w| Piece::Prefill(w)).collect();
                if let Some(chunk) = wide.narrow_chunk {
                    pieces.extend(self.admitted_below(chunk.get()));
                }
                pieces.push(Piece::Decode);
                pieces.dedup();
                pieces
            }
        }
    }

    fn admitted_below(&self, chunk: usize) -> Vec<Piece> {
        let granule = self.granule.get();
        let mut pieces = vec![Piece::Prefill(
            NonZeroUsize::new(chunk).expect("a chunk is a token"),
        )];
        let mut power = 1usize;
        while power * granule < chunk {
            pieces.push(Piece::Prefill(
                NonZeroUsize::new(power * granule).expect("a power of two times a granule"),
            ));
            power *= 2;
        }
        if granule > 1 {
            pieces.push(Piece::Decode);
        }
        pieces
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn policy(chunk: usize, granule: usize) -> ChunkPolicy {
        ChunkPolicy::new(nz(chunk), nz(granule), nz(1024)).unwrap()
    }

    fn sizes(pieces: &[Piece]) -> Vec<usize> {
        pieces
            .iter()
            .map(|p| match p {
                Piece::Prefill(n) => n.get(),
                Piece::Decode => 0,
            })
            .collect()
    }

    /// SC-007: at granule 1 and chunk 4 an 11-token prompt is exactly [4, 4, 2, 1]; at granule 2, a
    /// 5-token prompt is [4, decode] and a 7-token prompt [4, 2, decode]. Mutation: replace the
    /// descending powers of two with one residual piece ([4, 4, 3]); the exact-sequence assertion fails.
    #[test]
    fn the_tail_decomposes_into_descending_powers_of_two() {
        assert_eq!(sizes(&policy(4, 1).plan(11, true)), [4, 4, 2, 1]);
        assert_eq!(sizes(&policy(4, 2).plan(5, true)), [4, 0]);
        assert_eq!(sizes(&policy(4, 2).plan(7, true)), [4, 2, 0]);
    }

    /// SC-007: every tail length 0..3 at chunk 4 / granule 1 plans only {1, 2, 4}, and the admitted set
    /// is exactly that. Mutation: as above, the tail-3 plan holds a piece of 3.
    #[test]
    fn every_tail_plans_inside_the_admitted_set() {
        let policy = policy(4, 1);
        let admitted: Vec<usize> = sizes(&policy.admitted_pieces());
        assert_eq!(admitted, [4, 1, 2]);
        for tail in 0..4 {
            let plan = policy.plan(8 + tail, true);
            assert_eq!(
                plan.iter().map(|p| sizes(&[*p])[0]).sum::<usize>(),
                8 + tail
            );
            for piece in plan {
                assert!(
                    policy.admitted_pieces().contains(&piece),
                    "tail {tail}: {piece:?} is outside the admitted set"
                );
            }
        }
    }

    /// A policy over a 300-token chunk that feeds a device declaring `widths`.
    fn split_of(widths: &[usize], from: usize, pad: bool) -> ChunkPolicy {
        ChunkPolicy::new(nz(300), nz(1), nz(1024))
            .unwrap()
            .split(
                nz(from),
                Some(StepWidths::new(widths.iter().copied()).unwrap()),
                pad,
                nz(1024),
            )
            .unwrap()
    }

    /// SC-006: a wide device is fed only the widths its target declares. 300 prompt tokens over widths
    /// {64, 256} that end no prompt are fed as 256, then the 44-token tail padded to 64, and each piece runs at
    /// a declared width. Where they end the prompt the wide device is offered 299: the 43-token tail padded,
    /// and the last token the narrow device's.
    /// Mutation: plan from the driver's own piece sizes (ignore `wide` in `plan`); the one 300-token piece
    /// the wide device never compiles is planned and the row goes red.
    #[test]
    fn a_wide_device_is_fed_only_the_widths_its_target_declares() {
        let policy = split_of(&[64, 256], 2, true);
        assert_eq!(sizes(&policy.plan(300, false)), [256, 44]);
        assert_eq!(sizes(&policy.plan(300, true)), [256, 43, 1]);
        let widths: Vec<usize> = policy
            .plan(300, true)
            .iter()
            .map(|piece| match piece {
                Piece::Prefill(fed) => policy.entry_width(fed.get()),
                Piece::Decode => policy.entry_width(1),
            })
            .collect();
        assert_eq!(
            widths,
            [256, 64, 1],
            "the tail runs padded to the smaller declared width"
        );
        // A prompt of exactly a width, and one of several: the largest widths that fit come first, and the
        // last token stays out of them.
        assert_eq!(sizes(&policy.plan(64, false)), [64]);
        assert_eq!(sizes(&policy.plan(64, true)), [63, 1]);
        assert_eq!(sizes(&policy.plan(65, true)), [64, 1]);
        assert_eq!(sizes(&policy.plan(256 + 64 + 64, true)), [256, 64, 63, 1]);
        // The pieces a prompt can plan to are the declared widths, and the narrow device's own below the
        // split: a tail below two tokens is the narrow device's single token.
        assert_eq!(sizes(&policy.plan(1, true)), [1]);
        assert_eq!(sizes(&policy.plan(2, true)), [1, 1]);
        for piece in policy.admitted_pieces() {
            if let Piece::Prefill(fed) = piece {
                assert!(
                    fed.get() < 2 || [64, 256].contains(&fed.get()),
                    "{piece:?} is neither narrow nor a declared width"
                );
            }
        }
    }

    /// A recurrent state folds padding, so a tail the widths do not reach is not padded: it runs as the
    /// narrow device's own pieces, each below the split. Mutation: pad whatever the model (`pad` forced on in
    /// `plan`); the 44-token tail is planned as one piece and the row goes red.
    #[test]
    fn a_tail_is_not_padded_where_the_state_cannot_take_padding() {
        let policy = split_of(&[64, 256], 32, false);
        assert_eq!(sizes(&policy.plan(300, true)), [256, 31, 8, 4, 1]);
        assert!(
            sizes(&policy.plan(300, true))[1..]
                .iter()
                .all(|&piece| piece < 32)
        );
        assert_eq!(
            policy.entry_width(8),
            8,
            "a narrow piece keeps its own width"
        );
    }

    /// F2: a model whose state or layout cannot pad runs a step at the width it feeds, whatever the split.
    /// Mutation: let `entry_width` ignore `pads()`; the 44-token tail's entry is 64 wide and the row goes red.
    #[test]
    fn an_unpadded_step_keeps_its_width() {
        let unpadded = split_of(&[64, 256], 32, false);
        assert_eq!(unpadded.entry_width(44), 44);
        assert_eq!(unpadded.entry_width(64), 64);
        let padded = split_of(&[64, 256], 32, true);
        assert_eq!(padded.entry_width(44), 64);
        // A contiguous layout takes no padded row, whatever the state.
        let contiguous = padded.clone().for_layout(false);
        assert_eq!(contiguous.entry_width(44), 44);
        assert_eq!(sizes(&contiguous.plan(300, true)), [256, 31, 8, 4, 1]);
        assert_eq!(padded.for_layout(true).entry_width(44), 64);
    }

    /// POOT-1711: the wide device never picks. Whatever the chunk, the granule, the split's width, the widths
    /// the wide device declares and whether a tail pads, the plan of a segment that ends a prompt ends in a
    /// piece below the split, the narrow device's; every wide piece runs at a width the device takes, is whole
    /// granules and leaves at least that last token; the pieces feed exactly the segment and are all admitted.
    /// A segment that ends no prompt is offered to the wide device whole.
    ///
    /// Mutations, each red: offer the wide device every token of a segment that ends the prompt (`offered` in
    /// `plan` ignores `ends_prompt`); offer it all but one token without rounding down to whole granules.
    #[test]
    fn the_wide_device_never_takes_the_token_that_ends_a_prompt() {
        let declared: [Option<&[usize]>; 4] =
            [None, Some(&[4, 8]), Some(&[2, 16]), Some(&[64, 128])];
        let mut checked = 0usize;
        for (chunk, granule) in [(4, 1), (128, 1), (300, 1), (64, 2), (128, 16)] {
            for from in [2usize, 3, 4, 9, 64] {
                for widths in declared {
                    for pads in [false, true] {
                        let widths = widths.map(|w| StepWidths::new(w.iter().copied()).unwrap());
                        let Ok(policy) =
                            policy(chunk, granule).split(nz(from), widths, pads, nz(1024))
                        else {
                            continue;
                        };
                        let admitted = policy.admitted_pieces();
                        for len in 0..=300usize {
                            for ends_prompt in [true, false] {
                                let case = format!(
                                    "chunk {chunk}, granule {granule}, from {from}, {widths:?}, pads {pads}, \
                                     {len} tokens, ends {ends_prompt}"
                                );
                                let plan = policy.plan(len, ends_prompt);
                                let fed: Vec<usize> = plan
                                    .iter()
                                    .map(|piece| match piece {
                                        Piece::Prefill(n) => n.get(),
                                        Piece::Decode => 1,
                                    })
                                    .collect();
                                assert_eq!(fed.iter().sum::<usize>(), len, "{case}: {fed:?}");
                                for (piece, &tokens) in plan.iter().zip(&fed) {
                                    assert!(
                                        admitted.contains(piece) || tokens >= from,
                                        "{case}: {piece:?}"
                                    );
                                    if tokens < from {
                                        continue;
                                    }
                                    assert!(tokens.is_multiple_of(granule), "{case}: {fed:?}");
                                    let width = policy.entry_width(tokens);
                                    assert!(
                                        widths.is_none_or(|w| w.contains(width)),
                                        "{case}: a wide step of {width}"
                                    );
                                    assert!(
                                        admitted.contains(&Piece::Prefill(nz(width))),
                                        "{case}: a wide step of {width} is not admitted"
                                    );
                                }
                                if ends_prompt && len > 0 {
                                    let last = *fed.last().expect("a plan has a piece");
                                    assert!(last < from, "{case}: the wide device picks: {fed:?}");
                                }
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 50_000, "{checked} cases");
    }

    /// A device that declares no width takes any: it is fed the policy's own sizes from the split's width, and
    /// no tail is padded. A device that declares widths the driver cannot feed (none at least the split's
    /// width, within the chunk) is refused.
    #[test]
    fn a_device_declaring_no_width_takes_any_and_one_declaring_none_usable_is_refused() {
        let own = ChunkPolicy::new(nz(300), nz(1), nz(1024)).unwrap();
        let any = own
            .clone()
            .split(nz(64), None, true, nz(1024))
            .expect("a device declaring no width is fed");
        assert_eq!(sizes(&any.plan(192, false)), [128, 64]);
        assert_eq!(sizes(&any.plan(192, true)), [128, 63, 1]);
        assert_eq!(any.entry_width(100), 100, "nothing is padded");
        assert!(!any.bounds_rows(128, LogitRows::Last));
        assert_eq!(any.row_counts(&[nz(2)]), [nz(2)]);
        let unfed = |declared| InvalidOptions::NoStepWidth {
            declared,
            wide_from: 2,
            chunk: 300,
            max_tokens: 1024,
            granule: 1,
        };
        assert_eq!(
            own.clone()
                .split(nz(2), Some(StepWidths::NONE), true, nz(1024)),
            Err(unfed(StepWidths::NONE))
        );
        // Widths below the split, above the chunk or above the trace limit are not feedable either.
        let declared = StepWidths::new([1, 512]).unwrap();
        assert_eq!(
            own.split(nz(2), Some(declared), true, nz(1024)),
            Err(unfed(declared))
        );
    }

    /// The refusal of a wide device no width of which can be fed says what it declares and what a fed width must
    /// be, so an operator reads whether to open it with other widths or that it declares none.
    ///
    /// Mutation: leave the declared widths out of the message.
    #[test]
    fn a_refused_wide_device_names_the_widths_it_declares_and_the_bounds() {
        let refused = ChunkPolicy::new(nz(32), nz(1), nz(1024))
            .unwrap()
            .split(
                nz(64),
                Some(StepWidths::new([128, 256]).unwrap()),
                true,
                nz(1024),
            )
            .expect_err("no declared width fits a 32-token chunk");
        assert_eq!(
            refused.to_string(),
            "the wide device declares the step widths [128, 256], and the split can feed it none of them: it needs \
             a width of at least 64 tokens, at most the prefill chunk of 32 and the trace limit of 1024, and a \
             multiple of 1. An NPU declares the widths it is opened with."
        );
    }

    /// An aligned chunk above the trace limit and a misaligned chunk are both refused, with distinct
    /// typed reasons: alignment alone does not admit a shape.
    #[test]
    fn alignment_does_not_admit_an_over_limit_chunk() {
        assert_eq!(
            ChunkPolicy::new(nz(8), nz(2), nz(4)),
            Err(InvalidOptions::ChunkAboveTraceLimit {
                chunk: 8,
                max_tokens: 4
            })
        );
        assert_eq!(
            ChunkPolicy::new(nz(5), nz(2), nz(64)),
            Err(InvalidOptions::ChunkNotGranuleAligned {
                chunk: 5,
                granule: 2
            })
        );
    }
}
