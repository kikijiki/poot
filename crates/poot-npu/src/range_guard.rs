//! The narrowing contract's range precondition, as an Intel NPU device enforces it (POOT-1178, POOT-1215).
//!
//! The policy is pure: it is generic over the buffer handle and reads contents through a closure, so it runs
//! (and its rows run) without a device or a driver. [`crate::VpuDevice`] is its one consumer.

use std::rc::Rc;

use poot_runtime_common::BufferRole;
use poot_target::{ElementKind, NarrowingContract};

/// Why the contract's range refused a value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RangeViolation {
    /// An element of a constant's upload. `index` counts F32 words from the start of the buffer.
    Upload {
        index: usize,
        value: f32,
        max_magnitude: u32,
    },
    /// An upload into an F32 constant that does not cover whole words, so some word would go unchecked.
    Misaligned { offset: usize, len: usize },
    /// An element of a recorded execution's argument, read at a replay.
    Replay {
        key: String,
        role: &'static str,
        binding: usize,
        index: usize,
        value: f32,
        max_magnitude: u32,
    },
}

/// Whether a range-checked argument is read before the replay (an input) or after it (a result).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    Input,
    Result,
}

impl Direction {
    const fn name(self) -> &'static str {
        match self {
            Direction::Input => "input",
            Direction::Result => "result",
        }
    }
}

/// One F32 argument of a recorded command, checked against the narrowing contract's range. An input is read
/// before the replay and so is recorded only if no earlier command of the recording writes its buffer; a
/// result is read after the replay, which also covers a written buffer a later command reads.
pub(crate) struct RangeCheck<B> {
    key: String,
    binding: usize,
    direction: Direction,
    /// Whether the graph computed the value: it is then held to [`NarrowingContract::admits_result`], and
    /// otherwise (a value that only moved and a later command converts, a constant a copy defines) to
    /// [`NarrowingContract::admits`].
    computed: bool,
    buffer: B,
    elements: usize,
}

/// The first element of `bytes`, read as little-endian F32 words, that `admits` does not accept, with its
/// index. A trailing partial word is not an element. This is the one reading of the range precondition: the
/// bytes of an upload and of a replay's inputs and results are checked through it, each against the contract's
/// own comparison.
fn first_outside(bytes: &[u8], admits: impl Fn(f32) -> bool) -> Option<(usize, f32)> {
    let (words, _) = bytes.as_chunks::<{ size_of::<f32>() }>();
    words
        .iter()
        .map(|&word| f32::from_le_bytes(word))
        .enumerate()
        .find(|&(_, value)| !admits(value))
}

/// One argument of a dispatch the guard is shown: its buffer, the role the buffer was allocated for, the
/// element count the kernel binds, and whether the graph converts what it holds: false for F32 data it takes
/// as words ([`poot_npu_artifacts::VpuBinding::carries_words`]).
pub(crate) struct GuardArg<B> {
    pub(crate) buffer: B,
    pub(crate) role: BufferRole,
    pub(crate) elements: usize,
    pub(crate) converts: bool,
}

/// What a command writes into a buffer, which decides how its contents are range-checked.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    /// An F32 result a graph computed: checked after every replay against the contract's result comparison.
    Computed,
    /// Data only moved: a graph result it does not convert, or a copy between buffers that are no constants. Checked
    /// only once a later command converts it, against the range an input has.
    Moved,
    /// A constant a copy defines: checked after the replay against the range a constant has.
    Defined,
}

impl WriteKind {
    /// Whether the contract's range binds the written value already, whatever later commands read it.
    const fn bound(self) -> bool {
        matches!(self, WriteKind::Computed | WriteKind::Defined)
    }
}

/// A buffer a command already in the open recording writes: a graph execution's result or a copy's
/// destination.
struct Written<B> {
    buffer: B,
    /// The result check the write is owed if a later command converts what it wrote; `None` once the check is
    /// among the recording's, or for a buffer that is not F32.
    owed: Option<RangeCheck<B>>,
}

/// The checks of the recording being built and, once per kind, what each costs. The contract's range binds what
/// a graph converts, and every constant:
///
/// - a constant (a weight, [`BufferRole::Weight`]) is checked from the bytes of its upload, once, whatever the
///   graphs that read it do with it, one that only moves it included; it is not checked again, because nothing
///   writes it between replays except a recorded copy, whose destination is checked as that copy's result;
/// - any other input a graph converts is read and checked before every replay;
/// - every result a graph converts, which is every F32 result it computed, is read and checked after every
///   replay, whichever of its results it is, against the stricter comparison of
///   [`NarrowingContract::admits_result`]: a computed result of `max_magnitude` or more is refused, because the
///   device saturates some overflows to exactly that. A computed value the step then copies into a state is
///   therefore checked, as the graph's result: a copy into a state adds no check, because it converts nothing;
/// - any other argument a graph only moves is not read. A moved result that a later command of the recording
///   converts is checked after the replay, against the range an input has.
///
/// A check sees what the host buffer holds. An overflow inside the graph that the device saturated and a later
/// operation brought back into the range passes it (POOT-1703).
///
/// An upload into an F32 constant must cover whole words at a word-aligned offset, so no word goes unchecked.
pub(crate) struct RangeGuard<B> {
    contract: NarrowingContract,
    /// The checks of the open recording's commands.
    open: Vec<RangeCheck<B>>,
    /// What the commands of the open recording write. Such a buffer holds stale data when a replay starts, so
    /// it is never range-checked as an input; it is checked as the result of its writer.
    written: Vec<Written<B>>,
    /// Constant uploads checked.
    pub(crate) constant_checks: u64,
    /// Input and result reads checked by replays.
    pub(crate) replay_checks: u64,
}

impl<B: Clone + PartialEq> RangeGuard<B> {
    pub(crate) fn new(contract: NarrowingContract) -> Self {
        Self {
            contract,
            open: Vec::new(),
            written: Vec::new(),
            constant_checks: 0,
            replay_checks: 0,
        }
    }

    /// Check the `bytes` just written at byte `offset` of a buffer of `role` and `element`: a weight of F32 is a
    /// constant, and its upload is the one time its range is read.
    pub(crate) fn uploaded(
        &mut self,
        role: BufferRole,
        element: ElementKind,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), RangeViolation> {
        if role != BufferRole::Weight || element != ElementKind::F32 {
            return Ok(());
        }
        let word = size_of::<f32>();
        if !offset.is_multiple_of(word) || !bytes.len().is_multiple_of(word) {
            return Err(RangeViolation::Misaligned {
                offset,
                len: bytes.len(),
            });
        }
        self.constant_checks += 1;
        match first_outside(bytes, |value| self.contract.admits(value)) {
            None => Ok(()),
            Some((index, value)) => Err(RangeViolation::Upload {
                index: offset / word + index,
                value,
                max_magnitude: self.contract.max_magnitude,
            }),
        }
    }

    /// Record the range checks of one graph execution: the arguments it reads, then every argument it writes,
    /// each with the element kind the kernel binds it as. A violation names an argument by its position in
    /// that order, which is the graph's own.
    pub(crate) fn executed(
        &mut self,
        key: &str,
        reads: &[(GuardArg<B>, ElementKind)],
        writes: &[(GuardArg<B>, ElementKind)],
    ) {
        // The reads first: a result written in place over one is read as it was before this execution.
        for (binding, (arg, element)) in reads.iter().enumerate() {
            if *element != ElementKind::F32 || !arg.converts {
                continue;
            }
            // An input an earlier command of this recording writes holds nothing the host can check before
            // the replay: its writer's result is checked after it.
            let writer = self
                .written
                .iter_mut()
                .rev()
                .find(|written| written.buffer == arg.buffer);
            if let Some(writer) = writer {
                self.open.extend(writer.owed.take());
                continue;
            }
            // A constant was checked when it was uploaded.
            if arg.role == BufferRole::Weight {
                continue;
            }
            self.open.push(RangeCheck {
                key: key.to_owned(),
                binding,
                direction: Direction::Input,
                computed: false,
                buffer: arg.buffer.clone(),
                elements: arg.elements,
            });
        }
        for (written, (result, element)) in writes.iter().enumerate() {
            // An F32 result the graph converts is one it computed.
            self.wrote(
                key,
                reads.len() + written,
                &result.buffer,
                *element,
                result.elements,
                if result.converts {
                    WriteKind::Computed
                } else {
                    WriteKind::Moved
                },
            );
        }
    }

    /// Record a device-to-device copy into `dst`, a buffer of `role` holding `elements` words of `element`. A
    /// copy converts nothing. One into a constant defines the constant, whose contents are only known when the
    /// recording runs, so it is checked as the copy's result.
    pub(crate) fn copied(
        &mut self,
        dst: &B,
        role: BufferRole,
        element: ElementKind,
        elements: usize,
    ) {
        let kind = if role == BufferRole::Weight {
            WriteKind::Defined
        } else {
            WriteKind::Moved
        };
        self.wrote("copy", 0, dst, element, elements, kind);
    }

    /// A command writes `buffer`. Its F32 result is checked after the replay when the contract binds it
    /// already (`kind.bound()`), and otherwise once a later command converts it.
    fn wrote(
        &mut self,
        key: &str,
        binding: usize,
        buffer: &B,
        element: ElementKind,
        elements: usize,
        kind: WriteKind,
    ) {
        let mut owed = (element == ElementKind::F32).then(|| RangeCheck {
            key: key.to_owned(),
            binding,
            direction: Direction::Result,
            computed: kind == WriteKind::Computed,
            buffer: buffer.clone(),
            elements,
        });
        if kind.bound() {
            self.open.extend(owed.take());
        }
        self.written.push(Written {
            buffer: buffer.clone(),
            owed,
        });
    }

    /// Close the open recording's checks.
    pub(crate) fn finished(&mut self) -> Rc<[RangeCheck<B>]> {
        self.written.clear();
        std::mem::take(&mut self.open).into()
    }

    pub(crate) fn aborted(&mut self) {
        self.open.clear();
        self.written.clear();
    }

    /// Check every `direction` argument of `checks`, reading each buffer's contents through `read`.
    pub(crate) fn verify<E: From<RangeViolation>>(
        &mut self,
        checks: &[RangeCheck<B>],
        direction: Direction,
        mut read: impl FnMut(&B, usize) -> Result<Vec<u8>, E>,
    ) -> Result<(), E> {
        for check in checks.iter().filter(|c| c.direction == direction) {
            self.replay_checks += 1;
            let bytes = read(&check.buffer, check.elements * size_of::<f32>())?;
            let contract = &self.contract;
            let found = first_outside(&bytes, |value| {
                if check.computed {
                    contract.admits_result(value)
                } else {
                    contract.admits(value)
                }
            });
            if let Some((index, value)) = found {
                return Err(RangeViolation::Replay {
                    key: check.key.clone(),
                    role: check.direction.name(),
                    binding: check.binding,
                    index,
                    value,
                    max_magnitude: self.contract.max_magnitude,
                }
                .into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FP16's range, as the NPU4 records it.
    const FP16: NarrowingContract = NarrowingContract::new(5_000, 65_504);

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A buffer handle the policy runs on without a device: an id, with the contents kept by the test.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Id(u32);

    const WEIGHT: Id = Id(0);
    const INPUT: Id = Id(1);
    const OUTPUT: Id = Id(2);

    /// Reads through `verify` convert the violation; the rows read it as is.
    #[derive(Debug, PartialEq)]
    struct Read(RangeViolation);

    impl From<RangeViolation> for Read {
        fn from(violation: RangeViolation) -> Self {
            Read(violation)
        }
    }

    /// The range check reads little-endian F32 words and refuses the first one outside the range, at the edges
    /// of FP16: 65504 is admitted, 65504.5, its negative, NaN and both infinities are not; a trailing partial
    /// word is not an element.
    ///
    /// Mutation: report the last offender (`.rfind`) in `first_outside`; the index row goes red.
    #[test]
    fn the_first_word_outside_the_range_is_refused_at_the_edges_of_fp16() {
        for admitted in [0.0, 65_504.0, -65_504.0] {
            assert_eq!(
                first_outside(&f32_bytes(&[admitted]), |v| FP16.admits(v)),
                None
            );
        }
        for refused in [
            65_504.5,
            -65_504.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let (index, value) =
                first_outside(&f32_bytes(&[1.0, refused, refused]), |v| FP16.admits(v))
                    .unwrap_or_else(|| panic!("{refused} must be refused"));
            assert_eq!((index, value.to_bits()), (1, refused.to_bits()));
        }
        let mut bytes = f32_bytes(&[1.0]);
        bytes.extend_from_slice(&[0xff; 3]);
        assert_eq!(first_outside(&bytes, |v| FP16.admits(v)), None);
    }

    /// A guard with one recorded execution `(weight, input) -> output`, all F32.
    fn recorded() -> (RangeGuard<Id>, Rc<[RangeCheck<Id>]>) {
        let mut guard = RangeGuard::new(FP16);
        let arg = |buffer, role| GuardArg {
            buffer,
            role,
            elements: 4,
            converts: true,
        };
        guard.executed(
            "k",
            &[
                (arg(WEIGHT, BufferRole::Weight), ElementKind::F32),
                (arg(INPUT, BufferRole::Input), ElementKind::F32),
            ],
            &[(arg(OUTPUT, BufferRole::Output), ElementKind::F32)],
        );
        let ranges = guard.finished();
        (guard, ranges)
    }

    /// Constants are range-checked once per upload, inputs and results once per replay: three replays of a
    /// recording over one weight read the input and the result three times each and the weight not at all.
    ///
    /// Mutation: drop the `BufferRole::Weight` exemption in `RangeGuard::executed`; the weight joins the
    /// replay checks and the count goes from 6 to 9.
    #[test]
    fn constants_are_checked_once_per_upload_and_inputs_once_per_replay() {
        let (mut guard, ranges) = recorded();
        guard
            .uploaded(
                BufferRole::Weight,
                ElementKind::F32,
                0,
                &f32_bytes(&[1.0; 4]),
            )
            .unwrap();
        assert_eq!(guard.constant_checks, 1);
        for _ in 0..3 {
            for direction in [Direction::Input, Direction::Result] {
                guard
                    .verify(&ranges, direction, |_, bytes| Ok::<_, Read>(vec![0; bytes]))
                    .unwrap();
            }
        }
        assert_eq!(guard.replay_checks, 6, "input and result, three replays");
        assert_eq!(guard.constant_checks, 1, "no replay re-reads a constant");
    }

    /// A weight is refused at its upload with the element named from the start of the buffer, an F16 or
    /// non-weight upload is not read, and an input past the range is refused when a replay reads it.
    ///
    /// Mutation: make `uploaded` return `Ok(())` for a weight, or report the index chunk-relative (drop
    /// `offset / word`); the refusal row goes red.
    #[test]
    fn a_constant_past_the_range_is_refused_at_upload_and_an_input_at_replay() {
        let (mut guard, ranges) = recorded();
        let refused = guard
            .uploaded(
                BufferRole::Weight,
                ElementKind::F32,
                8,
                &f32_bytes(&[1.0, 65_504.5]),
            )
            .unwrap_err();
        assert_eq!(
            refused,
            RangeViolation::Upload {
                index: 3,
                value: 65_504.5,
                max_magnitude: 65_504
            },
            "word 1 of a chunk written at byte 8 is word 3 of the buffer"
        );
        guard
            .uploaded(
                BufferRole::Input,
                ElementKind::F32,
                0,
                &f32_bytes(&[f32::NAN]),
            )
            .expect("only a weight is a constant");
        guard
            .uploaded(BufferRole::Weight, ElementKind::F16, 0, &[0xff; 8])
            .expect("only F32 words are range-checked");

        let Read(refused) = guard
            .verify(&ranges, Direction::Input, |buffer, bytes| {
                assert_eq!(*buffer, INPUT, "the weight is not read");
                let mut contents = f32_bytes(&[0.0, 0.0, f32::INFINITY, 0.0]);
                contents.truncate(bytes);
                Ok::<_, Read>(contents)
            })
            .unwrap_err();
        assert!(
            matches!(
                refused,
                RangeViolation::Replay {
                    role: "input",
                    binding: 1,
                    index: 2,
                    ..
                }
            ),
            "{refused:?}"
        );
    }

    /// A computed result of exactly 65504 is refused where the replay reads it, while an input and a weight of
    /// 65504 are admitted: the device saturates some overflows to 65504, so only a result can be one. The row
    /// drives the guard as the device does, `executed` then `verify`, over one execution
    /// `(weight, input) -> output` whose three arguments all hold 65504; the refusal names the result, and a
    /// result just below 65504 is admitted.
    ///
    /// Mutation: in `verify`, check every argument against `admits` instead of `admits_result` when
    /// `check.computed` (drop the `if`); the result of 65504 is admitted and the row goes red.
    #[test]
    fn a_computed_result_of_65504_is_refused_while_an_input_or_weight_of_65504_is_admitted() {
        let (mut guard, ranges) = recorded();
        guard
            .uploaded(
                BufferRole::Weight,
                ElementKind::F32,
                0,
                &f32_bytes(&[65_504.0; 4]),
            )
            .expect("a weight of 65504 is admitted");
        guard
            .verify(&ranges, Direction::Input, |buffer, bytes| {
                assert_eq!(*buffer, INPUT);
                Ok::<_, Read>(f32_bytes(&[65_504.0, -65_504.0, 0.0, 1.0])[..bytes].to_vec())
            })
            .expect("an input of 65504 is admitted");
        let mut result = |values: [f32; 4]| {
            guard.verify(&ranges, Direction::Result, |buffer, bytes| {
                assert_eq!(*buffer, OUTPUT);
                Ok::<_, Read>(f32_bytes(&values)[..bytes].to_vec())
            })
        };
        let Read(refused) = result([0.0, 1.0, 65_504.0, 2.0]).unwrap_err();
        assert_eq!(
            refused,
            RangeViolation::Replay {
                key: "k".into(),
                role: "result",
                binding: 2,
                index: 2,
                value: 65_504.0,
                max_magnitude: 65_504
            }
        );
        let below = f32::from_bits(65_504.0f32.to_bits() - 1);
        result([below, -below, 0.0, 1.0]).expect("a result below 65504 is admitted");
    }

    /// A value a graph only moves is held to the range of an input, not to the stricter one of a result, when a
    /// later command converts it, and so is a constant a copy defines: 65504 is admitted in both, 65504.5 is not.
    ///
    /// Mutation: pass `computed: true` for every check in `wrote`; the moved and the defined 65504 are refused.
    #[test]
    fn a_moved_value_and_a_defined_constant_keep_the_range_of_an_input() {
        let f32 = ElementKind::F32;
        let mut guard = RangeGuard::new(FP16);
        let arg = |buffer, converts| GuardArg {
            buffer,
            role: BufferRole::Activation,
            elements: 1,
            converts,
        };
        // `first` moves INPUT into Id(7); `second` converts Id(7); a copy defines the weight WEIGHT.
        guard.executed(
            "first",
            &[(arg(INPUT, false), f32)],
            &[(arg(Id(7), false), f32)],
        );
        guard.executed(
            "second",
            &[(arg(Id(7), true), f32)],
            &[(arg(OUTPUT, true), f32)],
        );
        guard.copied(&WEIGHT, BufferRole::Weight, f32, 1);
        let ranges = guard.finished();
        let mut read = |value: f32| {
            guard.verify(&ranges, Direction::Result, |buffer, _| {
                Ok::<_, Read>(f32_bytes(&[if *buffer == OUTPUT { 0.0 } else { value }]))
            })
        };
        read(65_504.0).expect("65504 is admitted in a moved value and in a defined constant");
        let Read(refused) = read(65_504.5).unwrap_err();
        assert!(
            matches!(refused, RangeViolation::Replay { value, .. } if value == 65_504.5),
            "{refused:?}"
        );
    }

    /// An F32 constant is written whole words at word-aligned offsets, or the upload is refused: a chunk that
    /// split a word would leave it unchecked.
    ///
    /// Mutation: skip the alignment test in `RangeGuard::uploaded`; the misaligned rows are admitted.
    #[test]
    fn an_upload_that_splits_a_word_of_a_constant_is_refused() {
        let (mut guard, _) = recorded();
        for (offset, len) in [(2, 8), (0, 6)] {
            assert_eq!(
                guard.uploaded(BufferRole::Weight, ElementKind::F32, offset, &vec![0; len]),
                Err(RangeViolation::Misaligned { offset, len })
            );
        }
    }

    /// An argument an earlier command of the recording writes is a result, not an input: it is not read before
    /// the replay, where it still holds the last replay's data.
    ///
    /// Mutation: skip the `written` test in `RangeGuard::executed`; the stale buffer is read as an input.
    #[test]
    fn a_buffer_written_inside_the_recording_is_never_read_as_an_input() {
        let mut guard = RangeGuard::new(FP16);
        let arg = |buffer| GuardArg {
            buffer,
            role: BufferRole::Activation,
            elements: 4,
            converts: true,
        };
        let f32 = ElementKind::F32;
        guard.executed("first", &[(arg(INPUT), f32)], &[(arg(Id(7)), f32)]);
        guard.executed("second", &[(arg(Id(7)), f32)], &[(arg(OUTPUT), f32)]);
        let ranges = guard.finished();
        let mut read = Vec::new();
        guard
            .verify(&ranges, Direction::Input, |buffer, bytes| {
                read.push(*buffer);
                Ok::<_, Read>(vec![0; bytes])
            })
            .unwrap();
        assert_eq!(read, [INPUT]);
    }

    /// The range binds what a graph converts, not what it only moves: a moved input, a moved result and a copy
    /// between buffers that are no constants are never read, so rows holding any bits cross as they are. A moved
    /// result that a later command of the recording converts is checked after the replay, once, for that reader.
    ///
    /// Mutation: drop the `!arg.converts` test in `RangeGuard::executed` and pass `true` for `bound` in its
    /// `wrote` call; the moved rows are checked. Mutation: leave `writer.owed.take()` out; the converted copy
    /// of a moved result is never checked.
    #[test]
    fn what_a_graph_only_moves_is_not_range_checked_until_a_command_converts_it() {
        let mut guard = RangeGuard::new(FP16);
        let arg = |buffer, converts| GuardArg {
            buffer,
            role: BufferRole::State,
            elements: 4,
            converts,
        };
        let f32 = ElementKind::F32;
        guard.copied(&Id(5), BufferRole::State, f32, 4);
        guard.executed(
            "move",
            &[(arg(INPUT, false), f32)],
            &[(arg(Id(7), false), f32)],
        );
        let ranges = guard.finished();
        assert!(ranges.is_empty(), "nothing moved is read");

        guard.executed(
            "move",
            &[(arg(INPUT, false), f32)],
            &[(arg(Id(7), false), f32)],
        );
        for _ in 0..2 {
            guard.executed(
                "add",
                &[(arg(Id(7), true), f32)],
                &[(arg(OUTPUT, true), f32)],
            );
        }
        let ranges = guard.finished();
        let mut read = Vec::new();
        for direction in [Direction::Input, Direction::Result] {
            guard
                .verify(&ranges, direction, |buffer, bytes| {
                    read.push((direction == Direction::Input, *buffer));
                    Ok::<_, Read>(vec![0; bytes])
                })
                .unwrap();
        }
        assert_eq!(read, [(false, Id(7)), (false, OUTPUT), (false, OUTPUT)]);
    }

    /// A state-role buffer the graph converts, one word per element.
    fn converted_state(buffer: Id) -> (GuardArg<Id>, ElementKind) {
        let arg = GuardArg {
            buffer,
            role: BufferRole::State,
            elements: 4,
            converts: true,
        };
        (arg, ElementKind::F32)
    }

    /// What the replay's checks read, in order, as `(before the replay, buffer)`; every buffer reads zero.
    fn reads_of(guard: &mut RangeGuard<Id>, ranges: &[RangeCheck<Id>]) -> Vec<(bool, Id)> {
        let mut read = Vec::new();
        for direction in [Direction::Input, Direction::Result] {
            guard
                .verify(ranges, direction, |buffer, bytes| {
                    read.push((direction == Direction::Input, *buffer));
                    Ok::<_, Read>(vec![0; bytes])
                })
                .unwrap();
        }
        read
    }

    /// An execution with two results checks both after the replay, each named by its position among the
    /// arguments, and reads neither before it: what a result buffer held before the replay is nothing the graph
    /// reads. A value past the range in the first result is refused as argument 1, a result.
    ///
    /// Mutation: in `RangeGuard::executed`, take every write but the last for a read; the first result is read
    /// before the replay and never after it.
    #[test]
    fn every_result_of_an_execution_is_checked_after_the_replay_and_none_before_it() {
        const SIDE: Id = Id(7);
        let mut guard = RangeGuard::new(FP16);
        guard.executed(
            "k",
            &[converted_state(INPUT)],
            &[converted_state(SIDE), converted_state(OUTPUT)],
        );
        let ranges = guard.finished();
        assert_eq!(
            reads_of(&mut guard, &ranges),
            [(true, INPUT), (false, SIDE), (false, OUTPUT)]
        );
        let Read(refused) = guard
            .verify(&ranges, Direction::Result, |buffer, _| {
                let value = if *buffer == SIDE { f32::INFINITY } else { 0.0 };
                Ok::<_, Read>(f32_bytes(&[value; 4]))
            })
            .unwrap_err();
        assert!(
            matches!(
                refused,
                RangeViolation::Replay {
                    role: "result",
                    binding: 1,
                    index: 0,
                    ..
                }
            ),
            "{refused:?}"
        );
    }

    /// A result written in place over an argument, which no commit copy follows, is checked twice: as the input
    /// it was before the replay and as the result it holds after it, whether or not it is the last result.
    ///
    /// Mutation: the same split before the last write; the buffer is read twice before the replay and not at all
    /// after it.
    #[test]
    fn a_result_written_in_place_before_the_last_one_is_checked_as_input_and_result() {
        const STATE: Id = Id(7);
        let mut guard = RangeGuard::new(FP16);
        guard.executed(
            "k",
            &[converted_state(STATE)],
            &[converted_state(STATE), converted_state(OUTPUT)],
        );
        let ranges = guard.finished();
        assert_eq!(
            reads_of(&mut guard, &ranges),
            [(true, STATE), (false, STATE), (false, OUTPUT)]
        );
    }

    /// An aborted recording leaves no check behind for the next one.
    ///
    /// Mutation: leave `open` alone in `RangeGuard::aborted`; the next recording inherits the checks.
    #[test]
    fn an_aborted_recording_leaves_no_checks_behind() {
        let (mut guard, _) = recorded();
        let arg = |buffer| GuardArg {
            buffer,
            role: BufferRole::Input,
            elements: 4,
            converts: true,
        };
        guard.executed(
            "k",
            &[(arg(INPUT), ElementKind::F32)],
            &[(arg(OUTPUT), ElementKind::F32)],
        );
        guard.aborted();
        assert!(guard.finished().is_empty());
    }

    /// A weight filled by a recorded copy holds nothing the host can read at record time, so the copy's
    /// destination is range-checked as its result after the replay, and a graph that reads it takes no
    /// per-replay input check.
    ///
    /// Mutation: skip the check push in `RangeGuard::copied`; the out-of-range word is never found.
    #[test]
    fn a_constant_filled_by_a_recorded_copy_is_checked_as_the_copys_result() {
        let mut guard = RangeGuard::new(FP16);
        guard.copied(&WEIGHT, BufferRole::Weight, ElementKind::F32, 4);
        guard.executed(
            "k",
            &[(
                GuardArg {
                    buffer: WEIGHT,
                    role: BufferRole::Weight,
                    elements: 4,
                    converts: true,
                },
                ElementKind::F32,
            )],
            &[(
                GuardArg {
                    buffer: OUTPUT,
                    role: BufferRole::Output,
                    elements: 4,
                    converts: true,
                },
                ElementKind::F32,
            )],
        );
        let ranges = guard.finished();
        guard
            .verify(&ranges, Direction::Input, |_, _| -> Result<_, Read> {
                panic!("no input is read")
            })
            .unwrap();
        let Read(refused) = guard
            .verify(&ranges, Direction::Result, |buffer, _| {
                Ok::<_, Read>(if *buffer == WEIGHT {
                    f32_bytes(&[0.0, 0.0, 0.0, 70_000.0])
                } else {
                    f32_bytes(&[0.0; 4])
                })
            })
            .unwrap_err();
        assert!(
            matches!(&refused, RangeViolation::Replay { key, index: 3, .. } if key == "copy"),
            "{refused:?}"
        );
    }
}
