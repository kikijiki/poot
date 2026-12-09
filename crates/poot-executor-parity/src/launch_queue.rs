//! POOT-1254, POOT-1691, POOT-1695, POOT-1707: whether a replay call waits for the device where the device says it
//! waited on nothing, on a queue of replays deep enough to fill a driver's launch queue. A device whose replay waits
//! on nothing of its own states a `Device::blocked_time` that a replay leaves unchanged, and states none where its
//! driver may have held a call. This holds it to what it states. A device lane measures its own device with
//! [`measure_deep_launch_queue`] and judges the figures with [`DeepQueueTiming::check`]. The tests of this module
//! run the same measurement and the same rule on drivers of known behaviour on a virtual clock, so what the rule
//! refuses is shown with no GPU.
//!
//! The device's total is read around each call. The calls of the deep queue it states a total for must be those
//! from its start up to the first it states none for: with no synchronize between them the queue only grows.
//! Across them the total must not move. Those calls, and no later one, are judged.
//!
//! One launch must take the device far longer than the host takes to submit it: a call that waits for a launch is
//! then much slower than one that does not. The cost of a call that waits for nothing is the median call of a
//! short queue, too short to fill anything. When that one reading comes within [`ALONE_OVER_SUBMIT`] of the
//! launch alone, the window is read once more and the refusal rests on the second reading alone: a transient
//! that inflated the first window is not the run's submission cost, while the two cases the guard exists for -
//! a queue whose every call blocks, and a fixture whose launch is not ten times a quiet submission - read the
//! same in both windows.
//!
//! The rule is on host times, so a slow call does not show what slowed it. Every queue over a bound is refused.
//! When one or two slow calls that stand out from all the others account for that, the refusal is inconclusive
//! and names no cause ([`QueueRefusal::FewSlowCalls`]).
//!
//! What the rule cannot see: a few blocking calls among those it judges. Of a device that states a total for all
//! 4096 calls, once about 3000 launches are pending: with a launch that runs ten times as long as it takes to
//! submit, a queue that blocks its last 58 calls still passes (28 at twenty times, 14 at forty, 7 at a hundred),
//! and waits for whole batches of launches pass no more blocked calls than that. A single blocked call is limited
//! only by the bounds on the calls' total and on the queue's depth: at ten times, where the depth rule refuses
//! first, one that waits for 600 launches passes (30 ms on the virtual queue, with about 3100 launches pending),
//! and at forty times, where the total bound does, one that waits for 200. A single slow call is not judged by
//! itself, because the host can stall any one call. The printed slowest calls and first slow call are for whoever
//! reads the run to explain. Of the calls a device states nothing for, the rule says nothing: the printed first
//! call over half a launch, or over three median short-queue calls, in the whole queue shows a run how far past
//! the device's own bound its driver held a call.
//!
//! "Ten times" is the launch's run over its submission. The guard measures a launch run alone, which also holds
//! a synchronize, so the true ratio can be lower: with a synchronize of 40 us, a submission of 5 us and a
//! launch five times that, a queue that blocks its last 128 calls passes. In a run's figures, the queue's total
//! over 4096 is the better estimate of one launch's time on the device.

use std::fmt;
use std::ops::Range;
use std::time::Duration;

/// Replays queued without a synchronize: past the depth at which a driver's launch queue could fill.
const DEEP_REPLAYS: u32 = 4096;
/// Replays of the short queue.
const SHORT_REPLAYS: u32 = 16;
/// Consecutive calls of the deep queue judged together, so a launch that starts to block late cannot hide
/// behind the many quick calls before it.
const STRETCH_CALLS: u32 = 256;
/// One launch run alone must take at least this many median short-queue calls.
const ALONE_OVER_SUBMIT: u32 = 10;
/// Calls may take this many median short-queue calls each, on average. A single call over it is a slow call.
const PACED_OVER_SUBMIT: u32 = 3;
/// The most slow calls whose time says nothing about what slowed them.
const FEW_CALLS: usize = 2;
/// A slow call stands out when it takes more than this many times as long as every slow call beside it.
const STAND_OUT: u32 = 2;
/// How many of the slowest calls the figures list.
const LISTED_CALLS: usize = 8;
/// The device must take at least this many times as long to run the judged replays as their calls took. About
/// three quarters of them were then still pending when the last of those calls returned.
const END_OVER_LAUNCHED: u32 = 4;

/// What the measurement drives: one recorded launch on one device, and the clock it is timed on.
pub trait ReplayQueue {
    /// The device's error.
    type Error;
    /// Open a step.
    fn begin_step(&mut self) -> Result<(), Self::Error>;
    /// Replay the recorded launch, without waiting for it.
    fn replay(&mut self) -> Result<(), Self::Error>;
    /// Wait for every replay so far.
    fn synchronize(&mut self) -> Result<(), Self::Error>;
    /// The device's total of the time its replays have blocked (`Device::blocked_time`).
    fn blocked_time(&self) -> Option<Duration>;
    /// Host time since a fixed origin.
    fn now(&self) -> Duration;
}

/// The host times of one deep-queue measurement. Its `Display` is the figures a run's receipt quotes.
#[derive(Debug)]
pub struct DeepQueueTiming {
    /// One launch run alone: from its call to the end of the synchronize after it.
    alone: Duration,
    /// The median call of the short window: its second reading when the first came within
    /// [`ALONE_OVER_SUBMIT`] of the launch alone and was read again.
    submit: Duration,
    /// Each call of the deep queue.
    calls: Vec<Duration>,
    /// The calls from the start of the deep queue up to the first the device states no total for: those judged.
    stated: usize,
    /// The calls after that first one that the device states a total for again: the first, and how many.
    stated_again: Option<(usize, usize)>,
    /// The calls of the short queue the device states no total for.
    unstated_short: usize,
    /// The calls of the short queue and the judged ones across which the device's total moved.
    moved: usize,
    /// From before the first deep call to the return of the last judged one.
    judged_launched: Duration,
    /// From the same start to the return of the last.
    launched: Duration,
    /// From the same start to the end of the synchronize.
    total: Duration,
}

/// One replay call, as the queue's clock and the device's total saw it.
#[derive(Clone, Copy)]
struct Call {
    wall: Duration,
    /// Whether the device's total moved across the call; `None` when it stated none before or after it.
    moved: Option<bool>,
}

/// One replay call, timed.
fn timed_call<Q: ReplayQueue>(queue: &mut Q) -> Result<Call, Q::Error> {
    let before = queue.blocked_time();
    let started = queue.now();
    queue.replay()?;
    let wall = queue.now() - started;
    let moved = before
        .zip(queue.blocked_time())
        .map(|(before, after)| after != before);
    Ok(Call { wall, moved })
}

/// Replay [`SHORT_REPLAYS`] calls of a short queue with a synchronize after them: the calls and their median
/// wall time - what a call costs when it waits for nothing.
fn short_window<Q: ReplayQueue>(queue: &mut Q) -> Result<(Vec<Call>, Duration), Q::Error> {
    let mut short = Vec::with_capacity(SHORT_REPLAYS as usize);
    for _ in 0..SHORT_REPLAYS {
        short.push(timed_call(queue)?);
    }
    queue.synchronize()?;
    let mut walls: Vec<Duration> = short.iter().map(|call| call.wall).collect();
    walls.sort();
    Ok((short, walls[walls.len() / 2]))
}

/// Replay once to warm up, once alone, a short queue, then 4096 times with no synchronize between the calls.
pub fn measure_deep_launch_queue<Q: ReplayQueue>(
    queue: &mut Q,
) -> Result<DeepQueueTiming, Q::Error> {
    queue.begin_step()?;
    queue.replay()?;
    queue.synchronize()?;

    let started = queue.now();
    queue.replay()?;
    queue.synchronize()?;
    let alone = queue.now() - started;

    let (mut short, mut submit) = short_window(queue)?;
    // One re-read when the first window refuses the margin: its median can be inflated by a transient
    // (a host stall, a clock dip) that the deep queue, seconds long, never shows. The refusal then rests
    // on the second reading alone; both cases `NoMargin` exists for read the same in every window, so a
    // re-read cannot let either through.
    if alone < submit * ALONE_OVER_SUBMIT {
        let (reread, quiet) = short_window(queue)?;
        short = reread;
        submit = quiet;
    }

    queue.begin_step()?;
    let mut deep = Vec::with_capacity(DEEP_REPLAYS as usize);
    let mut stated = 0;
    let mut judged_launched = Duration::ZERO;
    let started = queue.now();
    for at in 0..DEEP_REPLAYS as usize {
        let call = timed_call(queue)?;
        if stated == at && call.moved.is_some() {
            stated += 1;
            judged_launched = queue.now() - started;
        }
        deep.push(call);
    }
    let launched = queue.now() - started;
    queue.synchronize()?;
    let total = queue.now() - started;

    let mut again = (stated..deep.len()).filter(|&at| deep[at].moved.is_some());
    Ok(DeepQueueTiming {
        alone,
        submit,
        calls: deep.iter().map(|call| call.wall).collect(),
        stated,
        stated_again: again.next().map(|first| (first, 1 + again.count())),
        unstated_short: short.iter().filter(|call| call.moved.is_none()).count(),
        moved: short
            .iter()
            .chain(&deep[..stated])
            .filter(|call| call.moved == Some(true))
            .count(),
        judged_launched,
        launched,
        total,
    })
}

/// One call of the deep queue.
#[derive(Clone, Copy, Debug)]
pub struct DeepCall {
    /// Its place, counted from the start of the deep queue.
    at: usize,
    /// Its wall time.
    took: Duration,
}

impl fmt::Display for DeepCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} (deep call {})", self.took, self.at)
    }
}

/// Calls of the deep queue, as a list.
#[derive(Debug)]
pub struct DeepCalls(Vec<DeepCall>);

impl fmt::Display for DeepCalls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (position, call) in self.0.iter().enumerate() {
            let separator = if position == 0 { "" } else { ", " };
            write!(f, "{separator}{call}")?;
        }
        Ok(())
    }
}

/// A rule the figures of the judged calls break, as measured, with no reading of why.
#[derive(Clone, Copy, Debug)]
pub enum Excess {
    /// The judged calls, taken together.
    QueueTime {
        /// How many there are.
        calls: usize,
        /// The time they took.
        launched: Duration,
        /// The most they may take.
        bound: Duration,
    },
    /// The slowest stretch of consecutive judged calls.
    StretchTime {
        /// The stretch's first call, counted from the start of the deep queue.
        first: usize,
        /// How many calls the stretch holds.
        calls: usize,
        /// The stretch's time without its slowest call.
        took: Duration,
        /// The most it may take.
        bound: Duration,
    },
    /// The judged calls against the time the device took to run as many replays.
    Depth {
        /// How many there are.
        calls: usize,
        /// The time they took.
        launched: Duration,
        /// The time the device took to run as many replays.
        run: Duration,
    },
}

impl fmt::Display for Excess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueTime {
                calls,
                launched,
                bound,
            } => write!(
                f,
                "the {calls} replay calls took {launched:?}, over the bound {bound:?}"
            ),
            Self::StretchTime {
                first,
                calls,
                took,
                bound,
            } => write!(
                f,
                "the {calls} replay calls from deep call {first} took {took:?} without the slowest of them, over \
                 the bound {bound:?}"
            ),
            Self::Depth {
                calls,
                launched,
                run,
            } => write!(
                f,
                "the {calls} replay calls took {launched:?}, and the device ran as many replays in {run:?}, less \
                 than {END_OVER_LAUNCHED} times that"
            ),
        }
    }
}

/// Why a deep queue does not show that its replay calls waited on nothing where `Device::blocked_time` says so. A
/// refusal on what the device stated, or on calls over a bound that no one or two slow calls account for, names
/// `Device::blocked_time`; one that starts with "inconclusive" does not.
#[derive(Debug, thiserror::Error)]
pub enum QueueRefusal {
    /// The device states no total for calls of the short queue.
    #[error(
        "`Device::blocked_time` was `None` around {calls} of the {SHORT_REPLAYS} calls of the short queue, which \
         queues too little to come near a bound"
    )]
    ShortQueueUnstated {
        /// How many calls.
        calls: usize,
    },
    /// The device states no total from the first call of the deep queue.
    #[error(
        "`Device::blocked_time` was `None` from the first call of the deep queue, which starts empty: the device \
         states nothing to hold"
    )]
    NothingStated,
    /// The device states a total again after it stated none, with no synchronize between.
    #[error(
        "`Device::blocked_time` states a total again around {calls} calls, from deep call {first} on, after it \
         stated none, with no synchronize between: the queue only grew"
    )]
    StatedAgain {
        /// The first such call.
        first: usize,
        /// How many there are.
        calls: usize,
    },
    /// The device's total moved across calls.
    #[error(
        "`Device::blocked_time` moved across {calls} replay calls, which wait on nothing of the device's own"
    )]
    Moved {
        /// How many calls.
        calls: usize,
    },
    /// A launch run alone is not far slower than a short-queue call, so a call that blocks would not stand out.
    /// Every call blocking looks like this too.
    #[error(
        "inconclusive: one launch run alone takes {alone:?}, less than {ALONE_OVER_SUBMIT} times the short \
         queue's median call {submit:?}. A median close to the time alone means every call blocks: the calls \
         wait for the device. A median far below it, but not {ALONE_OVER_SUBMIT} times below, means the \
         fixture is too light for this GPU"
    )]
    NoMargin {
        /// The time of one launch run alone.
        alone: Duration,
        /// The median call of the short queue.
        submit: Duration,
    },
    /// The figures break a rule, and taking one or two slow calls that stand out from all the other slow calls
    /// out of the call sums (with the queue's total time left as measured) leaves the bounds satisfied: too few
    /// to say what slowed them.
    #[error(
        "inconclusive: {excess}. With these calls taken out of the call sums and the queue's total time left as \
         measured, the bounds hold: {calls}. One or two slow calls do not show what slowed them; keep this run's \
         figures"
    )]
    FewSlowCalls {
        /// The first rule the figures break.
        excess: Excess,
        /// The one or two calls.
        calls: DeepCalls,
    },
    /// The judged calls, taken together, were too slow.
    #[error(
        "`Device::blocked_time` says these replays waited on nothing, but the {calls} replay calls it states a \
         total for took {launched:?} of the {total:?} the whole queue needed, longer than the bound {bound:?} \
         ({PACED_OVER_SUBMIT} median short-queue calls each), and no one or two calls that stand out account for \
         it: either replays waited for the device or the host stalled that many calls; read the slow calls in \
         the figures"
    )]
    Paced {
        /// How many calls the device states a total for.
        calls: usize,
        /// The time they took.
        launched: Duration,
        /// The most they may take.
        bound: Duration,
        /// The time to the end of the final synchronize.
        total: Duration,
    },
    /// One stretch of consecutive judged calls was too slow.
    #[error(
        "`Device::blocked_time` says these replays waited on nothing, but the {calls} replay calls from deep call \
         {first} took {took:?} without the slowest of them, longer than the bound {bound:?} ({PACED_OVER_SUBMIT} \
         median short-queue calls each), and no one or two calls that stand out account for it: either replays \
         waited for the device or the host stalled that many calls; read the slow calls in the figures"
    )]
    PacedStretch {
        /// The stretch's first call, counted from the start of the deep queue.
        first: usize,
        /// How many calls the stretch holds.
        calls: usize,
        /// The stretch's time without its slowest call.
        took: Duration,
        /// The most it may take.
        bound: Duration,
    },
    /// The device was never far behind the host over the judged calls, so quick calls show nothing about a deep
    /// queue.
    #[error(
        "inconclusive: the {calls} replay calls the device states a total for took {launched:?}, and the device \
         ran as many replays in {run:?}, less than {END_OVER_LAUNCHED} times that, so too few were ever pending \
         and the depth claim is unproven. The fixture is too light for this GPU, or the calls wait for launches \
         shorter than {PACED_OVER_SUBMIT} short-queue calls"
    )]
    ShallowQueue {
        /// How many calls the device states a total for.
        calls: usize,
        /// The time they took.
        launched: Duration,
        /// The time the device took to run as many replays.
        run: Duration,
    },
}

/// The slowest stretch of a deep queue.
struct Stretch {
    first: usize,
    /// The stretch's time without its slowest call: one call the host stalled does not condemn a stretch.
    rest: Duration,
}

impl DeepQueueTiming {
    /// A call that takes longer than this is slow.
    fn slow_over(&self) -> Duration {
        self.submit * PACED_OVER_SUBMIT
    }

    /// How many calls from the start of the deep queue the device states a total for: those judged.
    pub fn stated_calls(&self) -> usize {
        self.stated
    }

    /// The judged calls, as a count of replays. At most [`DEEP_REPLAYS`].
    fn judged(&self) -> u32 {
        self.stated as u32
    }

    /// The most the judged calls may take together.
    fn queue_bound(&self) -> Duration {
        self.submit * (PACED_OVER_SUBMIT * self.judged())
    }

    /// How many consecutive judged calls a stretch holds.
    fn stretch_calls(&self) -> usize {
        self.stated.min(STRETCH_CALLS as usize)
    }

    /// The most a stretch may take without its slowest call.
    fn stretch_bound(&self) -> Duration {
        self.submit * (PACED_OVER_SUBMIT * self.judged().min(STRETCH_CALLS).saturating_sub(1))
    }

    /// The time the device took to run as many replays as were judged, at the pace of the whole queue.
    fn judged_run(&self) -> Duration {
        self.total * self.judged() / DEEP_REPLAYS
    }

    /// Whether the device was still far behind a host whose judged calls took `launched`.
    fn got_deep(&self, launched: Duration) -> bool {
        self.judged_run() >= launched * END_OVER_LAUNCHED
    }

    /// Every stretch of consecutive judged calls.
    fn stretches(&self) -> impl Iterator<Item = Range<usize>> {
        let calls = self.stretch_calls();
        (0..=self.stated - calls).map(move |first| first..first + calls)
    }

    /// The time of `stretch` without its slowest call: one call the host stalled does not condemn a stretch.
    fn without_slowest(&self, stretch: Range<usize>) -> Duration {
        let calls = &self.calls[stretch];
        let sum: Duration = calls.iter().sum();
        sum - calls.iter().copied().max().unwrap_or_default()
    }

    fn slowest_stretch(&self) -> Stretch {
        let mut slowest = Stretch {
            first: 0,
            rest: Duration::ZERO,
        };
        for stretch in self.stretches() {
            let first = stretch.start;
            let rest = self.without_slowest(stretch);
            if rest > slowest.rest {
                slowest = Stretch { first, rest };
            }
        }
        slowest
    }

    /// The `count` slowest calls of `span`, slowest first, calls of equal time in queue order.
    fn slowest_calls(&self, span: Range<usize>, count: usize) -> Vec<DeepCall> {
        let mut calls: Vec<DeepCall> = span
            .map(|at| DeepCall {
                at,
                took: self.calls[at],
            })
            .collect();
        calls.sort_by_key(|call| std::cmp::Reverse(call.took));
        calls.truncate(count);
        calls
    }

    /// The first rule of the judged calls that the figures break.
    fn broken_rule(&self) -> Option<Excess> {
        let (calls, launched) = (self.stated, self.judged_launched);
        let bound = self.queue_bound();
        if launched > bound {
            return Some(Excess::QueueTime {
                calls,
                launched,
                bound,
            });
        }
        let stretch = self.slowest_stretch();
        let bound = self.stretch_bound();
        if stretch.rest > bound {
            return Some(Excess::StretchTime {
                first: stretch.first,
                calls: self.stretch_calls(),
                took: stretch.rest,
                bound,
            });
        }
        if !self.got_deep(launched) {
            return Some(Excess::Depth {
                calls,
                launched,
                run: self.judged_run(),
            });
        }
        None
    }

    /// Whether the bounds hold with the calls of `held` taken out of the call sums and `self.total` left as
    /// measured. `over` are the stretches over their bound.
    fn bounds_hold_without(&self, held: &[DeepCall], over: &[Range<usize>]) -> bool {
        let launched = self.judged_launched - held.iter().map(|call| call.took).sum::<Duration>();
        launched <= self.queue_bound()
            && self.got_deep(launched)
            && over.iter().all(|stretch| {
                let theirs: Duration = held
                    .iter()
                    .filter(|call| stretch.contains(&call.at))
                    .map(|call| call.took)
                    .sum();
                self.calls[stretch.clone()].iter().sum::<Duration>() - theirs
                    <= self.stretch_bound()
            })
    }

    /// The one or two calls that account for a refusal, if there are such calls: slow ones, without which in the
    /// call sums (and with `self.total` left as measured) the bounds hold, and which stand out, each more than
    /// [`STAND_OUT`] times as long as every other slow call under the broken rules. Calls of like length are a
    /// pattern, even where two of them would be enough to bring the figures within a bound.
    fn few_calls_that_account(&self) -> Option<DeepCalls> {
        let over: Vec<Range<usize>> = self
            .stretches()
            .filter(|stretch| self.without_slowest(stretch.clone()) > self.stretch_bound())
            .collect();
        // The calls under the broken rules: where only stretches are over, those from the first of them to the
        // last; otherwise all the judged ones.
        let under = match (over.first(), over.last()) {
            (Some(first), Some(last))
                if self.judged_launched <= self.queue_bound()
                    && self.got_deep(self.judged_launched) =>
            {
                first.start..last.end
            }
            _ => 0..self.stated,
        };
        let mut slowest = self.slowest_calls(under, FEW_CALLS + 1);
        slowest.retain(|call| call.took > self.slow_over());
        (1..=FEW_CALLS.min(slowest.len())).find_map(|count| {
            let (held, others) = slowest.split_at(count);
            let stand_out = others
                .first()
                .is_none_or(|next| held[count - 1].took > next.took * STAND_OUT);
            (stand_out && self.bounds_hold_without(held, &over)).then(|| {
                let mut held = held.to_vec();
                held.sort_by_key(|call| call.at);
                DeepCalls(held)
            })
        })
    }

    /// Hold the claim that the calls the device states a total for waited on nothing. A device that states none for
    /// the short queue or from the start of the deep one, that states one again with no synchronize, or whose
    /// total moves, is refused first. A wait in a judged call is refused whether every call blocks
    /// ([`QueueRefusal::NoMargin`]), the judged calls as a whole do ([`QueueRefusal::Paced`]) or only later ones
    /// ([`QueueRefusal::PacedStretch`]). Where one or two slow calls account for what broke, the refusal is
    /// [`QueueRefusal::FewSlowCalls`]. Quick calls pass only if the device was far behind the host over them.
    pub fn check(&self) -> Result<(), QueueRefusal> {
        let Self {
            alone,
            submit,
            stated,
            stated_again,
            unstated_short,
            moved,
            ..
        } = *self;
        if unstated_short > 0 {
            return Err(QueueRefusal::ShortQueueUnstated {
                calls: unstated_short,
            });
        }
        if stated == 0 {
            return Err(QueueRefusal::NothingStated);
        }
        if let Some((first, calls)) = stated_again {
            return Err(QueueRefusal::StatedAgain { first, calls });
        }
        if moved > 0 {
            return Err(QueueRefusal::Moved { calls: moved });
        }
        if alone < submit * ALONE_OVER_SUBMIT {
            return Err(QueueRefusal::NoMargin { alone, submit });
        }
        let Some(excess) = self.broken_rule() else {
            return Ok(());
        };
        if let Some(calls) = self.few_calls_that_account() {
            return Err(QueueRefusal::FewSlowCalls { excess, calls });
        }
        Err(match excess {
            Excess::QueueTime {
                calls,
                launched,
                bound,
            } => QueueRefusal::Paced {
                calls,
                launched,
                bound,
                total: self.total,
            },
            Excess::StretchTime {
                first,
                calls,
                took,
                bound,
            } => QueueRefusal::PacedStretch {
                first,
                calls,
                took,
                bound,
            },
            Excess::Depth {
                calls,
                launched,
                run,
            } => QueueRefusal::ShallowQueue {
                calls,
                launched,
                run,
            },
        })
    }
}

impl fmt::Display for DeepQueueTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            alone,
            submit,
            calls,
            stated,
            judged_launched,
            launched,
            total,
            ..
        } = self;
        let half_a_launch = *alone / 2;
        let slow_over = self.slow_over();
        let judged = &calls[..*stated];
        let over_half = judged.iter().filter(|&&call| call > half_a_launch);
        let over_slow = judged.iter().filter(|&&call| call > slow_over);
        let first_over_half = calls.iter().position(|&call| call > half_a_launch);
        let first_over_slow = calls.iter().position(|&call| call > slow_over);
        let stretch = self.slowest_stretch();
        write!(
            f,
            "{} replays returned in {launched:?} of {total:?}; one launch alone {alone:?}, a short queue's \
             median call {submit:?}; the device states a total for the first {stated} calls, which returned in \
             {judged_launched:?}; among them: calls over half a launch: {}, over {PACED_OVER_SUBMIT} median \
             short-queue calls: {}; slowest {} calls in a row without their slowest {:?} (from deep call {}); \
             slowest {LISTED_CALLS} calls: {}; first call over half a launch in the whole queue: \
             {first_over_half:?}, over {PACED_OVER_SUBMIT} median short-queue calls: {first_over_slow:?}",
            calls.len(),
            over_half.count(),
            over_slow.count(),
            self.stretch_calls(),
            stretch.rest,
            stretch.first,
            DeepCalls(self.slowest_calls(0..*stated, LISTED_CALLS)),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    const fn us(micros: u64) -> Duration {
        Duration::from_micros(micros)
    }

    /// What a device of the virtual queue states of its blocked time.
    #[derive(Clone, Copy)]
    enum States {
        /// A total no call moves, while no more than this many replays have run since the last synchronize.
        Below(usize),
        /// A total no call moves, while no more than this many replays have run at all.
        Until(usize),
        /// A total no call moves, except when exactly this many replays have run: none then.
        AllBut(usize),
        /// A total every replay moves.
        Moving,
    }

    /// How a driver of the virtual queue behaves.
    #[derive(Clone, Copy)]
    struct Driver {
        /// The most launches it holds pending: a call on a full queue waits for the device.
        depth: usize,
        /// How many launches a call on a full queue waits for.
        drain: usize,
        /// What the device states of its blocked time.
        states: States,
        /// Every call after this many replays also synchronizes before it returns.
        synchronizes_after: usize,
        /// Replays the host stalls: the call of the deep queue, and for how long.
        stalls: &'static [(usize, Duration)],
        /// Absolute replay numbers (1-based: 1 warm-up, 2 alone, 3.. the short window) the host stalls,
        /// and for how long: a transient inside the short window itself.
        short_stalls: &'static [(usize, Duration)],
    }

    /// A driver that never blocks, under a device that states a total for every call.
    const NEVER_BLOCKS: Driver = Driver {
        depth: usize::MAX,
        drain: 1,
        states: States::Below(usize::MAX),
        synchronizes_after: usize::MAX,
        stalls: &[],
        short_stalls: &[],
    };

    /// The replays before the deep queue when the guard read its short window once: the warm-up, the
    /// launch alone and the window's sixteen calls. Every test here reads a quiet window, so this holds
    /// for the `States` cases below; deep stalls do not use it - `VirtualQueue` anchors them at the
    /// second `begin_step`, where the deep queue actually starts, so a re-read's extra window cannot
    /// shift them (`deep_stalls_anchor_where_the_deep_queue_starts`).
    const BEFORE_DEEP: usize = 2 + SHORT_REPLAYS as usize;

    /// A device that runs its launches one after another, and the host that submits them, on a virtual clock.
    struct VirtualQueue {
        driver: Driver,
        submit: Duration,
        execute: Duration,
        /// What a synchronize costs beyond the wait for the device.
        sync: Duration,
        now: Duration,
        /// When each launch so far ends on the device.
        ends: Vec<Duration>,
        /// The replays since the last synchronize.
        since_synchronize: usize,
        /// The absolute replay number (1-based) of the deep queue's first call: anchored at the second
        /// `begin_step`, which `measure_deep_launch_queue` issues after the short window and any re-read,
        /// so a deep stall lands on the call it names however many replays the guard's windows read.
        /// `usize::MAX` until then, which matches no replay.
        deep_from: usize,
    }

    impl ReplayQueue for VirtualQueue {
        type Error = Infallible;

        fn begin_step(&mut self) -> Result<(), Infallible> {
            // The first `begin_step` of `measure_deep_launch_queue` runs before any replay and anchors
            // nothing; the second opens the deep queue - after the short window and any re-read - and
            // anchors the deep stalls to the replay that follows it.
            if !self.ends.is_empty() {
                self.deep_from = self.ends.len() + 1;
            }
            Ok(())
        }

        fn replay(&mut self) -> Result<(), Infallible> {
            let pending = self.ends.len() - self.ends.partition_point(|&end| end <= self.now);
            if pending >= self.driver.depth {
                let room = self.driver.depth - self.driver.drain;
                self.now = self.ends[self.ends.len() - room - 1];
            }
            self.now += self.submit;
            let replay = self.ends.len() + 1;
            for &(at, by) in self.driver.short_stalls {
                if replay == at {
                    self.now += by;
                }
            }
            for &(deep_call, by) in self.driver.stalls {
                if replay == self.deep_from.saturating_add(deep_call) {
                    self.now += by;
                }
            }
            let free = self.ends.last().copied().unwrap_or_default();
            self.ends.push(free.max(self.now) + self.execute);
            self.since_synchronize += 1;
            if replay > self.driver.synchronizes_after {
                self.synchronize()?;
            }
            Ok(())
        }

        fn synchronize(&mut self) -> Result<(), Infallible> {
            let end = self.ends.last().copied().unwrap_or_default();
            self.now = self.now.max(end) + self.sync;
            self.since_synchronize = 0;
            Ok(())
        }

        fn blocked_time(&self) -> Option<Duration> {
            let states = match self.driver.states {
                States::Below(replays) => self.since_synchronize <= replays,
                States::Until(replays) => self.ends.len() <= replays,
                States::AllBut(replays) => self.ends.len() != replays,
                States::Moving => return Some(us(self.ends.len() as u64)),
            };
            states.then_some(Duration::ZERO)
        }

        fn now(&self) -> Duration {
            self.now
        }
    }

    /// The figures of `driver` where a launch takes `submit` to submit, `execute` to run and `sync` to
    /// synchronize.
    fn measure(
        driver: Driver,
        submit: Duration,
        execute: Duration,
        sync: Duration,
    ) -> DeepQueueTiming {
        let mut queue = VirtualQueue {
            driver,
            submit,
            execute,
            sync,
            now: Duration::ZERO,
            ends: Vec::new(),
            since_synchronize: 0,
            deep_from: usize::MAX,
        };
        let Ok(timing) = measure_deep_launch_queue(&mut queue);
        timing
    }

    /// The judgement of [`measure`]'s figures.
    fn judge_at(
        driver: Driver,
        submit: Duration,
        execute: Duration,
        sync: Duration,
    ) -> Result<(), QueueRefusal> {
        let timing = measure(driver, submit, execute, sync);
        println!("{timing}");
        timing.check()
    }

    /// [`judge_at`] with a launch that runs ten times as long as it takes to submit: the least margin the
    /// rule is meant for.
    fn judge(driver: Driver) -> Result<(), QueueRefusal> {
        judge_at(driver, us(5), us(50), us(10))
    }

    /// Mutation: make `stretch_bound` zero; quick calls are refused.
    #[test]
    fn a_driver_that_never_blocks_passes_the_deep_queue() {
        judge(NEVER_BLOCKS).unwrap();
        judge_at(NEVER_BLOCKS, us(5), us(200), us(10)).unwrap();
    }

    /// A device that stops stating a total below the depth at which its driver holds calls: only the calls it
    /// states one for are judged, and they wait on nothing. The pairs are a device's bound and its driver's
    /// depth, in launches. Mutation: in `measure_deep_launch_queue`, count every deep call as stated; the calls
    /// past the driver's depth are judged and the queue is refused as paced.
    #[test]
    fn a_device_that_states_nothing_past_its_bound_is_judged_below_it() {
        for (bound, depth) in [(512, 1022), (102, 204), (32, 64)] {
            let timing = measure(
                Driver {
                    depth,
                    states: States::Below(bound),
                    ..NEVER_BLOCKS
                },
                us(5),
                us(50),
                us(10),
            );
            timing
                .check()
                .unwrap_or_else(|refusal| panic!("bound {bound}: {refusal}"));
            assert_eq!(timing.stated_calls(), bound, "depth {depth}");
        }
    }

    /// A device that states a total for calls its driver holds is refused, whether it states one for every call
    /// or only to a bound past the driver's depth. Mutation: in `broken_rule`, remove the queue's time rule and
    /// the stretch rule; the queue is refused only as shallow.
    #[test]
    fn a_device_that_states_a_total_past_the_depth_its_driver_blocks_at_is_paced() {
        for (bound, depth) in [(usize::MAX, 1022), (2048, 1022), (512, 64)] {
            let refusal = judge(Driver {
                depth,
                states: States::Below(bound),
                ..NEVER_BLOCKS
            })
            .unwrap_err();
            assert!(
                matches!(refusal, QueueRefusal::Paced { .. }),
                "bound {bound}, depth {depth}: {refusal}"
            );
            let text = refusal.to_string();
            assert!(
                text.contains("longer than the bound")
                    && text.contains("either replays waited for the device or the host stalled"),
                "bound {bound}, depth {depth}: {text}"
            );
        }
    }

    /// A device must state a total for the short queue. Mutation: remove the short queue's check from `check`;
    /// the eight deep calls it states pass.
    #[test]
    fn a_device_that_states_no_total_in_the_short_queue_is_refused() {
        let refusal = judge(Driver {
            states: States::Below(8),
            ..NEVER_BLOCKS
        })
        .unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::ShortQueueUnstated { calls: 8 }),
            "{refusal}"
        );
    }

    /// A device that states nothing of the deep queue holds no claim a run could break. Mutation: remove the
    /// check for no stated call from `check`; no call is judged and the queue passes.
    #[test]
    fn a_device_that_states_nothing_of_the_deep_queue_is_refused() {
        let refusal = judge(Driver {
            states: States::Until(BEFORE_DEEP),
            ..NEVER_BLOCKS
        })
        .unwrap_err();
        assert!(matches!(refusal, QueueRefusal::NothingStated), "{refusal}");
    }

    /// A queue only grows until a synchronize, so a device that cannot tell for one call cannot tell for a later
    /// one. Mutation: remove the check for a total stated again from `check`; the calls before the first
    /// unstated one pass.
    #[test]
    fn a_device_that_states_a_total_again_without_a_synchronize_is_refused() {
        let refusal = judge(Driver {
            states: States::AllBut(BEFORE_DEEP + 1000),
            ..NEVER_BLOCKS
        })
        .unwrap_err();
        // Deep calls 999 and 1000 meet the one reading without a total; it states one again from 1001 on.
        assert!(
            matches!(
                refusal,
                QueueRefusal::StatedAgain {
                    first: 1001,
                    calls: 3095
                }
            ),
            "{refusal}"
        );
    }

    /// A replay waits on nothing of the device's own, so a total that moves is no figure to publish. Mutation:
    /// remove the moved total's check from `check`; the queue passes.
    #[test]
    fn a_device_whose_total_moves_is_refused() {
        let refusal = judge(Driver {
            states: States::Moving,
            ..NEVER_BLOCKS
        })
        .unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::Moved { calls: 4112 }),
            "{refusal}"
        );
    }

    /// Every replay synchronizes, so the short queue's calls are as slow as a launch alone and no call can
    /// stand out. Mutation: remove the `NoMargin` check; the refusal is another one, or none.
    #[test]
    fn a_launch_that_blocks_every_call_is_refused_as_blocking() {
        let refusal = judge(Driver {
            synchronizes_after: 0,
            ..NEVER_BLOCKS
        })
        .unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::NoMargin { .. }),
            "{refusal}"
        );
        assert!(refusal.to_string().contains("every call blocks"));
    }

    /// A short window inflated by a transient must not refuse the run: the guard reads the window once more
    /// and the refusal rests on the second reading, whose median the rest of the run agrees with. Mutation:
    /// judge on the first reading alone (drop the re-read from `measure_deep_launch_queue`); the queue is
    /// refused as `NoMargin` on a median that nothing else in the run supports.
    #[test]
    fn a_transiently_inflated_short_window_is_reread_before_it_refuses() {
        judge(Driver {
            // Eight of the sixteen short-window calls (replays 3 to 10) each inflate by 500 us, so that
            // window's median reads 505 us against an alone of 65 us - a reading the guard would refuse.
            short_stalls: const {
                &[
                    (3, us(500)),
                    (4, us(500)),
                    (5, us(500)),
                    (6, us(500)),
                    (7, us(500)),
                    (8, us(500)),
                    (9, us(500)),
                    (10, us(500)),
                ]
            },
            ..NEVER_BLOCKS
        })
        .unwrap();
    }

    /// A fixture whose launch is not [`ALONE_OVER_SUBMIT`] times a quiet submission is refused, whichever
    /// window reads it: the re-read returns the same quiet cost, so it cannot let a too-light fixture through.
    #[test]
    fn a_fixture_that_is_not_ten_times_its_submission_is_refused_as_too_light() {
        let refusal = judge_at(NEVER_BLOCKS, us(5), us(20), us(10)).unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::NoMargin { .. }),
            "{refusal}"
        );
        assert!(
            refusal.to_string().contains("fixture is too light"),
            "{refusal}"
        );
    }

    /// Deep stalls land where the deep queue starts, however many replays the guard's windows read: the
    /// queue anchors them at the second `begin_step`, which `measure_deep_launch_queue` issues after the
    /// short window and any re-read, so a re-read's extra window cannot shift them (the `BEFORE_DEEP`
    /// count covers the no-re-read case only). Mutation: index the stalls at `BEFORE_DEEP + deep_call + 1`
    /// again; with a re-read's thirty-four replays ahead of the queue the stall fires inside the windows
    /// and this test fails.
    #[test]
    fn deep_stalls_anchor_where_the_deep_queue_starts() {
        for windows_read in [0usize, 1] {
            let mut queue = VirtualQueue {
                driver: Driver {
                    stalls: const { &[(0, us(500))] },
                    ..NEVER_BLOCKS
                },
                submit: us(5),
                execute: us(50),
                sync: us(10),
                now: Duration::ZERO,
                ends: Vec::new(),
                since_synchronize: 0,
                deep_from: usize::MAX,
            };
            queue.begin_step().expect("begin");
            let pre = 2 + SHORT_REPLAYS as usize + windows_read * SHORT_REPLAYS as usize;
            for _ in 0..pre {
                queue.replay().expect("window replay");
            }
            assert_eq!(
                queue.now,
                us(5) * pre as u32,
                "windows read: {windows_read}: the deep stall must not fire before the queue opens"
            );
            queue.begin_step().expect("open the deep queue");
            let before = queue.now;
            queue.replay().expect("the deep queue's first call");
            assert_eq!(
                queue.now,
                before + us(5) + us(500),
                "windows read: {windows_read}: the stall fires on the deep queue's first call"
            );
        }
    }

    /// A device that synchronizes inside every replay once more than 64 have run, and states its total unmoved,
    /// leaves the 18 replays before the deep queue alone, so it reaches the pacing assertion. Mutation: in
    /// `broken_rule`, remove the queue's time rule and the stretch rule; the queue is refused only as shallow.
    #[test]
    fn calls_that_synchronize_after_the_64th_replay_are_paced() {
        let refusal = judge(Driver {
            synchronizes_after: 64,
            ..NEVER_BLOCKS
        })
        .unwrap_err();
        assert!(matches!(refusal, QueueRefusal::Paced { .. }), "{refusal}");
        let text = refusal.to_string();
        assert!(
            text.contains("longer than the bound")
                && text.contains("either replays waited for the device or the host stalled"),
            "{text}"
        );
    }

    /// A driver that holds 64 launches pending, or 2100, blocks for most of the deep queue. With 2100 the
    /// calls still return in under half of the queue's time. Mutation: replace `check`'s body with
    /// `launched < total / 2`; the depth of 2100 passes.
    #[test]
    fn a_launch_queue_that_fills_early_is_paced() {
        for depth in [64, 2100] {
            let refusal = judge(Driver {
                depth,
                ..NEVER_BLOCKS
            })
            .unwrap_err();
            assert!(
                matches!(refusal, QueueRefusal::Paced { .. }),
                "depth {depth}: {refusal}"
            );
        }
    }

    /// A driver that starts to block late: the calls as a whole stay within three median calls each, and the
    /// queue still ends more than four times after the last of them, so only the stretches show it. With a
    /// launch of ten submissions, a depth of 3200 pending blocks about the last 540 calls and a depth of 3600
    /// about the last 100; with one of forty, a depth of 3900 blocks about the last 100. Mutation: remove the
    /// stretch rule from `broken_rule`; they pass.
    #[test]
    fn a_launch_queue_that_fills_late_is_paced() {
        for (depth, execute) in [(3200, us(50)), (3600, us(50)), (3900, us(200))] {
            let refusal = judge_at(
                Driver {
                    depth,
                    ..NEVER_BLOCKS
                },
                us(5),
                execute,
                us(10),
            )
            .unwrap_err();
            assert!(
                matches!(refusal, QueueRefusal::PacedStretch { .. }),
                "depth {depth}: {refusal}"
            );
        }
    }

    /// A full queue that waits for 64 launches at once blocks one call in many, and hard. Setting aside one
    /// call of a stretch does not hide it. Mutation: judge each stretch by its median call; it passes.
    #[test]
    fn a_full_queue_that_drains_in_batches_is_paced() {
        let refusal = judge_at(
            Driver {
                depth: 3850,
                drain: 64,
                ..NEVER_BLOCKS
            },
            us(5),
            us(200),
            us(10),
        )
        .unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::PacedStretch { .. }),
            "{refusal}"
        );
    }

    /// The host stalls one call for 5 ms, 100 launches' worth: that is no evidence of a launch that blocks.
    /// Mutation: judge each stretch by all of its calls; the row goes red.
    #[test]
    fn one_stalled_call_does_not_condemn_a_queue() {
        judge(Driver {
            stalls: const { &[(1981, us(5_000))] },
            ..NEVER_BLOCKS
        })
        .unwrap();
    }

    /// A driver that never blocks, on a host that stalls one or two calls past a bound: the queue is refused,
    /// as inconclusive, with those calls, with what was computed and with no cause.
    #[test]
    fn a_refusal_that_one_or_two_slow_calls_account_for_names_no_cause() {
        // The stalls, the submit, run and synchronize times of a launch, and the calls the refusal must name.
        type Case = (
            &'static str,
            &'static [(usize, Duration)],
            (Duration, Duration, Duration),
            &'static [usize],
        );
        const CASES: [Case; 7] = [
            (
                "one stall past the queue's bound",
                &[(1981, us(25_000))],
                (us(3), us(200), us(10)),
                &[1981],
            ),
            (
                "one stall of most of the queue's time",
                &[(1981, us(100_000))],
                (us(5), us(50), us(10)),
                &[1981],
            ),
            (
                "two stalls in one stretch",
                &[(1981, us(1_600)), (2081, us(1_600))],
                (us(3), us(200), us(10)),
                &[1981, 2081],
            ),
            (
                "two stalls past the queue's bound together",
                &[(1981, us(13_000)), (2981, us(13_000))],
                (us(3), us(200), us(10)),
                &[1981, 2981],
            ),
            (
                "one stall under the time bounds that leaves the queue shallow",
                &[(1981, us(35_000))],
                (us(5), us(50), us(10)),
                &[1981],
            ),
            (
                "two stalls in one stretch beside a longer one the bounds allow",
                &[(481, us(20_000)), (1981, us(1_600)), (2081, us(1_600))],
                (us(3), us(200), us(10)),
                &[1981, 2081],
            ),
            (
                "one stall that masks a shallow queue's total time",
                &[(1981, us(100_000))],
                (us(5), us(8), us(60)),
                &[1981],
            ),
        ];
        for (case, stalls, (submit, execute, sync), named) in CASES {
            let driver = Driver {
                stalls,
                ..NEVER_BLOCKS
            };
            let text = judge_at(driver, submit, execute, sync)
                .expect_err(case)
                .to_string();
            assert!(text.starts_with("inconclusive: "), "{case}: {text}");
            assert!(
                text.contains(
                    "With these calls taken out of the call sums and the queue's total time left as measured, \
                     the bounds hold: "
                ),
                "{case}: {text}"
            );
            assert!(!text.contains("every rule holds"), "{case}: {text}");
            for cause in ["wait", "paced", "blocked_time", "stall", "too light"] {
                assert!(!text.contains(cause), "{case} says {cause:?}: {text}");
            }
            for &(at, _) in stalls {
                assert_eq!(
                    text.contains(&format!("(deep call {at})")),
                    named.contains(&at),
                    "{case}, deep call {at}: {text}"
                );
            }
        }
    }

    /// Slow calls that no one or two account for: the refusal states that the calls took longer than the bound
    /// and that either replays waited or the host stalled, without calling it device pacing. Mutations, one for
    /// each case in order: allow three calls; in `bounds_hold_without`, drop the queue's bound, then the
    /// stretches' bound; in `few_calls_that_account`, drop the test that the calls stand out, then lower
    /// `STAND_OUT` to 1.
    #[test]
    fn slow_calls_that_two_do_not_account_for_are_refused_with_the_cause() {
        type Case = (&'static str, &'static [(usize, Duration)]);
        const CASES: [Case; 5] = [
            (
                "three in one stretch",
                &[(1981, us(1_600)), (2031, us(1_600)), (2081, us(1_600))],
            ),
            (
                "two that stand out and a third that keeps the queue over its bound without them",
                &[(981, us(60_000)), (1981, us(60_000)), (2981, us(28_000))],
            ),
            (
                "two that stand out and a third that keeps a stretch over its bound without them",
                &[(3900, us(10_000)), (3950, us(10_000)), (4000, us(3_000))],
            ),
            (
                "sixteen far apart, over the queue's bound by less than one of them",
                const {
                    &{
                        let mut stalls = [(0, us(1_600)); 16];
                        let mut at = 0;
                        while at < stalls.len() {
                            stalls[at].0 = 100 + at * STRETCH_CALLS as usize;
                            at += 1;
                        }
                        stalls
                    }
                },
            ),
            (
                "two in one stretch that are not more than twice a third",
                &[(1981, us(1_600)), (2031, us(1_600)), (2081, us(900))],
            ),
        ];
        for (case, stalls) in CASES {
            let driver = Driver {
                stalls,
                ..NEVER_BLOCKS
            };
            let text = judge_at(driver, us(3), us(200), us(10))
                .expect_err(case)
                .to_string();
            assert!(text.contains("`Device::blocked_time`"), "{case}: {text}");
            assert!(text.contains("longer than the bound"), "{case}: {text}");
            assert!(
                text.contains("either replays waited for the device or the host stalled"),
                "{case}: {text}"
            );
            assert!(!text.contains("paced"), "{case}: {text}");
        }
    }

    /// A queue that fills late is refused by only a little more than one blocked call at some depths: taking
    /// two calls out then brings it within the bound, and the many other slow calls still keep it from ending
    /// as inconclusive over a few calls.
    #[test]
    fn a_full_queue_refused_by_a_narrow_margin_keeps_its_cause() {
        for execute in [us(50), us(52)] {
            let mut refused = 0;
            for depth in 3590..3660 {
                let driver = Driver {
                    depth,
                    ..NEVER_BLOCKS
                };
                let Err(refusal) = measure(driver, us(5), execute, us(10)).check() else {
                    continue;
                };
                refused += 1;
                let text = refusal.to_string();
                assert!(
                    text.contains("`Device::blocked_time`")
                        && text.contains("longer than the bound")
                        && text
                            .contains("either replays waited for the device or the host stalled"),
                    "depth {depth}, launch {execute:?}: {text}"
                );
            }
            assert!(
                (1..70).contains(&refused),
                "launch {execute:?}: the depths must straddle the last one refused, {refused} refused"
            );
        }
    }

    /// Three or more waits of like length are no stray calls, even where two of them would bring the queue
    /// within its bounds: batches of 32 leave three waits at the end, the third inside a stretch's slack, and
    /// batches of 256 leave four, more than a stretch apart, two of which cover the excess of the whole queue.
    /// Mutation: in `few_calls_that_account`, drop the test that the calls stand out.
    #[test]
    fn a_few_batched_waits_of_like_length_keep_their_cause() {
        for (depth, drain) in [(3596, 32), (2665, 256)] {
            let driver = Driver {
                depth,
                drain,
                ..NEVER_BLOCKS
            };
            let text = judge(driver).unwrap_err().to_string();
            assert!(
                text.contains("`Device::blocked_time`")
                    && text.contains("longer than the bound")
                    && text.contains("either replays waited for the device or the host stalled"),
                "depth {depth}, batches of {drain}: {text}"
            );
        }
    }

    /// The figures a receipt quotes, to the letter: how many calls were slow by each measure, which the slowest
    /// were, and where in the queue a call first passed each threshold. Mutation: drop a count, the list or a
    /// first-call place from the `Display`; the text differs.
    #[test]
    fn the_printed_figures_count_and_place_the_slow_calls() {
        // Two stalls past half a launch run alone, and one only past three short-queue calls.
        let passed = Driver {
            stalls: const { &[(1981, us(1_000)), (2981, us(2_000)), (3481, us(20))] },
            ..NEVER_BLOCKS
        };
        let timing = measure(passed, us(5), us(50), us(10));
        timing.check().unwrap();
        assert_eq!(
            timing.to_string(),
            "4096 replays returned in 23.5ms of 204.815ms; one launch alone 65µs, a short queue's median call \
             5µs; the device states a total for the first 4096 calls, which returned in 23.5ms; among them: \
             calls over half a launch: 2, over 3 median short-queue calls: 3; slowest 256 calls in a row \
             without their slowest 1.275ms (from deep call 0); slowest 8 calls: 2.005ms (deep call 2981), \
             1.005ms (deep call 1981), 25µs (deep call 3481), 5µs (deep call 0), 5µs (deep call 1), 5µs (deep \
             call 2), 5µs (deep call 3), 5µs (deep call 4); first call over half a launch in the whole queue: \
             Some(1981), over 3 median short-queue calls: Some(1981)"
        );
        // A device that states a total below a bound, over a driver that holds calls further on: how many calls
        // are judged, and where in the whole queue the driver first held one.
        let bounded = Driver {
            depth: 2000,
            states: States::Below(1024),
            ..NEVER_BLOCKS
        };
        let text = measure(bounded, us(5), us(50), us(10)).to_string();
        assert!(
            text.contains(
                "the device states a total for the first 1024 calls, which returned in 5.12ms;"
            ),
            "{text}"
        );
        assert!(
            text.ends_with(
                "first call over half a launch in the whole queue: Some(2222), over 3 median short-queue \
                 calls: Some(2222)"
            ),
            "{text}"
        );
        // A synchronize longer than a launch runs: no held call is over half of the launch run alone, and the
        // count and first place over three short-queue calls still show them.
        let refused = Driver {
            depth: 3200,
            ..NEVER_BLOCKS
        };
        let timing = measure(refused, us(5), us(50), us(100));
        timing.check().unwrap_err();
        let text = timing.to_string();
        assert!(
            text.contains("calls over half a launch: 0, over 3 median short-queue calls: 541;"),
            "{text}"
        );
        assert!(
            text.ends_with(
                "first call over half a launch in the whole queue: None, over 3 median short-queue calls: \
                 Some(3555)"
            ),
            "{text}"
        );
    }

    /// A launch barely slower than its submission, under a slow synchronize, has the margin when run alone and
    /// never fills a queue. Mutation: remove the depth rule from `broken_rule`; it passes.
    #[test]
    fn a_queue_that_never_got_deep_is_inconclusive() {
        let refusal = judge_at(NEVER_BLOCKS, us(5), us(8), us(60)).unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::ShallowQueue { .. }),
            "{refusal}"
        );
        assert!(refusal.to_string().contains("depth claim is unproven"));
        // Two slow calls in that queue do not account for it: it is as shallow without them. Mutation: in
        // `bounds_hold_without`, drop the depth.
        let two_slow = Driver {
            stalls: const { &[(1000, us(100)), (2000, us(100))] },
            ..NEVER_BLOCKS
        };
        let refusal = judge_at(two_slow, us(5), us(8), us(60)).unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::ShallowQueue { .. }),
            "{refusal}"
        );
        // A device that states a total for 512 calls only is held to the depth of those: the 4096 replays take
        // the device far longer than 512 calls, but 512 of them do not. Mutation: in `got_deep`, compare the
        // time of the whole queue.
        let refusal = judge_at(
            Driver {
                states: States::Below(512),
                ..NEVER_BLOCKS
            },
            us(5),
            us(8),
            us(60),
        )
        .unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::ShallowQueue { calls: 512, .. }),
            "{refusal}"
        );
        // Shallow by less than one call that stands out and is still not slow, at 14 us against the 15 of three
        // short-queue calls: it accounts for nothing. Mutation: in `few_calls_that_account`, take candidates
        // that are not slow.
        let one_longer = Driver {
            stalls: const { &[(1000, us(9))] },
            ..NEVER_BLOCKS
        };
        let by_a_hair = Duration::from_nanos(19_980);
        let refusal = judge_at(one_longer, us(5), by_a_hair, us(60)).unwrap_err();
        assert!(
            matches!(refusal, QueueRefusal::ShallowQueue { .. }),
            "{refusal}"
        );
    }
}
