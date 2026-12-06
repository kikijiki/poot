//! Bounded resident hardware-context table and schedule-aware eviction for `crate::XdnaDevice`.
//!
//! XDNA2 firmware and `amdxdna` enforce a device-global ceiling of 16 simultaneous `xrt::hw_context`
//! handles regardless of column count (measured on Strix Halo / `amdxdna 7.3.5` / firmware `1.1.2.65`:
//! the 17th concurrent context fails with `DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22)`).
//!
//! This module is pure Rust with no XRT dependency so its eviction, drop-order, contention-retry and
//! wedged-slot invariants are verified on every host as well as on real XDNA2 hardware.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::rc::Rc;

/// Maximum number of `xrt::hw_context` handles `crate::XdnaDevice` keeps resident at once.
///
/// Measured on Strix Halo (`amdxdna 7.3.5`, firmware `1.1.2.65`, XRT `2.26.0`): both 8-column `NPU2`
/// and 1-column `NPU2Col1` xclbins allow 16 concurrent hardware contexts device-globally and fail on the
/// 17th with `DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22)`. Keeping `>= 1` context open while
/// swapping at capacity avoids the ~74.5 ms `0 <-> 1` SMU power-gating cliff (~0.30 ms warm swap).
pub(crate) const MAX_RESIDENT_HW_CONTEXTS: usize = 16;

/// Precomputed dispatch positions of every kernel in one closed recording, used for cyclic Belady (MIN)
/// next-use eviction during replay.
pub(crate) struct ScheduleIndex {
    len: usize,
    positions: HashMap<u64, Vec<usize>>,
}

impl ScheduleIndex {
    /// Build a schedule index for a recording of `len` operations whose dispatch steps yield
    /// `(op_idx, kernel_id)` in ascending `op_idx` order.
    pub(crate) fn from_dispatches(
        len: usize,
        dispatches: impl IntoIterator<Item = (usize, u64)>,
    ) -> Self {
        let mut positions: HashMap<u64, Vec<usize>> = HashMap::new();
        for (op_idx, kernel_id) in dispatches {
            debug_assert!(op_idx < len, "dispatch index out of recording bounds");
            let list = positions.entry(kernel_id).or_default();
            debug_assert!(
                list.last().is_none_or(|&prev| prev < op_idx),
                "dispatch indices must be strictly ascending"
            );
            list.push(op_idx);
        }
        Self { len, positions }
    }

    /// Cyclic distance from `op_idx` to the next use of `kernel_id` in this recording, wrapping from the
    /// end of the recording to the start of the next replay. Returns `usize::MAX` if `kernel_id` does not
    /// appear in this recording.
    pub(crate) fn next_use_distance(&self, kernel_id: u64, op_idx: usize) -> usize {
        let Some(list) = self.positions.get(&kernel_id) else {
            return usize::MAX;
        };
        let Some(&first) = list.first() else {
            return usize::MAX;
        };
        let next = list.partition_point(|&p| p <= op_idx);
        if next < list.len() {
            list[next] - op_idx
        } else {
            self.len.saturating_sub(op_idx) + first
        }
    }
}

/// One resident hardware context and the recording-scoped run handles built over it.
///
/// `runs` is cleared inside [`Drop`] before `active` is dropped, guaranteeing that every `xrt::run`
/// releases its reference to `xrt::hw_context` before `poot_xrt_active_free` destroys the context so
/// `AMDXDNA_DESTROY_HWCTX` executes synchronously on eviction.
pub(crate) struct ActiveSlot<A, R> {
    kernel_id: u64,
    last_used: u64,
    pub(crate) wedged: bool,
    runs: HashMap<u64, R>,
    active: Rc<A>,
}

impl<A, R> ActiveSlot<A, R> {
    /// Return the cached run object for `recording_id`, building and caching it via `build` if absent.
    pub(crate) fn get_or_build_run<E>(
        &mut self,
        recording_id: u64,
        build: impl FnOnce(Rc<A>) -> Result<R, E>,
    ) -> Result<&R, E> {
        if !self.runs.contains_key(&recording_id) {
            let run = build(Rc::clone(&self.active))?;
            self.runs.insert(recording_id, run);
        }
        Ok(&self.runs[&recording_id])
    }
}

impl<A, R> Drop for ActiveSlot<A, R> {
    fn drop(&mut self) {
        self.runs.clear();
        debug_assert_eq!(
            Rc::strong_count(&self.active),
            1,
            "every run handle must drop before its active hardware context"
        );
    }
}

/// Bounded table of resident hardware contexts.
pub(crate) struct ContextTable<A, R> {
    max_resident: usize,
    slots: Vec<ActiveSlot<A, R>>,
    tick: u64,
    pub(crate) poisoned: bool,
    evictions: u64,
    peak_resident: usize,
}

impl<A, R> ContextTable<A, R> {
    pub(crate) fn new(max_resident: usize) -> Self {
        assert!(
            max_resident >= 1,
            "context table capacity must be at least 1"
        );
        Self {
            max_resident,
            slots: Vec::with_capacity(max_resident.min(MAX_RESIDENT_HW_CONTEXTS)),
            tick: 0,
            poisoned: false,
            evictions: 0,
            peak_resident: 0,
        }
    }

    pub(crate) fn max_resident(&self) -> usize {
        self.max_resident
    }

    pub(crate) fn resident_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn is_resident(&self, kernel_id: u64) -> bool {
        self.slots.iter().any(|slot| slot.kernel_id == kernel_id)
    }

    /// Ensure `kernel_id` has a resident hardware context, evicting a non-wedged victim if at capacity or
    /// if external processes hold global hardware-context slots.
    ///
    /// With `Some((schedule, op_idx))`, victims are chosen by Belady's MIN policy (farthest cyclic next
    /// use, tie-breaking by least-recently-used). With `None`, victims are chosen by pure LRU.
    pub(crate) fn ensure_resident<E>(
        &mut self,
        kernel_id: u64,
        schedule: Option<(&ScheduleIndex, usize)>,
        mut open: impl FnMut() -> Result<A, E>,
    ) -> Result<&mut ActiveSlot<A, R>, E> {
        if let Some(idx) = self.slots.iter().position(|s| s.kernel_id == kernel_id) {
            self.tick += 1;
            self.slots[idx].last_used = self.tick;
            return Ok(&mut self.slots[idx]);
        }

        while self.slots.len() >= self.max_resident {
            if !self.evict_one(schedule) {
                break;
            }
        }

        // Retry with eviction if another handle or process occupies part of the global 16-context budget.
        let active = loop {
            match open() {
                Ok(active) => break active,
                Err(error) => {
                    if !self.evict_one(schedule) {
                        return Err(error);
                    }
                }
            }
        };

        self.tick += 1;
        self.slots.push(ActiveSlot {
            kernel_id,
            last_used: self.tick,
            wedged: false,
            runs: HashMap::new(),
            active: Rc::new(active),
        });
        self.peak_resident = self.peak_resident.max(self.slots.len());
        Ok(self.slots.last_mut().expect("slot was just pushed"))
    }

    /// Drop every cached run object belonging to `recording_id` across all resident contexts so the
    /// recording's staging buffers are released immediately on unload or abort. No-op once poisoned.
    pub(crate) fn release_recording(&mut self, recording_id: u64) {
        if self.poisoned {
            return;
        }
        for slot in &mut self.slots {
            slot.runs.remove(&recording_id);
        }
    }

    /// Evict `kernel_id` if resident and not wedged, releasing its hardware context slot when its last
    /// [`crate::XdnaKernel`] handle drops. No-op once poisoned.
    pub(crate) fn evict_kernel(&mut self, kernel_id: u64) {
        if self.poisoned {
            return;
        }
        if let Some(idx) = self
            .slots
            .iter()
            .position(|slot| slot.kernel_id == kernel_id && !slot.wedged)
        {
            self.slots.swap_remove(idx);
        }
    }

    fn evict_one(&mut self, schedule: Option<(&ScheduleIndex, usize)>) -> bool {
        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| !slot.wedged)
            .max_by_key(|(_, slot)| {
                let distance = schedule.map_or(0, |(index, op_idx)| {
                    index.next_use_distance(slot.kernel_id, op_idx)
                });
                (distance, Reverse(slot.last_used))
            })
            .map(|(idx, _)| idx);
        let Some(victim_idx) = victim else {
            return false;
        };
        // Synchronous drop: `ActiveSlot::drop` clears `runs` first, then drops `active`.
        self.slots.swap_remove(victim_idx);
        self.evictions += 1;
        true
    }

    pub(crate) fn peak_resident(&self) -> usize {
        self.peak_resident
    }

    pub(crate) fn evictions(&self) -> u64 {
        self.evictions
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use super::*;

    struct FakeActive {
        id: u64,
        live: Rc<Cell<usize>>,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl Drop for FakeActive {
        fn drop(&mut self) {
            self.live.set(self.live.get() - 1);
            self.log.borrow_mut().push(format!("drop-ctx:{}", self.id));
        }
    }

    struct FakeRun {
        id: u64,
        _active: Rc<FakeActive>,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl Drop for FakeRun {
        fn drop(&mut self) {
            self.log.borrow_mut().push(format!("drop-run:{}", self.id));
        }
    }

    /// Belady cyclic eviction beats pure LRU on a periodic 44-kernel transformer-layer loop at capacity 16
    /// (the Qwen2.5-0.5B working set), keeping the hottest recurring kernels resident while rotating the
    /// remainder, and never drains to 0 contexts during a warm swap.
    ///
    /// Mutation: ignore `schedule` in `ContextTable::evict_one` (fall back to pure LRU); steady-state
    /// evictions jump from 704 to 1,056 and the comparison assertion fails.
    #[test]
    fn belady_eviction_beats_lru_on_periodic_layer_loop_and_keeps_array_awake() {
        // 24 layers, each traversing 44 distinct kernels with 15 recurring twice per layer (59 dispatches/layer).
        let mut sequence = Vec::new();
        for _layer in 0..24 {
            for k in 0..15u64 {
                sequence.push(k);
                sequence.push(k);
            }
            for k in 15..44u64 {
                sequence.push(k);
            }
        }
        let schedule =
            ScheduleIndex::from_dispatches(sequence.len(), sequence.iter().copied().enumerate());

        let run_policy = |use_schedule: bool| -> (u64, usize) {
            let live = Rc::new(Cell::new(0usize));
            let min_live_during_swap = Rc::new(Cell::new(usize::MAX));
            let log = Rc::new(RefCell::new(Vec::new()));
            let mut table: ContextTable<FakeActive, FakeRun> =
                ContextTable::new(MAX_RESIDENT_HW_CONTEXTS);

            // Warm step 1, then measure steady-state step 2.
            let mut step2_evictions = 0u64;
            for step in 0..2 {
                let start_evictions = table.evictions();
                for (op_idx, &kernel_id) in sequence.iter().enumerate() {
                    let sched = use_schedule.then_some((&schedule, op_idx));
                    let live_c = Rc::clone(&live);
                    let min_c = Rc::clone(&min_live_during_swap);
                    let log_c = Rc::clone(&log);
                    let was_full = table.resident_count() == MAX_RESIDENT_HW_CONTEXTS;
                    let slot = table
                        .ensure_resident(kernel_id, sched, || -> Result<_, ()> {
                            if was_full {
                                min_c.set(min_c.get().min(live_c.get()));
                            }
                            live_c.set(live_c.get() + 1);
                            Ok(FakeActive {
                                id: kernel_id,
                                live: Rc::clone(&live_c),
                                log: Rc::clone(&log_c),
                            })
                        })
                        .unwrap();
                    let log_r = Rc::clone(&log);
                    slot.get_or_build_run(1, |active| -> Result<_, ()> {
                        Ok(FakeRun {
                            id: kernel_id,
                            _active: active,
                            log: log_r,
                        })
                    })
                    .unwrap();
                }
                if step == 1 {
                    step2_evictions = table.evictions() - start_evictions;
                }
            }
            assert_eq!(table.peak_resident(), MAX_RESIDENT_HW_CONTEXTS);
            assert_eq!(live.get(), MAX_RESIDENT_HW_CONTEXTS);
            (step2_evictions, min_live_during_swap.get())
        };

        let (belady_swaps, belady_min_live) = run_policy(true);
        let (lru_swaps, lru_min_live) = run_policy(false);
        assert_eq!(
            belady_min_live,
            MAX_RESIDENT_HW_CONTEXTS - 1,
            "warm swap keeps 15 contexts open, avoiding the 0<->1 power-gating cliff"
        );
        assert_eq!(lru_min_live, MAX_RESIDENT_HW_CONTEXTS - 1);
        assert!(
            belady_swaps + 300 < lru_swaps,
            "Belady ({belady_swaps} swaps) should cut swaps dramatically vs LRU ({lru_swaps} swaps)"
        );
    }

    /// Evicting a slot drops every cached run handle before dropping its active context, a wedged slot is
    /// never chosen as a victim, and external contention triggers retry eviction until a slot opens.
    #[test]
    fn eviction_drops_runs_before_context_skips_wedged_and_retries_on_contention() {
        let live = Rc::new(Cell::new(0usize));
        let opens = Rc::new(Cell::new(0u64));
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut table: ContextTable<FakeActive, FakeRun> = ContextTable::new(3);

        let open_fake = |id: u64,
                         cap: usize,
                         live: &Rc<Cell<usize>>,
                         opens: &Rc<Cell<u64>>,
                         log: &Rc<RefCell<Vec<String>>>|
         -> Result<FakeActive, &'static str> {
            if live.get() >= cap {
                return Err("global slot limit reached");
            }
            live.set(live.get() + 1);
            opens.set(opens.get() + 1);
            Ok(FakeActive {
                id,
                live: Rc::clone(live),
                log: Rc::clone(log),
            })
        };

        assert_eq!(table.max_resident(), 3);
        // Load 3 kernels (0, 1, 2) and attach run objects.
        for id in 0..3u64 {
            let slot = table
                .ensure_resident(id, None, || open_fake(id, 3, &live, &opens, &log))
                .unwrap();
            let log_r = Rc::clone(&log);
            slot.get_or_build_run(1, |active| -> Result<_, ()> {
                Ok(FakeRun {
                    id,
                    _active: active,
                    log: log_r,
                })
            })
            .unwrap();
        }
        // Releasing a recording drops its cached runs immediately without evicting resident contexts.
        table.release_recording(1);
        assert_eq!(log.borrow().len(), 3);
        assert_eq!(live.get(), 3);
        log.borrow_mut().clear();

        // Re-attach a run on slot 1 so we verify eviction drop order (run before context).
        {
            let slot = table.slots.iter_mut().find(|s| s.kernel_id == 1).unwrap();
            let log_r = Rc::clone(&log);
            slot.get_or_build_run(2, |active| -> Result<_, ()> {
                Ok(FakeRun {
                    id: 1,
                    _active: active,
                    log: log_r,
                })
            })
            .unwrap();
        }
        // Mark the oldest slot (0) wedged: LRU must skip it and evict 1 instead.
        table
            .slots
            .iter_mut()
            .find(|s| s.kernel_id == 0)
            .unwrap()
            .wedged = true;

        table
            .ensure_resident(3, None, || open_fake(3, 3, &live, &opens, &log))
            .unwrap();
        assert!(table.is_resident(0), "wedged slot must never be evicted");
        assert!(!table.is_resident(1), "oldest non-wedged slot was evicted");
        assert_eq!(
            *log.borrow(),
            vec!["drop-run:1".to_string(), "drop-ctx:1".to_string()],
            "run handle must drop strictly before active context"
        );

        // External contention shrinks the available global slots to 2: opening kernel 4 fails once at
        // live == 2, retries by evicting another non-wedged slot, and succeeds while keeping wedged slot 0.
        table
            .ensure_resident(4, None, || open_fake(4, 2, &live, &opens, &log))
            .unwrap();
        assert!(
            table.is_resident(0),
            "wedged slot survives contention eviction"
        );
        assert!(
            table.is_resident(4),
            "kernel 4 activated after contention retry"
        );
        assert_eq!(live.get(), 2);

        // Dropping an unloaded non-wedged kernel frees its resident slot immediately, while a wedged slot
        // is untouched; once poisoned, `release_recording` and `evict_kernel` both become no-ops.
        table.evict_kernel(4);
        assert!(!table.is_resident(4));
        assert_eq!(live.get(), 1);
        table
            .ensure_resident(6, None, || open_fake(6, 2, &live, &opens, &log))
            .unwrap();
        table.poisoned = true;
        table.release_recording(2);
        table.evict_kernel(6);
        assert!(table.is_resident(6), "poisoned table must not evict");

        // When every remaining slot is wedged and external contention blocks open, the error surfaces.
        table.slots.iter_mut().for_each(|s| s.wedged = true);
        let err = table
            .ensure_resident(5, None, || open_fake(5, 2, &live, &opens, &log))
            .err()
            .expect("cannot evict when all slots are wedged");
        assert_eq!(err, "global slot limit reached");
        assert_eq!(opens.get(), 6);
    }
}
