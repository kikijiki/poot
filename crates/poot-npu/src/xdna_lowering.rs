//! The AMD XDNA side of lowering: the shape ABI a serialized sequential schedule links against, the link
//! recipe of a region of planned equations, and every limit check on them (POOT-664, POOT-1160).
//!
//! The planner chose the schedule (the ordinary request builders under its one-core mode); what is here is
//! what only the NPU knows: how a plan's bindings become host arenas, how a run of equations becomes tiles
//! and object FIFOs, and whether either fits the part's measured limits. An unmeasured limit refuses.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::AieTileProgram;
use crate::aie_recipe::{AieFifo, AieLinkRecipe, AieTile, DmaWindow, FifoEnd, busiest_tile_bytes};
use poot_graph_ir::{Graph, ValueId};
use poot_graph_plan::{
    AieAbiRefusal, AieSchedule, Capability, Dispatch, KernelChoice, NpuTarget, Plan, Program,
    Region, Sink, Source, Target, value_ids,
};
use poot_kernelgen::{self as kg, AieMultiply, ContractionTiling, FragmentOperand};
use poot_npu_artifacts::{
    AieAbiMismatch, AieArtifactError, AieBinding, AieLimitRefusal, AieLinkedArtifact, AieShapeAbi,
};
use poot_target::{AieCaps, AieElement, AieTargetId, ArgAccess, ElementKind, Queried};

mod run_tiling;
pub(crate) use run_tiling::choose_run_tiling;

fn within<T: Into<u64> + Copy>(
    limit: Queried<T>,
    resource: &'static str,
    needed: u64,
) -> Result<(), AieLimitRefusal> {
    match limit {
        Queried::Unknown => Err(AieLimitRefusal::Unknown { limit: resource }),
        Queried::Known(available) if needed > available.into() => Err(AieLimitRefusal::Exceeded {
            resource,
            needed,
            available: available.into(),
        }),
        Queried::Known(_) => Ok(()),
    }
}

/// The part of finalization a plan answers on its own: the host buffers its shape ABI needs against the
/// target's. The firmware binds a region's host side as arenas, so what is counted is the arenas the
/// bindings are laid out in, not the bindings. An unmeasured limit refuses.
pub(crate) fn check_shape_abi_limits(
    abi: &AieShapeAbi,
    caps: &AieCaps,
) -> Result<(), AieLimitRefusal> {
    within(
        caps.host_bindings,
        "host buffers",
        abi.arenas().len() as u64,
    )
}

/// A region's link recipe against everything the target bounds about one region, before anything is
/// linked: the compute tiles it places, the DMA channels each tile and the shim open, the loops and strides
/// of its shim transfers, the tile-local bytes of its busiest tile and the host buffers of its arenas. This is the one definition of "a region fits":
/// `package` closes a region where it stops being true and the loader refuses an artifact where it never
/// was. An unmeasured limit refuses.
pub(crate) fn validate_region_recipe(
    recipe: &AieLinkRecipe,
    caps: &AieCaps,
) -> Result<(), AieLimitRefusal> {
    let limits = &caps.region;
    within(
        limits.compute_tiles,
        "compute tiles",
        recipe.tiles().len() as u64,
    )?;
    for tile in 0..recipe.tiles().len() {
        let (reads, writes) = recipe.tile_streams(tile);
        within(
            limits.tile_input_channels,
            "tile input channels",
            u64::from(reads),
        )?;
        within(
            limits.tile_output_channels,
            "tile output channels",
            u64::from(writes),
        )?;
    }
    let (reads, writes) = recipe.host_streams();
    within(
        limits.host_input_streams,
        "host input streams",
        u64::from(reads),
    )?;
    within(
        limits.host_output_streams,
        "host output streams",
        u64::from(writes),
    )?;
    for window in recipe.host_windows() {
        validate_shim_transfer(window, caps)?;
    }
    validate_recipe_tile_local(recipe.tile_local_bytes(), caps)?;
    check_shape_abi_limits(recipe.abi(), caps)
}

/// Whether `loops` (innermost first) form one contiguous run of elements starting at stride 1.
fn is_one_run(loops: &[(u64, u64)]) -> bool {
    loops
        .iter()
        .try_fold(1u64, |run, &(size, stride)| {
            (stride == run).then(|| run.checked_mul(size)).flatten()
        })
        .is_some()
}

/// One shim transfer against the shim DMA's bounds, on the loops the link driver passes to `aiecc`
/// ([`DmaWindow::loops`]). No transfer has more of them than were measured, and the outermost of four runs no
/// more times than the shim repeats the three inside it: past that a transfer can deliver wrong elements
/// without a fault, so it is bounded even for one run of consecutive elements. An outermost loop with stride 0
/// is placed in the shim's hardware repeat dimension (`sizes[0]`), bounded by `shim_four_loop_repeats` (64);
/// its inner loops are right-aligned into D2/D1/D0, where D0 and D1 (the innermost two) are bounded by
/// `shim_loop_elements` unless the inner loops form one contiguous run. Past that, nothing bounds a
/// transfer that is one run of consecutive elements. In any other,
/// every loop inside the outermost one is bounded (the DMA descriptor holds its length in a field of its own;
/// the outermost loop's follows from the transfer's length), a single strided loop is held to the same bound,
/// and so is every stride. That holds even for two inner loops that continue one another: `aiecc` is handed
/// them apart.
///
/// The bound refuses some transfers of one or two loops that `aiecc` links by splitting a longer loop itself
/// (measured: a first loop of 1024 to 2047 elements); nothing here depends on it doing so.
fn validate_shim_transfer(window: DmaWindow, caps: &AieCaps) -> Result<(), AieLimitRefusal> {
    let loops: Vec<(u64, u64)> = window.loops().collect();
    within(
        caps.region.shim_transfer_loops,
        "shim transfer loops",
        loops.len() as u64,
    )?;
    // `loops` is innermost first, so the last element is the outermost non-trivial loop.
    if let Some((&(repeats, 0), inner_loops)) = loops.split_last() {
        within(
            caps.region.shim_four_loop_repeats,
            "shim four-loop repeats",
            repeats,
        )?;
        if is_one_run(inner_loops) {
            return Ok(());
        }
        for &(size, _) in inner_loops.iter().take(2) {
            within(
                caps.region.shim_loop_elements,
                "shim transfer loop elements",
                size,
            )?;
        }
        for &(_, stride) in inner_loops {
            within(
                caps.region.shim_stride_elements,
                "shim transfer stride elements",
                stride,
            )?;
        }
        return Ok(());
    }
    if let [_, _, _, (repeats, _)] = loops.as_slice() {
        within(
            caps.region.shim_four_loop_repeats,
            "shim four-loop repeats",
            *repeats,
        )?;
    }
    if window.is_one_run() {
        return Ok(());
    }
    let inner = loops.len().saturating_sub(1).max(1);
    for &(size, _) in loops.iter().take(inner) {
        within(
            caps.region.shim_loop_elements,
            "shim transfer loop elements",
            size,
        )?;
    }
    for &(_, stride) in &loops {
        within(
            caps.region.shim_stride_elements,
            "shim transfer stride elements",
            stride,
        )?;
    }
    Ok(())
}

/// The tile-local bytes a link recipe reserves, against the target's limit, before anything is linked: the
/// recipe's FIFO buffers are fixed by the shape ABI, so an over-limit plan is refused here as a typed value
/// instead of as a toolchain failure. An unmeasured limit refuses.
fn validate_recipe_tile_local(reserved_bytes: u64, caps: &AieCaps) -> Result<(), AieLimitRefusal> {
    within(
        caps.tile_local_bytes,
        "link recipe tile-local bytes",
        reserved_bytes,
    )
}

/// The finalization only a linked artifact can answer, run by the loader before it wraps the artifact: the
/// artifact was linked for `caps`' target, and its tile-local reservation, host bindings and instruction
/// stream fit the target's limits. An unmeasured limit refuses.
pub(crate) fn validate_linked_artifact(
    artifact: &AieLinkedArtifact,
    caps: &AieCaps,
) -> Result<(), AieLimitRefusal> {
    if artifact.target() != caps.target {
        return Err(AieLimitRefusal::Target {
            artifact: artifact.target(),
            caps: caps.target,
        });
    }
    within(
        caps.tile_local_bytes,
        "tile-local bytes",
        artifact.tile_local_bytes(),
    )?;
    check_shape_abi_limits(artifact.abi(), caps)?;
    within(
        caps.instruction_bytes,
        "instruction bytes",
        artifact.instructions().len() as u64,
    )
}

/// The shape ABI of a planned sequential schedule: one binding per body parameter, in binding order,
/// each with the dimensions and access range the generator proved when it produced the body. The ABI is
/// read from the plan's own choice, so the body and the ABI come from the one generation the planner ran.
pub(crate) fn aie_shape_abi(choice: &KernelChoice) -> Result<AieShapeAbi, AieAbiRefusal> {
    let KernelChoice::Serialized { bindings, .. } = choice else {
        return Err(AieAbiRefusal::NotSerialized);
    };
    let bindings = bindings
        .iter()
        .enumerate()
        .map(|(index, binding)| {
            AieBinding::new(
                index,
                binding_element(index, binding.element)?.storage(),
                if binding.writes {
                    ArgAccess::Write
                } else {
                    ArgAccess::Read
                },
                &binding.dims,
                binding.accessed,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(AieShapeAbi::new(bindings)?)
}

/// The AIE element of the kind binding `index` declares; a kind the core ABI does not move is refused.
fn binding_element(index: usize, element: ElementKind) -> Result<AieElement, AieArtifactError> {
    AieElement::from_kind(element).ok_or(AieArtifactError::Element { index, element })
}

/// What the region's equations declare of one value: its dimensions, element and proved access.
type Declared<'a> = (&'a [u64], AieElement, u64);

/// Record the dimensions, element and proved access `binding`, parameter `index` of its equation, declares
/// for `value`. A second declaration must have the same dimensions and element; the larger proved access wins.
fn note_dims<'a>(
    seen: &mut HashMap<ValueId, Declared<'a>>,
    value: ValueId,
    index: usize,
    binding: &'a kg::SerializedBinding,
) -> Result<(), AieAbiRefusal> {
    let element = binding_element(index, binding.element)?;
    match seen.entry(value) {
        Entry::Vacant(slot) => {
            slot.insert((&binding.dims, element, binding.accessed));
        }
        Entry::Occupied(mut slot) => {
            if *slot.get().0 != *binding.dims || slot.get().1 != element {
                return Err(AieAbiRefusal::ReaderDims { value });
            }
            slot.get_mut().2 = slot.get().2.max(binding.accessed);
        }
    }
    Ok(())
}

/// The elements `A`, `B` and the result of a contraction that multiplies with `multiply` are bound in.
fn contraction_elements(multiply: AieMultiply) -> [AieElement; 3] {
    let bound = |operand| match operand {
        FragmentOperand::F32 => AieElement::F32,
        FragmentOperand::Bf16 => AieElement::Bf16,
    };
    match multiply {
        AieMultiply::ScalarF32 => [AieElement::F32; 3],
        AieMultiply::Bf16Fragments { a, b } => [bound(a), bound(b), AieElement::F32],
    }
}

/// The window of host `A` and the window of tile `tile`'s columns of host `B`, each moving `steps` runs of `K`
/// in the order the tile program reads a run.
///
/// The scalar program reads row-major runs: `A`'s is `[m, run_k]` and `B`'s `[run_k, tile_n]`. The matrix
/// unit's reads its fragments' blocks ([`kg::FragmentBlocks`]), which the shim's address generator lays out:
/// `A` one block of 8 of `K` after the other, each every row's 8 columns, so a `4 x 8` fragment is 32
/// consecutive elements; `B` run by run, each run one block of 8 columns after the other, each the run's rows of
/// those columns, so an `8 x 8` fragment is 64 consecutive elements. `A`'s blocks of `K` run on across the runs,
/// so one loop spans them all and `A` takes three loops; `B` takes four where a tile has several column blocks
/// and several runs, and its outermost is then the runs, which the shim bounds
/// (`RegionLimits::shim_four_loop_repeats`).
fn operand_windows(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    tile: usize,
) -> [DmaWindow; 2] {
    let [m, k, n, run_k, tile_n, steps] = [
        tiling.m(),
        tiling.k(),
        tiling.n(),
        tiling.run_k(),
        tiling.tile_n(),
        tiling.steps(),
    ]
    .map(|extent| extent as u64);
    let b_offset = tile as u64 * tile_n;
    match multiply {
        // [steps, M, K'] of [M, K] and [steps, K', N'] of [K, N].
        AieMultiply::ScalarF32 => [
            DmaWindow {
                offset: 0,
                sizes: [1, steps, m, run_k],
                strides: [0, run_k, k, 1],
            },
            DmaWindow {
                offset: b_offset,
                sizes: [1, steps, run_k, tile_n],
                strides: [0, run_k * n, n, 1],
            },
        ],
        // [K / 8, M, 8] of [M, K] and [steps, N' / 8, K', 8] of [K, N].
        AieMultiply::Bf16Fragments { .. } => {
            let [block_n, block_k] = [kg::FRAGMENT.n, kg::FRAGMENT.k].map(u64::from);
            [
                DmaWindow {
                    offset: 0,
                    sizes: [1, k / block_k, m, block_k],
                    strides: [0, block_k, k, 1],
                },
                DmaWindow {
                    offset: b_offset,
                    sizes: [steps, tile_n / block_n, run_k, block_n],
                    strides: [run_k * n, block_n, n, 1],
                },
            ]
        }
    }
}

/// The tiles and FIFOs of a contraction under `tiling` that multiplies with `multiply`, whose host bindings
/// `hosts` names for `A`, `B` and `C` (every element count divides a binding's element count, which building
/// the shape ABI checks against `u64`).
///
/// # Errors
///
/// [`AieAbiMismatch::RunCount`] for more runs than a FIFO moves buffers.
fn contraction_fifos(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    [a, b, c]: [usize; 3],
) -> Result<(Vec<AieTile>, Vec<AieFifo>), AieAbiMismatch> {
    let [m, n, run_k, tile_n] =
        [tiling.m(), tiling.n(), tiling.run_k(), tiling.tile_n()].map(|extent| extent as u64);
    let tiles = tiling.tiles();
    let steps = u32::try_from(tiling.steps()).map_err(|_| AieAbiMismatch::RunCount {
        steps: tiling.steps() as u64,
    })?;
    let [a_element, b_element, c_element] = contraction_elements(multiply);
    let fifo = |producer, consumers, elements, per_run, element| AieFifo {
        producer,
        consumers,
        depth: AieLinkRecipe::FIFO_DEPTH,
        elements,
        per_run,
        element,
    };
    // FIFO 0 is `A`, broadcast to every tile one run of `K` at a time.
    let [a_window, _] = operand_windows(tiling, multiply, 0);
    let mut fifos = vec![fifo(
        FifoEnd::Host {
            binding: a,
            window: a_window,
        },
        (0..tiles)
            .map(|tile| FifoEnd::Tile { tile, port: 0 })
            .collect(),
        m * run_k,
        steps,
        a_element,
    )];
    // FIFOs 1..=T are each tile's columns of `B`, one run of `K` at a time.
    for tile in 0..tiles {
        let [_, b_window] = operand_windows(tiling, multiply, tile);
        fifos.push(fifo(
            FifoEnd::Host {
                binding: b,
                window: b_window,
            },
            vec![FifoEnd::Tile { tile, port: 1 }],
            run_k * tile_n,
            steps,
            b_element,
        ));
    }
    // FIFOs T+1..=2T are each tile's output columns, held for every run and drained once: [M, N'] of [M, N].
    for tile in 0..tiles {
        fifos.push(fifo(
            FifoEnd::Tile { tile, port: 2 },
            vec![FifoEnd::Host {
                binding: c,
                window: DmaWindow {
                    offset: tile as u64 * tile_n,
                    sizes: [1, 1, m, tile_n],
                    strides: [0, 0, n, 1],
                },
            }],
            m * tile_n,
            1,
            c_element,
        ));
    }
    let placed = (0..tiles)
        .map(|tile| AieTile {
            ports: vec![0, 1 + tile, 1 + tiles + tile],
            steps,
        })
        .collect();
    Ok((placed, fifos))
}

/// The shape ABI of a contraction `[m, k] x [k, n]` that multiplies with `multiply`, whose operands are two
/// values: `A`, `B`, then the result. The host side a tiling is chosen against.
fn contraction_abi(
    tiling: ContractionTiling,
    multiply: AieMultiply,
) -> Result<AieShapeAbi, AieAbiRefusal> {
    let [m, k, n] = [tiling.m(), tiling.k(), tiling.n()].map(|extent| extent as u64);
    let bindings = [
        (ArgAccess::Read, [m, k]),
        (ArgAccess::Read, [k, n]),
        (ArgAccess::Write, [m, n]),
    ]
    .into_iter()
    .zip(contraction_elements(multiply))
    .enumerate()
    .map(|(index, ((access, dims), element))| {
        AieBinding::new(
            index,
            element.storage(),
            access,
            &dims,
            dims[0].saturating_mul(dims[1]),
        )
    })
    .collect::<Result<Vec<_>, _>>()?;
    Ok(AieShapeAbi::new(bindings)?)
}

/// The link recipe of `tiling`, multiplying with `multiply`, over the host side `abi`, whose bindings `hosts`
/// names for `A`, `B` and `C`.
fn contraction_recipe(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    abi: AieShapeAbi,
    hosts: [usize; 3],
    target: AieTargetId,
) -> Result<AieLinkRecipe, AieAbiRefusal> {
    let (tiles, fifos) = contraction_fifos(tiling, multiply, hosts)?;
    Ok(AieLinkRecipe::new(target, abi, tiles, fifos)?)
}

/// The divisors of `n`, ascending.
fn divisors(n: usize) -> Vec<usize> {
    let (mut low, mut high): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    for d in (1..).take_while(|d| d * d <= n) {
        if n.is_multiple_of(d) {
            low.push(d);
            if d != n / d {
                high.push(n / d);
            }
        }
    }
    low.extend(high.into_iter().rev());
    low
}

/// The work each tile of `tiling` does in one invocation, in the unit of
/// [`poot_target::aie::RegionLimits::core_work_per_run`]. Every output element costs its `k` multiply-adds and,
/// in each run, what the core spends getting to it.
fn core_work(tiling: ContractionTiling) -> u64 {
    let [m, k, tile_n, steps] =
        [tiling.m(), tiling.k(), tiling.tile_n(), tiling.steps()].map(|extent| extent as u64);
    m.saturating_mul(tile_n)
        .saturating_mul(k.saturating_add(steps.saturating_mul(2)))
}

/// The tiling of the contraction `[m, k] x [k, n]`, multiplying with `multiply`, for `caps`: the fewest
/// tiles, and among those the fewest runs of `k` (the largest run), whose link recipe fits and whose tiles each
/// do no more work than one run may take. A matrix-unit tiling also cuts into whole fragments. "Fits" is
/// [`validate_region_recipe`] on the recipe the tiling would be linked with, the one definition packaging and
/// the loader use; its tile-memory bound is asked first, of the FIFOs alone. The work bound is applied here
/// alone: only a contraction streamed in runs grows past it, every other tile program being no larger than the
/// tile memory that holds its operands. The bound is measured on the scalar core, which takes longer for each
/// multiply-add than the matrix unit does. All of it is decided before anything is generated or linked: a shape
/// no tiling fits is [`Capability::AieSchedule`]; one whose fitting tilings all run too long is
/// [`Capability::AieLimit`] with the least work among them; and an unmeasured limit is named.
pub(crate) fn choose_tiling(
    [m, k, n]: [usize; 3],
    multiply: AieMultiply,
    target: AieTargetId,
    caps: &AieCaps,
) -> Result<ContractionTiling, Capability> {
    // No recipe places more tiles than the part has, so no larger split is tried.
    let most_tiles = match caps.region.compute_tiles {
        Queried::Known(tiles) => tiles as usize,
        Queried::Unknown => {
            return Err(Capability::AieLimit(AieLimitRefusal::Unknown {
                limit: "compute tiles",
            }));
        }
    };
    let runs = divisors(k);
    // Of the tilings that fit and run too long, the refusal of the one with the least work.
    let mut too_long: Option<(u64, AieLimitRefusal)> = None;
    for tiles in divisors(n).into_iter().take_while(|&t| t <= most_tiles) {
        for &steps in &runs {
            let Some(tiling) = ContractionTiling::new(m, k, n, tiles, steps) else {
                continue;
            };
            let whole_fragments = match multiply {
                AieMultiply::ScalarF32 => true,
                AieMultiply::Bf16Fragments { .. } => tiling.fragment_blocks().is_some(),
            };
            if !whole_fragments {
                continue;
            }
            // A fault in a recipe this module built wrong is reported as what it is.
            let fault = |fault| Capability::AieAbi(AieAbiRefusal::Recipe(fault));
            let (tiles, fifos) = match contraction_fifos(tiling, multiply, [0, 1, 2]) {
                Ok(wiring) => wiring,
                // A recipe cannot say this many runs, so this tiling does not fit.
                Err(AieAbiMismatch::RunCount { .. }) => continue,
                Err(other) => return Err(fault(other)),
            };
            // The tile memory is what refuses most candidates, and the FIFOs alone answer it: no recipe is
            // built for a tiling that does not fit there.
            let reserved = busiest_tile_bytes(&tiles, &fifos).map_err(fault)?;
            match validate_recipe_tile_local(reserved, caps) {
                Ok(()) => {}
                Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
                    return Err(Capability::AieLimit(unknown));
                }
                Err(_) => continue,
            }
            let abi = contraction_abi(tiling, multiply).map_err(Capability::AieAbi)?;
            let recipe = AieLinkRecipe::new(target, abi, tiles, fifos).map_err(fault)?;
            match validate_region_recipe(&recipe, caps) {
                Ok(()) => {}
                Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
                    return Err(Capability::AieLimit(unknown));
                }
                Err(_) => continue,
            }
            let work = core_work(tiling);
            match within(caps.region.core_work_per_run, "core work per run", work) {
                Ok(()) => return Ok(tiling),
                Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
                    return Err(Capability::AieLimit(unknown));
                }
                Err(refusal) => {
                    if too_long.as_ref().is_none_or(|&(least, _)| work < least) {
                        too_long = Some((work, refusal));
                    }
                }
            }
        }
    }
    Err(too_long.map_or(Capability::AieSchedule, |(_, refusal)| {
        Capability::AieLimit(refusal)
    }))
}

/// The link recipe of `region`: one tile per equation, in program order, and one FIFO per value. A value the
/// region reads from outside streams in from the host, a value it returns streams out to the host, and a
/// value only its own equations read moves from the tile that produces it to the tiles that read it. The
/// host side is the shape ABI of the values read and then the values returned, so the last binding is always
/// a written one and a dispatch binds them in that order.
///
/// Each tile's ports are its body's parameters: the equation's operands, then its output. The bodies and
/// the proved access ranges come from the same planner run as `plans`, so the recipe cannot disagree with
/// the bodies it is linked against; `poot-codegen` still checks every body against it.
///
/// A contraction cut over several tiles or runs of `K` is a region of its own: its recipe places one tile per
/// slice of `N`, streams its operands and drains each tile's columns into the one result binding.
pub(crate) fn aie_region_recipe(
    g: &Graph,
    plans: &[Plan],
    region: &Region,
    target: AieTargetId,
) -> Result<AieLinkRecipe, AieAbiRefusal> {
    /// A tiled equation that must occupy a region of its own.
    enum Tiled<'a> {
        Contraction(ContractionTiling, AieMultiply),
        Run(&'a kg::KernelRequest, &'a kg::AieRunTiling),
    }
    /// One member's dispatch seen as a tile program.
    struct Member<'a> {
        out: ValueId,
        reads: Vec<ValueId>,
        bindings: &'a [kg::SerializedBinding],
        /// `Some` when the equation is cut over tiles or runs (or uses blocked matrix-unit operands) and
        /// therefore occupies a region of its own.
        tiled: Option<Tiled<'a>>,
    }
    let members = region
        .members()
        .map(|index| {
            let eqn = &g.eqns()[index];
            let not_one = AieAbiRefusal::NotOneDispatch { eqn: eqn.out };
            let plan = &plans[index];
            let dispatch = plan.single().ok_or(not_one.clone())?;
            if !matches!(plan, Plan::Dispatches(d) if d.scratch().is_empty())
                || dispatch.binding().write() != Sink::Out
            {
                return Err(not_one);
            }
            let operands = value_ids(eqn);
            let reads = dispatch
                .binding()
                .reads()
                .iter()
                .map(|source| match *source {
                    Source::Operand(operand) => operands.get(operand).copied(),
                    Source::Scratch(_) => None,
                })
                .collect::<Option<Vec<_>>>()
                .ok_or(AieAbiRefusal::NotOneDispatch { eqn: eqn.out })?;
            let KernelChoice::Serialized {
                request,
                bindings,
                schedule,
                ..
            } = dispatch.choice()
            else {
                return Err(AieAbiRefusal::NotSerialized);
            };
            let ordered = bindings.len() == reads.len() + 1
                && bindings.iter().rev().skip(1).all(|b| !b.writes)
                && bindings.last().is_some_and(|b| b.writes);
            if !ordered {
                return Err(AieAbiRefusal::Bindings { eqn: eqn.out });
            }
            // The matrix unit's operands arrive in its blocks, which only the shim lays out: no equation of
            // the region could feed them from a core's row-major output.
            let tiled = match schedule {
                AieSchedule::Whole => None,
                AieSchedule::Contraction(contraction) => {
                    let (tiling, multiply) = (contraction.tiling, contraction.multiply);
                    (tiling.tiles() > 1
                        || tiling.steps() > 1
                        || matches!(multiply, AieMultiply::Bf16Fragments { .. }))
                    .then_some(Tiled::Contraction(tiling, multiply))
                }
                AieSchedule::Run(run_tiling) => Some(Tiled::Run(request, run_tiling)),
            };
            Ok(Member {
                out: eqn.out,
                reads,
                bindings,
                tiled,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // The dimensions and proved access of every value the host sees: what the first equation that touches
    // it declares. Two readers must agree on the dimensions; the larger proved access wins.
    let mut seen: HashMap<ValueId, Declared<'_>> = HashMap::new();
    for member in &members {
        for (index, (&value, binding)) in member.reads.iter().zip(member.bindings).enumerate() {
            note_dims(&mut seen, value, index, binding)?;
        }
        let write = member.bindings.last().expect("checked non-empty above");
        note_dims(&mut seen, member.out, member.reads.len(), write)?;
    }

    let host_binding = |index: usize, value: ValueId, access: ArgAccess| {
        let (dims, element, accessed) = seen[&value];
        AieBinding::new(index, element.storage(), access, dims, accessed)
    };
    let mut host = Vec::new();
    for (index, &value) in region.reads().iter().enumerate() {
        host.push(host_binding(index, value, ArgAccess::Read)?);
    }
    for (index, &value) in region.writes().iter().enumerate() {
        host.push(host_binding(
            region.reads().len() + index,
            value,
            ArgAccess::Write,
        )?);
    }
    let abi = AieShapeAbi::new(host)?;

    if let Some(tiled) = members.iter().find(|member| member.tiled.is_some()) {
        let [member] = members.as_slice() else {
            return Err(AieAbiRefusal::TiledNotAlone { eqn: tiled.out });
        };
        if region.writes() != [member.out] {
            return Err(AieAbiRefusal::Bindings { eqn: member.out });
        }
        let host_of = |value: ValueId| region.reads().iter().position(|&read| read == value);
        let read_hosts = member
            .reads
            .iter()
            .map(|&value| host_of(value))
            .collect::<Option<Vec<_>>>()
            .ok_or(AieAbiRefusal::Bindings { eqn: member.out })?;
        let write_host = region.reads().len();
        return match member.tiled.as_ref().expect("checked is_some above") {
            Tiled::Contraction(tiling, multiply) => {
                let &[a, b] = read_hosts.as_slice() else {
                    return Err(AieAbiRefusal::Bindings { eqn: member.out });
                };
                contraction_recipe(*tiling, *multiply, abi, [a, b, write_host], target)
            }
            Tiled::Run(request, run_tiling) => Ok(run_tiling::run_recipe(
                request,
                member.bindings,
                run_tiling,
                abi,
                &read_hosts,
                write_host,
                target,
            )?),
        };
    }

    // One FIFO per value: the region's reads first, then each equation's output.
    let mut fifo_of: HashMap<ValueId, usize> = HashMap::new();
    let mut fifos: Vec<AieFifo> = Vec::new();
    let mut open = |value: ValueId, producer: FifoEnd| {
        let (dims, element, _) = seen[&value];
        fifo_of.insert(value, fifos.len());
        fifos.push(AieFifo {
            producer,
            consumers: Vec::new(),
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: dims.iter().product(),
            per_run: 1,
            element,
        });
    };
    let whole = |binding: usize, value: ValueId| FifoEnd::Host {
        binding,
        window: DmaWindow::whole(seen[&value].0.iter().product()),
    };
    for (binding, &value) in region.reads().iter().enumerate() {
        open(value, whole(binding, value));
    }
    for (tile, member) in members.iter().enumerate() {
        open(
            member.out,
            FifoEnd::Tile {
                tile,
                port: member.reads.len(),
            },
        );
    }
    let mut tiles = Vec::with_capacity(members.len());
    for (tile, member) in members.iter().enumerate() {
        let mut ports = Vec::with_capacity(member.reads.len() + 1);
        for (port, value) in member.reads.iter().enumerate() {
            let fifo = *fifo_of
                .get(value)
                .ok_or(AieAbiRefusal::NotOneDispatch { eqn: member.out })?;
            fifos[fifo].consumers.push(FifoEnd::Tile { tile, port });
            ports.push(fifo);
        }
        ports.push(fifo_of[&member.out]);
        tiles.push(AieTile { ports, steps: 1 });
    }
    for (index, &value) in region.writes().iter().enumerate() {
        let fifo = *fifo_of
            .get(&value)
            .ok_or(AieAbiRefusal::NotOneDispatch { eqn: value })?;
        fifos[fifo]
            .consumers
            .push(whole(region.reads().len() + index, value));
    }
    Ok(AieLinkRecipe::new(target, abi, tiles, fifos)?)
}

/// What `region` of `program` is linked from: its link recipe and, in tile order, the program each tile runs.
/// The recipe is derived from the same plans the bodies are, so the two cannot disagree.
pub fn region_link<'p>(
    program: &'p Program,
    region: &Region,
) -> Result<(AieLinkRecipe, Vec<AieTileProgram<'p>>), AieAbiRefusal> {
    let Target::Npu(NpuTarget::Aie { target, .. }) = *program.target() else {
        return Err(AieAbiRefusal::NotAnAieProgram);
    };
    let plans = program.plans();
    let recipe = aie_region_recipe(program.graph(), plans, region, target)?;
    let programs = region
        .members()
        .map(|index| {
            let dispatch = plans[index]
                .single()
                .ok_or_else(|| AieAbiRefusal::NotOneDispatch {
                    eqn: program.graph().eqns()[index].out,
                })?;
            Ok(tile_program(dispatch))
        })
        .collect::<Result<Vec<_>, AieAbiRefusal>>()?;
    // One program per tile: the tiles of a tiled contraction all run its one program.
    let programs = match programs.as_slice() {
        &[program] => vec![program; recipe.tiles().len()],
        _ => programs,
    };
    Ok((recipe, programs))
}

/// The program a tile placed for `dispatch` runs.
fn tile_program(dispatch: &Dispatch) -> AieTileProgram<'_> {
    let carried = match dispatch.choice() {
        KernelChoice::Serialized {
            schedule: AieSchedule::Contraction(contraction),
            ..
        } => contraction.carried.as_ref(),
        _ => None,
    };
    AieTileProgram {
        body: dispatch.body(),
        carried,
    }
}

#[cfg(test)]
mod tests;
