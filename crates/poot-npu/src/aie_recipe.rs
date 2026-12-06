//! The link recipe of an AIE region: which compute tile runs which core, which object FIFO carries which
//! value, and the host side of the region as a shape ABI (POOT-664, POOT-1160).
//!
//! A recipe is data, not a script. It is validated at construction, before any tool runs: every FIFO has a
//! consumer, every host end moves a window that lies inside its binding and matches its direction, the
//! windows that drain a written binding move each of its elements exactly once, and every tile port is the end of exactly
//! the FIFO the tile lists for it. The canonical text of a recipe is the part of an artifact's identity that
//! names its wiring.
//!
//! One invocation moves each FIFO's buffers `per_run` times. A tile that runs `steps` steps takes a buffer of
//! each of its streamed ports every step and holds one buffer of each of its other ports for all of them.

use std::fmt::Write as _;

use poot_npu_artifacts::{AieAbiMismatch, AieShapeAbi, RecipeFault};
use poot_target::{AieElement, AieTargetId, ArgAccess, ElementKind, StorageLayout};

use crate::aie_overlap::drained_twice;

/// The elements of a host binding one shim transfer moves, in order: `offset + i3*s3 + i2*s2 + i1*s1 + i0*s0`
/// for `i_d < sizes[d]`, outermost first (`sizes` and `strides` are `[3, 2, 1, 0]`). This is the shim DMA's
/// own access pattern: a whole tensor, a block of a matrix, or the successive blocks of a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaWindow {
    /// Element offset of the first element from the start of the binding.
    pub offset: u64,
    /// Elements along each of the four loops, outermost first.
    pub sizes: [u64; 4],
    /// Element stride of each loop, outermost first.
    pub strides: [u64; 4],
}

impl DmaWindow {
    /// The whole of a binding of `elements` elements, in storage order.
    pub const fn whole(elements: u64) -> Self {
        Self {
            offset: 0,
            sizes: [1, 1, 1, elements],
            strides: [0, 0, 0, 1],
        }
    }

    /// The loops of more than one element, innermost first, as (size, stride): what the link driver passes
    /// to `aiecc`, which a loop of one element does not change. A loop that continues where the loop inside it
    /// ends is still a loop of its own.
    pub fn loops(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.sizes
            .iter()
            .zip(&self.strides)
            .rev()
            .filter(|&(&size, _)| size != 1)
            .map(|(&size, &stride)| (size, stride))
    }

    /// Whether the transfer is one run of consecutive elements: every loop starts where the loops inside it
    /// end.
    pub fn is_one_run(&self) -> bool {
        self.loops()
            .try_fold(1u64, |run, (size, stride)| {
                (stride == run).then(|| run.checked_mul(size)).flatten()
            })
            .is_some()
    }

    /// Whether every run of consecutive elements the shim is asked to move starts and ends on a multiple of
    /// `unit` elements: the offset and every outer loop's stride are multiples of it, and the innermost loop
    /// moves consecutive elements, a multiple of it. Every window does for a `unit` of one. A loop that
    /// continues the one inside it is still a loop of its own ([`DmaWindow::loops`]), so it does not lengthen
    /// the innermost run.
    pub fn moves_whole_units(&self, unit: u64) -> bool {
        if unit == 1 {
            return true;
        }
        let mut loops = self.loops();
        let innermost_whole = loops
            .next()
            .is_some_and(|(size, stride)| stride == 1 && size.is_multiple_of(unit));
        innermost_whole
            && self.offset.is_multiple_of(unit)
            && loops.all(|(_, stride)| stride.is_multiple_of(unit))
    }

    /// Elements the window moves; `None` on overflow.
    pub fn elements(&self) -> Option<u64> {
        self.sizes.iter().try_fold(1u64, |n, &s| n.checked_mul(s))
    }

    /// One past the highest element the window touches, from the start of the binding; `None` on overflow or
    /// for an empty window.
    pub fn end(&self) -> Option<u64> {
        let mut last = self.offset;
        for (&size, &stride) in self.sizes.iter().zip(&self.strides) {
            last = last.checked_add(size.checked_sub(1)?.checked_mul(stride)?)?;
        }
        last.checked_add(1)
    }
}

/// One end of an object FIFO: the host, or one port of one tile's core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FifoEnd {
    /// The host side: `window` of the shape ABI's binding `binding` is filled into the FIFO (a read
    /// binding) or drained out of it (a written one).
    Host {
        /// Index of the host binding in the shape ABI.
        binding: usize,
        /// The elements of the binding this end moves.
        window: DmaWindow,
    },
    /// Port `port` of tile `tile`: body parameter `port` of that tile's core.
    Tile {
        /// Index of the tile in the recipe.
        tile: usize,
        /// Index of the port in the tile's parameter list.
        port: usize,
    },
}

/// One object FIFO of a link recipe: one value of the region (or one tile's part of it), moved from its
/// producer to its consumers. A value the region reads has the host as its producer; a value the region
/// returns has the host among its consumers; a value only the region's own tiles read has no host end and
/// never reaches host memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AieFifo {
    /// The one end that writes the value.
    pub producer: FifoEnd,
    /// The ends that read it: every consumer receives every element.
    pub consumers: Vec<FifoEnd>,
    /// Buffers the FIFO holds in flight at each tile it touches.
    pub depth: u32,
    /// Elements per FIFO buffer (a whole tensor, or one run's tile of a streamed one).
    pub elements: u64,
    /// Buffers the FIFO moves in one invocation: one for a whole value, one per step for a streamed one.
    pub per_run: u32,
    /// Element of the buffers the FIFO carries.
    pub element: AieElement,
}

/// One tile-local mutable scratch buffer (an `aie.buffer` in L1 SRAM, not an object FIFO): uses zero DMA
/// channels and persists across the steps of a multi-step tile program (for example, a 1-word step cursor
/// for `GatherCut::Axis`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AieScratch {
    /// Elements of the scratch buffer (must be positive and a whole multiple of `element.transfer_elements()`).
    pub elements: u64,
    /// Element kind of the scratch buffer.
    pub element: AieElement,
}

/// One tile of a link recipe: the core placed on it runs its program once per invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AieTile {
    /// For each parameter of the tile's body, in parameter order, the FIFO that parameter is wired to.
    pub ports: Vec<usize>,
    /// Steps of the tile's program: either one body run `steps` times, or a first body once and a carried
    /// body `steps - 1` times. A port whose FIFO moves `steps` buffers takes the next one each step; a port
    /// whose FIFO moves one holds it for every step. One for a body that runs once over whole tensors.
    pub steps: u32,
    /// Tile-local mutable scratch buffers appended after `ports` in the core body's parameter list.
    pub scratch: Vec<AieScratch>,
}

/// The typed link recipe IRON links a region with: which body runs on each compute tile, the FIFO each of
/// its parameters is wired to, and the host binding of every FIFO that reaches host memory. Data, not a
/// script. Tile order is placement order and part of the artifact's identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AieLinkRecipe {
    target: AieTargetId,
    abi: AieShapeAbi,
    tiles: Vec<AieTile>,
    fifos: Vec<AieFifo>,
    /// One finite invocation: every core runs its loop once over the whole tensors.
    invocations: u64,
    /// Tile-local bytes the busiest tile reserves for its FIFO buffers (at their depth) and tile-local scratch
    /// buffers, checked once at construction.
    tile_local_bytes: u64,
}

impl AieLinkRecipe {
    /// IRON's default `ObjectFifo` depth.
    pub const FIFO_DEPTH: u32 = 2;

    /// The recipe placing `tiles` and wiring them with `fifos`, with `abi` the host side. Every FIFO must
    /// have a consumer and move buffers of whole transfer units; every host end must move a window inside its
    /// binding, in runs of whole units, of the FIFO's element and element count, in the binding's own
    /// direction; every binding must have a host end, and the windows
    /// that drain a written binding must move each of its elements exactly once; every tile port must be the end of
    /// exactly the FIFO the tile lists for it; and every tile port must move either one buffer or one per
    /// step of its tile.
    pub fn new(
        target: AieTargetId,
        abi: AieShapeAbi,
        tiles: Vec<AieTile>,
        fifos: Vec<AieFifo>,
    ) -> Result<Self, AieAbiMismatch> {
        if tiles.is_empty() {
            return Err(RecipeFault::NoTiles.into());
        }
        check_host_layout(&abi)?;
        let mut host_ends = vec![0usize; abi.bindings().len()];
        let mut host_elements = vec![0u64; abi.bindings().len()];
        let mut drains: Vec<Vec<DmaWindow>> = vec![Vec::new(); abi.bindings().len()];
        let mut claimed: Vec<Vec<usize>> =
            tiles.iter().map(|tile| vec![0; tile.ports.len()]).collect();
        for (index, tile) in tiles.iter().enumerate() {
            for (port, &fifo) in tile.ports.iter().enumerate() {
                if fifo >= fifos.len() {
                    return Err(RecipeFault::UnknownFifo {
                        tile: index,
                        port,
                        fifo,
                    }
                    .into());
                }
            }
        }
        // The first FIFO end naming a port its tile wires to another FIFO: reported after the ports are
        // checked, which names the port left unwired when that is the cause.
        let mut stray = None;
        for (fifo_index, fifo) in fifos.iter().enumerate() {
            if fifo.depth == 0 || fifo.elements == 0 || fifo.per_run == 0 {
                return Err(RecipeFault::Empty { fifo: fifo_index }.into());
            }
            let unit = fifo.element.transfer_elements();
            let misaligned = RecipeFault::Granularity {
                fifo: fifo_index,
                element: fifo.element,
            };
            if !fifo.elements.is_multiple_of(unit) {
                return Err(misaligned.into());
            }
            if fifo.consumers.is_empty() {
                return Err(RecipeFault::NoConsumer { fifo: fifo_index }.into());
            }
            let ends = std::iter::once((fifo.producer, true))
                .chain(fifo.consumers.iter().map(|&end| (end, false)));
            for (end, produces) in ends {
                match end {
                    FifoEnd::Host { binding, window } => {
                        let Some(declared) = abi.bindings().get(binding) else {
                            return Err(RecipeFault::UnknownBinding {
                                fifo: fifo_index,
                                binding,
                                bindings: abi.bindings().len(),
                            }
                            .into());
                        };
                        // The host fills what the region reads and drains what it writes.
                        let host_fills = produces;
                        if host_fills != (declared.access() == ArgAccess::Read) {
                            return Err(RecipeFault::HostDirection {
                                fifo: fifo_index,
                                binding,
                                access: declared.access(),
                            }
                            .into());
                        }
                        let moved = fifo.elements.checked_mul(u64::from(fifo.per_run));
                        let moved_is_the_windows = window.elements() == moved;
                        if !moved_is_the_windows || declared.element() != fifo.element {
                            return Err(RecipeFault::HostElements {
                                fifo: fifo_index,
                                binding,
                                elements: moved.unwrap_or(u64::MAX),
                                element: fifo.element,
                            }
                            .into());
                        }
                        if !window.moves_whole_units(unit) {
                            return Err(misaligned.into());
                        }
                        if window.end().is_none_or(|end| end > declared.elements()) {
                            return Err(RecipeFault::HostWindow {
                                fifo: fifo_index,
                                binding,
                                elements: declared.elements(),
                            }
                            .into());
                        }
                        // Only the outermost non-trivial loop may have stride 0 (the shim's hardware repeat).
                        let loops: Vec<(u64, u64)> = window.loops().collect();
                        if loops.len() > 1
                            && loops[..loops.len() - 1]
                                .iter()
                                .any(|&(_, stride)| stride == 0)
                        {
                            return Err(RecipeFault::InnerZeroStride { fifo: fifo_index }.into());
                        }
                        host_ends[binding] += 1;
                        host_elements[binding] =
                            host_elements[binding].saturating_add(moved.unwrap_or(u64::MAX));
                        if !host_fills {
                            drains[binding].push(window);
                        }
                    }
                    FifoEnd::Tile { tile, port } => {
                        let Some(placed) = tiles.get(tile) else {
                            return Err(RecipeFault::UnknownPort {
                                fifo: fifo_index,
                                tile,
                                port,
                            }
                            .into());
                        };
                        if port >= placed.ports.len()
                            && port < placed.ports.len().saturating_add(placed.scratch.len())
                        {
                            return Err(RecipeFault::ScratchFifo {
                                fifo: fifo_index,
                                tile,
                                port,
                            }
                            .into());
                        }
                        let Some(&listed) = placed.ports.get(port) else {
                            return Err(RecipeFault::UnknownPort {
                                fifo: fifo_index,
                                tile,
                                port,
                            }
                            .into());
                        };
                        if listed == fifo_index {
                            claimed[tile][port] += 1;
                        } else {
                            stray.get_or_insert(RecipeFault::StrayEnd {
                                fifo: fifo_index,
                                tile,
                                port,
                            });
                        }
                    }
                }
            }
            if matches!(fifo.producer, FifoEnd::Host { .. })
                && fifo
                    .consumers
                    .iter()
                    .any(|end| matches!(end, FifoEnd::Host { .. }))
            {
                return Err(RecipeFault::HostToHost { fifo: fifo_index }.into());
            }
        }
        for (binding, (&ends, &moved)) in host_ends.iter().zip(&host_elements).enumerate() {
            if ends == 0 {
                return Err(RecipeFault::UnboundBinding { binding }.into());
            }
            let declared = &abi.bindings()[binding];
            if declared.access() == ArgAccess::Write && moved != declared.elements() {
                return Err(RecipeFault::WrittenCoverage {
                    binding,
                    moved,
                    elements: declared.elements(),
                }
                .into());
            }
            // With as many elements as the binding holds, all inside it, drains that never meet move each
            // exactly once.
            if let Some(element) = drained_twice(&drains[binding]) {
                return Err(RecipeFault::WrittenOverlap { binding, element }.into());
            }
        }
        for (tile, ports) in claimed.iter().enumerate() {
            for (port, &ends) in ports.iter().enumerate() {
                if ends != 1 {
                    return Err(RecipeFault::PortWiring { tile, port, ends }.into());
                }
            }
        }
        if let Some(stray) = stray {
            return Err(stray.into());
        }
        for (tile, placed) in tiles.iter().enumerate() {
            for scratch in &placed.scratch {
                if scratch.elements == 0 {
                    return Err(RecipeFault::Empty { fifo: tile }.into());
                }
                if !scratch
                    .elements
                    .is_multiple_of(scratch.element.transfer_elements())
                {
                    return Err(RecipeFault::Granularity {
                        fifo: tile,
                        element: scratch.element,
                    }
                    .into());
                }
            }
            let mut streams = 0;
            for (port, &fifo) in placed.ports.iter().enumerate() {
                let fifo = &fifos[fifo];
                let held = fifo.per_run == 1;
                if !held && fifo.per_run != placed.steps {
                    return Err(RecipeFault::PortRate {
                        tile,
                        port,
                        per_run: fifo.per_run,
                        steps: placed.steps,
                    }
                    .into());
                }
                streams += u32::from(!held);
            }
            if placed.steps == 0 || (placed.steps > 1 && streams == 0) {
                return Err(RecipeFault::NothingStreamed {
                    tile,
                    steps: placed.steps,
                }
                .into());
            }
        }
        let tile_local_bytes = busiest_tile_bytes(&tiles, &fifos)?;
        Ok(Self {
            target,
            abi,
            tiles,
            fifos,
            invocations: 1,
            tile_local_bytes,
        })
    }

    /// The target this recipe links for.
    pub fn target(&self) -> AieTargetId {
        self.target
    }

    /// The tiles, in placement order.
    pub fn tiles(&self) -> &[AieTile] {
        &self.tiles
    }

    /// The FIFOs of the region, one per value.
    pub fn fifos(&self) -> &[AieFifo] {
        &self.fifos
    }

    /// The shape ABI the recipe was built for: the region's host side.
    pub fn abi(&self) -> &AieShapeAbi {
        &self.abi
    }

    /// How many times each core runs its program per dispatch (one).
    pub fn invocations(&self) -> u64 {
        self.invocations
    }

    /// Tile-local bytes the busiest tile reserves for its FIFO buffers (at their depth) and tile-local scratch
    /// buffers (no overflow: construction refused one).
    pub fn tile_local_bytes(&self) -> u64 {
        self.tile_local_bytes
    }

    /// The host windows of every FIFO.
    pub fn host_windows(&self) -> impl Iterator<Item = DmaWindow> + '_ {
        self.fifos.iter().flat_map(|fifo| {
            std::iter::once(&fifo.producer)
                .chain(&fifo.consumers)
                .filter_map(|end| match end {
                    FifoEnd::Host { window, .. } => Some(*window),
                    FifoEnd::Tile { .. } => None,
                })
        })
    }

    /// How many streams tile `tile` reads and writes: the DMA channels its core uses.
    pub fn tile_streams(&self, tile: usize) -> (u32, u32) {
        let mut reads = 0;
        let mut writes = 0;
        for (port, &fifo) in self.tiles[tile].ports.iter().enumerate() {
            let end = FifoEnd::Tile { tile, port };
            if self.fifos[fifo].producer == end {
                writes += 1;
            } else {
                reads += 1;
            }
        }
        (reads, writes)
    }

    /// How many streams the host opens into the array and out of it: the shim channels the region uses.
    pub fn host_streams(&self) -> (u32, u32) {
        let reads = self
            .fifos
            .iter()
            .filter(|fifo| matches!(fifo.producer, FifoEnd::Host { .. }))
            .count();
        let writes = self
            .fifos
            .iter()
            .flat_map(|fifo| fifo.consumers.iter())
            .filter(|end| matches!(end, FifoEnd::Host { .. }))
            .count();
        (
            u32::try_from(reads).unwrap_or(u32::MAX),
            u32::try_from(writes).unwrap_or(u32::MAX),
        )
    }

    /// The recipe's canonical text: versioned, tagged and length-prefixed, and the file the driver reads
    /// (with the driver's `object` lines appended).
    pub fn canonical(&self) -> String {
        let mut out = String::from("poot-aie-recipe-v4\n");
        canonical_field(&mut out, "target", &self.target.canonical());
        canonical_field(&mut out, "invocations", &self.invocations.to_string());
        for (index, tile) in self.tiles.iter().enumerate() {
            let mut record = format!(
                "index={index};ports={};steps={}",
                join(tile.ports.iter()),
                tile.steps
            );
            if !tile.scratch.is_empty() {
                let scratch = join(
                    tile.scratch
                        .iter()
                        .map(|s| format!("{}:{:?}", s.elements, s.element)),
                );
                record.push_str(&format!(";scratch={scratch}"));
            }
            canonical_field(&mut out, "tile", &record);
        }
        for (index, fifo) in self.fifos.iter().enumerate() {
            canonical_field(
                &mut out,
                "fifo",
                &format!(
                    "index={index};producer={};consumers={};depth={};elems={};per_run={};elem={:?}",
                    end_canonical(fifo.producer),
                    join(fifo.consumers.iter().map(|&end| end_canonical(end))),
                    fifo.depth,
                    fifo.elements,
                    fifo.per_run,
                    fifo.element
                ),
            );
        }
        out.push_str(&abi_canonical(&self.abi));
        out
    }
}

/// Tile-local bytes the busiest of `tiles` reserves for the buffers of the FIFOs it lists in `fifos` (at their
/// depth) and its tile-local scratch buffers.
///
/// # Errors
///
/// [`AieAbiMismatch::TileLocalOverflow`] past `u64`.
pub(crate) fn busiest_tile_bytes(
    tiles: &[AieTile],
    fifos: &[AieFifo],
) -> Result<u64, AieAbiMismatch> {
    let mut busiest = 0u64;
    for tile in tiles {
        let fifo_bytes = tile.ports.iter().try_fold(0u64, |total, &fifo| {
            let fifo = &fifos[fifo];
            let one = fifo
                .elements
                .checked_mul(fifo.element.byte_width() as u64)?;
            total.checked_add(one.checked_mul(u64::from(fifo.depth))?)
        });
        let reserved = fifo_bytes.and_then(|total| {
            tile.scratch.iter().try_fold(total, |acc, scratch| {
                let bytes = scratch
                    .elements
                    .checked_mul(scratch.element.byte_width() as u64)?;
                acc.checked_add(bytes)
            })
        });
        busiest = busiest.max(reserved.ok_or(AieAbiMismatch::TileLocalOverflow)?);
    }
    Ok(busiest)
}

/// `items` joined by commas.
fn join<T: std::fmt::Display>(items: impl Iterator<Item = T>) -> String {
    items
        .map(|item| item.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn end_canonical(end: FifoEnd) -> String {
    match end {
        FifoEnd::Host { binding, window } => {
            let loops = |values: [u64; 4]| values.map(|v| v.to_string()).join("x");
            format!(
                "host.{binding}.{}.{}.{}",
                window.offset,
                loops(window.sizes),
                loops(window.strides)
            )
        }
        FifoEnd::Tile { tile, port } => format!("tile.{tile}.{port}"),
    }
}

/// Append one canonical `tag[len]=value` record to `out`: the length-tagged form every identity text is
/// built from, so two different field sequences cannot render the same text.
pub(crate) fn canonical_field(out: &mut String, tag: &str, value: &str) {
    let _ = writeln!(out, "{tag}[{}]={value}", value.len());
}

/// The shape ABI in canonical text: ordered, with every dimension (equal element counts under different
/// dimensions are different ABIs), the full storage record, access, proved access range and the arena
/// placement the host and the link driver both address.
fn abi_canonical(abi: &AieShapeAbi) -> String {
    let mut out = String::new();
    for (index, arena) in abi.arenas().iter().enumerate() {
        canonical_field(
            &mut out,
            "arena",
            &format!(
                "index={index};access={:?};elem={:?};elements={}",
                arena.access(),
                arena.element(),
                arena.elements()
            ),
        );
    }
    for (index, binding) in abi.bindings().iter().enumerate() {
        let storage = binding.storage();
        canonical_field(
            &mut out,
            "binding",
            &format!(
                "index={index};element={:?};dtype={:?};layout={:?};access={:?};dims={:?};accessed={};arena={};offset={}",
                binding.element(),
                storage.dtype(),
                storage.layout(),
                binding.access(),
                binding.dims(),
                binding.accessed_elements(),
                binding.arena(),
                binding.offset()
            ),
        );
    }
    out
}

/// Check the recipe's host side is dense row-major storage, the only layout the sequential schedule moves.
fn check_host_layout(abi: &AieShapeAbi) -> Result<(), AieAbiMismatch> {
    for (index, binding) in abi.bindings().iter().enumerate() {
        if binding.storage().layout() != StorageLayout::Dense {
            return Err(AieAbiMismatch::Layout { index });
        }
    }
    Ok(())
}

impl AieLinkRecipe {
    /// Check that tile `tile`'s core and the recipe describe one core: its buffer parameters `args` are the
    /// tile's ports in count, element kind and which ones the tile writes. A core that can trap is refused (the
    /// ABI binds no error word).
    ///
    /// # Errors
    ///
    /// [`AieAbiMismatch`] naming the first disagreement.
    pub fn check_tile(
        &self,
        tile: usize,
        has_trap: bool,
        args: &[(ElementKind, ArgAccess)],
    ) -> Result<(), AieAbiMismatch> {
        if has_trap {
            return Err(AieAbiMismatch::Trap { tile });
        }
        let placed = &self.tiles[tile];
        let ports = &placed.ports;
        let expected_args = ports.len() + placed.scratch.len();
        if args.len() != expected_args {
            return Err(AieAbiMismatch::Count {
                tile,
                body: args.len(),
                recipe: expected_args,
            });
        }
        for (port, (&(element, access), &fifo)) in args.iter().zip(ports).enumerate() {
            let fifo = &self.fifos[fifo];
            if element != fifo.element.kind() {
                return Err(AieAbiMismatch::Element {
                    tile,
                    port,
                    body: element,
                    fifo: fifo.element.kind(),
                });
            }
            let writes = fifo.producer == FifoEnd::Tile { tile, port };
            if (access == ArgAccess::Write) != writes {
                return Err(AieAbiMismatch::Access {
                    tile,
                    port,
                    body_writes: access == ArgAccess::Write,
                    fifo_writes: writes,
                });
            }
        }
        for (offset, (&(element, access), scratch)) in
            args[ports.len()..].iter().zip(&placed.scratch).enumerate()
        {
            let port = ports.len() + offset;
            if element != scratch.element.kind() {
                return Err(AieAbiMismatch::Element {
                    tile,
                    port,
                    body: element,
                    fifo: scratch.element.kind(),
                });
            }
            if access != ArgAccess::Write {
                return Err(AieAbiMismatch::Access {
                    tile,
                    port,
                    body_writes: false,
                    fifo_writes: true,
                });
            }
        }
        Ok(())
    }
}
