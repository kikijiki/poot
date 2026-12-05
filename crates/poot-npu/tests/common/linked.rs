//! Regions the device rows hand the compiler their own bodies for: each tile reads host tensors, one per
//! input port, and writes one, linked by the real Peano and IRON driver and run through XRT.

use poot_codegen::{CodegenTarget, KernelCache, Toolchain};
use poot_executor::{Arg, Device, DeviceDispatch, LaunchKind, write_slice};
use poot_kernel_ir::Body;
use poot_npu::{
    AieCompileError, AieCompiled, AieFifo, AieLinkRecipe, AieTile, DmaWindow, FifoEnd, XdnaBuffer,
    XdnaDevice, aie_kernel_handle, compile_aie,
};
use poot_npu_artifacts::{AieBinding, AieInvocation, AieShapeAbi};
use poot_runtime_common::BufferRole;
use poot_target::{AieElement, AieTargetId, ArgAccess};

/// A tensor of a tile: its element and its dimensions.
pub(crate) type Port = (AieElement, Vec<u64>);

/// One tile of a region: its body, whose parameters are its inputs and then its output, and their tensors.
pub(crate) struct Tile {
    pub(crate) body: Body,
    pub(crate) inputs: Vec<Port>,
    pub(crate) out: Port,
}

/// The region of `tiles`, each between its own host tensors: the bindings are every tile's inputs, tile by
/// tile, and then every tile's output, so the tensors of one element and access share an arena at different
/// offsets. FIFO `i` is binding `i`.
fn region(tiles: &[Tile]) -> (AieShapeAbi, AieLinkRecipe) {
    let inputs = tiles.iter().enumerate().flat_map(|(tile, t)| {
        t.inputs
            .iter()
            .enumerate()
            .map(move |(port, tensor)| (tile, port, tensor, ArgAccess::Read))
    });
    let outputs = tiles
        .iter()
        .enumerate()
        .map(|(tile, t)| (tile, t.inputs.len(), &t.out, ArgAccess::Write));
    let declared: Vec<_> = inputs.chain(outputs).collect();
    let bindings = declared
        .iter()
        .enumerate()
        .map(|(index, (_, _, (element, dims), access))| {
            let elements = dims.iter().product();
            AieBinding::new(index, element.storage(), *access, dims, elements).unwrap()
        })
        .collect();
    let abi = AieShapeAbi::new(bindings).unwrap();
    let fifos = abi
        .bindings()
        .iter()
        .zip(&declared)
        .enumerate()
        .map(|(binding, (b, &(tile, port, _, access)))| {
            let host = FifoEnd::Host {
                binding,
                window: DmaWindow::whole(b.elements()),
            };
            let tile = FifoEnd::Tile { tile, port };
            let (producer, consumer) = match access {
                ArgAccess::Read => (host, tile),
                ArgAccess::Write => (tile, host),
            };
            AieFifo {
                producer,
                consumers: vec![consumer],
                depth: AieLinkRecipe::FIFO_DEPTH,
                elements: b.elements(),
                per_run: 1,
                element: b.element(),
            }
        })
        .collect();
    let placed = tiles
        .iter()
        .enumerate()
        .map(|(tile, t)| AieTile {
            ports: (0..=t.inputs.len())
                .map(|port| {
                    declared
                        .iter()
                        .position(|&(at, p, ..)| (at, p) == (tile, port))
                        .expect("every port is bound")
                })
                .collect(),
            steps: 1,
            scratch: Vec::new(),
        })
        .collect();
    let recipe = AieLinkRecipe::new(AieTargetId::Xdna2, abi.clone(), placed, fifos).unwrap();
    (abi, recipe)
}

/// A region linked by the real toolchain and loaded on `device` (one new hardware context), with a buffer of
/// each binding's own storage.
pub(crate) struct Loaded {
    kernel: <XdnaDevice as Device>::Kernel,
    invocation: AieInvocation,
    buffers: Vec<(XdnaBuffer, usize, usize)>,
    reads: usize,
}

/// The region of `tiles` compiled and linked by the real toolchain, into a kernel cache of its own.
pub(crate) fn compile(tiles: &[Tile]) -> Result<AieCompiled, AieCompileError> {
    let (_, recipe) = region(tiles);
    let dir = poot_test_util::unique_temp_path("npu-region");
    std::fs::create_dir_all(&*dir).unwrap();
    let programs: Vec<_> = tiles.iter().map(|tile| (&tile.body).into()).collect();
    compile_aie(
        &programs,
        &recipe,
        &Toolchain::from_env(),
        &KernelCache::at(dir.join("cache"), CodegenTarget::AieCore),
        std::num::NonZeroU64::new(1 << 26).unwrap(),
    )
}

impl Loaded {
    pub(crate) fn new(device: &mut XdnaDevice, tiles: &[Tile]) -> Self {
        let (abi, _) = region(tiles);
        let compiled = compile(tiles)
            .unwrap_or_else(|e| panic!("the real Peano and IRON toolchain links the region: {e}"));
        let words = u32::try_from(compiled.artifact.instructions().len() / 4).unwrap();
        let invocation = AieInvocation::new(
            AieTargetId::Xdna2,
            std::num::NonZeroU32::new(words).unwrap(),
        );
        let kernel = device
            .load_kernel("rows", aie_kernel_handle(compiled.artifact))
            .expect("the kernel loads");
        let buffers = abi
            .bindings()
            .iter()
            .map(|b| {
                let elements = usize::try_from(b.elements()).unwrap();
                let buffer = device
                    .allocate(BufferRole::Activation, b.storage(), elements)
                    .expect("allocate");
                (buffer, elements, elements * b.element().byte_width())
            })
            .collect();
        let reads = tiles.iter().map(|tile| tile.inputs.len()).sum();
        Loaded {
            kernel,
            invocation,
            buffers,
            reads,
        }
    }

    /// One run over `inputs` (one per read binding, as stored bytes); the bytes of every written binding.
    pub(crate) fn run(&self, device: &mut XdnaDevice, inputs: &[Vec<u8>]) -> Vec<Vec<u8>> {
        assert_eq!(inputs.len(), self.reads);
        for ((buffer, _, len), bytes) in self.buffers.iter().zip(inputs) {
            assert_eq!(bytes.len(), *len);
            write_slice(device, buffer, 0, bytes).unwrap();
        }
        let args: Vec<Arg<'_, XdnaDevice>> = self
            .buffers
            .iter()
            .map(|(buffer, elems, _)| Arg {
                buffer,
                offset: 0,
                elems: *elems,
            })
            .collect();
        let mut args = args.into_iter();
        let all: Vec<_> = args.by_ref().take(self.buffers.len() - 1).collect();
        let output = args.next().expect("a region writes its last binding");
        device.begin().unwrap();
        device
            .dispatch(DeviceDispatch {
                kernel: &self.kernel,
                inputs: &all,
                output,
                launch: LaunchKind::Aie(self.invocation),
                work: 0,
            })
            .expect("the dispatch is the kernel's ABI");
        let recording = device.finish().unwrap();
        device.begin_step().unwrap();
        device.replay(&recording).expect("the recording runs");
        device.synchronize().unwrap();
        self.buffers[self.reads..]
            .iter()
            .map(|(buffer, _, len)| {
                let mut bytes = vec![0u8; *len];
                device.read(buffer, &mut bytes).unwrap();
                bytes
            })
            .collect()
    }
}
