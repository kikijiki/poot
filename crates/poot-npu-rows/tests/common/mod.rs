//! What the rows over Qwen2.5-0.5B share: the checkpoint, the NPU lock and a counting wrapper over a device.
#![allow(
    dead_code,
    reason = "compiled once per test binary, each using a different subset"
)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use poot_codegen::CompiledKernel;
use poot_executor::{
    Arg, CopyMechanism, Device, DeviceDispatch, DeviceTime, KernelRegisters, MemoryBound,
    RegionLoader, ShareError, SharedMemory, WeightUpload,
};
use poot_graph_plan::Target;
use poot_llm::driver::{LoadOptions, ModelHandle};
use poot_load::gguf::{GgufIndex, read_gguf};
use poot_models::model::Model;
use poot_models::registry::{RawConfig, Registry};
use poot_quant::StoredBytes;
use poot_quant::weights::WeightStore;
use poot_runtime_common::{BufferRole, MemoryCounterSnapshot};
use poot_target::{BufferStorage, MemoryTopology, ShareMechanism};

/// Qwen2.5-0.5B-Instruct from its official F16 GGUF, or `None` (a printed SKIP) without it.
pub(crate) fn checkpoint() -> Option<PathBuf> {
    poot_test_util::model_path(poot_test_util::checkpoint!(
        "qwen2.5-0.5b-gguf/qwen2.5-0.5b-instruct-fp16.gguf"
    ))
}

/// Qwen2.5-0.5B-Instruct from its official BF16 safetensors directory, or `None` (a printed SKIP) without it.
pub(crate) fn bf16_checkpoint() -> Option<PathBuf> {
    poot_test_util::model_path(poot_test_util::checkpoint!("qwen2.5-0.5b"))
}

/// The family model over the checkpoint's own store, mapped once: what a row that runs the traced step itself
/// binds.
pub(crate) fn model(path: &std::path::Path) -> (Box<dyn Model>, Arc<WeightStore>) {
    let bytes = StoredBytes::map(File::open(path).expect("the checkpoint opens")).expect("it maps");
    let index = GgufIndex::parse_shards(&[bytes]).expect("a GGUF");
    let raw = RawConfig::Gguf(&index);
    let store = read_gguf(&index).expect("the GGUF reads");
    let parts = Registry::builtin()
        .expect("the built-in families")
        .build(&raw, &store)
        .expect("the family builds");
    (parts.model, Arc::new(parts.store.unwrap_or(store)))
}

pub(crate) fn load(path: &std::path::Path) -> Arc<ModelHandle> {
    Arc::new(
        ModelHandle::load(
            path,
            &Registry::builtin().expect("the built-in families"),
            &LoadOptions::default(),
        )
        .expect("the checkpoint loads"),
    )
}

/// Hold `/tmp/poot-vpu.lock` until the returned file drops: two runs never share the Intel NPU.
pub(crate) fn lock() -> File {
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open("/tmp/poot-vpu.lock")
        .expect("open the NPU lock file");
    lock.lock().expect("take the NPU lock");
    lock
}

/// Hold `/tmp/poot-npu.lock` until the returned file drops: two runs never share the AMD XDNA2 NPU.
pub(crate) fn xdna_lock() -> File {
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open("/tmp/poot-npu.lock")
        .expect("open the XDNA2 NPU lock file");
    lock.lock().expect("take the XDNA2 NPU lock");
    lock
}

/// `tokens` token ids of English prose, each paragraph naming its number so no long cycle repeats.
pub(crate) fn prompt(handle: &ModelHandle, tokens: usize) -> Vec<u32> {
    let mut text = String::new();
    let mut paragraph = 0;
    loop {
        paragraph += 1;
        text.push_str(&format!(
            "Chapter {paragraph}. The harbour town woke slowly under a grey sky. Fishermen mended their nets \
             beside the stone quay, while a baker carried warm loaves to the inn. Nobody expected the \
             old lighthouse keeper to return after so many years, yet there she was, walking up the hill \
             with a battered suitcase and a letter that would change the town's history. "
        ));
        let ids = handle.text().encode(&text).expect("the prompt encodes");
        if ids.len() >= tokens {
            return ids[..tokens].to_vec();
        }
    }
}

/// The first `tokens` token ids of a count written out, `1, 2, 3, ...`: what follows depends on where in the
/// count it stands, so a cache whose rows sit at the wrong positions changes the tokens.
pub(crate) fn counting_prompt(handle: &ModelHandle, tokens: usize) -> Vec<u32> {
    let text: String = (1..80).map(|i| format!("{i}, ")).collect();
    let ids = handle.text().encode(&text).expect("the prompt encodes");
    assert!(ids.len() >= tokens, "the count is {} tokens", ids.len());
    ids[..tokens].to_vec()
}

/// What a [`Counted`] device was asked to do, shared with the row that made it.
#[derive(Default)]
pub(crate) struct Seen {
    /// Every replay (`"replay"`) and completed synchronize (`"synchronized"`), by device name and instant, in
    /// the order the coordinator made them across the devices that share this log.
    pub(crate) events: Vec<(&'static str, &'static str, Instant)>,
    /// The bytes of every carried state of the device whose states are kept, by its name, as the last
    /// synchronize left them.
    pub(crate) states: BTreeMap<String, Vec<u8>>,
    /// The name of the state last exported, which the import that follows it receives: the coordinator exports
    /// each shared home right after allocating it, and hands it to its importers right after.
    exported: Option<String>,
}

impl Seen {
    pub(crate) fn replays(&self, device: &str) -> usize {
        self.events
            .iter()
            .filter(|(d, what, _)| *d == device && *what == "replay")
            .count()
    }
}

/// `D` itself, with every replay logged and, when its states are kept, every carried state, its own or
/// imported, read after each synchronize. It forwards everything a split asks of a device; the rows that read
/// it are the only users.
pub(crate) struct Counted<D: Device> {
    inner: D,
    name: &'static str,
    seen: Rc<RefCell<Seen>>,
    keep_states: bool,
    states: Vec<(String, D::Buffer, usize)>,
    /// The name of the state allocated last, which an export names.
    allocated: Option<String>,
}

impl<D: Device> Counted<D>
where
    D::Buffer: Clone,
{
    pub(crate) fn new(
        inner: D,
        name: &'static str,
        seen: &Rc<RefCell<Seen>>,
        keep_states: bool,
    ) -> Self {
        Self {
            inner,
            name,
            seen: Rc::clone(seen),
            keep_states,
            states: Vec::new(),
            allocated: None,
        }
    }

    fn log(&self, what: &'static str) {
        self.seen
            .borrow_mut()
            .events
            .push((self.name, what, Instant::now()));
    }
}

impl<D: Device> Device for Counted<D>
where
    D::Buffer: Clone,
{
    type Buffer = D::Buffer;
    type Kernel = D::Kernel;
    type Recording = D::Recording;
    type Error = D::Error;

    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }

    fn target(&self) -> Target {
        self.inner.target()
    }

    fn memory_topology(&self) -> MemoryTopology {
        self.inner.memory_topology()
    }

    fn weight_upload(&self) -> WeightUpload {
        self.inner.weight_upload()
    }

    fn unified_memory(&self) -> bool {
        self.inner.unified_memory()
    }

    fn region_loader(&self) -> Option<&Rc<dyn RegionLoader>> {
        self.inner.region_loader()
    }

    fn kernel_registers(&self) -> Option<Arc<dyn KernelRegisters>> {
        self.inner.kernel_registers()
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.inner.memory()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.inner.free_memory_bytes()
    }

    fn memory_bound(&self) -> MemoryBound {
        self.inner.memory_bound()
    }

    fn host_free_memory_bytes(&self) -> Option<u64> {
        self.inner.host_free_memory_bytes()
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, Self::Error> {
        self.inner.copy_mechanism()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, Self::Error> {
        self.inner.allocate(role, storage, elems)
    }

    fn allocate_named(
        &mut self,
        name: &str,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, Self::Error> {
        let buffer = self.inner.allocate_named(name, role, storage, elems)?;
        if role == BufferRole::State {
            self.allocated = Some(name.to_owned());
            if self.keep_states {
                let bytes = elems * storage.element().byte_width();
                self.states.push((name.to_owned(), buffer.clone(), bytes));
            }
        }
        Ok(buffer)
    }

    fn export(
        &mut self,
        buffer: &Self::Buffer,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ShareError> {
        let memory = self.inner.export(buffer, mechanism)?;
        self.seen.borrow_mut().exported = self.allocated.clone();
        Ok(memory)
    }

    fn import(
        &mut self,
        memory: &SharedMemory,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, ShareError> {
        let buffer = self.inner.import(memory, storage, elems)?;
        if self.keep_states {
            let name = self
                .seen
                .borrow()
                .exported
                .clone()
                .expect("an import follows the export of its home");
            let bytes = elems * storage.element().byte_width();
            self.states.push((name, buffer.clone(), bytes));
        }
        Ok(buffer)
    }

    fn publish(&mut self, buffer: &Self::Buffer) -> Result<(), Self::Error> {
        self.inner.publish(buffer)
    }

    fn acquire(&mut self, buffer: &Self::Buffer) -> Result<(), Self::Error> {
        self.inner.acquire(buffer)
    }

    fn view(
        &self,
        buffer: &Self::Buffer,
        storage: BufferStorage,
    ) -> Result<Self::Buffer, Self::Error> {
        self.inner.view(buffer, storage)
    }

    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        self.inner.buffer_elems(buffer)
    }

    fn load_kernel(
        &mut self,
        key: &str,
        kernel: CompiledKernel,
    ) -> Result<Self::Kernel, Self::Error> {
        self.inner.load_kernel(key, kernel)
    }

    fn begin(&mut self) -> Result<(), Self::Error> {
        self.inner.begin()
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), Self::Error> {
        let arg = |a: &Arg<'_, Self>| (a.offset, a.elems);
        let inputs: Vec<Arg<'_, D>> = d
            .inputs
            .iter()
            .map(|a| {
                let (offset, elems) = arg(a);
                Arg {
                    buffer: a.buffer,
                    offset,
                    elems,
                }
            })
            .collect();
        let (offset, elems) = arg(&d.output);
        self.inner.dispatch(DeviceDispatch {
            kernel: d.kernel,
            inputs: &inputs,
            output: Arg {
                buffer: d.output.buffer,
                offset,
                elems,
            },
            launch: d.launch,
            work: d.work,
        })
    }

    fn copy(
        &mut self,
        src: &Self::Buffer,
        src_offset: u64,
        dst: &Self::Buffer,
    ) -> Result<(), Self::Error> {
        self.inner.copy(src, src_offset, dst)
    }

    fn finish(&mut self) -> Result<Self::Recording, Self::Error> {
        self.inner.finish()
    }

    fn begin_step(&mut self) -> Result<(), Self::Error> {
        self.inner.begin_step()
    }

    fn replay(&mut self, recording: &Self::Recording) -> Result<(), Self::Error> {
        self.log("replay");
        self.inner.replay(recording)
    }

    fn blocked_time(&self) -> Option<std::time::Duration> {
        self.inner.blocked_time()
    }

    fn abort(&mut self) -> Result<(), Self::Error> {
        self.inner.abort()
    }

    fn write_with(
        &mut self,
        dst: &Self::Buffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), Self::Error> {
        self.inner.write_with(dst, offset, len, fill)
    }

    fn read(&mut self, src: &Self::Buffer, out: &mut [u8]) -> Result<(), Self::Error> {
        self.inner.read(src, out)
    }

    fn synchronize(&mut self) -> Result<(), Self::Error> {
        self.inner.synchronize()?;
        self.log("synchronized");
        for (name, buffer, bytes) in &self.states {
            let mut out = vec![0u8; *bytes];
            self.inner.read(buffer, &mut out)?;
            self.seen.borrow_mut().states.insert(name.clone(), out);
        }
        Ok(())
    }

    fn device_time(&self) -> DeviceTime {
        self.inner.device_time()
    }

    fn measures_device_time(&self) -> bool {
        self.inner.measures_device_time()
    }

    fn identity(&self) -> Option<poot_runtime_common::DeviceIdentity> {
        self.inner.identity()
    }

    fn classify_fault(&self, error: &Self::Error) -> Option<(String, u32)> {
        self.inner.classify_fault(error)
    }
}
