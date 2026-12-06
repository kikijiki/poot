//! Compile feedback for the register feasibility of a tiling (POOT-1505).
//!
//! The planner's register model (`RegisterTiling::candidates`) estimates what a tiling holds across its `K` loop;
//! whether the compiled kernel spills is the compiler's to say. A runtime that can ask its compiler implements
//! [`CompiledRegisters`] and hands it to the compile ([`crate::CompileOptions::register_feedback`]): the selection
//! then compiles each candidate's [`RegisterProbe`] in cost order and takes the cheapest that does not spill, the
//! register model only pruning what cannot fit the lane at all.
//!
//! The contract:
//! - No feedback (the default): the plan is the register model's, unchanged. The plan summary, the launch census
//!   and `ptx-graph-check` compile without feedback, stay GPU-free and describe this plan.
//! - Feedback: the plan may differ from the no-feedback plan, and records the compiler that decided it
//!   ([`RegisterFeedback::compiler`], a reported fact). The same graph, caps and compiler give the same plan: a
//!   verdict is a function of the probe body and the compiler.
//! - A probe is the generator's body for the contraction's shape and tiling, its operands, format and rows,
//!   without an epilogue: the precision pass, the expert grouping and the final plan ask the same question of the
//!   same body, so they cannot disagree.
//! - A verdict is a function of what the compiler is given, which is the lowering of the body and not the body: the
//!   emitter that lowers it is code, and a verdict kept for a body must not outlive a change to it
//!   ([`ProbeLowering`], POOT-1692).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use poot_runtime_common::{PrivateDir, PrivateFile};
use poot_target::KernelCompiler;

/// A kernel compiled only to learn its registers: the body the generator emits for one candidate tiling of a
/// contraction's shape (POOT-1505).
#[derive(Clone, Debug, PartialEq)]
pub struct RegisterProbe {
    /// The kernel body; its `name` is unique per shape and tiling.
    pub body: poot_kernel_ir::Body,
}

impl RegisterProbe {
    /// A stable digest of the body (its serialized form): what names a verdict in one process. A verdict kept on
    /// disk is named by the lowering ([`ProbeLowering`]), which a change to the emitter moves and the body does not.
    pub fn digest(&self) -> blake3::Hash {
        blake3::hash(&serde_json::to_vec(&self.body).expect("a kernel body serializes"))
    }
}

/// What the compiler reports for a compiled probe.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterVerdict {
    /// Registers per lane the compiled kernel allocates (PTX `CU_FUNC_ATTRIBUTE_NUM_REGS`, AMD `.vgpr_count`).
    pub registers: u32,
    /// Bytes of per-lane local or private memory the kernel uses (PTX `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`, AMD the
    /// private segment): where a spilled register goes.
    pub local_bytes: u32,
}

impl RegisterVerdict {
    /// Whether the kernel keeps values in per-lane memory. Any local memory counts: a register spill and a local
    /// array alike put memory traffic in the loop, and the verdict does not tell them apart (POOT-1509: the driver
    /// JIT's local-memory verdict agrees with ptxas' spill verdict on all 385 sm_120 kernels of the sweep).
    pub const fn spills(self) -> bool {
        self.local_bytes > 0
    }
}

/// Why a probe has no verdict.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FeedbackError {
    /// The compiler refused the body.
    #[error("the compiler refused probe {name}: {reason}")]
    Compile {
        /// The probe body's name.
        name: String,
        /// What the compiler said.
        reason: String,
    },
    /// The device or driver failed outside compiling (a context, a query).
    #[error("the device failed for probe {name}: {reason}")]
    Device {
        /// The probe body's name.
        name: String,
        /// What failed.
        reason: String,
    },
}

/// A device's compiler, asked how many registers a probe allocates. Implemented by the PTX runtime (the driver JIT
/// and `cuFuncGetAttribute`). The planner treats a probe with no verdict (an error) as a tiling the device does not
/// run.
pub trait CompiledRegisters: Send + Sync + std::fmt::Debug {
    /// The compiler that compiles this device's kernels: part of what names a plan made with this feedback.
    fn compiler(&self) -> KernelCompiler;

    /// Compile `probe` and report its registers.
    fn compile(&self, probe: &RegisterProbe) -> Result<RegisterVerdict, FeedbackError>;
}

/// The compile feedback a compile plans with. Two handles are equal when they name the same compiler: the same
/// compiler gives the same verdicts, so the plan is the same.
#[derive(Clone, Debug)]
pub struct RegisterFeedback(Arc<dyn CompiledRegisters>);

impl RegisterFeedback {
    /// A handle on `compiler`.
    pub fn new(compiler: impl CompiledRegisters + 'static) -> Self {
        Self(Arc::new(compiler))
    }

    /// The compiler this feedback asks.
    pub fn compiler(&self) -> KernelCompiler {
        self.0.compiler()
    }

    /// Whether `probe` compiles without spilling: `false` when it spills or has no verdict.
    pub fn holds(&self, probe: &RegisterProbe) -> bool {
        self.0.compile(probe).is_ok_and(|verdict| !verdict.spills())
    }

    /// The oracle behind the handle, for a test that reads a verdict, not only whether it holds.
    #[cfg(any(test, feature = "test-support"))]
    pub fn oracle(&self) -> &dyn CompiledRegisters {
        &*self.0
    }
}

impl poot_kernelgen::SpillCheck for RegisterFeedback {
    fn holds(&self, probe: &poot_kernel_ir::Body) -> bool {
        RegisterFeedback::holds(
            self,
            &RegisterProbe {
                body: probe.clone(),
            },
        )
    }
}

/// How a selection decides register feasibility under `feedback`: the compiler where the compile has one, else the
/// register model.
pub(crate) fn feasibility(feedback: Option<&RegisterFeedback>) -> poot_kernelgen::Feasibility<'_> {
    match feedback {
        Some(feedback) => poot_kernelgen::Feasibility::Compiled(feedback),
        None => poot_kernelgen::Feasibility::Model,
    }
}

impl PartialEq for RegisterFeedback {
    fn eq(&self, other: &Self) -> bool {
        self.compiler() == other.compiler()
    }
}

impl Eq for RegisterFeedback {}

/// A compiler that can say, without compiling, what it is given for a probe: a name for the kernel the probe lowers
/// to. A verdict is a function of that kernel and the compiler, and the lowering is code (the emitter, in crates this
/// one does not see), so a verdict kept on disk is named by the lowering and not by the body that went into it
/// (POOT-1692: a body whose emission changed kept its verdict).
pub trait ProbeLowering: CompiledRegisters {
    /// A name that holds everything this compiler is given for `probe`, or why the probe lowers to nothing. Two
    /// probes whose names are equal are the same kernel.
    fn lowering(&self, probe: &RegisterProbe) -> Result<String, FeedbackError>;
}

/// An oracle whose verdicts are kept on disk, in the user's own directory `dir`, by compiler and lowering digest
/// ([`ProbeLowering`]): a probe is compiled once per compiler and lowering, and a later plan of the same graph reads
/// the verdict back (a planner's compile cache is per process; the ROCm code-object cache is in memory only). A
/// verdict file holds `registers local_bytes`; it is read only if nobody but the user can have written it
/// ([`PrivateDir::open_file`]) and written whole. An error is not cached.
#[derive(Debug)]
pub struct VerdictCache<O> {
    inner: O,
    dir: PrivateDir,
    memory: Mutex<HashMap<blake3::Hash, RegisterVerdict>>,
}

impl<O: ProbeLowering> VerdictCache<O> {
    /// `inner`'s verdicts, kept in `dir`.
    pub fn new(inner: O, dir: PrivateDir) -> Self {
        Self {
            inner,
            dir,
            memory: Mutex::new(HashMap::new()),
        }
    }

    /// The name of the directory of this cache's compiler's verdicts.
    fn compiler_name(&self) -> String {
        poot_codegen::verdict_compiler_dir(self.inner.compiler())
    }
}

/// The verdict in the file `name` of `dir`, if there is one to read there; a verified read refreshes the
/// entry's modification time ([`poot_codegen::record_entry_use`]).
fn read_verdict(dir: &PrivateDir, name: &str) -> Option<RegisterVerdict> {
    let Ok(PrivateFile::Open(mut file)) = dir.open_file(name) else {
        return None;
    };
    let mut text = String::new();
    file.read_to_string(&mut text).ok()?;
    let mut fields = text.split_whitespace().map(str::parse::<u32>);
    match (fields.next(), fields.next()) {
        (Some(Ok(registers)), Some(Ok(local_bytes))) => {
            let _ = poot_codegen::record_entry_use(&file);
            Some(RegisterVerdict {
                registers,
                local_bytes,
            })
        }
        _ => None,
    }
}

impl<O: ProbeLowering> CompiledRegisters for VerdictCache<O> {
    fn compiler(&self) -> KernelCompiler {
        self.inner.compiler()
    }

    fn compile(&self, probe: &RegisterProbe) -> Result<RegisterVerdict, FeedbackError> {
        let digest = probe.digest();
        if let Some(&verdict) = self.memory.lock().expect("the verdict map").get(&digest) {
            return Ok(verdict);
        }
        let name = poot_codegen::verdict_entry_name(&self.inner.lowering(probe)?);
        let compiler = self.compiler_name();
        // A directory that cannot be had, read or written is a slower planner, not a wrong one.
        let kept = self
            .dir
            .open_dir(&compiler)
            .inspect_err(|error| {
                tracing::warn!(
                    compiler,
                    %error,
                    "register-verdict cache directory is unusable"
                );
            })
            .ok();
        let verdict = match kept.as_ref().and_then(|dir| read_verdict(dir, &name)) {
            Some(verdict) => verdict,
            None => {
                let verdict = self.inner.compile(probe)?;
                if let Some(dir) = &kept {
                    let _ = dir.publish(&name, |file| {
                        writeln!(file, "{} {}", verdict.registers, verdict.local_bytes)
                    });
                }
                verdict
            }
        };
        self.memory
            .lock()
            .expect("the verdict map")
            .insert(digest, verdict);
        Ok(verdict)
    }
}

/// How a [`FakeCompiledRegisters`] answers a probe.
#[cfg(any(test, feature = "test-support"))]
pub type FakeVerdict =
    Box<dyn Fn(&RegisterProbe) -> Result<RegisterVerdict, FeedbackError> + Send + Sync>;

/// A compiler for tests: it reports `verdict(probe)` for every probe and counts the probes it was asked.
#[cfg(any(test, feature = "test-support"))]
pub struct FakeCompiledRegisters {
    /// The identity it reports.
    pub compiler: KernelCompiler,
    /// The verdict of a probe.
    pub verdict: FakeVerdict,
    /// How many probes it compiled.
    pub compiles: std::sync::atomic::AtomicUsize,
}

#[cfg(any(test, feature = "test-support"))]
impl std::fmt::Debug for FakeCompiledRegisters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeCompiledRegisters")
            .field("compiler", &self.compiler)
            .finish_non_exhaustive()
    }
}

/// A fake has no emitter: what it is given for a probe is the probe's body.
#[cfg(any(test, feature = "test-support"))]
impl ProbeLowering for FakeCompiledRegisters {
    fn lowering(&self, probe: &RegisterProbe) -> Result<String, FeedbackError> {
        Ok(probe.digest().to_hex().to_string())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl CompiledRegisters for FakeCompiledRegisters {
    fn compiler(&self) -> KernelCompiler {
        self.compiler
    }

    fn compile(&self, probe: &RegisterProbe) -> Result<RegisterVerdict, FeedbackError> {
        self.compiles
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (self.verdict)(probe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(name: &str) -> RegisterProbe {
        RegisterProbe {
            body: poot_kernel_ir::Body::new(name, 0, Vec::new(), Vec::new()),
        }
    }

    const CUDA: KernelCompiler = KernelCompiler {
        release: 13_020,
        compute_capability: (12, 0),
    };

    fn counting(local_bytes: u32) -> FakeCompiledRegisters {
        FakeCompiledRegisters {
            compiler: CUDA,
            verdict: Box::new(move |_| {
                Ok(RegisterVerdict {
                    registers: 200,
                    local_bytes,
                })
            }),
            compiles: Default::default(),
        }
    }

    /// A verdict is compiled once per compiler and probe, then read back: from memory in one process, and from disk
    /// in a later one (a fresh cache over the same directory). Mutation: skip the disk read in `VerdictCache::compile`;
    /// the second cache compiles again.
    #[test]
    fn a_verdict_is_compiled_once_and_read_back_from_disk() {
        let dir =
            std::env::temp_dir().join(format!("poot-verdict-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = VerdictCache::new(counting(0), held(&dir));
        assert_eq!(first.compile(&probe("a")).unwrap().local_bytes, 0);
        assert_eq!(first.compile(&probe("a")).unwrap().local_bytes, 0);
        assert_eq!(
            first
                .inner
                .compiles
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        let second = VerdictCache::new(counting(16), held(&dir));
        assert_eq!(
            second.compile(&probe("a")).unwrap().local_bytes,
            0,
            "the verdict on disk, not a new compile"
        );
        assert_eq!(
            second
                .inner
                .compiles
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert!(
            second.compile(&probe("b")).unwrap().spills(),
            "another probe compiles"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A compiler whose emitter is `emitter`: the same body lowers to different kernels under two of them.
    #[derive(Debug)]
    struct Emitted {
        fake: FakeCompiledRegisters,
        emitter: u8,
    }

    impl CompiledRegisters for Emitted {
        fn compiler(&self) -> KernelCompiler {
            self.fake.compiler()
        }

        fn compile(&self, probe: &RegisterProbe) -> Result<RegisterVerdict, FeedbackError> {
            self.fake.compile(probe)
        }
    }

    impl ProbeLowering for Emitted {
        fn lowering(&self, probe: &RegisterProbe) -> Result<String, FeedbackError> {
            Ok(format!(
                "{}/emitter {}",
                probe.digest().to_hex(),
                self.emitter
            ))
        }
    }

    /// A verdict is of the kernel the probe lowers to, and a change to the emitter changes that kernel and not the
    /// body (POOT-1692): the verdict one emitter's kernel earned is not read for another's, the same compiler
    /// and the same body notwithstanding. Mutation: name the verdict file by `probe.digest()` in `VerdictCache::compile`;
    /// the second emitter reads the first's clean verdict and does not compile.
    #[test]
    fn a_verdict_kept_for_one_lowering_is_not_read_for_another() {
        let dir =
            std::env::temp_dir().join(format!("poot-verdict-lowering-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = VerdictCache::new(
            Emitted {
                fake: counting(0),
                emitter: 1,
            },
            held(&dir),
        );
        assert!(!first.compile(&probe("a")).unwrap().spills());

        let second = VerdictCache::new(
            Emitted {
                fake: counting(16),
                emitter: 2,
            },
            held(&dir),
        );
        assert!(
            second.compile(&probe("a")).unwrap().spills(),
            "the verdict of another emitter's kernel is not this kernel's"
        );
        let same = VerdictCache::new(
            Emitted {
                fake: counting(16),
                emitter: 1,
            },
            held(&dir),
        );
        assert!(
            !same.compile(&probe("a")).unwrap().spills(),
            "the first emitter's verdict is still on disk for its own kernel"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn held(dir: &std::path::Path) -> PrivateDir {
        PrivateDir::open(dir).unwrap()
    }

    /// A verdict is read only from a file nobody but the user can have written: one the group can write, and a
    /// symlink to a good one, are compiled again and replaced. A directory removed since it was opened keeps no
    /// verdict and is not made again.
    /// Mutation: read the file by its path, without judging it; the group-writable verdict is read.
    #[test]
    fn a_verdict_others_could_have_written_is_not_read() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir =
            std::env::temp_dir().join(format!("poot-verdict-shared-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let clean = VerdictCache::new(counting(0), held(&dir));
        assert!(!clean.compile(&probe("a")).unwrap().spills());
        let compiler = dir.join(clean.compiler_name());
        let files: Vec<_> = std::fs::read_dir(&compiler)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        let [file] = files.as_slice() else {
            panic!("one verdict: {files:?}")
        };
        let spills_now = || {
            VerdictCache::new(counting(16), held(&dir))
                .compile(&probe("a"))
                .unwrap()
                .spills()
        };
        let set_mode = |mode| {
            std::fs::set_permissions(file, std::fs::Permissions::from_mode(mode)).unwrap();
        };

        set_mode(0o620);
        assert!(spills_now(), "a verdict the group can write");
        assert_eq!(
            std::fs::metadata(file).unwrap().permissions().mode() & 0o777,
            0o600,
            "replaced"
        );

        let elsewhere = dir.join("elsewhere");
        std::fs::write(&elsewhere, "200 0\n").unwrap();
        std::fs::remove_file(file).unwrap();
        symlink(&elsewhere, file).unwrap();
        assert!(spills_now(), "a symlink to a verdict");
        assert_eq!(std::fs::read_to_string(&elsewhere).unwrap(), "200 0\n");

        let removed = VerdictCache::new(counting(16), held(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(removed.compile(&probe("a")).unwrap().spills());
        assert!(!dir.exists(), "not made again");
    }

    /// Local memory of any size is a spill, a probe with no verdict does not hold, and two handles on the same compiler
    /// are equal. Mutation: make `spills` compare `local_bytes` with 16; the 16-byte probe holds.
    #[test]
    fn local_memory_and_a_failed_compile_refuse_the_probe() {
        let spilled = RegisterFeedback::new(counting(16));
        assert!(!spilled.holds(&probe("a")));
        let clean = RegisterFeedback::new(counting(0));
        assert!(clean.holds(&probe("a")));
        let failing = RegisterFeedback::new(FakeCompiledRegisters {
            compiler: CUDA,
            verdict: Box::new(|probe| {
                Err(FeedbackError::Compile {
                    name: probe.body.name.clone(),
                    reason: "refused".into(),
                })
            }),
            compiles: Default::default(),
        });
        assert!(!failing.holds(&probe("a")));
        assert_eq!(spilled, clean, "the same compiler");
    }

    #[test]
    fn a_verdict_read_from_disk_refreshes_its_last_use_time() {
        use std::time::{Duration, SystemTime};
        let dir =
            std::env::temp_dir().join(format!("poot-verdict-refresh-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let now = SystemTime::now();
        let day = Duration::from_secs(24 * 60 * 60);

        let first = VerdictCache::new(counting(0), held(&dir));
        assert!(!first.compile(&probe("a")).unwrap().spills());
        let compiler = dir.join(first.compiler_name());
        let [file]: [std::path::PathBuf; 1] = std::fs::read_dir(&compiler)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let set_mtime = |t: SystemTime| {
            std::fs::File::open(&file)
                .and_then(|f| f.set_modified(t))
                .unwrap();
        };
        let mtime = || std::fs::metadata(&file).unwrap().modified().unwrap();

        let aged = now - 6 * day;
        set_mtime(aged);
        let second = VerdictCache::new(counting(16), held(&dir));
        assert!(!second.compile(&probe("a")).unwrap().spills());
        assert!(
            mtime() > aged,
            "reading an aging verdict from disk must refresh its mtime"
        );

        let recent = now - Duration::from_secs(10 * 60);
        set_mtime(recent);
        let third = VerdictCache::new(counting(16), held(&dir));
        assert!(!third.compile(&probe("a")).unwrap().spills());
        assert_eq!(
            mtime(),
            recent,
            "a verdict hit within the refresh interval must not rewrite mtime"
        );

        std::fs::write(&file, "not a verdict\n").unwrap();
        set_mtime(aged);
        let failing = VerdictCache::new(
            FakeCompiledRegisters {
                compiler: CUDA,
                verdict: Box::new(|probe| {
                    Err(FeedbackError::Compile {
                        name: probe.body.name.clone(),
                        reason: "refused".into(),
                    })
                }),
                compiles: Default::default(),
            },
            held(&dir),
        );
        assert!(failing.compile(&probe("a")).is_err());
        assert_eq!(
            mtime(),
            aged,
            "a corrupt verdict miss must not refresh mtime"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Clone, Default)]
    struct CapturedLog(Arc<Mutex<Vec<u8>>>);

    impl Write for CapturedLog {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// An unusable `<register-verdicts>/<compiler>` directory (shared `0755` or symlinked) still compiles the
    /// probe, and logs a warning naming the directory and why `PrivateDir::open_dir` refused it; recompiling a
    /// single refused verdict file inside a valid directory replaces the file without warning about the directory.
    /// Mutation: drop `open_dir(..)`'s error with `.ok()` in `VerdictCache::compile`; `logged` is empty.
    #[test]
    fn an_unusable_verdict_directory_logs_a_warning_naming_its_reason() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let capture = |run: &dyn Fn()| -> String {
            let log = CapturedLog::default();
            let writer = log.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::WARN)
                .with_writer(move || writer.clone())
                .finish();
            tracing::subscriber::with_default(subscriber, run);
            String::from_utf8(log.0.lock().unwrap().clone()).unwrap()
        };

        let dir =
            std::env::temp_dir().join(format!("poot-verdict-dir-warn-test-{}", std::process::id()));
        let outside = std::env::temp_dir().join(format!(
            "poot-verdict-dir-outside-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);

        // 1. Shared (`0755`) compiler verdict directory: warns with path and mode, still compiles.
        let cache = VerdictCache::new(counting(0), held(&dir));
        let compiler_name = cache.compiler_name();
        let compiler_dir = dir.join(&compiler_name);
        std::fs::create_dir(&compiler_dir).unwrap();
        std::fs::set_permissions(&compiler_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        let shared_log = capture(&|| {
            assert!(!cache.compile(&probe("shared")).unwrap().spills());
        });
        assert!(
            shared_log.contains(&compiler_dir.display().to_string())
                && shared_log.contains("mode 0755, not 0700"),
            "shared verdict dir warning must name the directory and mode refusal, got: {shared_log:?}"
        );

        // 2. Symlinked compiler verdict directory: warns with path and not-a-real-directory reason, still compiles.
        std::fs::remove_dir(&compiler_dir).unwrap();
        PrivateDir::open(&outside).unwrap();
        symlink(&outside, &compiler_dir).unwrap();

        let symlink_cache = VerdictCache::new(counting(16), held(&dir));
        let symlink_log = capture(&|| {
            assert!(symlink_cache.compile(&probe("symlinked")).unwrap().spills());
        });
        assert!(
            symlink_log.contains(&compiler_dir.display().to_string())
                && symlink_log.contains("not a real directory"),
            "symlinked verdict dir warning must name the directory and symlink refusal, got: {symlink_log:?}"
        );

        // 3. Valid `0700` compiler directory with one group-writable verdict file: replaced without a directory warn.
        std::fs::remove_file(&compiler_dir).unwrap();
        let clean = VerdictCache::new(counting(0), held(&dir));
        assert!(!clean.compile(&probe("file_only")).unwrap().spills());
        let [verdict_file]: [std::path::PathBuf; 1] = std::fs::read_dir(&compiler_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        std::fs::set_permissions(&verdict_file, std::fs::Permissions::from_mode(0o620)).unwrap();

        let recompile = VerdictCache::new(counting(16), held(&dir));
        let file_log = capture(&|| {
            assert!(recompile.compile(&probe("file_only")).unwrap().spills());
        });
        assert!(
            file_log.is_empty(),
            "a single refused verdict file is replaced without a directory warning, got: {file_log:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }
}
