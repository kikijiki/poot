//! Scripted fixtures for the NPU rows no hardware backs (POOT-664, POOT-1117).
//!
//! A scripted Peano/IRON toolchain for model-free AIE tests: the compiler's protocol handling and typed
//! failures are what the scripts prove, not machine code. No Peano or IRON driver is installed on the dev
//! box, and a script is not a driver. A test that needs numerical execution or hardware is a device row, not
//! one that uses this.
//!
//! Retained in `poot-npu` because `stack_pin`/`aie_pin`/scripted-driver builders read private
//! `crate::aie_compile` and `crate::aie_recipe` types and package-local `.pin` files.

use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use crate::aie_compile::{AIE_TOOLCHAIN_PIN, pin_value};
use crate::aie_recipe::{AieFifo, AieLinkRecipe, AieTile, DmaWindow, FifoEnd};
use poot_codegen::Toolchain;
use poot_npu_artifacts::AieShapeAbi;
use poot_target::{AieTargetId, ArgAccess};

/// The value of the `key` line of `npu-stack.pin`, the Intel NPU user-mode stack the narrowed-region reference was
/// validated against (POOT-1620). The file's comment lines state its keys.
pub fn stack_pin(key: &str) -> &'static str {
    pin_value(include_str!("../npu-stack.pin"), key)
        .unwrap_or_else(|| panic!("npu-stack.pin has no `{key}` line"))
}

/// The value of the `key` line of `aie-toolchain.pin`, the AIE tools the compiler runs.
pub fn aie_pin(key: &str) -> &'static str {
    pin_value(AIE_TOOLCHAIN_PIN, key)
        .unwrap_or_else(|| panic!("aie-toolchain.pin has no `{key}` line"))
}

fn script(dir: &Path, name: &str, body: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write the scripted driver");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("make the scripted driver executable");
    path.to_string_lossy().into_owned()
}

/// An ELF object whose `.stack_sizes` section gives one function of `frame` bytes, and which calls `calls`:
/// what a scripted Peano writes as the head of its core object.
pub fn stack_object(frame: u64, calls: &[&str]) -> Vec<u8> {
    let mut elf = object::write::Object::new(
        object::BinaryFormat::Elf,
        object::Architecture::I386,
        object::Endianness::Little,
    );
    let section = elf.add_section(
        Vec::new(),
        b".stack_sizes".to_vec(),
        object::SectionKind::Other,
    );
    // The function's address, four bytes in an ELF32 object, then its frame in ULEB128.
    let mut entry = vec![0u8; 4];
    let mut rest = frame;
    loop {
        let low = (rest & 0x7f) as u8;
        rest >>= 7;
        entry.push(if rest == 0 { low } else { low | 0x80 });
        if rest == 0 {
            break;
        }
    }
    elf.append_section_data(section, &entry, 1);
    for call in calls {
        elf.add_symbol(object::write::Symbol {
            name: call.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: object::SymbolKind::Text,
            scope: object::SymbolScope::Dynamic,
            weak: false,
            section: object::write::SymbolSection::Undefined,
            flags: object::SymbolFlags::None,
        });
    }
    elf.write().expect("a minimal ELF object writes")
}

/// The version line a scripted IRON driver states for the compiler to take it as its own beside the scripted
/// Peano at `llc`: the revision of the link driver the compiler was built with, the pinned mlir-aie and Peano,
/// the content of `llc`, then `identity`.
pub fn scripted_iron_version(llc: &str, identity: &str) -> String {
    let llc = std::fs::read(llc).expect("the scripted llc is written before its driver");
    format!(
        "poot-aie-link {}; mlir-aie {}; peano {}; llc {:016x}; {identity}",
        crate::aie_compile::revision_built_with(),
        aie_pin("mlir-aie"),
        aie_pin("peano"),
        poot_runtime_common::fnv1a_bytes(&llc)
    )
}

/// A [`Toolchain`] whose Peano (`POOT_AIE_LLC`) and, when `with_iron`, IRON (`POOT_AIE_IRON`) drivers are
/// scripts under `dir` that follow the documented driver protocol and write plausible outputs (the "object"
/// is an ELF object of one 64-byte frame that calls nothing, followed by the IR it was compiled from, so it
/// names its kernel symbol).
pub fn scripted_toolchain(dir: &Path, with_iron: bool) -> Toolchain {
    scripted_toolchain_with_stack(dir, with_iron, 64, &[])
}

/// [`scripted_toolchain`] whose core objects have a `frame`-byte frame and call the routines `calls`.
pub fn scripted_toolchain_with_stack(
    dir: &Path,
    with_iron: bool,
    frame: u64,
    calls: &[&str],
) -> Toolchain {
    let object = dir.join("core.elf");
    std::fs::write(&object, stack_object(frame, calls)).expect("write the scripted core object");
    let peano = script(
        dir,
        "peano",
        &format!(
            r#"case "$1" in --version) echo "fake-peano (aie2p)"; exit 0;; esac
for arg; do case "$prev" in -o) out="$arg";; esac; case "$arg" in *.ll) ll="$arg";; esac; prev="$arg"; done
cat '{}' "$ll" > "$out""#,
            object.display()
        ),
    );
    let version = scripted_iron_version(&peano, "fake-iron");
    let iron = script(
        dir,
        "iron",
        &format!(
            r#"case "$1" in --version) echo "{version}"; exit 0;; --platforms) echo npu2; exit 0;; esac
while [ $# -gt 0 ]; do case "$1" in --xclbin) x="$2";; --insts) i="$2";; esac; shift; done
printf 'xclbin2\0payload' > "$x"; printf 'IIII' > "$i""#
        ),
    );
    Toolchain::from_env_with(move |name| match name {
        "POOT_AIE_LLC" => Some(peano.clone()),
        "POOT_AIE_IRON" => with_iron.then(|| iron.clone()),
        _ => None,
    })
}

/// The recipe of a region of one tile whose body takes `abi`'s bindings, in order: each read binding is a
/// host-to-tile FIFO and each written one a tile-to-host FIFO. The shape every region of one equation has,
/// for a test that links a single body against a hand-built ABI.
pub fn single_tile_recipe(target: AieTargetId, abi: &AieShapeAbi) -> AieLinkRecipe {
    let fifos = abi
        .bindings()
        .iter()
        .enumerate()
        .map(|(binding, b)| {
            let (host, tile) = (
                FifoEnd::Host {
                    binding,
                    window: DmaWindow::whole(b.elements()),
                },
                FifoEnd::Tile {
                    tile: 0,
                    port: binding,
                },
            );
            let (producer, consumer) = match b.access() {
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
    let tile = AieTile {
        ports: (0..abi.bindings().len()).collect(),
        steps: 1,
        scratch: Vec::new(),
    };
    AieLinkRecipe::new(target, abi.clone(), vec![tile], fifos)
        .expect("one tile over a shape ABI is a region")
}
