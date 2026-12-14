//! Ratchets on the test-only surface of the production crates (POOT-1247): the `test-support` gates in library
//! sources, the crates `poot-models`' test support can reach, and who assembles the staged pipeline by hand.
//!
//! `cargo` and the repository root are read at run time, never with `env!`: the compile cache reuses
//! compile-time values across worktrees.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use poot_test_util::repo_root;

/// Lines under `crates/*/src` that name the `test-support` feature. It was 545 when this row landed
/// (345 after POOT-1247/1248, 328 in POOT-1657, lowered to 302 in POOT-1763). Lower it when a gate goes away;
/// a new gate has to replace one.
const GATE_CEILING: usize = 302;

/// Total source lines in `test_support` paths under `crates/*/src` (R2-C5-010, POOT-1657). It was
/// 12,793 before POOT-1657 moved pure-public fixtures (`fragment_probe`, `i32_*gather`, `qwen4_35b_a3b`,
/// `judge`) into dev-only crates and test helpers, 11,213 after POOT-1657, and 11,196 after POOT-1763
/// removed `test_support::plan_eqn`. Lower it when fixtures move out of production crates.
const TEST_SUPPORT_LINE_CEILING: usize = 11_196;

/// Built from two pieces so this file is not a match of its own rows.
const GATE: &str = concat!("feature = \"test-", "support\"");
const STAGED: &str = "compile_staged";
const PLACEMENT: &str = "DevicePlacement";
const PRODUCTION_CALLER: &str = "crates/poot-llm/src/driver/mod.rs";

fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            rust_files(&path, found);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            found.push(path);
        }
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn test_support_gates_stay_under_the_ceiling() {
    let mut sources = Vec::new();
    for member in std::fs::read_dir(repo_root().join("crates")).expect("the crates directory") {
        let src = member.expect("a crate directory").path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut sources);
        }
    }
    assert!(
        sources.len() > 100,
        "walked {} files; the workspace layout changed",
        sources.len()
    );
    let mut per_file: Vec<(usize, PathBuf)> = sources
        .into_iter()
        .map(|path| {
            let count = read(&path)
                .lines()
                .filter(|line| line.contains(GATE))
                .count();
            (count, path)
        })
        .filter(|(count, _)| *count > 0)
        .collect();
    per_file.sort_by(|a, b| b.cmp(a));
    let total: usize = per_file.iter().map(|(count, _)| count).sum();
    assert!(
        total <= GATE_CEILING,
        "{total} `test-support` gate lines under crates/*/src, above the ceiling of {GATE_CEILING}. Test the \
         production entry, or move the fixture into a module that is already gated. Most gated files: {:#?}",
        &per_file[..per_file.len().min(5)]
    );
}

#[test]
fn test_support_lines_stay_under_the_ceiling() {
    let root = repo_root();
    let mut sources = Vec::new();
    for member in std::fs::read_dir(root.join("crates")).expect("the crates directory") {
        let src = member.expect("a crate directory").path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut sources);
        }
    }
    let mut per_file: Vec<(usize, PathBuf)> = sources
        .into_iter()
        .filter(|path| {
            path.strip_prefix(&root)
                .expect("under the root")
                .to_string_lossy()
                .contains("test_support")
        })
        .map(|path| (read(&path).lines().count(), path))
        .collect();
    per_file.sort_by(|a, b| b.cmp(a));
    let total: usize = per_file.iter().map(|(count, _)| count).sum();
    assert!(
        total <= TEST_SUPPORT_LINE_CEILING,
        "{total} lines in `test_support` paths under crates/*/src, above the ceiling of \
         {TEST_SUPPORT_LINE_CEILING}. Move fixtures that need no private crate access into a dev-only crate \
         (`poot-executor-parity`, `poot-model-rows`, `poot-test-util`) or integration test module. Largest \
         files: {:#?}",
        &per_file[..per_file.len().min(5)]
    );
}

/// The crates `poot-models`' test support must not reach: the executor contract, its parity fixtures and the
/// profile reports. The rows that need them drive a device from above the model crate.
const UNREACHABLE_FROM_MODELS: [&str; 3] =
    ["poot-executor", "poot-executor-parity", "poot-profile"];

#[test]
fn poot_models_test_support_reaches_no_executor_parity_or_profile_crate() {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .current_dir(repo_root())
        .args([
            "tree",
            "--locked",
            "--offline",
            "--package",
            "poot-models",
            "--features",
            "test-support",
            "--edges",
            "normal",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ])
        .output()
        .expect("cargo tree runs");
    assert!(
        output.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tree = String::from_utf8(output.stdout).expect("cargo tree prints UTF-8");
    let mut names: Vec<&str> = tree
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    names.sort_unstable();
    names.dedup();
    assert!(
        names.contains(&"poot-graph-plan"),
        "the tree is not the featured one: {names:?}"
    );
    let reached: Vec<&str> = UNREACHABLE_FROM_MODELS
        .into_iter()
        .filter(|forbidden| names.contains(forbidden))
        .collect();
    assert!(
        reached.is_empty(),
        "poot-models with `test-support` reaches {reached:?}"
    );
}

/// Every file whose code names `compile_staged`, sorted. A file belongs here when it defines the function,
/// holds the one single-device helper, is the production driver, or places a graph on several stages or devices,
/// which that helper does not do. A test of a single-device program calls
/// `poot_graph_plan::test_support::{compile_single, compile_placed, compile_on, compile_homed}` and needs no row.
const COMPILE_STAGED_CALLERS: &[&str] = &[
    // a two-stage pipeline over two devices
    "crates/poot-executor-parity/src/attention.rs",
    // pipeline and tensor-parallel programs for the arena, coordinator and stage rows
    "crates/poot-executor/tests/buffer_plan_arena.rs",
    "crates/poot-executor/tests/coordinator.rs",
    // a pipeline over two device types
    "crates/poot-executor/tests/heterogeneous.rs",
    "crates/poot-executor/tests/staged_pipeline.rs",
    // a planned residency refused on a pipeline over two devices
    "crates/poot-graph-plan/src/multi_device/tests/residency.rs",
    // the function and its own rows
    "crates/poot-graph-plan/src/staged.rs",
    "crates/poot-graph-plan/src/staged/devices/tests.rs",
    "crates/poot-graph-plan/src/staged/tests.rs",
    "crates/poot-graph-plan/src/staged/tests_hosted.rs",
    // the one single-device helper
    "crates/poot-graph-plan/src/test_support.rs",
    // the production caller
    "crates/poot-llm/src/driver/mod.rs",
    // pipelines over two devices and tensor parallelism
    "crates/poot-llm/tests/ptx_multi_device_pipeline.rs",
    "crates/poot-llm/tests/ptx_tensor_parallel.rs",
    // a pipeline cut after chosen layers
    "crates/poot-model-rows/src/pipeline.rs",
    "crates/poot-models/tests/staged_qwen2_oracle.rs",
    "crates/poot-models/tests/tensor_parallel.rs",
];

/// The listed files that may spell the single-device placement next to the call: `compile_staged`'s own
/// definition and rows, and the helper.
const MAY_PLACE_SINGLE: &str = "crates/poot-graph-plan/src/";

/// `source` without its comments and its string and character literals: what the compiler resolves names in.
fn code_only(source: &str) -> String {
    let text: Vec<char> = source.chars().collect();
    let at = |index: usize| text.get(index).copied().unwrap_or('\0');
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut code = String::with_capacity(source.len());
    let mut i = 0;
    while i < text.len() {
        let c = text[i];
        let hashes = (i + 1..).take_while(|&j| at(j) == '#').count();
        if c == '/' && at(i + 1) == '/' {
            while i < text.len() && text[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && at(i + 1) == '*' {
            let mut depth = 0;
            loop {
                match (at(i), at(i + 1)) {
                    ('/', '*') => (depth, i) = (depth + 1, i + 2),
                    ('*', '/') => (depth, i) = (depth - 1, i + 2),
                    _ => i += 1,
                }
                if depth == 0 || i >= text.len() {
                    break;
                }
            }
            code.push(' ');
        } else if c == 'r'
            && at(i + 1 + hashes) == '"'
            && (i == 0 || !is_word(text[i - 1]) || matches!(text[i - 1], 'b' | 'c'))
        {
            i += hashes + 2;
            while i < text.len() && !(text[i] == '"' && (1..=hashes).all(|k| at(i + k) == '#')) {
                i += 1;
            }
            i += hashes + 1;
            code.push(' ');
        } else if c == '"' {
            i += 1;
            while i < text.len() && text[i] != '"' {
                i += if text[i] == '\\' { 2 } else { 1 };
            }
            i += 1;
            code.push(' ');
        } else if c == '\'' && (at(i + 1) == '\\' || at(i + 2) == '\'') {
            // A character literal; a lifetime has no closing quote and falls through.
            i += if at(i + 1) == '\\' { 3 } else { 2 };
            while i < text.len() && text[i] != '\'' {
                i += 1;
            }
            i += 1;
            code.push(' ');
        } else {
            code.push(c);
            i += 1;
        }
    }
    code
}

fn names_identifier(code: &str, identifier: &str) -> bool {
    code.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .any(|word| word == identifier)
}

/// Whether `code` names the single-device placement, directly or through an import that would let it be
/// written without its enum's name (a grouped, glob or renaming `use`).
fn names_single_placement(code: &str) -> bool {
    let dense: String = code.split_whitespace().collect();
    ["::Single", "::{", "::*", "as"].iter().any(|tail| {
        let spelled = format!("{PLACEMENT}{tail}");
        dense.contains(&spelled)
    })
}

/// A single-device program is the recipe `poot_graph_plan::test_support` holds once. Spelling the placement
/// is not what makes a copy of it (a `Partition` can come from another file, or the variant from an import), so
/// the rule is on the call: only the listed files name `compile_staged` at all, and a listed file outside the
/// compiler names no single-device placement.
#[test]
fn no_file_assembles_the_single_device_staged_pipeline_by_hand() {
    let root = repo_root();
    let mut files = Vec::new();
    for top in ["crates", "benchmarks"] {
        rust_files(&root.join(top), &mut files);
    }
    let mut callers = BTreeSet::new();
    let mut single = Vec::new();
    for path in files {
        let relative = path
            .strip_prefix(&root)
            .expect("under the root")
            .to_string_lossy()
            .into_owned();
        let code = code_only(&read(&path));
        if !names_identifier(&code, STAGED) {
            continue;
        }
        if !relative.starts_with(MAY_PLACE_SINGLE)
            && relative != PRODUCTION_CALLER
            && names_single_placement(&code)
        {
            single.push(relative.clone());
        }
        callers.insert(relative);
    }
    let listed: BTreeSet<String> = COMPILE_STAGED_CALLERS
        .iter()
        .map(ToString::to_string)
        .collect();
    let unlisted: Vec<&String> = callers.difference(&listed).collect();
    assert!(
        unlisted.is_empty(),
        "these files name compile_staged and are not in COMPILE_STAGED_CALLERS. For a single-device program \
         call poot_graph_plan::test_support::compile_single (or compile_placed, compile_on); add a row only \
         for a program on several stages or devices: {unlisted:#?}"
    );
    let stale: Vec<&String> = listed.difference(&callers).collect();
    assert!(
        stale.is_empty(),
        "these COMPILE_STAGED_CALLERS rows name no caller; delete them: {stale:#?}"
    );
    single.sort();
    assert!(
        single.is_empty(),
        "these listed files place a program on a single device by hand; call \
         poot_graph_plan::test_support::compile_single (or compile_placed, compile_on): {single:#?}"
    );
}

/// R2-A2-004 (POOT-1763 SC-001): `poot-graph-plan` seals every individual graph pass and per-equation
/// planner entry behind `compile`; none is re-exported from `lib.rs` (even under `test-support`), and
/// `test_support.rs` holds no `plan_eqn` wrapper. Pure pass/planner unit tests live inside
/// `crates/poot-graph-plan/src/` (`#[cfg(test)]`), while cross-crate tests compile through `compile`.
#[test]
fn graph_plan_exports_no_individual_pass_or_plan_eqn() {
    const FORBIDDEN_LIB_EXPORTS: &[&str] = &[
        "canonicalize",
        "collapse_reshape_chains",
        "cse",
        "dce",
        "declare_operand_precision",
        "elide_noop_transposes",
        "flash_attention",
        "fold_iota",
        "fuse",
        "legalize",
        "plan_eqn",
        "plan_eqn_choice",
        "plan_eqn_views",
        "rope_fusion",
        "routed_expert_sites",
        "slice_of_concat",
        "with_operand_precision",
    ];
    let root = repo_root();
    let lib_code = code_only(&read(&root.join("crates/poot-graph-plan/src/lib.rs")));
    let leaked: Vec<&str> = FORBIDDEN_LIB_EXPORTS
        .iter()
        .copied()
        .filter(|name| names_identifier(&lib_code, name))
        .collect();
    assert!(
        leaked.is_empty(),
        "crates/poot-graph-plan/src/lib.rs must not re-export individual passes or plan_eqn* helpers \
         (R2-A2-004): found {leaked:?}"
    );
    let ts_code = code_only(&read(
        &root.join("crates/poot-graph-plan/src/test_support.rs"),
    ));
    assert!(
        !names_identifier(&ts_code, "plan_eqn"),
        "crates/poot-graph-plan/src/test_support.rs must not expose plan_eqn (R2-A2-004)"
    );
}

/// Every file under `crates/poot-llm/tests/` or `benchmarks/` that names `poot_executor::Engine`,
/// glob-imports `poot_executor`, or drives an `Executor` directly (`.load_weights(` / `.add_entry(`),
/// sorted. A file belongs here only when it wraps a fake/counting `Device` to pass into `Driver::new`,
/// or tests low-level `Engine`/`Executor`/`Coordinator`/`WeightMap`/`poot-executor-parity` contracts
/// directly. High-level single-device model tests must go through `Driver` (`Driver::new` /
/// `Driver::prepare` + `open_executor`) and need no row.
const ENGINE_DIRECT_CALLERS: &[&str] = &[
    // fake/counting/recording Device wrappers passed directly into Driver::new
    "benchmarks/runners/poot/src/main.rs",
    "crates/poot-llm/tests/add_a_model/main.rs",
    "crates/poot-llm/tests/add_a_model/parallel_rows.rs",
    "crates/poot-llm/tests/add_a_model/tagged_rows.rs",
    "crates/poot-llm/tests/add_a_model/vlm_rows.rs",
    "crates/poot-llm/tests/host/capacity.rs",
    "crates/poot-llm/tests/host/prepared_budgets.rs",
    // low-level Engine / Executor / Coordinator / WeightMap / parity-table contract tests
    "crates/poot-llm/tests/ptx_multi_device_pipeline.rs",
    "crates/poot-llm/tests/ptx_parity_models.rs",
    "crates/poot-llm/tests/ptx_routed_prefill_unguarded.rs",
    "crates/poot-llm/tests/ptx_sc_acceptance.rs",
    "crates/poot-llm/tests/ptx_staged_pipeline.rs",
    "crates/poot-llm/tests/ptx_tensor_parallel.rs",
    "crates/poot-llm/tests/ptx_weight_map_binding.rs",
    "crates/poot-llm/tests/recurrent_snapshot_cost.rs",
    "crates/poot-llm/tests/rocm_executor_contract.rs",
    "crates/poot-llm/tests/rocm_executor_coverage.rs",
    "crates/poot-llm/tests/rocm_parity_models.rs",
    "crates/poot-llm/tests/rocm_routed_prefill_unguarded.rs",
    "crates/poot-llm/tests/rocm_staged_pipeline.rs",
    "crates/poot-llm/tests/rocm_weight_map_binding.rs",
    // fake Device wrappers passed into Driver::new
    "crates/poot-llm/tests/speculate.rs",
    "crates/poot-llm/tests/speculate_recurrent.rs",
    // low-level Engine timing, parity-table, executor-contract, staged-pipeline and weight-map tests
    "crates/poot-llm/tests/staged_timing.rs",
    "crates/poot-llm/tests/vulkan_parity_models.rs",
    "crates/poot-llm/tests/wgpu_executor_contract.rs",
    "crates/poot-llm/tests/wgpu_parity_models.rs",
    "crates/poot-llm/tests/wgpu_staged_pipeline.rs",
    "crates/poot-llm/tests/wgpu_weight_map_binding.rs",
];

#[derive(PartialEq, Eq)]
enum Token<'a> {
    Word(&'a str),
    ColonColon,
    Dot,
    LParen,
    LBrace,
    RBrace,
    Star,
    Other,
}

/// Tokenize comment- and literal-free Rust source into identifier words and the punctuation
/// needed to detect `Engine` references, `poot_executor` globs, and direct `Executor` calls.
fn tokenize(code: &str) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    let mut chars = code.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        if ch.is_alphanumeric() || ch == '_' {
            let mut end = start + ch.len_utf8();
            while let Some(&(idx, next)) = chars.peek() {
                if next.is_alphanumeric() || next == '_' {
                    end = idx + next.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            tokens.push(Token::Word(&code[start..end]));
        } else if ch == ':' && matches!(chars.peek(), Some(&(_, ':'))) {
            chars.next();
            tokens.push(Token::ColonColon);
        } else {
            tokens.push(match ch {
                '.' => Token::Dot,
                '(' => Token::LParen,
                '{' => Token::LBrace,
                '}' => Token::RBrace,
                '*' => Token::Star,
                _ => Token::Other,
            });
        }
    }
    tokens
}

/// Whether `tokens` glob-imports `poot_executor` (`poot_executor::*` or `poot_executor::{..., *}`).
fn imports_poot_executor_glob(tokens: &[Token<'_>]) -> bool {
    for i in 0..tokens.len() {
        if tokens[i] != Token::Word("poot_executor")
            || tokens.get(i + 1) != Some(&Token::ColonColon)
        {
            continue;
        }
        match tokens.get(i + 2) {
            Some(Token::Star) => return true,
            Some(Token::LBrace) => {
                let mut depth = 0usize;
                for token in &tokens[i + 2..] {
                    match token {
                        Token::LBrace => depth += 1,
                        Token::RBrace => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                break;
                            }
                        }
                        Token::Star => return true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Whether `tokens` drives an `Executor` directly via `.load_weights(`, `.add_entry(`, or
/// qualified `::load_weights` / `::add_entry`.
fn drives_executor_directly(tokens: &[Token<'_>]) -> bool {
    for i in 0..tokens.len() {
        let is_direct_method = matches!(tokens[i], Token::Word("load_weights" | "add_entry"));
        if !is_direct_method {
            continue;
        }
        let prev = i.checked_sub(1).and_then(|p| tokens.get(p));
        let next = tokens.get(i + 1);
        if prev == Some(&Token::Dot) && next == Some(&Token::LParen) {
            return true;
        }
        if prev == Some(&Token::ColonColon) {
            return true;
        }
    }
    false
}

/// Whether `code` (comments and literals already stripped) bypasses `Driver` by naming `Engine`
/// (construction, import, alias, type or function-item reference), glob-importing `poot_executor`,
/// or driving an `Executor` directly with `.load_weights(` / `.add_entry(`. Identifier boundary
/// checks keep distinct names like `RecordingEngine` / `DriverEngine` clean.
fn bypasses_driver(code: &str) -> bool {
    let tokens = tokenize(code);
    tokens.contains(&Token::Word("Engine"))
        || imports_poot_executor_glob(&tokens)
        || drives_executor_directly(&tokens)
}

/// R2-A2-002 (POOT-1763 SC-002): high-level tests under `crates/poot-llm/tests/` and `benchmarks/`
/// must enter through `Driver` (`Driver::new` / `Driver::prepare` + `open_executor`), never naming
/// `Engine` (including imports, aliases, type/function-item references, or `poot_executor::*` globs)
/// or driving an `Executor` directly (`.load_weights(` / `.add_entry(`) outside
/// `ENGINE_DIRECT_CALLERS`.
#[test]
fn no_high_level_test_bypasses_driver() {
    for sample in [
        "Engine::new(dev)",
        "Engine::<D>::with_timing(dev, t)",
        "let mk = Engine::new;",
        "type E = Engine<D>;",
        "use poot_executor::Engine as E; E::new(dev);",
        "use poot_executor::{Device, Engine};",
        "use poot_executor::*;",
        "use poot_executor::{Device, *};",
        "exec.load_weights(store, map, None)",
        "exec.add_entry(exe, &staged)",
        "Executor::load_weights(&mut *exec, store, map, None)",
        "<dyn Executor>::add_entry(&mut *exec, exe, &staged)",
    ] {
        assert!(
            bypasses_driver(&code_only(sample)),
            "expected bypasses_driver to reject: {sample}"
        );
    }
    for clean in [
        "RecordingEngine::new(dev)",
        "DriverEngine::new(dev)",
        "use poot_executor::Executor; let e = open_executor(BackendChoice::Ptx);",
        "// Engine::new(dev) and exec.load_weights(a, b, c)",
        "let s = \"Engine::new .load_weights( .add_entry(\";",
    ] {
        assert!(
            !bypasses_driver(&code_only(clean)),
            "expected bypasses_driver to allow: {clean}"
        );
    }

    let root = repo_root();
    let mut files = Vec::new();
    for top in ["crates/poot-llm/tests", "benchmarks"] {
        rust_files(&root.join(top), &mut files);
    }
    let mut callers = BTreeSet::new();
    for path in files {
        let relative = path
            .strip_prefix(&root)
            .expect("under the root")
            .to_string_lossy()
            .into_owned();
        let code = code_only(&read(&path));
        if bypasses_driver(&code) {
            callers.insert(relative);
        }
    }
    let listed: BTreeSet<String> = ENGINE_DIRECT_CALLERS
        .iter()
        .map(ToString::to_string)
        .collect();
    let unlisted: Vec<&String> = callers.difference(&listed).collect();
    assert!(
        unlisted.is_empty(),
        "these files name Engine, glob-import poot_executor, or drive an Executor directly \
         (.load_weights / .add_entry) and are not in ENGINE_DIRECT_CALLERS. Route high-level model \
         tests through Driver::new / Driver::prepare (with open_executor); add a row only for a \
         fake-device Driver test or a low-level Engine/Executor contract test: {unlisted:#?}"
    );
    let stale: Vec<&String> = listed.difference(&callers).collect();
    assert!(
        stale.is_empty(),
        "these ENGINE_DIRECT_CALLERS rows neither name Engine nor drive an Executor directly; \
         delete them: {stale:#?}"
    );
}
