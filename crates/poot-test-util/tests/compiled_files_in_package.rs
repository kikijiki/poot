//! Every file compiled into a package is inside that package (POOT-1700).
//!
//! Cargo records a file outside a package by its absolute path. Several checkouts share a target directory, so a
//! second checkout then judges the first one's file, finds it unchanged and reuses the first one's build
//! (POOT-1693, `scripts/check-cargo-freshness.sh`). That holds for every way a file is compiled in: `include!`,
//! `include_str!`, `include_bytes!`, a `#[path]` module and a target's `path` in a manifest. A file another package
//! owns is embedded there and exported; a file no package owns is read at run time through
//! `poot_test_util::repo_root()`.
//!
//! The scan reads the tokens of every `.rs` file under `crates/` and `benchmarks/`, so code behind any `cfg` is
//! read and a mention in a comment or a string is not. A path it cannot read is refused: it is spelled as a string
//! literal (or `concat!` of them) where the file is included, not in a `macro_rules!` body, whose relative paths
//! resolve against whichever file calls the macro. So is a source that leads out of its package by a symbolic link,
//! and a source in no package, which nothing would judge. The target paths of the workspace members' manifests are
//! read from `cargo metadata`.
//!
//! **What it does not see.** It is a scan of tokens, not a compiler, and these pass it:
//!
//! - a file a build script or a procedural macro reads (a build script's inputs are the rule of
//!   `.cargo/config.toml`, POOT-1686);
//! - an include macro imported under another name (`use std::include_str as embed;`);
//! - what an `include!`d file compiles in, where that file is not a `.rs` file of these trees;
//! - the target paths of a manifest outside the workspace (`benchmarks/runners/candle`);
//! - any source outside `crates/` and `benchmarks/`, the generated `.patched/wgpu-hal` among them.
//!
//! `CARGO_MANIFEST_DIR` is read at run time, never with `env!`: the compile cache reuses compile-time
//! values across worktrees.

use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::str::FromStr;

use proc_macro2::{Delimiter, Group, TokenStream, TokenTree};

/// The macros that compile a file in.
const INCLUDE_MACROS: &[&str] = &["include", "include_str", "include_bytes"];

/// A way a file is compiled in that may leave its package, or that the scan cannot judge.
#[derive(Debug, PartialEq, Eq)]
struct Finding {
    line: usize,
    what: String,
}

/// A path as a source spells it.
enum Spelled {
    /// A string literal, or `concat!` of string literals.
    Relative(String),
    /// `concat!(env!("OUT_DIR"), ..)`: what the literals after the package's build output directory spell.
    BuildOutput(String),
}

/// The value of the string literal `token`, plain or raw. A plain literal with an escape is not read.
fn string_literal(token: &TokenTree) -> Option<String> {
    let TokenTree::Literal(literal) = token else {
        return None;
    };
    let text = literal.to_string();
    if let Some(raw) = text.strip_prefix('r') {
        let raw = raw.trim_matches('#');
        return Some(raw.strip_prefix('"')?.strip_suffix('"')?.to_owned());
    }
    let inner = text.strip_prefix('"')?.strip_suffix('"')?;
    (!inner.contains('\\')).then(|| inner.to_owned())
}

fn is_punct(token: Option<&TokenTree>, expected: char) -> bool {
    matches!(token, Some(TokenTree::Punct(punct)) if punct.as_char() == expected)
}

fn is_ident(token: Option<&TokenTree>, expected: &str) -> bool {
    matches!(token, Some(TokenTree::Ident(ident)) if ident == expected)
}

/// `name!(..)` starting at `tokens[at]`: the macro's argument group.
fn macro_call<'a>(tokens: &'a [TokenTree], at: usize, name: &str) -> Option<&'a Group> {
    if !is_ident(tokens.get(at), name) || !is_punct(tokens.get(at + 1), '!') {
        return None;
    }
    match tokens.get(at + 2) {
        Some(TokenTree::Group(group)) => Some(group),
        _ => None,
    }
}

/// Whether the item after the attribute at `tokens[at]`, past further attributes and a visibility, is an inline
/// module (`mod name { .. }`).
fn on_inline_module(tokens: &[TokenTree], at: usize) -> bool {
    let mut rest = &tokens[at + 1..];
    loop {
        rest = match rest {
            [TokenTree::Punct(hash), TokenTree::Group(_), after @ ..] if hash.as_char() == '#' => {
                after
            }
            [TokenTree::Ident(public), after @ ..] if public == "pub" => match after {
                [TokenTree::Group(scope), after @ ..]
                    if scope.delimiter() == Delimiter::Parenthesis =>
                {
                    after
                }
                _ => after,
            },
            [TokenTree::Ident(keyword), _, TokenTree::Group(body), ..] => {
                return keyword == "mod" && body.delimiter() == Delimiter::Brace;
            }
            _ => return false,
        };
    }
}

/// The path the argument tokens of an include macro spell, or `None` when the scan cannot read them.
fn spelled_path(tokens: &[TokenTree]) -> Option<Spelled> {
    let tokens = match tokens.split_last() {
        Some((last, rest)) if is_punct(Some(last), ',') => rest,
        _ => tokens,
    };
    if let [token] = tokens {
        return string_literal(token).map(Spelled::Relative);
    }
    let arguments = macro_call(tokens, 0, "concat").filter(|_| tokens.len() == 3)?;
    let arguments: Vec<TokenTree> = arguments.stream().into_iter().collect();
    let mut joined = String::new();
    let mut build_output = false;
    for (index, argument) in arguments
        .split(|token| is_punct(Some(token), ','))
        .filter(|argument| !argument.is_empty())
        .enumerate()
    {
        match argument {
            [token] => joined.push_str(&string_literal(token)?),
            _ => {
                let variable = macro_call(argument, 0, "env")
                    .filter(|_| index == 0 && argument.len() == 3)?
                    .stream()
                    .into_iter()
                    .next()?;
                build_output = string_literal(&variable)? == "OUT_DIR";
                if !build_output {
                    return None;
                }
            }
        }
    }
    Some(if build_output {
        Spelled::BuildOutput(joined)
    } else {
        Spelled::Relative(joined)
    })
}

/// Whether `path`, spelled relative to the directory `directory` levels below its package's root, stays in the
/// package at every step. A path that climbs out and comes back is refused too: it resolves differently from a
/// nested inline module.
fn stays_inside(directory: usize, path: &str) -> bool {
    let mut depth = directory;
    Path::new(path)
        .components()
        .all(|component| match component {
            Component::CurDir => true,
            Component::Normal(_) => {
                depth += 1;
                true
            }
            Component::ParentDir => depth.checked_sub(1).map(|up| depth = up).is_some(),
            Component::RootDir | Component::Prefix(_) => false,
        })
}

/// Whether `file`, a link or reached through one, is in fact outside the directory `package`: cargo records where
/// a link leads. A file that does not exist leads nowhere.
fn leads_out(file: &Path, package: &Path) -> bool {
    file.canonicalize().is_ok_and(|target| {
        !target.starts_with(package.canonicalize().expect("the package root exists"))
    })
}

/// The source file being scanned: its directory, and the root of the package that holds it.
struct Source<'a> {
    directory: &'a Path,
    package: &'a Path,
}

impl Source<'_> {
    /// Why the file `path` names, relative to this source, is not known to be inside the package.
    fn judge(&self, path: &str) -> Option<String> {
        let below = self
            .directory
            .strip_prefix(self.package)
            .expect("a source is under its package's root")
            .components()
            .count();
        if !stays_inside(below, path) {
            return Some(format!("`{path}` leaves the package"));
        }
        // A symbolic link inside the package can still lead out of it.
        leads_out(&self.directory.join(path), self.package)
            .then(|| format!("`{path}` is a link that leaves the package"))
    }

    fn scan(&self, stream: TokenStream, in_macro_rules: bool, findings: &mut Vec<Finding>) {
        let tokens: Vec<TokenTree> = stream.into_iter().collect();
        for (at, token) in tokens.iter().enumerate() {
            let line = token.span().start().line;
            let mut refuse = |what: String| findings.push(Finding { line, what });
            for name in INCLUDE_MACROS {
                let Some(arguments) = macro_call(&tokens, at, name) else {
                    continue;
                };
                let arguments: Vec<TokenTree> = arguments.stream().into_iter().collect();
                match spelled_path(&arguments) {
                    _ if in_macro_rules => refuse(format!(
                        "`{name}!` in a `macro_rules!` body: spell it where the macro is called"
                    )),
                    Some(Spelled::BuildOutput(tail)) => {
                        if !tail
                            .strip_prefix('/')
                            .is_some_and(|below| stays_inside(0, below))
                        {
                            refuse(format!(
                                "`{name}!`: `{tail}` after `env!(\"OUT_DIR\")` leaves the build output"
                            ));
                        }
                    }
                    Some(Spelled::Relative(path)) => {
                        if let Some(why) = self.judge(&path) {
                            refuse(format!("`{name}!`: {why}"));
                        }
                    }
                    None => refuse(format!(
                        "`{name}!` with a path the scan cannot read: spell it as a string literal"
                    )),
                }
            }
            match token {
                TokenTree::Group(group) if group.delimiter() == Delimiter::Bracket => {
                    let before = |back: usize| at.checked_sub(back).and_then(|i| tokens.get(i));
                    let outer = is_punct(before(1), '#');
                    // `#![..]`, which for `path` names the directory of the inline module it is written in.
                    let inner = is_punct(before(1), '!') && is_punct(before(2), '#');
                    if outer || inner {
                        let attribute: Vec<TokenTree> = group.stream().into_iter().collect();
                        for value in path_values(&attribute) {
                            match value {
                                _ if in_macro_rules => refuse(
                                    "`#[path]` in a `macro_rules!` body: spell it where the module is"
                                        .to_owned(),
                                ),
                                Some(path) => {
                                    if inner || on_inline_module(&tokens, at) {
                                        refuse("`#[path]` on an inline module".to_owned());
                                    } else if let Some(why) = self.judge(&path) {
                                        refuse(format!("`#[path]`: {why}"));
                                    }
                                }
                                None => refuse(
                                    "`#[path]` with a path the scan cannot read".to_owned(),
                                ),
                            }
                        }
                    }
                    self.scan(group.stream(), in_macro_rules, findings);
                }
                TokenTree::Group(group) => {
                    // `macro_rules ! name { .. }`
                    let rules = at >= 3
                        && is_ident(tokens.get(at - 3), "macro_rules")
                        && is_punct(tokens.get(at - 2), '!');
                    self.scan(group.stream(), in_macro_rules || rules, findings);
                }
                _ => {}
            }
        }
    }
}

/// The values the attribute `attribute`, the tokens between its brackets, gives `path`: of `path = ".."`, and of
/// each such argument of a `cfg_attr(..)`, however deeply those nest. `None` is a value the scan cannot read.
fn path_values(attribute: &[TokenTree]) -> Vec<Option<String>> {
    if is_ident(attribute.first(), "path") && is_punct(attribute.get(1), '=') {
        let value = attribute.get(2).filter(|_| attribute.len() == 3);
        return vec![value.and_then(string_literal)];
    }
    match attribute {
        [name, TokenTree::Group(arguments), ..] if is_ident(Some(name), "cfg_attr") => {
            let arguments: Vec<TokenTree> = arguments.stream().into_iter().collect();
            arguments
                .split(|token| is_punct(Some(token), ','))
                .flat_map(path_values)
                .collect()
        }
        _ => Vec::new(),
    }
}

/// What the source text of the file `file`, in the package rooted at `package`, compiles in from elsewhere.
fn findings_in(file: &Path, package: &Path, text: &str) -> Vec<Finding> {
    let stream = TokenStream::from_str(text)
        .unwrap_or_else(|error| panic!("{} does not lex: {error}", file.display()));
    let source = Source {
        directory: file.parent().expect("a file has a directory"),
        package,
    };
    let mut findings = Vec::new();
    source.scan(stream, false, &mut findings);
    findings
}

/// The root of the package that holds `file`: the nearest ancestor below `root` whose manifest has a `[package]`.
fn package_of<'a>(file: &'a Path, root: &Path) -> Option<&'a Path> {
    file.ancestors()
        .skip(1)
        .take_while(|dir| dir.starts_with(root))
        .find(|dir| {
            std::fs::read_to_string(dir.join("Cargo.toml"))
                .is_ok_and(|text| text.lines().any(|line| line.trim() == "[package]"))
        })
}

/// Whether the directory `dir` is cargo's output: one named `target` that sits beside a manifest or holds the tag
/// cargo writes there. A module directory of that name is neither.
fn is_build_output(dir: &Path) -> bool {
    dir.file_name().is_some_and(|name| name == "target")
        && (dir.join("CACHEDIR.TAG").is_file() || dir.with_file_name("Cargo.toml").is_file())
}

fn rust_sources(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a readable source directory") {
        let path = entry.expect("a readable directory entry").path();
        if path.is_dir() {
            if !is_build_output(&path) {
                rust_sources(&path, found);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            found.push(path);
        }
    }
}

/// What the sources `files` of the checkout at `root` compile in from outside their packages.
fn source_offenders(root: &Path, files: &[PathBuf]) -> Vec<String> {
    let mut offenders = Vec::new();
    for file in files {
        let shown = file.strip_prefix(root).expect("a file of this checkout");
        let Some(package) = package_of(file, root) else {
            offenders.push(format!(
                "{}: in no package, so nothing judges what it compiles in: a source belongs to the package that \
                 compiles it",
                shown.display()
            ));
            continue;
        };
        // A plain `mod` names no path to judge, so every source is judged by where it leads.
        if leads_out(file, package) {
            offenders.push(format!(
                "{}: a link that leaves its package",
                shown.display()
            ));
        }
        let text = std::fs::read_to_string(file).expect("a readable source file");
        for finding in findings_in(file, package, &text) {
            offenders.push(format!(
                "{}:{}: {}",
                shown.display(),
                finding.line,
                finding.what
            ));
        }
    }
    offenders
}

/// The targets of `cargo metadata`'s packages whose root source (a build script's too) is outside the package.
fn targets_outside(metadata: &serde_json::Value) -> Vec<String> {
    let mut outside = Vec::new();
    for package in metadata["packages"].as_array().expect("packages") {
        let manifest = Path::new(package["manifest_path"].as_str().expect("manifest_path"));
        let root = manifest.parent().expect("a manifest has a directory");
        for target in package["targets"].as_array().expect("targets") {
            let source = Path::new(target["src_path"].as_str().expect("src_path"));
            // `Path::starts_with` compares components, and cargo resolves no `..` of a manifest's `path`.
            let inside = source
                .strip_prefix(root)
                .is_ok_and(|relative| stays_inside(0, relative.to_str().expect("a unicode path")));
            if !inside {
                outside.push(format!(
                    "{}: target source {}",
                    manifest.display(),
                    source.display()
                ));
            }
        }
    }
    outside
}

#[test]
fn every_compiled_file_is_inside_its_package() {
    let root = poot_test_util::repo_root();
    let mut files = Vec::new();
    rust_sources(&root.join("crates"), &mut files);
    rust_sources(&root.join("benchmarks"), &mut files);
    files.sort();
    assert!(
        files.len() > 100,
        "the scan found only {} files",
        files.len()
    );
    let mut offenders = source_offenders(&root, &files);
    let cargo = std::env::var_os("CARGO").expect("cargo sets CARGO for test runs");
    let metadata = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .args(["--locked", "--offline"])
        .current_dir(&root)
        .output()
        .expect("run cargo metadata");
    assert!(
        metadata.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&metadata.stderr)
    );
    offenders.extend(targets_outside(
        &serde_json::from_slice(&metadata.stdout).expect("cargo metadata prints JSON"),
    ));
    assert!(
        offenders.is_empty(),
        "{} ways to compile in a file that may be another checkout's in a shared target directory (embed it in the \
         package that owns it and export it, or read it at run time through poot_test_util::repo_root()):\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

/// What the scan finds in `source`, as the file `src/deep/file.rs` of a package.
fn scanned(source: &str) -> Vec<String> {
    let package = Path::new("/nowhere/package");
    findings_in(&package.join("src/deep/file.rs"), package, source)
        .into_iter()
        .map(|finding| format!("{}: {}", finding.line, finding.what))
        .collect()
}

/// The scan finds exactly one thing in `source`, and its finding holds `why`.
fn refused(source: &str, why: &str) {
    let found = scanned(source);
    assert!(
        found.len() == 1 && found[0].contains(why),
        "{source:?}: expected one finding holding {why:?}, found {found:?}"
    );
}

/// Mutation (observed red): descend into no `cfg_attr` among the arguments of another.
#[test]
fn a_path_in_a_nested_cfg_attr_is_refused() {
    refused(
        r#"#[cfg_attr(unix, cfg_attr(unix, path = "../../../m.rs"))] mod m;"#,
        "leaves the package",
    );
    refused(
        r#"#[cfg_attr(unix, cfg_attr(all(unix), path = ".."))] mod m { }"#,
        "inline module",
    );
}

/// `OUT_DIR` is the package's own build output; what follows it must stay under it.
/// Mutation (observed red): take every path that begins with `env!("OUT_DIR")`.
#[test]
fn a_path_that_leaves_the_build_output_is_refused() {
    for source in [
        r#"include!(concat!(env!("OUT_DIR"), "/../../x.rs"));"#,
        r#"include!(concat!(env!("OUT_DIR"), "x.rs"));"#,
    ] {
        refused(source, "leaves the build output");
    }
    refused(
        r#"include!(concat!(env!("OUT_DIR"), "/", env!("NAME")));"#,
        "cannot read",
    );
}

/// A temporary checkout holding `files` (path and text) and `links` (path and target).
fn checkout(files: &[(&str, &str)], links: &[(&str, &str)]) -> poot_test_util::UniqueTempPath {
    let root = poot_test_util::unique_temp_path("checkout");
    let place = |path: &str| {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().expect("a file has a directory"))
            .expect("create the fixture's directory");
        path
    };
    for (path, text) in files {
        std::fs::write(place(path), text).expect("write the fixture file");
    }
    for (path, target) in links {
        std::os::unix::fs::symlink(target, place(path)).expect("link the fixture file");
    }
    root
}

/// What the scan of the whole of `root` refuses.
fn offenders_of(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    rust_sources(root, &mut files);
    files.sort();
    source_offenders(root, &files)
}

/// The one offender of `root` holds `file` and `why`.
fn one_offender(root: &Path, file: &str, why: &str) {
    let found = offenders_of(root);
    assert!(
        found.len() == 1 && found[0].starts_with(file) && found[0].contains(why),
        "expected one offender in {file} holding {why:?}, found {found:?}"
    );
}

const PACKAGE: (&str, &str) = ("p/Cargo.toml", "[package]\nname = \"p\"\n");

/// A source the scan cannot place in a package is refused, so a scan that places nothing cannot pass.
/// Mutations (each observed red): pass over a file in no package; make `package_of` find none (the tree row goes
/// red too).
#[test]
fn a_source_in_no_package_is_refused() {
    let root = checkout(
        &[PACKAGE, ("p/src/lib.rs", ""), ("loose/stray.rs", "")],
        &[],
    );
    one_offender(&root, "loose/stray.rs", "in no package");
}

/// A path that stays in the package by its spelling can be a link that leads out: cargo records where it leads, and a
/// second checkout reused the first one's build of such a file.
/// Mutation (observed red): take every target of `Source::judge` as inside.
#[test]
fn an_included_link_that_leaves_the_package_is_refused() {
    let root = checkout(
        &[
            PACKAGE,
            ("outside.txt", ""),
            ("p/src/own.txt", ""),
            (
                "p/src/lib.rs",
                "const A: &str = include_str!(\"link.txt\");\nconst B: &str = include_str!(\"own.txt\");\n",
            ),
        ],
        &[("p/src/link.txt", "../../outside.txt")],
    );
    one_offender(&root, "p/src/lib.rs:1", "is a link that leaves the package");
}

/// The same for a source a plain `mod` finds, which names no path to judge.
/// Mutation (observed red): do not judge where a source file leads.
#[test]
fn a_source_file_linked_out_of_its_package_is_refused() {
    let root = checkout(
        &[PACKAGE, ("outside.txt", ""), ("p/src/lib.rs", "mod m;\n")],
        &[("p/src/m.rs", "../../outside.txt")],
    );
    one_offender(&root, "p/src/m.rs", "a link that leaves its package");
}

/// A module directory may be named `target`; only cargo's output of that name is passed over: one beside a
/// manifest, or one cargo tagged.
/// Mutations (each observed red): pass over every directory named `target`; pass over none.
#[test]
fn a_module_directory_named_target_is_read() {
    let escape = "const A: &str = include_str!(\"/etc/a\");\n";
    let root = checkout(
        &[
            PACKAGE,
            ("p/src/target/m.rs", escape),
            ("p/target/debug/out.rs", escape),
            ("p/benches/target/CACHEDIR.TAG", ""),
            ("p/benches/target/out.rs", escape),
        ],
        &[],
    );
    one_offender(&root, "p/src/target/m.rs:1", "leaves the package");
}

/// Mutations (each observed red): make `stays_inside` accept `ParentDir` at the root; drop the `in_macro_rules` arm
/// of `scan`; drop the `cfg_attr` arm of `path_values`.
#[test]
fn the_scan_refuses_each_way_out_of_a_package() {
    let leaves = "leaves the package";
    refused(
        r#"const A: &str = include_str!("../../../other/a");"#,
        leaves,
    );
    refused(r#"const A: &[u8] = include_bytes!("../../../a",);"#, leaves);
    refused(r#"include!("/etc/a.rs");"#, leaves);
    refused(
        r##"const A: &str = include_str!(r#"../../../a"#);"##,
        leaves,
    );
    refused(
        r#"const A: &str = std::include_str!("../../../package/src/a");"#,
        leaves,
    );
    refused(
        r#"const A: &str = include_str!(concat!("../../", "../a"));"#,
        leaves,
    );
    refused(r#"#[path = "../../../shared/m.rs"] mod m;"#, leaves);
    refused(
        r#"#[cfg_attr(unix, path = "../../../m.rs")] mod m;"#,
        leaves,
    );
    refused(
        r#"fn f() { assert!(g(include_str!("../../../a"))); }"#,
        leaves,
    );
    let unread = "cannot read";
    refused(
        r#"const A: &str = include_str!(concat!(env!("HOME"), "/a"));"#,
        unread,
    );
    refused(r#"const A: &str = include_str!(SOMEWHERE);"#, unread);
    refused(r#"#[path = concat!("a", "b")] mod m;"#, unread);
    let body = "`macro_rules!` body";
    refused(
        r#"macro_rules! embed { ($n:literal) => { include_str!(concat!("../../a/", $n)) }; }"#,
        body,
    );
    refused(
        r#"macro_rules! embed { () => { include_str!("a") }; }"#,
        body,
    );
    refused(
        r#"macro_rules! module { () => { #[path = "m.rs"] mod m; }; }"#,
        body,
    );
    refused(r#"#[path = "d"] mod m { }"#, "inline module");
    refused(
        r#"#[path = ".."] #[cfg(unix)] pub(crate) mod m { }"#,
        "inline module",
    );
    refused(r#"mod m { #![path = ".."] }"#, "inline module");
}

#[test]
fn the_scan_accepts_what_stays_in_a_package() {
    for source in [
        r#"const A: &str = include_str!("../../tests/data/a.tsv");"#,
        r#"const A: &str = include_str!(concat!("../../assets/", "a", ".json"));"#,
        r#"include!(concat!(env!("OUT_DIR"), "/generated.rs"));"#,
        r#"#[path = "../sibling/m.rs"] mod m;"#,
        r#"entries! { json: include_str!("a.json") }"#,
        "//! `include_str!(\"../../../a\")` in a comment\nconst A: &str = \"include_str!(\\\"../../../a\\\")\";",
        r#"fn f(path: &str) { let include = [path = "../../../a"]; }"#,
    ] {
        assert_eq!(scanned(source), Vec::<String>::new(), "{source:?}");
    }
}

#[test]
fn a_target_source_outside_its_package_is_found() {
    let metadata = |source: &str| {
        serde_json::json!({"packages": [{
            "manifest_path": "/w/crates/p/Cargo.toml",
            "targets": [{"src_path": source}],
        }]})
    };
    assert!(targets_outside(&metadata("/w/crates/p/examples/e.rs")).is_empty());
    for outside in ["/w/benchmarks/e.rs", "/w/crates/p/../../benchmarks/e.rs"] {
        assert_eq!(targets_outside(&metadata(outside)).len(), 1, "{outside}");
    }
}
