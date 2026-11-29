//! POOT-1250: serve, the loader and the text services report failures as typed values. No type in their
//! production code is a `Result` whose error is a string, so a caller can match a failure instead of
//! classifying it by its text.
//!
//! The check parses each crate's module tree from its roots and reads every type written in it, so a
//! signature split over lines, a `Fn() -> Result<_, String>` bound, a type alias and
//! `type Error = String` are all seen. Items gated by `#[cfg(test)]`, and the modules they declare, are
//! not production code and are skipped.
//!
//! `CARGO_MANIFEST_DIR` is read at run time, never with `env!`: the compile cache reuses compile-time
//! values across worktrees.

use std::fs;
use std::path::{Path, PathBuf};

use syn::visit::{self, Visit};

const CHECKED_CRATES: &[&str] = &["poot-serve", "poot-load", "poot-text"];

fn workspace_root() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    Path::new(&manifest)
        .ancestors()
        .nth(2)
        .expect("the manifest dir is crates/<name>")
        .to_path_buf()
}

fn is_cfg_test(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<syn::Ident>()
                .is_ok_and(|ident| ident == "test")
    })
}

/// Whether `ty` spells a string: `String` under any path, or a `&str`.
fn is_string(ty: &syn::Type) -> bool {
    match ty {
        syn::Type::Path(path) => path
            .path
            .segments
            .last()
            .is_some_and(|segment| segment.ident == "String" && segment.arguments.is_empty()),
        syn::Type::Reference(reference) => matches!(
            &*reference.elem,
            syn::Type::Path(path) if path.path.is_ident("str")
        ),
        _ => false,
    }
}

/// What one source file holds: each stringly typed error, by line, and the file modules it declares.
#[derive(Default)]
struct Scan {
    found: Vec<usize>,
    modules: Vec<String>,
    /// The inline modules the visitor is inside, which prefix a nested `mod name;`.
    inline: Vec<String>,
}

impl<'ast> Visit<'ast> for Scan {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        let attrs = match item {
            syn::Item::Const(item) => &item.attrs,
            syn::Item::Enum(item) => &item.attrs,
            syn::Item::Fn(item) => &item.attrs,
            syn::Item::Impl(item) => &item.attrs,
            syn::Item::Mod(item) => &item.attrs,
            syn::Item::Static(item) => &item.attrs,
            syn::Item::Struct(item) => &item.attrs,
            syn::Item::Trait(item) => &item.attrs,
            syn::Item::Type(item) => &item.attrs,
            syn::Item::Use(item) => &item.attrs,
            _ => return visit::visit_item(self, item),
        };
        if !is_cfg_test(attrs) {
            visit::visit_item(self, item);
        }
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        if !is_cfg_test(&item.attrs) {
            visit::visit_impl_item_fn(self, item);
        }
    }

    fn visit_item_mod(&mut self, module: &'ast syn::ItemMod) {
        if module.content.is_none() {
            let mut path = self.inline.clone();
            path.push(module.ident.to_string());
            self.modules.push(path.join("/"));
        }
        self.inline.push(module.ident.to_string());
        visit::visit_item_mod(self, module);
        self.inline.pop();
    }

    fn visit_impl_item_type(&mut self, item: &'ast syn::ImplItemType) {
        if item.ident == "Error" && is_string(&item.ty) {
            self.found.push(item.ident.span().start().line);
        }
        visit::visit_impl_item_type(self, item);
    }

    fn visit_path_segment(&mut self, segment: &'ast syn::PathSegment) {
        if segment.ident == "Result"
            && let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments
        {
            let types: Vec<&syn::Type> = arguments
                .args
                .iter()
                .filter_map(|argument| match argument {
                    syn::GenericArgument::Type(ty) => Some(ty),
                    _ => None,
                })
                .collect();
            if let [_, error] = types[..]
                && is_string(error)
            {
                self.found.push(segment.ident.span().start().line);
            }
        }
        visit::visit_path_segment(self, segment);
    }
}

fn scan_source(source: &str, name: &Path) -> Scan {
    let file = syn::parse_file(source)
        .unwrap_or_else(|error| panic!("{} does not parse: {error}", name.display()));
    let mut scan = Scan::default();
    scan.visit_file(&file);
    scan
}

/// Scan `file` and every module file it declares outside `#[cfg(test)]`. `children` is the directory its
/// `mod name;` lines resolve in.
fn scan_tree(file: &Path, children: &Path, found: &mut Vec<String>, files: &mut usize) {
    let source =
        fs::read_to_string(file).unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
    let scan = scan_source(&source, file);
    *files += 1;
    found.extend(
        scan.found
            .iter()
            .map(|line| format!("{}:{line}", file.display())),
    );
    for module in scan.modules {
        let flat = children.join(format!("{module}.rs"));
        let nested = children.join(&module).join("mod.rs");
        let path = if flat.is_file() { flat } else { nested };
        scan_tree(&path, &children.join(&module), found, files);
    }
}

#[test]
fn serve_the_loader_and_the_text_services_have_no_string_errors() {
    let root = workspace_root();
    let (mut found, mut files) = (Vec::new(), 0);
    for name in CHECKED_CRATES {
        let src = root.join("crates").join(name).join("src");
        let roots: Vec<PathBuf> = ["lib.rs", "main.rs"]
            .iter()
            .map(|file| src.join(file))
            .filter(|path| path.is_file())
            .collect();
        assert!(!roots.is_empty(), "{name} has no crate root");
        for crate_root in roots {
            scan_tree(&crate_root, &src, &mut found, &mut files);
        }
    }
    assert!(files >= 30, "the walk reached only {files} files");
    assert!(
        found.is_empty(),
        "a failure typed as a string (give it an enum variant):\n{}",
        found.join("\n")
    );
}

/// The scanner sees each spelling and skips only test code: a check that found nothing because it could
/// not see would pass the row above.
#[test]
fn the_scan_sees_every_spelling_and_skips_only_test_code() {
    let source = r#"
        fn one() -> Result<u8, String> { todo!() }
        fn two(
            value: u8,
        ) -> std::result::Result<
            Vec<u8>,
            std::string::String,
        > { todo!() }
        fn three(check: impl Fn() -> Result<(), &'static str>) {}
        struct Held;
        impl TryFrom<u8> for Held {
            type Error = String;
        }
        fn typed() -> Result<String, Held> { todo!() }
        #[cfg(test)]
        mod tests {
            fn helper() -> Result<(), String> { todo!() }
            mod nested;
        }
        mod inline {
            fn four() -> Result<(), String> { todo!() }
            mod filed;
        }
        #[cfg(test)]
        mod skipped;
        mod followed;
    "#;
    let scan = scan_source(source, Path::new("fixture.rs"));
    assert_eq!(scan.found.len(), 5, "found at lines {:?}", scan.found);
    assert_eq!(scan.modules, ["inline/filed", "followed"]);
}
