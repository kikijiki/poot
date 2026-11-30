//! POOT-1250, POOT-1667: failures are typed values, so a caller can match a failure instead of classifying it
//! by its text. In the production code of the checked crates:
//!
//! - no type is a `Result` whose error is a string, and no `type Error` or `type Err` is a string;
//! - no error type, and no variant of one, holds only a message: one unnamed string, or one string field
//!   named for a message ([`MESSAGE_FIELDS`]). A lone string that is data (a tensor name, a tool's standard
//!   error) is a field named for what it holds.
//!
//! A string is `String` or `str`, also behind a reference, `Cow`, `Box`, `Arc`, `Rc`, `Option` or `Vec`, and
//! behind a type alias or a renamed import declared in any checked file.
//!
//! The check parses each crate's module tree from its roots and reads every type written in it, so a
//! signature split over lines and a `Fn() -> Result<_, String>` bound are seen. A macro body is read as
//! tokens, so a `Result` or a `type Error` written inside one is seen too. Items gated by `#[cfg(test)]`, and
//! the modules they declare, are not production code and are skipped.
//!
//! An error type is one that derives `Error` or has an `impl .. Error for ..` in a checked file.
//!
//! `CARGO_MANIFEST_DIR` is read at run time, never with `env!`: the compile cache reuses compile-time
//! values across worktrees.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{TokenStream, TokenTree};
use syn::visit::{self, Visit};

const CHECKED_CRATES: &[&str] = &[
    "poot-codegen",
    "poot-executor-parity",
    "poot-graph-plan",
    "poot-l0-runtime",
    "poot-load",
    "poot-models",
    "poot-orchestrator",
    "poot-ptx-device",
    "poot-rocm-device",
    "poot-rocm-runtime",
    "poot-serve",
    "poot-text",
    "poot-wgpu-runtime",
    "pootc",
];

/// Checked crates whose error variants are not checked, only their `Result` and `type Error` types: the
/// orchestrator's variants still hold messages as strings.
const VARIANTS_UNCHECKED: &[&str] = &["poot-orchestrator"];

/// Field names that say the string is a message about the failure, not a datum of it.
const MESSAGE_FIELDS: &[&str] = &[
    "cause",
    "description",
    "detail",
    "details",
    "error",
    "message",
    "msg",
    "reason",
    "why",
];

/// Generic types whose type argument is what the value holds.
const STRING_WRAPPERS: &[&str] = &["Arc", "Box", "Cow", "Option", "Rc", "Vec"];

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

fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
    match item {
        syn::Item::Const(item) => &item.attrs,
        syn::Item::Enum(item) => &item.attrs,
        syn::Item::Fn(item) => &item.attrs,
        syn::Item::Impl(item) => &item.attrs,
        syn::Item::Macro(item) => &item.attrs,
        syn::Item::Mod(item) => &item.attrs,
        syn::Item::Static(item) => &item.attrs,
        syn::Item::Struct(item) => &item.attrs,
        syn::Item::Trait(item) => &item.attrs,
        syn::Item::Type(item) => &item.attrs,
        syn::Item::Use(item) => &item.attrs,
        _ => &[],
    }
}

/// What the whole file set declares, which the check of one file needs: the names that stand for a string,
/// and the types that implement `Error`.
#[derive(Default)]
struct Names {
    strings: HashSet<String>,
    errors: HashSet<String>,
}

impl Names {
    /// Whether `ty` holds a string.
    fn is_string(&self, ty: &syn::Type) -> bool {
        match ty {
            syn::Type::Path(path) => path.path.segments.last().is_some_and(|segment| {
                let name = segment.ident.to_string();
                match &segment.arguments {
                    syn::PathArguments::None => {
                        name == "String" || name == "str" || self.strings.contains(&name)
                    }
                    syn::PathArguments::AngleBracketed(arguments) => {
                        STRING_WRAPPERS.contains(&name.as_str())
                            && arguments.args.iter().any(|argument| {
                                matches!(argument, syn::GenericArgument::Type(ty) if self.is_string(ty))
                            })
                    }
                    syn::PathArguments::Parenthesized(_) => false,
                }
            }),
            syn::Type::Reference(reference) => self.is_string(&reference.elem),
            syn::Type::Slice(slice) => self.is_string(&slice.elem),
            syn::Type::Array(array) => self.is_string(&array.elem),
            syn::Type::Paren(paren) => self.is_string(&paren.elem),
            syn::Type::Group(group) => self.is_string(&group.elem),
            _ => false,
        }
    }

    /// Read the aliases and error implementations of every file, until an alias of an alias adds nothing.
    fn of(files: &[(PathBuf, syn::File)]) -> Self {
        let mut names = Self::default();
        loop {
            let before = names.strings.len();
            for (_, file) in files {
                Declarations { names: &mut names }.visit_file(file);
            }
            if names.strings.len() == before {
                return names;
            }
        }
    }
}

struct Declarations<'n> {
    names: &'n mut Names,
}

impl<'ast> Visit<'ast> for Declarations<'_> {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        if !is_cfg_test(item_attrs(item)) {
            visit::visit_item(self, item);
        }
    }

    fn visit_item_type(&mut self, item: &'ast syn::ItemType) {
        if self.names.is_string(&item.ty) {
            self.names.strings.insert(item.ident.to_string());
        }
    }

    fn visit_use_rename(&mut self, rename: &'ast syn::UseRename) {
        let from = rename.ident.to_string();
        if from == "String" || self.names.strings.contains(&from) {
            self.names.strings.insert(rename.rename.to_string());
        }
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        if let Some((_, path, _)) = &item.trait_
            && path
                .segments
                .last()
                .is_some_and(|segment| segment.ident == "Error")
            && let syn::Type::Path(target) = &*item.self_ty
            && let Some(segment) = target.path.segments.last()
        {
            self.names.errors.insert(segment.ident.to_string());
        }
        visit::visit_item_impl(self, item);
    }
}

fn derives_error(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("derive")
            && attr
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Path, syn::Token![,]>::parse_terminated,
                )
                .is_ok_and(|derived| {
                    derived.iter().any(|path| {
                        path.segments
                            .last()
                            .is_some_and(|segment| segment.ident == "Error")
                    })
                })
    })
}

/// Which rule a finding breaks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rule {
    /// A type: a `Result`'s error, or an associated error type.
    Type,
    /// An error type's variant, or an error struct, that holds only a message.
    Variant,
}

/// One stringly typed error.
struct Finding {
    line: usize,
    rule: Rule,
    what: String,
}

/// What one source file holds: each stringly typed error, and the file modules it declares.
struct Scan<'n> {
    names: &'n Names,
    found: Vec<Finding>,
    modules: Vec<String>,
    /// The inline modules the visitor is inside, which prefix a nested `mod name;`.
    inline: Vec<String>,
}

/// The associated types that name an error: `TryFrom`'s `Error` and `FromStr`'s `Err`.
const ERROR_TYPES: &[&str] = &["Err", "Error"];

impl Scan<'_> {
    fn report(&mut self, rule: Rule, span: proc_macro2::Span, what: impl Into<String>) {
        self.found.push(Finding {
            line: span.start().line,
            rule,
            what: what.into(),
        });
    }

    /// Whether the fields of one variant (or error struct) are a message and nothing else.
    fn error_fields(&mut self, owner: &str, span: proc_macro2::Span, fields: &syn::Fields) {
        let mut fields = fields.iter();
        let (Some(only), None) = (fields.next(), fields.next()) else {
            return;
        };
        if !self.names.is_string(&only.ty) {
            return;
        }
        match &only.ident {
            None => self.report(
                Rule::Variant,
                span,
                format!("{owner} is one unnamed string"),
            ),
            Some(ident) if MESSAGE_FIELDS.contains(&ident.to_string().as_str()) => self.report(
                Rule::Variant,
                ident.span(),
                format!("{owner} holds only the message string `{ident}`"),
            ),
            Some(_) => {}
        }
    }

    /// Every `Result<_, string>` and string `type Error` or `type Err` written in a macro's tokens.
    fn tokens(&mut self, stream: &TokenStream) {
        let trees: Vec<TokenTree> = stream.clone().into_iter().collect();
        for (at, tree) in trees.iter().enumerate() {
            match tree {
                TokenTree::Group(group) => self.tokens(&group.stream()),
                TokenTree::Ident(ident) if ident == "Result" => {
                    let arguments = generic_arguments(&trees[at + 1..]);
                    if let [_, error] = &arguments[..]
                        && syn::parse2::<syn::Type>(error.clone())
                            .is_ok_and(|ty| self.names.is_string(&ty))
                    {
                        let what = "a macro writes a Result with a string error";
                        self.report(Rule::Type, ident.span(), what);
                    }
                }
                TokenTree::Ident(ident) if ident == "type" => {
                    if let [TokenTree::Ident(name), TokenTree::Punct(equals), rest @ ..] =
                        &trees[at + 1..]
                        && ERROR_TYPES.iter().any(|error| name == error)
                        && equals.as_char() == '='
                    {
                        let ty: TokenStream = rest
                            .iter()
                            .take_while(
                                |tree| !matches!(tree, TokenTree::Punct(p) if p.as_char() == ';'),
                            )
                            .cloned()
                            .collect();
                        if syn::parse2::<syn::Type>(ty).is_ok_and(|ty| self.names.is_string(&ty)) {
                            let what = format!("a macro writes a string `type {name}`");
                            self.report(Rule::Type, ident.span(), what);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// The comma-separated generic arguments that `after` opens with, `<..>` or `::<..>`; none when it opens
/// with neither. A `>` that ends a `->` closes nothing.
fn generic_arguments(after: &[TokenTree]) -> Vec<TokenStream> {
    let punct = |tree: &TokenTree| match tree {
        TokenTree::Punct(punct) => Some((punct.as_char(), punct.spacing())),
        _ => None,
    };
    let after = match after {
        [first, second, rest @ ..]
            if punct(first).is_some_and(|(c, _)| c == ':')
                && punct(second).is_some_and(|(c, _)| c == ':') =>
        {
            rest
        }
        _ => after,
    };
    let Some((open, rest)) = after.split_first() else {
        return Vec::new();
    };
    if punct(open).is_none_or(|(c, _)| c != '<') {
        return Vec::new();
    }
    let (mut arguments, mut current, mut depth) = (Vec::new(), Vec::new(), 1_usize);
    let mut arrow = false;
    for tree in rest {
        let found = punct(tree);
        match found {
            Some(('<', _)) => depth += 1,
            Some(('>', _)) if !arrow => depth -= 1,
            _ => {}
        }
        if depth == 0 || (depth == 1 && found.is_some_and(|(c, _)| c == ',')) {
            if !current.is_empty() {
                arguments.push(current.drain(..).collect());
            }
            if depth == 0 {
                return arguments;
            }
        } else {
            current.push(tree.clone());
        }
        arrow = found == Some(('-', proc_macro2::Spacing::Joint));
    }
    Vec::new()
}

impl<'ast> Visit<'ast> for Scan<'_> {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        if !is_cfg_test(item_attrs(item)) {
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

    fn visit_item_enum(&mut self, item: &'ast syn::ItemEnum) {
        let name = item.ident.to_string();
        if derives_error(&item.attrs) || self.names.errors.contains(&name) {
            for variant in &item.variants {
                let owner = format!("{name}::{}", variant.ident);
                self.error_fields(&owner, variant.ident.span(), &variant.fields);
            }
        }
        visit::visit_item_enum(self, item);
    }

    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        let name = item.ident.to_string();
        if derives_error(&item.attrs) || self.names.errors.contains(&name) {
            self.error_fields(&name, item.ident.span(), &item.fields);
        }
        visit::visit_item_struct(self, item);
    }

    fn visit_impl_item_type(&mut self, item: &'ast syn::ImplItemType) {
        if ERROR_TYPES.iter().any(|error| item.ident == error) && self.names.is_string(&item.ty) {
            let what = format!("`type {}` is a string", item.ident);
            self.report(Rule::Type, item.ident.span(), what);
        }
        visit::visit_impl_item_type(self, item);
    }

    fn visit_type_param(&mut self, param: &'ast syn::TypeParam) {
        if param.ident == "E"
            && param
                .default
                .as_ref()
                .is_some_and(|ty| self.names.is_string(ty))
        {
            let what = "the error parameter defaults to a string";
            self.report(Rule::Type, param.ident.span(), what);
        }
        visit::visit_type_param(self, param);
    }

    fn visit_macro(&mut self, invocation: &'ast syn::Macro) {
        self.tokens(&invocation.tokens);
        visit::visit_macro(self, invocation);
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
                && self.names.is_string(error)
            {
                let what = "a Result with a string error";
                self.report(Rule::Type, segment.ident.span(), what);
            }
        }
        visit::visit_path_segment(self, segment);
    }
}

fn parse(source: &str, name: &Path) -> syn::File {
    syn::parse_file(source)
        .unwrap_or_else(|error| panic!("{} does not parse: {error}", name.display()))
}

fn scan<'n>(file: &syn::File, names: &'n Names) -> Scan<'n> {
    let mut scan = Scan {
        names,
        found: Vec::new(),
        modules: Vec::new(),
        inline: Vec::new(),
    };
    scan.visit_file(file);
    scan
}

/// Parse `file` and every module file it declares outside `#[cfg(test)]`. `children` is the directory its
/// `mod name;` lines resolve in.
fn parse_tree(file: &Path, children: &Path, files: &mut Vec<(PathBuf, syn::File)>) {
    let source =
        fs::read_to_string(file).unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
    let parsed = parse(&source, file);
    let modules = scan(&parsed, &Names::default()).modules;
    files.push((file.to_path_buf(), parsed));
    for module in modules {
        let flat = children.join(format!("{module}.rs"));
        let nested = children.join(&module).join("mod.rs");
        let path = if flat.is_file() { flat } else { nested };
        parse_tree(&path, &children.join(&module), files);
    }
}

/// The library root and every binary root of a crate, parsed with their module trees.
fn parse_crate(src: &Path, files: &mut Vec<(PathBuf, syn::File)>) {
    let before = files.len();
    for root in ["lib.rs", "main.rs"] {
        let root = src.join(root);
        if root.is_file() {
            parse_tree(&root, src, files);
        }
    }
    if let Ok(binaries) = fs::read_dir(src.join("bin")) {
        for entry in binaries {
            let path = entry.expect("a readable src/bin entry").path();
            if path.is_dir() {
                parse_tree(&path.join("main.rs"), &path, files);
            } else {
                parse_tree(&path, &path.with_extension(""), files);
            }
        }
    }
    assert!(files.len() > before, "{} has no crate root", src.display());
}

#[test]
fn the_checked_crates_have_no_string_errors() {
    let root = workspace_root();
    assert!(
        VARIANTS_UNCHECKED
            .iter()
            .all(|name| CHECKED_CRATES.contains(name)),
        "a crate exempt from the variant rule is not checked at all"
    );
    // Every crate's files, and where each crate's begin and end.
    let mut files = Vec::new();
    let mut crates = Vec::new();
    for name in CHECKED_CRATES {
        let first = files.len();
        parse_crate(&root.join("crates").join(name).join("src"), &mut files);
        crates.push((*name, first..files.len()));
    }
    assert!(
        files.len() >= 100,
        "the walk reached only {} files",
        files.len()
    );
    let names = Names::of(&files);
    let mut found = Vec::new();
    for (name, range) in crates {
        let variants = !VARIANTS_UNCHECKED.contains(&name);
        for (path, file) in &files[range] {
            found.extend(
                scan(file, &names)
                    .found
                    .into_iter()
                    .filter(|finding| variants || finding.rule != Rule::Variant)
                    .map(|finding| {
                        format!("{}:{}: {}", path.display(), finding.line, finding.what)
                    }),
            );
        }
    }
    assert!(
        found.is_empty(),
        "a failure typed as a string (give it an enum variant):\n{}",
        found.join("\n")
    );
}

/// The lines the scan reports in `source`, which declares its own aliases and error types.
fn lines_found(source: &str) -> (Vec<usize>, Vec<String>) {
    let files = [(
        PathBuf::from("fixture.rs"),
        parse(source, Path::new("fixture.rs")),
    )];
    let names = Names::of(&files);
    let scan = scan(&files[0].1, &names);
    let mut lines: Vec<usize> = scan.found.iter().map(|finding| finding.line).collect();
    lines.sort_unstable();
    (lines, scan.modules)
}

/// The numbers of the lines marked `// RED`, which are the ones the scan must report.
fn marked_lines(source: &str) -> Vec<usize> {
    source
        .lines()
        .enumerate()
        .filter(|(_, line)| line.ends_with("// RED"))
        .map(|(at, _)| at + 1)
        .collect()
}

/// The scanner sees each spelling and skips only test code: a check that found nothing because it could
/// not see would pass the row above.
#[test]
fn the_scan_sees_every_spelling_and_skips_only_test_code() {
    let source = r#"
        fn one() -> Result<u8, String> { todo!() } // RED
        fn two(
            value: u8,
        ) -> std::result::Result<
            Vec<u8>,
            std::string::String,
        > { todo!() }
        fn three(check: impl Fn() -> Result<(), &'static str>) {} // RED
        struct Held;
        impl TryFrom<u8> for Held {
            type Error = String; // RED
        }
        impl std::str::FromStr for Held {
            type Err = String; // RED
        }
        fn typed() -> Result<String, Held> { todo!() }
        #[cfg(test)]
        mod tests {
            fn helper() -> Result<(), String> { todo!() }
            mod nested;
        }
        mod inline {
            fn four() -> Result<(), String> { todo!() } // RED
            mod filed;
        }
        #[cfg(test)]
        mod skipped;
        mod followed;
        type Fallible<T, E = String> = std::result::Result<T, E>; // RED
    "#;
    let (found, modules) = lines_found(source);
    // The split signature of `two` is reported at its `Result`, which no line marker can sit on.
    let mut expected = marked_lines(source);
    expected.push(5);
    expected.sort_unstable();
    assert_eq!(found, expected);
    assert_eq!(modules, ["inline/filed", "followed"]);
}

/// A string does not hide behind an alias, a renamed import or a wrapper.
#[test]
fn the_scan_sees_a_string_behind_an_alias_or_a_wrapper() {
    let source = r#"
        use std::string::String as Text;
        type Reason = Text;
        type Chain = Reason;
        fn alias() -> Result<u8, Reason> { todo!() } // RED
        fn alias_of_alias() -> Result<u8, Chain> { todo!() } // RED
        fn renamed() -> Result<u8, Text> { todo!() } // RED
        fn cow() -> Result<u8, std::borrow::Cow<'static, str>> { todo!() } // RED
        fn boxed() -> Result<u8, Box<str>> { todo!() } // RED
        fn shared() -> Result<u8, std::sync::Arc<String>> { todo!() } // RED
        fn many() -> Result<u8, Vec<String>> { todo!() } // RED
        fn dynamic() -> Result<u8, Box<dyn std::error::Error>> { todo!() }
        fn named() -> Result<Reason, std::io::Error> { todo!() }
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
}

/// A macro body is tokens, not syntax: the scan still reads the types written in it.
#[test]
fn the_scan_reads_macro_bodies() {
    let source = r#"
        macro_rules! parsers {
            ($name:ident) => {
                fn $name(text: &str) -> Result<Vec<(u8, u8)>, String> { todo!() } // RED
                impl TryFrom<u8> for Held {
                    type Error = std::borrow::Cow<'static, str>; // RED
                }
                impl std::str::FromStr for Held {
                    type Err = Box<str>; // RED
                }
            };
        }
        probe!(|check: fn() -> Result<(), &'static str>| check()); // RED
        probe!(Result::<Box<dyn Fn(u8) -> u8>, String>::Ok); // RED
        probe!(|check: fn() -> Result<(String, String), std::io::Error>| check());
        #[cfg(test)]
        probe!(Result<(), String>);
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
}

/// A variant of an error type that carries only a message is a string error, whichever way the type
/// implements `Error`; a named datum, a message beside another field the caller can match, and a string in a
/// type that is no error, are not.
#[test]
fn the_scan_sees_a_string_variant_of_an_error_type() {
    let source = r#"
        #[derive(Debug, thiserror::Error)]
        enum Derived {
            Bare(String), // RED
            Static(&'static str), // RED
            Message {
                reason: String, // RED
            },
            Reasoned { op: &'static str, reason: String },
            Named { tensor: String },
            Stderr { status: i32, stderr: String },
            Two(String, u8),
            Io(#[from] std::io::Error),
        }
        enum Manual {
            Text(Box<str>), // RED
        }
        impl std::error::Error for Manual {}
        #[derive(Error)]
        struct Wrapper(String); // RED
        enum Value {
            Text(String),
        }
        struct Note {
            message: String,
        }
        #[cfg(test)]
        #[derive(thiserror::Error)]
        enum Fake {
            Text(String),
        }
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
}
