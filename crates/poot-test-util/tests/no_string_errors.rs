//! POOT-1250, POOT-1667, POOT-1675: failures are typed values, so a caller can match a failure instead of
//! classifying it by its text. In the production code of the checked crates:
//!
//! - no type is a `Result` whose error is a string, a newtype over one, or a tuple holding one, and no
//!   `type Error` or `type Err` is a string;
//! - no error type, and no variant of one, holds only a message: one unnamed string, one string field named
//!   for a message ([`MESSAGE_FIELDS`]), or a tuple of nothing but strings. A lone string that is data (a
//!   tensor name, a tool's standard error) is a field named for what it holds.
//!
//! A string is `String` or `str`, also behind a reference, `Cow`, `Box`, `Arc`, `Rc`, `Option` or `Vec`, and
//! behind a type alias or a renamed import declared in any checked file. A `Result` whose error is a struct
//! with one string field (a newtype such as `struct Why(String)`) is a string error too, so a caller cannot
//! match it; a typed id newtype used as one field of an error's variant is data, and is not.
//!
//! A `Result` is also seen behind another name: a `use ..::Result as ..` rename or a `type R<T, E> =
//! Result<T, E>` alias declared in a checked file.
//!
//! An error's message must not repeat a cause it also gives as `source()`: a `#[source]` or `#[from]` field
//! (or one named `source`) interpolated into its `#[error("..")]` text prints the cause twice in a chain.
//!
//! Library code uses typed errors; a binary may use `anyhow`. A file reachable only from `src/main.rs` or
//! `src/bin/` (never from `src/lib.rs`) is binary code; every file reachable from `src/lib.rs` is library code,
//! where `anyhow` in a path or a macro is a string error. Two kinds of exception are recorded rather than
//! implied: [`VARIANT_EXEMPTIONS`] names each one-string variant still outside the rule, and [`ANYHOW_EXEMPT`]
//! names each library file still allowed to use `anyhow` with its exact site count and reason. Every recorded
//! entry is checked against a finding, so a stale or drifting entry fails.
//!
//! The check parses each crate's module tree from its roots and reads every type written in it, so a
//! signature split over lines and a `Fn() -> Result<_, String>` bound are seen. A macro body is read as
//! tokens, so a `Result` or a `type Error` written inside one is seen too. Items gated by `#[cfg(test)]`,
//! the modules they declare, and `test_support` modules (test-only fixtures reached from a dev-dependency)
//! are not production code and are skipped.
//!
//! An error type is one that derives `Error` or has an `impl .. Error for ..` in a checked file.
//!
//! A limit the syntax cannot close: a `Box<dyn Error>` variant field is the sanctioned way to carry a family's
//! own typed error (a vision tower's, a decoder's), but it also accepts a plain `String` through `into()`. The
//! check cannot tell which value an `into()` will build. Production code passes a typed error; the
//! add-a-model example must name its own error type rather than teach the string form.
//!
//! `CARGO_MANIFEST_DIR` is read at run time, never with `env!`: the compile cache reuses compile-time
//! values across worktrees.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{TokenStream, TokenTree};
use syn::visit::{self, Visit};

const CHECKED_CRATES: &[&str] = &[
    "poot-build-identity",
    "poot-codegen",
    "poot-eval",
    "poot-executor",
    "poot-executor-parity",
    "poot-graph-plan",
    "poot-kernel-ir",
    "poot-kernelgen",
    "poot-l0-runtime",
    "poot-llm",
    "poot-load",
    "poot-models",
    "poot-npu",
    "poot-npu-artifacts",
    "poot-orchestrator",
    "poot-ptx-device",
    "poot-ptx-runtime",
    "poot-rocm-device",
    "poot-rocm-runtime",
    "poot-runtime-common",
    "poot-serve",
    "poot-target",
    "poot-tensor",
    "poot-text",
    "poot-vulkan-device",
    "poot-vulkan-runtime",
    "poot-wgpu-runtime",
    "pootc",
];

/// A group of one-string error variants this round leaves outside the rule. Every listed owner must match a
/// finding, and every finding of a listed owner must be listed, so the record cannot go stale. `removing`
/// names the follow-up that closes the group.
struct VariantExemption {
    /// The crate whose variants are exempt.
    crate_name: &'static str,
    /// `Type` for one-string structs, `Type::Variant` for an enum variant.
    owners: &'static [&'static str],
    /// Why the variant stays outside the rule.
    reason: &'static str,
    /// The card or lane that removes the exemption.
    removing: &'static str,
}

/// The one-string variants still outside the rule. They are recorded one by one because a crate-wide
/// exemption hid 27 of them behind a reason that named a path (`src/ui`) that did not exist.
const VARIANT_EXEMPTIONS: &[VariantExemption] = &[
    VariantExemption {
        crate_name: "poot-orchestrator",
        owners: &[
            "PodError::Unreachable",
            "PodError::HostFault",
            "PodError::Parse",
            "PodError::Local",
        ],
        reason: "the variant is the failure the scheduler matches; its payload is the peer's own text, \
                 and the match sites are `scheduler/engine/{bench,exec}.rs`, `scheduler/exec_log.rs` and \
                 `scheduler/transfers.rs`, outside this lane",
        removing: "a scheduler typed-error follow-up",
    },
    VariantExemption {
        crate_name: "poot-orchestrator",
        owners: &["HostFault"],
        reason: "matched as `HostFault(marker)` in `scheduler/engine/bench.rs`, outside this lane",
        removing: "a scheduler typed-error follow-up",
    },
    VariantExemption {
        crate_name: "poot-orchestrator",
        owners: &["LocalFault", "SetupFault"],
        reason: "the classifier's contract is the text it classifies; its payload is the matched marker \
                 or description, and a typed taxonomy is a separate change",
        removing: "a classifier typed-error follow-up",
    },
    VariantExemption {
        crate_name: "poot-orchestrator",
        owners: &["SpendRefusal::BalanceUnreadable", "SpendRefusal::Breaker"],
        reason: "the payload is a formatted `anyhow` chain or the burn rule's composed reason; the variant \
                 is what `lib.rs`, the scheduler and the tests match",
        removing: "a burn-rule typed-refusal follow-up",
    },
    VariantExemption {
        crate_name: "poot-orchestrator",
        owners: &[
            "ImageResolveError::MissingToken",
            "PodNotFound",
            "DeadlineError::Spawn",
            "DeadlineError::Wait",
            "CliError::DataCenter",
            "CliError::Duration",
            "CliError::DurationRange",
            "CliError::MaxPrice",
            "WhoamiError::Unverified",
            "ResetRefusal::NoDatabase",
            "ResetRefusal::NotAStateDatabase",
            "ResetRefusal::OwnedPodsListed",
            "ResetRefusal::OpenCreates",
            "ResetRefusal::YoungPods",
            "ResetRefusal::LiveRuns",
            "ResetRefusal::UnansweredTooRecent",
        ],
        reason: "these carry a user value, a path, a list or an external answer; converting each is a \
                 mechanical follow-up, and the tests already match the variants",
        removing: "the orchestrator one-string variants follow-up",
    },
];

/// A library file allowed to use `anyhow`, recorded with its exact site count so the exemption cannot hide
/// another file or silently grow.
struct AnyhowExemption {
    crate_name: &'static str,
    /// Path relative to `crates/<crate_name>/src/`.
    file: &'static str,
    reason: &'static str,
    sites: usize,
    removing: &'static str,
}

const ANYHOW_EXEMPT: &[AnyhowExemption] = &[
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "lib.rs",
        reason: "CLI dispatch entry point (`run_from_args`, `run`, `halt`); lives in `lib.rs` only so \
                 doctests on `PodOwnerPrefix`/`CreateSpec` and unit tests can reach crate internals while \
                 `src/main.rs` is a one-line wrapper",
        sites: 10,
        removing: "permanent binary entry boundary (unless CLI dispatch moves under src/main.rs)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "scheduler/client.rs",
        reason: "CLI subcommand handlers (`scheduler`, `exec`, `hold`, `release`) formatting terminal \
                 refusals and command status for the binary",
        sites: 16,
        removing: "permanent binary CLI handler (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "scheduler/engine.rs",
        reason: "pool scheduler tick loop (`PodShellFactory`, leader-loss bail, ssh endpoint checks); \
                 left for the scheduler typed-error follow-up alongside VARIANT_EXEMPTIONS",
        sites: 10,
        removing: "a scheduler typed-error follow-up",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "scheduler/engine/bench.rs",
        reason: "bench job lease engine (`mirror` reply checks and job payload invariants); left for \
                 the scheduler typed-error follow-up alongside VARIANT_EXEMPTIONS",
        sites: 10,
        removing: "a scheduler typed-error follow-up",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "scheduler/engine/exec.rs",
        reason: "exec job lease engine propagating `PodShellFactory::shell_for` (`anyhow::Result`); \
                 left for the scheduler typed-error follow-up alongside VARIANT_EXEMPTIONS",
        sites: 1,
        removing: "a scheduler typed-error follow-up",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "sim/harness.rs",
        reason: "`dev sim` CLI handler and deterministic scenario assertion runner (`bail!` on \
                 scenario expectation mismatches)",
        sites: 33,
        removing: "permanent dev-CLI scenario assertion harness",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/mod.rs",
        reason: "shared subprocess helper (`sh`) and re-exports for CLI workflow subcommand handlers",
        sites: 2,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/build.rs",
        reason: "`run` CLI workflow helper driving git checkout, `cargo build`, and `patchelf`",
        sites: 6,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/commands.rs",
        reason: "CLI subcommand handlers (`image`, `logs`, `status`) and `RUNPOD_API_KEY` env lookup",
        sites: 8,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/pods.rs",
        reason: "`PodApi` workflow trait and CLI `--env` / `repo_root` subprocess helpers",
        sites: 6,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/reconcile.rs",
        reason: "CLI subcommand handlers (`reconcile`, `reap`, `halt --now`)",
        sites: 5,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/run.rs",
        reason: "`run` CLI subcommand handler orchestrating preflight, build, submission, and log follow",
        sites: 14,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/state_reset.rs",
        reason: "`state reset` CLI subcommand handler (`systemctl --user` service control and binary \
                 install; its 7 `ResetRefusal` variants are tracked separately in VARIANT_EXEMPTIONS)",
        sites: 5,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
    AnyhowExemption {
        crate_name: "poot-orchestrator",
        file: "workflow/watchdog.rs",
        reason: "`watchdog` CLI subcommand handler (`cmd_watchdog`)",
        sites: 3,
        removing: "permanent binary CLI workflow layer (or split into binary target)",
    },
];

/// Field names that say the string is a message about the failure, not a datum of it.
const MESSAGE_FIELDS: &[&str] = &[
    "cause",
    "context",
    "description",
    "detail",
    "details",
    "error",
    "info",
    "message",
    "msg",
    "reason",
    "text",
    "what",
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

/// What the whole file set declares, which the check of one file needs: the names that stand for a string or
/// a `Result`, the one-field structs that are a string, and the types that implement `Error`.
#[derive(Default)]
struct Names {
    strings: HashSet<String>,
    results: HashSet<String>,
    newtypes: HashSet<String>,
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
                        name == "String"
                            || name == "str"
                            || self.strings.contains(&name)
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

    /// Whether `ty` is a `Result` or a name an alias or a rename gave it.
    fn is_result(&self, ty: &syn::Type) -> bool {
        match ty {
            syn::Type::Path(path) => path.path.segments.last().is_some_and(|segment| {
                let name = segment.ident.to_string();
                (name == "Result" || self.results.contains(&name))
                    && matches!(segment.arguments, syn::PathArguments::AngleBracketed(_))
            }),
            syn::Type::Paren(paren) => self.is_result(&paren.elem),
            syn::Type::Group(group) => self.is_result(&group.elem),
            _ => false,
        }
    }

    /// Whether `ty` names a one-field struct whose field is a string: an error a caller can only search.
    fn is_string_newtype(&self, ty: &syn::Type) -> bool {
        match ty {
            syn::Type::Path(path) => path.path.segments.last().is_some_and(|segment| {
                matches!(segment.arguments, syn::PathArguments::None)
                    && self.newtypes.contains(&segment.ident.to_string())
            }),
            syn::Type::Paren(paren) => self.is_string_newtype(&paren.elem),
            syn::Type::Group(group) => self.is_string_newtype(&group.elem),
            _ => false,
        }
    }

    /// Read the aliases and error implementations of every file, until an alias of an alias adds nothing.
    fn of(files: &[ParsedFile]) -> Self {
        let mut names = Self::default();
        loop {
            let before = names.strings.len() + names.results.len() + names.newtypes.len();
            for parsed in files {
                Declarations { names: &mut names }.visit_file(&parsed.file);
            }
            if names.strings.len() + names.results.len() + names.newtypes.len() == before {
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
        if self.names.is_result(&item.ty) {
            self.names.results.insert(item.ident.to_string());
        }
    }

    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        if let syn::Fields::Unnamed(fields) = &item.fields
            && let Some(only) = fields.unnamed.first()
            && fields.unnamed.len() == 1
            && self.names.is_string(&only.ty)
        {
            self.names.newtypes.insert(item.ident.to_string());
        }
    }

    fn visit_use_rename(&mut self, rename: &'ast syn::UseRename) {
        let from = rename.ident.to_string();
        if from == "String" || self.names.strings.contains(&from) {
            self.names.strings.insert(rename.rename.to_string());
        }
        if from == "Result" || self.names.results.contains(&from) {
            self.names.results.insert(rename.rename.to_string());
        }
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        if let Some((path, _)) = &item.trait_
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

/// Whether a field is the error's cause, which `source()` returns and a chain prints.
fn is_source_field(field: &syn::Field) -> bool {
    field
        .attrs
        .iter()
        .any(|attr| attr.path().is_ident("source") || attr.path().is_ident("from"))
        || field.ident.as_ref().is_some_and(|ident| ident == "source")
}

/// Which rule a finding breaks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rule {
    /// A type: a `Result`'s error, or an associated error type.
    Type,
    /// An error type's variant, or an error struct, that holds only a message.
    Variant,
    /// An error whose message repeats the cause it also gives as `source()`.
    Cause,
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
    /// Whether this file may use `anyhow`: binary code may, library code may not.
    may_use_anyhow: bool,
}

/// The associated types that name an error: `TryFrom`'s `Error` and `FromStr`'s `Err`.
const ERROR_TYPES: &[&str] = &["Err", "Error"];

/// The `anyhow` macros that build an error.
const ANYHOW_MACROS: &[&str] = &["anyhow", "bail", "ensure"];

impl Scan<'_> {
    fn report(&mut self, rule: Rule, span: proc_macro2::Span, what: impl Into<String>) {
        self.found.push(Finding {
            line: span.start().line,
            rule,
            what: what.into(),
        });
    }

    /// Report a `Result`'s error type when it is a string, a newtype over one, or a tuple holding one.
    fn result_error(&mut self, span: proc_macro2::Span, error: &syn::Type) {
        if self.names.is_string(error) {
            self.report(Rule::Type, span, "a Result with a string error");
        } else if self.names.is_string_newtype(error) {
            self.report(
                Rule::Type,
                span,
                "a Result whose error is a newtype over a string",
            );
        } else if let syn::Type::Tuple(tuple) = error
            && tuple
                .elems
                .iter()
                .any(|element| self.names.is_string(element))
        {
            self.report(
                Rule::Type,
                span,
                "a Result whose error is a tuple holding a string",
            );
        }
    }

    /// Whether the fields of one variant (or error struct) are a message and nothing else.
    fn error_fields(&mut self, owner: &str, span: proc_macro2::Span, fields: &syn::Fields) {
        let kept: Vec<&syn::Field> = fields
            .iter()
            .filter(|field| !is_source_field(field))
            .collect();
        if kept.is_empty() || kept.iter().any(|field| !self.names.is_string(&field.ty)) {
            return;
        }
        if kept.len() > 1 {
            if kept.iter().all(|field| field.ident.is_none()) {
                self.report(
                    Rule::Variant,
                    span,
                    format!("{owner} holds only {} message strings", kept.len()),
                );
            }
            return;
        }
        let only = kept[0];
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

    /// Report an `#[error("..")]` text that interpolates a field the same variant gives as its source.
    fn repeated_cause(
        &mut self,
        owner: &str,
        span: proc_macro2::Span,
        attrs: &[syn::Attribute],
        fields: &syn::Fields,
    ) {
        let Some(format) = error_format(attrs) else {
            return;
        };
        for name in interpolations(&format) {
            if let Some(field) = field_named(fields, &name)
                && is_source_field(field)
            {
                let span = field.ident.as_ref().map_or(span, |ident| ident.span());
                self.report(
                    Rule::Cause,
                    span,
                    format!("{owner} repeats the cause `{name}` its source() already gives"),
                );
            }
        }
    }

    /// Every `Result<_, string>` and string `type Error` or `type Err` written in a macro's tokens.
    fn tokens(&mut self, stream: &TokenStream) {
        let trees: Vec<TokenTree> = stream.clone().into_iter().collect();
        for (at, tree) in trees.iter().enumerate() {
            match tree {
                TokenTree::Group(group) => self.tokens(&group.stream()),
                TokenTree::Ident(ident)
                    if ident == "Result" || self.names.results.contains(&ident.to_string()) =>
                {
                    let arguments = generic_arguments(&trees[at + 1..]);
                    if let [_, error] = &arguments[..]
                        && let Ok(ty) = syn::parse2::<syn::Type>(error.clone())
                    {
                        self.result_error(ident.span(), &ty);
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
                        if let Ok(ty) = syn::parse2::<syn::Type>(ty) {
                            if self.names.is_string(&ty) {
                                let what = format!("a macro writes a string `type {name}`");
                                self.report(Rule::Type, ident.span(), what);
                            } else if self.names.is_string_newtype(&ty) {
                                let what =
                                    format!("a macro writes a newtype `type {name}` over a string");
                                self.report(Rule::Type, ident.span(), what);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// The literal of a variant's `#[error("..")]`, when it has one (not `#[error(transparent)]`).
fn error_format(attrs: &[syn::Attribute]) -> Option<String> {
    let attr = attrs.iter().find(|attr| attr.path().is_ident("error"))?;
    let syn::Meta::List(list) = &attr.meta else {
        return None;
    };
    list.tokens.clone().into_iter().find_map(|tree| match tree {
        TokenTree::Literal(literal) => {
            syn::parse2::<syn::LitStr>(TokenStream::from(TokenTree::Literal(literal)))
                .ok()
                .map(|literal| literal.value())
        }
        _ => None,
    })
}

/// The field names and indexes a format string interpolates, leaving out the escapes and the empty `{}` an
/// explicit `#[error("..", expr)]` argument fills.
fn interpolations(format: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.as_str().starts_with('{') => {
                chars.next();
            }
            '{' => {
                let mut piece = String::new();
                for c in chars.by_ref() {
                    if c == '}' {
                        break;
                    }
                    piece.push(c);
                }
                let name = piece
                    .split(':')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_start_matches('.');
                if !name.is_empty() {
                    names.push(name.to_string());
                }
            }
            _ => {}
        }
    }
    names
}

/// The field a format string's name or index names.
fn field_named<'f>(fields: &'f syn::Fields, name: &str) -> Option<&'f syn::Field> {
    if let Ok(index) = name.parse::<usize>() {
        return fields.iter().nth(index);
    }
    fields
        .iter()
        .find(|field| field.ident.as_ref().is_some_and(|ident| ident == name))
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

    fn visit_use_tree(&mut self, tree: &'ast syn::UseTree) {
        let name = match tree {
            syn::UseTree::Path(path) => Some(&path.ident),
            syn::UseTree::Name(name) => Some(&name.ident),
            syn::UseTree::Rename(rename) => Some(&rename.ident),
            syn::UseTree::Group(_) | syn::UseTree::Glob(_) => None,
        };
        if !self.may_use_anyhow
            && let Some(ident) = name
            && ident == "anyhow"
        {
            let what = "library code imports `anyhow`";
            self.report(Rule::Type, ident.span(), what);
        }
        visit::visit_use_tree(self, tree);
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
                self.repeated_cause(
                    &owner,
                    variant.ident.span(),
                    &variant.attrs,
                    &variant.fields,
                );
            }
        }
        visit::visit_item_enum(self, item);
    }

    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        let name = item.ident.to_string();
        if derives_error(&item.attrs) || self.names.errors.contains(&name) {
            self.error_fields(&name, item.ident.span(), &item.fields);
            self.repeated_cause(&name, item.ident.span(), &item.attrs, &item.fields);
        }
        visit::visit_item_struct(self, item);
    }

    fn visit_impl_item_type(&mut self, item: &'ast syn::ImplItemType) {
        if ERROR_TYPES.iter().any(|error| item.ident == error) {
            if self.names.is_string(&item.ty) {
                let what = format!("`type {}` is a string", item.ident);
                self.report(Rule::Type, item.ident.span(), what);
            } else if self.names.is_string_newtype(&item.ty) {
                let what = format!("`type {}` is a newtype over a string", item.ident);
                self.report(Rule::Type, item.ident.span(), what);
            }
        }
        visit::visit_impl_item_type(self, item);
    }

    fn visit_type_param(&mut self, param: &'ast syn::TypeParam) {
        if param.ident == "E"
            && let Some((_, default)) = &param.default
        {
            if self.names.is_string(default) {
                let what = "the error parameter defaults to a string";
                self.report(Rule::Type, param.ident.span(), what);
            } else if self.names.is_string_newtype(default) {
                let what = "the error parameter defaults to a newtype over a string";
                self.report(Rule::Type, param.ident.span(), what);
            }
        }
        visit::visit_type_param(self, param);
    }

    fn visit_macro(&mut self, invocation: &'ast syn::Macro) {
        if !self.may_use_anyhow
            && let Some(segment) = invocation.path.segments.first()
            && ANYHOW_MACROS.iter().any(|name| segment.ident == name)
            && invocation.path.segments.iter().all(|segment| {
                segment.ident == "anyhow" || ANYHOW_MACROS.iter().any(|name| segment.ident == name)
            })
        {
            let what = "library code builds an `anyhow` error";
            self.report(Rule::Type, segment.ident.span(), what);
        }
        self.tokens(&invocation.tokens);
        visit::visit_macro(self, invocation);
    }

    fn visit_path_segment(&mut self, segment: &'ast syn::PathSegment) {
        if !self.may_use_anyhow && segment.ident == "anyhow" {
            let what = "library code names `anyhow`";
            self.report(Rule::Type, segment.ident.span(), what);
        }
        if (segment.ident == "Result" || self.names.results.contains(&segment.ident.to_string()))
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
            if let [_, error] = types[..] {
                self.result_error(segment.ident.span(), error);
            }
        }
        visit::visit_path_segment(self, segment);
    }
}

fn parse(source: &str, name: &Path) -> syn::File {
    syn::parse_file(source)
        .unwrap_or_else(|error| panic!("{} does not parse: {error}", name.display()))
}

fn scan<'n>(file: &syn::File, names: &'n Names, may_use_anyhow: bool) -> Scan<'n> {
    let mut scan = Scan {
        names,
        found: Vec::new(),
        modules: Vec::new(),
        inline: Vec::new(),
        may_use_anyhow,
    };
    scan.visit_file(file);
    scan
}

/// One parsed source file and whether it belongs solely to a binary target (`src/main.rs` or `src/bin/**`).
struct ParsedFile {
    path: PathBuf,
    file: syn::File,
    is_binary: bool,
}

/// Parse `file` and every module file it declares outside `#[cfg(test)]`. `children` is the directory its
/// `mod name;` lines resolve in.
fn parse_tree(
    file: &Path,
    children: &Path,
    is_binary: bool,
    seen: &mut HashSet<PathBuf>,
    files: &mut Vec<ParsedFile>,
) {
    let canonical = file.to_path_buf();
    if !seen.insert(canonical.clone()) {
        return;
    }
    let source =
        fs::read_to_string(file).unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
    let parsed = parse(&source, file);
    let modules = scan(&parsed, &Names::default(), true).modules;
    files.push(ParsedFile {
        path: canonical,
        file: parsed,
        is_binary,
    });
    for module in modules {
        let flat = children.join(format!("{module}.rs"));
        let nested = children.join(&module).join("mod.rs");
        let path = if flat.is_file() { flat } else { nested };
        parse_tree(&path, &children.join(&module), is_binary, seen, files);
    }
}

/// The library root and every binary root of a crate, parsed with their module trees. Files reached from
/// `src/lib.rs` are marked library code (`is_binary = false`) first so a file also declared by `src/main.rs`
/// stays checked as library code; files reached only from `src/main.rs` or `src/bin/` are binary code.
fn parse_crate(src: &Path, files: &mut Vec<ParsedFile>) {
    let before = files.len();
    let mut seen = HashSet::new();
    let lib = src.join("lib.rs");
    if lib.is_file() {
        parse_tree(&lib, src, false, &mut seen, files);
    }
    let main = src.join("main.rs");
    if main.is_file() {
        parse_tree(&main, src, true, &mut seen, files);
    }
    if let Ok(binaries) = fs::read_dir(src.join("bin")) {
        let mut entries: Vec<PathBuf> = binaries
            .map(|entry| entry.expect("a readable src/bin entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                parse_tree(&path.join("main.rs"), &path, true, &mut seen, files);
            } else {
                parse_tree(&path, &path.with_extension(""), true, &mut seen, files);
            }
        }
    }
    assert!(files.len() > before, "{} has no crate root", src.display());
}

/// Whether `parsed` (a file under `src` of `crate_name`) may use `anyhow`: binary-only files (reached only
/// from `src/main.rs` or `src/bin/`, never from `src/lib.rs`) may, and library files explicitly listed in
/// [`ANYHOW_EXEMPT`] may.
fn may_use_anyhow(src: &Path, crate_name: &str, parsed: &ParsedFile) -> bool {
    if parsed.is_binary {
        return true;
    }
    let relative = parsed
        .path
        .strip_prefix(src)
        .expect("a file under the crate's src");
    ANYHOW_EXEMPT
        .iter()
        .any(|exempt| exempt.crate_name == crate_name && relative == Path::new(exempt.file))
}

/// Whether a file is a test-only fixture module: `test_support.rs` or anything under `test_support/`.
fn is_test_support(path: &Path) -> bool {
    path.file_stem().is_some_and(|stem| stem == "test_support")
        || path
            .components()
            .any(|component| component.as_os_str() == "test_support")
}

/// The recorded exemption an owner matches, by crate and the text a finding starts with.
fn exemption_of(crate_name: &str, what: &str) -> Option<(&'static str, &'static str)> {
    for exempt in VARIANT_EXEMPTIONS {
        if exempt.crate_name != crate_name {
            continue;
        }
        for owner in exempt.owners {
            if what.starts_with(&format!("{owner} ")) {
                return Some((exempt.crate_name, owner));
            }
        }
    }
    None
}

#[test]
fn the_checked_crates_have_no_string_errors() {
    let root = workspace_root();
    assert!(
        VARIANT_EXEMPTIONS
            .iter()
            .all(|exempt| CHECKED_CRATES.contains(&exempt.crate_name)),
        "a crate with a recorded variant exemption is not checked at all"
    );
    assert!(
        ANYHOW_EXEMPT
            .iter()
            .all(|exempt| CHECKED_CRATES.contains(&exempt.crate_name)),
        "a crate exempt from the anyhow rule is not checked at all"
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
    let mut exempted = HashSet::new();
    for (name, range) in crates {
        let src = root.join("crates").join(name).join("src");
        for parsed in &files[range] {
            if is_test_support(&parsed.path) {
                continue;
            }
            let binary = may_use_anyhow(&src, name, parsed);
            for finding in scan(&parsed.file, &names, binary).found {
                if finding.rule == Rule::Variant
                    && let Some(key) = exemption_of(name, &finding.what)
                {
                    exempted.insert(key);
                    continue;
                }
                found.push(format!(
                    "{}:{}: {}",
                    parsed.path.display(),
                    finding.line,
                    finding.what
                ));
            }
        }
    }
    // A recorded exemption that matches nothing is a stale record, and a stale record is worse than a large one.
    let mut stale = Vec::new();
    for exempt in VARIANT_EXEMPTIONS {
        for owner in exempt.owners {
            if !exempted.contains(&(exempt.crate_name, *owner)) {
                stale.push(format!(
                    "{}::{owner} ({}; removing: {})",
                    exempt.crate_name, exempt.reason, exempt.removing
                ));
            }
        }
    }
    assert!(
        stale.is_empty(),
        "a recorded variant exemption matches no finding (stale): {stale:?}"
    );
    assert!(
        found.is_empty(),
        "a failure typed as a string (give it an enum variant):\n{}",
        found.join("\n")
    );
}

/// Each recorded per-file `anyhow` exemption must name a real library file (not binary or test-support code)
/// and state the exact count the rule reports in that file, so it cannot go stale or silently grow.
#[test]
fn the_anyhow_exemption_records_the_hidden_site_count() {
    let root = workspace_root();
    let mut seen = HashSet::new();
    for exempt in ANYHOW_EXEMPT {
        assert!(
            seen.insert((exempt.crate_name, exempt.file)),
            "duplicate ANYHOW_EXEMPT entry for {}::{}",
            exempt.crate_name,
            exempt.file
        );
        assert!(
            exempt.sites > 0,
            "ANYHOW_EXEMPT entry for {}::{} records 0 sites; remove it",
            exempt.crate_name,
            exempt.file
        );
        let src = root.join("crates").join(exempt.crate_name).join("src");
        let mut files = Vec::new();
        parse_crate(&src, &mut files);
        let names = Names::of(&files);
        let target = src.join(exempt.file);
        let parsed = files
            .iter()
            .find(|parsed| parsed.path == target)
            .unwrap_or_else(|| {
                panic!(
                    "ANYHOW_EXEMPT entry {}::{} does not match any parsed file ({})",
                    exempt.crate_name,
                    exempt.file,
                    target.display()
                )
            });
        assert!(
            !parsed.is_binary && !is_test_support(&parsed.path),
            "ANYHOW_EXEMPT entry {}::{} is already binary or test-support code; remove it",
            exempt.crate_name,
            exempt.file
        );
        let sites = scan(&parsed.file, &names, false)
            .found
            .into_iter()
            .filter(|finding| finding.what.contains("anyhow"))
            .count();
        assert_eq!(
            sites, exempt.sites,
            "{}::{} records {} `anyhow` sites ({}) but the rule reports {sites}; removing: {}",
            exempt.crate_name, exempt.file, exempt.sites, exempt.reason, exempt.removing
        );
    }
}

/// The lines the scan reports in `source`, which declares its own aliases and error types.
fn lines_found(source: &str) -> (Vec<usize>, Vec<String>) {
    lines_found_with(source, false)
}

/// The lines the scan reports in binary or library `source`.
fn lines_found_with(source: &str, may_use_anyhow: bool) -> (Vec<usize>, Vec<String>) {
    let files = [ParsedFile {
        path: PathBuf::from("fixture.rs"),
        file: parse(source, Path::new("fixture.rs")),
        is_binary: may_use_anyhow,
    }];
    let names = Names::of(&files);
    let scan = scan(&files[0].file, &names, may_use_anyhow);
    let mut lines: Vec<usize> = scan.found.iter().map(|finding| finding.line).collect();
    lines.sort_unstable();
    lines.dedup();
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
        fn one_field() -> Result<u8, Why> { todo!() } // RED
        fn tuple_error() -> Result<u8, (String, u8)> { todo!() } // RED
        fn named_tuple() -> Result<u8, (std::io::Error, String)> { todo!() } // RED
        fn dynamic() -> Result<u8, Box<dyn std::error::Error>> { todo!() }
        fn named() -> Result<Reason, std::io::Error> { todo!() }
        struct Why(String);
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
}

/// A `Result` does not hide behind a rename or an alias of its own.
#[test]
fn the_scan_sees_a_result_behind_a_rename_or_an_alias() {
    let source = r#"
        use std::result::Result as PlantResult;
        type Outcome<T, F> = std::result::Result<T, F>;
        fn renamed() -> PlantResult<u8, String> { todo!() } // RED
        fn aliased() -> Outcome<u8, String> { todo!() } // RED
        fn narrowed() -> PlantResult<u8, std::io::Error> { todo!() }
        fn in_a_macro() { probe!(PlantResult<(), String>); } // RED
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
/// type that is no error, are not. A `#[source]` field is not one of the variant's own data.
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
            What {
                what: String, // RED
            },
            Text {
                text: String, // RED
            },
            Context {
                context: String, // RED
            },
            Info {
                info: String, // RED
            },
            Source {
                text: String, // RED
                #[source]
                source: std::io::Error,
            },
            TwoStrings(String, String), // RED
            Reasoned { op: &'static str, reason: String },
            Named { tensor: String },
            Stderr { status: i32, stderr: String },
            Two(String, u8),
            Io(#[from] std::io::Error),
            Forwarded(#[source] std::io::Error),
            Id(Id),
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
        struct Id(String);
        #[cfg(test)]
        #[derive(thiserror::Error)]
        enum Fake {
            Text(String),
        }
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
}

/// `anyhow` is for binaries: in library code, the path and the building macros are a string error.
#[test]
fn the_scan_sees_anyhow_in_library_code_only() {
    let source = r#"
        use anyhow::Result; // RED
        fn library() -> anyhow::Result<()> { anyhow::bail!("bad") } // RED
        fn built() -> u8 { anyhow::anyhow!("bad") } // RED
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
    assert_eq!(lines_found_with(source, true).0, Vec::<usize>::new());
}

/// Having `src/main.rs` or `src/bin/` exempts only binary-only files (reached only from
/// `src/main.rs` or `src/bin/`), never library modules reached from `src/lib.rs` (including a module
/// declared by both `lib.rs` and `main.rs`). Mutation: restore the crate-wide exemption in
/// `may_use_anyhow` (`src.join("main.rs").is_file() || relative.starts_with("bin")`) -> this test goes red.
#[test]
fn main_rs_does_not_exempt_library_modules_from_anyhow() {
    let root = std::env::temp_dir().join(format!(
        "poot-no-string-errors-anyhow-scope-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let src = root.join("crates/fixture-crate/src");
    fs::create_dir_all(src.join("bin")).unwrap();
    fs::write(
        src.join("lib.rs"),
        "mod lib_only;\nmod shared;\npub fn lib_api() -> anyhow::Result<()> { Ok(()) }\n",
    )
    .unwrap();
    fs::write(
        src.join("lib_only.rs"),
        "pub fn helper() -> anyhow::Result<()> { anyhow::bail!(\"bad\") }\n",
    )
    .unwrap();
    fs::write(
        src.join("shared.rs"),
        "pub fn both() -> anyhow::Result<()> { Ok(()) }\n",
    )
    .unwrap();
    fs::write(
        src.join("main.rs"),
        "mod bin_only;\nmod shared;\nfn main() -> anyhow::Result<()> { bin_only::cli() }\n",
    )
    .unwrap();
    fs::write(
        src.join("bin_only.rs"),
        "pub fn cli() -> anyhow::Result<()> { anyhow::bail!(\"cli\") }\n",
    )
    .unwrap();
    fs::write(
        src.join("bin/extra.rs"),
        "fn main() -> anyhow::Result<()> { anyhow::bail!(\"bin\") }\n",
    )
    .unwrap();

    let mut files = Vec::new();
    parse_crate(&src, &mut files);
    let names = Names::of(&files);
    let mut flagged: Vec<String> = Vec::new();
    for parsed in &files {
        let allowed = may_use_anyhow(&src, "fixture-crate", parsed);
        let findings = scan(&parsed.file, &names, allowed).found;
        if !findings.is_empty() {
            let rel = parsed
                .path
                .strip_prefix(&src)
                .unwrap()
                .display()
                .to_string();
            flagged.push(rel);
        }
    }
    let _ = fs::remove_dir_all(&root);
    flagged.sort();
    assert_eq!(flagged, ["lib.rs", "lib_only.rs", "shared.rs"]);
}

/// An error whose message repeats the cause it also gives as `source()` prints it twice in a chain.
#[test]
fn the_scan_sees_a_cause_the_message_repeats() {
    let source = r#"
        #[derive(Debug, thiserror::Error)]
        enum Errors {
            #[error("read failed: {source}")]
            Repeated {
                #[source]
                source: std::io::Error, // RED
            },
            #[error("compile failed: {0}")]
            Tuple(#[from] std::io::Error), // RED
            #[error("read failed")]
            Once {
                #[source]
                source: std::io::Error,
            },
            #[error(transparent)]
            Transparent(#[from] std::io::Error),
            #[error("value {value}")]
            Datum { value: u8 },
        }
    "#;
    assert_eq!(lines_found(source).0, marked_lines(source));
}
