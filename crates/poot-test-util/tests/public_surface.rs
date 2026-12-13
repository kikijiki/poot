//! Standing public-surface invariants (`R2-C3-002`, `R2-L03-009`, `R2-L01-017`, `R2-L04-015`):
//!
//! 1. **One public path per module**: no production crate root (`crates/*/src/lib.rs`) may both
//!    expose `pub mod m;` and re-export items from `m` (`pub use m::...;`) in a default build. A crate root is
//!    either a flat facade over private modules (`mod m; pub use m::...;`) or a module namespace (`pub mod m;`
//!    with no root re-exports from `m`).
//! 2. **One kernel-generation entry**: `poot-kernelgen` exposes `generate` and `serialized_schedule` over
//!    `KernelRequest`, never per-family free generator functions or `pub mod`s.
//! 3. **Sealed IR tables, planner internals and model architectures**: `GraphEdit` exposes no raw `*_mut`
//!    table slices outside `poot-graph-ir`, `poot-graph-plan` keeps `passes`, `device_validation`,
//!    `packed_block_float` and `state_commit` private, and `poot-models` keeps every family module under
//!    `architectures` and `names` crate-private.
//!
//! `repo_root` is read at run time, never with `env!`.

use std::collections::BTreeSet;
use std::fs;

use poot_test_util::repo_root;

/// Dev-only crates (listed only under `[dev-dependencies]` of workspace consumers).
const DEV_ONLY_CRATES: &[&str] = &[
    "poot-eval",
    "poot-executor-parity",
    "poot-model-rows",
    "poot-performance-bank",
    "poot-test-util",
];

/// Non-generator root functions intentionally exported by `poot-kernelgen`.
const ALLOWED_KERNELGEN_ROOT_FUNCTIONS: &[&str] = &[
    "activation_bits",
    "aie_contraction_schedule",
    "dense_value_bits",
    "fold_groups",
    "generate",
    "index_bound",
    "packed_gemv_body_cost",
    "packed_run_sharing",
    "packed_threads",
    "serialized_schedule",
];

/// Evaluate a `#[cfg(...)]` predicate in a default non-test build without `feature = "test-support"`.
/// Returns `Some(false)` when definitely compiled out (test-only / `test-support`-gated),
/// `Some(true)` when definitely enabled, or `None` when unknown (e.g., target OS/arch).
fn eval_default_prod(meta: &syn::Meta) -> Option<bool> {
    match meta {
        syn::Meta::Path(path) if path.is_ident("test") => Some(false),
        syn::Meta::NameValue(nv) if nv.path.is_ident("feature") => {
            let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) = &nv.value
            else {
                return None;
            };
            (s.value() == "test-support").then_some(false)
        }
        syn::Meta::List(list) => {
            let args = list
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
                )
                .ok()?;
            if list.path.is_ident("not") {
                if args.len() == 1 {
                    eval_default_prod(&args[0]).map(|b| !b)
                } else {
                    None
                }
            } else if list.path.is_ident("all") {
                let mut all_true = true;
                for arg in &args {
                    match eval_default_prod(arg) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => all_true = false,
                    }
                }
                all_true.then_some(true)
            } else if list.path.is_ident("any") {
                let mut all_false = !args.is_empty();
                for arg in &args {
                    match eval_default_prod(arg) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => all_false = false,
                    }
                }
                all_false.then_some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// True when any `#[cfg(...)]` attribute disables the item in a default production build.
fn is_test_gated(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<syn::Meta>()
                .is_ok_and(|meta| eval_default_prod(&meta) == Some(false))
    })
}

fn is_public(vis: &syn::Visibility) -> bool {
    matches!(vis, syn::Visibility::Public(_))
}

fn collect_use_root_modules(tree: &syn::UseTree, prefix: &[String], out: &mut BTreeSet<String>) {
    match tree {
        syn::UseTree::Path(path) => {
            let seg = path.ident.to_string();
            if prefix.is_empty() && (seg == "crate" || seg == "self") {
                collect_use_root_modules(&path.tree, prefix, out);
            } else {
                let mut next = prefix.to_vec();
                next.push(seg);
                collect_use_root_modules(&path.tree, &next, out);
            }
        }
        syn::UseTree::Group(group) => {
            for item in &group.items {
                collect_use_root_modules(item, prefix, out);
            }
        }
        syn::UseTree::Name(_) | syn::UseTree::Glob(_) => {
            if let Some(first) = prefix.first() {
                out.insert(first.clone());
            }
        }
        syn::UseTree::Rename(rename) => {
            if let Some(first) = prefix.first() {
                out.insert(first.clone());
            } else {
                out.insert(rename.ident.to_string());
            }
        }
    }
}

/// Modules exposed as both `pub mod m;` and `pub use m::...;` at crate root in a default build.
fn dual_path_modules(lib_source: &str) -> BTreeSet<String> {
    let file = syn::parse_file(lib_source).expect("parse crate root Rust source");
    let mut pub_mods = BTreeSet::new();
    let mut reexp_mods = BTreeSet::new();
    for item in &file.items {
        match item {
            syn::Item::Mod(m) if !is_test_gated(&m.attrs) && is_public(&m.vis) => {
                pub_mods.insert(m.ident.to_string());
            }
            syn::Item::Use(u) if !is_test_gated(&u.attrs) && is_public(&u.vis) => {
                collect_use_root_modules(&u.tree, &[], &mut reexp_mods);
            }
            _ => {}
        }
    }
    pub_mods.intersection(&reexp_mods).cloned().collect()
}

fn is_lowercase_ident(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase())
}

fn check_kernelgen_use_tree(
    tree: &syn::UseTree,
    prefix: &[String],
    allowed: &BTreeSet<&str>,
    seen_allowed: &mut BTreeSet<String>,
    leaked: &mut Vec<String>,
) {
    match tree {
        syn::UseTree::Path(path) => {
            let mut next = prefix.to_vec();
            next.push(path.ident.to_string());
            check_kernelgen_use_tree(&path.tree, &next, allowed, seen_allowed, leaked);
        }
        syn::UseTree::Group(group) => {
            for item in &group.items {
                check_kernelgen_use_tree(item, prefix, allowed, seen_allowed, leaked);
            }
        }
        syn::UseTree::Glob(_) => {
            leaked.push("ungated glob re-export".to_string());
        }
        syn::UseTree::Name(name) => {
            let exported = name.ident.to_string();
            if exported == "self" {
                if let Some(mod_name) = prefix.last() {
                    leaked.push(format!("ungated module re-export: {mod_name}"));
                }
            } else if is_lowercase_ident(&exported) {
                if allowed.contains(exported.as_str()) {
                    seen_allowed.insert(exported);
                } else {
                    leaked.push(format!(
                        "ungated root function/module re-export: {exported}"
                    ));
                }
            }
        }
        syn::UseTree::Rename(rename) => {
            let orig = rename.ident.to_string();
            let alias = rename.rename.to_string();
            if orig == "self" {
                let label = prefix.last().map_or(alias.as_str(), String::as_str);
                leaked.push(format!("ungated module re-export: {label} as {alias}"));
            } else if is_lowercase_ident(&orig) || is_lowercase_ident(&alias) {
                if allowed.contains(orig.as_str()) && orig == alias {
                    seen_allowed.insert(orig);
                } else {
                    leaked.push(format!(
                        "ungated root function/module re-export: {orig} as {alias}"
                    ));
                }
            }
        }
    }
}

/// Inspect `poot-kernelgen`'s root source; returns `(leaked_exports, seen_allowed)`.
fn inspect_kernelgen_root(source: &str) -> (Vec<String>, BTreeSet<String>) {
    let file = syn::parse_file(source).expect("parse poot-kernelgen/src/lib.rs");
    let allowed: BTreeSet<&str> = ALLOWED_KERNELGEN_ROOT_FUNCTIONS.iter().copied().collect();
    let mut seen_allowed = BTreeSet::new();
    let mut leaked = Vec::new();
    for item in &file.items {
        match item {
            syn::Item::Mod(m) if !is_test_gated(&m.attrs) && is_public(&m.vis) => {
                leaked.push(format!("ungated module: pub mod {}", m.ident));
            }
            syn::Item::Fn(f) if !is_test_gated(&f.attrs) && is_public(&f.vis) => {
                let name = f.sig.ident.to_string();
                if allowed.contains(name.as_str()) {
                    seen_allowed.insert(name);
                } else {
                    leaked.push(format!("ungated root fn: {name}"));
                }
            }
            syn::Item::Use(u) if !is_test_gated(&u.attrs) && is_public(&u.vis) => {
                check_kernelgen_use_tree(&u.tree, &[], &allowed, &mut seen_allowed, &mut leaked);
            }
            _ => {}
        }
    }
    (leaked, seen_allowed)
}

#[test]
fn no_crate_root_exports_both_a_module_and_its_items() {
    let crates_dir = repo_root().join("crates");
    let mut checked = 0usize;
    let mut violations = Vec::new();
    let mut entries: Vec<_> = fs::read_dir(&crates_dir)
        .expect("read crates/")
        .map(|entry| entry.expect("crate dir").path())
        .collect();
    entries.sort();
    for dir in entries {
        let Some(crate_name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if DEV_ONLY_CRATES.contains(&crate_name) {
            continue;
        }
        let lib = dir.join("src/lib.rs");
        if !lib.is_file() {
            continue;
        }
        checked += 1;
        let text = fs::read_to_string(&lib).expect("read lib.rs");
        for dual in dual_path_modules(&text) {
            violations.push(format!(
                "{crate_name}: `pub mod {dual}` + `pub use {dual}::...`"
            ));
        }
    }
    assert!(
        checked >= 20,
        "expected >= 20 production library crates, checked {checked}"
    );
    assert!(
        violations.is_empty(),
        "crate roots with dual public paths (R2-C3-002 / POOT-ADR-0096 - keep one public path per module):\n{}",
        violations.join("\n")
    );
}

#[test]
fn kernelgen_root_exposes_only_the_unified_request_entry() {
    let lib = repo_root().join("crates/poot-kernelgen/src/lib.rs");
    let text = fs::read_to_string(&lib).expect("read poot-kernelgen/src/lib.rs");
    let (leaked, seen_allowed) = inspect_kernelgen_root(&text);
    assert!(
        leaked.is_empty(),
        "poot-kernelgen leaks per-generator functions or modules at its root (R2-L03-009 - route through `generate`):\n{}",
        leaked.join("\n")
    );
    let expected: BTreeSet<String> = ALLOWED_KERNELGEN_ROOT_FUNCTIONS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    assert_eq!(
        seen_allowed, expected,
        "ALLOWED_KERNELGEN_ROOT_FUNCTIONS drifted from poot-kernelgen/src/lib.rs"
    );
}

fn check_ungated_edit_methods(items: &[syn::Item], forbidden: &[&str], leaked: &mut Vec<String>) {
    for item in items {
        match item {
            syn::Item::Impl(imp) if !is_test_gated(&imp.attrs) => {
                for member in &imp.items {
                    if let syn::ImplItem::Fn(func) = member
                        && !is_test_gated(&func.attrs)
                        && is_public(&func.vis)
                    {
                        let name = func.sig.ident.to_string();
                        if forbidden.contains(&name.as_str()) {
                            leaked.push(name);
                        }
                    }
                }
            }
            syn::Item::Mod(m) if !is_test_gated(&m.attrs) => {
                if let Some((_, inner)) = &m.content {
                    check_ungated_edit_methods(inner, forbidden, leaked);
                }
            }
            _ => {}
        }
    }
}

#[test]
fn sealed_ir_mutators_planner_modules_and_model_architectures_stay_private() {
    let root = repo_root();

    // R2-L01-017: GraphEdit raw table mutators stay crate-private.
    let edit_text = fs::read_to_string(root.join("crates/poot-graph-ir/src/graph/edit.rs"))
        .expect("read edit.rs");
    let edit_file = syn::parse_file(&edit_text).expect("parse edit.rs");
    let mut leaked_edit = Vec::new();
    check_ungated_edit_methods(
        &edit_file.items,
        &[
            "values_mut",
            "eqns_mut",
            "inputs_mut",
            "consts_mut",
            "slots_mut",
        ],
        &mut leaked_edit,
    );
    assert!(
        leaked_edit.is_empty(),
        "GraphEdit raw mutators are `pub fn` again (R2-L01-017 - use intent-named GraphEdit mutators): {leaked_edit:?}"
    );

    // R2-L04-015: poot-graph-plan keeps internal validation/lowering/commit/pass modules private.
    let plan_lib = fs::read_to_string(root.join("crates/poot-graph-plan/src/lib.rs"))
        .expect("read poot-graph-plan/src/lib.rs");
    let plan_file = syn::parse_file(&plan_lib).expect("parse poot-graph-plan/src/lib.rs");
    for item in &plan_file.items {
        if let syn::Item::Mod(m) = item
            && !is_test_gated(&m.attrs)
            && is_public(&m.vis)
        {
            let name = m.ident.to_string();
            assert!(
                !matches!(
                    name.as_str(),
                    "passes" | "device_validation" | "packed_block_float" | "state_commit"
                ),
                "poot-graph-plan re-exposed `pub mod {name}` (R2-L04-015)"
            );
        }
    }

    // ADR-0104 rule 3 / R2-C3-002: poot-models seals `architectures` and `names`.
    let models_lib = fs::read_to_string(root.join("crates/poot-models/src/lib.rs"))
        .expect("read poot-models/src/lib.rs");
    let models_file = syn::parse_file(&models_lib).expect("parse poot-models/src/lib.rs");
    for item in &models_file.items {
        match item {
            syn::Item::Mod(m) if !is_test_gated(&m.attrs) && is_public(&m.vis) => {
                let name = m.ident.to_string();
                assert!(
                    name != "architectures" && name != "names",
                    "poot-models leaked `pub mod {name}` at its root"
                );
            }
            syn::Item::Use(u) if !is_test_gated(&u.attrs) && is_public(&u.vis) => {
                let mut reexp = BTreeSet::new();
                collect_use_root_modules(&u.tree, &[], &mut reexp);
                assert!(
                    !reexp.contains("architectures") && !reexp.contains("names"),
                    "poot-models re-exported from architectures/names at its root: {reexp:?}"
                );
            }
            _ => {}
        }
    }
}

#[test]
fn dual_path_scanner_catches_ungated_overlap_and_ignores_test_support_and_comments() {
    let bad = r#"
        //! `pub mod op;` in docs
        pub mod op;
        pub mod ops;
        pub use crate::op::{OpKind, RedOp};
    "#;
    assert_eq!(dual_path_modules(bad), BTreeSet::from(["op".to_string()]));

    let bad_grouped = r#"
        pub mod m;
        pub mod n;
        pub mod p;
        pub use { m::Item, crate::n::Other };
        pub use self::p as p_alias;
    "#;
    assert_eq!(
        dual_path_modules(bad_grouped),
        BTreeSet::from(["m".to_string(), "n".to_string(), "p".to_string()])
    );

    let bad_crate_grouped = r#"
        pub mod a;
        pub mod b;
        pub use crate::{ a::One, b::Two };
    "#;
    assert_eq!(
        dual_path_modules(bad_crate_grouped),
        BTreeSet::from(["a".to_string(), "b".to_string()])
    );

    let bad_not_test = r#"
        pub mod op;
        #[cfg(not(test))]
        pub use op::OpKind;
    "#;
    assert_eq!(
        dual_path_modules(bad_not_test),
        BTreeSet::from(["op".to_string()])
    );

    let good = r#"
        mod op;
        pub mod ops;
        #[cfg(any(test, feature = "test-support"))]
        pub mod test_support;
        #[cfg(feature = "test-support")]
        pub mod only_feature;
        #[cfg_attr(not(test), allow(dead_code))]
        #[cfg(test)]
        pub mod stacked_test;
        pub use op::{OpKind, RedOp};
        #[cfg(any(test, feature = "test-support"))]
        pub use test_support::fixture;
        #[cfg(feature = "test-support")]
        pub use only_feature::Helper;
        #[cfg_attr(not(test), allow(dead_code))]
        #[cfg(test)]
        pub use stacked_test::Probe;
    "#;
    assert!(dual_path_modules(good).is_empty());

    let bad_kernelgen = r#"
        pub mod gemv;
        pub fn custom_gen() {}
        pub use gemv::gemv_lds;
        pub use data_movement::movement_body as Aliased;
        pub use data_movement::*;
        pub use block_top_k::LANES as BLOCK_TOP_K_LANES;
        #[cfg(feature = "test-support")]
        pub use contraction::fit_cost_ratios;
    "#;
    let (leaks, seen) = inspect_kernelgen_root(bad_kernelgen);
    assert!(seen.is_empty());
    assert_eq!(leaks.len(), 5, "expected 5 kernelgen leaks, got {leaks:?}");
}
