//! The `#[kernel]` attribute (a kernel is ordinary Rust, lowered from real rustc MIR).
//!
//! The attribute renames the function into poot's reserved namespace (`__poot_kernel_<name>`) and makes it
//! `pub` so it survives to MIR, where `pootc` discovers it by name (`naming::is_kernel`), imports its
//! Stable MIR and compiles it. The body stays ordinary Rust that rustc type- and borrow-checks: the macro
//! does no codegen and defines no DSL. A kernel source is compiled by `pootc` only, which `--extern`-links
//! this crate; no cargo target builds one, and the macro emits no host code.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Ident, ItemFn, LitInt, Token, Type, parse_macro_input};

/// What `#[kernel(...)]` declares of the launch, so `pootc` reads a declaration instead of inferring one:
///
/// - `workgroup(x)`, `workgroup(x, y)` or `workgroup(x, y, z)`: the workgroup shape in lanes (the missing axes
///   are 1);
/// - `lds(T, len)`, once per workgroup-local array, in array-id order: `len` elements of `T` (`f32`, `u32` or
///   `i32`).
///
/// A kernel that reads a lane or workgroup index, calls the barrier or touches an LDS array must declare its
/// workgroup shape.
#[derive(Default)]
struct LaunchDecl {
    workgroup: Option<[usize; 3]>,
    lds: Vec<(Type, usize)>,
}

impl Parse for LaunchDecl {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut decl = LaunchDecl::default();
        let items = Punctuated::<LaunchItem, Token![,]>::parse_terminated(input)?;
        for item in items {
            match item {
                LaunchItem::Workgroup(shape, span) => {
                    if decl.workgroup.replace(shape).is_some() {
                        return Err(syn::Error::new(span, "`workgroup(..)` is declared twice"));
                    }
                }
                LaunchItem::Lds(element, len) => decl.lds.push((*element, len)),
            }
        }
        Ok(decl)
    }
}

enum LaunchItem {
    Workgroup([usize; 3], proc_macro2::Span),
    Lds(Box<Type>, usize),
}

impl Parse for LaunchItem {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;
        let args;
        syn::parenthesized!(args in input);
        match name.to_string().as_str() {
            "workgroup" => {
                let extents = Punctuated::<LitInt, Token![,]>::parse_terminated(&args)?;
                if extents.is_empty() || extents.len() > 3 {
                    return Err(syn::Error::new(
                        name.span(),
                        "`workgroup(..)` takes 1 to 3 lane counts",
                    ));
                }
                let mut shape = [1usize; 3];
                for (axis, extent) in extents.iter().enumerate() {
                    shape[axis] = extent.base10_parse()?;
                    if shape[axis] == 0 {
                        return Err(syn::Error::new(
                            extent.span(),
                            "a workgroup extent is at least 1",
                        ));
                    }
                }
                Ok(LaunchItem::Workgroup(shape, name.span()))
            }
            "lds" => {
                let element: Type = args.parse()?;
                args.parse::<Token![,]>()?;
                let len: LitInt = args.parse()?;
                Ok(LaunchItem::Lds(Box::new(element), len.base10_parse()?))
            }
            _ => Err(syn::Error::new(
                name.span(),
                "unknown #[kernel(..)] argument: expected `workgroup(..)` or `lds(T, len)`",
            )),
        }
    }
}

/// Marks a function as a poot kernel: renames it into the reserved kernel namespace and makes it `pub` so
/// `pootc` finds it in MIR (see the crate doc).
#[proc_macro_attribute]
pub fn kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    let decl = parse_macro_input!(attr as LaunchDecl);
    let func = parse_macro_input!(item as ItemFn);
    device_fn(func, &decl).into()
}

/// Rename to the reserved namespace + make `pub` so the kernel survives to MIR for pootc, and
/// record the declared launch as `poot_kernel_intrinsics::declare_*` calls at the head of the body: `pootc`
/// reads their constants and drops the calls, so the declaration is data in the MIR, resolved by the callee's
/// DefId like every other intrinsic.
fn device_fn(mut func: ItemFn, decl: &LaunchDecl) -> TokenStream2 {
    let mangled = poot_kernel_ir::naming::mangle(&func.sig.ident.to_string());
    func.sig.ident = Ident::new(&mangled, func.sig.ident.span());
    func.vis = syn::parse_quote!(pub);
    let mut declarations: Vec<syn::Stmt> = Vec::new();
    if let Some([x, y, z]) = decl.workgroup {
        declarations.push(syn::parse_quote! {
            ::poot_kernel_intrinsics::declare_workgroup(#x, #y, #z);
        });
    }
    for (element, len) in &decl.lds {
        declarations.push(syn::parse_quote! {
            ::poot_kernel_intrinsics::declare_lds::<#element>(#len);
        });
    }
    func.block.stmts.splice(0..0, declarations);
    quote!(#func)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_fn() -> ItemFn {
        syn::parse_quote! {
            pub fn add(a: &[f32], b: &[f32], c: &mut [f32]) {
                c[0] = a[0] + b[0];
            }
        }
    }

    /// The kernel keeps its body under the reserved name `pootc` looks for.
    #[test]
    fn a_kernel_is_renamed_into_the_reserved_namespace() {
        let expanded = device_fn(add_fn(), &LaunchDecl::default()).to_string();
        assert!(expanded.contains("pub fn __poot_kernel_add"), "{expanded}");
        assert!(expanded.contains("c [0] = a [0] + b [0]"), "{expanded}");
    }

    /// The declared launch is recorded as intrinsic calls at the head of the body, in declaration order: the
    /// workgroup shape first, then each LDS array. A kernel with no arguments gets none.
    ///
    /// Mutation: emit the `declare_lds` calls before `declare_workgroup`, or drop the `splice`; the expansion
    /// below no longer starts with the workgroup declaration, or has no declarations at all.
    #[test]
    fn device_fn_records_the_declared_launch_in_order() {
        let decl: LaunchDecl = syn::parse_quote!(workgroup(128, 2), lds(f32, 256), lds(u32, 64));
        let expanded = device_fn(add_fn(), &decl).to_string();
        let workgroup = expanded
            .find("declare_workgroup (128usize , 2usize , 1usize)")
            .expect("the workgroup declaration");
        let first = expanded
            .find("declare_lds :: < f32 > (256usize)")
            .expect("the first array");
        let second = expanded
            .find("declare_lds :: < u32 > (64usize)")
            .expect("the second array");
        let body = expanded.find("c [0] = a [0] + b [0]").expect("the body");
        assert!(
            workgroup < first && first < second && second < body,
            "{expanded}"
        );
        let bare = device_fn(add_fn(), &LaunchDecl::default()).to_string();
        assert!(!bare.contains("declare_"), "{bare}");
    }

    /// A malformed declaration is a compile error naming the problem, not a silently ignored argument.
    #[test]
    fn a_malformed_launch_declaration_is_refused() {
        let parse = |tokens: TokenStream2| {
            syn::parse2::<LaunchDecl>(tokens)
                .err()
                .map(|e| e.to_string())
        };
        assert!(parse(quote!(workgroup(0))).unwrap().contains("at least 1"));
        assert!(
            parse(quote!(workgroup(1, 2, 3, 4)))
                .unwrap()
                .contains("1 to 3")
        );
        assert!(
            parse(quote!(workgroup(64), workgroup(32)))
                .unwrap()
                .contains("twice")
        );
        assert!(parse(quote!(shared(64))).unwrap().contains("unknown"));
        assert!(parse(quote!(lds(f32))).is_some());
        assert!(parse(quote!(workgroup(64), lds(f32, 64))).is_none());
    }
}
