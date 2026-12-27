//! A std-only stand-in for the `thiserror::Error` derive, so the probe can
//! build crate sources that derive it with bare `rustc` and no registry.
//!
//! It is a proc-macro crate that uses only the compiler-provided
//! `proc_macro` API. It supports what the challenge targets use: enums whose
//! variants carry `#[error("...", args...)]`, with unit, tuple (`{0}` is
//! rewritten to the bound field `_0`) or struct fields, `#[from]` and
//! `#[source]` field attributes (or a field named `source`), doc comments and
//! other attributes. Generics are not supported.

extern crate proc_macro;

use proc_macro::{Delimiter, TokenStream, TokenTree};
use std::iter::Peekable;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Unit,
    Tuple,
    Named,
}

struct Field {
    name: Option<String>,
    ty: String,
    from: bool,
    source: bool,
}

struct Variant {
    name: String,
    fmt: Option<String>,
    kind: Kind,
    fields: Vec<Field>,
}

/// Leading `#[...]` attributes, as (name, text inside the parentheses).
fn take_attrs<I: Iterator<Item = TokenTree>>(it: &mut Peekable<I>) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    while matches!(it.peek(), Some(TokenTree::Punct(p)) if p.as_char() == '#') {
        it.next();
        let Some(TokenTree::Group(group)) = it.next() else {
            panic!("thiserror shim: malformed attribute");
        };
        let mut inner = group.stream().into_iter();
        let name = match inner.next() {
            Some(TokenTree::Ident(ident)) => ident.to_string(),
            _ => String::new(),
        };
        let args = match inner.next() {
            Some(TokenTree::Group(args)) if args.delimiter() == Delimiter::Parenthesis => {
                args.stream().to_string()
            }
            _ => String::new(),
        };
        attrs.push((name, args));
    }
    attrs
}

fn split_commas(stream: TokenStream) -> Vec<Vec<TokenTree>> {
    let mut parts = Vec::new();
    let mut current = Vec::new();
    let mut depth = 0i32;
    for tree in stream {
        if let TokenTree::Punct(p) = &tree {
            match p.as_char() {
                '<' => depth += 1,
                '>' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(std::mem::take(&mut current));
                    continue;
                }
                _ => {}
            }
        }
        current.push(tree);
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

fn parse_field(tokens: Vec<TokenTree>, named: bool) -> Field {
    let mut it = tokens.into_iter().peekable();
    let attrs = take_attrs(&mut it);
    if matches!(it.peek(), Some(TokenTree::Ident(i)) if i.to_string() == "pub") {
        it.next();
        if matches!(it.peek(), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis)
        {
            it.next();
        }
    }
    let name = if named {
        let Some(TokenTree::Ident(ident)) = it.next() else {
            panic!("thiserror shim: expected a field name");
        };
        it.next(); // ':'
        Some(ident.to_string())
    } else {
        None
    };
    let ty: TokenStream = it.collect();
    let has = |wanted: &str| attrs.iter().any(|(n, _)| n == wanted);
    Field {
        source: has("source") || name.as_deref() == Some("source"),
        from: has("from"),
        name,
        ty: ty.to_string(),
    }
}

fn parse_variant(tokens: Vec<TokenTree>) -> Variant {
    let mut it = tokens.into_iter().peekable();
    let attrs = take_attrs(&mut it);
    let Some(TokenTree::Ident(name)) = it.next() else {
        panic!("thiserror shim: expected a variant name");
    };
    let (kind, fields) = match it.next() {
        Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Parenthesis => (
            Kind::Tuple,
            split_commas(group.stream())
                .into_iter()
                .map(|f| parse_field(f, false))
                .collect(),
        ),
        Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => (
            Kind::Named,
            split_commas(group.stream())
                .into_iter()
                .map(|f| parse_field(f, true))
                .collect(),
        ),
        _ => (Kind::Unit, Vec::new()),
    };
    let fmt = attrs
        .into_iter()
        .find(|(n, _)| n == "error")
        .map(|(_, args)| args);
    Variant {
        name: name.to_string(),
        fmt,
        kind,
        fields,
    }
}

/// `{0}` and `{1:?}` name tuple fields; the bindings are `_0` and `_1`.
fn rewrite_positional(fmt: &str) -> String {
    let chars: Vec<char> = fmt.chars().collect();
    let mut out = String::with_capacity(fmt.len() + 4);
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' && chars.get(i + 1) == Some(&'{') {
            out.push_str("{{");
            i += 2;
        } else if chars[i] == '{' && chars.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
            out.push_str("{_");
            i += 1;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn pattern(variant: &Variant) -> String {
    match variant.kind {
        Kind::Unit => format!("Self::{}", variant.name),
        Kind::Tuple => {
            let binds: Vec<String> = (0..variant.fields.len()).map(|i| format!("_{i}")).collect();
            format!("Self::{}({})", variant.name, binds.join(", "))
        }
        Kind::Named => {
            let binds: Vec<String> = variant
                .fields
                .iter()
                .map(|f| f.name.clone().unwrap())
                .collect();
            format!("Self::{} {{ {} }}", variant.name, binds.join(", "))
        }
    }
}

fn binding(variant: &Variant, index: usize) -> String {
    match variant.kind {
        Kind::Tuple => format!("_{index}"),
        _ => variant.fields[index].name.clone().unwrap(),
    }
}

#[proc_macro_derive(Error, attributes(error, from, source, backtrace))]
pub fn derive_error(input: TokenStream) -> TokenStream {
    let mut it = input.into_iter().peekable();
    take_attrs(&mut it);
    let mut name = None;
    while let Some(tree) = it.next() {
        if let TokenTree::Ident(ident) = &tree {
            if ident.to_string() == "enum" {
                let Some(TokenTree::Ident(n)) = it.next() else {
                    panic!("thiserror shim: expected an enum name");
                };
                name = Some(n.to_string());
                break;
            }
            if ident.to_string() == "struct" {
                panic!("thiserror shim: structs are not supported");
            }
        }
    }
    let name = name.expect("thiserror shim: expected an enum");
    let body = match it.next() {
        Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => group,
        _ => panic!("thiserror shim: generics are not supported"),
    };
    let variants: Vec<Variant> = split_commas(body.stream())
        .into_iter()
        .map(parse_variant)
        .collect();

    let mut display = String::new();
    let mut sources = String::new();
    let mut froms = String::new();
    for variant in &variants {
        let pat = pattern(variant);
        let write = match &variant.fmt {
            Some(fmt) => {
                let fmt = if variant.kind == Kind::Tuple {
                    rewrite_positional(fmt)
                } else {
                    fmt.clone()
                };
                format!("::std::write!(f, {fmt})")
            }
            None => format!("::std::write!(f, \"{}\")", variant.name),
        };
        display.push_str(&format!("{pat} => {write},\n"));
        if let Some(index) = variant.fields.iter().position(|f| f.from || f.source) {
            sources.push_str(&format!(
                "{pat} => ::std::option::Option::Some({}.as_dyn_error()),\n",
                binding(variant, index)
            ));
        }
        for (index, field) in variant.fields.iter().enumerate() {
            if field.from {
                let construct = match variant.kind {
                    Kind::Tuple => format!("Self::{}(source)", variant.name),
                    _ => format!(
                        "Self::{} {{ {}: source }}",
                        variant.name,
                        field.name.clone().unwrap()
                    ),
                };
                let _ = index;
                froms.push_str(&format!(
                    "impl ::std::convert::From<{ty}> for {name} {{\n\
                     fn from(source: {ty}) -> Self {{ {construct} }}\n}}\n",
                    ty = field.ty
                ));
            }
        }
    }

    let code = format!(
        "const _: () = {{
    trait __AsDynError<'a> {{
        fn as_dyn_error(&self) -> &(dyn ::std::error::Error + 'a);
    }}
    impl<'a, T: ::std::error::Error + 'a> __AsDynError<'a> for T {{
        fn as_dyn_error(&self) -> &(dyn ::std::error::Error + 'a) {{ self }}
    }}
    impl<'a> __AsDynError<'a> for dyn ::std::error::Error + 'a {{
        fn as_dyn_error(&self) -> &(dyn ::std::error::Error + 'a) {{ self }}
    }}
    impl<'a> __AsDynError<'a> for dyn ::std::error::Error + ::std::marker::Send + 'a {{
        fn as_dyn_error(&self) -> &(dyn ::std::error::Error + 'a) {{ self }}
    }}
    impl<'a> __AsDynError<'a>
        for dyn ::std::error::Error + ::std::marker::Send + ::std::marker::Sync + 'a
    {{
        fn as_dyn_error(&self) -> &(dyn ::std::error::Error + 'a) {{ self }}
    }}

    impl ::std::fmt::Display for {name} {{
        #[allow(unused_variables, unreachable_patterns)]
        fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {{
            match self {{
{display}
            }}
        }}
    }}

    impl ::std::error::Error for {name} {{
        #[allow(unused_variables, unreachable_patterns)]
        fn source(&self) -> ::std::option::Option<&(dyn ::std::error::Error + 'static)> {{
            match self {{
{sources}
                _ => ::std::option::Option::None,
            }}
        }}
    }}

{froms}
}};"
    );
    code.parse()
        .expect("thiserror shim: generated invalid code")
}
