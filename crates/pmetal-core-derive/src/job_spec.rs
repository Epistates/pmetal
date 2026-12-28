//! Implementation of `#[derive(JobSpec)]`.

use std::collections::HashSet;

use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::quote;
use syn::{
    Attribute, Data, DeriveInput, Expr, ExprLit, Field, Fields, Ident, Lit, LitStr, Token, Type,
    ext::IdentExt, meta::ParseNestedMeta, punctuated::Punctuated, spanned::Spanned,
};

pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let ident = &input.ident;

    let spec_meta = parse_spec_meta(&input.attrs, ident.span());

    let fields = match &input.data {
        Data::Struct(s) => match &s.fields {
            Fields::Named(named) => named.named.iter().collect::<Vec<_>>(),
            _ => {
                return Err(syn::Error::new(
                    ident.span(),
                    "JobSpec only supports structs with named fields",
                ));
            }
        },
        _ => {
            return Err(syn::Error::new(
                ident.span(),
                "JobSpec only supports structs",
            ));
        }
    };

    // Collect every declared field name up front so `visible_when` can check
    // sibling field references (including `#[cfg(...)]` fields).
    let sibling_fields: HashSet<String> = fields
        .iter()
        .filter_map(|f| f.ident.as_ref().map(|i| i.unraw().to_string()))
        .collect();

    // Collect every problem instead of stopping at the first, so one compile
    // reports the whole struct.
    let mut errors: Option<syn::Error> = None;
    let mut fail = |e: syn::Error| match &mut errors {
        Some(all) => all.combine(e),
        None => errors = Some(e),
    };

    let spec_meta = match spec_meta {
        Ok(m) => Some(m),
        Err(e) => {
            fail(e);
            None
        }
    };

    let mut descriptor_items = Vec::new();
    let mut positional_argv_items = Vec::new();
    let mut argv_items = Vec::new();
    let mut argv_flag_items = Vec::new();
    let mut seen_flags: Vec<(String, Option<String>)> = Vec::new();
    let mut validate_items = Vec::new();
    let mut output_field: Option<String> = None;
    let mut log_metrics_field: Option<String> = None;
    let mut needs_default = false;

    for field in fields {
        let parsed = match parse_field(field, &sibling_fields) {
            Ok(p) => p,
            Err(e) => {
                fail(e);
                continue;
            }
        };
        let cfg = &parsed.cfg_attrs;
        if parsed.attrs.skip_descriptor.is_none() {
            match emit_descriptor(&parsed) {
                Ok(t) => descriptor_items.push(quote! { #(#cfg)* #t }),
                Err(e) => fail(e),
            }
            let val = emit_validate(&parsed);
            validate_items.push(quote! { #(#cfg)* #val });
        }
        if !parsed.attrs.skip_argv && parsed.attrs.positional.is_some() {
            let pos = emit_positional_argv(&parsed);
            positional_argv_items.push(quote! { #(#cfg)* #pos });
        }
        if !parsed.attrs.skip_argv && parsed.attrs.argv.is_some() {
            let (argv_stmt, uses_default) = emit_argv(&parsed);
            needs_default |= uses_default;
            argv_items.push(quote! { #(#cfg)* #argv_stmt });
            if let Some((flag, _)) = &parsed.attrs.argv {
                let cfg_key = if cfg.is_empty() {
                    None
                } else {
                    Some(quote! { #(#cfg)* }.to_string())
                };
                if seen_flags.iter().any(|(f, k)| f == flag && *k == cfg_key) {
                    fail(syn::Error::new(
                        parsed.name.span(),
                        format!("duplicate argv flag `{flag}`"),
                    ));
                }
                seen_flags.push((flag.clone(), cfg_key));
                argv_flag_items.push(quote! { #(#cfg)* #flag });
                match flag.as_str() {
                    "--output" => output_field = Some(parsed.name_str.clone()),
                    "--log-metrics" => log_metrics_field = Some(parsed.name_str.clone()),
                    _ => {}
                }
            }
        }
    }

    if let Some(e) = errors {
        return Err(e);
    }
    let spec_meta = spec_meta.expect("a missing spec_meta was recorded as an error above");

    let kind_ident = &spec_meta.kind;
    let subcommand = &spec_meta.subcommand;
    let verb_push = spec_meta.verb.as_ref().map(|v| {
        quote! {
            args.push(::std::string::ToString::to_string(#v));
        }
    });
    let events = spec_meta.events;
    let option_str = |name: &Option<String>| match name {
        Some(name) => quote! { ::std::option::Option::Some(#name) },
        None => quote! { ::std::option::Option::None },
    };
    let output_field = option_str(&output_field);
    let log_metrics_field = option_str(&log_metrics_field);
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let default_binding = if !needs_default {
        quote! {}
    } else if input.generics.params.is_empty() {
        quote! {
            // A setting at its default is left to the command's own: a
            // flag passed with the default's value would beat a config
            // file that names another. Cached via `OnceLock` so repeated
            // `to_argv()` calls do not re-allocate `Self::default()`.
            static DEFAULT: ::std::sync::OnceLock<#ident> = ::std::sync::OnceLock::new();
            let default = DEFAULT.get_or_init(<Self as ::std::default::Default>::default);
        }
    } else {
        quote! {
            // A setting at its default is left to the command's own: a
            // flag passed with the default's value would beat a config
            // file that names another.
            let default = <Self as ::std::default::Default>::default();
        }
    };

    Ok(quote! {
        #[automatically_derived]
        impl #impl_generics ::pmetal_core::JobFields for #ident #ty_generics #where_clause {
            const REPORTS_EVENTS: bool = #events;
            const OUTPUT_FIELD: ::std::option::Option<&'static str> = #output_field;
            const LOG_METRICS_FIELD: ::std::option::Option<&'static str> = #log_metrics_field;

            fn field_descriptors() -> &'static [::pmetal_core::FieldDescriptor] {
                static DESCRIPTORS: &[::pmetal_core::FieldDescriptor] = &[
                    #(#descriptor_items),*
                ];
                DESCRIPTORS
            }

            fn to_argv(&self) -> ::std::vec::Vec<::std::string::String> {
                #[allow(unused_mut)]
                let mut args: ::std::vec::Vec<::std::string::String> = ::std::vec::Vec::new();
                #default_binding
                #verb_push
                #(#positional_argv_items)*
                #(#argv_items)*
                args
            }

            fn argv_flags() -> &'static [&'static str] {
                &[#(#argv_flag_items),*]
            }

            fn validate_descriptors(&self) -> ::std::vec::Vec<::pmetal_core::FieldError> {
                #[allow(unused_mut)]
                let mut errs: ::std::vec::Vec<::pmetal_core::FieldError> = ::std::vec::Vec::new();
                #(#validate_items)*
                errs
            }

            fn subcommand() -> &'static str {
                #subcommand
            }

            fn job_kind() -> ::pmetal_core::JobKind {
                ::pmetal_core::JobKind::#kind_ident
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Spec-level (#[spec(...)]) attribute parsing
// ---------------------------------------------------------------------------

struct SpecMeta {
    kind: Ident,
    subcommand: LitStr,
    verb: Option<LitStr>,
    events: bool,
}

fn parse_spec_meta(attrs: &[Attribute], span: Span) -> syn::Result<SpecMeta> {
    let mut kind: Option<Ident> = None;
    let mut subcommand: Option<LitStr> = None;
    let mut verb: Option<LitStr> = None;
    let mut events = false;

    for attr in attrs.iter().filter(|a| a.path().is_ident("spec")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("kind") {
                reject_duplicate(&meta, kind.is_some())?;
                let lit: LitStr = meta.value()?.parse()?;
                // `format_ident!` would panic on text that is not an
                // identifier; parsing reports it at the literal instead.
                kind = Some(lit.parse::<Ident>().map_err(|_| {
                    syn::Error::new(
                        lit.span(),
                        format!("`{}` is not a `JobKind` variant name", lit.value()),
                    )
                })?);
                Ok(())
            } else if meta.path.is_ident("subcommand") {
                reject_duplicate(&meta, subcommand.is_some())?;
                subcommand = Some(meta.value()?.parse()?);
                Ok(())
            } else if meta.path.is_ident("verb") {
                reject_duplicate(&meta, verb.is_some())?;
                let lit: LitStr = meta.value()?.parse()?;
                let val = lit.value();
                if val.is_empty() || val.starts_with('-') || val.chars().any(char::is_whitespace) {
                    return Err(syn::Error::new(
                        lit.span(),
                        "`verb` must be a non-empty single word with no whitespace and must not start with `-`",
                    ));
                }
                verb = Some(lit);
                Ok(())
            } else if meta.path.is_ident("events") {
                reject_duplicate(&meta, events)?;
                events = true;
                Ok(())
            } else {
                Err(meta.error(
                    "unknown #[spec(...)] key — expected `kind`, `subcommand`, `verb` or `events`",
                ))
            }
        })?;
    }

    let kind = kind.ok_or_else(|| {
        syn::Error::new(
            span,
            "JobSpec requires #[spec(kind = \"<JobKind variant>\", subcommand = \"<cli>\")]",
        )
    })?;
    let subcommand = subcommand
        .ok_or_else(|| syn::Error::new(span, "JobSpec requires #[spec(subcommand = \"...\")]"))?;
    Ok(SpecMeta {
        kind,
        subcommand,
        verb,
        events,
    })
}

fn reject_duplicate(meta: &ParseNestedMeta<'_>, already_set: bool) -> syn::Result<()> {
    if already_set {
        let key = meta
            .path
            .get_ident()
            .map(|i| i.to_string())
            .unwrap_or_default();
        return Err(meta.error(format!("`{key}` is set more than once")));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Field-level parsing
// ---------------------------------------------------------------------------

/// A `min` / `max` literal, kept exact: integer fields must not round-trip
/// their bounds through `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bound {
    Int(i128),
    Float(f64),
}

impl Bound {
    fn as_f64(self) -> f64 {
        match self {
            Self::Int(i) => i as f64,
            Self::Float(f) => f,
        }
    }

    fn is_greater_than(self, other: Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a > b,
            _ => self.as_f64() > other.as_f64(),
        }
    }

    /// The bound as a whole number, if it is one that fits `i64` (the
    /// descriptor's integer type).
    fn as_whole_i64(self) -> Option<i64> {
        match self {
            Self::Int(i) => i64::try_from(i).ok(),
            Self::Float(f) if f.fract() == 0.0 && f.abs() < 9.0e18 => Some(f as i64),
            Self::Float(_) => None,
        }
    }
}

#[derive(Default, Clone)]
struct FieldAttrs {
    label: Option<String>,
    help: Option<String>,
    group: Option<String>,
    argv: Option<(String, Span)>,

    default_str: Option<(String, Span)>,
    default_int: Option<(i64, Span)>,
    default_float: Option<(f64, Span)>,
    default_bool: Option<(bool, Span)>,

    // Kind override.
    kind_override: Option<(String, Span)>,
    enum_options: Option<(Vec<String>, Span)>,
    min: Option<(Bound, Span)>,
    max: Option<(Bound, Span)>,

    // Argv style.
    positional: Option<Span>,
    flag: Option<Span>,
    invert: Option<Span>,
    csv: Option<Span>,
    repeat: Option<Span>,
    valued: Option<Span>,
    always: Option<Span>,

    required: Option<Span>,
    skip_descriptor: Option<Span>,
    skip_argv: bool,

    // UI hints & capability predicates.
    accepts: Option<String>,
    widget: Option<String>,
    visible_when: Option<(String, Span)>,
}

struct ParsedField {
    name: Ident,
    /// The field's name as written, without any `r#` prefix.
    name_str: String,
    ty: FieldType,
    attrs: FieldAttrs,
    cfg_attrs: Vec<Attribute>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldType {
    String,
    Bool,
    F32,
    F64,
    U8,
    U16,
    U32,
    U64,
    Usize,
    I8,
    I16,
    I32,
    I64,
    /// Wrapped in `Option<T>` — emit only when `Some`.
    OptionString,
    OptionF32,
    OptionF64,
    OptionU8,
    OptionU16,
    OptionU32,
    OptionU64,
    OptionUsize,
    OptionI8,
    OptionI16,
    OptionI32,
    OptionI64,
    OptionBool,
    /// `Vec<String>` — pair with `csv` or `repeat` for argv emission.
    VecString,
    /// Anything else; argv emission must use `Display` and descriptor must
    /// supply an explicit `kind = "..."` override.
    Other,
}

impl FieldType {
    fn is_option(&self) -> bool {
        matches!(
            self,
            Self::OptionString
                | Self::OptionF32
                | Self::OptionF64
                | Self::OptionU8
                | Self::OptionU16
                | Self::OptionU32
                | Self::OptionU64
                | Self::OptionUsize
                | Self::OptionI8
                | Self::OptionI16
                | Self::OptionI32
                | Self::OptionI64
                | Self::OptionBool
        )
    }

    fn is_string_like(&self) -> bool {
        matches!(self, Self::String | Self::OptionString)
    }

    fn is_bool(&self) -> bool {
        matches!(self, Self::Bool | Self::OptionBool)
    }

    fn is_int(&self) -> bool {
        matches!(
            self,
            Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::Usize
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::OptionU8
                | Self::OptionU16
                | Self::OptionU32
                | Self::OptionU64
                | Self::OptionUsize
                | Self::OptionI8
                | Self::OptionI16
                | Self::OptionI32
                | Self::OptionI64
        )
    }

    fn is_unsigned_int(&self) -> bool {
        matches!(
            self,
            Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::Usize
                | Self::OptionU8
                | Self::OptionU16
                | Self::OptionU32
                | Self::OptionU64
                | Self::OptionUsize
        )
    }

    fn is_f32(&self) -> bool {
        matches!(self, Self::F32 | Self::OptionF32)
    }

    fn is_float(&self) -> bool {
        matches!(
            self,
            Self::F32 | Self::F64 | Self::OptionF32 | Self::OptionF64
        )
    }
}

fn parse_field(field: &Field, sibling_fields: &HashSet<String>) -> syn::Result<ParsedField> {
    let name = field
        .ident
        .clone()
        .ok_or_else(|| syn::Error::new(field.span(), "JobSpec fields must be named"))?;
    let name_str = name.unraw().to_string();
    let ty = classify_type(&field.ty);
    let attrs = parse_field_attrs(&field.attrs)?;
    let cfg_attrs = field
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("cfg"))
        .cloned()
        .collect();
    let parsed = ParsedField {
        name,
        name_str,
        ty,
        attrs,
        cfg_attrs,
    };
    check_attr_consistency(&parsed, sibling_fields)?;
    Ok(parsed)
}

fn classify_type(ty: &Type) -> FieldType {
    let last = type_path_tail(ty);
    let inner = type_option_inner(ty).and_then(|t| type_path_tail(&t));
    let vec_inner = type_generic_inner_tail(ty, "Vec");

    match (last.as_deref(), inner.as_deref(), vec_inner.as_deref()) {
        (Some("String"), _, _) => FieldType::String,
        (Some("bool"), _, _) => FieldType::Bool,
        (Some("f32"), _, _) => FieldType::F32,
        (Some("f64"), _, _) => FieldType::F64,
        (Some("u8"), _, _) => FieldType::U8,
        (Some("u16"), _, _) => FieldType::U16,
        (Some("u32"), _, _) => FieldType::U32,
        (Some("u64"), _, _) => FieldType::U64,
        (Some("usize"), _, _) => FieldType::Usize,
        (Some("i8"), _, _) => FieldType::I8,
        (Some("i16"), _, _) => FieldType::I16,
        (Some("i32"), _, _) => FieldType::I32,
        (Some("i64"), _, _) => FieldType::I64,
        (Some("Vec"), _, Some("String")) => FieldType::VecString,
        (Some("Option"), Some("String"), _) => FieldType::OptionString,
        (Some("Option"), Some("f32"), _) => FieldType::OptionF32,
        (Some("Option"), Some("f64"), _) => FieldType::OptionF64,
        (Some("Option"), Some("u8"), _) => FieldType::OptionU8,
        (Some("Option"), Some("u16"), _) => FieldType::OptionU16,
        (Some("Option"), Some("u32"), _) => FieldType::OptionU32,
        (Some("Option"), Some("u64"), _) => FieldType::OptionU64,
        (Some("Option"), Some("usize"), _) => FieldType::OptionUsize,
        (Some("Option"), Some("i8"), _) => FieldType::OptionI8,
        (Some("Option"), Some("i16"), _) => FieldType::OptionI16,
        (Some("Option"), Some("i32"), _) => FieldType::OptionI32,
        (Some("Option"), Some("i64"), _) => FieldType::OptionI64,
        (Some("Option"), Some("bool"), _) => FieldType::OptionBool,
        _ => FieldType::Other,
    }
}

fn type_path_tail(ty: &Type) -> Option<String> {
    if let Type::Path(p) = ty {
        p.path.segments.last().map(|s| s.ident.to_string())
    } else {
        None
    }
}

fn type_option_inner(ty: &Type) -> Option<Type> {
    type_generic_inner(ty, "Option")
}

fn type_generic_inner_tail(ty: &Type, wrapper: &str) -> Option<String> {
    type_generic_inner(ty, wrapper).and_then(|t| type_path_tail(&t))
}

fn type_generic_inner(ty: &Type, wrapper: &str) -> Option<Type> {
    let Type::Path(p) = ty else { return None };
    let last = p.path.segments.last()?;
    if last.ident != wrapper {
        return None;
    }
    let syn::PathArguments::AngleBracketed(ab) = &last.arguments else {
        return None;
    };
    for arg in &ab.args {
        if let syn::GenericArgument::Type(t) = arg {
            return Some(t.clone());
        }
    }
    None
}

fn parse_field_attrs(attrs: &[Attribute]) -> syn::Result<FieldAttrs> {
    let mut out = FieldAttrs::default();

    for attr in attrs.iter().filter(|a| a.path().is_ident("job")) {
        attr.parse_nested_meta(|meta| {
            let path = &meta.path;
            if path.is_ident("label") {
                reject_duplicate(&meta, out.label.is_some())?;
                out.label = Some(parse_str_value(&meta)?);
            } else if path.is_ident("help") {
                reject_duplicate(&meta, out.help.is_some())?;
                out.help = Some(parse_str_value(&meta)?);
            } else if path.is_ident("group") {
                reject_duplicate(&meta, out.group.is_some())?;
                out.group = Some(parse_str_value(&meta)?);
            } else if path.is_ident("argv") {
                reject_duplicate(&meta, out.argv.is_some())?;
                let lit: LitStr = meta.value()?.parse()?;
                out.argv = Some((lit.value(), lit.span()));
            } else if path.is_ident("default") {
                reject_duplicate(&meta, out.default_str.is_some())?;
                let lit: LitStr = meta.value()?.parse()?;
                out.default_str = Some((lit.value(), lit.span()));
            } else if path.is_ident("default_int") {
                reject_duplicate(&meta, out.default_int.is_some())?;
                out.default_int = Some(parse_int_value(&meta)?);
            } else if path.is_ident("default_float") {
                reject_duplicate(&meta, out.default_float.is_some())?;
                out.default_float = Some(parse_float_value(&meta)?);
            } else if path.is_ident("default_bool") {
                reject_duplicate(&meta, out.default_bool.is_some())?;
                out.default_bool = Some(parse_bool_value(&meta)?);
            } else if path.is_ident("kind") {
                reject_duplicate(&meta, out.kind_override.is_some())?;
                let lit: LitStr = meta.value()?.parse()?;
                out.kind_override = Some((lit.value(), lit.span()));
            } else if path.is_ident("enum_options") {
                reject_duplicate(&meta, out.enum_options.is_some())?;
                let value = meta.value()?;
                let content;
                syn::bracketed!(content in value);
                let opts: Punctuated<LitStr, Token![,]> = Punctuated::parse_terminated(&content)?;
                out.enum_options = Some((opts.iter().map(|s| s.value()).collect(), path.span()));
            } else if path.is_ident("min") {
                reject_duplicate(&meta, out.min.is_some())?;
                out.min = Some(parse_bound_value(&meta)?);
            } else if path.is_ident("max") {
                reject_duplicate(&meta, out.max.is_some())?;
                out.max = Some(parse_bound_value(&meta)?);
            } else if path.is_ident("positional") {
                reject_duplicate(&meta, out.positional.is_some())?;
                out.positional = Some(path.span());
            } else if path.is_ident("flag") {
                reject_duplicate(&meta, out.flag.is_some())?;
                out.flag = Some(path.span());
            } else if path.is_ident("invert") {
                reject_duplicate(&meta, out.invert.is_some())?;
                out.invert = Some(path.span());
            } else if path.is_ident("repeat") {
                reject_duplicate(&meta, out.repeat.is_some())?;
                out.repeat = Some(path.span());
            } else if path.is_ident("valued") {
                reject_duplicate(&meta, out.valued.is_some())?;
                out.valued = Some(path.span());
            } else if path.is_ident("always") {
                reject_duplicate(&meta, out.always.is_some())?;
                out.always = Some(path.span());
            } else if path.is_ident("csv") {
                reject_duplicate(&meta, out.csv.is_some())?;
                out.csv = Some(path.span());
            } else if path.is_ident("required") {
                reject_duplicate(&meta, out.required.is_some())?;
                out.required = Some(path.span());
            } else if path.is_ident("skip_descriptor") {
                reject_duplicate(&meta, out.skip_descriptor.is_some())?;
                out.skip_descriptor = Some(path.span());
            } else if path.is_ident("skip_argv") {
                reject_duplicate(&meta, out.skip_argv)?;
                out.skip_argv = true;
            } else if path.is_ident("accepts") {
                reject_duplicate(&meta, out.accepts.is_some())?;
                out.accepts = Some(parse_str_value(&meta)?);
            } else if path.is_ident("widget") {
                reject_duplicate(&meta, out.widget.is_some())?;
                out.widget = Some(parse_str_value(&meta)?);
            } else if path.is_ident("visible_when") {
                reject_duplicate(&meta, out.visible_when.is_some())?;
                let lit: LitStr = meta.value()?.parse()?;
                out.visible_when = Some((lit.value(), lit.span()));
            } else {
                return Err(meta.error("unknown #[job(...)] key"));
            }
            Ok(())
        })?;
    }

    Ok(out)
}

fn parse_str_value(meta: &ParseNestedMeta<'_>) -> syn::Result<String> {
    let lit: LitStr = meta.value()?.parse()?;
    Ok(lit.value())
}

fn parse_int_value(meta: &ParseNestedMeta<'_>) -> syn::Result<(i64, Span)> {
    let expr: Expr = meta.value()?.parse()?;
    match expr_to_bound(&expr)? {
        Bound::Int(i) => i64::try_from(i)
            .map(|v| (v, expr.span()))
            .map_err(|_| syn::Error::new(expr.span(), "integer literal does not fit `i64`")),
        Bound::Float(_) => Err(syn::Error::new(expr.span(), "expected integer literal")),
    }
}

fn parse_float_value(meta: &ParseNestedMeta<'_>) -> syn::Result<(f64, Span)> {
    let expr: Expr = meta.value()?.parse()?;
    Ok((expr_to_bound(&expr)?.as_f64(), expr.span()))
}

fn parse_bound_value(meta: &ParseNestedMeta<'_>) -> syn::Result<(Bound, Span)> {
    let expr: Expr = meta.value()?.parse()?;
    Ok((expr_to_bound(&expr)?, expr.span()))
}

fn parse_bool_value(meta: &ParseNestedMeta<'_>) -> syn::Result<(bool, Span)> {
    let expr: Expr = meta.value()?.parse()?;
    if let Expr::Lit(ExprLit {
        lit: Lit::Bool(b), ..
    }) = &expr
    {
        Ok((b.value, expr.span()))
    } else {
        Err(syn::Error::new(expr.span(), "expected `true` or `false`"))
    }
}

/// A numeric literal, optionally negated. Float literals must be finite: a
/// literal like `1e999` overflows to infinity, which cannot be re-emitted as a
/// token.
fn expr_to_bound(expr: &Expr) -> syn::Result<Bound> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(i), ..
        }) => Ok(Bound::Int(i.base10_parse::<i128>()?)),
        Expr::Lit(ExprLit {
            lit: Lit::Float(f), ..
        }) => {
            let v = f.base10_parse::<f64>()?;
            if v.is_finite() {
                Ok(Bound::Float(v))
            } else {
                Err(syn::Error::new(f.span(), "float literal must be finite"))
            }
        }
        Expr::Unary(syn::ExprUnary {
            op: syn::UnOp::Neg(_),
            expr: inner,
            ..
        }) => match expr_to_bound(inner)? {
            Bound::Int(i) => Ok(Bound::Int(-i)),
            Bound::Float(f) => Ok(Bound::Float(-f)),
        },
        _ => Err(syn::Error::new(expr.span(), "expected numeric literal")),
    }
}

// ---------------------------------------------------------------------------
// Attribute / type consistency
// ---------------------------------------------------------------------------

/// Reject attribute combinations that would otherwise be accepted and then
/// silently do nothing.
fn check_attr_consistency(
    field: &ParsedField,
    sibling_fields: &HashSet<String>,
) -> syn::Result<()> {
    let a = &field.attrs;
    let ty = field.ty;
    let here = field.name.span();

    let defaults = [
        a.default_str.is_some(),
        a.default_int.is_some(),
        a.default_float.is_some(),
        a.default_bool.is_some(),
    ];
    if defaults.iter().filter(|d| **d).count() > 1 {
        return Err(syn::Error::new(
            here,
            "at most one of `default`, `default_int`, `default_float`, `default_bool` may be set",
        ));
    }

    // Validate `default*` against field type and declared bounds.
    if let Some((_, span)) = &a.default_str
        && !ty.is_string_like()
        && ty != FieldType::VecString
        && ty != FieldType::Other
    {
        return Err(syn::Error::new(
            *span,
            "`default` string literal may only be used on `String`, `Option<String>`, or `Vec<String>` fields",
        ));
    }
    if let Some((val, span)) = a.default_int {
        if !ty.is_int() {
            return Err(syn::Error::new(
                span,
                "`default_int` may only be applied to integer fields",
            ));
        }
        if ty.is_unsigned_int() && val < 0 {
            return Err(syn::Error::new(
                span,
                format!("`default_int = {val}` cannot be negative on an unsigned integer field"),
            ));
        }
        if let Some(lo) = int_bound(a.min)
            && val < lo
        {
            return Err(syn::Error::new(
                span,
                format!("`default_int = {val}` is below `min = {lo}`"),
            ));
        }
        if let Some(hi) = int_bound(a.max)
            && val > hi
        {
            return Err(syn::Error::new(
                span,
                format!("`default_int = {val}` is above `max = {hi}`"),
            ));
        }
    }
    if let Some((val, span)) = a.default_float {
        if !ty.is_float() {
            return Err(syn::Error::new(
                span,
                "`default_float` may only be applied to `f32` or `f64` fields",
            ));
        }
        if !val.is_finite() {
            return Err(syn::Error::new(span, "`default_float` must be finite"));
        }
        if let Some((lo, _)) = a.min {
            let below = if ty.is_f32() {
                (val as f32) < (lo.as_f64() as f32)
            } else {
                val < lo.as_f64()
            };
            if below {
                return Err(syn::Error::new(
                    span,
                    format!("`default_float = {val}` is below `min = {}`", lo.as_f64()),
                ));
            }
        }
        if let Some((hi, _)) = a.max {
            let above = if ty.is_f32() {
                (val as f32) > (hi.as_f64() as f32)
            } else {
                val > hi.as_f64()
            };
            if above {
                return Err(syn::Error::new(
                    span,
                    format!("`default_float = {val}` is above `max = {}`", hi.as_f64()),
                ));
            }
        }
    }
    if let Some((_, span)) = a.default_bool
        && !ty.is_bool()
    {
        return Err(syn::Error::new(
            span,
            "`default_bool` may only be applied to `bool` or `Option<bool>` fields",
        ));
    }

    // `skip_descriptor` cannot be combined with descriptor-only validation or UI metadata.
    if let Some(span) = a.skip_descriptor
        && (a.min.is_some()
            || a.max.is_some()
            || a.required.is_some()
            || a.enum_options.is_some()
            || a.visible_when.is_some())
    {
        return Err(syn::Error::new(
            span,
            "`skip_descriptor` cannot be combined with `min`, `max`, `required`, `enum_options`, or `visible_when`",
        ));
    }

    // Validate `argv` shape: long flag `--name` with no whitespace.
    if let Some((flag, span)) = &a.argv
        && (!flag.starts_with("--") || flag.len() <= 2 || flag.chars().any(char::is_whitespace))
    {
        return Err(syn::Error::new(
            *span,
            format!(
                "`argv` flag `{flag}` must start with `--`, have a name, and contain no whitespace"
            ),
        ));
    }

    // Validate sibling field references in `visible_when` where statically checkable.
    if let Some((expr, span)) = &a.visible_when {
        for ident in visible_when_field_refs(expr) {
            if !sibling_fields.contains(ident) {
                return Err(syn::Error::new(
                    *span,
                    format!("`visible_when` references unknown sibling field `{ident}`"),
                ));
            }
        }
    }

    // Argv style keys.
    if let Some(span) = a.positional {
        if !ty.is_string_like() {
            return Err(syn::Error::new(
                span,
                "`positional` may only be applied to `String` or `Option<String>` fields",
            ));
        }
        if a.argv.is_some()
            || a.flag.is_some()
            || a.invert.is_some()
            || a.csv.is_some()
            || a.repeat.is_some()
            || a.valued.is_some()
            || a.always.is_some()
            || a.skip_argv
        {
            return Err(syn::Error::new(
                span,
                "`positional` cannot be combined with `argv`, `flag`, `invert`, `csv`, `repeat`, \
                 `valued`, `always` or `skip_argv`",
            ));
        }
    }
    if let Some(span) = a.flag {
        if ty != FieldType::Bool {
            return Err(syn::Error::new(
                span,
                "`flag` may only be applied to `bool` fields",
            ));
        }
        if a.argv.is_none() {
            return Err(syn::Error::new(span, "`flag` needs `argv = \"...\"`"));
        }
        if a.csv.is_some() {
            return Err(syn::Error::new(span, "`flag` and `csv` cannot be combined"));
        }
    }
    if let Some(span) = a.repeat {
        if ty != FieldType::VecString {
            return Err(syn::Error::new(
                span,
                "`repeat` may only be applied to `Vec<String>` fields",
            ));
        }
        if a.argv.is_none() {
            return Err(syn::Error::new(span, "`repeat` needs `argv = \"...\"`"));
        }
        if a.csv.is_some() {
            return Err(syn::Error::new(
                span,
                "`repeat` and `csv` cannot be combined",
            ));
        }
    }
    if let Some(span) = a.valued {
        if ty != FieldType::Bool {
            return Err(syn::Error::new(
                span,
                "`valued` may only be applied to `bool` fields",
            ));
        }
        if a.argv.is_none() {
            return Err(syn::Error::new(span, "`valued` needs `argv = \"...\"`"));
        }
        if a.flag.is_some() || a.invert.is_some() || a.csv.is_some() {
            return Err(syn::Error::new(
                span,
                "`valued` cannot be combined with `flag`, `invert` or `csv`",
            ));
        }
    }
    if let Some(span) = a.always {
        if a.argv.is_none() {
            return Err(syn::Error::new(span, "`always` needs `argv = \"...\"`"));
        }
        if a.flag.is_some() || a.csv.is_some() || a.repeat.is_some() || ty.is_option() {
            return Err(syn::Error::new(
                span,
                "`always` cannot be combined with `flag`, `csv` or `repeat`, or applied to an \
                 `Option` field",
            ));
        }
    }
    if let Some(span) = a.invert
        && a.flag.is_none()
    {
        return Err(syn::Error::new(
            span,
            "`invert` only applies together with `flag`",
        ));
    }
    if let Some(span) = a.csv {
        if ty != FieldType::VecString {
            return Err(syn::Error::new(
                span,
                "`csv` may only be applied to `Vec<String>` fields",
            ));
        }
        if a.argv.is_none() {
            return Err(syn::Error::new(span, "`csv` needs `argv = \"...\"`"));
        }
    }
    if a.argv.is_some() && !a.skip_argv && a.flag.is_none() && a.valued.is_none() {
        if ty == FieldType::VecString && a.csv.is_none() && a.repeat.is_none() {
            return Err(syn::Error::new(
                here,
                "`Vec<String>` fields with `argv` must use `#[job(csv)]` or `#[job(repeat)]`",
            ));
        }
        if ty == FieldType::Bool {
            return Err(syn::Error::new(
                here,
                "bool fields with `argv` must use `#[job(flag)]`, `#[job(flag, invert)]` or \
                 `#[job(valued)]`",
            ));
        }
    }

    // Numeric bounds.
    for (key, bound) in [("min", a.min), ("max", a.max)] {
        let Some((bound, span)) = bound else { continue };
        if ty.is_float() {
            continue;
        }
        if ty.is_int() {
            if bound.as_whole_i64().is_none() {
                return Err(syn::Error::new(
                    span,
                    format!("`{key}` on an integer field must be a whole number that fits `i64`"),
                ));
            }
        } else {
            return Err(syn::Error::new(
                span,
                format!("`{key}` only applies to numeric fields"),
            ));
        }
    }
    if let (Some((lo, _)), Some((hi, span))) = (a.min, a.max)
        && lo.is_greater_than(hi)
    {
        return Err(syn::Error::new(span, "`max` is below `min`"));
    }

    // Kind override.
    if let Some((kind, span)) = &a.kind_override {
        match kind.as_str() {
            "text" | "toggle" | "model_picker" | "dataset_picker" | "path" | "read_only" => {}
            "number" if ty.is_float() => {}
            "number" => {
                return Err(syn::Error::new(
                    *span,
                    "kind = \"number\" needs an `f32` / `f64` field (or `Option` of one)",
                ));
            }
            "integer" if ty.is_int() => {}
            "integer" => {
                return Err(syn::Error::new(
                    *span,
                    "kind = \"integer\" needs an integer field (or `Option` of one)",
                ));
            }
            "enum" => {
                match &a.enum_options {
                    None => {
                        return Err(syn::Error::new(
                            *span,
                            "kind = \"enum\" requires `enum_options = [...]`",
                        ));
                    }
                    Some((opts, _)) if opts.is_empty() => {
                        return Err(syn::Error::new(
                            *span,
                            "`enum_options` must contain at least one option",
                        ));
                    }
                    Some(_) => {}
                }
                if !(ty.is_string_like() || ty.is_int()) {
                    return Err(syn::Error::new(
                        *span,
                        "kind = \"enum\" needs a `String`, `Option<String>`, or integer field",
                    ));
                }
                if ty.is_int()
                    && let Some((opts, _)) = &a.enum_options
                    && let Some(bad) = opts.iter().find(|o| o.parse::<i128>().is_err())
                {
                    return Err(syn::Error::new(
                        *span,
                        format!("enum option `{bad}` is not a valid integer"),
                    ));
                }
            }
            other => {
                return Err(syn::Error::new(
                    *span,
                    format!(
                        "unknown kind override `{other}`; expected one of text, toggle, number, \
                         integer, model_picker, dataset_picker, path, read_only, enum"
                    ),
                ));
            }
        }
    }
    if a.enum_options.is_some() && a.kind_override.as_ref().map(|(k, _)| k.as_str()) != Some("enum")
    {
        return Err(syn::Error::new(
            here,
            "`enum_options` only applies together with `kind = \"enum\"`",
        ));
    }

    // `required`.
    if let Some(span) = a.required
        && !(ty.is_string_like() || ty.is_option() || ty == FieldType::VecString)
    {
        return Err(syn::Error::new(
            span,
            "`required` is only supported on `String`, `Vec<String>` and `Option<_>` fields",
        ));
    }

    Ok(())
}

/// Extract statically checkable sibling field identifiers referenced in a
/// `visible_when` predicate expression (skipping `model.*` capabilities, quoted
/// literals, and boolean keywords).
fn visible_when_field_refs(expr: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for branch in split_top_level(expr, "||") {
        for part in split_top_level(branch, "&&") {
            let mut s = strip_outer_parens(part).trim();
            while let Some(rest) = s.strip_prefix('!') {
                s = strip_outer_parens(rest).trim();
            }
            let lhs = if let Some((l, _)) = s.split_once(" in ") {
                l.trim()
            } else if let Some((l, _)) = s.split_once("!=") {
                l.trim()
            } else if let Some((l, _)) = s.split_once("==") {
                l.trim()
            } else {
                s
            };
            if is_plain_field_ident(lhs) && !matches!(lhs, "true" | "false") {
                out.push(lhs);
            }
        }
    }
    out
}

fn is_plain_field_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn split_top_level<'a>(expr: &'a str, op: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let bytes = expr.as_bytes();
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q && (i == 0 || bytes[i - 1] != b'\\') {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            quote = Some(b);
            i += 1;
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && expr[i..].starts_with(op) {
            let seg = expr[start..i].trim();
            if !seg.is_empty() {
                out.push(seg);
            }
            i += op.len();
            start = i;
            continue;
        }
        i += 1;
    }
    let tail = expr[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn strip_outer_parens(expr: &str) -> &str {
    let trimmed = expr.trim();
    if !(trimmed.starts_with('(') && trimmed.ends_with(')')) {
        return trimmed;
    }
    let bytes = trimmed.as_bytes();
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = quote {
            if b == q && (i == 0 || bytes[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            quote = Some(b);
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 && i + 1 < bytes.len() {
                return trimmed;
            }
        }
    }
    trimmed[1..trimmed.len() - 1].trim()
}

// ---------------------------------------------------------------------------
// Descriptor emission
// ---------------------------------------------------------------------------

fn emit_descriptor(field: &ParsedField) -> syn::Result<TokenStream2> {
    let attrs = &field.attrs;
    let name_str = &field.name_str;

    let label = attrs.label.clone().ok_or_else(|| {
        syn::Error::new(
            field.name.span(),
            format!("field `{name_str}` needs `#[job(label = \"...\")]`"),
        )
    })?;
    let group = attrs.group.clone().ok_or_else(|| {
        syn::Error::new(
            field.name.span(),
            format!("field `{name_str}` needs `#[job(group = \"...\")]`"),
        )
    })?;

    let help_lit = match &attrs.help {
        Some(s) => quote! { ::std::option::Option::Some(#s) },
        None => quote! { ::std::option::Option::None },
    };
    let argv_lit = match &attrs.argv {
        Some((s, _)) => quote! { ::std::option::Option::Some(#s) },
        None => quote! { ::std::option::Option::None },
    };
    let accepts_lit = match &attrs.accepts {
        Some(s) => quote! { ::std::option::Option::Some(#s) },
        None => quote! { ::std::option::Option::None },
    };
    let widget_lit = match &attrs.widget {
        Some(s) => quote! { ::std::option::Option::Some(#s) },
        None => quote! { ::std::option::Option::None },
    };
    let visible_when_lit = match &attrs.visible_when {
        Some((s, _)) => quote! { ::std::option::Option::Some(#s) },
        None => quote! { ::std::option::Option::None },
    };

    let kind_tokens = emit_field_kind(field)?;
    let default_tokens = emit_default_value(field);
    let argv_optional = attrs.always.is_none();
    let required = attrs.required.is_some();
    let shape = if field.ty == FieldType::VecString {
        quote! { ::pmetal_core::FieldShape::List }
    } else if field.ty.is_option() {
        quote! { ::pmetal_core::FieldShape::Optional }
    } else {
        quote! { ::pmetal_core::FieldShape::Scalar }
    };

    Ok(quote! {
        ::pmetal_core::FieldDescriptor {
            name: #name_str,
            label: #label,
            help: #help_lit,
            group: #group,
            kind: #kind_tokens,
            default: #default_tokens,
            required: #required,
            argv: #argv_lit,
            argv_optional: #argv_optional,
            shape: #shape,
            accepts: #accepts_lit,
            widget: #widget_lit,
            visible_when: #visible_when_lit,
        }
    })
}

fn emit_field_kind(field: &ParsedField) -> syn::Result<TokenStream2> {
    let attrs = &field.attrs;
    if let Some((k, _)) = &attrs.kind_override {
        // `check_attr_consistency` has already rejected unknown names and
        // type mismatches.
        return Ok(match k.as_str() {
            "text" => quote! { ::pmetal_core::FieldKind::Text },
            "toggle" => quote! { ::pmetal_core::FieldKind::Toggle },
            "model_picker" => quote! { ::pmetal_core::FieldKind::ModelPicker },
            "dataset_picker" => quote! { ::pmetal_core::FieldKind::DatasetPicker },
            "path" => quote! { ::pmetal_core::FieldKind::Path },
            "read_only" => quote! { ::pmetal_core::FieldKind::ReadOnly },
            "enum" => {
                let opts = attrs.enum_options.iter().flat_map(|(v, _)| v.iter());
                quote! {
                    ::pmetal_core::FieldKind::Enum {
                        options: &[#(#opts),*],
                    }
                }
            }
            "number" => emit_number_kind(field),
            "integer" => emit_integer_kind(field),
            other => unreachable!("kind override `{other}` passed validation"),
        });
    }

    if field.ty.is_string_like() || field.ty == FieldType::VecString {
        Ok(quote! { ::pmetal_core::FieldKind::Text })
    } else if field.ty.is_bool() {
        Ok(quote! { ::pmetal_core::FieldKind::Toggle })
    } else if field.ty.is_float() {
        Ok(emit_number_kind(field))
    } else if field.ty.is_int() {
        Ok(emit_integer_kind(field))
    } else {
        Err(syn::Error::new(
            field.name.span(),
            "could not infer FieldKind; add `#[job(kind = \"...\")]` override",
        ))
    }
}

fn emit_number_kind(field: &ParsedField) -> TokenStream2 {
    let (default_min, default_max) = if field.ty.is_f32() {
        (f32::MIN as f64, f32::MAX as f64)
    } else {
        (f64::MIN, f64::MAX)
    };
    let min = field.attrs.min.map_or(default_min, |(b, _)| b.as_f64());
    let max = field.attrs.max.map_or(default_max, |(b, _)| b.as_f64());
    quote! {
        ::pmetal_core::FieldKind::Number { min: #min, max: #max }
    }
}

fn emit_integer_kind(field: &ParsedField) -> TokenStream2 {
    let (default_min, default_max) = int_descriptor_bounds(field.ty);
    let min = int_bound(field.attrs.min).unwrap_or(default_min);
    let max = int_bound(field.attrs.max).unwrap_or(default_max);
    quote! {
        ::pmetal_core::FieldKind::Integer { min: #min, max: #max }
    }
}

/// A validated integer bound; `check_attr_consistency` guarantees it is whole
/// and fits `i64` for every integer field.
fn int_bound(bound: Option<(Bound, Span)>) -> Option<i64> {
    bound.and_then(|(b, _)| b.as_whole_i64())
}

fn int_descriptor_bounds(ty: FieldType) -> (i64, i64) {
    match ty {
        FieldType::I8 | FieldType::OptionI8 => (i8::MIN as i64, i8::MAX as i64),
        FieldType::I16 | FieldType::OptionI16 => (i16::MIN as i64, i16::MAX as i64),
        FieldType::I32 | FieldType::OptionI32 => (i32::MIN as i64, i32::MAX as i64),
        FieldType::I64 | FieldType::OptionI64 => (i64::MIN, i64::MAX),
        FieldType::U8 | FieldType::OptionU8 => (0, u8::MAX as i64),
        FieldType::U16 | FieldType::OptionU16 => (0, u16::MAX as i64),
        FieldType::U32 | FieldType::OptionU32 => (0, u32::MAX as i64),
        FieldType::U64 | FieldType::OptionU64 | FieldType::Usize | FieldType::OptionUsize => {
            (0, i64::MAX)
        }
        _ => (0, i64::MAX),
    }
}

fn emit_default_value(field: &ParsedField) -> TokenStream2 {
    let attrs = &field.attrs;
    if let Some((s, _)) = &attrs.default_str {
        quote! { ::pmetal_core::DefaultValue::Str(#s) }
    } else if let Some((i, _)) = attrs.default_int {
        quote! { ::pmetal_core::DefaultValue::Int(#i) }
    } else if let Some((f, _)) = attrs.default_float {
        quote! { ::pmetal_core::DefaultValue::Float(#f) }
    } else if let Some((b, _)) = attrs.default_bool {
        quote! { ::pmetal_core::DefaultValue::Bool(#b) }
    } else {
        quote! { ::pmetal_core::DefaultValue::None }
    }
}

// ---------------------------------------------------------------------------
// to_argv emission
// ---------------------------------------------------------------------------

/// Emit the `to_argv` statements for a positional argument field.
fn emit_positional_argv(field: &ParsedField) -> TokenStream2 {
    let name = &field.name;
    if matches!(field.ty, FieldType::OptionString) {
        quote! {
            if let ::std::option::Option::Some(v) = &self.#name {
                if !v.is_empty() {
                    args.push(::std::clone::Clone::clone(v));
                }
            }
        }
    } else {
        quote! {
            if !self.#name.is_empty() {
                args.push(::std::clone::Clone::clone(&self.#name));
            }
        }
    }
}

/// Emit the `to_argv` statements for a field that has an `argv` flag, plus
/// whether the generated snippet references `default`.
fn emit_argv(field: &ParsedField) -> (TokenStream2, bool) {
    let attrs = &field.attrs;
    let name = &field.name;
    let argv = attrs
        .argv
        .as_ref()
        .map(|(s, _)| s)
        .expect("argv presence is filtered by caller");

    // Bool flags.
    if attrs.flag.is_some() {
        let test = if attrs.invert.is_some() {
            quote! { !self.#name }
        } else {
            quote! { self.#name }
        };
        return (
            quote! {
                if #test {
                    args.push(::std::string::ToString::to_string(#argv));
                }
            },
            false,
        );
    }

    // A setting is passed when it differs from the default, or always if the
    // field says it must be stated.
    let uses_default = attrs.always.is_none();
    let differs = if attrs.always.is_some() {
        quote! { true }
    } else {
        quote! { self.#name != default.#name }
    };

    // Emit `--flag=val` when `val` starts with `-` so clap never misparses a
    // negative number or hyphen-prefixed string as another flag.
    let push_kv = |val_expr: TokenStream2| {
        quote! {
            let __val: ::std::string::String = #val_expr;
            if __val.starts_with('-') {
                args.push(::std::format!("{}={}", #argv, __val));
            } else {
                args.push(::std::string::ToString::to_string(#argv));
                args.push(__val);
            }
        }
    };

    // Bool that takes `true` / `false`, so a default of true can be turned off.
    if attrs.valued.is_some() {
        return (
            quote! {
                if #differs {
                    args.push(::std::string::ToString::to_string(#argv));
                    args.push(::std::string::ToString::to_string(&self.#name));
                }
            },
            uses_default,
        );
    }

    // Repeated flag, one occurrence per item.
    if attrs.repeat.is_some() {
        let body = push_kv(quote! { ::std::clone::Clone::clone(item) });
        return (
            quote! {
                for item in &self.#name {
                    #body
                }
            },
            false,
        );
    }

    // Csv vec
    if attrs.csv.is_some() {
        let body = push_kv(quote! { self.#name.join(",") });
        return (
            quote! {
                if !self.#name.is_empty() {
                    #body
                }
            },
            false,
        );
    }

    // Option<T>: emit only when `Some` AND different from `default`.
    if field.ty.is_option() {
        let push_value = if matches!(field.ty, FieldType::OptionString) {
            quote! { ::std::clone::Clone::clone(v) }
        } else {
            quote! { ::std::string::ToString::to_string(v) }
        };
        let body = push_kv(push_value);
        return (
            quote! {
                if let ::std::option::Option::Some(v) = &self.#name {
                    if #differs {
                        #body
                    }
                }
            },
            uses_default,
        );
    }

    // Plain string
    if field.ty.is_string_like() {
        let body = push_kv(quote! { ::std::clone::Clone::clone(&self.#name) });
        return (
            quote! {
                if !self.#name.is_empty() && #differs {
                    #body
                }
            },
            uses_default,
        );
    }

    // Plain numeric (or any `Display` type with an explicit kind override).
    let body = push_kv(quote! { ::std::string::ToString::to_string(&self.#name) });
    (
        quote! {
            if #differs {
                #body
            }
        },
        uses_default,
    )
}

// ---------------------------------------------------------------------------
// validate emission
// ---------------------------------------------------------------------------

fn field_error(name_str: &str, message: TokenStream2) -> TokenStream2 {
    quote! {
        errs.push(::pmetal_core::FieldError::new(#name_str, #message));
    }
}

fn emit_validate(field: &ParsedField) -> TokenStream2 {
    let attrs = &field.attrs;
    let name = &field.name;
    let name_str = &field.name_str;
    let mut checks = Vec::<TokenStream2>::new();

    if attrs.required.is_some() {
        let missing = match field.ty {
            FieldType::String | FieldType::VecString => quote! { self.#name.is_empty() },
            FieldType::OptionString => {
                quote! { self.#name.as_ref().is_none_or(|s| s.is_empty()) }
            }
            _ => quote! { self.#name.is_none() },
        };
        let err = field_error(name_str, quote! { "required" });
        checks.push(quote! {
            if #missing {
                #err
            }
        });
    }

    if attrs.positional.is_some() {
        let err = field_error(
            name_str,
            quote! { "positional argument must not start with '-'" },
        );
        if matches!(field.ty, FieldType::OptionString) {
            checks.push(quote! {
                if let ::std::option::Option::Some(v) = &self.#name {
                    if v.starts_with('-') {
                        #err
                    }
                }
            });
        } else {
            checks.push(quote! {
                if self.#name.starts_with('-') {
                    #err
                }
            });
        }
    }

    // Numeric range validation. Compare `f32` in `f32` so exact `f32` boundary
    // literals (like `0.01_f32`) are not falsely rejected by `f64` widening.
    if field.ty.is_float() {
        let value_expr = if field.ty.is_option() {
            quote! { self.#name }
        } else {
            quote! { ::std::option::Option::Some(self.#name) }
        };
        let not_finite = field_error(name_str, quote! { "must be a finite number" });
        let (finite_check, min_check, max_check) = if field.ty.is_f32() {
            let min_c = attrs.min.map(|(b, _)| {
                let m = b.as_f64();
                let err = field_error(name_str, quote! { ::std::format!("must be ≥ {}", #m) });
                quote! { if v < (#m as f32) { #err } }
            });
            let max_c = attrs.max.map(|(b, _)| {
                let m = b.as_f64();
                let err = field_error(name_str, quote! { ::std::format!("must be ≤ {}", #m) });
                quote! { if v > (#m as f32) { #err } }
            });
            (quote! { !v.is_finite() }, min_c, max_c)
        } else {
            let min_c = attrs.min.map(|(b, _)| {
                let m = b.as_f64();
                let err = field_error(name_str, quote! { ::std::format!("must be ≥ {}", #m) });
                quote! { if (v as f64) < #m { #err } }
            });
            let max_c = attrs.max.map(|(b, _)| {
                let m = b.as_f64();
                let err = field_error(name_str, quote! { ::std::format!("must be ≤ {}", #m) });
                quote! { if (v as f64) > #m { #err } }
            });
            (quote! { !(v as f64).is_finite() }, min_c, max_c)
        };
        checks.push(quote! {
            if let ::std::option::Option::Some(v) = #value_expr {
                if #finite_check {
                    #not_finite
                } else {
                    #min_check
                    #max_check
                }
            }
        });
    } else if field.ty.is_int() && (attrs.min.is_some() || attrs.max.is_some()) {
        let value_expr = if field.ty.is_option() {
            quote! { self.#name }
        } else {
            quote! { ::std::option::Option::Some(self.#name) }
        };
        let min_check = int_bound(attrs.min).map(|m| {
            let m = i128::from(m);
            let err = field_error(name_str, quote! { ::std::format!("must be ≥ {}", #m) });
            quote! { if (v as i128) < #m { #err } }
        });
        let max_check = int_bound(attrs.max).map(|m| {
            let m = i128::from(m);
            let err = field_error(name_str, quote! { ::std::format!("must be ≤ {}", #m) });
            quote! { if (v as i128) > #m { #err } }
        });
        checks.push(quote! {
            if let ::std::option::Option::Some(v) = #value_expr {
                #min_check
                #max_check
            }
        });
    }

    // Enum option check
    if attrs.kind_override.as_ref().map(|(k, _)| k.as_str()) == Some("enum")
        && let Some((opts, _)) = &attrs.enum_options
    {
        let opts_arr = opts.iter();
        let opts_join = opts.join(", ");
        let err = field_error(
            name_str,
            quote! { ::std::format!("must be one of: {}", #opts_join) },
        );
        if field.ty.is_int() {
            if field.ty.is_option() {
                checks.push(quote! {
                    const ALLOWED: &[&str] = &[#(#opts_arr),*];
                    if let ::std::option::Option::Some(v) = self.#name {
                        let v_str = ::std::string::ToString::to_string(&v);
                        if !ALLOWED.contains(&v_str.as_str()) {
                            #err
                        }
                    }
                });
            } else {
                checks.push(quote! {
                    const ALLOWED: &[&str] = &[#(#opts_arr),*];
                    let v_str = ::std::string::ToString::to_string(&self.#name);
                    if !ALLOWED.contains(&v_str.as_str()) {
                        #err
                    }
                });
            }
        } else {
            let allow_empty = matches!(field.ty, FieldType::OptionString);
            let value_expr = if allow_empty {
                quote! { self.#name.as_deref() }
            } else {
                quote! { ::std::option::Option::Some(self.#name.as_str()) }
            };
            checks.push(if allow_empty {
                quote! {
                    const ALLOWED: &[&str] = &[#(#opts_arr),*];
                    if let ::std::option::Option::Some(v) = #value_expr {
                        if !v.is_empty() && !ALLOWED.contains(&v) {
                            #err
                        }
                    }
                }
            } else {
                quote! {
                    const ALLOWED: &[&str] = &[#(#opts_arr),*];
                    if let ::std::option::Option::Some(v) = #value_expr {
                        if !ALLOWED.contains(&v) {
                            #err
                        }
                    }
                }
            });
        }
    }

    // Block-scope each field's checks so locals (`ALLOWED`, `v`) don't collide.
    quote! {
        {
            #(#checks)*
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(src: &str) -> Type {
        syn::parse_str(src).expect("valid type")
    }

    /// Expand a struct source: the expansion text, or all error messages.
    fn expand_src(src: &str) -> Result<String, String> {
        let input: DeriveInput = syn::parse_str(src).expect("valid item");
        expand(&input).map(|t| t.to_string()).map_err(|e| {
            e.into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join(" | ")
        })
    }

    fn expect_err(src: &str, needle: &str) {
        match expand_src(src) {
            Ok(_) => panic!("expected an error containing {needle:?}, but it expanded"),
            Err(msg) => assert!(msg.contains(needle), "error {msg:?} lacks {needle:?}"),
        }
    }

    const SPEC: &str = r#"#[spec(kind = "Train", subcommand = "t")]"#;
    const LG: &str = r#"label = "L", group = "G""#;

    fn with_field(attrs: &str, ty: &str) -> String {
        format!("{SPEC} struct S {{ #[job({attrs})] f: {ty} }}")
    }

    #[test]
    fn the_event_log_and_the_output_fields_are_part_of_the_impl() {
        let plain = expand_src(&format!(
            "{SPEC} struct S {{ #[job(skip_descriptor)] f: u8 }}"
        ))
        .expect("expands");
        assert!(plain.contains("REPORTS_EVENTS : bool = false"), "{plain}");
        assert!(
            plain.contains("OUTPUT_FIELD : :: std :: option :: Option < & 'static str > = :: std :: option :: Option :: None"),
            "{plain}"
        );

        let src = r#"#[spec(kind = "Train", subcommand = "t", events)]
            struct S {
                #[job(label = "O", group = "G", argv = "--output")] out: String,
                #[job(skip_descriptor, argv = "--log-metrics")] m: Option<String>,
            }"#;
        let out = expand_src(src).expect("expands");
        assert!(out.contains("REPORTS_EVENTS : bool = true"), "{out}");
        assert!(out.contains("Option :: Some (\"out\")"), "{out}");
        assert!(out.contains("Option :: Some (\"m\")"), "{out}");

        expect_err(
            r#"#[spec(kind = "Train", subcommand = "t", events, events)] struct S { #[job(skip_descriptor)] f: u8 }"#,
            "more than once",
        );
    }

    #[test]
    fn vec_classification_requires_string_inner_type() {
        assert_eq!(classify_type(&ty("Vec<String>")), FieldType::VecString);
        assert_eq!(
            classify_type(&ty("std::vec::Vec<String>")),
            FieldType::VecString
        );
        assert_eq!(classify_type(&ty("Vec<u32>")), FieldType::Other);
    }

    #[test]
    fn signed_integer_descriptors_keep_signed_minimums() {
        assert_eq!(
            int_descriptor_bounds(FieldType::I32),
            (i32::MIN as i64, i32::MAX as i64)
        );
        assert_eq!(
            int_descriptor_bounds(FieldType::OptionI64),
            (i64::MIN, i64::MAX)
        );
        assert_eq!(int_descriptor_bounds(FieldType::U16), (0, u16::MAX as i64));
    }

    #[test]
    fn f32_bounds_and_validation_use_f32_semantics() {
        let out = expand_src(&with_field(
            &format!(r#"{LG}, min = 0.01, max = 1.0"#),
            "f32",
        ))
        .expect("expands");
        assert!(out.contains("v < (0.01f64 as f32)"), "{out}");
        assert!(out.contains("v > (1f64 as f32)"), "{out}");
        assert!(out.contains("! v . is_finite ()"), "{out}");

        let unbounded = expand_src(&with_field(LG, "f32")).expect("expands");
        assert!(
            unbounded.contains("min : - 34028234663852886"),
            "{unbounded}"
        );
        assert!(unbounded.contains("max : 34028234663852886"), "{unbounded}");
    }

    #[test]
    fn invalid_job_kind_text_is_an_error_not_a_panic() {
        // `format_ident!` panics on text that is not an identifier.
        for bad in ["Train Job", "", "1Train", "Tr-ain"] {
            let src = format!(
                r#"#[spec(kind = "{bad}", subcommand = "t")] struct S {{ #[job({LG})] f: String }}"#
            );
            expect_err(&src, "is not a `JobKind` variant name");
        }
    }

    #[test]
    fn non_finite_float_literals_are_rejected() {
        expect_err(&with_field(&format!("{LG}, max = 1e999"), "f64"), "finite");
    }

    #[test]
    fn duplicate_keys_are_rejected() {
        expect_err(
            &with_field(r#"label = "A", label = "B", group = "G""#, "String"),
            "`label` is set more than once",
        );
        expect_err(
            &format!(
                r#"#[spec(kind = "Train", kind = "Eval", subcommand = "t")] struct S {{ #[job({LG})] f: String }}"#
            ),
            "`kind` is set more than once",
        );
    }

    #[test]
    fn silently_inert_attribute_combinations_are_rejected() {
        let l = LG;
        expect_err(
            &with_field(&format!(r#"{l}, argv = "--f", invert"#), "bool"),
            "`invert` only applies together with `flag`",
        );
        expect_err(
            &with_field(&format!("{l}, flag"), "bool"),
            "`flag` needs `argv",
        );
        expect_err(
            &with_field(&format!(r#"{l}, argv = "--f", flag"#), "Option<bool>"),
            "`flag` may only be applied to `bool`",
        );
        expect_err(
            &with_field(&format!(r#"{l}, argv = "--f""#), "Vec<String>"),
            "must use `#[job(csv)]`",
        );
        expect_err(&with_field(&format!("{l}, min = 1"), "String"), "numeric");
        expect_err(
            &with_field(&format!(r#"{l}, enum_options = ["a"]"#), "String"),
            "only applies together with `kind = \"enum\"`",
        );
        expect_err(
            &with_field(
                &format!(r#"{l}, kind = "enum", enum_options = ["a"]"#),
                "u32",
            ),
            "is not a valid integer",
        );
        expect_err(
            &with_field(
                &format!(r#"{l}, kind = "enum", enum_options = ["a"]"#),
                "bool",
            ),
            "needs a `String`",
        );
        expect_err(
            &with_field(&format!(r#"{l}, default = "a", default_int = 1"#), "String"),
            "at most one of",
        );
        expect_err(&with_field(&format!("{l}, required"), "u32"), "`required`");
        expect_err(
            &with_field(&format!("{l}, min = 3, max = 1"), "u32"),
            "`max` is below `min`",
        );
        expect_err(
            &with_field(&format!("{l}, min = 0.5"), "u32"),
            "whole number",
        );
        expect_err(
            &with_field(&format!(r#"{l}, kind = "number""#), "String"),
            "needs an `f32`",
        );
        expect_err(
            &with_field(&format!(r#"{l}, kind = "nope""#), "String"),
            "unknown kind override",
        );
        expect_err(
            &with_field(&format!(r#"{l}, repeat, argv = "--r""#), "String"),
            "`repeat` may only be applied to `Vec<String>` fields",
        );
        expect_err(
            &with_field(&format!("{l}, repeat"), "Vec<String>"),
            "`repeat` needs `argv",
        );
        expect_err(
            &with_field(&format!(r#"{l}, repeat, csv, argv = "--r""#), "Vec<String>"),
            "`repeat` and `csv` cannot be combined",
        );
        expect_err(
            &with_field(&format!(r#"{l}, valued, argv = "--v""#), "String"),
            "`valued` may only be applied to `bool` fields",
        );
        expect_err(
            &with_field(&format!("{l}, valued"), "bool"),
            "`valued` needs `argv",
        );
        expect_err(
            &with_field(&format!(r#"{l}, valued, flag, argv = "--v""#), "bool"),
            "`valued` cannot be combined",
        );
        expect_err(
            &with_field(&format!("{l}, always"), "String"),
            "`always` needs `argv",
        );
        expect_err(
            &with_field(&format!(r#"{l}, always, argv = "--a""#), "Option<String>"),
            "`always` cannot be combined",
        );
        expect_err(
            &format!(
                r#"#[spec(kind = "Train", subcommand = "t", verb = "bad verb")] struct S {{ #[job({LG})] f: String }}"#
            ),
            "no whitespace",
        );
        expect_err(
            &format!(
                r#"#[spec(kind = "Train", subcommand = "t", verb = "--flag")] struct S {{ #[job({LG})] f: String }}"#
            ),
            "must not start with `-`",
        );
        expect_err(
            &with_field(&format!("{l}, positional"), "u32"),
            "`positional` may only be applied to `String`",
        );
        expect_err(
            &with_field(&format!(r#"{l}, positional, argv = "--p""#), "String"),
            "`positional` cannot be combined",
        );
    }

    #[test]
    fn new_consistency_checks_reject_bad_defaults_argv_skip_and_visible_when() {
        let l = LG;
        expect_err(
            &with_field(&format!(r#"{l}, default = "2""#), "usize"),
            "`default` string literal",
        );
        expect_err(
            &with_field(&format!("{l}, default_int = 1"), "String"),
            "`default_int` may only be applied",
        );
        expect_err(
            &with_field(&format!("{l}, default_int = -1"), "u32"),
            "cannot be negative",
        );
        expect_err(
            &with_field(&format!("{l}, min = 2, max = 5, default_int = 1"), "u32"),
            "below `min = 2`",
        );
        expect_err(
            &with_field(&format!("{l}, min = 2, max = 5, default_int = 9"), "u32"),
            "above `max = 5`",
        );
        expect_err(
            &with_field(&format!("{l}, default_float = 1.0"), "u32"),
            "`default_float` may only be applied",
        );
        expect_err(
            &with_field(
                &format!("{l}, min = 0.0, max = 1.0, default_float = 2.0"),
                "f32",
            ),
            "above `max = 1`",
        );
        expect_err(
            &with_field(&format!("{l}, default_bool = true"), "String"),
            "`default_bool` may only be applied",
        );
        expect_err(
            &with_field("skip_descriptor, required", "Option<String>"),
            "`skip_descriptor` cannot be combined",
        );
        expect_err(
            &with_field("skip_descriptor, min = 1", "u32"),
            "`skip_descriptor` cannot be combined",
        );
        expect_err(
            &with_field(r#"skip_descriptor, visible_when = "f == 1""#, "u32"),
            "`skip_descriptor` cannot be combined",
        );
        expect_err(
            &with_field(&format!(r#"{l}, argv = "-f""#), "String"),
            "must start with `--`",
        );
        expect_err(
            &with_field(&format!(r#"{l}, argv = "--bad flag""#), "String"),
            "no whitespace",
        );
        expect_err(
            &with_field(
                &format!(r#"{l}, visible_when = "missing == true""#),
                "String",
            ),
            "unknown sibling field `missing`",
        );
        // `model.*` capabilities and existing siblings pass.
        let src = format!(
            r#"{SPEC} struct S {{
                #[job({l})] flag: bool,
                #[job({l}, visible_when = "model.moe && flag == true")] other: String,
            }}"#
        );
        assert!(expand_src(&src).is_ok());
    }

    #[test]
    fn cfg_attributes_and_oncelock_default_cache_are_emitted() {
        let src = format!(
            r#"{SPEC} struct S {{
                #[cfg(feature = "extra")]
                #[job({LG}, argv = "--extra")] extra: String,
                #[job({LG}, argv = "--flag", flag)] f: bool,
            }}"#
        );
        let out = expand_src(&src).expect("expands");
        assert!(out.contains("OnceLock"), "{out}");
        assert!(out.contains("# [cfg (feature = \"extra\")]"), "{out}");
        let flags_only = format!(
            r#"{SPEC} struct S {{
                #[job({LG}, argv = "--flag", flag)] f: bool,
            }}"#
        );
        let out_flags = expand_src(&flags_only).expect("expands");
        assert!(!out_flags.contains("OnceLock"), "{out_flags}");
        assert!(!out_flags.contains("Default :: default"), "{out_flags}");
    }

    #[test]
    fn verb_and_positional_emit_before_flags_and_stay_out_of_argv_flags() {
        let src = r#"#[spec(kind = "Train", subcommand = "ollama", verb = "modelfile")]
            struct S {
                #[job(label = "Base", group = "G", argv = "--base")] base: String,
                #[job(label = "Target", group = "G", positional)] target: String,
                #[job(label = "Extra", group = "G", positional)] extra: Option<String>,
            }"#;
        let out = expand_src(src).expect("expands");
        assert!(out.contains(r#""modelfile""#), "{out}");
        assert!(
            out.contains("fn argv_flags () -> & 'static [& 'static str] { & [\"--base\"] }"),
            "{out}"
        );
        let to_argv = &out[out.find("fn to_argv").expect("to_argv fn")..];
        let verb_at = to_argv.find(r#""modelfile""#).expect("verb push");
        let pos_at = to_argv.find("self . target").expect("positional push");
        let flag_at = to_argv.find(r#""--base""#).expect("flag push");
        assert!(verb_at < pos_at && pos_at < flag_at, "{to_argv}");
        assert!(
            !to_argv.contains("self . target != default . target"),
            "non-empty String positionals must emit unconditionally: {to_argv}"
        );
        let validate = &out[out.find("fn validate_descriptors").expect("validate fn")..];
        assert!(
            validate.contains("self . target . starts_with ('-')"),
            "positional validation must reject leading '-': {validate}"
        );
        assert!(
            validate.contains("v . starts_with ('-')"),
            "optional positional validation must reject leading '-': {validate}"
        );
    }

    #[test]
    fn duplicate_argv_flags_are_rejected() {
        let src = format!(
            r#"{SPEC} struct S {{
                #[job({LG}, argv = "--dup")] a: String,
                #[job({LG}, argv = "--dup")] b: String,
            }}"#
        );
        expect_err(&src, "duplicate argv flag `--dup`");
    }

    #[test]
    fn every_problem_in_a_struct_is_reported_at_once() {
        let src = format!(
            r#"{SPEC} struct S {{
                #[job({LG}, min = 1)] a: String,
                #[job({LG}, invert)] b: bool,
            }}"#
        );
        let msg = expand_src(&src).unwrap_err();
        assert!(msg.contains("numeric") && msg.contains("`invert`"), "{msg}");
    }

    #[test]
    fn integer_bounds_keep_full_i64_precision() {
        // 2^53 + 1 is not representable as f64.
        let out = expand_src(&with_field(&format!("{LG}, max = 9007199254740993"), "i64"))
            .expect("expands");
        assert!(out.contains("9007199254740993"), "{out}");
    }

    #[test]
    fn rejects_non_struct_and_tuple_inputs() {
        expect_err(&format!("{SPEC} enum E {{ A }}"), "only supports structs");
        expect_err(&format!("{SPEC} struct T(String);"), "named fields");
    }

    #[test]
    fn generics_are_carried_onto_the_impl() {
        let src = format!("{SPEC} struct G<T> where T: Clone {{ #[job(skip_descriptor)] f: T }}");
        let out = expand_src(&src).expect("expands");
        assert!(
            out.contains("impl < T > :: pmetal_core :: JobFields for G < T > where T : Clone"),
            "{out}"
        );
    }
}
