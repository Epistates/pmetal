//! Implementation of `#[derive(ConfigBuilder)]`.

use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{Attribute, Data, DeriveInput, Fields, Type, ext::IdentExt};

fn option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(tp) = ty else { return None };
    let seg = tp.path.segments.last()?;
    if seg.ident != "Option" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &seg.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first()? {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

fn is_string_or_pathbuf(ty: &Type) -> bool {
    let Type::Path(tp) = ty else { return false };
    let Some(seg) = tp.path.segments.last() else {
        return false;
    };
    if !matches!(seg.arguments, syn::PathArguments::None) {
        return false;
    }
    seg.ident == "String" || seg.ident == "PathBuf"
}

pub(crate) fn expand(input: &DeriveInput) -> Result<TokenStream2, Vec<syn::Error>> {
    let Data::Struct(data) = &input.data else {
        return Err(vec![syn::Error::new(
            input.ident.span(),
            "#[derive(ConfigBuilder)] only supports structs",
        )]);
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(vec![syn::Error::new(
            input.ident.span(),
            "#[derive(ConfigBuilder)] requires a struct with named fields",
        )]);
    };

    let vis = &input.vis;
    let ident = &input.ident;
    let builder_ident = quote::format_ident!("{}Builder", ident);
    let generics = &input.generics;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let builder_doc = format!("Fluent builder for [`{ident}`].");
    let builder_fn_doc =
        format!("Create a [`{builder_ident}`] initialized from `Self::default()`.");
    let build_doc = format!("Finish building [`{ident}`].");

    let mut setters = Vec::new();
    let mut errors = Vec::new();

    for field in &fields.named {
        if !matches!(field.vis, syn::Visibility::Public(_)) {
            continue;
        }
        let Some(fname) = &field.ident else { continue };
        let fname_str = fname.unraw().to_string();
        if fname_str == "build" {
            errors.push(syn::Error::new(
                fname.span(),
                "#[derive(ConfigBuilder)] cannot generate a setter for `pub build` because it collides with `fn build(self)`",
            ));
            continue;
        }
        let fty = &field.ty;
        let cfg_attrs: Vec<&Attribute> = field
            .attrs
            .iter()
            .filter(|a| a.path().is_ident("cfg"))
            .collect();

        if let Some(inner) = option_inner(fty) {
            let doc_some = format!("Set `{fname_str}`.");
            let doc_opt = format!("Set `{fname_str}` from an [`Option`].");
            let opt_fn = quote::format_ident!("{}_opt", fname_str);
            if is_string_or_pathbuf(inner) {
                setters.push(quote! {
                    #(#cfg_attrs)*
                    #[doc = #doc_some]
                    #[must_use]
                    #vis fn #fname(mut self, value: impl ::std::convert::Into<#inner>) -> Self {
                        self.inner.#fname = ::std::option::Option::Some(value.into());
                        self
                    }

                    #(#cfg_attrs)*
                    #[doc = #doc_opt]
                    #[must_use]
                    #vis fn #opt_fn(mut self, value: ::std::option::Option<#inner>) -> Self {
                        self.inner.#fname = value;
                        self
                    }
                });
            } else {
                setters.push(quote! {
                    #(#cfg_attrs)*
                    #[doc = #doc_some]
                    #[must_use]
                    #vis fn #fname(mut self, value: #inner) -> Self {
                        self.inner.#fname = ::std::option::Option::Some(value);
                        self
                    }

                    #(#cfg_attrs)*
                    #[doc = #doc_opt]
                    #[must_use]
                    #vis fn #opt_fn(mut self, value: ::std::option::Option<#inner>) -> Self {
                        self.inner.#fname = value;
                        self
                    }
                });
            }
        } else {
            let doc_set = format!("Set `{fname_str}`.");
            if is_string_or_pathbuf(fty) {
                setters.push(quote! {
                    #(#cfg_attrs)*
                    #[doc = #doc_set]
                    #[must_use]
                    #vis fn #fname(mut self, value: impl ::std::convert::Into<#fty>) -> Self {
                        self.inner.#fname = value.into();
                        self
                    }
                });
            } else {
                setters.push(quote! {
                    #(#cfg_attrs)*
                    #[doc = #doc_set]
                    #[must_use]
                    #vis fn #fname(mut self, value: #fty) -> Self {
                        self.inner.#fname = value;
                        self
                    }
                });
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    Ok(quote! {
        #[automatically_derived]
        impl #impl_generics #ident #ty_generics #where_clause {
            #[doc = #builder_fn_doc]
            #[must_use]
            #vis fn builder() -> #builder_ident #ty_generics {
                #builder_ident::default()
            }
        }

        #[doc = #builder_doc]
        #[automatically_derived]
        #vis struct #builder_ident #generics #where_clause {
            inner: #ident #ty_generics,
        }

        #[automatically_derived]
        impl #impl_generics ::std::default::Default for #builder_ident #ty_generics #where_clause {
            fn default() -> Self {
                Self {
                    inner: <#ident #ty_generics as ::std::default::Default>::default(),
                }
            }
        }

        #[automatically_derived]
        impl #impl_generics #builder_ident #ty_generics #where_clause {
            #(#setters)*

            #[doc = #build_doc]
            #[must_use]
            #vis fn build(self) -> #ident #ty_generics {
                self.inner
            }
        }

        #[automatically_derived]
        impl #impl_generics ::std::convert::From<#builder_ident #ty_generics> for #ident #ty_generics #where_clause {
            fn from(builder: #builder_ident #ty_generics) -> Self {
                builder.build()
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_builder_handles_options_into_and_cfg_without_clone_or_debug() {
        let src = r#"
            pub struct SampleCfg {
                pub name: String,
                pub dir: Option<std::path::PathBuf>,
                pub count: Option<usize>,
                #[cfg(feature = "extra")]
                pub flag: bool,
                private_field: u8,
            }
        "#;
        let input: DeriveInput = syn::parse_str(src).unwrap();
        let out = expand(&input).unwrap().to_string();
        assert!(out.contains("pub struct SampleCfgBuilder"), "{out}");
        assert!(!out.contains("derive (:: std :: fmt :: Debug"), "{out}");
        assert!(!out.contains(":: std :: clone :: Clone"), "{out}");
        assert!(
            out.contains("pub fn builder () -> SampleCfgBuilder"),
            "{out}"
        );
        assert!(
            out.contains(
                "pub fn name (mut self , value : impl :: std :: convert :: Into < String >)"
            ),
            "{out}"
        );
        assert!(out.contains("pub fn dir (mut self , value : impl :: std :: convert :: Into < std :: path :: PathBuf >)"), "{out}");
        assert!(out.contains("pub fn dir_opt (mut self , value : :: std :: option :: Option < std :: path :: PathBuf >)"), "{out}");
        assert!(
            out.contains("pub fn count (mut self , value : usize)"),
            "{out}"
        );
        assert!(out.contains("pub fn count_opt"), "{out}");
        assert!(out.contains("# [cfg (feature = \"extra\")]"), "{out}");
        assert!(!out.contains("private_field"), "{out}");
    }

    #[test]
    fn config_builder_rejects_pub_build_field() {
        let src = r#"
            pub struct BadCfg {
                pub build: u32,
            }
        "#;
        let input: DeriveInput = syn::parse_str(src).unwrap();
        let errs = expand(&input).unwrap_err();
        assert!(errs.iter().any(|e| e.to_string().contains("pub build")));
    }

    #[test]
    fn config_builder_allows_private_build_field() {
        let src = r#"
            pub struct OkCfg {
                build: u32,
                pub name: String,
            }
        "#;
        let input: DeriveInput = syn::parse_str(src).unwrap();
        assert!(expand(&input).is_ok());
    }
}
