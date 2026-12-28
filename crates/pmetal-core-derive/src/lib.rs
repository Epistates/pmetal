//! Procedural macros for `pmetal-core`: `#[derive(JobSpec)]` and
//! `#[derive(ConfigBuilder)]`.
//!
//! Use them through `pmetal_core::JobSpec` and `pmetal_core::ConfigBuilder`,
//! which re-export them; the generated code needs `pmetal-core` in scope. The
//! specs in `pmetal_core::jobs` are worked examples, and this crate's README
//! shows a minimal one.
//!
//! ## Spec-level attributes (`#[spec(...)]` on the struct)
//!
//! - `kind = "Train"` — required; the `pmetal_core::JobKind` variant.
//! - `subcommand = "train"` — required; the CLI subcommand string.
//! - `verb = "modelfile"` — optional; sub-action word emitted at the start of
//!   `to_argv()` before any flags or positional arguments.
//! - `events` — optional; the command writes a `--log-events` file
//!   (`JobEvent` lines a supervisor follows). It becomes
//!   `JobFields::REPORTS_EVENTS`, the one place that fact is stated: the CLI
//!   refuses the flag for other commands and every surface that launches jobs
//!   asks for the file only where the command writes it.
//!
//! ## Field-level attributes (`#[job(...)]` on each field)
//!
//! - `label = "Learning Rate"` — form label (required unless `skip_descriptor`).
//! - `group = "Training"` — form section (required unless `skip_descriptor`).
//! - `help = "..."` — optional extended help.
//! - `argv = "--learning-rate"` — CLI flag this field maps to (omit for form-only).
//!   Must start with `--`, contain a flag name, and contain no whitespace.
//! - `positional` — `String` / `Option<String>` field emitted as a bare
//!   positional argument (after `verb`, before flags) and omitted from
//!   `argv_flags()`. Cannot be combined with `argv` or flag modifiers.
//! - `default = "2e-4"` / `default_int = 1` / `default_float = 1.0` /
//!   `default_bool = true` — typed default for descriptor display; at most one.
//!   Must match the field type and lie within any declared `min`/`max` bounds.
//! - `kind = "text" | "toggle" | "number" | "integer" | "model_picker" |
//!   "dataset_picker" | "path" | "read_only" | "enum"` — overrides the
//!   type-inferred `pmetal_core::FieldKind`. `number` needs a float field and
//!   `integer` an integer field.
//! - `enum_options = ["none", "nf4", "fp4"]` — required by, and only valid
//!   with, `kind = "enum"` on a `String` / `Option<String>` or integer /
//!   `Option<integer>` field.
//! - `min = 0.0`, `max = 1.0` — inclusive bounds for numeric fields (defaults:
//!   the numeric type's full range, `f32::MIN..=f32::MAX` for `f32` and
//!   `f64::MIN..=f64::MAX` for `f64`). Integer fields take whole numbers and
//!   keep full `i64` precision; float bounds must be finite; `min <= max`.
//! - `flag` — `bool` field; emit `--flag` when `true`, omit when `false`.
//! - `invert` — pair with `flag`; emit `--flag` when `false`, omit when `true`
//!   (for `--no-foo` semantics).
//! - `valued` — `bool` field whose flag takes a value, `--flag true|false`;
//!   emitted unless it is the default. For a default of `true` that a switch
//!   could not turn off.
//! - `always` — emit the flag even at the default, for a setting that must be
//!   stated and never left to the command (a bind address). Valid on plain
//!   numeric, `String` and `valued` fields.
//! - `csv` — `Vec<String>` field; emit `--flag a,b,c` joined with commas.
//! - `repeat` — `Vec<String>` field; emit `--flag a --flag b`, one per item.
//! - `required` — non-empty / non-default validation. Valid on `String`,
//!   `Option<_>` and `Vec<String>` fields.
//! - `skip_descriptor` — exclude from `field_descriptors()` and from
//!   `validate_descriptors()` (CLI-only field). Cannot be combined with
//!   `min`, `max`, `required`, `enum_options`, or `visible_when`.
//! - `skip_argv` — exclude from `to_argv()` (form-only field).
//!
//! Every key may appear at most once per field, and every combination that
//! would silently do nothing (an `invert` without `flag`, a `min` on a string,
//! an `argv` flag on a bool without `flag`, ...) is a compile error pointing at
//! the offending key. All problems in a struct are reported in one pass.
//!
//! Float fields additionally reject `NaN` and infinities in
//! `validate_descriptors()`, bounded or not: `NaN` compares false against
//! every bound, so a range check alone would wave it through. `f32` fields
//! compare bounds in `f32` so exact decimal boundaries (e.g. `0.01_f32`) are
//! not falsely rejected by `f64` widening.
//!
//! The generated impl also names the fields that `--output` and `--log-metrics`
//! map to (`JobFields::OUTPUT_FIELD`, `JobFields::LOG_METRICS_FIELD`), so a
//! launcher can find where a job writes without scanning descriptors (which a
//! `skip_descriptor` field does not have).
//!
//! The generated impl carries the struct's generics and `where` clause,
//! propagates field-level `#[cfg(...)]` attributes, names everything through
//! absolute paths (`::pmetal_core`, `::std`), and is marked
//! `#[automatically_derived]`.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod config_builder;
mod job_spec;

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use syn::{DeriveInput, parse_macro_input};

#[proc_macro_derive(JobSpec, attributes(job, spec))]
pub fn derive_job_spec(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match job_spec::expand(&input) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive a fluent `<Struct>Builder` for a configuration struct implementing `Default`.
///
/// Generates:
/// - `impl <Struct> { pub fn builder() -> <Struct>Builder }`
/// - `pub struct <Struct>Builder` implementing `Default`, `build(self) -> <Struct>`,
///   and `From<<Struct>Builder> for <Struct>` (does not require `Clone` or `Debug`
///   on `<Struct>`)
/// - One fluent setter method per `pub` field (`impl Into<_>` for `String` and `PathBuf`),
///   plus `<field>_opt(Option<T>)` alongside `<field>(T)` for `Option<T>` fields.
/// - Rejects any `pub` field named `build`, since that collides with `fn build(self)`.
#[proc_macro_derive(ConfigBuilder)]
pub fn derive_config_builder(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match config_builder::expand(&input) {
        Ok(ts) => ts.into(),
        Err(errs) => errs
            .into_iter()
            .map(|e| e.into_compile_error())
            .collect::<TokenStream2>()
            .into(),
    }
}
