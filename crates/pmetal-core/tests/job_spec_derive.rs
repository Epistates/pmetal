//! Behavioural tests for the code `#[derive(JobSpec)]` generates.
//!
//! Every spec here is derived in a crate that denies all warnings, so the
//! generated impl also has to be lint-clean in user code. Compile-fail cases
//! live in `tests/ui`.

#![deny(warnings)]
// The specs below exist to exercise the generated impls; some fields are only
// declared, never read by the test body.
#![allow(dead_code)]

use pmetal_core::{DefaultValue, FieldKind, JobFields, JobKind};
use pmetal_core_derive::JobSpec;
use std::marker::PhantomData;

// ---------------------------------------------------------------------------
// Generics, where clauses, empty types, raw identifiers
// ---------------------------------------------------------------------------

#[derive(JobSpec)]
#[spec(kind = "Train", subcommand = "generic")]
struct Generic<T, const N: usize>
where
    T: Clone + Default,
{
    #[job(label = "Name", group = "G", argv = "--name")]
    name: String,
    #[job(skip_descriptor, skip_argv)]
    _marker: PhantomData<T>,
    #[job(skip_descriptor, skip_argv)]
    _arr: [u8; N],
}

impl<T: Clone + Default, const N: usize> Default for Generic<T, N> {
    fn default() -> Self {
        Self {
            name: String::new(),
            _marker: PhantomData,
            _arr: [0; N],
        }
    }
}

#[test]
fn derive_supports_generics_and_where_clauses() {
    let spec = Generic::<u8, 2> {
        name: "x".into(),
        _marker: PhantomData,
        _arr: [0; 2],
    };
    assert_eq!(spec.to_argv(), vec!["--name", "x"]);
    assert_eq!(Generic::<u8, 2>::subcommand(), "generic");
    assert_eq!(Generic::<u8, 2>::field_descriptors().len(), 1);
}

#[derive(JobSpec, Default)]
#[spec(kind = "Eval", subcommand = "empty")]
struct Empty {}

#[test]
fn derive_on_an_empty_struct_is_lint_clean() {
    let spec = Empty {};
    assert!(spec.to_argv().is_empty());
    assert!(spec.validate_descriptors().is_empty());
    assert!(Empty::field_descriptors().is_empty());
    assert!(matches!(Empty::job_kind(), JobKind::Eval));
}

#[derive(JobSpec, Default)]
#[spec(kind = "Train", subcommand = "raw")]
struct RawIdent {
    #[job(label = "Type", group = "G", argv = "--type")]
    r#type: String,
}

#[test]
fn raw_identifier_fields_are_named_without_the_prefix() {
    assert_eq!(RawIdent::field_descriptors()[0].name, "type");
    let spec = RawIdent { r#type: "a".into() };
    assert_eq!(spec.to_argv(), vec!["--type", "a"]);
    let errs = RawIdent { r#type: "a".into() }.validate_descriptors();
    assert!(errs.is_empty());
}

// ---------------------------------------------------------------------------
// Validation semantics
// ---------------------------------------------------------------------------

#[derive(JobSpec, Default)]
#[spec(kind = "Train", subcommand = "ranges")]
struct Ranges {
    #[job(label = "LR", group = "G", argv = "--lr", min = 0.0, max = 1.0)]
    lr: f64,
    #[job(label = "Free", group = "G", argv = "--free")]
    free: f32,
    #[job(label = "Steps", group = "G", argv = "--steps", min = 1, max = 10)]
    steps: u32,
    #[job(label = "Maybe", group = "G", argv = "--maybe", min = 2, max = 4)]
    maybe: Option<i16>,
    #[job(
        label = "Mode",
        group = "G",
        argv = "--mode",
        kind = "enum",
        enum_options = ["a", "b"]
    )]
    mode: String,
    #[job(label = "Name", group = "G", argv = "--name", required)]
    name: Option<String>,
    #[job(
        label = "OptMode",
        group = "G",
        argv = "--opt-mode",
        kind = "enum",
        enum_options = ["a", "b"]
    )]
    opt_mode: Option<String>,
}

fn ranges() -> Ranges {
    Ranges {
        lr: 0.5,
        free: 1.0,
        steps: 5,
        maybe: None,
        mode: "a".into(),
        name: Some("n".into()),
        opt_mode: None,
    }
}

fn error_fields(spec: &Ranges) -> Vec<String> {
    spec.validate_descriptors()
        .into_iter()
        .map(|e| e.field)
        .collect()
}

#[test]
fn in_range_spec_validates_clean() {
    assert!(error_fields(&ranges()).is_empty());
}

#[test]
fn out_of_range_values_are_reported_per_field() {
    let mut s = ranges();
    s.lr = 1.5;
    s.steps = 0;
    s.maybe = Some(9);
    s.mode = "zzz".into();
    s.name = Some(String::new());
    assert_eq!(
        error_fields(&s),
        vec!["lr", "steps", "maybe", "mode", "name"]
    );
}

#[test]
fn non_finite_floats_are_rejected() {
    // `NaN < min` and `NaN > max` are both false, so without an explicit
    // finiteness check a NaN learning rate sails through a bounded field.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = ranges();
        s.lr = bad;
        assert_eq!(error_fields(&s), vec!["lr"], "lr = {bad}");
    }
    let mut s = ranges();
    s.free = f32::NAN;
    assert_eq!(error_fields(&s), vec!["free"]);
}

#[test]
fn descriptors_carry_declared_bounds_and_options() {
    let d = Ranges::field_descriptors();
    assert!(matches!(d[0].kind, FieldKind::Number { min, max } if min == 0.0 && max == 1.0));
    assert!(matches!(d[2].kind, FieldKind::Integer { min: 1, max: 10 }));
    assert!(matches!(d[4].kind, FieldKind::Enum { options } if options == ["a", "b"]));
    assert!(d[5].required && d[5].argv_optional);
    assert!(matches!(d[0].default, DefaultValue::None));
}

// ---------------------------------------------------------------------------
// argv emission
// ---------------------------------------------------------------------------

#[derive(JobSpec)]
#[spec(kind = "Train", subcommand = "argv")]
struct Argv {
    #[job(label = "A", group = "G", argv = "--a", flag)]
    a: bool,
    #[job(label = "B", group = "G", argv = "--no-b", flag, invert)]
    b: bool,
    #[job(label = "C", group = "G", argv = "--c", csv)]
    c: Vec<String>,
    #[job(label = "D", group = "G", argv = "--d")]
    d: Option<f32>,
    #[job(label = "E", group = "G", argv = "--e")]
    e: i64,
    #[job(label = "F", group = "G", argv = "--f", skip_argv)]
    f: String,
    #[job(label = "H", group = "G")]
    h: String,
    #[job(label = "V", group = "G", argv = "--v", valued, default_bool = true)]
    v: bool,
    #[job(skip_descriptor, argv = "--cli-only", flag)]
    cli_only: bool,
}

impl Default for Argv {
    fn default() -> Self {
        Self {
            a: false,
            b: true,
            c: Vec::new(),
            d: None,
            e: 0,
            f: String::new(),
            h: String::new(),
            v: true,
            cli_only: false,
        }
    }
}

#[test]
fn argv_follows_flag_csv_option_and_skip_rules() {
    let s = Argv {
        a: true,
        b: false,
        c: vec!["x".into(), "y".into()],
        d: Some(0.5),
        e: -3,
        f: "ignored".into(),
        h: "form-only".into(),
        v: false,
        cli_only: true,
    };
    assert_eq!(
        s.to_argv(),
        [
            "--a",
            "--no-b",
            "--c",
            "x,y",
            "--d",
            "0.5",
            "--e=-3",
            "--v",
            "false",
            "--cli-only"
        ]
    );
    let s = Argv {
        a: false,
        b: true,
        c: vec![],
        d: None,
        e: 0,
        f: String::new(),
        h: String::new(),
        v: true,
        cli_only: false,
    };
    // Settings at their defaults are not passed, so the command's own
    // defaults (or a config file's) apply.
    assert!(s.to_argv().is_empty(), "{:?}", s.to_argv());
    assert_eq!(Argv { e: 1, ..s }.to_argv(), ["--e", "1"]);
}

#[derive(JobSpec)]
#[spec(kind = "Train", subcommand = "defaults")]
struct Defaulted {
    #[job(label = "N", group = "G", argv = "--n", default_int = 5)]
    n: u32,
    #[job(label = "L", group = "G", argv = "--l", default_float = 0.5)]
    l: f64,
    #[job(label = "S", group = "G", argv = "--s", default = "adamw")]
    s: String,
    #[job(label = "V", group = "G", argv = "--v", valued, default_bool = true)]
    v: bool,
    #[job(
        label = "H",
        group = "G",
        argv = "--host",
        default = "127.0.0.1",
        always
    )]
    host: String,
}

impl Default for Defaulted {
    fn default() -> Self {
        Self {
            n: 5,
            l: 0.5,
            s: "adamw".into(),
            v: true,
            host: "127.0.0.1".into(),
        }
    }
}

/// A flag passed with the default's value would beat a `--config` file that
/// names another, so a setting nobody changed is not passed.
#[test]
fn a_setting_left_at_its_default_is_not_passed() {
    // Except a setting that must be stated: a bind address is never left to
    // the command's own default.
    assert_eq!(Defaulted::default().to_argv(), ["--host", "127.0.0.1"]);
    // Changed: passed, whichever way it moved.
    let moved = Defaulted {
        n: 4,
        l: 0.25,
        s: "x".into(),
        v: false,
        host: "localhost".into(),
    };
    assert_eq!(
        moved.to_argv(),
        [
            "--n",
            "4",
            "--l",
            "0.25",
            "--s",
            "x",
            "--v",
            "false",
            "--host",
            "localhost"
        ]
    );
    // One at a time: the others stay out.
    assert_eq!(
        Defaulted {
            n: 6,
            ..Defaulted::default()
        }
        .to_argv(),
        ["--n", "6", "--host", "127.0.0.1"]
    );
}

/// A descriptor says whether a field holds one value, one that may be absent,
/// or a list: a form needs it to know what an empty entry means.
#[test]
fn a_descriptor_knows_the_shape_of_its_field() {
    use pmetal_core::FieldShape;
    let shapes: Vec<(&str, FieldShape)> = Argv::field_descriptors()
        .iter()
        .map(|d| (d.name, d.shape))
        .collect();
    assert_eq!(
        shapes,
        [
            ("a", FieldShape::Scalar),
            ("b", FieldShape::Scalar),
            ("c", FieldShape::List),
            ("d", FieldShape::Optional),
            ("e", FieldShape::Scalar),
            ("f", FieldShape::Scalar),
            ("h", FieldShape::Scalar),
            ("v", FieldShape::Scalar),
        ]
    );
}

/// `argv_flags` lists every flag `to_argv` can spell, the CLI-only ones
/// included and the form-only and `skip_argv` fields not.
#[test]
fn argv_flags_are_every_flag_the_spec_can_spell() {
    assert_eq!(
        Argv::argv_flags(),
        ["--a", "--no-b", "--c", "--d", "--e", "--v", "--cli-only"]
    );
}

#[test]
fn inclusive_bounds_and_optional_empty_enum_validate_clean() {
    let min_edge = Ranges {
        lr: 0.0,
        steps: 1,
        maybe: Some(2),
        opt_mode: Some(String::new()),
        ..ranges()
    };
    assert!(
        error_fields(&min_edge).is_empty(),
        "{:?}",
        error_fields(&min_edge)
    );

    let max_edge = Ranges {
        lr: 1.0,
        steps: 10,
        maybe: Some(4),
        opt_mode: Some("b".into()),
        ..ranges()
    };
    assert!(
        error_fields(&max_edge).is_empty(),
        "{:?}",
        error_fields(&max_edge)
    );

    let bad_opt = Ranges {
        opt_mode: Some("c".into()),
        ..ranges()
    };
    assert_eq!(error_fields(&bad_opt), vec!["opt_mode"]);
}

#[derive(JobSpec, Default)]
#[spec(kind = "Train", subcommand = "hyphen")]
struct HyphenArgv {
    #[job(label = "Str", group = "G", argv = "--str")]
    s: String,
    #[job(label = "OptStr", group = "G", argv = "--opt-str")]
    opt_s: Option<String>,
    #[job(label = "Csv", group = "G", argv = "--csv", csv)]
    csv: Vec<String>,
    #[job(label = "Rep", group = "G", argv = "--rep", repeat)]
    rep: Vec<String>,
}

#[test]
fn hyphen_prefixed_values_use_equals_across_string_and_list_forms() {
    let h = HyphenArgv {
        s: "-foo".into(),
        opt_s: Some("-bar".into()),
        csv: vec!["-first".into(), "second".into()],
        rep: vec!["-x".into(), "y".into()],
    };
    assert_eq!(
        h.to_argv(),
        [
            "--str=-foo",
            "--opt-str=-bar",
            "--csv=-first,second",
            "--rep=-x",
            "--rep",
            "y",
        ]
    );
}

#[derive(JobSpec)]
#[spec(kind = "Train", subcommand = "f32-edge")]
struct F32Boundaries {
    #[job(
        label = "Strength",
        group = "G",
        argv = "--strength",
        min = 0.01,
        max = 0.99,
        default_float = 0.01
    )]
    strength: f32,
    #[job(
        label = "Weight",
        group = "G",
        argv = "--weight",
        always,
        default_int = 1
    )]
    weight: u32,
    #[job(label = "OptDef", group = "G", argv = "--opt-def")]
    opt_def: Option<String>,
    #[cfg(not(target_os = "none"))]
    #[job(label = "EnabledCfg", group = "G", argv = "--enabled-cfg", flag)]
    enabled_cfg: bool,
    #[cfg(target_os = "none")]
    #[job(label = "DisabledCfg", group = "G", argv = "--disabled-cfg", flag)]
    disabled_cfg: bool,
}

impl Default for F32Boundaries {
    fn default() -> Self {
        Self {
            strength: 0.01,
            weight: 1,
            opt_def: Some("keep".into()),
            #[cfg(not(target_os = "none"))]
            enabled_cfg: false,
            #[cfg(target_os = "none")]
            disabled_cfg: false,
        }
    }
}

#[test]
fn f32_exact_boundaries_option_defaults_argv_optional_and_cfg_work() {
    // 0.01_f32 widens to 0.009999999776482582_f64 < 0.01_f64; f32-precision
    // bounds must accept it cleanly.
    let s = F32Boundaries::default();
    assert!(
        s.validate_descriptors().is_empty(),
        "strength={:?} ({:#010x}) min_f32={:#010x} errs={:?}",
        s.strength,
        s.strength.to_bits(),
        (0.01_f64 as f32).to_bits(),
        s.validate_descriptors()
    );
    assert!(
        F32Boundaries {
            strength: 0.99,
            ..F32Boundaries::default()
        }
        .validate_descriptors()
        .is_empty()
    );
    assert!(
        !F32Boundaries {
            strength: 0.005,
            ..F32Boundaries::default()
        }
        .validate_descriptors()
        .is_empty()
    );

    // `argv_optional` is `!always`.
    let d = F32Boundaries::field_descriptors();
    assert!(
        d.iter()
            .find(|f| f.name == "strength")
            .unwrap()
            .argv_optional
    );
    assert!(!d.iter().find(|f| f.name == "weight").unwrap().argv_optional);

    // Option<T> equal to `Default::default()` is suppressed in `to_argv()`;
    // changed `Some(...)` is emitted.
    assert_eq!(s.to_argv(), ["--weight", "1"]);
    assert_eq!(
        F32Boundaries {
            opt_def: Some("changed".into()),
            ..F32Boundaries::default()
        }
        .to_argv(),
        ["--weight", "1", "--opt-def", "changed"]
    );

    // `#[cfg(...)]` attributes propagate to descriptors and `argv_flags()`.
    assert!(F32Boundaries::argv_flags().contains(&"--enabled-cfg"));
    assert!(!F32Boundaries::argv_flags().contains(&"--disabled-cfg"));
    assert!(d.iter().any(|f| f.name == "enabled_cfg"));
    assert!(!d.iter().any(|f| f.name == "disabled_cfg"));
}
