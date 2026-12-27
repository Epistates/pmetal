//! Allocation counts for the Ollama Modelfile builder, validator and parser.
//!
//! The target file `ollama.rs` is included unmodified. Its only non-std
//! dependency, the `thiserror::Error` derive, is supplied by the std-only
//! stand-in `thiserror_shim.rs` that `check.py` compiles first.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-models/src/ollama.rs"]
#[allow(dead_code)]
mod ollama;

use ollama::{
    ModelfileBuilder, ModelfileCommand, ModelfileError, Parameter, Role, parse_modelfile, templates,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Requested heap bytes accumulated inside `measure` windows: only calls into
/// the target are scored, never the generators or the oracles.
static SCORE: AtomicUsize = AtomicUsize::new(0);

fn measure<T>(f: impl FnOnce() -> T) -> T {
    let start = BYTES.load(Relaxed);
    let out = black_box(f());
    SCORE.fetch_add(BYTES.load(Relaxed) - start, Relaxed);
    out
}

// ---------------------------------------------------------------- PRNG ----

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

// -------------------------------------------------------- text generators ----

const WORDS: &[&str] = &[
    "alpha",
    "beta",
    "gamma",
    "delta",
    "model",
    "chat",
    "assistant",
    "helpful",
    "Answer",
    "briefly",
    "code",
    "llama",
    "qwen",
    "gemma",
    "you",
    "are",
    "a",
    "the",
    "user",
    "system",
    "JSON",
    "{{ .Prompt }}",
    "<|im_end|>",
    "</s>",
    "[INST]",
    "e=mc^2",
    "path/to/file.gguf",
    "v1.2.3",
    "na\u{ef}ve",
    "\u{65e5}\u{672c}\u{8a9e}",
    "emoji\u{1f642}",
    "\u{ff5c}\u{2581}x",
];

const PLAIN_WORDS: &[&str] = &[
    "alpha",
    "beta",
    "gamma",
    "delta",
    "model",
    "chat",
    "assistant",
    "helpful",
    "briefly",
    "code",
    "llama",
    "qwen",
    "gemma",
    "you",
    "are",
    "the",
    "user",
    "v1.2.3",
    "path/to/file.gguf",
    "e=mc^2",
    "<|im_end|>",
    "</s>",
    "{{ .Prompt }}",
];

const FROMS: &[&str] = &[
    "./model.gguf",
    "llama3.2",
    "hf.co/org/model:Q4_K_M",
    "/abs/path/to/base.gguf",
    "qwen3:8b",
    "C:\\models\\base.gguf",
    "my model with spaces",
];

const INVISIBLES: &[char] = &[
    '\u{200b}', '\u{ad}', '\u{0}', '\u{7f}', '\u{feff}', '\u{a0}', '\u{2028}', '\u{1b}', '\u{85}',
    '\u{3000}', '\u{202e}', '\u{2066}', '\u{fffa}', '\u{1}', '\u{b}',
];

fn words(rng: &mut Rng, pool: &[&str], lo: usize, hi: usize) -> String {
    let count = rng.range(lo, hi);
    let mut out = String::new();
    for i in 0..count {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(rng.pick(pool));
    }
    out
}

/// Free text in several regimes. `bad` also allows values the builder refuses.
fn make_text(rng: &mut Rng, bad: bool) -> String {
    loop {
        let roll = rng.below(100);
        let text = match roll {
            0..=19 => words(rng, PLAIN_WORDS, 1, 5),
            20..=34 => {
                let eol = if rng.chance(30) { "\r\n" } else { "\n" };
                let lines = rng.range(2, 6);
                let mut out = String::new();
                for i in 0..lines {
                    if i > 0 {
                        out.push_str(eol);
                    }
                    if !rng.chance(15) {
                        out.push_str(&words(rng, WORDS, 1, 6));
                    }
                }
                if rng.chance(30) {
                    out.push_str(eol);
                }
                out
            }
            35..=44 => {
                let a = words(rng, PLAIN_WORDS, 1, 3);
                let b = words(rng, PLAIN_WORDS, 1, 3);
                match rng.below(6) {
                    0 => format!("{a} \"{b}\" {a}"),
                    1 => format!("\"{a}\" {b}"),
                    2 => format!("{a} \"{b}\""),
                    3 => "\"".to_string(),
                    4 => format!("\"\"{a}"),
                    _ => format!("{a}\"\"\n{b}\""),
                }
            }
            45..=48 => {
                if !bad {
                    continue;
                }
                let a = words(rng, PLAIN_WORDS, 1, 3);
                let b = words(rng, PLAIN_WORDS, 1, 3);
                match rng.below(3) {
                    0 => format!("{a}\"\"\"{b}"),
                    1 => "\"\"\"".to_string(),
                    _ => format!("{a}\n\"\"\"\n{b}"),
                }
            }
            49..=52 => {
                if !bad {
                    continue;
                }
                let a = words(rng, PLAIN_WORDS, 1, 3);
                let b = words(rng, PLAIN_WORDS, 1, 3);
                format!("{a}{}{b}", rng.pick(INVISIBLES))
            }
            53..=62 => {
                let pad = |rng: &mut Rng| {
                    let n = rng.range(0, 3);
                    (0..n)
                        .map(|_| if rng.chance(25) { '\t' } else { ' ' })
                        .collect::<String>()
                };
                let (l, r) = (pad(rng), pad(rng));
                format!("{l}{}{r}", words(rng, PLAIN_WORDS, 1, 3))
            }
            63..=66 => String::new(),
            67..=71 => {
                let target = rng.range(2000, 6000);
                let mut out = String::new();
                while out.len() < target {
                    out.push_str(&words(rng, WORDS, 3, 12));
                    out.push(if rng.chance(20) { '\n' } else { ' ' });
                }
                out
            }
            72..=81 => rng
                .pick(&[
                    templates::LLAMA3_CHAT,
                    templates::QWEN3_CHAT,
                    templates::GEMMA_INSTRUCT,
                    templates::MISTRAL_INSTRUCT,
                    templates::PHI3_INSTRUCT,
                    templates::DEEPSEEK_CHAT,
                ])
                .to_string(),
            82..=91 => words(rng, WORDS, 1, 8),
            _ => rng
                .pick(&[
                    "  ",
                    "\t",
                    "\n",
                    " ",
                    "x",
                    "\u{e9}",
                    "a b",
                    "\r\n",
                    "#",
                    "\u{1f642}",
                ])
                .to_string(),
        };
        return text;
    }
}

fn make_name(rng: &mut Rng) -> String {
    if rng.chance(88) {
        rng.pick(&[
            "alpha_beta",
            "x1",
            "Foo_Bar9",
            "k",
            "mirostat_eta",
            "num_ctx",
            "stop",
            "seed",
            "_",
            "A",
        ])
        .to_string()
    } else {
        rng.pick(&["", "num ctx", "a-b", "\u{e9}", "a.b", "x\n", "name!", " "])
            .to_string()
    }
}

fn make_f32(rng: &mut Rng) -> f32 {
    if rng.chance(70) {
        *rng.pick(&[0.0, 0.7, 0.95, 1.0, 1.1, 2.0, -1.0, 0.1, 5.0, 0.8])
    } else {
        f32::from_bits(rng.next() as u32)
    }
}

fn make_i32(rng: &mut Rng) -> i32 {
    if rng.chance(70) {
        *rng.pick(&[-2, -1, 0, 1, 20, 40, 2048, 4096, 131072])
    } else {
        rng.next() as i32
    }
}

// ------------------------------------------------------------- build specs ----

#[derive(Clone)]
enum PSpec {
    Raw(String, String),
    Typed(Parameter),
    Temp(f32),
    NumCtx(i32),
    TopK(i32),
    TopP(f32),
    Stop(String),
}

#[derive(Clone)]
struct Spec {
    from: Option<String>,
    from_model: bool,
    adapters: Vec<String>,
    params: Vec<PSpec>,
    system: Option<String>,
    template: Option<String>,
    messages: Vec<(Role, String)>,
    license: Option<String>,
}

fn make_typed(rng: &mut Rng, bad: bool) -> Parameter {
    match rng.below(19) {
        0 => Parameter::Temperature(make_f32(rng)),
        1 => Parameter::TopP(make_f32(rng)),
        2 => Parameter::TopK(make_i32(rng)),
        3 => Parameter::NumCtx(make_i32(rng)),
        4 => Parameter::NumPredict(make_i32(rng)),
        5 => Parameter::NumGpu(make_i32(rng)),
        6 => Parameter::NumThread(make_i32(rng)),
        7 => {
            let n = rng.below(4);
            Parameter::Stop((0..n).map(|_| make_text(rng, bad)).collect())
        }
        8 => Parameter::Mirostat(make_i32(rng)),
        9 => Parameter::MirostatEta(make_f32(rng)),
        10 => Parameter::MirostatTau(make_f32(rng)),
        11 => Parameter::RepeatPenalty(make_f32(rng)),
        12 => Parameter::RepeatLastN(make_i32(rng)),
        13 => Parameter::PenalizeNewline(rng.chance(50)),
        14 => Parameter::Seed(make_i32(rng)),
        15 => Parameter::TypicalP(make_f32(rng)),
        16 => Parameter::FrequencyPenalty(make_f32(rng)),
        17 => Parameter::PresencePenalty(make_f32(rng)),
        _ => Parameter::Custom(make_name(rng), make_text(rng, bad)),
    }
}

fn make_spec(rng: &mut Rng) -> Spec {
    let bad = rng.chance(25);
    let size = rng.below(10);
    let from = if rng.chance(5) {
        None
    } else if rng.chance(65) {
        Some(rng.pick(FROMS).to_string())
    } else {
        Some(make_text(rng, bad))
    };
    let adapters = (0..if size > 6 { rng.below(4) } else { rng.below(2) })
        .map(|_| {
            if rng.chance(85) {
                format!("./adapters/lora-{}.gguf", rng.below(100))
            } else {
                make_text(rng, bad)
            }
        })
        .collect();
    let param_count = match size {
        0..=2 => 0,
        3..=6 => rng.range(1, 4),
        7..=8 => rng.range(4, 12),
        _ => rng.range(12, 40),
    };
    let params = (0..param_count)
        .map(|_| match rng.below(10) {
            0 => PSpec::Raw(make_name(rng), make_text(rng, bad)),
            1 => PSpec::Temp(make_f32(rng)),
            2 => PSpec::NumCtx(make_i32(rng)),
            3 => PSpec::TopK(make_i32(rng)),
            4 => PSpec::TopP(make_f32(rng)),
            5 => PSpec::Stop(make_text(rng, bad)),
            _ => PSpec::Typed(make_typed(rng, bad)),
        })
        .collect();
    let optional = |rng: &mut Rng, percent: u64| {
        if rng.chance(percent) {
            Some(make_text(rng, bad))
        } else {
            None
        }
    };
    let system = optional(rng, 60);
    let template = optional(rng, 40);
    let messages = (0..if size > 4 { rng.below(6) } else { 0 })
        .map(|_| {
            (
                *rng.pick(&[Role::System, Role::User, Role::Assistant]),
                make_text(rng, bad),
            )
        })
        .collect();
    let license = optional(rng, 25);
    Spec {
        from,
        from_model: rng.chance(30),
        adapters,
        params,
        system,
        template,
        messages,
        license,
    }
}

/// Drive the builder from an owned spec, so the window counts what the target
/// allocates and not the clones the probe needs to feed it.
fn make_builder(spec: Spec) -> ModelfileBuilder {
    let mut b = match (spec.from, spec.from_model) {
        (Some(from), true) => ModelfileBuilder::from_model(from),
        (Some(from), false) => ModelfileBuilder::new().from(from),
        (None, _) => ModelfileBuilder::new(),
    };
    for adapter in spec.adapters {
        b = b.adapter(adapter);
    }
    for param in spec.params {
        b = match param {
            PSpec::Raw(name, value) => b.parameter(&name, value),
            PSpec::Typed(p) => b.with_parameter(p),
            PSpec::Temp(v) => b.temperature(v),
            PSpec::NumCtx(v) => b.num_ctx(v),
            PSpec::TopK(v) => b.top_k(v),
            PSpec::TopP(v) => b.top_p(v),
            PSpec::Stop(v) => b.stop(v),
        };
    }
    if let Some(system) = spec.system {
        b = b.system(system);
    }
    if let Some(template) = spec.template {
        b = b.template(template);
    }
    for (role, content) in spec.messages {
        b = b.message(role, content);
    }
    if let Some(license) = spec.license {
        b = b.license(license);
    }
    b
}

// ----------------------------------------------------------- build oracle ----

type Refusal = (String, String);

/// What `parameters` must hold for one spec entry, written out per variant.
fn oracle_params(p: &PSpec) -> Vec<(String, String)> {
    let one = |n: &str, v: String| vec![(n.to_string(), v)];
    match p {
        PSpec::Raw(n, v) => vec![(n.clone(), v.clone())],
        PSpec::Temp(v) => one("temperature", format!("{v}")),
        PSpec::NumCtx(v) => one("num_ctx", format!("{v}")),
        PSpec::TopK(v) => one("top_k", format!("{v}")),
        PSpec::TopP(v) => one("top_p", format!("{v}")),
        PSpec::Stop(v) => one("stop", v.clone()),
        PSpec::Typed(t) => match t {
            Parameter::Temperature(v) => one("temperature", format!("{v}")),
            Parameter::TopP(v) => one("top_p", format!("{v}")),
            Parameter::TopK(v) => one("top_k", format!("{v}")),
            Parameter::NumCtx(v) => one("num_ctx", format!("{v}")),
            Parameter::NumPredict(v) => one("num_predict", format!("{v}")),
            Parameter::NumGpu(v) => one("num_gpu", format!("{v}")),
            Parameter::NumThread(v) => one("num_thread", format!("{v}")),
            Parameter::Stop(list) => list
                .iter()
                .map(|s| ("stop".to_string(), s.clone()))
                .collect(),
            Parameter::Mirostat(v) => one("mirostat", format!("{v}")),
            Parameter::MirostatEta(v) => one("mirostat_eta", format!("{v}")),
            Parameter::MirostatTau(v) => one("mirostat_tau", format!("{v}")),
            Parameter::RepeatPenalty(v) => one("repeat_penalty", format!("{v}")),
            Parameter::RepeatLastN(v) => one("repeat_last_n", format!("{v}")),
            Parameter::PenalizeNewline(v) => one("penalize_newline", format!("{v}")),
            Parameter::Seed(v) => one("seed", format!("{v}")),
            Parameter::TypicalP(v) => one("typical_p", format!("{v}")),
            Parameter::FrequencyPenalty(v) => one("frequency_penalty", format!("{v}")),
            Parameter::PresencePenalty(v) => one("presence_penalty", format!("{v}")),
            Parameter::Custom(n, v) => vec![(n.clone(), v.clone())],
        },
    }
}

/// A code point Ollama's parser silently drops from a value.
fn oracle_dropped(c: char) -> bool {
    let u = c as u32;
    if matches!(u, 0x09 | 0x0a | 0x0d | 0x20) {
        return false;
    }
    u < 0x20
        || (0x7f..=0x9f).contains(&u)
        || matches!(u, 0xa0 | 0xad | 0x1680 | 0x180e | 0x3000 | 0xfeff)
        || (0x2000..=0x200f).contains(&u)
        || (0x2028..=0x202f).contains(&u)
        || (0x205f..=0x2064).contains(&u)
        || (0x2066..=0x206f).contains(&u)
        || (0xfff9..=0xfffb).contains(&u)
}

fn oracle_check(what: &str, value: &str) -> Result<(), Refusal> {
    for c in value.chars() {
        if oracle_dropped(c) {
            return Err((
                what.to_string(),
                format!(
                    "it contains U+{:04X}, which Ollama's parser drops from a value",
                    c as u32
                ),
            ));
        }
    }
    Ok(())
}

fn oracle_quoted(what: &str, value: &str) -> Result<String, Refusal> {
    oracle_check(what, value)?;
    if value.as_bytes().windows(3).any(|w| w == b"\"\"\"") {
        return Err((
            what.to_string(),
            "it contains `\"\"\"`, and a Modelfile has no escape for a quote".to_string(),
        ));
    }
    let fence = if value.bytes().any(|b| b == b'"') {
        "\"\"\""
    } else {
        "\""
    };
    Ok([fence, value, fence].concat())
}

fn oracle_line(what: &str, value: &str) -> Result<String, Refusal> {
    oracle_check(what, value)?;
    let reads_back_bare = !value.is_empty()
        && !value.bytes().any(|b| b == b'\n' || b == b'\r')
        && value.trim().len() == value.len()
        && value.as_bytes()[0] != b'"';
    if reads_back_bare {
        Ok(value.to_string())
    } else {
        oracle_quoted(what, value)
    }
}

enum Expected {
    Text(String),
    MissingFrom,
    Refused(Refusal),
}

fn oracle_build(spec: &Spec) -> Expected {
    let Some(from) = &spec.from else {
        return Expected::MissingFrom;
    };
    match oracle_build_inner(spec, from) {
        Ok(text) => Expected::Text(text),
        Err(refusal) => Expected::Refused(refusal),
    }
}

fn oracle_build_inner(spec: &Spec, from: &str) -> Result<String, Refusal> {
    let mut blocks: Vec<Vec<String>> = Vec::new();
    blocks.push(vec!["# Modelfile generated by pmetal".to_string()]);
    blocks.push(vec![format!("FROM {}", oracle_line("FROM", from)?)]);
    if !spec.adapters.is_empty() {
        let mut lines = Vec::new();
        for a in &spec.adapters {
            lines.push(format!("ADAPTER {}", oracle_line("ADAPTER", a)?));
        }
        blocks.push(lines);
    }
    let pairs: Vec<(String, String)> = spec.params.iter().flat_map(oracle_params).collect();
    if !pairs.is_empty() {
        let mut lines = Vec::new();
        for (name, value) in &pairs {
            if name.is_empty()
                || name
                    .chars()
                    .any(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                return Err((
                    format!("PARAMETER {name:?}"),
                    "a parameter name is letters, digits and underscores".to_string(),
                ));
            }
            let what = format!("PARAMETER {name}");
            let rendered = if name == "stop" {
                oracle_quoted(&what, value)?
            } else {
                oracle_line(&what, value)?
            };
            lines.push(format!("PARAMETER {name} {rendered}"));
        }
        blocks.push(lines);
    }
    if let Some(system) = &spec.system {
        blocks.push(vec![format!("SYSTEM {}", oracle_quoted("SYSTEM", system)?)]);
    }
    if let Some(template) = &spec.template {
        blocks.push(vec![format!(
            "TEMPLATE {}",
            oracle_quoted("TEMPLATE", template)?
        )]);
    }
    if !spec.messages.is_empty() {
        let mut lines = Vec::new();
        for (role, content) in &spec.messages {
            let role = match role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            lines.push(format!(
                "MESSAGE {role} {}",
                oracle_quoted(&format!("MESSAGE {role}"), content)?
            ));
        }
        blocks.push(lines);
    }
    let license_line = match &spec.license {
        Some(license) => Some(format!("LICENSE {}", oracle_quoted("LICENSE", license)?)),
        None => None,
    };
    let mut out = String::new();
    for block in &blocks {
        for line in block {
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    if let Some(line) = license_line {
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

/// What parsing a built Modelfile must give back: the spec itself.
fn oracle_commands(spec: &Spec) -> Vec<(String, String)> {
    let mut out = vec![("model".to_string(), spec.from.clone().unwrap())];
    for a in &spec.adapters {
        out.push(("adapter".to_string(), a.clone()));
    }
    for p in &spec.params {
        out.extend(oracle_params(p));
    }
    if let Some(s) = &spec.system {
        out.push(("system".to_string(), s.clone()));
    }
    if let Some(t) = &spec.template {
        out.push(("template".to_string(), t.clone()));
    }
    for (role, content) in &spec.messages {
        let role = match role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push(("message".to_string(), format!("{role}: {content}")));
    }
    if let Some(l) = &spec.license {
        out.push(("license".to_string(), l.clone()));
    }
    out
}

fn pairs(cmds: &[ModelfileCommand]) -> Vec<(String, String)> {
    cmds.iter()
        .map(|c| (c.name.clone(), c.args.clone()))
        .collect()
}

#[derive(Default)]
struct Tally {
    built_ok: usize,
    built_missing_from: usize,
    built_refused: usize,
    round_trips: usize,
    parse_ok: usize,
    parse_err: usize,
    checks: usize,
}

fn check_spec(spec: &Spec, tally: &mut Tally) {
    let expected = oracle_build(spec);
    let builder = make_builder(spec.clone());
    let got = measure(|| black_box(&builder).build());
    // The same builder gives the same answer again.
    let again = measure(|| black_box(&builder).build());
    match (&expected, &got, &again) {
        (Expected::Text(exp), Ok(text), Ok(second)) => {
            assert_eq!(exp, text, "Modelfile text differs");
            assert_eq!(text, second, "build is not repeatable");
            tally.built_ok += 1;
            let parsed = measure(|| parse_modelfile(black_box(text)));
            let parsed = parsed.unwrap_or_else(|e| panic!("built Modelfile must parse: {e}"));
            assert_eq!(pairs(&parsed), oracle_commands(spec), "round trip differs");
            tally.round_trips += 1;
        }
        (
            Expected::MissingFrom,
            Err(ModelfileError::MissingFrom),
            Err(ModelfileError::MissingFrom),
        ) => {
            let e = got.as_ref().unwrap_err();
            assert_eq!(
                e.to_string(),
                "FROM instruction is required - specify a base model"
            );
            tally.built_missing_from += 1;
        }
        (
            Expected::Refused((what, reason)),
            Err(ModelfileError::Unrepresentable {
                what: got_what,
                reason: got_reason,
            }),
            Err(ModelfileError::Unrepresentable { .. }),
        ) => {
            assert_eq!(what, got_what);
            assert_eq!(reason, got_reason);
            let e = got.as_ref().unwrap_err();
            assert_eq!(
                e.to_string(),
                format!("{what} cannot be written to a Modelfile: {reason}")
            );
            tally.built_refused += 1;
        }
        _ => panic!("build outcome differs from the oracle"),
    }
    tally.checks += 1;
}

// ---------------------------------------------------------- parser oracle ----

enum Want {
    Cmds(&'static [(&'static str, &'static str)]),
    Err(&'static str),
}

const TABLE: &[(&str, Want)] = &[
    ("FROM m\n", Want::Cmds(&[("model", "m")])),
    (
        "from M\nSystem \"hi there\"\nPARAMETER Num_Ctx 4096\n",
        Want::Cmds(&[("model", "M"), ("system", "hi there"), ("Num_Ctx", "4096")]),
    ),
    (
        "\u{feff}# c\r\n\r\nFROM ./m.gguf\r\nPARAMETER stop \"</s>\"\r\nMESSAGE user hello world\r\n",
        Want::Cmds(&[
            ("model", "./m.gguf"),
            ("stop", "</s>"),
            ("message", "user: hello world"),
        ]),
    ),
    (
        "FROM m\nSYSTEM \"\"\"\nLine one\nLine two\n\"\"\"\n",
        Want::Cmds(&[("model", "m"), ("system", "\nLine one\nLine two\n")]),
    ),
    (
        "FROM m   \nTEMPLATE \"\"\"{{ .Prompt }}\"\"\"",
        Want::Cmds(&[("model", "m"), ("template", "{{ .Prompt }}")]),
    ),
    ("FROM a b c\n", Want::Cmds(&[("model", "a b c")])),
    (
        "FROM m\nADAPTER x.gguf\nDRAFT d\nREQUIRES 0.1\nCAPABILITY vision\n",
        Want::Cmds(&[
            ("model", "m"),
            ("adapter", "x.gguf"),
            ("draft", "d"),
            ("requires", "0.1"),
            ("capability", "vision"),
        ]),
    ),
    (
        "FROM m\nSYSTEM a\u{200b}b\n",
        Want::Cmds(&[("model", "m"), ("system", "ab")]),
    ),
    (
        "FROM m\nSYSTEM  spaced   out  \n",
        Want::Cmds(&[("model", "m"), ("system", "spaced   out")]),
    ),
    (
        "FROM m\nMESSAGE assistant \"\"\"x\ny\"\"\"\n",
        Want::Cmds(&[("model", "m"), ("message", "assistant: x\ny")]),
    ),
    (
        "FROM m\nLICENSE say \"hi\"\n",
        Want::Cmds(&[("model", "m"), ("license", "say \"hi\"")]),
    ),
    (
        "FROM m\nPARAMETER stop \"\"\"a\"b\"\"\"\nPARAMETER stop \"\"\n",
        Want::Cmds(&[("model", "m"), ("stop", "a\"b"), ("stop", "")]),
    ),
    (
        "FROM m\nSYSTEM \"line\tone\"\n",
        Want::Cmds(&[("model", "m"), ("system", "line\tone")]),
    ),
    (
        "SYSTEM hi\n",
        Want::Err("FROM instruction is required - specify a base model"),
    ),
    (
        "",
        Want::Err("FROM instruction is required - specify a base model"),
    ),
    (
        "# only a comment\n\n   \n",
        Want::Err("FROM instruction is required - specify a base model"),
    ),
    (
        "FROM m\nBOGUS x\n",
        Want::Err("Modelfile line 2: unknown command"),
    ),
    (
        "FROM m\nMESSAGE robot hi\n",
        Want::Err(
            "Modelfile line 2: message role must be one of \"system\", \"user\", or \"assistant\"",
        ),
    ),
    (
        "FROM m\nSYSTEM \"\"\"never closed\n",
        Want::Err("Modelfile line 3: unexpected end of file"),
    ),
    (
        "FROM",
        Want::Err("Modelfile line 1: unexpected end of file"),
    ),
    (
        "FROM m\nPARAMETER\n",
        Want::Err("Modelfile line 3: unknown command"),
    ),
    (
        "FROM m\nPARAMETER a-b 1\n",
        Want::Err("Modelfile line 2: unexpected end of file"),
    ),
    (
        "FROM m\nSYSTEM \"unterminated\n",
        Want::Err("Modelfile line 3: unexpected end of file"),
    ),
];

fn check_table(tally: &mut Tally) {
    for (text, want) in TABLE {
        let got = measure(|| parse_modelfile(black_box(text)));
        match (want, got) {
            (Want::Cmds(exp), Ok(cmds)) => {
                let exp: Vec<(String, String)> = exp
                    .iter()
                    .map(|(n, a)| (n.to_string(), a.to_string()))
                    .collect();
                assert_eq!(pairs(&cmds), exp, "parse of {text:?}");
                tally.parse_ok += 1;
            }
            (Want::Err(msg), Err(e)) => {
                assert_eq!(&e.to_string(), msg, "parse error of {text:?}");
                tally.parse_err += 1;
            }
            (_, other) => panic!("parse of {text:?} gave {other:?}"),
        }
        tally.checks += 1;
    }
}

// -------------------------------------------- generated Modelfiles (parser) ----

/// A random upper/lower-case spelling of an instruction word.
fn random_case(rng: &mut Rng, word: &str) -> String {
    word.chars()
        .map(|c| {
            if rng.chance(50) {
                c.to_ascii_uppercase()
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// A Modelfile written in the many forms Ollama accepts, and the commands it
/// must parse to.
fn make_modelfile(rng: &mut Rng) -> (String, Vec<(String, String)>) {
    let eol = if rng.chance(35) { "\r\n" } else { "\n" };
    let mut text = String::new();
    let mut want = Vec::new();
    if rng.chance(15) {
        text.push('\u{feff}');
    }
    let lines = rng.range(1, 14);
    let from_at = rng.below(lines);
    for i in 0..lines {
        // Noise lines.
        while rng.chance(25) {
            match rng.below(3) {
                0 => text.push_str(&format!("# {}{eol}", words(rng, PLAIN_WORDS, 0, 4))),
                1 => text.push_str(&format!("{}{eol}", " \t".repeat(rng.below(3)))),
                _ => text.push_str(&format!("   # indented comment{eol}")),
            }
        }
        let trailing = |rng: &mut Rng| match rng.below(4) {
            0 => "  ",
            1 => "\t",
            _ => "",
        };
        if i == from_at {
            let value = rng.pick(FROMS).to_string();
            let spell = random_case(rng, "from");
            let value = if value.contains('\\') || value.starts_with('"') {
                "base".to_string()
            } else {
                value
            };
            text.push_str(&format!("{spell} {value}{}{eol}", trailing(rng)));
            want.push(("model".to_string(), value));
            continue;
        }
        match rng.below(8) {
            0 => {
                let value = words(rng, PLAIN_WORDS, 1, 4);
                let spell = random_case(rng, "adapter");
                text.push_str(&format!("{spell} {value}{}{eol}", trailing(rng)));
                want.push(("adapter".to_string(), value));
            }
            1 | 2 => {
                let name = rng.pick(&["temperature", "num_ctx", "stop", "Top_K", "x9"]);
                let spell = random_case(rng, "parameter");
                if rng.chance(50) {
                    let value = words(rng, PLAIN_WORDS, 1, 3);
                    text.push_str(&format!("{spell} {name} \"{value}\"{eol}"));
                    want.push((name.to_string(), value));
                } else {
                    let value = format!("{}", rng.below(5000));
                    text.push_str(&format!("{spell} {name} {value}{}{eol}", trailing(rng)));
                    want.push((name.to_string(), value));
                }
            }
            3..=5 => {
                let word = *rng.pick(&["system", "template", "license"]);
                let spell = random_case(rng, word);
                let inner: Vec<String> = (0..rng.range(1, 4))
                    .map(|_| words(rng, PLAIN_WORDS, 1, 5))
                    .collect();
                if rng.chance(60) {
                    let value = inner.join(eol);
                    text.push_str(&format!("{spell} \"\"\"{value}\"\"\"{eol}"));
                    want.push((word.to_string(), value));
                } else if rng.chance(50) {
                    let value = inner[0].clone();
                    text.push_str(&format!("{spell} \"{value}\"{eol}"));
                    want.push((word.to_string(), value));
                } else {
                    let value = inner[0].clone();
                    text.push_str(&format!("{spell} {value}{}{eol}", trailing(rng)));
                    want.push((word.to_string(), value));
                }
            }
            6 => {
                let role = *rng.pick(&["system", "user", "assistant"]);
                let spell = random_case(rng, "message");
                let value = words(rng, PLAIN_WORDS, 1, 4);
                if rng.chance(50) {
                    text.push_str(&format!("{spell} {role} \"\"\"{value}\"\"\"{eol}"));
                } else {
                    text.push_str(&format!("{spell} {role} {value}{eol}"));
                }
                want.push(("message".to_string(), format!("{role}: {value}")));
            }
            _ => {
                let word = *rng.pick(&["draft", "renderer", "parser", "requires", "capability"]);
                let spell = random_case(rng, word);
                let value = words(rng, PLAIN_WORDS, 1, 2);
                text.push_str(&format!("{spell} {value}{eol}"));
                want.push((word.to_string(), value));
            }
        }
    }
    (text, want)
}

fn mutate(rng: &mut Rng, text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    for _ in 0..rng.range(1, 4) {
        if chars.is_empty() {
            break;
        }
        let at = rng.below(chars.len());
        match rng.below(6) {
            0 => {
                chars.remove(at);
            }
            1 => chars.insert(
                at,
                *rng.pick(&['"', '\n', '\r', ' ', '#', '\t', 'x', '\u{200b}', '\0', '-']),
            ),
            2 => chars[at] = *rng.pick(&['"', '\n', ' ', 'Z', '\u{e9}']),
            3 => chars.truncate(at),
            4 => {
                let c = chars[at];
                chars.insert(at, c);
            }
            _ => {
                let other = rng.below(chars.len());
                chars.swap(at, other);
            }
        }
    }
    chars.into_iter().collect()
}

fn check_generated(rng: &mut Rng, tally: &mut Tally) {
    let (text, want) = make_modelfile(rng);
    let got = measure(|| parse_modelfile(black_box(&text)));
    match got {
        Ok(cmds) => {
            if want.iter().any(|(n, _)| n == "model") {
                assert_eq!(pairs(&cmds), want, "generated Modelfile {text:?}");
            }
            tally.parse_ok += 1;
        }
        Err(e) => panic!("generated Modelfile {text:?} was refused: {e}"),
    }
    tally.checks += 1;

    for _ in 0..3 {
        let broken = mutate(rng, &text);
        let first = measure(|| parse_modelfile(black_box(&broken)));
        let second = parse_modelfile(&broken);
        let eols = broken.chars().filter(|c| matches!(c, '\r' | '\n')).count();
        match (first, second) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a, b, "parse is not repeatable for {broken:?}");
                assert!(a.iter().any(|c| c.name == "model"), "no FROM in {broken:?}");
                assert!(a.iter().all(|c| !c.name.is_empty()));
                tally.parse_ok += 1;
            }
            (Err(a), Err(b)) => {
                assert_eq!(a.to_string(), b.to_string());
                match a {
                    ModelfileError::Parse { line, message } => {
                        assert!((1..=1 + eols).contains(&line), "line {line} of {broken:?}");
                        assert!(!message.is_empty());
                    }
                    ModelfileError::MissingFrom => {}
                    other => panic!("unexpected error {other} for {broken:?}"),
                }
                tally.parse_err += 1;
            }
            _ => panic!("parse outcome flips between calls for {broken:?}"),
        }
        tally.checks += 1;
    }
}

// -------------------------------------------------------------------- run ----

fn run_pass(pass: u64) -> Tally {
    let mut rng = Rng(0x0110_0F11_E5EE_D000 ^ (pass.wrapping_mul(0xD1B5_4A32_D192_ED03)));
    let mut tally = Tally::default();

    // Hand-picked builder inputs in every regime.
    let fixed = Spec {
        from: Some("./model.gguf".into()),
        from_model: false,
        adapters: vec!["./lora.gguf".into()],
        params: vec![
            PSpec::Temp(0.7),
            PSpec::NumCtx(4096),
            PSpec::TopK(40),
            PSpec::TopP(0.9),
            PSpec::Stop("<|im_end|>".into()),
            PSpec::Stop("two\nlines".into()),
            PSpec::Typed(Parameter::Stop(vec!["a".into(), " b ".into()])),
            PSpec::Typed(Parameter::PenalizeNewline(true)),
            PSpec::Raw("custom_key".into(), "".into()),
        ],
        system: Some("You are helpful.\nBe brief.".into()),
        template: Some(templates::LLAMA3_CHAT.into()),
        messages: vec![
            (Role::User, "Hi".into()),
            (Role::Assistant, "Hello, \"friend\"".into()),
        ],
        license: Some("MIT\n\nCopyright".into()),
    };
    check_spec(&fixed, &mut tally);
    let mut minimal = fixed.clone();
    minimal.adapters.clear();
    minimal.params.clear();
    minimal.system = None;
    minimal.template = None;
    minimal.messages.clear();
    minimal.license = None;
    check_spec(&minimal, &mut tally);
    let mut no_from = minimal.clone();
    no_from.from = None;
    check_spec(&no_from, &mut tally);

    for _ in 0..360 {
        let spec = make_spec(&mut rng);
        check_spec(&spec, &mut tally);
    }

    check_table(&mut tally);
    for _ in 0..90 {
        check_generated(&mut rng, &mut tally);
    }
    tally
}

fn main() {
    let mut total = Tally::default();
    for pass in 0..2u64 {
        let before = LIVE.load(Relaxed);
        let tally = run_pass(pass);
        assert_eq!(
            before,
            LIVE.load(Relaxed),
            "heap leak detected in pass {pass}"
        );
        total.built_ok += tally.built_ok;
        total.built_missing_from += tally.built_missing_from;
        total.built_refused += tally.built_refused;
        total.round_trips += tally.round_trips;
        total.parse_ok += tally.parse_ok;
        total.parse_err += tally.parse_err;
        total.checks += tally.checks;
    }
    assert!(total.checks >= 1_000, "too few checks: {}", total.checks);
    assert!(
        total.built_ok >= 400,
        "too few built files: {}",
        total.built_ok
    );
    assert!(
        total.built_refused >= 60,
        "too few refusals: {}",
        total.built_refused
    );
    assert!(total.built_missing_from >= 10);
    assert_eq!(total.round_trips, total.built_ok);
    assert!(total.parse_ok >= 300 && total.parse_err >= 100);
    println!("{{\"score\":{}}}", SCORE.load(Relaxed));
}
