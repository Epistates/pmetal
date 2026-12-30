//! Execute upstream Jinja chat templates from `tokenizer_config.json`.
//!
//! HuggingFace models ship a Jinja template string that fully describes how
//! `messages` map to the tokenized prompt, including model-specific default
//! system messages, tool formatting, thinking-mode toggles, and dynamic
//! fields like the current date (Llama 3). Re-implementing each template
//! in Rust by hand is brittle — upstream Gemma 4 alone uses ~200 lines of
//! Jinja with macros, namespaces, and nested control flow.
//!
//! This module wraps [`minijinja`] + `minijinja-contrib` to execute those
//! templates directly. The result is a bit-exact match against
//! `transformers.AutoTokenizer.apply_chat_template(...)` for every model in
//! the parity audit suite.
//!
//! Design notes:
//!
//! * **Python-compatible attribute access.** HF templates use `message.role`,
//!   `message['role']`, and `messages[0]`. We enable the `pycompat` syntax
//!   support from `minijinja-contrib` so dict / attr access just works.
//! * **`strftime_now`** is installed as a function formatting the current
//!   UTC time with `jiff` — Llama 3.1/3.2 uses it to inject
//!   `Today Date: <today>` into its default system block.
//! * **`raise_exception`** is a no-op that returns an error message — HF
//!   templates use it to assert invariants that we should surface as a
//!   render failure rather than panic.
//! * **bos/eos tokens** are passed in as globals because templates often
//!   concatenate `bos_token + '<|turn>user…'` rather than having the
//!   tokenizer add them post-hoc.
//! * **Custom prefill (`add_generation_prompt`)** and `enable_thinking` are
//!   the two main knobs callers flip.
//! * **Template kwargs** ([`JinjaRenderOptions::template_kwargs`]) land in
//!   the render context exactly as `apply_chat_template(..., **kwargs)`
//!   passes them: next to the tokenizer's special tokens, which they
//!   override. That is how a template reads `reasoning_effort`,
//!   `preserve_thinking`, `model_identity` and the like.
//! * **Same environment as transformers**: `trim_blocks` and `lstrip_blocks`
//!   on, `{% break %}` / `{% continue %}` available, and a `tojson` that is
//!   Python's `json.dumps` (`", "` / `": "` separators, no HTML escaping)
//!   rather than minijinja's compact, HTML-safe one.

use minijinja::value::{Kwargs, Serde, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde::Serialize;
use std::cell::RefCell;
use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

/// Maximum rendered chat template output size in bytes (8 MiB).
///
/// Prevents doubling-loop DoS attacks in untrusted `tokenizer_config.json`
/// templates while remaining far larger than any legitimate chat prompt.
pub const MAX_RENDER_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// Maximum container nesting depth permitted by `tojson`.
const MAX_TOJSON_DEPTH: usize = 64;

/// Maximum recursion depth allowed for Jinja macro/include evaluation.
const MAX_JINJA_RECURSION_DEPTH: usize = 128;

/// Evaluation fuel budget for Jinja template rendering.
const JINJA_FUEL_LIMIT: u64 = 1_000_000;

/// Context variable names injected when preserving `{% generation %}` spans.
const GEN_OPEN_VAR: &str = "__pmetal_gen_open";
const GEN_CLOSE_VAR: &str = "__pmetal_gen_close";

/// Context names `apply_chat_template` binds itself. A template kwarg of the
/// same name is a `TypeError` there ("got multiple values for keyword
/// argument"), so it is refused here too.
pub const RESERVED_TEMPLATE_KWARGS: &[&str] =
    &["messages", "tools", "documents", "add_generation_prompt"];

/// A single chat message in the shape HF Jinja templates expect.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct JinjaMessage {
    /// `"user"` / `"assistant"` / `"system"` / `"tool"`.
    pub role: String,
    /// The message's content: a string, or a list of `{"type": "text" |
    /// "image" | "video", ...}` items for a message carrying media. Tools-only
    /// messages can set this to an empty string.
    pub content: serde_json::Value,
    /// The thinking that preceded an assistant turn's `content`, kept apart
    /// from it. Templates that render thinking themselves (Qwen3, Qwen3.5
    /// and later) read `message.reasoning_content`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Structured tool calls (serialized as a list of objects). Kept
    /// optional so the default case stays zero-overhead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// Tool call response payload (role="tool").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl JinjaMessage {
    fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: serde_json::Value::String(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
    /// Build a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
    /// Build a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
    /// Build an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Runtime options passed to the Jinja renderer.
#[derive(Debug, Clone, Default)]
pub struct JinjaRenderOptions {
    /// `add_generation_prompt` — when true, emits the assistant generation
    /// prefill (e.g. `<|turn>model\n` for Gemma 4). Callers generating from
    /// a user turn almost always want this true.
    pub add_generation_prompt: bool,
    /// `enable_thinking` — controls whether reasoning-mode templates
    /// (Gemma 4, Qwen 3, DeepSeek R1) insert their `<|think|>` / `<think>`
    /// prefill. When set to `Some(v)` the value is exposed verbatim; when
    /// `None` it's absent from the context (so templates that probe
    /// `enable_thinking is defined` see it as undefined).
    pub enable_thinking: Option<bool>,
    /// Optional tool definitions. Passed verbatim as `tools` in the
    /// template context. Each entry should already be in the shape HF
    /// expects (an object with `type`/`function` fields).
    pub tools: Option<Vec<serde_json::Value>>,
    /// Tokenizer's bos_token string, e.g. `<bos>`. Exposed as `bos_token`.
    pub bos_token: Option<String>,
    /// Tokenizer's eos_token string. Exposed as `eos_token`.
    pub eos_token: Option<String>,
    /// Extra keyword arguments for the template, the `**kwargs` of
    /// `apply_chat_template`: `reasoning_effort`, `preserve_thinking`, or
    /// anything else a template reads. They override `bos_token` /
    /// `eos_token` and `enable_thinking` of the same name; the names in
    /// [`RESERVED_TEMPLATE_KWARGS`] are refused.
    pub template_kwargs: serde_json::Map<String, serde_json::Value>,
    /// Optional `YYYY-MM-DD` override for `strftime_now(...)` (midnight UTC)
    /// during this render. Avoids mutating `PMETAL_CHAT_TEMPLATE_FROZEN_DATE`
    /// in concurrent code.
    pub frozen_date: Option<String>,
}

/// The name a chat template is registered under in its environment.
const TEMPLATE_NAME: &str = "chat_template";

thread_local! {
    /// The environments built so far, by template source, cached per thread so
    /// Rayon dataset workers never contend on a global lock.
    static ENVIRONMENTS: RefCell<HashMap<EnvKey, Arc<Environment<'static>>>> =
        RefCell::new(HashMap::new());
    /// Thread-local `YYYY-MM-DD` override for `strftime_now` so tests can
    /// freeze dates without mutating process-global environment variables.
    static FROZEN_DATE: RefCell<Option<jiff::civil::Date>> = const { RefCell::new(None) };
    /// Remaining cumulative `tojson` output byte budget for the active render.
    static TOJSON_REMAINING_BYTES: RefCell<Option<usize>> = const { RefCell::new(None) };
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct EnvKey {
    src: Arc<str>,
    preserve_generation: bool,
}

struct ToJsonBudgetGuard {
    prev: Option<usize>,
}

impl ToJsonBudgetGuard {
    fn new(limit: usize) -> Self {
        let prev = TOJSON_REMAINING_BYTES.with(|cell| cell.replace(Some(limit)));
        Self { prev }
    }
}

impl Drop for ToJsonBudgetGuard {
    fn drop(&mut self) {
        TOJSON_REMAINING_BYTES.with(|cell| cell.replace(self.prev));
    }
}

struct BoundedWriter {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl BoundedWriter {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_bytes,
        }
    }

    fn into_string(self) -> Result<String, String> {
        String::from_utf8(self.buf).map_err(|e| format!("render: invalid UTF-8 output: {e}"))
    }
}

impl io::Write for BoundedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "chat template output exceeded maximum size of {} bytes",
                    self.max_bytes
                ),
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FrozenDateGuard {
    prev: Option<jiff::civil::Date>,
}

impl FrozenDateGuard {
    fn set(date: Option<jiff::civil::Date>) -> Self {
        let prev = FROZEN_DATE.with(|cell| cell.replace(date));
        Self { prev }
    }
}

impl Drop for FrozenDateGuard {
    fn drop(&mut self) {
        FROZEN_DATE.with(|cell| cell.replace(self.prev));
    }
}

/// Run `f` on the current thread with `strftime_now` frozen at `date` (`YYYY-MM-DD`, UTC midnight).
///
/// # Errors
/// Returns an error if `date` is not a valid `YYYY-MM-DD` civil date.
pub fn with_frozen_date<R>(date: &str, f: impl FnOnce() -> R) -> Result<R, String> {
    let parsed = date
        .parse::<jiff::civil::Date>()
        .map_err(|e| format!("invalid frozen_date {date:?}: {e}"))?;
    let _guard = FrozenDateGuard::set(Some(parsed));
    Ok(f())
}

/// Most distinct templates kept compiled per thread; a thread that renders
/// more starts over rather than growing.
const MAX_CACHED_TEMPLATES: usize = 32;

/// The environment holding `jinja_src`, compiled once per thread and shared.
fn environment_for(
    jinja_src: &str,
    preserve_generation: bool,
) -> Result<Arc<Environment<'static>>, String> {
    let lookup = EnvKey {
        src: Arc::from(jinja_src),
        preserve_generation,
    };
    if let Some(env) = ENVIRONMENTS.with(|cache| cache.borrow().get(&lookup).map(Arc::clone)) {
        return Ok(env);
    }
    let env = Arc::new(build_environment(jinja_src, preserve_generation)?);
    ENVIRONMENTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= MAX_CACHED_TEMPLATES {
            cache.clear();
        }
        cache.insert(lookup, Arc::clone(&env));
    });
    Ok(env)
}

/// An environment configured the way transformers compiles chat templates,
/// with `jinja_src` registered in it.
fn build_environment(
    jinja_src: &str,
    preserve_generation: bool,
) -> Result<Environment<'static>, String> {
    let mut env = Environment::new();
    // Bound evaluation fuel and recursion depth so untrusted
    // `tokenizer_config.json` chat templates cannot hang or DoS the process
    // with exponential loops or deep macro recursion.
    env.set_fuel(Some(JINJA_FUEL_LIMIT));
    env.set_recursion_limit(MAX_JINJA_RECURSION_DEPTH);
    // transformers compiles chat templates with `trim_blocks=True,
    // lstrip_blocks=True`: the newline after a block tag and the whitespace
    // before one are dropped. Templates that write every tag with `-` render
    // the same either way; Llama 3.2 Vision's does not, and without these its
    // prompt gained a newline after `<|begin_of_text|>`.
    let syntax = env
        .syntax()
        .to_builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()
        .map_err(|e| format!("syntax: {e}"))?;
    env.set_syntax(syntax);
    // ...and with its own `tojson`, Python's `json.dumps`.
    env.add_filter("tojson", py_tojson);
    // `pycompat` lets templates use Python-style attribute access on dicts
    // (e.g. `message.role` and `message['role']` interchangeably), which
    // HF templates rely on heavily.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

    // `now()` and the date filters.
    minijinja_contrib::add_to_environment(&mut env);

    // HF templates call `raise_exception(...)` to signal invalid input.
    // minijinja's built-in `raise_exception` isn't available, so install a
    // tiny shim that turns it into a template error.
    env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });

    // `strftime_now(fmt)`, which transformers installs and Llama 3.1/3.2 use
    // for `Today Date: ...`. minijinja-contrib has no such function.
    env.add_function("strftime_now", |fmt: String| -> Result<String, Error> {
        now_strftime(&fmt).map_err(|e| Error::new(ErrorKind::InvalidOperation, e))
    });

    env.add_filter("dictsort", py_dictsort);

    let preprocessed = rewrite_generation_tags(jinja_src, preserve_generation);
    env.add_template_owned(TEMPLATE_NAME, preprocessed.into_owned())
        .map_err(|e| format!("compile: {e}"))?;
    Ok(env)
}

/// Return whether `jinja_src` contains any `{% generation %}` /
/// `{% endgeneration %}` block tag.
pub(crate) fn has_generation_tags(src: &str) -> bool {
    if !src.contains("generation") {
        return false;
    }
    let mut rest = src;
    while let Some(open) = rest.find("{%") {
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("%}") else {
            break;
        };
        let keyword = after_open[..close].trim_matches(|c: char| c == '-' || c.is_whitespace());
        if keyword == "generation" || keyword == "endgeneration" {
            return true;
        }
        rest = &after_open[close + 2..];
    }
    false
}

/// Rewrite Hugging Face's `{% generation %}` / `{% endgeneration %}` block tags.
///
/// When `preserve_markers` is `false`, the tags are stripped so during string
/// rendering they act as transparent wrappers (honoring `-` trim modifiers).
/// When `preserve_markers` is `true`, each tag is replaced with a variable
/// interpolation emitting the caller-supplied collision-free sentinel marker,
/// honoring both explicit `-` modifiers and `trim_blocks` / `lstrip_blocks`, so
/// training loss spans can be recovered in a single Jinja render pass.
fn rewrite_generation_tags(src: &str, preserve_markers: bool) -> std::borrow::Cow<'_, str> {
    if !src.contains("generation") {
        return std::borrow::Cow::Borrowed(src);
    }
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let mut changed = false;
    while let Some(open) = rest.find("{%") {
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("%}") else {
            break;
        };
        let tag_inner = &after_open[..close];
        let trim_left = tag_inner.starts_with('-');
        let trim_right = tag_inner.ends_with('-');
        let keyword = tag_inner.trim_matches(|c: char| c == '-' || c.is_whitespace());
        if keyword == "generation" || keyword == "endgeneration" {
            changed = true;
            let before = if trim_left {
                rest[..open].trim_end()
            } else if preserve_markers {
                strip_lstrip_block(&rest[..open])
            } else {
                &rest[..open]
            };
            out.push_str(before);
            if preserve_markers {
                let var = if keyword == "generation" {
                    GEN_OPEN_VAR
                } else {
                    GEN_CLOSE_VAR
                };
                out.push_str("{{ ");
                out.push_str(var);
                out.push_str(" }}");
            }
            rest = &after_open[close + 2..];
            if trim_right {
                rest = rest.trim_start();
            } else if preserve_markers {
                rest = rest
                    .strip_prefix("\r\n")
                    .or_else(|| rest.strip_prefix('\n'))
                    .unwrap_or(rest);
            }
        } else {
            let tag_end = open + 2 + close + 2;
            out.push_str(&rest[..tag_end]);
            rest = &rest[tag_end..];
        }
    }
    if !changed {
        std::borrow::Cow::Borrowed(src)
    } else {
        out.push_str(rest);
        std::borrow::Cow::Owned(out)
    }
}

/// Apply Jinja `lstrip_blocks` semantics: strip leading spaces/tabs immediately
/// before a block tag when nothing else precedes it on that line.
fn strip_lstrip_block(before: &str) -> &str {
    let line_start = before.rfind('\n').map_or(0, |idx| idx + 1);
    if before[line_start..]
        .bytes()
        .all(|b| b == b' ' || b == b'\t')
    {
        &before[..line_start]
    } else {
        before
    }
}

/// Choose a pair of sentinel markers that do not appear anywhere in the
/// template source or serialized inputs.
fn choose_generation_markers(
    jinja_src: &str,
    messages: &[JinjaMessage],
    options: &JinjaRenderOptions,
) -> (String, String) {
    let mut attempt = 0u64;
    loop {
        let open = format!("\u{E000}PM_GEN_O_{attempt}\u{E001}");
        let close = format!("\u{E000}PM_GEN_C_{attempt}\u{E001}");
        if !inputs_contain_markers(jinja_src, messages, options, &open, &close) {
            return (open, close);
        }
        attempt += 1;
    }
}

fn inputs_contain_markers(
    jinja_src: &str,
    messages: &[JinjaMessage],
    options: &JinjaRenderOptions,
    open: &str,
    close: &str,
) -> bool {
    let hit = |s: &str| s.contains(open) || s.contains(close);
    let value_hit = |v: &serde_json::Value| {
        let s = v.to_string();
        hit(&s)
    };
    if hit(jinja_src)
        || options.bos_token.as_deref().is_some_and(hit)
        || options.eos_token.as_deref().is_some_and(hit)
    {
        return true;
    }
    if messages.iter().any(|m| {
        hit(&m.role)
            || value_hit(&m.content)
            || m.reasoning_content.as_deref().is_some_and(hit)
            || m.tool_call_id.as_deref().is_some_and(hit)
            || m.tool_calls
                .as_ref()
                .is_some_and(|calls| calls.iter().any(value_hit))
    }) {
        return true;
    }
    if options
        .tools
        .as_ref()
        .is_some_and(|tools| tools.iter().any(value_hit))
    {
        return true;
    }
    options
        .template_kwargs
        .iter()
        .any(|(k, v)| hit(k) || value_hit(v))
}

/// Strip sentinel markers emitted by rewritten `{% generation %}` tags in a
/// single linear pass and return the clean string along with the byte ranges
/// of each generation block.
fn extract_generation_spans(
    raw: &str,
    open_marker: &str,
    close_marker: &str,
) -> Result<(String, Vec<Range<usize>>), String> {
    let mut clean = String::with_capacity(raw.len());
    let mut spans = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut rest = raw;

    loop {
        let next_open = rest.find(open_marker);
        let next_close = rest.find(close_marker);
        match (next_open, next_close) {
            (None, None) => {
                clean.push_str(rest);
                break;
            }
            (Some(o), None) => {
                clean.push_str(&rest[..o]);
                stack.push(clean.len());
                rest = &rest[o + open_marker.len()..];
            }
            (None, Some(c)) => {
                clean.push_str(&rest[..c]);
                let start = stack.pop().ok_or_else(|| {
                    "render: unmatched {% endgeneration %} tag in chat template".to_string()
                })?;
                if stack.is_empty() {
                    spans.push(start..clean.len());
                }
                rest = &rest[c + close_marker.len()..];
            }
            (Some(o), Some(c)) if o < c => {
                clean.push_str(&rest[..o]);
                stack.push(clean.len());
                rest = &rest[o + open_marker.len()..];
            }
            (Some(_), Some(c)) => {
                clean.push_str(&rest[..c]);
                let start = stack.pop().ok_or_else(|| {
                    "render: unmatched {% endgeneration %} tag in chat template".to_string()
                })?;
                if stack.is_empty() {
                    spans.push(start..clean.len());
                }
                rest = &rest[c + close_marker.len()..];
            }
        }
    }

    if !stack.is_empty() {
        return Err("render: unclosed {% generation %} tag in chat template".to_string());
    }
    Ok((clean, spans))
}

/// Jinja2 `dictsort(value, case_sensitive=false, by='key', reverse=false)` filter.
fn py_dictsort(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let case_sensitive: Option<bool> = kwargs.get("case_sensitive")?;
    let by: Option<String> = kwargs.get("by")?;
    let reverse: Option<bool> = kwargs.get("reverse")?;
    kwargs.assert_all_used()?;

    let case_sensitive = case_sensitive.unwrap_or(false);
    let by_value = match by.as_deref().unwrap_or("key") {
        "key" => false,
        "value" => true,
        other => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("dictsort: invalid `by` argument {other:?}, expected 'key' or 'value'"),
            ));
        }
    };
    let reverse = reverse.unwrap_or(false);

    let mut pairs: Vec<(Value, Value)> = Vec::new();
    for key in value.try_iter()? {
        let val = value.get_item(&key)?;
        pairs.push((key, val));
    }

    let cmp_key = |pair: &(Value, Value)| -> (bool, String) {
        let target = if by_value { &pair.1 } else { &pair.0 };
        let s = target.to_string();
        if case_sensitive {
            (false, s)
        } else {
            (false, s.to_lowercase())
        }
    };

    pairs.sort_by(|a, b| {
        let ord = if by_value {
            let (ta, tb) = (&a.1, &b.1);
            if !case_sensitive && ta.kind() == ValueKind::String && tb.kind() == ValueKind::String {
                cmp_key(a).1.cmp(&cmp_key(b).1)
            } else {
                ta.cmp(tb)
            }
        } else {
            let (ta, tb) = (&a.0, &b.0);
            if !case_sensitive && ta.kind() == ValueKind::String && tb.kind() == ValueKind::String {
                cmp_key(a).1.cmp(&cmp_key(b).1)
            } else {
                ta.cmp(tb)
            }
        };
        if reverse { ord.reverse() } else { ord }
    });

    Ok(Value::from(
        pairs
            .into_iter()
            .map(|(k, v)| Value::from(vec![k, v]))
            .collect::<Vec<_>>(),
    ))
}

/// Render a HuggingFace chat-template Jinja string into a prompt.
///
/// Returns the rendered string on success, or an error containing the
/// Jinja error chain on failure. The caller is responsible for tokenizing
/// the result (pmetal's `Tokenizer::encode` handles the embedded special
/// tokens correctly — see the Gemma 4 investigation).
pub fn render_chat_template(
    jinja_src: &str,
    messages: &[JinjaMessage],
    options: &JinjaRenderOptions,
) -> Result<String, String> {
    render_chat_template_inner(jinja_src, messages, options, None)
}

/// Render a chat template in a single Jinja pass while preserving exact byte
/// ranges produced inside `{% generation %} ... {% endgeneration %}` blocks.
pub(crate) fn render_chat_template_with_generation_spans(
    jinja_src: &str,
    messages: &[JinjaMessage],
    options: &JinjaRenderOptions,
) -> Result<(String, Vec<Range<usize>>), String> {
    let (open_marker, close_marker) = choose_generation_markers(jinja_src, messages, options);
    let raw = render_chat_template_inner(
        jinja_src,
        messages,
        options,
        Some((open_marker.as_str(), close_marker.as_str())),
    )?;
    extract_generation_spans(&raw, &open_marker, &close_marker)
}

fn render_chat_template_inner(
    jinja_src: &str,
    messages: &[JinjaMessage],
    options: &JinjaRenderOptions,
    markers: Option<(&str, &str)>,
) -> Result<String, String> {
    if let Some(key) = options
        .template_kwargs
        .keys()
        .find(|key| RESERVED_TEMPLATE_KWARGS.contains(&key.as_str()))
    {
        return Err(format!(
            "template kwarg `{key}` is not allowed: the renderer sets it itself"
        ));
    }

    let env = environment_for(jinja_src, markers.is_some())?;
    let tmpl = env
        .get_template(TEMPLATE_NAME)
        .map_err(|e| format!("lookup: {e}"))?;

    // Build the context the way `apply_chat_template` does: the special
    // tokens, then the caller's kwargs over them, then the four names it
    // binds itself. `enable_thinking` is omitted when the caller passes
    // `None`, so `enable_thinking is defined` evaluates to false.
    let mut ctx: Vec<(String, Value)> = vec![
        (
            "bos_token".into(),
            Value::from(options.bos_token.clone().unwrap_or_default()),
        ),
        (
            "eos_token".into(),
            Value::from(options.eos_token.clone().unwrap_or_default()),
        ),
    ];
    if let Some(thinking) = options.enable_thinking {
        ctx.push(("enable_thinking".into(), Value::from(thinking)));
    }
    for (key, value) in &options.template_kwargs {
        ctx.retain(|(existing, _)| existing != key);
        ctx.push((key.clone(), Value::from(Serde(value))));
    }
    let tools_value = match options.tools.as_ref() {
        Some(t) => Value::from(Serde(t)),
        None => Value::from(()),
    };
    ctx.extend([
        ("messages".into(), Value::from(Serde(messages))),
        ("tools".into(), tools_value),
        ("documents".into(), Value::from(())),
        (
            "add_generation_prompt".into(),
            Value::from(options.add_generation_prompt),
        ),
    ]);
    if let Some((open_marker, close_marker)) = markers {
        ctx.retain(|(existing, _)| existing != GEN_OPEN_VAR && existing != GEN_CLOSE_VAR);
        ctx.push((GEN_OPEN_VAR.into(), Value::from(open_marker)));
        ctx.push((GEN_CLOSE_VAR.into(), Value::from(close_marker)));
    }

    let _frozen_guard = options
        .frozen_date
        .as_deref()
        .and_then(|v| v.parse::<jiff::civil::Date>().ok())
        .map(|d| FrozenDateGuard::set(Some(d)));
    let _tojson_guard = ToJsonBudgetGuard::new(MAX_RENDER_OUTPUT_BYTES);

    let mut writer = BoundedWriter::new(MAX_RENDER_OUTPUT_BYTES);
    tmpl.render_captured_to(Value::from_pairs(ctx), &mut writer)
        .map_err(|e| format!("render: {e}"))?;
    writer.into_string()
}

/// `tojson` as transformers installs it: Python's
/// `json.dumps(x, ensure_ascii=False, indent=None, separators=None,
/// sort_keys=False)`, with each of those four as a keyword argument.
///
/// minijinja's own filter writes compact JSON with `<`, `>`, `&` and `'`
/// escaped for HTML, so every tool schema a template embedded came out
/// different from what the model was trained on.
fn py_tojson(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<Value> = kwargs.get("indent")?;
    let separators: Option<Value> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;

    let indent = match indent {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => match v.as_str() {
            Some(s) => {
                if s.len() > 64 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson: indent string exceeds 64 bytes",
                    ));
                }
                Some(s.to_string())
            }
            None => {
                let n = usize::try_from(v)?;
                if n > 64 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson: indent exceeds maximum of 64 spaces",
                    ));
                }
                Some(" ".repeat(n))
            }
        },
    };
    let (item_sep, key_sep) = match separators {
        Some(v) if !v.is_none() => {
            let parts: Vec<String> = v
                .try_iter()?
                .map(|p| p.as_str().map(str::to_string))
                .collect::<Option<_>>()
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson: separators must be two strings",
                    )
                })?;
            match <[String; 2]>::try_from(parts) {
                Ok([item, key]) => (item, key),
                Err(_) => {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson: separators must be two strings",
                    ));
                }
            }
        }
        // json.dumps: `(', ', ': ')`, or `(',', ': ')` when indenting.
        _ if indent.is_some() => (",".to_string(), ": ".to_string()),
        _ => (", ".to_string(), ": ".to_string()),
    };
    let remaining = TOJSON_REMAINING_BYTES
        .with(|cell| *cell.borrow())
        .unwrap_or(MAX_RENDER_OUTPUT_BYTES);
    let mut dumper = PyJsonDumper {
        ensure_ascii: ensure_ascii.unwrap_or(false),
        indent,
        item_sep,
        key_sep,
        sort_keys: sort_keys.unwrap_or(false),
        remaining_bytes: remaining,
    };
    let mut out = String::new();
    dumper.write(value, 0, &mut out)?;
    TOJSON_REMAINING_BYTES.with(|cell| {
        if let Some(slot) = cell.borrow_mut().as_mut() {
            *slot = dumper.remaining_bytes;
        }
    });
    Ok(Value::from_safe_string(out))
}

/// The encoder behind [`py_tojson`]: `json.dumps` byte for byte.
struct PyJsonDumper {
    ensure_ascii: bool,
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    sort_keys: bool,
    remaining_bytes: usize,
}

impl PyJsonDumper {
    #[inline]
    fn push_str(&mut self, out: &mut String, s: &str) -> Result<(), Error> {
        if s.len() > self.remaining_bytes {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!(
                    "tojson: cumulative output exceeded {} bytes limit",
                    MAX_RENDER_OUTPUT_BYTES
                ),
            ));
        }
        self.remaining_bytes -= s.len();
        out.push_str(s);
        Ok(())
    }

    #[inline]
    fn push_char(&mut self, out: &mut String, c: char) -> Result<(), Error> {
        let len = c.len_utf8();
        if len > self.remaining_bytes {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!(
                    "tojson: cumulative output exceeded {} bytes limit",
                    MAX_RENDER_OUTPUT_BYTES
                ),
            ));
        }
        self.remaining_bytes -= len;
        out.push(c);
        Ok(())
    }

    fn newline(&mut self, level: usize, out: &mut String) -> Result<(), Error> {
        if let Some(indent) = self.indent.clone() {
            self.push_char(out, '\n')?;
            for _ in 0..level {
                self.push_str(out, &indent)?;
            }
        }
        Ok(())
    }

    fn write(&mut self, value: &Value, level: usize, out: &mut String) -> Result<(), Error> {
        if level > MAX_TOJSON_DEPTH {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson: maximum nesting depth of {MAX_TOJSON_DEPTH} exceeded"),
            ));
        }
        match value.kind() {
            ValueKind::None => self.push_str(out, "null")?,
            ValueKind::Undefined => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson: Undefined is not JSON serializable",
                ));
            }
            ValueKind::Bool => {
                self.push_str(out, if value.is_true() { "true" } else { "false" })?
            }
            ValueKind::Number if value.is_integer() => {
                let s = value.to_string();
                self.push_str(out, &s)?;
            }
            ValueKind::Number => {
                let s = py_float_repr(f64::try_from(value.clone())?);
                self.push_str(out, &s)?;
            }
            ValueKind::String => self.write_str(value.as_str().unwrap_or_default(), out)?,
            ValueKind::Seq | ValueKind::Iterable => {
                let items: Vec<Value> = value.try_iter()?.collect();
                if items.is_empty() {
                    self.push_str(out, "[]")?;
                    return Ok(());
                }
                self.push_char(out, '[')?;
                let item_sep = self.item_sep.clone();
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        self.push_str(out, &item_sep)?;
                    }
                    self.newline(level + 1, out)?;
                    self.write(item, level + 1, out)?;
                }
                self.newline(level, out)?;
                self.push_char(out, ']')?;
            }
            ValueKind::Map => {
                let mut keys: Vec<Value> = value.try_iter()?.collect();
                if keys.is_empty() {
                    self.push_str(out, "{}")?;
                    return Ok(());
                }
                if self.sort_keys {
                    keys.sort();
                }
                self.push_char(out, '{')?;
                let item_sep = self.item_sep.clone();
                let key_sep = self.key_sep.clone();
                for (i, key) in keys.iter().enumerate() {
                    if i > 0 {
                        self.push_str(out, &item_sep)?;
                    }
                    self.newline(level + 1, out)?;
                    // json.dumps coerces None / bool / number keys to strings.
                    let key_str = match key.kind() {
                        ValueKind::String => key.as_str().unwrap_or_default().to_string(),
                        ValueKind::None => "null".into(),
                        ValueKind::Bool => (if key.is_true() { "true" } else { "false" }).into(),
                        _ => key.to_string(),
                    };
                    self.write_str(&key_str, out)?;
                    self.push_str(out, &key_sep)?;
                    self.write(&value.get_item(key)?, level + 1, out)?;
                }
                self.newline(level, out)?;
                self.push_char(out, '}')?;
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("tojson: {} is not JSON serializable", value.kind()),
                ));
            }
        }
        Ok(())
    }

    fn write_str(&mut self, s: &str, out: &mut String) -> Result<(), Error> {
        self.push_char(out, '"')?;
        for c in s.chars() {
            match c {
                '"' => self.push_str(out, "\\\"")?,
                '\\' => self.push_str(out, "\\\\")?,
                '\n' => self.push_str(out, "\\n")?,
                '\r' => self.push_str(out, "\\r")?,
                '\t' => self.push_str(out, "\\t")?,
                '\u{08}' => self.push_str(out, "\\b")?,
                '\u{0c}' => self.push_str(out, "\\f")?,
                c if (c as u32) < 0x20 => {
                    self.push_str(out, &format!("\\u{:04x}", c as u32))?;
                }
                c if self.ensure_ascii && !c.is_ascii() => {
                    let mut units = [0u16; 2];
                    for unit in c.encode_utf16(&mut units) {
                        self.push_str(out, &format!("\\u{unit:04x}"))?;
                    }
                }
                c => self.push_char(out, c)?,
            }
        }
        self.push_char(out, '"')?;
        Ok(())
    }
}

/// Python's `repr(float)` (what `json.dumps` writes): the shortest digits that
/// round-trip, positional for exponents in `[-4, 16)`, otherwise `1e-05` /
/// `1e+16` style; `Infinity` / `NaN` for the non-finite values.
fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    // `{:e}` gives the shortest round-trip digits: `-1.2345e-5`.
    let sci = format!("{f:e}");
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("integer exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        let point = exp + 1; // digits before the decimal point
        let body = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point as usize >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
        } else {
            let (int, frac) = digits.split_at(point as usize);
            format!("{int}.{frac}")
        };
        format!("{sign}{body}")
    } else {
        let mantissa = if digits.len() == 1 {
            digits
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exp.abs())
    }
}

/// Format the current time (UTC) with the caller's strftime pattern: HF's
/// `strftime_now`. jiff implements the C directives itself, so a template's
/// pattern is formatted as written rather than through a translation table.
///
/// The `PMETAL_CHAT_TEMPLATE_FROZEN_DATE` env var overrides the "current"
/// date with a fixed `YYYY-MM-DD` value (midnight UTC). This lets parity
/// tests that bake Llama-3-style `Today Date: DD Mon YYYY` strings into
/// fixtures stay reproducible — without this, `chat_template_audit` flips
/// from green to red at UTC midnight because the rendered date no longer
/// matches the dumped fixture. Any non-empty value that fails to parse is
/// ignored silently (falls through to the real time), so the override is
/// strictly additive.
fn now_strftime(fmt: &str) -> Result<String, String> {
    use jiff::tz::TimeZone;

    let frozen = FROZEN_DATE
        .with(|cell| *cell.borrow())
        .or_else(|| {
            std::env::var("PMETAL_CHAT_TEMPLATE_FROZEN_DATE")
                .ok()
                .and_then(|v| v.parse::<jiff::civil::Date>().ok())
        })
        .and_then(|d| d.to_zoned_datetime(TimeZone::UTC).ok());
    let now = frozen.unwrap_or_else(|| jiff::Timestamp::now().to_zoned_datetime(TimeZone::UTC));
    jiff::fmt::strtime::format(fmt, &now)
        .map_err(|e| format!("strftime_now: bad format {fmt:?}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_simple_chatml() {
        let src = r#"{% for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;
        let msgs = vec![JinjaMessage::user("hi")];
        let out = render_chat_template(
            src,
            &msgs,
            &JinjaRenderOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
        )
        .expect("render");
        assert!(out.contains("<|im_start|>user\nhi<|im_end|>"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn render_with_bos() {
        let src = "{{ bos_token }}[INST] {{ messages[0].content }} [/INST]";
        let msgs = vec![JinjaMessage::user("ping")];
        let out = render_chat_template(
            src,
            &msgs,
            &JinjaRenderOptions {
                add_generation_prompt: true,
                bos_token: Some("<s>".into()),
                ..Default::default()
            },
        )
        .expect("render");
        assert_eq!(out, "<s>[INST] ping [/INST]");
    }

    #[test]
    fn render_enable_thinking_defined() {
        let src = r#"{% if enable_thinking is defined and enable_thinking %}THINK
{% endif %}{{ messages[0].content }}"#;
        let msgs = vec![JinjaMessage::user("hi")];

        let out_on = render_chat_template(
            src,
            &msgs,
            &JinjaRenderOptions {
                enable_thinking: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out_on, "THINK\nhi");

        let out_off = render_chat_template(src, &msgs, &JinjaRenderOptions::default()).unwrap();
        assert_eq!(out_off, "hi");
    }

    fn render_with_kwargs(src: &str, kwargs: serde_json::Value) -> Result<String, String> {
        render_chat_template(
            src,
            &[],
            &JinjaRenderOptions {
                template_kwargs: kwargs.as_object().unwrap().clone(),
                ..Default::default()
            },
        )
    }

    #[test]
    fn tojson_matches_python_json_dumps() {
        let value = serde_json::json!({
            "b": [1, 2.5, null, true], "a": "x<y> & 'z' \"q\" é\n", "n": {}, "e": [],
        });
        // json.dumps(value, ensure_ascii=False)
        assert_eq!(
            render_with_kwargs("{{ v|tojson }}", serde_json::json!({ "v": value })).unwrap(),
            r#"{"b": [1, 2.5, null, true], "a": "x<y> & 'z' \"q\" é\n", "n": {}, "e": []}"#
        );
        // json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True)
        assert_eq!(
            render_with_kwargs(
                "{{ v|tojson(indent=2, sort_keys=true, ensure_ascii=true) }}",
                serde_json::json!({ "v": value }),
            )
            .unwrap(),
            "{\n  \"a\": \"x<y> & 'z' \\\"q\\\" \\u00e9\\n\",\n  \"b\": [\n    1,\n    2.5,\n    null,\n    true\n  ],\n  \"e\": [],\n  \"n\": {}\n}"
        );
        // json.dumps(value, separators=(',', ':'))
        assert_eq!(
            render_with_kwargs(
                "{{ v|tojson(separators=[',', ':']) }}",
                serde_json::json!({ "v": {"k": [1, 2]} }),
            )
            .unwrap(),
            r#"{"k":[1,2]}"#
        );
    }

    #[test]
    fn float_repr_matches_python() {
        for (f, py) in [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (-0.5, "-0.5"),
            (1e-5, "1e-05"),
            (0.00015, "0.00015"),
            (1e16, "1e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (2.5e-7, "2.5e-07"),
            (123.456, "123.456"),
            (f64::INFINITY, "Infinity"),
        ] {
            assert_eq!(py_float_repr(f), py, "{f}");
        }
    }

    #[test]
    fn template_kwargs_override_special_tokens_and_refuse_reserved() {
        let src = "{{ bos_token }}|{{ reasoning_effort }}|{{ enable_thinking }}";
        let out = render_chat_template(
            src,
            &[],
            &JinjaRenderOptions {
                bos_token: Some("<s>".into()),
                enable_thinking: Some(true),
                template_kwargs: serde_json::json!({
                    "bos_token": "<B>", "reasoning_effort": "low", "enable_thinking": false,
                })
                .as_object()
                .unwrap()
                .clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out, "<B>|low|False");
        assert!(render_with_kwargs("x", serde_json::json!({ "messages": [] })).is_err());
    }

    #[test]
    fn render_strftime_now() {
        // Assert the directive at least emits a 4-digit year.
        let src = r#"{{ strftime_now('%Y') }}"#;
        let out = render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap();
        assert_eq!(out.len(), 4);
        assert!(out.chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn with_frozen_date_is_deterministic_and_restores_previous_state() {
        let src = r#"{{ strftime_now('%Y-%m-%d') }}"#;
        let before = render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap();

        let (a, b, inner) = with_frozen_date("2025-01-15", || {
            let first = render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap();
            let second = render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap();
            let nested = with_frozen_date("2030-12-31", || {
                render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap()
            })
            .unwrap();
            let after_nested =
                render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap();
            assert_eq!(after_nested, "2025-01-15");
            (first, second, nested)
        })
        .unwrap();
        assert_eq!(a, "2025-01-15");
        assert_eq!(b, "2025-01-15");
        assert_eq!(inner, "2030-12-31");

        // Invalid dates return Err instead of panicking.
        assert!(with_frozen_date("not-a-date", || ()).is_err());

        // Unwinding from a panic restores the previous thread-local override.
        let panicked = std::panic::catch_unwind(|| {
            let _ = with_frozen_date("1999-09-09", || -> () {
                panic!("boom");
            });
        });
        assert!(panicked.is_err());

        let after = render_chat_template(src, &[], &JinjaRenderOptions::default()).unwrap();
        assert_eq!(after, before);
    }

    #[test]
    fn doubling_loop_and_tojson_depth_are_bounded() {
        let doubling = r#"{% set ns = namespace(s="x") %}{% for i in range(25) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s }}"#;
        assert!(render_chat_template(doubling, &[], &JinjaRenderOptions::default()).is_err());

        let mut nested = serde_json::json!(1);
        for _ in 0..80 {
            nested = serde_json::json!([nested]);
        }
        assert!(
            render_with_kwargs("{{ v | tojson }}", serde_json::json!({ "v": nested })).is_err()
        );

        let spam = r#"{% for i in range(10000) %}{{ "0123456789abcdef" * 64 }}{% endfor %}"#;
        assert!(render_chat_template(spam, &[], &JinjaRenderOptions::default()).is_err());
    }

    #[test]
    fn generation_spans_preserved_in_single_pass() {
        let src = r#"{%- for m in messages -%}
{%- if m.role == "assistant" -%}{%- generation -%}{{ m.content }}<|end|>{%- endgeneration -%}{%- else -%}{{ m.content }}|{%- endif -%}
{%- endfor -%}"#;
        assert!(has_generation_tags(src));
        let (text, spans) = render_chat_template_with_generation_spans(
            src,
            &[
                JinjaMessage::user("q1"),
                JinjaMessage::assistant("a1"),
                JinjaMessage::user("q2"),
                JinjaMessage::assistant("a2"),
            ],
            &JinjaRenderOptions::default(),
        )
        .unwrap();
        assert_eq!(text, "q1|a1<|end|>q2|a2<|end|>");
        let slices: Vec<&str> = spans.into_iter().map(|r| &text[r]).collect();
        assert_eq!(slices, vec!["a1<|end|>", "a2<|end|>"]);

        let unbalanced = "{% generation %}oops";
        assert!(
            render_chat_template_with_generation_spans(
                unbalanced,
                &[],
                &JinjaRenderOptions::default()
            )
            .is_err()
        );
    }

    #[test]
    fn strip_generation_tags_and_dictsort_case_sensitive() {
        let src = r#"{%- for m in messages -%}
{%- set r = m.role ~ ":" ~ m.content -%}
{%- if m.role == "assistant" -%}{%- generation -%}{{- r -}}{%- endgeneration -%}{%- else -%}{{- r -}}{%- endif -%}
{%- endfor -%}"#;
        let out = render_chat_template(
            src,
            &[JinjaMessage::user("hi"), JinjaMessage::assistant("ok")],
            &JinjaRenderOptions::default(),
        )
        .unwrap();
        assert_eq!(out, "user:hiassistant:ok");

        let dict_src = r#"{%- for k, v in d | dictsort(case_sensitive=true) -%}{{ k }}={{ v }};{%- endfor -%}"#;
        let dict_out = render_with_kwargs(
            dict_src,
            serde_json::json!({ "d": { "b": 1, "A": 2, "a": 3 } }),
        )
        .unwrap();
        assert_eq!(dict_out, "A=2;a=3;b=1;");
    }

    #[test]
    fn minicpmo_chat_template_renders_text_image_and_tools() {
        let tmpl = r##"{%- macro render_content(content, is_system_content=false) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- set ns = namespace(parts=[]) -%}
        {%- for item in content -%}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' -%}
                {%- if is_system_content -%}
                    {{- raise_exception('System message cannot contain images.') -}}
                {%- endif -%}
                {%- set ns.parts = ns.parts + ['(<image>./</image>)'] -%}
            {%- elif 'video' in item or 'video_url' in item or item.type == 'video' -%}
                {{- raise_exception('Videos are expanded into frames, so a video part cannot be rendered.') -}}
            {%- elif 'audio' in item or 'audio_url' in item or item.type == 'audio' or 'input_audio' in item -%}
                {%- set ns.parts = ns.parts + ['<audio>./</audio>'] -%}
            {%- elif 'text' in item -%}
                {%- set ns.parts = ns.parts + [item.text] -%}
            {%- else -%}
                {{- raise_exception('Unexpected item type in content.') -}}
            {%- endif -%}
        {%- endfor -%}
        {{- ns.parts | join('\n') -}}
    {%- elif content is none or content is undefined -%}
        {{- '' -}}
    {%- else -%}
        {{- raise_exception('Unexpected content type.') -}}
    {%- endif -%}
{%- endmacro -%}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, true)|trim %}
        {%- if content %}
            {{- '\n\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, true)|trim %}
        {{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last_query_index and reasoning_content %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n<think>\n\n</think>\n\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\n' }}
    {%- else %}
        {{- '<think>\n\n</think>\n\n' }}
        {%- if use_tts_template is defined and use_tts_template %}
            {{- '<|tts_bos|>' }}
        {%- endif %}
    {%- endif %}
{%- endif %}"##;

        // 1. Text-only with enable_thinking=false and enable_thinking=true.
        let text_no_think = render_chat_template(
            tmpl,
            &[JinjaMessage::user("Hello")],
            &JinjaRenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            text_no_think,
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let text_think = render_chat_template(
            tmpl,
            &[JinjaMessage::user("Hello")],
            &JinjaRenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            text_think,
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        // 2. Multimodal image turn emits (<image>./</image>).
        let mm_msg = JinjaMessage {
            role: "user".into(),
            content: serde_json::json!([
                { "type": "image" },
                { "type": "text", "text": "Describe this." }
            ]),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        };
        let mm_out = render_chat_template(
            tmpl,
            &[mm_msg],
            &JinjaRenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            mm_out.contains("(<image>./</image>)\nDescribe this."),
            "{mm_out}"
        );

        // 3. Multi-turn + tool call + tool response exercises messages[::-1], |items,
        //    loop.previtem, and loop.nextitem.
        let mut assistant_call = JinjaMessage::assistant("");
        assistant_call.reasoning_content = Some("Need weather.".into());
        assistant_call.tool_calls = Some(vec![serde_json::json!({
            "function": {
                "name": "get_weather",
                "arguments": { "city": "SF" }
            }
        })]);
        let tool_resp = JinjaMessage {
            role: "tool".into(),
            content: serde_json::json!("sunny"),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
        };
        let tools_out = render_chat_template(
            tmpl,
            &[
                JinjaMessage::system("Be concise."),
                JinjaMessage::user("Weather in SF?"),
                assistant_call,
                tool_resp,
            ],
            &JinjaRenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                tools: Some(vec![serde_json::json!({
                    "type": "function",
                    "function": { "name": "get_weather" }
                })]),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tools_out.contains("<think>\nNeed weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSF\n</parameter>\n</function>\n</tool_call><|im_end|>"), "{tools_out}");
        assert!(
            tools_out
                .contains("<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>"),
            "{tools_out}"
        );
    }
}
