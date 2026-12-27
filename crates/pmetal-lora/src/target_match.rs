//! Pure-std LoRA target matching and PEFT adapter key translation helpers.

use std::collections::HashMap;

/// Prefix the dispatcher's parameter tree puts in front of the decoder stack.
///
/// Adapter files written by the per-architecture path omit it, so it is stripped
/// on save and tolerated on load.
pub(crate) const TRUNK_PREFIX: &str = "model.";

/// What every tensor name in a PEFT adapter starts with.
pub(crate) const PEFT_PREFIX: &str = "base_model.model.";

const LANGUAGE_MODEL_SEGMENT: &str = "model.language_model.";
const STACK_BUF_LEN: usize = 512;

/// Small borrowed-or-stack-or-owned string buffer for allocation-free matching.
enum ScratchStr<'a> {
    Borrowed(&'a str),
    Stack(usize),
    Owned(String),
}

impl<'a> ScratchStr<'a> {
    fn as_str<'b>(&'b self, buf: &'b [u8; STACK_BUF_LEN]) -> &'b str
    where
        'a: 'b,
    {
        match self {
            ScratchStr::Borrowed(s) => s,
            // Only valid UTF-8 slices copied from `&str` inputs are written to `buf`.
            ScratchStr::Stack(len) => std::str::from_utf8(&buf[..*len]).unwrap_or(""),
            ScratchStr::Owned(s) => s.as_str(),
        }
    }
}

/// Apply `replace("model.language_model.", "model.")` and `strip_prefix("model.")`
/// into `buf` when possible, avoiding heap allocation for normal paths.
fn canonical_into<'a>(name: &'a str, buf: &mut [u8; STACK_BUF_LEN]) -> ScratchStr<'a> {
    let Some(first) = name.find(LANGUAGE_MODEL_SEGMENT) else {
        return ScratchStr::Borrowed(name.strip_prefix(TRUNK_PREFIX).unwrap_or(name));
    };
    let mut written = 0usize;
    let mut rest = name;
    let mut next_match = Some(first);
    while let Some(pos) = next_match {
        let head = &rest[..pos];
        let needed = head.len() + TRUNK_PREFIX.len();
        if written + needed > STACK_BUF_LEN {
            return ScratchStr::Owned(canonical_module_owned(name));
        }
        buf[written..written + head.len()].copy_from_slice(head.as_bytes());
        written += head.len();
        buf[written..written + TRUNK_PREFIX.len()].copy_from_slice(TRUNK_PREFIX.as_bytes());
        written += TRUNK_PREFIX.len();
        rest = &rest[pos + LANGUAGE_MODEL_SEGMENT.len()..];
        next_match = rest.find(LANGUAGE_MODEL_SEGMENT);
    }
    if written + rest.len() > STACK_BUF_LEN {
        return ScratchStr::Owned(canonical_module_owned(name));
    }
    buf[written..written + rest.len()].copy_from_slice(rest.as_bytes());
    written += rest.len();
    // Strip a single leading `model.` prefix after replacement.
    let drop = if buf[..written].starts_with(TRUNK_PREFIX.as_bytes()) {
        TRUNK_PREFIX.len()
    } else {
        0
    };
    if drop > 0 {
        buf.copy_within(drop..written, 0);
        written -= drop;
    }
    ScratchStr::Stack(written)
}

/// Find the first `.gemma1.` or `.gemma2.` variant infix (checking `.gemma1.` first,
/// matching [`hf_module_name`]).
fn find_gemma_variant(path: &str) -> Option<(usize, usize)> {
    for variant in [".gemma1.", ".gemma2."] {
        if let Some(at) = path.find(variant) {
            return Some((at, variant.len()));
        }
    }
    None
}

/// Apply `hf_module_name` followed by `canonical_module` into `buf` without heap
/// allocation for paths up to [`STACK_BUF_LEN`] bytes.
fn hf_canonical_into<'a>(path: &'a str, buf: &mut [u8; STACK_BUF_LEN]) -> ScratchStr<'a> {
    let Some((at, vlen)) = find_gemma_variant(path) else {
        return canonical_into(path, buf);
    };
    let head = &path[..at];
    let tail = &path[at + vlen..];
    let hf_len = head.len() + 1 + tail.len();
    if hf_len > STACK_BUF_LEN {
        return ScratchStr::Owned(canonical_module(&hf_module_name(path)));
    }
    let mut hf_buf = [0u8; STACK_BUF_LEN];
    hf_buf[..head.len()].copy_from_slice(head.as_bytes());
    hf_buf[head.len()] = b'.';
    hf_buf[head.len() + 1..hf_len].copy_from_slice(tail.as_bytes());
    let hf = std::str::from_utf8(&hf_buf[..hf_len]).unwrap_or("");
    match canonical_into(hf, buf) {
        ScratchStr::Borrowed(s) => {
            let len = s.len();
            buf[..len].copy_from_slice(s.as_bytes());
            ScratchStr::Stack(len)
        }
        ScratchStr::Stack(len) => ScratchStr::Stack(len),
        ScratchStr::Owned(s) => ScratchStr::Owned(s),
    }
}

/// A module's name in the Hugging Face model, from its path in the parameter
/// tree: Gemma holds its layers under `layers.gemma1.N` or `layers.gemma2.N`
/// by layer variant, which the checkpoint (and so PEFT) does not.
pub(crate) fn hf_module_name(path: &str) -> String {
    if let Some((at, vlen)) = find_gemma_variant(path) {
        let tail = &path[at + vlen..];
        let mut out = String::with_capacity(at + 1 + tail.len());
        out.push_str(&path[..at]);
        out.push('.');
        out.push_str(tail);
        return out;
    }
    path.to_string()
}

/// Filter projections by VLM component tuning toggles (`tune_vision`,
/// `tune_projector`, `tune_language`).
pub(crate) fn is_scope_targeted_flags(
    path: &str,
    tune_vision: bool,
    tune_projector: bool,
    tune_language: bool,
) -> bool {
    if path.contains("vision_tower")
        || path.contains("vision_model")
        || path.contains("visual.")
        || path.starts_with("visual")
    {
        return tune_vision;
    }
    if path.contains("mm_projector")
        || path.contains("multi_modal_projector")
        || path.contains("merger")
        || path.contains("aligner")
        || path.contains("embed_vision")
    {
        return tune_projector;
    }
    if path.contains("language_model")
        || path.contains("model.layers.")
        || path.starts_with("layers.")
    {
        return tune_language;
    }
    true
}

/// Whether a projection at `path` should carry an adapter.
///
/// A target matches a module whose name it equals or ends, at a `.`
/// boundary: PEFT's rule, so a projection's name (`q_proj`, `gate_proj`) and a
/// full module name (`model.layers.0.mlp.down_proj`, how PEFT lists the
/// modules `all-linear` found) both work.
///
/// No targets means every projection but `output`, the model's output layer.
/// MoE routers and routed experts never do; see [`moe_role_with`].
pub(crate) fn is_targeted_path(
    path: &str,
    targets: &[String],
    output: Option<&str>,
    is_router: impl Fn(&str) -> bool,
) -> bool {
    if moe_role_with(path, is_router).is_some() {
        return false;
    }
    if targets.is_empty() {
        return output != Some(path);
    }
    let mut mod_buf = [0u8; STACK_BUF_LEN];
    let module_holder = hf_canonical_into(path, &mut mod_buf);
    let module = module_holder.as_str(&mod_buf);
    let mut tgt_buf = [0u8; STACK_BUF_LEN];
    targets.iter().any(|target| {
        let target_holder = canonical_into(target.as_str(), &mut tgt_buf);
        let t = target_holder.as_str(&tgt_buf);
        module == t
            || module
                .strip_suffix(t)
                .is_some_and(|rest| rest.ends_with('.'))
    })
}

/// What a projection does in a mixture-of-experts block that puts it out of
/// LoRA's and QLoRA's reach, if anything.
pub(crate) fn moe_role_with(path: &str, is_router: impl Fn(&str) -> bool) -> Option<&'static str> {
    if is_router(path) {
        return Some("a router picks experts by argmax");
    }
    if path.contains(".experts.") {
        return Some("routed experts are read by the stacked expert kernels");
    }
    None
}

/// A module name with the spellings that differ between a text model and the
/// multimodal wrapper around it removed: `model.language_model.layers.0.x` and
/// `model.layers.0.x` and `layers.0.x` are the same module.
fn canonical_module_owned(name: &str) -> String {
    let Some(first) = name.find(LANGUAGE_MODEL_SEGMENT) else {
        return name.strip_prefix(TRUNK_PREFIX).unwrap_or(name).to_string();
    };
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    let mut next_match = Some(first);
    while let Some(pos) = next_match {
        out.push_str(&rest[..pos]);
        out.push_str(TRUNK_PREFIX);
        rest = &rest[pos + LANGUAGE_MODEL_SEGMENT.len()..];
        next_match = rest.find(LANGUAGE_MODEL_SEGMENT);
    }
    out.push_str(rest);
    if out.starts_with(TRUNK_PREFIX) {
        out.drain(..TRUNK_PREFIX.len());
    }
    out
}

pub(crate) fn canonical_module(name: &str) -> String {
    if !name.contains(LANGUAGE_MODEL_SEGMENT) {
        return name.strip_prefix(TRUNK_PREFIX).unwrap_or(name).to_string();
    }
    let mut buf = [0u8; STACK_BUF_LEN];
    match canonical_into(name, &mut buf) {
        ScratchStr::Borrowed(s) => s.to_string(),
        ScratchStr::Stack(len) => std::str::from_utf8(&buf[..len]).unwrap_or("").to_string(),
        ScratchStr::Owned(s) => s,
    }
}

/// The in-memory key an adapter file's tensor `name` is for, in PEFT's layout
/// or the earlier one, or `None` if this model has no such slot.
pub(crate) fn native_key_from_map(
    name: &str,
    modules: &HashMap<String, String>,
    has_key: impl Fn(&str) -> bool,
) -> Option<String> {
    if let Some(rest) = name.strip_prefix(PEFT_PREFIX) {
        const PARTS: [(&str, &str); 6] = [
            (".lora_A.weight", ".lora_a"),
            (".lora_B.weight", ".lora_b"),
            (".lora_expert_A", ".lora_a"),
            (".lora_expert_B", ".lora_b"),
            (".lora_magnitude_vector.weight", ".lora_magnitude"),
            (".lora_magnitude_vector", ".lora_magnitude"),
        ];
        let (module, native) = PARTS
            .iter()
            .find_map(|(suffix, native)| rest.strip_suffix(suffix).map(|m| (m, *native)))?;
        let mut mod_buf = [0u8; STACK_BUF_LEN];
        let canon_holder = canonical_into(module, &mut mod_buf);
        let stem = modules.get(canon_holder.as_str(&mod_buf))?;
        let total_len = stem.len() + native.len();
        if total_len <= STACK_BUF_LEN {
            let mut key_buf = [0u8; STACK_BUF_LEN];
            key_buf[..stem.len()].copy_from_slice(stem.as_bytes());
            key_buf[stem.len()..total_len].copy_from_slice(native.as_bytes());
            let key = std::str::from_utf8(&key_buf[..total_len]).unwrap_or("");
            return has_key(key).then(|| key.to_string());
        }
        let mut key = String::with_capacity(total_len);
        key.push_str(stem);
        key.push_str(native);
        return has_key(key.as_str()).then_some(key);
    }
    if !is_adapter_key(name) {
        return None;
    }
    if has_key(name) {
        return Some(name.to_string());
    }
    if let Some(stripped) = name.strip_prefix(TRUNK_PREFIX)
        && has_key(stripped)
    {
        return Some(stripped.to_string());
    }
    None
}

pub(crate) fn is_adapter_key(path: &str) -> bool {
    path.ends_with(".lora_a") || path.ends_with(".lora_b") || path.ends_with(".lora_magnitude")
}

/// Drop the dispatcher's trunk prefix so the key matches what the
/// per-architecture path wrote.
pub(crate) fn adapter_key(path: &str) -> String {
    path.strip_prefix(TRUNK_PREFIX).unwrap_or(path).to_string()
}
