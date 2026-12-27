//! Pure standard-library path normalization, symlink resolution, root
//! containment, and Hugging Face Hub identifier validation.
//!
//! Extracted from `policy.rs` so allocation and containment behavior can be
//! verified and measured standalone without pulling in `pmetal-core`,
//! `pmetal-hub`, or the MCP runtime.

use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

/// Whether `raw` is spelled as a path rather than a Hub ID.
pub fn looks_like_path(raw: &str) -> bool {
    raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with('~')
        || raw == "."
        || raw == ".."
}

/// Pure-std equivalent of `pmetal_hub::is_hf_id`.
#[inline]
fn is_hf_id(s: &str) -> bool {
    !s.starts_with('/') && !s.starts_with('.') && s.contains('/')
}

/// Pure-std equivalent of `pmetal_hub::split_quant_selector`.
///
/// Splits a trailing `:QUANT` selector off a model reference:
/// `"org/model-GGUF:Q4_K_M"` becomes `("org/model-GGUF", Some("Q4_K_M"))`.
fn split_quant_selector(reference: &str) -> (&str, Option<&str>) {
    match reference.rsplit_once(':') {
        Some((id, quant))
            if !quant.is_empty()
                && !quant.contains(['/', '\\'])
                && is_hf_id(id)
                && !id.contains(':') =>
        {
            (id, Some(quant))
        }
        _ => (reference, None),
    }
}

/// `owner/name`, with an optional `:QUANT` selector for one quantization of a
/// GGUF repository (`org/model-GGUF:Q4_K_M`), of the characters the Hub allows.
/// `.` and `..` are not names. This is what the `pmetal` commands take as a Hub
/// model: a string without the owner is read as a path.
pub fn is_hub_id(raw: &str) -> bool {
    let (id, quant) = split_quant_selector(raw);
    let valid = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && !part.starts_with('-')
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if raw.contains(':') && quant.is_none() {
        return false;
    }
    if quant.is_some_and(|q| {
        !q.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    }) {
        return false;
    }
    let mut parts = id.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some(owner), Some(name), None) if valid(owner) && valid(name)
    )
}

fn resolve_existing(path: &Path) -> Option<PathBuf> {
    let mut existing = path;
    loop {
        if let Ok(mut real) = existing.canonicalize() {
            if let Ok(rest) = path.strip_prefix(existing)
                && !rest.as_os_str().is_empty()
            {
                real.reserve_exact(1 + rest.as_os_str().as_encoded_bytes().len());
                real.push(rest);
            }
            return Some(real);
        }
        existing = existing.parent()?;
    }
}

const STACK_PATH_CAP: usize = 1024;
const STACK_SEG_CAP: usize = 64;

/// Normalize `path` (made absolute against `cwd`) into a stack byte buffer
/// when UTF-8 and within fixed bounds, calling `f` with the normalized `Path`.
fn with_normalized_stack<R>(path: &Path, cwd: &Path, f: impl FnOnce(&Path) -> R) -> Option<R> {
    let mut buf = [0u8; STACK_PATH_CAP];
    let mut seg_starts = [0usize; STACK_SEG_CAP];
    let mut len = 0usize;
    let mut depth = 0usize;
    let mut is_abs = false;

    let push_comp = |comp: Component<'_>,
                     buf: &mut [u8; STACK_PATH_CAP],
                     seg_starts: &mut [usize; STACK_SEG_CAP],
                     len: &mut usize,
                     depth: &mut usize,
                     is_abs: &mut bool|
     -> bool {
        match comp {
            Component::RootDir => {
                *is_abs = true;
                buf[0] = b'/';
                *len = 1;
                *depth = 0;
                true
            }
            Component::CurDir => true,
            Component::ParentDir => {
                if *depth > 0 {
                    *depth -= 1;
                    *len = seg_starts[*depth];
                    true
                } else {
                    *is_abs
                }
            }
            Component::Normal(s) => {
                let bytes = s.as_encoded_bytes();
                let need_slash = *len > 0 && buf[*len - 1] != b'/';
                let extra = usize::from(need_slash) + bytes.len();
                if *depth >= STACK_SEG_CAP || *len + extra > STACK_PATH_CAP {
                    return false;
                }
                seg_starts[*depth] = *len;
                *depth += 1;
                if need_slash {
                    buf[*len] = b'/';
                    *len += 1;
                }
                buf[*len..*len + bytes.len()].copy_from_slice(bytes);
                *len += bytes.len();
                true
            }
            Component::Prefix(_) => false,
        }
    };

    if path.is_absolute() {
        for c in path.components() {
            if !push_comp(
                c,
                &mut buf,
                &mut seg_starts,
                &mut len,
                &mut depth,
                &mut is_abs,
            ) {
                return None;
            }
        }
    } else {
        for c in cwd.components().chain(path.components()) {
            if !push_comp(
                c,
                &mut buf,
                &mut seg_starts,
                &mut len,
                &mut depth,
                &mut is_abs,
            ) {
                return None;
            }
        }
    }
    let s = std::str::from_utf8(&buf[..len]).ok()?;
    Some(f(Path::new(s)))
}

/// `path` made absolute against `cwd`, with `.` and `..` removed and symlinks
/// followed as far as the path exists.
pub fn resolve(path: &Path, cwd: &Path) -> PathBuf {
    // Fast path: already-absolute paths without `.` or `..` need no lexical buffer.
    if path.is_absolute()
        && !path
            .components()
            .any(|c| matches!(c, Component::CurDir | Component::ParentDir))
    {
        return resolve_existing(path).unwrap_or_else(|| path.to_path_buf());
    }
    if let Some(resolved) = with_normalized_stack(path, cwd, |lex| {
        resolve_existing(lex).unwrap_or_else(|| lex.to_path_buf())
    }) {
        return resolved;
    }
    let cap = if path.is_absolute() {
        path.as_os_str().as_encoded_bytes().len()
    } else {
        cwd.as_os_str().as_encoded_bytes().len() + 1 + path.as_os_str().as_encoded_bytes().len()
    };
    let mut lexical = PathBuf::with_capacity(cap);
    if path.is_absolute() {
        for component in path.components() {
            match component {
                Component::ParentDir => {
                    lexical.pop();
                }
                Component::CurDir => {}
                other => lexical.push(other.as_os_str()),
            }
        }
    } else {
        for component in cwd.components().chain(path.components()) {
            match component {
                Component::ParentDir => {
                    lexical.pop();
                }
                Component::CurDir => {}
                other => lexical.push(other.as_os_str()),
            }
        }
    }
    // Follow symlinks on the deepest part that exists, then put the rest back:
    // a link inside an allowed root that points out of it must not pass.
    resolve_existing(&lexical).unwrap_or(lexical)
}

#[inline]
fn path_into_string(path: PathBuf) -> String {
    match path.into_os_string().into_string() {
        Ok(s) => s,
        Err(os) => os.to_string_lossy().into_owned(),
    }
}

fn with_cwd_join_stack<R>(cwd: &Path, raw: &str, f: impl FnOnce(&Path) -> R) -> Option<R> {
    let cb = cwd.as_os_str().as_encoded_bytes();
    let rb = raw.as_bytes();
    let need_slash = !cb.is_empty() && !cb.ends_with(b"/");
    let total = cb.len() + usize::from(need_slash) + rb.len();
    if total > STACK_PATH_CAP {
        return None;
    }
    let mut buf = [0u8; STACK_PATH_CAP];
    buf[..cb.len()].copy_from_slice(cb);
    let mut pos = cb.len();
    if need_slash {
        buf[pos] = b'/';
        pos += 1;
    }
    buf[pos..pos + rb.len()].copy_from_slice(rb);
    let s = std::str::from_utf8(&buf[..pos + rb.len()]).ok()?;
    Some(f(Path::new(s)))
}

fn outside_roots_error(field: &str, resolved: &Path, roots: &[PathBuf], roots_env: &str) -> String {
    let mut cap =
        field.len() + resolved.as_os_str().as_encoded_bytes().len() + roots_env.len() + 112;
    for r in roots {
        cap += r.as_os_str().as_encoded_bytes().len() + 2;
    }
    let mut msg = String::with_capacity(cap);
    let _ = write!(
        msg,
        "{field}: {} is outside the directories this server may use (",
        resolved.display()
    );
    for (i, r) in roots.iter().enumerate() {
        if i > 0 {
            msg.push_str(", ");
        }
        let _ = write!(msg, "{}", r.display());
    }
    let _ = write!(
        msg,
        "). Set {roots_env} to a `:`-separated list of directories to allow more"
    );
    msg
}

fn err_with_suffix(field: &str, suffix: &str) -> String {
    let mut msg = String::with_capacity(field.len() + suffix.len());
    msg.push_str(field);
    msg.push_str(suffix);
    msg
}

/// The absolute, normalized form of `expanded` (originally spelled `raw`), if
/// it lies under one of `roots`.
///
/// `field` names the parameter and `roots_env` names the environment variable
/// mentioned in the error message.
pub fn check_path_against_roots(
    field: &str,
    raw: &str,
    expanded: &Path,
    cwd: &Path,
    roots: &[PathBuf],
    roots_env: &str,
) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Err(err_with_suffix(field, ": the path is empty"));
    }
    if raw.contains('\0') {
        return Err(err_with_suffix(field, ": the path contains a NUL byte"));
    }
    let resolved = resolve(expanded, cwd);
    if roots.iter().any(|root| resolved.starts_with(root)) {
        Ok(resolved)
    } else {
        Err(outside_roots_error(field, &resolved, roots, roots_env))
    }
}

/// Check a model or dataset reference against `roots`: a Hub ID is kept as it
/// is, and a path (or relative path that exists under `cwd`) is normalized and
/// checked for root containment.
pub fn check_reference_against_roots(
    field: &str,
    raw: &str,
    expanded: &Path,
    cwd: &Path,
    roots: &[PathBuf],
    roots_env: &str,
) -> Result<String, String> {
    if raw.is_empty() {
        return Err(err_with_suffix(field, ": the reference is empty"));
    }
    if raw.contains('\0') {
        return Err(err_with_suffix(
            field,
            ": the reference contains a NUL byte",
        ));
    }
    if looks_like_path(raw) {
        return check_path_against_roots(field, raw, expanded, cwd, roots, roots_env)
            .map(path_into_string);
    }
    if let Some(res) = with_cwd_join_stack(cwd, raw, |candidate| {
        if !candidate.exists() {
            return None;
        }
        let target = if expanded == Path::new(raw) {
            candidate
        } else {
            expanded
        };
        Some(
            check_path_against_roots(field, raw, target, cwd, roots, roots_env)
                .map(path_into_string),
        )
    }) {
        if let Some(checked) = res {
            return checked;
        }
    } else {
        let candidate = cwd.join(raw);
        if candidate.exists() {
            let target = if expanded == Path::new(raw) {
                candidate.as_path()
            } else {
                expanded
            };
            return check_path_against_roots(field, raw, target, cwd, roots, roots_env)
                .map(path_into_string);
        }
    }
    if is_hub_id(raw) {
        Ok(raw.to_owned())
    } else {
        let mut msg = String::with_capacity(field.len() + raw.len() + 72);
        let _ = write!(
            msg,
            "{field}: `{raw}` is neither a Hugging Face ID (`owner/name`) nor a path that exists"
        );
        Err(msg)
    }
}
