//! Allocation counts for the pure-std MCP path and Hub ID policy checker.
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::OsStr;
use std::fs;
use std::hint::black_box;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};
use std::time::{SystemTime, UNIX_EPOCH};

#[path = "../../crates/pmetal-mcp/src/path_check.rs"]
mod path_check;

use path_check::{
    check_path_against_roots, check_reference_against_roots, is_hub_id, looks_like_path, resolve,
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

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = std::env::temp_dir().join(format!(
            "pmetal-mcp-path-policy-{label}-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&base).expect("create temp dir");
        let path = base.canonicalize().expect("canonicalize temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Independent oracle for lexical + deepest-existing-ancestor canonicalization.
fn oracle_resolve(expanded: &Path, cwd: &Path) -> PathBuf {
    let abs = if expanded.is_absolute() {
        expanded.to_path_buf()
    } else {
        cwd.join(expanded)
    };
    let mut parts: Vec<Component<'_>> = Vec::new();
    for c in abs.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(parts.last(), Some(Component::Normal(_))) {
                    parts.pop();
                } else if !matches!(parts.last(), Some(Component::RootDir)) {
                    parts.push(c);
                }
            }
            _ => parts.push(c),
        }
    }
    let normalized: PathBuf = parts.iter().collect();
    let mut cur = normalized.as_path();
    let mut missing: Vec<&OsStr> = Vec::new();
    while let Err(_) = cur.canonicalize() {
        match (cur.parent(), cur.file_name()) {
            (Some(p), Some(n)) => {
                missing.push(n);
                cur = p;
            }
            _ => return normalized,
        }
    }
    let mut out = cur.canonicalize().expect("canonicalized above");
    for seg in missing.iter().rev() {
        out.push(seg);
    }
    out
}

fn oracle_looks_like_path(raw: &str) -> bool {
    raw == "."
        || raw == ".."
        || raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with('~')
}

fn oracle_valid_segment(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && !part.starts_with('-')
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn oracle_is_hub_id(raw: &str) -> bool {
    let (id, quant) = match raw.rsplit_once(':') {
        Some((left, right)) => {
            let looks_hf = !left.starts_with('/') && !left.starts_with('.') && left.contains('/');
            if !right.is_empty() && !right.contains(['/', '\\']) && looks_hf && !left.contains(':')
            {
                (left, Some(right))
            } else {
                return false;
            }
        }
        None => (raw, None),
    };
    if let Some(q) = quant {
        if !q
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return false;
        }
    }
    let mut it = id.split('/');
    match (it.next(), it.next(), it.next()) {
        (Some(owner), Some(name), None) => {
            oracle_valid_segment(owner) && oracle_valid_segment(name)
        }
        _ => false,
    }
}

struct Case {
    raw: String,
    expanded: PathBuf,
    is_ref: bool,
}

fn build_cases(root: &Path, outside: &Path, fake_home: &Path, round: usize) -> Vec<Case> {
    let root_sub = root.join(format!("workspace_{round}/nested/out"));
    let sibling_evil = root
        .parent()
        .expect("root parent")
        .join(format!("data{round}-evil/x"));
    let outside_file = outside.join("secret/weights.safetensors");
    let home_ssh = fake_home.join(".ssh/id_rsa");

    let path_inputs: Vec<(String, PathBuf)> = vec![
        ("out/run1".into(), PathBuf::from("out/run1")),
        ("./a/../b".into(), PathBuf::from("./a/../b")),
        (
            "a/b/./c/../d/file.txt".into(),
            PathBuf::from("a/b/./c/../d/file.txt"),
        ),
        (root_sub.to_string_lossy().into_owned(), root_sub),
        ("../escape".into(), PathBuf::from("../escape")),
        ("a/../../escape".into(), PathBuf::from("a/../../escape")),
        (
            "a/b/../../../c/../../escape".into(),
            PathBuf::from("a/b/../../../c/../../escape"),
        ),
        ("/etc/passwd".into(), PathBuf::from("/etc/passwd")),
        ("/".into(), PathBuf::from("/")),
        ("~/.ssh/id_rsa".into(), home_ssh),
        (sibling_evil.to_string_lossy().into_owned(), sibling_evil),
        (outside_file.to_string_lossy().into_owned(), outside_file),
        ("".into(), PathBuf::from("")),
        ("a\0b".into(), PathBuf::from("a\0b")),
        ("link".into(), PathBuf::from("link")),
        ("link/new/file".into(), PathBuf::from("link/new/file")),
        ("inlink".into(), PathBuf::from("inlink")),
        (
            "inlink/child/model.bin".into(),
            PathBuf::from("inlink/child/model.bin"),
        ),
        ("real/file".into(), PathBuf::from("real/file")),
        (".".into(), PathBuf::from(".")),
        ("..".into(), PathBuf::from("..")),
        ("models/qwen".into(), PathBuf::from("models/qwen")),
    ];

    let ref_inputs: Vec<(String, PathBuf)> = vec![
        ("Qwen/Qwen3-0.6B".into(), PathBuf::from("Qwen/Qwen3-0.6B")),
        (
            "meta-llama/Llama-3.2-1B".into(),
            PathBuf::from("meta-llama/Llama-3.2-1B"),
        ),
        (
            "org/Model-GGUF:Q4_K_M".into(),
            PathBuf::from("org/Model-GGUF:Q4_K_M"),
        ),
        (
            "owner_1/model.v2-GGUF:IQ4_XS".into(),
            PathBuf::from("owner_1/model.v2-GGUF:IQ4_XS"),
        ),
        ("gpt2".into(), PathBuf::from("gpt2")),
        ("a/b/c".into(), PathBuf::from("a/b/c")),
        ("owner/..".into(), PathBuf::from("owner/..")),
        ("../x/y".into(), PathBuf::from("../x/y")),
        ("owner/na me".into(), PathBuf::from("owner/na me")),
        ("a//b".into(), PathBuf::from("a//b")),
        ("owner/".into(), PathBuf::from("owner/")),
        ("x;rm -rf".into(), PathBuf::from("x;rm -rf")),
        (
            "owner/name:Q4/../x".into(),
            PathBuf::from("owner/name:Q4/../x"),
        ),
        ("owner/name:".into(), PathBuf::from("owner/name:")),
        ("-owner/name".into(), PathBuf::from("-owner/name")),
        ("owner/-name".into(), PathBuf::from("owner/-name")),
        ("owner/name:bad!".into(), PathBuf::from("owner/name:bad!")),
        ("a:b/c:d".into(), PathBuf::from("a:b/c:d")),
        ("".into(), PathBuf::from("")),
        ("owner/bad\0id".into(), PathBuf::from("owner/bad\0id")),
        ("models/qwen".into(), PathBuf::from("models/qwen")),
        ("link/escape.gguf".into(), PathBuf::from("link/escape.gguf")),
        ("inlink/ok.gguf".into(), PathBuf::from("inlink/ok.gguf")),
        (
            outside.to_string_lossy().into_owned(),
            outside.to_path_buf(),
        ),
    ];

    let mut cases = Vec::with_capacity((path_inputs.len() + ref_inputs.len()) * 14);
    for _ in 0..14 {
        for (raw, expanded) in &path_inputs {
            cases.push(Case {
                raw: raw.clone(),
                expanded: expanded.clone(),
                is_ref: false,
            });
        }
        for (raw, expanded) in &ref_inputs {
            cases.push(Case {
                raw: raw.clone(),
                expanded: expanded.clone(),
                is_ref: true,
            });
        }
    }
    cases
}

fn run_round(round: usize, roots_env: &str) -> usize {
    let guard = TempDirGuard::new(&format!("r{round}"));
    let root = guard.path.join(format!("data{round}"));
    let outside = guard.path.join(format!("outside{round}"));
    let fake_home = guard.path.join(format!("home{round}"));
    let extra = guard.path.join(format!("extra{round}"));
    fs::create_dir_all(root.join("models/qwen")).expect("mkdir models/qwen");
    fs::create_dir_all(root.join("sub")).expect("mkdir sub");
    fs::create_dir_all(&outside).expect("mkdir outside");
    fs::create_dir_all(&fake_home).expect("mkdir home");
    fs::create_dir_all(&extra).expect("mkdir extra");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, root.join("link")).expect("escape symlink");
        std::os::unix::fs::symlink(root.join("sub"), root.join("inlink")).expect("inside symlink");
    }

    let roots = vec![root.clone(), extra];
    let cases = build_cases(&root, &outside, &fake_home, round);
    assert!(cases.len() >= 600);

    // Precompute oracle results before measuring allocations.
    let mut expected_paths: Vec<Option<PathBuf>> = Vec::with_capacity(cases.len());
    let mut expected_refs: Vec<Option<String>> = Vec::with_capacity(cases.len());
    for case in &cases {
        if case.is_ref {
            let exp = if case.raw.is_empty() || case.raw.contains('\0') {
                None
            } else if oracle_looks_like_path(&case.raw) || root.join(&case.raw).exists() {
                let r = oracle_resolve(&case.expanded, &root);
                roots
                    .iter()
                    .any(|rt| r.starts_with(rt))
                    .then(|| r.display().to_string())
            } else if oracle_is_hub_id(&case.raw) {
                Some(case.raw.clone())
            } else {
                None
            };
            expected_paths.push(None);
            expected_refs.push(exp);
        } else {
            let exp = if case.raw.is_empty() || case.raw.contains('\0') {
                None
            } else {
                let r = oracle_resolve(&case.expanded, &root);
                roots.iter().any(|rt| r.starts_with(rt)).then_some(r)
            };
            expected_paths.push(exp);
            expected_refs.push(None);
        }
    }

    let mut path_outcomes: Vec<Result<PathBuf, String>> = Vec::with_capacity(cases.len());
    let mut ref_outcomes: Vec<Result<String, String>> = Vec::with_capacity(cases.len());
    let mut helper_ok = 0usize;

    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);
    {
        for case in &cases {
            if black_box(looks_like_path(black_box(&case.raw))) == oracle_looks_like_path(&case.raw)
            {
                helper_ok += 1;
            }
            if black_box(is_hub_id(black_box(&case.raw))) == oracle_is_hub_id(&case.raw) {
                helper_ok += 1;
            }
            if case.is_ref {
                let res = check_reference_against_roots(
                    black_box("model"),
                    black_box(&case.raw),
                    black_box(&case.expanded),
                    black_box(&root),
                    black_box(&roots),
                    black_box(roots_env),
                );
                ref_outcomes.push(black_box(res));
            } else {
                let res = check_path_against_roots(
                    black_box("output"),
                    black_box(&case.raw),
                    black_box(&case.expanded),
                    black_box(&root),
                    black_box(&roots),
                    black_box(roots_env),
                );
                path_outcomes.push(black_box(res));
            }
        }
        // Direct resolve check on an uncreated path under root.
        let direct = resolve(
            black_box(Path::new("./models/../real/new_item")),
            black_box(&root),
        );
        black_box(direct);
    }
    let score = BYTES.load(Relaxed) - start;
    // Release measured outcome buffers and verify zero net leak.
    let mut p_idx = 0usize;
    let mut r_idx = 0usize;
    assert_eq!(helper_ok, cases.len() * 2);
    for (i, case) in cases.iter().enumerate() {
        if case.is_ref {
            let got = &ref_outcomes[r_idx];
            r_idx += 1;
            match (&expected_refs[i], got) {
                (Some(exp), Ok(val)) => assert_eq!(val, exp, "ref mismatch for {:?}", case.raw),
                (None, Err(err)) => {
                    if case.raw.is_empty() {
                        assert!(err.contains("empty"), "missing empty error: {err}");
                    } else if case.raw.contains('\0') {
                        assert!(err.contains("NUL"), "missing NUL error: {err}");
                    } else if oracle_looks_like_path(&case.raw) || root.join(&case.raw).exists() {
                        assert!(
                            err.contains("outside the directories") && err.contains(roots_env),
                            "bad containment error for {:?}: {err}",
                            case.raw
                        );
                    } else {
                        assert!(
                            err.contains("neither a Hugging Face ID"),
                            "bad hub id error for {:?}: {err}",
                            case.raw
                        );
                    }
                }
                _ => panic!(
                    "unexpected ref result for {:?}: expected {:?}, got {:?}",
                    case.raw, expected_refs[i], got
                ),
            }
        } else {
            let got = &path_outcomes[p_idx];
            p_idx += 1;
            match (&expected_paths[i], got) {
                (Some(exp), Ok(val)) => assert_eq!(val, exp, "path mismatch for {:?}", case.raw),
                (None, Err(err)) => {
                    if case.raw.is_empty() {
                        assert!(err.contains("empty"), "missing empty error: {err}");
                    } else if case.raw.contains('\0') {
                        assert!(err.contains("NUL"), "missing NUL error: {err}");
                    } else {
                        assert!(
                            err.contains("outside the directories") && err.contains(roots_env),
                            "bad containment error for {:?}: {err}",
                            case.raw
                        );
                    }
                }
                _ => panic!(
                    "unexpected path result for {:?}: expected {:?}, got {:?}",
                    case.raw, expected_paths[i], got
                ),
            }
        }
    }
    path_outcomes.clear();
    ref_outcomes.clear();
    assert_eq!(before, LIVE.load(Relaxed), "heap leak detected");
    score
}

fn main() {
    let mut score = 0usize;
    score += run_round(0, "PMETAL_MCP_ROOTS");
    score += run_round(1, "PMETAL_MCP_ROOTS");
    println!("{{\"score\":{score}}}");
}
