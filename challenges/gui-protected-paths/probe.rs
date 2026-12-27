//! Allocation counts for the pure-std GUI protected-path guard.
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};
use std::time::{SystemTime, UNIX_EPOCH};

#[path = "../../crates/pmetal-gui/src-tauri/src/path_guard.rs"]
mod path_guard;

use path_guard::{eq_path, protected_with_home_cased, starts_with_path};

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
        let path = std::env::temp_dir().join(format!(
            "pmetal-gui-protected-{label}-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp home");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const SYS_EQ: &[&str] = &[
    "/",
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/etc",
    "/private/etc",
    "/dev",
    "/cores",
    "/Library",
    "/Applications",
    "/opt",
];

const SYS_PREFIX: &[&str] = &[
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/etc",
    "/private/etc",
    "/var/root",
    "/private/var/root",
    "/var/db",
    "/private/var/db",
    "/var/log",
    "/private/var/log",
    "/var/run",
    "/private/var/run",
    "/dev",
    "/cores",
    "/Library",
    "/Applications",
    "/opt",
];

const PRIVATE_HOME: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    "Library",
    ".config",
    ".cargo",
    ".kube",
    ".docker",
    ".claude",
    ".zshrc",
    ".zshenv",
    ".bashrc",
    ".bash_profile",
    ".profile",
    ".netrc",
    ".git-credentials",
    ".npmrc",
];

fn oracle_eq(a: &Path, b: &Path, ci: bool) -> bool {
    if ci {
        let sa = a.to_string_lossy();
        let sb = b.to_string_lossy();
        sa.len() == sb.len()
            && sa
                .bytes()
                .zip(sb.bytes())
                .all(|(x, y)| x.eq_ignore_ascii_case(&y))
    } else {
        a == b
    }
}

fn oracle_starts_with(path: &Path, prefix: &Path, ci: bool) -> bool {
    if ci {
        let mut a = path.components();
        for want in prefix.components() {
            match a.next() {
                Some(got) => {
                    let ga = got.as_os_str().to_string_lossy();
                    let wb = want.as_os_str().to_string_lossy();
                    if ga.len() != wb.len()
                        || !ga
                            .bytes()
                            .zip(wb.bytes())
                            .all(|(x, y)| x.eq_ignore_ascii_case(&y))
                    {
                        return false;
                    }
                }
                None => return false,
            }
        }
        true
    } else {
        path.starts_with(prefix)
    }
}

fn oracle_protected(path: &Path, home: Option<&Path>, ci: bool) -> Option<&'static str> {
    if SYS_EQ.iter().any(|s| oracle_eq(path, Path::new(s), ci)) {
        return Some("a system directory");
    }
    if SYS_PREFIX
        .iter()
        .any(|s| oracle_starts_with(path, Path::new(s), ci))
    {
        return Some("a system directory");
    }
    if let Some(h) = home {
        let h_real = h.canonicalize().unwrap_or_else(|_| h.to_path_buf());
        for base in [h, h_real.as_path()] {
            if oracle_eq(path, base, ci) {
                return Some("your home directory itself");
            }
            for item in PRIVATE_HOME {
                if oracle_starts_with(path, &base.join(item), ci) {
                    return Some("a directory or file that holds your settings or credentials");
                }
            }
        }
    }
    None
}

fn run_round(round: usize, use_real_home: bool) -> usize {
    let guard = if use_real_home {
        Some(TempDirGuard::new(&format!("r{round}")))
    } else {
        None
    };
    let home_buf = match &guard {
        Some(g) => g.path.clone(),
        None => PathBuf::from(format!("/nonexistent-pmetal-home-{round}/alice")),
    };
    let home_real = home_buf.canonicalize().unwrap_or_else(|_| home_buf.clone());

    let mut paths: Vec<PathBuf> = vec![
        PathBuf::from("/"),
        PathBuf::from("/System"),
        PathBuf::from("/System/Library/x"),
        PathBuf::from("/usr"),
        PathBuf::from("/usr/local/bin"),
        PathBuf::from("/bin/sh"),
        PathBuf::from("/sbin/init"),
        PathBuf::from("/etc"),
        PathBuf::from("/etc/passwd"),
        PathBuf::from("/private/etc/hosts"),
        PathBuf::from("/var/root/.bashrc"),
        PathBuf::from("/private/var/root"),
        PathBuf::from("/var/db/auth"),
        PathBuf::from("/private/var/db/receipts"),
        PathBuf::from("/var/log/system.log"),
        PathBuf::from("/private/var/log/install.log"),
        PathBuf::from("/var/run/daemon.pid"),
        PathBuf::from("/private/var/run/socket"),
        PathBuf::from("/dev/null"),
        PathBuf::from("/cores/core.1"),
        PathBuf::from("/Library/Preferences"),
        PathBuf::from("/Applications/Safari.app"),
        PathBuf::from("/opt/homebrew"),
        // Case-variant system paths (blocked only when case_insensitive = true).
        PathBuf::from("/ETC"),
        PathBuf::from("/etc/PASSWD"),
        PathBuf::from("/SYSTEM/Library/CoreServices"),
        PathBuf::from("/Usr/Local/lib"),
        PathBuf::from("/LIBRARY/Keychains"),
        PathBuf::from("/VAR/LOG/test.log"),
        PathBuf::from("/PRIVATE/ETC/shadow"),
        PathBuf::from("/OPT/tool"),
        // Safe output dirs and prefix-boundary traps.
        PathBuf::from("/Volumes/Data/models"),
        PathBuf::from("/tmp/pmetal-safe-out"),
        PathBuf::from("/work/pmetal-output/run1"),
        PathBuf::from("/etcetera/config"),
        PathBuf::from("/optional/data"),
        PathBuf::from("/var/tmp/scratch"),
        PathBuf::from("/home/other/pmetal-output"),
        // Home itself and canonical home.
        home_buf.clone(),
        home_real.clone(),
        PathBuf::from(home_buf.to_string_lossy().to_ascii_uppercase()),
    ];

    for item in PRIVATE_HOME {
        paths.push(home_buf.join(item));
        paths.push(home_buf.join(item).join("nested/file"));
        paths.push(home_real.join(item).join("secret"));
        paths.push(home_buf.join(item.to_ascii_uppercase()).join("case_test"));
    }
    // Safe paths inside home (including prefix-boundary names).
    for safe in [
        "pmetal-output",
        "pmetal-output/run-1/adapter",
        "models/qwen",
        ".ssh-backup/key",
        "Library-notes/readme.md",
        ".config-copy/x",
        "Documents/train.jsonl",
    ] {
        paths.push(home_buf.join(safe));
        paths.push(home_real.join(safe));
    }

    // Precompute oracle expectations for both case_insensitive = true and false,
    // and with Some(home) and None.
    let configs: [(Option<&Path>, bool); 4] = [
        (Some(home_buf.as_path()), true),
        (Some(home_buf.as_path()), false),
        (None, true),
        (None, false),
    ];
    let total_checks = paths.len() * configs.len() * 4;
    let mut expected: Vec<Option<&'static str>> = Vec::with_capacity(paths.len() * configs.len());
    for &(h, ci) in &configs {
        for p in &paths {
            expected.push(oracle_protected(p, h, ci));
        }
    }

    let mut actual: Vec<Option<&'static str>> = Vec::with_capacity(expected.len());
    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);
    {
        for _ in 0..4 {
            actual.clear();
            for &(h, ci) in &configs {
                for p in &paths {
                    actual.push(black_box(protected_with_home_cased(
                        black_box(p),
                        black_box(h),
                        black_box(ci),
                    )));
                }
            }
        }
        // Exercise direct eq_path and starts_with_path helpers too.
        for ci in [false, true] {
            let a = Path::new("/Etc/Hosts");
            let b = Path::new("/etc/hosts");
            let c = Path::new("/etc");
            assert_eq!(
                black_box(eq_path(black_box(a), black_box(b), ci)),
                oracle_eq(a, b, ci)
            );
            assert_eq!(
                black_box(starts_with_path(black_box(a), black_box(c), ci)),
                oracle_starts_with(a, c, ci)
            );
        }
    }
    let score = BYTES.load(Relaxed) - start;
    assert_eq!(
        actual, expected,
        "round {round} mismatch (checks={total_checks})"
    );
    actual.clear();
    assert_eq!(before, LIVE.load(Relaxed), "heap leak detected");
    score
}

fn main() {
    let mut score = 0usize;
    score += run_round(0, true);
    score += run_round(1, false);
    println!("{{\"score\":{score}}}");
}
