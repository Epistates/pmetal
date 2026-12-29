//! Pure standard-library protected-path checks for the desktop GUI.
//!
//! Extracted from `paths.rs` so case-sensitive and case-insensitive (macOS
//! APFS) protection logic can be tested and benchmarked standalone without
//! Tauri or `dirs`.

use std::path::{Component, Path};

const SYSTEM_EXACT: &[&str] = &[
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

const SYSTEM_PREFIXES: &[&str] = &[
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

const PRIVATE_HOME_ENTRIES: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    "Library",
    ".config",
    ".cargo",
    ".kube",
    ".docker",
    ".claude",
    ".pmetal",
    ".huggingface",
    ".env",
    ".pypirc",
    ".zshrc",
    ".zshenv",
    ".bashrc",
    ".bash_profile",
    ".profile",
    ".zsh_history",
    ".bash_history",
    ".netrc",
    ".git-credentials",
    ".npmrc",
];

#[inline]
fn bytes_eq(a: &[u8], b: &[u8], case_insensitive: bool) -> bool {
    if case_insensitive {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

/// Compare two paths for equality, optionally ignoring ASCII case (APFS on
/// macOS is case-insensitive by default, so `/ETC`, `/system`, or `~/.SSH`
/// alias `/etc`, `/System`, and `~/.ssh`).
pub fn eq_path(a: &Path, b: &Path, case_insensitive: bool) -> bool {
    if case_insensitive {
        a.as_os_str()
            .as_encoded_bytes()
            .eq_ignore_ascii_case(b.as_os_str().as_encoded_bytes())
    } else {
        a == b
    }
}

/// Whether `path` starts with `prefix` by path components, optionally ignoring
/// ASCII case.
pub fn starts_with_path(path: &Path, prefix: &Path, case_insensitive: bool) -> bool {
    if case_insensitive {
        let mut p_it = path.components();
        for pref in prefix.components() {
            let Some(next) = p_it.next() else {
                return false;
            };
            if !next
                .as_os_str()
                .as_encoded_bytes()
                .eq_ignore_ascii_case(pref.as_os_str().as_encoded_bytes())
            {
                return false;
            }
        }
        true
    } else {
        path.starts_with(prefix)
    }
}

fn check_home_base(path: &Path, base: &Path, case_insensitive: bool) -> Option<&'static str> {
    if eq_path(path, base, case_insensitive) {
        return Some("your home directory itself");
    }
    let mut p_it = path.components();
    for b in base.components() {
        let next = p_it.next()?;
        if !bytes_eq(
            next.as_os_str().as_encoded_bytes(),
            b.as_os_str().as_encoded_bytes(),
            case_insensitive,
        ) {
            return None;
        }
    }
    let child = p_it.next()?;
    let child_bytes = child.as_os_str().as_encoded_bytes();
    for private in PRIVATE_HOME_ENTRIES {
        if bytes_eq(child_bytes, private.as_bytes(), case_insensitive) {
            return Some("a directory or file that holds your settings or credentials");
        }
    }
    None
}

fn is_system_path(path: &Path, case_insensitive: bool) -> bool {
    // All protected system locations are absolute paths starting at `/`.
    let mut comps = path.components();
    if !matches!(comps.next(), Some(Component::RootDir)) {
        return false;
    }
    let Some(first) = comps.next() else {
        // Exact filesystem root `/`.
        return true;
    };
    // Quick filter on the first component so ordinary paths (`/Volumes/...`,
    // `/tmp/...`, `/work/...`, `/home/...`) skip scanning the prefix table.
    let fb = first.as_os_str().as_encoded_bytes();
    let second = comps.next().map(|c| c.as_os_str().as_encoded_bytes());
    let maybe_system = match fb.first().map(u8::to_ascii_lowercase) {
        Some(b's') => {
            bytes_eq(fb, b"System", case_insensitive) || bytes_eq(fb, b"sbin", case_insensitive)
        }
        Some(b'u') => bytes_eq(fb, b"usr", case_insensitive),
        Some(b'b') => bytes_eq(fb, b"bin", case_insensitive),
        Some(b'e') => bytes_eq(fb, b"etc", case_insensitive),
        Some(b'd') => bytes_eq(fb, b"dev", case_insensitive),
        Some(b'c') => bytes_eq(fb, b"cores", case_insensitive),
        Some(b'l') => bytes_eq(fb, b"Library", case_insensitive),
        Some(b'a') => bytes_eq(fb, b"Applications", case_insensitive),
        Some(b'o') => bytes_eq(fb, b"opt", case_insensitive),
        Some(b'p') => {
            bytes_eq(fb, b"private", case_insensitive)
                && second.is_some_and(|s| {
                    bytes_eq(s, b"etc", case_insensitive) || bytes_eq(s, b"var", case_insensitive)
                })
        }
        Some(b'v') => {
            bytes_eq(fb, b"var", case_insensitive)
                && second.is_some_and(|s| {
                    bytes_eq(s, b"root", case_insensitive)
                        || bytes_eq(s, b"db", case_insensitive)
                        || bytes_eq(s, b"log", case_insensitive)
                        || bytes_eq(s, b"run", case_insensitive)
                })
        }
        _ => false,
    };
    if !maybe_system {
        return false;
    }
    for system in SYSTEM_EXACT {
        if eq_path(path, Path::new(system), case_insensitive) {
            return true;
        }
    }
    for system in SYSTEM_PREFIXES {
        if starts_with_path(path, Path::new(system), case_insensitive) {
            return true;
        }
    }
    false
}

/// Return `true` only if `path` could possibly equal or lie inside a private
/// entry of `home.canonicalize()`, using zero-allocation metadata checks to
/// skip `canonicalize()` whenever impossible while preserving symlink security.
#[cfg(unix)]
fn could_match_canonical_home(path: &Path, home: &Path, case_insensitive: bool) -> bool {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    let Ok(home_meta) = std::fs::metadata(home) else {
        return false;
    };
    let same_dir = |m: &std::fs::Metadata| m.dev() == home_meta.dev() && m.ino() == home_meta.ino();

    match std::fs::metadata(path) {
        Ok(pm) if same_dir(&pm) => return true,
        Err(_) if case_insensitive => return true,
        _ => {}
    }

    let mut ancestors = path.ancestors();
    // Skip `path` itself; each `(parent, file_name)` pair checks a possible
    // `home_real/<private_entry>` boundary.
    let mut cur = match ancestors.next() {
        Some(c) => c,
        None => return false,
    };
    for parent in ancestors {
        if let Some(name) = cur.file_name() {
            let nb = name.as_bytes();
            if PRIVATE_HOME_ENTRIES
                .iter()
                .any(|e| bytes_eq(nb, e.as_bytes(), case_insensitive))
                && !eq_path(parent, home, case_insensitive)
            {
                match std::fs::metadata(parent) {
                    Ok(pm) if same_dir(&pm) => return true,
                    Err(_) if case_insensitive => return true,
                    _ => {}
                }
            }
        }
        cur = parent;
    }
    false
}

#[cfg(not(unix))]
fn could_match_canonical_home(_path: &Path, _home: &Path, _case_insensitive: bool) -> bool {
    true
}

/// Directories and files that are never a place to write into, scan or delete.
pub fn protected_with_home_cased(
    path: &Path,
    home: Option<&Path>,
    case_insensitive: bool,
) -> Option<&'static str> {
    if is_system_path(path, case_insensitive) {
        return Some("a system directory");
    }
    if let Some(home) = home {
        if let Some(reason) = check_home_base(path, home, case_insensitive) {
            return Some(reason);
        }
        if could_match_canonical_home(path, home, case_insensitive)
            && let Ok(home_real) = home.canonicalize()
            && home_real != home
            && let Some(reason) = check_home_base(path, &home_real, case_insensitive)
        {
            return Some(reason);
        }
    }
    None
}
