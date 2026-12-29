//! Where a tool may read and write, and what it may name as a model.
//!
//! An MCP client hands the server strings that end up as paths on the command
//! line of a process running with the user's privileges. Everything a tool
//! forwards goes through [`PathPolicy`] first: a path is made absolute, its `.`
//! and `..` are resolved, symlinks on the part that exists are followed, and the
//! result must lie under one of the allowed roots. A model or dataset that is
//! not a path must be a well-formed Hub identifier.
//!
//! The roots are the server's working directory (unless that is `/`, which a
//! GUI launcher gives and which allows nothing in particular), the system
//! temporary directory, the model cache, and whatever `PMETAL_MCP_ROOTS` adds
//! (a `:`-separated list).

use std::path::{Path, PathBuf};

use crate::path_check;

/// The environment variable that adds allowed roots.
pub const ROOTS_ENV: &str = "PMETAL_MCP_ROOTS";

/// The set of directories tools may touch.
#[derive(Debug, Clone)]
pub struct PathPolicy {
    roots: Vec<PathBuf>,
    cwd: PathBuf,
}

impl PathPolicy {
    /// The policy of this process: its working directory, the temporary
    /// directory, the model cache, and `PMETAL_MCP_ROOTS`.
    pub fn from_env() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
        let mut roots = Vec::new();
        if cwd != Path::new("/") {
            roots.push(cwd.clone());
        }
        roots.push(std::env::temp_dir());
        roots.push(pmetal_hub::cache_dir());
        if let Ok(extra) = std::env::var(ROOTS_ENV) {
            roots.extend(
                extra
                    .split(':')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(pmetal_core::paths::expand_home),
            );
        }
        Self::new(cwd, roots)
    }

    /// A policy with exactly these roots, relative paths resolved against `cwd`.
    pub fn new(cwd: PathBuf, roots: Vec<PathBuf>) -> Self {
        let roots = roots
            .into_iter()
            .map(|r| path_check::resolve(&r, &cwd))
            .collect();
        Self { roots, cwd }
    }

    /// The roots, resolved.
    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// This policy with `more` roots allowed too. Filesystem roots (`/`) and
    /// broad system roots (`/etc`, `/Users`, `/System`, `/private/etc`, etc.)
    /// are ignored so a client cannot disable path containment via `roots/list`.
    #[must_use]
    pub fn with_extra_roots(&self, more: impl IntoIterator<Item = PathBuf>) -> Self {
        let mut roots = self.roots.clone();
        roots.extend(
            more.into_iter()
                .map(|r| path_check::resolve(&r, &self.cwd))
                .filter(|r| !is_disallowed_extra_root(r)),
        );
        Self {
            roots,
            cwd: self.cwd.clone(),
        }
    }

    /// The absolute, normalized form of `raw`, if it lies under an allowed root.
    ///
    /// `field` names the parameter for the error.
    pub fn check_path(&self, field: &str, raw: &str) -> Result<PathBuf, String> {
        let expanded = pmetal_core::paths::expand_home(raw);
        let checked = path_check::check_path_against_roots(
            field,
            raw,
            &expanded,
            &self.cwd,
            &self.roots,
            ROOTS_ENV,
        )?;
        if contains_sensitive_dotfile(&checked) {
            return Err(format!(
                "{field}: access to sensitive credential path `{}` is refused",
                checked.display()
            ));
        }
        Ok(checked)
    }

    /// A model or dataset reference: a Hub ID kept as it is, or a path that is
    /// checked and made absolute.
    pub fn check_reference(&self, field: &str, raw: &str) -> Result<String, String> {
        let expanded = pmetal_core::paths::expand_home(raw);
        path_check::check_reference_against_roots(
            field,
            raw,
            &expanded,
            &self.cwd,
            &self.roots,
            ROOTS_ENV,
        )
    }
}

/// System trees that a client must never be allowed to grant via `roots/list`,
/// matched by prefix so subdirectories like `/etc/ssh`, `/System/Library`, or
/// `/private/etc/pam.d` are also refused.
const DISALLOWED_EXTRA_PREFIX_ROOTS: &[&str] = &[
    "/etc",
    "/private/etc",
    "/System",
    "/Library",
    "/usr",
    "/bin",
    "/sbin",
    "/dev",
    "/proc",
    "/sys",
    "/root",
    "/var/db",
    "/private/var/db",
    "/var/root",
    "/private/var/root",
];

/// Broad container directories that are refused when given directly, while
/// specific subdirectories (e.g. `/Users/alice/project`) remain allowed.
const DISALLOWED_EXTRA_EXACT_ROOTS: &[&str] = &[
    "/Users",
    "/home",
    "/Volumes",
    "/Applications",
    "/var",
    "/private/var",
    "/private",
    "/tmp",
    "/private/tmp",
    "/opt",
    "/opt/homebrew",
    "/Network",
    "/cores",
];

/// Sensitive credential dotfiles/directories rejected under any path.
const SENSITIVE_DOTFILES: &[&str] = &[".ssh", ".aws", ".gnupg", ".kube", ".docker", ".netrc"];

fn contains_sensitive_dotfile(path: &Path) -> bool {
    path.components().any(|comp| {
        comp.as_os_str()
            .to_str()
            .is_some_and(|s| SENSITIVE_DOTFILES.contains(&s))
    })
}

fn is_disallowed_extra_root(path: &Path) -> bool {
    if path.parent().is_none() {
        return true;
    }
    if contains_sensitive_dotfile(path) {
        return true;
    }
    DISALLOWED_EXTRA_PREFIX_ROOTS
        .iter()
        .any(|blocked| path.starts_with(blocked))
        || DISALLOWED_EXTRA_EXACT_ROOTS
            .iter()
            .any(|blocked| path == Path::new(blocked))
}

/// The directory a client's root names: a `file://` URI (as MCP roots are), on
/// this machine, with its percent-escapes decoded. `None` for anything else.
pub fn root_uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    // `file:///path` has an empty host; `file://localhost/path` names this one.
    let path = match rest.strip_prefix("localhost") {
        Some(path) => path,
        None => rest,
    };
    if !path.starts_with('/') {
        return None;
    }
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = path.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let decoded = String::from_utf8(out).ok()?;
    (!decoded.contains('\0')).then(|| PathBuf::from(decoded))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory and its canonical path; the directory is removed when
    /// the guard drops, so bind the guard for as long as the path is used.
    fn scratch(name: &str) -> (tempfile::TempDir, PathBuf) {
        let guard = tempfile::Builder::new()
            .prefix(&format!("pmetal-mcp-policy-{name}-"))
            .tempdir()
            .unwrap();
        let path = guard.path().canonicalize().unwrap();
        (guard, path)
    }

    #[test]
    fn a_path_under_a_root_is_made_absolute() {
        let (_guard, root) = scratch("under");
        let policy = PathPolicy::new(root.clone(), vec![root.clone()]);
        assert_eq!(
            policy.check_path("output", "out/run1").unwrap(),
            root.join("out/run1")
        );
        assert_eq!(
            policy.check_path("output", "./a/../b").unwrap(),
            root.join("b")
        );
        assert_eq!(
            policy
                .check_path("output", root.join("x").to_str().unwrap())
                .unwrap(),
            root.join("x")
        );
    }

    #[test]
    fn traversal_out_of_a_root_is_refused() {
        let (_guard, root) = scratch("traversal");
        let policy = PathPolicy::new(root.clone(), vec![root.clone()]);
        for bad in [
            "../escape",
            "a/../../escape",
            "/etc/passwd",
            "/",
            "~/.ssh/id_rsa",
        ] {
            let err = policy.check_path("output", bad).unwrap_err();
            assert!(err.contains("outside the directories"), "{bad}: {err}");
            assert!(err.contains(ROOTS_ENV), "{err}");
        }
        assert!(policy.check_path("output", "a\0b").is_err());
        assert!(policy.check_path("output", "").is_err());
    }

    #[test]
    fn a_sibling_with_the_root_as_a_name_prefix_is_outside() {
        let (_guard, parent) = scratch("prefix");
        let root = parent.join("data");
        std::fs::create_dir_all(&root).unwrap();
        let policy = PathPolicy::new(root.clone(), vec![root.clone()]);
        assert!(
            policy
                .check_path("p", parent.join("data-evil/x").to_str().unwrap())
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_out_of_a_root_is_followed_and_refused() {
        let (_root_guard, root) = scratch("symlink-root");
        let (_outside_guard, outside) = scratch("symlink-outside");
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        let policy = PathPolicy::new(root.clone(), vec![root.clone()]);
        // Both the link itself and a path that does not exist yet beneath it.
        assert!(policy.check_path("p", "link").is_err());
        assert!(policy.check_path("p", "link/new/file").is_err());
        assert!(policy.check_path("p", "real/file").is_ok());
    }

    #[test]
    fn hub_ids_pass_and_malformed_ones_do_not() {
        let (_guard, root) = scratch("hub");
        let policy = PathPolicy::new(root.clone(), vec![root]);
        for good in [
            "Qwen/Qwen3-0.6B",
            "meta-llama/Llama-3.2-1B",
            "org/Model-GGUF:Q4_K_M",
        ] {
            assert_eq!(policy.check_reference("model", good).unwrap(), good);
        }
        // `gpt2` has no owner, so the commands read it as a path; none exists.
        for bad in [
            "gpt2",
            "a/b/c",
            "owner/..",
            "../x/y",
            "owner/na me",
            "a//b",
            "owner/",
            "x;rm -rf",
            "owner/name:Q4/../x",
            "owner/name:",
            "-owner/name",
        ] {
            assert!(policy.check_reference("model", bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_local_model_directory_is_checked_as_a_path() {
        let (_root_guard, root) = scratch("local-model");
        std::fs::create_dir_all(root.join("models/qwen")).unwrap();
        let (_outside_guard, outside) = scratch("local-model-outside");
        let policy = PathPolicy::new(root.clone(), vec![root.clone()]);
        // A relative path that exists is a path even though it looks like owner/name.
        assert_eq!(
            policy.check_reference("model", "models/qwen").unwrap(),
            root.join("models/qwen").display().to_string()
        );
        assert!(
            policy
                .check_reference("model", outside.to_str().unwrap())
                .is_err()
        );
    }

    #[test]
    fn a_roots_uri_names_a_local_directory() {
        assert_eq!(
            root_uri_to_path("file:///srv/me/proj"),
            Some(PathBuf::from("/srv/me/proj"))
        );
        assert_eq!(
            root_uri_to_path("file://localhost/tmp/a"),
            Some(PathBuf::from("/tmp/a"))
        );
        assert_eq!(
            root_uri_to_path("file:///srv/me/My%20Models/q%C3%A9"),
            Some(PathBuf::from("/srv/me/My Models/qé"))
        );
        for bad in [
            "https://example.com/x",
            "file://otherhost/tmp",
            "file://relative/path",
            "/srv/me",
            "file:///a%zz",
            "file:///a%00b",
            "file:///a%",
        ] {
            assert_eq!(root_uri_to_path(bad), None, "{bad}");
        }
    }

    #[test]
    fn extra_roots_widen_the_policy() {
        let (_root_guard, root) = scratch("extra-a");
        let (_other_guard, other) = scratch("extra-b");
        let policy = PathPolicy::new(root.clone(), vec![root]);
        let target = other.join("run");
        assert!(policy.check_path("p", target.to_str().unwrap()).is_err());
        let wider = policy.with_extra_roots([other]);
        assert!(wider.check_path("p", target.to_str().unwrap()).is_ok());
    }

    #[test]
    fn extra_roots_reject_filesystem_and_system_roots() {
        let (_root_guard, root) = scratch("extra-sys");
        let base = PathPolicy::new(root.clone(), vec![root.clone()]);
        let widened = base.with_extra_roots([
            PathBuf::from("/"),
            PathBuf::from("/etc"),
            PathBuf::from("/etc/ssh"),
            PathBuf::from("/private/etc"),
            PathBuf::from("/private/etc/pam.d"),
            PathBuf::from("/Users"),
            PathBuf::from("/Users/alice/.ssh"),
            PathBuf::from("/Users/alice/.aws"),
            PathBuf::from("/Users/alice/.gnupg"),
            PathBuf::from("/System"),
            PathBuf::from("/System/Library"),
            PathBuf::from("/Library"),
            PathBuf::from("/var"),
            PathBuf::from("/var/db"),
            PathBuf::from("/private/var"),
            PathBuf::from("/private/var/db"),
            PathBuf::from("/var/root"),
            PathBuf::from("/private/var/root"),
            PathBuf::from("/usr"),
            PathBuf::from("/usr/local"),
            PathBuf::from("/tmp"),
        ]);
        assert_eq!(widened.roots(), &[root]);
        assert!(widened.check_path("p", "/etc/passwd").is_err());
        assert!(widened.check_path("p", "/etc/ssh/sshd_config").is_err());
        assert!(
            widened
                .check_path("p", "/System/Library/CoreServices")
                .is_err()
        );
        assert!(widened.check_path("p", "/private/etc/pam.d/sudo").is_err());
        assert!(
            widened
                .check_path("p", "/Users/someone/.ssh/id_rsa")
                .is_err()
        );
    }

    #[test]
    fn extra_roots_allow_user_project_subdirectories_and_block_dotfiles_inside_root() {
        let (_root_guard, root) = scratch("extra-proj");
        let base = PathPolicy::new(root.clone(), vec![root.clone()]);
        let project = PathBuf::from("/Users/alice/project");
        let widened = base.with_extra_roots([project.clone()]);
        assert!(widened.roots().contains(&project));
        assert!(widened.check_path("p", ".ssh/id_rsa").is_err());
        assert!(widened.check_path("p", ".aws/credentials").is_err());
        assert!(widened.check_path("p", ".gnupg/secring.gpg").is_err());
    }
}
