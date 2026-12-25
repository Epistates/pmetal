//! Finding the `pmetal` executable the jobs run.
//!
//! One search for every surface. After an explicit `PMETAL_BIN` it looks beside
//! the running program (a bundled app carries its own copy; the command line
//! finds itself), then in the usual install places, then on `PATH`. The install
//! places matter because an app opened from Finder gets launchd's `PATH`,
//! which has neither Homebrew's nor Cargo's `bin`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// The variable that names the executable to run.
pub const BINARY_ENV: &str = "PMETAL_BIN";

/// Where a discovered `pmetal` binary came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinarySource {
    /// Explicit `PMETAL_BIN` environment override.
    ExplicitEnv,
    /// Sibling next to the running GUI / CLI executable (e.g. app bundle sidecar or `target/<profile>`).
    Sidecar,
    /// Cargo `target/{debug,release}` directory in the active development workspace.
    WorkspaceTarget,
    /// `~/.cargo/bin/pmetal` (or `$CARGO_HOME/bin/pmetal`).
    CargoBin,
    /// Fixed system package path (`/opt/homebrew/bin/pmetal`, `/usr/local/bin/pmetal`).
    FixedInstall,
    /// Discovered via `PATH`.
    PathLookup,
    /// Resolved binary could not be located on disk.
    Missing,
}

/// Diagnostic inspection of the active `pmetal` subprocess binary.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BinaryInfo {
    /// Resolved executable path, or `None` if no binary could be found.
    pub path: Option<String>,
    /// Where the binary came from.
    pub source: BinarySource,
    /// Output of `pmetal --version`, if available.
    pub version: Option<String>,
    /// Crate version `pmetal-supervisor` was compiled against (for parity checks).
    pub expected_version: String,
    /// Top-level subcommands reported by `pmetal --help`.
    pub subcommands: Vec<String>,
    /// Human-readable warning if missing, stale vs `expected_version`, or lacking commands.
    pub warning: Option<String>,
    /// Error message when discovery failed completely.
    pub error: Option<String>,
}

/// Discover workspace target binaries (`target/debug/pmetal` / `target/release/pmetal`)
/// when `exe` lives inside a Cargo `target/<profile>` directory.
fn workspace_target_candidates(exe: Option<&Path>) -> Vec<PathBuf> {
    let Some(exe) = exe else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cur = exe.parent();
    while let Some(dir) = cur {
        if dir.file_name().and_then(|n| n.to_str()) == Some("target") {
            for profile in ["debug", "release"] {
                let candidate = dir.join(profile).join("pmetal");
                if !out.contains(&candidate) {
                    out.push(candidate);
                }
            }
            break;
        }
        cur = dir.parent();
    }
    out
}

/// The `pmetal` to run, or why there is none.
///
/// An explicit `PMETAL_BIN` is never second-guessed: if it is not a file the
/// answer is an error, not a quiet run of some other `pmetal`.
pub fn locate_pmetal_binary() -> Result<PathBuf, String> {
    locate_pmetal_binary_with_source().map(|(path, _)| path)
}

/// Inspect the resolved `pmetal` executable's version, source, and compiled subcommands.
pub fn inspect_pmetal_binary() -> BinaryInfo {
    inspect_binary(locate_pmetal_binary_with_source())
}

/// Inspect the exact executable selected when the job supervisor started.
/// A new workspace build may have appeared since that choice was made.
pub fn inspect_binary(located: Result<(PathBuf, BinarySource), String>) -> BinaryInfo {
    let expected_version = env!("CARGO_PKG_VERSION").to_string();
    match located {
        Err(err) => BinaryInfo {
            path: None,
            source: BinarySource::Missing,
            version: None,
            expected_version,
            subcommands: Vec::new(),
            warning: Some(err.clone()),
            error: Some(err),
        },
        Ok((path, source)) => {
            let version = std::process::Command::new(&path)
                .arg("--version")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let subcommands = std::process::Command::new(&path)
                .arg("--help")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|help| parse_help_subcommands(&help))
                .unwrap_or_default();

            let mut warnings = Vec::new();
            if let Some(ref v) = version {
                if !v.contains(&expected_version) {
                    warnings.push(format!(
                        "Active binary reports `{v}` (expected `{expected_version}` from `{}`). Some newer subcommands or flags may fail until `cargo build -p pmetal --features full` updates your binary.",
                        path.display()
                    ));
                }
            }
            if !subcommands.is_empty() && !subcommands.iter().any(|c| c == "speak") {
                warnings.push(format!(
                    "Binary `{}` appears built without multimodal/speech subcommands (e.g. `speak`). Rebuild with `--features full`.",
                    path.display()
                ));
            }
            BinaryInfo {
                path: Some(path.display().to_string()),
                source,
                version,
                expected_version,
                subcommands,
                warning: (!warnings.is_empty()).then(|| warnings.join(" ")),
                error: None,
            }
        }
    }
}

fn parse_help_subcommands(help: &str) -> Vec<String> {
    let mut subs = Vec::new();
    let mut in_commands = false;
    for line in help.lines() {
        let trimmed = line.trim();
        if trimmed == "Commands:" {
            in_commands = true;
            continue;
        }
        if in_commands {
            if trimmed.is_empty() || !line.starts_with(' ') {
                if trimmed == "Options:" || trimmed == "Arguments:" {
                    break;
                }
                continue;
            }
            if let Some(cmd) = trimmed.split_whitespace().next()
                && cmd != "help"
                && !subs.iter().any(|existing| existing == cmd)
            {
                subs.push(cmd.to_string());
            }
        }
    }
    subs
}

/// The `pmetal` jobs run, for a caller that has no use for a reason: the
/// explicit `PMETAL_BIN` as given (starting it reports what is wrong with it),
/// else the one found, else plain `pmetal` for the operating system's own
/// search.
pub fn resolve_pmetal_binary() -> PathBuf {
    explicit(std::env::var_os(BINARY_ENV))
        .or_else(|| locate_pmetal_binary().ok())
        .unwrap_or_else(|| PathBuf::from("pmetal"))
}

fn explicit(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Resolve the CLI and retain its source for diagnostics about the running app.
pub fn locate_pmetal_binary_with_source() -> Result<(PathBuf, BinarySource), String> {
    locate_with_source(
        std::env::var_os(BINARY_ENV),
        std::env::current_exe().ok().as_deref(),
        std::env::var_os("CARGO_HOME").map(PathBuf::from),
        dirs::home_dir(),
        std::env::var_os("PATH"),
        &[
            PathBuf::from("/Applications/PMetal.app/Contents/MacOS/pmetal"),
            PathBuf::from("/opt/homebrew/bin/pmetal"),
            PathBuf::from("/usr/local/bin/pmetal"),
        ],
    )
}

/// [`locate_pmetal_binary`] with its inputs given, so the search can be tested.
#[cfg(test)]
fn locate_with(
    explicit_bin: Option<OsString>,
    exe: Option<&Path>,
    cargo_home: Option<PathBuf>,
    home: Option<PathBuf>,
    path_var: Option<OsString>,
    fixed: &[PathBuf],
) -> Result<PathBuf, String> {
    locate_with_source(explicit_bin, exe, cargo_home, home, path_var, fixed).map(|(p, _)| p)
}

fn locate_with_source(
    explicit_bin: Option<OsString>,
    exe: Option<&Path>,
    cargo_home: Option<PathBuf>,
    home: Option<PathBuf>,
    path_var: Option<OsString>,
    fixed: &[PathBuf],
) -> Result<(PathBuf, BinarySource), String> {
    if let Some(path) = explicit(explicit_bin) {
        return if path.is_file() {
            Ok((path, BinarySource::ExplicitEnv))
        } else {
            Err(format!(
                "{BINARY_ENV} points to {}, which is not a file. Unset it to use the \
                 installed pmetal, or point it at the pmetal executable.",
                path.display()
            ))
        };
    }

    let mut candidates: Vec<(PathBuf, BinarySource)> = Vec::new();
    // The bundled app carries it beside its own executable; when the running
    // program is `pmetal` itself, this is itself.
    if let Some(dir) = exe.and_then(Path::parent) {
        candidates.push((dir.join("pmetal"), BinarySource::Sidecar));
    }
    for target_bin in workspace_target_candidates(exe) {
        candidates.push((target_bin, BinarySource::WorkspaceTarget));
    }
    if let Some(cargo) = cargo_home.or_else(|| home.as_ref().map(|h| h.join(".cargo"))) {
        candidates.push((cargo.join("bin/pmetal"), BinarySource::CargoBin));
    }
    // A GUI checkout without a CLI build can use the signed app's full
    // sidecar. Keep other consumers' package-manager lookup order unchanged.
    let desktop = exe.is_some_and(|p| p.file_name().is_some_and(|n| n == "pmetal-gui"));
    candidates.extend(
        fixed
            .iter()
            .filter(|p| desktop || !p.ends_with("Contents/MacOS/pmetal"))
            .cloned()
            .map(|p| (p, BinarySource::FixedInstall)),
    );
    if let Some(path_var) = path_var {
        candidates.extend(
            std::env::split_paths(&path_var)
                .map(|dir| (dir.join("pmetal"), BinarySource::PathLookup)),
        );
    }

    candidates
        .into_iter()
        .find(|(c, _)| c.is_file())
        .ok_or_else(|| {
            "The pmetal command-line tool was not found, and every job needs it. \
             Reinstall PMetal, install the tool (brew install pmetal, or cargo install pmetal), \
             or set PMETAL_BIN to its path."
                .to_string()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn executable(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(&path, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn pmetal_bin_wins_over_everything() {
        let dir = tempfile::tempdir().unwrap();
        let chosen = executable(&dir.path().join("chosen"), "mine");
        let beside = executable(&dir.path().join("app"), "pmetal");
        let found = locate_with(
            Some(chosen.clone().into()),
            Some(&dir.path().join("app/gui")),
            None,
            None,
            None,
            &[],
        )
        .unwrap();
        assert_eq!(found, chosen);
        assert!(beside.exists());
    }

    #[test]
    fn a_wrong_pmetal_bin_is_an_error_not_a_quiet_fallback() {
        let dir = tempfile::tempdir().unwrap();
        executable(&dir.path().join("app"), "pmetal");
        let err = locate_with(
            Some("/no/such/pmetal".into()),
            Some(&dir.path().join("app/gui")),
            None,
            None,
            None,
            &[],
        )
        .unwrap_err();
        assert!(
            err.contains("PMETAL_BIN") && err.contains("/no/such/pmetal"),
            "{err}"
        );
    }

    #[test]
    fn the_program_itself_is_found_when_it_is_pmetal() {
        let dir = tempfile::tempdir().unwrap();
        let me = executable(&dir.path().join("bin"), "pmetal");
        let found = locate_with(None, Some(&me), None, None, None, &[]).unwrap();
        assert_eq!(found, me);
    }

    #[test]
    fn the_bundled_sidecar_is_found_before_an_installed_copy() {
        let dir = tempfile::tempdir().unwrap();
        let sidecar = executable(&dir.path().join("Contents/MacOS"), "pmetal");
        let cargo = dir.path().join("cargo");
        executable(&cargo.join("bin"), "pmetal");
        let found = locate_with(
            None,
            Some(&dir.path().join("Contents/MacOS/PMetal")),
            Some(cargo),
            None,
            None,
            &[],
        )
        .unwrap();
        assert_eq!(found, sidecar);
    }

    #[test]
    fn desktop_uses_the_installed_app_before_homebrew_but_prefers_a_workspace_build() {
        let root = tempfile::tempdir().unwrap();
        let gui = root.path().join("target/debug/pmetal-gui");
        let app = executable(&root.path().join("PMetal.app/Contents/MacOS"), "pmetal");
        let brew = executable(&root.path().join("brew"), "pmetal");
        let fixed = [app.clone(), brew.clone()];
        let locate = |exe: &Path| locate_with(None, Some(exe), None, None, None, &fixed).unwrap();
        assert_eq!(locate(&gui), app);
        assert_eq!(locate(&root.path().join("mcp")), brew);
        let local = executable(&root.path().join("target/debug"), "pmetal");
        assert_eq!(locate(&gui), local);
    }

    #[test]
    fn cargo_install_is_found_without_it_being_on_path() {
        let dir = tempfile::tempdir().unwrap();
        let installed = executable(&dir.path().join(".cargo/bin"), "pmetal");
        let found =
            locate_with(None, None, None, Some(dir.path().to_path_buf()), None, &[]).unwrap();
        assert_eq!(found, installed);
    }

    #[test]
    fn path_is_searched_last() {
        let dir = tempfile::tempdir().unwrap();
        let on_path = executable(&dir.path().join("elsewhere"), "pmetal");
        let found = locate_with(
            None,
            None,
            None,
            None,
            Some(std::env::join_paths([dir.path().join("elsewhere")]).unwrap()),
            &[],
        )
        .unwrap();
        assert_eq!(found, on_path);
    }

    #[test]
    fn nothing_found_says_what_to_do() {
        let dir = tempfile::tempdir().unwrap();
        let err = locate_with(
            None,
            Some(&dir.path().join("x/gui")),
            Some(dir.path().join("cargo")),
            Some(dir.path().to_path_buf()),
            Some(OsString::new()),
            &[],
        )
        .unwrap_err();
        assert!(err.contains("PMETAL_BIN"), "{err}");
    }

    #[test]
    fn an_empty_pmetal_bin_is_not_a_choice() {
        assert_eq!(explicit(Some(OsString::new())), None);
        assert_eq!(
            explicit(Some("/x/pmetal".into())),
            Some(PathBuf::from("/x/pmetal"))
        );
    }
}
