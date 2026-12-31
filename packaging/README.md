# PMetal Packaging

Release packaging assets for distributing the `pmetal` CLI on macOS (Apple Silicon).

## Files

- `install.sh` — POSIX `sh` installer that downloads the release tarball over HTTPS (`--proto '=https' --tlsv1.2`), verifies its SHA-256 against `SHA256SUMS`, and atomically installs `pmetal` and `mlx.metallib` into `$HOME/.local/bin/` (override with `--prefix`).
  - Preview without touching the network or disk:
    ```sh
    sh packaging/install.sh --dry-run
    ```
  - Pin a specific release:
    ```sh
    sh packaging/install.sh --version v0.12.0 --prefix "$HOME/.local"
    ```
- `homebrew/pmetal.rb.in` — Homebrew formula template for `epistates/tap/pmetal`. Replace `__VERSION__` (without leading `v`) and `__SHA256__` during release publishing.
- `smoke.sh` — Clean-environment (`env -i`) release smoke check that verifies archive layout (`pmetal` + `mlx.metallib`), checks the version, verifies `info --json` selects the packaged Metal library with the expected digest, and checks `otool -L` for non-portable build/developer path leaks.
  ```sh
  sh packaging/smoke.sh dist/pmetal-v0.12.0-aarch64-apple-darwin.tar.gz
  ```

- `smoke-wheel.py` checks the installed extension, bundled CLI, `libpmetal_mlx.dylib` rpath/install name, library selection, versions and dynamic dependencies with an empty home. Run `<venv>/bin/python -I packaging/smoke-wheel.py` after installing the wheel in a fresh environment. Pass an extracted CLI directory as an optional argument to compare packaged files byte for byte.
- `sh packaging/smoke-app.sh PMetal.app [cli-artifact]` relocates the app to a temporary path containing spaces. For shared-MLX bundles it verifies `Contents/Frameworks/libpmetal_mlx.dylib` (`@rpath/libpmetal_mlx.dylib`) and `Frameworks` `LC_RPATH` on `pmetal-gui` and `pmetal` (and checks Epichord links only system libs), then runs `--check-bundle` with an empty home and no window. When `cli-artifact` is provided for a static bundle, it also verifies the arm64 sidecar UUID and `mlx.metallib` against the extracted release.

## Release Checklist

1. Build `pmetal` and stage `pmetal` + `mlx.metallib` into `pmetal-v0.12.0-aarch64-apple-darwin.tar.gz`.
2. Generate `SHA256SUMS` containing the tarball checksum.
3. Run `sh packaging/smoke.sh pmetal-v0.12.0-aarch64-apple-darwin.tar.gz`.
4. Render `homebrew/pmetal.rb.in` with the release version and SHA-256 and update `epistates/tap`.
