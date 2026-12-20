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
    sh packaging/install.sh --version v0.9.0 --prefix "$HOME/.local"
    ```
- `homebrew/pmetal.rb.in` — Homebrew formula template for `epistates/tap/pmetal`. Replace `__VERSION__` (without leading `v`) and `__SHA256__` during release publishing.
- `smoke.sh` — Clean-environment (`env -i`) release smoke check that verifies archive layout (`pmetal` + `mlx.metallib`), runs `./pmetal --version`, and checks `otool -L` for non-portable build/developer path leaks.
  ```sh
  sh packaging/smoke.sh dist/pmetal-cli-aarch64-apple-darwin.tar.gz
  ```

## Release Checklist

1. Build `pmetal` and stage `pmetal` + `mlx.metallib` into `pmetal-cli-aarch64-apple-darwin.tar.gz`.
2. Generate `SHA256SUMS` containing the tarball checksum.
3. Run `sh packaging/smoke.sh pmetal-cli-aarch64-apple-darwin.tar.gz`.
4. Render `homebrew/pmetal.rb.in` with the release version and SHA-256 and update `epistates/tap`.
