# pmetal plugin

This experimental command creates C ABI scaffolding and lists manifests.
It does not execute third-party plugins. Build with
`cargo build -p pmetal --features experimental-plugins` to enable it.

## Usage

```bash
pmetal plugin list
pmetal plugin new <NAME>
pmetal plugin new my-quant --output ./plugins
```

## Subcommands

| Subcommand | Description |
|------------|-------------|
| `new <NAME>` | Scaffold a starter Rust `cdylib` plugin crate, `plugin.json` manifest, and C99 `include/pmetal_plugin.h` header |
| `list` | List installed plugin manifests under `~/.pmetal/plugins` |
