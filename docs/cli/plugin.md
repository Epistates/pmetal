# pmetal plugin

Manage native C-ABI (`PMETAL_PLUGIN_ABI_V1`) plugins for custom quantization schemes, architectures, and samplers.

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
