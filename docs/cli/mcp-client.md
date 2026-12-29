# pmetal mcp-client

Connect to external Model Context Protocol (MCP) servers configured in `~/.pmetal/mcp.json` over stdio or Streamable HTTP.

## Usage

```bash
pmetal mcp-client list [--config <PATH>]
pmetal mcp-client call <SERVER::TOOL> --args '{"key":"value"}' [--config <PATH>]
```

## Subcommands

| Subcommand | Description |
|------------|-------------|
| `list` | Connect to enabled servers in `mcp.json` and list discovered `<server>::<tool>` definitions |
| `call <SERVER::TOOL>` | Invoke a remote tool with a JSON `--args` payload |

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-c`, `--config <PATH>` | `~/.pmetal/mcp.json` | Alternate MCP client configuration file for `list` or `call` |
| `--args <JSON>` | `{}` | JSON arguments object for `call` |
