# pmetal mcp-client

Connect to external Model Context Protocol (MCP) servers configured in `~/.pmetal/mcp.json` over stdio or Streamable HTTP.

## Usage

```bash
pmetal mcp-client list
pmetal mcp-client call <SERVER::TOOL> --args '{"key":"value"}'
```

## Subcommands

| Subcommand | Description |
|------------|-------------|
| `list` | Connect to enabled servers in `mcp.json` and list discovered `<server>::<tool>` definitions |
| `call <SERVER::TOOL>` | Invoke a remote tool with a JSON `--args` payload |
