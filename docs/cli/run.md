# pmetal run

Download a model if not yet cached and launch interactive chat or single-prompt generation.

## Usage

```bash
pmetal run <MODEL>
pmetal run <MODEL> --prompt "Summarize this paper." --max-tokens 256
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `<MODEL>` | required | Hugging Face model ID or local model directory |
| `-p`, `--prompt` | none (interactive chat) | Run single-prompt completion instead of interactive REPL |
| `-s`, `--system` | none | Optional system prompt |
| `--max-tokens` | `512` | Maximum tokens to generate |
| `-t`, `--temperature` | `0.7` | Sampling temperature |
