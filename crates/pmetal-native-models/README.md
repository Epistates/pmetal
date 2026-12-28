# pmetal-native-models

Compiled fast-path native LLM inference engines over [`pmetal-runtime`](../pmetal-runtime):

- `qwen3_native` (alias `qwen3`) — Qwen3, Qwen3.5, Qwen3-Next, and Qwen4 families
- `gemma4_native` (alias `gemma4`) — Gemma 4
- `deepseek_native` (alias `deepseek`) — DeepSeek-V3 MLA
- `gpt_oss_native` (alias `gpt_oss`) — GPT-OSS
- `llama4_native` (alias `llama4`) — Llama 4
- `native_checkpoint` (alias `checkpoint`) — shared checkpoint loading helpers
- `generate` — shared pipelined generation and benchmark loop

Keeping these engines in their own crate lets pure tensor-runtime consumers
(`pmetal-runtime`) and minimal CLI builds (`pmetal --no-default-features --features native-only`)
stay lean without pulling in `pmetal-models`, `pmetal-cache`, `pmetal-data`, or `pmetal-gguf`.
