# PMetal workflow reference

Each nine-second recording covers a specific training, inference, or deployment task. The desktop and terminal clips use PMetal captures. The other clips visualize recorded inputs, outputs and estimates. Playback time is compressed. For the full training workflow, start with the [24-second overview](../README.md#train-on-your-own-data).

| Watch in 1080p | Try it |
| --- | --- |
| [Estimate training memory](../public/demos/fit.mp4?raw=true) | [Compare two context lengths](#estimate-memory) before downloading weights. |
| [Steer a live run](../public/demos/controls.mp4?raw=true) | Start a [desktop fine-tune](../README.md#desktop-app). Under **Live training control**, choose **LR ×0.5**, then **Save checkpoint**. Look under the run’s `checkpoints/` directory. |
| [Open Quantize](../public/demos/terminal.mp4?raw=true) | In [`pmetal tui`](../docs/cli/tui.md), press **Ctrl+P** from System, type `quan`, and press **Enter** to open Quantize. |
| [Classify voice messages](../public/demos/voice.mp4?raw=true) | [Transcribe and classify a local recording](#local-audio). |
| [Select an adapter per request](../public/demos/switch.mp4?raw=true) | [Send the same request](../README.md#serve-the-adapter) with the base model ID and the adapter name. |
| [Rerank internal documents](../public/demos/search.mp4?raw=true) | [Compare vector search with reranking](#search-three-help-articles). |
| [Fix a failing test](../public/demos/code.mp4?raw=true) | [Send a failing case to a local coding model](#ask-for-a-code-fix). |
| [Stream frozen layers](../public/demos/stream.mp4?raw=true) | [Stream the frozen layers from SSD](#stream-training-and-export-gguf) while training a LoRA adapter. |
| [Quantize for deployment](../public/demos/export.mp4?raw=true) | [Fuse the adapter and export GGUF](#stream-training-and-export-gguf), then check the answer again. |
| [Split a model across Macs](../public/demos/cluster.mp4?raw=true) | [Plan a two-Mac split](#plan-a-two-mac-split) using example hardware. |

Use the [product CLI](../README.md#installation) from the repository root. Model IDs download weights on first use when the command needs them. The examples use the default loopback address. Stop each server with **Ctrl+C** before starting another on the same port.

## Local training reference

To reproduce the overview, use a dedicated working directory. Stage the Qwen/Qwen3.5-0.8B checkpoint in `./base` and save the [synthetic classification fixture](tickets.jsonl) as `train.jsonl`. This fixture checks the training and serving workflow. Use an independent evaluation set to measure accuracy.

```bash
export HF_HUB_OFFLINE=1
pmetal dataset validate --path train.jsonl
pmetal train --model ./base --dataset train.jsonl --output adapter \
  --epochs 4 --batch-size 2 --gradient-accumulation-steps 1 \
  --max-seq-len 128 --no-sequence-packing --logging-steps 1 --log-metrics metrics.jsonl
printf '%s' 'Route: Duplicate charges detected during account reconciliation.' > request.txt
pmetal infer --model ./base --lora adapter/adapter_model.safetensors \
  --chat --no-thinking --temperature 0 --prompt "$(cat request.txt)" \
  --json > response.json
jq '{text, stopped_by}' response.json
```

The local reference run returned `BILLING` and stopped at `eos`. The video shows only the stop reason. [Serve the adapter](../README.md#serve-the-adapter) to check the same prompt over HTTP. For this checkpoint, include `"chat_template_kwargs":{"enable_thinking":false}` in the request to match `--no-thinking`.

## Local audio

Stage the CohereLabs/cohere-transcribe-2.0-nano checkpoint under `./asr` and supply a recording at `recording.aiff`. Use the adapter from the reference run or substitute your own adapter and prompt format.

```bash
pmetal transcribe --model ./asr --input recording.aiff --language en --output transcript.txt
pmetal infer --model ./base --lora adapter/adapter_model.safetensors \
  --chat --no-thinking --temperature 0 --prompt "Route: $(cat transcript.txt)"
```

The following independent examples use Hub identifiers. Run them in a fresh shell with Hub access or stage their checkpoints in advance.

## Estimate memory

```bash
pmetal fit Qwen/Qwen3.5-0.8B --intent train --context 2048 --recommend
pmetal fit Qwen/Qwen3.5-0.8B --intent train --context 8192 --recommend
```

On the demo Mac, PMetal estimated 7.7 GB and 20.9 GB for LoRA training and recommended batches of 22 and 6. These estimates use the cached checkpoint and the device’s available memory. [Fit options](../docs/cli/fit.md)

## Search three help articles

Start `pmetal serve --model Qwen/Qwen3.5-0.8B` and wait for it to load. Run this in another terminal with Node.js 18 or later. The first request embeds the question and articles. The second asks PMetal to score the same articles against the question.

```bash
node --input-type=module <<'JS'
const model = 'Qwen/Qwen3.5-0.8B'
const query = 'How many days does a refund take?'
const documents = [
  'Reset your password using the sign-in link.',
  'Shipping takes two days after dispatch.',
  'Refunds reach your card in five business days.'
]
async function post(route, body) {
  const r = await fetch('http://127.0.0.1:8080/v1/' + route, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({model, ...body})
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}
const {data} = await post('embeddings', {input: [query, ...documents]})
const [q, ...vectors] = data.map(item => item.embedding)
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0)
const cosine = v => dot(q, v) / Math.sqrt(dot(q, q) * dot(v, v))
console.table(vectors.map((v, i) => ({article: documents[i], cosine: cosine(v)}))
  .sort((a, b) => b.cosine - a.cosine))
const {results} = await post('rerank', {query, documents})
console.table(results.map(r => ({article: documents[r.index], score: r.relevance_score})))
JS
```

In this example, vector similarity ranked shipping first. Reranking put the five-business-day refund policy first. Compare the order within each list. The two scoring methods use different scales.

## Ask for a code fix

Start `pmetal serve --model Qwen/Qwen3.5-4B`. Once the server is ready, send the failing case from another terminal.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-4B","temperature":0,"max_tokens":100,
       "chat_template_kwargs":{"enable_thinking":false},
       "messages":[{"role":"user","content":"Fix the arithmetic bug in this JavaScript line. Use the price and quantity to calculate the total cost. Test: total(12, 3) should be 36, but gives 15. Return only one line of JavaScript matching the same syntax, without Markdown or explanations.\nconst total = (price, qty) => price + qty;"}]}'
```

The model proposed replacing `+` with `*`. We checked the expression against two cases, `total(12, 3) === 36` and `total(4, 5) === 20`. To connect an existing coding client, see [`pmetal launch`](../docs/cli/launch.md).

## Stream training and export GGUF

This run uses **Qwen3-0.6B**, a dense checkpoint that supports [streamed LoRA training](../docs/cli/train.md). It creates its own adapter in `streamed/`. Keep it paired with this base model. Choose fresh output paths if you already have files with these names.

```bash
pmetal train --model Qwen/Qwen3-0.6B --dataset examples/tickets.jsonl --output streamed \
  --epochs 4 --batch-size 2 --gradient-accumulation-steps 1 --max-seq-len 128 \
  --no-sequence-packing --logging-steps 1 --log-metrics metrics.jsonl --stream-layers
pmetal fuse --model Qwen/Qwen3-0.6B --lora streamed --output packed-base
pmetal quantize --model packed-base --output router.gguf --method q4_k_m

for model in ./packed-base ./router.gguf; do
  pmetal infer --model "$model" --chat --no-thinking --temperature 0 \
    --prompt "Route: Duplicate charges detected during account reconciliation." --max-tokens 24 --json
done
```

PMetal streamed 28 frozen layers per step. The fused weights occupied 1,503.3 MB and the [GGUF](../docs/cli/quantize.md) occupied 396.7 MB. Both returned `BILLING` for this prompt. Use a separate evaluation set to measure how quantization affects other inputs.

## Plan a two-Mac split

```bash
pmetal cluster plan --model 70B --peers 'studio:M4-Max:128:546:120,mini:M4-Pro:64:273:120' --json
```

This is a simulation. The planner uses a model-size preset and sample memory, bandwidth and link budgets. It assigned 54 layers to the first machine and 26 to the second. For an actual deployment, pass a local checkpoint directory and your own [peer specifications](../docs/cli/cluster.md).
