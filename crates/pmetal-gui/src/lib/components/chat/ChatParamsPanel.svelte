<script lang="ts">
  import type { ModelDefaults } from '#lib/api.js';
  import type { ChatParamsState, ProfileVisibility } from '#lib/chat.js';

  interface Props {
    params: ChatParamsState;
    resolvedDefaults: ModelDefaults | null;
    visibility: ProfileVisibility;
    onAttachImage: () => void;
    onAttachVideo: () => void;
  }

  let {
    params = $bindable(),
    resolvedDefaults,
    visibility,
    onAttachImage,
    onAttachVideo,
  }: Props = $props();

  function autoPh(value: number | null | undefined, fallback = 'Auto'): string {
    return value == null ? fallback : `Auto (${value})`;
  }
</script>

<div class="mt-3 pt-3 border-t border-surface-200 dark:border-surface-700 space-y-3">
  <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
    <div>
      <label class="label" for="inf-temp">Temperature</label>
      <input id="inf-temp" type="number" class="input text-sm" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.temperature)} bind:value={params.temperature} />
    </div>
    <div>
      <label class="label" for="inf-topk">Top-K</label>
      <input id="inf-topk" type="number" class="input text-sm" min="0" placeholder={autoPh(resolvedDefaults?.top_k)} bind:value={params.topK} />
    </div>
    <div>
      <label class="label" for="inf-topp">Top-P</label>
      <input id="inf-topp" type="number" class="input text-sm" step="0.05" min="0" max="1" placeholder={autoPh(resolvedDefaults?.top_p)} bind:value={params.topP} />
    </div>
    <div>
      <label class="label" for="inf-minp">Min-P</label>
      <input id="inf-minp" type="number" class="input text-sm" step="0.01" min="0" max="1" placeholder={autoPh(resolvedDefaults?.min_p, 'Auto (off)')} bind:value={params.minP} />
    </div>
  </div>

  <div class="grid grid-cols-2 md:grid-cols-5 gap-4">
    <div>
      <label class="label" for="inf-rep">Rep. Penalty</label>
      <input id="inf-rep" type="number" class="input text-sm" step="0.05" min="1" placeholder={autoPh(resolvedDefaults?.repetition_penalty, 'Auto (1.0)')} bind:value={params.repetitionPenalty} />
    </div>
    <div>
      <label class="label" for="inf-freq">Freq. Penalty</label>
      <input id="inf-freq" type="number" class="input text-sm" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.frequency_penalty, 'Auto (0.0)')} bind:value={params.frequencyPenalty} />
    </div>
    <div>
      <label class="label" for="inf-pres">Pres. Penalty</label>
      <input id="inf-pres" type="number" class="input text-sm" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.presence_penalty, 'Auto (0.0)')} bind:value={params.presencePenalty} />
    </div>
    <div>
      <label class="label" for="inf-seed">Seed</label>
      <input id="inf-seed" type="number" class="input text-sm" min="0" placeholder="Random" bind:value={params.seed} />
    </div>
    <div>
      <label class="label" for="inf-kvq">KV Cache</label>
      <select id="inf-kvq" class="input text-sm" bind:value={params.kvQuant}>
        <option value="auto">Auto</option>
        <option value="0">FP16</option>
        <option value="8">Q8</option>
        <option value="4">Q4</option>
        <option value="tq4">TurboQ4</option>
        <option value="tq8">TurboQ8</option>
        <option value="tq2_5">TurboQ2.5</option>
        <option value="tq3_5">TurboQ3.5</option>
      </select>
    </div>
  </div>

  <div class="grid grid-cols-2 md:grid-cols-5 gap-4 items-end">
    <div>
      <label class="label" for="inf-backend">Backend</label>
      <select id="inf-backend" class="input text-sm" bind:value={params.backend}>
        <option value="auto">Auto</option>
        <option value="standard">GPU (MLX/Metal)</option>
        {#if visibility.showAneControls}
          <option value="ane">ANE (Neural Engine)</option>
        {/if}
      </select>
    </div>
    {#if visibility.showAneControls}
      <div>
        <label class="label" for="inf-ane-weights">ANE Weights</label>
        <select id="inf-ane-weights" class="input text-sm" bind:value={params.aneWeights}>
          <option value="int8">INT8 (default)</option>
          <option value="fp16">FP16</option>
          <option value="lut6">LUT6</option>
          <option value="lut4">LUT4</option>
        </select>
      </div>
      <div>
        <label class="label" for="inf-ane-ctx">ANE Max Context</label>
        <input id="inf-ane-ctx" type="number" class="input text-sm" min="128" placeholder="4096" bind:value={params.aneMaxSeqLen} />
      </div>
    {/if}
    <div>
      <label class="label" for="inf-mode">Sampling Mode</label>
      <select id="inf-mode" class="input text-sm" bind:value={params.samplingMode}>
        <option value="auto">Auto</option>
        <option value="thinking-general">Thinking General</option>
        <option value="thinking-coding">Thinking Coding</option>
        <option value="instruct-general">Instruct General</option>
        <option value="instruct-reasoning">Instruct Reasoning</option>
      </select>
    </div>
    {#if visibility.showReasoningEffort}
      <div>
        <label class="label" for="inf-effort">Reasoning Effort</label>
        <select id="inf-effort" class="input text-sm" bind:value={params.reasoningEffort} title="For models with a reasoning_effort control: xhigh, medium, low (Qwen3.8); low, medium, high (gpt-oss)">
          <option value="">Model default</option>
          <option value="low">Low</option>
          <option value="medium">Medium</option>
          <option value="high">High</option>
          <option value="xhigh">XHigh</option>
        </select>
      </div>
    {/if}
    <div>
      <label class="label" for="inf-think-budget">Thinking Budget</label>
      <input id="inf-think-budget" type="number" class="input text-sm" min="0" placeholder="Unlimited" bind:value={params.thinkingBudget} />
    </div>
  </div>

  <div class="flex flex-wrap gap-x-5 gap-y-2 text-sm">
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.fp8} />
      <span class="text-surface-600 dark:text-surface-400">FP8 weights</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.noThinking} />
      <span class="text-surface-600 dark:text-surface-400">Disable thinking</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.hideThinking} />
      <span class="text-surface-600 dark:text-surface-400">Hide thinking</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer" title="Keep only the current turn's thinking in the prompt (models with preserve_thinking, e.g. Qwen3.8)">
      <input type="checkbox" class="rounded" bind:checked={params.noPreserveThinking} />
      <span class="text-surface-600 dark:text-surface-400">Drop earlier thinking</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.detectRepetition} />
      <span class="text-surface-600 dark:text-surface-400">Detect repetition</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.kvQjl} />
      <span class="text-surface-600 dark:text-surface-400">KV QJL</span>
    </label>
    {#if visibility.showMtpControls}
      <label class="flex items-center gap-2 cursor-pointer">
        <input type="checkbox" class="rounded" bind:checked={params.mtp} />
        <span class="text-surface-600 dark:text-surface-400">Qwen MTP</span>
      </label>
    {/if}
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.adaptiveVerify} />
      <span class="text-surface-600 dark:text-surface-400">Adaptive Verify</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.pld} />
      <span class="text-surface-600 dark:text-surface-400">Prompt Lookup (PLD)</span>
    </label>
    <label class="flex items-center gap-2 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={params.benchmark} />
      <span class="text-surface-600 dark:text-surface-400">Benchmark Stats</span>
    </label>
  </div>

  <details class="rounded-lg border border-surface-200 dark:border-surface-700">
    <summary class="cursor-pointer select-none px-3 py-1.5 text-xs font-semibold text-surface-600 dark:text-surface-300">
      Advanced (Speculative, KV K/V bits, Model Hardware, Template Kwargs)
    </summary>
    <div class="p-3 space-y-3">
      <div class="grid grid-cols-2 md:grid-cols-5 gap-3">
        <div>
          <label class="label" for="inf-kv-k">KV K Bits</label>
          <input id="inf-kv-k" type="number" class="input text-sm" min="2" max="8" placeholder="Auto" bind:value={params.kvKBits} />
        </div>
        <div>
          <label class="label" for="inf-kv-v">KV V Bits</label>
          <input id="inf-kv-v" type="number" class="input text-sm" min="2" max="8" placeholder="Auto" bind:value={params.kvVBits} />
        </div>
        <div>
          <label class="label" for="inf-kv-grp">KV Group Size</label>
          <input id="inf-kv-grp" type="number" class="input text-sm" min="16" placeholder="64" bind:value={params.kvGroupSize} />
        </div>
        <div>
          <label class="label" for="inf-prefill">Prefill Step Size</label>
          <input id="inf-prefill" type="number" class="input text-sm" min="1" placeholder="2048" bind:value={params.prefillStepSize} />
        </div>
        <div>
          <label class="label" for="inf-top-logits">Top Logits</label>
          <input id="inf-top-logits" type="number" class="input text-sm" min="0" placeholder="Off" bind:value={params.topLogits} />
        </div>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
        <div>
          <label class="label" for="inf-draft">Draft Model</label>
          <input id="inf-draft" type="text" class="input text-sm" placeholder="HF id or path (optional)" bind:value={params.draftModel} />
        </div>
        {#if visibility.showMtpControls}
          <div>
            <label class="label" for="inf-mtp-model">MTP Checkpoint</label>
            <input id="inf-mtp-model" type="text" class="input text-sm" placeholder="Bundled mtp.* by default" bind:value={params.mtpModel} />
          </div>
          <div>
            <label class="label" for="inf-mtp-tokens">MTP Draft Tokens</label>
            <input id="inf-mtp-tokens" type="number" class="input text-sm" min="1" max="16" placeholder="3" bind:value={params.mtpDraftTokens} />
          </div>
        {/if}
        {#if visibility.showLoopControls}
          <div>
            <label class="label" for="inf-loop-layers">Loop Layers</label>
            <input id="inf-loop-layers" type="text" class="input text-sm" placeholder="auto, off, or layers" bind:value={params.loopLayers} />
          </div>
        {/if}
      </div>
      {#if visibility.showVisionInput || visibility.showVideoInput}
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          {#if visibility.showVisionInput}
            <div>
              <label class="label" for="inf-images">Image Paths (csv)</label>
              <div class="flex gap-1.5">
                <input id="inf-images" type="text" class="input text-sm flex-1" placeholder="/path/img1.png, /path/img2.png" bind:value={params.imagePaths} />
                <button type="button" class="btn-secondary btn-sm shrink-0" onclick={onAttachImage}>File</button>
              </div>
            </div>
          {/if}
          {#if visibility.showVideoInput}
            <div>
              <label class="label" for="inf-videos">Video Frame Dirs (csv)</label>
              <div class="flex gap-1.5">
                <input id="inf-videos" type="text" class="input text-sm flex-1" placeholder="/path/frames_dir" bind:value={params.videoPaths} />
                <button type="button" class="btn-secondary btn-sm shrink-0" onclick={onAttachVideo}>Folder</button>
              </div>
            </div>
          {/if}
        </div>
      {/if}
      {#if visibility.showMoeControls}
        <div class="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
          <div>
            <label class="label" for="inf-experts">Packed Experts Dir</label>
            <input id="inf-experts" type="text" class="input text-sm" placeholder="Path to packed experts (optional)" bind:value={params.expertsDir} />
          </div>
          <div>
            <label class="label" for="inf-moe-topk">MoE Top-K</label>
            <input id="inf-moe-topk" type="number" class="input text-sm" min="1" max="32" placeholder="Model default" bind:value={params.moeTopK} />
          </div>
          <label class="flex items-center gap-2 text-sm pb-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={params.moeNormRescale} />
            <span class="text-surface-600 dark:text-surface-400">MoE Norm Rescale</span>
          </label>
        </div>
      {/if}
      {#if visibility.showPleControls}
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3 items-end">
          <div>
            <label class="label" for="inf-ple-model">PLE Donor Model</label>
            <input id="inf-ple-model" type="text" class="input text-sm" placeholder="Optional PLE donor model" bind:value={params.pleModel} />
          </div>
          <div>
            <label class="label" for="inf-ple-offload">PLE Disk Offload</label>
            <select id="inf-ple-offload" class="input text-sm" bind:value={params.pleOffload}>
              <option value="">Default</option>
              <option value="auto">Auto</option>
              <option value="on">On</option>
              <option value="off">Off</option>
              <option value="disable">Disable</option>
            </select>
          </div>
        </div>
      {/if}
      <div>
        <label class="label" for="inf-kwargs">Chat Template Kwargs (JSON)</label>
        <input id="inf-kwargs" type="text" class="input text-sm" placeholder='&#123;"enable_thinking": true&#125;' bind:value={params.chatTemplateKwargs} />
      </div>
    </div>
  </details>
</div>
