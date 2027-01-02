<script lang="ts">
  import type { ModelDefaults, ModelProfile } from '#lib/api.js';
  import type { ChatParamsState, ProfileVisibility } from '#lib/chat.js';
  import { capabilityChips, chipToneClass } from '#lib/capabilities-ui.js';

  interface Props {
    params: ChatParamsState;
    resolvedDefaults: ModelDefaults | null;
    profile?: ModelProfile | null;
    visibility: ProfileVisibility;
    onAttachImage: () => void;
    onAttachVideo: () => void;
    onClose?: () => void;
  }

  let {
    params = $bindable(),
    resolvedDefaults,
    profile = null,
    visibility,
    onAttachImage,
    onAttachVideo,
    onClose,
  }: Props = $props();

  const chips = $derived(capabilityChips(profile));

  function autoPh(value: number | null | undefined, fallback = 'Auto'): string {
    return value == null ? fallback : `Auto (${value})`;
  }
</script>

<aside
  class="flex flex-col h-full w-full lg:w-[340px] shrink-0 border-l border-[var(--paper-border)] bg-[var(--paper-card)]"
  aria-label="Generation inspector"
>
  <div class="flex items-center justify-between gap-2 px-4 py-3 border-b border-[var(--paper-border)]">
    <div>
      <h2 class="text-sm font-semibold text-[var(--ink-primary)]">Inspector</h2>
      <p class="text-[11px] text-surface-500">Sampling, runtime &amp; capability controls</p>
    </div>
    {#if onClose}
      <button type="button" class="btn-ghost btn-sm" aria-label="Close inspector" onclick={onClose}>✕</button>
    {/if}
  </div>

  <div class="flex-1 overflow-y-auto scrollbar-thin p-4 space-y-5 text-xs">
    {#if profile && profile.category !== 'unknown'}
      <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)] p-2.5 space-y-1.5">
        <div class="flex items-center justify-between gap-2">
          <span class="font-semibold text-[var(--ink-primary)]">{profile.family}</span>
          <span class="badge-neutral uppercase text-[10px]">{profile.category}</span>
        </div>
        {#if chips.length > 0}
          <div class="flex flex-wrap gap-1">
            {#each chips as chip (chip.label)}
              <span class="{chipToneClass(chip.tone)} text-[10px]">{chip.label}</span>
            {/each}
          </div>
        {/if}
      </div>
    {/if}

    <!-- Sampling -->
    <section class="space-y-2.5">
      <h3 class="section-title mb-1">Sampling</h3>
      <div class="grid grid-cols-2 gap-2.5">
        <div>
          <label class="label" for="inf-temp">Temperature</label>
          <input id="inf-temp" type="number" class="input py-1.5 text-xs font-mono" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.temperature)} bind:value={params.temperature} />
        </div>
        <div>
          <label class="label" for="inf-topk">Top-K</label>
          <input id="inf-topk" type="number" class="input py-1.5 text-xs font-mono" min="0" placeholder={autoPh(resolvedDefaults?.top_k)} bind:value={params.topK} />
        </div>
        <div>
          <label class="label" for="inf-topp">Top-P</label>
          <input id="inf-topp" type="number" class="input py-1.5 text-xs font-mono" step="0.05" min="0" max="1" placeholder={autoPh(resolvedDefaults?.top_p)} bind:value={params.topP} />
        </div>
        <div>
          <label class="label" for="inf-minp">Min-P</label>
          <input id="inf-minp" type="number" class="input py-1.5 text-xs font-mono" step="0.01" min="0" max="1" placeholder={autoPh(resolvedDefaults?.min_p, 'Off')} bind:value={params.minP} />
        </div>
        <div>
          <label class="label" for="inf-rep">Rep. Penalty</label>
          <input id="inf-rep" type="number" class="input py-1.5 text-xs font-mono" step="0.05" min="1" placeholder={autoPh(resolvedDefaults?.repetition_penalty, '1.0')} bind:value={params.repetitionPenalty} />
        </div>
        <div>
          <label class="label" for="inf-freq">Freq. Penalty</label>
          <input id="inf-freq" type="number" class="input py-1.5 text-xs font-mono" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.frequency_penalty, '0.0')} bind:value={params.frequencyPenalty} />
        </div>
        <div>
          <label class="label" for="inf-pres">Pres. Penalty</label>
          <input id="inf-pres" type="number" class="input py-1.5 text-xs font-mono" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.presence_penalty, '0.0')} bind:value={params.presencePenalty} />
        </div>
        <div>
          <label class="label" for="inf-seed">Seed</label>
          <input id="inf-seed" type="number" class="input py-1.5 text-xs font-mono" min="0" placeholder="Random" bind:value={params.seed} />
        </div>
      </div>

      <div>
        <label class="label" for="inf-mode">Sampling Mode</label>
        <select id="inf-mode" class="input py-1.5 text-xs" bind:value={params.samplingMode}>
          <option value="auto">Auto</option>
          <option value="thinking-general">Thinking General</option>
          <option value="thinking-coding">Thinking Coding</option>
          <option value="instruct-general">Instruct General</option>
          <option value="instruct-reasoning">Instruct Reasoning</option>
        </select>
      </div>

      <div>
        <label class="label" for="inf-stops">Stop Tokens (csv)</label>
        <input id="inf-stops" type="text" class="input py-1.5 text-xs font-mono" placeholder="e.g. <|end|>, ###" bind:value={params.stopTokens} />
      </div>

      <div class="flex flex-wrap gap-x-4 gap-y-2 pt-1">
        <label class="flex items-center gap-1.5 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={params.jsonMode} />
          <span>JSON mode</span>
        </label>
        <label class="flex items-center gap-1.5 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={params.detectRepetition} />
          <span>Detect repetition</span>
        </label>
        <label class="flex items-center gap-1.5 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={params.benchmark} />
          <span>Benchmark stats</span>
        </label>
      </div>
    </section>

    <!-- Runtime & Memory -->
    <section class="space-y-2.5 border-t border-[var(--paper-border)] pt-4">
      <h3 class="section-title mb-1">Runtime &amp; Quantization</h3>
      <div class="grid grid-cols-2 gap-2.5">
        <div>
          <label class="label" for="inf-backend">Backend</label>
          <select id="inf-backend" class="input py-1.5 text-xs" bind:value={params.backend}>
            <option value="auto">Auto</option>
            <option value="standard">GPU (MLX/Metal)</option>
            {#if visibility.showDirectMetal}
              <option value="direct-metal">Direct Metal</option>
            {/if}
            {#if visibility.showAneControls}
              <option value="ane">ANE (Neural Engine)</option>
            {/if}
          </select>
        </div>
        <div>
          <label class="label" for="inf-kvq">KV Cache</label>
          <select id="inf-kvq" class="input py-1.5 text-xs" bind:value={params.kvQuant}>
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
        <div>
          <label class="label" for="inf-isq">In-situ Quant (ISQ)</label>
          <select id="inf-isq" class="input py-1.5 text-xs font-mono" bind:value={params.isq}>
            <option value="">Default</option>
            <option value="off">off</option>
            <option value="auto">auto</option>
            <option value="q4">q4</option>
            <option value="q6">q6</option>
            <option value="q8">q8</option>
            <option value="mxfp4">mxfp4</option>
            <option value="nvfp4">nvfp4</option>
            <option value="dynamic-q4">dynamic-q4</option>
            <option value="dynamic-q8">dynamic-q8</option>
          </select>
        </div>
        <div>
          <label class="label" for="inf-prefill">Prefill Step Size</label>
          <input id="inf-prefill" type="number" class="input py-1.5 text-xs font-mono" min="1" placeholder="2048" bind:value={params.prefillStepSize} />
        </div>
        {#if !params.autoLayers}
          <div>
            <label class="label" for="inf-res-layers">Resident Layers</label>
            <input id="inf-res-layers" type="number" class="input py-1.5 text-xs font-mono" min="0" placeholder="Auto" bind:value={params.residentLayers} />
          </div>
        {/if}
        <div>
          <label class="label" for="inf-top-logits">Top Logits</label>
          <input id="inf-top-logits" type="number" class="input py-1.5 text-xs font-mono" min="0" placeholder="Off" bind:value={params.topLogits} />
        </div>
      </div>

      {#if params.isq !== '' && params.isq !== 'off'}
        <div>
          <label class="label" for="inf-isq-im">ISQ IMatrix Path</label>
          <input id="inf-isq-im" type="text" class="input py-1.5 text-xs font-mono" placeholder="/path/to/imatrix.gguf" bind:value={params.isqImatrix} />
        </div>
      {/if}

      {#if params.kvQuant !== '0'}
        <div class="grid grid-cols-3 gap-2">
          <div>
            <label class="label" for="inf-kv-k">K Bits</label>
            <input id="inf-kv-k" type="number" class="input py-1.5 text-xs font-mono" min="2" max="8" placeholder="Auto" bind:value={params.kvKBits} />
          </div>
          <div>
            <label class="label" for="inf-kv-v">V Bits</label>
            <input id="inf-kv-v" type="number" class="input py-1.5 text-xs font-mono" min="2" max="8" placeholder="Auto" bind:value={params.kvVBits} />
          </div>
          <div>
            <label class="label" for="inf-kv-grp">Group</label>
            <input id="inf-kv-grp" type="number" class="input py-1.5 text-xs font-mono" min="16" placeholder="64" bind:value={params.kvGroupSize} />
          </div>
        </div>
      {/if}

      <div class="flex flex-wrap gap-x-4 gap-y-2">
        <label class="flex items-center gap-1.5 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={params.fp8} />
          <span>FP8 weights</span>
        </label>
        <label class="flex items-center gap-1.5 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={params.autoLayers} />
          <span>Auto layers</span>
        </label>
        {#if params.kvQuant !== '0'}
          <label class="flex items-center gap-1.5 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={params.kvQjl} />
            <span>KV QJL</span>
          </label>
        {/if}
      </div>

      {#if visibility.showAneControls && params.backend === 'ane'}
        <div class="grid grid-cols-2 gap-2.5 pt-1">
          <div>
            <label class="label" for="inf-ane-weights">ANE Weights</label>
            <select id="inf-ane-weights" class="input py-1.5 text-xs" bind:value={params.aneWeights}>
              <option value="int8">INT8</option>
              <option value="fp16">FP16</option>
              <option value="lut6">LUT6</option>
              <option value="lut4">LUT4</option>
            </select>
          </div>
          <div>
            <label class="label" for="inf-ane-ctx">ANE Context</label>
            <input id="inf-ane-ctx" type="number" class="input py-1.5 text-xs font-mono" min="128" placeholder="4096" bind:value={params.aneMaxSeqLen} />
          </div>
        </div>
      {/if}
    </section>

    <!-- Reasoning -->
    {#if visibility.showThinkingControls || visibility.showReasoningEffort}
      <section class="space-y-2.5 border-t border-[var(--paper-border)] pt-4">
        <h3 class="section-title mb-1">Reasoning</h3>
        <div class="grid grid-cols-2 gap-2.5">
          {#if visibility.showReasoningEffort}
            <div>
              <label class="label" for="inf-effort">Effort</label>
              <select id="inf-effort" class="input py-1.5 text-xs" bind:value={params.reasoningEffort}>
                <option value="">Default</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
                <option value="xhigh">XHigh</option>
              </select>
            </div>
          {/if}
          {#if visibility.showThinkingControls}
            <div>
              <label class="label" for="inf-think-budget">Token Budget</label>
              <input id="inf-think-budget" type="number" class="input py-1.5 text-xs font-mono" min="0" placeholder="Unlimited" bind:value={params.thinkingBudget} />
            </div>
          {/if}
        </div>
        {#if visibility.showThinkingControls}
          <div class="flex flex-wrap gap-x-4 gap-y-2">
            <label class="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" class="rounded" bind:checked={params.noThinking} />
              <span>Disable thinking</span>
            </label>
            <label class="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" class="rounded" bind:checked={params.hideThinking} />
              <span>Hide thinking</span>
            </label>
            <label class="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" class="rounded" bind:checked={params.noPreserveThinking} />
              <span>Drop prior thinking</span>
            </label>
          </div>
        {/if}
      </section>
    {/if}

    <!-- Speculative Decoding -->
    <section class="space-y-2.5 border-t border-[var(--paper-border)] pt-4">
      <h3 class="section-title mb-1">Speculative Decoding</h3>
      <div>
        <label class="label" for="inf-draft">Draft Model</label>
        <input id="inf-draft" type="text" class="input py-1.5 text-xs font-mono" placeholder="HF ID or path (optional)" bind:value={params.draftModel} />
      </div>
      <div class="flex flex-wrap gap-x-4 gap-y-2">
        <label class="flex items-center gap-1.5 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={params.pld} />
          <span>Prompt Lookup (PLD)</span>
        </label>
        {#if params.draftModel.trim() !== '' || params.pld || (visibility.showMtpControls && params.mtp)}
          <label class="flex items-center gap-1.5 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={params.adaptiveVerify} />
            <span>Adaptive Verify</span>
          </label>
        {/if}
        {#if visibility.showMtpControls}
          <label class="flex items-center gap-1.5 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={params.mtp} />
            <span>MTP head</span>
          </label>
        {/if}
      </div>
      {#if params.pld}
        <div>
          <label class="label" for="inf-pld-tokens">PLD Draft Tokens</label>
          <input id="inf-pld-tokens" type="number" class="input py-1.5 text-xs font-mono" min="1" max="32" placeholder="Auto" bind:value={params.pldDraftTokens} />
        </div>
      {/if}
      {#if visibility.showMtpControls && params.mtp}
        <div class="grid grid-cols-2 gap-2.5">
          <div>
            <label class="label" for="inf-mtp-model">MTP Path</label>
            <input id="inf-mtp-model" type="text" class="input py-1.5 text-xs font-mono" placeholder="Bundled" bind:value={params.mtpModel} />
          </div>
          <div>
            <label class="label" for="inf-mtp-tokens">Draft Tokens</label>
            <input id="inf-mtp-tokens" type="number" class="input py-1.5 text-xs font-mono" min="1" max="16" placeholder="3" bind:value={params.mtpDraftTokens} />
          </div>
        </div>
      {/if}
    </section>

    <!-- Model-gated: MoE, PLE, Looped -->
    {#if visibility.showMoeControls || visibility.showPleControls || visibility.showLoopControls}
      <section class="space-y-2.5 border-t border-[var(--paper-border)] pt-4">
        <h3 class="section-title mb-1">Architecture</h3>
        {#if visibility.showMoeControls}
          <div class="space-y-2">
            <div>
              <label class="label" for="inf-experts">Packed Experts Dir</label>
              <input id="inf-experts" type="text" class="input py-1.5 text-xs font-mono" placeholder="Optional path" bind:value={params.expertsDir} />
            </div>
            <div class="grid grid-cols-2 gap-2.5">
              <div>
                <label class="label" for="inf-moe-topk">MoE Top-K</label>
                <input id="inf-moe-topk" type="number" class="input py-1.5 text-xs font-mono" min="1" max="32" placeholder="Default" bind:value={params.moeTopK} />
              </div>
              <div>
                <label class="label" for="inf-expert-mb">Cache (MB)</label>
                <input id="inf-expert-mb" type="number" class="input py-1.5 text-xs font-mono" min="64" placeholder="Auto" bind:value={params.expertCacheMb} />
              </div>
              <div>
                <label class="label" for="inf-expert-pol">Eviction Policy</label>
                <select id="inf-expert-pol" class="input py-1.5 text-xs" bind:value={params.expertCachePolicy}>
                  <option value="">Default</option>
                  <option value="slru">SLRU</option>
                  <option value="lfu">LFU</option>
                  <option value="lru">LRU</option>
                  <option value="expected-reuse">Expected reuse</option>
                </select>
              </div>
              <div>
                <label class="label" for="inf-expert-pref">Prefetch</label>
                <select id="inf-expert-pref" class="input py-1.5 text-xs" bind:value={params.expertPrefetch}>
                  <option value="">Default</option>
                  <option value="auto">Auto</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
              </div>
            </div>
            <div class="flex flex-wrap gap-x-4 gap-y-2">
              <label class="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" class="rounded" bind:checked={params.moeNormRescale} />
                <span>Norm rescale</span>
              </label>
              <label class="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" class="rounded" bind:checked={params.pinExpertCache} />
                <span>Pin cache</span>
              </label>
            </div>
          </div>
        {/if}
        {#if visibility.showPleControls}
          <div class="grid grid-cols-2 gap-2.5 pt-1">
            <div class="col-span-2">
              <label class="label" for="inf-ple-model">PLE Donor Model</label>
              <input id="inf-ple-model" type="text" class="input py-1.5 text-xs font-mono" placeholder="Optional donor" bind:value={params.pleModel} />
            </div>
            <div>
              <label class="label" for="inf-ple-offload">PLE Offload</label>
              <select id="inf-ple-offload" class="input py-1.5 text-xs" bind:value={params.pleOffload}>
                <option value="">Default</option>
                <option value="auto">Auto</option>
                <option value="on">On</option>
                <option value="off">Off</option>
                <option value="disable">Disable</option>
              </select>
            </div>
            {#if params.pleOffload !== 'off' && params.pleOffload !== 'disable'}
              <div>
                <label class="label" for="inf-ple-mb">PLE Cache (MB)</label>
                <input id="inf-ple-mb" type="number" class="input py-1.5 text-xs font-mono" min="0" placeholder="Auto" bind:value={params.pleCacheMb} />
              </div>
            {/if}
          </div>
        {/if}
        {#if visibility.showLoopControls}
          <div>
            <label class="label" for="inf-loop-layers">Loop Layers</label>
            <input id="inf-loop-layers" type="text" class="input py-1.5 text-xs font-mono" placeholder="auto, off, or layers" bind:value={params.loopLayers} />
          </div>
        {/if}
      </section>
    {/if}

    <!-- Media & Template -->
    <section class="space-y-2.5 border-t border-[var(--paper-border)] pt-4">
      <h3 class="section-title mb-1">Multimodal &amp; Template</h3>
      {#if visibility.showVisionInput}
        <div>
          <label class="label" for="inf-images">Image Paths (csv)</label>
          <div class="flex gap-1.5">
            <input id="inf-images" type="text" class="input py-1.5 text-xs flex-1 font-mono" placeholder="/path/img.png" bind:value={params.imagePaths} />
            <button type="button" class="btn-secondary btn-sm shrink-0" onclick={onAttachImage}>File</button>
          </div>
        </div>
      {/if}
      {#if visibility.showVideoInput}
        <div>
          <label class="label" for="inf-videos">Video Frame Dirs (csv)</label>
          <div class="flex gap-1.5">
            <input id="inf-videos" type="text" class="input py-1.5 text-xs flex-1 font-mono" placeholder="/path/frames" bind:value={params.videoPaths} />
            <button type="button" class="btn-secondary btn-sm shrink-0" onclick={onAttachVideo}>Folder</button>
          </div>
        </div>
      {/if}
      <div>
        <label class="label" for="inf-kwargs">Chat Template Kwargs (JSON)</label>
        <input id="inf-kwargs" type="text" class="input py-1.5 text-xs font-mono" placeholder='&#123;"enable_thinking": true&#125;' bind:value={params.chatTemplateKwargs} />
      </div>
    </section>
  </div>
</aside>
