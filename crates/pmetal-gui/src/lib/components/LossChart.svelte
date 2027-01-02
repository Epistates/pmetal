<script lang="ts">
  import type { StepPoint } from '#lib/api.js';
  import { formatMetric } from '#lib/utils.js';
  import { chartPath, downsample } from '#lib/chart.js';

  interface Props {
    points: StepPoint[];
    height?: number;
  }

  let { points, height = 168 }: Props = $props();

  const width = 640;
  const pad = 10;

  let showLoss = $state(true);
  let showLr = $state(false);
  let showTps = $state(false);
  let hoverIdx = $state<number | null>(null);

  const shown = $derived(downsample(points, 360));
  const losses = $derived(points.map((p) => p.loss).filter((l) => Number.isFinite(l)));
  const lrs = $derived(points.map((p) => p.learning_rate).filter((v) => Number.isFinite(v) && v > 0));
  const tpsList = $derived(points.map((p) => p.tokens_per_second).filter((v) => Number.isFinite(v) && v > 0));

  const lossPath = $derived(chartPath(shown.map((p) => p.loss), width, height, pad));
  const lrPath = $derived(lrs.length >= 2 ? chartPath(shown.map((p) => p.learning_rate), width, height, pad) : '');
  const tpsPath = $derived(tpsList.length >= 2 ? chartPath(shown.map((p) => p.tokens_per_second), width, height, pad) : '');

  const low = $derived(losses.length ? Math.min(...losses) : null);
  const high = $derived(losses.length ? Math.max(...losses) : null);
  const last = $derived(points.length ? points[points.length - 1] : null);

  const hovered = $derived(hoverIdx !== null ? shown[hoverIdx] ?? null : null);
  const hoverX = $derived(
    hoverIdx !== null && shown.length > 1
      ? pad + (hoverIdx / (shown.length - 1)) * (width - 2 * pad)
      : null,
  );

  function onPointerMove(e: PointerEvent) {
    const svg = e.currentTarget as SVGSVGElement;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || shown.length < 2) return;
    const rel = (e.clientX - rect.left) / rect.width;
    const clamped = Math.max(0, Math.min(1, rel));
    hoverIdx = Math.round(clamped * (shown.length - 1));
  }

  function onPointerLeave() {
    hoverIdx = null;
  }

  const tooltipLeftPct = $derived(
    hoverX !== null ? Math.min(82, Math.max(2, (hoverX / width) * 100)) : 0,
  );
</script>

{#if points.length >= 2}
  <figure class="m-0 space-y-2">
    <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
      <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Chart series">
        <button
          type="button"
          aria-pressed={showLoss}
          class="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 border transition-colors {showLoss
            ? 'border-teal-600/40 bg-[var(--teal-soft)] text-[var(--teal-soft-ink)] font-medium'
            : 'border-[var(--paper-border)] text-surface-500 hover:text-[var(--ink-primary)]'}"
          onclick={() => (showLoss = !showLoss)}
        >
          <span class="size-2 rounded-full bg-teal-600 dark:bg-teal-400" aria-hidden="true"></span>
          Loss
        </button>
        {#if lrPath}
          <button
            type="button"
            aria-pressed={showLr}
            class="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 border transition-colors {showLr
              ? 'border-amber-500/50 bg-amber-100/70 text-amber-900 dark:bg-amber-950/50 dark:text-amber-300 font-medium'
              : 'border-[var(--paper-border)] text-surface-500 hover:text-[var(--ink-primary)]'}"
            onclick={() => (showLr = !showLr)}
          >
            <span class="size-2 rounded-full bg-amber-500" aria-hidden="true"></span>
            LR
          </button>
        {/if}
        {#if tpsPath}
          <button
            type="button"
            aria-pressed={showTps}
            class="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 border transition-colors {showTps
              ? 'border-emerald-500/50 bg-emerald-100/70 text-emerald-900 dark:bg-emerald-950/50 dark:text-emerald-300 font-medium'
              : 'border-[var(--paper-border)] text-surface-500 hover:text-[var(--ink-primary)]'}"
            onclick={() => (showTps = !showTps)}
          >
            <span class="size-2 rounded-full bg-emerald-500" aria-hidden="true"></span>
            tok/s
          </button>
        {/if}
      </div>
      <span class="font-mono text-[11px] text-surface-500 tabular-nums">
        min {formatMetric(low, 3)} · max {formatMetric(high, 3)}
      </span>
    </div>

    <div class="relative rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-2">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        class="w-full block select-none"
        role="img"
        aria-label={`Loss over ${points.length} steps, from ${formatMetric(points[0].loss)} to ${formatMetric(last?.loss)}; lowest ${formatMetric(low)}`}
        preserveAspectRatio="none"
        style={`height: ${height}px`}
        onpointermove={onPointerMove}
        onpointerleave={onPointerLeave}
      >
        {#each [0.25, 0.5, 0.75] as frac}
          <line
            x1={pad}
            x2={width - pad}
            y1={pad + frac * (height - 2 * pad)}
            y2={pad + frac * (height - 2 * pad)}
            stroke="currentColor"
            class="text-[var(--paper-border)]"
            stroke-dasharray="4 4"
            stroke-width="1"
            vector-effect="non-scaling-stroke"
          />
        {/each}

        {#if showTps && tpsPath}
          <path d={tpsPath} fill="none" stroke="#10b981" stroke-width="1.6" stroke-opacity="0.85" vector-effect="non-scaling-stroke" />
        {/if}
        {#if showLr && lrPath}
          <path d={lrPath} fill="none" stroke="#d97706" stroke-width="1.6" stroke-dasharray="5 3" vector-effect="non-scaling-stroke" />
        {/if}
        {#if showLoss && lossPath}
          <path d={lossPath} fill="none" stroke="var(--teal-solid)" stroke-width="2.2" vector-effect="non-scaling-stroke" />
        {/if}

        {#if hoverX !== null}
          <line
            x1={hoverX}
            x2={hoverX}
            y1={0}
            y2={height}
            stroke="var(--ink-muted)"
            stroke-width="1"
            stroke-dasharray="3 3"
            vector-effect="non-scaling-stroke"
          />
        {/if}
      </svg>

      {#if hovered}
        <div
          class="pointer-events-none absolute top-2 z-10 rounded-lg border border-[var(--paper-border-strong)] bg-[var(--paper-card)] px-2.5 py-1.5 shadow-md text-[11px] font-mono tabular-nums space-y-0.5"
          style={`left: ${tooltipLeftPct}%`}
        >
          <div class="font-semibold text-[var(--ink-primary)]">step {hovered.step}</div>
          {#if showLoss}<div class="text-[var(--teal-soft-ink)]">loss {formatMetric(hovered.loss, 4)}</div>{/if}
          {#if showLr}<div class="text-amber-700 dark:text-amber-300">lr {hovered.learning_rate > 0 && hovered.learning_rate < 1e-3 ? hovered.learning_rate.toExponential(2) : formatMetric(hovered.learning_rate, 4)}</div>{/if}
          {#if showTps}<div class="text-emerald-700 dark:text-emerald-300">{formatMetric(hovered.tokens_per_second, 0)} tok/s</div>{/if}
        </div>
      {/if}
    </div>

    <figcaption class="flex justify-between font-mono text-[11px] text-surface-500 tabular-nums">
      <span>step {points[0].step}</span>
      <span>{points.length} steps recorded</span>
      <span>step {last?.step}</span>
    </figcaption>
  </figure>
{:else}
  <p class="text-sm text-surface-500">The training chart appears after the second step.</p>
{/if}
