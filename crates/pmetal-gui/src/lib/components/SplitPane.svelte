<script lang="ts">
  import type { Snippet } from 'svelte';
  import { onMount } from 'svelte';

  interface Props {
    initialPercent?: number;
    minPercent?: number;
    maxPercent?: number;
    persistKey?: string;
    label?: string;
    primary: Snippet;
    secondary: Snippet;
  }

  let {
    initialPercent = 50,
    minPercent = 28,
    maxPercent = 72,
    persistKey,
    label = 'Resize panes',
    primary,
    secondary,
  }: Props = $props();

  const clamp = (v: number) => Math.min(maxPercent, Math.max(minPercent, v));

  let percent = $state<number | null>(null);
  let dragging = $state(false);
  let containerEl = $state<HTMLDivElement | null>(null);
  const effectivePercent = $derived(clamp(percent ?? initialPercent));

  onMount(() => {
    if (!persistKey) return;
    try {
      const saved = Number(localStorage.getItem(persistKey));
      if (Number.isFinite(saved) && saved >= minPercent && saved <= maxPercent) {
        percent = saved;
      }
    } catch {
      // Ignore storage errors.
    }
  });

  function persist(next: number) {
    if (!persistKey) return;
    try {
      localStorage.setItem(persistKey, String(Math.round(next * 10) / 10));
    } catch {
      // Ignore storage errors.
    }
  }

  function updateFromClientX(clientX: number) {
    if (!containerEl) return;
    const rect = containerEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const raw = ((clientX - rect.left) / rect.width) * 100;
    percent = clamp(raw);
  }

  function onPointerDown(e: PointerEvent) {
    dragging = true;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  }

  function onPointerMove(e: PointerEvent) {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  }

  function onPointerUp(e: PointerEvent) {
    if (!dragging) return;
    dragging = false;
    (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    persist(effectivePercent);
  }

  function onKeyDown(e: KeyboardEvent) {
    const step = e.shiftKey ? 8 : 3;
    let next: number | null = null;
    if (e.key === 'ArrowLeft') next = clamp(effectivePercent - step);
    else if (e.key === 'ArrowRight') next = clamp(effectivePercent + step);
    else if (e.key === 'Home') next = minPercent;
    else if (e.key === 'End') next = maxPercent;
    if (next !== null) {
      e.preventDefault();
      percent = next;
      persist(next);
    }
  }
</script>

<div
  bind:this={containerEl}
  class={['split-pane', dragging && 'dragging']}
  style={`--split-pct: ${effectivePercent}%`}
>
  <div class="split-pane-primary min-w-0">
    {@render primary()}
  </div>

  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
  <div
    class="split-handle"
    role="separator"
    aria-orientation="vertical"
    aria-label={label}
    aria-valuemin={minPercent}
    aria-valuemax={maxPercent}
    aria-valuenow={Math.round(effectivePercent)}
    tabindex="0"
    onpointerdown={onPointerDown}
    onpointermove={onPointerMove}
    onpointerup={onPointerUp}
    onpointercancel={onPointerUp}
    onkeydown={onKeyDown}
  >
    <span class="split-handle-grip" aria-hidden="true"></span>
  </div>

  <div class="split-pane-secondary min-w-0">
    {@render secondary()}
  </div>
</div>

<style>
  .split-pane {
    display: flex;
    flex-direction: column;
    gap: 1.25rem;
    min-width: 0;
  }
  .split-handle {
    display: none;
  }
  @media (min-width: 1024px) {
    .split-pane {
      display: grid;
      grid-template-columns: minmax(0, var(--split-pct)) 14px minmax(0, 1fr);
      gap: 0;
      align-items: start;
    }
    .split-handle {
      display: flex;
      align-items: center;
      justify-content: center;
      align-self: stretch;
      min-height: 160px;
      cursor: col-resize;
      user-select: none;
      touch-action: none;
    }
    .split-handle-grip {
      width: 3px;
      height: 36px;
      border-radius: 9999px;
      background: var(--paper-border-strong);
      transition: background 140ms ease, height 140ms ease;
    }
    .split-handle:hover .split-handle-grip,
    .split-handle:focus-visible .split-handle-grip,
    .split-pane.dragging .split-handle-grip {
      background: var(--teal-solid);
      height: 52px;
    }
  }
  .split-pane.dragging {
    user-select: none;
    cursor: col-resize;
  }
</style>
