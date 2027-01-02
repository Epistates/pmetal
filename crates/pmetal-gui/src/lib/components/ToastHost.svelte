<script lang="ts">
  import { toastStore, type ToastKind } from '#lib/toast.svelte.js';

  function toneClass(kind: ToastKind): string {
    switch (kind) {
      case 'success':
        return 'border-emerald-300 dark:border-emerald-800 text-emerald-900 dark:text-emerald-200';
      case 'warning':
        return 'border-amber-300 dark:border-amber-800 text-amber-900 dark:text-amber-200';
      case 'error':
        return 'border-rose-300 dark:border-rose-800 text-rose-900 dark:text-rose-200';
      default:
        return 'border-[var(--paper-border-strong)] text-[var(--ink-primary)]';
    }
  }

  function dotClass(kind: ToastKind): string {
    switch (kind) {
      case 'success':
        return 'bg-emerald-500';
      case 'warning':
        return 'bg-amber-500';
      case 'error':
        return 'bg-rose-500';
      default:
        return 'bg-teal-500';
    }
  }
</script>

{#if toastStore.items.length > 0}
  <div
    class="fixed bottom-4 right-4 z-50 flex flex-col gap-2 w-80 max-w-[calc(100vw-2rem)] pointer-events-none"
    aria-live="polite"
    aria-relevant="additions"
  >
    {#each toastStore.items as item (item.id)}
      <div
        role={item.kind === 'error' ? 'alert' : 'status'}
        class="pointer-events-auto card px-3.5 py-2.5 flex items-start gap-2.5 shadow-lg {toneClass(item.kind)}"
      >
        <span class="mt-1.5 size-2 rounded-full shrink-0 {dotClass(item.kind)}" aria-hidden="true"></span>
        <div class="min-w-0 flex-1">
          <p class="text-sm font-medium leading-snug">{item.title}</p>
          {#if item.detail}
            <p class="text-xs opacity-80 mt-0.5 break-words">{item.detail}</p>
          {/if}
        </div>
        <button
          type="button"
          class="text-xs opacity-60 hover:opacity-100 px-1 py-0.5 rounded shrink-0"
          aria-label="Dismiss notification"
          onclick={() => toastStore.dismiss(item.id)}
        >
          ✕
        </button>
      </div>
    {/each}
  </div>
{/if}
