<script lang="ts">
  import '../app.css';
  import { onMount, onDestroy, tick } from 'svelte';
  import { afterNavigate } from '$app/navigation';
  import { page } from '$app/state';
  import { initializeStores, cleanupStores, configStore, deviceStore, formsStore } from '#lib/stores.svelte.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { onAppQuitting } from '#lib/api.js';
  import { SECTIONS } from '#lib/nav.js';
  import QuickLauncher from '#lib/components/QuickLauncher.svelte';

  let { children } = $props();

  let initError = $state<string | null>(null);
  let quitting = $state(false);
  let launcherOpen = $state(false);
  let stopListening: (() => void) | null = null;

  let theme = $derived(configStore.theme);
  const version = $derived(deviceStore.info?.version ?? '');
  const running = $derived(jobsStore.active.length);

  function applyTheme(t: string) {
    const dark =
      t === 'dark' || (t !== 'light' && window.matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.classList.toggle('dark', dark);
  }

  $effect(() => {
    if (typeof window !== 'undefined') applyTheme(theme);
  });

  onMount(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => {
      if (configStore.theme === 'system') applyTheme('system');
    };
    mq.addEventListener('change', onChange);

    void connect();

    return () => mq.removeEventListener('change', onChange);
  });

  onDestroy(() => {
    cleanupStores();
    stopListening?.();
  });

  let connecting = $state(false);
  async function connect() {
    if (connecting) return;
    connecting = true;
    cleanupStores();
    const results = await Promise.allSettled([
      initializeStores(),
      stopListening ? Promise.resolve() : onAppQuitting(() => (quitting = true)).then(fn => { stopListening = fn; }),
    ]);
    const failure = results.find(r => r.status === 'rejected');
    initError = failure ? String(failure.reason) : null;
    connecting = false;
  }

  const current = $derived(SECTIONS.find(s => s.items.some(i => i.path === page.url.pathname)));
  const title = $derived(current?.items.find(i => i.path === page.url.pathname)?.label
    ?? formsStore.get(page.params.kind ?? '')?.label ?? 'PMetal');
  let expanded = $state<Record<string, boolean>>({});
  let content: HTMLElement;
  afterNavigate(() => {
    if (current) expanded[current.title] = true;
    content?.scrollTo(0, 0);
    void tick().then(() => {
      document.querySelector('.rail a[aria-current="page"]')?.scrollIntoView({ block: 'nearest' });
    });
  });

  async function toggleTheme() {
    const dark = document.documentElement.classList.contains('dark');
    try {
      await configStore.save({ theme: dark ? 'light' : 'dark' });
    } catch {
      // The store keeps the error; the theme stays as it was.
    }
  }
</script>

<svelte:head><title>{title} · PMetal</title></svelte:head>
<a href="#main-content" class="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:bg-white focus:text-black">Skip to content</a>
<div class="flex h-screen overflow-hidden">
  <aside class="rail">
    <a href="/" class="brand">
      <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
        <path d="M2 10 16 3l14 7-14 7z" fill="#94ceff"/>
        <path d="m2 16 4-2 10 5 10-5 4 2-14 7z" fill="#569bff"/>
        <path d="m2 22 4-2 10 5 10-5 4 2-14 7z" fill="#3570ed"/>
      </svg>
      PMetal
    </a>
    <button class="launcher" aria-label="Open Quick Launcher" onclick={() => launcherOpen = true}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>
      Search <kbd>⌘K</kbd>
    </button>
    <nav aria-label="Main navigation" class="flex-1 overflow-y-auto">
      {#each SECTIONS as section, index (section.title)}
        {const fixed = $derived(index === 0 || section.title === 'App')}
        {const visible = $derived(fixed || expanded[section.title] === true)}
        <section>
          {#if !fixed}
            <button class="group-toggle" aria-expanded={visible} onclick={() => expanded[section.title] = !visible}>
              {section.title}
              <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="m6 4 4 4-4 4"/></svg>
            </button>
          {/if}
          {#if visible}
            {#each section.items as item (item.path)}
              <a href={item.path} title={item.sublabel} aria-current={page.url.pathname === item.path ? 'page' : undefined}>
                <svg width="17" height="17" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d={item.icon} />
                </svg>
                {item.label}
                {#if item.path === '/jobs' && running}<span class="ml-auto">{running}</span>{/if}
              </a>
            {/each}
          {/if}
        </section>
      {/each}
    </nav>
    <footer>{deviceStore.info?.gpu_name ?? 'Apple Silicon'}{version ? ' · v' + version : ''}</footer>
  </aside>

  <main class="flex-1 min-w-0 flex flex-col overflow-hidden">
    <header class="toolbar">
      <span class="text-surface-500">{current?.title ?? 'Workspace'}</span>
      <span aria-hidden="true" class="text-surface-400">/</span>
      <strong>{title}</strong>
      <a href="/jobs" class="ml-auto flex items-center gap-2">
        <span class="size-2 rounded-full {running ? 'bg-emerald-500' : 'bg-surface-400'}"></span>
        {jobsStore.error ? 'Jobs unavailable' : !jobsStore.loaded ? 'Checking jobs…' : running ? running + ' running' : 'Idle'}
      </a>
      <button class="btn-ghost btn-sm" aria-label="Toggle dark mode" onclick={toggleTheme}>
        <svg width="17" height="17" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-width="2" d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z" />
        </svg>
      </button>
    </header>
    <QuickLauncher bind:open={launcherOpen} />
    {#if initError}
      <div class="flex items-center justify-between bg-amber-100 text-amber-950 px-5 py-2 text-sm" role="alert">
        <span class="truncate" title={initError}>Some live updates are unavailable. {initError}</span>
        <button class="btn-secondary btn-sm" disabled={connecting} onclick={connect}>Reconnect</button>
      </div>
    {/if}
    <div bind:this={content} class="flex-1 min-h-0 overflow-y-auto scrollbar-thin {page.url.pathname === '/inference' ? '' : 'p-6'}" id="main-content" tabindex="-1">
      <svelte:boundary>
        {@render children()}
        {#snippet failed(error, reset)}
          <div role="alert" class="card card-body m-6">
            <h1>Couldn’t display {title}</h1>
            <p class="my-3 text-sm break-words">{String(error)}</p>
            <button class="btn-primary" onclick={reset}>Try again</button>
          </div>
        {/snippet}
      </svelte:boundary>
    </div>
  </main>

  {#if quitting}
    <div class="fixed inset-0 z-50 flex items-center justify-center bg-black/60" role="alertdialog" aria-live="assertive" aria-label="Quitting">
      <div class="rounded-xl bg-white p-8 text-center shadow-2xl dark:bg-surface-800">
        <div class="w-10 h-10 border-4 border-accent-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
        <p class="font-medium text-surface-900 dark:text-surface-100">Stopping jobs and quitting…</p>
        <p class="text-sm text-surface-500 mt-1">Training runs save their adapters first.</p>
      </div>
    </div>
  {/if}
</div>
