<script lang="ts">
  import '@fontsource-variable/fraunces';
  import '../app.css';
  import { onMount, onDestroy, tick } from 'svelte';
  import { afterNavigate } from '$app/navigation';
  import { page } from '$app/state';
  import {
    initializeStores,
    cleanupStores,
    configStore,
    datasetsStore,
    deviceStore,
    formsStore,
    modelsStore,
  } from '#lib/stores.svelte.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { onAppQuitting } from '#lib/api.js';
  import { SECTIONS } from '#lib/nav.js';
  import { formatBytes } from '#lib/utils.js';
  import QuickLauncher from '#lib/components/QuickLauncher.svelte';
  import ToastHost from '#lib/components/ToastHost.svelte';

  let { children } = $props();

  let initError = $state<string | null>(null);
  let quitting = $state(false);
  let launcherOpen = $state(false);
  let stopListening: (() => void) | null = null;
  let sidebarCollapsed = $state(false);
  let expanded = $state<Record<string, boolean>>({});
  let content = $state<HTMLElement | null>(null);
  let connecting = $state(false);

  const theme = $derived(configStore.theme);
  const version = $derived(deviceStore.info?.version ?? '');
  const running = $derived(jobsStore.active.length);
  const servingCount = $derived(
    jobsStore.active.filter((j) => j.kind === 'serve').length,
  );
  const memoryPct = $derived.by(() => {
    const info = deviceStore.info;
    if (!info || info.total_memory <= 0) return null;
    const used = Math.max(0, info.total_memory - info.available_memory);
    return {
      pct: Math.min(100, Math.round((used / info.total_memory) * 100)),
      used: formatBytes(used),
      total: info.total_memory_formatted,
    };
  });

  function applyTheme(t: string) {
    const dark =
      t === 'dark' || (t !== 'light' && window.matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.classList.toggle('dark', dark);
  }

  $effect(() => {
    if (typeof window !== 'undefined') applyTheme(theme);
  });

  function persistSections(next: Record<string, boolean>) {
    try {
      localStorage.setItem('pmetal.sidebar.sections', JSON.stringify(next));
    } catch {
      // Ignore storage restrictions.
    }
  }

  function toggleSection(sectionTitle: string) {
    const next = { ...expanded, [sectionTitle]: !(expanded[sectionTitle] === true) };
    expanded = next;
    persistSections(next);
  }

  function toggleSidebar() {
    sidebarCollapsed = !sidebarCollapsed;
    try {
      localStorage.setItem('pmetal.sidebar.collapsed', sidebarCollapsed ? '1' : '0');
    } catch {
      // Ignore storage restrictions.
    }
  }

  function badgeFor(path: string): { text: string; active?: boolean } | null {
    if (path === '/jobs' && running > 0) return { text: String(running), active: true };
    if (path === '/serve' && servingCount > 0) return { text: String(servingCount), active: true };
    if (path === '/models' && modelsStore.loaded && modelsStore.models.length > 0) {
      return { text: String(modelsStore.models.length) };
    }
    if (path === '/datasets' && datasetsStore.loaded && datasetsStore.cached.length > 0) {
      return { text: String(datasetsStore.cached.length) };
    }
    return null;
  }

  onMount(() => {
    try {
      sidebarCollapsed = localStorage.getItem('pmetal.sidebar.collapsed') === '1';
      const savedSections = JSON.parse(localStorage.getItem('pmetal.sidebar.sections') ?? '{}');
      if (savedSections && typeof savedSections === 'object') expanded = savedSections;
    } catch {
      // Ignore invalid persisted UI state.
    }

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

  async function connect() {
    if (connecting) return;
    connecting = true;
    cleanupStores();
    const results = await Promise.allSettled([
      initializeStores(),
      stopListening
        ? Promise.resolve()
        : onAppQuitting(() => (quitting = true)).then((fn) => {
            stopListening = fn;
          }),
    ]);
    const failure = results.find((r) => r.status === 'rejected');
    initError = failure ? String(failure.reason) : null;
    connecting = false;
  }

  const current = $derived(SECTIONS.find((s) => s.items.some((i) => i.path === page.url.pathname)));
  const title = $derived(
    current?.items.find((i) => i.path === page.url.pathname)?.label ??
      formsStore.get(page.params.kind ?? '')?.label ??
      'PMetal',
  );

  afterNavigate(() => {
    if (current && expanded[current.title] !== true) {
      const next = { ...expanded, [current.title]: true };
      expanded = next;
      persistSections(next);
    }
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
      // Store retains the error; theme stays as-is.
    }
  }
</script>

<svelte:head><title>{title} · PMetal</title></svelte:head>
<a href="#main-content" class="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:bg-white focus:text-black focus:px-3 focus:py-2">
  Skip to content
</a>

<div class="flex h-screen overflow-hidden">
  <aside class={['rail', sidebarCollapsed && 'collapsed']}>
    <!-- Clears macOS overlay traffic lights (x:18, y:22) in both expanded and collapsed modes -->
    <div class="rail-drag-strip" data-tauri-drag-region></div>
    <div class="brand-row" data-tauri-drag-region>
      <a href="/" class="brand" aria-label="PMetal Home">
        <svg width="26" height="26" viewBox="0 0 32 32" fill="none" aria-hidden="true" class="shrink-0">
          <path d="M2 10 16 3l14 7-14 7z" fill="#2dd4bf"/>
          <path d="m2 16 4-2 10 5 10-5 4 2-14 7z" fill="#0d9488"/>
          <path d="m2 22 4-2 10 5 10-5 4 2-14 7z" fill="#115e59"/>
        </svg>
        {#if !sidebarCollapsed}
          <span>PMetal</span>
        {/if}
      </a>
      <button
        type="button"
        class="rail-collapse-btn"
        onclick={toggleSidebar}
        aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
      >
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
          {#if sidebarCollapsed}
            <path stroke-linecap="round" stroke-linejoin="round" d="M9 5l7 7-7 7" />
          {:else}
            <path stroke-linecap="round" stroke-linejoin="round" d="M15 19l-7-7 7-7" />
          {/if}
        </svg>
      </button>
    </div>

    <button
      type="button"
      class="launcher"
      aria-label="Open Quick Launcher"
      title="Search & commands (⌘K)"
      onclick={() => (launcherOpen = true)}
    >
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true" class="shrink-0">
        <circle cx="10" cy="10" r="7" /><path d="m15 15 6 6" />
      </svg>
      {#if !sidebarCollapsed}
        <span>Search</span>
        <kbd>⌘K</kbd>
      {/if}
    </button>

    <nav aria-label="Main navigation" class="flex-1 overflow-y-auto scrollbar-thin">
      {#each SECTIONS as section, index (section.title)}
        {const fixed = $derived(index === 0 || section.title === 'App')}
        {const visible = $derived(fixed || expanded[section.title] === true)}
        <section>
          {#if !fixed && !sidebarCollapsed}
            <button
              type="button"
              class="group-toggle"
              aria-expanded={visible}
              onclick={() => toggleSection(section.title)}
            >
              <span>{section.title}</span>
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
                <path stroke-linecap="round" stroke-linejoin="round" d="m6 4 4 4-4 4" />
              </svg>
            </button>
          {/if}
          {#if visible}
            {#each section.items as item (item.path)}
              {const badge = $derived(badgeFor(item.path))}
              <a
                href={item.path}
                title={item.sublabel ? `${item.label} — ${item.sublabel}` : item.label}
                aria-current={page.url.pathname === item.path ? 'page' : undefined}
              >
                <svg width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d={item.icon} />
                </svg>
                {#if !sidebarCollapsed}
                  <span class="truncate">{item.label}</span>
                  {#if badge}
                    <span class={['nav-badge', badge.active && 'nav-badge-active']}>{badge.text}</span>
                  {/if}
                {/if}
              </a>
            {/each}
          {/if}
        </section>
      {/each}
    </nav>

    <footer title={deviceStore.info?.gpu_name ?? 'Apple Silicon'}>
      {#if sidebarCollapsed}
        <span class="block text-center font-mono text-[10px]">{version ? `v${version}` : 'PM'}</span>
      {:else}
        {deviceStore.info?.gpu_name ?? 'Apple Silicon'}{version ? ` · v${version}` : ''}
      {/if}
    </footer>
  </aside>

  <main class="flex-1 min-w-0 flex flex-col overflow-hidden">
    <header class="toolbar" data-tauri-drag-region>
      <div class="flex items-center gap-2 min-w-0" data-tauri-drag-region>
        <span class="text-surface-500 text-xs uppercase tracking-wider font-medium shrink-0">
          {current?.title ?? 'Workspace'}
        </span>
        <span aria-hidden="true" class="opacity-40">/</span>
        <strong class="truncate font-semibold">{title}</strong>
      </div>

      <div class="ml-auto flex items-center gap-2">
        <button
          type="button"
          class="toolbar-pill hidden sm:inline-flex"
          aria-label="Open Command Palette"
          onclick={() => (launcherOpen = true)}
        >
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
            <circle cx="10" cy="10" r="7" /><path d="m15 15 6 6" />
          </svg>
          <span>Command</span>
          <kbd class="font-mono text-[10.5px] opacity-70">⌘K</kbd>
        </button>

        {#if memoryPct}
          <a href="/settings" class="toolbar-pill hidden md:inline-flex" title={`Unified memory: ${memoryPct.used} of ${memoryPct.total}`}>
            <span
              class="size-1.5 rounded-full {memoryPct.pct > 85 ? 'bg-rose-500' : memoryPct.pct > 70 ? 'bg-amber-500' : 'bg-emerald-500'}"
              aria-hidden="true"
            ></span>
            <span class="font-mono">{memoryPct.pct}% mem</span>
          </a>
        {/if}

        <a href="/jobs" class="toolbar-pill">
          <span class="size-1.5 rounded-full {running ? 'bg-emerald-500 animate-pulse' : 'bg-surface-400'}" aria-hidden="true"></span>
          <span>{jobsStore.error ? 'Jobs unavailable' : !jobsStore.loaded ? 'Checking…' : running ? `${running} running` : 'Idle'}</span>
        </a>

        <button
          type="button"
          class="btn-ghost btn-sm"
          aria-label="Toggle dark mode"
          title="Toggle Warm Paper / Deep Obsidian"
          onclick={toggleTheme}
        >
          <svg width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
            <path stroke-width="1.8" d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z" />
          </svg>
        </button>
      </div>
    </header>

    <QuickLauncher bind:open={launcherOpen} onToggleTheme={toggleTheme} />

    {#if initError}
      <div class="flex items-center justify-between bg-amber-100 text-amber-950 dark:bg-amber-950/60 dark:text-amber-100 border-b border-amber-300 dark:border-amber-800 px-5 py-2 text-xs" role="alert">
        <span class="truncate" title={initError}>Some live updates are unavailable. {initError}</span>
        <button type="button" class="btn-secondary btn-sm" disabled={connecting} onclick={connect}>Reconnect</button>
      </div>
    {/if}

    <div
      bind:this={content}
      class="flex-1 min-h-0 overflow-y-auto scrollbar-thin {page.url.pathname === '/inference' ? '' : 'p-6'}"
      id="main-content"
      tabindex="-1"
    >
      <svelte:boundary>
        {@render children()}
        {#snippet failed(error, reset)}
          <div role="alert" class="card card-body m-6 space-y-3">
            <h1 class="text-xl">Couldn’t display {title}</h1>
            <p class="text-sm break-words text-surface-500">{String(error)}</p>
            <button type="button" class="btn-primary btn-sm" onclick={reset}>Try again</button>
          </div>
        {/snippet}
      </svelte:boundary>
    </div>
  </main>

  <ToastHost />

  {#if quitting}
    <div class="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm" role="alertdialog" aria-live="assertive" aria-label="Quitting">
      <div class="card p-8 text-center shadow-2xl">
        <div class="w-9 h-9 border-3 border-teal-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
        <p class="font-medium">Stopping jobs and quitting…</p>
        <p class="text-sm text-surface-500 mt-1">Training runs save their adapters first.</p>
      </div>
    </div>
  {/if}
</div>
