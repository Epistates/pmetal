/**
 * Svelte 5 stores (runes) for what is not a job: models, datasets, downloads,
 * settings and the machine. Jobs are in `jobs.svelte.ts`.
 */

import * as api from './api';
import type {
  AppConfig,
  CachedDatasetInfo,
  CachedModel,
  DatasetSearchResult,
  DownloadView,
  FormInfo,
  SystemInfo,
} from './api';
import { jobsStore } from './jobs.svelte';

// =============================================================================
// Models
// =============================================================================

class ModelsStore {
  models = $state<CachedModel[]>([]);
  loading = $state(false);
  loaded = $state(false);
  error = $state<string | null>(null);
  #inflightLoad: Promise<void> | null = null;

  /** Load models once, coalescing concurrent callers onto the backend scan. */
  async load() {
    if (this.#inflightLoad) return this.#inflightLoad;
    this.loading = true;
    this.error = null;
    this.#inflightLoad = (async () => {
      try {
        this.models = await api.listModels();
        this.loaded = true;
      } catch (e) {
        this.error = api.errorMessage(e);
      } finally {
        this.loading = false;
        this.#inflightLoad = null;
      }
    })();
    return this.#inflightLoad;
  }

  async refresh() {
    this.loading = true;
    this.error = null;
    try {
      this.models = await api.refreshModels();
      this.loaded = true;
    } catch (e) {
      this.error = api.errorMessage(e);
    } finally {
      this.loading = false;
    }
  }

  /** Take the list the backend has, without scanning again. */
  async reload() {
    try {
      this.models = await api.listModels();
      this.loaded = true;
      this.error = null;
    } catch (e) {
      this.error = api.errorMessage(e);
    }
  }

  async delete(modelPathOrId: string) {
    await api.deleteModel(modelPathOrId);
    this.models = this.models.filter(
      (m) => m.path !== modelPathOrId && m.id !== modelPathOrId,
    );
  }

  async addDirectory(path: string) {
    this.models = await api.addModelDirectory(path);
    await configStore.load();
  }

  async removeDirectory(path: string) {
    this.models = await api.removeModelDirectory(path);
    await configStore.load();
  }

  /** The model a job form's reference names, if it is one of these. */
  byReference(reference: string): CachedModel | undefined {
    return this.models.find((m) => m.reference === reference || m.id === reference);
  }
}

export const modelsStore = new ModelsStore();

/**
 * Lightweight non-blocking cache of resolved `ModelProfile` metadata keyed by
 * model reference or Hub ID, so switching fields or routes reuses resolved
 * compatibility flags without redundant IPC calls.
 */
class ModelProfilesStore {
  profiles = $state<Record<string, import('./api.js').ModelProfile>>({});
  private inflight = new Map<string, Promise<import('./api.js').ModelProfile | null>>();

  get(reference: string): import('./api.js').ModelProfile | undefined {
    const trimmed = reference.trim();
    if (!trimmed) return undefined;
    const cachedModel = modelsStore.byReference(trimmed);
    if (cachedModel?.profile) return cachedModel.profile;
    return this.profiles[trimmed];
  }

  async resolve(reference: string): Promise<import('./api.js').ModelProfile | null> {
    const trimmed = reference.trim();
    if (!trimmed) return null;
    const cachedModel = modelsStore.byReference(trimmed);
    if (cachedModel?.profile) return cachedModel.profile;
    if (this.profiles[trimmed]) return this.profiles[trimmed];
    const pending = this.inflight.get(trimmed);
    if (pending) return pending;

    const req = import('./api.js')
      .then(({ getModelProfile }) => getModelProfile(trimmed))
      .then((profile) => {
        this.profiles = { ...this.profiles, [trimmed]: profile };
        return profile;
      })
      .catch(() => null)
      .finally(() => {
        this.inflight.delete(trimmed);
      });
    this.inflight.set(trimmed, req);
    return req;
  }
}

export const modelProfilesStore = new ModelProfilesStore();

// =============================================================================
// Datasets
// =============================================================================

class DatasetsStore {
  cached = $state<CachedDatasetInfo[]>([]);
  searchResults = $state<DatasetSearchResult[]>([]);
  trending = $state<DatasetSearchResult[]>([]);
  loading = $state(false);
  loaded = $state(false);
  searching = $state(false);
  error = $state<string | null>(null);
  searchQuery = $state('');
  #inflightLoad: Promise<void> | null = null;

  /** Load cached datasets once, coalescing onto the backend startup scan. */
  async loadCached() {
    if (this.#inflightLoad) return this.#inflightLoad;
    this.loading = true;
    this.error = null;
    this.#inflightLoad = (async () => {
      try {
        this.cached = await api.listCachedDatasets();
        this.loaded = true;
      } catch (e) {
        this.error = api.errorMessage(e);
      } finally {
        this.loading = false;
        this.#inflightLoad = null;
      }
    })();
    return this.#inflightLoad;
  }

  async reloadCached() {
    try {
      this.cached = await api.listCachedDatasets();
      this.loaded = true;
      this.error = null;
    } catch (e) {
      this.error = api.errorMessage(e);
    }
  }

  async refreshCached() {
    this.loading = true;
    this.error = null;
    try {
      this.cached = await api.refreshCachedDatasets();
      this.loaded = true;
    } catch (e) {
      this.error = api.errorMessage(e);
    } finally {
      this.loading = false;
    }
  }

  async search(query: string) {
    if (!query.trim()) {
      this.clearSearch();
      return;
    }
    this.searching = true;
    this.searchQuery = query;
    this.error = null;
    try {
      this.searchResults = await api.searchHubDatasets(query, 20);
    } catch (e) {
      this.error = api.errorMessage(e);
    } finally {
      this.searching = false;
    }
  }

  async loadTrending() {
    try {
      this.trending = await api.getTrendingDatasets(10);
    } catch (e) {
      // Trending is a convenience; being offline is not an error worth a banner.
      console.warn('trending datasets unavailable:', api.errorMessage(e));
    }
  }

  clearSearch() {
    this.searchResults = [];
    this.searchQuery = '';
  }
}

export const datasetsStore = new DatasetsStore();

// =============================================================================
// Downloads
// =============================================================================

class DownloadsStore {
  items = $state<DownloadView[]>([]);
  error = $state<string | null>(null);

  get active() {
    return this.items.filter((d) => d.state === 'queued' || d.state === 'downloading');
  }

  async refresh() {
    try {
      this.items = await api.listDownloads();
    } catch (e) {
      this.error = api.errorMessage(e);
    }
  }

  update(view: DownloadView) {
    const at = this.items.findIndex((d) => d.id === view.id);
    if (at >= 0) this.items[at] = view;
    else this.items = [view, ...this.items];
    if (view.state === 'completed') {
      if (view.kind === 'model') void modelsStore.refresh();
      else if (view.kind === 'dataset') void datasetsStore.refreshCached();
    }
  }

  async startModel(modelId: string, revision?: string) {
    this.error = null;
    this.update(await api.downloadModel(modelId, revision));
  }

  async startDataset(datasetId: string) {
    this.error = null;
    this.update(await api.downloadDataset(datasetId));
  }

  async cancel(id: string) {
    await api.cancelDownload(id);
  }

  async clearFinished() {
    await api.clearFinishedDownloads();
    this.items = this.active;
  }
}

export const downloadsStore = new DownloadsStore();

// =============================================================================
// Job forms
// =============================================================================

class FormsStore {
  forms = $state<FormInfo[]>([]);
  loaded = $state(false);
  error = $state<string | null>(null);

  async load() {
    try {
      this.forms = await api.listJobForms();
      this.error = null;
    } catch (e) {
      this.error = api.errorMessage(e);
    } finally {
      this.loaded = true;
    }
  }

  get(kind: string): FormInfo | undefined {
    return this.forms.find((f) => f.key === kind);
  }
}

export const formsStore = new FormsStore();

// =============================================================================
// Settings
// =============================================================================

function readCachedTheme(): api.Theme {
  try {
    const saved = typeof localStorage !== 'undefined' ? localStorage.getItem('pmetal.theme') : null;
    if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
  } catch {
    // Ignore storage unavailability (SSR / private mode).
  }
  return 'dark';
}

function writeCachedTheme(theme: api.Theme) {
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem('pmetal.theme', theme);
  } catch {
    // Ignore storage unavailability.
  }
}

class ConfigStore {
  config = $state<AppConfig | null>(null);
  loading = $state(false);
  error = $state<string | null>(null);

  async load() {
    this.loading = true;
    this.error = null;
    try {
      this.config = await api.getConfig();
      writeCachedTheme(this.config.theme);
    } catch (e) {
      this.error = api.errorMessage(e);
    } finally {
      this.loading = false;
    }
  }

  async save(patch: { default_model?: string; theme?: api.Theme }) {
    this.error = null;
    try {
      this.config = await api.setConfig(patch);
      writeCachedTheme(this.config.theme);
    } catch (e) {
      this.error = api.errorMessage(e);
      throw e;
    }
  }

  async setToken(token: string) {
    this.config = await api.setHfToken(token);
  }

  async clearToken() {
    this.config = await api.clearHfToken();
  }

  get theme() {
    return this.config?.theme ?? readCachedTheme();
  }
}

export const configStore = new ConfigStore();

// =============================================================================
// The machine
// =============================================================================

class DeviceStore {
  info = $state<SystemInfo | null>(null);
  error = $state<string | null>(null);
  polling = $state(false);
  #pollTimer: ReturnType<typeof setInterval> | null = null;
  #subscribers = 0;

  async refresh() {
    try {
      this.info = await api.getSystemInfo();
      this.error = null;
    } catch (e) {
      this.error = api.errorMessage(e);
    }
  }

  /** Start reference-counted live unified-memory / GPU telemetry polling. */
  startPolling(intervalMs = 3000): () => void {
    this.#subscribers += 1;
    if (!this.#pollTimer && typeof setInterval !== 'undefined') {
      this.polling = true;
      void this.refresh();
      this.#pollTimer = setInterval(() => {
        void this.refresh();
      }, intervalMs);
    }
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.#subscribers = Math.max(0, this.#subscribers - 1);
      if (this.#subscribers === 0 && this.#pollTimer) {
        clearInterval(this.#pollTimer);
        this.#pollTimer = null;
        this.polling = false;
      }
    };
  }
}

export const deviceStore = new DeviceStore();

// =============================================================================
// Start-up
// =============================================================================

let unlisteners: (() => void)[] = [];

/** Load stores concurrently without blocking the UI shell; listen first. */
export async function initializeStores() {
  // Listen first, so nothing that happens while loading is missed.
  const subscriptions = await Promise.allSettled([
    api.onJobUpdate((job) => jobsStore.upsert(job)),
    api.onJobOutput((e) => jobsStore.appendOutput(e.job_id, e.lines)),
    api.onJobsResync(() => void jobsStore.refresh()),
    api.onDownloadUpdate((d) => downloadsStore.update(d)),
    api.onModelsUpdated(() => void modelsStore.reload()),
    api.onDatasetsUpdated(() => void datasetsStore.reloadCached()),
  ]);
  for (const result of subscriptions) {
    if (result.status === 'fulfilled') unlisteners.push(result.value);
  }
  await Promise.allSettled([
    configStore.load(),
    formsStore.load(),
    jobsStore.refresh(),
    modelsStore.load(),
    downloadsStore.refresh(),
    datasetsStore.loadCached(),
    deviceStore.refresh(),
  ]);
  const failure = subscriptions.find((r) => r.status === 'rejected');
  if (failure) throw failure.reason;
}

export function cleanupStores() {
  unlisteners.forEach((fn) => fn());
  unlisteners = [];
}
