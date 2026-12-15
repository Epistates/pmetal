import { beforeEach, describe, expect, mock, test } from 'bun:test';

const invoked: Array<{ cmd: string; args: Record<string, unknown> }> = [];
const listened: string[] = [];
let mockHandler: (cmd: string, args: Record<string, unknown>) => unknown | Promise<unknown> = () =>
  undefined;

mock.module('@tauri-apps/api/core', () => ({
  invoke: async (cmd: string, args: Record<string, unknown>) => {
    invoked.push({ cmd, args });
    return mockHandler(cmd, args);
  },
  Channel: class MockChannel {
    onmessage: ((msg: unknown) => void) | null = null;
  },
  convertFileSrc: (path: string) => `asset://localhost/${path}`,
}));

mock.module('@tauri-apps/api/event', () => ({
  listen: async (event: string) => {
    listened.push(event);
    return () => {};
  },
}));

const {
  cleanupStores,
  datasetsStore,
  downloadsStore,
  initializeStores,
  modelsStore,
} = await import('./stores.svelte');

beforeEach(() => {
  invoked.length = 0;
  listened.length = 0;
  mockHandler = () => undefined;
  modelsStore.models = [];
  modelsStore.loaded = false;
  modelsStore.loading = false;
  modelsStore.error = null;
  datasetsStore.cached = [];
  datasetsStore.loaded = false;
  datasetsStore.loading = false;
  datasetsStore.error = null;
  downloadsStore.items = [];
  cleanupStores();
});

describe('non-blocking startup stores', () => {
  test('modelsStore.load coalesces concurrent requests onto one backend scan', async () => {
    let resolveScan!: (value: unknown) => void;
    const pending = new Promise((res) => {
      resolveScan = res;
    });
    mockHandler = (cmd) => {
      if (cmd === 'list_models') return pending;
      return [];
    };

    const p1 = modelsStore.load();
    const p2 = modelsStore.load();
    expect(modelsStore.loading).toBe(true);
    expect(modelsStore.loaded).toBe(false);

    resolveScan([
      {
        id: 'Qwen/Qwen3-0.6B',
        path: '/tmp/qwen',
        reference: 'Qwen/Qwen3-0.6B',
        size: 1024,
        size_formatted: '1 KB',
        downloaded_at: null,
        model_type: 'text-generation',
        source: 'hf_cache',
        is_adapter: false,
        base_model: null,
      },
    ]);
    await Promise.all([p1, p2]);

    expect(invoked.filter((c) => c.cmd === 'list_models')).toHaveLength(1);
    expect(modelsStore.loading).toBe(false);
    expect(modelsStore.loaded).toBe(true);
    expect(modelsStore.models).toHaveLength(1);
  });

  test('initializeStores listens for updates and skips eager Hub network calls', async () => {
    mockHandler = (cmd) => {
      if (cmd === 'get_config') {
        return {
          default_model: null,
          theme: 'dark',
          custom_model_dirs: [],
          hf_cache_dir: '/tmp/hub',
          output_dir: '/tmp/out',
          hf_token_set: false,
          notes: [],
          pmetal_binary: '/usr/local/bin/pmetal',
          pmetal_binary_error: null,
        };
      }
      if (cmd === 'get_system_info') {
        return {
          version: '0.9.0',
          platform: 'macos',
          arch: 'aarch64',
          is_apple_silicon: true,
          gpu_name: 'Apple M4 Max',
          chip_tier: 'max',
          total_memory: 1,
          available_memory: 1,
          total_memory_formatted: '1 B',
          available_memory_formatted: '1 B',
          gpu_cores: 40,
          ane_cores: 16,
          memory_bandwidth_gbps: 546,
          has_ane: true,
          has_nax: false,
          has_metal4: false,
          gpu_family: null,
          recommended_working_set_bytes: null,
          has_dynamic_caching: false,
          is_ultra_fusion: false,
          has_rdma: false,
          rdma_interfaces: [],
          rdma_status: 'Unavailable',
          memory_active_bytes: 0,
          memory_peak_bytes: 0,
          memory_cache_bytes: 0,
        };
      }
      return [];
    };

    await initializeStores();

    expect(listened).toContain('models-updated');
    expect(listened).toContain('datasets-updated');
    expect(invoked.some((c) => c.cmd === 'get_trending_datasets')).toBe(false);
    expect(modelsStore.loaded).toBe(true);
    expect(datasetsStore.loaded).toBe(true);
  });

  test('completed downloads refresh only the matching store kind', async () => {
    mockHandler = () => [];
    downloadsStore.update({
      id: 'd1',
      kind: 'model',
      model_id: 'org/m',
      state: 'completed',
      files_done: 1,
      total_files: 1,
      bytes_done: 10,
      total_bytes: 10,
      bytes_per_sec: null,
      eta_seconds: null,
      current_file: null,
      path: '/tmp/m',
      error: null,
      started_at: '2026-01-01T00:00:00Z',
    });
    await Promise.resolve();
    expect(invoked.some((c) => c.cmd === 'refresh_models')).toBe(true);
    expect(invoked.some((c) => c.cmd === 'refresh_cached_datasets')).toBe(false);
  });
});
