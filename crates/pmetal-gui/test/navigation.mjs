// Exercise the built SPA with Tauri's CSP and native commands stubbed at the IPC boundary.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { webkit } from 'playwright-core';

const { app } = JSON.parse(readFileSync('src-tauri/tauri.conf.json', 'utf8'));
const html = readFileSync('build/index.html', 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const hash = createHash('sha256').update(script).digest('base64');
const policy = app.security.csp.replace("script-src", "script-src 'sha256-" + hash + "'");
const keys = [...readFileSync('src/lib/specs.generated.ts', 'utf8')
  .split('export interface JobFields {')[1].split('\n}')[0].matchAll(/^  (\w+):/gm)].map(m => m[1]);
const browser = await webkit.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1220, height: 800 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== 'http://localhost') return route.abort();
    if (url.pathname.startsWith('/_app/') || url.pathname === '/favicon.png') {
      return route.fulfill({ path: 'build' + url.pathname });
    }
    return route.fulfill({ contentType: 'text/html', body: html, headers: { 'Content-Security-Policy': policy } });
  });
  await page.addInitScript(({ keys, freeze }) => {
    if (freeze) Object.freeze(Object.prototype);
    let fail = true;
    const config = { theme: 'light', custom_model_dirs: [], notes: [], pmetal_binary: '/bin/pmetal' };
    if (location.search.includes('old_cli')) {
      config.binary_info = { path: '/old/pmetal', version: '0.7.1', subcommands: ['infer', 'train'] };
    }
    window.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener() {} };
    window.__TAURI_INTERNALS__ = {
      transformCallback: () => 1,
      async invoke(cmd, args) {
        if (cmd === 'plugin:event|listen' && args.event === 'models-updated' && fail) {
          fail = false;
          throw new Error('Test subscription failure');
        }
        if (cmd === 'set_config') Object.assign(config, args.patch);
        if (cmd === 'get_config' || cmd === 'set_config') return structuredClone(config);
        if (cmd === 'get_system_info') return {
          version: 'test', gpu_name: 'Apple M4 Max', is_apple_silicon: true, gpu_cores: 40,
          total_memory_formatted: '128 GB', available_memory_formatted: '92 GB',
          memory_bandwidth_gbps: 546, has_ane: true, has_metal4: true, rdma_interfaces: [],
        };
        if (cmd === 'list_job_forms') return keys.map(key => ({ key, label: key, subcommand: key, description: 'Test form', fields: [{
          name: 'sample', label: 'Sample', group: 'Input', required: true, default: '',
          input: { type: 'text' }, list: false, optional: false, help: null,
        }, ...(['speak', 'transcribe'].includes(key) ? [
          { name: 'epichord', label: 'Use Epichord', group: 'Input', input: { type: 'toggle' }, default: 'false' },
          { name: key === 'speak' ? 'instructions' : 'aligner', label: 'Native option', group: 'Input', input: { type: 'text' }, default: '', visible_when: 'epichord != true' },
        ] : [])] }));
        if (cmd === 'list_cached_datasets') return [{ name: 'Train', path: '/train', size_formatted: '1 MB' }];
        if (cmd === 'list_native_plugins') return { directory: null, output: '' };
        if (cmd === 'list_mcp_configs') return { path: '~/.pmetal/mcp.json', exists: false, servers: [] };
        if (cmd === 'get_mcp_client_snippet') return { binary_path: '/bin/pmetal', stdio_config: {}, clients: [] };
        if (cmd === 'get_cluster_rdma') return { output: 'TCP fallback', data: { status: 'tcp' } };
        if (cmd === 'get_cluster_status') return { status: 'single_node' };
        if (cmd === 'run_doctor') return { ok: true, output: 'ok', checks: [] };
        if (cmd === 'list_job_recipes') return [];
        if (cmd === 'get_serve_metrics') return { port: 8080, status: 0, reachable: false, metrics: null, error: null };
        if (cmd === 'list_models') return ['Qwen4-35B-A3B', 'Gemma-4', 'Qwen3.5-0.8B'].map(id => ({
          id, path: '/' + id, reference: id, size: 4000000000, size_formatted: '4 GB', model_type: 'LLM',
        }));
        if (cmd === 'get_model_info' || cmd === 'get_model_fit') return null;
        return [];
      },
    };
  }, { keys, freeze: app.security.freezePrototype });
  try {
    await page.goto('http://localhost/');
    await page.getByText('Apple M4 Max', { exact: true }).first().waitFor();
    await page.getByRole('button', { name: 'Reconnect' }).click();
    await page.getByText(/Test subscription failure/).waitFor({ state: 'hidden' });
    if (process.env.PREVIEW) await page.screenshot({ path: '/tmp/pmetal-dashboard.png' });
    await page.locator('.model-row').first().click();
    await page.locator('button[aria-current=true]').first().waitFor();
    await page.locator('aside nav a[href="/"]').click();
    for (const button of await page.locator('aside nav button').all()) await button.click();
    const paths = await page.locator('aside nav a').evaluateAll(links => links.map(link => link.pathname));
    assert.equal(paths.length, keys.length + 9);
    await page.setViewportSize({ width: 1000, height: 700 });
    for (const path of paths) {
      await page.locator('aside nav a[href="' + path + '"]').click();
      await page.locator('aside nav a[href="' + path + '"][aria-current=page]').waitFor();
      const target = path.startsWith('/run/') ? '#field-sample' : path === '/inference' ? '#inf-input' : 'h1';
      await page.locator('#main-content ' + target).first().waitFor();
      if (path === '/run/speak' || path === '/run/transcribe') {
        const toggle = page.getByRole('checkbox', { name: 'Use Epichord' });
        await page.getByLabel('Native option').fill('saved');
        await toggle.check();
        assert.equal(await page.getByLabel('Native option').count(), 0);
        await page.getByText(/Choose a local (Cohere|Kokoro)/).waitFor();
        await toggle.uncheck();
        assert.equal(await page.getByLabel('Native option').inputValue(), 'saved');
      }
      if (path === '/datasets') {
        await page.getByLabel('Filter local datasets').fill('missing');
        await page.getByText('No matching datasets.').waitFor();
      }
      if (path === '/run/train') {
        await page.getByLabel('Find an option').fill('missing');
        await page.getByText(/No option matches/).waitFor();
        await page.getByLabel('Find an option').fill('');
        await page.locator('#field-sample').fill('Test');
      }
      if (path === '/inference') {
        await page.getByLabel('Toggle generation parameters').click();
        await page.locator('#inf-temp').waitFor();
        assert(await page.locator('#inf-input').evaluate(e => e.getBoundingClientRect().bottom <= innerHeight));
      }
      assert.equal(await page.locator('#main-content [role=alert]').count(), 0, path);
      assert(await page.locator('#main-content').evaluate(e => e.scrollWidth <= e.clientWidth + 1), path);
    }
    await page.keyboard.press('Control+k');
    await page.getByRole('dialog').getByRole('textbox').fill('dashboard');
    await page.keyboard.press('Enter');
    await page.locator('aside nav a[href="/"][aria-current=page]').waitFor();
    await page.getByLabel('Toggle dark mode').click();
    await page.locator('html.dark').waitFor();
    if (process.env.PREVIEW) await page.screenshot({ path: '/tmp/pmetal-dark.png' });
    await page.goto('http://localhost/run/train?sample=Preloaded');
    await page.locator('#field-sample').waitFor();
    assert.equal(await page.locator('#field-sample').inputValue(), 'Preloaded');
    await page.getByRole('button', { name: 'Reconnect' }).click();
    await page.getByText(/Test subscription failure/).waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#field-sample').inputValue(), 'Preloaded');
    await page.goto('http://localhost/run/compose?old_cli');
    await page.getByText(/does not include “compose”/).waitFor();
    assert(await page.getByRole('button', { name: 'Start compose' }).isDisabled());
    assert.deepEqual(errors, []);
    console.log('WebKit passed', paths.length, 'routes, reconnect, launcher and theme');
  } catch (error) {
    console.error(page.url(), errors, (await page.locator('body').innerText()).slice(-700));
    throw error;
  }
} finally {
  await browser.close();
}
