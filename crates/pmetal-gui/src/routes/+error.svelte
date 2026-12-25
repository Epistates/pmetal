<script lang="ts">
  import { page } from '$app/state';
</script>

<div class="grid h-full place-items-center p-6">
  <section role="alert" class="card card-body max-w-lg">
    <p class="section-title">PMetal · {page.status}</p>
    <h1 class="text-xl font-semibold">{page.status === 404 ? 'Page not found' : 'Couldn’t open this page'}</h1>
    <p class="my-4 text-sm break-words">{page.url.pathname} · {page.error?.message ?? 'Unexpected navigation error'}</p>
    <button class="btn-primary" onclick={() => location.reload()}>Reload page</button>
    <a href="/" class="btn-secondary">Dashboard</a>
  </section>
</div>
