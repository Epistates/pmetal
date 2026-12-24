// The static adapter writes Tauri's SPA fallback to index.html. Rendering
// the dashboard there during prerendering would write the same file twice.
export const prerender = false;
